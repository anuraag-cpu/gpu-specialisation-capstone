// =============================================================================
//  GPU Specialization Capstone Project
//  Multi-library GPU image processing and analysis pipeline.
//
//  Demonstrates four distinct GPU programming approaches on the same data, so
//  their roles and costs can be compared directly:
//
//    A. NPP           - nppiFilterBoxBorder_8u_C1R, a tuned library primitive
//    B. Custom kernels - Sobel gradient magnitude and gamma correction
//    C. cuFFT         - frequency-domain low-pass filter (R2C -> mask -> C2R)
//    D. Thrust        - histogram and summary statistics via STL-style algorithms
//
//  A CPU reference implementation of the A+B pipeline runs alongside, giving a
//  measured speedup and a numerical cross-check rather than an assumed one.
//  Per-image metrics are written to CSV for later analysis.
// =============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
#include <sys/stat.h>

#include <cuda_runtime.h>
#include <cufft.h>
#include <npp.h>

#include <thrust/adjacent_difference.h>
#include <thrust/binary_search.h>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/extrema.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include "pgm.h"

// ----------------------------------------------------------------- error checks

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      std::fprintf(stderr, "[CUDA ERROR] %s:%d  %s\n", __FILE__, __LINE__,     \
                   cudaGetErrorString(err__));                                 \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

#define NPP_CHECK(call)                                                        \
  do {                                                                         \
    NppStatus st__ = (call);                                                   \
    if (st__ != NPP_SUCCESS) {                                                 \
      std::fprintf(stderr, "[NPP ERROR] %s:%d  status=%d\n", __FILE__,         \
                   __LINE__, static_cast<int>(st__));                          \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

#define CUFFT_CHECK(call)                                                      \
  do {                                                                         \
    cufftResult st__ = (call);                                                 \
    if (st__ != CUFFT_SUCCESS) {                                               \
      std::fprintf(stderr, "[cuFFT ERROR] %s:%d  status=%d\n", __FILE__,       \
                   __LINE__, static_cast<int>(st__));                          \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

// --------------------------------------------------------------- custom kernels

__device__ __forceinline__ int tapClamped(const unsigned char *src, int pitch,
                                          int width, int height, int x, int y) {
  x = min(max(x, 0), width - 1);
  y = min(max(y, 0), height - 1);
  return static_cast<int>(src[static_cast<size_t>(y) * pitch + x]);
}

// Sobel gradient magnitude; one thread per pixel, clamped borders.
__global__ void sobelMagnitudeKernel(const unsigned char *src, int srcPitch,
                                     unsigned char *dst, int dstPitch,
                                     int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  const int tl = tapClamped(src, srcPitch, width, height, x - 1, y - 1);
  const int tc = tapClamped(src, srcPitch, width, height, x, y - 1);
  const int tr = tapClamped(src, srcPitch, width, height, x + 1, y - 1);
  const int ml = tapClamped(src, srcPitch, width, height, x - 1, y);
  const int mr = tapClamped(src, srcPitch, width, height, x + 1, y);
  const int bl = tapClamped(src, srcPitch, width, height, x - 1, y + 1);
  const int bc = tapClamped(src, srcPitch, width, height, x, y + 1);
  const int br = tapClamped(src, srcPitch, width, height, x + 1, y + 1);

  const int gx = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
  const int gy = (bl + 2 * bc + br) - (tl + 2 * tc + tr);
  const int magnitude = static_cast<int>(sqrtf(static_cast<float>(gx * gx + gy * gy)));
  dst[static_cast<size_t>(y) * dstPitch + x] =
      static_cast<unsigned char>(min(magnitude, 255));
}

// In-place gamma correction: out = 255 * (in/255)^gamma.
__global__ void gammaCorrectKernel(unsigned char *img, int pitch, int width,
                                   int height, float gamma) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  const size_t idx = static_cast<size_t>(y) * pitch + x;
  const float normalized = static_cast<float>(img[idx]) * (1.0f / 255.0f);
  const float corrected = __powf(normalized, gamma) * 255.0f + 0.5f;
  img[idx] = static_cast<unsigned char>(fminf(fmaxf(corrected, 0.0f), 255.0f));
}

// Pitched 8-bit image -> contiguous float buffer, for cuFFT input.
__global__ void u8ToFloatKernel(const unsigned char *src, int srcPitch,
                                float *dst, int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  dst[static_cast<size_t>(y) * width + x] =
      static_cast<float>(src[static_cast<size_t>(y) * srcPitch + x]);
}

// Contiguous float buffer -> pitched 8-bit image, applying the inverse-FFT scale.
__global__ void floatToU8Kernel(const float *src, unsigned char *dst, int dstPitch,
                                int width, int height, float scale) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const float value = src[static_cast<size_t>(y) * width + x] * scale + 0.5f;
  dst[static_cast<size_t>(y) * dstPitch + x] =
      static_cast<unsigned char>(fminf(fmaxf(value, 0.0f), 255.0f));
}

// Ideal low-pass mask over the R2C half-spectrum. Column index is kx directly;
// row index wraps, so ky is measured as a signed offset from DC.
__global__ void lowPassMaskKernel(cufftComplex *spectrum, int complexWidth,
                                  int height, int width, float cutoffFraction) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= complexWidth || y >= height) return;

  const float ky = static_cast<float>(y <= height / 2 ? y : y - height);
  const float kx = static_cast<float>(x);
  const float normY = ky / (0.5f * static_cast<float>(height));
  const float normX = kx / (0.5f * static_cast<float>(width));
  const float radius = sqrtf(normX * normX + normY * normY);

  if (radius > cutoffFraction) {
    const size_t idx = static_cast<size_t>(y) * complexWidth + x;
    spectrum[idx].x = 0.0f;
    spectrum[idx].y = 0.0f;
  }
}

// ----------------------------------------------------------- CPU reference path

static void cpuBoxFilter(const std::vector<unsigned char> &src,
                         std::vector<unsigned char> &dst, int width, int height,
                         int maskSize) {
  const int radius = maskSize / 2;
  const float inverseArea = 1.0f / static_cast<float>(maskSize * maskSize);
  dst.assign(src.size(), 0);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      int sum = 0;
      for (int dy = -radius; dy <= radius; ++dy) {
        const int sy = std::min(std::max(y + dy, 0), height - 1);
        for (int dx = -radius; dx <= radius; ++dx) {
          const int sx = std::min(std::max(x + dx, 0), width - 1);
          sum += src[static_cast<size_t>(sy) * width + sx];
        }
      }
      dst[static_cast<size_t>(y) * width + x] =
          static_cast<unsigned char>(static_cast<float>(sum) * inverseArea + 0.5f);
    }
  }
}

static void cpuSobel(const std::vector<unsigned char> &src,
                     std::vector<unsigned char> &dst, int width, int height) {
  dst.assign(src.size(), 0);
  auto at = [&](int x, int y) -> int {
    x = std::min(std::max(x, 0), width - 1);
    y = std::min(std::max(y, 0), height - 1);
    return src[static_cast<size_t>(y) * width + x];
  };
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int gx = (at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1)) -
                     (at(x - 1, y - 1) + 2 * at(x - 1, y) + at(x - 1, y + 1));
      const int gy = (at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1)) -
                     (at(x - 1, y - 1) + 2 * at(x, y - 1) + at(x + 1, y - 1));
      const int magnitude =
          static_cast<int>(std::sqrt(static_cast<double>(gx * gx + gy * gy)));
      dst[static_cast<size_t>(y) * width + x] =
          static_cast<unsigned char>(std::min(magnitude, 255));
    }
  }
}

static void cpuGamma(std::vector<unsigned char> &img, float gamma) {
  unsigned char lut[256];
  for (int v = 0; v < 256; ++v) {
    const double corrected = std::pow(v / 255.0, static_cast<double>(gamma)) * 255.0 + 0.5;
    lut[v] = static_cast<unsigned char>(std::min(std::max(corrected, 0.0), 255.0));
  }
  for (size_t i = 0; i < img.size(); ++i) img[i] = lut[img[i]];
}

// ------------------------------------------------------------- Thrust analytics

// Predicate for Thrust's count_if. A functor rather than a __device__ lambda,
// so the project builds without nvcc's --extended-lambda flag.
struct AboveThreshold {
  int threshold;
  explicit AboveThreshold(int t) : threshold(t) {}
  __host__ __device__ bool operator()(unsigned char value) const {
    return static_cast<int>(value) > threshold;
  }
};

struct ImageStats {
  double mean;
  int maxValue;
  double edgePixelPercent;  // share of pixels above the edge threshold
};

static ImageStats thrustAnalyse(const std::vector<unsigned char> &image,
                                std::vector<unsigned long long> &histogramAccum,
                                int edgeThreshold) {
  thrust::device_vector<unsigned char> device(image.begin(), image.end());

  const long long total =
      thrust::reduce(device.begin(), device.end(), 0LL, thrust::plus<long long>());
  const unsigned char maxValue =
      *thrust::max_element(device.begin(), device.end());
  const long long aboveThreshold =
      thrust::count_if(device.begin(), device.end(), AboveThreshold(edgeThreshold));

  // Classic Thrust histogram: sort, then a vectorised binary search per bin.
  thrust::device_vector<unsigned char> sorted = device;
  thrust::sort(sorted.begin(), sorted.end());
  thrust::device_vector<unsigned char> binEdges(256);
  thrust::sequence(binEdges.begin(), binEdges.end());
  thrust::device_vector<int> cumulative(256);
  thrust::upper_bound(sorted.begin(), sorted.end(), binEdges.begin(),
                      binEdges.end(), cumulative.begin());
  thrust::device_vector<int> binCounts(256);
  thrust::adjacent_difference(cumulative.begin(), cumulative.end(), binCounts.begin());

  thrust::host_vector<int> hostBins = binCounts;
  for (int b = 0; b < 256; ++b) {
    histogramAccum[b] += static_cast<unsigned long long>(hostBins[b]);
  }

  ImageStats stats;
  stats.mean = static_cast<double>(total) / static_cast<double>(image.size());
  stats.maxValue = static_cast<int>(maxValue);
  stats.edgePixelPercent =
      100.0 * static_cast<double>(aboveThreshold) / static_cast<double>(image.size());
  return stats;
}

// ----------------------------------------------------------------- host helpers

static bool hasExtension(const std::string &name, const char *ext) {
  const size_t n = std::strlen(ext);
  if (name.size() <= n) return false;
  std::string tail = name.substr(name.size() - n);
  for (size_t i = 0; i < tail.size(); ++i) {
    tail[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(tail[i])));
  }
  return tail == ext;
}

static std::vector<std::string> listImages(const std::string &dir) {
  std::vector<std::string> files;
  DIR *handle = opendir(dir.c_str());
  if (!handle) return files;
  struct dirent *entry = NULL;
  while ((entry = readdir(handle)) != NULL) {
    const std::string name(entry->d_name);
    if (name == "." || name == "..") continue;
    if (hasExtension(name, ".pgm")) files.push_back(name);
  }
  closedir(handle);
  std::sort(files.begin(), files.end());
  return files;
}

static std::string stemOf(const std::string &filename) {
  const size_t dot = filename.find_last_of('.');
  return dot == std::string::npos ? filename : filename.substr(0, dot);
}

static double meanAbsoluteDifference(const std::vector<unsigned char> &a,
                                     const std::vector<unsigned char> &b) {
  if (a.size() != b.size() || a.empty()) return -1.0;
  double total = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    total += std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
  }
  return total / static_cast<double>(a.size());
}

static void printUsage(const char *argv0) {
  std::printf(
      "Usage: %s [options]\n"
      "  --input   <dir>  directory of 8-bit .pgm images  (default data/input)\n"
      "  --output  <dir>  directory for results           (default data/output)\n"
      "  --csv     <file> per-image metrics               (default results/metrics.csv)\n"
      "  --mask    <n>    NPP box filter size, odd        (default 5)\n"
      "  --gamma   <f>    gamma exponent                  (default 0.75)\n"
      "  --cutoff  <f>    cuFFT low-pass cutoff, 0-1      (default 0.25)\n"
      "  --threshold <n>  edge threshold for statistics   (default 32)\n"
      "  --limit   <n>    process at most n images        (default 0 = all)\n"
      "  --skip-cpu       do not run the CPU reference path\n"
      "  --help\n",
      argv0);
}

// ------------------------------------------------------------------------- main

int main(int argc, char **argv) {
  std::string inputDir = "data/input";
  std::string outputDir = "data/output";
  std::string csvPath = "results/metrics.csv";
  int maskSize = 5;
  float gamma = 0.75f;
  float cutoff = 0.25f;
  int edgeThreshold = 32;
  int limit = 0;
  bool runCpu = true;

  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--input" && i + 1 < argc) inputDir = argv[++i];
    else if (arg == "--output" && i + 1 < argc) outputDir = argv[++i];
    else if (arg == "--csv" && i + 1 < argc) csvPath = argv[++i];
    else if (arg == "--mask" && i + 1 < argc) maskSize = std::atoi(argv[++i]);
    else if (arg == "--gamma" && i + 1 < argc) gamma = static_cast<float>(std::atof(argv[++i]));
    else if (arg == "--cutoff" && i + 1 < argc) cutoff = static_cast<float>(std::atof(argv[++i]));
    else if (arg == "--threshold" && i + 1 < argc) edgeThreshold = std::atoi(argv[++i]);
    else if (arg == "--limit" && i + 1 < argc) limit = std::atoi(argv[++i]);
    else if (arg == "--skip-cpu") runCpu = false;
    else if (arg == "--help" || arg == "-h") { printUsage(argv[0]); return EXIT_SUCCESS; }
    else {
      std::fprintf(stderr, "Unknown or incomplete option: %s\n", arg.c_str());
      printUsage(argv[0]);
      return EXIT_FAILURE;
    }
  }
  if (maskSize < 1) maskSize = 1;
  if (maskSize % 2 == 0) ++maskSize;
  if (cutoff <= 0.0f || cutoff > 1.5f) cutoff = 0.25f;

  int deviceCount = 0;
  CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
  if (deviceCount == 0) {
    std::fprintf(stderr, "No CUDA-capable device found.\n");
    return EXIT_FAILURE;
  }
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  const NppLibraryVersion *nppVersion = nppGetLibVersion();
  int runtimeVersion = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtimeVersion));
  int cufftVersion = 0;
  CUFFT_CHECK(cufftGetVersion(&cufftVersion));

  std::printf("==========================================================\n");
  std::printf(" GPU Specialization Capstone - multi-library image pipeline\n");
  std::printf("==========================================================\n");
  std::printf("GPU             : %s (SM %d.%d, %d SMs)\n", prop.name, prop.major,
              prop.minor, prop.multiProcessorCount);
  std::printf("CUDA runtime    : %d.%d\n", runtimeVersion / 1000,
              (runtimeVersion % 1000) / 10);
  std::printf("NPP version     : %d.%d.%d\n", nppVersion->major, nppVersion->minor,
              nppVersion->build);
  std::printf("cuFFT version   : %d\n", cufftVersion);
  std::printf("Input / output  : %s -> %s\n", inputDir.c_str(), outputDir.c_str());
  std::printf("Box mask        : %dx%d\n", maskSize, maskSize);
  std::printf("Gamma           : %.3f\n", static_cast<double>(gamma));
  std::printf("FFT cutoff      : %.3f of Nyquist\n", static_cast<double>(cutoff));
  std::printf("Edge threshold  : %d\n", edgeThreshold);
  std::printf("CPU reference   : %s\n", runCpu ? "enabled" : "disabled");
  std::printf("----------------------------------------------------------\n");

  std::vector<std::string> files = listImages(inputDir);
  if (files.empty()) {
    std::fprintf(stderr,
                 "No .pgm images found in '%s'.\n"
                 "  python3 tools/prepare_data.py --synth 400 --out %s\n",
                 inputDir.c_str(), inputDir.c_str());
    return EXIT_FAILURE;
  }
  if (limit > 0 && static_cast<int>(files.size()) > limit) {
    files.resize(static_cast<size_t>(limit));
  }
  mkdir(outputDir.c_str(), 0775);
  mkdir("results", 0775);

  std::FILE *csv = std::fopen(csvPath.c_str(), "w");
  if (!csv) {
    std::fprintf(stderr, "Cannot open CSV for writing: %s\n", csvPath.c_str());
    return EXIT_FAILURE;
  }
  std::fprintf(csv,
               "index,filename,width,height,gpu_pipeline_ms,gpu_fft_ms,"
               "thrust_ms,cpu_pipeline_ms,speedup,edge_mean,edge_max,"
               "edge_pixels_pct,gpu_vs_cpu_mean_abs_diff\n");

  cudaEvent_t startEvent, stopEvent;
  CUDA_CHECK(cudaEventCreate(&startEvent));
  CUDA_CHECK(cudaEventCreate(&stopEvent));

  // cuFFT plans are cached and only rebuilt when the image dimensions change.
  cufftHandle planR2C = 0;
  cufftHandle planC2R = 0;
  int planWidth = -1;
  int planHeight = -1;

  std::vector<unsigned long long> histogramAccum(256, 0ULL);
  std::vector<unsigned char> hostIn, hostEdges, hostLowPass;
  std::vector<unsigned char> cpuBlur, cpuEdges;

  size_t processed = 0, failed = 0;
  double totalGpuMs = 0.0, totalFftMs = 0.0, totalThrustMs = 0.0, totalCpuMs = 0.0;
  double totalDiff = 0.0;
  unsigned long long totalPixels = 0ULL;

  for (size_t i = 0; i < files.size(); ++i) {
    const std::string inPath = inputDir + "/" + files[i];
    int width = 0, height = 0;
    if (!pgm::read(inPath, hostIn, width, height)) {
      std::fprintf(stderr, "[skip] unreadable or non-8-bit PGM: %s\n", inPath.c_str());
      ++failed;
      continue;
    }

    int srcPitch = 0, blurPitch = 0, dstPitch = 0, fftPitch = 0;
    Npp8u *devSrc = nppiMalloc_8u_C1(width, height, &srcPitch);
    Npp8u *devBlur = nppiMalloc_8u_C1(width, height, &blurPitch);
    Npp8u *devDst = nppiMalloc_8u_C1(width, height, &dstPitch);
    Npp8u *devFftOut = nppiMalloc_8u_C1(width, height, &fftPitch);
    if (!devSrc || !devBlur || !devDst || !devFftOut) {
      std::fprintf(stderr, "[skip] device allocation failed for %s\n", files[i].c_str());
      if (devSrc) nppiFree(devSrc);
      if (devBlur) nppiFree(devBlur);
      if (devDst) nppiFree(devDst);
      if (devFftOut) nppiFree(devFftOut);
      ++failed;
      continue;
    }

    const dim3 block(16, 16);
    const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    const NppiSize roi = {width, height};
    const NppiPoint srcOffset = {0, 0};
    const NppiSize mask = {maskSize, maskSize};
    const NppiPoint anchor = {maskSize / 2, maskSize / 2};

    // ---- stage A + B: NPP box filter, then the two custom kernels ----------
    CUDA_CHECK(cudaEventRecord(startEvent, 0));
    CUDA_CHECK(cudaMemcpy2D(devSrc, static_cast<size_t>(srcPitch), &hostIn[0],
                            static_cast<size_t>(width), static_cast<size_t>(width),
                            static_cast<size_t>(height), cudaMemcpyHostToDevice));
    NPP_CHECK(nppiFilterBoxBorder_8u_C1R(devSrc, srcPitch, roi, srcOffset, devBlur,
                                         blurPitch, roi, mask, anchor,
                                         NPP_BORDER_REPLICATE));
    sobelMagnitudeKernel<<<grid, block>>>(devBlur, blurPitch, devDst, dstPitch,
                                          width, height);
    CUDA_CHECK(cudaGetLastError());
    gammaCorrectKernel<<<grid, block>>>(devDst, dstPitch, width, height, gamma);
    CUDA_CHECK(cudaGetLastError());
    hostEdges.assign(static_cast<size_t>(width) * static_cast<size_t>(height), 0);
    CUDA_CHECK(cudaMemcpy2D(&hostEdges[0], static_cast<size_t>(width), devDst,
                            static_cast<size_t>(dstPitch), static_cast<size_t>(width),
                            static_cast<size_t>(height), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stopEvent, 0));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));
    float gpuMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpuMs, startEvent, stopEvent));

    // ---- stage C: cuFFT frequency-domain low-pass --------------------------
    if (width != planWidth || height != planHeight) {
      if (planR2C) CUFFT_CHECK(cufftDestroy(planR2C));
      if (planC2R) CUFFT_CHECK(cufftDestroy(planC2R));
      CUFFT_CHECK(cufftPlan2d(&planR2C, height, width, CUFFT_R2C));
      CUFFT_CHECK(cufftPlan2d(&planC2R, height, width, CUFFT_C2R));
      planWidth = width;
      planHeight = height;
    }
    const int complexWidth = width / 2 + 1;
    float *devReal = NULL;
    cufftComplex *devSpectrum = NULL;
    CUDA_CHECK(cudaMalloc(&devReal, sizeof(float) * static_cast<size_t>(width) *
                                        static_cast<size_t>(height)));
    CUDA_CHECK(cudaMalloc(&devSpectrum, sizeof(cufftComplex) *
                                            static_cast<size_t>(complexWidth) *
                                            static_cast<size_t>(height)));

    CUDA_CHECK(cudaEventRecord(startEvent, 0));
    u8ToFloatKernel<<<grid, block>>>(devSrc, srcPitch, devReal, width, height);
    CUDA_CHECK(cudaGetLastError());
    CUFFT_CHECK(cufftExecR2C(planR2C, devReal, devSpectrum));
    const dim3 spectrumGrid((complexWidth + block.x - 1) / block.x,
                            (height + block.y - 1) / block.y);
    lowPassMaskKernel<<<spectrumGrid, block>>>(devSpectrum, complexWidth, height,
                                               width, cutoff);
    CUDA_CHECK(cudaGetLastError());
    CUFFT_CHECK(cufftExecC2R(planC2R, devSpectrum, devReal));
    const float inverseScale =
        1.0f / static_cast<float>(static_cast<size_t>(width) * static_cast<size_t>(height));
    floatToU8Kernel<<<grid, block>>>(devReal, devFftOut, fftPitch, width, height,
                                     inverseScale);
    CUDA_CHECK(cudaGetLastError());
    hostLowPass.assign(static_cast<size_t>(width) * static_cast<size_t>(height), 0);
    CUDA_CHECK(cudaMemcpy2D(&hostLowPass[0], static_cast<size_t>(width), devFftOut,
                            static_cast<size_t>(fftPitch), static_cast<size_t>(width),
                            static_cast<size_t>(height), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stopEvent, 0));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));
    float fftMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&fftMs, startEvent, stopEvent));

    CUDA_CHECK(cudaFree(devReal));
    CUDA_CHECK(cudaFree(devSpectrum));

    // ---- stage D: Thrust statistics and histogram --------------------------
    const std::chrono::high_resolution_clock::time_point thrustStart =
        std::chrono::high_resolution_clock::now();
    const ImageStats stats = thrustAnalyse(hostEdges, histogramAccum, edgeThreshold);
    const double thrustMs =
        std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - thrustStart).count();

    // ---- CPU reference for the A+B pipeline --------------------------------
    double cpuMs = 0.0;
    double diff = -1.0;
    if (runCpu) {
      const std::chrono::high_resolution_clock::time_point cpuStart =
          std::chrono::high_resolution_clock::now();
      cpuBoxFilter(hostIn, cpuBlur, width, height, maskSize);
      cpuSobel(cpuBlur, cpuEdges, width, height);
      cpuGamma(cpuEdges, gamma);
      cpuMs = std::chrono::duration<double, std::milli>(
                  std::chrono::high_resolution_clock::now() - cpuStart).count();
      diff = meanAbsoluteDifference(hostEdges, cpuEdges);
      totalDiff += diff;
    }

    const std::string stem = stemOf(files[i]);
    pgm::write(outputDir + "/" + stem + "_edges.pgm", hostEdges, width, height);
    pgm::write(outputDir + "/" + stem + "_lowpass.pgm", hostLowPass, width, height);

    nppiFree(devSrc);
    nppiFree(devBlur);
    nppiFree(devDst);
    nppiFree(devFftOut);

    const double speedup = (gpuMs > 0.0f && runCpu) ? cpuMs / gpuMs : 0.0;
    std::fprintf(csv, "%zu,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%d,%.3f,%.4f\n",
                 i + 1, files[i].c_str(), width, height, gpuMs, fftMs, thrustMs,
                 cpuMs, speedup, stats.mean, stats.maxValue,
                 stats.edgePixelPercent, diff);

    ++processed;
    totalGpuMs += gpuMs;
    totalFftMs += fftMs;
    totalThrustMs += thrustMs;
    totalCpuMs += cpuMs;
    totalPixels += static_cast<unsigned long long>(width) *
                   static_cast<unsigned long long>(height);

    if (processed <= 5 || processed % 50 == 0) {
      std::printf("[%4zu/%4zu] %-24s %4dx%-4d  gpu %7.3f ms | fft %7.3f ms | "
                  "cpu %8.3f ms | x%.1f\n",
                  i + 1, files.size(), files[i].c_str(), width, height, gpuMs,
                  fftMs, cpuMs, speedup);
    }
  }

  std::fclose(csv);
  if (planR2C) CUFFT_CHECK(cufftDestroy(planR2C));
  if (planC2R) CUFFT_CHECK(cufftDestroy(planC2R));
  CUDA_CHECK(cudaEventDestroy(startEvent));
  CUDA_CHECK(cudaEventDestroy(stopEvent));

  // Aggregate histogram, a second CSV artifact for analysis.
  std::FILE *histogramFile = std::fopen("results/histogram.csv", "w");
  if (histogramFile) {
    std::fprintf(histogramFile, "intensity,pixel_count\n");
    for (int b = 0; b < 256; ++b) {
      std::fprintf(histogramFile, "%d,%llu\n", b, histogramAccum[b]);
    }
    std::fclose(histogramFile);
  }

  const double megaPixels = static_cast<double>(totalPixels) / 1.0e6;
  std::printf("----------------------------------------------------------\n");
  std::printf("Images processed        : %zu  (skipped %zu)\n", processed, failed);
  std::printf("Total pixels            : %.2f MPix\n", megaPixels);
  std::printf("GPU  NPP+kernels total  : %.3f ms\n", totalGpuMs);
  std::printf("GPU  cuFFT total        : %.3f ms\n", totalFftMs);
  std::printf("Thrust analytics total  : %.3f ms\n", totalThrustMs);
  if (processed > 0) {
    std::printf("Mean per image (GPU)    : %.3f ms\n",
                totalGpuMs / static_cast<double>(processed));
  }
  if (runCpu && processed > 0) {
    std::printf("CPU  reference total    : %.3f ms\n", totalCpuMs);
    std::printf("Mean per image (CPU)    : %.3f ms\n",
                totalCpuMs / static_cast<double>(processed));
    if (totalGpuMs > 0.0) {
      std::printf("Overall speedup         : %.2fx\n", totalCpuMs / totalGpuMs);
    }
    std::printf("Mean abs GPU-CPU diff   : %.4f intensity levels\n",
                totalDiff / static_cast<double>(processed));
  }
  if (totalGpuMs > 0.0) {
    std::printf("Throughput (GPU path)   : %.2f MPix/s\n",
                megaPixels / (totalGpuMs / 1000.0));
  }
  std::printf("Metrics CSV             : %s\n", csvPath.c_str());
  std::printf("Histogram CSV           : results/histogram.csv\n");
  std::printf("==========================================================\n");

  return (processed > 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
