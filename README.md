# GPU Specialization Capstone — Multi-Library Image Processing and Analysis

A GPU batch image-processing and analysis pipeline that deliberately exercises
**four different GPU programming approaches on the same data**, so their roles,
costs and results can be compared directly rather than asserted.

| Stage | What it does | How |
|---|---|---|
| **A. NPP** | 5×5 box (mean) filter, replicated border | `nppiFilterBoxBorder_8u_C1R` — tuned library primitive |
| **B. Custom kernels** | Sobel gradient magnitude, then gamma correction | hand-written CUDA kernels, one thread per pixel |
| **C. cuFFT** | frequency-domain low-pass filter | real-to-complex FFT → spectral mask → complex-to-real inverse |
| **D. Thrust** | 256-bin histogram, mean, max, edge-pixel share | STL-style parallel algorithms on the device |

A **CPU reference implementation** of stages A+B runs alongside, producing a
*measured* speedup and a numerical cross-check (mean absolute difference between
GPU and CPU results) rather than an assumed one.

## Quick start

```bash
make          # build -> bin/gpuCapstone
./run.sh      # prepare data if needed, run everything, write logs/CSV/charts
```

`run.sh` generates a 400-image dataset if `data/input/` is empty, so the pipeline
always has a batch to run.

## Why these four stages

The point of the project is comparison, not just throughput:

- **NPP vs custom kernel.** The box filter is a library call; the Sobel filter is
  hand-written. Both are stencil operations of similar shape, which makes the
  cost of hand-rolling a kernel visible.
- **Spatial vs spectral.** The box filter and the cuFFT low-pass both suppress
  high frequencies, but one works on a local neighbourhood and the other on the
  whole image's spectrum. Running both on the same input shows the difference in
  output and in cost — the FFT path carries plan setup and two transforms.
- **Thrust for analysis.** Edge detection produces an image; deciding whether the
  result is *useful* needs statistics. Thrust supplies sort, binary search and
  reduction so the histogram is computed on the device without writing kernels.
- **CPU reference.** Without it, "the GPU is fast" is a claim. With it, there is a
  number, and the mean-absolute-difference column shows the two paths agree.

## Outputs

| File | Contents |
|---|---|
| `results/run_log.txt` | full console log: device banner, per-image timings, summary |
| `results/metrics.csv` | per image: GPU, cuFFT, Thrust and CPU times, speedup, statistics, GPU-vs-CPU difference |
| `results/histogram.csv` | aggregate 256-bin edge-magnitude histogram |
| `results/chart_*.png` | time-per-image, mean-time and histogram charts |
| `data/output/*_edges.pgm` | stage A+B result (edge map) |
| `data/output/*_lowpass.pgm` | stage C result (spectral low-pass) |

## Usage

```
./bin/gpuCapstone [options]
  --input   <dir>  directory of 8-bit .pgm images  (default data/input)
  --output  <dir>  directory for results           (default data/output)
  --csv     <file> per-image metrics               (default results/metrics.csv)
  --mask    <n>    NPP box filter size, odd        (default 5)
  --gamma   <f>    gamma exponent                  (default 0.75)
  --cutoff  <f>    cuFFT low-pass cutoff, 0-1      (default 0.25)
  --threshold <n>  edge threshold for statistics   (default 32)
  --limit   <n>    process at most n images        (default 0 = all)
  --skip-cpu       skip the CPU reference path
```

Example — tighter spectral cutoff, larger blur, first 50 images only:

```bash
./bin/gpuCapstone --cutoff 0.10 --mask 9 --limit 50
```

## Data

```bash
# hundreds of small images
python3 tools/prepare_data.py --synth 400 --out data/input --size 128
# or tens of large ones
python3 tools/prepare_data.py --synth 24 --out data/input --size 2048
# or convert a real dataset (SIPI, MNIST, Creative Commons, lab samples)
python3 tools/prepare_data.py --from /path/to/images --out data/input --max-dim 2048
```

Image I/O is a small self-contained PGM reader/writer, so the project builds with
**nothing but the CUDA toolkit** — no FreeImage, no OpenCV.

## Layout

```
.
├── src/main.cu            pipeline: NPP, custom kernels, cuFFT, Thrust, CPU reference
├── src/pgm.h              dependency-free PGM reader/writer
├── tools/prepare_data.py  dataset generator / converter
├── tools/plot_results.py  turns the CSVs into charts
├── results/               logs, CSV metrics, charts  (proof of execution)
├── data/input, data/output
├── Makefile, run.sh, INSTALL
```

## Build notes

Requires the CUDA toolkit with NPP and cuFFT. Thrust is header-only and ships
with CUDA. `make CUDA_PATH=/opt/cuda` if the toolkit lives elsewhere;
`make GENCODE=` if an older `nvcc` rejects the architecture list. The default
gencode list embeds PTX, so the binary JIT-compiles for GPUs newer than the
toolkit's own targets.

## Relationship to earlier coursework

This capstone began from my CUDA at Scale project, which batch-processed images
with NPP and two custom kernels. That pipeline is stage A+B here. The capstone
adds the spectral path (cuFFT), device-side analytics (Thrust), the CPU reference
with a measured speedup and correctness cross-check, and CSV/chart reporting.
