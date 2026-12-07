# Capstone submission text (paste into Coursera)

Replace the bracketed figures with the numbers from your own run before
submitting — they are in results/run_log.txt.

---

This capstone is a GPU batch image-processing and analysis pipeline built to
compare four different GPU programming approaches on the same data rather than
to optimise a single one.

Each image passes through: (A) a 5x5 box filter using the NPP library call
nppiFilterBoxBorder_8u_C1R; (B) two hand-written CUDA kernels, a Sobel
gradient-magnitude edge detector and a gamma-correction pass; (C) an independent
frequency-domain low-pass filter built with cuFFT, using a real-to-complex
transform, a spectral mask applied over the Hermitian half-spectrum, and a
complex-to-real inverse; and (D) device-side analytics with Thrust, producing a
256-bin histogram, mean, maximum and edge-pixel share via sort, vectorised
binary search and reduction. A single-threaded CPU implementation of stages A+B
runs alongside, so the reported speedup is measured and the GPU result is
cross-checked numerically against the CPU result.

All timings use CUDA events. Per-image metrics - GPU time, cuFFT time, Thrust
time, CPU time, speedup, image statistics and the mean absolute GPU-vs-CPU
difference - are written to results/metrics.csv, with an aggregate histogram in
results/histogram.csv and charts generated from both.

On [GPU NAME] the pipeline processed [N] images ([X] MPix): GPU path [A] ms
total, [B] ms mean per image, [C] MPix/s; CPU reference [D] ms mean per image,
a measured speedup of [E]x. Mean absolute difference between the GPU and CPU
edge maps was [F] intensity levels out of 255.

The most instructive result was not the speedup but the first image's timing:
[FIRST] ms against roughly [REST] ms for every image after it. That gap is
one-off CUDA context initialisation, and benchmarking a single image would have
suggested the GPU was slower than the CPU. The acceleration only exists at batch
scale. A second lesson came from pitched memory: NPP returns a row stride wider
than the image, and indexing by width instead of pitch produces a sheared result
- the first bug I had to find. The cuFFT path also required care, since masking
a real signal's half-spectrum has to preserve Hermitian symmetry or the inverse
transform returns nonsense.

Image I/O is a self-contained PGM reader/writer, so the project builds with only
the CUDA toolkit - no FreeImage or OpenCV. The Makefile embeds PTX so the binary
JIT-compiles for GPUs newer than the toolkit's own targets, which was necessary
in the lab environment.

Repository: [YOUR REPO URL]
Presentation: [YOUR VIDEO URL]
