# Presentation script — 7 minutes

Target length 5–10 minutes; this runs ~7 at a normal speaking pace. Record a
screen capture with voice: slides for sections 1–2 and 6, your editor and
terminal for 3–5.

Replace every `[FILL]` with the real number from your run — they are in
`results/run_log.txt` and `results/metrics.csv`.

---

## 1. What this is and why (0:00 – 0:45)

> This is my capstone for the GPU specialization. It's a batch image processing
> and analysis pipeline, and the reason I built it this way is that I wanted to
> compare approaches rather than just make one thing fast.
>
> The same images go through four different GPU paths: a tuned NPP library
> filter, two kernels I wrote myself, a frequency-domain filter using cuFFT, and
> device-side statistics using Thrust. And a CPU implementation runs alongside
> all of it, so the speedup I report is measured, not assumed.

## 2. Architecture (0:45 – 1:45)

> Each image follows this path.
>
> Stage A is a five-by-five box filter — a mean blur — done with NPP's
> `nppiFilterBoxBorder`. That's a library primitive, already tuned.
>
> Stage B is mine: a Sobel gradient-magnitude kernel for edge detection, then a
> gamma-correction kernel to shape the contrast. One thread per pixel, clamped
> borders.
>
> Stage C takes the same input down a different road — a real-to-complex FFT with
> cuFFT, a mask that zeroes everything outside a cutoff radius in the frequency
> domain, then the inverse transform. Both A and C suppress high frequencies, but
> one works locally and one works on the whole spectrum, so comparing them is
> interesting.
>
> Stage D is Thrust: a 256-bin histogram of the edge magnitudes, plus mean, max,
> and the share of pixels above the edge threshold. Sort, vectorised binary
> search, adjacent difference — no kernels written by hand.
>
> Everything is timed with CUDA events, and per-image metrics go to CSV.

## 3. The code (1:45 – 3:15)

Open `src/main.cu` and scroll to each point as you speak.

> The NPP call is a single line — mask size, anchor, border mode, and the library
> handles the rest.
>
> The Sobel kernel is the contrast to that: I compute the eight neighbours,
> apply the two three-by-three kernels, take the magnitude, and clamp to 255.
> Borders are clamped rather than skipped so output dimensions match input.
>
> One detail worth pointing out: device memory is allocated with
> `nppiMalloc_8u_C1`, which returns a *pitch* — the row stride in bytes, which is
> wider than the image for alignment. Every kernel indexes with pitch, not width.
> Mixing those two up is the classic way to get a sheared image, and it caught me
> out early on.
>
> The cuFFT section needs contiguous memory rather than pitched, so there's a
> conversion kernel either side. The spectrum is only `width/2 + 1` columns wide,
> because a real input's spectrum is Hermitian-symmetric — cuFFT stores half of it
> and infers the rest. My mask has to respect that symmetry, which is why the
> row index wraps around DC instead of being used directly.
>
> The Thrust section uses a functor rather than a device lambda, so the project
> builds without needing nvcc's `--extended-lambda` flag.
>
> And the CPU reference is a straight triple loop — deliberately honest, not
> crippled, just single-threaded.

## 4. Running it (3:15 – 4:30)

Switch to the terminal and run `./run.sh`.

> It builds, generates the dataset if there isn't one, then processes the batch.
>
> Here's the device banner — [FILL: GPU name], CUDA [FILL], NPP [FILL], cuFFT
> [FILL]. Then one line per image, and the summary.
>
> [FILL] images, [FILL] megapixels, GPU path [FILL] ms total, mean [FILL] ms per
> image, throughput [FILL] megapixels per second.

## 5. Results (4:30 – 6:00)

Show `results/chart_mean_time.png`, then `chart_time_per_image.png`, then
`chart_histogram.png`.

> Mean per-image time: CPU [FILL] milliseconds, GPU [FILL] milliseconds — a
> speedup of about [FILL] times on this workload and this image size.
>
> Two honest caveats. First, the CPU side is single-threaded; a multi-threaded CPU
> version would narrow the gap. Second — and this is the most interesting number
> in the whole run — look at the first image: [FILL] milliseconds, against
> [FILL] for everything after it. That's CUDA context initialisation, a one-off
> cost paid on the first device call. If I'd benchmarked a single image I'd have
> concluded the GPU was slower than the CPU. Batch size is what makes the
> acceleration real.
>
> The cuFFT path costs [FILL] milliseconds per image, [more/less] than the
> spatial path, which makes sense: two transforms and a pass over the spectrum
> against a single local stencil. The FFT approach earns its cost when you want
> precise control over which frequencies survive, not when you just want a blur.
>
> And the correctness check: mean absolute difference between the GPU and CPU
> edge maps is [FILL] intensity levels out of 255. Not zero, because NPP's
> rounding and my float arithmetic differ slightly, but close enough to say the
> two implementations agree.
>
> The histogram is the aggregate across all images — the spike at the low end is
> flat background, and the tail is the actual edges.

## 6. What I learned (6:00 – 6:45)

> Four things I'd take forward.
>
> Pitch versus width — the first bug, and the most instructive one.
>
> Measure before you claim. The first-image timing nearly fooled me, and the CPU
> reference is what turned "GPUs are fast" into a specific number with a caveat
> attached.
>
> Libraries first. The NPP box filter is one line and beats anything I'd write by
> hand; my own kernels earn their place only where no library primitive fits.
>
> And a practical one: the lab's toolkit was older than the GPU in it, so I build
> with embedded PTX and let the driver JIT-compile for the newer architecture.

## 7. Close (6:45 – 7:00)

> Code, logs, CSVs and charts are all in the repository, and `./run.sh`
> reproduces every number I've shown. Thanks for watching.

---

## Recording checklist

- [ ] Fill in every `[FILL]` from your own run first
- [ ] Zoom the editor font to ~16pt so code is legible in the recording
- [ ] Clear the terminal before the live run
- [ ] Test your microphone on a 10-second sample before the real take
- [ ] Keep it 5–10 minutes; going under five loses marks
- [ ] Upload unlisted to YouTube or shared-publicly on Drive, then put that link
      in the README and the submission
