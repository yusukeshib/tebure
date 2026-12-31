# Removing the motion blur of camera shake

How `--motion-blur repair` works, as of version 0.2.0.

## 1. Goal

Stabilization corrects where the picture is, but the blur that the shake left during each exposure stays. In a steady video it shows as smears in the direction of a movement that is no longer there.

The repair turns every frame into **what the smooth virtual camera would have exposed**.

| Blur | Treatment |
|---|---|
| From camera shake | removed |
| From intended camera movement, such as a pan | kept; added where the real camera happened to stand still |
| From the subject's own movement | kept |

Rules:

- The picture comes from the frame itself only. Neighbouring frames serve to measure movement and exposure time, never as a source of picture.
- Lost detail is not invented.
- No camera profile and no gyro data are needed.
- The output of `--motion-blur keep`, the default, is not affected.

## 2. Model

All light is linear. A frame *y* is the scene *x* averaged along the path of the real camera during the exposure:

    y = H x + noise       H: average along the path of the real camera
    target = W x          W: average along the path of the virtual camera

The path differs by position and row, since it includes rotation, the lens and the rolling shutter. H is therefore a blur that varies over the picture, not one convolution.

Only the difference of the two averages is added to the frame:

    output = y + (W x - H x)

Where both cameras move alike the difference is zero and the frame stays as it is.

## 3. Steps

1. Take the camera pose of each frame, the focal length and the readout time from the analysis for stabilization
2. Measure the exposure time (section 4)
3. Estimate the movement inside the exposure (section 5)
4. Build the path of every part of the picture (section 6)
5. Find things that move on their own (section 7)
6. Estimate the scene *x* (section 8)
7. Add the difference (section 9)
8. Warp the frame as usual

The repair works in the geometry of the source; the warp comes after it, once. The scene is estimated at a width of at most 1920 px, and the difference is added to the frame at full resolution.

## 4. Exposure time

Two neighbouring frames show one scene with different blurs. The length of the blurs depends on the exposure time, so the one that explains both frames best is chosen.

- Candidates: 0.10 to 0.90 of the frame interval in steps of 0.05
- Compared in blocks of 128x128 px, at 0.03 to 0.35 cycles per px
- For a scene whose power falls as 1/f², the likelihood does not need the scene:

      -log L = sum log(1 + K D) + n log sum(|A|² + |B|² - |h|² K / (1 + K D))
      D = |Ka|² + |Kb|²,  h = Ka* A + Kb* B

  A and B are the spectra of the two frames, Ka and Kb their blurs, K the signal to noise ratio, n the number of frequencies. The level of the noise is eliminated as well.
- The exposure rarely changes: a change costs 9.68, -log of a probability of once in 1000 frames to any of the 16 others. The best sequence for the whole shot is taken.
- The likelihood is too sure of itself. A factor found from the data (Godambe information) lowers its weight.
- Blocks of uniform light, such as blown-out areas, say nothing and are left out.
- Without evidence 0.5 is assumed.

## 5. Movement inside the exposure

One pose per frame is too coarse for the shape of a blur.

- A further rotation is added, a cubic B-spline with two knots per frame.
- It follows from the tracked points, whose places are means over the exposure, and from the likelihood of section 4.
- Its expected size is 10 px (standard deviation).
- It is found with L-BFGS; the GPU computes the likelihood and its slopes.
- Without evidence it is zero. No pair of frames across a cut is used.
- Only the blur uses it. The warp stays the same.

## 6. Paths

- For a grid of 32 px and 9 times in a frame interval: where is that which is seen here at that time, in the middle of the frame?
- One set for the real camera, one for the virtual camera.
- The grid behind them grows until it covers the whole source picture, however far a shake moves it.
- 4 to 29 samples stand for the light of an exposure, about 1.7 px apart.

## 7. Things that move on their own

- The neighbouring frames are laid on the frame by the camera movement, each with the blur of the other, and the movement left is followed (Lucas-Kanade).
- It counts only where it does explain the neighbours.
- It enters both H and W, so the blur of the thing itself drops out of the difference.
- At borders between movements and where the movement is unsure, the frame gets no weight and the repair fades out.

## 8. The scene

### 8.1 What is estimated

Blur destroys part of the scene, so many scenes explain one frame. Taking the single likeliest one paints everything undecided flat, which looks like a painting. The estimate is instead the **mean of all pictures that explain the frame** (posterior mean).

### 8.2 Assumptions

- **Natural pictures.** Differences between neighbouring pixels follow a mixture of five Gaussians, learned once from sharp video. Nothing is tuned per scene.

  | Standard deviation, 8-bit levels | 0.51 | 1.95 | 9.22 | 26.8 | 71.0 |
  |---|---|---|---|---|---|
  | Share | 0.131 | 0.159 | 0.276 | 0.341 | 0.093 |

- **Colour.** Three axes along which the differences are uncorrelated, with variances of 0.0008 : 0.0054 : 1.
- **Noise.** One size per axis, found from the frame itself, and equal steps for the eye at every brightness (gamma 2.2).
- **Light is never negative.**
- **Clipped pixels** only say "at least this bright".
- Pixels whose path leaves the picture have no weight.

### 8.3 Solution

Two rounds of:

1. With fixed weights, 15 steps of conjugate gradients towards

       (Hᵀ Λ H + Dᵀ V D) x = Hᵀ Λ y

   Λ is the inverse variance of the noise, D the differences to the neighbours, V their weights.
2. Between the rounds, new weights V = E[1/variance] and a new size of the noise from the scene and its uncertainty in diagonal approximation (variational Bayes, EM).

### 8.4 What convergence depends on

- Hᵀ has to be the transpose of H. Every pixel has its own path, so the pixels that read a place are looked for. A test keeps `<Hx, y>` and `<x, Hᵀy>` within 0.1%.
- The diagonal of the preconditioner uses the weights of the pixels that read a place, not that of the pixel at the place.
- Where a colour channel is held at zero, the step is solved exactly within the others.

## 9. Adding the difference

- The error of a frame is one of stored values and moves along as such:

      output = dec(enc(W x) + enc(y) - enc(H x))

- The result stays within the range of brightness found around the pixel in the frame.
- Below 0.7 px of wrong blur a frame stays as it is, from 1.4 px on the repair is complete, with a smooth transition between.
- Where the virtual camera blurs more than the real one, detail finer than the working size is reduced too.

## 10. Results

Blurred input and truth were made from sharp video and stills with the shake of real gyro recordings and a rolling shutter. The truth is the picture of the virtual camera. PSNR in dB, 90 frames each, measured on the last version before the release. A later fix, which makes the estimated movement more accurate, was checked on k1 (33.22) and k5 (34.06).

| Clip | Not repaired | Total variation (before 0.2.0) | 0.2.0 |
|---|---|---|---|
| k1 | 27.66 | 32.26 | 33.20 |
| k2 | 26.36 | 32.08 | 32.36 |
| k3 | 23.90 | 25.90 | 25.93 |
| k4 | 22.46 | 26.82 | 27.10 |
| k5 | 28.93 | 32.90 | 34.06 |
| k6 | 30.81 | 34.24 | 33.99 |
| px101 | | 30.77 | 30.75 |
| runcam | | 32.92 | 33.09 |
| a7s28 | | 29.67 | 29.81 |
| a7s70 | | 28.97 | 29.18 |
| px102 | | 29.57 | 29.81 |
| hero10hs | | 38.34 | 38.76 |
| hawkeye | | 32.95 | 32.94 |

- k1 to k6 count the whole picture, the others the scenery without moving things.
- The mixture of section 8.2 was learned from runcam, px102 and hero10hs, so these three are no independent check.
- Time for 90 frames of 1080p on an M1 Max: 25 s, against 19 s with total variation.
- A Tesla T4 on Linux gives nearly the same frames as a Mac (64.6 dB between them).

## 11. Limits

- Long blur still looks somewhat painted.
- Detail finer than the working size of 1920 px is not restored.
- Compression errors lie mostly at low frequencies, while the noise is taken as equal at all. This is probably why k6 loses.
- Below a height of about 288 px the exposure time cannot be measured.
- Exposure times outside 0.10 to 0.90 are not considered, and fast pans may get too short a one.
- Streaks can remain near things that move on their own.
- Depth counts only as far as the stabilization found it. Hidden parts of the scene are not modelled.
- Not verified: real 10-bit and HDR video, flickering light, GPUs on Windows.
- A GPU is required.

## 12. Constants chosen by hand

Not everything is derived or learned: the thresholds that decide what moves on its own (section 7), the 0.7 and 1.4 px of section 9, the expected 10 px of section 5, and the number of rounds and steps, a balance of speed and accuracy.

## 13. Source

| File | Role |
|---|---|
| `src/shutter.rs` | exposure time |
| `src/inner.rs`, `src/inner.wgsl` | likelihood of blurs, on the CPU and the GPU |
| `src/knots.rs` | movement inside the exposure |
| `src/warp.rs` (`Paths`) | paths |
| `src/follow.rs`, `src/track.wgsl` | following moving things |
| `src/blur.rs`, `src/blur.wgsl` | the scene and the difference |
| `src/colour.wgsl` | stored values and light |
