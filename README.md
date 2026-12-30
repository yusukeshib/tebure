# tebure

Video stabilization and lens correction without a camera profile, as a command
line tool for AI agents.

`tebure` estimates the lens, the rolling shutter, the camera motion and the
depth of the scene from the video itself. There is nothing to configure.

## Install

```sh
brew install yusukeshib/tap/tebure   # brings ffmpeg
cargo install tebure                 # needs ffmpeg and ffprobe on the PATH
```

Binaries for macOS and Linux (glibc 2.28 or later) are on the
[releases page](https://github.com/yusukeshib/tebure/releases).

## Use

```sh
tebure correct input.mov --output output.mov
```

In two steps, to look at the result first or to try several settings on one
analysis:

```sh
tebure analyze input.mov --output motion.json
tebure preview input.mov --motion motion.json --output sheet.png
tebure render  input.mov --motion motion.json --output output.mov
```

`preview` shows the result beside the source with the crop boundary drawn on it,
as a sheet of frames (`.png`) or a video (`.mp4`).

| Option | Effect |
|---|---|
| `--stabilize smooth\|lock\|off` | smooth the movement, hold still, or leave it |
| `--lens keep\|rectilinear` | keep the look of the lens, or straighten lines |
| `--motion-blur keep\|repair` | leave the blur of the shake in the frames, or repair it (needs a GPU) |
| `--smoothness`, `--lock-at` | smoothing time, or the moment to hold |
| `--max-crop`, `--border crop\|black`, `--zoom fixed\|dynamic` | how much picture to give up |
| `--start`, `--duration`, `--size`, `--codec`, `--encoder`, `--quality`, `--audio` | part and format of the output |
| `--focal-px`, `--readout-ms`, `--ignore-region` | tell what you know instead of estimating it |

## For agents

- `tebure --help` explains the steps, the result and the exit codes.
- One JSON result on stdout, also for errors; progress on stderr. `--report` also writes the
  values of every frame.
- Exit codes: 0 done, 2 wrong usage, 3 unreadable input, 4 no trustworthy result,
  5 output failed. Nothing is written unless the exit code is 0.
- Only the named files are written, and existing files only with `--overwrite`.
- The estimate is checked against the footage. Where it does not steady the
  picture, an estimate of the rotation alone takes over
  (`rotation_only_frames`). Where that fails too (`weak_frames`), the correction
  fades out; when that is most of the video, the exit code is 4.
- Size, frame times, bit depth, colour tags, metadata and audio are kept.

## Limits

- The blur of the shake stays in the frames unless you pass `--motion-blur repair`.
  That replaces it by the blur a steady camera would have recorded, so the blur of
  a pan and of moving things stays; a frame taken while the hand happened to stand
  still during a pan becomes softer. Very long blur is only partly repaired and
  can look painted, and there is no check of the result: compare before you keep
  it. It works at up to 1920 px, and detail finer than that is not restored. In
  pictures less than about 288 px high the exposure cannot be measured; half of
  the frame time is taken.
- The graphics processor (GPU) is used through Metal or Vulkan. Linux needs its
  driver and the Vulkan loader (`libvulkan.so.1`). `--motion-blur keep` corrects
  the frames on the GPU when there is one and on the CPU otherwise;
  `--motion-blur repair` does not run without a GPU.
- On Apple silicon, 8-bit 4:2:0 H.264 is written by the encoder in the chip: about
  ten times faster than x264, as good, and about 30 % larger. `--encoder software`
  or a `--quality` takes x264. HEVC and all other machines use x265 and x264.
- Violent shake, such as walking with a long lens at night, is reduced but not
  removed.
- Analysis takes about as long as the video on a fast computer: 23 s for 20 s of
  4K video (600 frames) on an M1 Max. It takes longer on a slower or busy one.
- Tried on real footage of one camera (Fujifilm X-Pro3, 8 bit). 10 bit and uneven
  frame times are covered by synthetic tests only; phone and HDR footage are not
  tried yet.
- Interlaced video, non-square pixels, RGB and alpha are refused.

How the repair works: [docs/motion-blur.md](docs/motion-blur.md).

## Release

Set `version` in `Cargo.toml` and merge to `main`. The release workflow builds
the binaries, publishes to crates.io, creates the tag and GitHub release, and
updates the Homebrew formula. Version `0.0.0` is never released. Running the
workflow by hand on an unreleasable version only builds the binaries.

## License

MIT or Apache-2.0, at your option.
