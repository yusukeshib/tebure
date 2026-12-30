use clap::error::ErrorKind;
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde_json::{Value, json};
use std::cell::Cell;
use std::collections::VecDeque;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;
use std::sync::{Arc, mpsc};
use tebure::blur::{Colour, Frame, Repair};
use tebure::draw::{Painter, Picture};
use tebure::gpu::Gpu;
use tebure::inner::Judge;
use tebure::knots::{Inner, estimate};
use tebure::motion::{Hints, MotionFile, Source, VERSION, analyze};
use tebure::shutter::{Block, sequence};
use tebure::tone::{Search, Tone};
use tebure::video::{Codec, Format, Info, Rate, Reader, Sink, Span, Writer, probe};
use tebure::warp::{Motion, Options, Stabilize, Warp};

/// Video stabilization and lens correction without a camera profile.
///
/// Estimates lens, rolling shutter, camera motion and depth from the video
/// itself. Needs no settings. ffmpeg and ffprobe must be on the PATH.
#[derive(Parser)]
#[command(version, arg_required_else_help = true, after_help = GUIDE)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

const GUIDE: &str = "\
Examples:
  tebure correct in.mov -o out.mov

  Look before rendering, or try several settings on one analysis:
  tebure analyze in.mov -o motion.json
  tebure preview in.mov --motion motion.json -o sheet.png
  tebure render  in.mov --motion motion.json -o out.mov

  sheet.png shows 8 moments: the result on the left, the source with the crop
  boundary on the right. To judge the movement, write a .mp4 instead.

Time:
  `analyze` takes a few times the length of the video, `render` of 4K a few
  times more. Allow for that in time limits, or try --start and --duration first.

Result:
  One line of JSON on stdout, also for errors; progress on stderr.
  shots[].weak_frames       frames whose motion could not be estimated; the
                            correction fades out there and shake remains
  shots[].lens_reliable     whether --lens rectilinear is possible
  correction.strength_min   below 1: --max-crop limited the correction; raise it
                            to remove more slow movement
  correction.crop_percent   share of width and height given up

Exit codes:
  0  done
  2  wrong usage
  3  the input cannot be read
  4  no trustworthy result; nothing is written. Leave out parts where something
     covers the picture (--start, --duration, --ignore-region)
  5  the output could not be written";

#[derive(Subcommand)]
enum Command {
    /// Correct a video: analyze and render in one step
    #[command(
        after_help = "Example:\n  tebure correct in.mov -o out.mov\n\nSee `tebure --help` for the result and the exit codes."
    )]
    Correct {
        /// Video to read; it is never changed
        input: PathBuf,
        #[command(flatten)]
        part: Part,
        #[command(flatten)]
        hints: HintArgs,
        #[command(flatten)]
        look: Look,
        #[command(flatten)]
        blur: Blur,
        #[command(flatten)]
        encode: Encode,
        #[command(flatten)]
        out: Out,
    },
    /// Estimate lens and camera motion and save them as a motion file
    #[command(
        after_help = "Example:\n  tebure analyze in.mov -o motion.json\n\nSee `tebure --help` for the result and the exit codes."
    )]
    Analyze {
        /// Video to read; it is never changed
        input: PathBuf,
        #[command(flatten)]
        part: Part,
        #[command(flatten)]
        hints: HintArgs,
        #[command(flatten)]
        out: Out,
    },
    /// Correct a video with a motion file
    #[command(
        after_help = "Example:\n  tebure render in.mov --motion motion.json -o out.mov --smoothness 1\n\nSee `tebure --help` for the result and the exit codes."
    )]
    Render {
        /// Video to read; it is never changed
        input: PathBuf,
        /// Motion file from `analyze`
        #[arg(long)]
        motion: PathBuf,
        #[command(flatten)]
        look: Look,
        #[command(flatten)]
        blur: Blur,
        #[command(flatten)]
        encode: Encode,
        #[command(flatten)]
        out: Out,
    },
    /// Compare the result with the source: a sheet of frames (.png) or a video (.mp4)
    #[command(
        after_help = "Examples:\n  tebure preview in.mov --motion motion.json -o sheet.png\n  tebure preview in.mov --motion motion.json -o part.mp4 --start 5 --duration 10\n\nUse the same look options (--stabilize to --warp) as for `render`."
    )]
    Preview {
        /// Video to read; it is never changed
        input: PathBuf,
        /// Motion file from `analyze`
        #[arg(long)]
        motion: PathBuf,
        /// side-by-side: result on the left, source with the crop boundary on
        /// the right
        #[arg(long, value_enum, default_value = "side-by-side")]
        layout: Layout,
        /// Height of one picture [default: 720, .png: 360]
        #[arg(long, value_parser = clap::value_parser!(u32).range(64..=4320))]
        height: Option<u32>,
        #[command(flatten)]
        part: Part,
        #[command(flatten)]
        look: Look,
        #[command(flatten)]
        out: Out,
    },
}

#[derive(Args)]
struct Out {
    /// File to write; the extension selects the format
    #[arg(long, short)]
    output: PathBuf,
    /// Replace existing files
    #[arg(long)]
    overwrite: bool,
}

#[derive(Args)]
struct Part {
    /// Start in the input, seconds
    #[arg(long, value_parser = positive_or_zero)]
    start: Option<f64>,
    /// Length, seconds
    #[arg(long, value_parser = positive)]
    duration: Option<f64>,
}

#[derive(Args)]
struct HintArgs {
    /// Known focal length in input pixels, instead of estimating it
    #[arg(long, value_parser = positive)]
    focal_px: Option<f64>,
    /// Known sensor readout time in milliseconds (0: global shutter)
    #[arg(long, value_parser = positive_or_zero)]
    readout_ms: Option<f64>,
    /// Area without scenery, such as a logo or a windscreen, in input pixels
    #[arg(long, value_name = "X,Y,W,H", value_parser = region)]
    ignore_region: Vec<[f64; 4]>,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Mode {
    /// Smooth the camera movement
    Smooth,
    /// Hold the camera still
    Lock,
    /// Leave the movement as it is
    Off,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum LensLook {
    /// Keep the look of the lens
    Keep,
    /// Make straight lines straight
    Rectilinear,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Border {
    /// Never show black; weaken the correction where the crop is not enough
    Crop,
    /// Keep the full correction and leave uncovered areas black
    Black,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Zoom {
    /// One enlargement for each shot
    Fixed,
    /// Enlarge only while necessary
    Dynamic,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Method {
    /// Use depth where the camera moved, rotation only elsewhere
    Auto,
    /// Require depth
    Depth,
    /// Correct camera rotation only
    Rotation,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Layout {
    SideBySide,
    Source,
    Stabilized,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Audio {
    /// Copy every audio track unchanged
    Copy,
    None,
}

#[derive(Args)]
struct Look {
    /// What to do with the camera movement
    #[arg(long, value_enum, default_value = "smooth")]
    stabilize: Mode,
    /// What to do with the look of the lens
    #[arg(long, value_enum, default_value = "keep")]
    lens: LensLook,
    /// Smoothing time in seconds, with --stabilize smooth; larger is steadier
    /// but needs more crop [default: 0.5]
    #[arg(long, value_parser = positive)]
    smoothness: Option<f64>,
    /// Hold the picture of this time in the input, seconds, with --stabilize
    /// lock [default: the mean orientation]
    #[arg(long, value_parser = positive_or_zero)]
    lock_at: Option<f64>,
    /// Largest share of the width and height to give up, percent
    #[arg(long, default_value = "20", value_parser = percent)]
    max_crop: f64,
    /// What to do where the corrected picture leaves the source
    #[arg(long, value_enum, default_value = "crop")]
    border: Border,
    /// How the enlargement changes over time
    #[arg(long, value_enum, default_value = "fixed")]
    zoom: Zoom,
    /// Motion model
    #[arg(long, value_enum, default_value = "auto")]
    warp: Method,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum BlurLook {
    /// Leave the frames as they were exposed
    Keep,
    /// Replace the blur of the shake by that of the steady camera; the blur of
    /// a pan and of moving things stays. Needs a graphics processor and takes
    /// about a second per frame
    Repair,
}

#[derive(Args)]
struct Blur {
    /// What to do with the blur that the shake left in the frames
    #[arg(long, value_enum, default_value = "keep")]
    motion_blur: BlurLook,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Encoder {
    Auto,
    Software,
}

#[derive(Args)]
struct Encode {
    /// Video codec; prores needs .mov or .mkv
    #[arg(long, value_enum, default_value = "h264")]
    codec: Codec,
    /// What encodes h264: auto takes the encoder of Apple silicon, about ten
    /// times faster for files about 30 % larger; software takes x264
    #[arg(long, value_enum, default_value = "auto")]
    encoder: Encoder,
    /// CRF of the software encoder, which this selects; lower is better
    /// [default: 16 for h264, 18 for hevc]
    #[arg(long, value_parser = clap::value_parser!(u32).range(0..=51))]
    quality: Option<u32>,
    /// Sound of the output
    #[arg(long, value_enum, default_value = "copy")]
    audio: Audio,
    /// Output size [default: input size]
    #[arg(long, value_name = "WxH", value_parser = size)]
    size: Option<(usize, usize)>,
    /// Also write the result with values for every frame to this file
    #[arg(long)]
    report: Option<PathBuf>,
}

fn number(s: &str) -> Result<f64, String> {
    let x: f64 = s.parse().map_err(|_| "not a number".to_string())?;
    if x.is_finite() {
        Ok(x)
    } else {
        Err("not a finite number".into())
    }
}

fn positive(s: &str) -> Result<f64, String> {
    number(s).and_then(|x| {
        if x > 0.0 {
            Ok(x)
        } else {
            Err("must be above 0".into())
        }
    })
}

fn positive_or_zero(s: &str) -> Result<f64, String> {
    number(s).and_then(|x| {
        if x >= 0.0 {
            Ok(x)
        } else {
            Err("must not be negative".into())
        }
    })
}

fn percent(s: &str) -> Result<f64, String> {
    number(s).and_then(|x| {
        if (0.0..=75.0).contains(&x) {
            Ok(x)
        } else {
            Err("must be from 0 to 75".into())
        }
    })
}

fn region(s: &str) -> Result<[f64; 4], String> {
    let v = s
        .split(',')
        .map(positive_or_zero)
        .collect::<Result<Vec<_>, _>>()?;
    v.try_into().map_err(|_| "expected X,Y,W,H".into())
}

fn size(s: &str) -> Result<(usize, usize), String> {
    let (w, h) = s.split_once('x').ok_or("expected WxH")?;
    let side = |x: &str| match x.parse::<usize>() {
        Ok(n) if (16..=16384).contains(&n) && n % 2 == 0 => Ok(n),
        _ => Err("sides must be even numbers from 16 to 16384".to_string()),
    };
    Ok((side(w)?, side(h)?))
}

/// A failure after the arguments were accepted.
enum Fail {
    Input(String),
    Untrusted(String),
    Output(String),
}

impl Fail {
    fn parts(&self) -> (u8, &str, &str) {
        match self {
            Fail::Input(m) => (3, "unreadable_input", m),
            Fail::Untrusted(m) => (4, "no_trustworthy_result", m),
            Fail::Output(m) => (5, "output_failed", m),
        }
    }
}

type Res<T> = Result<T, Fail>;

/// Wrong usage: the reason on stderr and as JSON on stdout.
fn usage(message: impl std::fmt::Display) -> ! {
    eprintln!("error: {message}\n\nFor more information, try '--help'.");
    fail_usage(&message.to_string())
}

fn fail_usage(message: &str) -> ! {
    println!(
        "{}",
        json!({"error": {"kind": "wrong_usage", "message": message}})
    );
    std::process::exit(2)
}

fn arguments() -> Cli {
    Cli::try_parse().unwrap_or_else(|e| {
        // Also prints --help and --version, which are not errors.
        let _ = e.print();
        if e.exit_code() == 0 {
            std::process::exit(0);
        }
        if e.kind() == ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand {
            fail_usage("no command given");
        }
        // The reason without the usage lines that follow it.
        let text = e.render().to_string();
        let reason = text.split("\n\n").next().unwrap_or_default();
        let words: Vec<&str> = reason.split_whitespace().collect();
        fail_usage(words.join(" ").trim_start_matches("error: "))
    })
}

fn main() -> ExitCode {
    let result = match arguments().command {
        Command::Correct {
            input,
            part,
            hints,
            look,
            blur,
            encode,
            out,
        } => correct(&input, &part, &hints, &look, &blur, &encode, &out),
        Command::Analyze {
            input,
            part,
            hints,
            out,
        } => only_analyze(&input, &part, &hints, &out),
        Command::Render {
            input,
            motion,
            look,
            blur,
            encode,
            out,
        } => only_render(&input, &motion, &look, &blur, &encode, &out),
        Command::Preview {
            input,
            motion,
            layout,
            height,
            part,
            look,
            out,
        } => preview(&input, &motion, layout, height, &part, &look, &out),
    };
    match result {
        Ok(v) => {
            println!("{v}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            let (code, kind, message) = e.parts();
            eprintln!("error: {message}");
            println!("{}", json!({"error": {"kind": kind, "message": message}}));
            ExitCode::from(code)
        }
    }
}

/// Refuse unsafe or impossible output paths before any work.
fn check_paths(inputs: &[&Path], outputs: &[&Path], overwrite: bool) {
    let real = |p: &Path| {
        p.canonicalize().unwrap_or_else(|_| {
            let dir = match p.parent() {
                Some(d) if !d.as_os_str().is_empty() => d,
                _ => Path::new("."),
            };
            let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
            dir.join(p.file_name().unwrap_or_default())
        })
    };
    for (k, o) in outputs.iter().enumerate() {
        let name = o.display();
        if inputs.iter().any(|i| real(i) == real(o)) {
            usage(format!("{name} is an input file"));
        }
        if outputs[..k].iter().any(|p| real(p) == real(o)) {
            usage(format!("{name} is named twice"));
        }
        if o.is_dir() {
            usage(format!("{name} is a directory"));
        }
        if !real(o).parent().is_some_and(Path::is_dir) {
            usage(format!("the directory of {name} does not exist"));
        }
        if o.exists() && !overwrite {
            usage(format!("{name} exists; pass --overwrite to replace it"));
        }
    }
}

fn extension(p: &Path) -> String {
    p.extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase()
}

fn check_look(l: &Look) {
    let conflict = |m: &str| usage(m);
    if l.stabilize == Mode::Off && l.lens == LensLook::Keep {
        conflict("--stabilize off with --lens keep changes nothing");
    }
    if l.smoothness.is_some() && l.stabilize != Mode::Smooth {
        conflict("--smoothness needs --stabilize smooth");
    }
    if l.lock_at.is_some() && l.stabilize != Mode::Lock {
        conflict("--lock-at needs --stabilize lock");
    }
}

/// The graphics processor. Only the repair cannot do without; missing it is
/// known before any work.
fn check_blur(b: &Blur, l: &Look) -> Option<Rc<Gpu>> {
    let repair = b.motion_blur == BlurLook::Repair;
    if repair && l.stabilize == Mode::Off {
        usage("--motion-blur repair needs --stabilize smooth or lock");
    }
    match Gpu::new() {
        Err(e) if repair => usage(format!("--motion-blur repair: {e}")),
        g => g.ok().map(Rc::new),
    }
}

fn check_encode(e: &Encode, out: &Path) {
    let ext = extension(out);
    let ok = match e.codec {
        Codec::Prores => matches!(ext.as_str(), "mov" | "mkv"),
        _ => matches!(ext.as_str(), "mp4" | "mov" | "mkv"),
    };
    if !ok {
        usage(format!(
            "cannot write {:?} to .{ext}; use .mov or .mkv{}",
            e.codec,
            if e.codec == Codec::Prores {
                ""
            } else {
                " or .mp4"
            }
        ));
    }
    if e.codec == Codec::Prores && e.quality.is_some() {
        usage("--quality does not apply to prores");
    }
}

/// A file that appears under its name only when it is complete.
struct Pending {
    temp: PathBuf,
    path: PathBuf,
}

impl Pending {
    fn new(path: &Path) -> Self {
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        let temp = path.with_file_name(format!(
            ".{name}.tebure-{}.{}",
            std::process::id(),
            extension(path)
        ));
        Pending {
            temp,
            path: path.into(),
        }
    }

    fn keep(self) -> Res<()> {
        std::fs::rename(&self.temp, &self.path)
            .map_err(|e| Fail::Output(format!("cannot write {}: {e}", self.path.display())))
    }

    fn json(path: &Path, v: &impl serde::Serialize) -> Res<()> {
        let p = Pending::new(path);
        let text = serde_json::to_vec(v).map_err(|e| Fail::Output(e.to_string()))?;
        std::fs::write(&p.temp, text)
            .map_err(|e| Fail::Output(format!("cannot write {}: {e}", path.display())))?;
        p.keep()
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.temp);
    }
}

fn progress() -> impl Fn(&str, usize, usize) {
    let last = Cell::new(std::time::Instant::now());
    move |what: &str, done: usize, all: usize| {
        if last.get().elapsed().as_secs() >= 5 || (all > 0 && done == all) {
            last.set(std::time::Instant::now());
            match all {
                0 => eprintln!("{what}: {done}"),
                _ => eprintln!("{what}: {done}/{all}"),
            }
        }
    }
}

fn read_info(input: &Path) -> Res<Info> {
    std::fs::File::open(input)
        .map_err(|e| Fail::Input(format!("cannot open {}: {e}", input.display())))?;
    probe(input).map_err(Fail::Input)
}

fn run_analysis(input: &Path, info: &Info, part: &Part, h: &HintArgs) -> Res<MotionFile> {
    let hints = Hints {
        focal: h.focal_px,
        readout: h.readout_ms.map(|x| x / 1000.0),
        ignore: h.ignore_region.clone(),
    };
    let span = Span {
        start: part.start,
        duration: part.duration,
    };
    let m = analyze(input, info, span, &hints, &progress()).map_err(Fail::Input)?;
    let good = m.supported();
    if good < 0.5 {
        return Err(Fail::Untrusted(format!(
            "the camera motion could be estimated for only {:.0}% of the frames; leave out \
             parts where something covers the picture (--start, --duration, --ignore-region)",
            100.0 * good
        )));
    }
    Ok(m)
}

fn read_motion(path: &Path, input: &Path, info: &Info) -> Res<MotionFile> {
    let name = path.display();
    let text = std::fs::read(path).map_err(|e| Fail::Input(format!("cannot read {name}: {e}")))?;
    let v: Value = serde_json::from_slice(&text)
        .map_err(|e| Fail::Input(format!("{name} is not a motion file: {e}")))?;
    if v["tebure_motion"] != VERSION {
        return Err(Fail::Input(format!(
            "{name} is not a motion file of this version of tebure; run `tebure analyze` again"
        )));
    }
    let m: MotionFile = serde_json::from_value(v)
        .map_err(|e| Fail::Input(format!("{name} is not a motion file: {e}")))?;
    if m.source != Source::of(input, info).map_err(Fail::Input)? {
        return Err(Fail::Input(format!(
            "{name} was made from a different video than {}",
            input.display()
        )));
    }
    Ok(m)
}

/// Lens and motion estimates in input pixels and milliseconds.
fn estimates(m: &MotionFile, info: &Info) -> Value {
    let shots: Vec<Value> = m
        .shots
        .iter()
        .map(|s| {
            let mut v = json!({
                "start_seconds": m.times[s.first] + m.span.start.unwrap_or(0.0),
                "frames": s.frames,
                "corrected": s.motion.is_some(),
            });
            if let Some(q) = &s.motion {
                let k = info.width as f64 / q.width as f64;
                let weak = q.support.iter().filter(|&&x| x < 0.5).count();
                v["weak_frames"] = weak.into();
                v["rotation_only_frames"] = q
                    .turns
                    .as_ref()
                    .map_or(0, |t| t.share.iter().filter(|&&x| x > 0.5).count())
                    .into();
                v["focal_px"] = round(q.lens.f * k).into();
                v["lens_reliable"] = s.lens_known.into();
                v["readout_ms"] = round(q.readout / q.fps * 1000.0).into();
                v["depth"] = q.points.iter().any(|p| p.rho > 0.0).into();
            }
            v
        })
        .collect();
    shots.into()
}

fn round(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

struct Plan {
    /// One entry per shot; `None` passes the frames through.
    warps: Vec<Option<Warp>>,
}

fn plan(m: &MotionFile, info: &Info, l: &Look, canvas: (usize, usize)) -> Res<Plan> {
    let lock = l.lock_at.map(|t| {
        let t = t - m.span.start.unwrap_or(0.0);
        let near = |a: &f64, b: &f64| (a - t).abs().total_cmp(&(b - t).abs());
        let i = m.times.iter().enumerate().min_by(|a, b| near(a.1, b.1));
        i.map_or(0, |x| x.0)
    });
    let mut warps = Vec::new();
    for s in &m.shots {
        let Some(q) = &s.motion else {
            warps.push(None);
            continue;
        };
        if l.lens == LensLook::Rectilinear && !s.lens_known {
            return Err(Fail::Untrusted(
                "the footage does not show the lens well enough for --lens rectilinear; \
                 if you know the focal length, pass --focal-px"
                    .into(),
            ));
        }
        if l.warp == Method::Depth && q.points.iter().all(|p| p.rho == 0.0) {
            return Err(Fail::Untrusted(
                "--warp depth: the camera only rotated, so there is no depth".into(),
            ));
        }
        let o = Options {
            stabilize: match l.stabilize {
                Mode::Smooth => Stabilize::Smooth(l.smoothness.unwrap_or(0.5)),
                Mode::Lock => Stabilize::Lock(lock.and_then(|i| i.checked_sub(s.first))),
                Mode::Off => Stabilize::Off,
            },
            rectilinear: l.lens == LensLook::Rectilinear,
            max_zoom: 1.0 / (1.0 - l.max_crop / 100.0),
            black: l.border == Border::Black,
            dynamic: l.zoom == Zoom::Dynamic,
            rotation: l.warp == Method::Rotation,
            area: (
                canvas.0 as f64 * q.width as f64 / info.width as f64,
                canvas.1 as f64 * q.height as f64 / info.height as f64,
            ),
        };
        warps.push(Some(Warp::new(q.clone(), &o).map_err(|z| {
            Fail::Untrusted(format!(
                "without black edges this needs --max-crop {:.0} or more (it is {}); \
                 --border black also works",
                (100.0 * (1.0 - 1.0 / z)).ceil(),
                l.max_crop
            ))
        })?));
    }
    Ok(Plan { warps })
}

impl Plan {
    /// Shot and frame within it.
    fn at<'a>(&'a self, m: &MotionFile, i: usize) -> (Option<&'a Warp>, usize) {
        let k = m.shots.partition_point(|s| s.first <= i) - 1;
        (self.warps[k].as_ref(), i - m.shots[k].first)
    }

    fn summary(&self) -> Value {
        let all = || self.warps.iter().flatten();
        let fold = |v: Vec<f64>, f: fn(f64, f64) -> f64| v.into_iter().reduce(f).unwrap_or(1.0);
        let zoom = fold(all().flat_map(|w| w.zoom.clone()).collect(), f64::max);
        let strength: Vec<f64> = all().flat_map(|w| w.strength.clone()).collect();
        let mean = strength.iter().sum::<f64>() / strength.len().max(1) as f64;
        json!({
            "crop_percent": round(100.0 * (1.0 - 1.0 / zoom)),
            // Below 1 where --max-crop limited the correction.
            "strength_min": round(fold(strength, f64::min)),
            "strength_mean": round(mean),
        })
    }

    fn frames(&self, m: &MotionFile) -> Value {
        let rows: Vec<Value> = (0..m.times.len())
            .map(|i| {
                let (w, k) = self.at(m, i);
                let support = m.shots[m.shots.partition_point(|s| s.first <= i) - 1]
                    .motion
                    .as_ref()
                    .map_or(0.0, |q| q.support[k]);
                json!({
                    "seconds": m.times[i] + m.span.start.unwrap_or(0.0),
                    "support": round(support),
                    "strength": round(w.map_or(0.0, |w| w.strength[k])),
                    "zoom": w.map_or(1.0, |w| w.zoom[k]),
                })
            })
            .collect();
        rows.into()
    }
}

/// Largest area of the output's shape inside the input.
fn canvas(info: &Info, size: Option<(usize, usize)>) -> (usize, usize) {
    let Some((w, h)) = size else {
        return (info.width, info.height);
    };
    let k = (info.width as f64 / w as f64).min(info.height as f64 / h as f64);
    let side = |x: usize, max: usize| {
        let n = (x as f64 * k).round() as usize;
        if n >= max { max } else { (n & !1).max(2) }
    };
    (side(w, info.width), side(h, info.height))
}

fn sink<'a>(input: &'a Path, info: &'a Info, e: &Encode, span: Span) -> Sink<'a> {
    let canvas = canvas(info, e.size);
    Sink {
        info,
        format: &info.format,
        size: canvas,
        scale: e.size.filter(|s| *s != canvas),
        codec: e.codec,
        rate: match e.codec {
            Codec::H264 => Rate::Crf(e.quality.unwrap_or(16)),
            Codec::Hevc => Rate::Crf(e.quality.unwrap_or(18)),
            Codec::Prores => Rate::Fixed,
        },
        audio: e.audio == Audio::Copy,
        source: input,
        span,
    }
}

fn full_range(info: &Info) -> bool {
    info.range.as_deref() == Some("pc") || info.format.name.starts_with("yuvj")
}

/// Frames waiting between two threads.
const WAITING: usize = 3;

/// Reads frames, and on wish works out the movement during them, in threads of
/// their own. They end when the receiver is gone.
fn ahead<'a>(
    sc: &'a std::thread::Scope<'a, '_>,
    mut r: Reader,
    m: &'a MotionFile,
    plan: &'a Plan,
    // Further rotation of every frame, as far as it is known.
    inner: Option<&'a [Option<Inner>]>,
    // The frames whose movement is of interest.
    parts: &'a [Range<usize>],
) -> mpsc::Receiver<Result<Frame, String>> {
    let (send, read) = mpsc::sync_channel(WAITING);
    sc.spawn(move || {
        while let Some(f) = r.frame().transpose()
            && send.send(f).is_ok()
        {}
    });
    let (send, ready) = mpsc::sync_channel(WAITING);
    sc.spawn(move || {
        for (i, f) in read.iter().enumerate() {
            let paths = || {
                let (warp, k) = plan.at(m, i);
                let mut paths = warp?.paths(k);
                let shot = m.shots.partition_point(|s| s.first <= i) - 1;
                if let (Some(Some(r)), Some(q)) = (inner?.get(i), &m.shots[shot].motion) {
                    r.correct(&mut paths, q);
                }
                Some(Arc::new(paths))
            };
            let f = f.map(|bytes| Frame {
                bytes,
                paths: parts.iter().any(|p| p.contains(&i)).then(paths).flatten(),
            });
            if send.send(f).is_err() {
                break;
            }
        }
    });
    ready
}

/// The shots with known movement.
fn moving(m: &MotionFile) -> impl Iterator<Item = Range<usize>> {
    let known = m.shots.iter().filter(|s| s.motion.is_some());
    known.map(|s| s.first..s.first + s.frames)
}

/// The meaning of a video read as plain 8 bit of a size.
fn as_yuv(colour: &Colour, info: &Info, size: (usize, usize)) -> Colour {
    let name = if full_range(info) {
        "yuvj420p"
    } else {
        "yuv420p"
    };
    colour.stored_as(&Format::holding(name).unwrap(), size)
}

/// Places in the video where its tone curve is measured, the most frames at each
/// and the frames used of them.
const PLACES: usize = 10;
const LONG: usize = 24;
const USED: usize = 5;

/// Places spread evenly over the frames with known movement.
fn places(m: &MotionFile) -> Vec<Range<usize>> {
    let all: usize = moving(m).map(|s| s.len()).sum();
    let count = PLACES.min(all / 4);
    let place = |k: usize| {
        let (from, to) = (k * all / count, (k + 1) * all / count);
        let long = (to - from).min(LONG);
        let mut first = from + (to - from - long) / 2;
        for s in moving(m) {
            if first < s.len() {
                return s.start + first..(s.start + first + long).min(s.end);
            }
            first -= s.len();
        }
        0..0
    };
    (0..count).map(place).filter(|p| !p.is_empty()).collect()
}

/// The tone curve of the camera, if the video shows it.
fn tone(
    input: &Path,
    info: &Info,
    m: &MotionFile,
    plan: &Plan,
    gpu: Rc<Gpu>,
    colour: &Colour,
    q: &Motion,
) -> Res<Option<Tone>> {
    let colour = as_yuv(colour, info, (q.width, q.height));
    let places = places(m);
    let block = |i: usize| {
        let k = places.iter().position(|p| p.contains(&i))?;
        let step = (places[k].len() / USED).max(1);
        ((i - places[k].start) % step == step / 2).then_some(k)
    };
    // Neighbouring places of one shot are measured together.
    let mut parts: Vec<Range<usize>> = Vec::new();
    for p in &places {
        match parts.last_mut() {
            Some(l) if l.end == p.start && !m.shots.iter().any(|s| s.first == p.start) => {
                l.end = p.end;
            }
            _ => parts.push(p.clone()),
        }
    }
    let mut kept = Vec::new();
    let keep = |i: usize, f: &Frame| {
        if let (Some(k), Some(p)) = (block(i), &f.paths) {
            kept.push((i, k, f.bytes.clone(), p.clone()));
        }
    };
    let (exposure, inner) = exposures(input, m, plan, gpu, &colour, q, &parts, keep)?;
    let mut search = Search::default();
    for (i, k, bytes, paths) in kept {
        let mut paths = Arc::unwrap_or_clone(paths);
        let shot = &m.shots[m.shots.partition_point(|s| s.first <= i) - 1];
        if let (Some(r), Some(q)) = (&inner[i], &shot.motion) {
            r.correct(&mut paths, q);
        }
        search.add(k, &colour.picture(&bytes), &paths, exposure[i]);
    }
    Ok(search.find())
}

/// Frames whose movement is worked out at once, and those before and after them
/// that take part.
const SPAN: usize = 60;
const OVER: usize = 8;

/// Exposure of every frame as a share of the frame time, and the rotation of the
/// camera on top of its pose.
#[allow(clippy::too_many_arguments)]
fn exposures(
    input: &Path,
    m: &MotionFile,
    plan: &Plan,
    gpu: Rc<Gpu>,
    // Meaning of the frames as they are read here.
    colour: &Colour,
    q: &Motion,
    // Frames to work out, each part within a shot.
    parts: &[Range<usize>],
    mut seen: impl FnMut(usize, &Frame),
) -> Res<(Vec<f64>, Vec<Option<Inner>>)> {
    let (format, size) = (&colour.format, colour.size);
    // Of its own, as these frames are smaller than those to repair.
    let judge = Judge::new(gpu.clone());
    let mut repair = Repair::new(gpu, (q.width, q.height), colour.clone());
    let r = Reader::open(input, m.span, size, true, format).map_err(Fail::Input)?;
    let say = progress();
    let n = m.times.len();
    let mut exposure = vec![0.0; n];
    let mut inner = vec![None; n];
    std::thread::scope(|sc| {
        let frames = ahead(sc, r, m, plan, Some(&[]), parts);
        let mut costs = vec![None; n];
        let mut blocks: Vec<Option<Vec<Block>>> = (0..n).map(|_| None).collect();
        let mut paths = vec![None; n];
        let mut last: Option<Frame> = None;
        // Frames of the part that are worked out.
        let mut done = 0;
        let last_one = parts.last().map_or(0, |p| p.end);
        for (i, f) in frames.iter().take(last_one).enumerate() {
            let f = f.map_err(Fail::Input)?;
            say("measured frames", i + 1, last_one);
            let Some(&Range { start, end }) = parts.iter().find(|p| p.contains(&i)) else {
                continue;
            };
            let shot = &m.shots[m.shots.partition_point(|s| s.first <= i) - 1];
            done = done.max(start);
            if let (Some(_), Some(l), true) = (&f.paths, &last, i > start) {
                blocks[i] = repair.compare(i, [l, &f], &judge).map_err(Fail::Output)?;
                let of = |v: &Vec<Block>| v.iter().map(|b| b.costs).collect::<Vec<_>>();
                costs[i] = blocks[i].as_ref().map(of);
            }
            paths[i] = f.paths.clone();
            seen(i, &f);
            last = Some(f);
            if i + 1 == end || i + 1 == done + SPAN + OVER {
                let to = if i + 1 == end { end } else { done + SPAN };
                let from = done.saturating_sub(OVER).max(start);
                let e = sequence(&costs[start..=i]);
                exposure[done..to].copy_from_slice(&e[done - start..to - start]);
                if let Some(q) = &shot.motion {
                    let (e, k) = (&e[from - start..], from - shot.first);
                    let r = estimate(&blocks[from..=i], &paths[from..=i], e, q, k, &judge);
                    let r = r.map_err(Fail::Output)?;
                    let r = r.into_iter().skip(done - from).map(Some);
                    inner[done..to].iter_mut().zip(r).for_each(|(o, r)| *o = r);
                }
                done = to;
                let old = done.saturating_sub(OVER);
                blocks[..old].iter_mut().for_each(|b| *b = None);
                paths[..old].iter_mut().for_each(|p| *p = None);
            }
        }
        Ok(())
    })?;
    Ok((exposure, inner))
}

#[allow(clippy::too_many_arguments)]
fn render(
    input: &Path,
    info: &Info,
    m: &MotionFile,
    look: &Look,
    blur: &Blur,
    gpu: Option<Rc<Gpu>>,
    (e, rate): (&Encode, Rate),
    out: &Out,
) -> Res<Value> {
    let mut sink = sink(input, info, e, m.span);
    sink.rate = rate;
    let plan = plan(m, info, look, sink.size)?;
    let file = Pending::new(&out.output);
    let size = (info.width, info.height);
    let full = full_range(info);
    let (mut exposure, mut inner) = (Vec::new(), Vec::new());
    let mut repair = None;
    let mut curve = Tone::default();
    let mut painter = Painter::new(gpu.clone());
    if let Some(gpu) = gpu
        && blur.motion_blur == BlurLook::Repair
        && let Some(q) = m.shots.iter().find_map(|s| s.motion.as_ref())
    {
        let mut colour = Colour::of(info, full);
        if colour.free()
            && let Some(t) = tone(input, info, m, &plan, gpu.clone(), &colour, q)?
        {
            curve = t.clone();
            colour = colour.with_tone(t);
        }
        let small = as_yuv(&colour, info, (q.width.div_ceil(2), q.height.div_ceil(2)));
        let all: Vec<_> = moving(m).collect();
        (exposure, inner) = exposures(input, m, &plan, gpu.clone(), &small, q, &all, |_, _| {})?;
        repair = Some(Repair::new(gpu, (q.width, q.height), colour));
    }
    let r = Reader::open(input, m.span, size, false, &info.format).map_err(Fail::Input)?;
    let mut w = sink.create(&file.temp, &m.times).map_err(Fail::Output)?;
    let say = progress();
    let n = m.times.len();
    let (mut i, mut repaired) = (0, 0);
    let whole = 0..n;
    let whole = std::slice::from_ref(&whole);
    let w = std::thread::scope(|sc| {
        let frames = ahead(sc, r, m, &plan, repair.is_some().then_some(&*inner), whole);
        let (send, drawn) = mpsc::sync_channel::<Vec<u8>>(WAITING);
        let writer = sc.spawn(move || {
            for f in drawn {
                w.write(&f)?;
            }
            Ok(w)
        });
        // The frame before, frame `i` and the two after it, as far as there are.
        let mut near: VecDeque<Frame> = VecDeque::new();
        loop {
            let at = (i > 0) as usize;
            while near.len() < at + 3
                && let Ok(f) = frames.recv()
            {
                near.push_back(f.map_err(Fail::Input)?);
            }
            if near.len() == at {
                break;
            }
            if i == n {
                return Err(Fail::Input(
                    "the video has more frames than were analyzed".into(),
                ));
            }
            let (warp, k) = plan.at(m, i);
            let mut better = None;
            if let Some(q) = &mut repair {
                // The next frame is measured while this one is worked out.
                for j in i..(i + 2).min(n) {
                    let ((Some(w), k), at) = (plan.at(m, j), at + j - i) else {
                        continue;
                    };
                    let frames = [
                        (k > 0).then(|| near.get(at - 1)).flatten(),
                        near.get(at),
                        near.get(at + 1).filter(|_| k + 1 < w.frames()),
                    ];
                    let e = [j.saturating_sub(1), j, (j + 1).min(n - 1)].map(|j| exposure[j]);
                    q.measure(w, j, k, frames, e).map_err(Fail::Output)?;
                }
                better = q.frame(i).map_err(Fail::Output)?;
                repaired += better.is_some() as usize;
            }
            let f = &near[at];
            let picture = match &better {
                Some(v) => Picture::Ready(v),
                None => Picture::Bytes(&f.bytes),
            };
            match warp {
                Some(w) => painter
                    .start(w, k, picture, &info.format, full, size, sink.size)
                    .map_err(Fail::Output)?,
                None => painter.pass(cut_out(&f.bytes, &info.format, size, sink.size)),
            }
            // One frame stays on the way.
            if painter.waiting() > 1 && send.send(painter.finish().map_err(Fail::Output)?).is_err()
            {
                // The writer has failed and tells why.
                break;
            }
            if i > 0 {
                near.pop_front();
            }
            i += 1;
            say("rendered frames", i, n);
        }
        while painter.waiting() > 0 && send.send(painter.finish().map_err(Fail::Output)?).is_ok() {}
        drop(send);
        let w = writer.join().unwrap().map_err(Fail::Output)?;
        if i != n {
            return Err(Fail::Input(format!(
                "read {i} frames but {n} were analyzed"
            )));
        }
        Ok(w)
    })?;
    w.finish().map_err(Fail::Output)?;
    let (ow, oh) = e.size.unwrap_or(size);
    let mut notes = Vec::new();
    if info.dolby_vision {
        notes.push(
            "Dolby Vision metadata was dropped; the base picture and its colour tags are kept",
        );
    }
    let mut v = json!({
        "output": out.output,
        "frames": n,
        "width": ow,
        "height": oh,
        "codec": e.codec,
        "encoder": sink.encoder(),
        "pixel_format": sink.stored(),
        "audio_tracks": if sink.audio { info.audio } else { 0 },
        "correction": plan.summary(),
        "shots": estimates(m, info),
        "notes": notes,
    });
    if repair.is_some() {
        v["motion_blur"] = json!({
            "repaired_frames": repaired,
            // Share of the frame time.
            "exposure_mean": round(exposure.iter().sum::<f64>() / n.max(1) as f64),
        });
    }
    if let Some(p) = &e.report {
        v["report"] = json!(p);
        let mut full = v.clone();
        full["frame_values"] = plan.frames(m);
        if repair.is_some() {
            // Light at every tenth of the stored values.
            let light = (0..=10).map(|k| round(curve.light(k as f32 / 10.0) as f64));
            full["motion_blur"]["tone_curve"] = light.collect();
        }
        for (i, e) in exposure.iter().enumerate() {
            full["frame_values"][i]["exposure"] = round(*e).into();
        }
        Pending::json(p, &full)?;
    }
    file.keep()?;
    Ok(v)
}

/// The centre of a frame, unchanged.
fn cut_out(f: &[u8], format: &Format, (w, h): (usize, usize), canvas: (usize, usize)) -> Vec<u8> {
    if canvas == (w, h) {
        return f.to_vec();
    }
    let b = format.bytes();
    let mut out = Vec::with_capacity(format.size(canvas.0, canvas.1));
    let mut at = 0;
    for ((w, h), (cw, ch)) in format
        .planes(w, h)
        .into_iter()
        .zip(format.planes(canvas.0, canvas.1))
    {
        let (x, y) = ((w - cw) / 2, (h - ch) / 2);
        for r in y..y + ch {
            let s = at + (r * w + x) * b;
            out.extend_from_slice(&f[s..s + cw * b]);
        }
        at += w * h * b;
    }
    out
}

fn correct(
    input: &Path,
    part: &Part,
    hints: &HintArgs,
    look: &Look,
    blur: &Blur,
    e: &Encode,
    out: &Out,
) -> Res<Value> {
    check_look(look);
    check_encode(e, &out.output);
    let mut outs = vec![out.output.as_path()];
    outs.extend(e.report.as_deref());
    check_paths(&[input], &outs, out.overwrite);
    let gpu = check_blur(blur, look);
    let info = read_info(input)?;
    let rate = trial(input, &info, e, out)?;
    let m = run_analysis(input, &info, part, hints)?;
    render(input, &info, &m, look, blur, gpu, (e, rate), out)
}

/// Finds out before the long work whether and how the output can be written.
fn trial(input: &Path, info: &Info, e: &Encode, out: &Out) -> Res<Rate> {
    let file = Pending::new(&out.output);
    let mut sink = sink(input, info, e, Span::default());
    let software = sink.rate;
    if e.encoder == Encoder::Auto && e.quality.is_none() && sink.suits_hardware() {
        sink.rate = Rate::Hardware;
        if sink.check(&file.temp).is_ok() {
            return Ok(sink.rate);
        }
        sink.rate = software;
    }
    sink.check(&file.temp).map_err(Fail::Output)?;
    Ok(software)
}

fn only_analyze(input: &Path, part: &Part, hints: &HintArgs, out: &Out) -> Res<Value> {
    if extension(&out.output) != "json" {
        usage("the motion file must end in .json");
    }
    check_paths(&[input], &[&out.output], out.overwrite);
    let info = read_info(input)?;
    let m = run_analysis(input, &info, part, hints)?;
    Pending::json(&out.output, &m)?;
    Ok(json!({
        "output": out.output,
        "frames": m.times.len(),
        "shots": estimates(&m, &info),
    }))
}

fn only_render(
    input: &Path,
    motion: &Path,
    look: &Look,
    blur: &Blur,
    e: &Encode,
    out: &Out,
) -> Res<Value> {
    check_look(look);
    check_encode(e, &out.output);
    let mut outs = vec![out.output.as_path()];
    outs.extend(e.report.as_deref());
    check_paths(&[input, motion], &outs, out.overwrite);
    let info = read_info(input)?;
    let gpu = check_blur(blur, look);
    let m = read_motion(motion, input, &info)?;
    let rate = trial(input, &info, e, out)?;
    render(input, &info, &m, look, blur, gpu, (e, rate), out)
}

/// Frames in the sheet of a .png preview.
const SHEET: usize = 8;

fn preview(
    input: &Path,
    motion: &Path,
    layout: Layout,
    height: Option<u32>,
    part: &Part,
    look: &Look,
    out: &Out,
) -> Res<Value> {
    check_look(look);
    let sheet = match extension(&out.output).as_str() {
        "png" => true,
        "mp4" => false,
        e => usage(format!("cannot write a preview to .{e}; use .mp4 or .png")),
    };
    check_paths(&[input, motion], &[&out.output], out.overwrite);
    let info = read_info(input)?;
    let m = read_motion(motion, input, &info)?;
    let plan = plan(&m, &info, look, (info.width, info.height))?;
    // Frames of the requested part, in input time.
    let base = m.span.start.unwrap_or(0.0);
    let from = part.start.unwrap_or(base);
    let to = part.duration.map_or(f64::INFINITY, |d| from + d);
    let a = m.times.partition_point(|t| t + base < from - 1e-6);
    let b = m.times.partition_point(|t| t + base < to - 1e-6);
    if a >= b {
        usage("the motion file has no frames in the requested part");
    }
    let half = 0.5 / info.fps;
    let span = Span {
        start: Some((base + m.times[a] - half).max(0.0)),
        duration: Some(m.times[b - 1] - m.times[a] + 1.5 / info.fps),
    };
    let h = height.unwrap_or(if sheet { 360 } else { 720 }) as usize & !1;
    let w = (info.width * h / info.height) & !1;
    let full = full_range(&info);
    let name = if full { "yuvj420p" } else { "yuv420p" };
    let mut shown = info.clone();
    shown.format = Format::holding(name).unwrap();
    let f420 = &shown.format;
    let wide = if layout == Layout::SideBySide {
        2 * w
    } else {
        w
    };
    let mut r = Reader::open(input, span, (w, h), true, f420).map_err(Fail::Input)?;
    let file = Pending::new(&out.output);
    let n = b - a;
    let count = if sheet { n.min(SHEET) } else { n };
    let picks: Vec<usize> = (0..count)
        .map(|k| a + (2 * k + 1) * n / (2 * count))
        .collect();
    let sink = Sink {
        info: &shown,
        format: f420,
        size: (wide, h),
        scale: None,
        codec: Codec::H264,
        rate: Rate::Crf(18),
        audio: true,
        source: input,
        span: Span {
            start: Some(base + m.times[a]),
            duration: Some(m.times[b - 1] - m.times[a] + 1.0 / info.fps),
        },
    };
    let times: Vec<f64> = m.times[a..b].iter().map(|t| t - m.times[a]).collect();
    let mut writer = if sheet {
        sink.sheet(&file.temp, count)
    } else {
        sink.preview(&file.temp, &times)
    }
    .map_err(Fail::Output)?;
    let say = progress();
    let mut done = 0;
    let mut painter = Painter::new(Gpu::new().ok().map(Rc::new));
    for i in a..b {
        let Some(mut f) = r.frame().map_err(Fail::Input)? else {
            return Err(Fail::Input("the video ended early".into()));
        };
        if picks.get(done) != Some(&i) {
            continue;
        }
        let g = one_preview(
            &mut painter,
            &plan,
            &m,
            i,
            &mut f,
            f420,
            full,
            (w, h),
            layout,
        )
        .map_err(Fail::Output)?;
        writer.write(&g).map_err(Fail::Output)?;
        done += 1;
        say("rendered frames", done, count);
    }
    Writer::finish(writer).map_err(Fail::Output)?;
    file.keep()?;
    Ok(json!({
        "output": out.output,
        "frames": count,
        "frame_seconds": if sheet {
            picks.iter().map(|&i| round(m.times[i] + base)).collect()
        } else {
            Vec::new()
        },
        "correction": plan.summary(),
    }))
}

#[allow(clippy::too_many_arguments)]
fn one_preview(
    painter: &mut Painter,
    plan: &Plan,
    m: &MotionFile,
    i: usize,
    f: &mut [u8],
    format: &Format,
    full: bool,
    (w, h): (usize, usize),
    layout: Layout,
) -> Result<Vec<u8>, String> {
    let (warp, k) = plan.at(m, i);
    let left = match warp {
        _ if layout == Layout::Source => None,
        Some(q) => Some(painter.paint(q, k, Picture::Bytes(f), format, full, (w, h), (w, h))?),
        None => Some(f.to_vec()),
    };
    if layout == Layout::Stabilized {
        return Ok(left.unwrap());
    }
    if let Some(q) = warp {
        draw(f, w, h, &q.boundary(k), w as f64 / m_width(m, i) as f64);
    }
    Ok(match left {
        Some(l) => beside(&l, f, w, h),
        None => f.to_vec(),
    })
}

fn m_width(m: &MotionFile, i: usize) -> usize {
    let k = m.shots.partition_point(|s| s.first <= i) - 1;
    m.shots[k].motion.as_ref().map_or(1, |q| q.width)
}

/// Yellow closed line on a yuv420p frame.
fn draw(f: &mut [u8], w: usize, h: usize, line: &[nalgebra::Vector2<f64>], s: f64) {
    let (cw, ch) = (w / 2, h / 2);
    for (k, a) in line.iter().enumerate() {
        let (a, b) = (a * s, line[(k + 1) % line.len()] * s);
        let n = ((b - a).norm() * 2.0).ceil().max(1.0) as usize;
        for q in 0..n {
            let p = a + (b - a) * (q as f64 / n as f64);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                // Keep an edge on the frame border visible.
                let x = (p.x.round() as i64 + dx).clamp(0, w as i64 - 1) as usize;
                let y = (p.y.round() as i64 + dy).clamp(0, h as i64 - 1) as usize;
                let c = y / 2 * cw + x / 2;
                f[y * w + x] = 210;
                f[w * h + c] = 16;
                f[w * h + cw * ch + c] = 146;
            }
        }
    }
}

fn beside(l: &[u8], r: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut o = Vec::with_capacity(2 * l.len());
    let mut at = 0;
    for (w, h) in [(w, h), (w / 2, h / 2), (w / 2, h / 2)] {
        for y in 0..h {
            o.extend_from_slice(&l[at + y * w..at + y * w + w]);
            o.extend_from_slice(&r[at + y * w..at + y * w + w]);
        }
        at += w * h;
    }
    o
}
