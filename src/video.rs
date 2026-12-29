//! Raw frames in and out through the `ffmpeg` command.
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::thread::JoinHandle;

/// Planar YUV layout.
#[derive(Clone, Debug, PartialEq)]
pub struct Format {
    /// Name in ffmpeg.
    pub name: String,
    pub bits: usize,
    /// Chroma subsampling, log2.
    pub sx: usize,
    pub sy: usize,
}

impl Format {
    /// Planar layout that holds a decoded pixel format without loss.
    pub fn holding(name: &str) -> Option<Self> {
        let name = match name {
            "nv12" | "nv21" => "yuv420p",
            "p010le" => "yuv420p10le",
            "p210le" => "yuv422p10le",
            n => n,
        };
        let rest = name
            .strip_prefix("yuvj")
            .or_else(|| name.strip_prefix("yuv"))?;
        let (sub, depth) = rest.split_once('p')?;
        let (sx, sy) = match sub {
            "420" => (1, 1),
            "422" => (1, 0),
            "444" => (0, 0),
            _ => return None,
        };
        let bits = match depth {
            "" => 8,
            "10le" => 10,
            "12le" => 12,
            _ => return None,
        };
        Some(Format {
            name: name.into(),
            bits,
            sx,
            sy,
        })
    }

    /// Luma only, for reading.
    pub fn gray() -> Self {
        Format {
            name: "gray".into(),
            bits: 8,
            sx: 0,
            sy: 0,
        }
    }

    pub fn bytes(&self) -> usize {
        if self.bits > 8 { 2 } else { 1 }
    }

    /// Width and height of the luma and the two chroma planes.
    pub fn planes(&self, w: usize, h: usize) -> [(usize, usize); 3] {
        let c = (w.div_ceil(1 << self.sx), h.div_ceil(1 << self.sy));
        [(w, h), c, c]
    }

    pub fn size(&self, w: usize, h: usize) -> usize {
        self.planes(w, h).iter().map(|p| p.0 * p.1).sum::<usize>() * self.bytes()
    }

    fn fourcc(&self) -> [u8; 4] {
        let sub = match (self.sx, self.sy) {
            (1, 1) => (b"I420", 11),
            (1, 0) => (b"Y42B", 10),
            _ => (b"444P", 0),
        };
        if self.bits == 8 {
            *sub.0
        } else {
            [b'Y', b'3', sub.1, self.bits as u8]
        }
    }
}

#[derive(Clone, Debug)]
pub struct Info {
    /// Display size, after rotation metadata.
    pub width: usize,
    pub height: usize,
    /// Frame rate as a fraction.
    pub rate: String,
    pub fps: f64,
    pub format: Format,
    pub range: Option<String>,
    pub matrix: Option<String>,
    pub primaries: Option<String>,
    pub transfer: Option<String>,
    pub chroma: Option<String>,
    pub audio: usize,
    /// Dynamic HDR metadata, which cannot be carried over.
    pub dolby_vision: bool,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Span {
    pub start: Option<f64>,
    pub duration: Option<f64>,
}

impl Span {
    fn args(&self) -> Vec<String> {
        let mut a = Vec::new();
        if let Some(s) = self.start {
            a.extend(["-ss".into(), format!("{s:.6}")]);
        }
        if let Some(d) = self.duration {
            a.extend(["-t".into(), format!("{d:.6}")]);
        }
        a
    }
}

fn show(path: &Path) -> Result<Vec<serde_json::Value>, String> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-show_streams", "-of", "json"])
        .arg(path)
        .output()
        .map_err(|e| format!("cannot run ffprobe (is ffmpeg installed?): {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    let mut v: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())?;
    Ok(match v["streams"].take() {
        serde_json::Value::Array(a) => a,
        _ => Vec::new(),
    })
}

pub fn probe(path: &Path) -> Result<Info, String> {
    let streams = show(path)?;
    let of = |kind: &'static str| streams.iter().filter(move |s| s["codec_type"] == kind);
    let s = of("video").next().ok_or("no video stream")?;
    let text = |k: &str| s[k].as_str().filter(|x| *x != "unknown").map(String::from);
    let size = |k: &str| s[k].as_u64().map(|x| x as usize).ok_or(format!("no {k}"));
    let (mut width, mut height) = (size("width")?, size("height")?);
    let side: Vec<_> = s["side_data_list"]
        .as_array()
        .into_iter()
        .flatten()
        .collect();
    let turned = side
        .iter()
        .find_map(|d| d["rotation"].as_f64())
        .is_some_and(|r| (r.abs() / 90.0).round() as i64 % 2 == 1);
    if turned {
        std::mem::swap(&mut width, &mut height);
    }
    if let Some(a) = text("sample_aspect_ratio")
        && !matches!(a.as_str(), "1:1" | "0:1" | "N/A")
    {
        return Err(format!("non-square pixels ({a}) are not supported"));
    }
    if let Some(f) = text("field_order")
        && f != "progressive"
    {
        return Err(format!(
            "interlaced video ({f}) is not supported; deinterlace it first"
        ));
    }
    let pix = text("pix_fmt").ok_or("no pixel format")?;
    let format = Format::holding(&pix).ok_or(format!("pixel format {pix} is not supported"))?;
    let rate = text("avg_frame_rate").ok_or("no frame rate")?;
    let (a, b) = rate.split_once('/').ok_or("bad frame rate")?;
    let fps = a.parse::<f64>().unwrap_or(0.0) / b.parse::<f64>().unwrap_or(0.0);
    if !(fps.is_finite() && fps > 0.0) {
        return Err(format!("bad frame rate {rate}"));
    }
    Ok(Info {
        width,
        height,
        fps,
        format,
        range: text("color_range"),
        matrix: text("color_space"),
        primaries: text("color_primaries"),
        transfer: text("color_transfer"),
        chroma: text("chroma_location").filter(|x| x != "unspecified"),
        audio: of("audio").count(),
        dolby_vision: side.iter().any(|d| {
            d["side_data_type"]
                .as_str()
                .is_some_and(|t| t.starts_with("DOVI"))
        }),
        rate,
    })
}

pub struct Reader {
    source: Input,
    run: Run,
    /// Bytes of one frame.
    size: usize,
    /// Frames returned so far.
    frames: usize,
    /// Times read by the hardware decoder before it failed.
    failed: Option<Vec<f64>>,
}

/// What to decode.
struct Input {
    path: PathBuf,
    span: Span,
    filter: String,
    format: String,
}

/// One ffmpeg process.
struct Run {
    child: Child,
    out: BufReader<ChildStdout>,
    log: Option<JoinHandle<(Vec<f64>, String)>>,
    hardware: bool,
}

impl Run {
    fn start(source: &Input, hardware: bool) -> Result<Self, String> {
        let mut child = Command::new("ffmpeg")
            .args(["-nostdin", "-hide_banner", "-nostats", "-v", "info"])
            // Without -xerror ffmpeg drops the frames the hardware fails on and
            // still reports success.
            .args(if hardware {
                &["-xerror", "-hwaccel", "videotoolbox"][..]
            } else {
                &[]
            })
            .args(source.span.args())
            .arg("-i")
            .arg(&source.path)
            .args(["-map", "0:v:0", "-fps_mode", "passthrough"])
            .args(["-vf", &source.filter, "-pix_fmt", &source.format])
            .args(["-f", "rawvideo", "-"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot run ffmpeg: {e}"))?;
        let out = BufReader::with_capacity(1 << 20, child.stdout.take().unwrap());
        let err = BufReader::new(child.stderr.take().unwrap());
        let log = std::thread::spawn(move || {
            let (mut times, mut last) = (Vec::new(), String::new());
            for line in err.split(b'\n').map_while(Result::ok) {
                let line = String::from_utf8_lossy(&line);
                if line.contains("showinfo") {
                    if line.contains("] n:")
                        && let Some(t) = line.split("pts_time:").nth(1)
                        && let Some(t) = t.split_whitespace().next()
                    {
                        times.push(t.parse().unwrap_or(f64::NAN));
                    }
                } else if !line.trim().is_empty() {
                    last = line.trim().to_string();
                }
            }
            (times, last)
        });
        Ok(Run {
            child,
            out,
            log: Some(log),
            hardware,
        })
    }

    /// Fills `b` with the next frame; false at the end of the output.
    fn read(&mut self, b: &mut [u8]) -> Result<bool, String> {
        let mut n = 0;
        while n < b.len() {
            match self.out.read(&mut b[n..]).map_err(|e| e.to_string())? {
                0 => break,
                k => n += k,
            }
        }
        if n == b.len() {
            return Ok(true);
        }
        let ok = self.child.wait().map_err(|e| e.to_string())?.success();
        if n > 0 || !ok {
            return Err(format!(
                "ffmpeg could not decode the input: {}",
                self.log().1
            ));
        }
        Ok(false)
    }

    /// Frame times and the last message, after the process has ended.
    fn log(&mut self) -> (Vec<f64>, String) {
        self.log
            .take()
            .and_then(|l| l.join().ok())
            .unwrap_or_default()
    }
}

impl Reader {
    /// Frames of `path` in `format`, scaled to `size` when given.
    pub fn open(
        path: &Path,
        span: Span,
        size: (usize, usize),
        scale: bool,
        format: &Format,
    ) -> Result<Self, String> {
        let mut filter = String::from("showinfo=checksum=0");
        if scale {
            filter += &format!(",scale={}:{}:flags=area", size.0, size.1);
        }
        let source = Input {
            path: path.into(),
            span,
            filter,
            format: format.name.clone(),
        };
        Ok(Reader {
            // The same pixels for a fraction of the processor time.
            run: Run::start(&source, cfg!(target_os = "macos"))?,
            source,
            size: if format.name == "gray" {
                size.0 * size.1
            } else {
                format.size(size.0, size.1)
            },
            frames: 0,
            failed: None,
        })
    }

    pub fn frame(&mut self) -> Result<Option<Vec<u8>>, String> {
        let mut b = vec![0; self.size];
        let more = match self.run.read(&mut b) {
            Err(_) if self.run.hardware => {
                self.software()?;
                self.run.read(&mut b)?
            }
            r => r?,
        };
        self.frames += more as usize;
        Ok(more.then_some(b))
    }

    /// Continues with the software decoder behind the last returned frame.
    fn software(&mut self) -> Result<(), String> {
        let mut times = self.run.log().0;
        times.truncate(self.frames);
        self.failed = Some(times);
        self.run = Run::start(&self.source, false)?;
        let mut b = vec![0; self.size];
        for _ in 0..self.frames {
            if !self.run.read(&mut b)? {
                return Err("the video decoders disagree about its frames".into());
            }
        }
        Ok(())
    }

    /// Time of every frame in seconds from the start of the span; call it after
    /// the last frame.
    pub fn times(mut self) -> Result<Vec<f64>, String> {
        let times = self.run.log().0;
        if self.failed.is_some_and(|f| !times.starts_with(&f)) {
            return Err("the video decoders disagree about its frames".into());
        }
        Ok(times)
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Codec {
    H264,
    Hevc,
    Prores,
}

/// What encodes, and how well.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rate {
    /// The encoder in the chip, for H.264 on Apple silicon.
    Hardware,
    Crf(u32),
    /// The codec has no choice.
    Fixed,
}

/// Quality of the hardware encoder, at which it is as good as x264 at CRF 16.
const HARDWARE: &str = "80";

/// How to write a video.
pub struct Sink<'a> {
    pub info: &'a Info,
    /// Layout of the frames passed in.
    pub format: &'a Format,
    pub size: (usize, usize),
    /// Resize to this on writing.
    pub scale: Option<(usize, usize)>,
    pub codec: Codec,
    pub rate: Rate,
    /// Copy the sound of this file and span.
    pub audio: bool,
    pub source: &'a Path,
    pub span: Span,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Final,
    Trial,
    Preview,
    Sheet,
}

impl Sink<'_> {
    /// Pixel format of the written file.
    pub fn stored(&self) -> String {
        match self.codec {
            Codec::Prores if self.format.sx == 0 || self.format.bits > 10 => "yuv444p12le".into(),
            Codec::Prores => "yuv422p10le".into(),
            _ => self.format.name.clone(),
        }
    }

    /// The encoder of ffmpeg.
    pub fn encoder(&self) -> &'static str {
        match (self.codec, self.rate) {
            (Codec::H264, Rate::Hardware) => "h264_videotoolbox",
            (Codec::H264, _) => "libx264",
            (Codec::Hevc, _) => "libx265",
            (Codec::Prores, _) => "prores_ks",
        }
    }

    /// Whether the encoder in the chip can be tried: elsewhere it has no
    /// constant quality, and it stores only 8 bits and half the colour.
    pub fn suits_hardware(&self) -> bool {
        let f = self.format;
        cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && self.codec == Codec::H264
            && (f.bits, f.sx, f.sy) == (8, 1, 1)
    }

    /// Write one black frame, to find unsupported combinations before the long
    /// analysis.
    pub fn check(&self, path: &Path) -> Result<(), String> {
        let mut w = self.open(path, &[0.0], Kind::Trial)?;
        w.write(&vec![0; self.format.size(self.size.0, self.size.1)])?;
        w.finish()?;
        let s = show(path)?;
        let v = s
            .iter()
            .find(|s| s["codec_type"] == "video")
            .ok_or("ffmpeg wrote no video")?;
        let (got, want) = (v["pix_fmt"].as_str().unwrap_or("none"), self.stored());
        // The j is only a full-range mark, which some encoders keep as a tag.
        if got.replace("yuvj", "yuv") != want.replace("yuvj", "yuv") {
            return Err(format!(
                "this ffmpeg cannot store {want} with {:?} (it wrote {got}); try another --codec",
                self.codec
            ));
        }
        Ok(())
    }

    pub fn create(&self, path: &Path, times: &[f64]) -> Result<Writer, String> {
        self.open(path, times, Kind::Final)
    }

    /// Like [`Self::create`], with the sound as AAC, which every player accepts.
    pub fn preview(&self, path: &Path, times: &[f64]) -> Result<Writer, String> {
        self.open(path, times, Kind::Preview)
    }

    /// One PNG with `count` frames in two columns.
    pub fn sheet(&self, path: &Path, count: usize) -> Result<Writer, String> {
        let times: Vec<f64> = (0..count).map(|i| i as f64 / self.info.fps).collect();
        self.open(path, &times, Kind::Sheet)
    }

    fn open(&self, path: &Path, times: &[f64], kind: Kind) -> Result<Writer, String> {
        let first = times.first().copied().unwrap_or(0.0);
        let steady = times
            .iter()
            .enumerate()
            .all(|(i, t)| (t - first - i as f64 / self.info.fps).abs() < 0.002);
        let mut c = Command::new("ffmpeg");
        c.args(["-hide_banner", "-y", "-v", "error"]);
        c.args(["-itsoffset", &format!("{first:.6}")]);
        let name = self.format.name.as_str();
        let i = self.info;
        let tags = [
            ("-color_range", &i.range),
            ("-colorspace", &i.matrix),
            ("-color_primaries", &i.primaries),
            ("-color_trc", &i.transfer),
            ("-chroma_sample_location", &i.chroma),
        ];
        let tag = |c: &mut Command| {
            for (k, v) in &tags {
                if let Some(v) = v {
                    c.args([k, v.as_str()]);
                }
            }
        };
        tag(&mut c);
        if steady {
            let size = format!("{}x{}", self.size.0, self.size.1);
            c.args([
                "-f", "rawvideo", "-pix_fmt", name, "-s", &size, "-r", &i.rate,
            ]);
        } else {
            c.args(["-f", "matroska"]);
        }
        c.args(["-i", "-"]);
        if kind == Kind::Sheet {
            let rows = times.len().div_ceil(2);
            c.args([
                "-vf",
                &format!("tile=2x{rows}"),
                "-frames:v",
                "1",
                "-update",
                "1",
            ]);
            c.args(["-c:v", "png", "-pix_fmt", "rgb24"]);
            return self.start(c, path, times, steady);
        }
        c.args(self.span.args()).arg("-i").arg(self.source);
        c.args(["-map", "0:v:0", "-map_metadata", "1"]);
        if self.audio {
            c.args(["-map", "1:a?", "-c:a"]);
            c.arg(if kind == Kind::Preview { "aac" } else { "copy" });
        }
        if let Some((w, h)) = self.scale {
            c.args(["-vf", &format!("scale={w}:{h}:flags=lanczos")]);
        }
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        match self.codec {
            Codec::H264 if self.rate == Rate::Hardware => c.args([
                "-c:v",
                self.encoder(),
                "-q:v",
                HARDWARE,
                "-profile:v",
                "high",
            ]),
            Codec::H264 => c.args(["-c:v", self.encoder(), "-preset", "medium"]),
            Codec::Hevc => {
                c.args(["-c:v", self.encoder(), "-preset", "medium"]);
                c.args(["-x265-params", "log-level=error"]);
                if ext != "mkv" {
                    c.args(["-tag:v", "hvc1"]);
                }
                &mut c
            }
            Codec::Prores => {
                let profile = if self.stored() == "yuv444p12le" {
                    "4"
                } else {
                    "3"
                };
                c.args([
                    "-c:v",
                    self.encoder(),
                    "-profile:v",
                    profile,
                    "-vendor",
                    "apl0",
                ])
            }
        };
        if let Rate::Crf(q) = self.rate {
            c.args(["-crf", &q.to_string()]);
        }
        c.args(["-pix_fmt", &self.stored()]);
        tag(&mut c);
        if !steady {
            c.args(["-fps_mode", "passthrough", "-enc_time_base", "demux"]);
        }
        if ext != "mkv" {
            c.args(["-movflags", "+faststart"]);
            if !steady {
                c.args(["-video_track_timescale", "90000"]);
            }
        }
        if kind == Kind::Trial {
            c.args(["-frames:v", "1", "-t", "0.2"]);
        }
        self.start(c, path, times, steady)
    }

    fn start(
        &self,
        mut c: Command,
        path: &Path,
        times: &[f64],
        steady: bool,
    ) -> Result<Writer, String> {
        let first = times.first().copied().unwrap_or(0.0);
        let mut child = c
            .arg(path)
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot run ffmpeg: {e}"))?;
        let mut err = child.stderr.take().unwrap();
        let log = std::thread::spawn(move || {
            let mut s = Vec::new();
            let _ = err.read_to_end(&mut s);
            String::from_utf8_lossy(&s).trim().to_string()
        });
        let mut w = Writer {
            input: child.stdin.take(),
            child,
            log: Some(log),
            clock: (!steady).then(|| times.iter().map(|t| t - first).collect()),
            frames: 0,
        };
        if !steady {
            w.put(&matroska_head(self.format, self.size))?;
        }
        Ok(w)
    }
}

pub struct Writer {
    child: Child,
    input: Option<ChildStdin>,
    log: Option<JoinHandle<String>>,
    /// Frame times, when they are uneven.
    clock: Option<Vec<f64>>,
    frames: usize,
}

impl Writer {
    pub fn write(&mut self, frame: &[u8]) -> Result<(), String> {
        if let Some(t) = &self.clock {
            let us = (t[self.frames] * 1e6).round() as u64;
            // Cluster with one timestamp and one key-frame block.
            let mut b = element(&[0xE7], &us.to_be_bytes());
            b.push(0xA3);
            b.extend(length(frame.len() + 4));
            b.extend([0x81, 0, 0, 0x80]);
            let mut head = vec![0x1F, 0x43, 0xB6, 0x75];
            head.extend(length(b.len() + frame.len()));
            head.extend(b);
            self.put(&head)?;
        }
        self.frames += 1;
        self.put(frame)
    }

    fn put(&mut self, b: &[u8]) -> Result<(), String> {
        match self.input.as_mut().unwrap().write_all(b) {
            Ok(()) => Ok(()),
            Err(e) => Err(format!("ffmpeg stopped: {e}: {}", self.reason())),
        }
    }

    fn reason(&mut self) -> String {
        drop(self.input.take());
        let _ = self.child.wait();
        self.log
            .take()
            .and_then(|l| l.join().ok())
            .unwrap_or_default()
    }

    pub fn finish(mut self) -> Result<(), String> {
        drop(self.input.take());
        let s = self.child.wait().map_err(|e| e.to_string())?;
        if s.success() {
            Ok(())
        } else {
            Err(format!(
                "ffmpeg could not write the output: {}",
                self.reason()
            ))
        }
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn length(n: usize) -> [u8; 8] {
    (n as u64 | 1 << 56).to_be_bytes()
}

fn element(id: &[u8], body: &[u8]) -> Vec<u8> {
    [id, &length(body.len()), body].concat()
}

/// Matroska is the simplest container that carries uneven frame times.
fn matroska_head(f: &Format, (w, h): (usize, usize)) -> Vec<u8> {
    let n = |id: &[u8], v: u64| element(id, &v.to_be_bytes());
    let head = [
        n(&[0x42, 0x86], 1),
        n(&[0x42, 0xF7], 1),
        n(&[0x42, 0xF2], 4),
        n(&[0x42, 0xF3], 8),
        element(&[0x42, 0x82], b"matroska"),
        n(&[0x42, 0x87], 4),
        n(&[0x42, 0x85], 2),
    ]
    .concat();
    let video = [
        n(&[0xB0], w as u64),
        n(&[0xBA], h as u64),
        element(&[0x2E, 0xB5, 0x24], &f.fourcc()),
    ]
    .concat();
    let track = [
        n(&[0xD7], 1),
        n(&[0x73, 0xC5], 1),
        n(&[0x83], 1),
        element(&[0x86], b"V_UNCOMPRESSED"),
        element(&[0xE0], &video),
    ]
    .concat();
    [
        element(&[0x1A, 0x45, 0xDF, 0xA3], &head),
        // Segment of unknown length.
        vec![
            0x18, 0x53, 0x80, 0x67, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        ],
        // One tick is a microsecond.
        element(&[0x15, 0x49, 0xA9, 0x66], &n(&[0x2A, 0xD7, 0xB1], 1000)),
        element(&[0x16, 0x54, 0xAE, 0x6B], &element(&[0xAE], &track)),
    ]
    .concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failing_hardware_decoder_loses_no_frames() {
        let path = std::env::temp_dir().join(format!("tebure-{}.mkv", std::process::id()));
        let made = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i"])
            .args(["testsrc2=s=640x480:r=30:d=1", "-c:v", "ffv1"])
            .arg(&path)
            .status();
        assert!(made.unwrap().success());
        let read = |fail: Option<usize>| {
            let span = Span::default();
            let mut r = Reader::open(&path, span, (640, 480), false, &Format::gray()).unwrap();
            let mut frames = Vec::new();
            loop {
                if fail == Some(frames.len()) && r.failed.is_none() {
                    r.run.hardware = true;
                    r.run.child.kill().unwrap();
                }
                match r.frame().unwrap() {
                    Some(f) => frames.push(f),
                    None => break,
                }
            }
            assert_eq!(r.failed.is_some(), fail.is_some());
            (frames, r.times().unwrap())
        };
        let whole = read(None);
        assert_eq!((whole.0.len(), whole.1.len()), (30, 30));
        for k in [0, 7] {
            assert!(read(Some(k)) == whole, "failure at frame {k}");
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn pixel_formats() {
        let f = Format::holding("yuvj420p").unwrap();
        assert_eq!((f.bits, f.size(5, 3)), (8, 15 + 2 * 6));
        let f = Format::holding("p010le").unwrap();
        assert_eq!((f.name.as_str(), f.size(4, 4)), ("yuv420p10le", 48));
        assert!(Format::holding("yuva444p10le").is_none());
        assert!(Format::holding("rgb24").is_none());
    }
}
