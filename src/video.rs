//! Raw frames in and out through the `ffmpeg` command.
use serde::{Deserialize, Serialize};
use std::io::{BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Info {
    /// Display size, after rotation metadata.
    pub width: usize,
    pub height: usize,
    /// Frame rate as a fraction.
    pub rate: String,
    pub fps: f64,
    pub range: Option<String>,
    pub matrix: Option<String>,
    pub primaries: Option<String>,
    pub transfer: Option<String>,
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
            a.extend(["-ss".into(), s.to_string()]);
        }
        if let Some(d) = self.duration {
            a.extend(["-t".into(), d.to_string()]);
        }
        a
    }
}

pub fn probe(path: &Path) -> Result<Info, String> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("cannot run ffprobe: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())?;
    let s = v["streams"].get(0).ok_or("no video stream")?;
    let size = |k: &str| s[k].as_u64().map(|x| x as usize).ok_or(format!("no {k}"));
    let (mut width, mut height) = (size("width")?, size("height")?);
    let turned = s["side_data_list"]
        .as_array()
        .into_iter()
        .flatten()
        .find_map(|d| d["rotation"].as_f64())
        .is_some_and(|r| (r.abs() / 90.0).round() as i64 % 2 == 1);
    if turned {
        std::mem::swap(&mut width, &mut height);
    }
    let rate = s["avg_frame_rate"]
        .as_str()
        .ok_or("no frame rate")?
        .to_string();
    let (a, b) = rate.split_once('/').ok_or("bad frame rate")?;
    let fps = a.parse::<f64>().unwrap_or(0.0) / b.parse::<f64>().unwrap_or(0.0);
    if !(fps.is_finite() && fps > 0.0) {
        return Err(format!("bad frame rate {rate}"));
    }
    let tag = |k: &str| s[k].as_str().filter(|x| *x != "unknown").map(String::from);
    Ok(Info {
        width,
        height,
        rate,
        fps,
        range: tag("color_range"),
        matrix: tag("color_space"),
        primaries: tag("color_primaries"),
        transfer: tag("color_transfer"),
    })
}

pub struct Reader {
    child: Child,
    out: BufReader<ChildStdout>,
    size: usize,
}

impl Reader {
    /// `format` is `gray` or `yuv420p`.
    pub fn open(path: &Path, span: Span, w: usize, h: usize, format: &str) -> Result<Self, String> {
        let mut child = Command::new("ffmpeg")
            .args(["-nostdin", "-v", "error"])
            .args(span.args())
            .arg("-i")
            .arg(path)
            .args(["-map", "0:v:0", "-fps_mode", "passthrough", "-vf"])
            .arg(format!("scale={w}:{h}:flags=area"))
            .args(["-pix_fmt", format, "-f", "rawvideo", "-"])
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot run ffmpeg: {e}"))?;
        let out = BufReader::with_capacity(1 << 20, child.stdout.take().unwrap());
        let size = if format == "gray" {
            w * h
        } else {
            w * h + 2 * (w.div_ceil(2) * h.div_ceil(2))
        };
        Ok(Reader { child, out, size })
    }

    pub fn frame(&mut self) -> Result<Option<Vec<u8>>, String> {
        let mut b = vec![0; self.size];
        let mut n = 0;
        while n < b.len() {
            match self.out.read(&mut b[n..]).map_err(|e| e.to_string())? {
                0 => break,
                k => n += k,
            }
        }
        if n == b.len() {
            return Ok(Some(b));
        }
        let ok = self.child.wait().map_err(|e| e.to_string())?.success();
        if n > 0 || !ok {
            return Err("ffmpeg could not decode the input".into());
        }
        Ok(None)
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct Writer {
    child: Child,
    input: Option<ChildStdin>,
}

impl Writer {
    /// H.264 with the audio and metadata of `source`.
    pub fn create(
        path: &Path,
        source: &Path,
        span: Span,
        info: &Info,
        w: usize,
        h: usize,
        crf: u32,
    ) -> Result<Self, String> {
        let mut c = Command::new("ffmpeg");
        c.args([
            "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
        ])
        .arg(format!("{w}x{h}"))
        .args(["-r", &info.rate]);
        let tags = [
            ("-color_range", &info.range),
            ("-colorspace", &info.matrix),
            ("-color_primaries", &info.primaries),
            ("-color_trc", &info.transfer),
        ];
        for (k, v) in &tags {
            if let Some(v) = v {
                c.args([k, v.as_str()]);
            }
        }
        c.args(["-i", "-"]).args(span.args()).arg("-i").arg(source);
        c.args(["-map", "0:v", "-map", "1:a?", "-map_metadata", "1"]);
        c.args([
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            &crf.to_string(),
        ]);
        for (k, v) in &tags {
            if let Some(v) = v {
                c.args([k, v.as_str()]);
            }
        }
        c.args(["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart"])
            .arg(path);
        let mut child = c
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot run ffmpeg: {e}"))?;
        let input = child.stdin.take();
        Ok(Writer { child, input })
    }

    pub fn write(&mut self, frame: &[u8]) -> Result<(), String> {
        self.input
            .as_mut()
            .unwrap()
            .write_all(frame)
            .map_err(|e| format!("ffmpeg stopped: {e}"))
    }

    pub fn finish(mut self) -> Result<(), String> {
        drop(self.input.take());
        let s = self.child.wait().map_err(|e| e.to_string())?;
        if s.success() {
            Ok(())
        } else {
            Err("ffmpeg could not write the output".into())
        }
    }
}
