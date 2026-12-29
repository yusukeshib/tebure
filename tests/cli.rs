use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn tebure(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tebure"))
        .args(args)
        .output()
        .unwrap()
}

fn json(o: &Output) -> Value {
    let text = String::from_utf8(o.stdout.clone()).unwrap();
    assert_eq!(
        text.lines().count(),
        1,
        "{text}\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    serde_json::from_str(&text).unwrap()
}

/// A fresh directory for one test.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
    fn at(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().into()
    }
    fn names(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&self.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        v.sort();
        v
    }
}

const W: usize = 640;
const H: usize = 360;

fn texture(x: f64, y: f64, seed: f64) -> f64 {
    let cell = |s: f64| {
        let (gx, gy) = ((x / s).floor(), (y / s).floor());
        let (fx, fy) = (x / s - gx, y / s - gy);
        let h = |a: f64, b: f64| {
            ((a * 127.1 + b * 311.7 + s + seed).sin() * 43758.5453)
                .fract()
                .abs()
        };
        let k = |t: f64| t * t * (3.0 - 2.0 * t);
        let top = h(gx, gy) * (1.0 - k(fx)) + h(gx + 1.0, gy) * k(fx);
        let low = h(gx, gy + 1.0) * (1.0 - k(fx)) + h(gx + 1.0, gy + 1.0) * k(fx);
        top * (1.0 - k(fy)) + low * k(fy)
    };
    0.6 * cell(23.0) + 0.4 * cell(9.0)
}

/// Shaky view of a distant wall: gray frames of a rotating 60 degree camera.
fn shaky(frames: usize, scene: impl Fn(usize) -> f64) -> Vec<Vec<u8>> {
    shaky_at((0..frames).map(|i| i as f64), scene)
}

fn shaky_at(times: impl Iterator<Item = f64>, scene: impl Fn(usize) -> f64) -> Vec<Vec<u8>> {
    let f = 554.0;
    times
        .map(|t| {
            let i = t as usize;
            let yaw = 0.012 * (0.9 * t).sin() + 0.008 * (2.1 * t).cos();
            let pitch = 0.010 * (1.3 * t).cos() + 0.006 * (0.7 * t).sin();
            (0..W * H)
                .map(|k| {
                    let x = ((k % W) as f64 - 319.5) / f;
                    let y = ((k / W) as f64 - 179.5) / f;
                    let (y, z) = (y * pitch.cos() - pitch.sin(), y * pitch.sin() + pitch.cos());
                    let (x, z) = (x * yaw.cos() + z * yaw.sin(), z * yaw.cos() - x * yaw.sin());
                    (30.0 + 190.0 * texture(f * x / z, f * y / z, scene(i))) as u8
                })
                .collect()
        })
        .collect()
}

/// Such a view with motion blur: each frame is the mean of 8 moments over 80% of
/// the frame time. `at` gives the moment of the shake for a time in frames.
fn blurred(frames: usize, at: impl Fn(f64) -> f64) -> Vec<Vec<u8>> {
    let moments = (0..frames * 8).map(|k| (k / 8) as f64 + 0.8 * ((k % 8) as f64 + 0.5) / 8.0);
    shaky_at(moments.map(at), |_| 0.0)
        .chunks(8)
        .map(|c| {
            let mean = |k: usize| {
                let light = |f: &Vec<u8>| (f[k] as f64 / 255.0).powf(2.2);
                (c.iter().map(light).sum::<f64>() / 8.0).powf(1.0 / 2.2)
            };
            (0..W * H).map(|k| (255.0 * mean(k)) as u8).collect()
        })
        .collect()
}

fn encode(path: &str, frames: &[Vec<u8>], args: &[&str]) {
    let mut c = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray"])
        .args(["-s", &format!("{W}x{H}"), "-r", "30", "-i", "-"])
        .args(["-f", "lavfi", "-i", "sine=440:duration=2"])
        .args(["-f", "lavfi", "-i", "sine=880:duration=2"])
        .args(["-map", "0", "-map", "1", "-map", "2", "-shortest"])
        .args(["-c:a", "aac"])
        .args(args)
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    let mut i = c.stdin.take().unwrap();
    for f in frames {
        i.write_all(f).unwrap();
    }
    drop(i);
    assert!(c.wait().unwrap().success());
}

/// Middle pixels with their neighbours to the right: strength of the edges.
fn edges(path: &str) -> f64 {
    let o = Command::new("ffmpeg")
        .args(["-v", "error", "-i", path, "-vf", "crop=iw/2:ih/2"])
        .args(["-pix_fmt", "gray", "-f", "rawvideo", "-"])
        .output()
        .unwrap();
    let d = |w: &[u8]| (w[0] as f64 - w[1] as f64).powi(2);
    o.stdout.windows(2).map(d).sum::<f64>() / o.stdout.len() as f64
}

const H264: [&str; 6] = ["-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p"];

fn probe(path: &str, entries: &str) -> Value {
    let o = Command::new("ffprobe")
        .args(["-v", "error", "-of", "json", "-show_entries", entries, path])
        .output()
        .unwrap();
    serde_json::from_slice(&o.stdout).unwrap()
}

/// Mean change between neighbouring frames in the middle of the picture.
fn change(path: &str) -> f64 {
    let o = Command::new("ffmpeg")
        .args(["-v", "error", "-i", path, "-vf", "crop=iw/2:ih/2"])
        .args(["-pix_fmt", "gray", "-f", "rawvideo", "-"])
        .output()
        .unwrap();
    let f: Vec<&[u8]> = o.stdout.chunks(W * H / 4).collect();
    let d = |a: &[u8], b: &[u8]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(a, b)| a.abs_diff(*b) as f64)
            .sum::<f64>()
            / a.len() as f64
    };
    f.windows(2).map(|w| d(w[0], w[1])).sum::<f64>() / (f.len() - 1) as f64
}

fn times(path: &str) -> Vec<f64> {
    let v = probe(path, "packet=pts_time,stream_index");
    let mut t: Vec<f64> = v["packets"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["stream_index"] == 0)
        .map(|p| p["pts_time"].as_str().unwrap().parse().unwrap())
        .collect();
    t.sort_by(f64::total_cmp);
    t
}

#[test]
fn version_goes_to_stdout() {
    let out = tebure(&["--version"]);
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        format!("tebure {}\n", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn usage_errors_exit_2_and_write_nothing() {
    let d = Dir::new("usage");
    let (a, b, c) = (d.at("in.mp4"), d.at("out.mp4"), d.at("old.mp4"));
    std::fs::write(&a, "x").unwrap();
    std::fs::write(&c, "old").unwrap();
    let missing = d.at("none/out.mp4");
    let avi = d.at("out.avi");
    let cases: Vec<Vec<&str>> = vec![
        vec![],
        vec!["in.mp4"],
        vec!["--unknown"],
        vec!["correct", &a],
        vec!["correct", &a, "--output", &c],
        vec!["correct", &a, "--output", &a, "--overwrite"],
        vec!["correct", &a, "--output", &missing],
        vec!["correct", &a, "--output", &avi],
        vec!["correct", &a, "--output", &b, "--report", &b],
        vec!["correct", &a, "--output", &b, "--stabilize", "off"],
        vec!["correct", &a, "--output", &b, "--lock-at", "1"],
        vec![
            "correct",
            &a,
            "--output",
            &b,
            "--stabilize",
            "lock",
            "--smoothness",
            "1",
        ],
        vec!["correct", &a, "--output", &b, "--codec", "prores"],
        vec!["correct", &a, "--output", &b, "--max-crop", "nan"],
        vec!["correct", &a, "--output", &b, "--size", "33x20"],
        vec!["analyze", &a, "--output", &b],
        vec!["preview", &a, "--output", &b],
    ];
    for args in cases {
        let out = tebure(&args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        let v = json(&out);
        assert_eq!(v["error"]["kind"], "wrong_usage", "{args:?}");
        assert!(!v["error"]["message"].as_str().unwrap().is_empty());
    }
    assert_eq!(d.names(), ["in.mp4", "old.mp4"]);
    assert_eq!(std::fs::read(&c).unwrap(), b"old");
}

#[test]
fn unreadable_input_exits_3() {
    let d = Dir::new("unreadable");
    let (a, b) = (d.at("in.mp4"), d.at("out.mp4"));
    for _ in 0..2 {
        let out = tebure(&["correct", &a, "--output", &b]);
        assert_eq!(out.status.code(), Some(3));
        assert_eq!(json(&out)["error"]["kind"], "unreadable_input");
        // Then with a file that is not a video.
        std::fs::write(&a, "not a video").unwrap();
    }
    assert_eq!(d.names(), ["in.mp4"]);
}

#[test]
fn untrustworthy_estimate_exits_4_and_writes_nothing() {
    let d = Dir::new("untrusted");
    let (a, b) = (d.at("in.mp4"), d.at("out.mp4"));
    // Every frame shows something else.
    encode(&a, &shaky(30, |i| i as f64 * 7.7), &H264);
    let out = tebure(&["correct", &a, "--output", &b]);
    assert_eq!(
        out.status.code(),
        Some(4),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(json(&out)["error"]["kind"], "no_trustworthy_result");
    assert_eq!(d.names(), ["in.mp4"]);
}

#[test]
fn correct_steadies_the_picture_and_keeps_everything_else() {
    let d = Dir::new("correct");
    let (a, b, r) = (d.at("in.mp4"), d.at("out.mov"), d.at("r.json"));
    encode(
        &a,
        &shaky(45, |_| 0.0),
        &[&H264[..], &["-metadata", "title=wall"]].concat(),
    );
    let out = tebure(&[
        "correct",
        &a,
        "--output",
        &b,
        "--report",
        &r,
        "--stabilize",
        "lock",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v = json(&out);
    assert_eq!((&v["frames"], &v["audio_tracks"]), (&45.into(), &2.into()));
    let report: Value = serde_json::from_slice(&std::fs::read(&r).unwrap()).unwrap();
    assert_eq!(report["frame_values"].as_array().unwrap().len(), 45);
    let (before, after) = (change(&a), change(&b));
    assert!(after < 0.15 * before, "{before} -> {after}");
    let p = probe(
        &b,
        "stream=codec_type,width,height,nb_frames:format_tags=title",
    );
    assert_eq!(p["streams"].as_array().unwrap().len(), 3);
    assert_eq!(p["streams"][0]["width"], W);
    assert_eq!(p["streams"][0]["nb_frames"], "45");
    assert_eq!(p["format"]["tags"]["title"], "wall");
    assert_eq!(d.names(), ["in.mp4", "out.mov", "r.json"]);
}

#[test]
fn the_encoder_can_be_chosen() {
    let d = Dir::new("encoder");
    let (a, m) = (d.at("in.mp4"), d.at("m.json"));
    encode(&a, &shaky(30, |_| 0.0), &H264);
    assert!(tebure(&["analyze", &a, "--output", &m]).status.success());
    let chosen = |extra: &[&str]| {
        let b = d.at("out.mp4");
        let base = ["render", &a, "--motion", &m, "--output", &b, "--overwrite"];
        let out = tebure(&[&base, extra].concat());
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            probe(&b, "stream=nb_frames")["streams"][0]["nb_frames"],
            "30"
        );
        json(&out)["encoder"].as_str().unwrap().to_string()
    };
    // A machine without the encoder in the chip falls back.
    let auto = chosen(&[]);
    assert!(
        ["h264_videotoolbox", "libx264"].contains(&auto.as_str()),
        "{auto}"
    );
    assert_eq!(chosen(&["--encoder", "software"]), "libx264");
    assert_eq!(chosen(&["--quality", "20"]), "libx264");
}

#[test]
fn motion_file_drives_render_and_preview() {
    let d = Dir::new("motion");
    let (a, m) = (d.at("in.mp4"), d.at("m.json"));
    encode(&a, &shaky(40, |_| 0.0), &H264);
    let out = tebure(&["analyze", &a, "--output", &m, "--start", "0.2"]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(json(&out)["frames"], 34);

    let b = d.at("out.mp4");
    let out = tebure(&[
        "render", &a, "--motion", &m, "--output", &b, "--size", "270x360", "--audio", "none",
        "--zoom", "dynamic",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let p = probe(&b, "stream=width,height,nb_frames");
    assert_eq!(p["streams"].as_array().unwrap().len(), 1);
    assert_eq!(
        (&p["streams"][0]["width"], &p["streams"][0]["height"]),
        (&270.into(), &360.into())
    );
    assert_eq!(p["streams"][0]["nb_frames"], "34");

    let (v, s) = (d.at("p.mp4"), d.at("p.png"));
    let out = tebure(&[
        "preview",
        &a,
        "--motion",
        &m,
        "--output",
        &v,
        "--height",
        "180",
        "--start",
        "0.5",
        "--duration",
        "0.5",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let p = probe(&v, "stream=width,height,nb_frames");
    assert_eq!(
        (&p["streams"][0]["width"], &p["streams"][0]["nb_frames"]),
        (&640.into(), &"15".into())
    );
    let out = tebure(&[
        "preview", &a, "--motion", &m, "--output", &s, "--height", "90",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let p = probe(&s, "stream=width,height");
    assert_eq!(
        (&p["streams"][0]["width"], &p["streams"][0]["height"]),
        (&640.into(), &360.into())
    );

    // The same motion file does not fit another video.
    let c = d.at("other.mp4");
    encode(&c, &shaky(20, |_| 5.0), &H264);
    let out = tebure(&["render", &c, "--motion", &m, "--output", &d.at("x.mp4")]);
    assert_eq!(out.status.code(), Some(3));
    json(&out);
}

#[test]
fn ten_bit_colour_tags_rotation_and_uneven_times_survive() {
    let d = Dir::new("formats");
    let (flat, a, b) = (d.at("flat.mkv"), d.at("in.mov"), d.at("out.mov"));
    encode(
        &flat,
        &shaky(40, |_| 0.0),
        &[
            // Drop frames 10 and 11: a gap in time.
            "-vf",
            "select='not(between(n,10,11))',format=yuv422p10le",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-bsf:v",
            "h264_metadata=colour_primaries=9:transfer_characteristics=18:matrix_coefficients=9",
        ],
    );
    let ok = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-display_rotation", "90", "-i", &flat])
        .args(["-map", "0", "-c", "copy", &a])
        .status()
        .unwrap();
    assert!(ok.success());
    let out = tebure(&["correct", &a, "--output", &b, "--codec", "hevc"]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let p = probe(
        &b,
        "stream=pix_fmt,width,height,color_primaries,color_transfer,color_space",
    );
    let s = &p["streams"][0];
    assert_eq!(s["pix_fmt"], "yuv422p10le");
    assert_eq!((&s["width"], &s["height"]), (&H.into(), &W.into()));
    assert_eq!(s["color_primaries"], "bt2020");
    assert_eq!(s["color_transfer"], "arib-std-b67");
    let (x, y) = (times(&a), times(&b));
    assert_eq!((x.len(), y.len()), (38, 38));
    for (x, y) in x.iter().zip(&y) {
        assert!(
            (x - x.min(0.0) - y).abs() < 0.002 || (x - y).abs() < 0.002,
            "{x} {y}"
        );
    }
    assert!(y[10] - y[9] > 0.09);
}

#[test]
fn each_shot_is_corrected_on_its_own() {
    let d = Dir::new("shots");
    let (a, m) = (d.at("in.mp4"), d.at("m.json"));
    encode(&a, &shaky(60, |i| if i < 27 { 0.0 } else { 3.3 }), &H264);
    let out = tebure(&["analyze", &a, "--output", &m]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v = json(&out);
    let shots = v["shots"].as_array().unwrap();
    assert_eq!(shots.len(), 2, "{v}");
    assert_eq!(
        (&shots[0]["frames"], &shots[1]["frames"]),
        (&27.into(), &33.into())
    );
}

#[test]
fn motion_blur_repair_sharpens_shaken_frames_only_when_asked() {
    let d = Dir::new("blur");
    let (a, m) = (d.at("in.mp4"), d.at("m.json"));
    encode(&a, &blurred(40, |t| t), &H264);
    assert!(tebure(&["analyze", &a, "--output", &m]).status.success());
    let render = |out: &str, more: &[&str]| {
        let base = ["render", &a, "--motion", &m, "--stabilize", "lock"];
        // The encoder of the chip does not repeat itself bit by bit.
        let to = ["--encoder", "software", "--output", out];
        tebure(&[&base[..], &to, more].concat())
    };
    let (plain, kept, fixed) = (d.at("plain.mp4"), d.at("kept.mp4"), d.at("fixed.mp4"));
    assert!(render(&plain, &[]).status.success());
    assert!(render(&kept, &["--motion-blur", "keep"]).status.success());
    assert_eq!(
        std::fs::read(&plain).unwrap(),
        std::fs::read(&kept).unwrap()
    );
    let out = render(&fixed, &["--motion-blur", "repair"]);
    let v = json(&out);
    if out.status.code() == Some(2) {
        // A machine without a graphics processor says so before any work.
        let message = v["error"]["message"].as_str().unwrap();
        assert!(message.contains("graphics processor"), "{message}");
        assert!(!Path::new(&fixed).exists());
        return;
    }
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(v["frames"], 40);
    let e = v["motion_blur"]["exposure_mean"].as_f64().unwrap();
    assert!((0.65..=0.95).contains(&e), "{e}");
    let (before, after) = (edges(&kept), edges(&fixed));
    assert!(after > 1.15 * before, "{before} -> {after}");
}

#[test]
fn motion_blur_repair_keeps_the_picture_when_only_the_end_is_shaken() {
    let d = Dir::new("blur-end");
    let (a, m) = (d.at("in.mp4"), d.at("m.json"));
    encode(&a, &blurred(40, |t| 3.0 * (t - 37.0).max(0.0)), &H264);
    assert!(tebure(&["analyze", &a, "--output", &m]).status.success());
    let picture = |look: &str| -> Option<Vec<u8>> {
        let b = d.at(&format!("{look}.mp4"));
        let base = ["render", &a, "--motion", &m, "--stabilize", "lock"];
        let more = ["--encoder", "software", "--motion-blur", look];
        let out = tebure(&[&base[..], &more, &["--output", &b]].concat());
        if out.status.code() == Some(2) {
            return None;
        }
        let v = json(&out);
        assert_eq!(out.status.code(), Some(0), "{v}");
        if look == "repair" {
            assert_ne!(v["motion_blur"]["repaired_frames"], 0, "{v}");
        }
        let o = Command::new("ffmpeg")
            .args(["-v", "error", "-i", &b, "-pix_fmt", "gray"])
            .args(["-f", "rawvideo", "-"])
            .output()
            .unwrap();
        Some(o.stdout)
    };
    let (kept, Some(fixed)) = (picture("keep").unwrap(), picture("repair")) else {
        return;
    };
    assert_eq!(kept.len(), 40 * W * H);
    assert_eq!(fixed.len(), kept.len());
    for (i, (a, b)) in kept.chunks(W * H).zip(fixed.chunks(W * H)).enumerate() {
        let apart = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b) as f64);
        let apart = apart.sum::<f64>() / (W * H) as f64;
        assert!(apart < 10.0, "frame {i}: {apart}");
    }
}
