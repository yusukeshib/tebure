//! Analysis of a video into a motion file.
use crate::solve::{Known, Obs, solve, split};
use crate::track::Tracker;
use crate::video::{Format, Info, Reader, Span};
use crate::warp::Motion;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const VERSION: u32 = 1;
/// Longest side of the analysed picture.
const SIZE: usize = 1920;
/// Fewer frames do not show a motion worth correcting.
const MIN_SHOT: usize = 12;

#[derive(Clone, Serialize, Deserialize)]
pub struct MotionFile {
    /// Format version of this file.
    pub tebure_motion: u32,
    pub source: Source,
    pub span: Span,
    /// Time of every frame in seconds from the start of the span.
    pub times: Vec<f64>,
    pub shots: Vec<Shot>,
}

/// Identifies the analysed video.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct Source {
    pub width: usize,
    pub height: usize,
    pub bytes: u64,
}

impl Source {
    pub fn of(path: &Path, info: &Info) -> Result<Self, String> {
        Ok(Source {
            width: info.width,
            height: info.height,
            bytes: std::fs::metadata(path).map_err(|e| e.to_string())?.len(),
        })
    }
}

/// Frames between two cuts.
#[derive(Clone, Serialize, Deserialize)]
pub struct Shot {
    pub first: usize,
    pub frames: usize,
    /// Missing when the camera motion could not be estimated.
    pub motion: Option<Motion>,
    /// Focal length from each half of the shot alone, analysis px.
    pub halves: [f64; 2],
}

impl Shot {
    /// Whether the lens is known well enough to change its look: both halves of
    /// the shot must agree. Below two seconds they agree by chance.
    pub fn lens_known(&self) -> bool {
        let same = (self.halves[0] / self.halves[1]).ln().abs() < 0.1;
        self.motion
            .as_ref()
            .is_some_and(|m| self.frames as f64 > 2.0 * m.fps)
            && same
    }
}

impl MotionFile {
    /// Share of all frames with a usable estimate.
    pub fn supported(&self) -> f64 {
        let good: f64 = self
            .shots
            .iter()
            .filter_map(|s| Some(s.motion.as_ref()?.supported() * s.frames as f64))
            .sum();
        good / self.times.len().max(1) as f64
    }
}

/// What the caller knows about the camera and the scene.
#[derive(Clone, Default)]
pub struct Hints {
    /// Focal length in source pixels.
    pub focal: Option<f64>,
    /// Sensor readout time in seconds.
    pub readout: Option<f64>,
    /// Areas to leave out, in source pixels: x, y, width, height.
    pub ignore: Vec<[f64; 4]>,
}

/// `progress` gets the number of frames read, then the shots solved.
pub fn analyze(
    path: &Path,
    info: &Info,
    span: Span,
    hints: &Hints,
    progress: &dyn Fn(&str, usize, usize),
) -> Result<MotionFile, String> {
    let scale = (SIZE as f64 / info.width.max(info.height) as f64).min(1.0);
    let even = |x: usize| (x as f64 * scale / 2.0).round() as usize * 2;
    let (w, h) = (even(info.width), even(info.height));
    let mut t = Tracker::new(w, h);
    t.ignore = hints
        .ignore
        .iter()
        .map(|r| r.map(|x| (x * scale) as f32))
        .collect();
    let mut r = Reader::open(path, span, (w, h), true, &Format::gray())?;
    while let Some(f) = r.frame()? {
        t.push(&f);
        progress("tracked frames", t.frames, 0);
    }
    let times = r.times();
    if t.frames == 0 {
        return Err("no video frames in the requested part".into());
    }
    if times.len() != t.frames || times.iter().any(|x| !x.is_finite()) {
        return Err("the video has frames without a time".into());
    }
    let first = t.shots();
    let n = t.frames;
    let tracks = t.finish();
    let mut shots = Vec::new();
    for (k, &a) in first.iter().enumerate() {
        progress("solved shots", k, first.len());
        let b = first.get(k + 1).copied().unwrap_or(n);
        shots.push(shot(&tracks, a, b, (w, h), info, hints, scale));
    }
    progress("solved shots", first.len(), first.len());
    Ok(MotionFile {
        tebure_motion: VERSION,
        source: Source::of(path, info)?,
        span,
        times,
        shots,
    })
}

fn shot(
    tracks: &[Vec<Obs>],
    a: usize,
    b: usize,
    (w, h): (usize, usize),
    info: &Info,
    hints: &Hints,
    scale: f64,
) -> Shot {
    let mut shot = Shot {
        first: a,
        frames: b - a,
        motion: None,
        halves: [0.0; 2],
    };
    if b - a < MIN_SHOT {
        return shot;
    }
    let mine = tracks
        .iter()
        .map(|t| {
            t.iter()
                .filter(|o| o.frame >= a && o.frame < b)
                .map(|o| Obs {
                    frame: o.frame - a,
                    p: o.p,
                })
                .collect::<Vec<_>>()
        })
        .filter(|t| !t.is_empty())
        .collect();
    let tracks = split(mine);
    let known = Known {
        focal: hints.focal.map(|f| f * scale),
        readout: hints.readout.map(|r| r * info.fps),
    };
    let Some(s) = solve(&tracks, b - a, w as f64, h as f64, known) else {
        return shot;
    };
    let mut m = Motion {
        width: w,
        height: h,
        fps: info.fps,
        lens: s.lens,
        readout: s.readout,
        rotation: s
            .r
            .iter()
            .map(|r| std::array::from_fn(|i| std::array::from_fn(|j| r[(i, j)])))
            .collect(),
        position: s.c.iter().map(|&c| c.into()).collect(),
        points: s.points,
        support: Vec::new(),
    };
    m.check(&tracks);
    if m.supported() > 0.0 {
        shot.motion = Some(m);
    }
    shot.halves = s.halves;
    shot
}
