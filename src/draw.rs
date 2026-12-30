//! Resampling of frames on the graphics processor, or without one on the CPU.
use crate::gpu::{Bind, Gpu, Stage, Started, Values};
use crate::video::Format;
use crate::warp::Warp;
use std::collections::VecDeque;
use std::rc::Rc;

/// A frame to draw, in main memory or on the graphics processor.
#[derive(Clone, Copy)]
pub enum Picture<'a> {
    Bytes(&'a [u8]),
    Ready(&'a Values),
}

/// Draws the output frames.
///
/// [`Painter::start`] takes a frame, [`Painter::finish`] gives the oldest one
/// back. With a second frame on the way the graphics processor never waits.
pub struct Painter {
    gpu: Option<Rc<Gpu>>,
    memory: Option<Memory>,
    drawn: VecDeque<Drawn>,
}

enum Drawn {
    Bytes(Vec<u8>),
    /// Bytes of the planes and the words they take.
    Started(Started, Stage, [(usize, usize); 3]),
}

/// Buffers for one frame, kept from frame to frame.
struct Memory {
    /// Bytes of the source, words of the output, places in the map.
    size: [usize; 3],
    src: Values,
    map: Values,
    out: Values,
    stages: Vec<Stage>,
}

/// Invocations of a workgroup, and workgroups in a row.
pub(crate) const GROUP: usize = 64;
pub(crate) const ROW: usize = 1024;

impl Painter {
    pub fn new(gpu: Option<Rc<Gpu>>) -> Self {
        Painter {
            gpu,
            memory: None,
            drawn: VecDeque::new(),
        }
    }

    /// Draws one frame, the same as [`Warp::render`] up to rounding.
    #[allow(clippy::too_many_arguments)]
    pub fn paint(
        &mut self,
        warp: &Warp,
        i: usize,
        src: Picture,
        f: &Format,
        full: bool,
        (w, h): (usize, usize),
        canvas: (usize, usize),
    ) -> Result<Vec<u8>, String> {
        self.start(warp, i, src, f, full, (w, h), canvas)?;
        self.finish()
    }

    /// Frames on the way.
    pub fn waiting(&self) -> usize {
        self.drawn.len()
    }

    /// Takes a frame as it is.
    pub fn pass(&mut self, frame: Vec<u8>) {
        self.drawn.push_back(Drawn::Bytes(frame));
    }

    /// The oldest frame on the way.
    pub fn finish(&mut self) -> Result<Vec<u8>, String> {
        let (started, stage, planes) = match self.drawn.pop_front() {
            Some(Drawn::Bytes(b)) => return Ok(b),
            Some(Drawn::Started(a, b, c)) => (a, b, c),
            None => return Err("no frame was started".into()),
        };
        let gpu = self.gpu.as_ref().unwrap();
        let out = gpu.collect(started, &stage, |b| {
            let mut out = Vec::with_capacity(planes.iter().map(|p| p.0).sum());
            let mut at = 0;
            for (bytes, words) in planes {
                out.extend_from_slice(&b[at..at + bytes]);
                at += 4 * words;
            }
            out
        });
        self.memory.as_mut().unwrap().stages.push(stage);
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start(
        &mut self,
        warp: &Warp,
        i: usize,
        src: Picture,
        f: &Format,
        full: bool,
        (w, h): (usize, usize),
        canvas: (usize, usize),
    ) -> Result<(), String> {
        let bytes = f.bytes();
        let gpu = match (&self.gpu, src) {
            (Some(g), Picture::Bytes(b)) if g.holds(b.len() + 4) => g,
            (Some(g), Picture::Ready(_)) => g,
            (_, Picture::Bytes(b)) => {
                self.pass(warp.render(i, b, f, full, (w, h), canvas));
                return Ok(());
            }
            (None, Picture::Ready(_)) => return Err("no graphics processor".into()),
        };
        let (map, grid) = warp.mesh(i);
        let from = f.planes(w, h);
        let to = f.planes(canvas.0, canvas.1);
        let words = to.map(|p| (p.0 * p.1 * bytes).div_ceil(4));
        let size = [f.size(w, h), words.iter().sum(), map.len()];
        if self.memory.as_ref().is_none_or(|m| m.size != size) {
            self.memory = Some(Memory {
                size,
                src: gpu.values(size[0].div_ceil(4)),
                map: gpu.values(2 * size[2]),
                out: gpu.values(size[1]),
                stages: Vec::new(),
            });
        }
        let m = self.memory.as_mut().unwrap();
        let src = match src {
            Picture::Bytes(b) => {
                gpu.fill(&m.src, b);
                &m.src
            }
            Picture::Ready(v) => v,
        };
        let map: Vec<u8> = map
            .iter()
            .flat_map(|p| [p.x as f32, p.y as f32])
            .flat_map(f32::to_le_bytes)
            .collect();
        gpu.fill(&m.map, &map);
        let (aw, ah) = warp.size();
        let level = 1usize << (f.bits - 8);
        let mut run = gpu.batch();
        let (mut first, mut word) = (0, 0);
        for k in 0..3 {
            let (sx, sy) = if k == 0 { (0, 0) } else { (f.sx, f.sy) };
            let (step_x, step_y) = ((1 << sx) as f32, (1 << sy) as f32);
            let black = match (k, full) {
                (0, true) => 0,
                (0, false) => 16 * level,
                _ => 128 * level,
            };
            let reals = [
                step_x,
                step_y,
                (w - canvas.0) as f32 / 2.0,
                (h - canvas.1) as f32 / 2.0,
                (aw as f64 / w as f64) as f32,
                (ah as f64 / h as f64) as f32,
                (step_y - 1.0) / 2.0,
                black as f32,
                (256 * level - 1) as f32,
            ];
            let counts = [
                from[k].0,
                from[k].1,
                to[k].0,
                to[k].1,
                first,
                word,
                8 * bytes,
                GROUP * ROW,
                grid.0,
                grid.1,
                0,
            ];
            let params: Vec<u8> = reals
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .chain(counts.iter().flat_map(|x| (*x as u32).to_le_bytes()))
                .collect();
            let groups = words[k].div_ceil(GROUP);
            let binds = [
                Bind::Values(1, src),
                Bind::Values(2, &m.map),
                Bind::Values(3, &m.out),
            ];
            run.warp(&params, [groups.min(ROW), groups.div_ceil(ROW)], &binds);
            first += from[k].0 * from[k].1;
            word += words[k];
        }
        // Frames of another size may still have been on the way.
        let stage = m.stages.pop().filter(|s| s.holds(size[1]));
        let stage = stage.unwrap_or_else(|| gpu.stage(size[1]));
        let started = run.start(&m.out, &stage);
        let planes = [0, 1, 2].map(|k| (to[k].0 * to[k].1 * bytes, words[k]));
        self.drawn.push_back(Drawn::Started(started, stage, planes));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lens::Lens;
    use crate::so3::{V3, exp};
    use crate::warp::{Motion, Options, Stabilize};

    fn shaken() -> Warp {
        let (width, height) = (1280, 720);
        let turn = |i: usize| {
            let t = i as f64;
            let r = exp(&V3::new(
                0.02 * (1.9 * t).sin(),
                0.03 * (1.3 * t).cos(),
                0.02 * t.sin(),
            ));
            std::array::from_fn(|i| std::array::from_fn(|j| r[(i, j)]))
        };
        let motion = Motion {
            width,
            height,
            fps: 30.0,
            lens: Lens {
                f: 900.0,
                k1: -0.05,
                k2: 0.01,
                cx: 640.0,
                cy: 360.0,
            },
            readout: 0.5,
            rotation: (0..20).map(turn).collect(),
            position: vec![[0.0; 3]; 20],
            points: Vec::new(),
            support: vec![1.0; 20],
            turns: None,
            pulls: Vec::new(),
        };
        let options = Options {
            stabilize: Stabilize::Lock(None),
            rectilinear: false,
            max_zoom: 1.05,
            // Leaves places outside the source in the picture.
            black: true,
            dynamic: false,
            rotation: false,
            area: (1280.0, 720.0),
        };
        Warp::new(motion, &options).unwrap_or_else(|z| panic!("needs {z}"))
    }

    #[test]
    fn both_processors_draw_the_same() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let mut painter = Painter::new(Some(Rc::new(gpu)));
        let warp = shaken();
        // Odd sizes leave planes that end within a word.
        for (w, h, canvas) in [(1280, 720, (1280, 720)), (641, 363, (517, 301))] {
            for name in [
                "yuv420p",
                "yuv422p",
                "yuv444p",
                "yuv420p10le",
                "yuv422p10le",
                "yuv444p12le",
            ] {
                let f = Format::holding(name).unwrap();
                let top = (1u32 << f.bits) - 1;
                let mut seed = 7u32;
                let src: Vec<u8> = (0..f.size(w, h) / f.bytes())
                    .flat_map(|i| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        // Flat places, slopes and noise.
                        let v = match i / 5000 % 3 {
                            0 => top,
                            1 => i as u32 % (top + 1),
                            _ => (seed >> 16) % (top + 1),
                        };
                        v.to_le_bytes().into_iter().take(f.bytes())
                    })
                    .collect();
                for i in [3, 11] {
                    let a = warp.render(i, &src, &f, false, (w, h), canvas);
                    let b =
                        painter.paint(&warp, i, Picture::Bytes(&src), &f, false, (w, h), canvas);
                    let b = b.unwrap();
                    assert_eq!(a.len(), b.len());
                    let v = |b: &[u8]| b.iter().rev().fold(0, |s, x| s * 256 + *x as i32);
                    let apart = a.chunks(f.bytes()).zip(b.chunks(f.bytes()));
                    let apart: Vec<i32> = apart.map(|(a, b)| (v(a) - v(b)).abs()).collect();
                    // A place on the edge of the source may fall on either side.
                    let limit = 1 << (f.bits - 8);
                    let far = apart.iter().filter(|d| **d > limit).count();
                    assert!(far * 100_000 < apart.len(), "{name} {w} {i}: {far}");
                    assert_ne!(a, src, "nothing moved");
                }
            }
        }
    }
}
