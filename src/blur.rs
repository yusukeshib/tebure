//! Repair of the motion blur that camera shake leaves in stabilized video.
//!
//! A frame shows the scene averaged along the path of the real camera. The
//! output needs the average along the path of the steady one. The scene is
//! estimated from the frame alone, and only the difference of the two averages
//! is added: equal blurs change nothing, and the blur of a pan and of moving
//! things stays. Neighbouring frames only serve to measure the exposure time and
//! the movement of things.
use crate::draw::{GROUP, ROW};
use crate::follow::Follower;
use crate::gpu::{Batch, Bind, Gpu, Image, Params, Stage, Started, Values};
use crate::video::{Format, Info};
use crate::warp::{NODES, Paths, Warp};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

type P2 = nalgebra::Vector2<f32>;

/// Exposures tried, as shares of the frame time.
const EXPOSURES: usize = 17;
fn exposure(k: usize) -> f64 {
    0.1 + 0.05 * k as f64
}
/// Taken when the video does not show the exposure: half of the frame time.
const USUAL: f64 = 0.5;
/// Cost of a change of the exposure between two frames.
const JUMP: f64 = 1.5;
/// Light samples for measuring.
const FEW: usize = 13;
/// Half-size px between the places where movement is measured.
const STEP: usize = 4;
/// Scales for following. Things move little against the scenery laid on them;
/// larger ones would only find the scenery.
const LEVELS: usize = 4;
/// The same for laying neighbours on each other.
const COARSE: usize = 16;
const ROUNDS: usize = 30;
const SMOOTH: f32 = 0.004;
/// Below the first length (px) of wrong blur a frame stays as it is, above the
/// second the repair is complete.
const VISIBLE: (f64, f64) = (0.7, 1.4);

/// Calls `f` for every row of `w` items, on all processors.
pub(crate) fn rows<T: Send>(v: &mut [T], w: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let n = std::thread::available_parallelism().map_or(4, |x| x.get());
    let each = (v.len() / w).div_ceil(n).max(1);
    std::thread::scope(|sc| {
        for (b, part) in v.chunks_mut(each * w).enumerate() {
            let f = &f;
            sc.spawn(move || {
                for (k, line) in part.chunks_mut(w).enumerate() {
                    f(b * each + k, line);
                }
            });
        }
    });
}

/// Values of a picture or a grid.
#[derive(Clone)]
struct Plane {
    w: usize,
    h: usize,
    v: Vec<f32>,
}

impl Plane {
    fn new(w: usize, h: usize, f: impl Fn(usize, usize) -> f32 + Sync) -> Self {
        let mut v = vec![0.0; w * h];
        rows(&mut v, w, |y, line| {
            line.iter_mut().enumerate().for_each(|(x, o)| *o = f(x, y));
        });
        Plane { w, h, v }
    }

    fn at(&self, x: usize, y: usize) -> f32 {
        self.v[y * self.w + x]
    }

    fn gauss(&self, sigma: f32) -> Self {
        let r = (3.0 * sigma).ceil() as i64;
        let k: Vec<f32> = (-r..=r)
            .map(|k| (-0.5 * (k as f32 / sigma).powi(2)).exp())
            .collect();
        let sum: f32 = k.iter().sum();
        let k: Vec<f32> = k.iter().map(|x| x / sum).collect();
        let (w, h) = (self.w, self.h);
        let mut t = vec![0.0; w * h];
        rows(&mut t, w, |y, line| {
            for (j, k) in k.iter().enumerate() {
                let y = (y as i64 + j as i64 - r).clamp(0, h as i64 - 1) as usize;
                for (o, v) in line.iter_mut().zip(&self.v[y * w..]) {
                    *o += k * v;
                }
            }
        });
        Plane::new(w, h, |x, y| {
            let row = &t[y * w..][..w];
            let x = x as i64 - r;
            let at = |j: usize| row[(x + j as i64).clamp(0, w as i64 - 1) as usize];
            k.iter().enumerate().map(|(j, k)| k * at(j)).sum()
        })
    }

    /// Extreme value within `r` px by `pick`.
    fn extreme(&self, r: usize, pick: fn(f32, f32) -> f32) -> Self {
        let line = |a: usize, n: usize| a.saturating_sub(r)..(a + r + 1).min(n);
        let t = Plane::new(self.w, self.h, |x, y| {
            line(x, self.w)
                .map(|x| self.at(x, y))
                .fold(self.at(x, y), pick)
        });
        Plane::new(self.w, self.h, |x, y| {
            line(y, self.h).map(|y| t.at(x, y)).fold(t.at(x, y), pick)
        })
    }
}

/// Relation of stored values to light.
#[derive(Clone, Copy, PartialEq)]
enum Curve {
    Gamma,
    Pq,
    Hlg,
}

impl Curve {
    /// Brightest value; PQ counts in units of 1000 cd/m2.
    fn top(self) -> f32 {
        if self == Curve::Pq { 10.0 } else { 1.0 }
    }
}

/// Meaning of the stored numbers of a video.
#[derive(Clone)]
pub struct Colour {
    format: Format,
    size: (usize, usize),
    /// Shares of red and blue in the luma.
    kr: f32,
    kb: f32,
    /// Black, and the ranges of luma and colour difference.
    low: f32,
    luma: f32,
    chroma: f32,
    curve: Curve,
}

impl Colour {
    pub fn of(info: &Info, full: bool) -> Self {
        let (kr, kb) = match info.matrix.as_deref() {
            Some("bt2020nc" | "bt2020c") => (0.2627, 0.0593),
            Some("smpte170m" | "bt470bg") => (0.299, 0.114),
            Some(_) => (0.2126, 0.0722),
            None if info.height.min(info.width) < 720 => (0.299, 0.114),
            None => (0.2126, 0.0722),
        };
        let level = (1 << (info.format.bits - 8)) as f32;
        let (low, luma, chroma) = if full {
            let max = 256.0 * level - 1.0;
            (0.0, max, max)
        } else {
            (16.0 * level, 219.0 * level, 224.0 * level)
        };
        Colour {
            format: info.format.clone(),
            size: (info.width, info.height),
            kr,
            kb,
            low,
            luma,
            chroma,
            curve: match info.transfer.as_deref() {
                Some("smpte2084") => Curve::Pq,
                Some("arib-std-b67") => Curve::Hlg,
                _ => Curve::Gamma,
            },
        }
    }

    /// The same meaning in another planar layout and size.
    pub fn stored_as(&self, format: &Format, size: (usize, usize)) -> Self {
        let k = 2f32.powi(format.bits as i32 - self.format.bits as i32);
        Colour {
            format: format.clone(),
            size,
            low: self.low * k,
            luma: self.luma * k,
            chroma: self.chroma * k,
            ..self.clone()
        }
    }

    fn zero(&self) -> f32 {
        (128 << (self.format.bits - 8)) as f32
    }

    fn params(&self) -> Vec<u8> {
        let p = self.format.planes(self.size.0, self.size.1);
        let whole = |x: usize| (x as u32).to_le_bytes();
        let real = |x: f32| x.to_le_bytes();
        [
            whole(p[0].0),
            whole(p[0].1),
            whole(p[1].0),
            whole(p[1].1),
            real(self.kr),
            real(self.kb),
            real(self.low),
            real(self.luma),
            real(self.chroma),
            real(self.zero()),
            real((256usize << (self.format.bits - 8)) as f32 - 1.0),
            real(self.curve.top()),
            whole(self.curve as usize),
            whole(8 * self.format.bytes()),
            whole(GROUP * ROW),
            real(Paths::CELL as f32),
        ]
        .concat()
    }

    /// Words of a frame.
    fn words(&self) -> usize {
        self.format.size(self.size.0, self.size.1).div_ceil(4)
    }

    /// Light of the luma, brightest 1.
    fn grey(&self, run: &mut Batch, frame: &Values, out: &Image, (w, h): (usize, usize)) {
        let binds = [Bind::Values(6, frame), Bind::Image(8, out)];
        run.colour("grey", &self.params(), groups(w, h), &binds);
    }

    /// Light of red, green and blue, and the stored values.
    fn light(&self, run: &mut Batch, frame: &Values, out: [&Image; 2], (w, h): (usize, usize)) {
        let binds = [
            Bind::Values(6, frame),
            Bind::Image(8, out[0]),
            Bind::Image(9, out[1]),
        ];
        run.colour("lit", &self.params(), groups(w, h), &binds);
    }

    /// Adds a change of the light, both of the size `w` x `h`, to the frame.
    /// Detail too fine for that size keeps the share `fine` (a coarse map).
    fn add(
        &self,
        gpu: &Gpu,
        frame: &Values,
        [light, stored, change]: [&Image; 3],
        (w, h): (usize, usize),
        (map, nodes): (&Image, (usize, usize)),
    ) -> Values {
        use Bind::Image as I;
        let [a, b] = [0; 2].map(|_| gpu.image(w, h));
        let out = gpu.values(self.words());
        let n = groups(w, h);
        let mut run = gpu.batch();
        let binds = [I(2, light), I(3, change), I(8, &a)];
        run.colour("differ", &self.params(), n, &binds);
        let p = Params {
            r: 9,
            coarse: [nodes.0 as f32, nodes.1 as f32],
            cell: Paths::CELL as f32,
            ..Default::default()
        };
        run.run("blur_x", &p, n, &[I(2, &a), I(8, &b)]);
        let last = gpu.image(w, h);
        let binds = [Bind::Sampler, I(2, &b), I(3, &a), I(4, map), I(8, &last)];
        run.run("soften", &p, n, &binds);
        let binds = [
            Bind::Sampler,
            I(2, &last),
            I(3, stored),
            I(4, map),
            Bind::Values(6, frame),
            Bind::Values(7, &out),
        ];
        let n = self.words().div_ceil(GROUP);
        run.colour("add", &self.params(), [n.min(ROW), n.div_ceil(ROW)], &binds);
        run.submit();
        out
    }
}

/// Workgroups for a picture.
fn groups(w: usize, h: usize) -> [usize; 2] {
    [w.div_ceil(8), h.div_ceil(8)]
}

/// A frame of the video and the movement during it, if that is known.
pub struct Frame {
    pub bytes: Vec<u8>,
    pub paths: Option<Arc<Paths>>,
}

/// What is known about one frame.
struct Known {
    paths: Arc<Paths>,
    frame: Values,
    real: Image,
    wanted: Image,
    near: [Option<Image>; 2],
    grey: Image,
}

pub struct Repair {
    gpu: Rc<Gpu>,
    size: (usize, usize),
    colour: Colour,
    known: HashMap<usize, Known>,
    jobs: HashMap<usize, Job>,
    follower: Follower,
}

/// Place and forward-backward error of points, for several exposures.
type Tracks = Vec<Vec<Option<(P2, f32)>>>;

/// Things on their way to be followed.
struct Look {
    started: Started,
    stage: Stage,
    /// The frame and a neighbour laid on it, and the direction of time.
    pairs: Vec<(Image, f32)>,
}

/// A frame to repair.
struct Job {
    look: Look,
    paths: Arc<Paths>,
    strength: f64,
    /// Exposure.
    e: f64,
}

/// Movement of things on a grid of [`STEP`] half-size px.
struct Things {
    /// px per frame at the working size, where the blur model holds, and the
    /// share of the repair to apply.
    map: Image,
    size: (usize, usize),
    /// Nearly the longest movement.
    fast: f64,
}

impl Repair {
    /// `size` is that of the analysed picture.
    pub fn new(gpu: Rc<Gpu>, size: (usize, usize), colour: Colour) -> Self {
        let half = (size.0.div_ceil(2), size.1.div_ceil(2));
        Repair {
            follower: Follower::new(&gpu, half, LEVELS),
            gpu,
            size,
            colour,
            known: HashMap::new(),
            jobs: HashMap::new(),
        }
    }

    /// Size of the grid on which movement is measured.
    fn nodes(&self) -> (usize, usize) {
        let (w, h) = self.half();
        (w.div_ceil(STEP) + 1, h.div_ceil(STEP) + 1)
    }

    fn on_grid(&self) -> Params {
        let (w, h) = self.nodes();
        Params {
            coarse: [w as f32, h as f32],
            cell: STEP as f32,
            ..Default::default()
        }
    }

    fn half(&self) -> (usize, usize) {
        (self.size.0.div_ceil(2), self.size.1.div_ceil(2))
    }

    /// `at` tells frames apart.
    fn know(&mut self, at: usize, frame: &Frame, colour: &Colour) -> Result<(), String> {
        self.known.retain(|j, _| j.abs_diff(at) <= 2);
        if self.known.contains_key(&at) {
            return Ok(());
        }
        let paths = frame.paths.clone().ok_or("a frame without movement")?;
        if !self.gpu.holds(4 * colour.words()) {
            return Err("the frames are too large for the graphics processor".into());
        }
        let (gw, gh) = paths.grid;
        let gpu = &self.gpu;
        let image = |v: &[Vec<nalgebra::Vector2<f64>>], depth: usize| {
            let v: Vec<f32> = v
                .iter()
                .flatten()
                .flat_map(|p| [p.x as f32, p.y as f32, 0.0, 0.0])
                .collect();
            gpu.upload([gw, gh, depth], 4, &v)
        };
        let (hw, hh) = self.half();
        let grey = gpu.image(hw, hh);
        let stored = gpu.values(colour.words());
        gpu.fill(&stored, &frame.bytes);
        let mut run = gpu.batch();
        colour.grey(&mut run, &stored, &grey, (hw, hh));
        run.submit();
        let known = Known {
            frame: stored,
            real: image(&paths.real, NODES),
            wanted: image(&paths.wanted, NODES),
            near: [0, 1].map(|d| Some(image(std::slice::from_ref(paths.near[d].as_ref()?), 0))),
            grey,
            paths,
        };
        self.known.insert(at, known);
        Ok(())
    }

    fn params(&self, k: &Known) -> Params {
        Params {
            size: [self.size.0 as f32, self.size.1 as f32],
            nodes: [k.paths.grid.0 as f32, k.paths.grid.1 as f32],
            top: self.colour.curve.top(),
            ..Default::default()
        }
    }

    /// Lays the neighbour `j` on frame `i`, each with the blur of the other.
    #[allow(clippy::too_many_arguments)]
    fn pair(
        &self,
        run: &mut Batch,
        (i, j): (usize, usize),
        (e, e2): (f64, f64),
        shift: &(Image, [usize; 3]),
        out: &Image,
    ) {
        let (a, b) = (&self.known[&i], &self.known[&j]);
        let (hw, hh) = self.half();
        let p = Params {
            size: [2.0 * hw as f32, 2.0 * hh as f32],
            e: e as f32,
            e2: e2 as f32,
            n: FEW as i32,
            layer: (((e - exposure(0)) / (exposure(EXPOSURES - 1) - exposure(0))) as f32
                * (shift.1[2] - 1) as f32
                + 0.5)
                / shift.1[2] as f32,
            coarse: [shift.1[0] as f32, shift.1[1] as f32],
            cell: 2.0 * COARSE as f32,
            ..self.params(a)
        };
        let near = a.near[(j > i) as usize].as_ref().unwrap();
        run.run(
            "pair",
            &p,
            [hw.div_ceil(8), hh.div_ceil(8)],
            &[
                Bind::Sampler,
                Bind::Image(2, &a.grey),
                Bind::Image(3, &b.grey),
                Bind::Image(5, near),
                Bind::Image(6, &a.real),
                Bind::Image(7, &b.real),
                Bind::Image(8, out),
                Bind::Image(11, shift_image(shift)),
            ],
        );
    }

    /// Follows points (half-size px) from the first picture of
    /// [`Self::pair`] to the second.
    fn follow(
        &self,
        at: (usize, usize),
        e: &[(f64, f64)],
        points: &[P2],
    ) -> Result<Tracks, String> {
        let (hw, hh) = self.half();
        let none = (self.gpu.upload([1, 1, 1], 4, &[0.0; 4]), [1; 3]);
        let t = self.gpu.image(hw, hh);
        let n = points.len();
        if n == 0 {
            return Ok(vec![Vec::new(); e.len()]);
        }
        let (places, out) = Follower::values(&self.gpu, points, e.len());
        let mut run = self.gpu.batch();
        for (k, e) in e.iter().enumerate() {
            self.pair(&mut run, at, *e, &none, &t);
            self.follower.run(&mut run, &t, (&places, n), (&out, k * n));
        }
        let v = Follower::results(&run.read(&out)?);
        Ok(v.chunks(n).map(<[_]>::to_vec).collect())
    }

    /// How badly the two frames match for every exposure.
    fn costs(&self, i: usize, j: usize) -> Result<Vec<f64>, String> {
        let (hw, hh) = self.half();
        let g = (hw.div_ceil(COARSE) + 1, hh.div_ceil(COARSE) + 1);
        // The camera path leaves errors of about 1 px; follow the scenery.
        let tried = [0, EXPOSURES / 2, EXPOSURES - 1].map(|k| (exposure(k), exposure(k)));
        let mut shift = Vec::new();
        let points: Vec<P2> = (0..g.0 * g.1)
            .map(|k| {
                let p = P2::new((k % g.0) as f32, (k / g.0) as f32) * COARSE as f32;
                P2::new(p.x.min(hw as f32 - 1.0), p.y.min(hh as f32 - 1.0))
            })
            .collect();
        for f in self.follow((i, j), &tried, &points)? {
            let f: Vec<_> = f
                .iter()
                .zip(&points)
                .map(|(f, p)| f.map(|(q, e)| (q - p, (-(e / 0.7).powi(2)).exp())))
                .collect();
            let plane = |v: &(dyn Fn(P2, f32) -> f32 + Sync)| {
                Plane::new(g.0, g.1, |x, y| {
                    f[y * g.0 + x].map_or(0.0, |(d, w)| v(d, w))
                })
                .gauss(20.0 / COARSE as f32)
            };
            let (x, y) = (plane(&|d, w| d.x * w), plane(&|d, w| d.y * w));
            let w = plane(&|_, w| w);
            for k in 0..w.v.len() {
                let s = 2.0 / (w.v[k] + 1e-3);
                shift.extend([x.v[k] * s, y.v[k] * s, 0.0, 0.0]);
            }
        }
        let size = [g.0, g.1, tried.len()];
        let shift = (self.gpu.upload(size, 4, &shift), size);
        let blocks = (hw.div_ceil(16), hh.div_ceil(16));
        let each = 2 * blocks.0 * blocks.1;
        let out = self.gpu.values(each * EXPOSURES);
        let [a, b, c] = [0; 3].map(|_| self.gpu.image(hw, hh));
        let mut run = self.gpu.batch();
        for k in 0..EXPOSURES {
            self.pair(&mut run, (i, j), (exposure(k), exposure(k)), &shift, &a);
            let p = Params {
                r: 24,
                off: (each * k) as u32,
                ..Default::default()
            };
            let n = [hw.div_ceil(8), hh.div_ceil(8)];
            run.run("blur_x", &p, n, &[Bind::Image(2, &a), Bind::Image(8, &b)]);
            let binds = [Bind::Image(2, &b), Bind::Image(3, &a), Bind::Image(8, &c)];
            run.run("detail", &p, n, &binds);
            let binds = [Bind::Image(2, &c), Bind::Values(10, &out)];
            run.run("sums", &p, [blocks.0, blocks.1], &binds);
        }
        let v = run.read(&out)?;
        Ok(v.chunks(each)
            .map(|v| {
                let s = |k: usize| v[k..].iter().step_by(2).map(|x| *x as f64).sum::<f64>();
                s(0) / (s(1) + 1e-9)
            })
            .collect())
    }

    /// Evidence for each exposure from frame `at` and the one before it. Only
    /// frames with different blur tell the exposure.
    pub fn compare(
        &mut self,
        at: usize,
        frames: [&Frame; 2],
        colour: &Colour,
    ) -> Result<Option<Vec<f64>>, String> {
        self.know(at - 1, frames[0], colour)?;
        self.know(at, frames[1], colour)?;
        let [a, b] = [at - 1, at].map(|j| self.known[&j].paths.length(1.0));
        let weight = ((a - b).abs() / 10.0).min(1.0);
        if weight < 0.2 {
            return Ok(None);
        }
        let mut c = self.costs(at - 1, at)?;
        let least = c.iter().copied().fold(f64::INFINITY, f64::min).max(1e-9);
        c.iter_mut().for_each(|c| *c = weight * (*c / least - 1.0));
        Ok(Some(c))
    }

    /// Starts to follow things from frame `i` to the frames around.
    fn look(&self, i: usize, e: [f64; 3]) -> Look {
        let (hw, hh) = self.half();
        let (gw, gh) = self.nodes();
        let (gpu, n) = (&self.gpu, groups(hw, hh));
        use Bind::Image as I;
        let image = || gpu.image(hw, hh);
        let [t, soft] = [0; 2].map(|_| image());
        let none = (gpu.upload([1, 1, 1], 4, &[0.0; 4]), [1; 3]);
        let sides: Vec<usize> = (0..2)
            .filter(|d| self.known[&i].near[*d].is_some())
            .collect();
        let grid_params = self.on_grid();
        let places = gpu.values(4 * gw * gh);
        let out = gpu.values(4 * gw * gh * sides.len().max(1));
        let mut run = gpu.batch();
        let mut pairs = Vec::new();
        for (k, d) in sides.iter().enumerate() {
            let pair = image();
            let e = (e[1], e[2 * d]);
            self.pair(&mut run, (i, i + 2 * d - 1), e, &none, &pair);
            let p = Params {
                r: 5,
                sigma: 1.5,
                ..Default::default()
            };
            run.run("blur_x", &p, n, &[I(2, &pair), I(8, &t)]);
            run.run("blur_y", &p, n, &[I(2, &t), I(8, &soft)]);
            let binds = [I(2, &soft), Bind::Values(10, &places)];
            run.run("places", &grid_params, groups(gw, gh), &binds);
            let count = gw * gh;
            let to = (&out, k * count);
            self.follower.run(&mut run, &pair, (&places, count), to);
            pairs.push((pair, 2.0 * *d as f32 - 1.0));
        }
        let stage = gpu.stage(4 * gw * gh * sides.len().max(1));
        Look {
            started: run.start(&out, &stage),
            stage,
            pairs,
        }
    }

    /// Movement of things against the scenery.
    fn things(&self, look: Look, e: f64, blur: f64, strength: f64) -> Result<Things, String> {
        let (hw, hh) = self.half();
        let (gw, gh) = self.nodes();
        let (gpu, n) = (&self.gpu, groups(hw, hh));
        use Bind::Image as I;
        let image = || gpu.image(hw, hh);
        let [t, soft] = [0; 2].map(|_| image());
        let grid_params = self.on_grid();
        let pairs = look.pairs;
        let found = gpu.collect(look.started, &look.stage, |b| -> Vec<f32> {
            let words = b.as_chunks().0.iter();
            words.map(|b| f32::from_le_bytes(*b)).collect()
        })?;
        let found: Vec<Vec<(P2, f32)>> = found
            .chunks(4 * gw * gh)
            .zip(&pairs)
            .map(|(v, (_, sign))| {
                let v = v.as_chunks::<4>().0.iter().enumerate();
                let f: Vec<_> = v
                    .map(|(k, &[x, y, edge, e])| {
                        if edge == 0.0 {
                            return (P2::zeros(), 0.0);
                        }
                        let p = P2::new(
                            ((k % gw * STEP) as f32).min(hw as f32 - 1.0),
                            ((k / gw * STEP) as f32).min(hh as f32 - 1.0),
                        );
                        let sure = (-(e / 0.7).powi(2)).exp() * edge;
                        ((P2::new(x, y) - p) * *sign, sure)
                    })
                    .collect();
                middle(&f, gw)
            })
            .collect();
        let grid = |f: &(dyn Fn(usize) -> f32 + Sync)| Plane::new(gw, gh, |x, y| f(y * gw + x));
        // Both neighbours should show the same movement.
        let (r, cf): (Vec<P2>, Vec<f32>) = (0..gw * gh)
            .map(|k| match &found[..] {
                [a, b] => {
                    let ((p, cp), (q, cq)) = (a[k], b[k]);
                    let r = (p * cp + q * cq + (p + q) * 1e-4) / (cp + cq + 2e-4);
                    let apart = (p - q).norm() * cp.min(cq) / (cp.max(cq) + 1e-4);
                    (r, cp.max(cq) * (-(apart / 3.0).powi(2)).exp())
                }
                [a, ..] => a[k],
                [] => (P2::zeros(), 0.0),
            })
            .unzip();
        let s = 1.0 / STEP as f32;
        let mean = |w: &Plane, sigma: f32| -> [Plane; 2] {
            let n = w.gauss(sigma * s);
            [0, 1].map(|c| {
                let v = grid(&|k| r[k][c] * w.v[k]).gauss(sigma * s);
                grid(&|k| v.v[k] / (n.v[k] + 1e-3))
            })
        };
        let away = |m: &[Plane; 2], k: usize| (r[k] - P2::new(m[0].v[k], m[1].v[k])).norm();
        // The scenery first, then what departs from it.
        let mut far = mean(
            &grid(&|k| if r[k].norm() < 6.0 { cf[k] } else { 0.0 } + 1e-4),
            45.0,
        );
        for _ in 0..2 {
            far = mean(
                &grid(&|k| cf[k] * (-away(&far, k).powi(2)).exp() + 1e-4),
                45.0,
            );
        }
        let trust = grid(&|k| cf[k]);
        let (t10, t40) = (trust.gauss(10.0 * s), trust.gauss(40.0 * s));
        let other = grid(&|k| if away(&far, k) > 1.0 { cf[k] } else { 0.0 });
        let (o10, o40) = (other.gauss(10.0 * s), other.gauss(40.0 * s));
        let moving = grid(&|k| {
            let share = (o10.v[k] + 0.05 * o40.v[k]) / (t10.v[k] + 0.05 * t40.v[k] + 1e-4);
            (share > 0.35) as u8 as f32
        });
        let moving = moving.extreme(1, f32::min).extreme(1, f32::max);
        let near = mean(&grid(&|k| cf[k] + 1e-3), 10.0);
        let spread = grid(&|k| cf[k] * away(&near, k).powi(2)).gauss(10.0 * s);
        let own = [0, 1].map(|c| {
            grid(&|k| {
                if moving.v[k] > 0.0 {
                    near[c].v[k]
                } else {
                    far[c].v[k]
                }
            })
        });
        let r = ((blur as f32 / 4.0 + 3.0).max(6.0) * s) as usize;
        let (wide, narrow) = (moving.extreme(r, f32::max), moving.extreme(r, f32::min));
        let map: Vec<f32> = (0..gw * gh)
            .flat_map(|k| {
                let steady = t10.v[k] > 0.12 && (spread.v[k] / (t10.v[k] + 1e-3)).sqrt() < 1.0;
                let use_ = (moving.v[k] == 0.0 || steady) && wide.v[k] == narrow.v[k];
                [2.0 * own[0].v[k], 2.0 * own[1].v[k], use_ as u8 as f32, 0.0]
            })
            .collect();
        let mut speed: Vec<f32> = map.chunks(4).map(|v| v[0].hypot(v[1])).collect();
        speed.sort_by(f32::total_cmp);
        let map = gpu.upload([gw, gh, 0], 4, &map);
        // The movement found has to explain the neighbours.
        let mut fits = gpu.upload([1, 1, 0], 1, &[0.0]);
        let [detail, missing] = [0; 2].map(|_| image());
        let mut run = gpu.batch();
        for (pair, sign) in &pairs {
            let r = |r: i32| Params {
                r,
                gain: *sign,
                ..grid_params
            };
            run.run("blur_x", &r(24), n, &[I(2, pair), I(8, &t)]);
            run.run("busy", &r(24), n, &[I(2, &t), I(3, pair), I(8, &soft)]);
            run.run("blur_x", &r(24), n, &[I(2, &soft), I(8, &t)]);
            run.run("blur_y", &r(24), n, &[I(2, &t), I(8, &detail)]);
            let binds = [Bind::Sampler, I(3, pair), I(4, &map), I(8, &soft)];
            run.run("miss", &r(0), n, &binds);
            run.run("blur_x", &r(12), n, &[I(2, &soft), I(8, &t)]);
            run.run("blur_y", &r(12), n, &[I(2, &t), I(8, &missing)]);
            let better = gpu.image(gw, gh);
            let binds = [I(2, &fits), I(3, &missing), I(5, &detail), I(8, &better)];
            run.run("fit", &grid_params, groups(gw, gh), &binds);
            fits = better;
        }
        let chart = gpu.image(gw, gh);
        let p = Params {
            gain: strength as f32,
            ..Default::default()
        };
        let binds = [I(2, &fits), I(3, &map), I(8, &chart)];
        run.run("chart", &p, groups(gw, gh), &binds);
        run.submit();
        Ok(Things {
            map: chart,
            size: (gw, gh),
            fast: speed[(speed.len() - 1) * 99 / 100] as f64 * e,
        })
    }

    /// Starts to measure frame `at`, unless that is done or needless. `frames` and `e` (exposures) are those of the frame before,
    /// the frame itself and the one after; the outer ones are missing at cuts.
    pub fn measure(
        &mut self,
        warp: &Warp,
        at: usize,
        k: usize,
        frames: [Option<&Frame>; 3],
        e: [f64; 3],
    ) -> Result<(), String> {
        let Some(frame) = frames[1].filter(|_| !self.jobs.contains_key(&at)) else {
            return Ok(());
        };
        let colour = self.colour.clone();
        let paths = frame.paths.clone().ok_or("a frame without movement")?;
        let wrong = paths.wrong(e[1]);
        let strength = ((wrong - VISIBLE.0) / (VISIBLE.1 - VISIBLE.0)).clamp(0.0, 1.0)
            * warp.support(k).clamp(0.0, 1.0);
        if strength == 0.0 {
            return Ok(());
        }
        for (d, f) in frames.iter().enumerate() {
            if let Some(f) = f {
                self.know(at + d - 1, f, &colour)?;
            }
        }
        let job = Job {
            look: self.look(at, e),
            paths,
            strength,
            e: e[1],
        };
        self.jobs.insert(at, job);
        Ok(())
    }

    /// Frame `at`, once measured, with the blur of the steady camera, or `None`
    /// where it has that already.
    pub fn frame(&mut self, at: usize) -> Result<Option<Values>, String> {
        let Some(job) = self.jobs.remove(&at) else {
            return Ok(None);
        };
        let (paths, strength, e) = (job.paths, job.strength, job.e);
        let colour = &self.colour;
        let blur = paths.length(e);
        let things = self.things(job.look, e, blur, strength)?;
        let (w, h) = self.size;
        let frame = &self.known[&at].frame;
        let [light, stored] = [0; 2].map(|_| self.gpu.image(w, h));
        let mut run = self.gpu.batch();
        colour.light(&mut run, frame, [&light, &stored], (w, h));
        run.submit();
        let change = self.solve(at, e, blur, &things, &light);
        // Where the steady camera blurs more than the real one did, the finest
        // detail has to go as well.
        let blurs = paths.lengths(e);
        let (gw, gh) = paths.grid;
        let share: Vec<f32> = blurs
            .iter()
            .map(|(real, wanted)| ((1.0 + real) / (1.0 + wanted)).min(1.0) as f32)
            .collect();
        let share = self.gpu.upload([gw, gh, 0], 1, &share);
        let map = self.gpu.image(gw, gh);
        let p = Params {
            gain: strength as f32,
            coarse: [things.size.0 as f32, things.size.1 as f32],
            cell: 2.0 * STEP as f32,
            ..Default::default()
        };
        let mut run = self.gpu.batch();
        let binds = [
            Bind::Sampler,
            Bind::Image(2, &share),
            Bind::Image(4, &things.map),
            Bind::Image(8, &map),
        ];
        run.run("finest", &p, groups(gw, gh), &binds);
        run.submit();
        let fine = (&map, (gw, gh));
        let all = [&light, &stored, &change];
        Ok(Some(colour.add(&self.gpu, frame, all, (w, h), fine)))
    }

    fn solve(&self, at: usize, e: f64, blur: f64, things: &Things, source: &Image) -> Image {
        let (gpu, known) = (&self.gpu, &self.known[&at]);
        let (w, h) = self.size;
        let (map, fast) = (&things.map, things.fast);
        // Light samples 1.7 px apart are as good as closer ones.
        let n = 0.6 * blur.max((fast + blur).min(40.0));
        let n = n.ceil().clamp(4.0, 29.0);
        let p = Params {
            e: e as f32,
            n: n as i32,
            coarse: [things.size.0 as f32, things.size.1 as f32],
            cell: 2.0 * STEP as f32,
            ..self.params(known)
        };
        let groups = [w.div_ceil(8), h.div_ceil(8)];
        let new = || gpu.image(w, h);
        let (frame, t, y) = (new(), new(), new());
        let (mut x, z, mut x2) = (new(), new(), new());
        let (mut px, mut py, mut qx, mut qy) = (new(), new(), new(), new());
        use Bind::Image as I;
        let mut run = gpu.batch();
        let soft = Params {
            r: 12,
            gain: SMOOTH,
            ..p
        };
        run.run("blur_x", &soft, groups, &[I(2, source), I(8, &t)]);
        run.run(
            "weigh",
            &soft,
            groups,
            &[I(2, &t), I(3, source), I(8, &frame)],
        );
        run.run("copy", &p, groups, &[I(2, source), I(8, &x), I(9, &z)]);
        let mut t0 = 1.0f64;
        for _ in 0..ROUNDS {
            let binds = [
                Bind::Sampler,
                I(2, &z),
                I(3, &frame),
                I(4, map),
                I(6, &known.real),
                I(8, &t),
            ];
            run.run("residual", &p, groups, &binds);
            let binds = [
                Bind::Sampler,
                I(2, &t),
                I(3, &z),
                I(4, map),
                I(6, &known.real),
                I(8, &y),
            ];
            run.run("back", &p, groups, &binds);
            for _ in 0..2 {
                let binds = [
                    I(2, &y),
                    I(3, &px),
                    I(4, &py),
                    I(5, &frame),
                    I(8, &qx),
                    I(9, &qy),
                ];
                run.run("dual", &p, groups, &binds);
                std::mem::swap(&mut px, &mut qx);
                std::mem::swap(&mut py, &mut qy);
            }
            let t1 = (1.0 + (1.0 + 4.0 * t0 * t0).sqrt()) / 2.0;
            let p = Params {
                gain: ((t0 - 1.0) / t1).min(0.9) as f32,
                ..p
            };
            t0 = t1;
            let binds = [
                I(2, &y),
                I(3, &px),
                I(4, &py),
                I(5, &x),
                I(8, &x2),
                I(9, &z),
            ];
            run.run("advance", &p, groups, &binds);
            std::mem::swap(&mut x, &mut x2);
        }
        run.submit();
        let p = Params {
            r: ((blur + fast.min(20.0)).max(1.6) / 2.0 + 1.0) as i32,
            ..p
        };
        let (out, low, high) = (new(), new(), new());
        let mut run = gpu.batch();
        run.run("range_x", &p, groups, &[I(2, &frame), I(8, &px), I(9, &py)]);
        let binds = [I(2, &px), I(3, &py), I(8, &low), I(9, &high)];
        run.run("range_y", &p, groups, &binds);
        let binds = [
            Bind::Sampler,
            I(2, &x),
            I(3, &frame),
            I(4, map),
            I(6, &known.real),
            I(7, &known.wanted),
            I(8, &out),
            I(12, &low),
            I(13, &high),
        ];
        run.run("change", &p, groups, &binds);
        run.submit();
        out
    }
}

/// Every movement replaced by the median around it; single points go astray.
/// Only every second place was followed; the others get the trust around them.
fn middle(f: &[(P2, f32)], w: usize) -> Vec<(P2, f32)> {
    let h = f.len() / w;
    let mut out = f.to_vec();
    rows(&mut out, w, |y, line| {
        for (x, o) in line.iter_mut().enumerate() {
            let near = (y.saturating_sub(1)..(y + 2).min(h))
                .flat_map(|y| (x.saturating_sub(1)..(x + 2).min(w)).map(move |x| y * w + x));
            let near: Vec<P2> = near.filter(|k| f[*k].1 > 0.05).map(|k| f[k].0).collect();
            if (x + y) % 2 == 1 {
                let beside = [
                    (x > 0).then(|| y * w + x - 1),
                    (x + 1 < w).then_some(y * w + x + 1),
                    (y > 0).then(|| (y - 1) * w + x),
                    (y + 1 < h).then_some((y + 1) * w + x),
                ];
                let (n, sum) = beside
                    .iter()
                    .flatten()
                    .fold((0, 0.0), |(n, s), k| (n + 1, s + f[*k].1));
                o.1 = sum / n as f32;
            }
            if near.len() > 2 {
                o.0 = P2::from_fn(|c, _| {
                    let mut v: Vec<f32> = near.iter().map(|p| p[c]).collect();
                    v.sort_by(f32::total_cmp);
                    v[v.len() / 2]
                });
            }
        }
    });
    out
}

fn shift_image(s: &(Image, [usize; 3])) -> &Image {
    &s.0
}

/// Exposure of every frame of a shot from the evidence of [`Repair::compare`];
/// the shutter rarely changes.
pub fn sequence(evidence: &[Option<Vec<f64>>]) -> Vec<f64> {
    let n = evidence.len();
    // The evidence at `i` is about the frames `i - 1` and `i`.
    let cost = |i: usize, k: usize| -> f64 {
        let of = |i: usize| match evidence.get(i) {
            Some(Some(c)) => c[k],
            _ => 0.0,
        };
        of(i) + of(i + 1) + 1e-6 * (exposure(k) - USUAL).abs()
    };
    let mut total: Vec<f64> = (0..EXPOSURES).map(|k| cost(0, k)).collect();
    let mut from = Vec::new();
    let least = |v: &[f64]| (0..v.len()).min_by(|a, b| v[*a].total_cmp(&v[*b])).unwrap();
    for i in 1..n {
        let best = least(&total);
        let back: Vec<usize> = (0..EXPOSURES)
            .map(|k| {
                if total[k] <= total[best] + JUMP {
                    k
                } else {
                    best
                }
            })
            .collect();
        total = (0..EXPOSURES)
            .map(|k| total[k].min(total[best] + JUMP) + cost(i, k))
            .collect();
        from.push(back);
    }
    let mut k = least(&total);
    let mut out = vec![exposure(k)];
    for back in from.iter().rev() {
        k = back[k];
        out.push(exposure(k));
    }
    out.reverse();
    out.truncate(n);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(pixels: &str, transfer: Option<&str>) -> Info {
        Info {
            width: 32,
            height: 16,
            rate: "30/1".into(),
            fps: 30.0,
            format: Format::holding(pixels).unwrap(),
            range: None,
            matrix: Some("bt709".into()),
            primaries: None,
            transfer: transfer.map(Into::into),
            chroma: None,
            audio: 0,
            dolby_vision: false,
        }
    }

    #[test]
    fn exposure_follows_the_evidence_and_rarely_changes() {
        let for_ = |best: usize| {
            Some(
                (0..EXPOSURES)
                    .map(|k| 0.3 * k.abs_diff(best) as f64)
                    .collect(),
            )
        };
        let mut e = vec![for_(10); 40];
        e[7] = None;
        // One wrong frame does not change the shutter, many do.
        e[12] = for_(8);
        e[20..].fill(for_(4));
        let s = sequence(&e);
        assert_eq!(s.len(), 40);
        assert!(s[..19].iter().all(|x| (x - exposure(10)).abs() < 1e-9));
        assert!(s[21..].iter().all(|x| (x - exposure(4)).abs() < 1e-9));
        assert!((sequence(&[None, None])[0] - USUAL).abs() < 1e-9);
    }

    #[test]
    fn a_change_of_light_reaches_the_stored_picture() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        for (name, transfer) in [
            ("yuv420p", None),
            ("yuv422p10le", Some("arib-std-b67")),
            ("yuv420p10le", Some("smpte2084")),
        ] {
            let c = Colour::of(&info(name, transfer), false);
            let (level, wide) = (1u16 << (c.format.bits - 8), c.format.bytes());
            let one = |v: u16| v.to_le_bytes()[..wide].to_vec();
            let p = c.format.planes(32, 16);
            let mut frame = one(100 * level).repeat(p[0].0 * p[0].1);
            frame.extend(one(110 * level).repeat(p[1].0 * p[1].1));
            frame.extend(one(150 * level).repeat(p[2].0 * p[2].1));
            let all = gpu.upload([2, 2, 0], 1, &[1.0; 4]);
            let stored = gpu.values(c.words());
            gpu.fill(&stored, &frame);
            // Light of grey of the same luma, by the standards.
            let l = (100.0 * level as f64 - c.low as f64) / c.luma as f64;
            let grey = match c.curve {
                Curve::Gamma => l.powf(2.2),
                Curve::Hlg => l * l / 3.0,
                Curve::Pq => {
                    let p = l.powf(1.0 / 78.84375);
                    let q = (p - 0.8359375) / (18.8515625 - 18.6875 * p);
                    10.0 * q.powf(1.0 / 0.1593017578125)
                }
            } as f32;
            for (w, h) in [(32, 16), (16, 8)] {
                let [light, small] = [0; 2].map(|_| gpu.image(w, h));
                let mut run = gpu.batch();
                c.light(&mut run, &stored, [&light, &small], (w, h));
                let seen = gpu.values(2 * w * h);
                let p = Params::default();
                let binds = [Bind::Image(2, &light), Bind::Values(10, &seen)];
                run.run("dump", &p, groups(w, h), &binds);
                let seen = run.read(&seen).unwrap();
                // Red and green of the frame; blue follows from the luma.
                let add = |change: [f32; 3]| {
                    let change: Vec<f32> = (0..w * h)
                        .flat_map(|_| [change[0], change[1], change[2], 0.0])
                        .collect();
                    let change = gpu.upload([w, h, 0], 4, &change);
                    let out = c.add(
                        &gpu,
                        &stored,
                        [&light, &small, &change],
                        (w, h),
                        (&all, (2, 2)),
                    );
                    let stage = gpu.stage(c.words());
                    let run = gpu.batch();
                    run.fetch(&out, &stage, |b| b[..frame.len()].to_vec())
                        .unwrap()
                };
                assert_eq!(add([0.0; 3]), frame);
                let out = add([grey - seen[0], grey - seen[1], 0.0]);
                let v = |k: usize| {
                    let b = &out[k * wide..][..wide];
                    b.iter().rev().fold(0, |s, x| s * 256 + *x as i32)
                };
                // Red and green are now the grey, blue is as before.
                let n = c.format.planes(32, 16);
                let (y, u, r) = (
                    v(0),
                    v(n[0].0 * n[0].1),
                    v(n[0].0 * n[0].1 + n[1].0 * n[1].1),
                );
                let k = level as i32;
                let blue = 2.0 * (1.0 - c.kb) * (-18.0 * k as f32) / c.chroma;
                let luma = c.kb * blue;
                let want = [
                    100.0 * k as f32 + luma * c.luma,
                    128.0 * k as f32 + (blue - luma) / (2.0 * (1.0 - c.kb)) * c.chroma,
                    128.0 * k as f32 - luma / (2.0 * (1.0 - c.kr)) * c.chroma,
                ];
                for (v, want) in [y, u, r].iter().zip(want) {
                    assert!((*v as f32 - want).abs() <= 1.5, "{name} {v} {want}");
                }
            }
        }
    }
}
