//! Repair of the motion blur that camera shake leaves in stabilized video.
//!
//! A frame shows the scene averaged along the path of the real camera. The
//! output needs the average along the path of the steady one. The scene is
//! estimated from the frame alone, and only the difference of the two averages
//! is added: equal blurs change nothing, and the blur of a pan and of moving
//! things stays. Neighbouring frames only serve to measure the exposure time and
//! the movement of things.
use crate::follow::Follower;
use crate::gpu::{Batch, Bind, Gpu, Image, Params};
use crate::video::{Format, Info};
use crate::warp::{NODES, Paths, Warp};
use std::collections::HashMap;
use std::rc::Rc;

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

    fn sample(&self, x: f32, y: f32) -> f32 {
        let side = |x: f32, n: usize| {
            let x = x.clamp(0.0, (n - 1) as f32);
            let k = (x as usize).min(n.max(2) - 2);
            (k, (k + 1).min(n - 1), x - k as f32)
        };
        let ((x0, x1, fx), (y0, y1, fy)) = (side(x, self.w), side(y, self.h));
        (self.at(x0, y0) * (1.0 - fx) + self.at(x1, y0) * fx) * (1.0 - fy)
            + (self.at(x0, y1) * (1.0 - fx) + self.at(x1, y1) * fx) * fy
    }

    fn map(&self, f: impl Fn(f32) -> f32 + Sync) -> Self {
        Plane::new(self.w, self.h, |x, y| f(self.at(x, y)))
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

/// Resampling of a line of `n` px to `m`: first source px and weights.
fn weights(n: usize, m: usize) -> Vec<(usize, Vec<f32>)> {
    let ratio = n as f64 / m as f64;
    let reach = ratio.max(1.0);
    (0..m)
        .map(|k| {
            let c = (k as f64 + 0.5) * ratio - 0.5;
            let (a, b) = ((c - reach).ceil(), (c + reach).floor());
            let at = |x: f64| x.clamp(0.0, n as f64 - 1.0) as usize;
            let first = at(a);
            let mut w = vec![0.0; at(b) - first + 1];
            for x in a as i64..=b as i64 {
                w[at(x as f64) - first] += (1.0 - (x as f64 - c).abs() / reach).max(0.0) as f32;
            }
            let s: f32 = w.iter().sum();
            w.iter_mut().for_each(|x| *x /= s);
            (first, w)
        })
        .collect()
}

fn resize(src: &Plane, w: usize, h: usize) -> Plane {
    if (src.w, src.h) == (w, h) {
        return src.clone();
    }
    let (kx, ky) = (weights(src.w, w), weights(src.h, h));
    let t = Plane::new(w, src.h, |x, y| {
        let (a, k) = &kx[x];
        let row = &src.v[y * src.w + a..];
        k.iter().zip(row).map(|(k, v)| k * v).sum()
    });
    let mut v = vec![0.0; w * h];
    rows(&mut v, w, |y, line| {
        let (a, k) = &ky[y];
        for (j, k) in k.iter().enumerate() {
            for (o, v) in line.iter_mut().zip(&t.v[(a + j) * w..]) {
                *o += k * v;
            }
        }
    });
    Plane { w, h, v }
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

    fn light(self, x: f32) -> f32 {
        let x = x.clamp(0.0, 1.0);
        match self {
            Curve::Gamma => x.powf(2.2),
            Curve::Pq => {
                let p = x.powf(1.0 / 78.84375);
                let q = (p - 0.835_937_5).max(0.0) / (18.851_563 - 18.6875 * p);
                10.0 * q.powf(1.0 / 0.159_301_76)
            }
            Curve::Hlg if x <= 0.5 => x * x / 3.0,
            Curve::Hlg => (((x - 0.559_910_7) / 0.178_832_77).exp() + 0.284_668_92) / 12.0,
        }
    }

    fn stored(self, x: f32) -> f32 {
        let x = x.clamp(0.0, self.top());
        match self {
            Curve::Gamma => x.powf(1.0 / 2.2),
            Curve::Pq => {
                let p = (x / 10.0).powf(0.159_301_76);
                ((0.835_937_5 + 18.851_563 * p) / (1.0 + 18.6875 * p)).powf(78.84375)
            }
            Curve::Hlg if x <= 1.0 / 12.0 => (3.0 * x).sqrt(),
            Curve::Hlg => 0.178_832_77 * (12.0 * x - 0.284_668_92).ln() + 0.559_910_7,
        }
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

    fn plane(&self, frame: &[u8], k: usize) -> Plane {
        let p = self.format.planes(self.size.0, self.size.1);
        let start: usize = p[..k].iter().map(|p| p.0 * p.1).sum();
        let (w, h) = p[k];
        if self.format.bits > 8 {
            let f = &frame[2 * start..];
            Plane::new(w, h, |x, y| {
                let k = 2 * (y * w + x);
                u16::from_le_bytes([f[k], f[k + 1]]) as f32
            })
        } else {
            let f = &frame[start..];
            Plane::new(w, h, |x, y| f[y * w + x] as f32)
        }
    }

    /// Light of the luma.
    fn grey(&self, frame: &[u8], w: usize, h: usize) -> Plane {
        let k = 1.0 / self.curve.top();
        resize(&self.plane(frame, 0), w, h)
            .map(|v| k * self.curve.light((v - self.low) / self.luma))
    }

    /// Light of red, green and blue, and an unused value.
    fn light(&self, frame: &[u8], w: usize, h: usize) -> Vec<f32> {
        let [y, u, v] = [0, 1, 2].map(|k| resize(&self.plane(frame, k), w, h));
        let (kr, kb, zero) = (self.kr, self.kb, self.zero());
        let mut out = vec![0.0; w * h * 4];
        rows(&mut out, w * 4, |r, line| {
            for (x, o) in line.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let l = (y.at(x, r) - self.low) / self.luma;
                let cb = (u.at(x, r) - zero) / self.chroma;
                let cr = (v.at(x, r) - zero) / self.chroma;
                let red = l + 2.0 * (1.0 - kr) * cr;
                let blue = l + 2.0 * (1.0 - kb) * cb;
                let green = (l - kr * red - kb * blue) / (1.0 - kr - kb);
                o[0] = self.curve.light(red);
                o[1] = self.curve.light(green);
                o[2] = self.curve.light(blue);
            }
        });
        out
    }

    /// Adds a change of the light, given at the size `w` x `h`, to the frame.
    /// Detail too fine for that size keeps the share `fine` (a coarse map).
    fn add(
        &self,
        frame: &[u8],
        light: &[f32],
        change: &[f32],
        (w, h): (usize, usize),
        fine: &Plane,
    ) -> Vec<u8> {
        let (kr, kb) = (self.kr, self.kb);
        let mut d = vec![[0.0f32; 3]; w * h];
        rows(&mut d, w, |y, line| {
            for (x, o) in line.iter_mut().enumerate() {
                let k = y * w + x;
                let c = &change[3 * k..][..3];
                if c.iter().all(|c| *c == 0.0) {
                    continue;
                }
                let [r, g, b] = [0, 1, 2].map(|j| {
                    let a = light[4 * k + j];
                    self.curve.stored(a + c[j]) - self.curve.stored(a)
                });
                let l = kr * r + (1.0 - kr - kb) * g + kb * b;
                *o = [
                    l * self.luma,
                    (b - l) / (2.0 * (1.0 - kb)) * self.chroma,
                    (r - l) / (2.0 * (1.0 - kr)) * self.chroma,
                ];
            }
        });
        let max = (256usize << (self.format.bits - 8)) as f32 - 1.0;
        let b = self.format.bytes();
        let mut out = Vec::with_capacity(frame.len());
        for (k, (pw, ph)) in self
            .format
            .planes(self.size.0, self.size.1)
            .into_iter()
            .enumerate()
        {
            let old = self.plane(frame, k);
            let mut d = Plane::new(w, h, |x, y| d[y * w + x][k]);
            if k > 0 {
                // The eye does not see fine colour, only its errors. Where blur is
                // added, the fine colour of the frame has to go, though.
                let soft = d.gauss(3.0);
                let (sx, sy) = (
                    (fine.w - 1) as f32 / w as f32,
                    (fine.h - 1) as f32 / h as f32,
                );
                d = Plane::new(w, h, |x, y| {
                    let a = d.at(x, y);
                    a + (soft.at(x, y) - a) * fine.sample(x as f32 * sx, y as f32 * sy)
                });
            }
            let mut d = resize(&d, pw, ph);
            if pw > w && fine.v.iter().any(|f| *f < 0.99) {
                let coarse = resize(&resize(&old, w, h), pw, ph);
                let (sx, sy) = (
                    (fine.w - 1) as f32 / pw as f32,
                    (fine.h - 1) as f32 / ph as f32,
                );
                d = Plane::new(pw, ph, |x, y| {
                    let keep = fine.sample(x as f32 * sx, y as f32 * sy);
                    d.at(x, y) - (1.0 - keep) * (old.at(x, y) - coarse.at(x, y))
                });
            }
            let mut p = vec![0u8; pw * ph * b];
            rows(&mut p, pw * b, |y, line| {
                for (x, o) in line.chunks_exact_mut(b).enumerate() {
                    let v = (old.at(x, y) + d.at(x, y)).clamp(0.0, max).round();
                    o.copy_from_slice(&(v as u16).to_le_bytes()[..b]);
                }
            });
            out.extend(p);
        }
        out
    }
}

/// What is known about one frame.
struct Known {
    paths: Paths,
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
    follower: Follower,
}

/// Place and forward-backward error of points, for several exposures.
type Tracks = Vec<Vec<Option<(P2, f32)>>>;

/// Movement of things on a grid of [`STEP`] half-size px.
struct Things {
    /// px per frame at the working size.
    own: [Plane; 2],
    /// Where the blur model holds.
    sure: Plane,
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
        }
    }

    fn half(&self) -> (usize, usize) {
        (self.size.0.div_ceil(2), self.size.1.div_ceil(2))
    }

    /// `at` tells frames apart, `k` is the frame within its shot.
    fn know(&mut self, warp: &Warp, at: usize, k: usize, frame: &[u8], colour: &Colour) {
        self.known.retain(|j, _| j.abs_diff(at) <= 2);
        if self.known.contains_key(&at) {
            return;
        }
        let paths = warp.paths(k);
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
        let known = Known {
            real: image(&paths.real, NODES),
            wanted: image(&paths.wanted, NODES),
            near: [0, 1].map(|d| Some(image(std::slice::from_ref(paths.near[d].as_ref()?), 0))),
            grey: gpu.upload([hw, hh, 0], 1, &colour.grey(frame, hw, hh).v),
            paths,
        };
        self.known.insert(at, known);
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

    /// [`Self::pair`] for several exposures, as pictures from 0 to 255.
    fn pictures(&self, at: (usize, usize), e: &[(f64, f64)]) -> Result<Vec<[Plane; 2]>, String> {
        let (hw, hh) = self.half();
        let none = (self.gpu.upload([1, 1, 1], 4, &[0.0; 4]), [1; 3]);
        let out = self.gpu.values(2 * hw * hh * e.len());
        let t = self.gpu.image(hw, hh);
        let mut run = self.gpu.batch();
        for (k, e) in e.iter().enumerate() {
            self.pair(&mut run, at, *e, &none, &t);
            let p = Params {
                off: (2 * hw * hh * k) as u32,
                ..Default::default()
            };
            let n = [hw.div_ceil(8), hh.div_ceil(8)];
            run.run("dump", &p, n, &[Bind::Image(2, &t), Bind::Values(10, &out)]);
        }
        let v = run.read(&out)?;
        Ok(v.chunks(2 * hw * hh)
            .map(|v| [0, 1].map(|c| Plane::new(hw, hh, |x, y| v[2 * (y * hw + x) + c])))
            .collect())
    }

    /// Follows points (half-size px) from the first of [`Self::pictures`] to the
    /// second.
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
        warp: &Warp,
        at: usize,
        k: usize,
        frames: [&[u8]; 2],
        colour: &Colour,
    ) -> Result<Option<Vec<f64>>, String> {
        self.know(warp, at - 1, k - 1, frames[0], colour);
        self.know(warp, at, k, frames[1], colour);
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

    /// Movement of things against the scenery, from the frames around.
    fn things(&self, i: usize, e: [f64; 3], blur: f64) -> Result<Things, String> {
        let (hw, hh) = self.half();
        let (gw, gh) = (hw.div_ceil(STEP) + 1, hh.div_ceil(STEP) + 1);
        let mut found = Vec::new();
        for d in 0..2 {
            if self.known[&i].near[d].is_none() {
                continue;
            }
            let j = i + 2 * d - 1;
            let Some([a, b]) = self.pictures((i, j), &[(e[1], e[2 * d])])?.pop() else {
                continue;
            };
            let soft = a.gauss(1.5);
            let edges = Plane::new(hw, hh, |x, y| {
                let at = |dx: i32, dy: i32| {
                    let x = (x as i32 + dx).clamp(0, hw as i32 - 1) as usize;
                    soft.at(x, (y as i32 + dy).clamp(0, hh as i32 - 1) as usize)
                };
                let gx =
                    at(1, -1) - at(-1, -1) + 2.0 * (at(1, 0) - at(-1, 0)) + at(1, 1) - at(-1, 1);
                let gy =
                    at(-1, 1) - at(-1, -1) + 2.0 * (at(0, 1) - at(0, -1)) + at(1, 1) - at(1, -1);
                (gx.hypot(gy) / 20.0).min(1.0)
            });
            let edges = resize(&edges, gw - 1, gh - 1);
            let sign = 2.0 * d as f32 - 1.0;
            let edge = |k: usize| edges.at((k % gw).min(gw - 2), (k / gw).min(gh - 2));
            let on: Vec<usize> = (0..gw * gh).filter(|k| edge(*k) > 0.02).collect();
            let points: Vec<P2> = on
                .iter()
                .map(|k| {
                    P2::new(
                        ((k % gw * STEP) as f32).min(hw as f32 - 1.0),
                        ((k / gw * STEP) as f32).min(hh as f32 - 1.0),
                    )
                })
                .collect();
            let mut f = vec![(P2::zeros(), 0.0f32); gw * gh];
            let tracks = self.follow((i, j), &[(e[1], e[2 * d])], &points)?.remove(0);
            for ((k, p), q) in on.iter().zip(&points).zip(tracks) {
                if let Some((q, e)) = q {
                    f[*k] = ((q - p) * sign, (-(e / 0.7).powi(2)).exp() * edge(*k));
                }
            }
            found.push((middle(&f, gw), a, b, sign));
        }
        let grid = |f: &(dyn Fn(usize) -> f32 + Sync)| Plane::new(gw, gh, |x, y| f(y * gw + x));
        // Both neighbours should show the same movement.
        let (r, cf): (Vec<P2>, Vec<f32>) = (0..gw * gh)
            .map(|k| match &found[..] {
                [a, b] => {
                    let ((p, cp), (q, cq)) = (a.0[k], b.0[k]);
                    let r = (p * cp + q * cq + (p + q) * 1e-4) / (cp + cq + 2e-4);
                    let apart = (p - q).norm() * cp.min(cq) / (cp.max(cq) + 1e-4);
                    (r, cp.max(cq) * (-(apart / 3.0).powi(2)).exp())
                }
                [a, ..] => a.0[k],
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
        // The movement found has to explain the neighbours.
        let mut fits = grid(&|_| 0.0);
        for (_, a, b, sign) in &found {
            let soft = a.gauss(8.0);
            let detail = Plane::new(hw, hh, |x, y| (a.at(x, y) - soft.at(x, y)).abs()).gauss(8.0);
            let miss = Plane::new(hw, hh, |x, y| {
                let (gx, gy) = (x as f32 * s, y as f32 * s);
                let d = [0, 1].map(|c| own[c].sample(gx, gy) * sign);
                (b.sample(x as f32 + d[0], y as f32 + d[1]) - a.at(x, y)).abs()
            })
            .gauss(4.0);
            let fit = Plane::new(gw, gh, |x, y| {
                let (x, y) = ((x * STEP).min(hw - 1), (y * STEP).min(hh - 1));
                (-(miss.at(x, y) / (4.0 + 0.45 * detail.at(x, y))).powi(4)).exp()
            });
            fits = grid(&|k| fits.v[k].max(fit.v[k]));
        }
        let sure = grid(&|k| {
            let steady = t10.v[k] > 0.12 && (spread.v[k] / (t10.v[k] + 1e-3)).sqrt() < 1.0;
            let use_ = (moving.v[k] == 0.0 || steady) && wide.v[k] == narrow.v[k];
            if use_ { fits.v[k] } else { 0.0 }
        });
        Ok(Things {
            own: own.map(|p| p.map(|v| 2.0 * v)),
            sure,
        })
    }

    /// Frame `at` with the blur of the steady camera, or `None` where it has
    /// that already. `frames` and `e` (exposures) are those of the frame before,
    /// the frame itself and the one after; the outer ones are missing at cuts.
    pub fn frame(
        &mut self,
        warp: &Warp,
        at: usize,
        k: usize,
        frames: [Option<&[u8]>; 3],
        e: [f64; 3],
    ) -> Result<Option<Vec<u8>>, String> {
        let colour = self.colour.clone();
        let Some(frame) = frames[1] else {
            return Ok(None);
        };
        self.know(warp, at, k, frame, &colour);
        let wrong = self.known[&at].paths.wrong(e[1]);
        let strength = ((wrong - VISIBLE.0) / (VISIBLE.1 - VISIBLE.0)).clamp(0.0, 1.0)
            * warp.support(k).clamp(0.0, 1.0);
        if strength == 0.0 {
            return Ok(None);
        }
        for d in [0, 2] {
            if let Some(f) = frames[d] {
                self.know(warp, at + d - 1, k + d - 1, f, &colour);
            }
        }
        let blur = self.known[&at].paths.length(e[1]);
        let things = self.things(at, e, blur)?;
        let (w, h) = self.size;
        let light = colour.light(frame, w, h);
        let change = self.solve(at, e[1], blur, strength, &things, &light)?;
        // Where the steady camera blurs more than the real one did, the finest
        // detail has to go as well.
        let paths = &self.known[&at].paths;
        let blurs = paths.lengths(e[1]);
        let (gw, gh) = paths.grid;
        let cell = Paths::CELL as f32 / (2 * STEP) as f32;
        let fine = Plane::new(gw, gh, |x, y| {
            let (real, wanted) = blurs[y * gw + x];
            let share = ((1.0 + real) / (1.0 + wanted)).min(1.0) as f32;
            let sure = things.sure.sample(x as f32 * cell, y as f32 * cell);
            1.0 - strength as f32 * sure * (1.0 - share)
        });
        Ok(Some(colour.add(frame, &light, &change, (w, h), &fine)))
    }

    fn solve(
        &self,
        at: usize,
        e: f64,
        blur: f64,
        strength: f64,
        things: &Things,
        light: &[f32],
    ) -> Result<Vec<f32>, String> {
        let (gpu, known) = (&self.gpu, &self.known[&at]);
        let (w, h) = self.size;
        let sure = &things.sure;
        let mut speed: Vec<f32> = (0..sure.v.len())
            .map(|k| things.own[0].v[k].hypot(things.own[1].v[k]) * e as f32)
            .collect();
        speed.sort_by(f32::total_cmp);
        let fast = speed[(speed.len() - 1) * 99 / 100] as f64;
        // Fade the repair out towards places without a blur model.
        let apply = sure.extreme(1, f32::min);
        let apply = Plane::new(sure.w, sure.h, |x, y| {
            let line = |a: usize, n: usize| a.saturating_sub(1)..(a + 2).min(n);
            let v = line(y, sure.h).flat_map(|y| line(x, sure.w).map(move |x| (x, y)));
            v.map(|(x, y)| apply.at(x, y)).sum::<f32>() / 9.0
        });
        let map: Vec<f32> = (0..sure.v.len())
            .flat_map(|k| {
                [
                    things.own[0].v[k],
                    things.own[1].v[k],
                    sure.v[k],
                    apply.v[k] * strength as f32,
                ]
            })
            .collect();
        let map = gpu.upload([sure.w, sure.h, 0], 4, &map);
        let n = blur.max((fast + blur).min(40.0)).ceil().clamp(4.0, 48.0);
        let p = Params {
            e: e as f32,
            n: n as i32,
            coarse: [sure.w as f32, sure.h as f32],
            cell: 2.0 * STEP as f32,
            ..self.params(known)
        };
        let groups = [w.div_ceil(8), h.div_ceil(8)];
        let source = gpu.upload([w, h, 0], 4, light);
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
        run.run("blur_x", &soft, groups, &[I(2, &source), I(8, &t)]);
        run.run(
            "weigh",
            &soft,
            groups,
            &[I(2, &t), I(3, &source), I(8, &frame)],
        );
        run.run("copy", &p, groups, &[I(2, &source), I(8, &x), I(9, &z)]);
        let mut t0 = 1.0f64;
        for _ in 0..ROUNDS {
            let binds = [
                Bind::Sampler,
                I(2, &z),
                I(3, &frame),
                I(4, &map),
                I(6, &known.real),
                I(8, &t),
            ];
            run.run("residual", &p, groups, &binds);
            let binds = [
                Bind::Sampler,
                I(2, &t),
                I(3, &z),
                I(4, &map),
                I(6, &known.real),
                I(8, &y),
            ];
            run.run("back", &p, groups, &binds);
            for _ in 0..4 {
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
        let out = gpu.values(3 * w * h);
        let (low, high) = (new(), new());
        let mut run = gpu.batch();
        run.run("range_x", &p, groups, &[I(2, &frame), I(8, &px), I(9, &py)]);
        let binds = [I(2, &px), I(3, &py), I(8, &low), I(9, &high)];
        run.run("range_y", &p, groups, &binds);
        let binds = [
            Bind::Sampler,
            I(2, &x),
            I(3, &frame),
            I(4, &map),
            I(6, &known.real),
            I(7, &known.wanted),
            Bind::Values(10, &out),
            I(12, &low),
            I(13, &high),
        ];
        run.run("change", &p, groups, &binds);
        run.read(&out)
    }
}

/// Every movement replaced by the median around it; single points go astray.
fn middle(f: &[(P2, f32)], w: usize) -> Vec<(P2, f32)> {
    let h = f.len() / w;
    let mut out = f.to_vec();
    rows(&mut out, w, |y, line| {
        for (x, o) in line.iter_mut().enumerate() {
            let near = (y.saturating_sub(1)..(y + 2).min(h))
                .flat_map(|y| (x.saturating_sub(1)..(x + 2).min(w)).map(move |x| y * w + x));
            let near: Vec<P2> = near.filter(|k| f[*k].1 > 0.05).map(|k| f[k].0).collect();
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
    fn curves_are_inverse() {
        for c in [Curve::Gamma, Curve::Pq, Curve::Hlg] {
            assert!((c.light(1.0) - c.top()).abs() < 1e-2 * c.top());
            for k in 1..20 {
                let x = k as f32 / 20.0;
                assert!((c.stored(c.light(x)) - x).abs() < 2e-3, "{x}");
            }
        }
    }

    #[test]
    fn a_change_of_light_reaches_the_stored_picture() {
        for (name, transfer) in [("yuv420p", None), ("yuv422p10le", Some("arib-std-b67"))] {
            let c = Colour::of(&info(name, transfer), false);
            let level = 1u16 << (c.format.bits - 8);
            let one = |v: u16| v.to_le_bytes()[..c.format.bytes()].to_vec();
            let p = c.format.planes(32, 16);
            let mut frame = one(100 * level).repeat(p[0].0 * p[0].1);
            frame.extend(one(110 * level).repeat(p[1].0 * p[1].1));
            frame.extend(one(150 * level).repeat(p[2].0 * p[2].1));
            let all = Plane::new(2, 2, |_, _| 1.0);
            for (w, h) in [(32, 16), (16, 8)] {
                let light = c.light(&frame, w, h);
                assert_eq!(
                    c.add(&frame, &light, &vec![0.0; 3 * w * h], (w, h), &all),
                    frame
                );
                // Towards grey of the same stored luma.
                let l = (100.0 * level as f32 - c.low) / c.luma;
                let grey = c.curve.light(l);
                let change: Vec<f32> = light
                    .chunks(4)
                    .flat_map(|p| [grey - p[0], grey - p[1], grey - p[2]])
                    .collect();
                let out = c.add(&frame, &light, &change, (w, h), &all);
                for (k, want) in [(0, 100), (1, 128), (2, 128)] {
                    let v = c.plane(&out, k).v;
                    let off = |v: &f32| (v - want as f32 * level as f32).abs();
                    assert!(v.iter().all(|v| off(v) <= 1.0), "{name} {k} {}", v[0]);
                }
            }
        }
    }

    #[test]
    fn resizing_keeps_a_slope() {
        let p = Plane::new(64, 32, |x, y| 2.0 * x as f32 + y as f32);
        for (w, h) in [(32, 16), (45, 23), (128, 64)] {
            let q = resize(&p, w, h);
            let (x, y) = (w / 2, h / 2);
            let at = |k: usize, n: f32, m: usize| (k as f32 + 0.5) * n / m as f32 - 0.5;
            let want = 2.0 * at(x, 64.0, w) + at(y, 32.0, h);
            assert!((q.at(x, y) - want).abs() < 0.05);
        }
    }
}
