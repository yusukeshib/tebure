//! The tone curve of the camera, from its own blur.
//!
//! Light adds up during an exposure, stored values do not. A straight edge that
//! the camera swept over therefore becomes a ramp whose shape in light is known
//! from the movement; what is seen instead shows the curve. An error of the
//! movement bends rising and falling edges alike, a wrong curve bends them
//! oppositely, so both can be told apart.
//!
//! The curve is gamma 2.2 with a slope corrected by a factor exp(c), c linear
//! between [`NODES`]. How far c may go is found from the clip as well: without
//! evidence it stays zero.
use crate::blur::rows;
use crate::warp::Paths;
use nalgebra::{SMatrix, SVector};
use std::collections::HashMap;

const GAMMA: f64 = 2.2;
const NODES: [f64; K] = [0.0, 0.4, 0.6, 0.75, 0.85, 0.93, 1.0];
const K: usize = 7;
/// Steps of the tables for the shaders and of the finer one here.
const STEPS: usize = 64;
const FINE: usize = 1024;

/// Half length (px) of the profiles across an edge.
const M: usize = 21;
const N: usize = 2 * M + 1;
/// Times during the exposure.
const T: usize = 24;
/// Unknowns of a profile (place, both sides, softness) and of all profiles of a
/// frame in one direction (length of the way, two bends).
const OWN: usize = 4;
const WAY: usize = 3;
/// Usual softness of an edge, the logarithm of the width (px) of a Gaussian, and
/// how far it departs from that.
const WIDTH: (f64, f64) = (0.0, 0.5);
const ALL: usize = WAY + K;

/// Px between the lines searched.
const LINES: usize = 4;
/// Px at a side that belong to no ramp, and px a ramp may be softer.
const SIDE: usize = 5;
const SOFT: f64 = 3.0;
/// Px from the middle of a profile to that of its edge.
const OFF: usize = 5;
/// Half length (px) of a ramp: several px, and room for both sides.
const RAMP: (f64, f64) = (3.0, (M - SIDE) as f64 - SOFT);
/// Smallest step of an edge, largest change of its colour, and largest way back
/// within it, a share of the step.
const STEP: f64 = 0.1;
const COLOUR: f64 = 0.05;
const BACK: f64 = 0.06;
/// Brightest value: above it light may be clipped, and a value says only that
/// there was at least as much.
const BRIGHT: f64 = 1.0 - 7.0 / 255.0;
/// Largest variation of the light of a side, a share of the step, on top of the
/// error of the frame.
const FLAT: f64 = 0.04;
const ERROR: f64 = 2.0 / 255.0;
/// Most light of a clipped side, in units of the brightest value.
const MUCH: f64 = 50.0;
/// Most profiles from one place, before and after the look at their sides.
const KEEP: usize = 20_000;
const MOST: usize = 1000;
/// Px of the parts of the picture in which edges may be the same ones.
const TILE: usize = 240;
/// Px share their error with their neighbours.
const SHARED: f64 = 10.0;
/// Width of the prior while the reliability of the profiles is measured.
const WIDE: f64 = 2.0;
const ROUNDS: usize = 3;
/// Stored values between which the shares of light are compared.
const LEVELS: [f64; 6] = [100.0, 150.0, 200.0, 220.0, 235.0, 246.0];

type Nodes = SVector<f64, K>;
/// Block and tile.
type Place = (usize, usize);
type Square = SMatrix<f64, K, K>;

/// Light for every stored value, both from 0 to 1.
#[derive(Clone, Debug, PartialEq)]
pub struct Tone {
    /// Ratios to gamma 2.2: of the light over the stored value, of the stored
    /// value over that of the gamma, and of the slope over the stored value.
    pub ratios: [Vec<f32>; 3],
}

impl Default for Tone {
    fn default() -> Self {
        Tone {
            ratios: [0; 3].map(|_| vec![1.0; STEPS + 1]),
        }
    }
}

impl Tone {
    fn new(c: &Nodes) -> Self {
        let t = Table::new(c);
        let at = |j: usize| j as f64 / STEPS as f64;
        let each = FINE / STEPS;
        let first = t.slope0[0];
        let light = |j: usize| match j {
            0 => first,
            _ => t.light[j * each] / at(j).powf(GAMMA),
        };
        let root: Vec<f64> = t.light.iter().map(|l| l.powf(1.0 / GAMMA)).collect();
        let stored = |j: usize| {
            if j == 0 {
                return first.powf(-1.0 / GAMMA);
            }
            let i = root.partition_point(|r| *r <= at(j)).clamp(1, FINE) - 1;
            let s = (at(j) - root[i]) / (root[i + 1] - root[i]);
            (i as f64 + s) / FINE as f64 / at(j)
        };
        let all = |f: &dyn Fn(usize) -> f64| (0..=STEPS).map(|j| f(j) as f32).collect();
        Tone {
            ratios: [all(&light), all(&stored), all(&|j| t.slope0[j * each])],
        }
    }

    /// Light of a stored value.
    pub fn light(&self, v: f32) -> f32 {
        let x = v.clamp(0.0, 1.0) * STEPS as f32;
        let i = (x as usize).min(STEPS - 1);
        let r = &self.ratios[0];
        v.max(0.0).powf(GAMMA as f32) * (r[i] + (r[i + 1] - r[i]) * (x - i as f32))
    }

    /// The tables as they lie in the uniform values of the shaders.
    pub fn bytes(&self) -> Vec<u8> {
        let all = self.ratios.iter().flatten();
        let mut v: Vec<u8> = all.flat_map(|x| x.to_le_bytes()).collect();
        v.resize(v.len().next_multiple_of(16), 0);
        v
    }
}

/// Shares of the nodes at a stored value.
fn hats(v: f64) -> Nodes {
    let i = NODES.partition_point(|n| *n <= v).clamp(1, K - 1);
    let s = (v - NODES[i - 1]) / (NODES[i] - NODES[i - 1]);
    let mut h = Nodes::zeros();
    h[i - 1] = 1.0 - s;
    h[i] = s;
    h
}

/// A curve at [`FINE`] steps.
struct Table {
    light: Vec<f64>,
    /// Slope over that of the gamma, and the slope.
    slope0: Vec<f64>,
    slope: Vec<f64>,
    /// Change of the light with the nodes.
    by: Vec<Nodes>,
}

impl Table {
    fn new(c: &Nodes) -> Self {
        let at = |i: usize| i as f64 / FINE as f64;
        let mut light = vec![0.0];
        let mut by = vec![Nodes::zeros()];
        for i in 0..FINE {
            let h = hats((at(i) + at(i + 1)) / 2.0);
            let d = (at(i + 1).powf(GAMMA) - at(i).powf(GAMMA)) * h.dot(c).exp();
            light.push(light[i] + d);
            by.push(by[i] + h * d);
        }
        let (top, last) = (light[FINE], by[FINE]);
        light.iter_mut().for_each(|l| *l /= top);
        for (b, l) in by.iter_mut().zip(&light) {
            *b = (*b - last * *l) / top;
        }
        let slope0: Vec<f64> = (0..=FINE).map(|i| hats(at(i)).dot(c).exp() / top).collect();
        let slope = |(i, s): (usize, &f64)| GAMMA * at(i).max(1e-3).powf(GAMMA - 1.0) * s;
        Table {
            slope: slope0.iter().enumerate().map(slope).collect(),
            light,
            slope0,
            by,
        }
    }

    fn place(v: f64) -> (usize, f64) {
        let x = v.clamp(0.0, 1.0) * FINE as f64;
        let i = (x as usize).min(FINE - 1);
        (i, x - i as f64)
    }

    fn at(t: &[f64], v: f64) -> f64 {
        let (i, s) = Self::place(v);
        t[i] + (t[i + 1] - t[i]) * s
    }

    fn change(&self, v: f64) -> Nodes {
        let (i, s) = Self::place(v);
        self.by[i] * (1.0 - s) + self.by[i + 1] * s
    }

    fn stored(&self, l: f64) -> f64 {
        let i = self.light.partition_point(|x| *x <= l).clamp(1, FINE) - 1;
        let (a, b) = (self.light[i], self.light[i + 1]);
        (i as f64 + ((l - a) / (b - a)).clamp(0.0, 1.0)) / FINE as f64
    }

    /// Shares of the light between [`LEVELS`].
    fn shares(&self) -> SVector<f64, 5> {
        let l = LEVELS.map(|v| Self::at(&self.light, v / 255.0));
        SVector::from_fn(|i, _| (l[i + 1] - l[i]) / (l[5] - l[0]))
    }
}

/// Stored values across an edge and the way of the scene across it.
struct Profile {
    v: [f32; N],
    way: [f32; T],
    /// Part of the picture it lies in.
    tile: usize,
}

/// A picture of one frame: green, and red without green, from 0 to 1.
pub struct Picture {
    pub size: (usize, usize),
    pub green: Vec<f32>,
    pub colour: Vec<f32>,
}

/// Profiles from one frame in one direction.
struct Group {
    block: usize,
    all: Vec<Profile>,
}

fn time(k: usize) -> f64 {
    (k as f64 + 0.5) / (T / 2) as f64 - 1.0
}

/// Numbers in a fixed order without pattern.
fn mixed(k: u64) -> u64 {
    let k = (k ^ (k >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let k = (k ^ (k >> 27)).wrapping_mul(0x94d049bb133111eb);
    k ^ (k >> 31)
}

/// Collects edges, then finds the curve.
#[derive(Default)]
pub struct Search {
    groups: Vec<Group>,
}

/// First px whose value is past the middle between the sides, from the middle
/// of the profile.
fn middle(v: &[f32; N], a: f64, b: f64) -> i64 {
    let past = |x: &f32| (*x as f64 - a) / (b - a) > 0.5;
    v.iter().position(past).unwrap_or(0) as i64 - M as i64
}

fn ends(v: &[f32; N]) -> (f64, f64) {
    let mean = |v: &[f32]| v.iter().sum::<f32>() as f64 / SIDE as f64;
    (mean(&v[..SIDE]), mean(&v[N - SIDE..]))
}

impl Search {
    /// Looks for edges in a frame of the block `block` (frames that are near each
    /// other). `e` is the exposure as a share of the frame time.
    pub fn add(&mut self, block: usize, picture: &Picture, paths: &Paths, e: f64) {
        let (w, h) = picture.size;
        for down in [true, false] {
            let (len, wide) = if down { (h, w) } else { (w, h) };
            let edge = M + SIDE + SOFT as usize;
            if len <= 2 * edge {
                continue;
            }
            let lines = (len - 2 * edge).div_ceil(LINES);
            let mut found: Vec<Vec<Profile>> = (0..lines).map(|_| Vec::new()).collect();
            rows(&mut found, 1, |l, out| {
                let y = edge + l * LINES;
                let index = |k: usize, x: usize| match down {
                    true => (y + k - M) * w + x,
                    false => x * w + y + k - M,
                };
                for x in 0..wide {
                    let v: [f32; N] = std::array::from_fn(|k| picture.green[index(k, x)]);
                    let (a, b) = ends(&v);
                    if (b - a).abs() < STEP {
                        continue;
                    }
                    let c = middle(&v, a, b);
                    let back = |p: &[f32]| (p[1] - p[0]) as f64 / (b - a) < -BACK;
                    if c.unsigned_abs() as usize > OFF || v.windows(2).any(back) {
                        continue;
                    }
                    let (mut low, mut high) = (f32::MAX, f32::MIN);
                    for k in (0..N).filter(|k| v[*k] as f64 <= BRIGHT) {
                        let q = picture.colour[index(k, x)];
                        (low, high) = (low.min(q), high.max(q));
                    }
                    if (high - low) as f64 > COLOUR {
                        continue;
                    }
                    let p = if down { [x, y] } else { [y, x] };
                    let p = nalgebra::Vector2::new(p[0] as f64, p[1] as f64);
                    let during = paths.during(p).map(|p| if down { p.y } else { p.x });
                    let way = |t: f64| {
                        let z = (t * e / 2.0 + 0.5) * (during.len() - 1) as f64;
                        let i = (z as usize).min(during.len() - 2);
                        during[i] + (during[i + 1] - during[i]) * (z - i as f64)
                    };
                    let half = (way(1.0) - way(-1.0)).abs() / 2.0;
                    if half <= RAMP.0 || half >= RAMP.1 {
                        continue;
                    }
                    let way: [f64; T] = std::array::from_fn(|k| -way(time(k)));
                    let mean = way.iter().sum::<f64>() / T as f64;
                    out[0].push(Profile {
                        v,
                        way: way.map(|z| (z - mean) as f32),
                        tile: (p.y as usize / TILE) << 16 | (p.x as usize / TILE),
                    });
                }
            });
            let all: Vec<_> = found.into_iter().flatten().collect();
            if !all.is_empty() {
                let all = pick(all, KEEP / 4);
                self.groups.push(Group { block, all });
            }
        }
    }

    /// The curve, or nothing where too few edges were seen.
    pub fn find(&self) -> Option<Tone> {
        let c = self.nodes()?;
        Some(Tone::new(&c))
    }

    fn nodes(&self) -> Option<Nodes> {
        let mut c = Nodes::zeros();
        for _ in 0..ROUNDS {
            c = Fit::new(self.usable(&Table::new(&c)))?.curve();
        }
        Some(c)
    }

    /// The profiles with even sides, as seen with the curve `t`.
    fn usable(&self, t: &Table) -> Vec<Lot<'_>> {
        let blocks = self.groups.iter().map(|g| g.block + 1).max().unwrap_or(0);
        let mut out = Vec::new();
        for block in 0..blocks {
            let mut all = Vec::new();
            for (g, group) in self.groups.iter().enumerate() {
                if group.block == block {
                    let even = group.all.iter().filter(|p| even(p, t));
                    all.extend(even.map(|p| (g, p)));
                }
            }
            let mut all = pick(all, MOST);
            all.sort_by_key(|(g, _)| *g);
            for part in all.chunk_by(|a, b| a.0 == b.0) {
                out.push(Lot {
                    block,
                    way: [1.0, 0.0, 0.0].into(),
                    all: part.iter().map(|(_, p)| Edge::new(p)).collect(),
                });
            }
        }
        out
    }
}

/// At most `n` of them, without preference.
fn pick<T>(all: Vec<T>, n: usize) -> Vec<T> {
    if all.len() <= n {
        return all;
    }
    let mut v: Vec<_> = all.into_iter().enumerate().collect();
    v.sort_by_cached_key(|(k, _)| mixed(*k as u64 + 1));
    v.truncate(n);
    v.into_iter().map(|(_, x)| x).collect()
}

fn even(p: &Profile, t: &Table) -> bool {
    let (a, b) = ends(&p.v);
    let c = middle(&p.v, a, b) as f64;
    let half = (p.way[T - 1] - p.way[0]).abs() as f64 / 2.0 * T as f64 / (T - 1) as f64;
    let light = |v: f64| Table::at(&t.light, v);
    let step = (light(b) - light(a)).abs();
    let fits = |of: &dyn Fn(f64) -> bool| {
        let side = (0..N).filter(|k| of(*k as f64 - M as f64));
        let v: Vec<f64> = side.map(|k| (p.v[k] as f64).min(BRIGHT)).collect();
        if v.len() < SIDE {
            return false;
        }
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let (low, high) = v
            .iter()
            .fold((f64::MAX, f64::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
        light(high) - light(low) < FLAT * step + ERROR * Table::at(&t.slope, mean)
    };
    fits(&|x| x < c - half - SOFT) && fits(&|x| x > c + half + SOFT)
}

/// Share of a Gaussian below `x`, and its height there.
fn bell(x: f64) -> (f64, f64) {
    if x.abs() > 6.0 {
        return ((x > 0.0) as u8 as f64, 0.0);
    }
    let height = (-0.5 * x * x).exp() * 0.3989422804014327;
    // Abramowitz and Stegun 26.2.17.
    let t = 1.0 / (1.0 + 0.2316419 * x.abs());
    let p = [
        1.330274429,
        -1.821255978,
        1.781477937,
        -0.356563782,
        0.31938153,
    ];
    let above = height * t * p.iter().fold(0.0, |s, p| s * t + p);
    (if x > 0.0 { 1.0 - above } else { above }, height)
}

/// A profile and what is known about its edge.
struct Edge<'a> {
    seen: &'a Profile,
    /// The side whose light is clipped.
    clipped: Option<usize>,
    /// Place, the stored values of both sides (the light of a clipped one), and
    /// the softness.
    own: SVector<f64, OWN>,
    reduced: Reduced,
    weight: f64,
}

/// Equations of a profile for the unknowns it shares, its own eliminated.
#[derive(Clone, Default)]
struct Reduced {
    square: SMatrix<f64, ALL, ALL>,
    right: SVector<f64, ALL>,
    /// Own unknowns: their step, and how it changes with the others.
    step: SVector<f64, OWN>,
    by: SMatrix<f64, OWN, ALL>,
    /// Root mean square of what is left.
    left: f64,
}

impl<'a> Edge<'a> {
    fn new(seen: &'a Profile) -> Self {
        let (a, b) = ends(&seen.v);
        let u = |k: usize| (seen.v[k] as f64 - a) / (b - a);
        // Middle of the slope.
        let place: f64 = (0..N)
            .map(|k| {
                let (l, r) = (k.saturating_sub(1), (k + 1).min(N - 1));
                (k as f64 - M as f64) * (u(r) - u(l)) / (r - l) as f64
            })
            .sum();
        let bright = if a > b { 0 } else { 1 };
        let clipped = seen.v.iter().any(|v| *v as f64 > BRIGHT).then_some(bright);
        let mut sides = [a, b];
        if let Some(i) = clipped {
            sides[i] = 1.0;
        }
        Edge {
            seen,
            clipped,
            own: [place.clamp(-8.0, 8.0), sides[0], sides[1], WIDTH.0].into(),
            reduced: Reduced::default(),
            weight: 0.0,
        }
    }

    fn reduce(&mut self, way: &SVector<f64, WAY>, t: &Table) {
        let [place, a, b, width] = self.own.into();
        let soft = width.exp();
        let most = self.seen.way.iter().fold(0.0, |m: f32, z| m.max(z.abs())) as f64;
        let bends: [[f64; 2]; T] = std::array::from_fn(|k| {
            let x = time(k);
            [most * (x * x - 1.0 / 3.0), most * (x * x * x - 0.6 * x)]
        });
        let at: [f64; T] = std::array::from_fn(|k| {
            place + way[0] * self.seen.way[k] as f64 + way[1] * bends[k][0] + way[2] * bends[k][1]
        });
        // Light of a side, its slope and its change with the curve.
        let side = |i: usize, v: f64| match self.clipped == Some(i) {
            true => (v, 1.0, Nodes::zeros()),
            false => (Table::at(&t.light, v), Table::at(&t.slope, v), t.change(v)),
        };
        let ((la, sa, ca), (lb, sb, cb)) = (side(0, a), side(1, b));
        let mut own = SMatrix::<f64, OWN, OWN>::zeros();
        let mut cross = SMatrix::<f64, OWN, ALL>::zeros();
        let mut own_right = SVector::<f64, OWN>::zeros();
        let r = &mut self.reduced;
        (r.square, r.right) = (Default::default(), Default::default());
        let (mut left, mut say) = (0.0, 0.0);
        for k in 0..N {
            let x = k as f64 - M as f64;
            // Share of the exposure for which the second side was seen here, and
            // its changes with the place, the length, both bends and softness.
            let (mut p, mut d) = (0.0, [0.0; 5]);
            for j in 0..T {
                let z = (x - at[j]) / soft;
                let (whole, bell) = bell(z);
                p += whole;
                d[0] -= bell;
                d[1] -= bell * self.seen.way[j] as f64;
                d[2] -= bell * bends[j][0];
                d[3] -= bell * bends[j][1];
                d[4] -= bell * z * soft;
            }
            p /= T as f64;
            d.iter_mut().for_each(|d| *d /= T as f64 * soft);
            let y = t.stored((la + (lb - la) * p).min(1.0));
            let seen = self.seen.v[k] as f64;
            if seen > BRIGHT && y > BRIGHT {
                continue;
            }
            let slope = Table::at(&t.slope, y);
            let g = (lb - la) / slope;
            let o = SVector::from([d[0] * g, sa * (1.0 - p) / slope, sb * p / slope, d[4] * g]);
            let c = (ca * (1.0 - p) + cb * p - t.change(y)) / slope;
            let s = SVector::<f64, ALL>::from_fn(
                |i, _| {
                    if i < WAY { d[i + 1] * g } else { c[i - WAY] }
                },
            );
            let e = seen.min(BRIGHT) - y;
            left += e * e;
            say += 1.0;
            own += o * o.transpose();
            cross += o * s.transpose();
            own_right += o * e;
            r.square += s * s.transpose();
            r.right += s * e;
        }
        own += SMatrix::<f64, OWN, OWN>::identity() * 1e-7;
        let sure = (ERROR / WIDTH.1).powi(2);
        own[(3, 3)] += sure;
        own_right[3] -= sure * (width - WIDTH.0);
        let inverse = own.try_inverse().unwrap_or_default();
        r.by = inverse * cross;
        r.step = inverse * own_right;
        r.square -= cross.transpose() * r.by;
        r.right -= cross.transpose() * r.step;
        r.left = (left / f64::max(say, 1.0)).sqrt();
    }
}

/// Edges of one frame in one direction.
struct Lot<'a> {
    block: usize,
    way: SVector<f64, WAY>,
    all: Vec<Edge<'a>>,
}

/// Likeliest curve and what each block says about it.
struct Fit {
    c: Nodes,
    /// Equations, the way eliminated.
    square: Square,
    /// What the edges of each block and tile add to the right side.
    pulls: HashMap<Place, Nodes>,
}

/// The curve is smooth: differences of neighbouring nodes, by their distance.
/// The mean says nothing.
fn smooth() -> Square {
    let mut p = Square::repeat(100.0 / K as f64);
    for i in 0..K - 1 {
        let mut d = Nodes::zeros();
        (d[i], d[i + 1]) = (-1.0, 1.0);
        p += d * d.transpose() / (NODES[i + 1] - NODES[i]);
    }
    p
}

/// `f` for every item, on all processors.
fn each<T: Send>(v: &mut [T], f: impl Fn(&mut T) + Sync) {
    rows(v, 1, |_, x| f(&mut x[0]));
}

impl Fit {
    fn new(mut lots: Vec<Lot>) -> Option<Self> {
        if lots.is_empty() {
            return None;
        }
        let mut c = Nodes::zeros();
        let prior = smooth() / (WIDE * WIDE);
        // The way measured by the tracks is right within these.
        let sure = SVector::from([0.05f64; WAY]).map(|s| 1.0 / (s * s));
        let first = SVector::from([1.0, 0.0, 0.0]);
        let (mut square, mut pulls) = (Square::zeros(), HashMap::new());
        for round in 0..25 {
            let table = Table::new(&c);
            each(&mut lots, |l| {
                l.all.iter_mut().for_each(|e| e.reduce(&l.way, &table));
            });
            let mut left: Vec<f64> = lots
                .iter()
                .flat_map(|l| l.all.iter().map(|e| e.reduced.left))
                .collect();
            left.sort_by(f64::total_cmp);
            let usual = left[left.len() / 5].max(1.0 / 255.0);
            let limit = usual * if round < 4 { 4.0 } else { 2.5 };
            (square, pulls) = (Square::zeros(), HashMap::new());
            let mut pull = Nodes::zeros();
            let mut ways = Vec::new();
            for l in &mut lots {
                let mut whole = SMatrix::<f64, ALL, ALL>::zeros();
                let mut right = SVector::<f64, ALL>::zeros();
                for e in &mut l.all {
                    let r = &e.reduced;
                    let w = (1.0 - (r.left / limit).powi(2)).max(0.0).powi(2);
                    e.weight = w / (usual * usual * SHARED);
                    whole += r.square * e.weight;
                    right += r.right * e.weight;
                }
                let own = whole.fixed_view::<WAY, WAY>(0, 0) + SMatrix::from_diagonal(&sure);
                let own = own.try_inverse()?;
                let cross = whole.fixed_view::<WAY, K>(0, WAY);
                let back = right.fixed_rows::<WAY>(0) - (l.way - first).component_mul(&sure);
                let (by, step) = (own * cross, own * back);
                square += whole.fixed_view::<K, K>(WAY, WAY) - cross.transpose() * by;
                pull += right.fixed_rows::<K>(WAY) - cross.transpose() * step;
                for e in &l.all {
                    let r = &e.reduced.right;
                    let r = r.fixed_rows::<K>(WAY) - by.transpose() * r.fixed_rows::<WAY>(0);
                    *pulls
                        .entry((l.block, e.seen.tile))
                        .or_insert(Nodes::zeros()) += r * e.weight;
                }
                ways.push((by, step));
            }
            let mut d = (square + prior).try_inverse()? * (pull - prior * c);
            d *= (0.5 / d.amax().max(1e-12)).min(1.0);
            for (l, (by, step)) in lots.iter_mut().zip(ways) {
                let way = (step - by * d).map(|x| x.clamp(-0.3, 0.3));
                l.way += way;
                l.way[0] = l.way[0].clamp(0.3, 2.0);
                let shared = SVector::from_fn(|i, _| if i < WAY { way[i] } else { d[i - WAY] });
                for e in &mut l.all {
                    let s = e.reduced.step - e.reduced.by * shared;
                    e.own[0] += s[0].clamp(-2.0, 2.0);
                    e.own[3] = (e.own[3] + s[3].clamp(-0.3, 0.3)).clamp(-1.5, 1.5);
                    for i in [1, 2] {
                        let (most, range) = match e.clipped == Some(i - 1) {
                            true => (0.3 * e.own[i], (0.5, MUCH)),
                            false => (0.05, (0.0, 1.0)),
                        };
                        e.own[i] = (e.own[i] + s[i].clamp(-most, most)).clamp(range.0, range.1);
                    }
                }
            }
            c += d;
            if round > 3 && d.add_scalar(-d.mean()).amax() < 0.01 {
                break;
            }
        }
        c.iter()
            .all(|x| x.is_finite())
            .then_some(Fit { c, square, pulls })
    }

    /// How much less the edges say than if every one had its own error: the
    /// variance of the curve over the expected one. Edges of the same time share
    /// errors, and so do those of the same place, which may be the same ones.
    fn repeated(&self) -> Option<f64> {
        let by = |key: fn(&Place) -> Place| {
            let mut all = HashMap::new();
            for (k, r) in &self.pulls {
                *all.entry(key(k)).or_insert(Nodes::zeros()) += r;
            }
            let n = all.len() as f64;
            let sum: Square = all.values().map(|r| r * r.transpose()).sum();
            (n > 1.0).then(|| sum * n / (n - 1.0))
        };
        let spread = by(|k| (k.0, 0))? + by(|k| (0, k.1))? - by(|k| *k)?;
        let inverse = (self.square + smooth() / (WIDE * WIDE)).try_inverse()?;
        let share = |c: &Nodes| Table::new(c).shares();
        let by = SMatrix::<f64, 5, K>::from_fn(|i, j| {
            let mut c = self.c;
            c[j] += 0.01;
            (share(&c)[i] - share(&self.c)[i]) / 0.01
        }) * inverse;
        let real = (by * spread * by.transpose()).diagonal();
        let expected = (by * (self.square + smooth() / (WIDE * WIDE)) * by.transpose()).diagonal();
        Some(real.component_div(&expected).mean().max(1.0))
    }

    /// Mean of the curves that agree with the edges. How far curves lie from
    /// gamma 2.2 is what makes the edges likeliest.
    fn curve(&self) -> Nodes {
        let Some(much) = self.repeated() else {
            return Nodes::zeros();
        };
        let square = self.square / much;
        let right = square * self.c;
        let prior = smooth();
        let mut best = (f64::MIN, Nodes::zeros());
        for k in 0..60 {
            let p = prior / (0.02 * 3000f64.powf(k as f64 / 59.0)).powi(2);
            let Some(l) = (square + p).cholesky() else {
                continue;
            };
            let c = l.solve(&right);
            let much = 0.5 * right.dot(&c) - 0.5 * (l.ln_determinant() - p.determinant().ln());
            if much > best.0 {
                best = (much, c);
            }
        }
        best.1.add_scalar(-best.1.mean())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Edges seen by a camera with the curve `c`, whose way is 4% shorter than
    /// measured.
    fn search(c: &Nodes) -> Search {
        let t = Table::new(c);
        let part = |k: u64| mixed(k) as f64 / u64::MAX as f64;
        let groups = (0..20).map(|g| {
            let half = 5.0 + 6.0 * part(g + 7);
            let all = (0..120).map(|k| {
                let k = 1000 * g + 10 * k;
                let way: [f32; T] = std::array::from_fn(|j| (half * time(j)) as f32);
                let (mut a, mut b) = (0.15 + 0.4 * part(k), 0.6 + 0.36 * part(k + 1));
                if part(k + 2) < 0.5 {
                    (a, b) = (b, a);
                }
                let (la, lb) = (Table::at(&t.light, a), Table::at(&t.light, b));
                let v = std::array::from_fn(|i| {
                    let x = i as f64 - M as f64 - part(k + 3);
                    let share = way.iter().map(|z| bell(x - 0.96 * *z as f64).0);
                    let p = share.sum::<f64>() / T as f64;
                    let noise = (part(k * 100 + i as u64) - 0.5) / 255.0;
                    (t.stored(la + (lb - la) * p) + noise) as f32
                });
                let tile = (k % 7) as usize;
                Profile { v, way, tile }
            });
            Group {
                block: g as usize / 4,
                all: all.collect(),
            }
        });
        Search {
            groups: groups.collect(),
        }
    }

    #[test]
    fn edges_show_the_curve() {
        for c in [[0.0; K], [-1.0, -0.8, -0.3, 0.2, 0.8, 1.2, 1.5]] {
            let c = Nodes::from(c);
            let (found, truth) = (search(&c).find().unwrap(), Tone::new(&c));
            for v in [60.0, 120.0, 180.0, 220.0, 240.0] {
                let (a, b) = (found.light(v / 255.0), truth.light(v / 255.0));
                assert!((a - b).abs() < 0.03, "{v}: {a} instead of {b}");
            }
        }
    }

    #[test]
    fn nothing_seen_is_no_curve() {
        assert!(Search::default().find().is_none());
    }

    #[test]
    fn no_correction_is_the_gamma() {
        let t = Tone::new(&Nodes::zeros());
        for (a, b) in t.ratios.iter().zip(&Tone::default().ratios) {
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5));
        }
    }
}
