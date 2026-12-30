//! Virtual camera path and the output-to-source mapping.
use crate::knots::{PARTS, Pull};
use crate::lens::Lens;
use crate::so3::{M3, V3, exp, log};
use crate::solve::{Obs, ScenePoint, Segment, pose, segments, turns};
use crate::video::Format;
use nalgebra::Vector2;
use serde::{Deserialize, Serialize};

type P2 = Vector2<f64>;

/// Everything the renderer needs. Lengths are in analysis pixels.
#[derive(Clone, Serialize, Deserialize)]
pub struct Motion {
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub lens: Lens,
    /// Sensor readout as a fraction of the frame interval.
    pub readout: f64,
    /// Spline control points of the camera orientation (rows) and position.
    pub rotation: Vec<Rows>,
    pub position: Vec<[f64; 3]>,
    pub points: Vec<ScenePoint>,
    /// How far the estimate explains the picture at every frame, 0 to 1.
    pub support: Vec<f64>,
    /// Camera orientation alone, and its share per frame: it takes over where
    /// the full estimate fails.
    pub turns: Option<Turns>,
    /// What the points followed say about a further rotation of each frame.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pulls: Vec<[Pull; PARTS]>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Turns {
    pub rotation: Vec<Rows>,
    /// Share per frame, 0 to 1.
    pub share: Vec<f64>,
}

/// Rows of a rotation matrix.
pub type Rows = [[f64; 3]; 3];

impl Motion {
    /// Check the estimate against the tracks themselves, including those the
    /// solver rejected: a correct motion steadies them. Where something covers
    /// the picture, following it as if it were the scene shakes them instead.
    pub fn check(&mut self, tracks: &[Vec<Obs>]) {
        self.turns = None;
        let full = self.steadies(tracks);
        let hold = |v: &[f64]| ease(v, 0.12 * self.fps);
        self.support = hold(&full);
        if self.support.iter().all(|&x| x > 0.99) {
            return;
        }
        let r = turns(
            tracks,
            self.rotation.len(),
            self.height as f64,
            self.lens,
            self.readout,
        );
        let r: Vec<Rows> = r
            .iter()
            .map(|r| std::array::from_fn(|i| std::array::from_fn(|j| r[(i, j)])))
            .collect();
        let mut plain = self.clone();
        plain.rotation = r.clone();
        plain.position.iter_mut().for_each(|c| *c = [0.0; 3]);
        plain.points.clear();
        let plain = plain.steadies(tracks);
        // Change over only for a clear gain, and gradually.
        let keep: Vec<f64> = full
            .iter()
            .zip(&plain)
            .map(|(a, b)| if *b > a + 0.1 { 0.0 } else { 1.0 })
            .collect();
        let share: Vec<f64> = hold(&keep).iter().map(|x| 1.0 - x).collect();
        let best: Vec<f64> = (0..full.len())
            .map(|i| full[i] * (1.0 - share[i]) + plain[i] * share[i])
            .collect();
        self.support = hold(&best);
        self.turns = Some(Turns { rotation: r, share });
    }

    /// How far the estimate steadies the tracks around every frame, 0 to 1.
    fn steadies(&self, tracks: &[Vec<Obs>]) -> Vec<f64> {
        let mut m = self.clone();
        m.support = vec![1.0; m.rotation.len()];
        let o = Options {
            stabilize: Stabilize::Smooth(0.5),
            rectilinear: false,
            max_zoom: 1.0,
            black: true,
            dynamic: false,
            rotation: false,
            area: (self.width as f64, self.height as f64),
        };
        let e = Warp::new(m, &o).map_or(Vec::new(), |w| w.shake(tracks));
        (0..e.len())
            .map(|i| {
                let near = &e[i.saturating_sub(4)..(i + 5).min(e.len())];
                let sum = |f: &dyn Fn(&(f64, f64, usize)) -> f64| {
                    near.iter().filter(|x| x.2 >= 8).map(f).sum::<f64>()
                };
                let left = sum(&|x| x.1) / sum(&|x| x.0 + 0.5);
                // NaN without tracks: no support.
                ((1.0 - left) / 0.3).clamp(0.0, 1.0)
            })
            .map(|x| if x.is_finite() { x } else { 0.0 })
            .collect()
    }

    /// Share of the frames whose estimate can be used.
    pub fn supported(&self) -> f64 {
        self.support.iter().filter(|&&x| x > 0.5).count() as f64 / self.support.len() as f64
    }
}

pub enum Stabilize {
    /// Gaussian smoothing with this standard deviation in seconds.
    Smooth(f64),
    /// Hold the orientation of a frame, or the mean orientation.
    Lock(Option<usize>),
    Off,
}

pub struct Options {
    pub stabilize: Stabilize,
    pub rectilinear: bool,
    /// Largest enlargement, for example 1.25.
    pub max_zoom: f64,
    /// Leave uncovered areas black instead of weakening the correction.
    pub black: bool,
    /// Let the enlargement follow the need over time.
    pub dynamic: bool,
    /// Use camera rotation only.
    pub rotation: bool,
    /// Output area, centred in the input frame, in analysis px.
    pub area: (f64, f64),
}

enum Target {
    Smooth(f64),
    Fixed(M3, V3),
}

pub struct Warp {
    m: Motion,
    r: Vec<M3>,
    c: Vec<V3>,
    seg: Vec<Segment>,
    /// Real camera at the middle of each frame.
    real: Vec<(M3, V3)>,
    target: Target,
    /// Trust in each scene point per frame: its index and weight.
    trust: Vec<Vec<(usize, f64)>>,
    out_lens: Lens,
    /// Enlargement per frame.
    pub zoom: Vec<f64>,
    area: (f64, f64),
    /// The same with camera orientation alone, and its share per frame.
    other: Option<(Box<Warp>, Vec<f64>)>,
    /// Applied share per frame of the smoothing time, or of the correction
    /// towards a fixed orientation.
    pub strength: Vec<f64>,
    /// Further share for the camera position.
    pub travel: Vec<f64>,
}

/// Frames over which a scene point fades in and out of the depth estimate.
const FADE: f64 = 15.0;
/// Output positions are computed on this grid (analysis px) and interpolated.
pub(crate) const CELL: f64 = 32.0;
/// Largest bend from depth differences, as a share of the picture width.
const MAX_BEND: f64 = 0.003;

/// Smooth curve that stays below `limit`.
fn ease(limit: &[f64], sigma: f64) -> Vec<f64> {
    let g = gauss(sigma);
    let (r, n) = (g.len() as i64, limit.len() as i64);
    let at = |v: &[f64], k: i64| v[k.clamp(0, n - 1) as usize];
    let low: Vec<f64> = (0..n)
        .map(|i| (i - r..=i + r).map(|k| at(limit, k)).fold(1.0, f64::min))
        .collect();
    (0..n)
        .map(|i| {
            (1 - r..r)
                .map(|k| g[k.unsigned_abs() as usize] * at(&low, i + k))
                .sum()
        })
        .collect()
}

fn bisect(mut bad: f64, mut good: f64, ok: &dyn Fn(f64) -> bool) -> f64 {
    for _ in 0..12 {
        let m = 0.5 * (bad + good);
        if ok(m) { good = m } else { bad = m }
    }
    good
}

/// Smooth inverse depth over the picture, from scattered points.
struct Depth {
    /// Position (picture widths), inverse depth, weight.
    points: Vec<(P2, f64, f64)>,
    weight: f64,
    average: f64,
}

impl Depth {
    fn at(&self, x: &P2) -> f64 {
        let mut a = 0.02 * self.weight;
        let mut b = a * self.average;
        for (p, rho, w) in &self.points {
            let k = w * kernel(&(p - x));
            a += k;
            b += k * rho;
        }
        b / a
    }
}

/// Reach of a scene point's depth over the picture; distance in picture widths.
fn kernel(d: &P2) -> f64 {
    1.0 / (1.0 + d.norm_squared() / 0.01).powi(2)
}

fn gauss(sigma: f64) -> Vec<f64> {
    let n = (3.0 * sigma).ceil() as usize;
    let w: Vec<f64> = (0..=n)
        .map(|k| (-0.5 * (k as f64 / sigma.max(1e-9)).powi(2)).exp())
        .collect();
    let s = w[0] + 2.0 * w[1..].iter().sum::<f64>();
    w.iter().map(|x| x / s).collect()
}

/// Pose `i` of the path smoothed with a Gaussian of `sigma` frames.
fn smooth(p: &[(M3, V3)], i: usize, sigma: f64) -> (M3, V3) {
    let n = p.len() as i64;
    if sigma < 0.05 {
        return p[i];
    }
    let w = gauss(sigma);
    // Mirror the motion through the end poses, so that the ends do not lag.
    let at = |k: i64| -> (M3, V3) {
        let m = k.clamp(0, n - 1);
        if m == k {
            return p[k as usize];
        }
        let (e, q) = (p[m as usize], p[(2 * m - k).clamp(0, n - 1) as usize]);
        (e.0 * q.0.transpose() * e.0, e.1 * 2.0 - q.1)
    };
    let r0 = p[i].0;
    let (mut a, mut c) = (V3::zeros(), p[i].1 * w[0]);
    for (k, w) in w.iter().enumerate().skip(1) {
        for j in [i as i64 - k as i64, i as i64 + k as i64] {
            let q = at(j);
            a += log(&(r0.transpose() * q.0)) * *w;
            c += q.1 * *w;
        }
    }
    (r0 * exp(&a), c)
}

fn mean(p: &[(M3, V3)]) -> (M3, V3) {
    let n = p.len() as f64;
    let mut r = p[p.len() / 2].0;
    for _ in 0..10 {
        let d: V3 = p.iter().map(|q| log(&(r.transpose() * q.0))).sum::<V3>() / n;
        r *= exp(&d);
    }
    (r, p.iter().map(|q| q.1).sum::<V3>() / n)
}

impl Warp {
    /// Fails with the necessary enlargement when `max_zoom` is too small for any
    /// output without black edges.
    pub fn new(mut m: Motion, o: &Options) -> Result<Self, f64> {
        if o.rotation {
            m.position.iter_mut().for_each(|c| *c = [0.0; 3]);
            m.points.iter_mut().for_each(|p| p.rho = 0.0);
        }
        if matches!(o.stabilize, Stabilize::Off) {
            m.readout = 0.0;
        }
        let other = m.turns.take().map(|t| {
            let mut p = m.clone();
            p.rotation = t.rotation;
            p.position.iter_mut().for_each(|c| *c = [0.0; 3]);
            p.points.clear();
            (Box::new(Warp::path(p, o)), t.share)
        });
        let mut w = Warp::path(m, o);
        w.other = other;
        w.fit(o)?;
        Ok(w)
    }

    fn path(m: Motion, o: &Options) -> Self {
        let r: Vec<M3> = m
            .rotation
            .iter()
            .map(|r| M3::from_fn(|i, j| r[i][j]))
            .collect();
        let c: Vec<V3> = m.position.iter().map(|&c| c.into()).collect();
        let seg = segments(&r);
        let real: Vec<_> = (0..r.len()).map(|i| pose(&seg, &r, &c, i as f64)).collect();
        let target = match o.stabilize {
            Stabilize::Smooth(s) => Target::Smooth(s * m.fps),
            Stabilize::Lock(at) => {
                let (r, c) = at
                    .and_then(|i| real.get(i).copied())
                    .unwrap_or_else(|| mean(&real));
                Target::Fixed(r, c)
            }
            Stabilize::Off => Target::Smooth(0.0),
        };
        let mut out_lens = m.lens;
        if o.rectilinear {
            (out_lens.k1, out_lens.k2) = (1.0 / 3.0, 2.0 / 15.0);
        }
        let n = r.len();
        let mut w = Warp {
            m,
            r,
            c,
            seg,
            real,
            target,
            trust: Vec::new(),
            out_lens,
            zoom: vec![1.0; n],
            area: o.area,
            other: None,
            strength: vec![1.0; n],
            travel: vec![1.0; n],
        };
        w.trust = w.each(&|i| w.trust(i));
        w.limit_travel();
        w
    }

    fn each<T: Send>(&self, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
        let n = self.frames();
        let t = std::thread::available_parallelism().map_or(4, |x| x.get());
        std::thread::scope(|sc| {
            let hs: Vec<_> = (0..n)
                .step_by(n.div_ceil(t))
                .map(|a| {
                    sc.spawn(move || (a..(a + n.div_ceil(t)).min(n)).map(f).collect::<Vec<_>>())
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        })
    }

    pub fn frames(&self) -> usize {
        self.r.len()
    }

    /// Orientation, position, and the position wanted before [`Self::limit_travel`].
    fn virtual_pose(&self, i: usize, strength: f64) -> (M3, V3, V3) {
        let t = self.travel[i];
        let strength = strength * self.m.support[i];
        match self.target {
            // A shorter smoothing time gives up slow movement first and still
            // removes the fast shake.
            Target::Smooth(s) => {
                let s = s * strength;
                let (r, cw) = smooth(&self.real, i, s);
                (
                    r,
                    if t < 1.0 {
                        smooth(&self.real, i, s * t).1
                    } else {
                        cw
                    },
                    cw,
                )
            }
            Target::Fixed(rw, cw) => {
                let (r, c) = self.real[i];
                let d = (cw - c) * strength;
                (
                    r * exp(&(log(&(r.transpose() * rw)) * strength)),
                    c + d * t,
                    c + d,
                )
            }
        }
    }

    /// Weights of the scene points around frame `i`: faded in and out over time,
    /// and low where the depth is uncertain or disagrees with the surroundings
    /// (moving things); one such point would bend the picture around it.
    fn trust(&self, i: usize) -> Vec<(usize, f64)> {
        let (r, c) = self.real[i];
        let size = self.m.width as f64;
        let mut p: Vec<(usize, P2, f64, f64)> = Vec::new();
        for (j, q) in self.m.points.iter().enumerate() {
            let away = (q.first as f64 - i as f64)
                .max(i as f64 - q.last as f64)
                .max(0.0);
            let v = V3::from(q.dir) - (c - V3::from(q.anchor)) * q.rho;
            let ray = r.transpose() * v;
            if away >= FADE || q.rho == 0.0 || ray.z < 0.1 * v.norm() {
                continue;
            }
            let fade = 0.5 + 0.5 * (std::f64::consts::PI * away / FADE).cos();
            let e = q.err * 1920.0 / size;
            p.push((
                j,
                self.m.lens.project(&ray).p / size,
                q.rho / v.norm(),
                fade / (1.0 + e * e),
            ));
        }
        let middle = |v: &mut Vec<(f64, f64)>| {
            v.sort_by(|a, b| a.0.total_cmp(&b.0));
            let half = 0.5 * v.iter().map(|x| x.1).sum::<f64>();
            let mut s = 0.0;
            v.iter()
                .find(|x| {
                    s += x.1;
                    s >= half
                })
                .map_or(0.0, |x| x.0)
        };
        let all = middle(&mut p.iter().map(|x| (x.2, x.3)).collect());
        for x in &mut p {
            x.3 /= 1.0 + (self.m.points[x.0].sd / (0.3 * all + 1e-12)).powi(2);
        }
        p.iter()
            .map(|&(j, at, rho, w)| {
                let mut near: Vec<_> = p.iter().map(|q| (q.2, q.3 * kernel(&(q.1 - at)))).collect();
                let m = middle(&mut near);
                let spread = middle(&mut near.iter().map(|q| ((q.0 - m).abs(), q.1)).collect());
                let e = (rho - m) / (2.0 * spread + 0.1 * all + 1e-12);
                (j, w / (1.0 + e * e).powi(2))
            })
            .collect()
    }

    /// Scene points as seen by the virtual camera of frame `i`.
    fn near(&self, i: usize, rv: &M3, cv: &V3, lens: &Lens) -> Depth {
        let size = self.m.width as f64;
        let points: Vec<_> = self.trust[i]
            .iter()
            .filter_map(|&(j, w)| {
                let p = &self.m.points[j];
                let v = V3::from(p.dir) - (cv - V3::from(p.anchor)) * p.rho;
                let l = v.norm();
                let ray = rv.transpose() * v;
                (ray.z > 0.1 * l).then(|| (lens.project(&ray).p / size, p.rho / l, w))
            })
            .collect();
        let weight = 1e-9 + points.iter().map(|p| p.2).sum::<f64>();
        let average = points.iter().map(|p| p.1 * p.2).sum::<f64>() / weight;
        Depth {
            points,
            weight,
            average,
        }
    }

    /// Following the wanted camera position moves near things against far ones.
    /// Beyond a hand's shake (a turning car, a walk around a corner) that bends
    /// the picture, because depth between the scene points is a guess. Shorten
    /// the smoothing of the position there.
    fn limit_travel(&mut self) {
        let (w, h) = (self.m.width as f64, self.m.height as f64);
        let limit = self.each(&|i| {
            let (rv, _, _) = self.virtual_pose(i, 1.0);
            let c = self.real[i].1;
            let near = self.near(i, &rv, &c, &self.out_lens);
            // Largest departure of inverse depth from a tilted plane.
            let grid: Vec<(f64, f64, f64)> = (0..45)
                .map(|k| {
                    let (x, y) = ((k % 9) as f64 / 8.0, (k / 9) as f64 / 4.0);
                    (x - 0.5, y - 0.5, near.at(&P2::new(x, y * h / w)))
                })
                .collect();
            let sum = |f: &dyn Fn(&(f64, f64, f64)) -> f64| grid.iter().map(f).sum::<f64>();
            let a = sum(&|g| g.2) / 45.0;
            let bx = sum(&|g| g.0 * g.2) / sum(&|g| g.0 * g.0);
            let by = sum(&|g| g.1 * g.2) / sum(&|g| g.1 * g.1);
            let bend = grid
                .iter()
                .map(|g| (g.2 - a - bx * g.0 - by * g.1).abs())
                .fold(0.0, f64::max);
            let allowed = MAX_BEND * w / (self.m.lens.f * bend + 1e-12);
            let moved = |t: f64| match self.target {
                Target::Smooth(s) => (smooth(&self.real, i, s * t).1 - c).norm(),
                Target::Fixed(_, cw) => (cw - c).norm() * t,
            };
            if moved(1.0) <= allowed {
                1.0
            } else {
                bisect(1.0, 0.0, &|t| moved(t) <= allowed)
            }
        });
        self.travel = ease(&limit, 0.4 * self.m.fps);
    }

    /// Source positions of output positions, both in analysis px.
    fn map(&self, i: usize, strength: f64, zoom: f64, at: &[P2]) -> Vec<P2> {
        self.seen(i, i as f64, strength, zoom, at)
    }

    /// Where the scene at output positions of frame `i` is in the source at the
    /// frame time `when`.
    fn seen(&self, i: usize, when: f64, strength: f64, zoom: f64, at: &[P2]) -> Vec<P2> {
        let k = (when.round() as usize).min(self.frames() - 1);
        match &self.other {
            Some((o, share)) if share[i].max(share[k]) > 0.0 => {
                let share = share[i].max(share[k]);
                let (a, b) = (
                    self.own(i, when, strength, zoom, at),
                    o.own(i, when, strength, zoom, at),
                );
                a.iter().zip(b).map(|(a, b)| a + (b - a) * share).collect()
            }
            _ => self.own(i, when, strength, zoom, at),
        }
    }

    fn own(&self, i: usize, when: f64, strength: f64, zoom: f64, at: &[P2]) -> Vec<P2> {
        let (rv, cv, cw) = self.virtual_pose(i, strength);
        let mut lens = self.out_lens;
        lens.f *= zoom;
        let near = self.near(i, &rv, &cv, &lens);
        // The rest of the way to the wanted position, at average depth only: that
        // steadies the picture without bending it.
        let rest = (cv - cw) * near.average;
        let readout =
            self.m.readout * self.m.support[(when.round() as usize).min(self.frames() - 1)];
        let h = self.m.height as f64;
        at.iter()
            .map(|q| {
                let d = rv * lens.unproject(q) - rest;
                let rho = near.at(&(q / self.m.width as f64));
                let mut y = q.y;
                let mut out = *q;
                for _ in 0..5 {
                    let u = when + readout * (y / h - 0.5);
                    let (r, c) = pose(&self.seg, &self.r, &self.c, u);
                    out = self
                        .m
                        .lens
                        .project(&(r.transpose() * (d - (c - cv) * rho)))
                        .p;
                    if (out.y - y).abs() < 1e-3 {
                        break;
                    }
                    y = out.y.clamp(-h, 2.0 * h);
                }
                out
            })
            .collect()
    }

    /// [`Self::map`] of frame `i` for the source at another time.
    fn across(&self, i: usize, when: f64, at: &[P2]) -> Vec<P2> {
        self.seen(i, when, self.strength[i], self.zoom[i], at)
    }

    fn border(&self, n: usize) -> Vec<P2> {
        let (w, h) = (self.area.0 - 1.0, self.area.1 - 1.0);
        let corner = P2::new(
            (self.m.width as f64 - 1.0 - w) / 2.0,
            (self.m.height as f64 - 1.0 - h) / 2.0,
        );
        let t = |k: usize| k as f64 / n as f64;
        let mut v: Vec<P2> = (0..n).map(|k| P2::new(w * t(k), 0.0)).collect();
        v.extend((0..n).map(|k| P2::new(w, h * t(k))));
        v.extend((0..n).map(|k| P2::new(w * (1.0 - t(k)), h)));
        v.extend((0..n).map(|k| P2::new(0.0, h * (1.0 - t(k)))));
        v.iter_mut().for_each(|p| *p += corner);
        v
    }

    fn covered(&self, i: usize, strength: f64, zoom: f64, border: &[P2]) -> bool {
        let (w, h) = (self.m.width as f64 - 0.5, self.m.height as f64 - 0.5);
        self.map(i, strength, zoom, border)
            .iter()
            .all(|p| p.x >= -0.5 && p.y >= -0.5 && p.x <= w && p.y <= h)
    }

    /// Smallest enlargement that covers every frame; where the limit is not
    /// enough, weaken the correction smoothly around those frames.
    fn fit(&mut self, o: &Options) -> Result<(), f64> {
        let border = self.border(16);
        if !o.black {
            let z = o.max_zoom;
            let least = self.each(&|i| {
                if self.covered(i, 0.0, z, &border) {
                    1.0
                } else {
                    bisect(1.0, 4.0, &|z| self.covered(i, 0.0, z, &border))
                }
            });
            let least = least.into_iter().fold(1.0, f64::max);
            if least > z {
                return Err(least);
            }
            let limit = self.each(&|i| {
                if self.covered(i, 1.0, z, &border) {
                    1.0
                } else {
                    bisect(1.0, 0.0, &|a| self.covered(i, a, z, &border))
                }
            });
            if limit.iter().any(|&a| a < 1.0) {
                self.strength = ease(&limit, 0.4 * self.m.fps);
            }
        }
        let need = self.each(&|i| {
            let a = self.strength[i];
            if self.covered(i, a, 1.0, &border) {
                1.0
            } else {
                bisect(1.0, o.max_zoom, &|z| self.covered(i, a, z, &border))
            }
        });
        self.zoom = if o.dynamic {
            let room: Vec<f64> = need.iter().map(|z| 1.0 / z).collect();
            ease(&room, self.m.fps).iter().map(|x| 1.0 / x).collect()
        } else {
            vec![need.into_iter().fold(1.0, f64::max); self.frames()]
        };
        Ok(())
    }

    /// Median change of velocity of the tracked points at every frame, in the
    /// source and in the output (px at 1920 wide), and the number of points.
    pub fn shake(&self, tracks: &[Vec<Obs>]) -> Vec<(f64, f64, usize)> {
        let mut at = vec![Vec::new(); self.frames()];
        for (j, t) in tracks.iter().enumerate() {
            for (k, o) in t.iter().enumerate() {
                at[o.frame].push((j, k, o.p));
            }
        }
        let k = 1920.0 / self.m.width.max(self.m.height) as f64;
        let placed = self.each(&|i| {
            let p: Vec<P2> = at[i].iter().map(|x| x.2).collect();
            // Invert the output-to-source mapping.
            let mut q = p.clone();
            for _ in 0..4 {
                let m = self.map(i, self.strength[i], self.zoom[i], &q);
                for ((q, m), p) in q.iter_mut().zip(m).zip(&p) {
                    *q += (p - m) / self.zoom[i];
                }
            }
            q
        });
        let mut out: Vec<Vec<P2>> = tracks.iter().map(|t| vec![P2::zeros(); t.len()]).collect();
        for (at, q) in at.iter().zip(placed) {
            for (&(j, k, _), q) in at.iter().zip(q) {
                out[j][k] = q;
            }
        }
        let mut e = vec![(Vec::new(), Vec::new()); self.frames()];
        for (t, q) in tracks.iter().zip(&out) {
            for (o, q) in t.windows(3).zip(q.windows(3)) {
                if o[2].frame == o[0].frame + 2 {
                    let e = &mut e[o[1].frame];
                    e.0.push((o[2].p - o[1].p * 2.0 + o[0].p).norm() * k);
                    e.1.push((q[2] - q[1] * 2.0 + q[0]).norm() * k);
                }
            }
        }
        let middle = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
        };
        e.into_iter()
            .map(|(a, b)| {
                let n = a.len();
                (middle(a), middle(b), n)
            })
            .collect()
    }

    /// Edge of the output picture in the source, analysis px.
    pub fn boundary(&self, i: usize) -> Vec<P2> {
        self.map(i, self.strength[i], self.zoom[i], &self.border(48))
    }

    /// Place in the source of a grid of output px, [`CELL`] apart, and its size.
    pub(crate) fn mesh(&self, i: usize) -> (Vec<P2>, (usize, usize)) {
        let (gw, gh) = (
            (self.m.width as f64 / CELL).ceil() as usize + 1,
            (self.m.height as f64 / CELL).ceil() as usize + 1,
        );
        let grid: Vec<P2> = (0..gw * gh)
            .map(|k| P2::new((k % gw) as f64, (k / gw) as f64) * CELL)
            .collect();
        let t = std::thread::available_parallelism().map_or(4, |x| x.get());
        let map = std::thread::scope(|sc| {
            let hs: Vec<_> = grid
                .chunks(grid.len().div_ceil(t))
                .map(|c| sc.spawn(move || self.map(i, self.strength[i], self.zoom[i], c)))
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        (map, (gw, gh))
    }

    /// Resample a source frame of any size; the output is `canvas`, centred in
    /// the source frame.
    pub fn render(
        &self,
        i: usize,
        src: &[u8],
        f: &Format,
        full: bool,
        (w, h): (usize, usize),
        canvas: (usize, usize),
    ) -> Vec<u8> {
        if f.bits > 8 {
            self.resample::<u16>(i, src, f, full, (w, h), canvas)
        } else {
            self.resample::<u8>(i, src, f, full, (w, h), canvas)
        }
    }

    fn resample<T: Sample>(
        &self,
        i: usize,
        src: &[u8],
        f: &Format,
        full: bool,
        (w, h): (usize, usize),
        canvas: (usize, usize),
    ) -> Vec<u8> {
        let (map, (gw, gh)) = self.mesh(i);
        let t = std::thread::available_parallelism().map_or(4, |x| x.get());
        let s = P2::new(
            self.m.width as f64 / w as f64,
            self.m.height as f64 / h as f64,
        );
        let corner = P2::new((w - canvas.0) as f64 / 2.0, (h - canvas.1) as f64 / 2.0);
        let mut out = vec![0u8; f.size(canvas.0, canvas.1)];
        let (mut o, mut src) = (&mut out[..], src);
        let level = 1usize << (f.bits - 8);
        for (k, (&(w, h), &(cw, ch))) in f
            .planes(w, h)
            .iter()
            .zip(&f.planes(canvas.0, canvas.1))
            .enumerate()
        {
            let (o_, rest) = o.split_at_mut(cw * ch * T::BYTES);
            o = rest;
            let (src_, rest) = src.split_at(w * h * T::BYTES);
            src = rest;
            // Chroma sits on even columns and, for 4:2:0, between rows.
            let step = if k == 0 {
                P2::new(1.0, 1.0)
            } else {
                P2::new((1 << f.sx) as f64, (1 << f.sy) as f64)
            };
            let dy = (step.y - 1.0) / 2.0;
            let black = match (k, full) {
                (0, true) => 0.0,
                (0, false) => (16 * level) as f32,
                _ => (128 * level) as f32,
            };
            let max = (256 * level - 1) as f32;
            let rows = ch.div_ceil(t);
            std::thread::scope(|sc| {
                for (b, chunk) in o_.chunks_mut(rows * cw * T::BYTES).enumerate() {
                    let map = &map;
                    sc.spawn(move || {
                        for (r, line) in chunk.chunks_mut(cw * T::BYTES).enumerate() {
                            let y = (b * rows + r) as f64 * step.y + dy + corner.y;
                            let y = ((y + 0.5) * s.y - 0.5) / CELL;
                            let gy = (y.max(0.0) as usize).min(gh - 2);
                            let fy = y - gy as f64;
                            for x_ in 0..cw {
                                let x = x_ as f64 * step.x + corner.x;
                                let x = ((x + 0.5) * s.x - 0.5) / CELL;
                                let gx = (x.max(0.0) as usize).min(gw - 2);
                                let fx = x - gx as f64;
                                let k = gy * gw + gx;
                                let p = (map[k] * (1.0 - fx) + map[k + 1] * fx) * (1.0 - fy)
                                    + (map[k + gw] * (1.0 - fx) + map[k + gw + 1] * fx) * fy;
                                let px = ((p.x + 0.5) / s.x - 0.5) / step.x;
                                let py = ((p.y + 0.5) / s.y - 0.5 - dy) / step.y;
                                let v = cubic::<T>(src_, w, h, px as f32, py as f32);
                                T::put(line, x_, v.map_or(black, |v| v.clamp(0.0, max)));
                            }
                        }
                    });
                }
            });
        }
        out
    }
}

/// Times within a frame at which [`Paths`] are given, evenly from half a frame
/// before its middle to half a frame after it.
pub const NODES: usize = 9;

/// How the picture moves while a frame is exposed: displacements in analysis px
/// at the source positions of a grid of [`CELL`] px.
#[derive(Clone)]
pub struct Paths {
    pub grid: (usize, usize),
    /// Where the scene seen at a position at each time is at the frame's middle.
    pub real: Vec<Vec<P2>>,
    /// The same for the camera of the output.
    pub wanted: Vec<Vec<P2>>,
    /// Where the scene is in the frames before and after.
    pub near: [Option<Vec<P2>>; 2],
}

impl Paths {
    pub const CELL: f64 = CELL;

    /// Place `j` of the grid, px.
    pub fn place(&self, j: usize) -> P2 {
        P2::new((j % self.grid.0) as f64, (j / self.grid.0) as f64) * CELL
    }

    /// Real movement during the frame at a place between the grid's.
    pub fn during(&self, p: P2) -> [P2; NODES] {
        let (w, h) = self.grid;
        let at = |v: f64, n: usize| {
            let v = (v / CELL).clamp(0.0, n as f64 - 1.0);
            let k = (v as usize).min(n.saturating_sub(2));
            (k, (k + 1).min(n - 1), v - k as f64)
        };
        let ((l, r, s), (t, b, u)) = (at(p.x, w), at(p.y, h));
        std::array::from_fn(|k| {
            let v = |x: usize, y: usize| self.real[k][y * w + x];
            let row = |y: usize| v(l, y) * (1.0 - s) + v(r, y) * s;
            row(t) * (1.0 - u) + row(b) * u
        })
    }

    /// Way of the scene at a place to the next frame, or nothing at the end.
    pub fn next(&self, p: P2) -> P2 {
        let Some(v) = &self.near[1] else {
            return P2::zeros();
        };
        Grid {
            size: self.grid,
            margin: 0,
            v,
        }
        .at(&p)
    }

    /// Way of the picture during an exposure given as a share of the frame time.
    pub fn length(&self, exposure: f64) -> f64 {
        let way = |j: usize| {
            let p = places(exposure, &|k| self.real[k][j]);
            p.windows(2).map(|p| (p[1] - p[0]).norm()).sum()
        };
        quantile((0..self.real[0].len()).map(way), 0.5)
    }

    /// Real and wanted size of the blur at every place of the grid.
    pub fn sizes(&self, exposure: f64) -> Vec<(f64, f64)> {
        let of = |v: &[Vec<P2>], j: usize| size(exposure, &|k| v[k][j]);
        (0..self.real[0].len())
            .map(|j| (of(&self.real, j), of(&self.wanted, j)))
            .collect()
    }

    /// How much of the light of a pixel returns to it when it is spread over
    /// `n` samples along the way of the exposure `e` and back, on average.
    pub fn overlap(&self, e: f64, n: usize) -> f64 {
        // Bilinear reading and its reverse together are a cubic B-spline.
        let near = |x: f64| {
            let x = x.abs();
            if x < 1.0 {
                2.0 / 3.0 - x * x * (1.0 - x / 2.0)
            } else {
                (2.0 - x).max(0.0).powi(3) / 6.0
            }
        };
        let places = self.real[0].len();
        let sum: f64 = (0..places)
            .map(|j| {
                let at = |i: usize| {
                    let t = ((i as f64 + 0.5) / n as f64 - 0.5) * e;
                    let z = (t + 0.5) * (NODES - 1) as f64;
                    let k = (z as usize).min(NODES - 2);
                    let (a, b) = (self.real[k][j], self.real[k + 1][j]);
                    a + (b - a) * (z - k as f64)
                };
                let p: Vec<P2> = (0..n).map(at).collect();
                let one = |a: &P2| {
                    p.iter()
                        .map(|b| near(a.x - b.x) * near(a.y - b.y))
                        .sum::<f64>()
                };
                p.iter().map(one).sum::<f64>()
            })
            .sum();
        sum / (places * n * n) as f64
    }

    /// Size of the difference between the wanted movement and the real one.
    pub fn wrong(&self, exposure: f64) -> f64 {
        let of = |j: usize| size(exposure, &|k| self.wanted[k][j] - self.real[k][j]);
        quantile((0..self.real[0].len()).map(of), 0.9)
    }
}

/// Places at the ends and in between of the exposure `e`, along nodes `d`.
fn places(e: f64, d: &dyn Fn(usize) -> P2) -> [P2; 17] {
    std::array::from_fn(|i| {
        let t = (i as f64 / 16.0 - 0.5) * e;
        let z = (t + 0.5) * (NODES - 1) as f64;
        let k = (z as usize).min(NODES - 2);
        d(k) + (d(k + 1) - d(k)) * (z - k as f64)
    })
}

/// Size of the blur along nodes `d`: the length of the straight line that
/// spreads light as much. A swing that comes back blurs too.
fn size(e: f64, d: &dyn Fn(usize) -> P2) -> f64 {
    let p = places(e, d);
    let mean = p.iter().sum::<P2>() / 17.0;
    let square = p.iter().map(|p| (p - mean).norm_squared()).sum::<f64>() / 17.0;
    // 17 even places on a line of length 1 have the variance 18 / (16 * 12).
    (square * 12.0 * 16.0 / 18.0).sqrt()
}

fn quantile(v: impl Iterator<Item = f64>, share: f64) -> f64 {
    let mut v: Vec<f64> = v.collect();
    v.sort_by(f64::total_cmp);
    v[(v.len() as f64 * share) as usize]
}

/// Values on a grid of [`CELL`] px that starts at `-margin` cells.
struct Grid<'a> {
    size: (usize, usize),
    margin: usize,
    v: &'a [P2],
}

impl Grid<'_> {
    fn points(size: (usize, usize), margin: usize) -> Vec<P2> {
        let at = |k: usize| k as f64 - margin as f64;
        (0..size.0 * size.1)
            .map(|k| P2::new(at(k % size.0), at(k / size.0)) * CELL)
            .collect()
    }

    fn at(&self, p: &P2) -> P2 {
        let (w, h) = self.size;
        let side = |x: f64, n: usize| {
            let x = (x / CELL + self.margin as f64).clamp(0.0, (n - 1) as f64);
            let k = (x as usize).min(n - 2);
            (k, x - k as f64)
        };
        let ((x, fx), (y, fy)) = (side(p.x, w), side(p.y, h));
        let k = y * w + x;
        let v = self.v;
        (v[k] * (1.0 - fx) + v[k + 1] * fx) * (1.0 - fy)
            + (v[k + w] * (1.0 - fx) + v[k + w + 1] * fx) * fy
    }

    /// Where the grid takes the value `s`.
    fn inverse(&self, s: &P2, zoom: f64) -> P2 {
        let mut q = *s;
        for _ in 0..25 {
            let d = s - self.at(&q);
            q += d / zoom;
            if d.norm() < 1e-3 {
                break;
            }
        }
        q
    }
}

impl Warp {
    /// Movement of the picture during frame `i`.
    pub fn paths(&self, i: usize) -> Paths {
        // No blur is this long; far outside the picture the lens model may fail.
        const FAR: f64 = 400.0;
        let size = (
            (self.m.width as f64 / CELL).ceil() as usize + 1,
            (self.m.height as f64 / CELL).ceil() as usize + 1,
        );
        let at = Grid::points(size, 0);
        let time = |k: usize| k as f64 / (NODES - 1) as f64 - 0.5;
        let tidy = |d: P2| {
            let n = d.norm();
            if !n.is_finite() {
                P2::zeros()
            } else {
                d * (FAR / n.max(FAR))
            }
        };
        let each = |n: usize, f: &(dyn Fn(usize) -> Vec<P2> + Sync)| -> Vec<Vec<P2>> {
            std::thread::scope(|sc| {
                let hs: Vec<_> = (0..n).map(|k| sc.spawn(move || f(k))).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            })
        };
        // The scene of the output frame in the source at every time. A large shake
        // moves the edge of the source far out of the output frame, and all of the
        // source has to be on the grid.
        let mut margin = 10;
        let (wide, views) = loop {
            let wide = (size.0 + 2 * margin, size.1 + 2 * margin);
            let around = Grid::points(wide, margin);
            let views = each(NODES, &|k| self.across(i, i as f64 + time(k), &around));
            let holds = |v: &Vec<P2>| {
                let v = Grid {
                    size: wide,
                    margin,
                    v,
                };
                at.iter()
                    .all(|s| (v.at(&v.inverse(s, self.zoom[i])) - s).norm() < 0.1)
            };
            if margin >= 80 || views.iter().all(holds) {
                break (wide, views);
            }
            margin *= 2;
        };
        let grid = |v| Grid {
            size: wide,
            margin,
            v,
        };
        let view = grid(&views[NODES / 2]);
        let real = each(NODES, &|k| {
            let v = grid(&views[k]);
            at.iter()
                .map(|s| tidy(view.at(&v.inverse(s, self.zoom[i])) - s))
                .collect()
        });
        let q: Vec<P2> = at.iter().map(|s| view.inverse(s, self.zoom[i])).collect();
        let last = self.frames() - 1;
        let wanted = each(NODES, &|k| {
            let t = time(k);
            // The steady camera moves on during the exposure.
            let j = if t < 0.0 {
                i.saturating_sub(1)
            } else {
                (i + 1).min(last)
            };
            let (a, b) = (
                self.across(i, i as f64 + t, &q),
                self.across(j, i as f64 + t, &q),
            );
            let real = Grid {
                size,
                margin: 0,
                v: &real[k],
            };
            a.iter()
                .zip(&b)
                .zip(&at)
                .map(|((a, b), s)| {
                    let g = a + (b - a) * t.abs();
                    tidy(g + real.at(&g) - s)
                })
                .collect()
        });
        let near = |j: Option<usize>| {
            let v = self.across(i, j.filter(|j| *j <= last)? as f64, &q);
            Some(v.iter().zip(&at).map(|(v, s)| tidy(v - s)).collect())
        };
        Paths {
            grid: size,
            real,
            wanted,
            near: [near(i.checked_sub(1)), near(Some(i + 1))],
        }
    }

    /// Trust in the motion estimate of a frame, 0 to 1.
    pub fn support(&self, i: usize) -> f64 {
        self.m.support[i]
    }

    /// Size of the analysed picture.
    pub fn size(&self) -> (usize, usize) {
        (self.m.width, self.m.height)
    }
}

trait Sample {
    const BYTES: usize;
    fn get(b: &[u8], i: usize) -> f32;
    fn put(b: &mut [u8], i: usize, v: f32);
}

impl Sample for u8 {
    const BYTES: usize = 1;
    fn get(b: &[u8], i: usize) -> f32 {
        b[i] as f32
    }
    fn put(b: &mut [u8], i: usize, v: f32) {
        b[i] = (v + 0.5) as u8;
    }
}

impl Sample for u16 {
    const BYTES: usize = 2;
    fn get(b: &[u8], i: usize) -> f32 {
        u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as f32
    }
    fn put(b: &mut [u8], i: usize, v: f32) {
        b[2 * i..2 * i + 2].copy_from_slice(&((v + 0.5) as u16).to_le_bytes());
    }
}

/// Catmull-Rom sample; `None` outside the picture.
fn cubic<T: Sample>(src: &[u8], w: usize, h: usize, x: f32, y: f32) -> Option<f32> {
    if !(x > -0.75 && y > -0.75 && x < w as f32 - 0.25 && y < h as f32 - 0.25) {
        return None;
    }
    let (fx, fy) = (x.floor(), y.floor());
    let k = |t: f32| {
        let (t2, t3) = (t * t, t * t * t);
        [
            0.5 * (-t3 + 2.0 * t2 - t),
            0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
            0.5 * (-3.0 * t3 + 4.0 * t2 + t),
            0.5 * (t3 - t2),
        ]
    };
    let (kx, ky) = (k(x - fx), k(y - fy));
    let (ix, iy) = (fx as i32 - 1, fy as i32 - 1);
    let mut s = 0.0;
    for (j, wy) in ky.iter().enumerate() {
        let row = (iy + j as i32).clamp(0, h as i32 - 1) as usize * w;
        for (i, wx) in kx.iter().enumerate() {
            s += wy * wx * T::get(src, row + (ix + i as i32).clamp(0, w as i32 - 1) as usize);
        }
    }
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At its middle a frame shows what it shows, up to the borders.
    #[test]
    fn a_large_shake_moves_nothing_at_the_middle_of_a_frame() {
        let n = 20;
        let turn = |i: usize| {
            let r = exp(&V3::new(0.0, 0.05 * i as f64, 0.0));
            std::array::from_fn(|i| std::array::from_fn(|j| r[(i, j)]))
        };
        let motion = Motion {
            width: 1280,
            height: 720,
            fps: 30.0,
            lens: Lens {
                f: 900.0,
                k1: -0.05,
                k2: 0.01,
                cx: 640.0,
                cy: 360.0,
            },
            readout: 0.5,
            rotation: (0..n).map(turn).collect(),
            position: vec![[0.0; 3]; n],
            points: Vec::new(),
            support: vec![1.0; n],
            turns: None,
            pulls: Vec::new(),
        };
        let options = Options {
            stabilize: Stabilize::Lock(Some(0)),
            rectilinear: false,
            max_zoom: 1.05,
            black: true,
            dynamic: false,
            rotation: false,
            area: (1280.0, 720.0),
        };
        let warp = Warp::new(motion, &options).unwrap_or_else(|z| panic!("needs {z}"));
        let i = 10;
        let centre = P2::new(640.0, 360.0);
        let shift = (warp.across(i, i as f64, &[centre])[0] - centre).norm();
        assert!(shift > 320.0, "{shift}");
        let paths = warp.paths(i);
        let most = paths.real[NODES / 2].iter().map(|d| d.norm());
        let most = most.fold(0.0, f64::max);
        assert!(most < 0.5, "{most}");
    }
}
