//! Movement of the camera between the frames' poses.
//!
//! The solver has one knot per frame, too few for the shake of a hand: the way
//! during one exposure is a small part of the movement and decides its blur. A
//! rotation with two knots per frame is added. It comes from the blur that
//! neighbouring frames have of the same scene, see [`crate::inner`], and from the
//! points followed, whose places are means over the exposure.
use crate::blur::rows;
use crate::inner::{Band, Fourier, Own};
use crate::lens::Lens;
use crate::shutter::{Block, TIMES, during, moment};
use crate::so3::{M3, V3, skew};
use crate::warp::{Motion, NODES, Paths};
use nalgebra::{Matrix2x3, Matrix4, Vector2, Vector4};
use std::sync::Arc;

type P2 = Vector2<f64>;

/// Knots per frame.
const RATE: usize = 2;
/// Knots that reach one frame, from one frame before its middle to one after.
const REACH: usize = 2 * RATE + 4;
/// Knots that reach one exposure.
const NEAR: usize = 7;
/// Expected size of the correction, px. It only keeps in place what nothing
/// shows; 3 and 30 px give the same movement.
const PRIOR: f64 = 10.0;
/// Parts of the picture's height in which [`Pull`]s are summed.
pub const PARTS: usize = 4;

/// What the points followed in one part of a frame say about a small further
/// rotation v: the cost v'Av / 2 + b'v. The upper half of A by rows, then b.
pub type Pull = [f64; 9];

fn matrix(p: &Pull) -> M3 {
    M3::new(p[0], p[1], p[2], p[1], p[3], p[4], p[2], p[4], p[5])
}

/// Adds the error `e` of a point, px, with its derivative `j` by the rotation.
/// `scale` is the one of the Cauchy loss.
pub fn pull(to: &mut Pull, e: P2, j: &Matrix2x3<f64>, scale: f64) {
    let w = 3.0 / (scale * scale + e.norm_squared());
    let (a, b) = (j.transpose() * j * w, j.transpose() * e * w);
    let v = [a.m11, a.m12, a.m13, a.m22, a.m23, a.m33, b.x, b.y, b.z];
    to.iter_mut().zip(v).for_each(|(t, v)| *t += v);
}

/// First knot and weights at `x` knots after the start of a spline of `n` knots.
fn place(x: f64, n: usize) -> (usize, [f64; 4]) {
    let x = x.clamp(0.0, (n - 4) as f64 + 1.0 - 1e-9);
    let b = x as usize;
    let (x, y) = (x - b as f64, 1.0 - x + b as f64);
    let (x2, x3) = (x * x, x * x * x);
    let w = [
        y * y * y / 6.0,
        (3.0 * x3 - 6.0 * x2 + 4.0) / 6.0,
        (3.0 * (x + x2 - x3) + 1.0) / 6.0,
        x3 / 6.0,
    ];
    (b, w)
}

/// Further rotation of the camera around one frame.
#[derive(Clone, Debug)]
pub struct Inner([V3; REACH]);

impl Inner {
    /// At a time in frames from the middle of the frame.
    fn at(&self, t: f64) -> V3 {
        let (b, w) = place((t + 1.0) * RATE as f64, REACH);
        (0..4).map(|k| self.0[b + k] * w[k]).sum()
    }

    /// The movement of the picture with this rotation.
    pub fn correct(&self, paths: &mut Paths, m: &Motion) {
        let time = |k: usize| k as f64 / (NODES - 1) as f64 - 0.5;
        for j in 0..paths.grid.0 * paths.grid.1 {
            let p = paths.place(j);
            let turn = by_rotation(&m.lens, &p);
            let u = m.readout * (p.y / m.height as f64 - 0.5);
            let middle = self.at(u);
            for (k, real) in paths.real.iter_mut().enumerate() {
                real[j] -= turn * (self.at(u + time(k)) - middle);
            }
        }
    }
}

/// Derivative of the place of a point of the scene by a rotation of the camera.
fn by_rotation(lens: &Lens, p: &P2) -> Matrix2x3<f64> {
    let ray = lens.unproject(p);
    lens.project(&ray).d_ray * skew(&ray)
}

/// One of the two movements seen in a block: `base`, and its derivative by the
/// knots from `first` on.
struct Side {
    base: Vec<Vector2<f32>>,
    turn: Matrix2x3<f64>,
    first: usize,
    weights: Vec<[f64; NEAR]>,
}

struct Seen<'a> {
    block: &'a Block,
    sides: [Side; 2],
}

/// What the points say about the mean of the knots from `first` on.
struct Hold {
    a: M3,
    b: V3,
    first: usize,
    weights: [f64; NEAR],
}

/// Cost of a block, its derivative by the path of both frames, and what else was
/// unknown about it.
type Told = (f64, [Vec<Vector2<f32>>; 2], Own);

struct Problem<'a> {
    band: Band,
    /// Blocks of each pair of frames.
    pairs: Vec<std::ops::Range<usize>>,
    seen: Vec<Seen<'a>>,
    holds: Vec<Hold>,
    /// Turns px into rotation.
    unit: f64,
}

impl Side {
    fn path(&self, knots: &[V3], faster: P2) -> Vec<Vector2<f32>> {
        let near = &knots[self.first..self.first + NEAR];
        self.base
            .iter()
            .zip(&self.weights)
            .enumerate()
            .map(|(k, (d, w))| {
                let r: V3 = near.iter().zip(w).map(|(v, w)| v * *w).sum();
                d + (self.turn * r + faster * moment(k, 1.0)).cast()
            })
            .collect()
    }
}

impl Problem<'_> {
    /// Costs of the blocks `of`, with movements faster by `faster` px per
    /// exposure.
    fn tell(
        &self,
        of: std::ops::Range<usize>,
        own: &[Own],
        knots: &[V3],
        faster: Vector4<f64>,
    ) -> Vec<Told> {
        let mut out: Vec<Option<Told>> = vec![None; of.len()];
        let more = [faster.xy(), P2::new(faster.z, faster.w)];
        rows(&mut out, 1, |k, out| {
            let k = of.start + k;
            let s = &self.seen[k];
            let p = [0, 1].map(|c| s.sides[c].path(knots, more[c]));
            let mut own = own[k];
            let (cost, slope) = self.band.settle(&s.block.pair, [&p[0], &p[1]], &mut own);
            out[0] = Some((cost, slope.paths, own));
        });
        out.into_iter().flatten().collect()
    }

    /// Cost of the knots, given in px, and its derivative.
    fn cost(&self, x: &[V3], weight: f64, own: &mut Vec<Own>) -> (f64, Vec<V3>) {
        let knots: Vec<V3> = x.iter().map(|v| v * self.unit).collect();
        let prior = 1.0 / (PRIOR * PRIOR);
        let mut cost: f64 = x.iter().map(|v| 0.5 * prior * v.norm_squared()).sum();
        let mut slope = vec![V3::zeros(); x.len()];
        for h in &self.holds {
            let near = &knots[h.first..h.first + NEAR];
            let v: V3 = near.iter().zip(&h.weights).map(|(k, w)| k * *w).sum();
            cost += 0.5 * v.dot(&(h.a * v)) + h.b.dot(&v);
            let g = h.a * v + h.b;
            for (s, w) in slope[h.first..].iter_mut().zip(&h.weights) {
                *s += g * *w;
            }
        }
        let told = self.tell(0..self.seen.len(), own, &knots, Vector4::zeros());
        for ((c, paths, _), s) in told.iter().zip(&self.seen) {
            cost += weight * c;
            for (g, side) in paths.iter().zip(&s.sides) {
                for (g, w) in g.iter().zip(&side.weights) {
                    let g = side.turn.transpose() * g.cast::<f64>() * weight;
                    for (s, w) in slope[side.first..].iter_mut().zip(w) {
                        *s += g * *w;
                    }
                }
            }
        }
        *own = told.into_iter().map(|t| t.2).collect();
        for (s, x) in slope.iter_mut().zip(x) {
            *s = *s * self.unit + x * prior;
        }
        (cost, slope)
    }

    /// Share of the likelihood that counts: neighbouring frequencies and
    /// imperfect pictures make it too sure of itself. Its curvature by the
    /// speeds of both frames and the scatter of the blocks' slopes would
    /// otherwise be equal (Godambe information).
    fn weight(&self, x: &[V3], own: &[Own]) -> Option<f64> {
        const STEP: f64 = 0.05;
        let knots: Vec<V3> = x.iter().map(|v| v * self.unit).collect();
        let slopes = |of: &std::ops::Range<usize>, v: Vector4<f64>| -> Vec<Vector4<f64>> {
            let speed = |g: &[Vector2<f32>]| -> P2 {
                let part = |(k, g): (usize, &Vector2<f32>)| g.cast::<f64>() * moment(k, 1.0);
                g.iter().enumerate().map(part).sum()
            };
            self.tell(of.clone(), own, &knots, v)
                .iter()
                .map(|(_, [p, q], _)| {
                    let (p, q) = (speed(p), speed(q));
                    Vector4::new(p.x, p.y, q.x, q.y)
                })
                .collect()
        };
        let mut found: Vec<f64> = self
            .pairs
            .iter()
            .filter_map(|of| {
                let mut bend = Matrix4::zeros();
                for k in 0..4 {
                    let v = Vector4::ith(k, STEP);
                    let sum = |v| slopes(of, v).iter().sum::<Vector4<f64>>();
                    bend.set_column(k, &((sum(v) - sum(-v)) / (2.0 * STEP)));
                }
                let e = ((bend + bend.transpose()) / 2.0).symmetric_eigen();
                let all = slopes(of, Vector4::zeros());
                let mean = all.iter().sum::<Vector4<f64>>() / all.len() as f64;
                let (mut n, mut ratio) = (0.0, 0.0);
                for k in (0..4).filter(|k| e.eigenvalues[*k] > 0.0) {
                    let along = |g: &Vector4<f64>| (g - mean).dot(&e.eigenvectors.column(k));
                    let scatter: f64 = all.iter().map(|g| along(g).powi(2)).sum();
                    n += 1.0;
                    ratio += scatter / e.eigenvalues[k];
                }
                (ratio > 0.0).then_some(n / ratio)
            })
            .collect();
        found.sort_by(f64::total_cmp);
        found.get(found.len() / 2).map(|w| w.min(1.0))
    }

    /// Lowers the cost from `x` on (L-BFGS).
    fn lower(&self, x: &mut Vec<V3>, weight: f64, own: &mut Vec<Own>, rounds: usize) {
        /// No step moves a knot further than this, px.
        const FAR: f64 = 2.0;
        let dot = |a: &[V3], b: &[V3]| a.iter().zip(b).map(|(a, b)| a.dot(b)).sum::<f64>();
        let add = |a: &[V3], b: &[V3], s: f64| -> Vec<V3> {
            a.iter().zip(b).map(|(a, b)| a + b * s).collect()
        };
        let mut past: Vec<(Vec<V3>, Vec<V3>, f64)> = Vec::new();
        let (mut cost, mut slope) = self.cost(x, weight, own);
        for _ in 0..rounds {
            let mut d: Vec<V3> = slope.iter().map(|g| -g).collect();
            let mut parts = Vec::new();
            for (s, y, r) in past.iter().rev() {
                let a = r * dot(s, &d);
                d = add(&d, y, -a);
                parts.push(a);
            }
            if let Some((s, y, _)) = past.last() {
                let k = dot(s, y) / dot(y, y);
                d.iter_mut().for_each(|d| *d *= k);
            }
            for ((s, y, r), a) in past.iter().zip(parts.iter().rev()) {
                d = add(&d, s, a - r * dot(y, &d));
            }
            let far = d.iter().map(|d| d.amax()).fold(0.0, f64::max);
            let first = if past.is_empty() { 0.5 } else { FAR };
            let mut step =
                (first / far.max(1e-12)).min(if past.is_empty() { f64::MAX } else { 1.0 });
            let down = dot(&d, &slope);
            let mut next = None;
            for _ in 0..8 {
                let to = add(x, &d, step);
                let mut theirs = own.clone();
                let (c, g) = self.cost(&to, weight, &mut theirs);
                if c <= cost + 1e-4 * step * down {
                    next = Some((to, c, g, theirs));
                    break;
                }
                step *= 0.4;
            }
            let Some((to, c, g, theirs)) = next else {
                break;
            };
            let (s, y) = (add(&to, x, -1.0), add(&g, &slope, -1.0));
            let sy = dot(&s, &y);
            if sy > 1e-9 * dot(&y, &y) {
                past.push((s, y, 1.0 / sy));
                if past.len() > 12 {
                    past.remove(0);
                }
            }
            let gain = cost - c;
            (*x, cost, slope, *own) = (to, c, g, theirs);
            // Far less than one unit of log-likelihood per frame.
            if gain < 1e-4 * x.len() as f64 {
                break;
            }
        }
    }
}

/// Further rotation around every frame of a part of a shot. `blocks[k]` are those
/// of the frames `k - 1` and `k`, `e` the exposures; the part starts at frame
/// `first` of the movement `m`.
pub fn estimate(
    blocks: &[Option<Vec<Block>>],
    paths: &[Option<Arc<Paths>>],
    e: &[f64],
    m: &Motion,
    first: usize,
) -> Vec<Inner> {
    let frames = e.len();
    let n = RATE * (frames + 1) + 4;
    let time = |k: usize, y: f64| k as f64 + m.readout * (y / m.height as f64 - 0.5);
    let spread = |u: f64, weights: &mut [f64; NEAR], from: usize, s: f64| {
        let (b, w) = place((u + 1.0) * RATE as f64, n);
        (0..4).for_each(|k| weights[b - from + k] += s * w[k]);
    };
    let start = |u: f64, e: f64| {
        let b = place((u - e / 2.0 + 1.0) * RATE as f64, n).0;
        b.min(n - NEAR)
    };
    let (mut pairs, mut seen) = (Vec::new(), Vec::new());
    for (k, v) in blocks.iter().enumerate().skip(1) {
        // A few blocks may all lie on something that moves by itself.
        let Some(v) = v.as_ref().filter(|v| v.len() >= 6) else {
            continue;
        };
        pairs.push(seen.len()..seen.len() + v.len());
        for block in v {
            let sides = [0, 1].map(|c| {
                let j = k - 1 + c;
                let at = block.at[c];
                let u = time(j, at.y);
                let first = start(u, e[j]);
                let weights = (0..TIMES).map(|t| {
                    let mut w = [0.0; NEAR];
                    spread(u + moment(t, e[j]), &mut w, first, 1.0);
                    spread(u, &mut w, first, -1.0);
                    w
                });
                Side {
                    base: during(&block.nodes[c], e[j]),
                    turn: -block.turn[c] * by_rotation(&m.lens, &at),
                    first,
                    weights: weights.collect(),
                }
            });
            seen.push(Seen { block, sides });
        }
    }
    let mut holds = Vec::new();
    for (k, paths) in paths.iter().enumerate() {
        let (Some(paths), Some(parts)) = (paths, m.pulls.get(first + k)) else {
            continue;
        };
        // The points speak about the poses, not about what replaced them.
        let kept = 1.0 - m.turns.as_ref().map_or(0.0, |t| t.share[first + k]);
        for (part, p) in parts.iter().enumerate() {
            let height = m.height as f64 / PARTS as f64;
            let u = time(k, (part as f64 + 0.5) * height);
            // Mean of the movement during the exposure, as a rotation.
            let (mut a, mut b) = (M3::zeros(), V3::zeros());
            for j in 0..paths.grid.0 * paths.grid.1 {
                let at = paths.place(j);
                if (at.y / height) as usize != part {
                    continue;
                }
                let turn = by_rotation(&m.lens, &at);
                let nodes = std::array::from_fn(|t| paths.real[t][j]);
                let mean = during(&nodes, e[k]).iter().sum::<Vector2<f32>>() / TIMES as f32;
                a += turn.transpose() * turn;
                b -= turn.transpose() * mean.cast::<f64>();
            }
            let Some(mean) = a.try_inverse().map(|a| a * b) else {
                continue;
            };
            let first = start(u, e[k]);
            let mut weights = [0.0; NEAR];
            for t in 0..TIMES {
                spread(u + moment(t, e[k]), &mut weights, first, 1.0 / TIMES as f64);
            }
            let a = matrix(p);
            holds.push(Hold {
                a: a * kept,
                b: (V3::new(p[6], p[7], p[8]) + a * mean) * kept,
                first,
                weights,
            });
        }
    }
    let mut x = vec![V3::zeros(); n];
    if !seen.is_empty() {
        let p = Problem {
            band: Band::new(),
            pairs,
            seen,
            holds,
            unit: 1.0 / m.lens.f,
        };
        let fourier = Fourier::new();
        let mut own = vec![Own::default(); p.seen.len()];
        rows(&mut own, 1, |k, own| {
            let s = &p.seen[k];
            let paths = [&*s.sides[0].base, &*s.sides[1].base];
            own[0] = p.band.least(&fourier, &s.block.pair, paths).1;
        });
        // The weight is only right near the solution; the first one is of the
        // usual size.
        p.lower(&mut x, 0.01, &mut own, 40);
        if let Some(w) = p.weight(&x, &own) {
            p.lower(&mut x, w, &mut own, 60);
        }
        x.iter_mut().for_each(|x| *x *= p.unit);
    }
    (0..frames)
        .map(|k| Inner(std::array::from_fn(|j| x[RATE * k + j])))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_of_a_spline_add_up_to_one() {
        for x in [0.0, 0.3, 3.7, 4.0, 5.0, 9.0] {
            let (b, w) = place(x, 9);
            assert!(b + 4 <= 9);
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn a_pull_is_the_cost_of_its_points() {
        let j = Matrix2x3::new(1.0, 2.0, 0.5, -1.0, 0.3, 2.0);
        let mut p = [0.0; 9];
        pull(&mut p, P2::new(0.4, -0.2), &j, 3.0);
        // Its least cost is where the error vanishes.
        let v = V3::new(0.1, -0.3, 0.2);
        let w = 3.0 / (9.0 + 0.2);
        let r = P2::new(0.4, -0.2) + j * v;
        let is = matrix(&p) * v + V3::new(p[6], p[7], p[8]);
        assert!((is - j.transpose() * r * w).norm() < 1e-12);
    }
}
