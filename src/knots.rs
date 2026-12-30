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
use nalgebra::{Cholesky, DMatrix, DVector, Dyn, Matrix2x3, SMatrix, SVector, Vector2};
use std::sync::Arc;

type P2 = Vector2<f64>;

/// Second derivative by the knots, ready to be divided by.
type Shape = Cholesky<f64, Dyn>;

/// Curvature by the [`mode`]s of both frames: x and y of each mode of the first
/// one, then of the second one.
type Bend = SMatrix<f64, 8, 8>;
type Modes = SVector<f64, 8>;

/// Speed and bend during the exposure, per exposure.
fn mode(k: usize) -> [f64; 2] {
    let t = moment(k, 1.0);
    [t, 6.0 * t * t - 0.5]
}

/// Knots per frame.
const RATE: usize = 2;
/// Knots that reach one frame, from one frame before its middle to one after.
const REACH: usize = 2 * RATE + 4;
/// Knots that reach one exposure.
const NEAR: usize = 7;
/// Expected size of the correction before anything is known about it, px.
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
    /// Expected size of the correction about each axis, px.
    size: V3,
}

impl Side {
    fn path(&self, knots: &[V3], more: [P2; 2]) -> Vec<Vector2<f32>> {
        let near = &knots[self.first..self.first + NEAR];
        self.base
            .iter()
            .zip(&self.weights)
            .enumerate()
            .map(|(k, (d, w))| {
                let r: V3 = near.iter().zip(w).map(|(v, w)| v * *w).sum();
                d + (self.turn * r + more[0] * mode(k)[0] + more[1] * mode(k)[1]).cast()
            })
            .collect()
    }
}

impl Problem<'_> {
    /// Costs of the blocks `of`, with `more` of the [`mode`]s, px.
    fn tell(
        &self,
        of: std::ops::Range<usize>,
        own: &[Own],
        knots: &[V3],
        more: Modes,
    ) -> Vec<Told> {
        let mut out: Vec<Option<Told>> = vec![None; of.len()];
        let more = [0, 4].map(|c| [0, 2].map(|k| P2::new(more[c + k], more[c + k + 1])));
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
        let prior = self.size.map(|s| 1.0 / (s * s));
        let mut cost: f64 = x
            .iter()
            .map(|v| 0.5 * v.dot(&v.component_mul(&prior)))
            .sum();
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
        let told = self.tell(0..self.seen.len(), own, &knots, Modes::zeros());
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
            *s = *s * self.unit + x.component_mul(&prior);
        }
        (cost, slope)
    }

    /// Curvature of the likelihood of each pair of frames by the modes of both,
    /// px, and the share of the likelihood that counts:
    /// neighbouring frequencies and imperfect pictures make it too sure of
    /// itself. That curvature and the scatter of the blocks' slopes would
    /// otherwise be equal (Godambe information).
    fn curvature(&self, x: &[V3], own: &[Own]) -> (Vec<Bend>, Option<f64>) {
        const STEP: f64 = 0.1;
        let knots: Vec<V3> = x.iter().map(|v| v * self.unit).collect();
        let slopes = |v: Modes| -> Vec<Modes> {
            let along = |g: &[Vector2<f32>], m: usize| -> P2 {
                let part = |(k, g): (usize, &Vector2<f32>)| g.cast::<f64>() * mode(k)[m];
                g.iter().enumerate().map(part).sum()
            };
            self.tell(0..self.seen.len(), own, &knots, v)
                .iter()
                .map(|(_, paths, _)| {
                    let parts = paths.iter().flat_map(|g| [along(g, 0), along(g, 1)]);
                    Modes::from_iterator(parts.flat_map(|p| [p.x, p.y]))
                })
                .collect()
        };
        let here = slopes(Modes::zeros());
        let there: [_; 8] = std::array::from_fn(|k| slopes(Modes::ith(k, STEP)));
        let mut found = Vec::new();
        let bends = self.pairs.iter().map(|of| {
            let sum = |v: &[Modes]| v[of.clone()].iter().sum::<Modes>();
            let columns = there.each_ref().map(|v| (sum(v) - sum(&here)) / STEP);
            let bend = Bend::from_columns(&columns);
            let mut e = ((bend + bend.transpose()) / 2.0).symmetric_eigen();
            let mean = sum(&here) / of.len() as f64;
            let (mut n, mut ratio) = (0.0, 0.0);
            for k in (0..8).filter(|k| e.eigenvalues[*k] > 0.0) {
                let along = |g: &Modes| (g - mean).dot(&e.eigenvectors.column(k));
                let scatter: f64 = here[of.clone()].iter().map(|g| along(g).powi(2)).sum();
                n += 1.0;
                ratio += scatter / e.eigenvalues[k];
            }
            if ratio > 0.0 {
                found.push(n / ratio);
            }
            // Steps go down on both sides of a ridge as well.
            e.eigenvalues.iter_mut().for_each(|v| *v = v.abs());
            e.recompose()
        });
        let bends = bends.collect();
        found.sort_by(f64::total_cmp);
        (bends, found.get(found.len() / 2).map(|w| f64::min(*w, 1.0)))
    }

    /// Second derivative of the cost with the expected size of the correction.
    fn shape(&self, data: &DMatrix<f64>) -> Option<Shape> {
        let mut a = data.clone();
        for k in 0..a.nrows() {
            a[(k, k)] += 1.0 / self.size[k % 3].powi(2);
        }
        a.cholesky()
    }

    /// How large the correction usually is, from the data (evidence of the
    /// quadratic cost around `x`, MacKay 1992): where the poses already describe
    /// the movement, noise is not taken for a correction.
    fn judge(&mut self, x: &[V3], slope: &[V3], data: &DMatrix<f64>) {
        let flat =
            |v: &[V3]| DVector::from_iterator(3 * v.len(), v.iter().flat_map(|v| [v.x, v.y, v.z]));
        let own: Vec<V3> = x
            .iter()
            .map(|v| v.component_div(&self.size.component_mul(&self.size)))
            .collect();
        let b = data * flat(x) - flat(slope) + flat(&own);
        for _ in 0..50 {
            let Some(shape) = self.shape(data) else {
                return;
            };
            let (best, spread) = (shape.solve(&b), shape.inverse());
            let mut next = V3::zeros();
            for axis in 0..3 {
                let of = || (axis..best.len()).step_by(3);
                let left: f64 = of().map(|k| spread[(k, k)]).sum::<f64>() / self.size[axis].powi(2);
                let known = (of().count() as f64 - left).max(1e-6);
                let square: f64 = of().map(|k| best[k].powi(2)).sum();
                next[axis] = (square / known).sqrt().clamp(1e-3, PRIOR);
            }
            let change = next.component_div(&self.size).map(|c| c.ln().abs()).max();
            self.size = next;
            if change < 0.02 {
                break;
            }
        }
    }

    /// Approximate second derivative of the cost by the knots, px, without the
    /// expected size.
    fn data(&self, n: usize, bends: &[Bend], weight: f64) -> DMatrix<f64> {
        let mut a = DMatrix::zeros(3 * n, 3 * n);
        for h in &self.holds {
            for (i, v) in h.weights.iter().enumerate() {
                for (j, w) in h.weights.iter().enumerate() {
                    let part = h.a * (v * w * self.unit * self.unit);
                    let mut to = a.fixed_view_mut::<3, 3>(3 * (h.first + i), 3 * (h.first + j));
                    to += part;
                }
            }
        }
        let even = [0, 1].map(|m| (0..TIMES).map(|k| mode(k)[m].powi(2)).sum::<f64>());
        for (of, bend) in self.pairs.iter().zip(bends) {
            // Modes of both frames by the knots, mean over the blocks.
            let seen = &self.seen[of.clone()];
            let firsts = || seen.iter().flat_map(|s| &s.sides).map(|s| s.first);
            let from = firsts().min().unwrap_or(0);
            let to = firsts().max().unwrap_or(0) + NEAR;
            let mut v = DMatrix::zeros(8, 3 * (to - from));
            for (c, side) in seen.iter().flat_map(|s| s.sides.iter().enumerate()) {
                for (j, m) in (0..NEAR).flat_map(|j| [(j, 0), (j, 1)]) {
                    let part = |(k, w): (usize, &[f64; NEAR])| w[j] * mode(k)[m];
                    let part: f64 = side.weights.iter().enumerate().map(part).sum();
                    let part = side.turn * (part / even[m] / seen.len() as f64 * self.unit);
                    let at = (4 * c + 2 * m, 3 * (side.first - from + j));
                    let mut to = v.fixed_view_mut::<2, 3>(at.0, at.1);
                    to += part;
                }
            }
            let size = 3 * (to - from);
            let part = v.transpose() * bend * &v * weight;
            let mut to = a.view_mut((3 * from, 3 * from), (size, size));
            to += part;
        }
        a
    }

    /// Lowers the cost from `x` on: L-BFGS that starts from the known `shape`.
    fn lower(
        &self,
        x: &mut Vec<V3>,
        weight: f64,
        own: &mut Vec<Own>,
        shape: &Shape,
        rounds: usize,
    ) {
        /// No step moves a knot further than this, px.
        const FAR: f64 = 5.0;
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
            let flat = DVector::from_iterator(3 * d.len(), d.iter().flat_map(|d| [d.x, d.y, d.z]));
            let flat = shape.solve(&flat);
            d = flat
                .as_slice()
                .chunks(3)
                .map(V3::from_column_slice)
                .collect();
            for ((s, y, r), a) in past.iter().zip(parts.iter().rev()) {
                d = add(&d, s, a - r * dot(y, &d));
            }
            let far = d.iter().map(|d| d.amax()).fold(0.0, f64::max);
            let mut step = (FAR / far.max(1e-12)).min(1.0);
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
        let mut p = Problem {
            band: Band::new(),
            pairs,
            seen,
            holds,
            unit: 1.0 / m.lens.f,
            size: V3::repeat(PRIOR),
        };
        let fourier = Fourier::new();
        let mut own = vec![Own::default(); p.seen.len()];
        rows(&mut own, 1, |k, own| {
            let s = &p.seen[k];
            let paths = [&*s.sides[0].base, &*s.sides[1].base];
            own[0] = p.band.least(&fourier, &s.block.pair, paths).1;
        });
        // Share and size are only right near the solution; the first share is of
        // the usual size.
        let mut share = 0.01;
        for (turn, rounds) in [10, 15, 10].into_iter().enumerate() {
            let (bends, found) = p.curvature(&x, &own);
            if turn > 0 {
                share = found.unwrap_or(share);
            }
            let data = p.data(n, &bends, share);
            if turn > 0 {
                p.size = V3::repeat(PRIOR);
                let slope = p.cost(&x, share, &mut own).1;
                p.judge(&x, &slope, &data);
            }
            if let Some(shape) = p.shape(&data) {
                p.lower(&mut x, share, &mut own, &shape, rounds);
            }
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
