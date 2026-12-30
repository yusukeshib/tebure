//! Movement of the camera inside the exposure, from the blur of neighbouring
//! frames.
//!
//! Two frames show one scene S blurred by different movements: A = Ka S + noise
//! and B = Kb S + noise. With a scene whose power falls as 1/f² the likelihood
//! of A and B needs S no more. With D = |Ka|² + |Kb|², h = Ka* A + Kb* B and the
//! signal to noise ratio K, its negative logarithm is
//!
//!   sum log(1 + K D) + n log sum(|A|² + |B|² - |h|² K / (1 + K D)),
//!
//! where the level of the noise is eliminated as well.
use nalgebra::{Complex, Vector2};
use std::f32::consts::TAU;

type C = Complex<f32>;
type V = Vector2<f32>;

/// Side of the blocks in px. A window much wider than the blur keeps what
/// enters over its edge small.
pub const N: usize = 128;
/// Frequencies compared, cycles per px: below, the brightness changes for other
/// reasons; above, there is mostly noise.
const BAND: (f32, f32) = (0.03, 0.35);

/// A frequency compared.
struct Wave {
    column: usize,
    row: usize,
    f: V,
    /// Power of the scene relative to the mean over the band.
    power: f32,
}

/// Cycles per px of a row or column of a spectrum.
fn frequency(k: usize) -> f32 {
    (k as f32 - if k < N / 2 { 0.0 } else { N as f32 }) / N as f32
}

/// The frequencies compared. The other half of the plane says the same.
pub struct Band(Vec<Wave>);

/// Spectra of the same block in two frames, at the frequencies of [`Band`].
pub struct Pair {
    pub a: Vec<C>,
    pub b: Vec<C>,
}

/// What is unknown about a block besides the movement.
#[derive(Clone, Copy, Debug, Default)]
pub struct Own {
    /// Shift of the second picture, px.
    pub shift: V,
    /// Logarithm of the signal to noise ratio.
    pub signal: f32,
}

/// Derivatives of [`Band::cost`].
#[derive(Default)]
pub struct Slope {
    pub paths: [Vec<V>; 2],
    pub own: Own,
}

/// Turn of every row or column of a spectrum by a movement.
fn turns(d: f32) -> [C; N] {
    std::array::from_fn(|k| C::from_polar(1.0, TAU * d * frequency(k)))
}

impl Band {
    pub fn new() -> Self {
        let mut v: Vec<Wave> = (0..N * N)
            .map(|k| (k % N, k / N))
            .filter_map(|(column, row)| {
                let f = V::new(frequency(column), frequency(row));
                let half = f.x > 0.0 || f.x == 0.0 && f.y > 0.0;
                (half && f.norm() > BAND.0 && f.norm() < BAND.1).then(|| Wave {
                    column,
                    row,
                    f,
                    power: 1.0 / f.norm_squared(),
                })
            })
            .collect();
        let mean = v.iter().map(|w| w.power).sum::<f32>() / v.len() as f32;
        v.iter_mut().for_each(|w| w.power /= mean);
        Band(v)
    }

    /// The frequencies compared out of a whole spectrum.
    pub fn of(&self, spectrum: &[C]) -> Vec<C> {
        let at = |w: &Wave| spectrum[w.row * N + w.column];
        self.0.iter().map(at).collect()
    }

    /// Mean turn of every frequency along a path.
    fn blur(&self, path: &[V]) -> Vec<C> {
        let mut out = vec![C::default(); self.0.len()];
        for d in path {
            let (x, y) = (turns(d.x), turns(d.y));
            for (o, w) in out.iter_mut().zip(&self.0) {
                *o += x[w.column] * y[w.row];
            }
        }
        out.iter_mut().for_each(|o| *o /= path.len() as f32);
        out
    }

    /// Derivative by the path from the one by its [`Self::blur`].
    fn back(&self, path: &[V], slope: &[C]) -> Vec<V> {
        path.iter()
            .map(|d| {
                let (x, y) = (turns(d.x), turns(d.y));
                let mut sum = V::zeros();
                for (g, w) in slope.iter().zip(&self.0) {
                    let t = x[w.column] * y[w.row];
                    sum -= w.f * (g.re * t.im - g.im * t.re);
                }
                sum * (TAU / path.len() as f32)
            })
            .collect()
    }

    /// Negative log-likelihood of two blocks for movements during the exposure
    /// given as places at evenly spread times, px, and its derivatives.
    pub fn cost(&self, pair: &Pair, paths: [&[V]; 2], own: &Own) -> (f64, Slope) {
        let n = self.0.len();
        let k = paths.map(|p| self.blur(p));
        let (x, y) = (turns(own.shift.x), turns(own.shift.y));
        let signal = own.signal.exp();
        let (mut logs, mut left) = (0.0f64, 0.0f64);
        // Per frequency: the shifted blur of B, h, K / (1 + K D) and K D.
        let mut parts = Vec::with_capacity(n);
        for (i, w) in self.0.iter().enumerate() {
            let (a, b) = (pair.a[i], pair.b[i]);
            let kb = k[1][i] * x[w.column] * y[w.row];
            let d = k[0][i].norm_sqr() + kb.norm_sqr();
            let h = k[0][i].conj() * a + kb.conj() * b;
            let kd = signal * w.power * d;
            let g = signal * w.power / (1.0 + kd);
            logs += (kd as f64).ln_1p();
            left += (a.norm_sqr() + b.norm_sqr() - h.norm_sqr() * g) as f64;
            parts.push((kb, h, g, kd));
        }
        let cost = logs + 2.0 * n as f64 * (left / n as f64).ln();
        let scale = (2.0 * n as f64 / left) as f32;
        let mut out = Slope::default();
        let mut slopes = [vec![C::default(); n], vec![C::default(); n]];
        for (i, (w, (kb, h, g, kd))) in self.0.iter().zip(&parts).enumerate() {
            let by_d = g + scale * h.norm_sqr() * g * g;
            let by_h = h * (-2.0 * scale * g);
            slopes[0][i] = k[0][i] * (2.0 * by_d) + pair.a[i] * by_h.conj();
            let s = kb * (2.0 * by_d) + pair.b[i] * by_h.conj();
            out.own.shift -= w.f * (TAU * (s.re * kb.im - s.im * kb.re));
            slopes[1][i] = s * (x[w.column] * y[w.row]).conj();
            out.own.signal += kd / (1.0 + kd) - scale * h.norm_sqr() * g / (1.0 + kd);
        }
        out.paths = [
            self.back(paths[0], &slopes[0]),
            self.back(paths[1], &slopes[1]),
        ];
        (cost, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Noise of a fixed seed, about -1 to 1.
    fn noise() -> impl FnMut() -> f32 {
        let mut s = 1u32;
        move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s as f32 / u32::MAX as f32 * 2.0 - 1.0
        }
    }

    fn line(v: V, bend: V) -> Vec<V> {
        let time = |k: usize| (k as f32 + 0.5) / 20.0 - 0.5;
        (0..20).map(|k| v * time(k) + bend * time(k).powi(2)).collect()
    }

    /// One scene seen through two movements and shifted by `shift`.
    fn seen(band: &Band, paths: [&[V]; 2], shift: V) -> Pair {
        let mut r = noise();
        let mut n = move || C::new(r(), r());
        let k = paths.map(|p| band.blur(p));
        let scene: Vec<C> = band.0.iter().map(|w| n() * w.power.sqrt()).collect();
        let turn = |w: &Wave| C::from_polar(1.0, TAU * w.f.dot(&shift));
        let a = scene.iter().zip(&k[0]).map(|(s, k)| s * k + n() * 0.02);
        let a = a.collect();
        let b = scene.iter().zip(&k[1]).zip(&band.0);
        let b = b.map(|((s, k), w)| s * k * turn(w) + n() * 0.02).collect();
        Pair { a, b }
    }

    #[test]
    fn slopes_are_those_of_the_cost() {
        let band = Band::new();
        let (p, q) = (
            line(V::new(9.0, -4.0), V::new(2.0, 5.0)),
            line(V::new(-3.0, 6.0), V::zeros()),
        );
        let pair = seen(&band, [&p, &q], V::new(0.7, -0.4));
        // Away from the truth, where the slopes are not zero.
        let q = line(V::new(-2.0, 5.0), V::new(1.0, 0.0));
        let own = Own {
            shift: V::new(0.4, -0.2),
            signal: 3.0,
        };
        let (_, s) = band.cost(&pair, [&p, &q], &own);
        let check = |name: &str, slope: f32, f: &dyn Fn(f32) -> f64| {
            let e = 0.02;
            let is = (f(e) - f(-e)) / (2.0 * e as f64);
            let error = (is - slope as f64).abs();
            assert!(error < 0.02 * is.abs() + 0.5, "{name}: {slope}, is {is}");
        };
        for (t, axis) in [(0, 0), (7, 1), (19, 0)] {
            let moved = |p: &[V], e: f32| {
                let mut p = p.to_vec();
                p[t][axis] += e;
                p
            };
            check("first path", s.paths[0][t][axis], &|e| {
                band.cost(&pair, [&moved(&p, e), &q], &own).0
            });
            check("second path", s.paths[1][t][axis], &|e| {
                band.cost(&pair, [&p, &moved(&q, e)], &own).0
            });
        }
        for axis in 0..2 {
            check("shift", s.own.shift[axis], &|e| {
                let mut o = own;
                o.shift[axis] += e;
                band.cost(&pair, [&p, &q], &o).0
            });
        }
        check("signal", s.own.signal, &|e| {
            let signal = own.signal + e;
            band.cost(&pair, [&p, &q], &Own { signal, ..own }).0
        });
    }

    #[test]
    fn the_true_movement_costs_least() {
        let band = Band::new();
        let (p, q) = (
            line(V::new(9.0, -4.0), V::new(2.0, 5.0)),
            line(V::new(-3.0, 6.0), V::zeros()),
        );
        let own = Own {
            shift: V::new(0.7, -0.4),
            signal: 6.0,
        };
        let pair = seen(&band, [&p, &q], own.shift);
        let cost = |p: &[V], q: &[V]| band.cost(&pair, [p, q], &own).0;
        let least = cost(&p, &q);
        for v in [(10.0, -4.0), (8.0, -4.0), (9.0, -3.0), (9.0, -5.0)] {
            assert!(cost(&line(V::new(v.0, v.1), V::new(2.0, 5.0)), &q) > least);
        }
        assert!(cost(&p, &line(V::new(-3.0, 5.0), V::zeros())) > least);
    }
}
