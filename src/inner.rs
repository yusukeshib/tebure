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
use nalgebra::{Complex, Matrix2, Vector2};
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

/// Ka* A, Kb* B and D of every frequency, and the power of both blocks.
struct Sums {
    x: Vec<C>,
    y: Vec<C>,
    d: Vec<f32>,
    power: f32,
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

/// Spectra of blocks.
pub struct Fourier {
    window: Vec<f32>,
    turns: Vec<C>,
}

impl Default for Fourier {
    fn default() -> Self {
        Self::new()
    }
}

impl Fourier {
    pub fn new() -> Self {
        let turn = |k: usize| TAU * k as f32 / N as f32;
        Fourier {
            window: (0..N).map(|k| 0.5 - 0.5 * turn(k).cos()).collect(),
            turns: (0..N / 2).map(|k| C::from_polar(1.0, -turn(k))).collect(),
        }
    }

    fn line(&self, v: &mut [C; N]) {
        for i in 0..N {
            let j = i.reverse_bits() >> (usize::BITS - N.trailing_zeros());
            if i < j {
                v.swap(i, j);
            }
        }
        let mut half = 1;
        while half < N {
            for part in v.chunks_mut(2 * half) {
                let (a, b) = part.split_at_mut(half);
                for (k, (a, b)) in a.iter_mut().zip(b).enumerate() {
                    let t = *b * self.turns[k * (N / 2 / half)];
                    (*a, *b) = (*a + t, *a - t);
                }
            }
            half *= 2;
        }
    }

    fn transform(&self, v: &mut [C]) {
        let mut line = [C::default(); N];
        for row in v.chunks_mut(N) {
            line.copy_from_slice(row);
            self.line(&mut line);
            row.copy_from_slice(&line);
        }
        for x in 0..N {
            for y in 0..N {
                line[y] = v[y * N + x];
            }
            self.line(&mut line);
            for y in 0..N {
                v[y * N + x] = line[y];
            }
        }
    }

    /// Spectrum of the light of a block around its mean, or nothing where it is
    /// dark or not known.
    pub fn block(&self, light: impl Fn(usize, usize) -> f32) -> Option<Vec<C>> {
        let mut v: Vec<f32> = (0..N * N).map(|k| light(k % N, k / N)).collect();
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        if mean.is_nan() || mean < 0.002 {
            return None;
        }
        for (k, v) in v.iter_mut().enumerate() {
            *v = (*v / mean - 1.0) * self.window[k % N] * self.window[k / N] / N as f32;
        }
        let mut out: Vec<C> = v.into_iter().map(C::from).collect();
        self.transform(&mut out);
        Some(out)
    }
}

/// Longest shift between the pictures, px.
const SHIFT: isize = 8;

impl Default for Band {
    fn default() -> Self {
        Self::new()
    }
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

    fn sums(&self, pair: &Pair, k: &[Vec<C>; 2]) -> Sums {
        let [ka, kb] = k;
        let of = |k: &[C], v: &[C]| k.iter().zip(v).map(|(k, v)| k.conj() * v).collect();
        Sums {
            x: of(ka, &pair.a),
            y: of(kb, &pair.b),
            d: ka
                .iter()
                .zip(kb)
                .map(|(a, b)| a.norm_sqr() + b.norm_sqr())
                .collect(),
            power: pair.a.iter().chain(&pair.b).map(|v| v.norm_sqr()).sum(),
        }
    }

    /// Highest correlation for shifts up to [`SHIFT`]. The shift only turns the
    /// product of both parts of h.
    fn search(&self, fourier: &Fourier, v: &Sums, signal: f32) -> V {
        let s = signal.exp();
        let mut all = vec![C::default(); N * N];
        for (i, w) in self.0.iter().enumerate() {
            let g = s * w.power / (1.0 + s * w.power * v.d[i]);
            all[w.row * N + w.column] = (v.x[i] * v.y[i].conj()).conj() * g;
        }
        fourier.transform(&mut all);
        peak(&all)
    }

    /// Up to the top of the correlation near `own.shift`.
    fn climb(&self, v: &Sums, own: &mut Own) {
        let s = own.signal.exp();
        for _ in 0..4 {
            let (mut slope, mut bend) = (V::zeros(), Matrix2::zeros());
            for (i, w) in self.0.iter().enumerate() {
                let g = s * w.power / (1.0 + s * w.power * v.d[i]);
                let turn = C::from_polar(1.0, TAU * w.f.dot(&own.shift));
                let z = v.x[i] * v.y[i].conj() * turn * g;
                slope -= w.f * (TAU * z.im);
                bend -= w.f * w.f.transpose() * (TAU * TAU * z.re);
            }
            let Some(step) = (-bend).try_inverse().map(|b| b * slope) else {
                break;
            };
            if step.norm() > 0.5 || bend.trace() >= 0.0 {
                break;
            }
            own.shift += step;
            if step.norm() < 1e-3 {
                break;
            }
        }
    }

    /// Best signal for the shift, and the cost there.
    fn level(&self, v: &Sums, own: &mut Own) -> f64 {
        let n = self.0.len();
        let h: Vec<f32> = self
            .0
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let turn = C::from_polar(1.0, -TAU * w.f.dot(&own.shift));
                (v.x[i] + v.y[i] * turn).norm_sqr()
            })
            .collect();
        // What is left, and the slope of the cost by the signal.
        let at = |signal: f32| {
            let s = signal.exp();
            let (mut left, mut up, mut down) = (v.power, 0.0, 0.0);
            for ((w, d), h) in self.0.iter().zip(&v.d).zip(&h) {
                let k = s * w.power;
                let part = 1.0 / (1.0 + k * d);
                left -= h * k * part;
                up += k * d * part;
                down += h * k * part * part;
            }
            let left = left.max(1e-6 * v.power);
            (left, up - 2.0 * n as f32 * down / left)
        };
        // The cost has one valley in the signal.
        let (mut l, mut r) = (-4.0f32, 16.0f32);
        for _ in 0..12 {
            let middle = (l + r) / 2.0;
            if at(middle).1 < 0.0 {
                l = middle;
            } else {
                r = middle;
            }
        }
        own.signal = (l + r) / 2.0;
        let s = own.signal.exp();
        let logs = self.0.iter().zip(&v.d);
        let logs = logs.map(|(w, d)| (s * w.power * d).ln_1p() as f64);
        let left = at(own.signal).0 as f64 / n as f64;
        logs.sum::<f64>() + 2.0 * n as f64 * left.ln()
    }

    /// Least negative log-likelihood of two blocks for given movements, and what
    /// is unknown about the block there.
    pub fn least(&self, fourier: &Fourier, pair: &Pair, paths: [&[V]; 2]) -> (f64, Own) {
        let v = self.sums(pair, &paths.map(|p| self.blur(p)));
        let mut own = Own {
            shift: V::zeros(),
            signal: 6.0,
        };
        let mut cost = 0.0;
        for _ in 0..3 {
            own.shift = self.search(fourier, &v, own.signal);
            self.climb(&v, &mut own);
            let before = own.signal;
            cost = self.level(&v, &mut own);
            if (own.signal - before).abs() < 0.2 {
                break;
            }
        }
        (cost, own)
    }

    /// The same from a known `own` nearby, with the slopes there.
    pub fn settle(&self, pair: &Pair, paths: [&[V]; 2], own: &mut Own) -> (f64, Slope) {
        let k = paths.map(|p| self.blur(p));
        let v = self.sums(pair, &k);
        for _ in 0..2 {
            self.climb(&v, own);
            self.level(&v, own);
        }
        self.slopes(pair, paths, k, own)
    }

    /// Negative log-likelihood of two blocks for movements during the exposure
    /// given as places at evenly spread times, px, and its derivatives.
    pub fn cost(&self, pair: &Pair, paths: [&[V]; 2], own: &Own) -> (f64, Slope) {
        self.slopes(pair, paths, paths.map(|p| self.blur(p)), own)
    }

    fn slopes(&self, pair: &Pair, paths: [&[V]; 2], k: [Vec<C>; 2], own: &Own) -> (f64, Slope) {
        let n = self.0.len();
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

/// Place of the highest value for shifts up to [`SHIFT`], between the px as well.
fn peak(v: &[C]) -> V {
    let at = |x: isize, y: isize| {
        v[(y & (N as isize - 1)) as usize * N + (x & (N as isize - 1)) as usize].re
    };
    let r = SHIFT;
    let (x, y) = (-r..=r)
        .flat_map(|y| (-r..=r).map(move |x| (x, y)))
        .max_by(|a, b| at(a.0, a.1).total_cmp(&at(b.0, b.1)))
        .unwrap();
    let top = at(x, y);
    let part = |l: f32, r: f32| {
        let bend = 2.0 * top - l - r;
        if bend > 0.0 && l <= top && r <= top {
            (r - l) / (2.0 * bend)
        } else {
            0.0
        }
    };
    V::new(
        x as f32 + part(at(x - 1, y), at(x + 1, y)),
        y as f32 + part(at(x, y - 1), at(x, y + 1)),
    )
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
        (0..20)
            .map(|k| v * time(k) + bend * time(k).powi(2))
            .collect()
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
    fn least_finds_shift_and_signal() {
        let (band, fourier) = (Band::new(), Fourier::new());
        let p = line(V::new(9.0, -4.0), V::new(2.0, 5.0));
        let q = line(V::new(-3.0, 6.0), V::zeros());
        let pair = seen(&band, [&p, &q], V::new(2.7, -3.4));
        let (cost, own) = band.least(&fourier, &pair, [&p, &q]);
        assert!((own.shift - V::new(2.7, -3.4)).norm() < 0.05, "{own:?}");
        let (same, slope) = band.cost(&pair, [&p, &q], &own);
        // Single precision; exposures differ by hundreds.
        assert!((cost - same).abs() < 20.0, "{cost} {same}");
        assert!(slope.own.signal.abs() < 30.0, "{:?}", slope.own);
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
