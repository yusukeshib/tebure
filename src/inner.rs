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

use crate::gpu::{Bind, Gpu, Values};
use std::rc::Rc;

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
pub struct Band {
    waves: Vec<Wave>,
}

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
    /// dark, not known or the same everywhere, as in blown-out white: that shows
    /// no blur.
    pub fn block(&self, light: impl Fn(usize, usize) -> f32) -> Option<Vec<C>> {
        let mut v: Vec<f32> = (0..N * N).map(|k| light(k % N, k / N)).collect();
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        if mean.is_nan() || mean < 0.002 {
            return None;
        }
        // The window is zero in the first row and column.
        let middle = v[N + 1];
        if (0..v.len()).all(|k| k % N == 0 || k < N || v[k] == middle) {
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
        Band { waves: v }
    }

    /// The frequencies compared out of a whole spectrum.
    pub fn of(&self, spectrum: &[C]) -> Vec<C> {
        let at = |w: &Wave| spectrum[w.row * N + w.column];
        self.waves.iter().map(at).collect()
    }
}

/// Times of a path, as in the shader.
const TIMES: usize = 20;
/// Values of a job for the shader, and those it returns.
const JOB: usize = 2 * (2 * TIMES + 2);
const TOLD: usize = 2 * (2 * TIMES + 3);
/// Most frequencies the shader has room for.
const ROOM: usize = 64 * 50;

/// The likelihood on the graphics processor.
pub struct Judge {
    gpu: Rc<Gpu>,
    pub band: Band,
    waves: Values,
}

/// Spectra of pairs of blocks there.
pub struct Spectra(Values);

/// Movements of both blocks of the pair `pair`, and what is known besides.
pub struct Job {
    pub pair: usize,
    pub paths: [Vec<V>; 2],
    pub own: Own,
}

/// Cost of a job with the best shift and signal, and its slopes by the paths.
#[derive(Clone)]
pub struct Told {
    pub cost: f64,
    pub own: Own,
    pub paths: [[V; TIMES]; 2],
}

fn bytes(v: impl Iterator<Item = f32>) -> Vec<u8> {
    v.flat_map(f32::to_le_bytes).collect()
}

impl Judge {
    pub fn new(gpu: Rc<Gpu>) -> Self {
        let band = Band::new();
        assert!(band.waves.len() <= ROOM);
        let waves = gpu.values(4 * band.waves.len());
        let each = band.waves.iter().flat_map(|w| [w.f.x, w.f.y, w.power, 0.0]);
        gpu.fill(&waves, &bytes(each));
        Judge { gpu, band, waves }
    }

    pub fn hold(&self, pairs: &[&Pair]) -> Result<Spectra, String> {
        let len = 4 * self.band.waves.len() * pairs.len();
        if !self.gpu.holds(4 * len) {
            return Err("too many blocks for the graphics processor".into());
        }
        let v = self.gpu.values(len);
        let both = pairs.iter().flat_map(|p| p.a.iter().zip(&p.b));
        self.gpu
            .fill(&v, &bytes(both.flat_map(|(a, b)| [a.re, a.im, b.re, b.im])));
        Ok(Spectra(v))
    }

    fn run(&self, name: &'static str, of: &Spectra, jobs: &[Job]) -> Result<Vec<Told>, String> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        let ask = self.gpu.values(JOB * jobs.len());
        let each = jobs.iter().flat_map(|j| {
            let path = j.paths.iter().flatten().flat_map(|p| [p.x, p.y]);
            path.chain([j.own.shift.x, j.own.shift.y, j.own.signal, j.pair as f32])
        });
        self.gpu.fill(&ask, &bytes(each));
        let out = self.gpu.values(TOLD * jobs.len());
        let n = self.band.waves.len();
        let mut params = [0; 16];
        params[..4].copy_from_slice(&(n as u32).to_le_bytes());
        let binds = [
            Bind::Values(1, &self.waves),
            Bind::Values(2, &of.0),
            Bind::Values(3, &ask),
            Bind::Values(4, &out),
        ];
        let mut run = self.gpu.batch();
        run.inner(name, &params, jobs.len(), &binds);
        let out = run.read(&out)?;
        let told = out.chunks(TOLD).map(|v| {
            let at = |k: usize| V::new(v[2 * k], v[2 * k + 1]);
            let last = at(2 * TIMES + 2);
            Told {
                cost: last.x as f64 + 2.0 * n as f64 * last.y as f64,
                own: Own {
                    shift: at(2 * TIMES),
                    signal: at(2 * TIMES + 1).x,
                },
                paths: [0, TIMES].map(|c| std::array::from_fn(|k| at(c + k))),
            }
        });
        Ok(told.collect())
    }

    /// The least costs from shifts and signals anywhere, whatever the jobs say of
    /// them, without slopes.
    pub fn least(&self, of: &Spectra, jobs: &[Job]) -> Result<Vec<Told>, String> {
        self.run("least", of, jobs)
    }

    /// Those from shifts and signals nearby.
    pub fn settle(&self, of: &Spectra, jobs: &[Job]) -> Result<Vec<Told>, String> {
        self.run("settle", of, jobs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Derivatives of [`Band::cost`].
    #[derive(Default)]
    struct Slope {
        paths: [Vec<V>; 2],
        own: Own,
    }

    /// Turn of every row or column of a spectrum by a movement.
    fn turns(d: f32) -> [C; N] {
        let step = C::from_polar(1.0, TAU * d / N as f32);
        let mut out = [C::new(1.0, 0.0); N];
        for k in 1..N / 2 {
            out[k] = out[k - 1] * step;
            out[N - k] = out[k].conj();
        }
        out[N / 2] = (out[N / 2 - 1] * step).conj();
        out
    }

    /// The same as in the shader, for the known shift and signal.
    impl Band {
        /// Mean turn of every frequency along a path.
        fn blur(&self, path: &[V]) -> Vec<C> {
            let mean = |w: &Wave| -> C {
                let turn = |d: &V| C::from_polar(1.0, TAU * w.f.dot(d));
                path.iter().map(turn).sum::<C>() / path.len() as f32
            };
            self.waves.iter().map(mean).collect()
        }

        /// Derivative by the path from the one by its [`Self::blur`].
        fn back(&self, path: &[V], slope: &[C]) -> Vec<V> {
            let one = |d: &V| -> V {
                let part = |(w, g): (&Wave, &C)| {
                    w.f * (g.conj() * C::from_polar(1.0, TAU * w.f.dot(d))).im
                };
                let sum: V = self.waves.iter().zip(slope).map(part).sum();
                sum * (-TAU / path.len() as f32)
            };
            path.iter().map(one).collect()
        }

        /// Negative log-likelihood of two blocks for movements during the exposure
        /// given as places at evenly spread times, px, and its derivatives.
        fn cost(&self, pair: &Pair, paths: [&[V]; 2], own: &Own) -> (f64, Slope) {
            let k = paths.map(|p| self.blur(p));
            let n = self.waves.len();
            let (x, y) = (turns(own.shift.x), turns(own.shift.y));
            let signal = own.signal.exp();
            let (mut logs, mut left) = (0.0f64, 0.0f64);
            // Per frequency: the shifted blur of B, h, K / (1 + K D) and K D.
            let mut parts = Vec::with_capacity(n);
            for (i, w) in self.waves.iter().enumerate() {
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
            for (i, (w, (kb, h, g, kd))) in self.waves.iter().zip(&parts).enumerate() {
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
        let scene: Vec<C> = band.waves.iter().map(|w| n() * w.power.sqrt()).collect();
        let turn = |w: &Wave| C::from_polar(1.0, TAU * w.f.dot(&shift));
        let a = scene.iter().zip(&k[0]).map(|(s, k)| s * k + n() * 0.02);
        let a = a.collect();
        let b = scene.iter().zip(&k[1]).zip(&band.waves);
        let b = b.map(|((s, k), w)| s * k * turn(w) + n() * 0.02).collect();
        Pair { a, b }
    }

    #[test]
    fn the_graphics_processor_agrees() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let judge = Judge::new(Rc::new(gpu));
        let band = &judge.band;
        let p = line(V::new(9.0, -4.0), V::new(2.0, 5.0));
        let q = line(V::new(-3.0, 6.0), V::zeros());
        let shifts = [V::new(2.7, -3.4), V::new(-0.3, 0.8), V::new(7.2, 0.1)];
        let pairs = shifts.map(|s| seen(band, [&p, &q], s));
        let held = judge.hold(&pairs.each_ref()).unwrap();
        let jobs = |q: &[V], own: [Own; 3]| {
            own.iter()
                .enumerate()
                .map(|(pair, own)| Job {
                    pair,
                    paths: [p.clone(), q.to_vec()],
                    own: *own,
                })
                .collect::<Vec<_>>()
        };
        let found = judge.least(&held, &jobs(&q, [Own::default(); 3])).unwrap();
        for (found, shift) in found.iter().zip(&shifts) {
            assert!((found.own.shift - shift).norm() < 0.05, "{:?}", found.own);
        }
        // Away from the truth, where the slopes are not zero.
        let q = line(V::new(-2.0, 5.0), V::new(1.0, 0.0));
        let near = std::array::from_fn(|k| found[k].own);
        let found = judge.settle(&held, &jobs(&q, near)).unwrap();
        for (found, pair) in found.iter().zip(&pairs) {
            let (cost, slope) = band.cost(pair, [&p, &q], &found.own);
            assert!((found.cost - cost).abs() < 0.2, "{} {cost}", found.cost);
            // Nothing nearby is better.
            for (x, y, signal) in [(0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1)] {
                for side in [-1.0, 1.0] {
                    let mut own = found.own;
                    own.shift += V::new(x, y) * side;
                    own.signal += signal * side;
                    assert!(band.cost(pair, [&p, &q], &own).0 > cost, "{own:?}");
                }
            }
            for (a, b) in found.paths.iter().zip(&slope.paths) {
                let size = b.iter().map(|b| b.norm()).fold(0.0, f32::max);
                for (a, b) in a.iter().zip(b) {
                    assert!((a - b).norm() < 0.01 * size, "{a} {b} {size}");
                }
            }
        }
    }

    #[test]
    fn light_without_variation_has_no_spectrum() {
        let fourier = Fourier::new();
        let one =
            |at: (usize, usize)| fourier.block(move |x, y| if (x, y) == at { 0.5 } else { 1.0 });
        assert!(fourier.block(|_, _| 1.0).is_none());
        assert!(fourier.block(|_, _| 0.7).is_none());
        // What the window hides does not count.
        assert!(one((0, 5)).is_none() && one((5, 0)).is_none());
        assert!(one((1, 1)).is_some() && one((N - 1, 5)).is_some());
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
