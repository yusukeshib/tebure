//! How long the shutter is open, from the blur of neighbouring frames.
//!
//! Two frames show one scene S blurred by different known movements: A = Ka S
//! and B = Kb S, where Ka and Kb depend on the exposure. Whatever S and the
//! shift between the frames are, the least that an exposure leaves unexplained
//! is, summed over the frequencies, |Kb A - Ka B|² / (|Ka|² + |Kb|²). Without
//! that divisor a long exposure would win, as it blurs every difference away.
use crate::blur::rows;
use crate::warp::{NODES, Paths};
use nalgebra::{Complex, Vector2};
use std::f32::consts::TAU;

type C = Complex<f32>;
type P2 = Vector2<f64>;

/// Exposures tried, as shares of the frame time.
pub const EXPOSURES: usize = 17;
pub fn exposure(k: usize) -> f64 {
    0.1 + 0.05 * k as f64
}
/// Taken when the video does not show the exposure: half of the frame time.
const USUAL: f64 = 0.5;
/// Cost of a change of the exposure between two frames.
const JUMP: f64 = 5.0;
/// Side of the blocks in px, a power of two.
const N: usize = 64;
/// Frequencies compared, per px: below, the brightness changes for other
/// reasons; above, there is mostly noise.
const BAND: (f32, f32) = (0.08, 0.35);
/// Longest shift between the pictures, px.
const SHIFT: usize = 8;

/// A picture or spectrum of a block.
type Block = Vec<C>;

struct Fourier {
    window: Vec<f32>,
    turns: Vec<C>,
    /// Column and row of the frequencies compared. The other half of the plane
    /// says the same.
    band: Vec<(usize, usize)>,
}

/// Cycles per px of a row or column of a spectrum.
fn frequency(k: usize) -> f32 {
    (k as f32 - if k < N / 2 { 0.0 } else { N as f32 }) / N as f32
}

impl Fourier {
    fn new() -> Self {
        let band = (0..N * N)
            .map(|k| (k % N, k / N))
            .filter(|(x, y)| {
                let (fx, fy) = (frequency(*x), frequency(*y));
                let f = fx.hypot(fy);
                (fx > 0.0 || fx == 0.0 && fy > 0.0) && f > BAND.0 && f < BAND.1
            })
            .collect();
        Fourier {
            window: (0..N)
                .map(|k| 0.5 - 0.5 * (TAU * k as f32 / N as f32).cos())
                .collect(),
            turns: (0..N / 2)
                .map(|k| C::from_polar(1.0, -TAU * k as f32 / N as f32))
                .collect(),
            band,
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

    fn transform(&self, v: &mut Block) {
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

    /// Effect of the movement `path` (px, at the nodes of a frame) on the
    /// frequencies compared.
    fn blur(&self, path: &[P2; NODES], e: f64) -> Vec<C> {
        let at = |t: f64| {
            let z = (t + 0.5) * (NODES - 1) as f64;
            let k = (z as usize).min(NODES - 2);
            path[k] + (path[k + 1] - path[k]) * (z - k as f64)
        };
        let steps = (0..16).map(|k| [k, k + 1].map(|k| at((k as f64 / 16.0 - 0.5) * e)));
        let length: f64 = steps.map(|[p, q]| (q - p).norm()).sum();
        let n = (length.ceil() as usize).clamp(8, 48);
        let mut out = vec![C::default(); self.band.len()];
        for k in 0..n {
            let p = at(((k as f64 + 0.5) / n as f64 - 0.5) * e);
            let turn = |p: f64| -> [C; N] {
                std::array::from_fn(|k| C::from_polar(1.0, TAU * p as f32 * frequency(k)))
            };
            let (x, y) = (turn(p.x), turn(p.y));
            for (o, (i, j)) in out.iter_mut().zip(&self.band) {
                *o += x[*i] * y[*j];
            }
        }
        out.iter_mut().for_each(|o| *o /= n as f32);
        out
    }

    /// What each exposure leaves unexplained between two spectra.
    fn compare(&self, a: &Block, b: &Block, paths: [&[P2; NODES]; 2]) -> [f64; EXPOSURES] {
        let count = self.band.len() as f32;
        let sum =
            |v: &Block| -> f32 { self.band.iter().map(|(x, y)| v[y * N + x].norm_sqr()).sum() };
        let floor = 0.02 + 0.003 * (sum(a) + sum(b)) / 2.0 / count;
        std::array::from_fn(|k| {
            let [ka, kb] = paths.map(|p| self.blur(p, exposure(k)));
            let mut all = 0.0;
            let mut common = vec![C::default(); N * N];
            for ((x, y), (ka, kb)) in self.band.iter().zip(ka.iter().zip(&kb)) {
                let q = y * N + x;
                let (u, v) = (kb * a[q], ka * b[q]);
                let w = 1.0 / (ka.norm_sqr() + kb.norm_sqr() + 0.02);
                all += w * (u.norm_sqr() + v.norm_sqr());
                common[q] = u * v.conj() * w;
            }
            // Their correlation at every shift; the best one counts.
            self.transform(&mut common);
            let left = (all - 2.0 * peak(&common)) / count;
            ((left.max(0.0) + floor) as f64).ln()
        })
    }
}

/// Highest real value for shifts up to [`SHIFT`], between the px as well.
fn peak(v: &Block) -> f32 {
    let at = |x: isize, y: isize| {
        v[(y & (N as isize - 1)) as usize * N + (x & (N as isize - 1)) as usize].re
    };
    let r = SHIFT as isize;
    let (x, y) = (-r..=r)
        .flat_map(|y| (-r..=r).map(move |x| (x, y)))
        .max_by(|a, b| at(a.0, a.1).total_cmp(&at(b.0, b.1)))
        .unwrap();
    let top = at(x, y);
    let more = |l: f32, r: f32| {
        let bend = 2.0 * top - l - r;
        if bend > 0.0 && l <= top && r <= top {
            (l - r).powi(2) / (8.0 * bend)
        } else {
            0.0
        }
    };
    top + more(at(x - 1, y), at(x + 1, y)) + more(at(x, y - 1), at(x, y + 1))
}

/// Evidence against each exposure: the mean over the picture of the logarithm
/// of what it leaves unexplained. `pair` holds the light of two frames of the
/// size `w` x `h`, the second one laid on the first, value by value; a px is
/// `scale` px of `paths`.
pub fn evidence(
    pair: &[[f32; 2]],
    (w, h): (usize, usize),
    paths: [&Paths; 2],
    scale: f64,
) -> Option<Vec<f64>> {
    let step = if w.min(h) < 400 { N / 2 } else { N };
    let places: Vec<(usize, usize)> = (8..(h + 1).saturating_sub(N + 8))
        .step_by(step)
        .flat_map(|y| {
            (8..(w + 1).saturating_sub(N + 8))
                .step_by(step)
                .map(move |x| (x, y))
        })
        .collect();
    let f = Fourier::new();
    let mut found: Vec<Option<[f64; EXPOSURES]>> = vec![None; places.len()];
    if places.is_empty() {
        return None;
    }
    rows(&mut found, 1, |k, out| {
        let (x, y) = places[k];
        let of = |c: usize| -> Option<Block> {
            let v = |i: usize, j: usize| pair[(y + j) * w + x + i][c];
            let cells = || (0..N * N).map(|k| (k % N, k / N));
            let mean = cells().map(|(i, j)| v(i, j)).sum::<f32>() / (N * N) as f32;
            if mean < 0.002 {
                return None;
            }
            let mut b: Block = cells()
                .map(|(i, j)| C::from((v(i, j) / mean - 1.0) * f.window[i] * f.window[j]))
                .collect();
            f.transform(&mut b);
            Some(b)
        };
        let (Some(a), Some(b)) = (of(0), of(1)) else {
            return;
        };
        let middle = P2::new((x + N / 2) as f64, (y + N / 2) as f64) * scale;
        let [p, q] = paths.map(|p| p.during(middle).map(|d| d / scale));
        out[0] = Some(f.compare(&a, &b, [&p, &q]));
    });
    let n = found.iter().flatten().count();
    if n == 0 {
        return None;
    }
    let mut mean: Vec<f64> = (0..EXPOSURES)
        .map(|k| found.iter().flatten().map(|v| v[k]).sum::<f64>() / n as f64)
        .collect();
    let least = mean.iter().copied().fold(f64::INFINITY, f64::min);
    mean.iter_mut().for_each(|v| *v -= least);
    Some(mean)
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
    fn exposure_shows_in_the_blur_of_two_frames() {
        // A scene of random waves; blur along a straight line weakens each by
        // a sinc.
        let mut seed = 7u64;
        let mut random = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let waves: Vec<[f32; 4]> = (0..60)
            .map(|_| {
                let (f, a) = (0.02 + 0.3 * random(), TAU * random());
                [f * a.cos(), f * a.sin(), TAU * random(), 0.004 / (f + 0.05)]
            })
            .collect();
        let (w, h) = (320, 176);
        let moves = [P2::new(9.0, 2.0), P2::new(-3.0, 7.0)];
        let straight = |m: P2| Paths {
            grid: (22, 13),
            real: (0..NODES)
                .map(|k| vec![m * 2.0 * (k as f64 / (NODES - 1) as f64 - 0.5); 22 * 13])
                .collect(),
            wanted: Vec::new(),
            near: [None, None],
        };
        let paths = moves.map(straight);
        for e in [0.25, 0.5, 0.8] {
            let blurred = |x: usize, y: usize, m: P2| -> f32 {
                let wave = |[fx, fy, p, a]: &[f32; 4]| {
                    let z = TAU / 2.0 * (fx * m.x as f32 + fy * m.y as f32) * e;
                    let sinc = if z.abs() < 1e-4 { 1.0 } else { z.sin() / z };
                    a * sinc * (TAU * (fx * x as f32 + fy * y as f32) + p).cos()
                };
                0.4 + waves.iter().map(wave).sum::<f32>()
            };
            let noise: Vec<f32> = (0..2 * w * h).map(|_| 0.004 * (random() - 0.5)).collect();
            let pair: Vec<[f32; 2]> = (0..w * h)
                .map(|k| [0, 1].map(|c| blurred(k % w, k / w, moves[c]) + noise[2 * k + c]))
                .collect();
            let v = evidence(&pair, (w, h), [&paths[0], &paths[1]], 2.0).unwrap();
            let best = (0..EXPOSURES)
                .min_by(|a, b| v[*a].total_cmp(&v[*b]))
                .unwrap();
            assert!((exposure(best) - e as f64).abs() < 0.026, "{e} {v:?}");
        }
    }
}
