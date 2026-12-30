//! How long the shutter is open, from the blur of neighbouring frames.
//!
//! The movement during the frame time is known, the part of it that the shutter
//! was open is not. It is the one that makes two frames most likely as pictures
//! of one scene, see [`crate::inner`].
use crate::blur::rows;
use crate::inner::{Band, Fourier, N, Pair};
use crate::warp::{NODES, Paths};
use nalgebra::{Matrix2, Vector2};

type P2 = Vector2<f64>;

/// Exposures tried, as shares of the frame time.
pub const EXPOSURES: usize = 17;
pub fn exposure(k: usize) -> f64 {
    0.1 + 0.05 * k as f64
}
/// Taken when the video does not show the exposure: half of the frame time.
const USUAL: f64 = 0.5;
/// Cost of a change of the exposure between two frames, -log of its probability:
/// once in 1000 frames, to any of the 16 others.
const JUMP: f64 = 9.68;
/// Times at which the path during an exposure is taken.
pub const TIMES: usize = 20;

/// Negative log-likelihood of each exposure for one block of a pair of frames.
pub type Costs = [f64; EXPOSURES];

/// One of the [`TIMES`] of an exposure, in frames from the middle of the frame.
pub fn moment(k: usize, e: f64) -> f64 {
    ((k as f64 + 0.5) / TIMES as f64 - 0.5) * e
}

/// A part of the scene as two neighbouring frames show it.
pub struct Block {
    pub pair: Pair,
    /// Its middle in both frames, px of the movement.
    pub at: [P2; 2],
    /// Movement during both frames, px of the picture where the first one has it.
    pub nodes: [[P2; NODES]; 2],
    /// Turns a movement in a frame, px, into one of `nodes`.
    pub turn: [Matrix2<f64>; 2],
    pub costs: Costs,
}

/// Places during an exposure on a path given at the nodes of a frame.
pub fn during(path: &[P2; NODES], e: f64) -> Vec<Vector2<f32>> {
    (0..TIMES)
        .map(|k| {
            let z = (moment(k, e) + 0.5) * (NODES - 1) as f64;
            let k = (z as usize).min(NODES - 2);
            (path[k] + (path[k + 1] - path[k]) * (z - k as f64)).cast()
        })
        .collect()
}

/// Blocks of two neighbouring frames with the costs of the exposures. `pair`
/// holds their light, of the size `w` x `h`, the second frame laid on the first;
/// a px is `scale` px of `paths`.
pub fn evidence(
    pair: &[[f32; 2]],
    (w, h): (usize, usize),
    paths: [&Paths; 2],
    scale: f64,
) -> Option<Vec<Block>> {
    let places: Vec<(usize, usize)> = (8..(h + 1).saturating_sub(N + 8))
        .step_by(N)
        .flat_map(|y| {
            (8..(w + 1).saturating_sub(N + 8))
                .step_by(N)
                .map(move |x| (x, y))
        })
        .collect();
    if places.is_empty() {
        return None;
    }
    let (fourier, band) = (Fourier::new(), Band::new());
    let mut found: Vec<Option<Block>> = places.iter().map(|_| None).collect();
    rows(&mut found, 1, |k, out| {
        let (x, y) = places[k];
        let of = |c: usize| fourier.block(|i, j| pair[(y + j) * w + x + i][c]);
        let (Some(a), Some(b)) = (of(0), of(1)) else {
            return;
        };
        let seen = Pair {
            a: band.of(&a),
            b: band.of(&b),
        };
        let middle = P2::new((x + N / 2) as f64, (y + N / 2) as f64) * scale;
        let p = paths[0].during(middle);
        // The movement of the second frame, as it is in the first one's place.
        let there = |p: P2| p + paths[0].next(p);
        let side = |v: P2| (there(middle + v) - there(middle - v)) / 32.0;
        let turn = Matrix2::from_columns(&[side(P2::new(16.0, 0.0)), side(P2::new(0.0, 16.0))]);
        let back = turn.try_inverse().unwrap_or_else(Matrix2::identity);
        let q = paths[1].during(there(middle)).map(|d| back * d);
        let [p, q] = [p, q].map(|p| p.map(|d| d / scale));
        let costs = std::array::from_fn(|k| {
            let e = exposure(k);
            band.least(&fourier, &seen, [&during(&p, e), &during(&q, e)])
                .0
        });
        out[0] = Some(Block {
            pair: seen,
            at: [middle, there(middle)],
            nodes: [p, q],
            turn: [Matrix2::identity(), back].map(|m| m / scale),
            costs,
        });
    });
    let found: Vec<Block> = found.into_iter().flatten().collect();
    (!found.is_empty()).then_some(found)
}

/// Share of the evidence that counts. Neighbouring frequencies and imperfect
/// pictures make the likelihood too sure of itself; how much shows in the
/// scatter of the blocks' slopes against the curvature of their sum, which would
/// be equal (Godambe information).
fn weight(evidence: &[Option<Vec<Costs>>]) -> f64 {
    let (mut curvature, mut scatter) = (0.0, 0.0);
    for v in evidence.iter().flatten() {
        let sum = |k: usize| v.iter().map(|c| c[k]).sum::<f64>();
        let Some(k) = (0..EXPOSURES).min_by(|a, b| sum(*a).total_cmp(&sum(*b))) else {
            continue;
        };
        if v.len() < 2 || k == 0 || k == EXPOSURES - 1 {
            continue;
        }
        let slope = |c: &Costs| (c[k + 1] - c[k - 1]) / 2.0;
        let n = v.len() as f64;
        let mean = v.iter().map(slope).sum::<f64>() / n;
        curvature += sum(k + 1) + sum(k - 1) - 2.0 * sum(k);
        scatter += v.iter().map(|c| (slope(c) - mean).powi(2)).sum::<f64>() * n / (n - 1.0);
    }
    if scatter > 0.0 {
        (curvature / scatter).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Exposure of every frame of a shot from its [`evidence`]; the shutter
/// rarely changes.
pub fn sequence(evidence: &[Option<Vec<Costs>>]) -> Vec<f64> {
    let n = evidence.len();
    let weight = weight(evidence);
    // The evidence at `i` is about the frames `i - 1` and `i`; it counts once.
    let costs: Vec<Costs> = evidence
        .iter()
        .map(|v| {
            std::array::from_fn(|k| {
                let sum: f64 = v.iter().flatten().map(|c| c[k]).sum();
                weight * sum + 1e-6 * (exposure(k) - USUAL).abs()
            })
        })
        .collect();
    let cost = |i: usize, k: usize| costs.get(i).map_or(0.0, |c| c[k]);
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
    use std::f32::consts::TAU;

    #[test]
    fn exposure_follows_the_evidence_and_rarely_changes() {
        // Blocks that are too sure of themselves and do not quite agree.
        let for_ = |best: usize| -> Option<Vec<Costs>> {
            let of = |m: f64| std::array::from_fn(|k| 50.0 * (k as f64 - best as f64 - m).powi(2));
            Some([-5.0, -2.0, 0.0, 2.0, 5.0].map(of).to_vec())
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
            let v: Vec<f64> = (0..EXPOSURES)
                .map(|k| v.iter().map(|b| b.costs[k]).sum())
                .collect();
            let best = (0..EXPOSURES)
                .min_by(|a, b| v[*a].total_cmp(&v[*b]))
                .unwrap();
            assert!((exposure(best) - e as f64).abs() < 0.026, "{e} {v:?}");
        }
    }
}
