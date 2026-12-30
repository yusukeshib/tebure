//! How long the shutter is open, from the blur of neighbouring frames.
//!
//! The movement during the frame time is known, the part of it that the shutter
//! was open is not. It is the one that makes two frames most likely as pictures
//! of one scene, see [`crate::inner`].
use crate::blur::rows;
use crate::inner::{Fourier, Job, Judge, N, Own, Pair};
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
    judge: &Judge,
) -> Result<Option<Vec<Block>>, String> {
    // Small pictures have few blocks. With their window, blocks that overlap by a
    // half are still almost independent.
    let step = if w.min(h) < 400 { N / 2 } else { N };
    let places: Vec<(usize, usize)> = (8..(h + 1).saturating_sub(N + 8))
        .step_by(step)
        .flat_map(|y| {
            (8..(w + 1).saturating_sub(N + 8))
                .step_by(step)
                .map(move |x| (x, y))
        })
        .collect();
    if places.is_empty() {
        return Ok(None);
    }
    let (fourier, band) = (Fourier::new(), &judge.band);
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
        out[0] = Some(Block {
            pair: seen,
            at: [middle, there(middle)],
            nodes: [p, q],
            turn: [Matrix2::identity(), back].map(|m| m / scale),
            costs: [0.0; EXPOSURES],
        });
    });
    let mut found: Vec<Block> = found.into_iter().flatten().collect();
    if found.is_empty() {
        return Ok(None);
    }
    let spectra = judge.hold(&found.iter().map(|b| &b.pair).collect::<Vec<_>>())?;
    let each = found.iter().enumerate().flat_map(|(pair, b)| {
        (0..EXPOSURES).map(move |k| Job {
            pair,
            paths: b.nodes.each_ref().map(|p| during(p, exposure(k))),
            own: Own::default(),
        })
    });
    let told = judge.least(&spectra, &each.collect::<Vec<_>>())?;
    for (b, told) in found.iter_mut().zip(told.chunks(EXPOSURES)) {
        b.costs = std::array::from_fn(|k| told[k].cost);
    }
    // The likelihood has no value where the light varies too little for the
    // precision of the numbers. One such cost would undo those of the whole shot.
    found.retain(|b| b.costs.iter().all(|c| c.is_finite()));
    Ok((!found.is_empty()).then_some(found))
}

/// Share of the evidence that counts at the exposures `at`. What is wrong with
/// the known movement is wrong for a whole pair of frames, and neighbouring
/// frequencies are not independent, so the likelihood is too sure of itself. How
/// much shows in the scatter of the pairs' slopes against the curvature of their
/// sum, which would be equal (Godambe information).
fn weight(sums: &[Costs], at: &[usize]) -> f64 {
    let (mut curvature, mut scatter) = (0.0, 0.0);
    for (c, k) in sums.iter().zip(at) {
        // The shortest and the longest one have a neighbour on one side only.
        let k = (*k).clamp(1, EXPOSURES - 2);
        curvature += c[k + 1] + c[k - 1] - 2.0 * c[k];
        scatter += ((c[k + 1] - c[k - 1]) / 2.0).powi(2);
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
    // The evidence at `i` is about the frames `i - 1` and `i`; it counts once.
    let sums: Vec<Costs> = evidence
        .iter()
        .map(|v| std::array::from_fn(|k| v.iter().flatten().map(|c| c[k]).sum()))
        .collect();
    // From one exposure for all frames on; each change it then finds explains
    // some of the scatter.
    let total = |k: &usize| sums.iter().map(|c| c[*k]).sum::<f64>();
    let best = (0..EXPOSURES).min_by(|a, b| total(a).total_cmp(&total(b)));
    let mut at = vec![best.unwrap_or(0); evidence.len()];
    for _ in 0..8 {
        let next = likely(&sums, weight(&sums, &at));
        if next == at {
            break;
        }
        at = next;
    }
    at.into_iter().map(exposure).collect()
}

/// Likeliest sequence of exposures.
fn likely(sums: &[Costs], weight: f64) -> Vec<usize> {
    let n = sums.len();
    let costs: Vec<Costs> = sums
        .iter()
        .map(|c| std::array::from_fn(|k| weight * c[k] + 1e-6 * (exposure(k) - USUAL).abs()))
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
    let mut out = vec![k];
    for back in from.iter().rev() {
        k = back[k];
        out.push(k);
    }
    out.reverse();
    out.truncate(n);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Gpu;
    use std::f32::consts::TAU;
    use std::rc::Rc;

    #[test]
    fn exposure_follows_the_evidence_and_rarely_changes() {
        // Blocks that are too sure of themselves and do not quite agree.
        let for_ = |best: usize| -> Option<Vec<Costs>> {
            let of = |m: f64| std::array::from_fn(|k| 50.0 * (k as f64 - best as f64 - m).powi(2));
            Some([-5.0, -2.0, 0.0, 2.0, 5.0].map(of).to_vec())
        };
        // Nor do the pairs, exactly.
        let near = |best: usize, i: usize| {
            let mut v = for_(best)?;
            let off = if i % 2 == 0 { 40.0 } else { -40.0 };
            for c in &mut v {
                c.iter_mut()
                    .enumerate()
                    .for_each(|(k, c)| *c += off * k as f64);
            }
            Some(v)
        };
        let mut e: Vec<_> = (0..40)
            .map(|i| near(if i < 20 { 10 } else { 4 }, i))
            .collect();
        e[7] = None;
        // One wrong frame does not change the shutter, many do.
        e[12] = for_(8);
        let s = sequence(&e);
        assert_eq!(s.len(), 40);
        assert!(s[..19].iter().all(|x| (x - exposure(10)).abs() < 1e-9));
        assert!(s[21..].iter().all(|x| (x - exposure(4)).abs() < 1e-9));
        assert!((sequence(&[None, None])[0] - USUAL).abs() < 1e-9);
        // The longest one tried counts like any other.
        let e: Vec<_> = (0..40).map(|i| near(EXPOSURES - 1, i)).collect();
        let longest = exposure(EXPOSURES - 1);
        assert!(sequence(&e).iter().all(|x| (x - longest).abs() < 1e-9));
    }

    #[test]
    fn blown_out_blocks_say_nothing() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let judge = Judge::new(Rc::new(gpu));
        let (w, h) = (320, 176);
        let paths = Paths {
            grid: (22, 13),
            real: (0..NODES)
                .map(|k| vec![P2::new(k as f64, 0.0); 22 * 13])
                .collect(),
            wanted: Vec::new(),
            near: [None, None],
        };
        // White up to a column in each frame, waves beside it. The blocks start at
        // the columns 8, 72 and 136 and are 128 wide.
        let blocks = |white: [usize; 2]| {
            let light = |x: usize, y: usize, c: usize| {
                if x < white[c] {
                    return 1.0;
                }
                let wave = |fx: f32, fy: f32| (TAU * (fx * x as f32 + fy * y as f32)).sin();
                0.4 + 0.1 * wave(0.11, 0.05) + 0.1 * wave(-0.07, 0.13) + 0.05 * wave(0.21, 0.17)
            };
            let pair: Vec<[f32; 2]> = (0..w * h)
                .map(|k| [0, 1].map(|c| light(k % w, k / w, c)))
                .collect();
            let v = evidence(&pair, (w, h), [&paths, &paths], 2.0, &judge).unwrap();
            let v = v.unwrap_or_default();
            let costs = || v.iter().flat_map(|b| b.costs);
            assert!(costs().all(f64::is_finite), "{white:?}");
            v.iter()
                .map(|b| b.at[0].x as usize / 2 - N / 2)
                .collect::<Vec<_>>()
        };
        assert_eq!(blocks([0, 0]), [8, 72, 136]);
        assert_eq!(blocks([136, 136]), [72, 136]);
        // Nor does the other frame alone.
        assert_eq!(blocks([136, 0]), [72, 136]);
        assert_eq!(blocks([w, w]), [0; 0]);
    }

    #[test]
    fn exposure_shows_in_the_blur_of_two_frames() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let judge = Judge::new(Rc::new(gpu));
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
            let v = evidence(&pair, (w, h), [&paths[0], &paths[1]], 2.0, &judge);
            let v = v.unwrap().unwrap();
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
