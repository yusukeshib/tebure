//! Following points on the graphics processor.
use crate::gpu::{Batch, Bind, Gpu, Image, Values};
use nalgebra::Vector2;

type P2 = Vector2<f32>;

/// Follows points between two pictures like [`crate::track::follow`].
pub(crate) struct Follower {
    size: (usize, usize),
    room: (usize, usize),
    /// Both pictures, then each with its derivatives, at every scale.
    images: [(Image, Vec<Image>); 3],
}

impl Follower {
    /// For pictures of this size at no more than `levels` scales.
    pub fn new(gpu: &Gpu, (w, h): (usize, usize), levels: usize) -> Self {
        // The scales `pyramid` makes.
        let mut n = 1;
        while n < levels && (n < 3 || w.min(h).div_ceil(1 << (n - 1)) >= 40) {
            n += 1;
        }
        let whole = |x: usize| x.next_multiple_of(1 << (n - 1));
        let room = (whole(w), whole(h));
        Follower {
            size: (w, h),
            room,
            images: [0; 3].map(|_| gpu.levels(room.0, room.1, n)),
        }
    }

    /// Follows `count` points from the first value of `pair` to the second. The
    /// results start at point `off` of `out`: place, weight of the point or 0
    /// for a lost one, and forward-backward error.
    pub fn run(
        &self,
        run: &mut Batch,
        pair: &Image,
        (points, count): (&Values, usize),
        (out, off): (&Values, usize),
    ) {
        use Bind::Image as I;
        let [(_, both), (a, a1), (b, b1)] = &self.images;
        for l in 0..both.len() {
            let n = [self.room.0 >> l, self.room.1 >> l].map(|n| n.div_ceil(8));
            let (name, from) = match l {
                0 => ("base", pair),
                _ => ("halve", &both[l - 1]),
            };
            run.track(name, &[], n, &[I(2, from), I(4, &both[l])]);
            let binds = [I(2, &both[l]), I(4, &a1[l]), I(5, &b1[l])];
            run.track("slope", &[], n, &binds);
        }
        let reals = [self.size.0, self.size.1, self.room.0, self.room.1];
        let counts = [both.len(), count, off, 0];
        let params: Vec<u8> = reals
            .iter()
            .flat_map(|x| (*x as f32).to_le_bytes())
            .chain(counts.iter().flat_map(|x| (*x as u32).to_le_bytes()))
            .collect();
        let binds = [
            Bind::Sampler,
            I(2, a),
            I(3, b),
            Bind::Values(6, points),
            Bind::Values(7, out),
        ];
        run.track("follow", &params, [count, 1], &binds);
    }

    /// Places with their weights, and room for `times` results of each.
    pub fn values(gpu: &Gpu, points: &[P2], times: usize) -> (Values, Values) {
        let v = gpu.values(4 * points.len());
        let bytes: Vec<u8> = points
            .iter()
            .flat_map(|p| [p.x, p.y, 1.0, 0.0])
            .flat_map(f32::to_le_bytes)
            .collect();
        gpu.fill(&v, &bytes);
        (v, gpu.values(4 * points.len() * times))
    }

    /// The results as [`crate::track::follow`] gives them.
    pub fn results(v: &[f32]) -> Vec<Option<(P2, f32)>> {
        let v = v.as_chunks().0.iter();
        v.map(|&[x, y, found, e]| (found > 0.0).then_some((P2::new(x, y), e)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::{follow, pyramid};

    #[test]
    fn both_processors_follow_alike() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        // Sizes that do not halve evenly.
        let (w, h) = (643, 357);
        let picture = |ox: f32, oy: f32| -> Vec<f32> {
            (0..w * h)
                .map(|k| {
                    let (x, y) = ((k % w) as f32 - ox, (k / w) as f32 - oy);
                    // One part has nothing to follow.
                    let detail = if x > 500.0 { 0.0 } else { 40.0 };
                    128.0
                        + detail * (0.21 * x).sin() * (0.17 * y).cos()
                        + detail * (0.031 * x + 0.047 * y).sin()
                })
                .collect()
        };
        let (a, b) = (picture(0.0, 0.0), picture(3.3, -1.7));
        let both = a.iter().zip(&b).flat_map(|(a, b)| [*a, *b, 0.0, 0.0]);
        let both: Vec<f32> = both.collect();
        let points: Vec<P2> = (0..w * h)
            .step_by(97)
            .map(|k| P2::new((k % w) as f32, (k / w) as f32))
            // At the border and where detail ends, rounding decides.
            .filter(|p| p.x > 24.0 && p.y > 24.0 && p.y < 333.0 && p.x < 619.0)
            .filter(|p| p.x < 440.0 || p.x > 580.0)
            .collect();
        let pair = gpu.upload([w, h, 0], 4, &both);
        let follower = Follower::new(&gpu, (w, h), 4);
        let (v, out) = Follower::values(&gpu, &points, 1);
        let mut run = gpu.batch();
        follower.run(&mut run, &pair, (&v, points.len()), (&out, 0));
        let got = Follower::results(&run.read(&out).unwrap());
        let (a, b) = (pyramid(w, h, a, 4), pyramid(w, h, b, 4));
        let want: Vec<_> = points.iter().map(|p| follow(&a, &b, *p)).collect();
        let found = want.iter().flatten().count();
        assert!(found > points.len() / 2);
        let same = want.iter().zip(&got).filter(|(a, b)| match (a, b) {
            (Some(a), Some(b)) => (a.0 - b.0).norm() < 0.05,
            (a, b) => a.is_none() && b.is_none(),
        });
        let share = same.count() as f64 / points.len() as f64;
        assert!(share > 0.995, "{share}");
    }
}
