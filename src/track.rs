//! Feature tracks from grayscale frames: coarse-to-fine Lucas-Kanade.
//!
//! Blurred or dark footage only tracks at low resolution, sharp footage gains
//! precision at full resolution, so every point is followed at 1/4 scale and
//! refined at the finer scales only where that is consistent.
use crate::solve::Obs;
use nalgebra::Vector2;

const LEVELS: usize = 6;
/// Pyramid level (1/4 scale) for detection and the coarse pass.
const COARSE: usize = 2;
const POINTS: usize = 400;
/// Half of the matching window.
const R: i32 = 10;
/// Largest accepted forward-backward error, full-resolution px.
const MAX_FB: f32 = 1.5;
const MARGIN: f32 = 6.0;
const MIN_LEN: usize = 6;

type P2 = Vector2<f32>;

pub(crate) struct Level {
    w: usize,
    h: usize,
    g: Vec<f32>,
}

/// Side of the matching window, and of the patch its derivatives need.
const N: usize = (2 * R + 1) as usize;
const M: usize = N + 2;

impl Level {
    fn inside(&self, p: &P2) -> bool {
        p.x >= 0.0 && p.y >= 0.0 && p.x < self.w as f32 && p.y < self.h as f32
    }

    /// Bilinear patch of `S` x `S` px around `p`, clamped at the border.
    fn patch<const S: usize>(&self, p: &P2, out: &mut [[f32; S]; S]) {
        let (fx, fy) = (p.x.floor(), p.y.floor());
        let (ax, ay) = (p.x - fx, p.y - fy);
        let half = (S / 2) as i32;
        let (x, y) = (fx as i32 - half, fy as i32 - half);
        let inside = x >= 0 && x + (S as i32) < self.w as i32;
        let line = |y: i32| -> [f32; S] {
            let row = &self.g[y.clamp(0, self.h as i32 - 1) as usize * self.w..][..self.w];
            let mut b = [[0.0f32; S]; 2];
            if inside {
                b[0].copy_from_slice(&row[x as usize..][..S]);
                b[1].copy_from_slice(&row[x as usize + 1..][..S]);
            } else {
                let at = |x: i32| row[x.clamp(0, self.w as i32 - 1) as usize];
                for k in 0..S {
                    b[0][k] = at(x + k as i32);
                    b[1][k] = at(x + k as i32 + 1);
                }
            }
            std::array::from_fn(|k| b[0][k] * (1.0 - ax) + b[1][k] * ax)
        };
        let mut top = line(y);
        for (r, o) in out.iter_mut().enumerate() {
            let low = line(y + r as i32 + 1);
            for k in 0..S {
                o[k] = top[k] * (1.0 - ay) + low[k] * ay;
            }
            top = low;
        }
    }
}

/// Scharr derivatives between three rows around column `x`.
fn scharr(u: &[f32], m: &[f32], v: &[f32], x: usize) -> (f32, f32) {
    let (l, r) = (x - 1, x + 1);
    let gx = 3.0 * (u[r] - u[l] + v[r] - v[l]) + 10.0 * (m[r] - m[l]);
    let gy = 3.0 * (v[l] - u[l] + v[r] - u[r]) + 10.0 * (v[x] - u[x]);
    (gx / 32.0, gy / 32.0)
}

/// Blur and take every other pixel.
fn half(w: usize, h: usize, g: &[f32]) -> (usize, usize, Vec<f32>) {
    let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
    let at = |i: usize, k: usize, n: usize| (2 * i + k).saturating_sub(2).min(n - 1);
    let blur =
        |a: f32, b: f32, c: f32, d: f32, e: f32| 0.0625 * (a + e) + 0.25 * (b + d) + 0.375 * c;
    let mut o = vec![0.0; nw * nh];
    let mut t = vec![0.0; w];
    for (y, o) in o.chunks_mut(nw).enumerate() {
        let [a, b, c, d, e]: [&[f32]; 5] = std::array::from_fn(|k| &g[at(y, k, h) * w..][..w]);
        for x in 0..w {
            t[x] = blur(a[x], b[x], c[x], d[x], e[x]);
        }
        for (x, o) in o.iter_mut().enumerate() {
            *o = if x > 0 && 2 * x + 2 < w {
                let t = &t[2 * x - 2..2 * x + 3];
                blur(t[0], t[1], t[2], t[3], t[4])
            } else {
                let t: [f32; 5] = std::array::from_fn(|k| t[at(x, k, w)]);
                blur(t[0], t[1], t[2], t[3], t[4])
            };
        }
    }
    (nw, nh, o)
}

/// At most `levels` pictures, each half as large as the one before.
pub(crate) fn pyramid(w: usize, h: usize, g: Vec<f32>, levels: usize) -> Vec<Level> {
    let mut cur = (w, h, g);
    let mut out = Vec::new();
    loop {
        let next = half(cur.0, cur.1, &cur.2);
        let small = cur.0.min(cur.1) < 4 * R as usize;
        out.push(Level {
            w: cur.0,
            h: cur.1,
            g: cur.2,
        });
        if out.len() == levels || (out.len() > COARSE && small) {
            return out;
        }
        cur = next;
    }
}

/// Sum of products.
fn sum(a: &[[f32; N]; N], b: &[[f32; N]; N]) -> f32 {
    let mut s = [0.0f32; N];
    for (a, b) in a.iter().zip(b) {
        for k in 0..N {
            s[k] += a[k] * b[k];
        }
    }
    s.iter().sum()
}

/// Follow `p` (full-resolution px) from `a` to `b` over levels `hi..=lo`.
fn lk(a: &[Level], b: &[Level], p: P2, guess: P2, hi: usize, lo: usize) -> Option<P2> {
    let mut wide = [[0.0f32; M]; M];
    let (mut t, mut dx, mut dy, mut c) = (
        [[0.0f32; N]; N],
        [[0.0; N]; N],
        [[0.0; N]; N],
        [[0.0; N]; N],
    );
    let mut q = guess;
    for l in (lo..=hi).rev() {
        let s = 1.0 / (1 << l) as f32;
        let (pl, mut ql) = (p * s, q * s);
        a[l].patch(&pl, &mut wide);
        for y in 0..N {
            for x in 0..N {
                t[y][x] = wide[y + 1][x + 1];
                (dx[y][x], dy[y][x]) = scharr(&wide[y], &wide[y + 1], &wide[y + 2], x + 1);
            }
        }
        let xx = sum(&dx, &dx);
        let xy = sum(&dx, &dy);
        let yy = sum(&dy, &dy);
        let det = xx * yy - xy * xy;
        let min = 0.5 * (xx + yy - ((xx - yy).powi(2) + 4.0 * xy * xy).sqrt());
        if min / ((N * N) as f32) < 0.02 {
            if l == lo {
                return None;
            }
            continue;
        }
        let mut last = P2::zeros();
        for _ in 0..30 {
            if !b[l].inside(&ql) {
                return None;
            }
            b[l].patch(&ql, &mut c);
            for y in 0..N {
                for x in 0..N {
                    c[y][x] = t[y][x] - c[y][x];
                }
            }
            let (ex, ey) = (sum(&c, &dx), sum(&c, &dy));
            let d = P2::new(yy * ex - xy * ey, xx * ey - xy * ex) / det;
            ql += d;
            if d.norm() < 0.01 {
                break;
            }
            if (d + last).norm() < 0.01 {
                ql -= d * 0.5;
                break;
            }
            last = d;
        }
        q = ql / s;
    }
    Some(q)
}

/// Position in `b` and the forward-backward error.
pub(crate) fn follow(a: &[Level], b: &[Level], p: P2) -> Option<(P2, f32)> {
    let pass = |guess: P2, hi: usize, lo: usize| {
        let q = lk(a, b, p, guess, hi, lo)?;
        let back = lk(b, a, q, q + (p - guess), hi, lo)?;
        let fb = (back - p).norm();
        (fb < MAX_FB).then_some((q, fb))
    };
    let (mut q, mut err) = pass(p, a.len() - 1, COARSE)?;
    for lo in (0..COARSE).rev() {
        if let Some((n, fb)) = pass(q, lo + 1, lo)
            && (n - q).norm() < 3.0
            && fb < err + 0.2
        {
            (q, err) = (n, fb);
        }
    }
    Some((q, err))
}

/// Corners at the coarse level, away from `taken`; full-resolution px.
fn detect(l: &Level, taken: &[P2], max: usize) -> Vec<P2> {
    let (w, h) = (l.w, l.h);
    let mut d = vec![(0.0f32, 0.0f32); w * h];
    for y in 1..h - 1 {
        let [u, m, v]: [&[f32]; 3] = std::array::from_fn(|k| &l.g[(y + k - 1) * w..][..w]);
        for x in 1..w - 1 {
            d[y * w + x] = scharr(u, m, v, x);
        }
    }
    let mut e = vec![0.0f32; w * h];
    let mut top = 0.0f32;
    for y in 2..h.saturating_sub(2) {
        for x in 2..w - 2 {
            let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
            for r in y - 1..=y + 1 {
                for v in &d[r * w + x - 1..=r * w + x + 1] {
                    xx += v.0 * v.0;
                    xy += v.0 * v.1;
                    yy += v.1 * v.1;
                }
            }
            let m = 0.5 * (xx + yy - ((xx - yy).powi(2) + 4.0 * xy * xy).sqrt());
            e[y * w + x] = m;
            top = top.max(m);
        }
    }
    let mut c = Vec::new();
    for y in 2..h.saturating_sub(2) {
        for x in 2..w - 2 {
            let v = e[y * w + x];
            if v > (0.003 * top).max(1.0)
                && (y - 1..=y + 1).all(|r| e[r * w + x - 1..=r * w + x + 1].iter().all(|&o| o <= v))
            {
                c.push((v, x, y));
            }
        }
    }
    c.sort_by(|a, b| b.0.total_cmp(&a.0));
    let s = (1 << COARSE) as f32;
    let mut out = Vec::new();
    for (_, x, y) in c {
        if out.len() >= max {
            break;
        }
        let near = out
            .iter()
            .chain(taken)
            .any(|p: &P2| (p / s - P2::new(x as f32, y as f32)).norm_squared() < 50.0);
        if !near {
            out.push(P2::new(x as f32, y as f32) * s);
        }
    }
    out
}

pub struct Tracker {
    w: usize,
    h: usize,
    prev: Vec<Level>,
    live: Vec<(usize, P2)>,
    tracks: Vec<Vec<(usize, P2)>>,
    pub frames: usize,
    /// Points followed into each frame.
    pub followed: Vec<usize>,
    /// Areas to leave out: x, y, width, height.
    pub ignore: Vec<[f32; 4]>,
    /// Small copy of the last frame, and per frame the difference to it and
    /// the share of points that could be followed.
    small: Vec<f32>,
    change: Vec<(f32, f32)>,
}

/// A cut loses nearly all points and changes the picture far more than the
/// frames around it; fast camera movement does only one of these.
const CUT_FOLLOWED: f32 = 0.06;
const CUT_CHANGE: f32 = 10.0;

impl Tracker {
    pub fn new(w: usize, h: usize) -> Self {
        Tracker {
            w,
            h,
            prev: Vec::new(),
            live: Vec::new(),
            tracks: Vec::new(),
            frames: 0,
            followed: Vec::new(),
            ignore: Vec::new(),
            small: Vec::new(),
            change: Vec::new(),
        }
    }

    pub fn push(&mut self, gray: &[u8]) {
        let gray = gray.iter().map(|&x| x as f32).collect();
        let cur = pyramid(self.w, self.h, gray, LEVELS);
        let small = cur[cur.len() - 1].g.clone();
        let before = self.live.len().max(1) as f32;
        if !self.prev.is_empty() {
            let n = std::thread::available_parallelism().map_or(4, |x| x.get());
            let (a, b) = (&self.prev, &cur);
            let (w, h) = (self.w as f32 - MARGIN, self.h as f32 - MARGIN);
            let chunk = self.live.len().div_ceil(n).max(1);
            self.live = std::thread::scope(|sc| {
                let hs: Vec<_> = self
                    .live
                    .chunks(chunk)
                    .map(|c| {
                        sc.spawn(move || {
                            c.iter()
                                .filter_map(|&(j, p)| Some((j, follow(a, b, p)?.0)))
                                .filter(|(_, q)| q.x > MARGIN && q.y > MARGIN && q.x < w && q.y < h)
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
            });
        }
        let ignore = self.ignore.clone();
        let ignore = |p: &P2| {
            ignore
                .iter()
                .any(|r| p.x >= r[0] && p.y >= r[1] && p.x < r[0] + r[2] && p.y < r[1] + r[3])
        };
        self.live.retain(|x| !ignore(&x.1));
        self.followed.push(self.live.len());
        let d = small.iter().zip(&self.small).map(|(a, b)| (a - b).abs());
        let d = d.sum::<f32>() / small.len() as f32;
        self.change.push((d, self.live.len() as f32 / before));
        self.small = small;
        if self.live.len() < POINTS {
            let taken: Vec<P2> = self.live.iter().map(|x| x.1).collect();
            let mut found = detect(&cur[COARSE], &taken, POINTS - taken.len());
            found.retain(|p| !ignore(p));
            for p in found {
                self.live.push((self.tracks.len(), p));
                self.tracks.push(Vec::new());
            }
        }
        for &(j, p) in &self.live {
            self.tracks[j].push((self.frames, p));
        }
        self.prev = cur;
        self.frames += 1;
    }

    /// First frame of every shot.
    pub fn shots(&self) -> Vec<usize> {
        let c = &self.change;
        let at = |i: usize| c.get(i).map_or(0.0, |x| x.0);
        let mut v = vec![0];
        v.extend((1..c.len()).filter(|&i| {
            let around = if i > 1 {
                at(i - 1).max(at(i + 1))
            } else {
                at(i + 1)
            };
            c[i].1 < CUT_FOLLOWED && c[i].0 > CUT_CHANGE && c[i].0 > 1.5 * around
        }));
        v
    }

    /// The longest tracks of every part of the picture.
    pub fn finish(self) -> Vec<Vec<Obs>> {
        let mut keep = vec![false; self.tracks.len()];
        let mut order: Vec<usize> = (0..self.tracks.len())
            .filter(|&j| self.tracks[j].len() >= MIN_LEN)
            .collect();
        order.sort_by_key(|&j| std::cmp::Reverse(self.tracks[j].len()));
        let mut cells = std::collections::HashMap::<(usize, usize, usize), usize>::new();
        for &j in &order {
            for &(i, p) in &self.tracks[j] {
                if i % 5 == 0 {
                    let k = (
                        i,
                        (p.x * 8.0) as usize / self.w,
                        (p.y * 5.0) as usize / self.h,
                    );
                    let n = cells.entry(k).or_default();
                    if *n < 3 {
                        *n += 1;
                        keep[j] = true;
                    }
                }
            }
        }
        self.tracks
            .into_iter()
            .zip(keep)
            .filter(|x| x.1)
            .map(|(t, _)| {
                t.into_iter()
                    .map(|(frame, p)| Obs { frame, p: p.cast() })
                    .collect()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_a_moving_pattern_with_subpixel_precision() {
        let (w, h) = (640, 360);
        let img = |i: usize| -> Vec<u8> {
            let (ox, oy) = (3.3 * i as f64, -1.7 * i as f64);
            (0..w * h)
                .map(|k| {
                    let (x, y) = ((k % w) as f64 - ox, (k / w) as f64 - oy);
                    (128.0
                        + 40.0 * (0.11 * x).sin() * (0.13 * y).cos()
                        + 40.0 * (0.031 * x + 0.047 * y).sin()) as u8
                })
                .collect()
        };
        let mut t = Tracker::new(w, h);
        for i in 0..10 {
            t.push(&img(i));
        }
        let tr = t.finish();
        assert!(tr.len() > 20);
        for t in tr {
            let (a, b) = (&t[0], &t[t.len() - 1]);
            let n = (b.frame - a.frame) as f64;
            // Near the border a part of the window is missing.
            let r = R as f64;
            if [a.p, b.p]
                .iter()
                .all(|p| p.x > r && p.y > r && p.x < w as f64 - r && p.y < h as f64 - r)
            {
                assert!((b.p - a.p - Vector2::new(3.3, -1.7) * n).norm() < 0.1);
            }
        }
    }
}
