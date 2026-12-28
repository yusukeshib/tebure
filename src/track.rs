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

struct Level {
    w: usize,
    h: usize,
    /// Intensity and its x and y derivatives.
    d: Vec<[f32; 3]>,
}

impl Level {
    fn new(w: usize, h: usize, g: &[f32]) -> Self {
        let mut d = vec![[0.0; 3]; w * h];
        for y in 0..h {
            let (u, v) = (y.saturating_sub(1) * w, (y + 1).min(h - 1) * w);
            let m = y * w;
            for x in 0..w {
                let (l, r) = (x.saturating_sub(1), (x + 1).min(w - 1));
                let gx = 3.0 * (g[u + r] - g[u + l] + g[v + r] - g[v + l])
                    + 10.0 * (g[m + r] - g[m + l]);
                let gy = 3.0 * (g[v + l] - g[u + l] + g[v + r] - g[u + r])
                    + 10.0 * (g[v + x] - g[u + x]);
                d[m + x] = [g[m + x], gx / 32.0, gy / 32.0];
            }
        }
        Level { w, h, d }
    }

    fn inside(&self, p: &P2) -> bool {
        p.x >= 0.0 && p.y >= 0.0 && p.x < self.w as f32 && p.y < self.h as f32
    }

    /// Bilinear window around `p`, clamped at the border.
    fn window(&self, p: &P2, out: &mut [[f32; 3]]) {
        let (fx, fy) = (p.x.floor(), p.y.floor());
        let (ax, ay) = (p.x - fx, p.y - fy);
        let w = [
            (1.0 - ax) * (1.0 - ay),
            ax * (1.0 - ay),
            (1.0 - ax) * ay,
            ax * ay,
        ];
        let cx = |x: i32| x.clamp(0, self.w as i32 - 1) as usize;
        let cy = |y: i32| y.clamp(0, self.h as i32 - 1) as usize * self.w;
        let mut k = 0;
        for y in fy as i32 - R..=fy as i32 + R {
            let (r0, r1) = (cy(y), cy(y + 1));
            for x in fx as i32 - R..=fx as i32 + R {
                let (x0, x1) = (cx(x), cx(x + 1));
                let q = [
                    &self.d[r0 + x0],
                    &self.d[r0 + x1],
                    &self.d[r1 + x0],
                    &self.d[r1 + x1],
                ];
                for c in 0..3 {
                    out[k][c] = q[0][c] * w[0] + q[1][c] * w[1] + q[2][c] * w[2] + q[3][c] * w[3];
                }
                k += 1;
            }
        }
    }
}

fn half(w: usize, h: usize, g: &[f32]) -> (usize, usize, Vec<f32>) {
    const K: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
    let at = |i: usize, k: usize, n: usize| (2 * i + k).saturating_sub(2).min(n - 1);
    let mut t = vec![0.0; nw * h];
    for y in 0..h {
        for x in 0..nw {
            t[y * nw + x] = (0..5).map(|k| K[k] * g[y * w + at(x, k, w)]).sum();
        }
    }
    let mut o = vec![0.0; nw * nh];
    for y in 0..nh {
        for (k, c) in K.iter().enumerate() {
            let r = at(y, k, h) * nw;
            for x in 0..nw {
                o[y * nw + x] += c * t[r + x];
            }
        }
    }
    (nw, nh, o)
}

fn pyramid(w: usize, h: usize, g: &[u8]) -> Vec<Level> {
    let mut cur = (w, h, g.iter().map(|&x| x as f32).collect::<Vec<_>>());
    let mut out = Vec::new();
    loop {
        out.push(Level::new(cur.0, cur.1, &cur.2));
        if out.len() == LEVELS || (out.len() > COARSE && cur.0.min(cur.1) < 4 * R as usize) {
            return out;
        }
        cur = half(cur.0, cur.1, &cur.2);
    }
}

/// Follow `p` (full-resolution px) from `a` to `b` over levels `hi..=lo`.
fn lk(a: &[Level], b: &[Level], p: P2, guess: P2, hi: usize, lo: usize) -> Option<P2> {
    const N: usize = ((2 * R + 1) * (2 * R + 1)) as usize;
    let (mut t, mut c) = ([[0.0f32; 3]; N], [[0.0f32; 3]; N]);
    let mut q = guess;
    for l in (lo..=hi).rev() {
        let s = 1.0 / (1 << l) as f32;
        let (pl, mut ql) = (p * s, q * s);
        a[l].window(&pl, &mut t);
        let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
        for v in &t {
            xx += v[1] * v[1];
            xy += v[1] * v[2];
            yy += v[2] * v[2];
        }
        let det = xx * yy - xy * xy;
        let min = 0.5 * (xx + yy - ((xx - yy).powi(2) + 4.0 * xy * xy).sqrt());
        if min / (N as f32) < 0.02 {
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
            b[l].window(&ql, &mut c);
            let (mut ex, mut ey) = (0.0, 0.0);
            for (v, w) in t.iter().zip(&c) {
                let e = v[0] - w[0];
                ex += e * v[1];
                ey += e * v[2];
            }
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

fn follow(a: &[Level], b: &[Level], p: P2) -> Option<P2> {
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
    Some(q)
}

/// Corners at the coarse level, away from `taken`; full-resolution px.
fn detect(l: &Level, taken: &[P2], max: usize) -> Vec<P2> {
    let (w, h) = (l.w, l.h);
    let mut e = vec![0.0f32; w * h];
    let mut top = 0.0f32;
    for y in 2..h.saturating_sub(2) {
        for x in 2..w - 2 {
            let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
            for r in y - 1..=y + 1 {
                for v in &l.d[r * w + x - 1..=r * w + x + 1] {
                    xx += v[1] * v[1];
                    xy += v[1] * v[2];
                    yy += v[2] * v[2];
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
        let cur = pyramid(self.w, self.h, gray);
        let small: Vec<f32> = cur[cur.len() - 1].d.iter().map(|d| d[0]).collect();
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
                                .filter_map(|&(j, p)| Some((j, follow(a, b, p)?)))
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
            assert!((b.p - a.p - Vector2::new(3.3, -1.7) * n).norm() < 0.3);
        }
    }
}
