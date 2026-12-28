//! Self-calibrating rolling-shutter bundle adjustment.
//!
//! Unknowns: lens, sensor readout time, camera pose per frame, and a direction
//! with inverse depth per track. Points are eliminated (Schur complement); the
//! remaining pose system is banded because a track spans few frames.
use crate::lens::Lens;
use crate::so3::{M3, V3, exp, jr, jr_inv, log, skew};
use nalgebra::{Matrix3x2, SMatrix, Vector2};

/// Longer tracks are split: this bounds the matrix band and tracker drift.
const MAX_SPAN: usize = 90;
const MIN_TRACK: usize = 6;
/// Cost ratio above which translation and depth are kept.
const MIN_GAIN: f64 = 1.3;
/// Relative cost change that ends the final fit.
const FINE: f64 = 1e-5;
/// Smallest rise of the cost with a focal length 10% off that shows the tracks
/// determine the lens. On test footage it was at least 1.03 where the estimate
/// was right and at most 1.006 where it was wrong or right by luck.
pub const FIRM: f64 = 1.01;
/// lens (ln f, k1, k2) and readout
const GLOBALS: usize = 4;

#[derive(Clone, Copy)]
pub struct Obs {
    pub frame: usize,
    pub p: Vector2<f64>,
}

#[derive(Clone)]
struct Point {
    dir: V3,
    /// ln of the inverse depth
    lr: f64,
    /// Fixed reference position the direction and depth are measured from.
    anchor: V3,
}

#[derive(Clone)]
struct State {
    lens: Lens,
    readout: f64,
    r: Vec<M3>,
    c: Vec<V3>,
    pts: Vec<Point>,
}

/// A static scene point seen in frames `first..=last`.
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct ScenePoint {
    pub dir: [f64; 3],
    pub anchor: [f64; 3],
    pub rho: f64,
    pub first: usize,
    pub last: usize,
    /// Median reprojection error, px.
    pub err: f64,
    /// Standard deviation of `rho`.
    pub sd: f64,
}

pub struct Solution {
    pub points: Vec<ScenePoint>,
    pub lens: Lens,
    /// Sensor readout time as a fraction of the frame interval.
    pub readout: f64,
    pub r: Vec<M3>,
    pub c: Vec<V3>,
    /// One standard deviation of (ln f, k1, k2, readout).
    pub sigma: [f64; GLOBALS],
    /// Median reprojection error of the kept tracks, px.
    pub median_px: f64,
    pub kept: usize,
    pub tracks: usize,
    pub iterations: usize,
    pub converged: bool,
    /// Whether camera translation and depth were needed.
    pub translation: bool,
    /// Cost without translation over the cost with it.
    pub gain: f64,
    /// Cost with a focal length 10% shorter and longer over the best cost.
    pub firm: [f64; 2],
    /// Robust cost of every start, with its focal length.
    pub starts: Vec<(f64, f64)>,
}

/// Uniform cubic B-spline weights and their derivatives. The per-frame poses
/// are control points, not samples: an interpolating
/// spline (Catmull-Rom) damps fast shake between frames and biases the readout.
fn spline(x: f64) -> ([f64; 4], [f64; 4]) {
    let (y, x2) = (1.0 - x, x * x);
    let x3 = x2 * x;
    (
        [
            y * y * y / 6.0,
            (3.0 * x3 - 6.0 * x2 + 4.0) / 6.0,
            (-3.0 * x3 + 3.0 * x2 + 3.0 * x + 1.0) / 6.0,
            x3 / 6.0,
        ],
        [
            -0.5 * y * y,
            1.5 * x2 - 2.0 * x,
            -1.5 * x2 + x + 0.5,
            0.5 * x2,
        ],
    )
}

fn basis(d: &V3) -> Matrix3x2<f64> {
    let up = if d.y.abs() < 0.9 { V3::y() } else { V3::x() };
    let a = d.cross(&up).normalize();
    Matrix3x2::from_columns(&[a, d.cross(&a)])
}

struct Jac {
    e: Vector2<f64>,
    knots: [usize; 4],
    pose: [SMatrix<f64, 2, 6>; 4],
    glob: SMatrix<f64, 2, GLOBALS>,
    pt: SMatrix<f64, 2, 3>,
}

/// Relative rotation vectors from a knot to its spline neighbours, with the
/// inverse Jacobians the derivatives need.
pub struct Segment {
    phi: [V3; 4],
    jri: [M3; 4],
    jli: [M3; 4],
}

pub fn segments(r: &[M3]) -> Vec<Segment> {
    let n = r.len();
    (0..n)
        .map(|b| {
            let phi: [V3; 4] = std::array::from_fn(|o| {
                log(&(r[b].transpose() * r[(b + o).saturating_sub(1).min(n - 1)]))
            });
            Segment {
                jri: phi.map(|p| jr_inv(&p)),
                jli: phi.map(|p| jr_inv(&-p)),
                phi,
            }
        })
        .collect()
}

/// Camera orientation and position at a fractional frame time.
pub fn pose(seg: &[Segment], r: &[M3], c: &[V3], u: f64) -> (M3, V3) {
    let n = r.len();
    let u = u.clamp(0.0, (n - 1) as f64);
    let b = u.floor() as usize;
    let w = spline(u - b as f64).0;
    let psi: V3 = (0..4).map(|o| seg[b].phi[o] * w[o]).sum();
    let pos = (0..4)
        .map(|o| c[(b + o).saturating_sub(1).min(n - 1)] * w[o])
        .sum();
    (r[b] * exp(&psi), pos)
}

impl State {
    fn segments(&self) -> Vec<Segment> {
        segments(&self.r)
    }

    #[allow(clippy::needless_range_loop)]
    fn eval(&self, seg: &[Segment], j: usize, o: &Obs, height: f64, full: bool) -> Jac {
        let n = self.r.len();
        let row = o.p.y / height - 0.5;
        let free = o.frame as f64 + self.readout * row;
        let u = free.clamp(0.0, (n - 1) as f64);
        let b = (u.floor() as usize).min(n - 1);
        let (w, dw) = spline(u - b as f64);
        let knots: [usize; 4] = std::array::from_fn(|o| (b + o).saturating_sub(1).min(n - 1));
        let s = &seg[b];
        let psi: V3 = (0..4).map(|o| s.phi[o] * w[o]).sum();
        let e = exp(&psi);
        let rt = (self.r[b] * e).transpose();
        let pt = &self.pts[j];
        let rho = pt.lr.exp();
        let rel: V3 = (0..4).map(|o| self.c[knots[o]] * w[o]).sum::<V3>() - pt.anchor;
        let ray = rt * (pt.dir - rel * rho);
        let pr = self.lens.project(&ray);
        let mut out = Jac {
            e: pr.p - o.p,
            knots,
            pose: [SMatrix::zeros(); 4],
            glob: SMatrix::zeros(),
            pt: SMatrix::zeros(),
        };
        if !full {
            return out;
        }
        let d_rot = pr.d_ray * skew(&ray);
        let d_psi = d_rot * jr(&psi);
        let d_c = -(pr.d_ray * rt) * rho;
        let mut base = d_rot * e.transpose();
        for o in 0..4 {
            if o != 1 {
                let g = d_psi * s.jri[o] * w[o];
                out.pose[o].fixed_view_mut::<2, 3>(0, 0).copy_from(&g);
                base -= d_psi * s.jli[o] * w[o];
            }
            out.pose[o]
                .fixed_view_mut::<2, 3>(0, 3)
                .copy_from(&(d_c * w[o]));
        }
        out.pose[1].fixed_view_mut::<2, 3>(0, 0).copy_from(&base);
        out.glob.fixed_view_mut::<2, 3>(0, 0).copy_from(&pr.d_lens);
        let dpsi: V3 = (0..4).map(|o| s.phi[o] * dw[o]).sum();
        let dc: V3 = (0..4).map(|o| self.c[knots[o]] * dw[o]).sum();
        if u == free {
            out.glob.set_column(3, &((d_psi * dpsi + d_c * dc) * row));
        }
        let m = pr.d_ray * rt;
        out.pt
            .fixed_view_mut::<2, 2>(0, 0)
            .copy_from(&(m * basis(&pt.dir)));
        out.pt.set_column(2, &(d_c * rel));
        out
    }

    /// The state `k` times as far from here as `o`.
    fn toward(&self, o: &State, k: f64) -> State {
        let mix = |a: f64, b: f64| a + (b - a) * k;
        let (a, b) = (&self.lens, &o.lens);
        let mut n = o.clone();
        n.lens.f = mix(a.f.ln(), b.f.ln()).exp();
        n.lens.k1 = mix(a.k1, b.k1);
        n.lens.k2 = mix(a.k2, b.k2);
        n.readout = mix(self.readout, o.readout).clamp(-1.0, 1.0);
        for (n, a) in n.r.iter_mut().zip(&self.r) {
            *n = a * exp(&(log(&(a.transpose() * *n)) * k));
        }
        for (n, a) in n.c.iter_mut().zip(&self.c) {
            *n = a + (*n - a) * k;
        }
        for (n, a) in n.pts.iter_mut().zip(&self.pts) {
            n.dir = (a.dir + (n.dir - a.dir) * k).normalize();
            n.lr = mix(a.lr, n.lr).clamp(-12.0, 6.0);
        }
        n
    }

    /// Measure every point from the camera position at its first observation.
    fn reanchor(&mut self, tracks: &[Vec<Obs>]) {
        for (p, t) in self.pts.iter_mut().zip(tracks) {
            let a = self.c[t[0].frame];
            let x = p.dir - (a - p.anchor) * p.lr.exp();
            let l = x.norm().max(1e-6);
            *p = Point {
                dir: x / l,
                lr: p.lr - l.ln(),
                anchor: a,
            };
        }
    }
}

/// Symmetric band matrix (lower part, row-major) with a dense border.
struct System {
    n: usize,
    w: usize,
    band: Vec<f64>,
    border: Vec<[f64; GLOBALS]>,
    corner: SMatrix<f64, GLOBALS, GLOBALS>,
    rhs: Vec<f64>,
    rhs_g: SMatrix<f64, GLOBALS, 1>,
    diag: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((ca, ta), (cb, tb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut s = [0.0; 8];
    for (x, y) in ca.iter().zip(cb) {
        for k in 0..8 {
            s[k] += x[k] * y[k];
        }
    }
    s.iter().sum::<f64>() + ta.iter().zip(tb).map(|(x, y)| x * y).sum::<f64>()
}

impl System {
    fn new(n: usize, w: usize) -> Self {
        System {
            n,
            w,
            band: vec![0.0; n * (w + 1)],
            border: vec![[0.0; GLOBALS]; n],
            corner: SMatrix::zeros(),
            rhs: vec![0.0; n],
            rhs_g: SMatrix::zeros(),
            diag: vec![0.0; n],
        }
    }
    /// Entry (i, j) with j <= i.
    fn at(&mut self, i: usize, j: usize) -> &mut f64 {
        &mut self.band[i * (self.w + 1) + self.w + j - i]
    }
    fn add(&mut self, o: &System) {
        let z = |a: &mut [f64], b: &[f64]| a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
        z(&mut self.band, &o.band);
        z(&mut self.rhs, &o.rhs);
        z(&mut self.diag, &o.diag);
        for (a, b) in self.border.iter_mut().zip(&o.border) {
            z(a, b);
        }
        self.corner += o.corner;
        self.rhs_g += o.rhs_g;
    }
    /// Replace the band by its Cholesky factor, block by block.
    fn factor(&mut self) -> Option<()> {
        const B: usize = 48;
        let (n, w) = (self.n, self.w);
        // Entry (i, j) is at i * w + w + j: a plain matrix with row stride w, of
        // which only the entries in the band may be touched.
        let at = |i: usize, j: usize| i * w + w + j;
        let mut panel = vec![0.0; (w + 1) * B];
        let mut square = [0.0; B * B];
        for k in (0..n).step_by(B) {
            let e = (k + B).min(n);
            for i in k..e {
                let lo = k.max(i.saturating_sub(w));
                let (done, cur) = self.band.split_at_mut(at(i, lo));
                for j in lo..=i {
                    let from = lo.max(j.saturating_sub(w));
                    let v = if j == i {
                        cur[i - lo] - dot(&cur[from - lo..i - lo], &cur[from - lo..i - lo])
                    } else {
                        let row = &done[at(j, from)..=at(j, j)];
                        (cur[j - lo] - dot(&cur[from - lo..j - lo], &row[..j - from]))
                            / row[j - from]
                    };
                    cur[j - lo] = v;
                }
                let v = cur[i - lo];
                if v.is_nan() || v <= 0.0 {
                    return None;
                }
                cur[i - lo] = v.sqrt();
            }
            let end = (e + w).min(n);
            for i in e..end {
                let x = &mut panel[(i - e) * B..(i - e + 1) * B];
                x.fill(0.0);
                let lo = k.max(i.saturating_sub(w));
                if lo >= e {
                    continue;
                }
                x[lo - k..e - k].copy_from_slice(&self.band[at(i, lo)..at(i, e)]);
                for j in lo..e {
                    let from = lo.max(j.saturating_sub(w));
                    let row = &self.band[at(j, from)..=at(j, j)];
                    x[j - k] =
                        (x[j - k] - dot(&x[from - k..j - k], &row[..j - from])) / row[j - from];
                }
                self.band[at(i, lo)..at(i, e)].copy_from_slice(&x[lo - k..e - k]);
            }
            for c in (e..end).step_by(B) {
                let f = (c + B).min(end);
                let right = panel[(c - e) * B..].as_ptr();
                // SAFETY: the operands are rows c..end and c..f of `panel`. The
                // first product fills `square`; the second one changes the
                // entries (f..end, c..f), which are all inside the band.
                unsafe {
                    let b = B as isize;
                    matrixmultiply::dgemm(
                        f - c,
                        B,
                        f - c,
                        1.0,
                        right,
                        b,
                        1,
                        right,
                        1,
                        b,
                        0.0,
                        square.as_mut_ptr(),
                        b,
                        1,
                    );
                    if f < end {
                        assert!(at(end - 1, f - 1) < self.band.len());
                        matrixmultiply::dgemm(
                            end - f,
                            B,
                            f - c,
                            -1.0,
                            panel[(f - e) * B..].as_ptr(),
                            b,
                            1,
                            right,
                            1,
                            b,
                            1.0,
                            self.band[at(f, c)..].as_mut_ptr(),
                            w as isize,
                            1,
                        );
                    }
                }
                for i in c..f {
                    let row = &mut self.band[at(i, c)..=at(i, i)];
                    for (x, y) in row.iter_mut().zip(&square[(i - c) * B..]) {
                        *x -= y;
                    }
                }
            }
        }
        Some(())
    }

    /// Solve in place; returns the steps and the inverse of the global block.
    #[allow(clippy::type_complexity)]
    fn solve(
        mut self,
    ) -> Option<(
        Vec<f64>,
        SMatrix<f64, GLOBALS, 1>,
        SMatrix<f64, GLOBALS, GLOBALS>,
    )> {
        self.factor()?;
        let (n, w) = (self.n, self.w);
        let s = w + 1;
        for i in 0..n {
            let lo = i.saturating_sub(w);
            let cur = &self.band[i * s..(i + 1) * s];
            for j in lo..i {
                let l = cur[w + j - i];
                self.rhs[i] -= l * self.rhs[j];
                for g in 0..GLOBALS {
                    self.border[i][g] -= l * self.border[j][g];
                }
            }
            self.rhs[i] /= cur[w];
            for b in &mut self.border[i] {
                *b /= cur[w];
            }
        }
        for i in 0..n {
            let b = SMatrix::<f64, GLOBALS, 1>::from_row_slice(&self.border[i]);
            self.corner -= b * b.transpose();
            self.rhs_g -= b * self.rhs[i];
        }
        let inv = self.corner.cholesky()?.inverse();
        let xg = inv * self.rhs_g;
        let mut x = self.rhs;
        for i in (0..n).rev() {
            x[i] -= (0..GLOBALS).map(|g| self.border[i][g] * xg[g]).sum::<f64>();
            x[i] /= self.band[i * s + w];
            for j in i.saturating_sub(w)..i {
                x[j] -= self.band[i * s + w + j - i] * x[i];
            }
        }
        Some((x, xg, inv))
    }
}

struct Problem<'a> {
    tracks: &'a [Vec<Obs>],
    /// Tracks left out as movers or drifting.
    keep: Vec<bool>,
    height: f64,
    /// Residual scale of the Cauchy loss, px.
    scale: f64,
    translation: bool,
    width: f64,
    known: Known,
    /// Relative cost change that counts as converged.
    tol: f64,
    /// Stop below this cost.
    enough: f64,
}

/// Values the caller knows; the rest is estimated.
#[derive(Clone, Copy, Default)]
pub struct Known {
    /// Focal length, px.
    pub focal: Option<f64>,
    /// Readout as a fraction of the frame interval.
    pub readout: Option<f64>,
    /// Distortion k1 and k2.
    pub shape: Option<(f64, f64)>,
}

/// Weight that pins a known value.
const P_KNOWN: f64 = 1e5;

/// Real lenses lie near the line from equidistant fisheye (0, 0) to pinhole
/// (1/3, 2/15). Weight of that prior in units of the residual scale: tracks on
/// blurred or moving things otherwise buy a better fit with an absurd lens.
const P_LENS: f64 = 5.0;
/// sqrt-weights of the weak priors, px per unit
const P_DEPTH: f64 = 0.3;
const P_ROT_ACC: f64 = 50.0;
const P_POS_ACC: f64 = 3.0;

impl Problem<'_> {
    /// Unknowns per frame.
    fn dof(&self) -> usize {
        if self.translation { 6 } else { 3 }
    }

    fn active(&self) -> Vec<usize> {
        (0..self.tracks.len()).filter(|&j| self.keep[j]).collect()
    }

    /// Prior residuals and their derivative by (ln f, k1, k2, readout).
    fn global_prior(
        &self,
        s: &State,
    ) -> (SMatrix<f64, GLOBALS, 1>, SMatrix<f64, GLOBALS, GLOBALS>) {
        let w = P_LENS * self.scale;
        let (a, b) = (w / 0.25, w / 0.1);
        let pin = |x: Option<f64>| if x.is_some() { P_KNOWN } else { 0.1 };
        let (pf, pr) = (pin(self.known.focal), pin(self.known.readout));
        if let Some((k1, k2)) = self.known.shape {
            let e = SMatrix::from([[
                (s.lens.f / self.known.focal.unwrap_or(self.width)).ln() * pf,
                (s.lens.k1 - k1) * P_KNOWN,
                (s.lens.k2 - k2) * P_KNOWN,
                (s.readout - self.known.readout.unwrap_or(0.5)) * pr,
            ]]);
            let d = SMatrix::<f64, GLOBALS, 1>::new(pf, P_KNOWN, P_KNOWN, pr);
            return (e, SMatrix::from_diagonal(&d));
        }
        let e = SMatrix::from([[
            (s.lens.f / self.known.focal.unwrap_or(self.width)).ln() * pf,
            (s.lens.k1 - 1.0 / 6.0) * a,
            (s.lens.k2 - 0.4 * s.lens.k1) * b,
            (s.readout - self.known.readout.unwrap_or(0.5)) * pr,
        ]]);
        let mut j = SMatrix::<f64, GLOBALS, GLOBALS>::zeros();
        j[(0, 0)] = pf;
        j[(1, 1)] = a;
        j[(2, 1)] = -0.4 * b;
        j[(2, 2)] = b;
        j[(3, 3)] = pr;
        (e, j)
    }

    fn accel(s: &State, i: usize) -> (V3, V3) {
        let rot = log(&(s.r[i].transpose() * s.r[i + 1])) + log(&(s.r[i].transpose() * s.r[i - 1]));
        (
            rot * P_ROT_ACC,
            (s.c[i + 1] + s.c[i - 1] - s.c[i] * 2.0) * P_POS_ACC,
        )
    }

    fn cost(&self, s: &State) -> f64 {
        let seg = s.segments();
        let s2 = self.scale * self.scale;
        let mut sum = 0.0;
        for j in self.active() {
            for o in &self.tracks[j] {
                sum += s2 * (s.eval(&seg, j, o, self.height, false).e.norm_squared() / s2).ln_1p();
            }
            sum += (P_DEPTH * s.pts[j].lr).powi(2);
        }
        for i in 1..s.r.len() - 1 {
            let (a, b) = Self::accel(s, i);
            sum += a.norm_squared() + b.norm_squared();
        }
        0.5 * (sum + self.global_prior(s).0.norm_squared())
    }

    /// One damped Gauss-Newton step; also the undamped inverse global block.
    #[allow(clippy::type_complexity)]
    fn step(&self, s: &State, lambda: f64) -> Option<(State, SMatrix<f64, GLOBALS, GLOBALS>)> {
        let n = s.r.len();
        let seg = s.segments();
        let act = self.active();
        let dof = self.dof();
        let span = |&j: &usize| {
            let t = &self.tracks[j];
            t[t.len() - 1].frame - t[0].frame + 5
        };
        let w = dof * act.iter().map(span).max()? - 1;
        let threads = std::thread::available_parallelism()
            .map_or(4, |x| x.get())
            .min(8);
        type Elim = (usize, usize, Vec<[f64; 3]>, M3, V3);
        let parts: Vec<(System, Vec<Elim>)> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    let (seg, act) = (&seg, &act);
                    sc.spawn(move || {
                        let mut sys = System::new(dof * n, w);
                        let mut el = Vec::new();
                        for &j in act.iter().skip(t).step_by(threads) {
                            el.extend(self.eliminate(s, seg, j, lambda, &mut sys));
                        }
                        (sys, el)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut it = parts.into_iter();
        let (mut sys, mut elim) = it.next()?;
        for (p, e) in it {
            sys.add(&p);
            elim.extend(e);
        }
        for i in 1..n - 1 {
            let (ra, ca) = Self::accel(s, i);
            let both = [(0, ra, P_ROT_ACC), (3, ca, P_POS_ACC)];
            for (off, e, wt) in both.into_iter().take(dof / 3) {
                let k = [(i - 1, wt), (i, -2.0 * wt), (i + 1, wt)];
                for a in 0..3 {
                    for (x, &(fi, wi)) in k.iter().enumerate() {
                        let r = dof * fi + off + a;
                        sys.rhs[r] -= wi * e[a];
                        sys.diag[r] += wi * wi;
                        for &(fj, wj) in &k[..=x] {
                            *sys.at(r, dof * fj + off + a) += wi * wj;
                        }
                    }
                }
            }
        }
        let (ge, gj) = self.global_prior(s);
        sys.corner += gj.transpose() * gj;
        sys.rhs_g -= gj.transpose() * ge;
        for i in 0..dof * n {
            // gauge: first pose fixed
            let d = if i < dof {
                1e12
            } else {
                lambda * sys.diag[i] + 1e-9
            };
            *sys.at(i, i) += d;
        }
        let (x, xg, inv) = sys.solve()?;
        let mut o = s.clone();
        o.lens.f *= xg[0].clamp(-0.3, 0.3).exp();
        o.lens.k1 += xg[1];
        o.lens.k2 += xg[2];
        o.readout = (s.readout + xg[3]).clamp(-1.0, 1.0);
        for i in 0..n {
            let x = &x[dof * i..dof * (i + 1)];
            o.r[i] *= exp(&V3::from_column_slice(&x[..3]));
            if self.translation {
                o.c[i] += V3::from_column_slice(&x[3..]);
            }
        }
        for (j, lo, wm, vi, b) in elim {
            let mut r = b;
            let m = wm.len() - GLOBALS;
            for (k, row) in wm.iter().enumerate() {
                let v = if k < m { x[dof * lo + k] } else { xg[k - m] };
                for a in 0..3 {
                    r[a] -= row[a] * v;
                }
            }
            let d = vi * r;
            let p = &mut o.pts[j];
            p.dir = (p.dir + basis(&p.dir) * d.xy()).normalize();
            if self.translation {
                p.lr = (p.lr + d.z.clamp(-1.0, 1.0)).clamp(-12.0, 6.0);
            }
        }
        Some((o, inv))
    }

    #[allow(clippy::type_complexity)]
    fn eliminate(
        &self,
        s: &State,
        seg: &[Segment],
        j: usize,
        lambda: f64,
        sys: &mut System,
    ) -> Option<(usize, usize, Vec<[f64; 3]>, M3, V3)> {
        let n = s.r.len();
        let t = &self.tracks[j];
        let lo = t[0].frame.saturating_sub(2);
        let hi = (t[t.len() - 1].frame + 2).min(n - 1);
        let dof = self.dof();
        let m = dof * (hi - lo + 1);
        let mut wm = vec![[0.0; 3]; m + GLOBALS];
        let mut v = M3::zeros();
        let mut b = V3::zeros();
        let s2 = self.scale * self.scale;
        for o in t {
            let mut q = s.eval(seg, j, o, self.height, true);
            let wt = 1.0 / (1.0 + q.e.norm_squared() / s2);
            if !self.translation {
                q.pt.set_column(2, &Vector2::zeros());
            }
            v += q.pt.transpose() * q.pt * wt;
            b -= q.pt.transpose() * q.e * wt;
            sys.corner += q.glob.transpose() * q.glob * wt;
            sys.rhs_g -= q.glob.transpose() * q.e * wt;
            let gw = q.glob.transpose() * q.pt * wt;
            for g in 0..GLOBALS {
                for a in 0..3 {
                    wm[m + g][a] += gw[(g, a)];
                }
            }
            for a in 0..4 {
                let ia = dof * q.knots[a];
                let jt = q.pose[a].transpose() * wt;
                let (jw, je, jg) = (jt * q.pt, jt * q.e, jt * q.glob);
                for r in 0..dof {
                    for c in 0..3 {
                        wm[ia - dof * lo + r][c] += jw[(r, c)];
                    }
                    sys.rhs[ia + r] -= je[r];
                    for g in 0..GLOBALS {
                        sys.border[ia + r][g] += jg[(r, g)];
                    }
                }
                for c in 0..4 {
                    let ic = dof * q.knots[c];
                    let h = jt * q.pose[c];
                    for r in 0..dof {
                        for k in 0..dof {
                            if ic + k <= ia + r {
                                *sys.at(ia + r, ic + k) += h[(r, k)];
                            }
                        }
                        if ia == ic {
                            sys.diag[ia + r] += h[(r, r)];
                        }
                    }
                }
            }
        }
        v[(2, 2)] += P_DEPTH * P_DEPTH;
        b.z -= P_DEPTH * P_DEPTH * s.pts[j].lr;
        for a in 0..3 {
            v[(a, a)] += lambda * v[(a, a)] + 1e-9;
        }
        let vi = v.try_inverse()?;
        let y: Vec<[f64; 3]> = wm
            .iter()
            .map(|r| (vi * V3::from_column_slice(r)).into())
            .collect();
        let base = dof * lo;
        let [w0, w1, w2]: [Vec<f64>; 3] =
            std::array::from_fn(|a| wm.iter().map(|r| r[a]).collect());
        for (i, yi) in y[..m].iter().enumerate() {
            let row = (base + i) * (sys.w + 1) + sys.w - i;
            let row = &mut sys.band[row..=row + i];
            for (((x, a), b), c) in row.iter_mut().zip(&w0).zip(&w1).zip(&w2) {
                *x -= yi[0] * a + yi[1] * b + yi[2] * c;
            }
            sys.rhs[base + i] -= yi[0] * b.x + yi[1] * b.y + yi[2] * b.z;
            for g in 0..GLOBALS {
                let r = &wm[m + g];
                sys.border[base + i][g] -= yi[0] * r[0] + yi[1] * r[1] + yi[2] * r[2];
            }
        }
        for g in 0..GLOBALS {
            let yg = V3::from(y[m + g]);
            sys.rhs_g[g] -= yg.dot(&b);
            for h in 0..GLOBALS {
                sys.corner[(g, h)] -= yg.dot(&V3::from(wm[m + h]));
            }
        }
        Some((j, lo, wm, vi, b))
    }

    /// Levenberg-Marquardt. Returns the cost, iterations and convergence.
    fn run(&self, s: &mut State, max: usize) -> (f64, usize, bool) {
        let mut cost = self.cost(s);
        let (mut lambda, mut grow, mut small) = (1e-3, 4.0, 0);
        for it in 1..=max {
            let next = self.step(s, lambda).map(|(o, _)| (self.cost(&o), o));
            match next {
                Some((mut c, mut o)) if c < cost => {
                    // Robust weights make the steps too short along flat valleys:
                    // go further the same way while that helps.
                    let mut far = 2.0;
                    while lambda < 1e-3 && far < 100.0 {
                        let p = s.toward(&o, 2.0);
                        let d = self.cost(&p);
                        if d >= c {
                            break;
                        }
                        (c, o) = (d, p);
                        far *= 2.0;
                    }
                    small = if cost - c < self.tol * cost {
                        small + 1
                    } else {
                        0
                    };
                    cost = c;
                    *s = o;
                    lambda = (lambda * 0.2).max(1e-10);
                    grow = 4.0;
                    if small >= 2 || cost < self.enough {
                        return (cost, it, true);
                    }
                }
                _ => {
                    lambda *= grow;
                    grow *= 2.0;
                    if lambda > 1e8 {
                        return (cost, it, true);
                    }
                }
            }
        }
        (cost, max, false)
    }

    /// Median reprojection error of every track.
    fn track_errors(&self, s: &State) -> Vec<f64> {
        let seg = s.segments();
        let err = |j: usize| {
            median(
                self.tracks[j]
                    .iter()
                    .map(|o| s.eval(&seg, j, o, self.height, false).e.norm())
                    .collect(),
            )
        };
        (0..self.tracks.len()).map(err).collect()
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let k = v.len() / 2;
    *v.select_nth_unstable_by(k, f64::total_cmp).1
}

/// Rotation `r` with `a = r * b` for most pairs.
fn align(pairs: &[(V3, V3)]) -> M3 {
    let mut r = M3::identity();
    for it in 0..10 {
        let e: Vec<f64> = pairs.iter().map(|(a, b)| (a - r * b).norm()).collect();
        let s = if it == 0 {
            f64::INFINITY
        } else {
            2.0 * median(e.clone()) + 1e-6
        };
        let mut h = M3::zeros();
        for ((a, b), e) in pairs.iter().zip(&e) {
            h += a * b.transpose() / (1.0 + (e / s).powi(2));
        }
        let svd = h.svd(true, true);
        let (Some(u), Some(vt)) = (svd.u, svd.v_t) else {
            return r;
        };
        let d = (u * vt).determinant().signum();
        r = u * M3::from_diagonal(&V3::new(1.0, 1.0, d)) * vt;
    }
    r
}

fn initial(tracks: &[Vec<Obs>], n: usize, lens: Lens) -> State {
    let mut by: Vec<Vec<(usize, V3)>> = vec![Vec::new(); n];
    for (j, t) in tracks.iter().enumerate() {
        for o in t {
            by[o.frame].push((j, lens.unproject(&o.p)));
        }
    }
    let mut r = vec![M3::identity(); n];
    let mut sum = vec![V3::zeros(); tracks.len()];
    for i in 0..n {
        if i > 0 {
            let prev: std::collections::HashMap<usize, V3> = by[i - 1].iter().copied().collect();
            let pairs: Vec<_> = by[i]
                .iter()
                .filter_map(|(j, d)| Some((*prev.get(j)?, *d)))
                .collect();
            r[i] = r[i - 1]
                * if pairs.len() >= 3 {
                    align(&pairs)
                } else {
                    M3::identity()
                };
        }
        for (j, d) in &by[i] {
            sum[*j] += r[i] * d;
        }
    }
    let pts = sum.iter().map(|d| Point {
        dir: d.normalize(),
        lr: 0.0,
        anchor: V3::zeros(),
    });
    State {
        lens,
        readout: 0.3,
        r,
        c: vec![V3::zeros(); n],
        pts: pts.collect(),
    }
}

/// Split tracks so that none spans more than `MAX_SPAN` frames.
pub fn split(tracks: Vec<Vec<Obs>>) -> Vec<Vec<Obs>> {
    let mut out: Vec<Vec<Obs>> = Vec::new();
    for t in tracks {
        let mut cur: Vec<Obs> = Vec::new();
        for o in t {
            if cur.first().is_some_and(|f| o.frame - f.frame >= MAX_SPAN) {
                out.push(std::mem::take(&mut cur));
            }
            cur.push(o);
        }
        out.push(cur);
    }
    out.retain(|t| t.len() >= MIN_TRACK);
    out
}

/// Camera orientation alone, with a known lens and readout. Coarser than
/// [`solve`] where the camera moved, but it cannot be led astray by things that
/// move through the picture as easily.
pub fn turns(tracks: &[Vec<Obs>], frames: usize, height: f64, lens: Lens, readout: f64) -> Vec<M3> {
    let width = 2.0 * lens.cx;
    let unit = width.max(height) / 1920.0;
    let mut pb = Problem {
        tracks,
        keep: vec![true; tracks.len()],
        height,
        scale: 3.0 * unit,
        translation: false,
        width,
        known: Known {
            focal: Some(lens.f),
            readout: Some(readout),
            shape: Some((lens.k1, lens.k2)),
        },
        tol: 1e-4,
        enough: 0.0,
    };
    let mut s = initial(tracks, frames, lens);
    s.readout = readout;
    for _ in 0..2 {
        pb.run(&mut s, 30);
        let e = pb.track_errors(&s);
        pb.scale = median(e).max(0.5 * unit);
    }
    s.r
}

/// Estimate lens, readout and camera motion. `tracks` must come from [`split`],
/// sorted by frame.
pub fn solve(
    tracks: &[Vec<Obs>],
    frames: usize,
    width: f64,
    height: f64,
    known: Known,
) -> Option<Solution> {
    if frames < 4 || tracks.len() < 8 {
        return None;
    }
    let mk = |f, k1, k2| Lens {
        f: known.focal.unwrap_or(f),
        k1,
        k2,
        cx: width / 2.0,
        cy: height / 2.0,
    };
    let half = width.max(height) / 2.0;
    let starts = [
        mk(half / 32.5f64.to_radians().tan(), 1.0 / 3.0, 2.0 / 15.0),
        mk(half / 45f64.to_radians(), 0.0, 0.0),
        mk(half / 60f64.to_radians(), 0.0, 0.0),
    ];
    let unit = width.max(height) / 1920.0;
    // The search over starts only has to find the right minimum. It needs the
    // long tracks for that: with short ones real footage ends in wrong minima.
    let search = |translation: bool| Problem {
        tracks,
        keep: vec![true; tracks.len()],
        height,
        scale: 3.0 * unit,
        translation,
        width,
        known,
        tol: 3e-4,
        enough: 0.0,
    };
    let turned: Vec<_> = std::thread::scope(|sc| {
        let hs = starts.map(|lens| {
            let search = &search;
            sc.spawn(move || {
                let mut s = initial(tracks, frames, lens);
                s.readout = known.readout.unwrap_or(s.readout);
                let (cost, it, _) = search(false).run(&mut s, 40);
                (cost, s, it)
            })
        });
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut distinct: Vec<(f64, State, usize)> = Vec::new();
    for t in turned {
        let same = |o: &(f64, State, usize)| {
            let (a, b) = (&o.1.lens, &t.1.lens);
            (a.f / b.f).ln().abs() < 0.02
                && (a.k1 - b.k1).abs() < 0.02
                && (a.k2 - b.k2).abs() < 0.02
                && (o.0 / t.0).ln().abs() < 0.01
        };
        if !distinct.iter().any(same) {
            distinct.push(t);
        }
    }
    let deepen = |(_, mut s, a): (f64, State, usize)| {
        let pb = search(true);
        // Break the symmetry between depth and translation.
        for (j, p) in s.pts.iter_mut().enumerate() {
            p.lr = 0.1 * ((j as f64 * 0.618_034).fract() - 0.5);
        }
        let mut t = s.clone();
        let (cost, b, _) = pb.run(&mut s, 60);
        // Near and far swapped with the opposite translation explains a long
        // lens almost as well (depth reversal), and descent cannot cross over.
        let mean = s.pts.iter().map(|p| p.lr).sum::<f64>() / s.pts.len() as f64;
        for (p, q) in t.pts.iter_mut().zip(&s.pts) {
            p.lr = (mean - q.lr).clamp(-3.0, 3.0);
        }
        for (c, d) in t.c.iter_mut().zip(&s.c) {
            *c = -d;
        }
        let (cost2, b2, _) = pb.run(&mut t, 60);
        [(cost, s, a + b), (cost2, t, b2)]
    };
    let mut runs: Vec<_> = std::thread::scope(|sc| {
        let hs: Vec<_> = distinct
            .into_iter()
            .map(|d| sc.spawn(|| deepen(d)))
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let summary = runs.iter().map(|r| (r.1.lens.f, r.0)).collect();
    runs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (_, mut s, mut iterations) = runs.swap_remove(0);
    let mut pb = Problem {
        tracks,
        keep: vec![true; tracks.len()],
        height,
        scale: 1.0,
        translation: true,
        width,
        known,
        tol: 1e-4,
        enough: 0.0,
    };
    let (mut converged, mut med, mut cost) = (false, 0.0, 0.0);
    for _ in 0..5 {
        let e = pb.track_errors(&s);
        med = median(pb.active().iter().map(|&j| e[j]).collect());
        let keep: Vec<bool> = e.iter().map(|&x| x < (4.0 * med).max(0.3 * unit)).collect();
        let changed = keep.iter().zip(&pb.keep).filter(|(a, b)| a != b).count();
        let same = changed <= keep.len() / 100;
        pb.keep = keep;
        pb.scale = (2.0 * med).max(0.1 * unit);
        s.reanchor(tracks);
        let before = pb.cost(&s);
        let (c, it, ok) = pb.run(&mut s, 100);
        cost = c;
        iterations += it;
        converged = ok;
        // Finish the fit only when it no longer changes which tracks take part.
        // A lens the footage barely shows can creep along a flat valley for ever.
        let creeping = before - c < 0.05 * c;
        if same && (ok || creeping) {
            if pb.tol == FINE || !ok {
                break;
            }
            pb.tol = FINE;
        }
    }
    // Translation and depth absorb lens errors when the camera only rotates, so
    // they must earn their place.
    let mut q = s.clone();
    q.c.fill(V3::zeros());
    for p in &mut q.pts {
        p.anchor = V3::zeros();
        p.lr = 0.0;
    }
    pb.translation = false;
    pb.enough = MIN_GAIN * cost;
    pb.tol = FINE;
    let (rot_cost, it, ok) = pb.run(&mut q, 100);
    pb.enough = 0.0;
    iterations += it;
    let gain = rot_cost / cost;
    if gain < MIN_GAIN {
        s = q;
        converged = ok;
        let (_, it, ok) = pb.run(&mut s, 100);
        iterations += it;
        converged &= ok;
    } else {
        pb.translation = true;
    }
    // How much worse the fit becomes with a focal length 10% off.
    let base = pb.cost(&s);
    let firm = std::thread::scope(|sc| {
        let f = |k: f64| {
            let (pb, s) = (&pb, &s);
            move || {
                let h = Problem {
                    keep: pb.keep.clone(),
                    known: Known {
                        focal: Some(s.lens.f * k),
                        ..pb.known
                    },
                    // Below this the answer is no, however far it can go.
                    enough: FIRM * base,
                    tol: 1e-4,
                    ..*pb
                };
                let mut s = s.clone();
                s.lens.f *= k;
                h.run(&mut s, 60);
                h.cost(&s) / base
            }
        };
        let (a, b) = (sc.spawn(f(1.0 / 1.1)), sc.spawn(f(1.1)));
        [a.join().unwrap(), b.join().unwrap()]
    });
    let var = (med / 1.177).powi(2);
    let inv = pb.step(&s, 0.0).map(|(_, i)| i);
    let sigma = std::array::from_fn(|g| inv.map_or(f64::INFINITY, |i| (i[(g, g)] * var).sqrt()));
    let e = pb.track_errors(&s);
    let median_px = median(pb.active().iter().map(|&j| e[j]).collect());
    let kept = pb.active().len();
    let seg = s.segments();
    let depth_sd = |j: usize, err: f64| {
        let info: f64 = tracks[j]
            .iter()
            .map(|o| s.eval(&seg, j, o, height, true).pt.column(2).norm_squared())
            .sum();
        s.pts[j].lr.exp() * err.max(0.05 * unit) / (info + 1e-12).sqrt()
    };
    let points = pb
        .active()
        .iter()
        .map(|&j| ScenePoint {
            dir: s.pts[j].dir.into(),
            anchor: s.pts[j].anchor.into(),
            rho: if pb.translation {
                s.pts[j].lr.exp()
            } else {
                0.0
            },
            first: tracks[j][0].frame,
            last: tracks[j][tracks[j].len() - 1].frame,
            err: e[j],
            sd: depth_sd(j, e[j]),
        })
        .collect();
    Some(Solution {
        points,
        lens: s.lens,
        readout: s.readout,
        r: s.r,
        c: s.c,
        sigma,
        median_px,
        kept,
        tracks: tracks.len(),
        iterations,
        converged,
        translation: pb.translation,
        gain,
        firm,
        starts: summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave2(t: f64, k: f64, a: f64) -> V3 {
        (wave(t, k, a) + wave(1.73 * t, k + 1.0, 0.6 * a) + wave(3.1 * t, k + 2.0, 0.3 * a)) * 0.7
    }

    fn wave(t: f64, k: f64, a: f64) -> V3 {
        V3::new(
            (0.31 * t + k).sin(),
            (0.47 * t + 2.0 * k).cos(),
            (0.23 * t + 3.0 * k).sin(),
        ) * a
    }

    /// Exact rolling-shutter observations of random points.
    fn scene(
        lens: Lens,
        readout: f64,
        frames: usize,
        points: usize,
        rot: f64,
        pos: f64,
        multi: bool,
    ) -> Vec<Vec<Obs>> {
        let w = if multi { wave2 } else { wave };
        let mut out = Vec::new();
        for j in 0..points {
            let g = |m: f64| (j as f64 * m).fract();
            let px = Vector2::new(
                (0.1 + 0.8 * g(0.754_877)) * 1920.0,
                (0.1 + 0.8 * g(0.569_84)) * 1080.0,
            );
            let x = lens.unproject(&px) * (2.0 + 8.0 * g(0.618_034));
            let mut t = Vec::new();
            for i in 0..frames {
                let mut p = Vector2::new(960.0, 540.0);
                for _ in 0..30 {
                    let u = i as f64 + readout * (p.y / 1080.0 - 0.5);
                    p = lens
                        .project(&(exp(&w(u, 0.3, rot)).transpose() * (x - w(u, 1.1, pos))))
                        .p;
                }
                if p.x > 0.0 && p.x < 1920.0 && p.y > 0.0 && p.y < 1080.0 {
                    t.push(Obs { frame: i, p });
                }
            }
            out.push(t);
        }
        split(out)
    }

    #[test]
    fn jacobian_matches_finite_differences() {
        let lens = Lens {
            f: 1000.0,
            k1: 0.2,
            k2: 0.05,
            cx: 960.0,
            cy: 540.0,
        };
        let r: Vec<M3> = (0..6).map(|i| exp(&wave(i as f64, 0.2, 0.3))).collect();
        let c: Vec<V3> = (0..6).map(|i| wave(i as f64, 0.9, 0.2)).collect();
        let dir = V3::new(0.2, 0.1, 1.0).normalize();
        let s = State {
            lens,
            readout: 0.6,
            r,
            c,
            pts: vec![Point {
                dir,
                lr: -0.4,
                anchor: V3::new(0.1, 0.0, 0.05),
            }],
        };
        for frame in [0, 2, 3, 5] {
            let o = Obs {
                frame,
                p: Vector2::new(900.0, 900.0),
            };
            let j = s.eval(&s.segments(), 0, &o, 1080.0, true);
            let h = 1e-6;
            let fd = |f: &dyn Fn(&mut State, f64)| {
                let e = |x| {
                    let mut t = s.clone();
                    f(&mut t, x);
                    t.eval(&t.segments(), 0, &o, 1080.0, false).e
                };
                (e(h) - e(-h)) / (2.0 * h)
            };
            for k in 0..6 {
                for a in 0..6 {
                    let want: Vector2<f64> = (0..4)
                        .filter(|&q| j.knots[q] == k)
                        .map(|q| j.pose[q].column(a).into_owned())
                        .sum();
                    let got = fd(&|t, x| {
                        let mut v = V3::zeros();
                        v[a % 3] = x;
                        if a < 3 {
                            t.r[k] *= exp(&v)
                        } else {
                            t.c[k] += v
                        }
                    });
                    assert!(
                        (got - want).norm() < 1e-3,
                        "frame {frame} knot {k} axis {a}: {got} {want}"
                    );
                }
            }
            let g = [
                fd(&|t, x| t.lens.f *= x.exp()),
                fd(&|t, x| t.lens.k1 += x),
                fd(&|t, x| t.lens.k2 += x),
                fd(&|t, x| t.readout += x),
            ];
            for (a, g) in g.iter().enumerate() {
                assert!((g - j.glob.column(a)).norm() < 1e-3, "global {a}");
            }
            let b = basis(&dir);
            for a in 0..3 {
                let g = fd(&|t, x| {
                    if a < 2 {
                        t.pts[0].dir = (dir + b.column(a) * x).normalize()
                    } else {
                        t.pts[0].lr += x
                    }
                });
                assert!((g - j.pt.column(a)).norm() < 1e-3, "point {a}");
            }
        }
    }

    #[test]
    fn recovers_lens_and_readout_without_a_profile() {
        // The long lens with translation is where depth reversal traps descent.
        for (f, k1, k2, rot, pos, multi) in [
            (1370.0, 0.3, 0.14, 0.02, 0.02, false),
            (1370.0, 0.3, 0.14, 0.06, 0.06, true),
            (920.0, -0.03, 0.0, 0.02, 0.1, false),
        ] {
            let lens = Lens {
                f,
                k1,
                k2,
                cx: 960.0,
                cy: 540.0,
            };
            let s = solve(
                &scene(lens, 0.5, 60, 100, rot, pos, multi),
                60,
                1920.0,
                1080.0,
                Known::default(),
            )
            .unwrap();
            assert!(s.converged && s.kept == s.tracks);
            assert!((s.lens.f / f - 1.0).abs() < 0.005, "{:?}", s.lens);
            assert!((s.readout - 0.5).abs() < 0.01, "{}", s.readout);
            assert!(s.median_px < 0.05, "{}", s.median_px);
        }
    }
}
