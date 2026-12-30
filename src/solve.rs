//! Self-calibrating rolling-shutter bundle adjustment.
//!
//! Unknowns: lens, sensor readout time, camera pose per frame, and a direction
//! with inverse depth per track. Points are eliminated (Schur complement); the
//! remaining pose system is banded because a track spans few frames.
use crate::knots::{PARTS, Pull, pull};
use crate::lens::Lens;
use crate::so3::{M3, V3, exp, jr, jr_inv, log, skew, turn};
use nalgebra::{Matrix2x3, Matrix3x2, SMatrix, Vector2};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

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
/// The columns right of the poses: globals and the right side of the system.
const RIGHT: usize = GLOBALS + 1;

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
    /// What the kept tracks say about a further rotation of each frame.
    pub pulls: Vec<[Pull; PARTS]>,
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

    /// Reprojection error and its derivative by a further rotation.
    fn sight(
        &self,
        seg: &[Segment],
        j: usize,
        o: &Obs,
        height: f64,
    ) -> Option<(Vector2<f64>, Matrix2x3<f64>)> {
        let u = o.frame as f64 + self.readout * (o.p.y / height - 0.5);
        let u = u.clamp(0.0, (self.r.len() - 1) as f64);
        let (r, c) = pose(seg, &self.r, &self.c, u);
        let pt = &self.pts[j];
        let ray = r.tr_mul(&(pt.dir - (c - pt.anchor) * pt.lr.exp()));
        // Too far aside to be in the picture: a wrong point.
        if ray.z < 0.1 * ray.norm() {
            return None;
        }
        let pr = self.lens.project(&ray);
        Some((pr.p - o.p, pr.d_ray * skew(&ray)))
    }

    /// Reprojection error alone.
    fn error(&self, seg: &[Segment], j: usize, o: &Obs, height: f64) -> Vector2<f64> {
        let n = self.r.len();
        let u = o.frame as f64 + self.readout * (o.p.y / height - 0.5);
        let u = u.clamp(0.0, (n - 1) as f64);
        let b = u.floor() as usize;
        let w = spline(u - b as f64).0;
        let (mut psi, mut c) = (V3::zeros(), V3::zeros());
        for (o, w) in w.iter().enumerate() {
            psi += seg[b].phi[o] * *w;
            c += self.c[(b + o).saturating_sub(1).min(n - 1)] * *w;
        }
        let pt = &self.pts[j];
        let x = self.r[b].tr_mul(&(pt.dir - (c - pt.anchor) * pt.lr.exp()));
        let ray = turn(&-psi, &x);
        self.lens.point(&ray) - o.p
    }

    /// Reprojection error with its derivatives.
    #[allow(clippy::needless_range_loop)]
    fn eval(&self, seg: &[Segment], j: usize, o: &Obs, height: f64) -> Jac {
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
        let d_rot = pr.d_ray * skew(&ray);
        let d_psi = d_rot * jr(&psi);
        let m = pr.d_ray * rt;
        let d_c = -m * rho;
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

/// Threads that share the work. Always the same number: the parts of one step
/// have to fit together, and asking the system takes long on Linux.
fn threads() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    let count = || std::thread::available_parallelism().map_or(4, |x| x.get());
    *COUNT.get_or_init(|| count().min(8))
}

/// Results of `f(t)` for every thread `t`.
fn spread<T: Send>(f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    std::thread::scope(|sc| {
        let f = &f;
        let hs: Vec<_> = (1..threads()).map(|t| sc.spawn(move || f(t))).collect();
        let mut out = vec![f(0)];
        out.extend(hs.into_iter().map(|h| h.join().unwrap()));
        out
    })
}

// The matrix unit of Apple processors, several times faster than `matrixmultiply`
// and only reachable through this library, which every Mac has.
#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_dgemm(
        order: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        la: i32,
        b: *const f64,
        lb: i32,
        beta: f64,
        c: *mut f64,
        lc: i32,
    );
}

/// A dense matrix in a slice, with the distances between rows and columns.
type View<'a> = (&'a [f64], usize, usize);

/// `c -= a * b` for `m` x `k` times `k` x `n`; `c` has rows `stride` apart.
fn subtract(c: &mut [f64], stride: usize, (m, k, n): (usize, usize, usize), a: View, b: View) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    let last = |i, j, (rows, cols)| (i - 1) * rows + (j - 1) * cols;
    assert!(n <= stride && last(m, n, (stride, 1)) < c.len());
    assert!(last(m, k, (a.1, a.2)) < a.0.len() && last(k, n, (b.1, b.2)) < b.0.len());
    #[cfg(target_os = "macos")]
    // SAFETY: the last entries are inside the slices, and those of `c` differ.
    unsafe {
        let order = |(_, rows, cols): View| if cols == 1 { (111, rows) } else { (112, cols) };
        let ((ta, la), (tb, lb)) = (order(a), order(b));
        cblas_dgemm(
            101,
            ta,
            tb,
            m as i32,
            n as i32,
            k as i32,
            -1.0,
            a.0.as_ptr(),
            la as i32,
            b.0.as_ptr(),
            lb as i32,
            1.0,
            c.as_mut_ptr(),
            stride as i32,
        );
    }
    #[cfg(not(target_os = "macos"))]
    // SAFETY: the last entries are inside the slices, and those of `c` differ.
    unsafe {
        matrixmultiply::dgemm(
            m,
            k,
            n,
            -1.0,
            a.0.as_ptr(),
            a.1 as isize,
            a.2 as isize,
            b.0.as_ptr(),
            b.1 as isize,
            b.2 as isize,
            1.0,
            c.as_mut_ptr(),
            stride as isize,
            1,
        );
    }
}

/// Rows of the matrix are handled in blocks of this size: 8 frames, or 16
/// without translation.
const B: usize = 48;

/// One block of rows of a symmetric matrix, lower part. Few tracks are long, so
/// every block starts at a column of its own.
struct Rows {
    /// First column, a multiple of `B`.
    lo: usize,
    width: usize,
    a: Vec<f64>,
    right: Vec<[f64; RIGHT]>,
}

impl Rows {
    /// Turn block `i` into its part of the Cholesky factor and solve for the
    /// right columns. Waits for the blocks above; `None` if one of them failed.
    fn factor(mut self, i: usize, above: &[OnceLock<Option<Rows>>]) -> Option<Rows> {
        let (lo, width, m) = (self.lo, self.width, self.right.len());
        // What the blocks above take from the last square, column by column.
        let mut own = [[0.0; B]; B];
        for (j, up) in above.iter().enumerate().take(i).skip(lo / B) {
            let up = up.wait().as_ref()?;
            let (at, from) = (j * B, lo.max(up.lo));
            // A transposed copy of this square: whole columns at once are faster.
            let mut x = [[0.0; B]; B];
            for (r, row) in self.a.chunks_exact(width).enumerate() {
                for (x, v) in x.iter_mut().zip(&row[at - lo..]) {
                    x[r] = *v;
                }
            }
            subtract(
                x.as_flattened_mut(),
                B,
                (B, at - from, m),
                (&up.a[from - up.lo..], up.width, 1),
                (&self.a[from - lo..], 1, width),
            );
            for c in 0..B {
                let (done, rest) = x.split_at_mut(c);
                let l = &up.a[c * up.width + at - up.lo..][..=c];
                for (d, l) in done.iter().zip(l) {
                    for (x, d) in rest[0].iter_mut().zip(d) {
                        *x -= l * d;
                    }
                }
                for x in &mut rest[0] {
                    *x /= l[c];
                }
            }
            for (r, row) in self.a.chunks_exact_mut(width).enumerate() {
                for (x, v) in x.iter().zip(&mut row[at - lo..]) {
                    *v = x[r];
                }
            }
            let flat = x.as_flattened();
            subtract(
                own.as_flattened_mut(),
                B,
                (m, B, m),
                (flat, 1, B),
                (flat, B, 1),
            );
            for (x, up) in x.iter().zip(&up.right) {
                for (y, x) in self.right.iter_mut().zip(x) {
                    for (y, up) in y.iter_mut().zip(up) {
                        *y -= x * up;
                    }
                }
            }
        }
        // The last square itself, also column by column.
        let at = i * B - lo;
        for c in 0..m {
            let (done, rest) = own.split_at_mut(c);
            let cur = &mut rest[0];
            for (r, x) in cur.iter_mut().enumerate().take(m).skip(c) {
                *x += self.a[r * width + at + c];
            }
            for d in done.iter() {
                let l = d[c];
                for (x, d) in cur.iter_mut().zip(d) {
                    *x -= l * d;
                }
            }
            if cur[c].is_nan() || cur[c] <= 0.0 {
                return None;
            }
            let root = cur[c].sqrt();
            for x in cur.iter_mut() {
                *x /= root;
            }
            for r in c..m {
                self.a[r * width + at + c] = cur[r];
            }
            let y = self.right[c].map(|y| y / root);
            self.right[c] = y;
            for (right, l) in self.right.iter_mut().zip(cur.iter()).skip(c + 1) {
                for (r, y) in right.iter_mut().zip(&y) {
                    *r -= l * y;
                }
            }
        }
        Some(self)
    }
}

/// A track without its point: its part of the reduced system is `h - z * z'`.
struct Reduced {
    track: usize,
    /// First frame, and the number of pose unknowns from there on.
    lo: usize,
    m: usize,
    /// Where its three rows of `m + RIGHT` columns start in [`Normal::z`].
    z: usize,
    /// Cholesky factor of the point block.
    l: M3,
}

/// Columns of the derivatives by four poses, the globals and the error.
const SEEN: usize = 4 * 6 + RIGHT;

/// Normal equations of some of the tracks. A row of `h` has the entries of its
/// frame and the three before.
#[derive(Default)]
struct Normal {
    h: Vec<f64>,
    right: Vec<[f64; RIGHT]>,
    corner: SMatrix<f64, RIGHT, RIGHT>,
    tracks: Vec<Reduced>,
    z: Vec<f64>,
    /// Two weighted rows of derivatives per observation, by its last knot.
    seen: Vec<Vec<[f64; SEEN]>>,
}

impl Normal {
    /// Add the products of the derivatives in `seen`.
    fn sum(&mut self, dof: usize) {
        for (last, seen) in self.seen.iter().enumerate() {
            let j = seen.as_flattened();
            // Minus the sum of all products.
            let mut p = [[0.0; SEEN]; SEEN];
            let size = (SEEN, seen.len(), SEEN);
            subtract(p.as_flattened_mut(), SEEN, size, (j, 1, SEEN), (j, SEEN, 1));
            let (poses, globals) = p.split_at(4 * 6);
            for (r, p) in poses[..4 * dof]
                .iter()
                .enumerate()
                .skip(3usize.saturating_sub(last) * dof)
            {
                // Its frame is the last block of the row of `h`.
                let (k, used) = ((last * dof + r) - 3 * dof, (r / dof + 1) * dof);
                let row = &mut self.h[(k + 1) * 4 * dof - used..][..used];
                row.iter_mut().zip(p).for_each(|(h, p)| *h -= p);
                self.right[k]
                    .iter_mut()
                    .zip(&p[4 * 6..])
                    .for_each(|(h, p)| *h -= p);
            }
            for (a, p) in globals.iter().enumerate() {
                for (b, p) in p[4 * 6..].iter().enumerate() {
                    self.corner[(a, b)] -= p;
                }
            }
        }
    }
}

/// Memory kept from step to step: getting it from the system takes longer than
/// some of the sums.
struct Work {
    /// One for every thread.
    parts: Vec<Mutex<Normal>>,
    free: Mutex<Vec<Vec<f64>>>,
}

impl Work {
    fn new() -> Self {
        Work {
            parts: (0..threads()).map(|_| Mutex::default()).collect(),
            free: Mutex::default(),
        }
    }
    fn take(&self) -> Vec<f64> {
        self.free.lock().unwrap().pop().unwrap_or_default()
    }
    fn give(&self, v: impl IntoIterator<Item = Vec<f64>>) {
        self.free.lock().unwrap().extend(v);
    }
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
        let act = self.active();
        let part = |t: usize| {
            let mut sum = 0.0;
            for &j in act.iter().skip(t).step_by(threads()) {
                for o in &self.tracks[j] {
                    sum += s2 * (s.error(&seg, j, o, self.height).norm_squared() / s2).ln_1p();
                }
                sum += (P_DEPTH * s.pts[j].lr).powi(2);
            }
            sum
        };
        let mut sum: f64 = spread(part).iter().sum();
        for i in 1..s.r.len() - 1 {
            let (a, b) = Self::accel(s, i);
            sum += a.norm_squared() + b.norm_squared();
        }
        0.5 * (sum + self.global_prior(s).0.norm_squared())
    }

    /// One damped Gauss-Newton step; also the undamped inverse global block.
    #[allow(clippy::type_complexity)]
    fn step(
        &self,
        s: &State,
        lambda: f64,
        work: &Work,
    ) -> Option<(State, SMatrix<f64, GLOBALS, GLOBALS>)> {
        let n = s.r.len();
        let seg = s.segments();
        let act = self.active();
        let dof = self.dof();
        spread(|t| {
            let sys = &mut *work.parts[t].lock().unwrap();
            sys.h.clear();
            sys.h.resize(dof * n * 4 * dof, 0.0);
            sys.right.clear();
            sys.right.resize(dof * n, [0.0; RIGHT]);
            sys.corner.fill(0.0);
            sys.tracks.clear();
            sys.z.clear();
            sys.seen.resize(n, Vec::new());
            sys.seen.iter_mut().for_each(Vec::clear);
            for &j in act.iter().skip(t).step_by(threads()) {
                if self.translation {
                    self.eliminate::<6>(s, &seg, j, lambda, sys);
                } else {
                    self.eliminate::<3>(s, &seg, j, lambda, sys);
                }
            }
            sys.sum(dof);
        });
        let mut parts: Vec<_> = work.parts.iter().map(|p| p.lock().unwrap()).collect();
        let sys = &mut *parts[0];
        for i in 1..n - 1 {
            let (ra, ca) = Self::accel(s, i);
            let both = [(0, ra, P_ROT_ACC), (3, ca, P_POS_ACC)];
            for (off, e, wt) in both.into_iter().take(dof / 3) {
                let k = [(i - 1, wt), (i, -2.0 * wt), (i + 1, wt)];
                for a in 0..3 {
                    for (x, &(fi, wi)) in k.iter().enumerate() {
                        let r = dof * fi + off + a;
                        sys.right[r][GLOBALS] -= wi * e[a];
                        for &(fj, wj) in &k[..=x] {
                            sys.h[r * 4 * dof + dof * (3 + fj - fi) + off + a] += wi * wj;
                        }
                    }
                }
            }
        }
        let (ge, gj) = self.global_prior(s);
        let mut corner: SMatrix<f64, RIGHT, RIGHT> = parts.iter().map(|p| p.corner).sum();
        let mut g = corner.fixed_view_mut::<GLOBALS, RIGHT>(0, 0);
        let mut left = g.fixed_view_mut::<GLOBALS, GLOBALS>(0, 0);
        left += gj.transpose() * gj;
        let mut rhs = g.fixed_view_mut::<GLOBALS, 1>(0, GLOBALS);
        rhs -= gj.transpose() * ge;

        // Every track with its rows of `z`.
        let mut order: Vec<(&Reduced, &[f64])> = parts
            .iter()
            .flat_map(|p| p.tracks.iter().map(|t| (t, &p.z[t.z..])))
            .collect();
        order.sort_by_key(|t| t.0.lo);
        // First column of every block of rows, in ascending order.
        let count = (dof * n).div_ceil(B);
        let mut first: Vec<usize> = (0..count)
            .map(|i| (i * B).saturating_sub(3 * dof) / B * B)
            .collect();
        for (t, _) in &order {
            for f in &mut first[t.lo * dof / B..=(t.lo * dof + t.m - 1) / B] {
                *f = (*f).min(t.lo * dof / B * B);
            }
        }
        let (next, blocks) = (
            AtomicUsize::new(0),
            Vec::from_iter((0..count).map(|_| OnceLock::new())),
        );
        spread(|_| {
            let mut z = work.take();
            loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= count {
                    break;
                }
                let a = work.take();
                let rows = self.rows(&parts, &order, i, first[i], n, lambda, a, &mut z);
                let _ = blocks[i].set(rows.factor(i, &blocks));
            }
            work.give([z]);
        });
        let blocks: Vec<Rows> = blocks
            .into_iter()
            .map(|b| b.into_inner()?)
            .collect::<Option<_>>()?;
        for r in blocks.iter().flat_map(|b| &b.right) {
            let r = SMatrix::<f64, RIGHT, 1>::from(*r);
            corner -= r * r.transpose();
        }
        let inv = corner
            .fixed_view::<GLOBALS, GLOBALS>(0, 0)
            .cholesky()?
            .inverse();
        let xg = inv * corner.fixed_view::<GLOBALS, 1>(0, GLOBALS);
        let right: SMatrix<f64, RIGHT, 1> =
            SMatrix::from_fn(|g, _| if g < GLOBALS { -xg[g] } else { 1.0 });
        let mut x = vec![0.0; dof * n];
        for (i, b) in blocks.iter().enumerate() {
            for (r, y) in b.right.iter().enumerate() {
                x[i * B + r] = right.dot(&SMatrix::from(*y));
            }
        }
        for (i, b) in blocks.iter().enumerate().rev() {
            for (r, row) in b.a.chunks_exact(b.width).enumerate().rev() {
                let (done, at) = x[b.lo..].split_at_mut(i * B + r - b.lo);
                at[0] /= row[done.len()];
                for (x, l) in done.iter_mut().zip(row) {
                    *x -= l * at[0];
                }
            }
        }

        work.give(blocks.into_iter().map(|b| b.a));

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
        for (t, z) in order {
            let x = &x[dof * t.lo..][..t.m];
            let d = V3::from_fn(|a, _| {
                let (z, zg) = z[a * (t.m + RIGHT)..][..t.m + RIGHT].split_at(t.m);
                zg.iter().zip(&right).map(|(z, x)| z * x).sum::<f64>() - dot(z, x)
            });
            let Some(d) = t.l.tr_solve_lower_triangular(&d) else {
                continue;
            };
            let p = &mut o.pts[t.track];
            p.dir = (p.dir + basis(&p.dir) * d.xy()).normalize();
            if self.translation {
                p.lr = (p.lr + d.z.clamp(-1.0, 1.0)).clamp(-12.0, 6.0);
            }
        }
        Some((o, inv))
    }

    /// Block `i` of the rows of the reduced system, from column `lo` on.
    #[allow(clippy::too_many_arguments)]
    fn rows(
        &self,
        parts: &[std::sync::MutexGuard<Normal>],
        order: &[(&Reduced, &[f64])],
        i: usize,
        lo: usize,
        n: usize,
        lambda: f64,
        mut a: Vec<f64>,
        z: &mut Vec<f64>,
    ) -> Rows {
        let dof = self.dof();
        let (from, to) = (i * B, ((i + 1) * B).min(dof * n));
        let width = to - lo;
        a.clear();
        a.resize((to - from) * width, 0.0);
        let mut right = vec![[0.0; RIGHT]; to - from];
        for (r, row) in a.chunks_exact_mut(width).enumerate() {
            let k = from + r;
            // The first frames have fewer than three before them.
            let frame = k / dof * dof;
            let cut = (3 * dof).saturating_sub(frame);
            let start = frame + cut - 3 * dof - lo;
            for p in parts {
                let h = &p.h[k * 4 * dof + cut..(k + 1) * 4 * dof];
                for (x, h) in row[start..].iter_mut().zip(h) {
                    *x += h;
                }
                for (x, y) in right[r].iter_mut().zip(&p.right[k]) {
                    *x += y;
                }
            }
            // gauge: first pose fixed
            let x = &mut row[k - lo];
            *x += if k < dof { 1e12 } else { lambda * *x + 1e-9 };
        }
        // The tracks seen in these frames, as rows of `z`. They are sorted, so
        // those that reach back to a column come first, and nothing left of the
        // block of columns where a track starts is used.
        let wide = 3 * B;
        let mut starts = Vec::new();
        for (t, rows) in order {
            let (a, b) = (t.lo * dof, t.lo * dof + t.m);
            if a >= to {
                break;
            }
            if b <= from {
                continue;
            }
            for r in 0..dof.div_ceil(3) + 1 {
                let used = starts.len() * width;
                if z.len() < used + width {
                    z.resize(used + width, 0.0);
                }
                starts.push(a);
                let row = &mut z[used..used + width];
                let end = b.min(to);
                row[(a - lo) / wide * wide..a - lo].fill(0.0);
                row[a - lo..end - lo].copy_from_slice(&rows[r * (t.m + RIGHT)..][..end - a]);
                row[end - lo..].fill(0.0);
            }
        }
        for c in (lo..to).step_by(wide) {
            let end = (c + wide).min(to);
            let k = starts.partition_point(|&s| s < end);
            subtract(
                &mut a[c - lo..],
                width,
                (to - from, k, end - c),
                (z.get(from - lo..).unwrap_or_default(), 1, width),
                (z.get(c - lo..).unwrap_or_default(), width, 1),
            );
        }
        Rows {
            lo,
            width,
            a,
            right,
        }
    }

    /// Add track `j` to the normal equations and eliminate its point.
    /// `D` is the number of unknowns per frame.
    fn eliminate<const D: usize>(
        &self,
        s: &State,
        seg: &[Segment],
        j: usize,
        lambda: f64,
        sys: &mut Normal,
    ) {
        let t = &self.tracks[j];
        let lo = t[0].frame.saturating_sub(2);
        let hi = (t[t.len() - 1].frame + 2).min(s.r.len() - 1);
        let m = D * (hi - lo + 1);
        let len = m + RIGHT;
        let at = sys.z.len();
        sys.z.resize(at + 3 * len, 0.0);
        let z = &mut sys.z[at..];
        let mut v = M3::zeros();
        let s2 = self.scale * self.scale;
        for o in t {
            let mut q = s.eval(seg, j, o, self.height);
            let wt = 1.0 / (1.0 + q.e.norm_squared() / s2);
            if !self.translation {
                q.pt.set_column(2, &Vector2::zeros());
            }
            v += q.pt.transpose() * q.pt * wt;
            let [gx, gy]: [[f64; RIGHT]; 2] = std::array::from_fn(|y| {
                std::array::from_fn(|g| if g < GLOBALS { q.glob[(y, g)] } else { -q.e[y] })
            });
            for a in 0..RIGHT {
                for c in 0..3 {
                    z[c * len + m + a] += (gx[a] * q.pt[(0, c)] + gy[a] * q.pt[(1, c)]) * wt;
                }
            }
            // The derivatives by the poses of the four frames up to the last knot.
            // At the ends of the shot several knots are the same frame.
            let last = q.knots[3];
            let mut px = [[0.0; D]; 4];
            let mut py = [[0.0; D]; 4];
            for (k, d) in q.knots.iter().zip(&q.pose) {
                for r in 0..D {
                    px[3 + k - last][r] += d[(0, r)];
                    py[3 + k - last][r] += d[(1, r)];
                }
            }
            for a in 3 + q.knots[0] - last..4 {
                let f = last + a - 3;
                for c in 0..3 {
                    let (x, y) = (q.pt[(0, c)] * wt, q.pt[(1, c)] * wt);
                    let z = &mut z[c * len + (f - lo) * D..][..D];
                    for r in 0..D {
                        z[r] += px[a][r] * x + py[a][r] * y;
                    }
                }
            }
            let root = wt.sqrt();
            for (p, g) in [(&px, &gx), (&py, &gy)] {
                let mut row = [0.0; SEEN];
                for (x, p) in row.iter_mut().zip(p.as_flattened()) {
                    *x = p * root;
                }
                for (x, g) in row[4 * 6..].iter_mut().zip(g) {
                    *x = g * root;
                }
                sys.seen[last].push(row);
            }
        }
        v[(2, 2)] += P_DEPTH * P_DEPTH;
        z[2 * len + m + GLOBALS] -= P_DEPTH * P_DEPTH * s.pts[j].lr;
        for a in 0..3 {
            v[(a, a)] += lambda * v[(a, a)] + 1e-9;
        }
        let Some(l) = v.cholesky().map(|c| c.l()) else {
            return;
        };
        let (z0, rest) = z.split_at_mut(len);
        let (z1, z2) = rest.split_at_mut(len);
        for ((a, b), c) in z0.iter_mut().zip(z1).zip(z2) {
            *a /= l.m11;
            *b = (*b - l.m21 * *a) / l.m22;
            *c = (*c - l.m31 * *a - l.m32 * *b) / l.m33;
        }
        for z in z.chunks_exact(len) {
            let (z, g) = z.split_at(m);
            for (y, z) in sys.right[D * lo..].iter_mut().zip(z) {
                for (y, g) in y.iter_mut().zip(g) {
                    *y -= z * g;
                }
            }
            let g = SMatrix::<f64, RIGHT, 1>::from_column_slice(g);
            sys.corner -= g * g.transpose();
        }
        sys.tracks.push(Reduced {
            track: j,
            lo,
            m,
            z: at,
            l,
        });
    }

    /// Levenberg-Marquardt. Returns the cost, iterations and convergence.
    fn run(&self, s: &mut State, max: usize) -> (f64, usize, bool) {
        let work = Work::new();
        let mut cost = self.cost(s);
        let (mut lambda, mut grow, mut small) = (1e-3, 4.0, 0);
        for it in 1..=max {
            let next = self.step(s, lambda, &work).map(|(o, _)| (self.cost(&o), o));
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
                    .map(|o| s.error(&seg, j, o, self.height).norm())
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
    let inv = pb.step(&s, 0.0, &Work::new()).map(|(_, i)| i);
    let sigma = std::array::from_fn(|g| inv.map_or(f64::INFINITY, |i| (i[(g, g)] * var).sqrt()));
    let e = pb.track_errors(&s);
    let median_px = median(pb.active().iter().map(|&j| e[j]).collect());
    let kept = pb.active().len();
    let seg = s.segments();
    let depth_sd = |j: usize, err: f64| {
        let info: f64 = tracks[j]
            .iter()
            .map(|o| s.eval(&seg, j, o, height).pt.column(2).norm_squared())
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
    let mut pulls = vec![[[0.0; 9]; PARTS]; frames];
    for (j, o) in pb
        .active()
        .iter()
        .flat_map(|&j| tracks[j].iter().map(move |o| (j, o)))
    {
        if let Some((e, d)) = s.sight(&seg, j, o, height) {
            let part = (o.p.y / height * PARTS as f64).clamp(0.0, PARTS as f64 - 1.0);
            pull(&mut pulls[o.frame][part as usize], e, &d, pb.scale);
        }
    }
    Some(Solution {
        points,
        lens: s.lens,
        readout: s.readout,
        r: s.r,
        c: s.c,
        pulls,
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
            let j = s.eval(&s.segments(), 0, &o, 1080.0);
            let h = 1e-6;
            let fd = |f: &dyn Fn(&mut State, f64)| {
                let e = |x| {
                    let mut t = s.clone();
                    f(&mut t, x);
                    t.error(&t.segments(), 0, &o, 1080.0)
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
