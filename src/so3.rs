//! Rotation helpers. Rotations are perturbed on the right: `R * exp(w)`.
use nalgebra::{Matrix3, Vector3};

pub type V3 = Vector3<f64>;
pub type M3 = Matrix3<f64>;

pub fn skew(w: &V3) -> M3 {
    w.cross_matrix()
}

/// Factors of `skew(w)` and its square in [`exp`].
fn factors(w: &V3) -> (f64, f64) {
    let t2 = w.norm_squared();
    if t2 < 1e-8 {
        (1.0 - t2 / 6.0, 0.5 - t2 / 24.0)
    } else {
        let t = t2.sqrt();
        (t.sin() / t, (1.0 - t.cos()) / t2)
    }
}

/// `exp(w) * v`
pub fn turn(w: &V3, v: &V3) -> V3 {
    let (a, b) = factors(w);
    let c = w.cross(v);
    v + c * a + w.cross(&c) * b
}

pub fn exp(w: &V3) -> M3 {
    let (a, b) = factors(w);
    let k = skew(w);
    M3::identity() + k * a + k * k * b
}

/// Inverse of [`exp`] for angles below pi.
pub fn log(r: &M3) -> V3 {
    let v = V3::new(r.m32 - r.m23, r.m13 - r.m31, r.m21 - r.m12) * 0.5;
    let s = v.norm();
    let c = (r.trace() - 1.0) * 0.5;
    if s < 1e-7 { v } else { v * (s.atan2(c) / s) }
}

/// Right Jacobian: `exp(w + dw) = exp(w) * exp(jr(w) * dw)`.
pub fn jr(w: &V3) -> M3 {
    let t2 = w.norm_squared();
    let (a, b) = if t2 < 1e-6 {
        (0.5 - t2 / 24.0, 1.0 / 6.0 - t2 / 120.0)
    } else {
        let t = t2.sqrt();
        ((1.0 - t.cos()) / t2, (t - t.sin()) / (t2 * t))
    };
    let k = skew(w);
    M3::identity() - k * a + k * k * b
}

pub fn jr_inv(w: &V3) -> M3 {
    let t2 = w.norm_squared();
    let b = if t2 < 1e-6 {
        1.0 / 12.0 + t2 / 720.0
    } else {
        let t = t2.sqrt();
        1.0 / t2 - (1.0 + t.cos()) / (2.0 * t * t.sin())
    };
    let k = skew(w);
    M3::identity() + k * 0.5 + k * k * b
}
