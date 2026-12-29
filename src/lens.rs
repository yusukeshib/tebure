//! One lens family from pinhole to fisheye: `r = f * (th + k1 th^3 + k2 th^5)`.
use crate::so3::V3;
use nalgebra::{Matrix2x3, Vector2};

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Lens {
    /// Focal length in pixels.
    pub f: f64,
    pub k1: f64,
    pub k2: f64,
    /// Principal point.
    pub cx: f64,
    pub cy: f64,
}

/// Image position with its derivatives by the ray and by `(ln f, k1, k2)`.
pub struct Projection {
    pub p: Vector2<f64>,
    pub d_ray: Matrix2x3<f64>,
    pub d_lens: Matrix2x3<f64>,
}

impl Lens {
    pub fn project(&self, ray: &V3) -> Projection {
        let (x, y, z) = (ray.x, ray.y, ray.z);
        let rxy2 = x * x + y * y;
        let n2 = rxy2 + z * z;
        let rxy = rxy2.sqrt();
        let c = Vector2::new(self.cx, self.cy);
        if rxy < 1e-9 * n2.sqrt() && z > 0.0 {
            let s = self.f / z;
            return Projection {
                p: c + Vector2::new(x, y) * s,
                d_ray: Matrix2x3::new(s, 0.0, -x * s / z, 0.0, s, -y * s / z),
                d_lens: Matrix2x3::new(x * s, 0.0, 0.0, y * s, 0.0, 0.0),
            };
        }
        let th = rxy.atan2(z);
        let t2 = th * th;
        let r = self.f * th * (1.0 + t2 * (self.k1 + t2 * self.k2));
        let dr = self.f * (1.0 + t2 * (3.0 * self.k1 + 5.0 * t2 * self.k2));
        let (ux, uy) = (x / rxy, y / rxy);
        let s = r / rxy;
        // Radial and tangential parts of the derivative by (x, y).
        let rad = dr * z / n2;
        let dz = -dr * rxy / n2;
        let (f3, f5) = (self.f * th * t2, self.f * th * t2 * t2);
        Projection {
            p: c + Vector2::new(ux, uy) * r,
            d_ray: Matrix2x3::new(
                s + (rad - s) * ux * ux,
                (rad - s) * ux * uy,
                dz * ux,
                (rad - s) * ux * uy,
                s + (rad - s) * uy * uy,
                dz * uy,
            ),
            d_lens: Matrix2x3::new(ux * r, ux * f3, ux * f5, uy * r, uy * f3, uy * f5),
        }
    }

    /// Image position alone, the same as in [`Lens::project`].
    pub fn point(&self, ray: &V3) -> Vector2<f64> {
        let rxy = (ray.x * ray.x + ray.y * ray.y).sqrt();
        let s = if rxy < 1e-9 * ray.norm() && ray.z > 0.0 {
            self.f / ray.z
        } else {
            let th = rxy.atan2(ray.z);
            let t2 = th * th;
            self.f * th * (1.0 + t2 * (self.k1 + t2 * self.k2)) / rxy
        };
        Vector2::new(self.cx + ray.x * s, self.cy + ray.y * s)
    }

    /// Unit ray through an image position.
    pub fn unproject(&self, p: &Vector2<f64>) -> V3 {
        let (x, y) = ((p.x - self.cx) / self.f, (p.y - self.cy) / self.f);
        let r = x.hypot(y);
        if r < 1e-12 {
            return V3::z();
        }
        let mut th = r.min(1.5);
        for _ in 0..30 {
            let t2 = th * th;
            let g = th * (1.0 + t2 * (self.k1 + t2 * self.k2)) - r;
            let dg = 1.0 + t2 * (3.0 * self.k1 + 5.0 * t2 * self.k2);
            let step = g / if dg.abs() < 0.1 { 0.1 } else { dg };
            th = (th - step).clamp(0.0, 1.5);
            if step.abs() < 1e-13 {
                break;
            }
        }
        let s = th.sin() / r;
        V3::new(x * s, y * s, th.cos())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unproject_inverts_project() {
        let l = Lens {
            f: 900.0,
            k1: -0.03,
            k2: 0.01,
            cx: 960.0,
            cy: 540.0,
        };
        for (x, y) in [(960.0, 540.0), (0.0, 0.0), (1900.0, 300.0), (961.0, 540.5)] {
            let p = Vector2::new(x, y);
            let ray = l.unproject(&p) * 3.0;
            assert!((l.project(&ray).p - p).norm() < 1e-8);
            assert!((l.point(&ray) - p).norm() < 1e-8);
        }
    }

    #[test]
    fn derivatives_match_finite_differences() {
        let l = Lens {
            f: 900.0,
            k1: 0.3,
            k2: 0.1,
            cx: 960.0,
            cy: 540.0,
        };
        let ray = V3::new(0.4, -0.3, 1.2);
        let j = l.project(&ray);
        let h = 1e-6;
        for a in 0..3 {
            let mut e = V3::zeros();
            e[a] = h;
            let d = (l.project(&(ray + e)).p - l.project(&(ray - e)).p) / (2.0 * h);
            assert!((d - j.d_ray.column(a)).norm() < 1e-4);
            let m = |s: f64| {
                let mut l = l;
                match a {
                    0 => l.f *= (s * h).exp(),
                    1 => l.k1 += s * h,
                    _ => l.k2 += s * h,
                }
                l.project(&ray).p
            };
            assert!(((m(1.0) - m(-1.0)) / (2.0 * h) - j.d_lens.column(a)).norm() < 1e-4);
        }
    }
}
