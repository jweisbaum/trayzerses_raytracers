use super::*;
use crate::Medium;

/// AU-Ray compares each converted power to the incident mode first.
pub(crate) fn dominant(incident: Mode, power: impl Fn(Mode) -> f64) -> Mode {
    let other = opposite(incident);
    if power(other) > power(incident) {
        other
    } else {
        incident
    }
}

/// Unit transverse electric field in the H/V frame used by Soil::fresnel.
/// Sample along the ray at the demo's 1 km lower ionosphere boundary.
pub(crate) fn polarization(
    env: &dyn Medium,
    at: Vec3,
    dir: Vec3,
    mhz: f64,
    mode: Mode,
) -> [Complex64; 2] {
    let normal = at.unit().cross(dir);
    let h = if normal.norm() > 1e-10 {
        normal.unit()
    } else {
        Geo::from_ecef(at).ned().1
    };
    let v = dir.cross(h);
    let outward = if dir.dot(at) < 0. { -dir } else { dir };
    let radial = outward.dot(at);
    let delta = (EARTH + env.top_km().min(1.)).powi(2) - at.dot(at);
    let point = if delta > 0. {
        at + outward * ((radial * radial + delta).sqrt() - radial)
    } else {
        at
    };
    let y = env.field(point) * (GYRO_MHZ_T / mhz);
    let (yh, yv) = (y.dot(h), y.dot(v));
    let transverse = yh.hypot(yv);
    let (c, s) = if transverse > 1e-14 {
        (yh / transverse, yv / transverse)
    } else {
        (1., 0.)
    };
    let x = plasma_ratio(env.ne(point), mhz);
    let z = env.collision_hz(point).unwrap_or(0.) / (TAU * mhz * 1e6);
    let a = 0.5 * transverse * transverse;
    let longitudinal = Complex64::new(1. - x, -z) * y.dot(dir);
    // Rationalized axial ratio in the (B_perp, k × B_perp) basis. This
    // avoids division by Y_parallel for a transverse wave. The host uses
    // the complex-conjugate time convention of the published demo.
    let ratio = if longitudinal == Complex64::default() {
        Complex64::default()
    } else {
        longitudinal / (a + (a * a + longitudinal * longitudinal).sqrt())
    };
    let ir = Complex64::new(-ratio.im, ratio.re);
    let one = Complex64::new(1., 0.);
    let (e1, e2) = if mode == Mode::X {
        (one, ir)
    } else {
        (ir, one)
    };
    let norm = (1. + ratio.norm_sqr()).sqrt();
    [(c * e1 - s * e2) / norm, (s * e1 + c * e2) / norm]
}
