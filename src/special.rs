//! Fixed-endpoint optical action (F) and uniform simple-fold diffraction (J).
mod variational;
pub use variational::variational;
pub(crate) use variational::{accelerated_families, family};

use crate::C_KM_S;
use num_complex::Complex64;
use std::f64::consts::{FRAC_PI_4, PI};

/// Ai(x) and its derivative. Solve the Airy ODE near zero. Outside this
/// interval optimally truncate the real-axis asymptotic expansions.
pub fn airy(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if x > 108. {
        return (0., 0.);
    }
    if (-8.0..=5.0).contains(&x) {
        let (mut a, mut b) = (0.3550280538878172, -0.2588194037928068);
        let steps = (x.abs() * 2.).ceil().max(1.) as usize;
        let h = x / steps as f64;
        let mut c = [0.; 21];
        for i in 0..steps {
            let t = i as f64 * h;
            c[0] = a;
            c[1] = b;
            c[2] = 0.5 * t * a;
            for j in 3..c.len() {
                c[j] = (t * c[j - 2] + c[j - 3]) / ((j - 1) * j) as f64;
            }
            a = c[20];
            b = 0.;
            for j in (0..20).rev() {
                b = b * h + a;
                a = a * h + c[j];
            }
        }
        return (a, b);
    }
    let r = x.abs().sqrt().sqrt();
    let z = (2. / 3.) * x.abs() * x.abs().sqrt();
    let (mut p, mut q, mut u, mut v) = (1., 0., 1., 0.);
    let mut prev = 1.;
    for k in 1..=64 {
        let m = 6. * k as f64;
        let a = prev * (m - 5.) * (m - 1.) / (72. * k as f64 * z);
        if a >= prev {
            break;
        }
        prev = a;
        let b = a * (m + 1.) / (1. - m);
        if x > 0. {
            let sign = if k % 2 == 0 { 1. } else { -1. };
            p += sign * a;
            u += sign * b;
        } else {
            let sign = if (k / 2) % 2 == 0 { 1. } else { -1. };
            if k % 2 == 0 {
                p += sign * a;
                u += sign * b;
            } else {
                q += sign * a;
                v += sign * b;
            }
        }
        if a < 1e-18 {
            break;
        }
    }
    if x > 0. {
        let scale = 0.5 * (-z).exp() / PI.sqrt();
        (p * scale / r, -u * scale * r)
    } else {
        let (s, c) = (z + FRAC_PI_4).sin_cos();
        (
            (s * p - c * q) / (PI.sqrt() * r),
            -(c * u + s * v) * r / PI.sqrt(),
        )
    }
}

/// Local cubic normal form for one isolated scalar fold. The pair must
/// belong to opposite sides of the same fold, with matched endpoints,
/// hop sequence and polarization. A cusp needs another model.
#[derive(Clone, Copy, Debug)]
pub struct UniformFold {
    mhz: f64,
    xi: f64,
    a: Complex64,
    b: Complex64,
}

impl UniformFold {
    /// Phase *path lengths* in km, including refraction, and linear powers
    /// at one reference point on the illuminated side. Geometrical powers
    /// include transport and losses; no extra path loss is applied here.
    /// Assumes equal reflection phase. Use from_phasors if phases are known.
    pub fn from_pair(mhz: f64, phase_km: [f64; 2], power: [f64; 2]) -> Option<Self> {
        if !power.iter().all(|p| p.is_finite() && *p >= 0.) {
            return None;
        }
        Self::from_phasors(mhz, phase_km, power.map(|p| Complex64::new(p.sqrt(), 0.)))
    }

    /// Complex amplitudes carry reflection/coupling phase, excluding
    /// propagation and the quarter-cycle shift intrinsic to this fold.
    pub fn from_phasors(mhz: f64, phase_km: [f64; 2], amp: [Complex64; 2]) -> Option<Self> {
        if !(mhz.is_finite() && mhz > 0. && amp.iter().all(|v| v.is_finite())) {
            return None;
        }
        let phase = (phase_km[1] - phase_km[0]) * (2. * PI * mhz * 1e6 / C_KM_S);
        if !phase.is_finite() || phase.abs() < 1e-9 {
            return None;
        }
        let xi = (0.75 * phase.abs()).cbrt().powi(2);
        let r = xi.sqrt().sqrt();
        let a = (amp[0] + amp[1]) * (PI.sqrt() * r);
        let b = (amp[1] - amp[0]) * Complex64::new(0., PI.sqrt() * phase.signum() / r);
        Some(Self { mhz, xi, a, b })
    }

    /// Positive canonical coordinate of the reference pair.
    pub fn xi(self) -> f64 {
        self.xi
    }

    /// Field relative to the common phase. Distance is measured in units
    /// of the reference pair's offset, positive toward the lit side.
    pub fn field(self, relative_distance: f64) -> Complex64 {
        let (ai, da) = airy(-self.xi * relative_distance);
        self.a * ai + self.b * da
    }

    // Exact antiderivative of |a Ai(x) + b Ai'(x)|². This avoids aliasing
    // the rapidly shrinking interference fringes in a spatial average.
    fn primitive(self, x: f64) -> f64 {
        let (u, v) = airy(x);
        let f = x * u * u - v * v;
        let g = (2. * u * v - x * f) / 3.;
        self.a.norm_sqr() * f + self.b.norm_sqr() * g + (self.a * self.b.conj()).re * u * u
    }
    fn spatial_power(self, center: f64, width: f64) -> f64 {
        let x = -self.xi * center;
        let w = self.xi * width;
        if w == 0. {
            return self.field(center).norm_sqr();
        }
        if w < 1e-4 / (1. + x.abs()).sqrt() {
            let d = width * 0.5 / 3f64.sqrt();
            return 0.5 * (self.field(center + d).norm_sqr() + self.field(center - d).norm_sqr());
        }
        ((self.primitive(x + 0.5 * w) - self.primitive(x - 0.5 * w)) / w).max(0.)
    }

    /// Average over the full normalized cell width and a rectangular
    /// bandwidth in Hz. Zero width or bandwidth is a point evaluation.
    /// Assumes a locally frozen medium and slowly varying coupling across
    /// the passband. A wideband dispersive path needs retracing.
    pub fn mean_power(self, center: f64, width: f64, bandwidth_hz: f64) -> f64 {
        let band = bandwidth_hz / (self.mhz * 1e6);
        if !center.is_finite() || !width.is_finite() || width < 0. || !(0.0..2.).contains(&band) {
            return f64::NAN;
        }
        if band == 0. {
            return self.spatial_power(center, width);
        }
        let edge = (self.xi * (center + 0.5 * width)).max(0.);
        let cycles = (2. / (3. * PI)) * edge * edge.sqrt() * band;
        let n = (cycles * 2.).ceil().clamp(1., 128.) as usize;
        let mut sum = 0.;
        for i in 0..n {
            for (s, w) in [
                (-0.8611363115940526, 0.34785484513745385),
                (-0.3399810435848563, 0.6521451548625461),
                (0.3399810435848563, 0.6521451548625461),
                (0.8611363115940526, 0.34785484513745385),
            ] {
                let ratio = 1. + band * ((i as f64 + (1. + s) * 0.5) / n as f64 - 0.5);
                let scale = ratio.cbrt();
                let f = Self {
                    xi: self.xi * scale * scale,
                    a: self.a * scale.sqrt(),
                    b: self.b / scale.sqrt(),
                    ..self
                };
                sum += w * f.spatial_power(center, width);
            }
        }
        sum * (0.5 / n as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn airy_real_axis() {
        for (x, expected, derivative) in [
            (1., 0.1352924163128814, -0.1591474412967932),
            (-10., 0.04024123848644319, 0.99626504413279),
            (10., 1.1047532552898686e-10, -3.5206336767389237e-10),
        ] {
            let (a, b) = airy(x);
            assert!(
                (a / expected - 1.).abs() < 1e-11 && (b / derivative - 1.).abs() < 1e-11,
                "{x}: {a} {b}"
            );
        }
    }

    #[test]
    fn fold_agrees_with_diffraction_integral() {
        // Independent scalar diffraction calculation: rotate the positive
        // half of the cubic phase contour by pi/6 then use Simpson quadrature.
        let fold = UniformFold::from_pair(14., [1200., 1200.02], [1., 1.]).unwrap();
        let rot = Complex64::from_polar(1., PI / 6.);
        for x in [-3., -1., 0., 0.5, 2., 4.] {
            let step = 0.002;
            let mut sum = rot.re;
            for i in 1..3500 {
                let t = i as f64 * step;
                sum += (if i % 2 == 0 { 2. } else { 4. })
                    * (rot
                        * (Complex64::new(-t * t * t / 3., 0.) + Complex64::i() * rot * (t * x))
                            .exp())
                    .re;
            }
            let expect = 2. * PI.sqrt() * fold.xi().sqrt().sqrt() * sum * step / (3. * PI);
            let field = fold.field(-x / fold.xi());
            assert!((field.re - expect).abs() < 1e-9);
            assert_eq!(field.im, 0.);
        }
        assert!(fold.field(-2.).norm() < fold.field(-1.).norm());
        assert!(fold.field(0.).norm() > 0.);
    }

    #[test]
    fn finite_cell_matches_direct_integration() {
        let pair = UniformFold::from_phasors(
            14.,
            [1200., 1200.02],
            [Complex64::new(0.3, 0.7), Complex64::new(0.7, -0.2)],
        )
        .unwrap();
        for center in [-0.5, 0., 0.8] {
            let expected = (0..10000)
                .map(|i| {
                    pair.field(center - 0.25 + (i as f64 + 0.5) * 0.00005)
                        .norm_sqr()
                })
                .sum::<f64>()
                / 10000.;
            assert!((expected - pair.mean_power(center, 0.5, 0.)).abs() < 1e-7);
        }
    }

    #[test]
    fn two_ray_limit_and_passband() {
        let f = UniformFold::from_pair(14., [1400., 1402.], [1., 4.]).unwrap();
        let phase = 2. * (2. * PI * 14e6 / C_KM_S);
        let expect = 5. + 4. * phase.sin();
        assert!((f.mean_power(1., 0., 0.) - expect).abs() < 0.005);
        // One differential-delay fringe across the passband.
        assert!((f.mean_power(1., 0., C_KM_S / 2.) - 5.).abs() < 0.001);
        assert!(UniformFold::from_pair(14., [1.; 2], [1.; 2]).is_none());
        assert!(UniformFold::from_pair(14., [1., 2.], [1., -2.]).is_none());
    }
}
