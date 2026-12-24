//! Independent implementation of the AutoNVIS ECEF index-gradient model.
//! See AUTONVIS.md for the units, O/X convention and bending correction.
use crate::{index_ray, Context, Leg, Mode, Vec3};
use num_complex::Complex64;

pub(crate) fn leg(ctx: &Context<'_>, start: Vec3, dir: Vec3, mode: Mode) -> Leg {
    index_ray::trace(ctx, start, dir, mode, index_ray::Model::AutoNvis)
}

// Appleton-Hartree with the angle to the evolving wave normal. Return
// phase index squared and the imaginary part of the refractive index.
pub(super) fn indices(x: f64, gyro: Vec3, dir: Vec3, z: f64, mode: Mode) -> (f64, f64) {
    let parallel = gyro.dot(dir).powi(2);
    let transverse = 0.5 * (gyro.dot(gyro) - parallel).max(0.);
    let sign = if mode == Mode::X { -1. } else { 1. };
    if z == 0. {
        let a = transverse / (1. - x);
        let root = (a * a + parallel).sqrt();
        let d = if mode == Mode::O && a > 0. {
            1. + parallel / (root + a)
        } else {
            1. - a + sign * root
        };
        return (1. - x / d, 0.);
    }
    let plasma = Complex64::new(1., -z);
    let a = transverse / (plasma - x);
    let n = (1. - x / (plasma - a + sign * (a * a + parallel).sqrt())).sqrt();
    (n.re * n.re, n.im.abs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Control, Engine, Geometry, Medium, Method, Settings, Stop, C_KM_S, EARTH};
    use std::f64::consts::{LOG10_E, TAU};

    // Independent complex evaluation at X=0.36, theta=60 degrees.
    // Entries are (mode, Z, Re(n)^2, |Im(n)|, d(Re(n)^2/2)/dx).
    // AUTONVIS.md records units, sign convention and the gradient stencil.
    const REFERENCE: [(Mode, f64, f64, f64, f64); 4] = [
        (Mode::O, 0., 0.6601972267354503, 0., -0.0004743589627642375),
        (Mode::X, 0., 0.6076745307178217, 0., -0.0005493511033978493),
        (
            Mode::O,
            0.01,
            0.660233109816326,
            0.0020031316234979434,
            -0.0004742969701431454,
        ),
        (
            Mode::X,
            0.01,
            0.6077324005709126,
            0.0027989907395187612,
            -0.0005492431897535788,
        ),
    ];

    fn direction() -> Vec3 {
        Vec3(0.5, 3_f64.sqrt() / 2., 0.)
    }

    #[test]
    fn oblique_indices_and_gradient_match_reference() {
        let gyro = Vec3(0.13996246235, 0., 0.);
        for (mode, z, squared, loss, slope) in REFERENCE {
            let sample = |x| indices(x, gyro, direction(), z, mode);
            let (q, imag) = sample(0.36);
            assert!((q - squared).abs() < 1e-14);
            assert!((imag - loss).abs() < 1e-14);
            let gradient = (sample(0.361).0 - sample(0.359).0) / 4.;
            assert!((gradient - slope).abs() < 1e-14);
        }
    }

    // A homogeneous medium gives an exact straight path to the outer sphere.
    // Trace through the engine's SI conversion and path integrals.
    #[test]
    fn homogeneous_plasma_phase_delay_and_absorption() {
        struct Uniform(f64);
        impl Medium for Uniform {
            fn ne(&self, _: Vec3) -> f64 {
                446_559_345_212.887_94
            }
            fn field(&self, _: Vec3) -> Vec3 {
                Vec3(50e-6, 0., 0.)
            }
            fn collision_hz(&self, _: Vec3) -> Option<f64> {
                Some(self.0)
            }
        }
        let cfg = Settings {
            method: Method::O,
            mhz: 10.,
            geometry: Geometry::Volume,
            ..Settings::default()
        };
        let r = EARTH + 100.;
        let start = Vec3(r, 0., 0.);
        let along = start.dot(direction());
        for (mode, z, squared, imag, _) in REFERENCE {
            let env = Uniform(z * TAU * 1e7);
            let engine = Engine::new(&env, cfg.clone()).unwrap();
            let ray = leg(
                &engine.context(&Control::default()),
                start,
                direction(),
                mode,
            );
            let top = EARTH + env.top_km();
            let distance = (along * along + (top - r) * (top + r)).sqrt() - along;
            let loss = 20. * LOG10_E * TAU * 1e7 / C_KM_S * imag * distance;
            assert_eq!(ray.stop, Stop::Escape);
            assert!((ray.end - (start + direction() * distance)).norm() < 1e-6);
            assert!((ray.length_km - distance).abs() < 1e-6);
            assert!((ray.phase_km - distance * squared.sqrt()).abs() < 1e-6);
            assert!((ray.group_km - distance / squared.sqrt()).abs() < 1e-6);
            assert!((ray.absorption_db.unwrap() - loss).abs() < 1e-4);
        }
    }
}
