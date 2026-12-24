//! Spherical gradient tracer from PyRayHF (MIT, see PYRAYHF-LICENSE).
//! The angular coordinate is implicit in ECEF. The 3D extension allows the
//! same phase-index gradient to act normal to the initial launch plane.
use crate::{index_ray, Context, Leg, Mode, Vec3};

pub(crate) fn leg(ctx: &Context<'_>, start: Vec3, dir: Vec3, mode: Mode) -> Leg {
    index_ray::trace(ctx, start, dir, mode, index_ray::Model::PyRayHf)
}

// PyRayHF find_mu_mup. Work with mu^2 and mu * group index, which are
// both finite at a simple turning point. The dot denotes -f/2 d/df.
// PyRayHF generate_input_2D uses the angle between B and local vertical.
pub(super) fn indices(x: f64, gyro: Vec3, up: Vec3, mode: Mode) -> (f64, f64) {
    let y2 = gyro.dot(gyro);
    if y2 < 1e-24 || mode == Mode::Scalar || x == 0. {
        return (1. - x, 1.);
    }
    let longitudinal = gyro.dot(up).powi(2);
    let t = 0.5 * (y2 - longitudinal).max(0.);
    let q = 1. - x;
    let beta = (t * t + longitudinal * q * q).sqrt();
    let dot_beta = (t * t + 0.5 * longitudinal * q * (q - 2. * x)) / beta;
    let b = t + beta;
    let dot_b = t + dot_beta;
    // Rationalize the ordinary branch near X = 1.
    let (a, dot_a) = if mode == Mode::O {
        (
            1. + longitudinal * q / b,
            longitudinal * ((q - x) - q * dot_b / b) / b,
        )
    } else {
        (1. - b / q, -(dot_b + b * x / q) / q)
    };
    (1. - x / a, 1. - x * dot_a / (a * a))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Chapman, Control, Engine, Geo, Geometry, Medium, Method, Settings, Stop, EARTH};

    #[test]
    fn upstream_phase_and_group_indices() {
        // PyRayHF find_mu_mup for 14 MHz, Ne = 7.936e11 /m³ and |B| = 45 µT.
        let x = 0.3264140967347415;
        let y = 0.08997586865357143;
        for (angle, mode, mu, group) in [
            (0., Mode::O, 0.8369772374622126, 1.1800077633249275),
            (0., Mode::X, 0.800820018517218, 1.2708624090120226),
            (37., Mode::O, 0.8335818184581494, 1.1884251414989155),
            (37., Mode::X, 0.8046585187219907, 1.2613303083953333),
            (90., Mode::O, 0.8207227931922315, 1.2184381965443691),
            (90., Mode::X, 0.8183001230772448, 1.2293371569787026),
        ] {
            let (s, c) = f64::to_radians(angle).sin_cos();
            let (n2, g) = indices(x, Vec3(c * y, s * y, 0.), Vec3(1., 0., 0.), mode);
            assert!((n2 - mu * mu).abs() < 5e-14, "{angle}° {mode:?} phase");
            assert!((g - mu * group).abs() < 5e-14, "{angle}° {mode:?} group");
        }
    }

    struct Profile;

    impl Medium for Profile {
        fn ne(&self, p: Vec3) -> f64 {
            Chapman::default().ne(p)
        }

        fn field(&self, p: Vec3) -> Vec3 {
            // Hold the angle to local vertical constant along the entire ray.
            let (s, c) = 37_f64.to_radians().sin_cos();
            (p.unit() * c + Geo::from_ecef(p).ned().0 * s) * 45e-6
        }

        fn stratified(&self) -> bool {
            true
        }
    }

    #[test]
    fn upstream_spherical_gradient_chapman() {
        let at = Geo::new(0., 175.);
        let engine = Engine::new(
            &Profile,
            Settings {
                method: Method::P,
                geometry: Geometry::Section,
                mhz: 14.,
                max_hops: 1,
                step_km: 1.,
                tolerance: 1e-9,
                ..Settings::default()
            },
        )
        .unwrap();
        let ctl = Control::default();

        // Upstream rhs_spherical with the downward crossing of r = R.
        // See PYRAYHF.md for the reference integrator and input profiles.
        for (el, mode, range, apex, geometric, group, phase) in [
            (
                12.,
                Mode::Scalar,
                1771.673110,
                229.792458,
                1864.667464,
                1877.785121,
                1852.090286,
            ),
            (
                25.,
                Mode::Scalar,
                1180.882432,
                258.166587,
                1323.862829,
                1363.132956,
                1288.570406,
            ),
            (
                12.,
                Mode::O,
                1788.193479,
                231.565844,
                1882.281626,
                1895.133214,
                1869.141462,
            ),
            (
                25.,
                Mode::O,
                1223.211666,
                262.761743,
                1369.487670,
                1411.298750,
                1329.613499,
            ),
            (
                12.,
                Mode::X,
                1754.343179,
                227.903031,
                1846.184604,
                1859.695759,
                1834.181614,
            ),
            (
                25.,
                Mode::X,
                1144.156933,
                253.788498,
                1284.105577,
                1321.842062,
                1252.594432,
            ),
        ] {
            let ray = leg(
                &engine.context(&ctl),
                at.ecef(0.),
                at.direction(90., el),
                mode,
            );
            assert_eq!(ray.stop, Stop::Ground);
            let rx = at.destination(90., range);
            for (name, actual, expected) in [
                ("range", ray.range_km, range),
                ("landing", rx.distance(Geo::from_ecef(ray.end)), 0.),
                ("apex", ray.apex.norm() - EARTH, apex),
                ("geometric", ray.length_km, geometric),
                ("group", ray.group_km, group),
                ("phase", ray.phase_km, phase),
            ] {
                assert!(
                    (actual - expected).abs() < 0.002,
                    "{el}° {mode:?} {name}: {actual} vs {expected} km"
                );
            }
        }
    }
}
