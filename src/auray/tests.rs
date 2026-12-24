use super::*;
use crate::{Chapman, Control, Engine, Medium, Method, OffGreatCircle, Search, Settings, Station};

#[test]
fn controller_uses_si_scales_and_holds_the_first_successful_retry() {
    // For x = 2 m and k = 3 rad/m, errors of 3 mm and 0.004 rad/m give
    // 0.001 normalized error in each of the two nonzero components.
    let omega = TAU * 5e6;
    let scale = C_KM_S * 1e3 / omega;
    let zero = State::default();
    let mut initial = zero;
    initial.r.0 = 0.002;
    initial.p.1 = 3. * scale;
    let mut lower = zero;
    lower.r.0 = 3e-6;
    lower.p.1 = 0.004 * scale;
    let expected = 0.001 / 3_f64.sqrt();
    assert!((zero.scaled_error(lower, initial, omega) - expected).abs() < 1e-14);
    assert_eq!(step_factor(0., false), 10.);
    assert_eq!(step_factor(0., true), 1.);
    assert_eq!(step_factor(1e9, false), 0.2);
    assert!((step_factor(32., false) - 0.45).abs() < 1e-14);
}

#[test]
fn magnetic_sheet_sign_changes_only_at_supercritical_crossings() {
    // Y² = 0.5 and Y_parallel = 0.5 give Z_critical = 0.25.
    let cross = |mode, before, after, z| crossing_mode(mode, before, after, z, 0.5, 0.25);
    assert_eq!(cross(Mode::O, 0.9, 1.1, 0.25), Mode::O);
    assert_eq!(cross(Mode::O, 0.9, 1.1, 0.26), Mode::X);
    assert_eq!(cross(Mode::X, 1.1, 0.9, 0.26), Mode::O);
    assert_eq!(cross(Mode::X, 1.1, 1.2, 0.26), Mode::X);
    assert_eq!(crossing_mode(Mode::X, 0.9, 1.1, 1., 0.5, 0.), Mode::X);
    // For propagation along the field at X > 1 the principal root has
    // |1-X|, so the positive sign has denominator 1 - |Y|.
    let ordinary = appleton(1., 0.25, 0.5, 1.1, 0., Mode::O).0;
    let extraordinary = appleton(1., 0.25, 0.5, 1.1, 0., Mode::X).0;
    assert!((ordinary.re - (1. - 1.1 / 0.5)).abs() < 1e-12);
    assert!((extraordinary.re - (1. - 1.1 / 1.5)).abs() < 1e-12);
}

#[test]
fn transverse_polarization_and_equal_power_ties() {
    struct Transverse;
    impl Medium for Transverse {
        fn ne(&self, _: Vec3) -> f64 {
            0.
        }
        fn field(&self, point: Vec3) -> Vec3 {
            assert!((point.norm() - EARTH - 1.).abs() < 1e-8);
            Vec3(0., 0., 30e-6)
        }
    }
    let at = Vec3(EARTH, 0., 0.);
    let dir = Vec3(0.8, 0.6, 0.);
    for (mode, horizontal) in [(Mode::O, 0.), (Mode::X, 1.)] {
        let [h, v] = polarization(&Transverse, at, dir, 5., mode);
        assert_eq!(h.norm_sqr(), horizontal);
        assert_eq!(v.norm_sqr(), 1. - horizontal);
        assert_eq!(dominant(mode, |_| 0.5), mode);
        assert_eq!(
            dominant(mode, |m| if m == mode { 0.25 } else { 0.75 }),
            opposite(mode)
        );
    }
}

#[test]
fn dispersion_derivatives_match_finite_differences() {
    // Include a collisional case so terms even in Z get exercised.
    let vars = [0.72, 0.21, -0.09, 0.32, 0.015];
    for branch in [Some(Mode::Scalar), Some(Mode::O), Some(Mode::X), None] {
        let [t, b, w, x, z] = vars;
        let h = match branch {
            Some(mode) => appleton(t, b, w, x, z, mode).1,
            None => booker(t, b, w, x, z),
        };
        let dispersion = |[t, b, w, x, z]: [f64; 5]| {
            if let Some(mode) = branch {
                return t - appleton(t, b, w, x, z, mode).0.re;
            }
            let u = Complex64::new(1., -z);
            let a = u * (t - 1.) + x;
            ((u - x) * a * a + (1. - t) * (b * a - x * w * w)).re
        };
        for (i, expected) in [h.t, h.b, h.w, h.x, h.z].into_iter().enumerate() {
            let mut hi = vars;
            let mut lo = vars;
            hi[i] += 1e-6;
            lo[i] -= 1e-6;
            let actual = (dispersion(hi) - dispersion(lo)) / 2e-6;
            assert!(
                (actual - expected).abs() < 1e-8,
                "{branch:?} partial {i} {actual} vs {expected}"
            );
        }
    }
}

struct Slab {
    x: f64,
    nu: Option<f64>,
}

impl Medium for Slab {
    fn ne(&self, _: Vec3) -> f64 {
        self.x * CRITICAL_DENSITY_1_MHZ * 100.
    }
    fn collision_hz(&self, _: Vec3) -> Option<f64> {
        self.nu
    }
    fn top_km(&self) -> f64 {
        100.
    }
}

fn vertical(x: f64, nu: Option<f64>) -> Leg {
    let slab = Slab { x, nu };
    let engine = Engine::new(
        &slab,
        Settings {
            method: Method::L,
            geometry: Geometry::Volume,
            mhz: 10.,
            ..Settings::default()
        },
    )
    .unwrap();
    let up = Vec3(1., 0., 0.);
    leg(
        &engine.context(&Control::default()),
        up * EARTH,
        up,
        Mode::Scalar,
    )
}

#[test]
fn group_delay_phase_loss_and_cutoff_in_a_homogeneous_plasma() {
    // In a collisionless unmagnetized layer n = sqrt(1-X) and n_g = 1/n.
    let ray = vertical(0.36, Some(0.));
    assert_eq!(ray.stop, Stop::Escape);
    assert!((ray.group_km - 125.).abs() < 1e-7);
    assert!((ray.phase_km - 80.).abs() < 1e-7);
    assert!((ray.length_km - 100.).abs() < 1e-7);
    assert_eq!(ray.absorption_db, Some(0.));
    assert_eq!(vertical(0.36, None).absorption_db, None);
    // For very weak damping, amplitude varies as exp(-Im(k) * length).
    let weak = vertical(0.36, Some(100.));
    let db = 10. * LOG10_E * 100. * 0.36 * 100. / (0.8 * C_KM_S);
    assert!((weak.absorption_db.unwrap() - db).abs() < 1e-7);
    assert_eq!(vertical(1.01, None).stop, Stop::Unsupported);
    assert_eq!(vertical(f64::NAN, None).stop, Stop::Missing);
    assert_eq!(vertical(0.36, Some(-1.)).stop, Stop::Missing);
}

#[test]
fn both_modes_reach_the_same_receiver() {
    let tx = Station::at(Geo::new(0., 175.));
    let target = tx.at.destination(90., 1238.18115646);
    for geometry in [Geometry::Section, Geometry::Volume] {
        let chapman = Chapman::default();
        let engine = Engine::new(
            &chapman,
            Settings {
                method: Method::L,
                geometry,
                mhz: 14.,
                max_hops: 1,
                ..Settings::default()
            },
        )
        .unwrap();
        let search = Search {
            long_path: false,
            off_gc: OffGreatCircle {
                initial_span_deg: 3.,
                max_span_deg: 3.,
                max_extra: 8,
                ..Default::default()
            },
            ..Search::default()
        };
        let found = engine
            .connect(&tx, target, search, &Control::default())
            .unwrap();
        for mode in [Mode::O, Mode::X] {
            for high in [false, true] {
                assert!(
                    found.paths.iter().any(|p| p.hit.history == [mode]
                        && p.miss_km <= search.miss_km
                        && (p.hit.launch.el_deg > 26.) == high
                        && !p.hit.substituted
                        && p.hit.legs[0].path.contains(&p.hit.legs[0].apex)
                        && if geometry == Geometry::Volume {
                            (p.hit.launch.az_deg - 90.).abs() > 0.01
                        } else {
                            p.hit.launch.az_deg == 90.
                        }),
                    "{geometry:?} {mode:?} high={high}"
                );
            }
        }
    }
}

#[test]
fn reflection_retains_one_dominant_branch_per_incident_mode() {
    use crate::radio::conversion;
    let tx = Station::at(Geo::new(0., 175.));
    let medium = Chapman::default();
    let engine = Engine::new(
        &medium,
        Settings {
            method: Method::L,
            max_hops: 2,
            geometry: Geometry::Sweep,
            ..Settings::default()
        },
    )
    .unwrap();
    let survey = engine
        .survey(&tx, &[crate::Launch::new(90., 22.)], &Control::default())
        .unwrap();
    let trace = &survey.traces[0];
    assert!(trace.complete());
    assert_eq!(trace.legs_evaluated, 4);
    for incident in [Mode::O, Mode::X] {
        let mut reflected = trace
            .hits
            .iter()
            .filter(|hit| hit.hops == 2 && hit.history[0] == incident);
        let hit = reflected.next().unwrap();
        assert!(reflected.next().is_none());
        let first = &hit.legs[0];
        let normal = first.end.unit();
        let p = normal * EARTH;
        let d = first.direction.unit();
        let freq = engine.settings().mhz;
        let incoming = polarization(&medium, p, d, freq, incident);
        let surface = medium
            .ground(Geo::from_ecef(p))
            .fresnel(freq, d.dot(normal));
        let reflected = (d - normal * (2. * d.dot(normal))).unit();
        let power = |mode| {
            conversion(
                incoming,
                surface,
                polarization(&medium, p, reflected, freq, mode),
            )
        };
        let strongest = power(Mode::O).max(power(Mode::X));
        assert_eq!(strongest, power(hit.history[1]));
        assert!((hit.ground_db + 10. * strongest.log10()).abs() < 1e-8);
    }
}
