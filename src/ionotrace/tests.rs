use super::*;
use crate::{Chapman, Control, Engine, Method, Search, Settings, Station};

struct Radial {
    field: bool,
    collisions: bool,
}

impl Medium for Radial {
    fn ne(&self, p: Vec3) -> f64 {
        if self.collisions {
            Chapman {
                fo_mhz: 10.,
                hm_km: 250.,
                scale_km: 100.,
            }
            .ne(p)
        } else {
            Chapman::default().ne(p)
        }
    }
    fn field(&self, p: Vec3) -> Vec3 {
        if self.field {
            p.unit() * (0.8 / plasma::GYRO)
        } else {
            Vec3::default()
        }
    }
    fn collision_hz(&self, p: Vec3) -> Option<f64> {
        let h = p.norm() - EARTH;
        self.collisions.then(|| {
            1_050_000. * (-0.148 * (h - 100.)).clamp(-20., 20.).exp()
                + 30. * (-0.0183 * (h - 140.)).clamp(-20., 20.).exp()
        })
    }
}

// Reference values from the published 0.5.7 RK4/AM core at 0.02 km,
// interpolating the ground crossing. IONOTRACE.md records the inputs.
#[test]
fn reference_landings() {
    let a = Geo::new(40., 0.);
    for (mode, collisions, range, height, group, phase) in [
        (
            Mode::Scalar,
            false,
            1179.954243,
            225.522687,
            1302.649005,
            1273.441629,
        ),
        (
            Mode::O,
            false,
            1182.855753,
            225.522687,
            1305.576807,
            1276.349691,
        ),
        (
            Mode::X,
            false,
            1175.872046,
            225.352408,
            1298.607370,
            1269.318850,
        ),
        (Mode::O, true, 427.893616, 74.137511, 456.751987, 452.655643),
        (Mode::X, true, 427.338491, 74.159452, 456.075210, 452.163141),
    ] {
        let env = Radial {
            field: mode != Mode::Scalar,
            collisions,
        };
        let settings = Settings {
            method: Method::N,
            mhz: 10.,
            geometry: Geometry::Volume,
            tolerance: 1e-8,
            ..Default::default()
        };
        let engine = Engine::new(&env, settings).unwrap();
        let l = leg(
            &engine.context(&Control::default()),
            a.ecef(0.),
            a.direction(0., 20.),
            mode,
        );
        assert_eq!(l.stop, Stop::Ground);
        for (got, reference) in [
            (l.range_km, range),
            (l.apex.norm() - EARTH, height),
            (l.group_km, group),
            (l.phase_km, phase),
        ] {
            assert!(
                (got - reference).abs() < 0.001,
                "{mode:?} {collisions} {got} vs {reference}"
            );
        }
        assert_eq!(l.absorption_db.is_some(), collisions);
        if let Some(db) = l.absorption_db {
            assert!(db.is_finite() && db > 0.);
        }
    }
}

#[test]
fn receiver_homing_recovers_both_sheets() {
    let tx = Station::at(Geo::new(0., 175.));
    let target = tx.at.destination(90., 1238.18115646);
    let field = Chapman::default();
    let settings = Settings {
        method: Method::N,
        max_hops: 1,
        ..Settings::default()
    };
    let engine = Engine::new(&field, settings).unwrap();
    let search = Search {
        long_path: false,
        ..Search::default()
    };
    let result = engine
        .connect(&tx, target, search, &Control::default())
        .unwrap();
    for mode in [Mode::O, Mode::X] {
        assert!(result.paths.iter().any(|path| path.hit.history == [mode]
            && path.miss_km <= search.miss_km
            && !path.hit.substituted
            && path.hit.legs[0].path.len() > 2));
    }
}

struct Tilt;
impl Medium for Tilt {
    fn ne(&self, p: Vec3) -> f64 {
        Chapman::default().ne(p) * (1. + 2. * p.unit().2).max(0.)
    }
}

#[test]
fn volume_bends_and_planar_sections_stay_in_the_launch_plane() {
    let tx = Geo::new(0., 175.);
    for geometry in [Geometry::Section, Geometry::Sweep, Geometry::Volume] {
        let mut full = None;
        for paths in [true, false] {
            let settings = Settings {
                method: Method::N,
                geometry,
                paths,
                ..Settings::default()
            };
            let engine = Engine::new(&Tilt, settings).unwrap();
            let l = leg(
                &engine.context(&Control::default()),
                tx.ecef(0.),
                tx.direction(90., 20.),
                Mode::O,
            );
            assert_eq!(l.stop, Stop::Ground);
            assert!((l.end.norm() - EARTH).abs() < 1e-8);
            assert_eq!(geometry == Geometry::Volume, l.end.2.abs() > 1.);
            if paths {
                assert_eq!(l.path.last(), Some(&l.end));
                assert!(l.path.contains(&l.apex));
                full = Some(l.end);
            } else {
                assert_eq!(full, Some(l.end));
                assert!(l.path.is_empty());
            }
        }
    }
}

#[test]
fn cancellation_missing_data_escape_and_range_limits() {
    struct Hole;
    impl Medium for Hole {
        fn ne(&self, p: Vec3) -> f64 {
            if p.norm() >= EARTH + 110. {
                f64::NAN
            } else {
                0.
            }
        }
    }
    let tx = Geo::new(40., 10.);
    let trace = |env: &dyn Medium, km, ctl: &Control| {
        let cfg = Settings {
            method: Method::N,
            max_km: km,
            ..Settings::default()
        };
        let engine = Engine::new(env, cfg).unwrap();
        leg(
            &engine.context(ctl),
            tx.ecef(0.),
            tx.direction(20., 75.),
            Mode::O,
        )
    };
    let ctl = Control::default();
    assert_eq!(trace(&Hole, 10000., &ctl).stop, Stop::Missing);
    let env = Chapman::default();
    let limited = trace(&env, 50., &ctl);
    assert_eq!(limited.stop, Stop::Limit);
    assert!((limited.range_km - 50.).abs() < 1e-7);
    let escape = trace(&env, 10000., &ctl);
    assert_eq!(escape.stop, Stop::Escape);
    assert!((escape.end.norm() - EARTH - env.top_km()).abs() < 1e-8);
    ctl.cancel();
    assert_eq!(trace(&env, 10000., &ctl).stop, Stop::Cancelled);
}

#[test]
fn grazing_ray_stops_at_the_nearer_of_two_intersections() {
    struct Vacuum;
    impl Medium for Vacuum {
        fn ne(&self, _: Vec3) -> f64 {
            0.
        }
    }
    let cfg = Settings {
        method: Method::N,
        geometry: Geometry::Volume,
        step_km: 20.,
        ..Settings::default()
    };
    let engine = Engine::new(&Vacuum, cfg).unwrap();
    let x = EARTH - 0.002;
    let expected = 10. - (EARTH * EARTH - x * x).sqrt();
    let ray = leg(
        &engine.context(&Control::default()),
        Vec3(x, -10., 0.),
        Vec3(0., 1., 0.),
        Mode::Scalar,
    );
    assert_eq!(ray.stop, Stop::Ground);
    assert_eq!(ray.steps, 1);
    for length in [ray.length_km, ray.group_km, ray.phase_km] {
        assert!((length - expected).abs() < 1e-7);
    }
}
