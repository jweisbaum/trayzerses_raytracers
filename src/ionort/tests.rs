use super::*;
use crate::{Chapman, Control, Engine, Geo, Launch, Medium, Method, Settings, Station};

// The v0.7.2 Chapman examples use an axial dipole and 0.8 MHz
// equatorial gyrofrequency. See IONORT.md for reproduction details.
struct Profile;

impl Medium for Profile {
    fn ne(&self, p: Vec3) -> f64 {
        Chapman {
            fo_mhz: 6.5,
            hm_km: 300.,
            scale_km: 62.,
        }
        .ne(p)
    }

    fn field(&self, p: Vec3) -> Vec3 {
        let axis = Vec3(0., 0., 1.);
        let up = p.unit();
        (axis - up * (3. * up.dot(axis))) * (0.8 / 27_992.490_9 * (EARTH / p.norm()).powi(3))
    }

    fn stratified(&self) -> bool {
        true
    }
}

#[test]
fn upstream_chapman_group_paths_and_endpoints() {
    let at = Geo::new(0.7311274811_f64.to_degrees(), 0.2180657998_f64.to_degrees());
    let ctl = Control::default();
    for (mhz, el, az, expected) in [
        (
            3.,
            1.,
            0.,
            [
                (2624.738, 0.43477038, 0.21806580),
                (2597.662, 0.43907446, 0.21806580),
                (2585.852, 0.44092125, 0.21806580),
            ],
        ),
        (
            8.,
            20.,
            45.,
            [
                (1201.950, 0.72613531, 0.40082276),
                (1209.115, 0.72558850, 0.40220293),
                (1190.096, 0.72717631, 0.39851448),
            ],
        ),
        (
            14.,
            12.,
            90.,
            [
                (1963.005, 0.87665325, 0.59998643),
                (1968.662, 0.87682384, 0.60109156),
                (1953.472, 0.87633765, 0.59812438),
            ],
        ),
        (
            10.,
            20.,
            70.,
            [
                (1325.679, 0.79034895, 0.46853390),
                (1332.140, 0.79025620, 0.46990919),
                (1314.575, 0.79058719, 0.46611813),
            ],
        ),
    ] {
        let engine = Engine::new(
            &Profile,
            Settings {
                method: Method::M,
                geometry: Geometry::Volume,
                mhz,
                ..Settings::default()
            },
        )
        .unwrap();
        for (mode, (group, colat, lon)) in
            [Mode::Scalar, Mode::O, Mode::X].into_iter().zip(expected)
        {
            let out = leg(
                &engine.context(&ctl),
                at.ecef(0.),
                at.direction(az, el),
                mode,
            );
            assert_eq!(out.stop, Stop::Ground);
            let rx = Geo::new(90. - f64::to_degrees(colat), f64::to_degrees(lon));
            let miss = rx.distance(Geo::from_ecef(out.end));
            let delta = (out.group_km - group).abs();
            // The single-precision Fortran run is especially sensitive
            // to rounding at the shallow 1° launch in the supplied input.
            let bound = if el < 2. { 0.4 } else { 0.025 };
            assert!(
                delta < bound && miss < bound,
                "{mhz} MHz {mode:?} group error {delta:.4} km, endpoint error {miss:.4} km"
            );
            assert!(out.group_km > out.length_km && out.length_km > out.phase_km);
        }
    }
}

#[test]
fn mode_splitting_and_section_plane() {
    let tx = Station::at(Geo::new(39., -73.));
    let launch = Launch::new(106., 12.);
    let plane = tx
        .at
        .ecef(0.)
        .cross(tx.at.direction(launch.az_deg, 0.))
        .unit();
    for geometry in [Geometry::Section, Geometry::Sweep, Geometry::Volume] {
        let engine = Engine::new(
            &Profile,
            Settings {
                method: Method::M,
                geometry,
                mhz: 10.,
                max_hops: 2,
                ..Settings::default()
            },
        )
        .unwrap();
        let result = engine.survey(&tx, &[launch], &Control::default()).unwrap();
        let trace = &result.traces[0];
        assert_eq!(trace.hits.len(), 4, "{geometry:?} {:?}", trace.stops);
        assert!(trace
            .hits
            .iter()
            .any(|hit| hit.history == [Mode::O, Mode::O]));
        assert!(trace
            .hits
            .iter()
            .any(|hit| hit.history == [Mode::X, Mode::X]));
        for hit in &trace.hits {
            let distance = plane.dot(hit.at.ecef(0.)).abs();
            if geometry == Geometry::Volume {
                assert!(distance > 0.1, "{geometry:?} {distance} km");
            } else {
                assert!(distance < 1e-6);
            }
            assert!(hit.legs.iter().all(|leg| leg.path.last() == Some(&leg.end)
                && leg.path.contains(&leg.apex)
                && !leg.substituted));
        }
    }
}

#[test]
fn both_mode_histories_home_across_the_date_line() {
    let tx = Station::at(Geo::new(0., 175.));
    let target = tx.at.destination(90., 1238.18115646);
    let medium = Chapman::default();
    let engine = Engine::new(
        &medium,
        Settings {
            method: Method::M,
            geometry: Geometry::Section,
            mhz: 14.,
            max_hops: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let result = engine
        .connect(
            &tx,
            target,
            crate::Search {
                long_path: false,
                ..Default::default()
            },
            &Control::default(),
        )
        .unwrap();
    for mode in [Mode::O, Mode::X] {
        assert!(
            result.paths.iter().any(|route| route.hit.history == [mode]
                && route.hit.at.distance(target) <= 0.5
                && !route.hit.substituted),
            "{mode:?}"
        );
    }
}

#[test]
fn terminal_and_missing_data_handling() {
    struct Space(f64);
    impl Medium for Space {
        fn ne(&self, _p: Vec3) -> f64 {
            self.0
        }
    }
    let at = Geo::new(87., -80.);
    let direction = at.direction(90., 30.);
    let ctl = Control::default();
    let shoot = |density, max_km| {
        let env = Space(density);
        let engine = Engine::new(
            &env,
            Settings {
                method: Method::M,
                geometry: Geometry::Volume,
                paths: false,
                max_km,
                ..Default::default()
            },
        )
        .unwrap();
        leg(&engine.context(&ctl), at.ecef(0.), direction, Mode::Scalar)
    };
    let ray = shoot(0., 5000.);
    assert_eq!(ray.stop, Stop::Escape);
    assert!((ray.end.norm() - EARTH - 1000.).abs() < 1e-8);
    assert!((ray.group_km - ray.length_km).abs() < 1e-8);
    assert!((ray.phase_km - ray.length_km).abs() < 1e-8);
    assert!((ray.end - at.ecef(0.) - direction * ray.length_km).norm() < 1e-7);
    assert!(ray.path.is_empty());
    let limited = shoot(0., 100.);
    assert_eq!(limited.stop, Stop::Limit);
    assert!((limited.range_km - 100.).abs() < 1e-7);
    assert_eq!(shoot(f64::NAN, 5000.).stop, Stop::Missing);
    ctl.cancel();
    assert_eq!(shoot(0., 5000.).stop, Stop::Cancelled);
}
