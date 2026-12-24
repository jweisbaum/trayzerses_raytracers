//! Exercise the nonuniform code paths separately from radial cache hits.
use super::*;
use std::time::Instant;

#[derive(Default)]
struct MovingPeak(AtomicUsize);
impl Medium for MovingPeak {
    fn ne(&self, x: Vec3) -> f64 {
        self.0.fetch_add(1, Ordering::Relaxed);
        let p = x.unit();
        Chapman {
            fo_mhz: 8. + 0.2 * p.0 - 0.1 * p.1,
            hm_km: 300. + 10. * p.2,
            ..Default::default()
        }
        .ne(x)
    }
}

#[test]
#[ignore = "single-worker cost and geometry report, use cargo test --release --lib raw_cost -- --ignored --nocapture"]
fn raw_cost() {
    let site = Geo::new(36., -92.);
    for method in [Method::A, Method::B, Method::G, Method::H] {
        let field = MovingPeak::default();
        let s = Settings {
            method,
            geometry: Geometry::Volume,
            paths: false,
            ..Default::default()
        };
        let c = Context {
            env: &field,
            control: &Control::default(),
            settings: &s,
            tables: &Tables::default(),
        };
        let start = Instant::now();
        let mut sums = [0.; 6];
        let mut fallbacks = 0;
        for i in 0..240 {
            let d = site.direction(1.5 * i as f64, (i % 24 + 2) as f64);
            let p = leg(&c, site.ecef(0.), d, Mode::Scalar);
            assert_eq!(p.stop, Stop::Ground);
            fallbacks += usize::from(p.substituted);
            for (sum, v) in sums.iter_mut().zip([
                p.range_km, p.group_km, p.phase_km, p.end.0, p.end.1, p.end.2,
            ]) {
                *sum += v;
            }
        }
        eprintln!("{method:?} 240 variable launches {:?}, calls {}, substitutions {fallbacks}, sums {sums:.7?}",start.elapsed(),field.0.load(Ordering::Relaxed));
    }
}

#[test]
fn radial_rotations_preserve_native_geometry_and_skip_repeated_work() {
    let medium = Chapman::default();
    for method in [Method::A, Method::B, Method::G, Method::H] {
        let s = Settings {
            method,
            geometry: Geometry::Volume,
            paths: false,
            ..Default::default()
        };
        let table = Tables::default();
        let c = Context {
            env: &medium,
            control: &Control::default(),
            settings: &s,
            tables: &table,
        };
        let start = Geo::new(66., 174.);
        let x = start.ecef(0.);
        for bearing in [13., 162., 328.] {
            let d = start.direction(bearing, 12.);
            let r = leg(&c, x, d, Mode::Scalar);
            assert_eq!(r.stop, Stop::Ground);
            assert!(!r.substituted && r.path.is_empty());
            let reference = match method {
                Method::A => shell::trace(&c, x, d).unwrap(),
                Method::B => mesh::trace(&c, x, d).unwrap(),
                _ => snell::table(
                    &Context {
                        tables: &Tables::default(),
                        ..c
                    },
                    x,
                    d,
                )
                .unwrap(),
            };
            assert!(
                (r.end - reference.end).norm() < 1e-4,
                "{method:?} {}",
                (r.end - reference.end).norm()
            );
            assert!((r.group_km - reference.group_km).abs() < 1e-4);
            let full = leg(
                &Context {
                    settings: &Settings {
                        paths: true,
                        ..s.clone()
                    },
                    ..c
                },
                x,
                d,
                Mode::Scalar,
            );
            assert_eq!(full.path.first(), Some(&x));
            assert_eq!(full.path.last(), Some(&full.end));
            assert!((full.end - r.end).norm() < 1e-9);
            assert!((full.direction - r.direction).norm() < 1e-10);
            let repeated = leg(&c, x, d, Mode::Scalar);
            assert_eq!(repeated.end, r.end);
        }
        assert!(table.hits() >= 3);
        assert!(table.nodes() <= 3);
    }
}

#[test]
fn varying_columns_are_not_shared_across_sites() {
    let field = MovingPeak::default();
    for method in [Method::G, Method::H] {
        let settings = Settings {
            method,
            paths: false,
            ..Default::default()
        };
        let table = Tables::default();
        let c = Context {
            env: &field,
            control: &Control::default(),
            settings: &settings,
            tables: &table,
        };
        for lon in [-90., 90.] {
            let station = Geo::new(0., lon);
            let x = station.ecef(0.);
            let d = station.direction(90., 10.);
            let a = leg(&c, x, d, Mode::Scalar);
            let b = leg(&c, x, d, Mode::Scalar);
            assert_eq!(a.stop, Stop::Ground);
            assert_eq!(a.end, b.end);
        }
        assert_eq!(table.nodes(), 2);
        assert_eq!(table.hits(), 2);
    }
}
