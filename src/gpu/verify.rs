use super::*;
use crate::{
    Anchors, Control, DensityUnit, Geo, Geometry, Grid, Launch, Medium, Method, Provider, Settings,
    Source, Station,
};
use std::time::Instant;

#[test]
fn upload_cache_retains_a_full_scene_and_enforces_the_shared_budget() {
    // Only the byte accounting is under test. No GPU buffers are allocated.
    let mut cache = Uploads(Vec::new());
    let full = Scene::default();
    let partial = Scene::default();
    let small = Scene::default();
    cache.save(Some(&full), 192 << 20, 1);
    assert_eq!(cache.get(Some(&full)), Some(1));
    cache.save(Some(&partial), 167 << 20, 2);
    assert_eq!(cache.get(Some(&full)), None);
    cache.save(Some(&small), 25 << 20, 3);
    assert_eq!(cache.get(Some(&partial)), Some(2));
    assert_eq!(cache.get(Some(&small)), Some(3));
    cache.save(Some(&full), (192 << 20) + 1, 4);
    assert_eq!(cache.get(Some(&full)), None);
    assert_eq!(cache.get(Some(&partial)), Some(2));
}

fn fixture(strong: bool) -> Volume {
    Volume::prepare(
        vec![Source::new(Provider::Other, "synthetic preview test", 0)],
        (0..=500).map(|i| 2. * i as f64).collect(),
        (37, 72),
        DensityUnit::PerM3,
        |g, z, v| {
            let a = g.ecef(0.).unit();
            let m = if strong {
                Chapman {
                    fo_mhz: 8. + 1.3 * a.0 - 0.6 * a.1,
                    hm_km: 300. + 23. * a.2,
                    scale_km: 45.,
                }
            } else {
                Chapman {
                    fo_mhz: 8. + 0.4 * a.1,
                    hm_km: 300. + 5. * a.2,
                    ..Default::default()
                }
            };
            for (&h, x) in z.iter().zip(v) {
                *x = m.ne(g.ecef(h))
            }
            Ok(Anchors::default())
        },
        &Control::default(),
    )
    .unwrap()
}

fn physical(backend: Backend) {
    let site = Station::at(Geo::new(15., 176.));
    // Center and four angular neighbors travel on device, including reflections.
    let radial = Chapman::default();
    let tube = Engine::new(
        &radial,
        Settings {
            method: Method::E,
            geometry: Geometry::Volume,
            paths: true,
            max_hops: 2,
            ..Default::default()
        },
    )
    .unwrap()
    .with_acceleration(backend)
    .with_gpu_threshold(1);
    let trial = tube
        .survey(
            &site,
            &[Launch::new(90., 15.), Launch::new(90., 65.)],
            &Control::default(),
        )
        .unwrap();
    let stats = tube.acceleration_stats();
    eprintln!(
        "tube {stats:?} {:?}",
        trial.traces.iter().map(|t| &t.stops).collect::<Vec<_>>()
    );
    assert_eq!(
        (stats.gpu_legs, stats.cpu_legs, stats.gpu_unresolved),
        (3, 0, 0)
    );
    let reference = Engine::new(&radial, tube.settings().clone())
        .unwrap()
        .survey(&site, &[Launch::new(90., 15.)], &Control::default())
        .unwrap();
    for (a, b) in trial.traces[0].hits.iter().zip(&reference.traces[0].hits) {
        let ratio = a.spreading_km.unwrap() / b.spreading_km.unwrap();
        assert!((ratio - 1.).abs() < 0.04, "tube ratio {ratio}");
    }
    assert_eq!(trial.traces[1].stops, [crate::Stop::Escape]);
    assert_eq!(trial.traces[0].hits.len(), 2);
    assert!(trial.traces[0]
        .hits
        .iter()
        .all(|h| h.spreading_km.is_some() && h.approximate));
    let env = fixture(false);
    let cfg = Grid {
        bearings: 7,
        elevations: vec![5., 12., 20., 25., 40., 60.],
        ..Default::default()
    };
    let launches = cfg.launches().unwrap();
    for (m, geometry) in [
        (Method::C, Geometry::Volume),
        (Method::D, Geometry::Sweep),
        (Method::D, Geometry::Volume),
        (Method::I, Geometry::Volume),
        (Method::K, Geometry::Sweep),
        (Method::K, Geometry::Volume),
    ] {
        let s = Settings {
            method: m,
            geometry,
            max_hops: 2,
            paths: m == Method::K || geometry == Geometry::Volume,
            ..Default::default()
        };
        let engine = Engine::new(&env, s.clone())
            .unwrap()
            .with_acceleration(backend)
            .with_gpu_threshold(1);
        let start = Instant::now();
        let device = engine
            .survey(&site, &launches, &Control::default())
            .unwrap();
        let stats = engine.acceleration_stats();
        eprintln!("{m:?} {geometry:?} {stats:?} {:?}", start.elapsed());
        assert!(
            stats.gpu_legs > launches.len() / 2,
            "device must actually trace"
        );
        assert_eq!((stats.cpu_legs, stats.gpu_unresolved), (0, 0));
        match backend {
            Backend::CubeCl => assert!(stats.cubecl_batches > 0 && stats.wgpu_batches == 0),
            Backend::Wgpu => assert!(stats.wgpu_batches > 0 && stats.cubecl_batches == 0),
            _ => unreachable!(),
        }
        let cpu = Engine::new(&env, s)
            .unwrap()
            .survey(&site, &launches, &Control::default())
            .unwrap();
        let mut worst = 0.0_f64;
        let mut max_delay = 0.0_f64;
        for (a, b) in device.traces.iter().zip(&cpu.traces) {
            assert_eq!(a.stops, b.stops, "{:?}", a.launch);
            assert_eq!(a.hits.len(), b.hits.len());
            for (x, y) in a.hits.iter().zip(&b.hits) {
                assert_eq!(x.history, y.history);
                if m == Method::K || geometry == Geometry::Volume {
                    let mut origin = site.at.ecef(0.);
                    for leg in &x.legs {
                        assert!(leg.path.len() > 2 && (leg.path[0] - origin).norm() < 1e-8);
                        assert_eq!(leg.path.last(), Some(&leg.end));
                        assert!(leg.path.windows(2).all(|w| (w[1] - w[0]).norm() < 31.));
                        origin = leg.end;
                    }
                }
                worst = worst.max(x.at.distance(y.at));
                max_delay = max_delay.max((x.delay_ms() - y.delay_ms()).abs());
                assert!((x.ground_db - y.ground_db).abs() < 0.5);
            }
        }
        eprintln!("{m:?}: worst endpoint delta {worst:.3} km, delay {max_delay:.4} ms");
        assert!(worst < 8. && max_delay < 0.03);
    }
}

#[cfg(feature = "cubecl")]
#[test]
#[ignore = "requires a real compute adapter"]
fn cubecl_hardware() {
    physical(Backend::CubeCl)
}
#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a real compute adapter"]
fn direct_hardware() {
    physical(Backend::Wgpu)
}

#[test]
fn unsupported_callback_uses_cpu_with_or_without_plots() {
    struct Host;
    impl Medium for Host {
        fn ne(&self, p: crate::Vec3) -> f64 {
            Chapman::default().ne(p)
        }
    }
    let site = Station::at(Geo::new(20., 40.));
    for paths in [false, true] {
        let e = Engine::new(
            &Host,
            Settings {
                paths,
                max_hops: 1,
                ..Default::default()
            },
        )
        .unwrap()
        .with_acceleration(Backend::Auto)
        .with_gpu_threshold(1);
        let survey = e
            .survey(&site, &[Launch::new(60., 15.)], &Control::default())
            .unwrap();
        let stats = e.acceleration_stats();
        assert!(stats.last_issue.is_some());
        assert_eq!((stats.cpu_legs, stats.gpu_legs), (1, 0));
        assert_eq!(!survey.traces[0].hits[0].legs[0].path.is_empty(), paths);
    }
}
#[cfg(all(feature = "cubecl", feature = "wgpu"))]
#[test]
#[ignore = "requires a real compute adapter"]
fn automatic_fallback_and_sensitive_returns() {
    // The 35-degree launch is close enough to the layer peak to switch
    // between ground and escape. It must converge on the device.
    let env = fixture(true);
    let tx = Station::at(Geo::new(40., -75.));
    let launches = [
        Launch::new(60., 35.),
        Launch::new(0., 0.5),
        Launch::new(60., 15.),
    ];
    let settings = Settings {
        method: Method::C,
        geometry: Geometry::Volume,
        paths: false,
        max_hops: 2,
        ..Default::default()
    };
    let engine = Engine::new(&env, settings)
        .unwrap()
        .with_acceleration(Backend::Auto)
        .with_gpu_threshold(1);
    let run = || engine.survey(&tx, &launches, &Control::default()).unwrap();

    // Simulate the circuit breaker after a failed CubeCL dispatch.
    engine.gpu.disabled[0].store(true, Relaxed);
    let mixed = run();
    let stats = engine.acceleration_stats();
    assert_eq!(stats.cubecl_batches, 0);
    assert!(stats.wgpu_batches > 0 && stats.gpu_legs > 0);
    assert_eq!((stats.cpu_legs, stats.gpu_unresolved), (0, 0));
    assert_eq!(mixed.traces[0].hits.len(), 2);
    for trace in &mixed.traces[..2] {
        assert!(trace.hits[0].legs[0].approximate);
    }

    engine.gpu.disabled[1].store(true, Relaxed);
    let cpu = run();
    let next = engine.acceleration_stats();
    assert_eq!(stats.gpu_legs, next.gpu_legs);
    assert_eq!(stats.wgpu_batches, next.wgpu_batches);
    assert_eq!(
        next.cpu_legs - stats.cpu_legs,
        cpu.traces.iter().map(|r| r.legs_evaluated).sum::<usize>()
    );
    // A loose CPU tolerance is itself inaccurate near grazing and cutoff.
    let reference = Engine::new(
        &env,
        Settings {
            tolerance: 1e-10,
            ..engine.settings().clone()
        },
    )
    .unwrap()
    .survey(&tx, &launches, &Control::default())
    .unwrap();
    for (a, b) in mixed.traces.iter().zip(reference.traces) {
        assert_eq!(a.stops, b.stops);
        assert_eq!(a.hits.len(), b.hits.len());
        for (x, y) in a.hits.iter().zip(b.hits) {
            assert!(x.at.distance(y.at) < 8.);
        }
    }
}
#[test]
#[ignore = "requires a real compute adapter"]
fn gridded_homing_resolves_high_and_low_3d_arrivals() {
    // Coarse numerical derivatives used to return several versions of the
    // 13-degree path and miss the distinct near-penetration branch.
    let env = fixture(true);
    let tx = Station::at(Geo::new(40., -75.));
    let target = tx.at.destination(90., 1700.);
    let options = crate::Search {
        long_path: false,
        ..Default::default()
    };
    for route in [Backend::Auto, Backend::Cpu] {
        let e = Engine::new(
            &env,
            Settings {
                geometry: Geometry::Volume,
                max_hops: 1,
                paths: false,
                ..Default::default()
            },
        )
        .unwrap()
        .with_acceleration(route);
        let result = e
            .connect(&tx, target, options, &Control::default())
            .unwrap();
        let stats = e.acceleration_stats();
        let mut elevations: Vec<_> = result.paths.iter().map(|p| p.hit.launch.el_deg).collect();
        elevations.sort_by(f64::total_cmp);
        eprintln!("{route:?} {elevations:?} {stats:?}");
        for h in &result.paths {
            eprintln!(
                "{:?} miss {} km group {}",
                h.hit.launch, h.miss_km, h.hit.group_km
            );
        }
        assert_eq!(elevations.len(), 2);
        assert!((elevations[0] - 13.36929).abs() < 0.01 && (elevations[1] - 35.07158).abs() < 0.01);
        assert!(result
            .paths
            .iter()
            .all(|p| p.miss_km <= options.miss_km && p.hit.approximate == (route != Backend::Cpu)));
        if route == Backend::Auto {
            assert!(stats.gpu_legs > 0 && stats.homing_launches >= 273);
            assert_eq!((stats.cpu_legs, stats.gpu_connections), (0, 2));
        }
    }
}

#[test]
fn disabled_routes_preserve_cpu_homing() {
    let m = Chapman::default();
    let tx = Station::at(Geo::new(0., 175.));
    let target = tx.at.destination(90., 1238.18115646);
    for method in [Method::F, Method::H, Method::J] {
        let e = Engine::new(
            &m,
            Settings {
                method,
                max_hops: 1,
                ..Default::default()
            },
        )
        .unwrap()
        .with_acceleration(Backend::Auto)
        .with_gpu_threshold(1);
        for flag in &e.gpu.disabled {
            flag.store(true, Relaxed)
        }
        let result = e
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
        assert_eq!(result.paths.len(), 2);
        assert_eq!(e.acceleration_stats().gpu_legs, 0);
        assert!(result
            .paths
            .iter()
            .all(|p| p.miss_km < 0.5 && !p.hit.legs[0].path.is_empty()));
    }
}

/// Exercise the dashboard's custom magnetic field route across the date line.
/// A successful CPU fallback alone cannot satisfy this test.
#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a real compute adapter"]
fn magnetic_pilots_home_with_a_custom_field() {
    struct Custom;
    impl Medium for Custom {
        fn ne(&self, p: crate::Vec3) -> f64 {
            Chapman::default().ne(p)
        }
        fn field(&self, p: crate::Vec3) -> crate::Vec3 {
            crate::dipole(p) * 0.9
        }
        fn allow_field_table(&self) -> bool {
            true
        }
        fn device_density(&self) -> Option<crate::DensitySource<'_>> {
            Some(crate::DensitySource::Chapman(Chapman::default()))
        }
    }
    let tx = Station::at(Geo::new(0., 175.));
    let target = tx.at.destination(90., 1238.18115646);
    let options = crate::Search {
        long_path: false,
        off_gc: crate::OffGreatCircle {
            initial_span_deg: 6.,
            max_span_deg: 6.,
            adaptive: false,
            ..Default::default()
        },
        ..Default::default()
    };
    for method in Method::ALL.into_iter().filter(|m| m.magnetic_pilots()) {
        let e = Engine::new(
            &Custom,
            Settings {
                method,
                mhz: 14.,
                geometry: Geometry::Volume,
                max_hops: 1,
                paths: true,
                ..Default::default()
            },
        )
        .unwrap()
        .with_acceleration(Backend::Wgpu)
        .with_gpu_threshold(1);
        let paths = e
            .connect(&tx, target, options, &Control::default())
            .unwrap()
            .paths;
        let stats = e.acceleration_stats();
        eprintln!("{method:?} {} paths {stats:?}", paths.len());
        assert!(stats.wgpu_batches > 0 && stats.gpu_legs > 0 && stats.homing_launches > 0);
        assert_eq!((stats.cpu_legs, stats.backend_failures), (0, 0));
        for mode in [crate::Mode::O, crate::Mode::X] {
            assert!(
                paths.iter().any(|p| p.hit.history == [mode]),
                "{method:?}/{mode:?}"
            );
        }
        for p in &paths {
            assert!(p.miss_km <= options.miss_km);
            assert!(p.hit.legs[0].path.len() > 2);
            assert!(p.hit.at.distance(target) <= options.miss_km);
        }
    }
}

#[test]
#[ignore = "requires a physical compute adapter"]
fn shallow_and_critical() {
    let env = fixture(true);
    let tx = Station::at(Geo::new(40., -75.));
    let launches = [
        Launch::new(60., 35.),
        Launch::new(0., 0.1),
        Launch::new(0., 0.5),
        Launch::new(60., 15.),
    ];
    let settings = Settings {
        geometry: Geometry::Volume,
        paths: true,
        max_hops: 2,
        ..Default::default()
    };
    let strict = Engine::new(
        &env,
        Settings {
            tolerance: 1e-10,
            ..settings.clone()
        },
    )
    .unwrap()
    .survey(&tx, &launches, &Control::default())
    .unwrap();
    for backend in [Backend::Wgpu, Backend::CubeCl] {
        let e = Engine::new(&env, settings.clone())
            .unwrap()
            .with_acceleration(backend);
        let traces = e.survey(&tx, &launches, &Control::default()).unwrap();
        let stats = e.acceleration_stats();
        assert_eq!(
            (stats.gpu_legs, stats.cpu_legs, stats.gpu_unresolved),
            (8, 0, 0)
        );
        assert!(stats.gpu_continuations > 0);
        for (a, b) in traces.traces.iter().zip(&strict.traces) {
            assert_eq!(a.hits.len(), 2);
            for (x, y) in a.hits.iter().zip(&b.hits) {
                let km = x.at.distance(y.at);
                let angle = (x.arrival.el_deg - y.arrival.el_deg).abs();
                eprintln!(
                    "{backend:?} {}° hop {}: {km} km, {angle}°",
                    a.launch.el_deg, x.hops
                );
                assert!(km < if a.launch.el_deg < 1. { 1. } else { 3. });
                assert!(angle < 0.01);
                assert!(x.legs.iter().all(|l| l.approximate && l.path.len() > 2));
            }
        }
    }
}

#[test]
#[ignore = "requires a physical compute adapter"]
fn device_configuration_limits() {
    let tx = Station::at(Geo::new(12., -80.));
    let env = Chapman::default();
    let launches = [0.1, 0.5, 5., 15., 89., 90.].map(|el| Launch::new(47., el));
    for geometry in [Geometry::Section, Geometry::Sweep, Geometry::Volume] {
        for method in [Method::C, Method::D, Method::E, Method::I, Method::K] {
            for mhz in [1.5, 14.] {
                let s = Settings {
                    method,
                    geometry,
                    mhz,
                    max_hops: 1,
                    tolerance: 1e-7,
                    paths: true,
                    ..Default::default()
                };
                let device = Engine::new(&env, s.clone())
                    .unwrap()
                    .with_acceleration(Backend::Auto);
                let gpu = device.survey(&tx, &launches, &Control::default()).unwrap();
                let cpu = Engine::new(&env, s)
                    .unwrap()
                    .survey(&tx, &launches, &Control::default())
                    .unwrap();
                let stats = device.acceleration_stats();
                assert!(stats.gpu_legs > 0);
                assert_eq!(
                    (stats.cpu_legs, stats.gpu_unresolved, stats.backend_failures),
                    (0, 0, 0),
                    "{geometry:?} {method:?} {mhz}"
                );
                for (a, b) in gpu.traces.iter().zip(&cpu.traces) {
                    assert_eq!(
                        a.stops, b.stops,
                        "{geometry:?} {method:?} {mhz} {:?}",
                        a.launch
                    );
                    assert_eq!(a.hits.len(), b.hits.len());
                    if a.launch.el_deg < 1. {
                        assert!(!a.hits.is_empty());
                        for (x, y) in a.hits.iter().zip(&b.hits) {
                            assert!(x.legs[0].path.len() > 2);
                            assert!(x.arrival.el_deg > 0.);
                            if matches!(method, Method::C | Method::E) {
                                assert!((x.arrival.el_deg - a.launch.el_deg).abs() < 0.01);
                            }
                            assert_eq!(x.history, y.history);
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a physical compute adapter"]
fn impossible_orbit_is_not_a_backend_failure() {
    // A source already above the plasma cutoff at ground is not a usable
    // propagating ray. Exhausting retries must never produce a false arrival.
    let field = Chapman {
        fo_mhz: 20.,
        hm_km: 1.,
        scale_km: 50.,
    };
    let tx = Station::at(Geo::new(30., -80.));
    let engine = Engine::new(&field, Settings::default())
        .unwrap()
        .with_acceleration(Backend::Auto);
    for _ in 0..2 {
        let result = engine
            .survey(&tx, &[Launch::new(90., 0.1)], &Control::default())
            .unwrap();
        assert_eq!(result.traces[0].stops, [crate::Stop::Numerical]);
        assert!(result.traces[0].hits.is_empty());
    }
    let stats = engine.acceleration_stats();
    assert_eq!(
        (
            stats.gpu_unresolved,
            stats.gpu_retries,
            stats.cpu_legs,
            stats.backend_failures
        ),
        (2, 4, 0, 0)
    );
}

#[test]
#[ignore = "requires a physical compute adapter"]
fn single_grazing_receiver_and_configured_range_limit() {
    let tx = Station::at(Geo::new(39., -70.));
    let air = Chapman::default();
    let ctl = Control::default();
    for geometry in [Geometry::Section, Geometry::Sweep, Geometry::Volume] {
        let s = Settings {
            geometry,
            max_hops: 1,
            paths: true,
            ..Default::default()
        };
        let engine = |cfg: Settings| {
            Engine::new(&air, cfg)
                .unwrap()
                .with_acceleration(Backend::Auto)
        };
        let e = engine(s.clone());
        let launch = [Launch::new(90., 0.1)];
        let shots = e.survey(&tx, &launch, &ctl).unwrap();
        let target = shots.traces[0].hits[0].at;
        let links = e
            .connect(
                &tx,
                target,
                crate::Search {
                    long_path: false,
                    ..Default::default()
                },
                &ctl,
            )
            .unwrap();
        assert!(links
            .paths
            .iter()
            .any(|q| q.hit.launch.el_deg < 0.2 && q.hit.arrival.el_deg < 0.2 && q.miss_km < 0.5));
        let stats = e.acceleration_stats();
        assert_eq!(stats.cpu_legs, 0);
        assert!(stats.gpu_connections > 0);

        let limited = engine(Settings { max_km: 100., ..s });
        let sample = limited.survey(&tx, &launch, &ctl).unwrap();
        let trace = &sample.traces[0];
        assert!(trace.hits.is_empty());
        assert_eq!(trace.stops, [crate::Stop::Limit]);
        assert!((trace.exits[0].range_km - 100.).abs() < 0.001);
        let stats = limited.acceleration_stats();
        assert_eq!((stats.cpu_legs, stats.gpu_unresolved), (0, 0));
    }
}

#[test]
#[ignore = "requires a physical compute adapter"]
fn tube_crossing_the_penetration_boundary_narrows_its_probes() {
    let tx = Station::at(Geo::new(0., 0.));
    let air = Chapman::default();
    let ctl = Control::default();
    let make = |method| {
        Engine::new(
            &air,
            Settings {
                method,
                max_hops: 1,
                paths: false,
                ..Default::default()
            },
        )
        .unwrap()
        .with_acceleration(Backend::Auto)
    };
    let scalar = make(Method::C);
    let mut low = 5.;
    let mut high = 80.;
    for _ in 0..15 {
        let el = (low + high) * 0.5;
        let t = scalar.survey(&tx, &[Launch::new(90., el)], &ctl).unwrap();
        if t.traces[0].hits.is_empty() {
            high = el;
        } else {
            low = el;
        }
    }
    // The initial perturbation is about 0.029 degrees, sufficient to
    // penetrate the layer on only the upper side of this center ray.
    let tube = make(Method::E);
    let result = tube
        .survey(&tx, &[Launch::new(90., low - 0.015)], &ctl)
        .unwrap();
    let stats = tube.acceleration_stats();
    assert!(stats.gpu_retries > 0, "{stats:?}");
    assert_eq!((stats.cpu_legs, stats.gpu_unresolved), (0, 0));
    assert!(result.traces[0].hits[0].spreading_km.is_some());
}

#[test]
fn horizon_is_included_in_both_fans_and_rasters() {
    let grid = Grid {
        bearings: 4,
        elevations: vec![0., 0.1, 90.],
        ..Default::default()
    };
    let launches = grid.launches().unwrap();
    let field = Chapman::default();
    let engine = Engine::new(
        &field,
        Settings {
            geometry: Geometry::Volume,
            max_hops: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let station = Station::at(Geo::new(38., -92.));
    let result = engine
        .survey(&station, &launches, &Control::default())
        .unwrap();
    assert_eq!(result.traces.len(), 12);
    assert!(result.traces.iter().all(|t| t.complete()));
    assert!(engine
        .survey(&station, &[Launch::new(0., -0.01)], &Control::default())
        .is_err());
}

#[test]
#[ignore = "requires a real compute adapter"]
fn specialist_orbits_follow_the_selected_physics() {
    let tx = Station::at(Geo::new(15., 176.));
    let ctl = Control::default();
    let field = fixture(false);
    let fan = [0., 0.1, 5., 12., 20., 40., 90.].map(|el| Launch::new(82., el));
    for method in [
        Method::A,
        Method::B,
        Method::H,
        Method::L,
        Method::M,
        Method::N,
        Method::O,
        Method::P,
    ] {
        for geometry in [Geometry::Section, Geometry::Sweep, Geometry::Volume] {
            let cfg = Settings {
                method,
                geometry,
                max_hops: 1,
                paths: geometry != Geometry::Sweep,
                ..Default::default()
            };
            let cpu = Engine::new(&field, cfg.clone())
                .unwrap()
                .survey(&tx, &fan, &ctl)
                .unwrap();
            for backend in [Backend::CubeCl, Backend::Wgpu] {
                if backend == Backend::CubeCl && !cfg!(feature = "cubecl")
                    || backend == Backend::Wgpu && !cfg!(feature = "wgpu")
                {
                    continue;
                }
                let engine = Engine::new(&field, cfg.clone())
                    .unwrap()
                    .with_acceleration(backend);
                let gpu = engine.survey(&tx, &fan, &ctl).unwrap();
                let stats = engine.acceleration_stats();
                let label = format!("{method:?} {geometry:?} {backend:?}");
                assert_eq!(
                    (stats.cpu_legs, stats.backend_failures, stats.gpu_unresolved),
                    (0, 0, 0),
                    "{label} {stats:?}"
                );
                assert!(stats.gpu_legs >= fan.len(), "{label}");
                let mut native = 0;
                for (a, b) in cpu.traces.iter().zip(&gpu.traces) {
                    assert_eq!(a.hits.len(), b.hits.len(), "{label} {:?}", a.launch);
                    for (x, y) in a.hits.iter().zip(&b.hits) {
                        assert_eq!(x.history, y.history, "{label}");
                        let miss = x.at.distance(y.at);
                        let delay = (x.group_km - y.group_km).abs();
                        let leg = &y.legs[0];
                        // A tangent surface encounter can move between adjacent
                        // turns with tiny changes in the incident momentum. Check
                        // propagation through the layer and exclude t=0 returns.
                        assert!(
                            leg.length_km > 100. && leg.apex.norm() > crate::EARTH + 100.,
                            "{label} spurious contact {:?}",
                            a.launch
                        );
                        if a.launch.el_deg >= 5. {
                            assert!(
                                miss < 10. && delay < 10.,
                                "{label} {:?} miss {miss} delay {delay}",
                                a.launch
                            );
                        } else if a.launch.el_deg > 0. {
                            assert!(
                                (x.legs[0].apex.norm() - leg.apex.norm()).abs() < 1.,
                                "{label} grazing apex {:?}",
                                a.launch
                            );
                        }
                        native += usize::from(!leg.substituted);
                        assert_eq!(leg.path.is_empty(), !cfg.paths);
                        if cfg.paths {
                            assert_eq!(leg.path.last(), Some(&leg.end));
                        }
                    }
                }
                assert!(native > 0, "{label} only saw substituted rays");
            }
        }
    }
}

#[test]
#[ignore = "requires a physical compute adapter"]
fn radial_action_lands_on_the_sphere_at_the_horizon() {
    let station = Station::at(Geo::new(38., -92.));
    let field = Chapman::default();
    for paths in [false, true] {
        let engine = Engine::new(
            &field,
            Settings {
                method: Method::H,
                geometry: Geometry::Volume,
                max_hops: 1,
                paths,
                ..Default::default()
            },
        )
        .unwrap()
        .with_acceleration(Backend::Auto);
        let fan = engine
            .survey(&station, &[Launch::new(0., 0.)], &Control::default())
            .unwrap();
        let stats = engine.acceleration_stats();
        assert_eq!(
            (stats.gpu_legs, stats.cpu_legs, stats.gpu_unresolved),
            (1, 0, 0),
            "{stats:?}"
        );
        assert_eq!(fan.traces[0].hits.len(), 1);
        let leg = &fan.traces[0].hits[0].legs[0];
        assert!(!leg.substituted && leg.length_km > 100.);
        assert!((leg.end.norm() - crate::EARTH).abs() < 1e-6);
        assert_eq!(leg.path.is_empty(), !paths);
    }
}

#[test]
#[ignore = "requires a physical compute adapter"]
fn automatic_ensemble_reuses_the_first_successful_backend() {
    // On a dual-GPU Mac, WGPU_ADAPTER_NAME=Intel excludes the default
    // CubeCL adapter. C then populates the direct wgpu cache on its first
    // dispatch, before a fresh G engine has attempted any dispatch.
    let grid = fixture(true);
    let group = crate::Ensemble::new(&grid);
    let site = Station::at(Geo::new(15., 176.));
    let launches = [Launch::new(85., 15.), Launch::new(85., 90.)];
    let run = |method| {
        let engine = group
            .engine(Settings {
                method,
                geometry: Geometry::Volume,
                max_hops: 1,
                paths: true,
                ..Default::default()
            })
            .unwrap()
            .with_acceleration(Backend::Auto);
        let survey = engine
            .survey(&site, &launches, &Control::default())
            .unwrap();
        (survey, engine.acceleration_stats())
    };
    let (c, first) = run(Method::C);
    let (g, next) = run(Method::G);
    assert_eq!(first.gpu_legs, launches.len(), "{first:?}");
    assert_eq!(
        next.cubecl_batches + next.wgpu_batches + next.cpu_legs,
        0,
        "{next:?}"
    );
    assert_eq!(
        next.reused_cubecl_legs + next.reused_wgpu_legs,
        launches.len()
    );
    assert_eq!(first.wgpu_batches > 0, next.reused_wgpu_legs > 0);
    for (a, b) in c.traces.iter().zip(g.traces) {
        assert_eq!(a.stops, b.stops);
        assert_eq!(a.hits.len(), b.hits.len());
        for (original, reused) in a.hits.iter().zip(b.hits) {
            assert!(reused.legs[0].substituted);
            assert_eq!(original.legs[0].path, reused.legs[0].path);
        }
    }
}

#[test]
#[ignore = "requires a physical compute adapter"]
fn ensemble_and_map_route_equivalence() {
    use crate::{Ensemble, PathDeviation};
    let grid = fixture(true);
    let site = Station::at(Geo::new(15., 176.));
    let ctl = Control::default();
    let launches: Vec<_> = [0., 3., 5., 10., 15., 20., 37., 90.]
        .into_iter()
        .flat_map(|el| [15., 85., 280.].map(|az| Launch::new(az, el)))
        .collect();
    for backend in [Backend::CubeCl, Backend::Wgpu] {
        if (backend == Backend::CubeCl && !cfg!(feature = "cubecl"))
            || (backend == Backend::Wgpu && !cfg!(feature = "wgpu"))
        {
            continue;
        }
        for hops in [1, 2] {
            let shared = Ensemble::new(&grid);
            for method in [
                Method::C,
                Method::G,
                Method::D,
                Method::I,
                Method::E,
                Method::O,
            ] {
                let cfg = Settings {
                    method,
                    geometry: Geometry::Volume,
                    max_hops: hops,
                    paths: true,
                    ..Default::default()
                };
                let full = Engine::new(&grid, cfg.clone())
                    .unwrap()
                    .with_acceleration(backend);
                let reduced = shared
                    .engine(cfg)
                    .unwrap()
                    .with_acceleration(backend)
                    .with_map_routes(5.);
                let a = full.survey(&site, &launches, &ctl).unwrap();
                let b = reduced.survey(&site, &launches, &ctl).unwrap();
                let stats = reduced.acceleration_stats();
                assert_eq!(
                    stats.backend_failures + stats.cpu_legs,
                    0,
                    "{method:?}: {stats:?}"
                );
                assert!(stats.gpu_legs > 0);
                if matches!(method, Method::G | Method::I | Method::E) {
                    assert!(
                        stats.reused_wgpu_legs + stats.reused_cubecl_legs >= launches.len(),
                        "{stats:?}"
                    );
                }
                for (x, y) in a.traces.iter().zip(&b.traces) {
                    assert_eq!(x.stops, y.stops, "{method:?} {:?}", x.launch);
                    assert_eq!(x.hits.len(), y.hits.len());
                    for (u, v) in x.hits.iter().zip(&y.hits) {
                        assert_eq!(u.history, v.history);
                        assert!((u.group_km - v.group_km).abs() < 1e-5, "{method:?}");
                        assert_eq!(u.legs[0].substituted, v.legs[0].substituted);
                        assert_eq!(u.legs[0].spreading_km, v.legs[0].spreading_km);
                        let (la, da) = PathDeviation::measure(site.at, u.at, u, 5.);
                        let (lb, db) = PathDeviation::measure(site.at, v.at, v, 5.);
                        assert_eq!((la, da.class), (lb, db.class));
                        assert!(
                            (da.peak_km.unwrap_or(0.).abs() - db.peak_km.unwrap_or(0.).abs()).abs()
                                < 0.01
                        );
                    }
                }
                if method == Method::C {
                    let bytes = full.acceleration_stats().readback_bytes;
                    if hops == 1 {
                        assert!(stats.readback_bytes < bytes, "{stats:?}, full {bytes}");
                    } else {
                        assert_eq!(stats.readback_bytes, bytes);
                    }
                }
            }
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a real compute adapter"]
fn frequency_waves_and_homing() {
    let tx = Station::at(Geo::new(15., 176.));
    let target = tx.at.destination(82., 1600.);
    let field = fixture(false);
    let ctl = Control::default();
    let options = crate::Search {
        step_deg: 5.,
        max_seeds: 8,
        long_path: false,
        ..Default::default()
    };
    let fan = [8., 18., 32., 60.].map(|el| Launch::new(82., el));
    let backend = if std::env::var_os("HF_TEST_CUBE").is_some() {
        Backend::CubeCl
    } else {
        Backend::Wgpu
    };
    let batch = crate::FrequencyBatch::new(&field, backend);
    for geometry in [Geometry::Volume, Geometry::Section, Geometry::Sweep] {
        for method in Method::ALL {
            let before = batch.submissions();
            let settings = |mhz| Settings {
                method,
                geometry,
                mhz,
                max_hops: 1,
                paths: true,
                ..Default::default()
            };
            let rows = batch.map(&[10., 14., 12.], |g, &f| {
                let engine = g.engine(settings(f)).unwrap();
                let traces = if matches!(method, Method::F | Method::J) {
                    vec![]
                } else {
                    engine.survey(&tx, &fan, &ctl).unwrap().traces
                };
                let paths = engine.connect(&tx, target, options, &ctl).unwrap().paths;
                (f, traces, paths, engine.acceleration_stats())
            });
            let after = batch.submissions();
            eprintln!(
                "{geometry:?}/{method:?}: {} mixed of {} submissions, paths {:?}",
                after.1 - before.1,
                after.0 - before.0,
                rows.iter().map(|x| x.2.len()).collect::<Vec<_>>()
            );
            for (f, traces, paths, stats) in rows {
                let label = format!("{geometry:?}/{method:?}/{f}");
                assert_eq!(stats.backend_failures, 0, "{label} {stats:?}");
                assert!(
                    stats.gpu_legs + stats.fermat_batches > 0,
                    "{label} {stats:?}"
                );
                assert!(
                    paths.iter().all(|p| p.miss_km <= options.miss_km),
                    "{label}"
                );
                if traces.is_empty() {
                    continue;
                }
                let reference = Engine::new(&field, settings(f))
                    .unwrap()
                    .with_acceleration(backend)
                    .survey(&tx, &fan, &ctl)
                    .unwrap();
                for (t, r) in traces.iter().zip(&reference.traces) {
                    assert_eq!(t.hits.len(), r.hits.len(), "{label} {:?}", t.launch);
                    for (a, b) in t.hits.iter().zip(&r.hits) {
                        assert_eq!(a.history, b.history, "{label}");
                        assert!(
                            a.at.distance(b.at) < 0.001,
                            "{label} {:?} deviation {}",
                            t.launch,
                            a.at.distance(b.at)
                        );
                    }
                }
            }
            assert!(after.1 > before.1, "{geometry:?} {method:?} never batched");
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a real compute adapter"]
fn spherical_batch_matches_cpu_snell() {
    let tx = Station::at(Geo::new(15., 176.));
    let ctl = Control::default();
    let fan = [8., 18., 32., 65.].map(|el| Launch::new(82., el));
    let tilted = fixture(false);
    let radial = Chapman::default();
    for field in [&radial as &dyn Medium, &tilted as &dyn Medium] {
        let batch = crate::FrequencyBatch::new(field, Backend::Wgpu);
        let _ = batch.map(&[10., 14., 12.], |g, &mhz| {
            let cfg = Settings {
                method: Method::G,
                geometry: Geometry::Section,
                mhz,
                max_hops: 1,
                paths: true,
                ..Default::default()
            };
            let cpu = Engine::new(field, cfg.clone())
                .unwrap()
                .survey(&tx, &fan, &ctl)
                .unwrap();
            let e = g.engine(cfg).unwrap();
            let gpu = e.survey(&tx, &fan, &ctl).unwrap();
            let stats = e.acceleration_stats();
            assert_eq!(
                (stats.cpu_legs, stats.backend_failures, stats.gpu_unresolved),
                (0, 0, 0),
                "{stats:?}"
            );
            let mut native = 0;
            for (a, b) in cpu.traces.iter().zip(&gpu.traces) {
                assert_eq!(a.hits.len(), b.hits.len(), "{mhz} {:?}", a.launch);
                for (left, right) in a.hits.iter().zip(&b.hits) {
                    let miss = left.at.distance(right.at);
                    let delta = (left.group_km - right.group_km).abs();
                    assert!(
                        miss < 10. && delta < 10.,
                        "{mhz} {:?} miss {miss}, delta {delta}",
                        a.launch
                    );
                    native += usize::from(!right.substituted);
                }
            }
            assert!(native > 0);
        });
    }
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a real compute adapter"]
fn frequency_queue_matches_independent_surveys() {
    let backend = if std::env::var_os("HF_TEST_CUBE").is_some() {
        Backend::CubeCl
    } else {
        Backend::Wgpu
    };
    let tx = Station::at(Geo::new(15., 176.));
    let field = fixture(false);
    let ctl = Control::default();
    let batch = crate::FrequencyBatch::new(&field, backend);
    let fan = [8., 18., 32., 60.].map(|el| Launch::new(82., el));
    for geometry in [Geometry::Section, Geometry::Sweep, Geometry::Volume] {
        for method in Method::ALL {
            if matches!(method, Method::F | Method::J) {
                continue;
            }
            let before = batch.submissions();
            let engines = [10., 14., 10., 18.].map(|mhz| {
                batch
                    .engine(Settings {
                        method,
                        geometry,
                        mhz,
                        max_hops: 2,
                        paths: geometry != Geometry::Sweep,
                        ..Default::default()
                    })
                    .unwrap()
            });
            let jobs: Vec<_> = engines.iter().map(|e| (e, &tx, fan.as_slice())).collect();
            let rows = batch.surveys(&jobs, &ctl).unwrap();
            assert!(batch.submissions().1 > before.1, "{method:?} {geometry:?}");
            assert_eq!(rows.len(), jobs.len());
            for (e, result) in engines.iter().zip(rows) {
                let stats = e.acceleration_stats();
                assert!(
                    stats.gpu_legs > 0 && stats.cpu_legs == 0 && stats.backend_failures == 0,
                    "{method:?}: {stats:?}"
                );
                let reference = Engine::new(&field, e.settings().clone())
                    .unwrap()
                    .with_acceleration(backend)
                    .survey(&tx, &fan, &ctl)
                    .unwrap();
                assert_eq!(result.traces.len(), fan.len());
                for (actual, expected) in result.traces.iter().zip(reference.traces) {
                    assert_eq!(actual.launch, expected.launch);
                    assert!(actual.matches(e, &tx));
                    assert_eq!(actual.stops, expected.stops, "{method:?} {geometry:?}");
                    assert_eq!(actual.hits.len(), expected.hits.len());
                    for (a, b) in actual.hits.iter().zip(expected.hits) {
                        assert_eq!(a.history, b.history);
                        assert!((a.group_km - b.group_km).abs() < 0.001);
                        assert!(a.at.distance(b.at) < 0.001);
                    }
                }
            }
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a real compute adapter"]
fn frequency_queue_wide_sweep_and_fallback() {
    let tx = Station::at(Geo::new(15., 176.));
    let field = Chapman::default();
    let ctl = Control::default();
    let batch = crate::FrequencyBatch::new(&field, Backend::Wgpu);
    let engines: Vec<_> = (0..257)
        .map(|i| {
            batch
                .engine(Settings {
                    method: Method::K,
                    mhz: 25. + i as f64 / 100.,
                    // Interleave two different scene keys throughout the sweep.
                    step_km: 2. + (i % 2) as f64,
                    max_hops: 1,
                    ..Default::default()
                })
                .unwrap()
        })
        .collect();
    let fan = [Launch::new(80., 75.)];
    let mut jobs: Vec<_> = engines.iter().map(|e| (e, &tx, fan.as_slice())).collect();
    let fallback = batch
        .engine(engines[0].settings().clone())
        .unwrap()
        .with_gpu_threshold(2);
    jobs.insert(10, (&fallback, &tx, &fan));
    let outputs = batch.surveys(&jobs, &ctl).unwrap();
    for ((e, _, _), s) in jobs.iter().zip(outputs) {
        assert_eq!(s.traces.len(), 1);
        assert!(s.traces[0].matches(e, &tx));
        assert_eq!(s.traces[0].stops.as_slice(), &[crate::Stop::Escape]);
    }
    let (total, mixed) = batch.submissions();
    assert!(
        mixed > 0 && total < 8,
        "wide fan split into {total} submissions"
    );
    assert_eq!(fallback.acceleration_stats().cpu_legs, 1);
    assert!(engines.iter().all(|e| e.acceleration_stats().gpu_legs == 1));
    let foreign = crate::FrequencyBatch::new(&field, Backend::Wgpu);
    assert!(foreign.surveys(&jobs, &ctl).is_err());
    ctl.cancel();
    assert!(batch
        .surveys(&jobs, &ctl)
        .unwrap()
        .iter()
        .all(|s| s.cancelled));
    assert_eq!(batch.submissions(), (total, mixed));
}
