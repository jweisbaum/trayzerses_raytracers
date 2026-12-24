//! K uses the same survey, map and report APIs as the other forward solvers.
use hf_raytracers::*;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

fn settings(geometry: Geometry) -> Settings {
    Settings {
        method: Method::K,
        geometry,
        max_hops: 1,
        ..Default::default()
    }
}
fn search() -> Search {
    Search {
        long_path: false,
        ..Default::default()
    }
}
fn grid() -> Grid {
    Grid {
        bearings: 12,
        elevations: vec![6., 10., 14., 18., 22., 26., 28., 32.],
        columns: 96,
        ranges: 100,
        radius_km: 4000.,
    }
}

#[test]
fn sweep_reuses_radial_geometry_but_recomputes_the_surface_loss() {
    struct Coast;
    impl Medium for Coast {
        fn ne(&self, p: Vec3) -> f64 {
            Chapman::default().ne(p)
        }
        fn stratified(&self) -> bool {
            true
        }
        fn ground(&self, g: Geo) -> Soil {
            if g.lat > 0. {
                Soil::SEA
            } else {
                Soil::LAND
            }
        }
    }
    let tx = Station::at(Geo::new(0., 175.));
    let cfg = Settings {
        max_hops: 2,
        paths: false,
        ..settings(Geometry::Sweep)
    };
    let e = Engine::new(&Coast, cfg).unwrap();
    let ctl = Control::default();
    let rays = [Launch::new(0., 12.), Launch::new(180., 12.)];
    let s = e.survey(&tx, &rays, &ctl).unwrap();
    let hits = e.context(&ctl).tables.hits();
    let t = e.survey(&tx, &rays, &ctl).unwrap();
    assert!(e.context(&ctl).tables.hits() >= hits + 4);
    let a = &s.traces[0].hits[1];
    let b = &t.traces[1].hits[1];
    assert!((a.surface_km - b.surface_km).abs() < 1e-5);
    assert!((a.ground_db - b.ground_db).abs() > 0.01);
    assert!(a.at.lat > 0. && b.at.lat < 0.);
}

#[test]
fn plots_fits_and_control() {
    let env = Chapman::default();
    let tx = Station::at(Geo::new(40., -75.));
    let at = tx.at.destination(90., 1700.);
    for geometry in [Geometry::Section, Geometry::Sweep, Geometry::Volume] {
        let e = Engine::new(&env, settings(geometry)).unwrap();
        let ctl = Control::default();
        let arrivals = e.connect(&tx, at, search(), &ctl).unwrap();
        assert!(arrivals.paths.len() >= 2, "{geometry:?}");
        assert!(arrivals.paths.iter().all(|a| a.miss_km <= 0.5
            && !a.hit.approximate
            && !a.hit.substituted
            && a.hit.legs[0].path.len() > 2));
        if geometry == Geometry::Volume {
            for mode in [Mode::O, Mode::X] {
                assert!(arrivals.paths.iter().any(|p| p.hit.history == [mode]));
            }
        } else {
            assert!(arrivals
                .paths
                .iter()
                .all(|p| p.hit.history == [Mode::Scalar]));
        }
        let reports = [Network::Wspr, Network::Rbn, Network::Psk].map(|network| Report {
            network,
            utc: 0,
            tx: tx.clone(),
            rx: Station::at(at),
            khz: 14000.,
            power_dbm: Some(30.),
            snr_db: Some(-15.),
            count: 1,
            uncertainty_km: 1.,
        });
        let fits = e
            .fit_batch(&reports, &Service::default(), search(), &Control::default())
            .unwrap();
        assert_eq!(fits.len(), reports.len());
        for (i, f) in fits.iter().enumerate() {
            let a = &f.alternatives[0];
            assert!(a.required_w.is_finite() && a.cost.is_finite());
            assert_eq!(a.snr_residual_db.is_some(), i == 0);
        }
        let ctl = Control::default();
        ctl.cancel();
        assert!(
            e.survey(&tx, &[Launch::new(90., 10.)], &ctl)
                .unwrap()
                .cancelled
        );
    }
}

#[test]
fn maps_progress_replay_and_unsupported_device_fall_back() {
    let medium = Chapman::default();
    let tx = Station::at(Geo::new(40., -75.));
    let seen = Arc::new(AtomicUsize::new(0));
    let count = seen.clone();
    let progress = Control::default().on_progress(move |_| {
        count.fetch_add(1, Ordering::Relaxed);
    });
    for geometry in [Geometry::Sweep, Geometry::Volume] {
        let env = Environment::builder(&medium)
            .collisions(
                Source::new(Provider::Other, "collision model", 0),
                CollisionPolicy::Required,
                |_, _| Some(200.),
            )
            .build()
            .unwrap();
        let e = Engine::new(&env, settings(geometry))
            .unwrap()
            .with_acceleration(Backend::Auto)
            .with_gpu_threshold(1);
        let survey = e
            .survey(&tx, &grid().launches().unwrap(), &progress)
            .unwrap();
        assert_eq!(e.acceleration_stats().gpu_legs, 0);
        assert!(e.acceleration_stats().cpu_legs > 0);
        assert!(survey
            .traces
            .iter()
            .flat_map(|t| &t.hits)
            .all(|h| !h.empirical && h.absorption_db > 0.));
        let raster = e
            .deposit(&tx, &Service::default(), &grid(), &survey.traces, &progress)
            .unwrap();
        assert!(raster.cells.iter().flatten().count() > 8);
    }
    assert!(seen.load(Ordering::Relaxed) > 0);
}
#[test]
fn individual_modes_conserve_power_and_select_the_same_ray() {
    let medium = Chapman::default();
    let tx = Station::at(Geo::new(40., -75.));
    let sample = |e: &Engine<'_>| {
        e.survey(&tx, &[Launch::new(90., 12.)], &Control::default())
            .unwrap()
            .traces
            .remove(0)
    };
    let engine = || Engine::new(&medium, settings(Geometry::Volume)).unwrap();
    let pair = sample(&engine());
    assert_eq!(pair.hits.len(), 2);
    for mode in [Mode::O, Mode::X, Mode::Scalar] {
        let t = sample(&engine().with_k_mode(mode).unwrap());
        assert_eq!(t.hits.len(), 1);
        let h = &t.hits[0];
        assert_eq!(h.history, [mode]);
        assert_eq!(h.weight, 1.);
        if mode != Mode::Scalar {
            let other = pair.hits.iter().find(|a| a.history == [mode]).unwrap();
            assert_eq!(other.weight, 0.5);
            assert_eq!(other.at, h.at);
        } else {
            let section = sample(&Engine::new(&medium, settings(Geometry::Section)).unwrap());
            assert!(h.at.distance(section.hits[0].at) < 0.1);
        }
    }
    assert!(matches!(
        Engine::new(&medium, settings(Geometry::Section))
            .unwrap()
            .with_k_mode(Mode::O),
        Err(Error::Unsupported)
    ));
}

#[test]
fn adaptive_survey_and_receiver_fit_on_cpu_or_device() {
    let medium = Chapman::default();
    let tx = Station::at(Geo::new(40., -75.));
    let engine = Engine::new(&medium, settings(Geometry::Volume))
        .unwrap()
        .with_acceleration(Backend::Auto)
        .with_gpu_threshold(1);
    let survey = engine
        .survey_adaptive(
            &tx,
            &grid(),
            &Adaptive {
                max_rounds: 1,
                max_extra: 48,
                ..Default::default()
            },
            &Control::default(),
        )
        .unwrap();
    assert!(survey.added() > 0);
    let raster = survey
        .deposit(&engine, &tx, &Service::default(), &Control::default())
        .unwrap();
    assert!(raster.cells.iter().flatten().count() > 8);
    let target = tx.at.destination(90., 1700.);
    let set = engine
        .connect(&tx, target, search(), &Control::default())
        .unwrap();
    for mode in [Mode::O, Mode::X] {
        assert!(set.paths.iter().any(|p| p.hit.history == [mode]));
    }
    assert!(set
        .paths
        .iter()
        .all(|p| !p.hit.approximate && p.miss_km <= 0.5));
    assert!(engine.acceleration_stats().cpu_legs > 0);
    let engine = engine.with_k_mode(Mode::Scalar).unwrap();
    let ctl = Control::default();
    let probes = (1..=40)
        .map(|el| Launch::new(75., el as f64))
        .collect::<Vec<_>>();
    let reduced = engine.survey(&tx, &probes, &ctl).unwrap();
    assert!(reduced
        .traces
        .iter()
        .flat_map(|t| &t.hits)
        .all(|h| h.history == [Mode::Scalar]));
}

#[cfg(any(feature = "wgpu", feature = "cubecl"))]
#[test]
#[ignore = "requires a real compute adapter"]
fn gpu_refinement_and_volume_homing_use_real_dispatches() {
    let m = Chapman::default();
    let tx = Station::at(Geo::new(40., -75.));
    let e = Engine::new(&m, settings(Geometry::Volume))
        .unwrap()
        .with_acceleration(Backend::Auto)
        .with_gpu_threshold(1);
    let a = e
        .survey_adaptive(
            &tx,
            &grid(),
            &Adaptive {
                max_rounds: 1,
                max_extra: 48,
                ..Default::default()
            },
            &Control::default(),
        )
        .unwrap();
    assert!(a.added() > 0);
    let stats = e.acceleration_stats();
    assert!(stats.cubecl_batches + stats.wgpu_batches >= 4, "{stats:?}");
    assert!(a.traces()[grid().launches().unwrap().len()..]
        .iter()
        .flat_map(|t| &t.hits)
        .any(|p| p.approximate));
    let at = tx.at.destination(90., 1700.);
    let set = e.connect(&tx, at, search(), &Control::default()).unwrap();
    assert!(e.acceleration_stats().homing_launches >= 91);
    assert!(
        set.paths.len() >= 2
            && set
                .paths
                .iter()
                .all(|p| !p.hit.approximate && p.miss_km <= 0.5)
    );
}
