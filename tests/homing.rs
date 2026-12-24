//! Connecting to a fixed receiver exercises pilot isolation and CPU replay.
use hf_raytracers::*;

const METHODS: [Method; 8] = [
    Method::C,
    Method::D,
    Method::E,
    Method::F,
    Method::H,
    Method::I,
    Method::J,
    Method::K,
];

fn settings(method: Method) -> Settings {
    Settings {
        method,
        max_hops: 1,
        paths: true,
        ..Default::default()
    }
}
fn search() -> Search {
    Search {
        long_path: false,
        ..Default::default()
    }
}

fn compare(actual: &Connections, expected: &Connections, target: Geo, method: Method) {
    assert!(!expected.paths.is_empty(), "{method:?}");
    assert_eq!(
        actual.paths.len(),
        expected.paths.len(),
        "{method:?} at {target:?}"
    );
    let mut free: Vec<_> = expected.paths.iter().collect();
    for p in &actual.paths {
        assert!(p.miss_km <= 0.5 && (target.distance(p.hit.at) - p.miss_km).abs() < 1e-8);
        assert!(!p.long_path);
        assert!(p.hit.legs.iter().all(|l| l.path.len() >= 2));
        let i = free
            .iter()
            .position(|q| {
                q.hit.history == p.hit.history
                    && (q.hit.launch.el_deg - p.hit.launch.el_deg).abs() < 0.01
                    && (q.hit.group_km - p.hit.group_km).abs() < 0.1
            })
            .unwrap_or_else(|| panic!("missing CPU counterpart {method:?} {:?}", p.hit.launch));
        let q = free.remove(i);
        assert_eq!(p.stationary_seed, method == Method::F);
        assert_eq!(p.hit.spreading_km.is_some(), q.hit.spreading_km.is_some());
        if matches!(method, Method::E | Method::J) {
            assert!(p.hit.spreading_km.is_some())
        }
        // H and I have their own approximations. Compare the individual
        // leg with its CPU counterpart, independently of the path flag.
        assert_eq!(p.hit.legs[0].approximate, q.hit.legs[0].approximate);
    }
}

#[test]
fn batch_reuses_bearings_and_duplicate_targets_in_order() {
    let m = Chapman::default();
    let engine = Engine::new(&m, settings(Method::C)).unwrap();
    let site = Station::at(Geo::new(0., 175.));
    let targets = [1550., 1238.18115646, 1550.].map(|d| site.at.destination(90., d));
    let sets = engine
        .connect_batch(&site, &targets, search(), &Control::default())
        .unwrap();
    let shared = engine.acceleration_stats().cpu_legs;
    assert_eq!(sets.len(), 3);
    for (&at, got) in targets.iter().zip(&sets) {
        let single = engine
            .connect(&site, at, search(), &Control::default())
            .unwrap();
        compare(got, &single, at, Method::C);
    }
    let singles = engine.acceleration_stats().cpu_legs - shared;
    assert!(shared + 90 < singles, "{shared} vs {singles}");
    assert_eq!(sets[0].paths[0].hit.launch, sets[2].paths[0].hit.launch);
    assert!(engine
        .connect_batch(&site, &[], search(), &Control::default())
        .unwrap()
        .is_empty());
    let cancel = Control::default();
    cancel.cancel();
    assert!(matches!(
        engine.connect_batch(&site, &targets, search(), &cancel),
        Err(Error::Cancelled)
    ));
    assert!(
        engine
            .connect(&site, targets[0], search(), &cancel)
            .unwrap()
            .limited
    );
    assert!(matches!(
        engine.connect_batch(&site, &[targets[0], site.at], search(), &Control::default()),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn small_batches_retain_native_solvers() {
    let m = Chapman::default();
    let tx = Station::at(Geo::new(0., 175.));
    let at = tx.at.destination(90., 1238.18115646);
    for method in METHODS {
        let cpu = Engine::new(&m, settings(method)).unwrap();
        let e = Engine::new(&m, settings(method))
            .unwrap()
            .with_acceleration(Backend::Auto)
            .with_gpu_threshold(65536);
        let a = e.connect(&tx, at, search(), &Control::default()).unwrap();
        let b = cpu.connect(&tx, at, search(), &Control::default()).unwrap();
        compare(&a, &b, at, method);
        let stats = e.acceleration_stats();
        assert_eq!(
            stats.gpu_legs + stats.cubecl_batches + stats.wgpu_batches,
            0
        );
        assert_eq!(stats.cpu_legs, cpu.acceleration_stats().cpu_legs);
    }
}

#[test]
fn a_b_g_stay_on_cpu_and_unknown_density_cannot_be_substituted() {
    struct Callback;
    impl Medium for Callback {
        fn ne(&self, q: Vec3) -> f64 {
            Chapman::default().ne(q)
        }
        fn stratified(&self) -> bool {
            true
        }
    }
    let tx = Station::at(Geo::new(0., 175.));
    let at = tx.at.destination(90., 1238.18115646);
    for method in [Method::A, Method::B, Method::G, Method::E, Method::H] {
        let field: &dyn Medium = if matches!(method, Method::A | Method::B | Method::G) {
            &Chapman::default()
        } else {
            &Callback
        };
        let e = Engine::new(field, settings(method))
            .unwrap()
            .with_acceleration(Backend::Auto)
            .with_gpu_threshold(1);
        assert!(!e
            .connect(&tx, at, search(), &Control::default())
            .unwrap()
            .paths
            .is_empty());
        let stats = e.acceleration_stats();
        assert_eq!(
            stats.cubecl_batches + stats.wgpu_batches + stats.homing_launches,
            0
        );
        assert!(stats.cpu_legs > 0);
    }
}

#[cfg(any(feature = "cubecl", feature = "wgpu"))]
fn hardware(backend: Backend) {
    let m = Chapman::default();
    let tx = Station::at(Geo::new(0., 175.));
    let targets = [1238.18115646, 1550.].map(|d| tx.at.destination(90., d));
    for method in METHODS {
        let cpu = Engine::new(&m, settings(method)).unwrap();
        let e = Engine::new(&m, settings(method))
            .unwrap()
            .with_acceleration(backend)
            .with_gpu_threshold(1);
        let sets = e
            .connect_batch(&tx, &targets, search(), &Control::default())
            .unwrap();
        let stats = e.acceleration_stats();
        eprintln!("{method:?} {stats:?}");
        assert!(stats.cpu_legs > 0);
        if method == Method::F {
            assert!(stats.fermat_batches > 0, "{stats:?}")
        } else {
            assert!(
                stats.gpu_legs > 0 && stats.homing_launches >= 91,
                "{stats:?}"
            )
        }
        if method == Method::C {
            assert!(stats.homing_proposals > 0, "{stats:?}")
        }
        assert!(stats.last_issue.is_none(), "{stats:?}");
        assert_eq!(stats.cubecl_batches > 0, backend == Backend::CubeCl);
        assert_eq!(stats.wgpu_batches > 0, backend == Backend::Wgpu);
        for (got, at) in sets.iter().zip(targets) {
            let exact = cpu.connect(&tx, at, search(), &Control::default()).unwrap();
            compare(got, &exact, at, method);
        }
        if method == Method::J {
            let rx = Station::at(tx.at.destination(90., 1157.56717837));
            let pair = e
                .diffraction(
                    &tx,
                    &rx,
                    &Service::default(),
                    1.,
                    search(),
                    &Control::default(),
                )
                .unwrap();
            assert_eq!(pair.len(), 1);
            assert!((pair[0].mean_dbm1 + 77.504477819).abs() < 0.02);
            assert!(pair[0].lower.miss_km <= 0.0002 && pair[0].upper.miss_km <= 0.0002);
        }
    }
}

#[cfg(feature = "cubecl")]
#[test]
#[ignore = "requires a real compute adapter"]
fn cubecl_homing() {
    hardware(Backend::CubeCl)
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a real compute adapter"]
fn direct_homing() {
    hardware(Backend::Wgpu)
}
#[cfg(any(feature = "cubecl", feature = "wgpu"))]
#[test]
#[ignore = "requires a real compute adapter"]
fn stationary_scans_share_a_dispatch_at_the_default_threshold() {
    let m = Chapman::default();
    let tx = Station::at(Geo::new(0., 175.));
    let targets = [1238.18115646, 1300., 1370., 1450.].map(|d| tx.at.destination(90., d));
    let cpu = Engine::new(&m, settings(Method::F)).unwrap();
    let accelerated = Engine::new(&m, settings(Method::F))
        .unwrap()
        .with_acceleration(Backend::Auto);
    let sets = accelerated
        .connect_batch(&tx, &targets, search(), &Control::default())
        .unwrap();
    let stats = accelerated.acceleration_stats();
    assert_eq!(stats.fermat_batches, 1, "{stats:?}");
    assert!(stats.cpu_legs > 0 && stats.last_issue.is_none());
    for (got, at) in sets.iter().zip(targets) {
        let reference = cpu.connect(&tx, at, search(), &Control::default()).unwrap();
        compare(got, &reference, at, Method::F);
    }
}

#[cfg(any(feature = "cubecl", feature = "wgpu"))]
#[test]
#[ignore = "requires a real compute adapter"]
fn polarized_sweep_preserves_two_hop_histories() {
    let m = Chapman::default();
    let tx = Station::at(Geo::new(40., -75.));
    let target = tx.at.destination(90., 2750.);
    let cfg = Settings {
        max_hops: 2,
        geometry: Geometry::Sweep,
        ..settings(Method::I)
    };
    let connect = |backend| {
        let engine = Engine::new(&m, cfg.clone())
            .unwrap()
            .with_acceleration(backend)
            .with_gpu_threshold(1);
        let paths = engine
            .connect(&tx, target, search(), &Control::default())
            .unwrap();
        if backend != Backend::Cpu {
            assert!(engine.acceleration_stats().gpu_legs > 0);
        }
        paths
    };
    let reference = connect(Backend::Cpu);
    assert!(reference.paths.iter().any(|p| p.hit.history.len() == 2));
    compare(&connect(Backend::Auto), &reference, target, Method::I);
}
