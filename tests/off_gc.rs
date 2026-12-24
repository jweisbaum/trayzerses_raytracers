//! Integration checks for endpoint geometry, policy, and radio selection.
use hf_raytracers::*;
use std::sync::Arc;

struct Tilt(f64);
impl Medium for Tilt {
    fn ne(&self, p: Vec3) -> f64 {
        Chapman::default().ne(p) * (1. + self.0 * p.unit().2).max(0.1)
    }
}

fn link() -> (Station, Station) {
    let tx = Station::at(Geo::new(0., 175.));
    let rx = Station::at(tx.at.destination(90., 1500.));
    (tx, rx)
}

fn volume(field: &dyn Medium, method: Method, paths: bool) -> Engine<'_> {
    Engine::new(
        field,
        Settings {
            method,
            geometry: Geometry::Volume,
            max_hops: 1,
            paths,
            ..Default::default()
        },
    )
    .unwrap()
}

fn search(policy: PathPolicy) -> Search {
    Search {
        step_deg: 3.,
        long_path: false,
        off_gc: OffGreatCircle {
            policy,
            initial_span_deg: 12.,
            max_span_deg: 12.,
            max_extra: 50,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn transverse_gradient_all_methods() {
    let (tx, rx) = link();

    for method in Method::ALL {
        let e = volume(&Tilt(8.), method, false);
        let solutions = e
            .connect_station(
                &tx,
                &rx,
                search(PathPolicy::OffGreatCircleOnly),
                &Control::default(),
            )
            .unwrap();
        assert!(
            solutions.best().is_some(),
            "no off-axis solution for {method:?}"
        );
        if matches!(method, Method::D | Method::I | Method::K) {
            for mode in [Mode::O, Mode::X] {
                assert!(
                    solutions.paths.iter().any(|p| p.hit.history == [mode]),
                    "missing {mode:?} for {method:?}"
                );
            }
        }
        for p in &solutions.paths {
            assert_eq!(p.deviation.class, PathClass::OffGreatCircle);
            assert!(p.deviation.peak_km.unwrap().abs() >= 5.);
            assert!(p.hit.legs.iter().all(|l| l.path.is_empty()));
            assert!(p.miss_km <= 0.5);
            assert_eq!(p.deviation.hops.len(), p.hit.hops);
            if method == Method::G {
                assert!(p.hit.substituted);
            }
            if matches!(method, Method::E | Method::J) {
                assert!(p.hit.spreading_km.is_some());
            }
        }
    }
}

struct Lens;
impl Medium for Lens {
    fn ne(&self, p: Vec3) -> f64 {
        Chapman {
            hm_km: 300. - 25. * (1. - (-0.5 * (p.2 / 60.).powi(2)).exp()),
            ..Default::default()
        }
        .ne(p)
    }
}

#[test]
fn strongest_and_combined_are_distinct_and_policy_is_strict() {
    let (tx, mut rx) = link();
    // Favor arrivals looking away from the reference bearing.
    let gain = (0..360 * 91)
        .map(|i| {
            if (85..=95).contains(&(i % 360)) {
                -30.
            } else {
                0.
            }
        })
        .collect();
    rx.antenna = Some(Arc::new(Pattern::new(14., 0, gain, None).unwrap()));
    let e = volume(&Lens, Method::C, false);
    let ctl = Control::default();
    let run = |policy| e.connect_station(&tx, &rx, search(policy), &ctl).unwrap();
    let auto = run(PathPolicy::Automatic);
    let off = run(PathPolicy::OffGreatCircleOnly);
    let on = run(PathPolicy::GreatCircleOnly);
    let mut centered = rx.clone();
    centered.orientation_deg = 8.;
    centered.antenna = Some(Arc::new(
        Pattern::new(
            14.,
            0,
            (0..360 * 91)
                .map(|i| {
                    if (97..=99).contains(&(i % 360)) {
                        0.
                    } else {
                        -30.
                    }
                })
                .collect(),
            None,
        )
        .unwrap(),
    ));
    let batch = e
        .connect_stations(
            &tx,
            &[rx.clone(), centered],
            search(PathPolicy::Automatic),
            &ctl,
        )
        .unwrap();
    assert_eq!(
        batch[0].best().unwrap().deviation.class,
        PathClass::OffGreatCircle
    );
    assert_eq!(
        batch[1].best().unwrap().deviation.class,
        PathClass::GreatCircle
    );
    assert_eq!(auto.paths.len(), on.paths.len() + off.paths.len());
    assert!(!on.paths.is_empty() && !off.paths.is_empty());
    assert!(on
        .paths
        .iter()
        .all(|p| p.deviation.class == PathClass::GreatCircle));
    assert!(off
        .paths
        .iter()
        .all(|p| p.deviation.class == PathClass::OffGreatCircle));
    assert_eq!(
        auto.best().unwrap().deviation.class,
        PathClass::OffGreatCircle
    );
    let service = Service {
        remote: Some(rx.clone()),
        ..Default::default()
    };
    let budget = |s: &Connections| s.link_budget(&tx, &service, 14.).unwrap().unwrap();
    let b = budget(&auto);
    assert_eq!(auto.best, Some(b.best_index));
    assert!(b.combined.snr_db > b.strongest.snr_db);
    assert!((b.strongest.snr_db - budget(&off).strongest.snr_db).abs() < 1e-6);
    assert!(b.advantage_db.unwrap() > 10.);
    assert!(b.extra_delay_ms.unwrap().is_finite());
    assert!(budget(&off).extra_delay_ms.is_none());
    assert!(budget(&on).combined.snr_db < b.combined.snr_db);
}

#[test]
fn reversing_the_gradient_mirrors_the_path_with_or_without_plot_storage() {
    let (tx, rx) = link();
    let run = |sign: f64, paths: bool| {
        volume(&Tilt(sign * 8.), Method::C, paths)
            .connect(
                &tx,
                rx.at,
                search(PathPolicy::Automatic),
                &Control::default(),
            )
            .unwrap()
    };
    let positive = run(1., true);
    let negative = run(-1., true);
    let compact = run(1., false);
    let low = |paths: &Connections| {
        paths
            .paths
            .iter()
            .min_by(|a, b| a.hit.launch.el_deg.total_cmp(&b.hit.launch.el_deg))
            .unwrap()
            .clone()
    };
    let p = low(&positive);
    let n = low(&negative);
    let c = low(&compact);
    let a = p.deviation.peak_km.unwrap();
    assert!(a > 5. && (a + n.deviation.peak_km.unwrap()).abs() < 0.1);
    assert!(p.deviation.tx_offset_deg.unwrap() < 0.);
    assert!(p.deviation.rx_offset_deg.unwrap() > 0.);
    assert!((a - c.deviation.peak_km.unwrap()).abs() < 1e-6);
    assert!(!p.hit.legs[0].path.is_empty() && c.hit.legs[0].path.is_empty());
    let mut small = search(PathPolicy::OffGreatCircleOnly);
    small.off_gc.initial_span_deg = 0.2;
    small.off_gc.max_span_deg = 0.2;
    assert!(volume(&Tilt(8.), Method::C, false)
        .connect(&tx, rx.at, small, &Control::default())
        .unwrap()
        .paths
        .is_empty());
}

#[test]
fn no_eligible_paths_and_invalid_settings() {
    let (tx, rx) = link();
    let m = Chapman::default();
    let ctl = Control::default();
    for geometry in [Geometry::Volume, Geometry::Section, Geometry::Sweep] {
        let e = Engine::new(
            &m,
            Settings {
                geometry,
                max_hops: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let s = search(PathPolicy::OffGreatCircleOnly);
        let none = e.connect_station(&tx, &rx, s, &ctl).unwrap();
        assert!(none.best().is_none() && none.paths.is_empty());
        assert!(none
            .link_budget(&tx, &Service::default(), 14.)
            .unwrap()
            .is_none());
        let gc = e
            .connect(&tx, rx.at, search(PathPolicy::Automatic), &ctl)
            .unwrap();
        assert_eq!(gc.best().unwrap().deviation.class, PathClass::GreatCircle);
    }
    let e = volume(&m, Method::C, false);
    let defaults = OffGreatCircle::default();
    for off_gc in [
        OffGreatCircle {
            threshold_km: 0.,
            ..defaults
        },
        OffGreatCircle {
            threshold_km: f64::NAN,
            ..defaults
        },
        OffGreatCircle {
            max_span_deg: 181.,
            ..defaults
        },
        OffGreatCircle {
            max_span_deg: 5.,
            ..defaults
        },
        OffGreatCircle {
            az_step_deg: 0.,
            ..defaults
        },
        OffGreatCircle {
            max_extra: usize::MAX,
            ..defaults
        },
    ] {
        assert!(matches!(
            e.connect_batch(
                &tx,
                &[rx.at],
                Search {
                    off_gc,
                    ..Default::default()
                },
                &ctl
            ),
            Err(Error::Invalid(_))
        ));
    }
    assert!(!PathPolicy::GreatCircleOnly.accepts(PathClass::Indeterminate));
    assert!(!PathPolicy::OffGreatCircleOnly.accepts(PathClass::Indeterminate));
}

#[test]
fn reports_filter_before_ranking_and_do_not_replace_missing_paths() {
    let (tx, rx) = link();
    let reports = [Network::Wspr, Network::Rbn, Network::Psk].map(|network| Report {
        network,
        utc: 120,
        tx: tx.clone(),
        rx: rx.clone(),
        khz: 14000.,
        power_dbm: Some(30.),
        snr_db: Some(-15.),
        count: 1,
        uncertainty_km: 1.,
    });
    let e = volume(&Lens, Method::C, false);
    let ctl = Control::default();
    for (policy, class) in [
        (PathPolicy::OffGreatCircleOnly, PathClass::OffGreatCircle),
        (PathPolicy::GreatCircleOnly, PathClass::GreatCircle),
    ] {
        let fits = e
            .fit_batch(&reports, &Service::default(), search(policy), &ctl)
            .unwrap();
        for (i, fit) in fits.iter().enumerate() {
            assert!(!fit.alternatives.is_empty());
            for candidate in &fit.alternatives {
                assert_eq!(candidate.connection.deviation.class, class);
                assert_eq!(candidate.snr_residual_db.is_some(), i == 0);
            }
        }
    }
    let mut options = search(PathPolicy::OffGreatCircleOnly);
    options.off_gc.threshold_km = 500.;
    let no_match = e
        .fit(&reports[0], &Service::default(), options, &ctl)
        .unwrap();
    assert!(no_match.alternatives.is_empty());
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a compute adapter"]
fn device_pilots_preserve_verified_displaced_arrivals() {
    let (tx, rx) = link();
    let ctl = Control::default();
    let field = Volume::prepare(
        vec![Source::new(
            Provider::Other,
            "gridded transverse gradient",
            0,
        )],
        (0..=1000).step_by(5).map(f64::from).collect(),
        (73, 8),
        DensityUnit::PerM3,
        |at, z, out| {
            for (v, &h) in out.iter_mut().zip(z) {
                *v = Tilt(8.).ne(at.ecef(h));
            }
            Ok(Anchors::default())
        },
        &ctl,
    )
    .unwrap();
    let mut reference: Option<(f64, f64)> = None;
    for backend in [Backend::Cpu, Backend::Auto] {
        let e = volume(&field, Method::C, false)
            .with_acceleration(backend)
            .with_gpu_threshold(1);
        let solutions = e
            .connect_station(&tx, &rx, search(PathPolicy::OffGreatCircleOnly), &ctl)
            .unwrap();
        let low = solutions
            .paths
            .iter()
            .min_by(|a, b| a.hit.launch.el_deg.total_cmp(&b.hit.launch.el_deg))
            .expect("missing off-axis arrival");
        let peak = low.deviation.peak_km.unwrap();
        assert!(peak >= 5. && !low.hit.approximate && low.miss_km <= 0.5);
        if let Some((el, lateral)) = reference {
            let stats = e.acceleration_stats();
            eprintln!("{backend:?}: {stats:?}");
            assert!(stats.gpu_legs > 0);
            assert!((low.hit.launch.el_deg - el).abs() < 0.01);
            assert!((peak - lateral).abs() < 0.1);
        }
        reference = Some((low.hit.launch.el_deg, peak));
    }
}
