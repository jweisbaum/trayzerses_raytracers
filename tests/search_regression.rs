//! Regressions for endpoint search against the scalar Chapman fixture.
use hf_raytracers::*;

#[test]
fn near_and_far_fold_phase_and_cell_power() {
    let env = Chapman::default();
    let tx = Station::at(Geo::new(0., 175.));
    let engine = Engine::new(
        &env,
        Settings {
            method: Method::J,
            max_hops: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let search = Search {
        long_path: false,
        ..Default::default()
    };
    // Reference outputs from the original 16-step ternary bracketing.
    for (km, phase, offset, mean) in [
        (
            1157.56717837,
            [1267.562041224, 1267.550301637],
            1.902804423,
            -77.504477819,
        ),
        (
            1238.18115646,
            [1341.029700926, 1337.789183994],
            82.516796772,
            -84.726860005,
        ),
    ] {
        let rx = Station::at(tx.at.destination(90., km));
        let results = engine
            .diffraction(
                &tx,
                &rx,
                &Service::default(),
                1.,
                search,
                &Control::default(),
            )
            .unwrap();
        assert_eq!(results.len(), 1);
        let pair = &results[0];
        assert!((pair.reference_offset_km - offset).abs() < 0.002);
        assert!((pair.mean_dbm1 - mean).abs() < 0.02);
        for (ray, target) in [&pair.lower, &pair.upper].into_iter().zip(phase) {
            assert!(ray.miss_km <= 0.0002);
            assert!((ray.hit.phase_km - target).abs() < 0.0005);
            assert!(ray.hit.legs.iter().all(|leg| leg.path.len() >= 2));
        }
    }
}

#[test]
fn top_three_are_stable_with_or_without_plot_coordinates() {
    let env = Chapman::default();
    let tx = Station::at(Geo::new(0., 175.));
    let mut rx = Station::at(tx.at.destination(90., 3543.1782422));
    rx.noise_figure_db = Some(18.);
    let report = Report {
        network: Network::Wspr,
        utc: 0,
        tx,
        rx,
        khz: 14000.,
        power_dbm: Some(30.),
        snr_db: Some(-15.),
        count: 1,
        uncertainty_km: 1.,
    };
    let options = Search {
        long_path: false,
        ..Default::default()
    };
    let ctl = Control::default();
    let service = Service {
        watts: 1.,
        remote: Some(report.rx.clone()),
        ..Default::default()
    };
    let fit = |paths| {
        let e = Engine::new(
            &env,
            Settings {
                method: Method::F,
                geometry: Geometry::Volume,
                paths,
                ..Default::default()
            },
        )
        .unwrap();
        e.fit(&report, &service, options, &ctl).unwrap()
    };
    let compact = fit(false);
    let detailed = fit(true);
    assert_eq!(compact.alternatives.len(), 3);
    assert_eq!(detailed.alternatives.len(), 3);
    assert!(compact
        .alternatives
        .windows(2)
        .all(|w| w[0].cost <= w[1].cost));
    for (a, b) in compact.alternatives.iter().zip(detailed.alternatives) {
        let (x, y) = (&a.connection.hit, &b.connection.hit);
        assert_eq!(x.launch, y.launch);
        assert_eq!(x.history, y.history);
        assert_eq!(a.cost, b.cost);
        assert_eq!(x.phase_km, y.phase_km);
        assert!(x.legs.iter().all(|leg| leg.path.is_empty()));
        assert!(y.legs.iter().all(|leg| leg.path.len() >= 2));
        assert_eq!(
            a.snr_residual_db,
            Some(x.score(&report.tx, &service, 14.).unwrap().snr_db + 15.)
        );
    }
}
