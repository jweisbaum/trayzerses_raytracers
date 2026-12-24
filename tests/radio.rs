use hf_raytracers::*;
use std::sync::{Arc, Mutex};
#[test]
fn raster_rescore_reciprocity_and_missing_support() {
    let c = Control::default();
    let m = Chapman::default();
    let e = Engine::new(
        &m,
        Settings {
            method: Method::G,
            geometry: Geometry::Sweep,
            max_hops: 1,
            paths: false,
            ..Default::default()
        },
    )
    .unwrap();
    let g = Grid {
        bearings: 12,
        columns: 24,
        elevations: vec![
            3., 6., 9., 12., 15., 18., 21., 24., 26., 27., 28., 29., 30., 31.,
        ],
        ranges: 100,
        radius_km: 4000.,
    };
    let mut tx = Station::at(Geo::new(2., 179.));
    let jobs = e.survey(&tx, &g.launches().unwrap(), &c).unwrap();
    let mut svc = Service::default();
    let a = e.deposit(&tx, &svc, &g, &jobs.traces, &c).unwrap();
    assert!(!a.incomplete);
    for col in 0..g.columns {
        assert!(a.at(col, 3).is_none());
        assert!(a.at(col, 46).is_some());
        assert_eq!(a.at(col, 46).unwrap().paths, 1);
    }
    svc.watts = 0.;
    let z = e.deposit(&tx, &svc, &g, &jobs.traces, &c).unwrap();
    let quiet = &z.at(0, 46).unwrap().reading;
    assert!(quiet.dbm.is_infinite() && !quiet.receivable);
    assert_eq!(quiet.required_w, a.at(0, 46).unwrap().reading.required_w);
    svc.watts = 50.;
    svc.direction = Direction::Inbound;
    tx.noise_figure_db = Some(40.);
    let b = e.deposit(&tx, &svc, &g, &jobs.traces, &c).unwrap();
    assert!(
        (a.at(0, 46).unwrap().reading.snr_db - b.at(0, 46).unwrap().reading.snr_db - 13.0102999566)
            .abs()
            < 1e-6
    );
    let p = ensemble(
        &[
            Scenario {
                raster: &a,
                weight: 0.5,
                closed: None,
            },
            Scenario {
                raster: &z,
                weight: 0.5,
                closed: None,
            },
        ],
        0.9,
    )
    .unwrap();
    assert_eq!(p[0].upper, 1.);
    assert_eq!(p[0].lower, 0.);
    assert_eq!(p[46].lower, 0.5 * a.at(0, 46).unwrap().reading.reliability);
    assert!(ensemble(
        &[
            Scenario {
                raster: &b,
                weight: 1.,
                closed: None
            },
            Scenario {
                raster: &a,
                weight: 1.,
                closed: None
            }
        ],
        0.5
    )
    .is_err());
    tx.horizon = Some(Arc::new([50.; 360]));
    assert!(e
        .deposit(&tx, &svc, &g, &jobs.traces, &c)
        .unwrap()
        .cells
        .iter()
        .all(Option::is_none));
    let mut data = vec![];
    a.csv(&mut data).unwrap();
    let text = String::from_utf8(data).unwrap();
    assert_eq!(text.lines().count(), g.columns * g.ranges + 1);
    assert!(text.lines().all(|s| s.split(',').count() == 16));
}
#[test]
fn progress_and_limits() {
    let m = Chapman::default();
    let bad = |mhz| {
        Engine::new(
            &m,
            Settings {
                mhz,
                ..Default::default()
            },
        )
    };
    assert!(matches!(bad(0.), Err(Error::NoCarrier)));
    assert!(bad(70.).is_ok());
    assert!(bad(f64::NAN).is_err());
    assert!(bad(70.001).is_err());
    let events = Arc::new(Mutex::new(Vec::new()));
    let collect = events.clone();
    let c = Control::default().on_progress(move |p| collect.lock().unwrap().push(p.stage));
    let e = bad(14.).unwrap();
    c.cancel();
    let r = e
        .survey(&Station::default(), &[Launch::new(0., 45.)], &c)
        .unwrap();
    assert!(r.cancelled && r.traces[0].stops == [Stop::Cancelled]);
    assert_eq!(events.lock().unwrap().last(), Some(&Stage::Cancelled));
    let high = Service {
        watts: 1500.01,
        ..Service::default()
    };
    let g = Grid::default();
    assert!(e.map(&Station::default(), &high, &g, &c).is_err());
    let v = Service {
        watts: 1500.,
        ..Service::default()
    }
    .reading(-116., 14., None);
    assert!(v.required_w.is_finite());
}
#[test]
fn pattern_polarization_energy_and_orientation() {
    let mut gain = vec![0.; 360 * 91];
    gain[20 * 360 + 90] = 7.;
    let a = Pattern::new(14., 0, gain, None).unwrap();
    let tx = Station {
        antenna: Some(Arc::new(a)),
        orientation_deg: 120.,
        ..Default::default()
    };
    assert_eq!(tx.gain(Launch::new(30., 20.), None), Some(7.));
    let m = Chapman::default();
    let e = Engine::new(
        &m,
        Settings {
            method: Method::I,
            max_hops: 2,
            branch_floor: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    let v = e
        .survey(&tx, &[Launch::new(90., 12.)], &Control::default())
        .unwrap();
    let hits = &v.traces[0].hits;
    for mode in [Mode::O, Mode::X] {
        let kept = hits
            .iter()
            .filter(|h| h.hops == 2 && h.history[0] == mode)
            .map(|h| 10f64.powf(-h.ground_db / 10.))
            .sum::<f64>();
        assert!(kept > 0. && kept <= 1. + 1e-10)
    }
    let h = hits
        .iter()
        .filter(|h| h.hops == 1)
        .map(|h| h.weight)
        .sum::<f64>();
    assert_eq!(h, 1.);
}
#[test]
fn fit_uses_only_available_evidence() {
    let m = Chapman::default();
    let e = Engine::new(
        &m,
        Settings {
            max_hops: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let tx = Station::default();
    let rx = Station::at(tx.at.destination(90., 1238.18115646));
    let mut r = Report {
        network: Network::Wspr,
        utc: 0,
        tx,
        rx,
        khz: 14000.,
        power_dbm: Some(30.),
        snr_db: Some(-12.),
        count: 1,
        uncertainty_km: 1.,
    };
    let fit = |r: &Report| {
        e.fit(
            r,
            &Service::default(),
            Search {
                long_path: false,
                ..Default::default()
            },
            &Control::default(),
        )
        .unwrap()
    };
    let f = fit(&r);
    assert_eq!(f.alternatives.len(), 2);
    assert!(f.alternatives[0].snr_residual_db.is_some());
    r.count = 2;
    assert!(fit(&r).alternatives[0].snr_residual_db.is_none());
    for source in [Network::Psk, Network::Rbn] {
        r.network = source;
        r.count = 1;
        r.power_dbm = None;
        assert!(fit(&r).alternatives[0].snr_residual_db.is_none())
    }
}

#[test]
fn survey_replay_checks_physics_and_origin() {
    let model = Chapman::default();
    let c = Control::default();
    let make = |mhz| {
        Engine::new(
            &model,
            Settings {
                method: Method::G,
                geometry: Geometry::Sweep,
                mhz,
                max_hops: 1,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let e = make(14.);
    let mut tx = Station::at(Geo::new(0., 0.));
    let mut svc = Service::default();
    let g = Grid {
        bearings: 4,
        columns: 4,
        ranges: 8,
        elevations: vec![5., 15.],
        ..Default::default()
    };
    let s = e.survey(&tx, &g.launches().unwrap(), &c).unwrap();
    let t = &s.traces;
    assert!(make(7.).deposit(&tx, &svc, &g, t, &c).is_err());
    tx.orientation_deg = 50.;
    assert!(e.deposit(&tx, &svc, &g, t, &c).is_ok());
    tx.height_m = 100.;
    assert!(e.deposit(&tx, &svc, &g, t, &c).is_err());
    tx.height_m = 0.;
    tx.at = Geo::new(1., 0.);
    assert!(e.deposit(&tx, &svc, &g, t, &c).is_err());
    svc.watts = 1501.;
    assert!(t[0].hits[0].score(&tx, &svc, 14.).is_none());
}
