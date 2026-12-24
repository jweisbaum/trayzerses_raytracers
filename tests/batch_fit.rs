//! End-to-end report search and per-link scoring on a synthetic Chapman layer.
use hf_raytracers::*;
use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

fn engine(m: &dyn Medium, method: Method) -> Engine<'_> {
    Engine::new(
        m,
        Settings {
            method,
            max_hops: 1,
            ..Default::default()
        },
    )
    .unwrap()
}

fn search() -> Search {
    Search {
        long_path: false,
        ..Default::default()
    }
}

fn report() -> Report {
    let tx = Station::at(Geo::new(0., 175.));
    let rx = Station::at(tx.at.destination(90., 1238.18115646));
    Report {
        network: Network::Wspr,
        utc: 120,
        tx,
        rx,
        khz: 14000.,
        power_dbm: Some(30.),
        snr_db: Some(-15.),
        count: 1,
        uncertainty_km: 1.,
    }
}

#[test]
fn interleaved_transmitters_epochs_and_antennas_match_independent_fits() {
    let m = Chapman::default();
    let e = engine(&m, Method::C);
    let svc = Service::default();
    let base = report();
    let mut reports = vec![base.clone(); 10];
    reports[1].utc += 120;
    reports[1].network = Network::Rbn;
    reports[2].tx.antenna = Some(Arc::new(
        Pattern::new(14., 0, vec![6.; 360 * 91], None).unwrap(),
    ));
    reports[2].rx.antenna = Some(Arc::new(
        Pattern::new(14., 0, vec![4.; 360 * 91], None).unwrap(),
    ));
    reports[2].rx.noise_figure_db = Some(svc.noise_figure_db + 3.);
    reports[2].power_dbm = Some(20.);
    reports[3].tx.height_m = 300.;
    reports[4].tx.horizon = Some(Arc::new([90.; 360]));
    reports[5].tx.at = Geo::new(-10., -55.);
    reports[5].rx.at = reports[5].tx.at.destination(10., 1320.);
    reports[5].network = Network::Psk;
    reports[6].count = 5;
    reports[7].rx.at = base.tx.at.destination(120., 1500.);
    reports[8].rx.horizon = Some(Arc::new([90.; 360]));
    reports[9].power_dbm = Some(30. + 10. * 1500_f64.log10());

    let events = Arc::new(Mutex::new(Vec::new()));
    let seen = events.clone();
    let ctl = Control::default().on_progress(move |p| seen.lock().unwrap().push(p));
    let batch = e.fit_batch(&reports, &svc, search(), &ctl).unwrap();
    assert_eq!(batch.len(), reports.len());
    for (r, got) in reports.iter().zip(&batch) {
        let expected = e.fit(r, &svc, search(), &Control::default()).unwrap();
        assert_eq!(got.utc, r.utc);
        assert_eq!(got.provenance, expected.provenance);
        assert_eq!(got.aggregate, expected.aggregate);
        assert_eq!(got.ambiguous, expected.ambiguous);
        assert_eq!(got.limited, expected.limited);
        assert_eq!(got.alternatives.len(), expected.alternatives.len());
        for (a, b) in got.alternatives.iter().zip(expected.alternatives) {
            assert_eq!(a.connection.hit.launch, b.connection.hit.launch);
            assert_eq!(a.connection.hit.history, b.connection.hit.history);
            assert_eq!(a.cost, b.cost);
            assert_eq!(a.required_w, b.required_w);
            assert_eq!(a.snr_residual_db, b.snr_residual_db);
        }
    }
    assert!(batch[4].alternatives.is_empty() && batch[8].alternatives.is_empty());
    assert!(batch[6].aggregate);
    for i in [1, 5, 6] {
        assert!(batch[i].alternatives[0].snr_residual_db.is_none());
    }
    assert_eq!(batch[0].alternatives.len(), 2);
    for a in &batch[0].alternatives {
        let b = batch[2]
            .alternatives
            .iter()
            .find(|b| b.connection.hit.launch == a.connection.hit.launch)
            .unwrap();
        // 10 dB of extra antenna gain, 3 dB more noise, 10 dB less power.
        assert!((b.snr_residual_db.unwrap() - a.snr_residual_db.unwrap() + 3.).abs() < 1e-9);
        assert!((10. * (b.required_w / a.required_w).log10() + 7.).abs() < 1e-9);
    }
    let log = events.lock().unwrap();
    assert_eq!(log.iter().filter(|p| p.stage == Stage::Complete).count(), 1);
    let last = log.last().unwrap();
    assert_eq!(
        (last.stage, last.done, last.total),
        (Stage::Complete, reports.len(), reports.len())
    );
    let scored: Vec<_> = log.iter().filter(|p| p.stage == Stage::Fit).collect();
    assert_eq!(scored.last().unwrap().done, reports.len());
    assert!(scored.iter().all(|p| p.total == reports.len()));
    assert!(scored.windows(2).all(|p| p[0].done < p[1].done));
}

// Count actual propagation work without relying on elapsed time or a GPU.
#[derive(Default)]
struct Counted(AtomicUsize);

impl Medium for Counted {
    fn ne(&self, p: Vec3) -> f64 {
        self.0.fetch_add(1, Ordering::Relaxed);
        Chapman::default().ne(p)
    }
}

#[test]
fn reuse_is_limited_to_identical_sites_heights_and_epochs() {
    let m = Counted::default();
    let e = engine(&m, Method::C);
    let mut r = report();
    let run = |reports: &[Report]| {
        m.0.store(0, Ordering::Relaxed);
        e.fit_batch(reports, &Service::default(), search(), &Control::default())
            .unwrap();
        m.0.load(Ordering::Relaxed)
    };
    let once = run(std::slice::from_ref(&r));
    assert!(once > 0);
    r.tx.at.lat = -0.;
    r.rx.noise_figure_db = Some(8.);
    assert_eq!(run(&[report(), r.clone()]), once);
    r.utc += 1;
    assert!(run(&[report(), r.clone()]) > once);
    r.utc -= 1;
    r.tx.height_m = 5.;
    assert!(run(&[report(), r]) > once);
}

#[test]
fn validates_every_report_before_starting_propagation() {
    let m = Counted::default();
    let e = engine(&m, Method::C);
    let svc = Service::default();
    let ctl = Control::default();
    let run = |r: &[Report]| e.fit_batch(r, &svc, search(), &ctl);
    assert!(run(&[]).unwrap().is_empty());
    let mut bad = vec![report(); 9];
    bad[0].khz = 7000.;
    bad[1].count = 0;
    bad[2].tx.orientation_deg = f64::NAN;
    bad[3].rx.at = bad[3].tx.at;
    bad[4].power_dbm = Some(62.);
    bad[5].snr_db = Some(f64::NEG_INFINITY);
    bad[6].uncertainty_km = 0.;
    bad[7].tx.antenna = Some(Arc::new(
        Pattern::new(7., 0, vec![0.; 360 * 91], None).unwrap(),
    ));
    bad[8].rx.noise_figure_db = Some(f64::NAN);
    for r in bad {
        assert!(matches!(run(&[report(), r]), Err(Error::Invalid(_))));
    }
    let bad_options = Search {
        max_seeds: 0,
        ..search()
    };
    assert!(matches!(
        e.fit_batch(&[report()], &svc, bad_options, &ctl),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        engine(&m, Method::J).fit_batch(&[report()], &svc, search(), &ctl),
        Err(Error::Unsupported)
    ));
    assert_eq!(m.0.load(Ordering::Relaxed), 0);
}

#[test]
fn deadlines_and_mid_batch_cancellation_emit_one_terminal_event() {
    let m = Chapman::default();
    let e = engine(&m, Method::C);
    let svc = Service::default();
    let mut second = report();
    second.utc += 120;
    for expired in [false, true] {
        let ctl = if expired {
            Control::default().with_timeout(Duration::ZERO)
        } else {
            Control::default()
        };
        let stop = ctl.clone();
        let log = Arc::new(Mutex::new(Vec::new()));
        let seen = log.clone();
        let ctl = ctl.on_progress(move |p| {
            if p.stage == Stage::Fit && p.done == 1 {
                stop.cancel();
            }
            if matches!(p.stage, Stage::Complete | Stage::Cancelled) {
                seen.lock().unwrap().push((p.stage, p.done, p.total));
            }
        });
        assert!(matches!(
            e.fit_batch(&[report(), second.clone()], &svc, search(), &ctl),
            Err(Error::Cancelled)
        ));
        assert_eq!(
            *log.lock().unwrap(),
            vec![(Stage::Cancelled, usize::from(!expired), 2)]
        );
    }
}

#[cfg(any(feature = "cubecl", feature = "wgpu"))]
#[test]
#[ignore = "requires a physical GPU"]
fn mixed_precision_batch_rechecks_each_link_on_host() {
    let m = Chapman::default();
    let e = engine(&m, Method::C)
        .with_acceleration(Backend::Auto)
        .with_gpu_threshold(1);
    let mut reports = vec![report(); 8];
    for (i, r) in reports.iter_mut().enumerate() {
        r.rx.at =
            r.tx.at
                .destination(90. + i as f64 * 3., 1238. + i as f64 * 20.);
        r.rx.noise_figure_db = Some(20. + i as f64);
    }
    let svc = Service::default();
    let fits = e
        .fit_batch(&reports, &svc, search(), &Control::default())
        .unwrap();
    let stats = e.acceleration_stats();
    assert!(stats.cubecl_batches + stats.wgpu_batches > 0, "{stats:?}");
    for (r, fit) in reports.iter().zip(fits) {
        assert!(!fit.alternatives.is_empty());
        for a in fit.alternatives {
            let hit = &a.connection.hit;
            assert!(hit.at.distance(r.rx.at) <= search().miss_km);
            let dbm = hit.dbm1(&r.tx, Some(&r.rx), 14.).unwrap();
            let scored = Service {
                watts: 1.,
                ..svc.clone()
            }
            .reading(dbm, 14., r.rx.noise_figure_db);
            assert_eq!(a.snr_residual_db, Some(scored.snr_db + 15.));
        }
    }
}
