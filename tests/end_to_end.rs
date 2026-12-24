use hf_raytracers::*;
fn scenario() -> (Chapman, Station, Station) {
    let tx = Station::at(Geo::new(0., 175.));
    let rx = Station::at(tx.at.destination(90., 1238.18115646));
    (Chapman::default(), tx, rx)
}
#[test]
fn forward_methods() {
    let (env, tx, _) = scenario();
    for method in Method::ALL {
        if matches!(method, Method::F | Method::J) {
            continue;
        }
        let e = Engine::new(
            &env,
            Settings {
                method,
                max_hops: 2,
                branch_floor: 0.,
                ..Default::default()
            },
        )
        .unwrap();
        let r = e
            .survey(&tx, &[Launch::new(90., 12.)], &Control::default())
            .unwrap();
        let t = &r.traces[0];
        eprintln!(
            "{method:?} {:?} {:?} ",
            t.stops,
            t.hits
                .iter()
                .map(|h| (&h.history, h.surface_km, h.ground_db, h.substituted))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            t.hits.len(),
            match method {
                Method::I => 6,
                _ if method.splits_modes(Geometry::Section) => 4,
                _ => 2,
            },
            "{method:?}"
        );
        if method.splits_modes(Geometry::Section) {
            for mode in [Mode::O, Mode::X] {
                assert!(
                    t.hits.iter().any(|h| h.history == [mode]),
                    "{method:?} {mode:?}"
                );
            }
        }
        assert!(t.hits.iter().any(|h| !h.substituted));
        for h in &t.hits {
            assert!(h.delay_ms() > 0. && h.legs.iter().all(|p| p.path.len() >= 2));
            if h.hops == 1 {
                assert_eq!(h.ground_db, 0.)
            } else {
                assert!(h.ground_db > 0.)
            }
            if !matches!(method, Method::D | Method::I) {
                assert!(
                    (h.surface_km / h.hops as f64 - 1771.589).abs() < 35.,
                    "{method:?}"
                )
            }
            let mut s = Service::default();
            let r1 = h.score(&tx, &s, 14.).unwrap();
            s.watts = 5.;
            let r2 = h.score(&tx, &s, 14.).unwrap();
            assert!((r1.dbm - r2.dbm - 13.01029996).abs() < 1e-6);
            assert_eq!(r1.required_w, r2.required_w);
        }
    }
}
#[test]
fn solved_pairs() {
    let (env, tx, rx) = scenario();
    let search = Search {
        long_path: false,
        ..Default::default()
    };
    let c = Control::default();
    for method in [Method::C, Method::F, Method::J] {
        let e = Engine::new(
            &env,
            Settings {
                method,
                max_hops: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let p = e.connect(&tx, rx.at, search, &c).unwrap();
        eprintln!(
            "{method:?} {}/{} {:?}",
            p.paths.len(),
            p.seeds,
            p.paths
                .iter()
                .map(|x| (x.hit.launch.el_deg, x.miss_km))
                .collect::<Vec<_>>()
        );
        assert_eq!(p.paths.len(), 2, "{method:?}");
        if method == Method::J {
            let results = e
                .diffraction(&tx, &rx, &Service::default(), 1., search, &c)
                .unwrap();
            assert_eq!(results.len(), 1);
            assert!(results[0].center_dbm1.is_finite());
        }
    }
}
