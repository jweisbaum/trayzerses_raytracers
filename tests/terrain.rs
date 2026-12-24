use hf_raytracers::*;
use std::sync::Arc;

// One-degree ridge centred on a true bearing, sampled at dashboard resolution.
fn ridge(site: &Station, az: usize, el: f32) -> Station {
    let mut profile = vec![0.; 1440];
    for i in 0..=4 {
        profile[(4 * az + 1438 + i) % 1440] = el;
    }
    Station {
        horizon: Some(profile.into()),
        ..site.clone()
    }
}

#[test]
fn equality_wrap_and_missing_sectors() {
    let mut s = Station::default();
    let look = Launch::new(-0.125, 15.);
    assert!(s.clears_terrain(look));
    let mut h = vec![f32::NAN; 1440];
    h[1439] = 10.;
    h[0] = 20.;
    s.horizon = Some(h.into());
    s.orientation_deg = 170.;
    assert_eq!(s.horizon_deg(359.875), Some(15.));
    assert!(s.clears_terrain(look));
    assert!(!s.clears_terrain(Launch::new(359.875, 14.999)));
    assert!(!s.clears_terrain(Launch::new(360., 19.)));
    assert!(s.clears_terrain(Launch::new(0.125, 1.)));
    assert!(s.clears_terrain(Launch::new(90., 1.)));
}

#[test]
fn every_tracer_checks_both_endpoints() {
    for geometry in [Geometry::Section, Geometry::Sweep, Geometry::Volume] {
        check_endpoints(Backend::Cpu, geometry);
    }
}

#[cfg(feature = "cubecl")]
#[test]
#[ignore = "requires a real compute adapter"]
fn cubecl_endpoint_terrain() {
    check_endpoints(Backend::CubeCl, Geometry::Section);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a real compute adapter"]
fn wgpu_endpoint_terrain() {
    check_endpoints(Backend::Wgpu, Geometry::Section);
}

fn check_endpoints(backend: Backend, geometry: Geometry) {
    let m = Chapman::default();
    let tx = Station::at(Geo::new(0., 175.));
    let rx = Station::at(tx.at.destination(90., 1238.18115646));
    let blocked_tx = ridge(&tx, 90, 90.);
    let blocked_rx = ridge(&rx, 270, 90.);
    let options = Search {
        long_path: false,
        ..Default::default()
    };
    let ctl = Control::default();
    for method in Method::ALL {
        let e = Engine::new(
            &m,
            Settings {
                method,
                geometry,
                paths: backend == Backend::Cpu,
                max_hops: 1,
                ..Default::default()
            },
        )
        .unwrap()
        .with_acceleration(backend)
        .with_gpu_threshold(1);
        if !matches!(method, Method::F | Method::J) {
            let r = e
                .survey(
                    &blocked_tx,
                    &[Launch::new(90., 12.), Launch::new(90., 90.)],
                    &ctl,
                )
                .unwrap();
            assert!(r.traces[1].legs_evaluated > 0);
            let t = &r.traces[0];
            assert!(t.complete() && t.hits.is_empty() && t.legs_evaluated == 0);
            assert_eq!(t.stops, [Stop::Terrain], "{method:?}");
        }
        let sets = e
            .connect_stations(
                &tx,
                &[blocked_rx.clone(), ridge(&rx, 90, 90.)],
                options,
                &ctl,
            )
            .unwrap();
        assert!(sets[0].paths.is_empty(), "receiver {method:?}");
        assert!(!sets[1].paths.is_empty(), "wrong bearing {method:?}");
        assert!(
            e.connect(&blocked_tx, rx.at, options, &ctl)
                .unwrap()
                .paths
                .is_empty(),
            "transmitter {method:?}"
        );
        if backend != Backend::Cpu && !matches!(method, Method::A | Method::B | Method::G) {
            let stats = e.acceleration_stats();
            // A forward survey can intentionally fall back to CPU (e.g. H).
            // Verify the requested backend actually ran during homing.
            assert!(
                stats.homing_launches > 0 || stats.fermat_batches > 0,
                "{method:?} {stats:?}"
            );
            assert_eq!(
                stats.cubecl_batches > 0,
                backend == Backend::CubeCl,
                "{method:?} {stats:?}"
            );
            assert_eq!(
                stats.wgpu_batches > 0,
                backend == Backend::Wgpu,
                "{method:?} {stats:?}"
            );
        }
        if method == Method::J {
            assert!(e
                .diffraction(&tx, &blocked_rx, &Service::default(), 1., options, &ctl)
                .unwrap()
                .is_empty());
        }
    }
}

#[test]
fn receiver_ridge_preserves_clear_high_ray() {
    let m = Chapman::default();
    let tx = Station::at(Geo::new(0., 175.));
    let rx = Station::at(tx.at.destination(90., 1238.18115646));
    let options = Search {
        long_path: false,
        ..Default::default()
    };
    let ctl = Control::default();
    let e = Engine::new(
        &m,
        Settings {
            method: Method::C,
            max_hops: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let paths = e.connect_station(&tx, &rx, options, &ctl).unwrap().paths;
    assert_eq!(paths.len(), 2);
    let floor = (paths[0].hit.arrival.el_deg + paths[1].hit.arrival.el_deg) * 0.5;
    let high = e
        .connect_station(&tx, &ridge(&rx, 270, floor as f32), options, &ctl)
        .unwrap();
    assert_eq!(high.paths.len(), 1);
    assert!(high.paths[0].hit.arrival.el_deg > floor);
}

#[test]
fn remote_horizon_applies_only_at_remote_cell_in_both_directions() {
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
    let ctl = Control::default();
    let origin = Station::at(Geo::new(0., 175.));
    let grid = Grid {
        bearings: 12,
        columns: 24,
        ranges: 100,
        radius_km: 4000.,
        elevations: vec![
            3., 6., 9., 12., 15., 18., 21., 24., 26., 27., 28., 29., 30., 31.,
        ],
    };
    let survey = e.survey(&origin, &grid.launches().unwrap(), &ctl).unwrap();
    let service = Service::default();
    let local = ridge(&origin, 0, 89.);
    // The launch at 0° is blocked but the cell centred at 7.5° is clear.
    let adaptive = Adaptive {
        max_extra: 0,
        ..Default::default()
    };
    assert!(e
        .map(&local, &service, &grid, &ctl)
        .unwrap()
        .at(0, 46)
        .is_some());
    assert!(e
        .map_adaptive(&local, &service, &grid, &adaptive, &ctl)
        .unwrap()
        .at(0, 46)
        .is_some());
    let wall = Station {
        horizon: Some(Arc::new([89.; 360])),
        ..origin.clone()
    };
    assert!(e
        .map_adaptive(&wall, &service, &grid, &adaptive, &ctl)
        .unwrap()
        .at(0, 46)
        .is_none());
    let mut remote = Station::at(grid.point(origin.at, 0, 46));
    // A narrow ridge between the launch fan bearings must still block this cell.
    let mut h = [0.; 360];
    h[185..=190].fill(89.);
    remote.horizon = Some(Arc::new(h));
    for direction in [Direction::Outbound, Direction::Inbound] {
        let svc = Service {
            direction,
            remote: Some(remote.clone()),
            ..Service::default()
        };
        let map = e
            .deposit(&origin, &svc, &grid, &survey.traces, &ctl)
            .unwrap();
        assert!(map.at(0, 46).is_none());
        assert!(map.at(1, 46).is_some());
        assert!(!map.incomplete);
    }
}
