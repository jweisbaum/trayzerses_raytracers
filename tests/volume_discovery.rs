//! Two-angle discovery against a symmetric transverse density profile.
use hf_raytracers::*;

struct Lens(Vec3);
impl Medium for Lens {
    fn ne(&self, p: Vec3) -> f64 {
        let d = p.dot(self.0);
        Chapman {
            hm_km: 300. - 25. * (1. - (-0.5 * (d / 60.).powi(2)).exp()),
            ..Default::default()
        }
        .ne(p)
    }
}

fn volume(env: &Lens) -> Engine<'_> {
    Engine::new(
        env,
        Settings {
            geometry: Geometry::Volume,
            max_hops: 1,
            paths: false,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn adaptive_search_resolves_both_sides_and_near_penetration() {
    let tx = Station::at(Geo::new(0., 175.));
    let target = tx.at.destination(90., 1500.);
    let e = volume(&Lens(Vec3(0., 0., 1.)));
    // Coarse eight-degree fan intentionally skips both pairs of off-axis
    // launches. The receiver also crosses the longitude discontinuity.
    let search = Search {
        step_deg: 3.,
        long_path: false,
        max_seeds: 12,
        off_gc: OffGreatCircle {
            az_step_deg: 8.,
            ..Default::default()
        },
        ..Default::default()
    };
    let set = e.connect(&tx, target, search, &Control::default()).unwrap();
    assert!(set.seeds <= search.max_seeds);
    assert_eq!(set.paths.len(), 6);
    for (offset, el) in [
        (0., 16.125),
        (0., 30.710),
        (-5.694, 14.969),
        (5.694, 14.969),
        (-9.879, 29.483),
        (9.879, 29.483),
    ] {
        assert!(
            set.paths
                .iter()
                .any(|p| (p.hit.launch.az_deg - 90. - offset).abs() < 0.02
                    && (p.hit.launch.el_deg - el).abs() < 0.02
                    && p.miss_km <= search.miss_km),
            "missing {offset} / {el}"
        );
    }
}

#[test]
fn outer_bands_cross_north_and_share_bearings() {
    let tx = Station::at(Geo::new(0., 0.));
    let targets = [1500., 1520.].map(|km| tx.at.destination(0., km));
    let e = volume(&Lens(Vec3(0., 1., 0.)));
    let ctl = Control::default();
    let search = Search {
        step_deg: 3.,
        long_path: false,
        off_gc: OffGreatCircle {
            initial_span_deg: 3.,
            max_span_deg: 12.,
            max_extra: 50,
            policy: PathPolicy::OffGreatCircleOnly,
            ..Default::default()
        },
        ..Default::default()
    };
    let batch = e.connect_batch(&tx, &targets, search, &ctl).unwrap();
    let shared = e.acceleration_stats().cpu_legs;
    for (&at, set) in targets.iter().zip(&batch) {
        for side in [-1., 1.] {
            assert!(set
                .paths
                .iter()
                .any(|p| p.deviation.tx_offset_deg.unwrap() * side > 3.));
        }
        let single = e.connect(&tx, at, search, &ctl).unwrap();
        assert_eq!(set.paths.len(), single.paths.len());
        assert_eq!(set.seeds, single.seeds);
    }
    let separate = e.acceleration_stats().cpu_legs - shared;
    assert!(shared + 100 < separate);
    ctl.cancel();
    assert!(matches!(
        e.connect_batch(&tx, &targets, search, &ctl),
        Err(Error::Cancelled)
    ));
}
