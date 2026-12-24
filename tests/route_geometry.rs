//! End-to-end 3D geometry checks on smooth, synthetic electron densities.
use hf_raytracers::*;
use std::f64::consts::PI;

struct Tilt(Vec3);

impl Medium for Tilt {
    fn ne(&self, p: Vec3) -> f64 {
        Chapman::default().ne(p) * self.0.dot(p.unit()).exp()
    }
}

fn connect(
    env: &dyn Medium,
    tx: Geo,
    rx: Geo,
    hops: usize,
    paths: bool,
    long_path: bool,
) -> Vec<Connection> {
    let cfg = Settings {
        method: Method::C,
        geometry: Geometry::Volume,
        max_hops: hops,
        paths,
        ..Default::default()
    };
    // These fixtures bend by less than a degree at the transmitter.
    let options = Search {
        step_deg: 2.,
        miss_km: 0.01,
        long_path,
        off_gc: OffGreatCircle {
            initial_span_deg: 1.,
            max_span_deg: 1.,
            az_step_deg: 1.,
            adaptive: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let results = Engine::new(env, cfg)
        .unwrap()
        .connect(&Station::at(tx), rx, options, &Control::default())
        .unwrap();
    assert!(!results.paths.is_empty());
    assert!(results
        .paths
        .iter()
        .all(|p| rx.distance(p.hit.at) <= options.miss_km));
    results.paths
}

#[test]
fn polar_crossing_wraps_outward_bearings_and_preserves_side() {
    let tx = Geo::new(84., 175.);
    let rx = tx.destination(0., 1790.);
    // Both endpoints look north along a meridian. Reflect the gradient
    // through that plane to force the launches onto either side of zero.
    let west = -tx.ned().1;
    let [left, right] = [1., -1.].map(|side| {
        let paths = connect(&Tilt(west * (7. * side)), tx, rx, 1, true, false);
        let p = paths
            .iter()
            .find(|p| p.deviation.class == PathClass::OffGreatCircle)
            .unwrap();
        assert!(p.hit.legs[0]
            .path
            .iter()
            .any(|&q| Geo::from_ecef(q).lat > 89.8));
        let d = &p.deviation;
        assert!((0.1..1.).contains(&(-side * d.tx_offset_deg.unwrap())));
        assert!((0.1..1.).contains(&(side * d.rx_offset_deg.unwrap())));
        let peak = d.peak_km.unwrap();
        assert!(side * peak > 5.);
        let hop = d.hops[0];
        assert_eq!(
            peak,
            if side > 0. {
                hop.left_km
            } else {
                -hop.right_km
            }
        );
        peak
    });
    assert!((left + right).abs() < 0.001);
}

// On an equatorial reference arc latitude gives an independent answer.
// For eastbound travel, north is left. For westbound travel, south is left.
fn check_equatorial_hops(p: &Connection, eastbound: bool) {
    let sign = if eastbound { 1. } else { -1. };
    let mut peak: f64 = 0.;
    assert_eq!(p.hit.hops, p.deviation.hops.len());
    assert_eq!(p.hit.hops, p.hit.legs.len());
    for (leg, measured) in p.hit.legs.iter().zip(&p.deviation.hops) {
        let mut left = 0_f64;
        let mut right = 0_f64;
        for &point in &leg.path {
            let km = sign * EARTH * Geo::from_ecef(point).lat.to_radians();
            left = left.max(km);
            right = right.max(-km);
            if km.abs() > peak.abs() {
                peak = km;
            }
        }
        assert!((left - measured.left_km).abs() < 1e-7);
        assert!((right - measured.right_km).abs() < 1e-7);
    }
    assert!((peak - p.deviation.peak_km.unwrap()).abs() < 1e-7);
}

#[test]
fn dateline_excursions_survive_compact_replay() {
    let tx = Geo::new(0., 175.);
    let rx = tx.destination(90., 5500.);
    assert!(rx.lon < 0.);
    let m = Tilt(Vec3(0., 0., 1.8));
    let ray = |paths| {
        connect(&m, tx, rx, 3, paths, false)
            .into_iter()
            .find(|p| p.hit.hops == 3)
            .unwrap()
    };
    let detailed = ray(true);
    check_equatorial_hops(&detailed, true);
    let d = &detailed.deviation;
    assert_eq!(d.class, PathClass::OffGreatCircle);
    assert!(d.hops[1].left_km > d.hops[0].left_km);
    assert!(d.hops[1].left_km > d.hops[2].left_km);
    let compact = ray(false);
    assert!(compact.hit.legs.iter().all(|leg| leg.path.is_empty()));
    assert_eq!(compact.deviation, *d);
}

#[test]
fn long_arc_reverses_reference_plane_and_both_bearings() {
    let tx = Geo::new(0., 175.);
    let km = 17530.;
    let rx = tx.destination(90., km);
    let m = Tilt(Vec3(0., 0., 0.1));
    let paths = connect(&m, tx, rx, 7, true, true);
    assert!(paths.iter().any(|p| !p.long_path));
    let p = paths.iter().find(|p| p.long_path).unwrap();
    assert_eq!(p.hit.hops, 7);
    assert!((p.hit.launch.az_deg - 270.).abs() < 1.);
    assert!((p.hit.arrival.az_deg - 90.).abs() < 1.);
    let d = &p.deviation;
    assert_eq!(d.class, PathClass::OffGreatCircle);
    assert!(d.tx_offset_deg.unwrap().abs() < 1.);
    assert!(d.rx_offset_deg.unwrap().abs() < 1.);
    assert!(d.peak_km.unwrap() > 5.);
    let long_km = 2. * PI * EARTH - km;
    assert!((p.hit.surface_km - long_km).abs() < 0.1);
    assert!((d.excess_surface_km - (p.hit.surface_km - long_km)).abs() < 1e-7);
    check_equatorial_hops(p, false);
    let short = connect(&m, tx, rx, 7, false, false);
    assert!(short
        .iter()
        .all(|p| !p.long_path && p.hit.surface_km < PI * EARTH));
}

#[test]
fn antipodes_have_no_unique_reference_plane() {
    let tx = Geo::new(0., 175.);
    let rx = Geo::new(0., -5.);
    for p in connect(&Chapman::default(), tx, rx, 7, false, false) {
        assert!(!p.long_path);
        let d = p.deviation;
        assert_eq!(d.class, PathClass::Indeterminate);
        assert!(d.peak_km.is_none() && d.hops.is_empty());
        assert!(d.tx_offset_deg.is_none() && d.rx_offset_deg.is_none());
    }
}
