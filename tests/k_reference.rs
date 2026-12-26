//! Independent one-hop comparisons with the Rust PHaRLAP 4.7.4 dashboard port.
//! Rebuild these rows with tests/fixtures/k_generate.rs when the original is
//! available. Running the tests themselves needs only the standalone crate.
//!
//! Synthetic two-layer ionosphere at 14 MHz. The reference uses a 1.5 km
//! vertical grid and the original WGS84 conversions. The test supplies the
//! analytic functions directly to K and checks both standard geometry and
//! a radial similarity transformation to isolate the integration errors.
use hf_raytracers::*;

struct Layers {
    magnetic: bool,
    scale: f64,
}
impl Medium for Layers {
    fn ne(&self, p: Vec3) -> f64 {
        let h = (p.norm() - EARTH) * self.scale;
        let layer = |z: f64| (0.5 * (1. - z - (-z).exp())).exp();
        1.24e12 * (layer((h - 300.) / 50.) + 0.015 * layer((h - 110.) / 12.))
    }
    fn collision_hz(&self, p: Vec3) -> Option<f64> {
        let h = (p.norm() - EARTH) * self.scale;
        Some(1e7 * ((60. - h) / 12.).exp() + 500.)
    }
    fn field(&self, _: Vec3) -> Vec3 {
        if self.magnetic {
            Vec3(15e-6, 10e-6, 30e-6)
        } else {
            Vec3::default()
        }
    }
    fn stratified(&self) -> bool {
        true
    }
    fn top_km(&self) -> f64 {
        600. / self.scale
    }
}

// Latitude, longitude (degrees), surface, group, phase (km), loss (dB),
// geometric length (km). Rows correspond to 12 and 26 degree elevations.
type Row = [f64; 7];
#[rustfmt::skip]
const SECTION:[Row;2]=[
    [0.003422965, 14.955216205, 1664.807081776, 1759.304570251, 1734.504784016, 6.757632803, 1746.684848056],
    [0.003422965, 9.013458668, 1003.373692279, 1161.812305976, 1106.030720905, 4.126651441, 1132.493927774],
];
#[rustfmt::skip]
const NO_FIELD:[Row;2]=[
    [0., 14.955177091, 1664.802698449, 1759.300760180, 1734.500631187, 6.757621888, 1746.682160983],
    [0., 9.013457322, 1003.373479317, 1161.812637678, 1106.030581595, 4.126647177, 1132.496483168],
];
#[rustfmt::skip]
const ORDINARY:[Row;2]=[
    [-0.006536639, 14.968263409, 1666.259613928, 1760.861324435, 1736.089944067, 6.593734081, 1748.324393701],
    [-0.015030509, 9.040990282, 1006.439795245, 1165.280911666, 1109.187868107, 4.024437148, 1135.954084072],
];
#[rustfmt::skip]
const EXTRAORDINARY:[Row;2]=[
    [0.006452414, 14.933807869, 1662.424037207, 1756.864832143, 1731.944050052, 7.029598122, 1744.053125438],
    [0.014482247, 8.972124778, 998.773634818, 1156.893423036, 1101.333865427, 4.293009203, 1127.372875110],
];

fn compare(geometry: Geometry, magnetic: bool, scale: f64) {
    let medium = Layers { magnetic, scale };
    let settings = Settings {
        method: Method::K,
        geometry,
        mhz: 14.,
        max_hops: 1,
        step_km: 5. / scale,
        tolerance: 1e-8,
        ..Settings::default()
    };
    let engine = Engine::new(&medium, settings).unwrap();
    let station = Station::at(Geo::new(0., 0.));
    let launches = [12., 26., 60.].map(|el| Launch::new(90., el));
    let survey = engine
        .survey(&station, &launches, &Control::default())
        .unwrap();
    let expected: &[(Mode, [Row; 2])] = match (geometry, magnetic) {
        (Geometry::Volume, true) => &[(Mode::O, ORDINARY), (Mode::X, EXTRAORDINARY)],
        (Geometry::Volume, false) => &[(Mode::Scalar, NO_FIELD)],
        _ => &[(Mode::Scalar, SECTION)],
    };
    assert_eq!(survey.traces.len(), 3);
    for (i, trace) in survey.traces.iter().enumerate() {
        if i == 2 {
            assert_eq!(trace.stops, vec![Stop::Escape; expected.len()]);
            assert!(trace.hits.is_empty());
            continue;
        }
        assert_eq!(trace.stops, vec![Stop::Ground; expected.len()]);
        assert_eq!(trace.hits.len(), expected.len());
        for &(mode, rows) in expected {
            let h = trace.hits.iter().find(|h| h.history == [mode]).unwrap();
            assert!(!h.empirical, "must integrate distributed collisions");
            let values = [
                h.at.lat,
                h.at.lon,
                h.surface_km * scale,
                h.group_km * scale,
                h.phase_km * scale,
                h.absorption_db * scale,
                h.length_km * scale,
            ];
            let delta: Row = std::array::from_fn(|k| values[k] - rows[i][k]);
            eprintln!(
                "K (PHaRLAP-like) {geometry:?} {mode:?} {}° scale {scale:.7} minus PHaRLAP 4.7.4 reference {delta:.7?}",
                trace.launch.el_deg
            );
            // The dashboard section routine reports a 0.00342 degree offset
            // at the equator even for a due east launch. The 3D tests also
            // resolve small oppositely signed transverse O and X deflections.
            let lat_tol = if geometry == Geometry::Volume {
                0.0005
            } else {
                0.004
            };
            let (lon_tol, km_tol) = if scale == 1. {
                (0.025, 1.2)
            } else {
                (0.002, 0.2)
            };
            let tol = [lat_tol, lon_tol, km_tol, km_tol, km_tol, 0.03, km_tol];
            for (k, (diff, bound)) in delta.into_iter().zip(tol).enumerate() {
                assert!(
                    diff.abs() < bound,
                    "{geometry:?} {mode:?} column {k} differs by {diff} at scale {scale}"
                );
            }
        }
    }
}
#[test]
fn pharlap_like_sections_and_sweeps() {
    for geometry in [Geometry::Section, Geometry::Sweep] {
        // An equatorial eastbound section has WGS84 radius 6378.137 km.
        // Under uniform rescaling of every radius, angles stay unchanged
        // and all distances and integrated attenuation scale linearly.
        for scale in [1., 6378.137 / EARTH] {
            compare(geometry, true, scale);
        }
    }
}
#[test]
fn pharlap_like_zero_field_and_magnetoionic_volume() {
    for magnetic in [false, true] {
        for scale in [1., 6378.137 / EARTH] {
            compare(Geometry::Volume, magnetic, scale);
        }
    }
}
