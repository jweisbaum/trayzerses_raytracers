//! Optional cross-model regression against scenario 0 in the dashboard's
//! src/pharlap/mod.rs. Run with cargo test --test pharlap -- --ignored --nocapture.
//! No external code, private library or model data is needed to rerun this.
//!
//! The 5° result is a recorded PHaRLAP 4.7.4 macOS x86-64 reference. All
//! seven numerical rows were also generated independently here with that
//! dashboard's Rust raytrace_2d_ray, no irregularities, one hop, 0.01–10 km,
//! tolerance 1e-7. That port uses WGS84 heights and distance, converts the
//! launch from geodetic to geocentric and reports a geodetic landing.
//! Method C uses a sphere throughout. Compare the production geometry and
//! also a sphere scaled to the launch radius, without tuning the elevation.
//!
//! On the local Intel Mac the production sphere agreed on seven returns
//! and two escapes. Largest absolute discrepancies were 0.268 km ground,
//! 0.291 km group, 0.222 km phase and 0.0244° landing latitude. At 5°
//! C returned 2430.265 km ground and 2511.063 km group. Scaling to the
//! launch radius alone gave a 0.343 km worst ground discrepancy. Neither
//! run emulates an ellipsoid. Another difference is the plasma coefficient
//! (8.06163849431291e-5 MHz² per cm⁻³ in the reference vs 1/12400 here).
use hf_raytracers::*;

// Ground, group, phase (km) and landing latitude (degrees). The two final
// launches clear the 460 km ceiling and provide classification checks only.
const REF: [[f64; 4]; 7] = [
    [
        2430.3751534034477,
        2511.093048875258,
        2494.736046463695,
        51.27532914859215,
    ],
    [
        1843.026666064123,
        1933.2345418926634,
        1912.3571581402703,
        49.176446891470185,
    ],
    [
        1470.648621326043,
        1577.198383047151,
        1548.6724984976395,
        47.60688612303046,
    ],
    [
        1226.7458736498083,
        1355.8841951048912,
        1315.923240646433,
        46.489979251907165,
    ],
    [
        1062.3326650828337,
        1220.7867175202578,
        1163.8986275324241,
        45.70062266218514,
    ],
    [
        954.7119399982863,
        1152.0105350820163,
        1068.2934282799995,
        45.168925540606295,
    ],
    [
        911.4924092154808,
        1168.7423669100997,
        1031.505207081159,
        44.9521776874787,
    ],
];

struct Scenario {
    // 201 identical range columns at 20 km spacing collapse to one.
    cm3: [f64; 201],
    scale: f64,
}
impl Scenario {
    fn new(radius: f64) -> Self {
        let cm3 = std::array::from_fn(|j| {
            let t = (60. + 2. * j as f64 - 300.) / 50.;
            (10e6 / 8980_f64).powi(2) * (0.5 * (1. - t - (-t).exp())).exp()
        });
        Self {
            cm3,
            scale: radius / EARTH,
        }
    }
}
impl Medium for Scenario {
    fn ne(&self, p: Vec3) -> f64 {
        let h = (p.norm() - EARTH) * self.scale;
        if h < 60. {
            return 0.;
        }
        let x = (h - 60.) / 2.;
        let j = (x.floor() as usize).clamp(1, 198);
        let f = x - j as f64;
        // The reference's four-point cubic is Hermite interpolation with
        // centred first differences. Clip negative overshoot below the layer.
        let n = &self.cm3;
        let a = (n[j + 1] - n[j - 1]) * 0.5;
        let b = (n[j + 2] - n[j]) * 0.5;
        let value = n[j]
            + (n[j + 1] - n[j]) * f * f * (3. - 2. * f)
            + f * (1. - f) * ((1. - f) * a - f * b);
        value.max(0.) * 1e6
    }
    fn top_km(&self) -> f64 {
        460. / self.scale
    }
    fn stratified(&self) -> bool {
        true
    }
    fn collision_hz(&self, _: Vec3) -> Option<f64> {
        Some(0.)
    }
}

#[test]
#[ignore = "diagnostic PHaRLAP 4.7.4 cross-model comparison"]
fn scenario_zero() {
    let station = Station::at(Geo::new(40., -75.));
    let rays: Vec<_> = (1..=9).map(|i| Launch::new(50., 5. * i as f64)).collect();
    for radius in [EARTH, 6369.344863240063] {
        let layer = Scenario::new(radius);
        let settings = Settings {
            method: Method::C,
            geometry: Geometry::Section,
            mhz: 15.,
            max_hops: 1,
            step_km: 10. / layer.scale,
            tolerance: 1e-7,
            ..Default::default()
        };
        let result = Engine::new(&layer, settings)
            .unwrap()
            .survey(&station, &rays, &Control::default())
            .unwrap();
        assert_eq!(result.traces.len(), 9);
        eprintln!("R={radius:.6} km, signed differences C minus reference (ground, group, phase km and latitude deg)");
        for (i, t) in result.traces.iter().enumerate() {
            if i >= REF.len() {
                assert_eq!(t.stops, [Stop::Escape]);
                continue;
            }
            assert_eq!(t.stops, [Stop::Ground]);
            let h = &t.hits[0];
            let raw = [
                h.surface_km * layer.scale,
                h.group_km * layer.scale,
                h.phase_km * layer.scale,
                h.at.lat,
            ];
            let delta: [f64; 4] = std::array::from_fn(|j| raw[j] - REF[i][j]);
            eprintln!("{:2}° C={raw:.6?} delta={delta:.6?}", t.launch.el_deg);
            // Engineering guardrails for unlike geometries, not a claim
            // of precision or an observational error bound.
            for d in &delta[..3] {
                assert!(d.abs() < 1.0, "{raw:?} vs {:?}", REF[i])
            }
            assert!(delta[3].abs() < 0.05);
        }
    }
}
