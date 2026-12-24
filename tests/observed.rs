//! Replay public WSPR spots with a regional extract of a SAMI3 nowcast.
//! Fixture provenance and the limits of this comparison are in HOMING.md.
use hf_raytracers::*;

const UTC: i64 = 1_797_878_520;
const FIELD: &[u8; 103 * 13 * 16 * 4] = include_bytes!("fixtures/sami3_20261221_184149.f32le");

fn nowcast() -> Volume {
    let z = [0, 80]
        .into_iter()
        .chain((90..=180).step_by(5))
        .chain((190..=700).step_by(10))
        .chain((725..=1000).step_by(25))
        .chain((1050..=2000).step_by(50))
        .map(f64::from)
        .collect();
    let source = Source::new(
        Provider::Sami3,
        "full nowcast, regional extract, constant boundary extension",
        UTC - 11,
    );
    source.require_fresh(UTC, 12).unwrap();
    Volume::prepare(
        vec![source],
        z,
        (73, 144),
        DensityUnit::PerCm3,
        |p, _, values| {
            let y = ((p.lat - 22.5) / 2.5).round().clamp(0., 12.) as usize;
            let x = ((p.lon + 100.) / 2.5).round().clamp(0., 15.) as usize;
            values[..2].fill(0.);
            for (k, v) in values[2..].iter_mut().enumerate() {
                let i = ((k * 13 + y) * 16 + x) * 4;
                *v = f32::from_le_bytes(FIELD[i..i + 4].try_into().unwrap()) as f64;
            }
            Ok(Anchors::default())
        },
        &Control::default(),
    )
    .unwrap()
}

#[test]
fn observed_wspr_links_on_sami3() {
    let env = nowcast();
    let mut matched = 0;
    let mut displaced = 0;
    // wspr.rx spot ID, transmitter and receiver locations, Hz, dBm, SNR in 2500 Hz.
    for (id, lat, lon, y, x, hz, power, snr) in [
        (
            13_917_296_009_u64,
            35.354,
            -83.208,
            42.438,
            -71.708,
            14_097_121,
            23.,
            -14.,
        ),
        (
            13_917_296_034,
            36.979,
            -86.375,
            42.438,
            -71.708,
            14_097_090,
            37.,
            -18.,
        ),
        (
            13_917_296_048,
            27.812,
            -82.708,
            42.438,
            -71.708,
            14_097_119,
            23.,
            -27.,
        ),
        (
            13_917_296_132,
            44.688,
            -92.792,
            42.438,
            -71.708,
            14_097_078,
            23.,
            -25.,
        ),
        (
            13_917_296_854,
            47.021,
            -67.792,
            26.354,
            -80.042,
            14_097_235,
            23.,
            -18.,
        ),
        (
            13_917_296_947,
            44.688,
            -92.792,
            26.354,
            -80.042,
            14_097_080,
            23.,
            -15.,
        ),
        (
            13_917_295_883,
            46.688,
            -80.708,
            29.771,
            -95.708,
            21_096_068,
            23.,
            -27.,
        ),
        (
            13_917_297_473,
            46.688,
            -80.708,
            27.188,
            -82.458,
            21_095_994,
            23.,
            -21.,
        ),
        (
            13_917_302_399,
            44.688,
            -92.792,
            27.271,
            -82.458,
            14_097_084,
            23.,
            -14.,
        ),
    ] {
        let r = Report {
            network: Network::Wspr,
            utc: UTC,
            tx: Station::at(Geo::new(lat, lon)),
            rx: Station::at(Geo::new(y, x)),
            khz: f64::from(hz) / 1000.,
            power_dbm: Some(power),
            snr_db: Some(snr),
            count: 1,
            uncertainty_km: 10.,
        };
        let e = Engine::new(
            &env,
            Settings {
                geometry: Geometry::Volume,
                mhz: r.khz / 1000.,
                max_hops: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let options = Search {
            long_path: false,
            step_deg: 4.,
            off_gc: OffGreatCircle {
                initial_span_deg: 6.,
                max_span_deg: 6.,
                max_extra: 32,
                ..Default::default()
            },
            ..Default::default()
        };
        let fit = e
            .fit(&r, &Service::default(), options, &Control::default())
            .unwrap();
        matched += usize::from(!fit.alternatives.is_empty());
        eprintln!(
            "spot {id}, {} candidates, limited {}",
            fit.alternatives.len(),
            fit.limited
        );
        for a in fit.alternatives {
            let p = &a.connection;
            eprintln!(
                "  {:?} peak {:.2} km, miss {:.4} km, SNR residual {:+.2} dB",
                p.deviation.class,
                p.deviation.peak_km.unwrap(),
                p.miss_km,
                a.snr_residual_db.unwrap()
            );
            assert!(p.miss_km <= options.miss_km && a.cost.is_finite());
            assert!(a.snr_residual_db.unwrap().is_finite());
            assert_eq!(
                p.deviation.class == PathClass::OffGreatCircle,
                p.deviation.peak_km.unwrap().abs() >= options.off_gc.threshold_km
            );
            displaced += usize::from(p.deviation.class == PathClass::OffGreatCircle);
            for q in &p.hit.legs[0].path {
                let at = Geo::from_ecef(*q);
                // Stay inside the native subset, including the interpolation halo.
                assert!((25.0..=50.).contains(&at.lat) && (-97.5..=-65.).contains(&at.lon));
            }
        }
    }
    // A reception provides no bearing or ray identity. Check that the
    // solver still resolves the majority of links, without requiring a
    // specific path class or fitting a threshold to the measurements.
    eprintln!("{matched}/9 links, {displaced} displaced candidates");
    assert!(matched >= 6);
}
