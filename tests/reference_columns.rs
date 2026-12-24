//! Optional interoperability tests for already-computed model columns.
//! HF_DASHBOARD_DATA=/path/to/azimuth_dashboard/tests/data cargo test --test reference_columns -- --ignored
//! The input profiles are sparse model samples, not measurements of radio links.
//! The checks exercise units, interpolation, provenance, refraction and escape.
//! They require neither the dashboard binary nor the original Fortran/C codes.

use hf_raytracers::*;
use std::path::PathBuf;

fn data(name: &str) -> String {
    let root = std::env::var_os("HF_DASHBOARD_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../azimuth_dashboard/tests/data")
        });
    let path = root.join(name);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e} (set HF_DASHBOARD_DATA)", path.display()))
}

// These reference dates are all between 1970 and 2099.
fn utc(year: i64, month: usize, day: i64, seconds: i64) -> i64 {
    assert!((1970..2100).contains(&year));
    let months = [
        31,
        28 + i64::from(year % 4 == 0),
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    let days =
        (year - 1970) * 365 + (year - 1969) / 4 + months[..month - 1].iter().sum::<i64>() + day - 1;
    days * 86400 + seconds
}

fn check(at: Geo, src: Source, heights: &[f64], densities: &[f64]) {
    assert_eq!(heights.len(), densities.len());
    assert!(heights[0] > 60.);
    // Explicit test background below the lowest available sample. The model
    // rows themselves supply no lower-atmosphere or ground densities.
    let mut z = vec![0., 60.];
    z.extend_from_slice(heights);
    let mut ne = vec![0., 0.];
    ne.extend_from_slice(densities);
    let label = src.config.clone();
    let field = Volume::column(src, z, ne, DensityUnit::PerM3, Anchors::default()).unwrap();
    for (&h, &n) in heights.iter().zip(densities) {
        assert!(
            (field.ne(at.ecef(h)) - n).abs() < 1e-8 * n.max(1.),
            "{label} {h}"
        );
    }
    let peak = densities.iter().copied().reduce(f64::max).unwrap();
    // Choose two rays on opposite sides of the spherical invariant.
    // At the sampled maximum (below 1001 km) (nr/R)^2 is at most 0.75,
    // and at every height it is at least 5/9. Compare with cos²(elevation).
    let mhz = 1.5 * (peak / 1.24e10).sqrt();
    assert!((1.8..=30.).contains(&mhz), "{label}: {mhz}");
    let settings = Settings {
        method: Method::C,
        mhz,
        max_hops: 1,
        tolerance: 1e-7,
        paths: false,
        ..Default::default()
    };
    let job = Engine::new(&field, settings).unwrap();
    let rays = [Launch::new(55., 12.), Launch::new(55., 70.)];
    let result = job
        .survey(&Station::at(at), &rays, &Control::default())
        .unwrap();
    assert!(result.provenance.contains(&label));
    assert_eq!(result.traces.len(), 2);
    assert_eq!(result.traces[0].stops, [Stop::Ground], "{label}");
    assert_eq!(result.traces[1].stops, [Stop::Escape], "{label}");
    let hit = &result.traces[0].hits[0];
    assert!(hit.group_km >= hit.length_km && hit.length_km >= hit.phase_km && hit.phase_km > 0.);
    let turn = hit.legs[0].apex;
    let q2 = (turn.norm() / EARTH).powi(2) * (1. - field.ne(turn) / (1.24e10 * mhz * mhz));
    assert!(
        (q2 - 12f64.to_radians().cos().powi(2)).abs() < 1e-4,
        "{label} q²={q2}"
    );
    assert!(
        hit.at.distance(at.destination(55., hit.surface_km)) < 0.01,
        "{label}"
    );
}

#[test]
#[ignore = "reads the optional IRI2026 Fortran fixture"]
fn iri2026() {
    let heights = [
        65., 80., 90., 100., 110., 120., 130., 150., 200., 250., 300., 400., 600., 1000., 2000.,
    ];
    let text = data("iri2026_ref.txt");
    let mut n = 0;
    for (k, line) in text.lines().enumerate() {
        let row: Vec<_> = line.split_whitespace().collect();
        let f = |i: usize| row[i].parse::<f64>().unwrap();
        let mmdd = f(3) as usize;
        let stamp = utc(
            f(2) as i64,
            mmdd / 100,
            (mmdd % 100) as i64,
            (3600. * f(4)).round() as i64,
        );
        let src = Source::new(
            Provider::Iri2026,
            format!("IRI2026 row {k} JF={}", row[7]),
            stamp,
        );
        let density: Vec<_> = (68..83).map(f).collect();
        // At night IRI can flag 65 km unavailable. Omit that node explicitly.
        let i = usize::from(density[0] == -1.);
        check(Geo::new(f(0), f(1)), src, &heights[i..], &density[i..]);
        n += 1;
    }
    assert!(n >= 372);
}

#[test]
#[ignore = "reads the optional NeQuick 2 Fortran fixture"]
fn nequick2() {
    let heights = [80., 110., 150., 220., 300., 450., 1000., 5000.];
    let text = data("nequick2_ref.txt");
    let mut n = 0;
    for (k, line) in text.lines().enumerate() {
        let v: Vec<_> = line
            .split_whitespace()
            .map(|s| s.parse::<f64>().unwrap())
            .collect();
        // Reference harness uses the 15th of each month in 2001.
        let stamp = utc(2001, v[2] as usize, 15, (3600. * v[3]).round() as i64);
        let src = Source::new(
            Provider::NeQuick2,
            format!("NeQuick2 row {k} flux={}", v[4]),
            stamp,
        );
        check(Geo::new(v[0], v[1]), src, &heights, &v[18..]);
        n += 1;
    }
    assert!(n >= 240);
}

#[test]
#[ignore = "reads the optional E-CHAIM 3.2.4 C fixture"]
fn echaim() {
    let heights = [
        70., 85., 90., 100., 110., 120., 140., 175., 250., 350., 500., 1000., 2000.,
    ];
    let text = data("echaim_ref.txt");
    let mut n = 0;
    for (k, line) in text
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.starts_with('#'))
    {
        let row: Vec<_> = line.split('|').collect();
        let nums = |i: usize| {
            row[i]
                .split_whitespace()
                .map(|s| s.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        };
        let v = nums(0);
        let stamp = utc(
            v[2] as i64,
            v[3] as usize,
            v[4] as i64,
            (v[5] * 3600. + v[6] * 60. + v[7]) as i64,
        );
        let src = Source::new(
            Provider::EChaim,
            format!("E-CHAIM row {k} storm+precip+D"),
            stamp,
        );
        check(Geo::new(v[0], v[1]), src, &heights, &nums(7));
        n += 1;
    }
    assert!(n >= 256);
}

#[test]
fn wam_ipe_anchors_over_named_background() {
    // Equator, zero longitude. The dashboard's ncload.rs test documents
    // these ncdump values for wrs.t12z.ipe05.20261214_151500.nc.
    let provider = Provider::WamIpe;
    let src = Source::new(
        provider,
        "ipe05 with synthetic Chapman background",
        1_797_261_300,
    );
    let nm = 1.323599e12_f64;
    let hm = 438.8186;
    let mut anchors = Anchors::default();
    assert!(anchors
        .bind(provider, "fof2", (nm / 1.24e10).sqrt())
        .unwrap());
    assert!(anchors.bind(provider, "hmf2", hm).unwrap());
    assert!(anchors.bind(provider, "tec", 45.75668).unwrap());
    let at = Geo::new(0., 0.);
    let mut heights: Vec<_> = (0..=1000).map(f64::from).collect();
    heights.insert(439, hm);
    let background = Chapman::default();
    let ne = heights.iter().map(|&h| background.ne(at.ecef(h))).collect();
    let field = Volume::column(src, heights, ne, DensityUnit::PerM3, anchors).unwrap();
    assert!((field.ne(at.ecef(hm)) / nm - 1.).abs() < 1e-8);
    assert_eq!(field.ne(at.ecef(120.)), background.ne(at.ecef(120.)));
    assert!(field.tec_residuals[0].unwrap().is_finite());
}
