//! Decoded archive grids as supplied by Trayzers. Synthetic densities vary
//! by row, column and height so a transposition or a second conversion fails.
use hf_raytracers::{Control, DensityUnit, Geo, Medium, Provider, Source, Volume};

fn check_grid(
    provider: Provider,
    (rows, cols): (usize, usize),
    lon0: f64,
    heights: Vec<f64>,
    vacuum_levels: usize,
) {
    let source = Source::new(provider, "archive fixture", 1_735_689_600);
    let dlat = 180. / (rows - 1) as f64;
    let density = |i: usize, j: usize, k: usize| {
        if k < vacuum_levels {
            0.
        } else {
            1e11 + i as f64 * 1e9 + j as f64 * 1e6 + k as f64 * 1e3
        }
    };
    let grid = Volume::prepare_native(
        source.clone(),
        heights.clone(),
        (-90., dlat, rows),
        (lon0, cols),
        DensityUnit::PerM3,
        |i, j, out| {
            for (k, n) in out.iter_mut().enumerate() {
                *n = density(i, j, k);
            }
            Ok(())
        },
        &Control::default(),
    )
    .unwrap();
    assert_eq!(grid.sources[0].provider, provider);
    assert_eq!(grid.sources[0].config, source.config);
    assert_eq!(grid.sources[0].utc, source.utc);
    assert_eq!(grid.native_shape(), (rows, cols, heights.len()));
    assert_eq!(grid.heights_km(), heights);

    // Sample both sides of the longitude seam and a column in the interior.
    for (i, j) in [(1, 0), (rows / 2, cols / 3), (rows - 2, cols - 1)] {
        let site = Geo::new(-90. + i as f64 * dlat, lon0 + j as f64 * 360. / cols as f64);
        for (k, &h) in heights.iter().enumerate() {
            let actual = grid.ne(site.ecef(h));
            let expected = density(i, j, k);
            assert!(
                (actual - expected).abs() < 1.,
                "{provider:?} {site:?} {h} km: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn gis_includes_sea_level() {
    let heights = (0..=1000).step_by(20).map(f64::from).collect();
    check_grid(Provider::Gis, (73, 72), -180., heights, 0);
}

#[test]
fn wam_ipe_archive_keeps_nonuniform_heights() {
    // Two vacuum levels followed by the ipe10 WRS grid of 2026-12-24 03:10 UTC.
    let heights = [
        0, 85, 90, 95, 100, 105, 111, 116, 122, 129, 136, 143, 150, 158, 167, 175, 185, 194, 204,
        215, 227, 238, 251, 264, 278, 293, 308, 324, 341, 359, 378, 398, 419, 441, 464, 489, 515,
        542, 570, 600, 632, 665, 700, 737, 776, 816, 859, 905, 952, 1002, 1055, 1169, 1295, 1435,
        1590, 1762, 1952, 2163, 2397, 2655,
    ]
    .into_iter()
    .map(f64::from)
    .collect();
    check_grid(Provider::WamIpe, (91, 90), 0., heights, 2);
}

#[test]
fn icon_sami3_accepts_preconverted_geographic_density() {
    // Synthetic 100-level I-2 profile, including both ends of the altitude range.
    let heights = [0., 80.]
        .into_iter()
        .chain((0..100).map(|k| 90. + f64::from(k) * 1110. / 99.))
        .collect();
    check_grid(Provider::IconSami3, (90, 144), 0., heights, 2);
}
