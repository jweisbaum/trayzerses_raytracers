//! Synthetic host bindings exercise the whole data path without network access.
use hf_raytracers::*;

#[test]
fn mixed_sources_across_dateline() -> Result<(), Error> {
    let ctl = Control::default();
    let epoch = 1_797_261_300;
    let src = |name| Source::new(Provider::Other, name, epoch);
    let glo = Source::new(Provider::Glotec, "synthetic GloTEC anchors", epoch - 60);
    glo.require_fresh(epoch, 600)?;
    let bg = Chapman::default();
    let field = Volume::prepare(
        vec![src("synthetic profile"), glo],
        (0..=500).map(|i| 2. * f64::from(i)).collect(),
        (7, 12),
        DensityUnit::PerM3,
        |p, heights, values| {
            for (h, n) in heights.iter().zip(values) {
                *n = bg.ne(p.ecef(*h));
            }
            let mut constraints = Anchors::default();
            let nm = 8e11 + 1e11 * p.ecef(0.).unit().0;
            for (key, v) in [("nmf2", nm), ("hmf2", 310.), ("tec", 17.)] {
                assert!(constraints.bind(Provider::Glotec, key, v)?);
            }
            Ok(constraints)
        },
        &ctl,
    )?;
    assert!(field
        .tec_residuals
        .iter()
        .all(|t| t.is_some_and(f64::is_finite)));
    let anchor = Geo::new(0., -180.);
    assert!((field.ne(anchor.ecef(310.)) / 7e11 - 1.).abs() < 1e-9);
    let tx = Station::at(Geo::new(0., 175.));
    let land = SoilMap::new(src("land"), |_| Some(true))
        .soilgrids(
            src("SoilGrids"),
            vec![SoilPoint::from_water(anchor, 0.3, 0.12)?],
        )
        .moisture(src("surface water fraction"), |_| Some(0.22));
    let env = Environment::builder(&field)
        .field(src("main"), MagneticUnit::NanoTesla, |_, _| {
            Some(Vec3(27000., 50., 4000.))
        })
        .perturbation(src("disturbance"), MagneticUnit::NanoTesla, |_, _| {
            Some(Vec3(-15., 0., 30.))
        })
        .context(src("index"), "Dst", -30., "nT")
        .soil(land)
        .build()?;
    assert_eq!(
        env.ground_sample(anchor).unwrap().1,
        GroundOrigin::SoilGrids
    );
    assert_eq!(env.ground_sample(tx.at).unwrap().1, GroundOrigin::Moisture);
    for method in [Method::D, Method::K] {
        let engine = Engine::new(
            &env,
            Settings {
                method,
                geometry: Geometry::Volume,
                max_hops: 2,
                ..Default::default()
            },
        )?;
        let survey = engine.survey(&tx, &[Launch::new(90., 12.)], &ctl)?;
        let t = &survey.traces[0];
        assert!(survey.provenance.contains("synthetic GloTEC"));
        assert!(t.complete(), "{:?}", t.stops);
        for m in [Mode::O, Mode::X] {
            let second = t.hits.iter().find(|h| h.history == [m, m]).unwrap();
            assert!(second.at.lon < 0. && second.ground_db > 0.);
            assert!(second
                .score(&tx, &Service::default(), 14.)
                .unwrap()
                .snr_db
                .is_finite());
        }
    }
    Ok(())
}

#[test]
fn source_age_and_gaps_are_explicit() {
    let s = Source::new(Provider::Sami3, "sampled snapshot", 500);
    assert_eq!(
        s.require_fresh(800, 299),
        Err(Error::Missing("stale source"))
    );
    let field = Volume::column(
        s,
        vec![0., 100., 300.],
        vec![0., f64::NAN, 8e5],
        DensityUnit::PerCm3,
        Anchors::default(),
    );
    assert!(matches!(field, Err(Error::Missing("density column"))));
    let mut a = Anchors::default();
    assert_eq!(a.bind(Provider::Smi, "hmf2_user", f64::NAN), Ok(false));
    assert_eq!(a.bind(Provider::Iri2026, "nmf2", 7.936), Ok(true));
    assert_eq!(a.bind(Provider::Glotec, "nmf2", 7.936e11), Ok(true));
    assert!(a.bind(Provider::Glotec, "nmf2", 7.936).is_err());
}
