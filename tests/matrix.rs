use hf_raytracers::*;

/// Interface contract only: the same controlled field in each provider's
/// expected form. No native SAMI3/SMI solution or hardware is required.
#[test]
fn all_provider_and_geometry_combinations() {
    let mut success = 0;
    let providers = [
        Provider::Iri2026,
        Provider::NeQuick2,
        Provider::Sami3,
        Provider::IconSami3,
        Provider::Gis,
        Provider::Nedm,
        Provider::Smi,
        Provider::WamIpe,
    ];
    let geometries = [Geometry::Section, Geometry::Sweep, Geometry::Volume];
    for model in providers {
        let mut anchors = Anchors::default();
        let unit = match model {
            Provider::Sami3 => DensityUnit::PerCm3,
            Provider::Nedm => {
                anchors.bind(model, "hmF2", 300.).unwrap();
                DensityUnit::PerM3
            }
            Provider::WamIpe => {
                anchors.bind(model, "hmf2", 300.).unwrap();
                anchors.bind(model, "fof2", 8.).unwrap();
                DensityUnit::PerM3
            }
            Provider::Smi => {
                anchors.bind(model, "hmf2_user", 300.).unwrap();
                anchors.bind(model, "fof2_user", 8.).unwrap();
                DensityUnit::PerM3
            }
            _ => DensityUnit::PerM3,
        };
        let tx = Station::at(Geo::new(0., 175.));
        let rx = Station::at(tx.at.destination(90., 1238.18115646));
        let z: Vec<_> = (0..=1000).map(f64::from).collect();
        let ne = z
            .iter()
            .map(|&h| {
                Chapman::default().ne(tx.at.ecef(h))
                    * if unit == DensityUnit::PerCm3 {
                        1e-6
                    } else {
                        1.
                    }
            })
            .collect();
        let scene = Volume::column(
            Source::new(model, "synthetic adapter check", 0),
            z,
            ne,
            unit,
            anchors,
        )
        .unwrap();
        assert!((scene.ne(tx.at.ecef(300.)) / 1.24e10 - 64.).abs() < 1e-6);
        for method in Method::ALL {
            for geometry in geometries {
                let setup = Settings {
                    method,
                    geometry,
                    max_hops: 1,
                    paths: false,
                    ..Default::default()
                };
                let result = Engine::new(&scene, setup);
                let engine = result.unwrap();
                let ctl = Control::default();
                let options = Search {
                    long_path: false,
                    ..Default::default()
                };
                let ok = match method {
                    Method::F => engine
                        .connect(&tx, rx.at, options, &ctl)
                        .unwrap()
                        .paths
                        .iter()
                        .any(|p| p.stationary_seed && p.miss_km < 0.5),
                    Method::J => !engine
                        .diffraction(&tx, &rx, &Service::default(), 10., options, &ctl)
                        .unwrap()
                        .is_empty(),
                    _ => {
                        let launches = if geometry == Geometry::Sweep {
                            vec![Launch::new(90., 12.), Launch::new(180., 12.)]
                        } else {
                            vec![Launch::new(90., 12.)]
                        };
                        let obs = engine.survey(&tx, &launches, &ctl).unwrap();
                        obs.traces.iter().all(|t| {
                            t.complete()
                                && t.hits.iter().any(|h| {
                                    (h.surface_km - 1771.589).abs() < 35. && !h.substituted
                                })
                        })
                    }
                };
                assert!(ok, "{method:?} {geometry:?} {model:?}");
                success += 1;
            }
        }
    }
    assert_eq!(
        success,
        providers.len() * Method::ALL.len() * geometries.len()
    );
}
