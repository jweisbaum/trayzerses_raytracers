//! Run with cargo run --release --offline --example benchmark.
//! Optional arguments select methods, geometry and non-branching hop limit,
//! for example -- CDE Volume 13. Method I always uses three hops.
use hf_raytracers::*;
use std::time::Instant;

fn launches(geometry: Geometry) -> Vec<Launch> {
    if geometry == Geometry::Section {
        (1..=90).map(|el| Launch::new(60., el as f64)).collect()
    } else {
        (0..180)
            .flat_map(|a| (1..=26).map(move |el| Launch::new(2. * a as f64, el as f64)))
            .collect()
    }
}

fn main() -> Result<(), Error> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let methods = args.first().map_or("ABCDEGHIK", String::as_str);
    let hops = args.get(2).map_or(Ok(8), |h| {
        h.parse::<usize>().map_err(|_| Error::Invalid("hop count"))
    })?;
    let station = Station::at(Geo::new(37., -115.));
    let m = Chapman::default();
    println!("{} Rayon threads, {m:?}", rayon::current_num_threads());
    println!("method,geometry,launches,hops,seconds,legs,hits,escapes,limits,errors,pruned,substituted,max_ground_km");
    for geometry in [Geometry::Section, Geometry::Sweep, Geometry::Volume] {
        if args
            .get(1)
            .is_some_and(|g| !g.eq_ignore_ascii_case(&format!("{geometry:?}")))
        {
            continue;
        }
        let rays = launches(geometry);
        for method in Method::ALL {
            if !method.supports(geometry)
                || matches!(method, Method::F | Method::J)
                || !methods.contains(&format!("{method:?}"))
            {
                continue;
            }
            let max_hops = if method == Method::I { 3 } else { hops };
            let settings = Settings {
                method,
                geometry,
                max_hops,
                mhz: 14.,
                paths: geometry == Geometry::Section,
                ..Settings::default()
            };
            let engine = Engine::new(&m, settings)?;
            let ctl = Control::default();
            let start = Instant::now();
            let survey = engine.survey(&station, &rays, &ctl)?;
            let dt = start.elapsed().as_secs_f64();
            assert!(!survey.cancelled);
            assert_eq!(survey.traces.len(), rays.len());
            let (
                mut legs,
                mut hits,
                mut escapes,
                mut limits,
                mut errors,
                mut pruned,
                mut substitutions,
            ) = (0, 0, 0, 0, 0, 0, 0);
            let mut max_ground_km = 0.0_f64;
            for t in &survey.traces {
                legs += t.legs_evaluated;
                hits += t.hits.len();
                if t.omitted_fraction > 0. {
                    pruned += 1
                }
                for h in &t.hits {
                    max_ground_km = max_ground_km.max(h.surface_km);
                    if h.substituted {
                        substitutions += 1
                    }
                }
                for stop in &t.stops {
                    match stop {
                        Stop::Ground => (),
                        Stop::Escape => escapes += 1,
                        Stop::Limit => limits += 1,
                        _ => errors += 1,
                    }
                }
            }
            println!("{method:?},{geometry:?},{},{max_hops},{dt:.6},{legs},{hits},{escapes},{limits},{errors},{pruned},{substitutions},{max_ground_km:.1}",rays.len());
        }
    }
    Ok(())
}
