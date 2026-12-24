//! Same synthetic atmosphere through a formula and a native 37 × 72 × 501 grid.
use hf_raytracers::*;
use std::time::{Duration, Instant};
struct Regional;
impl Medium for Regional {
    fn ne(&self, p: Vec3) -> f64 {
        let u = p.unit();
        Chapman {
            fo_mhz: 8. + 1.3 * u.0 - 0.6 * u.1,
            hm_km: 300. + 23. * u.2,
            scale_km: 45.,
        }
        .ne(p)
    }
}
fn main() -> Result<(), Error> {
    let a = Regional;
    let site = Station::at(Geo::new(40., -75.));
    let g = Grid {
        bearings: 12,
        ..Default::default()
    };
    let launches = g.launches()?;
    let now = Instant::now();
    let v = Volume::prepare(
        vec![Source::new(Provider::Other, "regional synthetic", 0)],
        (0..=500).map(|i| 2. * i as f64).collect(),
        (37, 72),
        DensityUnit::PerM3,
        |p, heights, out| {
            for (&h, x) in heights.iter().zip(out) {
                *x = a.ne(p.ecef(h))
            }
            Ok(Anchors::default())
        },
        &Control::default(),
    )?;
    println!(
        "{} launches on {}x{}x{} volume prepared in {:.4}s",
        launches.len(),
        37,
        72,
        501,
        now.elapsed().as_secs_f64()
    );
    for method in [
        Method::A,
        Method::B,
        Method::C,
        Method::D,
        Method::E,
        Method::G,
        Method::H,
        Method::I,
        Method::K,
    ] {
        if !std::env::args()
            .nth(1)
            .is_none_or(|s| s.contains(&format!("{method:?}")))
        {
            continue;
        }
        for (name, ion) in [
            ("analytic", &a as &dyn Medium),
            ("gridded", &v as &dyn Medium),
        ] {
            let e = Engine::new(
                ion,
                Settings {
                    method,
                    geometry: if method == Method::G {
                        Geometry::Sweep
                    } else {
                        Geometry::Volume
                    },
                    max_hops: 2,
                    paths: false,
                    ..Default::default()
                },
            )?;
            let start = Instant::now();
            let s = e.survey(
                &site,
                &launches,
                &Control::default().with_timeout(Duration::from_secs(120)),
            )?;
            let t = start.elapsed().as_secs_f64();
            let hits: Vec<_> = s.traces.iter().flat_map(|x| x.hits.iter()).collect();
            println!("{method:?} {name} time={t:.4} hits={} sub_hits={} steps={} incomplete={} cancelled={}",hits.len(),
            hits.iter().filter(|h|h.substituted).count(),hits.iter().map(|h|h.legs.last().unwrap().steps).sum::<usize>(),
            s.traces.iter().filter(|x|!x.complete()).count(),s.cancelled);
        }
    }
    Ok(())
}
