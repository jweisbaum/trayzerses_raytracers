//! Compare the same 37 × 72 × 501 field on CPU, CubeCL and direct wgpu.
//! Optional arguments select methods, bearings, max hops and geometry.
//! For example: cargo run --release --features gpu --example accelerated -- CDI 12 2 Volume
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
    let mut args = std::env::args().skip(1);
    let methods = args
        .next()
        .unwrap_or_else(|| "CDI".to_owned())
        .to_uppercase();
    if methods.is_empty() || !methods.chars().all(|c| "CDEIK".contains(c)) {
        return Err(Error::Invalid("expected one or more of CDEIK"));
    }
    let bearings = args.next().map_or(Ok(12), |s| {
        s.parse().map_err(|_| Error::Invalid("bearings"))
    })?;
    let max_hops = args
        .next()
        .map_or(Ok(2), |s| s.parse().map_err(|_| Error::Invalid("max hops")))?;
    let geometry = match args.next().as_deref() {
        Some("Sweep" | "2.5d") => Geometry::Sweep,
        None | Some("Volume" | "3d") => Geometry::Volume,
        _ => return Err(Error::Invalid("expected Sweep or Volume")),
    };
    let g = Grid {
        bearings,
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
        "{} {geometry:?} launches, up to {max_hops} hops on {}x{}x{} volume prepared in {:.4}s",
        launches.len(),
        37,
        72,
        501,
        now.elapsed().as_secs_f64()
    );
    for m in [Method::C, Method::D, Method::E, Method::I, Method::K] {
        if !methods.contains(&format!("{m:?}")) {
            continue;
        }
        let settings = Settings {
            method: m,
            geometry,
            max_hops,
            paths: false,
            ..Default::default()
        };
        let mut reference = None;
        for backend in [Backend::Cpu, Backend::CubeCl, Backend::Wgpu] {
            if backend == Backend::CubeCl && !cfg!(feature = "cubecl")
                || backend == Backend::Wgpu && !cfg!(feature = "wgpu")
            {
                continue;
            }
            let engine = Engine::new(&v, settings.clone())?
                .with_acceleration(backend)
                .with_gpu_threshold(32);
            let run = || -> Result<(f64, Survey), Error> {
                let t = Instant::now();
                let s = engine.survey(
                    &site,
                    &launches,
                    &Control::default().with_timeout(Duration::from_secs(180)),
                )?;
                if s.cancelled {
                    return Err(Error::Budget);
                }
                Ok((t.elapsed().as_secs_f64(), s))
            };
            let (cold, s) = run()?;
            let hits = s.traces.iter().map(|r| r.hits.len()).sum::<usize>();
            println!(
                "{m:?} {backend:?} first={cold:.4}s hits={hits} {:?}",
                engine.acceleration_stats()
            );
            let Some(cpu): Option<&Survey> = reference.as_ref() else {
                reference = Some(s);
                continue;
            };
            if engine.acceleration_stats().gpu_legs == 0 {
                continue;
            }
            let (warm, s) = run()?;
            let mut changes = 0;
            let mut distances = Vec::new();
            let mut levels = Vec::new();
            for (x, y) in s.traces.iter().zip(&cpu.traces) {
                if x.stops != y.stops
                    || x.hits.len() != y.hits.len()
                    || x.hits
                        .iter()
                        .zip(&y.hits)
                        .any(|(p, q)| p.history != q.history)
                {
                    changes += 1;
                }
                for p in &x.hits {
                    if let Some(q) = y.hits.iter().find(|q| q.history == p.history) {
                        distances.push(p.at.distance(q.at));
                        if let (Some(a), Some(b)) = (
                            p.dbm1(&site, None, settings.mhz),
                            q.dbm1(&site, None, settings.mhz),
                        ) {
                            if a.is_finite() && b.is_finite() {
                                levels.push((a - b).abs());
                            }
                        }
                    }
                }
            }
            distances.sort_by(f64::total_cmp);
            levels.sort_by(f64::total_cmp);
            println!(
                "{m:?} {backend:?} warm={warm:.4}s differing_launches={changes} matched={}",
                distances.len()
            );
            if !distances.is_empty() {
                println!(
                    "  endpoint median={:.3}km p95={:.3}km max={:.3}km",
                    distances[distances.len() / 2],
                    distances[distances.len() * 95 / 100],
                    distances.last().unwrap()
                );
            }
            if !levels.is_empty() {
                println!(
                    "  one-watt transfer median={:.3}dB p95={:.3}dB max={:.3}dB",
                    levels[levels.len() / 2],
                    levels[levels.len() * 95 / 100],
                    levels.last().unwrap()
                );
            }
        }
    }
    Ok(())
}
