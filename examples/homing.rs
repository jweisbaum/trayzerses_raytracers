//! Short-path homing on the same synthetic field as `accelerated`.
//! Arguments in order are methods, target count, grid|chapman, angular step
//! in degrees, geometry, maximum hops and integration step in kilometres.
//!
//!     cargo run --release --example homing -- C 2 chapman 2 Section
//!     cargo run --release --features gpu --example homing -- CDEFHIJK 4 grid 1 Volume 1 20
//!
//! Timings cover one connect_batch call per fresh engine, including any
//! first device setup. J measures homing only, excluding diffraction.
use hf_raytracers::*;
use std::time::Instant;

const METHODS: &str = "CDEFHIJK";

fn regional() -> Result<Volume, Error> {
    Volume::prepare(
        vec![Source::new(Provider::Other, "regional synthetic", 0)],
        (0..=500).map(|i| 2. * i as f64).collect(),
        (37, 72),
        DensityUnit::PerM3,
        |site, heights, out| {
            for (&h, v) in heights.iter().zip(out) {
                let p = site.ecef(h);
                let u = p.unit();
                *v = Chapman {
                    fo_mhz: 8. + 1.3 * u.0 - 0.6 * u.1,
                    hm_km: 300. + 23. * u.2,
                    scale_km: 45.,
                }
                .ne(p);
            }
            Ok(Anchors::default())
        },
        &Control::default(),
    )
}

// Compare each target separately. Several roots can have identical mode
// histories, so pair the nearest launch angles first, using each root once.
fn compare(cpu: &[Connections], actual: &[Connections]) {
    let (mut paired, mut missing, mut extra, mut changed) = (0, 0, 0, 0);
    let (mut launch, mut endpoint, mut group) = (0_f64, 0_f64, 0_f64);
    for (a, b) in cpu.iter().zip(actual) {
        let mut pairs = Vec::new();
        for (i, p) in a.paths.iter().enumerate() {
            for (j, q) in b.paths.iter().enumerate() {
                if p.long_path == q.long_path && p.hit.history == q.hit.history {
                    let (u, v) = (p.hit.launch, q.hit.launch);
                    let da = (u.az_deg - v.az_deg + 180.).rem_euclid(360.) - 180.;
                    pairs.push((da.hypot(u.el_deg - v.el_deg), i, j));
                }
            }
        }
        pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut taken = vec![false; a.paths.len()];
        let mut used = vec![false; b.paths.len()];
        for (angle, i, j) in pairs {
            if taken[i] || used[j] {
                continue;
            }
            taken[i] = true;
            used[j] = true;
            let (p, q) = (&a.paths[i].hit, &b.paths[j].hit);
            paired += 1;
            launch = launch.max(angle);
            endpoint = endpoint.max(p.at.distance(q.at));
            group = group.max((p.group_km - q.group_km).abs());
        }
        missing += taken.iter().filter(|&&v| !v).count();
        extra += used.iter().filter(|&&v| !v).count();
        changed += usize::from(taken.contains(&false) || used.contains(&false));
    }
    print!(" vs_cpu changed_targets={changed} missing={missing} extra={extra} matched={paired}");
    if paired != 0 {
        print!(" max_delta_launch_deg={launch:.6} max_delta_end_km={endpoint:.6} max_delta_group_km={group:.6}");
    }
}

fn main() -> Result<(), Error> {
    let mut args = std::env::args().skip(1);
    let methods = args.next().unwrap_or_else(|| METHODS.into()).to_uppercase();
    let n: usize = args.next().map_or(Ok(1), |s| {
        s.parse().map_err(|_| Error::Invalid("target count"))
    })?;
    let field = args.next().unwrap_or_else(|| "grid".into()).to_lowercase();
    let step_deg = args.next().map_or(Ok(1.), |s| {
        s.parse().map_err(|_| Error::Invalid("angular step"))
    })?;
    let geometry = match args
        .next()
        .unwrap_or_else(|| "Volume".into())
        .to_lowercase()
        .as_str()
    {
        "section" | "2d" => Geometry::Section,
        "sweep" | "2.5d" => Geometry::Sweep,
        "volume" | "3d" => Geometry::Volume,
        _ => return Err(Error::Invalid("expected Section, Sweep or Volume")),
    };
    let max_hops = args
        .next()
        .map_or(Ok(1), |s| s.parse().map_err(|_| Error::Invalid("max hops")))?;
    let step_km = args.next().map_or(Ok(20.), |s| {
        s.parse().map_err(|_| Error::Invalid("integration step"))
    })?;
    if methods.is_empty() || !methods.chars().all(|m| METHODS.contains(m)) {
        return Err(Error::Invalid("expected one or more of CDEFHIJK"));
    }
    if n == 0 || args.next().is_some() {
        return Err(Error::Invalid("homing arguments"));
    }
    let opts = Search {
        step_deg,
        long_path: false,
        ..Search::default()
    };
    let tx = Station::at(Geo::new(40., -75.));
    let targets: Vec<_> = (0..n)
        .map(|i| {
            tx.at
                .destination(90., 1700. + 400. * i as f64 / (n - 1).max(1) as f64)
        })
        .collect();
    let now = Instant::now();
    let medium: Box<dyn Medium> = match field.as_str() {
        "grid" => Box::new(regional()?),
        "chapman" => Box::new(Chapman::default()),
        _ => return Err(Error::Invalid("expected grid or chapman")),
    };
    println!("{field} prepared={:.4}s {geometry:?} 14MHz targets={n} bearing=90deg km=1700..{:.1} max_hops={max_hops} step_deg={step_deg} step_km={step_km} miss_limit_km={}",
        now.elapsed().as_secs_f64(),tx.at.distance(targets[n-1]),opts.miss_km);
    for method in Method::ALL {
        if !methods.contains(&format!("{method:?}")) {
            continue;
        }
        let settings = Settings {
            method,
            mhz: 14.,
            geometry,
            max_hops,
            step_km,
            paths: false,
            ..Settings::default()
        };
        let mut reference: Option<Vec<Connections>> = None;
        for backend in [Backend::Cpu, Backend::CubeCl, Backend::Wgpu] {
            if backend == Backend::CubeCl && !cfg!(feature = "cubecl")
                || backend == Backend::Wgpu && !cfg!(feature = "wgpu")
            {
                continue;
            }
            let engine = Engine::new(medium.as_ref(), settings.clone())?
                .with_acceleration(backend)
                .with_gpu_threshold(1);
            let ctl = Control::default();
            let start = Instant::now();
            let found = engine.connect_batch(&tx, &targets, opts, &ctl)?;
            let elapsed = start.elapsed().as_secs_f64();
            assert_eq!(found.len(), targets.len());
            let solved = found.iter().filter(|c| !c.paths.is_empty()).count();
            let paths: usize = found.iter().map(|c| c.paths.len()).sum();
            let seeds: usize = found.iter().map(|c| c.seeds).sum();
            let limited = found.iter().filter(|c| c.limited).count();
            let mut miss = 0_f64;
            for (target, c) in targets.iter().zip(&found) {
                for p in &c.paths {
                    let gap = target.distance(p.hit.at);
                    assert!(
                        !p.long_path && gap <= opts.miss_km && (gap - p.miss_km).abs() < 1e-7,
                        "invalid homed endpoint"
                    );
                    miss = miss.max(gap);
                }
            }
            print!("{method:?} {backend:?} time={elapsed:.4}s solved={solved}/{n} paths={paths} seeds={seeds} limited={limited}");
            if paths > 0 {
                print!(" max_miss_km={miss:.6}")
            }
            if let Some(cpu) = &reference {
                compare(cpu, &found)
            } else {
                reference = Some(found)
            }
            println!(" {:?}", engine.acceleration_stats());
        }
    }
    Ok(())
}
