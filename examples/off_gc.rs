//! A synthetic link with a central path and two displaced branches.
//! Run with cargo run --release --example off_gc -- C auto
use hf_raytracers::*;
use std::sync::Arc;

struct Lens;

impl Medium for Lens {
    fn ne(&self, p: Vec3) -> f64 {
        let depression = 25. * (1. - (-0.5 * (p.2 / 60.).powi(2)).exp());
        Chapman {
            hm_km: 300. - depression,
            ..Default::default()
        }
        .ne(p)
    }
}

fn main() -> Result<(), Error> {
    let mut args = std::env::args().skip(1);
    let letter = args.next().unwrap_or_else(|| "C".into()).to_uppercase();
    let method = Method::ALL
        .into_iter()
        .find(|m| format!("{m:?}") == letter)
        .ok_or(Error::Invalid("choose a method from A through K"))?;
    let policy = match args.next().as_deref() {
        None | Some("auto") => PathPolicy::Automatic,
        Some("off") => PathPolicy::OffGreatCircleOnly,
        Some("gc") => PathPolicy::GreatCircleOnly,
        _ => return Err(Error::Invalid("choose auto, off or gc")),
    };
    let threshold_km = args.next().map_or(Ok(5.), |v| {
        v.parse().map_err(|_| Error::Invalid("threshold in km"))
    })?;
    if args.next().is_some() {
        return Err(Error::Invalid("expected method, policy and threshold"));
    }
    let engine = Engine::new(
        &Lens,
        Settings {
            method,
            geometry: Geometry::Volume,
            mhz: 14.,
            max_hops: 1,
            paths: false,
            ..Default::default()
        },
    )?;
    let tx = Station::at(Geo::new(0., 175.));
    let mut rx = Station::at(tx.at.destination(90., 1500.));
    // Suppress arrivals close to the great-circle bearing to demonstrate
    // why the shortest route need not deliver the strongest signal.
    let pattern = (0..360 * 91)
        .map(|i| {
            if (86..=94).contains(&(i % 360)) {
                -20.
            } else {
                0.
            }
        })
        .collect();
    rx.antenna = Some(Arc::new(Pattern::new(14., 0, pattern, None)?));
    let search = Search {
        long_path: false,
        off_gc: OffGreatCircle {
            policy,
            threshold_km,
            ..Default::default()
        },
        ..Default::default()
    };
    let paths = engine.connect_station(&tx, &rx, search, &Control::default())?;
    println!(
        "{method:?}  {policy:?}  threshold {threshold_km} km  {} paths  limited={}",
        paths.paths.len(),
        paths.limited
    );
    let service = Service {
        remote: Some(rx),
        ..Default::default()
    };
    let Some(b) = paths.link_budget(&tx, &service, 14.)? else {
        println!("No eligible solution found");
        return Ok(());
    };
    println!(
        "  class              azimuth   elev.   peak km    miss km    SNR dB    delay ms   modes"
    );
    for (i, p) in paths.paths.iter().enumerate() {
        let selected = if i == b.best_index { '*' } else { ' ' };
        let snr = p.hit.score(&tx, &service, 14.).unwrap().snr_db;
        let sub = if p.hit.substituted {
            " (C substitution)"
        } else {
            ""
        };
        println!(
            "{selected} {:17} {:8.2} {:7.2} {:+9.2} {:10.4} {:9.2} {:11.3}   {:?}{sub}",
            format!("{:?}", p.deviation.class),
            p.hit.launch.az_deg,
            p.hit.launch.el_deg,
            p.deviation.peak_km.unwrap(),
            p.miss_km,
            snr,
            p.hit.delay_ms(),
            p.hit.history
        );
    }
    println!(
        "* Strongest {:.2} dB    Combined {:.2} dB",
        b.strongest.snr_db, b.combined.snr_db
    );
    Ok(())
}
