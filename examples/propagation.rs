use hf_raytracers::*;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    time::{Duration, Instant},
};
// A smooth synthetic longitudinal and latitudinal variation for the volume map.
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
    fn provenance(&self) -> String {
        "Synthetic varying Chapman F2".into()
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .unwrap_or_else(|| "output".into()),
    );
    std::fs::create_dir_all(&dir)?;
    let ion = Chapman::default();
    let tx = Station::at(Geo::new(40., -75.));
    let rx = Station::at(tx.at.destination(90., 1238.18115646));
    let svc = Service::default();
    let settings = Settings {
        method: Method::C,
        geometry: Geometry::Volume,
        max_hops: 8,
        paths: false,
        ..Default::default()
    };
    let engine = Engine::new(&Regional, settings)?;
    let grid = Grid::default();
    let control =
        Control::default().on_progress(|p| eprintln!("{:?} {} / {}", p.stage, p.done, p.total));
    let start = Instant::now();
    let map = engine.map(&tx, &svc, &grid, &control)?;
    let n = map.cells.iter().flatten().count();
    println!("14 MHz synthetic 3D raster, {:.3} s, {} of {} cells supported, {} rejected triangles, incomplete={}",start.elapsed().as_secs_f64(),n,map.cells.len(),map.rejected_triangles,map.incomplete);
    std::fs::write(
        dir.join("snr.svg"),
        snr_svg(
            &map,
            "Synthetic F2 model  ·  14 MHz  ·  100 W  ·  Isotropic antennas  ·  2.5 kHz bandwidth",
        )?,
    )?;
    let mut out = BufWriter::new(File::create(dir.join("coverage.csv"))?);
    map.csv(&mut out)?;
    out.flush()?;
    let s = Settings {
        method: Method::C,
        max_hops: 3,
        ..Default::default()
    };
    let engine = Engine::new(&ion, s)?;
    let fan: Vec<_> = (0..90).map(|i| Launch::new(90., 0.5 + i as f64)).collect();
    let rays = engine.survey(&tx, &fan, &Control::default())?;
    let mut paths = BufWriter::new(File::create(dir.join("section.csv"))?);
    writeln!(
        paths,
        "launch_deg,hop,ground_km,height_km,latitude,longitude"
    )?;
    for t in &rays.traces {
        let mut d = 0.;
        for hit in &t.hits {
            let leg = hit.legs.last().unwrap();
            for &p in &leg.path {
                let pt = Geo::from_ecef(p);
                writeln!(
                    paths,
                    "{},{},{:.6},{:.6},{:.6},{:.6}",
                    t.launch.el_deg,
                    hit.hops,
                    d + Geo::from_ecef(leg.path[0]).distance(pt),
                    p.norm() - EARTH,
                    pt.lat,
                    pt.lon
                )?;
            }
            d += leg.range_km;
        }
    }
    paths.flush()?;
    std::fs::write(dir.join("section.svg"), section_svg(&rays, 6000., 500.)?)?;
    let r = Report {
        network: Network::Wspr,
        utc: 0,
        tx: tx.clone(),
        rx: rx.clone(),
        khz: 14_000.,
        power_dbm: Some(37.),
        snr_db: Some(-8.),
        count: 1,
        uncertainty_km: 5.,
    };
    let now = Instant::now();
    let fit = engine.fit(
        &r,
        &svc,
        Search::default(),
        &Control::default().with_timeout(Duration::from_secs(29)),
    )?;
    println!(
        "Synthetic WSPR-like example in {:.3} s, ambiguous={}, limited={}",
        now.elapsed().as_secs_f64(),
        fit.ambiguous,
        fit.limited
    );
    for alt in &fit.alternatives {
        let h = &alt.connection.hit;
        println!(
            "{} hop(s) at {:.3}°, {:.3} ms, miss {:.4} km, minimum {:.4} W",
            h.hops,
            h.launch.el_deg,
            h.delay_ms(),
            alt.connection.miss_km,
            alt.required_w
        )
    }
    Ok(())
}
