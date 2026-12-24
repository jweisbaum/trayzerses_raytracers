//! Archived AU-Ray Figure 5 arrivals. These records have already been
//! filtered to successful hits. They cannot measure the rate of missed
//! or spurious returns. The three runs have independent launch coordinates.
use super::reference::Profile;
use super::*;
use crate::{Control, Engine, Launch, Medium, Method, Settings, Station};
use rayon::prelude::*;
use std::{collections::HashSet, fs, path::Path};

// Packed little-endian strike layout in pythonscripts/figure5.py.
const SAMPLES: usize = 128;
const LAUNCHES: usize = 87_840;

fn launch(row: &[u8]) -> Launch {
    let angle = |i: usize| f32::from_le_bytes(row[i..i + 4].try_into().unwrap()) as f64;
    Launch::new(angle(12), angle(8))
}

fn settings(mhz: f64, max_hops: usize) -> Settings {
    Settings {
        method: Method::L,
        mhz,
        geometry: Geometry::Volume,
        step_km: C_KM_S * 1e-6,
        tolerance: 1e-8,
        max_hops,
        paths: false,
        ..Settings::default()
    }
}

const WIDTH: usize = 81;
fn value(row: &[u8], offset: usize) -> f64 {
    f64::from_le_bytes(row[offset..offset + 8].try_into().unwrap())
}
fn mode(row: &[u8]) -> Mode {
    match row[16] as i8 {
        1 => Mode::O,
        -1 => Mode::X,
        _ => panic!("unknown mode"),
    }
}
fn direction(row: &[u8]) -> Vec3 {
    Vec3(value(row, 41), value(row, 49), value(row, 57)).unit()
}

fn position(row: &[u8]) -> Geo {
    Geo::new(value(row, 17), value(row, 25))
}

// Isolate the ground calculation from trajectory and launch rounding errors.
// Replay each bounce using the incoming direction recorded in the archive.
fn reflected(env: &Profile, r: &[u8]) -> Mode {
    let at = position(r);
    let p = at.ecef(0.);
    let n = p.unit();
    let d = direction(r);
    let mhz = value(r, 0) / 1e6;
    let incoming = polarization(env, p, d, mhz, mode(r));
    let surface = env.ground(at).fresnel(mhz, d.dot(n));
    let reflected = (d - n * (2. * d.dot(n))).unit();
    dominant(mode(r), |m| {
        crate::radio::conversion(incoming, surface, polarization(env, p, reflected, mhz, m))
    })
}
fn median(set: &mut [f64]) -> f64 {
    set.sort_by(f64::total_cmp);
    (set[(set.len() - 1) / 2] + set[set.len() / 2]) * 0.5
}

#[test]
#[ignore = "set AU_RAY_DEMO to the extracted Zenodo 15301110 directory"]
fn figure_5_first_returns() {
    let root = std::env::var_os("AU_RAY_DEMO").expect("see AURAY.md");
    let dir = Path::new(&root);
    let data = fs::read(dir.join("pythonscripts/publication_data/photonmap_4-5MHz_WFWC_0hop.bin"))
        .unwrap();
    assert_eq!(data.len(), 305_068 * WIDTH);
    // Each 4 MHz launch is identified by the two packed f32 angles. The
    // two modes can return independently. Count each angle pair only once.
    let launches = data
        .chunks_exact(WIDTH)
        .filter(|row| row[..8] == 4e6_f64.to_le_bytes())
        .map(|row| &row[8..16])
        .collect::<HashSet<_>>()
        .len();
    assert_eq!(launches, LAUNCHES);
    // With isotropic launch and equal O/X power, test the hypothesis that
    // the 4 MHz returns account for every launch and the 5 MHz run used
    // the same count. Neither count can be inferred from 5 MHz hits alone.
    let normalization_db = 10. * (2. * launches as f64).log10();
    println!("Figure 5 has {launches} distinct 4 MHz launch pairs. The implied loss offset is {normalization_db:.6} dB.");
    let mut profile = Profile::load(dir);
    let tx = Geo::new(60.2, 24.9);
    let control = Control::default();
    for (lat, lon, field, median_limit, p95_limit) in [
        (-80.31, 107.38, 30.4, 0.06, 0.4),
        (-80.59, 107.32, 29.6, 1.5, 10.0),
    ] {
        profile.pole = Geo::new(lat, lon).ecef(0.).unit() * (field * 1e-6);
        let mut gap = [0.; SAMPLES];
        let mut angle = [0.; SAMPLES];
        let mut delay = [0.; SAMPLES];
        let mut loss = [0.; SAMPLES];
        let mut counts = [0; 4];
        for i in 0..SAMPLES {
            // Even spacing across both frequency blocks. The packed schema
            // is defined in the demo's pythonscripts/figure5.py.
            let index = i * (data.len() / WIDTH) / SAMPLES;
            let record = &data[index * WIDTH..(index + 1) * WIDTH];
            let double = |off| value(record, off);
            let mhz = double(0) / 1e6;
            let l = launch(record);
            let mode = mode(record);
            assert!(mhz == 4. || mhz == 5.);
            counts[2 * (mhz as usize - 4) + usize::from(mode == Mode::X)] += 1;
            let hit = position(record);
            assert!(hit.valid() && double(33).abs() < 1e-3);
            let velocity = direction(record);
            let engine = Engine::new(&profile, settings(mhz, 1)).unwrap();
            let ray = leg(
                &engine.context(&control),
                tx.ecef(0.001),
                tx.direction(l.az_deg, l.el_deg),
                mode,
            );
            assert_eq!(ray.stop, Stop::Ground, "Figure 5 row {index}, {field} µT");
            assert_eq!(
                ray.arrival_mode,
                Some(mode),
                "Figure 5 row {index}, {field} µT"
            );
            gap[i] = Geo::from_ecef(ray.end).distance(hit);
            angle[i] = ray
                .direction
                .cross(velocity)
                .norm()
                .atan2(ray.direction.dot(velocity))
                .to_degrees();
            // AdB is a signed photon power including launch normalization.
            loss[i] = -double(65) - ray.absorption_db.unwrap();
            delay[i] = (double(73) - ray.group_km / C_KM_S) * 1e6;
        }
        assert_eq!(counts, [38, 36, 26, 28]);
        let center = median(&mut gap);
        let p95 = gap[SAMPLES * 95 / 100];
        let angular = median(&mut angle);
        let dt = median(&mut delay);
        let db = median(&mut loss);
        let mut residual = loss.map(|d| (d - normalization_db).abs());
        let absolute_db = median(&mut residual);
        println!(
            "Figure 5, {field} µT, {SAMPLES} returns. Horizontal error (km) median {center:.5}, p95 {p95:.5}, max {:.5}. Median arrival direction error {angular:.5}°. Archive minus Rust median delay {dt:.4} µs and loss magnitude {db:.5} dB.",
            gap[SAMPLES - 1],
        );
        println!("After launch normalization the median absolute loss difference is {absolute_db:.5} dB.");
        assert!(gap.iter().chain(angle.iter()).all(|x| x.is_finite()));
        assert!(loss.iter().chain(delay.iter()).all(|v| v.is_finite()));
        assert!(absolute_db < if field == 30.4 { 0.005 } else { 0.2 });
        assert!(
            (20.0..40.0).contains(&dt),
            "unexpected archive delay offset {dt} µs"
        );
        assert!(center < median_limit && p95 < p95_limit);
        assert!(angular < 0.02);
    }
}

#[test]
#[ignore = "set AU_RAY_DEMO to the extracted Zenodo 15301110 directory"]
fn figure_5_reflections() {
    let root = std::env::var_os("AU_RAY_DEMO").expect("see AURAY.md");
    let dir = Path::new(&root);
    let mut env = Profile::load(dir);
    env.pole = Geo::new(-80.31, 107.38).ecef(0.).unit() * 30.4e-6;
    let mut tx = Station::at(Geo::new(60.2, 24.9));
    tx.height_m = 1.;
    let ctl = Control::default();
    // Equal isotropic O/X launch weights and the direction count verified in photons.rs.
    let norm = 10. * (2. * LAUNCHES as f64).log10();
    for (turns, records) in [(1, 608_415), (2, 908_868)] {
        let file = format!("pythonscripts/publication_data/photonmap_4-5MHz_WFWC_{turns}hop.bin");
        let bytes = fs::read(dir.join(file)).unwrap();
        assert_eq!(bytes.len(), records * WIDTH);
        let legs = turns + 1;
        // The key is (frequency, elevation, azimuth). A full group consists of
        // all O-launch arrivals followed by all X-launch arrivals in hop order.
        let rows: Vec<_> = bytes.chunks_exact(WIDTH).collect();
        let pairs: Vec<_> = rows
            .chunk_by(|a, b| a[..16] == b[..16])
            .filter(|g| g.len() == 2 * legs)
            .collect();

        let mut flips = vec![];
        let mut changes = 0;
        for g in &pairs {
            assert_eq!((mode(g[0]), mode(g[legs])), (Mode::O, Mode::X));
            let before = changes;
            for branch in g.chunks_exact(legs) {
                for w in branch.windows(2) {
                    assert!(value(w[0], 73) < value(w[1], 73));
                    assert_eq!(reflected(&env, w[0]), mode(w[1]));
                    changes += usize::from(mode(w[0]) != mode(w[1]));
                }
            }
            if changes > before {
                flips.push(*g);
            }
        }
        let expected = if turns == 1 {
            (139_878, 15, 15)
        } else {
            (138_376, 36, 53)
        };
        assert_eq!((pairs.len(), flips.len(), changes), expected);
        println!(
            "Local replay of Figure 5 {turns}hop.bin matched {} transitions including {changes} mode changes.",
            2 * turns * pairs.len()
        );
        let engine = |mhz| Engine::new(&env, settings(mhz, legs)).unwrap();
        let engines = [engine(4.), engine(5.)];
        // Sample launch pairs evenly, then challenge every mode-changing
        // history separately. Only matched histories enter error statistics.
        let systematic = (0..48).map(|i| pairs[i * pairs.len() / 48]).collect();
        for (name, sample) in [("systematic", systematic), ("switch", flips)] {
            let traces: Vec<_> = sample
                .par_iter()
                .map(|g| {
                    let r = g[0];
                    let launch = launch(r);
                    let engine = match value(r, 0) {
                        4e6 => &engines[0],
                        5e6 => &engines[1],
                        hz => panic!("unexpected Figure 5 frequency {hz}"),
                    };
                    engine
                        .survey(&tx, &[launch], &ctl)
                        .unwrap()
                        .traces
                        .pop()
                        .unwrap()
                })
                .collect();
            let (mut errors, mut angles, mut loss, mut dt) = (vec![], vec![], vec![], vec![]);
            let (mut tested, mut returned) = (0, 0);
            for (g, trace) in sample.iter().zip(traces) {
                for branch in g.chunks_exact(legs) {
                    let first = mode(branch[0]);
                    if name == "switch" && branch.iter().all(|r| mode(r) == first) {
                        continue;
                    }
                    tested += 1;
                    let Some(hit) = trace
                        .hits
                        .iter()
                        .find(|h| h.history[0] == first && h.hops == legs)
                    else {
                        continue;
                    };
                    returned += 1;
                    if (0..legs).any(|i| {
                        hit.legs[i].arrival_mode.unwrap_or(hit.history[i]) != mode(branch[i])
                    }) {
                        continue;
                    }
                    let r = branch[turns];
                    errors.push(hit.at.distance(position(r)));
                    let d = hit.legs[turns].direction;
                    let v = direction(r);
                    angles.push(d.cross(v).norm().atan2(d.dot(v)).to_degrees());
                    loss.push((-value(r, 65) - norm - hit.absorption_db - hit.ground_db).abs());
                    dt.push((value(r, 73) - hit.group_km / C_KM_S) * 1e6);
                }
            }
            let matching = errors.len();
            println!("{name} sample, {tested} branches, {returned} returned, {matching} matched mode histories.");
            assert!(matching > 0);
            let p95 = matching * 95 / 100;
            let gap = median(&mut errors);
            let angle = median(&mut angles);
            let db = median(&mut loss);
            let delay = median(&mut dt);
            println!(
                "Matched paths have median gap {gap:.5} km (p95 {:.5}, max {:.5}) and median arrival error {angle:.5}°.",
                errors[p95], errors[matching-1]
            );
            println!(
                "Median absolute loss error {db:.5} dB (p95 {:.5}, max {:.5}) and delay bias {delay:.5} µs.",
                loss[p95], loss[matching-1]
            );
            if name == "systematic" {
                assert_eq!((tested, returned, matching), (96, 96, 96));
                assert!(gap < 0.2 && errors[p95] < 1. && angle < 0.01);
                assert!(db < 0.01 && loss[p95] < 0.05);
            } else {
                // Count histories even when the final position is far from
                // the archived endpoint on these sensitive trajectories.
                assert_eq!(tested, if turns == 1 { 15 } else { 36 });
                assert!(matching >= if turns == 1 { 12 } else { 24 });
            }
        }
    }
}
