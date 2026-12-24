//! Optional validation against the AU-Ray example outputs from
//! Zenodo 15301110. No original executable is needed.
use super::*;
use crate::{Control, Engine, Medium, Method, Settings, Soil};
use std::{fs, path::Path};

pub(super) struct Profile {
    ne: Vec<f64>,
    nu: Vec<f64>,
    pub(super) pole: Vec3,
}

impl Profile {
    pub(super) fn load(dir: &Path) -> Self {
        Self {
            ne: grid(dir, "dens"),
            nu: grid(dir, "colls"),
            pole: Vec3::default(),
        }
    }
}

fn grid(dir: &Path, name: &str) -> Vec<f64> {
    let file = dir.join(format!("input/userdefined/3D/3D{name}_20090301T12.txt"));
    let text = fs::read_to_string(file).unwrap();
    let values: Vec<_> = text
        .lines()
        .skip(6)
        .flat_map(|row| row.split_ascii_whitespace().skip(1))
        .map(|v| v.parse::<f64>().unwrap())
        .collect();
    assert_eq!(values.len(), 181 * 181 * 130);
    values
}

// The demo has a 1° × 2° grid, including the duplicate longitude, and
// heights of 0, 60, 65, ..., 700 km. Interpolate in geographic coordinates.
fn sample(grid: &[f64], p: Vec3) -> f64 {
    let at = Geo::from_ecef(p);
    let h = p.norm() - EARTH;
    let x = (at.lon + 180.) / 2.;
    let y = at.lat + 90.;
    let z = if h < 60. {
        h / 60.
    } else {
        1. + (h - 60.) / 5.
    };
    let (i, j, k) = (x as usize, y as usize, z as usize);
    let interp = |a, b, t| a + (b - a) * t;
    let col = |i: usize, j: usize| {
        let off = (j * 181 + i) * 130 + k;
        interp(grid[off], grid[off + 1], z - k as f64)
    };
    let row = |j| interp(col(i, j), col(i + 1, j), x - i as f64);
    interp(row(j), row(j + 1), y - j as f64)
}

impl Medium for Profile {
    fn ne(&self, p: Vec3) -> f64 {
        sample(&self.ne, p)
    }
    fn collision_hz(&self, p: Vec3) -> Option<f64> {
        Some(sample(&self.nu, p))
    }
    fn field(&self, p: Vec3) -> Vec3 {
        let up = p.unit();
        (3. * self.pole.dot(up) * up - self.pole) * (EARTH / p.norm()).powi(3)
    }
    fn ground(&self, _: Geo) -> Soil {
        // Ground properties from the demo configurations.
        Soil {
            sigma: 0.01,
            epsilon: 30.,
        }
    }
    fn top_km(&self) -> f64 {
        600.
    }
}

#[test]
#[ignore = "set AU_RAY_DEMO to the extracted Zenodo 15301110 directory"]
fn published_examples() {
    let root = std::env::var_os("AU_RAY_DEMO").expect("see AURAY.md");
    let dir = Path::new(&root);
    let mut profile = Profile::load(dir);
    // The two dipole presets in the archive differ. Use the archived
    // publication data as the common reference, see AURAY.md.
    for (lat, lon, strength, max_gap, max_apex) in [
        (-80.31, 107.38, 30.4e-6, 0.35, 0.4),
        (-80.59, 107.32, 29.6e-6, 16., 1.6),
    ] {
        profile.pole = Geo::new(lat, lon).ecef(0.).unit() * strength;
        let mut farthest = 0_f64;
        let mut highest = 0_f64;
        let mut count = 0;
        for (mode, name, rays) in [
            (Mode::O, "freq", 11),
            (Mode::O, "el", 8),
            (Mode::O, "az", 8),
            (Mode::O, "O_WFWC", 8),
            (Mode::X, "X_WFWC", 8),
            (Mode::Scalar, "O_NFWC", 8),
        ] {
            let file = dir.join(format!("pythonscripts/publication_data/rout_{name}.txt"));
            let table = fs::read_to_string(file).unwrap();
            let sections = table.split("# ").skip(1);
            assert_eq!(sections.clone().count(), rays);
            for section in sections {
                let mut lines = section.lines();
                let mut launch = lines
                    .next()
                    .unwrap()
                    .split_ascii_whitespace()
                    .map(|v| v.parse::<f64>().unwrap());
                let mhz = launch.next().unwrap() * 1e-6;
                let elevation = launch.next().unwrap();
                let azimuth = launch.next().unwrap();
                let reference = lines.filter(|line| !line.trim().is_empty()).map(|row| {
                    let mut xyz = row
                        .split_ascii_whitespace()
                        .map(|v| v.parse::<f64>().unwrap() / 1000.);
                    Vec3(
                        xyz.next().unwrap(),
                        xyz.next().unwrap(),
                        xyz.next().unwrap(),
                    )
                });
                let mut apex = 0_f64;
                let last = reference
                    .inspect(|p| apex = apex.max(p.norm() - 6371.))
                    .last()
                    .unwrap();
                let tx = Geo::new(60.2, 24.9);
                let cfg = Settings {
                    method: Method::L,
                    mhz,
                    geometry: Geometry::Volume,
                    step_km: C_KM_S * 1e-6,
                    tolerance: 1e-8,
                    max_hops: 1,
                    paths: false,
                    ..Settings::default()
                };
                let engine = Engine::new(&profile, cfg).unwrap();
                let predicted = leg(
                    &engine.context(&Control::default()),
                    tx.ecef(0.001),
                    tx.direction(azimuth, elevation),
                    mode,
                );
                let gap = Geo::from_ecef(last).distance(Geo::from_ecef(predicted.end));
                let delta = (predicted.apex.norm() - EARTH - apex).abs();
                let target = if last.norm() > 6800. {
                    Stop::Escape
                } else {
                    Stop::Ground
                };
                println!("{name} {mhz} MHz az {azimuth}° el {elevation}° {target:?} offset {gap:.3} km, peak error {delta:.3} km");
                assert_eq!(predicted.stop, target);
                assert!(predicted
                    .absorption_db
                    .is_some_and(|loss| loss > 0. && loss.is_finite()));
                assert!(gap.is_finite() && delta.is_finite());
                count += 1;
                farthest = farthest.max(gap);
                highest = highest.max(delta);
            }
        }
        assert!(farthest < max_gap && highest < max_apex);
        println!("{strength} T {count} cases, largest horizontal error {farthest:.4} km, largest peak error {highest:.4} km");
    }
}
