//! Optional source for the one-hop reference values in ../k_reference.rs.
//! Regeneration requires the original independent Rust port. Link its
//! src/pharlap directory as tests/fixtures/pharlap, then run from the crate root.
//!
//!     rustc --edition=2021 -O tests/fixtures/k_generate.rs -o target/k_generate
//!     target/k_generate
//!
//! Deliberately independent of the hf-raytracers crate. The fixture uses
//! the existing Rust dashboard port of PHaRLAP 4.7.4 only.
#[rustfmt::skip]
#[path = "pharlap/mod.rs"]
mod pharlap;
use pharlap::{
    raytrace2d::{field, raytrace_2d_ray, Iono2d},
    raytrace3d::{field3, raytrace_3d_ray, Geomag3d, Iono3d},
};

fn main() {
    let mut volume = Iono3d::zeros(7, 11, 401, -15., 5., -10., 5., 0., 1.5);
    let mut line = Iono2d::zeros(401, 41, 0., 1.5, 100.);
    let mut b = Geomag3d::zeros(7, 11, 9, -15., 5., -10., 5., -100., 100.);
    b.bx.fill(15e-6);
    b.by.fill(10e-6);
    b.bz.fill(30e-6);
    for j in 0..401 {
        let height = j as f64 * 1.5;
        let layer = |z: f64| (0.5 * (1. - z - (-z).exp())).exp();
        // The dashboard stores electron density in cm^-3.
        let ne = 1.24e6 * (layer((height - 300.) / 50.) + 0.015 * layer((height - 110.) / 12.));
        let nu = 1e7 * ((60. - height) / 12.).exp() + 500.;
        for x in 0..line.n_rng {
            let i = x * line.n_ht + j;
            line.en[i] = ne;
            line.en5[i] = ne;
            line.col_freq[i] = nu;
        }
        for x in 0..volume.num_lon {
            for y in 0..volume.num_lat {
                let i = volume.idx(j, x, y);
                volume.en[i] = ne;
                volume.en5[i] = ne;
                volume.col_freq[i] = nu;
            }
        }
    }
    for el in [12., 26., 60.] {
        let r = raytrace_2d_ray(0., 0., el, 90., 14., 1, 0.01, 5., 1e-8, &line, 0);
        let row = r.hops[0];
        let vals = [
            field::LAT,
            field::LON,
            field::GROUND_RANGE,
            field::GROUP_RANGE,
            field::PHASE_PATH,
            field::TOTAL_ABSORPTION,
            field::GEOMETRIC_PATH_LENGTH,
        ]
        .map(|i| row[i]);
        println!("Section {el} label {} {vals:.9?}", r.labels[0]);
        for mode in [0, 1, -1] {
            let r3 = raytrace_3d_ray(
                0., 0., 0., el, 90., 14., mode, 1, 0.01, 5., 1e-8, &volume, &b,
            );
            let row = r3.hops[0];
            let vals = [
                field3::LAT,
                field3::LON,
                field3::GROUND_RANGE,
                field3::GROUP_RANGE,
                field3::PHASE_PATH,
                field3::TOTAL_ABSORPTION,
                field3::GEOMETRIC_PATH_LENGTH,
            ]
            .map(|i| row[i]);
            println!("Volume {el} {mode} label {} {vals:.9?}", r3.labels[0]);
        }
    }
}
