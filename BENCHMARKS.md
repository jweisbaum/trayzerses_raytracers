# Original forward survey timings

These measurements predate the CPU and optional GPU changes. See [the acceleration guide](ACCELERATION.md) for the newer gridded comparisons.

These measurements cover one call to `Engine::survey` per row on a shared Intel Core i9-9980HK Mac with 64 GiB RAM, macOS 15.6.1, Rust 1.97.1 for x86_64-apple-darwin and 16 Rayon threads. The example creates a fresh engine for each row and initializes the shared worker pool before timing. Timings include ray tracing, ground reflections, loss bookkeeping and recording results. They exclude compilation, field preparation, map rasterization, receiver scoring and link fitting.

Run the full comparison from the crate directory with

```sh
cargo run --release --offline --example benchmark
```

The transmitter sits at 37° N, 115° W on the surface. Each job uses 14 MHz and the synthetic spherical Chapman layer with 8 MHz critical frequency, 300 km peak, 45 km scale height and 1,000 km ceiling. The default magnetic dipole varies geographically. The medium uses empirical loss and uniform land. The default integration tolerance is 1e-6 and maximum nominal step is 20 km.

* Section retains paths for 90 launches at azimuth 60° and elevations 1° through 90°.
* Sweep and Volume use 180 azimuths from 0° to 358° every 2°, each with elevations 1° through 26°. They retain hits with path coordinates disabled.
* Each launch gets up to eight hops, except for I which gets three because reflection can branch. D and I both start with two magnetoionic modes. A hit counts a ground arrival, including intermediate hops and individual mode histories.
* G supports constrained sections and sweeps. F and J use separate workflows outside this forward survey.

## Measured wall time

One run per case, in seconds. The same machine was running other work. Repeated runs can differ, especially for short sections. The example prints additional counters as CSV.

| Method | Section s | Hits | Sweep s | Hits | Volume s | Hits |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.0201 | 240 | 3.399 | 37,440 | 3.198 | 37,440 |
| B | 0.0249 | 240 | 3.113 | 37,440 | 5.962 | 37,440 |
| C | 0.0373 | 240 | 4.725 | 37,440 | 5.997 | 37,440 |
| D | 0.1621 | 488 | 24.904 | 74,880 | 25.298 | 74,880 |
| E | 0.0919 | 240 | 15.775 | 37,440 | 12.583 | 37,440 |
| G | 0.0043 | 240 | 0.151 | 37,440 | — | — |
| H | 0.0048 | 240 | 0.371 | 37,440 | 0.416 | 37,440 |
| I | 0.1524 | 423 | 28.432 | 65,511 | 27.294 | 65,511 |

There were no numerical, missing-input, unsupported, cancellation or budget stops in these rows. No hit reported a solver substitution. For Section, the scalar methods recorded 60 escapes each, D had 119 and I had 121. All Sweep and Volume launches returned. I pruned weak branches for 9 of 4,680 launches in each of those two jobs, using the default power fraction cutoff of 1e-9. The longest accumulated surface distances were about 26,000 km at eight hops and 9,900 km for I.

The symmetric density field permits radial differentiation and efficient repeated-angle calculations, particularly G's table reuse. A geographically varying, interpolated field can cost substantially more. Accuracy, end-to-end map latency and performance on other machines require separate measurements.

## Longer paths

The third optional argument changes the hop limit for methods other than I. A separate run used

```sh
cargo run --release --offline --example benchmark -- C Volume 13
```

This took 25.426 s for 4,680 launches, 60,840 evaluated legs and 60,660 hits. The 180 lowest-elevation launches each reached the 40,100 km surface-distance cap on hop 13. The longest retained ground hit was 39,668.6 km. The cap suppresses hits beyond it.

The integer-elevation launch grid skips the narrow range that lands just past one circumference. A separate `cargo test --offline full_circuit_matches_radial_quadrature` check uses elevation 1.84° and azimuth 60°. It requires 13 hits with a final cumulative distance beyond one Earth circumference (about 40,030 km), with method C in Volume agreeing with independent spherical quadrature G to within 1 km in landing position, surface distance and group range.

## Map and link example

The [propagation example](examples/propagation.rs) also measures end-to-end computation on the same Mac. Run it from the crate directory with

```sh
cargo run --locked --release --offline --example propagation -- output
```

The 3D map uses C at 14 MHz and 100 W with isotropic antennas from 40° N, 75° W. The synthetic Chapman layer varies geographically. Its peak frequency is `8 + 1.3x − 0.6y` MHz and the peak height is `300 + 23z` km, where x, y and z are the components of the Earth-centered unit position vector. There are 180 bearings, 26 elevations from 0.5° to 89°, up to eight hops and 72,000 output cells. The wall clock covers tracing, losses, rasterization and radio scoring, excluding serialization and plotting.

Three runs took 4.29 s, 5.82 s and 7.80 s. The last run repeated the original two CSVs and two SVGs byte for byte. They provided estimates in 68,113 cells. The remaining 3,887 lacked support. The triangulation rejected 1,327 triangles. The output covers a polar grid out to the antipode. A cell with a signal estimate can still be below the receive threshold.

The section plot and example report use a separate, horizontally uniform Chapman profile and up to three hops. The WSPR-like fit took 0.10–0.15 s in those runs. It found two plausible launch elevations near 22.54° and 30° for a synthetic target 1,238.18 km east and flagged the result as ambiguous. These results test computation and branch recovery. They do not measure prediction error on real links.
