# HF raytracers

`hf-raytracers` is the cross-platform Rust library Trayzers uses for HF ionospheric raytracing. It models terrestrial skywave paths, builds signal maps and ranks amateur radio reception candidates. The sixteen methods A–P share one interface for stations, launch angles, frequencies, ground, terrain and receiver searches. It runs offline on the CPU with Rayon and takes an immutable atmosphere from the caller. GPU support is optional. The demo supplies its own synthetic atmosphere.

[Example SNR map](demo/snr.svg) · [Section plot](demo/section.svg) · [Map data](demo/coverage.csv) · [Ray coordinates](demo/section.csv) · [Acceleration guide and measurements](ACCELERATION.md) · [Earlier CPU timings](BENCHMARKS.md)

## Run it

Use current stable Rust. From this directory run

```sh
cargo build --release --locked
cargo test --release --locked
cargo run --release --locked --example propagation -- output
cargo run --release --locked --example benchmark -- C Volume 13
cargo doc --locked --no-deps --open
```

Once the dependencies are cached, add `--offline` to Cargo commands before any `--` separator. The [propagation example](examples/propagation.rs) writes two SVGs and two CSVs to the selected directory. It then fits a synthetic WSPR-like report and prints the competing arrivals. The [benchmark](examples/benchmark.rs) runs the complete forward comparison when called without arguments.

## External raytracers

The [Trayzers app](https://github.com/jweisbaum/trayzers) uses this crate
from a sibling checkout named `trayzerses_raytracers`. For a caller-supplied
solver, implement [`ExternalSolver`](src/engine/external.rs), return it from
`Medium::external`, and select `Method::External(key, both_modes)`. The key
identifies the registration and the flag enables both O and X propagation.
The solver receives batched launches and returns one leg per launch in
order. The engine handles ground reflections, further hops and scoring.
`Method::ALL` includes only the sixteen built-in methods. Trayzers provides
the [Python adapter](https://github.com/jweisbaum/trayzers/blob/main/docs/python-raytracers.md).

## Acceleration

All sixteen methods use the optimized CPU implementation by default. To try the GPU, build with `--features gpu` and set `.with_acceleration(Backend::Auto)` on an engine. Auto tries CubeCL, then direct wgpu, then the CPU. Use `Backend::Gpu` to require GPU acceleration or `Backend::Cpu` to keep calculations on the CPU. The [acceleration guide](ACCELERATION.md) covers eligibility, accuracy, timing and fallback. Run `cargo run --release --locked --features gpu --example accelerated -- CDI 12` to compare hardware paths against the CPU on your machine.

Use [`FrequencyBatch`](ACCELERATION.md#multiple-frequencies) to run surveys or receiver searches across carriers with shared GPU work or parallel CPU execution.

A–E, G–I and K–P support plotted and compact device surveys in all three geometries. E estimates spreading from neighboring rays. G uses C in a horizontally varying volume. [Homing](HOMING.md) describes which methods can also converge on the GPU and which use accelerated launch estimates. All methods can use `readings` on one-watt transfers. Use `score_raster` for power and receiver changes, and `survey_adaptive` for extra launch directions. These features preserve the source grid and height knots.

## Choose a method

Start with C for general maps. Use D for magnetic splitting and E to check focusing. For a difficult link, compare the ordinary launch search with F. Use J for a local skip edge once a high and low pair exists.

The 2D notes apply to `Geometry::Section` (one vertical great-circle plane) and `Sweep` (independent sections at multiple bearings, or 2.5D). The 3D notes apply to `Geometry::Volume`, which allows out-of-plane bending in Earth-centered coordinates.

The magnetic field column shows whether a nonzero field affects ray propagation through the ordinary (O) and extraordinary (X) modes. Each citation links to the method’s full set of [references](REFERENCES.md).

| Method | What it computes | 2D notes | 3D notes | Includes Magnetic Field | Main entry point | Limits | References |
|---|---|---|---|---|---|---|---|
| A | Segmented quasi-parabolic arcs with displaced local shells | Fits shells to vertical and along-track gradients | Cross-track gradients also tilt the shells | No | `survey`, `map` | Local density fit can lose small features | [Norman & Cannon (1997, 1999)](REFERENCES.md#a--segmented-quasi-parabolic-shells) |
| B | Piecewise affine electron density and analytic motion inside each simplex | Traces through triangles | Traces through tetrahedra | No | `survey`, `map` | Mesh resolution matters for thin layers | [Kaiser (2000)](REFERENCES.md#b--affine-density-on-simplices) |
| C | Scalar Hamiltonian, adaptive Dormand–Prince 5(4) and continuous event location | Projects the density gradient into the section | Uses the full density gradient | No | `survey`, `map` | Omits magnetoionic splitting | [Dormand & Prince (1980)](REFERENCES.md#c--scalar-hamiltonian) |
| D | Direction-dependent cold Appleton–Hartree dispersion with ordinary and extraordinary rays | Constrains both modes to the section | O and X can bend out of plane independently | Yes | `survey`, `map` | Unresolved multiple roots stop the trace | [Haselgrove & Haselgrove (1960)](REFERENCES.md#d--magnetoionic-hamiltonian) |
| E | Scalar trajectories plus derivatives with respect to launch direction, reflected across hops | Accounts for how the section rotates with bearing | Tracks spreading in two transverse directions | No | `survey`, `map` | Geometrical spreading fails at a caustic | [Nickisch (1988)](REFERENCES.md#e--dynamic-ray-tubes) |
| F | Direct variational stationary paths with a damped block Newton solve and independent forward verification | Adjusts each free knot along one in-plane axis | Adjusts each free knot along two axes, allowing lateral paths | No | `connect`, `fit` | Needs an endpoint, finite initial guesses | [Coleman (2011)](REFERENCES.md#f--variational-point-to-point-tracing) |
| G | Spherical Snell quadrature and reuse of matching radial orbits | Checks launch, midpoint and end profiles in varying layers | Uses Snell in stratified volumes and C otherwise | No | `survey`, `map` | Substituted legs carry `substituted = true` | [Kelso (1968)](REFERENCES.md#g--spherical-snell-quadrature) |
| H | Adiabatic averaged propagation with transverse bending | Conserves radial action along the section | Adds sideways bending at each orbital phase | No | `survey`, `map` | Smoothly varying layers, check sharp changes with C | [Popov (2020)](REFERENCES.md#h--adiabatic-averaged-propagation) |
| I | Magnetoionic trajectories with polarized Fresnel reflection and O→O, O→X, X→O and X→X histories | Keeps reflected branches in the section | Each reflected branch can follow a different bearing | Yes | `survey`, `map` | Approximate polarization and finite branch budget | [Fontell (2018, §4.7)](REFERENCES.md#i--polarized-branching-at-ground-reflections) |
| J | Uniform Airy diffraction for an isolated pair, with spatial and passband averaging | Pairs rays adjacent in launch elevation | Pairs nearest launch directions and checks for a fold | No | `diffraction` | Local scalar fold, needs two verified rays, excludes cusps | [Ludwig (1966)](REFERENCES.md#j--uniform-airy-diffraction-at-a-fold) |
| [K](K.md) | PHaRLAP-like tracing with Bogacki–Shampine 5(4) integration | Scalar Coleman equations | Haselgrove equations for separate O and X rays | 3D only | `survey`, `map`, `connect`, `fit` | Spherical Earth, no mode conversion | [Cervera & Harris (2014)](REFERENCES.md#k--pharlap-like) |
| [L · AU-Ray](AURAY.md) | Appleton–Hartree and Booker Hamiltonians with Cash–Karp integration | Projects both modes into the section | Evolves position and wave vector freely | Yes | `survey`, `map`, `connect`, `fit` | Keeps the stronger reflected mode at each ground bounce | [Hirvonen et al. (2025)](REFERENCES.md#l--au-ray) |
| [M · IONORT](IONORT.md) | RK4 startup and Adams predictor–corrector in group range | Projects the ray equations into the section | Follows the full cold-plasma Hamiltonian | Yes | `survey`, `map`, `connect`, `fit` | Independent implementation of the propagation core | [Pietrella et al. (2023)](REFERENCES.md#m--ionort) |
| [N · IonoTrace](IONOTRACE.md) | OT 75-76 equations with complex magnetoionic dispersion | Projects the complex-index ray equations into the section | Includes changes in field direction across the ray path | Yes | `survey`, `map`, `connect`, `fit` | Collisional attenuation needs a collision profile | [Jones & Stephenson (1975)](REFERENCES.md#n--ionotrace) |
| [O · AutoNVIS](AUTONVIS.md) | Evolving field angle, index gradient and RK4 | Restricts the index gradient to the section | Allows out-of-plane refraction | Yes, angle to wave normal | `survey`, `map`, `connect`, `fit` | Corrected physical conventions and approximate group delay | [n4hy/AutoNVIS](REFERENCES.md#o--autonvis) |
| [P · PyRayHF](PYRAYHF.md) | Spherical phase-index gradient and analytic group index with RK45 | Projects the spherical index gradient into the section | Extends the solver with the transverse gradient | Yes, angle to local vertical | `survey`, `map`, `connect`, `fit` | Scalar index per mode, no ray walk-off | [Forsythe et al. (2026)](REFERENCES.md#p--pyrayhf) |

F and J operate at specified targets in all three geometries. A sweep of these two methods requires a list of targets. The fourteen forward methods also expose `connect` and `fit`. J exposes its supporting geometrical connections through `connect`.

## Choosing great-circle and displaced paths

All sixteen methods support the same [endpoint search and path policies](HOMING.md#choosing-a-route). Use `Geometry::Volume` for free 3D motion. Set `search.off_gc.policy` to `PathPolicy::Automatic` (strongest eligible individual path), `PathPolicy::OffGreatCircleOnly` or `PathPolicy::GreatCircleOnly`. Strict selection returns an empty set if nothing qualifies. Short and long arcs are controlled independently by `search.long_path`.

```rust
use hf_raytracers::*;

fn link(field: &dyn Medium, tx: &Station, rx: &Station) -> Result<(), Error> {
    let engine = Engine::new(field, Settings {
        geometry: Geometry::Volume, mhz: 14., max_hops: 2, ..Settings::default()
    })?;
    let mut search = Search { long_path: false, ..Search::default() };
    search.off_gc.policy = PathPolicy::Automatic;
    search.off_gc.threshold_km = 5.;
    let routes = engine.connect_station(tx, rx, search, &Control::default())?;
    let service = Service { remote: Some(rx.clone()), ..Service::default() };
    if let Some(budget) = routes.link_budget(tx, &service, engine.settings().mhz)? {
        let path = &routes.paths[budget.best_index];
        println!("{:?}, peak {:?} km, strongest {:.1} dB, combined {:.1} dB",
            path.deviation.class, path.deviation.peak_km,
            budget.strongest.snr_db, budget.combined.snr_db);
    }
    Ok(())
}
```

`routes.best()` uses the station patterns and terrain supplied to the search. `routes.paths` retains eligible alternatives in geometry order. The peak is measured along all hops even if `Settings.paths` is false. A finite search can miss modes, particularly when `routes.limited` is true.

## Trace a section

```rust
use hf_raytracers::*;

fn main() -> Result<(), Error> {
    let medium = Chapman::default();
    let tx = Station::at(Geo::new(40.0, -75.0));
    let engine = Engine::new(&medium, Settings::default())?;
    let control = Control::default().on_progress(|p| {
        eprintln!("{:?} {} / {}", p.stage, p.done, p.total);
    });
    let fan: Vec<_> = (0..90).map(|i| Launch::new(90.0, i as f64 + 0.5)).collect();
    let survey = engine.survey(&tx, &fan, &control)?;
    for ray in &survey.traces {
        for h in &ray.hits {
            println!("{} hops, {:.1} km, {:.2} ms", h.hops, h.surface_km, h.delay_ms());
        }
    }
    Ok(())
}
```

- `Settings` defaults to C, Section, 14 MHz, three hops, 40,100 km cumulative ground range and stored path samples. Use up to 32 hops. A full circuit can require substantially more than three. `paths = false` skips coordinate histories. `map` automatically disables them.
- Carriers are in MHz with `0 < mhz <= 70`. DC returns `Error::NoCarrier`. A power of 0–1,500 W is accepted. Zero models a silent transmitter and still permits a minimum power calculation. At the frequency extremes, check the available layers, sampling and weak-loss assumption.
- Angles are degrees, azimuth clockwise from north, elevation above the horizon in (0°, 90°]. Geographic positions use latitude and east longitude. Earth is a 6,371.0088 km sphere. The launch height is in meters and a landing is on the sphere. The horizon mask can block a look direction. There is no terrain-following reflection surface.
- Independent launches, model columns, search seeds and cell reductions use the shared Rayon worker pool. Its default follows the machine's available parallelism. A single trajectory is sequential. Use `RAYON_NUM_THREADS` to limit parallelism. There is no required accelerator.
- A `Control` can report stage and work counts, take a deadline with `with_timeout` and be cloned for cancellation. Use a fresh control per job. Callbacks may run on workers and should return promptly. Timeouts are cooperative. Inspect `Survey.cancelled`, `Trace.stops`, `omitted_fraction` and result flags before using partial results. A numerically failed fast leg can be retraced with C and marked `substituted`.

## Supply the ionosphere

Every method reads the same `Medium`. A custom medium supplies electron density in electrons/m³ at an Earth-centered point in km. The optional vector field is in tesla and the collision rate in s⁻¹. Only declare `stratified()` for a genuinely radial density and collision field. The built-in defaults use a synthetic tilted dipole, uniform land and a simple frequency and angle dependent loss. Replace them for forecasts.

The host can evaluate its existing models once with `Volume::prepare`, import a [native archive grid](#archived-density-grids) with `Volume::prepare_native`, or pass one radial column with `Volume::column`. Use the [combined data example](tests/composite.rs) for a complete call with a global volume, peak corrections, main field, disturbance, cached soil and moisture. [Reference columns](tests/reference_columns.rs) shows profile conversions.

1. Freeze the epoch. Label every `Source` with its provider, actual configuration or revision, and UTC Unix seconds. Call `require_fresh` with the job epoch and an appropriate maximum age for each feed. The caller selects the time and resolves the app's active model settings.
2. Use strictly increasing heights in km from 0 to the desired model ceiling. For `Volume::prepare`, choose `(1, 1)` for one radial column or `(latitude_count, longitude_count)` with both poles and periodic longitude starting at −180° without a duplicated meridian. `prepare` passes coordinates to the sampler and parallelizes the columns. The grid is capped at 67,108,864 density samples.
3. Supply every density value and select `DensityUnit::PerM3` or `PerCm3`. Explicitly resolve gaps, including the region below a model's minimum altitude. Missing or invalid densities fail preparation. Profile warping applies selected layer constraints to the supplied background. Check residuals and vertical resolution, especially for thin Es layers.
4. Use `Environment::builder(&volume)` for optional overlays, then pass the resulting snapshot to `Engine::new`. The engine never needs the app's model internals.

| Input | Boundary in this library |
|---|---|
| IRI-2026, NeQuick 2, E-CHAIM | Supply evaluated profiles in declared units. Interoperability tests read existing app reference rows. |
| Locally generated SAMI3 | Use `Provider::Sami3` and sample the attached solution in geographic coordinates. Use `PerCm3` for the Rust sampler's electron sum. Supply an explicit background for missing coverage. |
| WAM-IPE | Use density columns where available. Peak maps and layer edges can constrain a named profile. The test uses a recorded ipe05 sample. |
| NEDM | Use profiles or available `hmF2`, `NmE` and `foE` constraints. The E peak uses the app's 110 km convention. |
| SMI | Accept versioned profiles or active `fof2_user` and `hmf2_user` anchors over a supplied background. A saved selector alone provides no plasma. |
| GloTEC and ionosondes | Apply peak or layer constraints. TEC is retained as a column residual in TECU. It cannot specify a unique altitude profile. |
| Magnetic and space weather data | `field` and `perturbation` accept local north/east/down vectors in nT or gauss. See [Choose a method](#choose-a-method) for which solvers use the vector in propagation. `context` retains scalar indices such as Dst for provenance. |

The shared bindings take host outputs. This package does not run IRI, SAMI3 or SMI, parse every app configuration or fetch a feed. `Anchors::bind` recognizes a subset of the app's output keys and returns `false` for unbound or unavailable values. For `nmf2` and `nme`, app display units are 10¹¹ m⁻³ and GloTEC input is raw m⁻³. For already converted densities set `Peak.nm` directly. Preserve provider identities in `Volume::prepare` when combining sources.

### Archived density grids

[Trayzers](https://github.com/jweisbaum/trayzers/blob/main/src/raytraces/medium/native.rs) decodes each download and passes the selected grid to `Volume::prepare_native` in **electrons/m³** (`DensityUnit::PerM3`). The provider identifies the source. The unit argument controls conversion.

| Archive | Provider | How Trayzers obtains electron density |
|---|---|---|
| GIS | `Provider::Gis` | Multiply TROPS Level 3 `Ne` by 10¹¹. Keep all 51 heights, including the sea-level sample. |
| WAM-IPE Archive | `Provider::WamIpe` | Sum the seven ipe10 ion densities in m⁻³ at each native height. Live and archived WAM-IPE share this provider. |
| ICON SAMI3 | `Provider::IconSami3` | Read the selected hour of the Level 4.4 geographic I-2 grid and multiply `dene_2` in cm⁻³ by 10⁶ once. Keep all 100 heights. |

Pass the product label and valid UTC timestamp in `Source`. Supply the original latitude origin and spacing, the first longitude and one full period of columns without a duplicate meridian. The sampler fills a vertical profile by row and column index. For grids starting above ground, Trayzers prepends two zero-density levels at sea level and just below the first measured height.

The [archive grid tests](tests/archive_grids.rs) use synthetic densities. The [Trayzers verification guide](https://github.com/jweisbaum/trayzers/blob/main/tests/ARCHIVE_GRIDS.md) covers replaying original files.

## Antennas, ground and losses

- Attach a solved `Pattern` to a `Station` at the requested frequency. Pass elevation-major dBi samples with 360 model azimuths per row, either 0° to 90° or −90° to 90° inclusive. Horizontal and vertical grids are optional. Model azimuth is station orientation minus geographic bearing. The default station is isotropic.
- Supply each site's optional `Station.horizon` as an `Arc<[f32]>` of elevation angles in degrees at that antenna height, uniformly spaced clockwise from true north without a duplicate 360° sample. Both 360 bearings and the app's native 1,440 bearings work directly. Interpolation wraps through north. Use `None` for a missing profile and `f32::NAN` for unknown sectors. Only looks strictly below a known horizon are blocked.
- A blocked launch returns `Stop::Terrain`. A free survey has no designated receiver. Use `connect_station` or `connect_stations` for site-to-site paths, or `hit.clears_terrain(&tx, Some(&rx))` for a survey hit at a known receiver. Fitting and diffraction use both stations. Maps use the origin and the optional `Service.remote` at its own location. Rebuild maps when terrain changes.
- `SoilMap` applies sea first, then the nearest cached SoilGrids point within 30 km on land, then volumetric moisture, then the selected land default. `SoilPoint::from_water` takes field capacity and wilting point as fractions. Already solved ground accepts relative permittivity and conductivity in S/m. Ground reflection loss is charged only between hops.
- `Empirical` accepts R12, Kp, the subsolar point and magnetic pole, with optional D-RAP highest affected frequency and OVATION percentage. K integrates the imaginary part of the complex index for distributed collision profiles. The other forward methods use a first-order weak-damping integral with validity guards. Choose `CollisionPolicy::Required` or `EmpiricalFallback`. Fallback discards the incomplete integral for that leg. `Hit.empirical` indicates that at least one leg used empirical loss.
- D and I separate the two initial modes. I projects polarization at reflections and tracks pruned energy. Both assume uncoupled propagation within each leg. The dispersion form avoids explicit angle division at zero momentum. Degenerate roots and strong damping can still terminate a ray. No full-wave mode conversion is inferred.

## Maps and link fitting

`Grid::default()` launches 180 bearings × 26 elevations. Output is a 360 × 200 azimuth and range grid extending to the antipode. `Raster::at(column, range)` and `Grid::point` address its cell centers. `Raster::csv` exports latitude and longitude with the radio layers. Use `snr_svg` for a polar view or `section_svg` to draw a survey with retained paths.

To change power, noise, antenna or orientation without tracing again, retain the survey. The engine checks its identity, the station location, launch height and angular grid before reusing rays.

```rust
use hf_raytracers::*;

fn main() -> Result<(), Error> {
    let medium = Chapman::default();
    let origin = Station::at(Geo::new(40.0, -75.0));
    let engine = Engine::new(&medium, Settings {
        method: Method::G, geometry: Geometry::Sweep, max_hops: 8,
        paths: false, ..Settings::default()
    })?;
    let grid = Grid::default();
    let ctl = Control::default();
    let rays = engine.survey(&origin, &grid.launches()?, &ctl)?;
    for watts in [100.0, 5.0] {
        let service = Service { watts, ..Service::default() };
        let raster = engine.deposit(&origin, &service, &grid, &rays.traces, &ctl)?;
        let usable = raster.cells.iter().flatten().filter(|c| c.reading.receivable).count();
        println!("{watts} W, {usable} cells meet the service threshold");
    }
    Ok(())
}
```

The grid interpolates received levels over triangles of matching hop and mode history, rejects large discontinuities and sums distinct arrivals in linear power. Empty cells mean insufficient support. A rejected triangle, narrow skip edge or a horizon mask can all cause a gap. Increase launch resolution or solve a target explicitly. Treat `Raster.incomplete` and `rejected_triangles` separately.

- Defaults are 100 W, 2,500 Hz equivalent bandwidth, 30 dB total noise figure above thermal, −10 dB required SNR and 8 dB signal variability. Supply the appropriate band, site and mode assumptions. S9 uses −73 dBm through 30 MHz and −93 dBm above it, with 6 dB per S unit below S9. Required watts can exceed 1,500 W.
- A cell carries total received power, SNR, margin, receivability, S reading, required power, conditional reliability, path count, strongest launch and hop count, arrival elevation and delay spread. The CSV includes a selection. Spreading uses path length unless a dynamic tube supplies an effective distance.
- Conditional reliability uses Gaussian variation in dB. `ensemble` combines weighted, aligned scenarios with explicit closure masks and bounds the effect of missing coverage. A single map cannot establish historical availability.
- `Direction::Inbound` traces from the receiver and assumes reciprocal geometry. Verify a selected magnetic path from its actual transmitter. `Service.remote` is a specific station applied within 2 km of its location on a map. Other cells assume an isotropic remote with the service noise figure.
- `connect` searches short and optionally long paths, refines candidate launches, and retains separate mode histories and high/low alternatives. The default miss tolerance is 0.5 km. A finite fan cannot guarantee discovery of every arrival. Check `Connections.limited`.
- `fit` accepts `Network::Wspr`, `Rbn` or `Psk`. `Report.khz` must match the engine carrier and `utc` is the UTC Unix timestamp. Use a snapshot valid for that observation. A single WSPR observation with known power and SNR uses a robust residual at 2.5 kHz. Aggregates and uncalibrated reports use relative required power and endpoint miss. Results include up to three ranked candidates, ambiguity and a search limit flag. The search has a cooperative 29-second budget. A rank describes the evidence for a modeled path.
- `connect_batch` shares rays for common bearings and reuses duplicate targets. `fit_batch` groups reports by transmitter coordinates, height and time. Both preserve input order. See the [homing guide](HOMING.md) for batch deadlines, model coverage and hardware checks.
- `diffraction` returns paired rays and the local one-watt field expressed as center and mean dBm. Use `Service::reading` to apply power and noise. A missing pair yields no local fold estimate.

## Verification and boundaries

The default tests are self-contained. The optional model-column tests read `../trayzers/tests/data`. Set `HF_DASHBOARD_DATA` to use a different data directory.

```sh
cargo test --release --locked -- --include-ignored
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --all -- --check
```

Run `cargo test --locked --lib` for the solver unit tests or `cargo test --locked --all-targets` to include integration tests and compile the examples. The provider matrix checks all 16 methods with eight density providers and three geometries. Method notes linked above identify reference versions, physical assumptions and reproducible comparisons. Historical standalone benchmarks and external test fixtures for A–K predate the addition of L–P.

The measurements in this package were made on Intel macOS. Cross-platform CI and real-world validation against held-out reports remain outstanding. Treat performance examples as reproducible cases. Use observed data and independently estimated receiver noise before interpreting absolute signal levels. Low-frequency work below 1.8 MHz is experimental. The library does not model ground wave, tropospheric propagation, scatter, coupled full-wave behavior, automatic ionogram inversion or historical data acquisition.
