# Receiver homing in 2D and 3D

Homing searches for launch directions that reach a receiver. Use `Backend::Auto` for CubeCL, direct wgpu and CPU fallback. `Backend::Cpu` selects independent double-precision integration.

## Connect to receivers

```rust
use hf_raytracers::*;

fn main() -> Result<(), Error> {
    let medium = Chapman::default();
    let tx = Station::at(Geo::new(40., -75.));
    let receivers = [1400., 1700., 2100.].map(|km| tx.at.destination(90., km));
    let engine = Engine::new(&medium, Settings {
        method: Method::C,
        geometry: Geometry::Volume,
        mhz: 14.,
        max_hops: 1,
        paths: true,
        ..Settings::default()
    })?.with_acceleration(Backend::Auto);
    let search = Search {
        long_path: false,
        elevation_deg: Some([1., 45.]),
        step_deg: 0.25,
        ..Search::default()
    };
    let ctl = Control::default().on_progress(|p| {
        eprintln!("{:?} {} / {}", p.stage, p.done, p.total);
    });
    let sets = engine.connect_batch(&tx, &receivers, search, &ctl)?;
    for (at, set) in receivers.iter().zip(sets) {
        println!("{at:?}  {} arrivals  limited={}", set.paths.len(), set.limited);
        for p in set.paths {
            println!("{:?}  {:?}  miss {:.3} km", p.hit.launch, p.hit.history, p.miss_km);
        }
    }
    eprintln!("{:?}", engine.acceleration_stats());
    Ok(())
}
```

When a receiver has terrain, use `engine.connect_station(&tx, &rx, search, &ctl)?` or `engine.connect_stations(&tx, &stations, search, &ctl)?`. Each candidate must clear both the launch horizon and the receiver's horizon looking back along the arriving ray. A blocked search sample may bracket a clear solution, so the checks run on refined paths. Receivers at the same coordinates can have different horizons. Coordinate-only targets have unknown receiver terrain and still use the transmitter's profile.

Use `engine.connect(&tx, receivers[0], search, &ctl)?` for one receiver. Both calls accept a `Section` (2D), `Sweep` (2.5D) or `Volume` (3D) engine for all eight accelerated methods. The batch returns one `Connections` per input in order. It reuses exact duplicate targets. Within groups of at most 128 unique receivers, launch fans with the same bearing are shared, allowing for roundoff in geographic calculations. F uses a separate fixed-endpoint search.

Use `elevation_deg: Some([start, stop])` for inclusive transmitter elevation limits in degrees. The initial search starts at `start`, advances by `step_deg` and includes `stop` even if the last gap is shorter. Both limits must be between 0° and 90° in ascending order. Equal limits fix the launch elevation. The bounded grid accepts increments from 0.05° to 90°. The CPU and GPU refine within the selected range. F applies the grid to its first midpoint profile and restricts the verified launch. Later reflections stay unconstrained. Leave `elevation_deg` at `None` to retain the original full-sky grid and step limits.

`Search::default()` requests both short and long paths within the configured range, a 1° elevation step, at most 96 seeds per receiver and a 0.5 km maximum landing error. Decrease `step_deg` for a denser fan. F uses its own column scan around turning angles. A landing error measures how closely a modeled ray reaches the requested coordinates. It says nothing about errors in the supplied ionosphere or the observed signal strength.

In a 2D section the fan also probes gaps near the horizon, changes in returning hop or mode histories, and nearby range extrema. These extra launches share the original seed budget. A narrow band of returning rays can still fall between samples.

`Connections.arcs[0]` describes the short arc and `arcs[1]` the long arc. For a section fan, `range_km` gives the shortest and longest sampled ground ranges across all hops before terrain filtering. These are sample extrema. A distance inside the interval can still be unreachable. The interval is absent if no sampled ray returned or the method did not scan a fan. `terrain_blocked` counts verified arrivals excluded by station horizons.

## Choosing a route

Run the [standalone example](examples/off_gc.rs) on a synthetic link with a directional receiver. The asterisk marks the strongest individual arrival. The optional last argument sets the displacement threshold in kilometres. Select A–P in the app. J reports its supporting geometrical arrivals in this example.

```sh
cargo run --release --locked --example off_gc -- C auto
cargo run --release --locked --example off_gc -- C off 5
cargo run --release --locked --example off_gc -- C gc 5
```

For method C at the default threshold, the example found six arrivals. Four were displaced, with peak excursions around 67 or 78 km on both sides. Two stayed in the great-circle plane. The example receiver attenuates great-circle arrivals by 20 dB. Automatic chose a displaced ray at 39.17 dB SNR. Great-circle-only selection gave 19.19 dB. These are synthetic link budgets. The example also prints the search limit flag.

The policy lives on `Search.off_gc`. It applies to `connect`, `connect_station`, their batch variants, `fit`, `fit_batch` and J’s `diffraction`. Use `Geometry::Volume` for three-dimensional motion. Section and Sweep constrain the ray to a vertical plane. The policies work independently of the short and long arc choice.

| `PathPolicy` | Eligible paths |
|---|---|
| `Automatic` (default) | Every verified path. A displaced route can win on predicted SNR. |
| `OffGreatCircleOnly` | Peak absolute cross-track distance at least `threshold_km`. |
| `GreatCircleOnly` | Peak absolute cross-track distance below `threshold_km`. |

The strict policies never switch to the other class. For an empty result, `best()` returns `None`. Check `limited` before interpreting absence. A finite fan, a partially traced branch, a time limit or a seed cap can hide viable arrivals.

```rust
let mut search = Search { long_path: false, ..Search::default() };
search.off_gc.policy = PathPolicy::OffGreatCircleOnly;
search.off_gc.threshold_km = 5.;
search.off_gc.max_span_deg = 180.; // survey the full compass
let paths = engine.connect_station(&tx, &rx, search, &ctl)?;
if let Some(p) = paths.best() {
    println!("{:?} km, {:.2} ms", p.deviation.peak_km, p.hit.delay_ms());
}
```

**How displacement is measured.** For transmitter and requested receiver unit vectors, take the normalized cross product and reverse it on the long arc. Each point on a verified leg contributes Earth radius times the arcsine of the dot product of this normal with the point’s unit vector. `Connection.deviation.peak_km` is the signed sample with largest magnitude. Positive means left along the reference arc. Each `HopDeviation` gives both side distances as nonnegative magnitudes. The measurement includes the leg endpoints, turning points and intermediate solver samples, even when `Settings.paths` is false. Compact volume hits are replayed with coordinates for measurement and the coordinates are then discarded. Use finer integration steps to check a borderline displacement. The threshold controls geometry classification independently of the allowed miss. Keep the miss substantially smaller than the threshold.

`tx_offset_deg` and `rx_offset_deg` are signed clockwise offsets in [−180°, 180°) relative to the two outward bearings. The receiver looks back along the arriving ray. The ground track minus the chosen arc is `excess_surface_km`, which can be negative on a long route. The code checks winding around the reference normal on very long trajectories. Antipodal endpoints have no unique plane and get `PathClass::Indeterminate`, absent offsets and peak, and no per-hop deviations. Only Automatic admits them. Coincident endpoints are invalid.

**Selecting and scoring.** `Connections.paths` holds eligible, deduplicated alternatives. `best` is an optional index and `best()` returns the corresponding connection. Selection uses one-watt transfer with the actual launch and arrival directions, antenna patterns, polarization, spreading, absorption, bounce loss and terrain. At fixed frequency, power and receiver noise this gives the same ranking as SNR. Exact ties prefer a great-circle path, then a smaller miss. Coordinate-only searches assume an isotropic receiver. To compare budgets use `paths.link_budget(&tx, &service, mhz)?` with `service.remote = Some(rx.clone())`. It re-scores the retained paths and reports the strongest individual reading, its index and the incoherent linear-power sum as a separate reading. A reference to the strongest eligible great-circle arrival on the same arc supplies signed power, geometric length and group-delay differences. Without that reference the three differences are absent. The combined reading excludes paths removed by policy or terrain. Run a new search to recover removed paths. These geometric arrivals are distinct from J’s coherent fold field.

## Search controls

| Setting | Default | Meaning |
|---|---|---|
| `off_gc.threshold_km` | 5 km | Positive finite classification threshold |
| `off_gc.initial_span_deg` | 15° | Central half-width on each side of each permitted arc |
| `off_gc.max_span_deg` | 90° | Outer half-width and verified launch limit, from the initial span through 180° |
| `off_gc.az_step_deg` | 3° | Central azimuth spacing, 0.1° through 180°. Very wide steps are subdivided to avoid ambiguous edges. |
| `off_gc.adaptive` | true | Subdivide promising triangles after the initial survey |
| `off_gc.max_extra` | 256 | Additional launch directions per arc, up to 65,536. Zero disables subdivision. |

Both flanks are surveyed even when a central ray lands. The central fan has fine spacing. Successive outer bands widen and the sampling becomes coarser. Set both spans to 180° for uniform full-azimuth sampling, or both to zero to limit launch to the reference bearing. Great-circle-only selection can still find a ray that started away from that bearing. The solver skips the lateral fan for a radial scalar field. D, I, magnetic K and L–P retain it even with radial electron density because the magnetic field can steer the ray.

Each launch contributes its ground contacts by hop number and full mode history. Adjacent directions form triangles in the receiver’s north/east tangent plane. The search interpolates enclosing triangles, examines closest approaches and keeps extra candidates around folds, missing returns and the transition to penetrating rays. Up to six rounds bisect long edges within the additional-direction budget. A bounded set of distinct seeds then undergoes damped two-angle shooting. Compatible receivers share pilot columns. The final connection must satisfy the actual geodesic landing tolerance.

A and B trace displaced shells and the three-dimensional simplex mesh respectively. C provides the scalar reference. D and I retain separate mode histories, including converted branches for I. E uses the scalar central orbit for discovery and verifies the full tube for spreading. K uses its Haselgrove solver for the selected modes. H applies the transverse gradient over each phase interval of its averaged orbit. G uses radial Snell quadrature on a stratified volume and delegates non-stratified Volume legs to C. Inspect `Hit.substituted` for any fast-method substitution.

F has its own variational search. It tries the central knot chain and a bow to either side, starting within the smaller of 10° and the requested outer span. If the central profile has no returning chain it samples each displaced midpoint profile. F preserves stationary verification and checks the final path with C. Its initial curves are finite and the angular mesh settings apply to the other methods. J pairs mutually nearest launch directions of the same history and arc, checks opposite Jacobian signs and isolates one extremum in a transverse slice of the landing map. Both members must meet a strict policy. Filtering before pairing could create a false neighbor.

For J maps, call `engine.diffraction_arc_batch(&tx, &receivers, &service, width_km, search, &ctl)` with a slice of stations. The result contains one list of pairs and one search-limit flag per receiver, in input order. Put nearby ranges on each bearing together so they can share discovery work within a group of 128. Fold corrections, antenna patterns and terrain checks remain receiver-specific. The single-target `diffraction_arc` uses the same procedure.

## What runs on each processor

| Method | GPU work when available | Host work |
|---|---|---|
| A–D, H, I and K–P | Discovery, neighboring probes and final trajectories | Solve for the next angles, verify the endpoint and classify the path |
| E | Scalar center probes and final ray tubes with four neighboring trajectories | Estimate spreading from the projected cross section |
| F | Initial angular integrals and final scalar trajectories | Solve the variational equations |
| G | Spherical Snell quadrature, or C in a horizontally varying volume | Angle updates, endpoint checks and route classification |
| J | Candidate searches and launch estimates | High-precision integration and diffraction |

### How the search handles numerical errors

The GPU evaluates nearby launches together. Section and Sweep use signed distance along the requested arc. Volume uses the north and east components of the miss. The host checks the hop and mode history, computes an angular correction and contracts unsuccessful steps toward the best valid iterate. The final integration preserves coordinates for plotting and route classification. Every accepted connection must meet the requested miss distance.

A candidate can fail to converge. A numerical miss never triggers a CPU repeat of the receiver search. A failed device dispatch can move a batch to another backend. L–P use the same device equations for discovery and final trajectories. The GPU interpolates WMM2025 from a 1° grid with 11 heights by default. Regional fields can specify their own vertical spacing.

## Fit reports

Use `engine.fit(&report, &service, search, &ctl)?` for one WSPR, RBN or PSK report. Use `engine.fit_batch(&reports, &service, search, &ctl)?` for an ordered `Vec<Fit>`. A–F, H, I and K–P can use GPU homing through either entry point. J supports `connect`, `connect_batch` and `diffraction`. Its paired-field result is outside the individual path ranking used by `fit` and `fit_batch`, which return `Error::Unsupported` for J.

* Use one engine per carrier and immutable atmosphere. Report UTC separates groups within that snapshot. Supply a new snapshot when conditions change. Transmitter coordinates, height and epoch must agree to share a search.
* Each link is scored separately with its antennas, horizons, noise and evidence. A single WSPR observation with known power and SNR uses a residual at 2,500 Hz bandwidth. Other cases use required power and endpoint error. Up to three alternatives are ranked. Their costs are relative scores. Inspect `ambiguous` and `limited` before selecting a path.
* Single-report fitting gives the search a cooperative 29-second budget. The caller can choose a shorter deadline. Single searches can return partial results marked `limited`. For batch operations the caller sets the deadline for the entire batch with `Control::with_timeout`. Cancellation returns `Error::Cancelled` without a partial vector. An in-flight dispatch may finish before cancellation is observed.
* `Control::on_progress` receives stage updates. For `fit_batch`, `Stage::Fit` counts scored reports. For `connect_batch` the final `Complete` count includes duplicate receivers.

The route policy filters verified paths before report scoring. The report’s evidence determines the order of the retained candidates. A weaker arrival can better explain a measured SNR. Batch reports at the same location may have different antennas or terrain.

## Replaying the validation fixtures

```sh
cargo test --release --locked --test off_gc --test route_geometry --test volume_discovery
cargo test --release --locked --test observed -- --nocapture
cargo test --release --locked --features gpu --test off_gc -- --ignored --nocapture
```

[The observation test](tests/observed.rs) replays nine 14 and 21 MHz reception reports from [WSPR Live](https://wspr.live/) at 2026-12-21 18:42 UTC. The test records the `wspr.rx` spot IDs, transmitter and receiver coordinates, carrier in Hz, reported dBm and SNR. It uses ideal isotropic stations, 10 km position uncertainty, a single hop, empirical loss and default service noise. The fixture requires no network requests.

The [SAMI3 test extract](tests/fixtures/sami3_20261221_184149.f32le) comes from a full-grid IRI-initialized nowcast valid 11 seconds earlier. Drivers included F10.7 of 120, mean 125, Kp 2 and Ap 6. The file contains native little-endian f32 electron densities in cm⁻³, height first, then 13 latitudes from 22.5° to 52.5° N and 16 longitudes from 100° to 62.5° W at 2.5° spacing, longitude fastest. The 103 heights are listed in the test. The test adds vacuum knots at 0 and 80 km and extends boundary columns outside the extract solely to satisfy the global grid API. It checks that retained paths remain in the sampled interior.

In the release CPU replay, C found 16 candidates across eight of the nine links. Spot 13917296854 had no one-hop solution in the tested ±6° fan. Three searches reported incomplete work. All recovered candidates passed the 0.5 km landing tolerance. The largest absolute cross-track deviation was 4.67 km. None qualified at the 5 km default. Predicted SNR exceeded observed SNR by 22.2 to 44.8 dB under these station and atmospheric assumptions.

The replay checks endpoint recovery and finite observation scores. WSPR provides no path identity or measured direction here. Uncalibrated stations and quiet model drivers limit SNR interpretation. The synthetic tests separately check a known transverse gradient, its reversal, competing lateral and central solutions, antenna preference, strict exclusions, magnetic modes, polar and dateline crossings, long arcs and multi-hop excursions.

## Choosing when to accelerate

The default dispatch minimum is one job. The device accepts the same angle and frequency ranges as the CPU. A compatible density source and magnetic field are required. See [input resolution and numerical limits](ACCELERATION.md#input-resolution-and-numerical-limits).

`engine.acceleration_stats()` is cumulative. Read `cubecl_batches` and `wgpu_batches` for successful dispatches. `gpu_connections` counts distinct receiver solutions before terrain filtering. `gpu_continuations`, `gpu_retries` and `gpu_unresolved` describe numerical work. `backend_failures` and `last_issue` help diagnose unavailable execution paths.

## Reproduce the hardware checks

```sh
cargo test --release --locked
cargo test --release --locked --features gpu --test homing --test batch_fit -- --include-ignored --test-threads=1
cargo test --release --locked --features gpu --lib gpu:: -- --include-ignored --test-threads=1
cargo run --release --locked --features gpu --example homing -- CDEFHIJK 2 chapman 1 Section 1 20
cargo run --release --locked --features gpu --example homing -- C 2 grid 1 Volume 1
cargo run --release --locked --features gpu --example homing -- C 1 grid 0.1 Volume 1
cargo run --release --locked --features gpu --example homing -- E 1 grid 0.25 Section 1
```

The two commands that include ignored tests require a real GPU. Run the first command for the self-contained CPU tests. The [benchmark](examples/homing.rs) accepts methods, receiver count, field, angular step in degrees, geometry, hop limit and integration step in km. It sets the dispatch threshold to one to exercise even small GPU jobs. Its timings cover `connect_batch` on a fresh engine, including any first-use device and shader setup in that process. They exclude field preparation, compiling the Rust application, plotting, report scoring and J’s diffraction calculation.

### Historical development measurements

The timings below predate the wider 3D launch fan. Re-run the hardware checks for current performance.

These are individual release runs on a shared Intel Core i9 Mac with 16 Rayon workers. The synthetic gridded field has 37 latitudes, 72 longitudes and 501 heights. The transmitter at 40° N, 75° W sends at 14 MHz. Targets lie 1,700 km east along the great circle, with a second target at 2,100 km in the two-receiver case. Each search allows one hop on the short path. All three backends produced the same arrival counts and histories in these cases.

| Gridded case | Receivers | CPU s | CubeCL s | Direct wgpu s | Total arrivals | Largest endpoint difference from CPU |
|---|---:|---:|---:|---:|---:|---:|
| C · 3D at 1° | 2 | 10.72 | 10.88 | 9.71 | 3 | 4.1 m |
| C · 3D at 0.1° | 1 | 10.92 | 7.58 | 8.60 | 3 | 1.6 m |
| E · 2D at 0.25° | 1 | 26.33 | 13.68 | 13.81 | 2 | 3.1 m |

The denser C run located an additional arrival for the 1,700 km target on all three routes. That difference between search resolutions illustrates why a single fan can miss an alternative. Endpoint differences compare a GPU-assisted result with its CPU counterpart at the same angular step. The largest distance from a returned endpoint to the requested receiver in these runs was 114.2 m, within the 500 m limit.

For comparison, the small Chapman case below uses a single shared bearing at 1° in Section for both receivers. The CPU usually finished first. The methods ran in table order in one process, so C includes initial backend startup and later methods could reuse the device.

| Method | CPU s | CubeCL s | Direct wgpu s | Total arrivals | Receivers flagged limited |
|---|---:|---:|---:|---:|---:|
| C | 0.1079 | 1.2594 | 0.1189 | 4 | 0 |
| D | 0.1121 | 0.1881 | 0.1962 | 8 | 2 |
| E | 0.1192 | 0.1268 | 0.1171 | 4 | 0 |
| F | 0.0263 | 0.2678 | 0.1028 | 3 | 0 |
| H | 0.0460 | 0.1027 | 0.0939 | 4 | 0 |
| I | 0.1119 | 0.2074 | 0.1825 | 8 | 2 |
| J | 0.1064 | 0.1221 | 0.1040 | 4 | 0 |

Both GPU routes matched the CPU arrival counts and mode histories throughout this example. D and I flagged both receivers on all three routes because the discovery fan was incomplete. Their counts describe the verified arrivals found. The test does not establish that every branch was found.

Hardware runs for these measurements were confined to Intel macOS. Adapter support and timings on other hosts still need testing.
