# CPU and optional GPU acceleration

The library defaults to CPU computation. The CPU build runs without a device, shader compiler or display. All sixteen methods share the same `Medium`, `Engine` and `Control` interfaces. The optional compute backends are intended for bulk surveys and repeated radio calculations. Use the CPU for precision results and to check any marginal prediction.

## Choosing what to accelerate

The table covers forward surveys. See [Homing and batch links](HOMING.md) for receiver searches.

| Method | Main CPU work saved | Optional GPU propagation |
|---|---|---|
| A · local shells | Reuse radial solutions, evaluate short signed arc series and batch local density probes | Displaced shell fits and joined analytic arcs |
| B · simplex | Reuse shared vertices when crossing a face and compact radial solutions across bearings | Triangle and tetrahedron traversal with shared vertices |
| C · scalar | Share density lookups across gradient probes and simplify radial derivatives | Full forward preview |
| D · magnetoionic | Batch plasma probes and differentiate the built-in dipole analytically | O and X forward preview |
| E · dynamic tubes | Batch curvature probes | Plot the center and trace four compact neighbors for each returning center |
| F · stationary | Share angular scans and midpoint columns | Angular integrals and final scalar trajectories |
| G · spherical | Reuse radial orbits and normalized quadrature panels | C in horizontally varying volumes, spherical Snell quadrature elsewhere |
| H · averaged | Keep column samples across Newton iterations, evaluate transverse derivatives at convergence | Vertical action, local column solves and transverse bending |
| I · polarized | Use D optimizations and share prior legs across reflection branches | O and X forward preview, CPU polarization and branching |
| J · diffraction | Reuse fold brackets and probe values, omit coordinate arrays on intermediate solves | Share pilot fans and batch launch corrections before CPU verification |
| [K · PHaRLAP-like](K.md) | Reuse radial sections and differentiate native grid stencils in one pass | Scalar sections, O/X or scalar volumes, optional plotted samples and adaptive refinement |
| L–P | Parallel independent launches and shared atmospheric inputs | Dedicated magnetic kernels for discovery, forward surveys and final paths |

Every method can use `Engine::readings` on a batch of one-watt transfer levels in dBm. This includes levels from the endpoint methods F and J. All forward methods can rescore a deposited raster. Radio scoring is a separate operation. A normal map call uses the CPU to accumulate and score the contributions in each pixel.

## Multiple frequencies

Create one `FrequencyBatch` per frozen medium. Each job can use its own station, launch set and antenna pattern. Results follow the input order, including duplicate frequencies.

For known launches, build each engine with `FrequencyBatch::engine` and submit all the jobs to `surveys`. The batch validates every job before starting. Keep the engines for later projection or scoring. The progress callback reports completed launches across the sweep and one final status.

```rust,no_run
use hf_raytracers::*;
fn forward(env: &dyn Medium, tx: &Station, ctl: &Control)
    -> Result<Vec<Survey>, Error>
{
    let sweep = FrequencyBatch::new(env, Backend::Auto);
    let engines = (0..3000).map(|i| sweep.engine(Settings {
        method: Method::K, geometry: Geometry::Section,
        mhz: 5. + 29. * i as f64 / 2999., max_hops: 6, paths: true,
        ..Default::default()
    })).collect::<Result<Vec<_>, _>>()?;
    let fan = [Launch::new(324.7, 20.)];
    let jobs: Vec<_> = engines.iter().map(|e| (e, tx, fan.as_slice())).collect();
    sweep.surveys(&jobs, ctl)
}
```

The forward queue sizes each wave from physical and available memory. Plotted rays reserve space for trajectory samples. The device also checks storage binding, buffer and workgroup limits. Large fans continue in subsequent submissions. Each carrier yields when it has work for the GPU. The queue combines compatible rows, gives each solver its own results, then admits more jobs as space opens up. Later hops and retries use the same queue. On the CPU, Rayon distributes carriers and launches across its worker pool.

`BatchResources::current()` refreshes the memory estimate every two seconds. The host work budget is the smaller of 1/32 of installed RAM and 1/8 of available RAM. The staging budget per dispatch is the smaller of 1/4096 of installed RAM and 1/512 of available RAM. These are estimates of transient space. Caller-owned outputs, scenes and caches need additional memory. `Engine::launch_batch_size` and `receiver_batch_size` account for hops, mode branches, ray histories and concurrent searches. Rayon defaults to all available logical processors.

O and X advance together on D, I, L–P and volume K when a magnetic field is present. Branches run in hop order on both backends. The active wave can be split across multiple GPU dispatches. Scalar solvers retain one physical solution.

For homing and adaptive searches, use `map` and construct the engine through the supplied group. The next launch can depend on the result of the previous one. Rayon workers take another job as each search finishes. The scheduler combines compatible GPU requests from active searches and bounds the wait for peers.

```rust,no_run
use hf_raytracers::*;
fn arrivals(env: &dyn Medium, tx: &Station, rx: Geo, ctl: &Control)
    -> Vec<Result<Connections, Error>>
{
    let sweep = FrequencyBatch::new(env, Backend::Auto);
    sweep.map(&[7., 14., 21., 28.], |group, &mhz| {
        let engine = group.engine(Settings {
            method: Method::K, geometry: Geometry::Volume, mhz,
            ..Default::default()
        })?;
        engine.connect(tx, rx, Search::default(), ctl)
    })
}
```

The same API supports `survey`, adaptive launches, station batches, stationary paths and diffraction searches. F and J require endpoints. F batches column integrals with offsets into a combined table. J keeps high-precision CPU verification. G uses spherical quadrature on the device with midpoint and endpoint consistency checks for varying sections.

Compatible GPU jobs share a grid stored at a 10 MHz reference frequency. Each invocation rescales the plasma term and its gradient by the squared frequency ratio, and the gyrofrequency term and its derivatives by the frequency ratio. The step limit for thin layers is evaluated for the individual carrier. Single and batched calls use the same scaling. A change from the earlier per-carrier rounding can shift a result near a turning point.

Both paths group GPU requests by backend, shader, scene, result stride and checkpoint format. Diverging continuations can proceed on their own. `FrequencyBatch::submissions()` reports the total and mixed-frequency submission counts for propagation and F integrals. Per-engine counters show participation, so summing them overcounts shared submissions.

### CPU work sharing

All sixteen methods can run with `Backend::Cpu` or a CPU-only build. In Trayzers, choose **Settings → Compute Backend → Force CPU**. In Auto mode, `TRAYZERS_RAY_BACKEND=cpu` selects it for raytracing. The same CPU survey path handles fallback when a device cannot run a batch. Use `RAYON_NUM_THREADS` to cap the shared pool. Independent frequencies, model columns, launch fans, receivers and homing seeds can share its workers. Nested operations reuse the pool in one process. The integration steps along each individual trajectory stay in order.

- Fan and pilot launch directions rotate into Earth-fixed coordinates four at a time. Short tails preserve scalar arithmetic.
- `SectionStencil` blends four adjacent density profiles with double-precision SIMD. The app reuses one stencil across all heights requested on a vertical. A geographic `Volume` reuses each cell across nearby probes, and can also interpolate four neighboring profiles for single lookups or probes crossing a boundary.
- A and B batch local density samples. C, D, E, I and their common numerical routines validate and normalize density samples four at a time. F, G and H reuse vertical profiles or quadrature samples. J uses batched pilot searches and parallel refinement with CPU verification. K takes analytic derivatives on native grids and batches its section height probes. L, M and N group gradient samples. O and P collect the center and paired gradient probes in one call, using three samples for scalar stratified media and seven otherwise.
- Custom media can implement `Medium::ne_batch` and `Medium::ne_column` to share their own interpolation work. The defaults evaluate `ne` separately for each sample. Adaptive steps, branch decisions and homing iterations on the same trajectory remain scalar.

## Build and use

```sh
cargo build --release --locked
cargo build --release --locked --features gpu
cargo run --release --locked --features gpu --example accelerated -- CDI 12
```

The `gpu` feature includes `cubecl` and `wgpu`. Select either feature alone to compile just that entry point. CubeCL 0.11.4 uses its wgpu runtime. The second route bypasses CubeCL and submits WGSL directly through wgpu 30. Both routes can share the same underlying driver. The direct backend requests Metal on macOS and Vulkan or DX12 where enabled elsewhere. The scalar, ray-tube, D/I, K, radio and Fermat kernels share Rust source via a [procedural macro](kernel-gen/src/lib.rs). The [vector kernels](src/gpu/orbit) for A, B, H and L–P use WGSL directly on the device and queue supplied by CubeCL’s WgpuSetup. Direct wgpu compiles the same source on its independently acquired device. CPU work uses Rayon and portable four-lane double-precision vector operations.

```rust
use hf_raytracers::*;

fn example(medium: &dyn Medium, station: &Station) -> Result<(), Error> {
    let ctl = Control::default().on_progress(|p| {
        eprintln!("{:?} {} / {}", p.stage, p.done, p.total);
    });
    let engine = Engine::new(medium, Settings {
        method: Method::C,
        geometry: Geometry::Volume,
        paths: false,
        ..Settings::default()
    })?.with_acceleration(Backend::Auto).with_gpu_threshold(256);

    let grid = Grid::default();
    let survey = engine.survey_adaptive(station, &grid, &Adaptive::default(), &ctl)?;
    let service = Service::default();
    let raster = survey.deposit(&engine, station, &service, &ctl)?;
    let qrp = Service { watts: 5., ..service.clone() };
    let readings = engine.score_raster(&raster, &qrp, None, &ctl)?;
    let received = readings.iter().flatten().filter(|r| r.receivable).count();
    eprintln!("{received} cells meet the threshold at 5 W");
    eprintln!("{:?}", engine.acceleration_stats());
    Ok(())
}
```

* `Backend::Cpu` is the default even in a GPU build. `Auto` tries CubeCL, then direct wgpu, then CPU. `CubeCl` and `Wgpu` request one backend with CPU fallback. Look at `acceleration_stats()` to verify which routes actually ran. Counts are cumulative per engine. GPU legs count accepted results. CPU legs include replays. The last issue can describe a prior fallback even after a later successful dispatch.
* `Backend::Gpu` tries both GPU implementations and returns `Error::GpuRequired` if accelerated work cannot run. It bypasses the dispatch minimum. Algorithms with host-only stages still perform those stages, including high-precision checks and stationary-path refinement.
* The default dispatch minimum is one. An explicit `with_gpu_threshold` can raise it. Once tracing begins, smaller waves of reflections, retries and continuations stay on the device.
* For a uniform survey use `survey` or `map`. With `survey_adaptive` the base launch grid stays intact. Up to 1,024 more launches over three passes are selected by default near changes in path family, apex, surface distance or one-watt gain. The initial fan and each new batch use the same GPU eligibility and CPU fallback rules. Use `survey_adaptive_batched` to inspect trajectories before releasing the coordinate buffers and `AdaptiveSurvey::deposit_arc_paths` to apply route selections on the refined triangles. Set `max_extra` or `max_rounds` to zero for the original triangulation. A narrow lobe can be missed by the initial fan.
* `score_raster` preserves ordering and empty cells. It accepts changed power, noise, bandwidth, variability and SNR requirements. Keep antenna patterns, station geometry, direction and frequency fixed. Pass local receiver noise in dB as the override for an inbound map. With a different antenna, use `deposit` again on the retained survey. Revisit adaptive sampling if the new pattern has sharp lobes.
* `readings`, `readings_with_noise` and `score_raster` can dispatch batches of up to 65,536 levels for signal power, SNR, margin, receivability, required power, S reading and conditional reliability. Use `readings_with_noise` for a list of (one-watt dBm, receiver noise figure in dB) pairs. The CPU handles close threshold decisions, unusual numerical ranges and distance-based remote overrides in `score_raster`. Timing depends on reuse and transfer overhead.

## Input resolution and numerical limits

The caller supplies a frozen profile or volume at the provider's resolution. `Volume::native_shape()` and `heights_km()` expose the actual samples. The GPU stores density and its monotone vertical slope at each native node and differentiates the tensor product of the vertical and horizontal cubic interpolants during tracing. The device uses eight bytes per knot plus the height array and header.

Use `Volume::prepare_native` to import regularly spaced, global geographic columns by index, preserving their origin, spacing and nonuniform altitude knots. The longitude dimension must cover one period without the repeated closing meridian. The highest sample can exceed the medium's ray ceiling.

The device path accepts Chapman layers, native volumes, `DensitySource::ScaledGrid` and `DensitySource::Section`. A scaled grid combines a native density volume with a dimensionless correction volume. The device samples each on its own grid and computes the gradient of the product. Both grids must cover the tracing height range. A section holds a full period of great-circle columns at uniform height intervals, together with the plane's Earth-fixed basis. The kernel interpolates four samples in each dimension using blended quadratics and computes the derivatives of that interpolant. Use `Geometry::Section` for this input. Custom media should expose `device_density` only for matching fields with empirical absorption.

D, I, 3D K and L–P accept the built-in dipole or a smooth field that opts in via `Medium::allow_field_table`. Global magnetic tables use 1° spacing with 361 longitudes including the repeated meridian, 181 latitudes and 11 heights. Regional providers can specify bounds and vertical spacing with `Medium::magnetic_grid`. They retain 1° horizontal spacing. The kernel interpolates and differentiates Earth-fixed field vectors.

The device scene cap is 192 MiB including headers and derivatives, subject to adapter limits. Each upload cache holds up to two scenes within a combined 192 MiB, so even a maximum-size scene can be reused across dispatches. A scene can only be reused while its original immutable snapshot is alive. Oversized or indistinguishable height knots fall back without changing the grid.

C, D, E, I and K support plotted and compact launches in Section, Sweep and Volume. G uses C for a horizontally varying Volume, as on the CPU. The same settings validation applies to single rays and large batches. The C-family and D/I/K hardware integrator uses single precision, compensated coordinates, momentum and travel integrals, and adaptive midpoint steps capped at 2 km of group range. The tolerance tightens the step cap, with a finite precision floor. This differs from the CPU solver's local error estimator. Device legs are marked approximate. The host computes antenna gain, reflection, empirical absorption, mode history and branch pruning.

Create an `Ensemble::new(medium)` for each frozen model and construct each solver with `ensemble.engine(settings)`. Identical scalar legs can supply C, E centers and C substitutions. D and I can share matching magnetic legs. Each engine still applies its own ground, polarization and antenna calculations. The `reused_cubecl_legs` and `reused_wgpu_legs` counters are included in `gpu_legs`. They do not represent new submissions. Use `readback_bytes` to measure transfer volume.

For 3D fan projection, `with_map_routes(threshold_km)` trades extra device work for smaller readbacks. One-hop returns can keep the peak samples for cross-track classification. Winding paths, near-threshold cases and multiple hops need ordered coordinates. Use a normal engine when plotting the trajectory.

E estimates spreading from two orthogonal pairs of launch perturbations. Only returning centers need these probes. The device retains plotted samples for the center alone. When a neighboring direction penetrates the layer, the engine narrows the angle by a factor of four and repeats the affected probes through their previous reflections. After up to three refinements it can use a one-sided derivative with the returning center and one valid neighbor on each axis. A missing axis leaves the tube unresolved.

A and B use displaced shell arcs and simplex traversal respectively. H uses vertical quadrature and a twelve-part action-preserving solve in varying layers. If an approximation breaks down, the engine collects the affected launches and starts full scalar legs on the GPU. These carry the same substitution flag as CPU method C restarts.

The device contract requires empirical per-leg absorption. L uses Appleton and Booker branches with Cash–Karp stages. M and N use RK4 startup, then Adams predictor/corrector steps with their respective dispersion equations. O uses RK4 and P uses Dormand–Prince. L–P compute the spatial derivative of a cubic magnetic interpolant, and O differentiates the index analytically on steep, smooth segments. O retains its centered gradient stencil near turns, cutoffs, thin layers and strong gradients. P differentiates the local vertical and index directly below cutoff, switching to the centered stencil in the continuation. Its steps are capped at 5 km in the 60–500 km altitude band. The CPU supports additional media with explicit collision profiles and double-precision derivatives.

A dispatch advances up to 2,048 accepted steps for the midpoint, shell and mesh kernels or 256 steps for L–P. H completes one action solve per invocation. Long flights resume from their checkpoints. Restarts use a separate batch so every invocation in a wave interprets checkpoint words the same way. The device refines difficult steps, including grazing landings, and can restart a leg twice at smaller steps. An unresolved leg ends with `Stop::Numerical` or `Stop::Limit`. A missing device, dispatch failure or readback failure can move a batch to the next backend. Numerical problems stay local to the affected ray. Inspect `Trace.stops`, `Survey.cancelled`, `Raster.incomplete` and `acceleration_stats()`.

## Reproduce the checks

```sh
cargo test --release --locked
cargo test --release --locked --features gpu
cargo test --release --locked --features gpu --lib gpu:: -- --include-ignored --test-threads=1
cargo test --release --locked --manifest-path kernel-gen/Cargo.toml --target-dir target
cargo run --release --locked --example gridded
cargo run --release --locked --features gpu --example accelerated -- CDI 12
cargo run --release --locked --features gpu --example accelerated -- C 180
```

The third command requires real hardware. It checks each backend, a simulated backend outage, a near-critical launch, shallow incidence, retained paths, two-hop histories, group delay, reflection loss, tube spreading and radio scoring. The full suite with `-- --include-ignored` also needs the original app reference files described in the [README](README.md). The benchmark prints hardware statistics, compares stop decisions and mode histories per launch, and reports endpoint separation only for matched histories.

## Historical measurements on the development Mac

These are individual release runs on a shared Intel Core i9 Mac with 16 Rayon workers. Other jobs were active and run times varied. The synthetic 14 MHz field varies horizontally, with 37 latitudes, 72 longitudes and 501 heights. Each direction starts at 40° N, 75° W. The timers cover surveys and exclude source preparation, compilation of the Rust application, raster deposition and link fitting.

### CPU comparison

The original and optimized CPU runs used the same 12 bearings × 26 elevations with a two-hop limit. G used Sweep. The other forward solvers used Volume. The results below use the gridded lines of [gridded.rs](examples/gridded.rs). All surveys finished with the same hit counts as the original build. The original E number uses the completed retry with a longer timeout.

| Method | Earlier CPU seconds | Optimized CPU seconds | Ground arrivals |
|---|---:|---:|---:|
| A | 0.493 | 0.199 | 462 |
| B | 0.953 | 0.562 | 462 |
| C | 3.140 | 1.622 | 462 |
| D | 6.631 | 2.948 | 932 |
| E | 48.882 | 20.454 | 462 |
| G | 0.286 | 0.114 | 462 |
| H | 3.084 | 1.202 | 462 |
| I | 8.771 | 4.922 | 1,391 |

F and J require targets. In a separate scalar Chapman test at 1,238.181 km, density evaluations fell from 32,212 to 13,242 for F and from 649,641 to 454,076 for J. Both retained the high and low pair. These counts measure work saved. Elapsed time depends on the cost of each density evaluation. See the [endpoint regressions](tests/search_regression.rs).

### GPU comparison

[accelerated.rs](examples/accelerated.rs) accepts a list of methods, bearing count, hop limit and `Volume` or `Sweep`. It runs a CPU reference and each compiled GPU route. The example uses a threshold of 32 to keep small batches eligible. First calls include device setup and any shader compilation needed by the process. The warm column uses a second survey with the same engine. Comparisons are against the CPU within each run.

| Method | Launches | CPU s | CubeCL first / warm s | Direct wgpu first / warm s | Matched hits | Median / p95 / worst distance in km |
|---|---:|---:|---:|---:|---:|---:|
| C | 4,680 | 21.05 | 6.17 / 5.39 | 5.66 / 5.95 | 6,918 | 0.282 / 3.090 / 13.181 |
| C | 312 | 1.46 | 0.91 / 0.66 | 0.70 / 0.62 | 462 | 0.263 / 3.200 / 8.812 |
| D | 312 | 2.91 | 1.06 / 0.88 | 1.08 / 1.01 | 932 | 0.278 / 2.875 / 8.584 |
| E | 104 | 7.25 | 7.05 / 6.50 | 6.71 / 6.87 | 154 | 0 / 0 / 0 |
| I | 312 | 4.29 | 1.34 / 1.37 | 1.32 / 1.28 | 1,391 | 0.357 / 3.417 / 8.584 |

All five rows used Volume and a maximum of two hops. Both backends agreed with the CPU on launch stop decisions, hit counts and mode histories in these tests. In the 4,680-launch survey, 6,961 legs ran on the device and 1,178 legs used the CPU. E screened 24 of 181 legs on the device and retained all ground hits on the CPU. Its benefit depends strongly on how many rays escape. These comparisons measure differences from a numerical reference. Observational errors and long-range accumulation can be larger.
### Signal and multi-hop checks

A repeat of the 312-launch, two-hop Volume case measured the absolute difference in received dBm per watt between matched paths under the same isotropic, uniform-land assumptions. At the 95th percentile it was 0.006 dB for C, 0.005 dB for D and 0.019 dB for I. The respective maxima were 0.011, 0.013 and 0.087 dB. Each comparison follows the ray to its own landing. A displacement near a skip edge or across a coastline can change which paths contribute to a given receiver.

To check accumulation over a longer route, run

```sh
cargo run --release --locked --features gpu --example accelerated -- C 12 8 Sweep
```

This 2.5D case used 312 launches and up to eight hops. The CPU took 4.18 s. Warm CubeCL took 1.00 s and direct wgpu 0.90 s. Both matched all 1,830 arrivals by launch and history. Endpoint differences had a median of 1.68 km, a 95th percentile of 16.38 km and a maximum of 49.21 km. Absolute transfer-level differences were 0.002, 0.010 and 0.050 dB at those same statistics. Use the CPU solver for specific receivers and to confirm fine map boundaries.

These tests ran on Intel macOS. Use `cargo check --locked --all-targets --features gpu` to check the combined GPU features on a 64-bit target. Hardware behavior on Apple Silicon, Windows, Linux and other ARM machines remains unverified.
