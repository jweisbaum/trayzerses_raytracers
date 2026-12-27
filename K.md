# Method K · PHaRLAP-like HF ray tracing

[Method K](src/pharlap_like.rs) adapts the ray equations from the original dashboard’s Rust port of PHaRLAP 4.7.4. The standalone library needs no app, MATLAB, C code, external propagation library or live data service. Choose `Method::K` on the same `Engine` used by A through J.

For a Python interface to PHaRLAP, see [HamSCI’s PyLAP](https://github.com/HamSCI/PyLap) and the [workshop poster by Diehl et al. (2023)](REFERENCES.md#k--pharlap-like).

| Geometry | Equations | Uses |
|---|---|---|
| `Section` · 2D | Scalar Coleman equations, one great-circle plane | Inspect bounces at a selected bearing or home to a receiver |
| `Sweep` · 2.5D | Independent Coleman sections through the supplied medium | Coverage maps with many bearings and elevations |
| `Volume` · 3D | Cartesian Haselgrove equations for the ordinary and extraordinary waves, or a scalar wave with no magnetic field | Off-plane propagation, magnetic splitting and 3D receiver searches |

## Run a search

```rust
use hf_raytracers::*;

fn main() -> Result<(), Error> {
    let atmosphere = Chapman::default();
    let tx = Station::at(Geo::new(40., -75.));
    let rx = tx.at.destination(90., 1700.);
    let engine = Engine::new(&atmosphere, Settings {
        method: Method::K,
        geometry: Geometry::Volume,
        mhz: 14.,
        max_hops: 1,
        paths: true,
        ..Settings::default()
    })?.with_acceleration(Backend::Auto);
    let ctl = Control::default().on_progress(|p| {
        eprintln!("{:?} {} / {}", p.stage, p.done, p.total);
    });
    let options = Search { long_path: false, ..Search::default() };
    let arrivals = engine.connect(&tx, rx, options, &ctl)?;
    for ray in &arrivals.paths {
        let h = &ray.hit;
        println!("{:?}  az {:.3}°  el {:.3}°  {:.3} ms  miss {:.3} km",
                 h.history, h.launch.az_deg, h.launch.el_deg,
                 h.delay_ms(), ray.miss_km);
    }
    println!("limited={}   {:?}", arrivals.limited, engine.acceleration_stats());
    Ok(())
}
```

`Engine::new` splits power equally between O and X for a magnetic volume. In a zero field it launches one scalar wave. On a K volume use `.with_k_mode(Mode::O)?`, `.with_k_mode(Mode::X)?` or `.with_k_mode(Mode::Scalar)?` to launch one mode with all available power. Scalar mode suppresses the field explicitly. Selecting a mode resets the engine’s survey identity and acceleration statistics. Section and Sweep always use scalar propagation.

### Use the existing radio interfaces

* For plots, pass a list of `Launch` angles to `survey` with `paths: true`. Use `section_svg` for a single bearing. `Hit::legs` stores the path and apex of every completed hop. Escaping plots are in `Trace::exits`.
* For a map, call `map` or `map_adaptive` on a Sweep or Volume engine. Use `deposit` on a retained survey to try other antennas. Use `score_raster` for power, bandwidth, noise and SNR assumptions on the same link geometry. The [radio interfaces](README.md) provide S readings, signal, SNR, required power, receivability and conditional reliability. Transmit power affects the link budget. The ray equations are linear in the signal.
* For receivers, call `connect` or `connect_batch`. For WSPR, RBN and PSK reports, use `fit` or `fit_batch` with the same carrier and atmosphere as the observations. All homed arrivals are recomputed in double precision. Inspect high and low branches, `limited` and `ambiguous`. A finite angular search can miss a branch. [Homing guide](HOMING.md)
* To change the ionosphere, use the same `Medium`, `Volume`, `Anchors` and `Environment` adapters as the other tracers. They accept IRI, SAMI3, WAM-IPE, NeQuick 2, NEDM and SMI outputs, GloTEC constraints, magnetic overlays and soil sources. Supply a background profile for TEC constraints. Source resolution and height knots are preserved. [Mixed-source example](tests/composite.rs)
* Use `Control` for progress, cancellation or an optional job deadline. The single-report search has a cooperative 29-second budget. Batch callers set a shared deadline. Reuse one engine for one immutable atmosphere, method, geometry and carrier.

## Relationship to the Rust port

K uses the reference port’s Coleman radial momentum and central angle equations in sections, and its Haselgrove coefficients and complex Appleton–Hartree absorption in 3D. The plasma coefficient is 8.06163849431291 × 10⁻¹¹ MHz² per electron/m³. The gyrofrequency factor is 27,992.492071667 MHz/T. Collision rates are in inverse seconds. A complete collision profile gives integrated loss. With an incomplete profile, the selected collision policy determines whether to report missing data or use an empirical loss for the whole leg.

The CPU solver uses the reference port’s Bogacki–Shampine 5(4) coefficients. K advances in group distance, handles a step rejection before computing the last two stages when possible, and locates the apex and terminal crossings by cubic interpolation. It omits the full scientific state history, time derivatives, Doppler spread and irregularity diagnostics. Geographic coordinates, antenna height, reflection, cumulative range and raster locations follow the standalone library’s 6,371.0088 km sphere. The reference port uses WGS84. Positions, interpolants, step control and terminal events can differ.

The 3D CPU solver also checks how closely each trial step satisfies the dispersion relation. If the residual changes by more than 1% of its allowed magnitude or exceeds the overall limit, the solver halves the step and retries from the last accepted point. This catches steep gradients that both embedded estimates can miss. Only accepted steps contribute to the path, travel time and bounces. At the 0.1 m minimum step, a residual above the overall limit still produces `Stop::Numerical`.

Each 3D mode retains its identity at ground bounces. K uses the common radio model for antenna patterns, horizon masks, conductivity, permittivity and specular reflection losses. Choose I to explore polarization conversion at a bounce, E for dynamic ray tubes and J for isolated fold diffraction. K uses geometric path length for spreading.

## Runtime choices

CPU is the default even with GPU features compiled. Rayon parallelizes independent rays, link candidates and radio calculations. Section and Sweep can reuse radial trajectories for repeated elevations in a stratified medium with coordinate storage disabled. Ground losses still use the real bounce sites. A varying field uses one native interpolation stencil for the density and its derivatives. The scalar solver computes only the vertical derivative. The 3D solver also differentiates the horizontal interpolation and the built-in dipole. Arbitrary medium callbacks use nearby density or field probes.

Build with `--features gpu` and request `Backend::Auto` for CubeCL, direct wgpu and CPU fallback in that order. CubeCL uses its wgpu runtime. The two routes share Rust kernel source and may use the same physical device. An ordinary CPU build works with the same application code. The [acceleration guide](ACCELERATION.md) describes device support, the 192 MiB scene cap and counters.

* GPU work includes plotted fans, adaptive launches, homing probes and final receiver paths. The device advances a compensated single-precision midpoint approximation to K’s equations. Both processors use monotone cubic interpolation on geographic volumes and blended quadratics on periodic sections. The device marks accepted legs as `approximate`.
* Plots save endpoints and every eighth accepted step. Available memory and device limits determine the number of plotted rays in each dispatch. Each ray has room for 256 intermediate points per dispatch. Long paths continue from device checkpoints. Compact probes omit coordinate storage.
* One launch is enough by default. Device tracing accepts the same launch angles, carrier settings and tolerances as the CPU. Custom density and magnetic fields require matching device inputs. The GPU refines sensitive legs and reports unresolved ones. A device outage can move the batch to the next backend.
* Use `Backend::Cpu` to compare with an independent adaptive double-precision solve. Multi-hop errors can accumulate on both processors.

## Reference checks and timings

[Reference rows](tests/k_reference.rs) were generated by the original dashboard’s Rust port of PHaRLAP 4.7.4 using the [independent generator](tests/fixtures/k_generate.rs). The two-layer profile has a 1.5 km reference height spacing and an altitude-dependent collision rate. The magnetic tests use a constant ECEF vector of (15, 10, 30) µT. At 14 MHz, the 12° and 26° rays returned and the 60° rays escaped for 2D, 2.5D, scalar 3D and both magnetic modes. The comparison uses the ordinary K sphere and a separate radius-normalized check. For the ordinary sphere the largest ground-range difference was 0.304 km and the largest integrated loss difference was under 0.002 dB. A ground-range difference compares lengths along each Earth model. The geographic endpoints may differ more because the angular displacement for the same distance depends on radius.

The tables below are single release runs on a busy Intel Core i9 Mac with 16 Rayon workers. Other tasks ran concurrently. Treat timings as examples. No Windows, Linux, Apple Silicon or other ARM GPU was available for runtime testing here.

### Varying synthetic ionosphere

The [survey benchmark](examples/accelerated.rs) traces 14 MHz, up to two hops from 40° N, 75° W, with a 37 × 72 × 501 input field. Each bearing has 26 elevations. The two 3D modes run together. The timer excludes source preparation and map deposition. First calls include backend initialization. Warm calls reuse the engine. The benchmark lowers the threshold to 32 to exercise smaller batches.

| Geometry | Launches | CPU s | CubeCL first / warm s | Direct wgpu first / warm s | Matched arrivals | Endpoint difference median / 95th / worst km |
|---|---:|---:|---:|---:|---:|---:|
| Sweep | 312 | 0.69 | 3.75 / 0.24 | 2.73 / 0.45 | 460 | 0.361 / 2.923 / 6.383 |
| Volume | 312 | 2.02 | 1.72 / 0.60 | 0.97 / 0.70 | 932 | 0.272 / 2.592 / 7.715 |
| Sweep | 4,680 | 10.98 | 3.58 / 3.73 | 4.56 / 3.58 | 6,910 | 0.315 / 3.215 / 13.266 |
| Volume | 4,680 | 30.63 | 10.86 / 9.70 | 9.72 / 9.96 | 13,965 | 0.253 / 2.860 / 12.407 |

In these four cases both hardware routes agreed with CPU stop classifications and mode histories. The large 3D batch accepted 14,044 legs on device and ran 2,315 on the CPU. The 95th percentile difference in one-watt transfer was 0.005 dB in that case with uniform ground and isotropic antennas. Small geographic shifts can have a larger effect at a coast, terrain obstruction or coverage edge. This benchmark tests numerical agreement within K. It cannot establish real-world forecast accuracy.

At one receiver 1,700 km away, 3D short-path homing at 1° spacing and one hop found three arrivals using each backend. CPU took 7.04 s, CubeCL took 8.62 s and direct wgpu took 7.09 s. The farthest verified endpoint was 45.7 m from the requested site. Corresponding CPU and GPU-assisted endpoints were at most 1.7 m apart. The [homing benchmark](examples/homing.rs) uses a threshold of one, so even a small proposal batch can incur dispatch overhead. CPU is a good starting point for one link.

### Uniform synthetic ionosphere

On the radial Chapman benchmark with a 20-hop ceiling and a 40,100 km range limit, CPU took 0.090 s for 90 plotted Section launches and 0.435 s for 4,680 compact Sweep launches. Some trajectories reached the range limit before hop 20. The fast Sweep result reflects reuse of 26 elevations across 180 bearings. A separate two-receiver Chapman volume search found seven verified arrivals on all three routes and marked both receivers limited. Its 0.1° launch reached the configured range cap on one mode. Inspect `Trace::stops`, `Connections::limited` and `Fit::limited` when comparing candidates.

### Reproduction

```sh
cargo test --release --locked
cargo test --release --locked --test k_reference -- --nocapture
cargo test --release --locked --features gpu --test k --test homing -- --include-ignored --test-threads=1
cargo test --release --locked --features gpu --lib gpu:: -- --include-ignored --test-threads=1
cargo run --release --locked --example benchmark -- K Section 20
cargo run --release --locked --example benchmark -- K Sweep 20
cargo run --release --locked --features gpu --example accelerated -- K 180 2 Sweep
cargo run --release --locked --features gpu --example accelerated -- K 180 2 Volume
cargo run --release --locked --features gpu --example homing -- K 1 grid 1 Volume 1
```

Replace 180 bearings with 12 for the 312-launch cases. The commands with `--include-ignored` above require real compute hardware. The standard tests and the embedded K reference rows are self-contained. Rebuilding the reference rows requires the original dashboard source linked as described in the generator.
