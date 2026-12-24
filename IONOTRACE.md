# N · Ionotrace

N adapts Andrew Wetzel's [ionotrace 0.5.7](https://docs.rs/crate/ionotrace/0.5.7/source/src/)
implementation of OT 75-76. The upstream core is already Rust. The reference is
the [published crate](https://static.crates.io/crates/ionotrace/ionotrace-0.5.7.crate),
SHA-256 `d4bdc87df49c8612accc1b3b3b82aecf064a6969d80f7d841a1704b72d1a7851`.
The archive's VCS metadata records a modified working tree, so the archive
identifies the source more precisely than its commit. Preserve the
[MIT notice](src/ionotrace/LICENSE) with distributions.

## Scope

* [plasma.rs](src/ionotrace/plasma.rs) implements the full complex
  Appleton–Hartree index and its analytic partial derivatives from
  `models/refractive_index.rs` (AHWFWC and the zero-field AHNFWC limit).
  The engine launches separate ordinary and extraordinary rays in a magnetic
  field. Both terms reduce to the scalar expression when the field vanishes.
* [ionotrace.rs](src/ionotrace.rs) adapts `hamiltonian.rs`, `integrator.rs`
  and the single-hop loop in `tracer.rs`. Three fourth-order Runge–Kutta
  steps initialize an Adams–Bashforth predictor and Adams–Moulton corrector.
  A change of step size restarts the history. The host tolerance controls
  local error and drift from the dispersion relation. Cubic Hermite
  interpolation locates turning points and the first crossing of the ground,
  height ceiling or range limit.
* Positions are Earth-fixed Cartesian kilometres, wave momentum is
  `p = ck/ω` and the independent variable is group range `ct`. Cartesian
  derivatives include rotation of the field direction and avoid the spherical
  coordinate singularity at the poles. `Geometry::Volume` permits sideways
  propagation. `Section` and `Sweep` project the equations onto each launch
  plane and flag magnetized planar results as approximate.
* All runs read the engine's shared `Medium` for density in electrons/m³,
  magnetic field in tesla and optional collision rate in s⁻¹. Centred
  samples 20 m to each side supply spatial derivatives. No additional
  ionosphere download or upstream model configuration is needed. The host
  manages launch fans, homing, ground hops, terrain and link budgets.
  The CPU uses adaptive double precision. For empirical loss, the GPU
  uses the real-valued dispersion partials, native grid gradients and
  Adams integration for both launch scans and final paths.

## Output conventions

The published tracer writes its signed phase integral into both path fields.
N reports positive phase length, accumulates geometric distance separately
and uses the integration parameter for group length. For collisional runs,
N integrates first-order power attenuation along the real ray. With
`X = (fp/f)²`, `Y = eB/(mω)`, `Z = ν/ω`, and `F = Re(n²)/2`, this is

```text
D = 2F − 2X ∂F/∂X − Y · ∂F/∂Y − Z ∂F/∂Z
dL_dB/d(ct) = −10 log10(e) (ω/c) Im(n²) / D
```

The upstream absorption expression contains a second factor of the imaginary
part and can produce negative loss. The reference tests therefore compare
geometry and path lengths and check that collisional loss is positive and
finite. If collision data is absent in plasma, N traces with zero collision
frequency and leaves absorption to the host's empirical model. A missing
density sample terminates the ray as missing data. Singular dispersion or
unresolved integration error can terminate a ray with a numerical failure.

## Reference checks

Run `cargo test --manifest-path vendor/hf-raytracers/Cargo.toml ionotrace`
from the Trayzers project root. [reference_landings](src/ionotrace/tests.rs)
compares range, peak altitude, group range and phase length within one
metre for five cases. The stored values came from the 0.5.7 numerical core
compiled separately without its logging, serialization and builder macros.

For reproduction, use `TraceConfig::new(10.0, 20.0)` with a transmitter at
40° N, 0° E, azimuth 0°, `earth_r = 6371.0088`, `int_mode = 2`,
`step_size = 0.02` km and `max_steps = 130000`. Use the default Chapman
profile with `alpha = 0.5` and the full refractive index. The constant field
mode points along the local radius.

| Cases | fc (MHz) | hm (km) | sh (km) | fh (MHz) | Collision profile |
| --- | ---: | ---: | ---: | ---: | --- |
| Scalar | 8 | 300 | 45 | 0 | nu1 = nu2 = 0 |
| Ordinary, extraordinary | 8 | 300 | 45 | 0.8 | nu1 = nu2 = 0 |
| Ordinary, extraordinary | 10 | 250 | 100 | 0.8 | default EXPZ2 |

Interpolate the final two samples linearly to zero altitude. Read
`ground_range_km`, `t` and the magnitude of `phase_path` there, and
`max_height` from the trace. These comparisons cover radial media. Additional
tests check the analytic derivatives, out-of-plane bending in a tilted
medium, both modes in receiver homing, grazing intersections, cancellation,
domain limits and missing data.
