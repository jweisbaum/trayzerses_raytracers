# L · AU-Ray

This Rust implementation follows the propagation equations in Elias Hirvonen,
Kirsti Kauristie and Esa Kallio (2025), [AU-Ray Program for Modeling Radio Wave
Propagation in the Ionosphere](https://doi.org/10.1029/2024RS008209), sections
2.1–2.3. The original software credits Mathias Fontell (v0) and Elias Hirvonen
(v1).

The authors' [demo and supporting material](https://doi.org/10.5281/zenodo.15301110)
are published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The archive includes a compiled Linux demo, configuration files, profile grids
and reference trajectories. The article directs requests for the full source
to the authors. After implementing the equations in Rust, we decompiled
the three demo executables with Ghidra and compared the solver with the
published data.
The app runs the Rust implementation and ships no AU-Ray executable.

## Integration

Select `Method::L` in the common `Settings`. Launches use the same `Engine`,
`Medium`, stations, search policies, ray fans, maps and link calculations as
the other methods.

- In `Volume`, the solver evolves Cartesian position and normalized wave
  vector `p = ck/ω` in three dimensions. In `Section` and `Sweep`, the app
  constrains the derivatives to the launch plane. This approximation differs
  from supplying a radially stratified profile in a 3D magnetic field.
- Ordinary and extraordinary modes start on separate complex
  Appleton–Hartree branches. Above `X = (fp/f)² = 0.1`, a nonzero magnetic
  field selects the real Booker polynomial for the equations of motion.
  Both longitudinal terms use `(p·Y)²` to preserve dimensions and symmetry
  under field reversal. The isotropic limit uses the scalar dispersion
  relation directly. On crossing X = 1, a collision ratio above the
  critical value changes the characteristic sign. Ground reflections use
  the engine's Fresnel amplitudes and AU-Ray polarizations evaluated at
  the 1 km boundary. The stronger outgoing wave continues, with ties
  preserving the incident wave.
- Cash–Karp 5(4) steps advance group path in kilometres. Phase, geometric
  distance and collisional absorption are integrated alongside the six
  coordinates. The step starts at 0.1 µs subject to the configured cap.
  Each trial and its retries use the same equation selected at the start.
  The app's tolerance applies to position and wave vector errors in SI units.
  Cubic interpolation locates ground, ceiling, range limit and turning
  points within accepted steps.
- The application supplies density in electrons/m³, field in tesla and optional
  collision frequency in s⁻¹. A known zero collision rate gives zero plasma
  absorption. If the medium lacks a collision profile, the engine estimates
  loss separately and marks it empirical. The kernel uses the shared medium
  and has no IRI, atmospheric model or data download of its own.
- CPU trajectories use double precision. For empirical loss, the GPU can
  trace the two branches with adaptive Cash–Karp steps, including final
  paths for homing. Mode selection on reflection stays on the host.

## Reference comparison

Download [au-ray-demo.tar](https://zenodo.org/api/records/15301110/files/au-ray-demo.tar/content)
(MD5 `eec80c8dbd97ec77c3a5961d4794b89c` as listed by Zenodo). From the
repository root, point `AU_RAY_DEMO` at the extracted directory.

```sh
AU_RAY_DEMO=/path/to/au-ray-demo cargo test --release \
  --manifest-path vendor/hf-raytracers/Cargo.toml --lib auray:: \
  -- --ignored --nocapture
```

The optional tests read the 2009-03-01 12 UTC electron and collision profiles
and all 51 trajectory records in the six Figure 3 and 4 text files. Some
launches occur in several files. The cases span 3–8 MHz, magnetic O and X
rays and a field-free control. The comparison uses a 1 m transmitter height
at 60.2° N, 24.9° E, a 600 km ceiling and a 1 µs maximum step. Endpoint
error is surface distance between the two subpoints, including for escaping
rays. Peak error compares maximum altitudes.

| Dipole defined in the archive | Ground/escape matches | Max endpoint error | Max peak error |
| --- | ---: | ---: | ---: |
| Figure 7 preset, 30.4 µT, 80.31° S 107.38° E | 51/51 | 0.2911 km | 0.2572 km |
| Figures 3 and 4 presets, 29.6 µT, 80.59° S 107.32° E | 51/51 | 14.9722 km | 1.3459 km |

The Figure 7 field reproduces the archived trajectories more closely even
though the accompanying Figures 3 and 4 configurations specify a different
dipole. The files do not establish which field produced the stored points.
Both presets are exercised only in tests. Live calculations always use
the selected medium.

### Figure 5 arrivals at 4 and 5 MHz

The first sample uses 128 evenly spaced records from 305,068 archived first
arrivals. The reflected samples use 48 evenly spaced pairs of ordinary and
extraordinary launches per file. All recorded comparisons below start at
the transmitter. A matching history means every leg reached the ground in
the recorded mode. It does not impose any endpoint tolerance.

| Intermediate reflections | Field | Matching histories | Median endpoint error | 95th percentile | Median absolute loss error | Median archive delay excess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 30.4 µT | 128/128 | 18 m | 90 m | 0.00057 dB | 28.35 µs |
| 0 | 29.6 µT | 128/128 | 613 m | 5,562 m | 0.12767 dB | 28.43 µs |
| 1 | 30.4 µT | 96/96 | 49 m | 305 m | 0.00110 dB | 55.36 µs |
| 2 | 30.4 µT | 96/96 | 76 m | 489 m | 0.00222 dB | 82.14 µs |

The first-arrival file contains 87,840 distinct angle pairs at 4 MHz.
The loss comparison assumes the same number of isotropic launches at both
frequencies, each divided equally between O and X. That gives a launch
offset of 10 log10(2 × 87,840) = 52.44722 dB. The example configuration
lists 87,120. This normalization is a test assumption. The demo advances
elapsed time using the next proposed step. L sums the steps actually taken.

### Mode changes at the surface

With each recorded ground strike as input, the reflection calculation
reproduced 279,756/279,756 decisions in the one-reflection file and
553,504/553,504 in the two-reflection file, including all 68 changes
of mode. Only complete O/X pairs were used.

We also launched every mode-changing branch in those pairs from the original
transmitter. With one reflection, 15/15 returned and 13/15 matched the
recorded mode history. With two reflections, 33/36 returned and 26/36
matched. For matching histories, median endpoint errors were 4.05 km and
1.97 km, with maxima of 2,202 km and 1,710 km. These rare paths are
sensitive to the propagation into each bounce. The data contain successful
arrivals, so this comparison cannot establish false-positive rates across
all launches.
