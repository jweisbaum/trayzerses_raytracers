# M · IONORT

M independently implements the ray equations and numerical methods described
in [Azzarone et al. (2012)](https://arxiv.org/abs/1202.2079) and
[the 2023 IONORT update, section 2](https://www.mdpi.com/2072-4292/15/21/5111).
It uses the app's plasma, geomagnetic field, ground, receiver and antenna
models. No external executable, model download or Fortran runtime is required.

## Propagation

The independent variable is group path in kilometres, equal to light speed
times propagation time. The state consists of the Earth-centred position,
normalized wave vector and line integrals for geometric length, optical
phase path, ground range and absorption. Earth-centred Cartesian coordinates
avoid a longitude singularity at the poles.

M shares the engine's cold-plasma Hamiltonian and its derivatives. This
form of the Appleton–Hartree dispersion relation remains finite at a
zero wave vector. It traces both ordinary and extraordinary waves when
a magnetic field is present and uses the scalar limit when the field is
zero. The trajectory uses the real collisionless dispersion. A supplied
collision rate contributes first-order weak absorption. The engine uses
empirical absorption when the provider lacks collision data.

The numerical integrator in [ionort.rs](src/ionort.rs) starts with classical
fourth-order Runge–Kutta. After four equally spaced derivative samples
become available, it predicts with four-step Adams–Bashforth, corrects with
three-step Adams–Moulton, and evaluates the derivative at the corrected state.
The predictor–corrector difference and dispersion residual control step size.
Changing the step restarts the history so coefficients always refer to the
correct group distances. Cubic Hermite interpolation locates turns, ground
hits, range limits and model exits inside accepted steps.

**Volume** follows the full 3D flow. **Section** and **Sweep** project
the canonical derivatives onto the selected vertical plane. These
constrained modes approximate a magnetoionic trajectory. The host engine
handles ground reflections, fan launches, endpoint shooting, route filtering
and coverage. M can use the GPU for empirical-loss surveys and final paths.
It restarts RK4 history on step changes and at device checkpoints.

## Comparison with IONORT 0.7.2

The upstream reference is the [INGV Fortran
distribution](https://github.com/blair3sat/ionosphere-rt/tree/6c2f73c641bfe21b1114a5cfb490d23b10b7a428/FORTRAN)
mirrored by Blair3sat. The [distribution
notice](https://github.com/blair3sat/ionosphere-rt/blob/6c2f73c641bfe21b1114a5cfb490d23b10b7a428/old-README.TXT)
credits Cesidio Bianchi and Alessandro Settimi for the Fortran core
and Adriano Azzarone for the MATLAB interface, and identifies the package as
CC BY-NC-ND 3.0. This repository includes only the independent Rust
implementation and numerical checks. It contains no upstream program or
data files.

[Regression tests](src/ionort/tests.rs) compare 12 one-hop group paths and
geographic endpoints with values computed locally from the original
single-precision Chapman NF and WF programs. The test uses the supplied
transmitter, alpha-Chapman layer (6.5 MHz, 300 km, 62 km scale height),
and axial dipole (0.8 MHz equatorial gyrofrequency). NF gives the unmagnetized
result. WF supplies ordinary and extraordinary results.

| MHz | Elevation | Bearing | NF group km | O group km | X group km |
|---:|---:|---:|---:|---:|---:|
| 3 | 1° | 0° | 2624.738 | 2597.662 | 2585.852 |
| 8 | 20° | 45° | 1201.950 | 1209.115 | 1190.096 |
| 14 | 12° | 90° | 1963.005 | 1968.662 | 1953.472 |
| 10 | 20° | 70° | 1325.679 | 1332.140 | 1314.575 |

To reproduce the reference values, build each Chapman program using
GNU Fortran with `-std=legacy -ffixed-form`. GNU Fortran 16 requires a
formatting fix in diagnostic FORMAT 1701, using L4 for the logical HOME
value. This affects only diagnostic text. Name the input `DATA_IN.txt`
and set W(7) to MHz, W(11) to bearing in radians, W(15) to elevation
in radians and W(1) to 1 for O or −1 for X. Keep all other supplied entries
unchanged. Read the last ground position as radius, colatitude and longitude
in radians, and read the group path in km.

Across the 12 cases the largest absolute differences were about 0.349 km
at the endpoint and 0.343 km in group path, both at the 1° launch. At
12° and 20° both differences stayed below 0.016 km. The Rust calculations
use the shared Earth radius of 6371.0088 km, double precision and their own
step-size control. These checks cover the Chapman propagation core.
They do not establish equivalence with the later Fortran 90 edition,
other ionosphere inputs or INGV's separate homing interface.
