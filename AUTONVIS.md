# O · AutoNVIS

O is an independent Rust implementation of the index-gradient approach in
[n4hy/AutoNVIS](https://github.com/n4hy/AutoNVIS/tree/4bfda5a549b8a42544bc0cde9fd7748fd885958c/src/raytracer).
The references are the Python [Appleton–Hartree calculation](https://github.com/n4hy/AutoNVIS/blob/4bfda5a549b8a42544bc0cde9fd7748fd885958c/src/raytracer/electron_density.py#L185-L313)
and [default RK4 ray solver](https://github.com/n4hy/AutoNVIS/blob/4bfda5a549b8a42544bc0cde9fd7748fd885958c/src/raytracer/haselgrove.py#L600-L810).
The [upstream README](https://github.com/n4hy/AutoNVIS/blob/4bfda5a549b8a42544bc0cde9fd7748fd885958c/README.md#license)
lists the license as undetermined. No AutoNVIS code, binaries, data or
services are bundled.

## Physical conventions

[autonvis.rs](src/autonvis.rs) evaluates the complex phase index at the
angle between the current wave normal and magnetic field. The shared
[gradient integrator](src/index_ray.rs) uses Earth-centred Cartesian
coordinates for both vectors. The upstream ray solver passes Cartesian
components to a routine expecting a local direction.

With electron density in m⁻³, magnetic field in tesla, collision rate
in s⁻¹ and carrier frequency in MHz, the dimensionless inputs are

```text
X = Ne (8.97866275 × 10⁻⁶ / f)²
Y = 27992.49247 B / f
Z = ν / (2π f × 10⁶)
```

The upstream Python uses electrons/cm³ with a rounded plasma frequency
coefficient. Its executable gyrofrequency conversion gives 0.14 MHz at
50,000 nT. Using the electron charge-to-mass ratio gives 1.3996246235 MHz.
O also corrects the branch labels. For perpendicular propagation on the
low-density side, the ordinary branch has `n² = 1 − X/(1 − iZ)`.

## Propagation and limits

* O uses the default fourth-order Runge–Kutta method and samples the index
  1 km to either side of each coordinate. In terms of phase index
  `μ = Re(n)` and optical momentum `p = μ tangent`, the gradient model uses
  `dr/dt = p`, `dp/dt = ∇(μ²)/2`. Here `t` has units of km and a step
  advances approximately `μ dt` in space. The gradient sign makes rays
  curve toward higher phase index. The Python implementation steps a unit
  direction down the index gradient and explicitly flips its radial
  component at a complex-index threshold. O follows turns continuously
  and extends the first cutoff locally for derivative probes.
* This is an approximate magnetoionic solver. It updates the field angle
  along the path and neglects the difference between wave-normal and
  group-velocity directions. It keeps the AutoNVIS reciprocal-phase-index
  approximation for group delay. Trajectories and delay can differ from
  the original Python implementation and from full Hamiltonian propagation.
* The engine supplies the density and field throughout the selected
  domain, including heights below 50 km. The upstream solver assumes
  vacuum below that height. When the host supplies a collision rate, the
  magnitude of the imaginary index gives the integrated attenuation.
  Otherwise O uses collisionless refraction and host empirical loss.
  The upstream model's exponential collision profile is not imposed.
* Sections and sweeps constrain the gradient to the launch plane.
  Volume tracing allows out-of-plane refraction. The engine handles
  terrain, ground bounces, homing and link budgets. O supports GPU surveys
  and homing with collisionless refraction and empirical loss.

## Reference checks

Run `cargo test --manifest-path vendor/hf-raytracers/Cargo.toml autonvis`
from the Trayzers project root. The tests compare both branches against an
independent complex-number calculation with the corrected units and
branch labels. They use 10 MHz, 50 μT, an angle of 60°, `X = 0.36` and
`Z = 0` or `0.01`. The reference expression is

```text
U = 1 − iZ
A = |Y|² sin²θ / (2(U − X))
D = U − A ± sqrt(A² + |Y|² cos²θ)
n = sqrt(1 − X / D)
```

Use the plus sign for ordinary and the minus sign for extraordinary.
Evaluating at `X = 0.359` and `0.361` across 2 km gives the centred
derivative of `μ²/2`. A second test traces through uniform plasma from
100 km altitude, compares the endpoint with the analytic line–sphere
intersection, and checks geometric length, phase, delay and absorption.
