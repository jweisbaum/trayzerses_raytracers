# P · PyRayHF

P ports the spherical gradient solver in
[PyRayHF, revision 8fef3acc](https://github.com/victoriyaforsythe/PyRayHF/blob/8fef3acc61622b4b3261b2836991c71a06b2786c/PyRayHF/library.py)
to Rust. The [MIT license](PYRAYHF-LICENSE) covers the upstream code.
The app supplies electron density and magnetic field through its existing
`Medium` interface. No Python installation, PyIRI run or separate IGRF
download is needed.

## Scope and numerical differences

- P follows `find_mu_mup` for the collisionless ordinary and extraordinary
  indices and their scalar limit. Like the upstream `generate_input_2D`
  grid, it uses the angle of the field to local vertical. This treats each
  mode as a scalar index field. It omits wave-normal-dependent walk-off.
  The shared link model estimates absorption.
- `rhs_spherical` and `trace_ray_spherical_gradient` evolve a position and
  unit tangent along geometric arc length. P uses the equivalent Earth-centred
  equations for optical momentum `p = μ tangent`, with `ds = μ dt`,
  `dr/dt = p` and `dp/dt = ∇(μ²)/2`. Squared phase index and the product of
  phase and group indices avoid division by a vanishing phase index at a
  simple turning point. Both backends use adaptive Dormand–Prince RK45.
  The CPU uses centred differences on the supplied medium. Below cutoff
  the GPU differentiates the interpolated density, field, and local
  vertical directly. It uses centred differences in the continuation
  beyond cutoff and limits steps to 5 km between 60 and 500 km altitude.
- Section and sweep runs constrain the gradient to the launch plane.
  Volume runs extend the spherical model by retaining the transverse
  gradient. The upstream 1D and Cartesian solvers, input generation,
  plotting and fitting utilities are outside this port.
- The upstream spherical wrapper passes `[r, φ, v_r, v_φ]` to Cartesian
  event functions that check the second coordinate for ground. P locates
  the ground and model ceiling using radius. The upstream field
  `group_path_km` holds geometric length. The corresponding Rust group
  path is `group_delay_sec × 299792.458` km. P integrates both phase and
  group paths during propagation.

## Reproducing the reference tests

Run `cargo test --lib pyrayhf::` in this crate. The tests use frozen
reference values generated with the revision above, NumPy 1.24.4 and
SciPy 1.10.1.

1. Evaluate `find_mu_mup` in both modes at 14 MHz with 7.936 × 10¹¹
   electrons/m³, a 45 µT field and angles of 0°, 37° and 90°. The tests
   compare μ² and μ times the group index.
2. Use a sphere of radius 6371.0088 km and a Chapman layer with
   `u = (height_km − 300) / 45` and
   `Ne = 7.936e11 exp((1 − u − exp(−u)) / 2)` electrons/m³. Launch east
   from sea level on the equator at 12° and 25° elevation. For the scalar
   run evaluate `μ = sqrt(1 − X)` and its radial derivative analytically,
   with `X = Ne (8.97866275 / 14e6)²`. For O and X use a constant 45 µT
   field at 37° to vertical. Evaluate the upstream indices every 0.01 km
   from −1 through 1001 km and interpolate with SciPy `CubicSpline`,
   taking the radial derivative from the phase spline.
3. Integrate upstream `rhs_spherical` with `solve_ivp` RK45, a maximum
   step of 1 km, relative tolerance 1e−11 and absolute tolerance 1e−13.
   Accumulate the two index integrals over arc length. Record the apex
   at zero radial velocity and stop on the downward crossing of the
   surface radius. The tests check range, landing, apex height and
   geometric, phase and group lengths to within 2 m. These radial profiles test
   the 2D solver. They do not establish accuracy in a structured 3D
   ionosphere.
