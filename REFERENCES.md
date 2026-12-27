# Raytracing references

The letters follow the [method comparison](README.md#method-comparison). Each work has one full entry, with short citations wherever other methods share it.

For A–J, the connections to the literature are inferred from the algorithms. H is the exception and cites Popov directly. For K–P, the method notes identify the source software or papers.

## A · Segmented quasi-parabolic shells

[Method A](src/fast/shell.rs) joins analytic quasi-parabolic (QP) arcs. It shifts each shell’s center to align the local radial direction with the sampled density gradient. The SMART papers are the closest comparison for choosing segments along the ray.

- Croft & Hoogasian (1968). [Exact ray calculations in a quasi-parabolic ionosphere with no magnetic field](https://doi.org/10.1002/rds19683169). The single-layer solution.
- Folkestad (1968). [Exact ray computations in a tilted ionosphere with no magnetic field](https://doi.org/10.1002/rds19683181). Group path and range when the ionosphere and Earth have different centers.
- Hill (1979). [Exact ray paths in a multisegment quasi-parabolic ionosphere](https://doi.org/10.1029/RS014i005p00855). Joined QP layers.
- LaBahn (1985). [Ray-tracing in a two-dimensional ionosphere](https://doi.org/10.1029/RS020i004p00972). QP tracing with horizontal density gradients.
- Norman & Cannon (1997). [A two-dimensional analytic ray tracing technique accommodating horizontal gradients](https://doi.org/10.1029/96RS03200). Introduces automatic segmentation along the ray.
- Norman & Cannon (1999). [An evaluation of a new two-dimensional analytic ionospheric ray-tracing technique: Segmented method for analytic ray tracing (SMART)](https://doi.org/10.1029/98RS01788).

## B · Affine density on simplices

[Method B](src/fast/mesh.rs) interpolates electron density linearly in each triangle or tetrahedron. The constant gradient gives a parabolic ray segment and a quadratic equation for each face crossing. The parallels here come from seismology and laser–plasma physics.

- Virieux, Farra & Madariaga (1988). [Ray tracing for earthquake location in laterally heterogeneous media](https://doi.org/10.1029/JB093iB06p06585). Linear squared slowness gives the same trajectory shape in a seismic cell.
- Kaiser (2000). [Laser ray tracing and power deposition on an unstructured three-dimensional grid](https://doi.org/10.1103/PhysRevE.61.895). The ray update is exact for a constant electron-density gradient.
- Colaïtis et al. (2021). [Inverse ray tracing on icosahedral tetrahedron grids for non-linear laser plasma interaction coupled to 3D radiation hydrodynamics](https://doi.org/10.1016/j.jcp.2021.110537). Analytic tracing through tetrahedra.

## C · Scalar Hamiltonian

[Method C](src/numerical.rs) uses group path as the independent variable. Its scalar equations correspond to the zero-field, collisionless limit of equation 21 in [Jones & Stephenson (1975)][ot]. [Kelso (1968)][kelso] reviews the isotropic theory.

- Haselgrove (1955). *Ray theory and a new method for ray tracing*. In *The Physics of the Ionosphere*, Physical Society, London, pp. 355–364. Conference paper introducing the Hamiltonian approach.
- Dormand & Prince (1980). [A family of embedded Runge-Kutta formulae](https://doi.org/10.1016/0771-050X(80)90013-3). The adaptive 5(4) pair in the [integrator](src/numerical/integrator.rs).
- Shampine (1986). [Some practical Runge-Kutta formulas](https://doi.org/10.1090/S0025-5718-1986-0815836-3). Quartic interpolation locates events within an accepted step.

## D · Magnetoionic Hamiltonian

[Method D](src/numerical/plasma.rs) follows the ordinary (O) and extraordinary (X) branches of the Appleton–Hartree relation. It extends the Hamiltonian framework of [Haselgrove (1955)](#c--scalar-hamiltonian) and [Jones & Stephenson (1975)][ot]. Its quadratic avoids dividing by the wave-vector magnitude at a cutoff. The Booker quadratic in [Hirvonen et al. (2025)][auray] serves a similar purpose.

- Haselgrove & Haselgrove (1960). [Twisted ray paths in the ionosphere](https://doi.org/10.1088/0370-1328/75/3/304). Three-dimensional propagation in an anisotropic medium.
- Haselgrove (1963). [The Hamiltonian ray path equations](https://doi.org/10.1016/0021-9169(63)90173-9).

## E · Dynamic ray tubes

The [CPU solver](src/numerical.rs) advances two launch-direction derivatives along a scalar reference ray. Their projected area measures geometrical spreading. The [GPU implementation](ACCELERATION.md) estimates spreading from neighboring rays.

- Bennett (1973). [Variations of the ray path and phase path: A Hamiltonian formulation](https://doi.org/10.1029/RS008i008p00737). Differential equations for variations along the reference ray.
- Nickisch (1988). [Focusing in the stationary phase approximation](https://doi.org/10.1029/RS023i002p00171). Relates ray variations to focusing and divergence.
- Västberg & Lundborg (1996). [Signal intensity in the geometrical optics approximation for the magnetized ionosphere](https://doi.org/10.1029/96RS02630). Integrates deviated-ray equations in a magnetized medium.

## F · Variational point-to-point tracing

[Method F](src/special/variational.rs) fixes both endpoints and uses damped Newton steps to find a stationary optical path. A high ray can be a minimum and a low ray a saddle point, so the solver allows an indefinite Hessian.

- Coleman (2011). [Point-to-point ionospheric ray tracing by a direct variational method](https://doi.org/10.1029/2011RS004748). Solves for the path directly.
- Nosikov et al. (2017). [Application of the nudged elastic band method to the point-to-point radio wave ray tracing in IRI modeled ionosphere](https://doi.org/10.1016/j.asr.2016.12.003). An alternative way to locate stationary paths.
- Nosikov et al. (2020). [Generalized force approach to point-to-point ionospheric ray tracing and systematic identification of high and low rays](https://doi.org/10.1109/TAP.2019.2938817). Equation 2 gives the discrete optical path and the paper distinguishes minima from saddles.

## G · Spherical Snell quadrature

[Method G](src/fast/snell.rs) uses the spherical Snell invariant (Bouguer’s rule) to reduce propagation to radial integrals. A sine-squared substitution handles the turning-point singularity. Matching launches can reuse a cached orbit.

- Jaeger (1948). [Equivalent path and absorption for oblique incidence on a curved ionospheric region](https://doi.org/10.1088/0959-5309/61/1/310).
- Kelso (1968). [Ray tracing in the ionosphere][kelso]. Section 4.1.3 covers numerical quadrature at the reflection height.

## H · Adiabatic averaged propagation

[Method H](src/fast/snell.rs) explicitly cites Popov’s equations 4–5. It holds radial action fixed as it advances the averaged horizontal motion through slowly varying layers.

- Gurevich & Tsedilina (1985). [Long Distance Propagation of HF Radio Waves](https://doi.org/10.1007/978-3-642-70249-5). Book on long-range propagation and the adiabatic invariant.
- Popov (2020). [Modeling HF radio wave propagation in 3D non-uniform ionosphere with smooth perturbation method](https://doi.org/10.1109/OJAP.2020.3008044).

## I · Polarized branching at ground reflections

[Method I](src/engine.rs) applies Fresnel reflection and projects the [reflected polarization](src/radio.rs) onto the outgoing O and X modes. It can follow both branches at each bounce. [Hirvonen et al. (2025)][auray] describe the stronger-mode selection used by L.

- Phillips & Knight (1964). [Effects of polarization on a medium-frequency sky-wave service, including the case of multi-hop paths](https://downloads.bbc.co.uk/rd/pubs/reports/1964-03.pdf). BBC Research Report 1964/3.
- Budden (1985). [The Propagation of Radio Waves](https://doi.org/10.1017/CBO9780511564321). Book covering the characteristic polarizations of magnetoionic modes.
- Västberg & Lundborg (1997). [Superposition of signals in ionospheric multipath channels](https://doi.org/10.1029/97RS00320). Combines paths and modes with their phases and polarizations.
- Fontell (2018). [Numerical ray tracing of medium and high frequency radio waves in the terrestrial ionosphere][fontell]. Aalto University master’s thesis. Section 4.7 discusses ground reflection and mode splitting.

## J · Uniform Airy diffraction at a fold

[Method J](src/special.rs) combines two rays at an isolated fold using the Airy function Ai and its derivative Ai′. It excludes cusps.

- Chester, Friedman & Ursell (1957). [An extension of the method of steepest descents](https://doi.org/10.1017/S0305004100032655). Uniform treatment of two coalescing saddle points.
- Ludwig (1966). [Uniform asymptotic expansions at a caustic](https://doi.org/10.1002/cpa.3160190207). Applies uniform asymptotics to wave fields at caustics.
- Warren, DeWitt & Warber (1982). [A numerical method for extending ray trace calculations of radio fields into strong focusing regions](https://doi.org/10.1029/RS017i003p00514). A related method using ray intercepts near caustics and cusps.
- Berngardt et al. (2022). [Seasonal and diurnal dynamics of radio noise for 8–20 MHz poleward-oriented mid-latitude radars](https://doi.org/10.1029/2021RS007338). Section 2.2 uses Airy functions at the HF skip-zone boundary.

## K · PHaRLAP-like

[Method K](K.md) adapts the dashboard’s Rust port of PHaRLAP 4.7.4. Cervera & Harris (2014, §2) describe the combination of Coleman’s [2D sections](src/pharlap_like/section.rs), Haselgrove’s [3D equations](src/pharlap_like/volume.rs) and [Bogacki–Shampine integration](src/pharlap_like/step.rs).

- Cervera & Harris (2011). [Modelling the effects of ionosphere disturbances on quasi-vertically incident ionograms using 3D magneto-ionic raytracing](https://doi.org/10.1109/URSIGASS.2011.6123721). Early PHaRLAP application.
- Cervera & Harris (2014). [Modeling ionospheric disturbance features in quasi-vertically incident ionograms using 3-D magnetoionic ray tracing and atmospheric gravity waves](https://doi.org/10.1002/2013JA019247).
- Coleman (1998). [A ray tracing formulation and its application to some problems in over-the-horizon radar](https://doi.org/10.1029/98RS01523). See equations 10–12 for the 2D solver.
- Bogacki & Shampine (1996). [An efficient Runge-Kutta (4,5) pair](https://doi.org/10.1016/0898-1221(96)00141-1). K uses the embedded 5(4) pair.
- Diehl et al. (2023). [PyLap: An open source Python interface to the PHaRLAP ionospheric raytracing toolkit](https://www.hamsci.org/publications/2023/pylap-an-open-source-python-interface-to-the-pharlap-ionospheric-raytracing). HamSCI Workshop. [PyLAP source code](https://github.com/HamSCI/PyLap).

## L · AU-Ray

[Method L](AURAY.md) follows the 2025 paper, §§2.1–2.3. It switches between the Appleton–Hartree and Booker Hamiltonians and keeps the stronger reflected mode. [Fontell (2018)][fontell] gives the derivation behind the original AU-Ray implementation.

- Hirvonen, Kauristie & Kallio (2025). [AU-Ray program for modeling radio wave propagation in the ionosphere][auray].
- Hirvonen, Kauristie & Kallio (2025). [AU-Ray demo and supporting material](https://doi.org/10.5281/zenodo.15301110). Zenodo archive with reference trajectories.
- Cash & Karp (1990). [A variable order Runge-Kutta method for initial value problems with rapidly varying right-hand sides](https://doi.org/10.1145/79505.79507). The 5(4) pair in the [Rust solver](src/auray.rs).

## M · IONORT

[Method M](IONORT.md) independently implements the IONORT propagation core. The early technical report traces its lineage to [Jones & Stephenson (1975)][ot].

- Bianchi, Settimi & Azzarone (2010). [IONORT: IONOsphere Ray-Tracing. Programma di ray-tracing nel magnetoplasma ionosferico](https://collane-editoriali.ingv.it/index.php/rt/en/article/view/1026). Rapporti Tecnici INGV 161.
- Azzarone et al. (2012). [IONORT: A Windows software tool to calculate the HF ray tracing in the ionosphere](https://doi.org/10.1016/j.cageo.2012.02.008). [Open manuscript](https://arxiv.org/abs/1202.2079).
- Pietrella et al. (2023). [An updating of the IONORT tool to perform a high-frequency ionospheric ray tracing][ionort]. Section 2.2 describes the RK4 and Adams–Bashforth/Adams–Moulton methods used in [M’s integrator](src/ionort.rs).

## N · IonoTrace

[Method N](IONOTRACE.md) adapts Andrew Wetzel’s Rust implementation of OT 75-76. Equation 21 gives the Hamiltonian used by the report’s complex-index routines. The [plasma module](src/ionotrace/plasma.rs) covers both the magnetic-field case (`AHWFWC`) and the zero-field limit (`AHNFWC`).

- Jones & Stephenson (1975). [A versatile three-dimensional ray tracing computer program for radio waves in the ionosphere][ot]. U.S. Department of Commerce, Office of Telecommunications, report OT 75-76.
- Wetzel. [`ionotrace` 0.5.7](https://docs.rs/crate/ionotrace/0.5.7/source/src/). Source release adapted by N.

## O · AutoNVIS

[Method O](AUTONVIS.md) implements the AutoNVIS index-gradient approach. The Rust version corrects the field-angle and gyrofrequency conventions. It remains an approximation to full magnetoionic tracing.

- [n4hy/AutoNVIS, revision `4bfda5a5`](https://github.com/n4hy/AutoNVIS/blob/4bfda5a549b8a42544bc0cde9fd7748fd885958c/src/raytracer/haselgrove.py). The source header cites Haselgrove (1957), [Jones & Stephenson (1975)][ot] and [Pietrella et al. (2023)][ionort]. No separate AutoNVIS methods paper was identified.
- Haselgrove (1957). [Oblique ray paths in the ionosphere](https://doi.org/10.1088/0370-1301/70/7/302).
- Benkevitch et al. (2010). [Algorithm for tracing radio rays in solar corona and chromosphere](https://arxiv.org/abs/1006.5635). Related theory for index-gradient tracing in an isotropic, lossless plasma.

## P · PyRayHF

[Method P](PYRAYHF.md) ports the [spherical gradient solver at revision `8fef3acc`](https://github.com/victoriyaforsythe/PyRayHF/blob/8fef3acc61622b4b3261b2836991c71a06b2786c/PyRayHF/library.py). The paper’s §4.4 and Figure 6d describe the 2D method. The Rust volume solver retains the transverse gradient to extend it to 3D.

- Forsythe et al. (2026). [PyRayHF: An open source ray-tracing forward operator for assimilating oblique ionograms](https://doi.org/10.1029/2026RS008702). *Radio Science*, 61, e2026RS008702. The source header uses the earlier submission title *PyRayHF: A Fully Pythonic Community Ray-Tracer*.
- Forsythe et al. (2025). [PyRayHF v0.1.0](https://doi.org/10.5281/zenodo.18035989). Zenodo software release cited by the paper.

[ot]: https://its.ntia.gov/publications/download/75-76.pdf
[kelso]: https://doi.org/10.1002/rds1968311
[auray]: https://doi.org/10.1029/2024RS008209
[fontell]: https://space.aalto.fi/pdf/sci_2018_fontell_mathias.pdf
[ionort]: https://doi.org/10.3390/rs15215111
