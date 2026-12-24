//! Real cold-plasma Hamiltonian. X = fp²/f², Y = e B/(m ω), p = c k/ω.
//! All vector derivatives are at fixed physical position and carrier.
use super::*;

/// Cyclotron frequency (MHz) per Tesla.
const GYRO: f64 = 27_992.490_9;

#[derive(Clone, Copy)]
pub(super) struct Flow {
    pub v: Vec3,
    pub a: Vec3,
    pub loss: f64,
    pub residual: f64,
}

// Use a normalized form of the cold-plasma dispersion determinant, rather
// than dividing by |p| at a cutoff. Put t=p², b=Y², w=p·Y, Q=1-X,
// u=(t-Q)/X. The two sheets are given by
//
//    (Q-b)u² + (b+w²)u - w² = 0,    H = t - Q - X u.
//
// This eliminates angle cosines and the pole at X=1 in the explicit
// Appleton-Hartree expression. The rationalized ordinary root remains
// finite at p=0, as does the X root at its own cutoff. Use the
// scalar Hamiltonian when B vanishes. An unresolved multiple root is a
// numerical stop, never a switch to the other mode.
#[derive(Clone, Copy)]
struct Hamiltonian {
    h: f64,
    dp: Vec3,
    dx: f64,
    dy: Vec3,
}

fn dispersion(p: Vec3, x: f64, y: Vec3, mode: Mode) -> Result<Hamiltonian, Stop> {
    let b = y.dot(y);
    let q = 1. - x;
    let w = p.dot(y);
    let w2 = w * w;
    if b < 1e-20 || mode == Mode::Scalar {
        return Ok(Hamiltonian {
            h: p.dot(p) - q,
            dp: p * 2.,
            dx: 1.,
            dy: Vec3::default(),
        });
    }
    let d = (b - w2) * (b - w2) + 4. * q * w2;
    if !d.is_finite() || d <= 1e-26 * (b + w2) * (b + w2) {
        return Err(Stop::Numerical);
    }
    let root = d.sqrt();
    let sum = b + w2 + root;
    let (u, du) = if mode == Mode::O {
        (2. * w2 / sum, root)
    } else {
        if (q - b).abs() <= 1e-13 {
            return Err(Stop::Numerical);
        }
        (-0.5 * sum / (q - b), -root)
    };
    // Implicit differentiation of the quadratic, du = ∂polynomial/∂u.
    let ux = u * u / du;
    let ub = (u * u - u) / du;
    let uw = 2. * w * (1. - u) / du;
    Ok(Hamiltonian {
        h: p.dot(p) - q - x * u,
        dp: p * 2. - y * (x * uw),
        dx: 1. - u - x * ux,
        dy: (y * (2. * ub) + p * uw) * (-x),
    })
}

/// A single set of plasma values for an integrator stage. E carries
/// Hessian-vector products for both columns, C and D carry none.
pub(super) struct Density<const N: usize> {
    pub x: f64,
    pub grad: Vec3,
    pub curvature: [Vec3; N],
}

#[inline]
fn axes(r: Vec3) -> [Vec3; 6] {
    [
        r + EX * DX,
        r - EX * DX,
        r + EY * DX,
        r - EY * DX,
        r + EZ * DX,
        r - EZ * DX,
    ]
}

#[inline]
fn differences(v: &[f64]) -> Vec3 {
    Vec3(v[0] - v[1], v[2] - v[3], v[4] - v[5]) / (2. * DX)
}

// Y = a (m - 3 n (n·m)), with a ∝ radius⁻³. Differentiate q·Y at
// fixed q, eliminating a m in favour of the centre sample Y. This
// remains well conditioned at n·Y = 0 and requires no assumed pole.
fn dipole_gradient(r: Vec3, y: Vec3, q: Vec3) -> Vec3 {
    let radius = r.norm();
    let n = r / radius;
    let radial = n.dot(q);
    (n * q.dot(y) + y * radial - (q + n * radial) * (0.5 * n.dot(y))) * (-3. / radius)
}

/// Preserve scalar division and rejection rules for both full packets
/// and the final 0–3 samples of a derivative stencil.
#[inline]
fn normalize_densities(values: &mut [f64], mhz: f64) -> Result<(), Stop> {
    use wide::f64x4 as V;
    let scale = V::splat(crate::geo::critical_density(mhz));
    let (groups, tail) = values.as_chunks_mut::<4>();
    for group in groups {
        let densities = V::from_array(*group);
        if !(densities.is_finite() & densities.simd_ge(V::ZERO)).all() {
            return Err(Stop::Missing);
        }
        *group = (densities / scale).to_array();
    }
    for v in tail {
        if !v.is_finite() || *v < 0. {
            return Err(Stop::Missing);
        }
        *v = plasma_ratio(*v, mhz);
    }
    Ok(())
}

impl Solver<'_> {
    #[inline]
    fn interior(&self, r: Vec3, margin: f64) -> bool {
        let rr = r.dot(r);
        rr > (EARTH + margin).powi(2) && rr < (self.ceiling - margin).powi(2)
    }

    /// Keep the whole local stencil together so a gridded provider can
    /// reuse cell lookups. All offsets are at most 2 DX from the centre.
    #[inline]
    fn ratios<const M: usize>(
        &self,
        mut points: [Vec3; M],
        count: usize,
    ) -> Result<[f64; M], Stop> {
        if !self.interior(points[0], 2. * DX) {
            for p in &mut points[..count] {
                *p = self.probe(*p);
            }
        }
        let mut x = [f64::NAN; M];
        self.env.ne_batch(&points[..count], &mut x[..count]);
        normalize_densities(&mut x[..count], self.mhz)?;
        Ok(x)
    }

    pub(super) fn density<const N: usize>(
        &self,
        r: Vec3,
        columns: &[Column; N],
    ) -> Result<Density<N>, Stop> {
        if self.stratified {
            let radius = r.norm();
            let u = r / radius;
            let [x, hi, lo] = self.ratios([r, r + u * DX, r - u * DX], 3)?;
            // Reuse both radial probes for the first and second derivatives
            // and for both ray-tube directions, including spherical curvature.
            let grad = u * ((hi - lo) / (2. * DX));
            let radial = (hi - 2. * x + lo) / (DX * DX);
            let tangent = grad.dot(u) / radius;
            let curvature = columns.map(|j| {
                let z = u.dot(j.dr);
                u * (z * radial) + (j.dr - u * z) * tangent
            });
            return Ok(Density { x, grad, curvature });
        }
        if N == 0 {
            let [a, b, c, d, e, f] = axes(r);
            let v = self.ratios([r, a, b, c, d, e, f], 7)?;
            return Ok(Density {
                x: v[0],
                grad: differences(&v[1..]),
                curvature: [Vec3::default(); N],
            });
        }
        // E needs the same central gradient as C, plus two gradients
        // per nonzero variation. Keep the original directional-difference
        // stencil and evaluation order, even on nonuniform source grids.
        let mut points = [Vec3::default(); 31];
        points[0] = r;
        points[1..7].copy_from_slice(&axes(r));
        let norms = columns.map(|j| j.dr.norm());
        let mut count = 7;
        for (j, norm) in columns.iter().zip(norms) {
            if norm == 0. {
                continue;
            }
            let offset = j.dr * (DX / norm);
            points[count..count + 6].copy_from_slice(&axes(r + offset));
            points[count + 6..count + 12].copy_from_slice(&axes(r - offset));
            count += 12;
        }
        let v = self.ratios(points, count)?;
        let mut k = 7;
        let curvature = norms.map(|norm| {
            if norm == 0. {
                return Vec3::default();
            }
            let h = (differences(&v[k..]) - differences(&v[k + 6..])) * (norm / (2. * DX));
            k += 12;
            h
        });
        Ok(Density {
            x: v[0],
            grad: differences(&v[1..]),
            curvature,
        })
    }

    fn gyros(&self, r: Vec3) -> Result<Vec3, Stop> {
        let b = self.env.field(self.probe(r));
        if !b.finite() {
            return Err(Stop::Missing);
        }
        Ok(b * (GYRO / self.mhz))
    }

    pub(super) fn initial_p(&self, r: Vec3, direction: Vec3, x: f64) -> Result<Vec3, Stop> {
        if x >= 1. {
            return Err(Stop::Unsupported);
        }
        if self.mode == Mode::Scalar || x < 1e-14 {
            return Ok(direction * (1. - x).sqrt());
        }
        let y = self.gyros(r)?;
        let mut n = (1. - x).sqrt();
        // Atmospheric launches have n=1. For an elevated launch supplied
        // inside plasma the direction denotes the initial wave normal.
        for _ in 0..12 {
            let h = dispersion(direction * n, x, y, self.mode)?;
            if h.h.abs() < 1e-12 {
                return Ok(direction * n);
            }
            n -= h.h / h.dp.dot(direction);
            if !(n > 0. && n.is_finite()) {
                return Err(Stop::Unsupported);
            }
        }
        Err(Stop::Numerical)
    }

    pub(super) fn flow(&self, r: Vec3, p: Vec3, x: f64, grad: Vec3) -> Result<Flow, Stop> {
        // D = -ω ∂H/∂ω at fixed k. For group range σ=ct in km,
        // dr/dσ=H_p/D and dp/dσ=−H_r/D. Project the canonical
        // derivatives only after differentiating with the full local B.
        let (v, a, loss_factor, residual) =
            if self.mode == Mode::Scalar || (x == 0. && grad == Vec3::default()) {
                (p, self.project(grad) * (-0.5), 0.5 * x, p.dot(p) + x - 1.)
            } else {
                let y = self.gyros(r)?;
                let h = dispersion(p, x, y, self.mode)?;
                let den = p.dot(h.dp) + 2. * x * h.dx + y.dot(h.dy);
                if !den.is_finite() || den <= 1e-12 {
                    return Err(Stop::Numerical);
                }
                let derivative = |d: Vec3| -> Result<f64, Stop> {
                    let delta = self.gyros(r + d * DX)? - self.gyros(r - d * DX)?;
                    Ok(h.dy.dot(delta) / (2. * DX))
                };
                let db = if h.dy == Vec3::default() {
                    Vec3::default()
                } else if self.dipole && self.interior(r, DX) {
                    dipole_gradient(r, y, h.dy)
                } else {
                    Vec3(derivative(EX)?, derivative(EY)?, derivative(EZ)?)
                };
                let v = self.project(h.dp) / den;
                let a = self.project(grad * h.dx + db) / (-den);
                (v, a, (x * h.dx + y.dot(h.dy)) / den, h.h)
            };
        if !v.finite() || !a.finite() || !residual.is_finite() || !loss_factor.is_finite() {
            return Err(Stop::Numerical);
        }
        // Weak collisional loss for exp(i k·r − i ωt). To first order in
        // Z=ν/ω, replace both X and Y by their values divided by (1+iZ).
        // Im(p)·dr = Z(X H_X + Y·H_Y)dσ/D, including magnetoionic walkoff.
        // A missing frequency invalidates distributed loss for the whole
        // leg, not just a single plasma segment.
        let loss = match self.env.collision_hz(self.probe(r)) {
            None if x == 0. => 0.,
            None => f64::NAN,
            Some(nu) if !nu.is_finite() || nu < 0. => return Err(Stop::Missing),
            Some(nu) => {
                let z = nu / (std::f64::consts::TAU * self.mhz * 1e6);
                if x > 1e-9 && (z > 0.1 || z * loss_factor.abs() > 0.05 || loss_factor < -1e-8) {
                    return Err(Stop::Unsupported);
                }
                20. * std::f64::consts::LOG10_E * nu / C_KM_S * loss_factor.max(0.)
            }
        };
        Ok(Flow {
            v,
            a,
            loss,
            residual,
        })
    }

    /// Locate the apex from the sign of r·H_p. Its group denominator
    /// is positive on the physical branch. No spatial derivatives or
    /// collision samples enter this event function.
    pub(super) fn turn_direction(&self, r: Vec3, p: Vec3) -> Result<Vec3, Stop> {
        if self.mode == Mode::Scalar {
            return Ok(p);
        }
        let ne = self.env.ne(self.probe(r));
        if !ne.is_finite() || ne < 0. {
            return Err(Stop::Missing);
        }
        if ne == 0. {
            return Ok(p);
        }
        let h = dispersion(p, plasma_ratio(ne, self.mhz), self.gyros(r)?, self.mode)?;
        Ok(self.project(h.dp))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plasma_packets_match_scalar_and_reject_invalid_samples() {
        for count in [3, 4, 7, 19, 31] {
            let mut v: Vec<_> = (0..count).map(|i| i as f64 * 1.13e9).collect();
            let expected: Vec<_> = v.iter().map(|&ne| plasma_ratio(ne, 13.7)).collect();
            normalize_densities(&mut v, 13.7).unwrap();
            assert_eq!(v, expected);
            for index in 0..count {
                for bad in [f64::NAN, f64::INFINITY, -1.] {
                    v.fill(1.);
                    v[index] = bad;
                    assert_eq!(normalize_densities(&mut v, 13.7), Err(Stop::Missing));
                }
            }
        }
    }

    #[test]
    fn analytic_dipole_gradient_agrees_at_equator_and_poles() {
        let axis = Geo::new(80., -72.).ecef(0.).unit();
        let equator = axis.cross(EZ).unit();
        for up in [equator, (equator + axis * 1e-10).unit(), axis, -axis, EX] {
            for altitude in [80., 300., 900.] {
                let r = up * (EARTH + altitude);
                for q in [EX, EY, EZ] {
                    let derivative =
                        |d: Vec3| q.dot(dipole(r + d * DX) - dipole(r - d * DX)) / (2. * DX);
                    let reference = Vec3(derivative(EX), derivative(EY), derivative(EZ));
                    let analytic = dipole_gradient(r, dipole(r), q);
                    // Absolute error in T/km, including derivatives that vanish.
                    assert!(
                        (analytic - reference).norm() < 2e-17,
                        "{analytic:?} vs {reference:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn ordinary_and_extraordinary_cutoffs() {
        let y = Vec3(0., 0., 0.2);
        let x = 0.4;
        for mode in [Mode::O, Mode::X] {
            let n2 = if mode == Mode::O {
                1. - x
            } else {
                1. - x * (1. - x) / (1. - x - 0.04)
            };
            let g = dispersion(EX * f64::sqrt(n2), x, y, mode).unwrap();
            assert!(g.h.abs() < 1e-12);
            let parallel = 1. - x / (if mode == Mode::O { 1.2 } else { 0.8 });
            assert!(
                dispersion(EZ * f64::sqrt(parallel), x, y, mode)
                    .unwrap()
                    .h
                    .abs()
                    < 1e-12
            );
            let cusp = dispersion(
                Vec3::default(),
                if mode == Mode::O { 1. } else { 0.8 },
                y,
                mode,
            )
            .unwrap();
            assert!(cusp.h.abs() < 1e-12 && cusp.dx.is_finite() && cusp.dp.finite());
        }
    }

    #[test]
    fn dispersion_derivatives_match_centered_differences() {
        let p = Vec3(0.7, 0.23, 0.44);
        let y = Vec3(-0.11, 0.04, 0.12);
        let x = 0.38;
        let h = 1e-6;
        for mode in [Mode::O, Mode::X] {
            let g = dispersion(p, x, y, mode).unwrap();
            for (a, b, c) in [(EX, 0., EZ), (EY, 1., EX), (EZ, 0., EY)] {
                let f = |d: f64| dispersion(p + a * d, x + b * d, y + c * d, mode).unwrap().h;
                let exact = g.dp.dot(a) + g.dx * b + g.dy.dot(c);
                assert!(((f(h) - f(-h)) / (2. * h) - exact).abs() < 1e-8);
            }
        }
    }
}
