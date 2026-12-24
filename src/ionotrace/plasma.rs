//! Ionotrace 0.5.7, AHWFWC and AHNFWC, adapted to Earth-fixed vectors.
//! Copyright (c) 2024 Andrew Wetzel. See LICENSE in this directory.
use super::*;
use num_complex::Complex64 as C;
use std::f64::consts::LOG10_E;

pub(super) const GYRO: f64 = 27_992.490_9; // MHz/T
const DX: f64 = 0.02; // centred 20 m probes
const AXES: [Vec3; 3] = [Vec3(DX, 0., 0.), Vec3(0., DX, 0.), Vec3(0., 0., DX)];

/// Partial derivatives of n²/2 on one magnetoionic sheet. p = ck/ω, X = (fp/f)²,
/// Y = eB/(mω) and Z = ν/ω. Only the imaginary part of n² contributes to loss.
struct Index {
    n2: C,
    dx: f64,
    dy: Vec3,
    dz: f64,
    dp: Vec3,
}

fn index(x: f64, y: Vec3, z: f64, p: Vec3, mode: Mode) -> Result<Index, Stop> {
    let u = C::new(1., -z);
    let y2 = y.dot(y);
    if y2 < 1e-20 || mode == Mode::Scalar {
        return Ok(Index {
            n2: 1. - x / u,
            dx: (-0.5 / u).re,
            dy: Vec3::default(),
            dz: (C::new(0., -0.5 * x) / (u * u)).re,
            dp: Vec3::default(),
        });
    }

    let p2 = p.dot(p);
    if p2 < 1e-26 {
        return Err(Stop::Numerical);
    }
    let py = p.dot(y);
    let yl2 = py * py / p2;
    let yt2 = (y2 - yl2).max(0.);
    let yt4 = yt2 * yt2;
    let ux = u - x;
    let ux2 = ux * ux;
    let argument = yt4 + 4. * yl2 * ux2;
    let root = if z == 0. {
        C::new(argument.re.sqrt(), 0.)
    } else {
        argument.sqrt()
    };
    let rad = if mode == Mode::O { root } else { -root };
    let d = 2. * u * ux - yt2 + rad;
    if d.norm_sqr() < 1e-30 || rad.norm_sqr() < 1e-40 {
        return Err(Stop::Numerical);
    }
    let d2 = d * d;
    let n2 = 1. - 2. * x * ux / d;
    // The four partials correspond to pnpx, pnpy/Y, pnpz and pnpps in
    // the upstream spherical code. Convert the latter two angular terms
    // to Cartesian gradients before sampling the local field Jacobian.
    let dx = -((2. * u * ux2 - yt2 * (u - 2. * x)
        + (yt4 * (u - 2. * x) + 4. * yl2 * ux * ux2) / rad)
        / d2)
        .re;
    let dy = (2. * x * ux * (-yt2 + (yt4 + 2. * yl2 * ux2) / rad) / (d2 * y2)).re;
    let dz = (C::new(0., x) * (-2. * ux2 - yt2 + yt4 / rad) / d2).re;
    let angle = (2. * x * ux * (-1. + (yt2 - 2. * ux2) / rad) / d2).re;
    Ok(Index {
        n2,
        dx,
        dy: y * (dy + angle * yl2 / y2) - p * (angle * py / p2),
        dz,
        dp: (p * yl2 - y * py) * (angle / p2),
    })
}

impl Solver<'_> {
    // Only trial steps and derivative probes can leave the supplied domain.
    fn probe(&self, r: Vec3) -> Vec3 {
        let r2 = r.dot(r);
        if r2 <= EARTH * EARTH {
            r.unit() * (EARTH + 1e-9)
        } else if r2 >= self.ceiling * self.ceiling {
            r.unit() * (self.ceiling - 1e-9)
        } else {
            r
        }
    }

    fn field(&self, r: Vec3) -> Result<Vec3, Stop> {
        let v = self.env.field(r) * (GYRO / self.mhz);
        v.finite().then_some(v).ok_or(Stop::Missing)
    }

    fn collision(&self, r: Vec3) -> Result<Option<f64>, Stop> {
        match self.env.collision_hz(r) {
            None => Ok(None),
            Some(nu) if nu.is_finite() && nu >= 0. => Ok(Some(nu / self.omega)),
            Some(_) => Err(Stop::Missing),
        }
    }

    /// Hamilton's equations parameterized by group range c·t. Differentiate
    /// at fixed Earth-centred p to include rotation of the local magnetic basis.
    pub(super) fn flow(&self, state: State) -> Result<Flow, Stop> {
        let r = state.r;
        let p = state.p;
        let mut stencil = [self.probe(r); 7];
        for (i, axis) in AXES.into_iter().enumerate() {
            stencil[2 * i + 1] = self.probe(r + axis);
            stencil[2 * i + 2] = self.probe(r - axis);
        }
        let mut values = [0.; 7];
        self.env.ne_batch(&stencil, &mut values);
        if values.iter().any(|&v| v < 0. || !v.is_finite()) {
            return Err(Stop::Missing);
        }
        let x = plasma_ratio(values[0], self.mhz);
        let col = self.collision(stencil[0])?;
        let z = col.unwrap_or_default();
        let y = if self.mode == Mode::Scalar || values.iter().all(|&v| v == 0.) {
            Vec3::default()
        } else {
            self.field(stencil[0])?
        };
        let n = index(x, y, z, p, self.mode)?;
        // Magnetic rotation changes n² even at fixed field magnitude.
        let derivative = |i: usize| -> Result<f64, Stop> {
            let hi = 2 * i + 1;
            let lo = 2 * i + 2;
            let mut delta = n.dx * plasma_ratio(values[hi] - values[lo], self.mhz);
            if n.dy != Vec3::default() {
                delta +=
                    n.dy.dot(self.field(stencil[hi])? - self.field(stencil[lo])?);
            }
            if n.dz != 0. {
                delta += n.dz
                    * (self.collision(stencil[hi])?.ok_or(Stop::Missing)?
                        - self.collision(stencil[lo])?.ok_or(Stop::Missing)?);
            }
            Ok(delta / (2. * DX))
        };
        let grad = Vec3(derivative(0)?, derivative(1)?, derivative(2)?);
        let den = n.n2.re - (2. * x * n.dx + y.dot(n.dy) + z * n.dz);
        if !den.is_finite() || den <= 1e-12 {
            return Err(Stop::Numerical);
        }
        let v = self.project(p - n.dp) / den;
        let a = self.project(grad) / den;
        let loss = -10. * LOG10_E * (self.omega / C_KM_S) * n.n2.im / den;
        if !v.finite() || !a.finite() || !loss.is_finite() {
            return Err(Stop::Numerical);
        }
        Ok(Flow {
            d: State {
                r: v,
                p: a,
                length: v.norm(),
                range: EARTH * r.cross(v).norm() / r.dot(r),
                phase: n.n2.re / den,
                loss: if col.is_none() && x > 0. {
                    f64::NAN
                } else {
                    loss.max(0.)
                },
            },
            n2: n.n2.re,
            residual: p.dot(p) - n.n2.re,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_partials_match_independent_probes() {
        for mode in [Mode::O, Mode::X, Mode::Scalar] {
            let x = 0.36;
            let y = Vec3(-0.09, 0.12, 0.05);
            let z = 0.041;
            let p = Vec3(0.72, 0.27, 0.39);
            let n = index(x, y, z, p, mode).unwrap();
            for axis in AXES {
                let f = |s| {
                    index(x + s, y - axis * s, z - 0.7 * s, p + axis * s, mode)
                        .unwrap()
                        .n2
                        .re
                };
                let h = 1e-6;
                let fd = (f(h) - f(-h)) / (4. * h);
                let direct = n.dx - axis.dot(n.dy) - 0.7 * n.dz + axis.dot(n.dp);
                assert!((fd - direct).abs() < 1e-8, "{mode:?} {fd} vs {direct}");
            }
        }
    }
}
