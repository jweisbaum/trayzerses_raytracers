//! L — independent Rust implementation of the AU-Ray propagation equations.
//! Hirvonen, Kauristie & Kallio (2025), doi:10.1029/2024RS008209, §§2.1–2.3.
//! See AURAY.md for provenance, units, assumptions and regression checks.

use crate::{Context, Geo, Geometry, Leg, Mode, Stop, Vec3, C_KM_S, EARTH};
use num_complex::Complex64;
use std::f64::consts::{LOG10_E, TAU};

mod polarization;
pub(crate) use polarization::{dominant, polarization};

// The demo's electron charge, mass and vacuum permittivity combined into
// MHz/T and the electron density (m⁻³) giving a plasma frequency of 1 MHz.
const GYRO_MHZ_T: f64 = 27_992.490_062_550_976;
const CRITICAL_DENSITY_1_MHZ: f64 = 12_404_426_091.133_724;
const DX: f64 = 0.02; // half-width of spatial difference stencil in km
const AXES: [Vec3; 3] = [Vec3(1., 0., 0.), Vec3(0., 1., 0.), Vec3(0., 0., 1.)];

fn plasma_ratio(ne: f64, mhz: f64) -> f64 {
    ne / (CRITICAL_DENSITY_1_MHZ * mhz * mhz)
}

/// Partial derivatives of the dimensionless Hamiltonian. Use p = ck/ω,
/// t = p², b = Y² and w = p·Y. Z is the collision frequency divided by ω.
#[derive(Clone, Copy, Debug)]
struct Partial {
    t: f64,
    b: f64,
    w: f64,
    x: f64,
    z: f64,
}

/// Appleton–Hartree (eqs. 3, 5), including complex refractive index squared
/// for initialization and the dissipative term. The two signs resolve the
/// magnetoionic branches before the Booker Hamiltonian takes over.
fn appleton(t: f64, b: f64, w: f64, x: f64, z: f64, mode: Mode) -> (Complex64, Partial) {
    let u = Complex64::new(1., -z);
    if b < 1e-20 || mode == Mode::Scalar {
        let r = 1. / (1. + z * z);
        return (
            1. - x / u,
            Partial {
                t: 1.,
                b: 0.,
                w: 0.,
                x: r,
                z: -2. * x * z * r * r,
            },
        );
    }
    let along = w * w / t;
    let q = u - x;
    // Keep q inside the complex square root. Moving it outside before
    // taking the principal root exchanges the two sheets above X=1.
    let transverse = (b - along) * 0.5;
    let a = transverse / q;
    let root = (transverse * transverse + along * q * q).sqrt() / q;
    let signed = if mode == Mode::X { -root } else { root };
    let d = u - a + signed;
    let n2 = 1. - x / d;
    // dH = dt + Re(dX/D - X dD/D²). Include the variation of w²/t.
    let f = x / (d * d);
    let da = a / signed - 1.;
    let db = -(f * da / (2. * q)).re;
    let ds = -db - (f / (2. * signed)).re;
    let dq = f * da * a / q;
    (
        n2,
        Partial {
            t: 1. - ds * along / t,
            b: db,
            w: ds * (2. * w / t),
            x: (1. / d - dq).re,
            z: (dq - f).im,
        },
    )
}

/// Booker quadratic in t (eq. 6) with the squared longitudinal term.
/// Factored as Re[(U-X) a² + (1-t)(b a - X w²)], a = U(t-1) + X.
/// This remains regular through the O-mode spitze at X=1. Following the
/// incident p selects a sheet without evaluating an angular root at p=0.
fn booker(t: f64, b: f64, w: f64, x: f64, z: f64) -> Partial {
    let e = 1. - t;
    let a = x - e;
    let q = 1. - x;
    let zz = z * z;
    Partial {
        t: 2. * q * (a + zz * e) + (b + 2. * zz) * (e - a) + x * w * w,
        b: e * a,
        w: -2. * x * e * w,
        x: -a * a + zz * e * e + 2. * (q * a + zz * e) + e * (b - w * w),
        z: 2. * z * e * (2. * a - q * e),
    }
}

// Use a fixed scale c for distance per unit time, so the independent
// variable of the integration is group path in km. Other distances, phase
// and loss use the same quadrature as the Cartesian ray coordinates.
#[derive(Clone, Copy, Debug, Default)]
struct State {
    r: Vec3,
    p: Vec3,
    range: f64,
    length: f64,
    phase: f64,
    loss: f64,
}

impl State {
    fn add(self, h: f64, d: Self) -> Self {
        Self {
            r: self.r + h * d.r,
            p: self.p + h * d.p,
            range: self.range + h * d.range,
            length: self.length + h * d.length,
            phase: self.phase + h * d.phase,
            loss: self.loss + h * d.loss,
        }
    }

    fn scaled_error(self, other: Self, initial: Self, omega: f64) -> f64 {
        let squares = |a: Vec3, b: Vec3, c: Vec3, absolute: f64| {
            let sq = |x: f64, y: f64, initial: f64| {
                ((x - y) / (absolute + x.abs().max(initial.abs()))).powi(2)
            };
            sq(a.0, b.0, c.0) + sq(a.1, b.1, c.1) + sq(a.2, b.2, c.2)
        };
        // AU-Ray scales in metres and rad/m with equal absolute and relative
        // tolerances. Convert one unit of each to our km and p = c k / ω.
        let position = squares(self.r, other.r, initial.r, 0.001);
        let momentum = squares(self.p, other.p, initial.p, C_KM_S * 1e3 / omega);
        ((position + momentum) / 6.).sqrt()
    }
}

fn step_factor(ratio: f64, retry: bool) -> f64 {
    (0.9 * ratio.powf(-0.2)).clamp(0.2, if retry { 1. } else { 10. })
}

fn opposite(mode: Mode) -> Mode {
    match mode {
        Mode::O => Mode::X,
        Mode::X => Mode::O,
        Mode::Scalar => Mode::Scalar,
    }
}

/// Critical collision ratio at the X=1 crossing (AU-Ray calc_critical_Z).
fn crossing_mode(mode: Mode, previous: f64, x: f64, z: f64, b: f64, along: f64) -> Mode {
    if (1. - previous) * (1. - x) < 0. && along > 0. && 2. * z * along.sqrt() > (b - along).max(0.)
    {
        opposite(mode)
    } else {
        mode
    }
}

#[derive(Clone, Copy)]
struct Slope {
    rate: State,
    x: f64,
    mode: Mode,
    booker: bool,
}

enum Sample {
    Initial,
    // Intermediate stages and retries keep the start point's Hamiltonian.
    Stage { booker: bool },
    Endpoint { previous_x: f64 },
}

struct Solver<'a> {
    ctx: &'a Context<'a>,
    normal: Option<Vec3>,
    mode: Mode,
    omega: f64,
    ceiling: f64,
}

impl Solver<'_> {
    fn project(&self, v: Vec3) -> Vec3 {
        self.normal.map_or(v, |n| v - n * v.dot(n))
    }

    // Continue the nearest boundary into probes past the terminal spheres.
    // Internal gaps are never treated as free space.
    fn probe(&self, r: Vec3) -> Vec3 {
        let r2 = r.dot(r);
        if r2 < EARTH * EARTH {
            r.unit() * (EARTH + 1e-9)
        } else if r2 > self.ceiling * self.ceiling {
            r.unit() * (self.ceiling - 1e-9)
        } else {
            r
        }
    }

    fn gyro(&self, r: Vec3) -> Result<Vec3, Stop> {
        let b = self.ctx.env.field(r);
        if !b.finite() {
            return Err(Stop::Missing);
        }
        Ok((GYRO_MHZ_T / self.ctx.settings.mhz) * b)
    }

    fn collision(&self, r: Vec3) -> Result<Option<f64>, Stop> {
        match self.ctx.env.collision_hz(r) {
            Some(v) if v < 0. || !v.is_finite() => Err(Stop::Missing),
            v => Ok(v.map(|nu| nu / self.omega)),
        }
    }

    fn initial(&self, r: Vec3, dir: Vec3) -> Result<State, Stop> {
        let sample = self.probe(r);
        let x = plasma_ratio(self.ctx.env.ne(sample), self.ctx.settings.mhz);
        if !x.is_finite() || x < 0. {
            return Err(Stop::Missing);
        }
        let y = if self.mode == Mode::Scalar {
            Vec3::default()
        } else {
            self.gyro(sample)?
        };
        let z = self.collision(sample)?.unwrap_or_default();
        let n = appleton(1., y.dot(y), dir.dot(y), x, z, self.mode).0.sqrt();
        if !(n.re > 0. && n.re <= 1e4 && n.im.abs() <= 0.15 * n.re) {
            return Err(Stop::Unsupported);
        }
        Ok(State {
            r,
            p: dir * n.re,
            ..Default::default()
        })
    }

    fn rhs(&self, s: State, mode: Mode, sample: Sample) -> Result<Slope, Stop> {
        let env = self.ctx.env;
        let point = self.probe(s.r);
        let radial = env.stratified();
        let up = point.unit();
        let mut stencil = [point; 7];
        let axes = if radial {
            std::slice::from_ref(&up)
        } else {
            &AXES[..]
        };
        for (i, axis) in axes.iter().enumerate() {
            stencil[1 + 2 * i] = self.probe(point + DX * *axis);
            stencil[2 + 2 * i] = self.probe(point - DX * *axis);
        }
        let count = 2 * axes.len() + 1;
        let mut ne = [0.; 7];
        env.ne_batch(&stencil[..count], &mut ne[..count]);
        if ne[..count].iter().any(|n| !n.is_finite() || *n < 0.) {
            return Err(Stop::Missing);
        }
        let mhz = self.ctx.settings.mhz;
        let x = plasma_ratio(ne[0], mhz);
        let mut grad_x = Vec3::default();
        for (i, axis) in axes.iter().enumerate() {
            grad_x = grad_x + *axis * plasma_ratio(ne[1 + 2 * i] - ne[2 + 2 * i], mhz) / (2. * DX);
        }
        let t = s.p.dot(s.p);
        if x == 0. && grad_x == Vec3::default() {
            return Ok(Slope {
                rate: self.motion(s, s.p, Vec3::default(), 0.),
                mode,
                x,
                booker: false,
            });
        }
        let y = if mode == Mode::Scalar {
            Vec3::default()
        } else {
            self.gyro(point)?
        };
        let b = y.dot(y);
        let w = s.p.dot(y);
        let collision = self.collision(point)?;
        let z = collision.unwrap_or_default();
        let mode = match sample {
            Sample::Endpoint { previous_x } if b >= 1e-20 && z > 0. && t > 0. => {
                crossing_mode(mode, previous_x, x, z, b, w * w / t)
            }
            _ => mode,
        };
        let use_booker = match sample {
            Sample::Stage { booker } => booker,
            _ => b >= 1e-20 && x > 0.1,
        };
        let (n2, h) = if use_booker {
            let n2 = if z > 0. {
                appleton(t, b, w, x, z, mode).0
            } else {
                Complex64::new(t, 0.)
            };
            (n2, booker(t, b, w, x, z))
        } else {
            appleton(t, b, w, x, z, mode)
        };
        let dp = s.p * (2. * h.t) + y * h.w;
        let dy = y * (2. * h.b) + s.p * h.w;
        let mut dr = grad_x * h.x;
        if b > 0. && dy != Vec3::default() {
            if env.uses_default_dipole() {
                // Gradient of dH/dY · Y holding the partial derivative fixed.
                let axial = up.dot(dy);
                let grad = up * dy.dot(y) + y * axial - (dy + up * axial) * (0.5 * up.dot(y));
                dr = dr - grad * (3. / point.norm());
            } else {
                for axis in AXES {
                    let delta = self.gyro(self.probe(point + axis * DX))?
                        - self.gyro(self.probe(point - axis * DX))?;
                    dr = dr + axis * (dy.dot(delta) / (2. * DX));
                }
            }
        }
        if collision.is_some() && h.z != 0. {
            for (i, axis) in axes.iter().enumerate() {
                let hi = self.collision(stencil[1 + 2 * i])?.ok_or(Stop::Missing)?;
                let lo = self.collision(stencil[2 + 2 * i])?.ok_or(Stop::Missing)?;
                dr = dr + *axis * (h.z * (hi - lo) / (2. * DX));
            }
        }
        // -ω ∂H/∂ω at fixed physical wave vector. The two sheets of
        // the Booker Hamiltonian have opposite signs of this denominator.
        let den = s.p.dot(dp) + 2. * x * h.x + y.dot(dy) + z * h.z;
        if !den.is_finite() || den.abs() < 1e-16 {
            return Err(Stop::Numerical);
        }
        let v = self.project(dp / den);
        let a = self.project(-dr / den);
        if !v.finite() || !a.finite() || v.norm() > 1.01 {
            return Err(Stop::Numerical);
        }
        // Eq. 9. A missing collision profile requests the common engine's
        // empirical per-leg loss, distinct from a known collisionless medium.
        let loss = match collision {
            None => f64::NAN,
            Some(0.) => 0.,
            Some(_) => {
                let re2 = (n2.norm() + n2.re) * 0.5;
                if !re2.is_finite() || re2 <= 0. || re2 > 1e8 || n2.im.abs() > 0.3 * re2 {
                    return Err(Stop::Unsupported);
                }
                let rate = -10. * LOG10_E * self.omega / C_KM_S * n2.im * s.p.dot(v) / t;
                if !rate.is_finite() {
                    return Err(Stop::Numerical);
                }
                rate
            }
        };
        Ok(Slope {
            rate: self.motion(s, v, a, loss),
            x,
            mode,
            booker: use_booker,
        })
    }

    fn motion(&self, s: State, v: Vec3, a: Vec3, loss: f64) -> State {
        State {
            r: v,
            p: a,
            length: v.norm(),
            range: EARTH * s.r.cross(v).norm() / s.r.dot(s.r),
            phase: s.p.dot(v),
            loss,
        }
    }

    /// Cash–Karp 5(4) pair. The lower-order solution estimates the
    /// scaled RMS error across the six coordinate components (eqs. 10–13).
    fn step(&self, s: State, start: Slope, h: f64) -> Result<(State, f64), Stop> {
        let stage = |trial| {
            self.rhs(
                trial,
                start.mode,
                Sample::Stage {
                    booker: start.booker,
                },
            )
            .map(|s| s.rate)
        };
        let d = start.rate;
        let k2 = stage(s.add(h / 5., d))?;
        let k3 = stage(s.add(3. * h / 40., d).add(9. * h / 40., k2))?;
        let k4 = stage(
            s.add(3. * h / 10., d)
                .add(-9. * h / 10., k2)
                .add(6. * h / 5., k3),
        )?;
        let k5 = stage(
            s.add(-11. * h / 54., d)
                .add(5. * h / 2., k2)
                .add(-70. * h / 27., k3)
                .add(35. * h / 27., k4),
        )?;
        let k6 = stage(
            s.add(1631. * h / 55296., d)
                .add(175. * h / 512., k2)
                .add(575. * h / 13824., k3)
                .add(44275. * h / 110592., k4)
                .add(253. * h / 4096., k5),
        )?;
        let end = s
            .add(37. * h / 378., d)
            .add(250. * h / 621., k3)
            .add(125. * h / 594., k4)
            .add(512. * h / 1771., k6);
        let lower = s
            .add(2825. * h / 27648., d)
            .add(18575. * h / 48384., k3)
            .add(13525. * h / 55296., k4)
            .add(277. * h / 14336., k5)
            .add(h / 4., k6);
        Ok((end, end.scaled_error(lower, s, self.omega)))
    }

    fn run(&self, leg: &mut Leg) -> Result<Stop, Stop> {
        let settings = self.ctx.settings;
        let mut s = self.initial(leg.end, leg.direction)?;
        let mut start = self.rhs(s, self.mode, Sample::Initial)?;
        let mut step = C_KM_S * 1e-7;
        let mut retry = false;
        const MIN_STEP: f64 = 1e-5;
        for _ in 0..1_000_000 {
            if self.ctx.control.cancelled() {
                return Ok(Stop::Cancelled);
            }
            let alt = s.r.norm() - EARTH;
            let max = if (60. ..=140.).contains(&alt) {
                2.
            } else {
                25.
            };
            let h = step.min(settings.step_km).min(max);
            let trial = self.step(s, start, h);
            let (end, error) = match trial {
                Err(Stop::Numerical | Stop::Unsupported) if h > MIN_STEP => {
                    step = (0.25 * h).max(MIN_STEP);
                    retry = true;
                    continue;
                }
                trial => trial?,
            };
            let ratio = error / settings.tolerance;
            if !ratio.is_finite() {
                if h > MIN_STEP {
                    step = (0.25 * h).max(MIN_STEP);
                    retry = true;
                    continue;
                }
                return Err(Stop::Numerical);
            }
            step = (h * step_factor(ratio, retry)).max(MIN_STEP);
            retry = ratio > 1.;
            if retry {
                if h <= MIN_STEP {
                    return Err(Stop::Numerical);
                }
                continue;
            }
            let endpoint = |state| {
                self.rhs(
                    state,
                    start.mode,
                    Sample::Endpoint {
                        previous_x: start.x,
                    },
                )
            };
            let accepted = match endpoint(end) {
                Err(Stop::Numerical) if h > MIN_STEP => {
                    step = (0.5 * h).max(MIN_STEP);
                    retry = true;
                    continue;
                }
                result => result?,
            };
            let (d, next) = (start.rate, accepted.rate);
            // Cubic Hermite interpolation locates endpoints and the apex
            // without clipping the plotted and unplotted solutions differently.
            let point = |u: f64| {
                let q = u * u * (3. - 2. * u);
                State::default()
                    .add(1. - q, s)
                    .add(q, end)
                    .add(h * u * (1. - u).powi(2), d)
                    .add(-h * u * u * (1. - u), next)
            };
            let mut fraction = 1.;
            let mut stop = None;
            if end.r.norm() <= EARTH {
                fraction = bisect(|u| point(u).r.norm() <= EARTH);
                stop = Some(Stop::Ground);
            } else if end.r.norm() >= self.ceiling {
                fraction = bisect(|u| point(u).r.norm() >= self.ceiling);
                stop = Some(Stop::Escape);
            }
            if end.range >= settings.max_km {
                let at = bisect(|u| point(u).range >= settings.max_km);
                if at < fraction {
                    fraction = at;
                    stop = Some(Stop::Limit);
                }
            }
            if s.r.dot(d.r) > 0. && end.r.dot(next.r) <= 0. {
                let at = bisect(|u| {
                    let velocity = (end.r - s.r) * (6. * u * (1. - u) / h)
                        + d.r * (1. - u) * (1. - 3. * u)
                        + next.r * u * (3. * u - 2.);
                    point(u).r.dot(velocity) <= 0.
                });
                if at < fraction {
                    let apex = point(at).r;
                    if apex.norm() > leg.apex.norm() {
                        leg.apex = apex;
                    }
                    if settings.paths {
                        leg.path.push(apex);
                    }
                }
            }
            let finish = if stop.is_some() { point(fraction) } else { end };
            leg.end = match stop {
                Some(Stop::Ground) => finish.r.unit() * EARTH,
                Some(Stop::Escape) => finish.r.unit() * self.ceiling,
                _ => finish.r,
            };
            if leg.end.norm() > leg.apex.norm() {
                leg.apex = leg.end;
            }
            leg.group_km += fraction * h;
            leg.length_km = finish.length;
            leg.phase_km = finish.phase;
            leg.range_km = finish.range;
            leg.absorption_db = finish.loss.is_finite().then_some(finish.loss.max(0.));
            leg.steps += 1;
            if settings.paths {
                leg.path.push(leg.end);
            }
            if let Some(reason) = stop {
                let arrival = endpoint(finish)?;
                leg.arrival_mode = Some(arrival.mode);
                let tangent = arrival.rate.r;
                if tangent.norm() < 1e-12 {
                    return Err(Stop::Numerical);
                }
                leg.direction = tangent.unit();
                return Ok(reason);
            }
            if leg.group_km > 200_000. {
                return Ok(Stop::Limit);
            }
            s = end;
            start = accepted;
        }
        Ok(Stop::Limit)
    }
}

fn bisect(passed: impl Fn(f64) -> bool) -> f64 {
    let (mut lo, mut hi) = (0., 1.);
    for _ in 0..36 {
        let mid = (lo + hi) / 2.;
        if passed(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

pub(crate) fn leg(ctx: &Context<'_>, start: Vec3, dir: Vec3, mode: Mode) -> Leg {
    let normal = (ctx.settings.geometry != Geometry::Volume).then(|| {
        let n = start.cross(dir);
        if n.norm() > 1e-8 {
            n.unit()
        } else {
            Geo::from_ecef(start).ned().1
        }
    });
    let solver = Solver {
        ctx,
        normal,
        mode,
        omega: TAU * 1e6 * ctx.settings.mhz,
        ceiling: EARTH + ctx.env.top_km(),
    };
    let mut result = Leg {
        end: start,
        direction: dir,
        apex: start,
        approximate: normal.is_some() && mode != Mode::Scalar,
        ..Leg::default()
    };
    if ctx.settings.paths {
        result.path.push(start);
    }
    result.stop = solver.run(&mut result).unwrap_or_else(|reason| reason);
    result
}

#[cfg(test)]
mod reference;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod photons;
