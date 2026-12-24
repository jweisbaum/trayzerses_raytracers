//! PHaRLAP 4.7.4 Haselgrove equations adapted from the dashboard's
//! pharlap/raytrace3d.rs. ECEF positions use the engine sphere in km.
//! The independent variable is group distance, so the step bound retains
//! its meaning as the propagation mode or magnetic aspect changes.
use super::{density, loss, step, KY};
use crate::{Context, Geo, Leg, Mode, Stop, Vec3, EARTH};

// Position, refractive-index vector, distance, phase, absorption and ground arc.
type State = [f64; 10];

#[inline]
fn xyz(y: &State) -> Vec3 {
    Vec3(y[0], y[1], y[2])
}

struct Solver {
    mode: Mode,
    omega: f64,
    gyro: f64,
    ceiling: f64,
    pole: Option<Vec3>,
}

impl Solver {
    fn new(ctx: &Context<'_>, mode: Mode) -> Self {
        Self {
            mode,
            omega: std::f64::consts::TAU * 1e6 * ctx.settings.mhz,
            gyro: KY / ctx.settings.mhz,
            ceiling: EARTH + ctx.env.top_km(),
            pole: ctx
                .env
                .uses_default_dipole()
                .then(|| Geo::new(80., -72.).ecef(0.) / EARTH),
        }
    }

    #[inline]
    fn field(&self, ctx: &Context<'_>, r: Vec3) -> Result<Vec3, Stop> {
        if self.mode == Mode::Scalar {
            return Ok(Vec3::default());
        }
        if let Some(axis) = self.pole {
            let radius = r.norm();
            let up = r / radius;
            return Ok(
                (axis - up * (3. * up.dot(axis))) * (3.1e-5 * self.gyro * (EARTH / radius).powi(3))
            );
        }
        let r2 = r.dot(r);
        let point = if r2 < EARTH * EARTH {
            r.unit() * (EARTH + 1e-9)
        } else if r2 > self.ceiling * self.ceiling {
            r.unit() * (self.ceiling - 1e-9)
        } else {
            r
        };
        let b = ctx.env.field(point);
        if !b.finite() {
            return Err(Stop::Missing);
        }
        Ok(b * self.gyro)
    }

    // Contract the three field derivatives against m = e1 k + e4 Y.
    // For a dipole this takes one dot-product expansion in the local
    // radial frame instead of six more field samples per stage.
    #[inline]
    fn magnetic_force(&self, ctx: &Context<'_>, r: Vec3, y: Vec3, m: Vec3) -> Result<Vec3, Stop> {
        if m == Vec3::default() {
            return Ok(m);
        }
        if self.pole.is_some() {
            let radius = r.norm();
            let up = r / radius;
            let z = up.dot(m);
            return Ok((up * y.dot(m) + y * z - (m + up * z) * (0.5 * up.dot(y))) * (-3. / radius));
        }
        const DX: f64 = 0.02;
        let d = |a: Vec3| -> Result<f64, Stop> {
            Ok(m.dot(self.field(ctx, r + a)? - self.field(ctx, r - a)?) / (2. * DX))
        };
        Ok(Vec3(
            d(Vec3(DX, 0., 0.))?,
            d(Vec3(0., DX, 0.))?,
            d(Vec3(0., 0., DX))?,
        ))
    }

    // Launch inside plasma on the specified sheet of the real index.
    fn initial(&self, ctx: &Context<'_>, r: Vec3, d: Vec3) -> Result<State, Stop> {
        let (x, _) = density(ctx, r)?;
        if x >= 1. {
            return Err(Stop::Unsupported);
        }
        let mut n2 = 1. - x;
        if x > 0. && self.mode != Mode::Scalar {
            let y = self.field(ctx, r)?;
            let l = y.dot(d).powi(2);
            let t = (y.dot(y) - l).max(0.) / (2. * n2);
            let root = (t * t + l).sqrt();
            let denominator = if self.mode == Mode::O {
                if root == 0. {
                    1.
                } else {
                    1. + l / (t + root)
                }
            } else {
                1. - t - root
            };
            n2 = 1. - x / denominator;
        }
        if !n2.is_finite() || n2 <= 0. {
            return Err(Stop::Unsupported);
        }
        let k = d * n2.sqrt();
        Ok([r.0, r.1, r.2, k.0, k.1, k.2, 0., 0., 0., 0.])
    }

    // PHaRLAP's complex Appleton-Hartree absorption per geometric km.
    // Only called on sampled plasma with a positive collision frequency.
    fn absorption(&self, x: f64, k: Vec3, y: Vec3, nu: f64) -> f64 {
        let z = nu / self.omega;
        let b = y.dot(y);
        let (re, im) = if b < 1e-20 {
            (1., -z)
        } else {
            let l = (k.dot(y).powi(2) / k.dot(k).max(1e-30)).min(b);
            let u = (1. - x).abs();
            let factor = (b - l) / (2. * (u * u + z * z));
            let p = u * factor;
            let q = z * factor;
            let (sr, si) = sqrt_complex(p * p + l - q * q, 2. * p * q);
            let sign = if self.mode == Mode::O { 1. } else { -1. };
            (1. - p + sign * sr, sign * si - z - q)
        };
        let f = x / (re * re + im * im);
        let (_, ni) = sqrt_complex(1. - re * f, im * f);
        ni.abs() * (self.omega * 2.8973007866927692e-5)
    }

    fn rate(
        &self,
        ctx: &Context<'_>,
        state: &State,
        empirical: &mut bool,
    ) -> Result<(State, f64), Stop> {
        let r = xyz(state);
        let k = Vec3(state[3], state[4], state[5]);
        let (x, dx) = density(ctx, r)?;
        let y = if x == 0. && dx == Vec3::default() {
            Vec3::default()
        } else {
            self.field(ctx, r)?
        };
        let b = y.dot(y);
        let k2 = k.dot(k);
        let (v, a, residual) = if b < 1e-20 {
            (k, dx * (-0.5), k2 + x - 1.)
        } else {
            let mag = b.sqrt();
            let dot = k.dot(y);
            let ratio = dot * dot / b;
            let u = (1. - x).abs();
            let diff = u - b;
            // Original e1..e4 coefficients. Rationalize the O root and
            // evaluate g1 + diff*t as the signed discriminant root.
            let root = (0.25 * b * (1. - ratio).powi(2) + ratio * u).sqrt();
            let w = (1. + ratio) * (mag * 0.5) + root;
            let (t, e3) = if self.mode == Mode::O {
                (ratio / w, 4. * root)
            } else {
                if diff.abs() < 1e-13 {
                    return Err(Stop::Numerical);
                }
                (-w / diff, -4. * root)
            };
            let c = 2. * x * (mag * t - 1.);
            let e1 = -dot / mag * c;
            let e2 = mag * ((1. - b) * t * t - 1.) - 2. * diff * t;
            let e4 = t * c;
            let velocity = k * e3 - y * e1;
            let m = k * e1 + y * e4;
            // -omega * dH/domega at fixed physical wave vector. On the
            // dispersion surface this equals the original group rate
            // |velocity| cos(alpha) g7. This form avoids dividing by |k|
            // at cutoff. Its sign also accounts for the X-mode reversal.
            let group = k.dot(velocity) - 2. * x * e2 - y.dot(m);
            if !group.is_finite() || group.abs() < 1e-15 {
                return Err(Stop::Numerical);
            }
            let inv = 1. / group;
            let force = dx * e2 + self.magnetic_force(ctx, r, y, m)?;
            (velocity * inv, force * inv, k2 - 1. + x * (1. - mag * t))
        };
        let speed = v.norm();
        let loss_rate = if x == 0. || *empirical {
            0.
        } else {
            match loss(ctx, r)? {
                Some(nu) if nu > 0. => self.absorption(x, k, y, nu) * speed,
                Some(_) => 0.,
                None => {
                    *empirical = true;
                    0.
                }
            }
        };
        let arc = EARTH * r.cross(v).norm() / r.dot(r);
        let rate = [
            v.0,
            v.1,
            v.2,
            a.0,
            a.1,
            a.2,
            speed,
            k.dot(v),
            loss_rate,
            arc,
        ];
        if !residual.is_finite() || !rate.iter().all(|n| n.is_finite()) {
            return Err(Stop::Numerical);
        }
        Ok((rate, residual))
    }
}

fn sqrt_complex(re: f64, im: f64) -> (f64, f64) {
    if re == 0. && im == 0. {
        return (0., im);
    }
    let m = (0.5 * (re.hypot(im) + re.abs())).sqrt();
    if re >= 0. {
        (m, 0.5 * im / m)
    } else {
        (0.5 * im.abs() / m, m.copysign(im))
    }
}

// Dense cubic interpolation is only needed at a turn or a terminal sphere.
// The same stage derivatives locate the event and interpolate the integrals.
struct Interval {
    start: State,
    end: State,
    first: State,
    last: State,
    dt: f64,
}
impl Interval {
    #[inline]
    fn value(&self, i: usize, t: f64) -> f64 {
        let u = 1. - t;
        self.start[i]
            + (self.end[i] - self.start[i]) * t * t * (1. + 2. * u)
            + self.dt * t * u * (u * self.first[i] - t * self.last[i])
    }
    fn position(&self, t: f64) -> Vec3 {
        Vec3(self.value(0, t), self.value(1, t), self.value(2, t))
    }
    fn velocity(&self, t: f64) -> Vec3 {
        let u = 1. - t;
        (xyz(&self.end) - xyz(&self.start)) * (6. * t * u / self.dt)
            + xyz(&self.first) * (u * (1. - 3. * t))
            + xyz(&self.last) * (t * (3. * t - 2.))
    }
}

fn event(mut high: f64, passed: impl Fn(f64) -> bool) -> f64 {
    let mut low = 0.;
    for _ in 0..43 {
        let mid = 0.5 * (low + high);
        if passed(mid) {
            high = mid
        } else {
            low = mid
        }
    }
    0.5 * (low + high)
}

fn integrate(ctx: &Context<'_>, out: &mut Leg, mode: Mode) -> Result<Stop, Stop> {
    if ctx.control.cancelled() {
        return Ok(Stop::Cancelled);
    }
    let solver = Solver::new(ctx, mode);
    let radial_launch = mode == Mode::Scalar
        && ctx.env.stratified()
        && out.direction.cross(out.end.unit()).norm() < 1e-13;
    let launch_radius = out.end.norm();
    if out.end.norm() >= solver.ceiling {
        return Ok(Stop::Escape);
    }
    let s = ctx.settings;
    let mut y = solver.initial(ctx, out.end, out.direction)?;
    let mut empirical = false;
    let (mut rate, mut previous_residual) = solver.rate(ctx, &y, &mut empirical)?;
    let mut h = s.step_km;
    const WEIGHTS: State = [1., 1., 1., 1., 1., 1., 1., 1., 0.1, 0.1];
    for _ in 0..1_000_000 {
        if ctx.control.cancelled() {
            return Ok(Stop::Cancelled);
        }
        let alt = out.end.norm() - EARTH;
        let cap = s.step_km.min(if (65.0..=140.0).contains(&alt) {
            2.
        } else {
            25.
        });
        let start = y;
        let mut first = Some(rate);
        let mut gap = empirical;
        let dt = step(&mut y, &mut h, cap, s.tolerance, &WEIGHTS, |point| {
            if let Some(d) = first.take() {
                return Ok(d);
            }
            Ok(solver.rate(ctx, point, &mut gap)?.0)
        })?;
        let (next, residual) = solver.rate(ctx, &y, &mut gap)?;
        let interval = Interval {
            start,
            end: y,
            first: rate,
            last: next,
            dt,
        };
        let end = xyz(&y);
        let radius = end.norm();
        let mut fraction = 1.;
        let mut stop = None;
        let mut apex = None;
        if xyz(&start).dot(xyz(&rate)) > 0. && end.dot(xyz(&next)) <= 0. {
            let turn = event(1., |t| interval.position(t).dot(interval.velocity(t)) <= 0.);
            apex = Some((turn, interval.position(turn)));
        }
        if radius <= EARTH {
            fraction = event(1., |t| interval.position(t).norm() <= EARTH);
            stop = Some(Stop::Ground);
        }
        if radius >= solver.ceiling || apex.is_some_and(|(_, p)| p.norm() >= solver.ceiling) {
            fraction = event(apex.map_or(1., |(t, _)| t), |t| {
                interval.position(t).norm() >= solver.ceiling
            });
            stop = Some(Stop::Escape);
        }
        if y[9] >= s.max_km {
            let t = event(1., |t| interval.value(9, t) >= s.max_km);
            if t < fraction {
                fraction = t;
                stop = Some(Stop::Limit)
            }
        }
        let velocity = if stop.is_some() {
            y = std::array::from_fn(|i| interval.value(i, fraction));
            interval.velocity(fraction)
        } else {
            xyz(&next)
        };
        // Stages beyond the ceiling use clamped samples. Check the
        // dispersion relation at the physical crossing, never beyond it.
        let residual = if stop.is_some() {
            solver.rate(ctx, &y, &mut gap)?.1
        } else {
            residual
        };
        // Both embedded estimates can miss the same thin layer. Retry
        // from the last accepted state before committing an apex, path
        // point, loss policy, or terminal event from this trial.
        if crate::numerical::retry_residual(
            previous_residual,
            residual,
            s.tolerance,
            dt > step::MIN_STEP_KM,
        )? {
            y = start;
            h = (0.5 * dt).max(step::MIN_STEP_KM);
            continue;
        }
        previous_residual = residual;
        empirical = gap;
        if let Some((_, p)) = apex.filter(|&(t, _)| t < fraction) {
            if p.norm() > out.apex.norm() {
                out.apex = p
            }
            if s.paths {
                out.path.push(p)
            }
        }
        out.end = match stop {
            Some(Stop::Ground) => xyz(&y).unit() * EARTH,
            Some(Stop::Escape) => xyz(&y).unit() * solver.ceiling,
            _ => xyz(&y),
        };
        if velocity.dot(velocity) > 1e-28 {
            out.direction = velocity.unit()
        }
        out.steps += 1;
        out.group_km += dt * fraction;
        out.length_km = y[6];
        out.phase_km = y[7];
        out.absorption_db = (!empirical).then_some(y[8].max(0.));
        out.range_km = y[9];
        if out.end.norm() > out.apex.norm() {
            out.apex = out.end
        }
        if radial_launch {
            // The speed |k| has a cusp at the vertical turn. The exact
            // length follows from the radii on either side of that event.
            out.length_km = (out.apex.norm() - launch_radius) + (out.apex.norm() - out.end.norm());
        }
        if s.paths {
            out.path.push(out.end)
        }
        if let Some(reason) = stop {
            return Ok(reason);
        }
        if out.group_km > 200_000. {
            return Ok(Stop::Limit);
        }
        rate = next;
    }
    Ok(Stop::Limit)
}

pub(super) fn leg(ctx: &Context<'_>, start: Vec3, direction: Vec3, mode: Mode) -> Leg {
    let mut out = Leg {
        end: start,
        apex: start,
        direction,
        ..Default::default()
    };
    if ctx.settings.paths {
        out.path.push(start)
    }
    out.stop = integrate(ctx, &mut out, mode).unwrap_or_else(|reason| reason);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Chapman, Control, Geometry, Medium, Method, Settings, Tables};

    struct ThinLayer {
        top: f64,
        width: f64,
    }
    impl Medium for ThinLayer {
        fn ne(&self, p: Vec3) -> f64 {
            let z = p.norm() - EARTH - 57.;
            let t = if z <= 0. {
                0.
            } else if z >= self.width {
                1.
            } else {
                z / self.width
            };
            // X rises smoothly from 0 to 0.01 at 15 MHz for positive widths.
            0.01 * 15. * 15. / super::super::KX * t * t * (3. - 2. * t)
        }
        fn top_km(&self) -> f64 {
            self.top
        }
    }

    fn vertical_ray(env: &ThinLayer, step_km: f64) -> Leg {
        vertical_method(env, step_km, Method::K)
    }

    fn vertical_method(env: &ThinLayer, step_km: f64, method: Method) -> Leg {
        let settings = Settings {
            method,
            geometry: Geometry::Volume,
            mhz: 15.,
            tolerance: 1e-7,
            paths: true,
            step_km,
            ..Default::default()
        };
        let ctx = Context {
            env,
            settings: &settings,
            control: &Control::default(),
            tables: &Tables::default(),
        };
        crate::leg(&ctx, Vec3(EARTH, 0., 0.), Vec3(1., 0., 0.), Mode::Scalar)
    }

    #[test]
    fn thin_layer_retries_across_dispersion_solvers() {
        for method in [
            Method::C,
            Method::D,
            Method::E,
            Method::I,
            Method::K,
            Method::M,
            Method::N,
        ] {
            for top in [100., 62.] {
                let env = ThinLayer { top, width: 3. };
                let coarse = vertical_method(&env, 25., method);
                let fine = vertical_method(&env, 0.05, method);
                assert_eq!(coarse.stop, Stop::Escape, "{method:?}, {top}");
                assert_eq!(fine.stop, Stop::Escape, "{method:?}, {top}");
                assert!(
                    (coarse.group_km - fine.group_km).abs() < 0.001,
                    "{method:?}, {top}"
                );
                assert!(coarse.path.windows(2).all(|p| p[0].norm() <= p[1].norm()));
            }
        }
    }

    #[test]
    fn retries_missed_density_gradient_before_committing_a_step_or_escape() {
        // Every stage from 50 to 75 km misses the gradient at 57–60 km.
        // With the lower ceiling, the same trial also signals escape.
        for top in [100., 62.] {
            let env = ThinLayer { top, width: 3. };
            let ray = vertical_ray(&env, 25.);
            let reference = vertical_ray(&env, 0.05);
            assert_eq!(ray.stop, Stop::Escape);
            assert_eq!(reference.stop, Stop::Escape);
            assert!(ray
                .path
                .iter()
                .any(|p| (57.0..60.0).contains(&(p.norm() - EARTH))));
            assert_eq!(ray.path.len(), ray.steps + 1);
            assert_eq!(ray.path.last(), Some(&ray.end));
            assert!(ray.path.windows(2).all(|p| p[0].norm() < p[1].norm()));
            assert!((ray.length_km - top).abs() < 1e-6);
            assert!((ray.group_km - reference.group_km).abs() < 1e-3);
            assert!((ray.phase_km - reference.phase_km).abs() < 1e-3);
        }
    }

    #[test]
    fn unresolved_density_jump_still_stops_at_the_last_accepted_state() {
        let env = ThinLayer {
            top: 100.,
            width: 0.,
        };
        let ray = vertical_ray(&env, 25.);
        assert_eq!(ray.stop, Stop::Numerical);
        assert!(ray.end.norm() < EARTH + 57.);
        assert_eq!(ray.path.last(), Some(&ray.end));
        assert_eq!(ray.path.len(), ray.steps + 1);
    }

    struct Gradient;
    impl Medium for Gradient {
        fn ne(&self, p: Vec3) -> f64 {
            1e12 + 5e8 * (p.norm() - EARTH - 200.)
        }
        fn field(&self, p: Vec3) -> Vec3 {
            let h = p.norm() - EARTH - 200.;
            Vec3(30e-6, -2e-6, 11e-6) + Vec3(12e-9, 3e-9, -5e-9) * h
        }
        fn collision_hz(&self, _: Vec3) -> Option<f64> {
            Some(1e5)
        }
    }

    #[test]
    fn rates_match_dashboard_hasel_rhs_3d() {
        // Independent values from the project's original Rust solver on
        // a 5^3 grid centered at (0°, 0°, 200 km), steps 1°, 1°, 100 km.
        // Convert the original RHS to per group km and dB per group km.
        let ctx = Context {
            env: &Gradient,
            settings: &Settings {
                method: Method::K,
                geometry: Geometry::Volume,
                mhz: 14.,
                ..Default::default()
            },
            control: &Control::default(),
            tables: &Tables::default(),
        };
        let start = Vec3(EARTH + 200., 0., 0.);
        for (mode, reference) in [
            (
                Mode::O,
                [
                    0.46543881840202,
                    0.001045477469098652,
                    0.6357445145046238,
                    -9.774432388780348e-5,
                    0.7879120981564673,
                    0.6149482597310927,
                    0.5438532538148331,
                ],
            ),
            (
                Mode::X,
                [
                    0.4527385598997303,
                    -0.001096045100533147,
                    0.5877587592419099,
                    -0.00010922973784209746,
                    0.7419122347020122,
                    0.5575833249490814,
                    0.6592871991183409,
                ],
            ),
            (
                Mode::Scalar,
                [
                    0.46035756633291797,
                    0.,
                    0.6138100884438907,
                    -0.00010282702161113406,
                    0.7672626105548634,
                    0.588691913555464,
                    0.5958405351785049,
                ],
            ),
        ] {
            let solver = Solver::new(&ctx, mode);
            let state = solver.initial(&ctx, start, Vec3(0.6, 0., 0.8)).unwrap();
            let mut empirical = false;
            let (rate, residual) = solver.rate(&ctx, &state, &mut empirical).unwrap();
            assert!(!empirical && residual.abs() < 1e-12);
            for (i, expected) in [0, 1, 2, 3, 6, 7, 8].into_iter().zip(reference) {
                assert!(
                    (rate[i] - expected).abs() < 1e-12,
                    "{mode:?} rate {i} is {} vs {expected}",
                    rate[i]
                );
            }
        }
    }

    #[test]
    fn vertical_cutoff_and_ceiling() {
        let up = Vec3(1., 0., 0.);
        let env = Chapman::default();
        for freq in [5., 14.] {
            let settings = Settings {
                method: Method::K,
                geometry: Geometry::Volume,
                mhz: freq,
                tolerance: 1e-8,
                ..Default::default()
            };
            let ctx = Context {
                env: &env,
                settings: &settings,
                control: &Control::default(),
                tables: &Tables::default(),
            };
            let ray = leg(&ctx, up * EARTH, up, Mode::Scalar);
            assert!(ray.range_km < 1e-8);
            assert_eq!(ray.path.last(), Some(&ray.end));
            if freq < env.fo_mhz {
                assert_eq!(ray.stop, Stop::Ground);
                assert!(ray.path.contains(&ray.apex));
                assert!((ray.length_km - 2. * (ray.apex.norm() - EARTH)).abs() < 0.002);
                assert!((density(&ctx, ray.apex).unwrap().0 - 1.).abs() < 1e-5);
            } else {
                assert_eq!(ray.stop, Stop::Escape);
                assert!((ray.end.norm() - EARTH - env.top_km()).abs() < 1e-7);
            }
        }
    }
}
