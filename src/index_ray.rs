//! Common spherical propagation and event handling for the two gradient
//! tracers. With p = mu * tangent and ds = mu dt the ray equations become
//! dr/dt = p, dp/dt = grad(mu^2)/2. This removes the singularity in the
//! unit tangent at vertical reflection and follows the entire down-leg.
use crate::{autonvis, pyrayhf, Context, Geo, Geometry, Leg, Mode, Stop, Vec3, C_KM_S, EARTH};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Model {
    AutoNvis,
    PyRayHf,
}

struct Tracer<'a> {
    ctx: &'a Context<'a>,
    mode: Mode,
    model: Model,
    plane: Option<Vec3>,
    top: f64,
    collisions: bool,
}

#[derive(Clone, Copy)]
struct Index {
    squared: f64,
    group: f64,
    loss: f64,
}

// Position, optical momentum, geometric length, ground range, phase,
// group path and attenuation. All lengths in km.
type State = [f64; 11];
fn position(y: &State) -> Vec3 {
    Vec3(y[0], y[1], y[2])
}
fn momentum(y: &State) -> Vec3 {
    Vec3(y[3], y[4], y[5])
}
fn advance(y: &State, h: f64, terms: &[(f64, &State)]) -> State {
    std::array::from_fn(|i| y[i] + h * terms.iter().map(|(a, d)| a * d[i]).sum::<f64>())
}

impl Tracer<'_> {
    #[inline]
    fn probe(&self, r: Vec3) -> (Vec3, Vec3) {
        let radius = r.norm();
        let up = r / radius;
        let point = up * radius.clamp(EARTH + 1e-9, self.top - 1e-9);
        (up, point)
    }

    fn index(&self, r: Vec3, dir: Vec3) -> Result<Index, Stop> {
        let (up, point) = self.probe(r);
        self.index_at(up, point, dir, self.ctx.env.ne(point))
    }

    fn index_at(&self, up: Vec3, point: Vec3, dir: Vec3, ne: f64) -> Result<Index, Stop> {
        let env = self.ctx.env;
        let f = self.ctx.settings.mhz;
        if !ne.is_finite() || ne < 0. {
            return Err(Stop::Missing);
        }
        let x = ne * (8.97866275e-6 / f).powi(2);
        if x < 1e-14 || self.mode == Mode::Scalar && !self.collisions {
            return Ok(Index {
                squared: 1. - x,
                group: 1.,
                loss: 0.,
            });
        }
        let gyro = if self.mode == Mode::Scalar {
            Vec3::default()
        } else {
            env.field(point) * (27992.49247 / f)
        };
        if !gyro.finite() {
            return Err(Stop::Missing);
        }
        // Continue the first cutoff locally for derivative probes and
        // rejected RK stages. Never enter the upper X propagation band.
        let cutoff = if self.mode == Mode::X {
            1. - gyro.norm()
        } else {
            1.
        };
        if cutoff <= 0. {
            return Err(Stop::Unsupported);
        }
        let probe = x.min(cutoff * (1. - 1e-8));
        let (mut squared, group, loss) = match self.model {
            Model::PyRayHf => {
                let (q, g) = pyrayhf::indices(probe, gyro, up, self.mode);
                (q, g, 0.)
            }
            Model::AutoNvis => {
                let z = if self.collisions {
                    env.collision_hz(point)
                        .filter(|v| v.is_finite() && *v >= 0.)
                        .ok_or(Stop::Missing)?
                        / (std::f64::consts::TAU * f * 1e6)
                } else {
                    0.
                };
                let (q, imag) = autonvis::indices(probe, gyro, dir, z, self.mode);
                // AutoNVIS uses the reciprocal phase index for group delay.
                (
                    q,
                    1.,
                    imag * 8.685889638 * std::f64::consts::TAU * f * 1e6 / C_KM_S,
                )
            }
        };
        if x > probe {
            squared -= (x - probe) / cutoff;
        }
        if !(squared.is_finite() && group.is_finite() && loss.is_finite()) {
            return Err(Stop::Numerical);
        }
        Ok(Index {
            squared,
            group,
            loss,
        })
    }

    fn rhs(&self, y: &State) -> Result<State, Stop> {
        let r = position(y);
        let p = momentum(y);
        let speed = p.norm();
        let dir = if speed > 1e-12 { p / speed } else { r.unit() };
        let d = if self.model == Model::AutoNvis {
            1.
        } else {
            0.1
        };
        // Request the central and paired gradient samples together. Gridded
        // media can reuse their stencil without changing the field or cutoff
        // evaluated at each individual position.
        let radial = self.mode == Mode::Scalar && self.ctx.env.stratified();
        let mut probes = [r; 7];
        let count = if radial {
            let offset = r.unit() * d;
            probes[1] = r + offset;
            probes[2] = r - offset;
            3
        } else {
            for (k, axis) in [Vec3(d, 0., 0.), Vec3(0., d, 0.), Vec3(0., 0., d)]
                .into_iter()
                .enumerate()
            {
                probes[2 * k + 1] = r + axis;
                probes[2 * k + 2] = r - axis;
            }
            7
        };
        let mut ups = [Vec3::default(); 7];
        for i in 0..count {
            (ups[i], probes[i]) = self.probe(probes[i]);
        }
        let mut ne = [f64::NAN; 7];
        self.ctx.env.ne_batch(&probes[..count], &mut ne[..count]);
        let sample = |i: usize| self.index_at(ups[i], probes[i], dir, ne[i]);
        let n = sample(0)?;
        let derivative = |i: usize| -> Result<f64, Stop> {
            Ok((sample(i)?.squared - sample(i + 1)?.squared) / (4. * d))
        };
        let mut a = if radial {
            r.unit() * derivative(1)?
        } else {
            Vec3(derivative(1)?, derivative(3)?, derivative(5)?)
        };
        if let Some(normal) = self.plane {
            a = a - normal * a.dot(normal);
        }
        Ok([
            p.0,
            p.1,
            p.2,
            a.0,
            a.1,
            a.2,
            speed,
            EARTH * r.cross(p).norm() / r.dot(r),
            speed * speed,
            n.group,
            n.loss * speed,
        ])
    }

    // PyRayHF's spherical gradient solver uses Dormand-Prince RK45.
    // AutoNVIS defaults to RK4 with an index-dependent spatial step.
    fn step(&self, y: &State, k1: &State, h: f64) -> Result<(State, f64), Stop> {
        let stage = |terms: &[(f64, &State)]| self.rhs(&advance(y, h, terms));
        if self.model == Model::AutoNvis {
            let k2 = stage(&[(0.5, k1)])?;
            let k3 = stage(&[(0.5, &k2)])?;
            let k4 = stage(&[(1., &k3)])?;
            let end = advance(
                y,
                h,
                &[
                    (1. / 6., k1),
                    (1. / 3., &k2),
                    (1. / 3., &k3),
                    (1. / 6., &k4),
                ],
            );
            return Ok((end, 0.));
        }
        let k2 = stage(&[(1. / 5., k1)])?;
        let k3 = stage(&[(3. / 40., k1), (9. / 40., &k2)])?;
        let k4 = stage(&[(44. / 45., k1), (-56. / 15., &k2), (32. / 9., &k3)])?;
        let k5 = stage(&[
            (19372. / 6561., k1),
            (-25360. / 2187., &k2),
            (64448. / 6561., &k3),
            (-212. / 729., &k4),
        ])?;
        let k6 = stage(&[
            (9017. / 3168., k1),
            (-355. / 33., &k2),
            (46732. / 5247., &k3),
            (49. / 176., &k4),
            (-5103. / 18656., &k5),
        ])?;
        let end = advance(
            y,
            h,
            &[
                (35. / 384., k1),
                (500. / 1113., &k3),
                (125. / 192., &k4),
                (-2187. / 6784., &k5),
                (11. / 84., &k6),
            ],
        );
        let k7 = self.rhs(&end)?;
        let diff = advance(
            &[0.; 11],
            h,
            &[
                (71. / 57600., k1),
                (-71. / 16695., &k3),
                (71. / 1920., &k4),
                (-17253. / 339200., &k5),
                (22. / 525., &k6),
                (-1. / 40., &k7),
            ],
        );
        let error = momentum(&diff)
            .norm()
            .max(position(&diff).norm() / 100.)
            .max(diff[9].abs() / 100.);
        Ok((end, error))
    }

    // Localize the first surface, ceiling or range crossing on a cubic
    // Hermite interpolant. A grazing ray can enter and leave the Earth
    // between two valid RK endpoints.
    fn trim_step(
        &self,
        y: &State,
        k: &State,
        h: f64,
        next: &mut State,
    ) -> Result<Option<Stop>, Stop> {
        let range = self.ctx.settings.max_km;
        let r1 = position(next);
        let end = r1.norm();
        let graze =
            end < EARTH + h && position(y).dot(momentum(y)) < -1e-10 && r1.dot(momentum(next)) > 0.;
        let limit = next[7] >= range;
        if (EARTH..self.top).contains(&end) && end > EARTH && !limit && !graze {
            return Ok(None);
        }
        let k_end = self.rhs(next)?;
        let full = *next;
        let at = |t: f64| -> State {
            let u = 1. - t;
            let blend = t * t * (3. - 2. * t);
            std::array::from_fn(|i| {
                y[i] + (full[i] - y[i]) * blend + h * t * u * (u * k[i] - t * k_end[i])
            })
        };
        let mut hi = 1.;
        let mut hit_ground = end <= EARTH;
        if graze && !hit_ground {
            let mut lo = 0.;
            for _ in 0..26 {
                let mid = (lo + hi) * 0.5;
                let a = at(mid);
                if position(&a).dot(momentum(&a)) < 0. {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            hit_ground = position(&at(hi)).norm() <= EARTH;
            if !hit_ground {
                hi = 1.;
            }
        }
        if !hit_ground && !limit && end < self.top {
            return Ok(None);
        }
        let mut lo = 0.;
        for _ in 0..35 {
            let mid = (lo + hi) * 0.5;
            let a = at(mid);
            let r = position(&a).norm();
            if (hit_ground && r <= EARTH) || r >= self.top || a[7] >= range {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        *next = at(hi);
        if next[7] >= range {
            return Ok(Some(Stop::Limit));
        }
        let (stop, radius) = if hit_ground {
            (Stop::Ground, EARTH)
        } else {
            (Stop::Escape, self.top)
        };
        let r = position(next).unit() * radius;
        next[..3].copy_from_slice(&[r.0, r.1, r.2]);
        Ok(Some(stop))
    }

    fn integrate(&self, out: &mut Leg) -> Result<Stop, Stop> {
        let s = self.ctx.settings;
        let r = out.end;
        let n = self.index(r, out.direction)?;
        if n.squared <= 0. {
            return Err(Stop::Unsupported);
        }
        let p = out.direction * n.squared.sqrt();
        let mut y = [r.0, r.1, r.2, p.0, p.1, p.2, 0., 0., 0., 0., 0.];
        let max_h = match self.model {
            Model::AutoNvis => s
                .step_km
                .min((4. * (s.tolerance / 1e-6).powf(0.2)).clamp(0.5, 6.)),
            Model::PyRayHf => s.step_km.min(20.),
        };
        let mut h = max_h;
        for _ in 0..100_000 {
            if self.ctx.control.cancelled() {
                return Ok(Stop::Cancelled);
            }
            let k = self.rhs(&y)?;
            // A large step can cross the entire gradient between stages.
            let altitude = position(&y).norm() - EARTH;
            if (60. ..=500.).contains(&altitude) {
                h = h.min(if altitude <= 145. { 2. } else { 5. });
            }
            let (mut next, error) = match self.step(&y, &k, h) {
                Ok((next, error)) if error.is_finite() && next.iter().all(|v| v.is_finite()) => {
                    (next, error)
                }
                Ok(_) | Err(Stop::Numerical) if h > 0.001 => {
                    h = (h * 0.5).max(0.001);
                    continue;
                }
                Ok(_) => return Err(Stop::Numerical),
                Err(stop) => return Err(stop),
            };
            let factor = if error == 0. {
                2.
            } else {
                (0.9 * (s.tolerance / error).powf(0.2)).clamp(0.2, 2.)
            };
            let new_h = (h * factor).clamp(0.001, max_h);
            if error > s.tolerance && h > 0.001 {
                h = new_h;
                continue;
            }
            let stop = match self.trim_step(&y, &k, h, &mut next) {
                Err(Stop::Numerical) if h > 0.001 => {
                    h = (h * 0.5).max(0.001);
                    continue;
                }
                result => result?,
            };
            y = next;
            h = new_h;
            out.steps += 1;
            out.end = position(&y);
            if momentum(&y).norm() > 1e-12 {
                out.direction = momentum(&y).unit();
            }
            out.length_km = y[6];
            out.range_km = y[7];
            out.phase_km = y[8];
            out.group_km = y[9];
            if self.collisions {
                out.absorption_db = Some(y[10].max(0.));
            }
            if out.end.norm() > out.apex.norm() {
                out.apex = out.end;
            }
            if s.paths {
                out.path.push(out.end);
            }
            if let Some(reason) = stop {
                return Ok(reason);
            }
            if out.length_km > 80_200. {
                return Ok(Stop::Limit);
            }
        }
        Ok(Stop::Limit)
    }
}

pub(super) fn trace(ctx: &Context<'_>, start: Vec3, dir: Vec3, mode: Mode, model: Model) -> Leg {
    let normal = start.unit().cross(dir);
    let solver = Tracer {
        ctx,
        mode,
        model,
        plane: (ctx.settings.geometry != Geometry::Volume).then(|| {
            if normal.norm() > 1e-12 {
                normal.unit()
            } else {
                Geo::from_ecef(start).ned().1
            }
        }),
        top: EARTH + ctx.env.top_km(),
        collisions: model == Model::AutoNvis && ctx.env.collision_hz(start).is_some(),
    };
    let mut out = Leg {
        end: start,
        apex: start,
        direction: dir,
        approximate: true,
        ..Default::default()
    };
    if ctx.settings.paths {
        out.path.push(start);
    }
    out.stop = solver.integrate(&mut out).unwrap_or_else(|reason| reason);
    out
}

#[cfg(test)]
mod tests {
    use crate::*;

    #[test]
    fn both_gradient_tracers_batch_every_probe_and_propagate_missing_values() {
        struct Incomplete(bool);
        impl Medium for Incomplete {
            fn ne(&self, _: Vec3) -> f64 {
                0.
            }
            fn stratified(&self) -> bool {
                self.0
            }
            fn ne_batch(&self, points: &[Vec3], out: &mut [f64]) {
                assert_eq!(points.len(), if self.0 { 3 } else { 7 });
                assert_eq!(out.len(), points.len());
                out.fill(0.);
                *out.last_mut().unwrap() = f64::NAN;
            }
        }
        for method in [Method::O, Method::P] {
            for stratified in [true, false] {
                let env = Incomplete(stratified);
                let engine = Engine::new(
                    &env,
                    Settings {
                        method,
                        geometry: Geometry::Volume,
                        ..Settings::default()
                    },
                )
                .unwrap();
                let tx = Geo::new(12., -30.);
                let ray = leg(
                    &engine.context(&Control::default()),
                    tx.ecef(1.),
                    tx.direction(0., 10.),
                    Mode::Scalar,
                );
                assert_eq!(ray.stop, Stop::Missing);
            }
        }
    }

    #[test]
    fn near_vertical_launches_return_below_the_layer_peak() {
        let env = Chapman::default();
        let tx = Geo::new(45., 177.);
        for method in [Method::O, Method::P] {
            let engine = Engine::new(
                &env,
                Settings {
                    method,
                    geometry: Geometry::Section,
                    paths: true,
                    mhz: 5.,
                    ..Settings::default()
                },
            )
            .unwrap();
            for mode in [Mode::Scalar, Mode::O, Mode::X] {
                for el in [85., 90.] {
                    let ray = leg(
                        &engine.context(&Control::default()),
                        tx.ecef(0.),
                        tx.direction(0., el),
                        mode,
                    );
                    let apex = ray.apex.norm() - EARTH;
                    assert_eq!(ray.stop, Stop::Ground, "{method:?} {mode:?} {el}");
                    assert!((180.0..300.0).contains(&apex), "{method:?} {mode:?} {apex}");
                    assert!(ray.path.iter().all(|p| p.dot(tx.ned().1).abs() < 1e-7));
                    assert!(ray.group_km > ray.length_km && ray.length_km > ray.phase_km);
                    assert!(ray.direction.dot(ray.end.unit()) < -0.9);
                    assert!(ray.range_km < 100.);
                }
            }
        }
    }

    #[test]
    fn first_ground_crossing_and_range_limit_are_resolved_inside_a_step() {
        struct Vacuum;
        impl Medium for Vacuum {
            fn ne(&self, _: Vec3) -> f64 {
                0.
            }
        }
        for method in [Method::O, Method::P] {
            let engine = Engine::new(
                &Vacuum,
                Settings {
                    method,
                    max_km: 50.,
                    geometry: Geometry::Volume,
                    ..Settings::default()
                },
            )
            .unwrap();
            let ctl = Control::default();
            let ctx = engine.context(&ctl);
            let x = EARTH - 0.0001;
            let dir = Vec3(0., 1., 0.);
            let ray = leg(&ctx, Vec3(x, -2., 0.), dir, Mode::Scalar);
            assert_eq!(ray.stop, Stop::Ground);
            assert_eq!(ray.steps, 1);
            let distance = 2. - (EARTH * EARTH - x * x).sqrt();
            assert!((ray.length_km - distance).abs() < 1e-7);
            let limited = leg(&ctx, Vec3(EARTH + 1., 0., 0.), dir, Mode::Scalar);
            assert_eq!(limited.stop, Stop::Limit);
            assert!((limited.range_km - 50.).abs() < 1e-7);
            ctl.cancel();
            assert_eq!(
                leg(&ctx, Vec3(x, -2., 0.), dir, Mode::Scalar).stop,
                Stop::Cancelled
            );
        }
    }
}
