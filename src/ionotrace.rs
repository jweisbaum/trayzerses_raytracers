//! N — Ionotrace, the OT 75-76 Hamiltonian solver. Source adaptation of
//! ionotrace 0.5.7 by Andrew Wetzel (MIT, see ionotrace/LICENSE).
//! Uses the host's ECEF geometry, density, magnetic and collision fields.
use crate::{plasma_ratio, Context, Geo, Geometry, Leg, Medium, Mode, Stop, Vec3, C_KM_S, EARTH};
use std::f64::consts::TAU;

mod plasma;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Default)]
struct State {
    r: Vec3, // ECEF km
    p: Vec3, // normalized wave vector ck/ω
    length: f64,
    range: f64,
    phase: f64,
    loss: f64,
}

impl State {
    fn advance(mut self, h: f64, d: Self) -> Self {
        self.r = self.r + d.r * h;
        self.p = self.p + d.p * h;
        self.length += d.length * h;
        self.range += d.range * h;
        self.phase += d.phase * h;
        self.loss += d.loss * h;
        self
    }

    fn combine<const N: usize>(self, h: f64, terms: [(f64, Self); N]) -> Self {
        terms
            .into_iter()
            .fold(self, |s, (c, v)| s.advance(c * h, v))
    }

    // Scale position errors to a 100 km layer. Group range is a separate
    // independent variable measured in km.
    fn gap(self, other: Self) -> f64 {
        (self.p - other.p)
            .norm()
            .max((self.r - other.r).norm() / 100.)
    }
}

#[derive(Clone, Copy)]
struct Flow {
    d: State,
    n2: f64,
    residual: f64,
}

struct Solver<'a> {
    env: &'a dyn Medium,
    mode: Mode,
    plane: Option<Vec3>,
    ceiling: f64,
    mhz: f64,
    omega: f64,
}

/// The same interpolant locates the turning point, sphere crossings and
/// partial group/phase paths without extra field samples in the bisection.
struct Step {
    start: State,
    end: State,
    before: Flow,
    after: Flow,
    h: f64,
    error: f64,
}

impl Step {
    fn at(&self, t: f64) -> State {
        let q = 1. - t;
        State::default().combine(
            1.,
            [
                (q * q * (1. + 2. * t), self.start),
                (t * q * q * self.h, self.before.d),
                (t * t * (3. - 2. * t), self.end),
                (-t * t * q * self.h, self.after.d),
            ],
        )
    }

    fn event(&self, mut hi: f64, reached: impl Fn(State) -> bool) -> f64 {
        let mut lo = 0.;
        for _ in 0..40 {
            let t = (lo + hi) / 2.;
            if reached(self.at(t)) {
                hi = t;
            } else {
                lo = t;
            }
        }
        hi
    }

    fn radial_turn(&self) -> Option<f64> {
        let a = self.start.r.dot(self.before.d.r);
        let b = self.end.r.dot(self.after.d.r);
        // A tangential surface launch has no interior turn at t = 0.
        // A negative rounding error in r·v must not create a zero-length hit.
        if a.abs() <= 1e-10 || a * b > 0. {
            return None;
        }
        let (mut lo, mut hi) = (0., 1.);
        for _ in 0..36 {
            let t = (lo + hi) / 2.;
            let tangent = (self.end.r - self.start.r) * (6. * t * (1. - t) / self.h)
                + self.before.d.r * ((1. - t) * (1. - 3. * t))
                + self.after.d.r * (t * (3. * t - 2.));
            if a * self.at(t).r.dot(tangent) <= 0. {
                hi = t;
            } else {
                lo = t;
            }
        }
        Some(hi)
    }

    // A grazing step can cross the ground twice while both ends remain
    // above it. Bracket the first crossing using the interior extremum.
    fn finish(&self, ceiling: f64, max_km: f64) -> (f64, Option<Stop>, Option<Vec3>) {
        let turn = self.radial_turn().map(|t| (t, self.at(t).r));
        let (hi, radius) = turn
            .map(|(t, p)| (t, p.norm()))
            .filter(|(_, r)| *r <= EARTH || *r >= ceiling)
            .unwrap_or_else(|| (1., self.end.r.norm()));
        let (mut t, mut stop) = if radius <= EARTH {
            (self.event(hi, |s| s.r.norm() <= EARTH), Some(Stop::Ground))
        } else if radius >= ceiling {
            (
                self.event(hi, |s| s.r.norm() >= ceiling),
                Some(Stop::Escape),
            )
        } else {
            (1., None)
        };
        if self.end.range >= max_km {
            let limit = self.event(1., |s| s.range >= max_km);
            if limit < t {
                t = limit;
                stop = Some(Stop::Limit);
            }
        }
        let apex = turn
            .filter(|(u, _)| *u < t && self.start.r.dot(self.before.d.r) > 0.)
            .map(|(_, point)| point);
        (t, stop, apex)
    }
}

impl Solver<'_> {
    fn project(&self, v: Vec3) -> Vec3 {
        self.plane.map_or(v, |n| v - n * n.dot(v))
    }

    /// After three equal RK4 steps, use a fourth-order Adams-Bashforth
    /// predictor and Adams-Moulton corrector. Rebuild history whenever h changes.
    fn step(&self, y: State, initial: Flow, h: f64, history: &[State]) -> Result<Step, Stop> {
        let a = initial.d;
        let (end, after, error) = if let &[d, c, b] = history {
            let predicted = y.combine(h / 24., [(55., a), (-59., b), (37., c), (-9., d)]);
            let next = self.flow(predicted)?.d;
            let corrected = y.combine(h / 24., [(9., next), (19., a), (-5., b), (1., c)]);
            let after = self.flow(corrected)?;
            (corrected, after, predicted.gap(corrected) * (19. / 270.))
        } else {
            let b = self.flow(y.advance(h / 2., a))?.d;
            let c = self.flow(y.advance(h / 2., b))?.d;
            let d = self.flow(y.advance(h, c))?.d;
            let end = y.combine(h / 6., [(1., a), (2., b), (2., c), (1., d)]);
            let after = self.flow(end)?;
            (end, after, d.gap(after.d) * (h / 6.))
        };
        let error = error.max((after.residual - initial.residual).abs() / 8.);
        Ok(Step {
            start: y,
            end,
            before: initial,
            after,
            h,
            error,
        })
    }

    fn integrate(&self, ctx: &Context<'_>, out: &mut Leg) -> Result<Stop, Stop> {
        if ctx.control.cancelled() {
            return Ok(Stop::Cancelled);
        }
        let mut y = State {
            r: out.end,
            p: out.direction,
            ..State::default()
        };
        let mut flow = self.flow(y)?;
        if flow.n2 <= 0. {
            return Err(Stop::Unsupported);
        }
        // Set the launch wave normal on the selected dispersion surface.
        if (flow.n2 - 1.).abs() > 1e-15 {
            y.p = y.p * flow.n2.sqrt();
            flow = self.flow(y)?;
        }
        let cfg = ctx.settings;
        let mut history = [State::default(); 3];
        let mut used = 0;
        let mut h = cfg.step_km.min(20.);
        const MIN_STEP: f64 = 1e-5;

        for _ in 0..1_000_000 {
            if ctx.control.cancelled() {
                return Ok(Stop::Cancelled);
            }
            let altitude = y.r.norm() - EARTH;
            let max_h = if (60.0..=145.0).contains(&altitude) {
                2.
            } else {
                20.
            };
            let max_h = cfg.step_km.min(max_h);
            if h > max_h {
                h = max_h;
                used = 0;
            }
            let step = match self.step(y, flow, h, &history[..used]) {
                Ok(step) if step.error <= cfg.tolerance => step,
                Ok(_) | Err(Stop::Numerical) if h > MIN_STEP => {
                    h = (h * 0.5).max(MIN_STEP);
                    used = 0;
                    continue;
                }
                Ok(_) => return Err(Stop::Numerical),
                Err(stop) => return Err(stop),
            };
            let (t, reason, apex) = step.finish(self.ceiling, cfg.max_km);
            let mut end = if reason.is_some() {
                step.at(t)
            } else {
                step.end
            };
            match reason {
                Some(Stop::Ground) => end.r = end.r.unit() * EARTH,
                Some(Stop::Escape) => end.r = end.r.unit() * self.ceiling,
                _ => (),
            }
            let after = if reason.is_some() {
                match self.flow(end) {
                    Ok(rate) => rate,
                    Err(Stop::Numerical) if h > MIN_STEP => {
                        h = (h * 0.5).max(MIN_STEP);
                        used = 0;
                        continue;
                    }
                    Err(stop) => return Err(stop),
                }
            } else {
                step.after
            };
            if crate::numerical::retry_residual(
                flow.residual,
                after.residual,
                cfg.tolerance,
                h > MIN_STEP,
            )? {
                h = (h * 0.5).max(MIN_STEP);
                used = 0;
                continue;
            }
            if let Some(point) = apex {
                if point.norm() > out.apex.norm() {
                    out.apex = point;
                }
                if cfg.paths {
                    out.path.push(point);
                }
            }
            y = end;
            if used < 3 {
                history[used] = flow.d;
                used += 1;
            } else {
                history.rotate_left(1);
                history[2] = flow.d;
            }
            flow = after;
            if flow.d.r.norm() > 1e-13 {
                out.direction = flow.d.r.unit();
            } else if reason.is_some() {
                return Err(Stop::Numerical);
            }
            out.steps += 1;
            out.end = y.r;
            out.length_km = y.length;
            out.group_km += t * h;
            out.phase_km = y.phase;
            out.range_km = y.range;
            out.absorption_db = y.loss.is_finite().then_some(y.loss.max(0.));
            if y.r.norm() > out.apex.norm() {
                out.apex = y.r;
            }
            if cfg.paths {
                out.path.push(y.r);
            }
            if let Some(stop) = reason {
                return Ok(stop);
            }
            if out.group_km > 200_000. {
                return Ok(Stop::Limit);
            }
            if used == 3 && step.error < cfg.tolerance / 64. && h < max_h {
                h = (2. * h).min(max_h);
                used = 0;
            }
        }
        Ok(Stop::Limit)
    }
}

pub(crate) fn leg(ctx: &Context<'_>, start: Vec3, dir: Vec3, mode: Mode) -> Leg {
    let cfg = ctx.settings;
    let plane = (cfg.geometry != Geometry::Volume).then(|| {
        let normal = start.cross(dir);
        if normal.norm() > 1e-8 {
            normal.unit()
        } else {
            Geo::from_ecef(start).ned().1
        }
    });
    let solver = Solver {
        env: ctx.env,
        mode,
        plane,
        ceiling: EARTH + ctx.env.top_km(),
        mhz: cfg.mhz,
        omega: TAU * cfg.mhz * 1e6,
    };
    let mut out = Leg {
        end: start,
        direction: dir,
        apex: start,
        approximate: plane.is_some() && mode != Mode::Scalar,
        ..Leg::default()
    };
    if cfg.paths {
        out.path.push(start);
    }
    out.stop = solver
        .integrate(ctx, &mut out)
        .unwrap_or_else(|reason| reason);
    out
}
