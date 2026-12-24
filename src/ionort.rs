//! M. Independent implementation of the IONORT group-path equations.
//! See IONORT.md for the model, derivation and upstream checks.
use crate::{numerical::Solver, Context, Geometry, Leg, Mode, Stop, Vec3, EARTH};

/// Position in ECEF km, normalized wave vector, and four line integrals.
/// Group path in km is the independent variable.
#[derive(Clone, Copy, Default)]
struct State {
    r: Vec3,
    p: Vec3,
    length: f64,
    phase: f64,
    surface: f64,
    loss: f64,
}

impl State {
    fn rate(self, medium: &Solver<'_>) -> Result<(Self, f64), Stop> {
        let (v, a, loss, residual) = medium.rates(self.r, self.p)?;
        Ok((
            Self {
                r: v,
                p: a,
                length: v.norm(),
                phase: self.p.dot(v),
                surface: EARTH * self.r.cross(v).norm() / self.r.dot(self.r),
                loss,
            },
            residual,
        ))
    }

    #[inline]
    fn add(self, rate: Self, k: f64) -> Self {
        Self {
            r: self.r + rate.r * k,
            p: self.p + rate.p * k,
            length: self.length + rate.length * k,
            phase: self.phase + rate.phase * k,
            surface: self.surface + rate.surface * k,
            loss: self.loss + rate.loss * k,
        }
    }

    fn difference(self, b: Self) -> f64 {
        // Keep absolute position error independent of Earth's radius and
        // of distance already travelled. Missing loss propagates as NaN.
        let delta = self.add(b, -1.);
        delta
            .p
            .norm()
            .max(delta.r.norm() / 100.)
            .max(delta.length.abs() / 200.)
            .max(delta.phase.abs() / 200.)
            .max(delta.surface.abs() / 200.)
            .max(delta.loss.abs() / 10.)
    }
}

/// History is local to one leg, newest first. Only uniformly spaced
/// samples can be used together in the four-step Adams formula.
struct History {
    rates: [State; 4],
    count: usize,
    h: f64,
}

struct Trial {
    end: State,
    rate: State,
    residual: f64,
    error: f64,
}

impl History {
    fn new(rate: State, h: f64) -> Self {
        Self {
            rates: [rate; 4],
            count: 1,
            h,
        }
    }

    fn push(&mut self, rate: State, h: f64) {
        if self.h == h {
            self.rates.rotate_right(1);
            self.rates[0] = rate;
            self.count = (self.count + 1).min(4);
        } else {
            *self = Self::new(rate, h);
        }
    }

    fn advance(&self, medium: &Solver<'_>, y: State) -> Result<Trial, Stop> {
        let h = self.h;
        let [a, b, c, d] = self.rates;
        if self.count < 4 {
            // Classical RK4 startup. Replacing the final stage by the true
            // endpoint slope gives a third-order companion for error control.
            let k2 = y.add(a, h / 2.).rate(medium)?.0;
            let k3 = y.add(k2, h / 2.).rate(medium)?.0;
            let k4 = y.add(k3, h).rate(medium)?.0;
            let end = y
                .add(a, h / 6.)
                .add(k2, h / 3.)
                .add(k3, h / 3.)
                .add(k4, h / 6.);
            let (rate, residual) = end.rate(medium)?;
            Ok(Trial {
                end,
                rate,
                residual,
                error: k4.difference(rate) * h / 6.,
            })
        } else {
            // Adams–Bashforth predictor and three-step Adams–Moulton
            // corrector. Evaluate the accepted slope at the corrected state.
            let u = h / 24.;
            let pred = y
                .add(a, 55. * u)
                .add(b, -59. * u)
                .add(c, 37. * u)
                .add(d, -9. * u);
            let next = pred.rate(medium)?.0;
            let end = y
                .add(next, 9. * u)
                .add(a, 19. * u)
                .add(b, -5. * u)
                .add(c, u);
            let (rate, residual) = end.rate(medium)?;
            // Milne's estimate from the two local truncation constants.
            Ok(Trial {
                end,
                rate,
                residual,
                error: pred.difference(end) * (19. / 270.),
            })
        }
    }
}

/// Cubic Hermite extension in group distance. This also localizes the
/// turning point when no path coordinates are requested by the caller.
struct Segment {
    a: State,
    b: State,
    first: State,
    last: State,
    h: f64,
}

impl Segment {
    fn at(&self, t: f64) -> State {
        let u = 1. - t;
        self.a
            .add(self.b.add(self.a, -1.), t * t * (1. + 2. * u))
            .add(self.first, self.h * t * u * u)
            .add(self.last, -self.h * t * t * u)
    }

    fn direction(&self, t: f64) -> Vec3 {
        let u = 1. - t;
        (self.b.r - self.a.r) * (6. * t * u / self.h)
            + self.first.r * (u * (1. - 3. * t))
            + self.last.r * (t * (1. - 3. * u))
    }

    fn first_crossing(&self, mut hi: f64, passed: impl Fn(State, f64) -> bool) -> f64 {
        let mut lo = 0.;
        for _ in 0..38 {
            let t = 0.5 * (lo + hi);
            if passed(self.at(t), t) {
                hi = t;
            } else {
                lo = t;
            }
        }
        hi
    }

    fn finish(&self, ctx: &Context<'_>, ceiling: f64) -> (f64, Option<Stop>, Option<f64>) {
        let apex = (self.a.r.dot(self.first.r) > 0. && self.b.r.dot(self.last.r) <= 0.)
            .then(|| self.first_crossing(1., |y, t| y.r.dot(self.direction(t)) <= 0.));
        let mut t = 1.;
        let mut stop = None;
        // A turning point can lie above the model even if both samples
        // lie inside it. The first boundary encountered ends this leg.
        if self.b.r.norm() >= ceiling || apex.is_some_and(|u| self.at(u).r.norm() >= ceiling) {
            t = self.first_crossing(apex.unwrap_or(1.), |y, _| y.r.norm() >= ceiling);
            stop = Some(Stop::Escape);
        } else if self.b.r.norm() <= EARTH {
            t = self.first_crossing(1., |y, _| y.r.norm() <= EARTH);
            stop = Some(Stop::Ground);
        }
        let max = ctx.settings.max_km;
        if self.b.surface >= max {
            let limit = self.first_crossing(1., |y, _| y.surface >= max);
            if limit < t {
                t = limit;
                stop = Some(Stop::Limit);
            }
        }
        (t, stop, apex)
    }
    fn record(
        &self,
        leg: &mut Leg,
        ctx: &Context<'_>,
        ceiling: f64,
        event: (f64, Option<Stop>, Option<f64>),
    ) -> Option<Stop> {
        let (t, stop, apex) = event;
        if let Some(u) = apex.filter(|&u| u < t) {
            let turn = self.at(u).r;
            if turn.norm() > leg.apex.norm() {
                leg.apex = turn;
            }
            if ctx.settings.paths {
                leg.path.push(turn);
            }
        }
        let y = if stop.is_none() { self.b } else { self.at(t) };
        leg.end = match stop {
            Some(Stop::Ground) => y.r.unit() * EARTH,
            Some(Stop::Escape) => y.r.unit() * ceiling,
            _ => y.r,
        };
        let v = self.direction(t);
        if v.norm() > 1e-14 {
            leg.direction = v.unit();
        } else if stop == Some(Stop::Ground) {
            return Some(Stop::Numerical);
        }
        leg.range_km = y.surface;
        leg.group_km += self.h * t;
        leg.length_km = y.length;
        leg.phase_km = y.phase;
        leg.absorption_db = y.loss.is_finite().then_some(y.loss.max(0.));
        leg.steps += 1;
        if leg.end.norm() > leg.apex.norm() {
            leg.apex = leg.end;
        }
        if ctx.settings.paths {
            leg.path.push(leg.end);
        }
        stop
    }
}

fn integrate(ctx: &Context<'_>, leg: &mut Leg, mode: Mode) -> Result<Stop, Stop> {
    let settings = ctx.settings;
    let ceiling = EARTH + ctx.env.top_km();
    if ctx.control.cancelled() {
        return Ok(Stop::Cancelled);
    }
    if leg.end.norm() >= ceiling {
        return Ok(Stop::Escape);
    }
    let medium = Solver::new(ctx, leg.end, leg.direction, mode);
    let mut y = State {
        r: leg.end,
        p: medium.momentum(leg.end, leg.direction)?,
        ..Default::default()
    };
    let (initial, mut residual) = y.rate(&medium)?;
    let max_step = |r: Vec3| {
        // Bound probe spacing around thin E layers even in smooth air.
        let alt = r.norm() - EARTH;
        settings.step_km.min(if (60.0..=140.0).contains(&alt) {
            2.
        } else {
            25.
        })
    };
    let tol = settings.tolerance;
    let mut history = History::new(initial, max_step(y.r));
    const MIN_STEP: f64 = 1e-5;
    for _ in 0..1_000_000 {
        if ctx.control.cancelled() {
            return Ok(Stop::Cancelled);
        }
        let h = history.h;
        let trial = history.advance(&medium, y);
        let (next, error) = match trial {
            Ok(q) => {
                let error = q.error.max((q.residual - residual).abs() / 15.);
                (q, error)
            }
            Err(Stop::Numerical) if h > MIN_STEP => {
                history = History::new(history.rates[0], (0.25 * h).max(MIN_STEP));
                continue;
            }
            Err(reason) => return Err(reason),
        };
        if !error.is_finite() || error > tol {
            if h <= MIN_STEP {
                return Err(Stop::Numerical);
            }
            history = History::new(history.rates[0], (0.5 * h).max(MIN_STEP));
            continue;
        }
        let segment = Segment {
            a: y,
            b: next.end,
            first: history.rates[0],
            last: next.rate,
            h,
        };
        let event = segment.finish(ctx, ceiling);
        let trial = if event.1.is_some() {
            let mut end = segment.at(event.0);
            match event.1 {
                Some(Stop::Ground) => end.r = end.r.unit() * EARTH,
                Some(Stop::Escape) => end.r = end.r.unit() * ceiling,
                _ => (),
            }
            match end.rate(&medium) {
                Ok((_, r)) => r,
                Err(Stop::Numerical) => f64::NAN,
                Err(stop) => return Err(stop),
            }
        } else {
            next.residual
        };
        if crate::numerical::retry_residual(residual, trial, tol, h > MIN_STEP)? {
            history = History::new(history.rates[0], (0.5 * h).max(MIN_STEP));
            continue;
        }
        if let Some(stop) = segment.record(leg, ctx, ceiling, event) {
            return Ok(stop);
        }
        if leg.group_km > 200_000. {
            return Ok(Stop::Limit);
        }
        y = next.end;
        residual = next.residual;
        let grow = history.count == 4 && error < tol / 64.;
        history.push(next.rate, max_step(y.r).min(if grow { h * 2. } else { h }));
    }
    Ok(Stop::Limit)
}

pub(crate) fn leg(ctx: &Context<'_>, start: Vec3, direction: Vec3, mode: Mode) -> Leg {
    let mut out = Leg {
        end: start,
        direction,
        apex: start,
        approximate: mode != Mode::Scalar && ctx.settings.geometry != Geometry::Volume,
        ..Default::default()
    };
    if ctx.settings.paths {
        out.path.push(start);
    }
    out.stop = integrate(ctx, &mut out, mode).unwrap_or_else(|reason| reason);
    out
}

#[cfg(test)]
mod tests;
