//! Adaptive scalar (C), magnetoionic (D), and dynamic ray-tube (E)
//! solvers. All three advance a single leg in Earth-centred coordinates.
//! A zero-length column array removes the beam equations at compile time.
use crate::*;
mod integrator;
mod plasma;
use integrator::State;

// Embedded integrators can miss the same thin layer in both estimates.
// Bound drift before committing a step. At the minimum step, only the
// absolute dispersion bound is mandatory. Never accept a non-finite state.
pub(crate) fn retry_residual(
    previous: f64,
    current: f64,
    tol: f64,
    can_retry: bool,
) -> Result<bool, Stop> {
    let bound = (1000. * tol).clamp(1e-5, 0.01);
    let invalid = !current.is_finite() || current.abs() > bound;
    if can_retry && (invalid || (current - previous).abs() > bound * 0.01) {
        Ok(true)
    } else if invalid {
        Err(Stop::Numerical)
    } else {
        Ok(false)
    }
}

const DX: f64 = 0.02; // km, centred spatial derivative probes
const EX: Vec3 = Vec3(1., 0., 0.);
const EY: Vec3 = Vec3(0., 1., 0.);
const EZ: Vec3 = Vec3(0., 0., 1.);

#[derive(Clone, Copy, Debug, Default)]
struct Column {
    dr: Vec3,
    dp: Vec3,
}

/// Landing displacements and reflected direction derivatives, both with
/// respect to the two original angular coordinates. None denotes a lost
/// tube (e.g. grazing incidence), distinct from an initial point source.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tube(Option<[Column; 2]>);

pub(crate) struct Solver<'a> {
    env: &'a dyn Medium,
    mhz: f64,
    stratified: bool,
    dipole: bool,
    ceiling: f64,
    mode: Mode,
    plane: Option<Vec3>,
    plane_j: [Vec3; 2],
}

impl<'a> Solver<'a> {
    /// The real cold-plasma Hamiltonian is independent of the integrator.
    pub(crate) fn new(ctx: &'a Context<'_>, start: Vec3, direction: Vec3, mode: Mode) -> Self {
        let normal = start.cross(direction);
        let plane = (ctx.settings.geometry != Geometry::Volume).then(|| {
            if normal.norm() > 1e-8 {
                normal.unit()
            } else {
                Geo::from_ecef(start).ned().1
            }
        });
        Self {
            env: ctx.env,
            mhz: ctx.settings.mhz,
            stratified: ctx.env.stratified(),
            dipole: mode != Mode::Scalar && ctx.env.uses_default_dipole(),
            mode,
            ceiling: EARTH + ctx.env.top_km(),
            plane,
            plane_j: [Vec3::default(); 2],
        }
    }

    pub(crate) fn momentum(&self, r: Vec3, direction: Vec3) -> Result<Vec3, Stop> {
        self.initial_p(r, direction, self.density(r, &[])?.x)
    }

    /// Position, normalized wave vector and loss derivatives per km of
    /// group path, plus the dispersion residual. NaN loss requests the
    /// engine's empirical absorption estimate for the whole leg.
    pub(crate) fn rates(&self, r: Vec3, p: Vec3) -> Result<(Vec3, Vec3, f64, f64), Stop> {
        let density = self.density(r, &[])?;
        let flow = self.flow(r, p, density.x, density.grad)?;
        Ok((flow.v, flow.a, flow.loss, flow.residual))
    }

    fn project(&self, v: Vec3) -> Vec3 {
        self.plane.map_or(v, |n| v - n * n.dot(v))
    }

    // RK stages and finite differences can extend across the terminal
    // sphere. Continue the boundary sample only for those probes. Interior
    // holes remain missing and accepted trajectories terminate at the sphere.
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

    fn rhs<const N: usize>(&self, y: State<N>) -> Result<(State<N>, f64), Stop> {
        self.derivatives(y, self.density(y.r, &y.columns)?)
    }

    fn derivatives<const N: usize>(
        &self,
        y: State<N>,
        density: plasma::Density<N>,
    ) -> Result<(State<N>, f64), Stop> {
        let grad = density.grad;
        let f = self.flow(y.r, y.p, density.x, grad)?;
        let mut d = State {
            r: f.v,
            p: f.a,
            length: f.v.norm(),
            phase: f.v.dot(y.p),
            range: EARTH * y.r.cross(f.v).norm() / y.r.dot(y.r),
            loss: f.loss,
            ..State::zero()
        };
        // E differentiates the scalar equations, not the final endpoint.
        // For a fan of constrained sections, also differentiate the
        // launch-dependent projection; holding the plane fixed would
        // suppress the cross-beam angular response.
        for (i, col) in y.columns.into_iter().enumerate() {
            let mut h = density.curvature[i];
            if let Some(n) = self.plane {
                if !self.stratified {
                    let dn = self.plane_j[i];
                    h = self.project(h) - dn * n.dot(grad) - n * dn.dot(grad);
                }
            }
            d.columns[i] = Column {
                dr: col.dp,
                dp: h * (-0.5),
            };
        }
        Ok((d, f.residual))
    }

    fn landing<const N: usize>(&self, leg: &mut Leg, y: State<N>, f: plasma::Flow) {
        if N == 0 {
            return;
        }
        let up = y.r.unit();
        let incidence = up.dot(f.v);
        if incidence.abs() < 1e-8 {
            leg.tube = Some(Tube(None));
            leg.approximate = true;
            return;
        }
        let e = leg.direction;
        let columns = std::array::from_fn(|i| {
            let col = y.columns[i];
            // Variations at equal group range must first be shifted to
            // the same *surface*. Differentiate the specular bounce,
            // including the change of local surface normal.
            let dt = -up.dot(col.dr) / incidence;
            let dr = col.dr + f.v * dt;
            let dp = col.dp + f.a * dt;
            let de = (dp - e * e.dot(dp)) / y.p.norm();
            let dn = dr / EARTH;
            let reflected = de - 2. * (dn * e.dot(up) + up * (e.dot(dn) + de.dot(up)));
            Column { dr, dp: reflected }
        });
        let effective = columns[0].dr.cross(columns[1].dr).dot(e).abs().sqrt();
        // Geometrical optics diverges exactly at a fold. Leave distance
        // absent there so the budget can use ordinary spreading instead.
        if effective.is_finite() && effective > 1e-4 {
            leg.spreading_km = Some(effective);
        } else {
            leg.approximate = true;
        }
        leg.tube = Some(Tube(Some(columns)));
    }

    fn integrate<const N: usize>(
        &self,
        ctx: &Context<'_>,
        leg: &mut Leg,
        columns: [Column; N],
    ) -> Result<Stop, Stop> {
        let s = ctx.settings;
        // A loose local tolerance can miss the lower of two turns in a
        // thin E layer, changing a shallow first return by thousands of km.
        let tolerance = if !self.stratified
            && s.geometry == Geometry::Volume
            && leg.end.unit().dot(leg.direction).abs() < 0.15
        {
            s.tolerance.min(1e-8)
        } else {
            s.tolerance
        };
        let density = self.density(leg.end, &columns)?;
        let p = self.initial_p(leg.end, leg.direction, density.x)?;
        let mut y = State {
            r: leg.end,
            p,
            columns,
            ..State::zero()
        };
        let (mut d, mut residual) = self.derivatives(y, density)?;
        if N != 0 {
            // Initial scalar momentum is the launch unit vector scaled by
            // local refractive index, including any variation across a bounce.
            // Only dr/dσ depends on the initial dp. No second sampling
            // of the launch point or its Hessian is needed.
            let index = p.norm();
            for (j, dj) in y.columns.iter_mut().zip(&mut d.columns) {
                j.dp = j.dp * index + leg.direction * (d.p.dot(j.dr) / index);
                dj.dr = j.dp;
            }
        }
        // In a radial scalar medium a horizontal launch at ground has
        // exactly enough angular momentum to touch the surface at the
        // next minimum. Roundoff can leave both step ends above ground.
        let tangent_launch = self.stratified
            && self.mode == Mode::Scalar
            && (leg.end.norm() - EARTH).abs() < 1e-8
            && leg.end.dot(leg.direction).abs() < 1e-9;
        let mut h = s.step_km;
        let mut group = 0.;
        const H_MIN: f64 = 1e-5;
        for _ in 0..1_000_000 {
            if ctx.control.cancelled() {
                return Ok(Stop::Cancelled);
            }
            let altitude = y.r.norm() - EARTH;
            // Limit the distance between probes through the E region.
            // Even an embedded pair cannot see a thin layer between stages.
            let max_h = if (65.0..=140.0).contains(&altitude) {
                2.
            } else {
                25.
            };
            h = h.min(s.step_km).min(max_h);
            let step = match self.step(y, d, h) {
                Ok(step) => step,
                Err(Stop::Numerical) if h > H_MIN => {
                    h = (h * 0.25).max(H_MIN);
                    continue;
                }
                Err(e) => return Err(e),
            };
            let error = step.error.max((step.residual - residual).abs() / 15.);
            let factor = (0.9 * (tolerance / error).powf(0.2)).clamp(0.2, 4.);
            let next_h = (h * factor).max(H_MIN);
            if error > tolerance {
                if h <= H_MIN {
                    return Err(Stop::Numerical);
                }
                h = next_h;
                continue;
            }
            let mut fraction = 1.;
            let mut stop = None;
            if step.end.r.norm() <= EARTH {
                fraction = step.event(1., |q| q.r.norm() <= EARTH);
                stop = Some(Stop::Ground);
            } else if step.end.r.norm() >= self.ceiling {
                fraction = step.event(1., |q| q.r.norm() >= self.ceiling);
                stop = Some(Stop::Escape);
            }
            if tangent_launch
                && stop.is_none()
                && y.r.dot(d.r) < -1e-9
                && step.end.r.dot(step.next.r) >= 0.
                && step.end.r.norm() < EARTH + 1.
            {
                let t = step.event(1., |q| q.r.dot(q.p) >= 0.);
                if step.at(t).r.norm() <= EARTH + (100. * s.tolerance * EARTH).clamp(1e-5, 0.1) {
                    fraction = t;
                    stop = Some(Stop::Ground);
                }
            }
            if step.end.range >= s.max_km {
                let limit = step.event(1., |q| q.range >= s.max_km);
                if limit < fraction {
                    fraction = limit;
                    stop = Some(Stop::Limit)
                }
            }
            let mut end = if stop.is_some() {
                step.at(fraction)
            } else {
                step.end
            };
            let terminal = if let Some(reason) = stop {
                match reason {
                    Stop::Ground => end.r = end.r.unit() * EARTH,
                    Stop::Escape => end.r = end.r.unit() * self.ceiling,
                    _ => (),
                }
                let density = self.density(end.r, &[])?;
                match self.flow(end.r, end.p, density.x, density.grad) {
                    Ok(flow) if flow.v.norm() > 1e-14 => Some(flow),
                    Ok(_) | Err(Stop::Numerical) if h > H_MIN => {
                        h = (h * 0.5).max(H_MIN);
                        continue;
                    }
                    Ok(_) => return Err(Stop::Numerical),
                    Err(reason) => return Err(reason),
                }
            } else {
                None
            };
            let trial = terminal.map_or(step.residual, |flow| flow.residual);
            if retry_residual(residual, trial, tolerance, h > H_MIN)? {
                h = (h * 0.5).max(H_MIN);
                continue;
            }
            if y.r.dot(d.r) > 0. && step.end.r.dot(step.next.r) <= 0. {
                let turn = step.event(1., |q| {
                    let velocity = self.turn_direction(q.r, q.p).unwrap_or(q.p);
                    q.r.dot(velocity) <= 0.
                });
                if turn < fraction {
                    let apex = step.at(turn).r;
                    if apex.norm() > leg.apex.norm() {
                        leg.apex = apex
                    }
                    if s.paths {
                        leg.path.push(apex)
                    }
                }
            }
            if let (Some(reason), Some(flow)) = (stop, terminal) {
                leg.direction = flow.v.unit();
                if reason == Stop::Ground {
                    self.landing(leg, end, flow)
                }
            } else if step.next.r.norm() > 1e-14 {
                leg.direction = step.next.r.unit();
            }
            group += fraction * h;
            leg.steps += 1;
            leg.group_km = group;
            leg.length_km = end.length;
            leg.phase_km = end.phase;
            leg.range_km = end.range;
            leg.absorption_db = end.loss.is_finite().then_some(end.loss.max(0.));
            leg.end = end.r;
            if leg.end.norm() > leg.apex.norm() {
                leg.apex = leg.end
            }
            if s.paths {
                leg.path.push(leg.end)
            }
            if let Some(reason) = stop {
                return Ok(reason);
            }
            if group > 200_000. {
                return Ok(Stop::Limit);
            }
            y = end;
            d = step.next;
            residual = step.residual;
            h = next_h;
        }
        Ok(Stop::Limit)
    }
}

fn run<const N: usize>(
    ctx: &Context<'_>,
    start: Vec3,
    direction: Vec3,
    mode: Mode,
    columns: [Column; N],
) -> Leg {
    let normal = start.cross(direction);
    let regular = normal.norm() > 1e-8;
    let mut solver = Solver::new(ctx, start, direction, mode);
    if solver.plane.is_some() && regular {
        for (i, j) in columns.iter().enumerate() {
            let delta = j.dr.cross(direction) + start.cross(j.dp);
            solver.plane_j[i] = solver.project(delta) / normal.norm();
        }
    }
    let mut out = Leg {
        end: start,
        apex: start,
        direction,
        approximate: solver.plane.is_some()
            && (mode != Mode::Scalar || (!regular && !solver.stratified)),
        ..Default::default()
    };
    if ctx.settings.paths {
        out.path.push(start)
    }
    out.stop = solver
        .integrate(ctx, &mut out, columns)
        .unwrap_or_else(|reason| reason);
    out
}

pub(crate) fn leg(ctx: &Context<'_>, start: Vec3, direction: Vec3, mode: Mode) -> Leg {
    run(ctx, start, direction, mode, [])
}

pub(crate) fn tube_leg(
    ctx: &Context<'_>,
    start: Vec3,
    direction: Vec3,
    prev_tube: Option<Tube>,
) -> Leg {
    let columns = match prev_tube {
        Some(Tube(Some(cols))) => cols,
        Some(Tube(None)) => {
            let mut out = leg(ctx, start, direction, Mode::Scalar);
            out.tube = Some(Tube(None));
            out.approximate = true;
            return out;
        }
        None => {
            let normal = start.cross(direction);
            let n = if normal.norm() > 1e-8 {
                normal.unit()
            } else {
                Geo::from_ecef(start).ned().1
            };
            [n.cross(direction), n].map(|dp| Column {
                dr: Vec3::default(),
                dp,
            })
        }
    };
    run(ctx, start, direction, Mode::Scalar, columns)
}

#[cfg(test)]
mod tests;
