//! Joined local QP arcs, fitted in reciprocal radius. A displaced local
//! center makes the radial gradient parallel to the sampled gradient.
use super::*;

struct Shell {
    x: Vec3,
    up: Vec3,
    side: Vec3,
    r: f64,
    tang: f64,
    radial: f64,
    a: f64,
    b: f64,
}
impl Shell {
    // q=(r/r0)^2 n² - p_t0² = a u² + 2 b u + p_r0², u=r-r0.
    // ds/dt=r/r0 gives du/dt=±sqrt(q) and d²u/dt²=a u + b.
    // Evaluate analytic continuation through a simple turn. Half-angle
    // forms avoid cancellation when curvature approaches zero.
    fn radial_state(&self, t: f64) -> (f64, f64) {
        let a = self.a;
        // Steps are limited to |a| t² <= 1/4. The sine/sinh and
        // versine series therefore share one polynomial in the signed
        // argument a t². First omitted term is below 5e-20.
        let u = a * t * t;
        let v = t
            * (1.
                + u * (1. / 6.
                    + u * (1. / 120.
                        + u * (1. / 5040.
                            + u * (1. / 362880.
                                + u * (1. / 39916800.
                                    + u * (1. / 6227020800. + u / 1307674368000.)))))));
        let w = t
            * t
            * (0.5
                + u * (1. / 24.
                    + u * (1. / 720.
                        + u * (1. / 40320.
                            + u * (1. / 3628800.
                                + u * (1. / 479001600.
                                    + u * (1. / 87178291200. + u / 20922789888000.)))))));
        (
            self.radial * v + self.b * w,
            self.radial * (1. + a * w) + self.b * v,
        )
    }
    fn at(&self, t: f64) -> (Vec3, Vec3, f64) {
        let (u, vel) = self.radial_state(t);
        let phi = self.tang
            * t
            * GAUSS
                .iter()
                .map(|&(s, w)| w / (self.r + self.radial_state(t * s).0))
                .sum::<f64>();
        let (s, c) = phi.sin_cos();
        let r = self.r + u;
        let x = self.x + self.up * (u - r * s * s / (1. + c)) + self.side * (r * s);
        let k = (self.up * (c * vel - s * self.tang) + self.side * (s * vel + c * self.tang))
            * (self.r / r);
        (x, k, r / self.r)
    }
}

pub(super) fn trace(c: &Context<'_>, x: Vec3, d: Vec3) -> ResultLeg {
    let mut l = initial(c, x, d);
    let plane = x.unit().cross(tangent(x.unit(), d)).unit();
    let mut level = index(c, x)?;
    let mut momentum = d * level.sqrt();
    let stratified = c.env.stratified();
    let top = c.env.top_km();
    if !momentum.finite() {
        return Err(Stop::Numerical);
    }
    loop {
        if c.control.cancelled() {
            return Err(Stop::Cancelled);
        }
        let x = l.end;
        let r = x.norm();
        let h = r - EARTH;
        let vertical = x.unit();

        let dh = if (85.0..145.).contains(&h) { 0.6 } else { 2.0 };
        let sample = |q: Vec3| -> Result<f64, Stop> {
            let norm = q.norm();
            if (EARTH..=EARTH + top).contains(&norm) {
                index(c, q)
            } else {
                index(c, q.unit() * norm.clamp(EARTH, EARTH + top))
            }
        };
        let mut up = vertical;
        let (below, above) = if !stratified && h > dh && h < top - dh {
            let along = plane.cross(vertical).unit();
            let across = vertical.cross(along);
            let mut pts = [Vec3::default(); 6];
            let mut samples = [0.; 6];
            for (i, axis) in [vertical, along, across].into_iter().enumerate() {
                pts[2 * i] = x - axis * dh;
                pts[2 * i + 1] = x + axis * dh;
            }
            let count = if c.settings.geometry == Geometry::Volume {
                6
            } else {
                4
            };
            c.env.ne_batch(&pts[..count], &mut samples[..count]);
            for n in &mut samples[..count] {
                *n = from_density(c, *n)?
            }
            let derivative = |i: usize| (samples[2 * i + 1] - samples[2 * i]) / (2. * dh);
            let dz = derivative(0);
            let horiz = along * derivative(1) + across * derivative(2);
            if horiz.norm() > 1e-11 {
                if horiz.norm() > dz.abs() * 0.5 {
                    return Err(Stop::Numerical);
                }
                up = (vertical + horiz / dz).unit();
                (sample(x - up * dh)?, sample(x + up * dh)?)
            } else {
                (samples[0], samples[1])
            }
        } else {
            (sample(x - up * dh)?, sample(x + up * dh)?)
        };
        let below = below * (1. - dh / r).powi(2);
        let above = above * (1. + dh / r).powi(2);
        let a = (above + below - 2. * level) / (2. * dh * dh);
        let b = (above - below) / (4. * dh);
        let side = tangent(up, momentum);
        let sh = Shell {
            x,
            up,
            side,
            r,
            tang: momentum.dot(side),
            radial: momentum.dot(up),
            a,
            b,
        };
        let max_dh = if (85.0..145.).contains(&h) { 1.0 } else { 5. };
        let mut dt = c
            .settings
            .step_km
            .min(40.)
            .min(max_dh / sh.radial.abs().max(0.02));
        // Prevent crossing a narrow layer or a shallow near-critical
        // extremum in one extrapolation.
        dt = dt.min(0.5 / a.abs().sqrt().max(1e-12));
        let (endpoint, n2) = loop {
            let (mid, k, _) = sh.at(0.5 * dt);
            if mid.finite() && k.finite() && (sample(mid)? - k.dot(k)).abs() <= 3e-4 {
                let end = sh.at(dt);
                if end.0.finite() && end.1.finite() {
                    let n2 = sample(end.0)?;
                    if (n2 - end.1.dot(end.1)).abs() <= 3e-4 {
                        break (end, n2);
                    }
                }
            }
            dt *= 0.5;
            if dt < 0.01 {
                return Err(Stop::Numerical);
            }
        };
        if append(c, &mut l, dt, endpoint, |t| sh.at(t))? {
            return Ok(l);
        }
        level = n2;
        if n2 <= 0. {
            return Err(Stop::Numerical);
        }
        // Match phase along the join surface. Rescaling the full vector
        // would bleed angular momentum at density-gradient discontinuities.
        let radial = (l.end - x + up * r).unit();
        let outgoing = endpoint.1;
        let normal = radial.dot(outgoing);
        let transverse = outgoing - radial * normal;
        let kr2 = n2 - transverse.dot(transverse);
        momentum = if kr2 >= 0. {
            transverse + radial * kr2.sqrt().copysign(normal)
        } else {
            // Only close to a local turn can the fitted index lie on
            // the wrong side of the turning condition.
            l.direction * n2.sqrt()
        };
    }
}
