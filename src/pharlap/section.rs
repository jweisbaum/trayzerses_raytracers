//! Coleman section equations adapted from the dashboard's Rust PHaRLAP
//! 4.7.4 raytrace2d::hasel_rhs_2d. Group distance is the independent
//! variable. Arc length and height use the engine's common reference sphere.
//! Each Sweep bearing is an independent section through the actual medium.

use super::{loss, step, vertical};
use crate::{Context, Leg, Stop, Vec3, EARTH};

// Height, radial momentum Q, ground arc, geometry, phase and absorption.
// The range coordinate here is EARTH * theta, in km.
type State = [f64; 6];

struct Plane {
    start: Vec3,
    along: Vec3,
    // In a radial medium r * sqrt(mu² - Q²) is conserved. Evaluating it
    // once avoids subtracting two nearly equal numbers near the vertical.
    impact: Option<f64>,
    omega: f64,
}

impl Plane {
    fn up(&self, arc: f64) -> Vec3 {
        let (s, c) = (arc / EARTH).sin_cos();
        self.start * c + self.along * s
    }

    fn point(&self, y: &State) -> Vec3 {
        self.up(y[2]) * (EARTH + y[0])
    }

    // PHaRLAP's imaginary scalar index. Rationalize the small imaginary
    // part for weak collisions to avoid cancellation of the leading digits.
    fn attenuate(&self, x: f64, mu: f64, nu: f64) -> f64 {
        let z = nu / self.omega;
        let u = x / (1. + z * z);
        let re = 1. - u;
        let im = z * u;
        let modulus = (re * re + im * im).sqrt();
        let imag = if re >= 0. && im > 0. {
            im / (2. * (modulus + re)).sqrt()
        } else {
            (0.5 * (modulus - re)).sqrt()
        };
        imag * mu * (self.omega * 2.8973007866927692e-5)
    }

    #[inline]
    fn rate(&self, ctx: &Context<'_>, y: &State, empirical: &mut bool) -> Result<State, Stop> {
        let [height, q, arc, ..] = *y;
        let up = if self.impact.is_some() {
            self.start
        } else {
            self.up(arc)
        };
        let (x, dx) = vertical(ctx, up, height)?;
        let mu2 = (1. - x).max(0.);
        let mu = mu2.sqrt();
        let r = EARTH + height;
        let b = match self.impact {
            Some(impact) => impact / r,
            None => (mu2 - q * q).abs().sqrt(),
        };
        let db = if *empirical || x == 0. {
            0.
        } else {
            match loss(ctx, up * r)? {
                Some(nu) if nu > 0. => self.attenuate(x, mu, nu),
                Some(_) => 0.,
                None => {
                    *empirical = true;
                    0.
                }
            }
        };
        Ok([q, b * b / r - 0.5 * dx, EARTH * b / r, mu, mu2, db])
    }
}

// Hermite interpolation is needed only for steps containing an apex,
// ground contact, ceiling crossing or range limit. In particular a long
// last step through air must not move a shallow landing by kilometres.
struct Interval {
    start: State,
    end: State,
    first: State,
    last: State,
    dt: f64,
}
impl Interval {
    #[inline]
    fn value(&self, i: usize, u: f64) -> f64 {
        let v = 1. - u;
        self.start[i]
            + (self.end[i] - self.start[i]) * u * u * (1. + 2. * v)
            + self.dt * u * v * (v * self.first[i] - u * self.last[i])
    }
    fn crossing(&self, i: usize, limit: f64, rising: bool, mut high: f64) -> f64 {
        let mut low = 0.;
        for _ in 0..44 {
            let mid = (high + low) * 0.5;
            if (self.value(i, mid) < limit) == rising {
                low = mid;
            } else {
                high = mid;
            }
        }
        0.5 * (high + low)
    }
    fn at(&self, u: f64) -> State {
        std::array::from_fn(|i| self.value(i, u))
    }
}

fn integrate(ctx: &Context<'_>, leg: &mut Leg) -> Result<Stop, Stop> {
    let settings = ctx.settings;
    let ceiling = ctx.env.top_km();
    let r0 = leg.end.norm();
    let h0 = (r0 - EARTH).max(0.);
    if h0 >= ceiling {
        return Ok(Stop::Escape);
    }
    let up = leg.end / r0;
    let (x, _) = vertical(ctx, up, h0)?;
    if x >= 1. {
        return Err(Stop::Unsupported);
    }
    let mu0 = (1. - x).sqrt();
    let sine = leg.direction.dot(up);
    let tangent = leg.direction - up * sine;
    let cosine = tangent.norm();
    let axial = cosine < 1e-13;
    let plane = Plane {
        start: up,
        along: if axial {
            Vec3::default()
        } else {
            tangent / cosine
        },
        impact: if axial {
            Some(0.)
        } else if ctx.env.stratified() {
            Some(r0 * mu0 * cosine)
        } else {
            None
        },
        omega: std::f64::consts::TAU * settings.mhz * 1e6,
    };
    let mut y = [h0, mu0 * sine, 0., 0., 0., 0.];
    let mut empirical = ctx.env.device_density().is_some();
    let mut h = settings.step_km;
    let mut apex = h0;
    let mut axial_length = 0.;
    // PHaRLAP weights the height, Q and angle equations. Also resolve
    // changes in attenuation when integrating an explicit collision profile.
    let weights = [1., 1., 0.02, 0., 0., 0.001];
    for _ in 0..1_000_000 {
        if ctx.control.cancelled() {
            return Ok(Stop::Cancelled);
        }
        let prev = y;
        // A large step can straddle a narrow E layer without probing it.
        let max_h = settings.step_km.min(if (60.0..=150.0).contains(&y[0]) {
            2.
        } else {
            25.
        });
        h = h.min(max_h);
        let dt = step(&mut y, &mut h, max_h, settings.tolerance, &weights, |p| {
            plane.rate(ctx, p, &mut empirical)
        })?;
        let turning = prev[1] > 0. && y[1] <= 0.;
        let mut frac = 1.;
        let mut stop = None;
        let mut height_turn = None;
        if turning || y[0] <= 0. || y[0] >= ceiling || y[2] >= settings.max_km {
            let span = Interval {
                start: prev,
                end: y,
                first: plane.rate(ctx, &prev, &mut empirical)?,
                last: plane.rate(ctx, &y, &mut empirical)?,
                dt,
            };
            let peak = if turning {
                span.crossing(1, 0., false, 1.)
            } else {
                1.
            };
            if span.value(0, peak) >= ceiling {
                frac = span.crossing(0, ceiling, true, peak);
                stop = Some(Stop::Escape);
            } else if y[0] <= 0. {
                frac = span.crossing(0, 0., false, 1.);
                stop = Some(Stop::Ground);
            }
            if y[2] >= settings.max_km {
                let limit = span.crossing(2, settings.max_km, true, 1.);
                if limit < frac {
                    frac = limit;
                    stop = Some(Stop::Limit);
                }
            }
            if turning && peak < frac {
                let top = span.at(peak);
                let point = plane.point(&top);
                height_turn = Some(top[0]);
                if top[0] > apex {
                    apex = top[0];
                    leg.apex = point;
                }
                if settings.paths {
                    leg.path.push(point);
                }
            }
            if let Some(reason) = stop {
                y = span.at(frac);
                match reason {
                    Stop::Ground => y[0] = 0.,
                    Stop::Escape => y[0] = ceiling,
                    Stop::Limit => y[2] = settings.max_km,
                    _ => unreachable!(),
                }
            }
        }
        if axial {
            // At exact vertical incidence |Q| has a cusp at the turn.
            // Integrate its geometric length exactly on each monotone arc.
            axial_length += match height_turn {
                Some(top) => 2. * top - prev[0] - y[0],
                None => (y[0] - prev[0]).abs(),
            };
        }
        leg.group_km += frac * dt;
        leg.steps += 1;
        leg.range_km = y[2];
        leg.length_km = if axial { axial_length } else { y[3] };
        leg.phase_km = y[4];
        leg.absorption_db = (!empirical).then_some(y[5].max(0.));
        if settings.paths || stop.is_some() || y[0] > apex {
            leg.end = plane.point(&y);
            if y[0] > apex {
                apex = y[0];
                leg.apex = leg.end;
            }
            if settings.paths {
                leg.path.push(leg.end);
            }
        }
        if let Some(reason) = stop {
            let (s, c) = (y[2] / EARTH).sin_cos();
            let radial = plane.start * c + plane.along * s;
            let forward = plane.along * c - plane.start * s;
            let horizontal = match plane.impact {
                Some(impact) => impact / (EARTH + y[0]),
                None => {
                    let (x, _) = vertical(ctx, radial, y[0])?;
                    ((1. - x).max(0.) - y[1] * y[1]).abs().sqrt()
                }
            };
            let velocity = radial * y[1] + forward * horizontal;
            if velocity.norm() < 1e-14 {
                return Err(Stop::Numerical);
            }
            leg.direction = velocity.unit();
            return Ok(reason);
        }
        if leg.group_km > 200_000. {
            return Ok(Stop::Limit);
        }
    }
    Ok(Stop::Limit)
}

pub(super) fn leg(ctx: &Context<'_>, start: Vec3, direction: Vec3) -> Leg {
    let mut result = Leg {
        end: start,
        direction,
        apex: start,
        ..Default::default()
    };
    if ctx.settings.paths {
        result.path.push(start);
    }
    result.stop = integrate(ctx, &mut result).unwrap_or_else(|e| e);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Chapman, Control, Geo, Geometry, Medium, Method, Settings, Tables};
    const SITE: Geo = Geo {
        lat: 68.,
        lon: 178.,
    };

    fn run(m: &dyn Medium, cfg: &Settings, el: f64) -> Leg {
        let ctx = Context {
            env: m,
            settings: cfg,
            control: &Control::default(),
            tables: &Tables::default(),
        };
        leg(&ctx, SITE.ecef(0.7), SITE.direction(88., el))
    }

    #[test]
    fn vertical_turn_and_escape_straddle_critical_frequency() {
        let medium = Chapman::default();
        let cutoff = (super::super::KX * medium.ne(SITE.ecef(medium.hm_km))).sqrt();
        let mut cfg = Settings {
            method: Method::K,
            mhz: cutoff * 0.999,
            tolerance: 1e-8,
            ..Settings::default()
        };
        let ray = run(&medium, &cfg, 90.);
        assert_eq!(ray.stop, Stop::Ground);
        assert_eq!(ray.range_km, 0.);
        assert!((ray.end - SITE.ecef(0.)).norm() < 1e-8);
        assert!(ray.direction.dot(SITE.ecef(0.).unit()) < -0.999999);
        let peak = ray.apex.norm() - EARTH;
        assert!(peak > 290. && peak < medium.hm_km);
        assert!((ray.length_km - (2. * peak - 0.7)).abs() < 1e-7);
        assert!(ray.path.contains(&ray.apex));
        assert_eq!(ray.path.last(), Some(&ray.end));
        assert!(ray.phase_km < ray.length_km && ray.length_km < ray.group_km);
        assert_eq!(ray.absorption_db, None);

        cfg.mhz = cutoff * 1.001;
        cfg.paths = false;
        let ray = run(&medium, &cfg, 90.);
        assert_eq!(ray.stop, Stop::Escape);
        assert_eq!(ray.range_km, 0.);
        assert!((ray.end.norm() - EARTH - medium.top_km()).abs() < 1e-8);
        assert!(ray.path.is_empty());
    }

    #[test]
    fn constant_index_oblique_geometry_and_absorption() {
        struct Flat;
        impl Medium for Flat {
            fn ne(&self, _: Vec3) -> f64 {
                49. / super::super::KX
            }
            fn collision_hz(&self, _: Vec3) -> Option<f64> {
                Some(10_000.)
            }
            fn stratified(&self) -> bool {
                true
            }
        }
        let mut cfg = Settings {
            method: Method::K,
            ..Settings::default()
        };
        let ray = run(&Flat, &cfg, 20.);
        assert_eq!(ray.stop, Stop::Escape);
        let length = (ray.end - SITE.ecef(0.7)).norm();
        let index = 0.75_f64.sqrt();
        assert!((ray.length_km - length).abs() < 1e-5);
        assert!((ray.phase_km - length * index).abs() < 1e-5);
        assert!((ray.group_km - length / index).abs() < 1e-5);
        let weak_loss = 0.25 * 10_000. * length * 2.8973007866927692e-5 / (2. * index);
        assert!((ray.absorption_db.unwrap() / weak_loss - 1.).abs() < 1e-6);
        cfg.geometry = Geometry::Sweep;
        let sweep = run(&Flat, &cfg, 20.);
        assert_eq!(sweep.end, ray.end);
        assert_eq!(sweep.absorption_db, ray.absorption_db);
        cfg.max_km = 40.;
        let limited = run(&Flat, &cfg, 20.);
        assert_eq!(limited.stop, Stop::Limit);
        assert!((SITE.distance(Geo::from_ecef(limited.end)) - 40.).abs() < 1e-7);
    }
}
