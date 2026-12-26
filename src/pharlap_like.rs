//! Method K implements PHaRLAP-like ray tracing on a spherical Earth.
//! It adapts the Rust port of PHaRLAP 4.7.4 to native provider samples,
//! one-leg storage and shared reflection.
//! The public interface uses km, MHz, electrons per cubic metre and tesla.
use crate::*;
mod section;
mod step;
mod volume;
use step::step;

pub(crate) const KX: f64 = 8.06163849431291e-11;
pub(crate) const KY: f64 = 27992.492071667;
const DX: f64 = 0.02;

pub(crate) fn leg(ctx: &Context<'_>, start: Vec3, direction: Vec3, mode: Mode) -> Leg {
    if ctx.settings.geometry == Geometry::Volume {
        volume::leg(ctx, start, direction, mode)
    } else if ctx.env.stratified() && !ctx.settings.paths && !ctx.control.cancelled() {
        // The shared table rotates geometry. Ground and station losses are
        // evaluated at the actual geographic sites by the flight engine.
        crate::fast::symmetric(ctx, start, direction).unwrap_or_else(|stop| Leg {
            stop,
            ..Default::default()
        })
    } else {
        section::leg(ctx, start, direction)
    }
}
pub(crate) fn canonical(ctx: &Context<'_>, start: Vec3, direction: Vec3) -> Leg {
    section::leg(ctx, start, direction)
}

#[inline]
fn bounded(ctx: &Context<'_>, p: Vec3) -> Vec3 {
    let r = p.norm();
    let top = EARTH + ctx.env.top_km();
    if r < EARTH {
        p * ((EARTH + 1e-9) / r)
    } else if r > top {
        p * ((top - 1e-9) / r)
    } else {
        p
    }
}
#[inline]
fn loss(ctx: &Context<'_>, p: Vec3) -> Result<Option<f64>, Stop> {
    match ctx.env.collision_hz(bounded(ctx, p)) {
        Some(nu) if !nu.is_finite() || nu < 0. => Err(Stop::Missing),
        rate => Ok(rate),
    }
}
#[inline]
fn validate<const N: usize>(samples: [f64; N]) -> Result<[f64; N], Stop> {
    if samples.iter().all(|v| v.is_finite() && *v >= 0.) {
        Ok(samples)
    } else {
        Err(Stop::Missing)
    }
}
#[inline]
fn vertical(ctx: &Context<'_>, up: Vec3, height: f64) -> Result<(f64, f64), Stop> {
    if !up.finite() || !height.is_finite() {
        return Err(Stop::Numerical);
    }
    let top = ctx.env.top_km();
    let h = height.clamp(0., top);
    let scale = KX / (ctx.settings.mhz * ctx.settings.mhz);
    let (n, d) = match ctx.env.device_density() {
        Some(DensitySource::Chapman(layer)) => {
            let z = (h - layer.hm_km) / layer.scale_km;
            let b = (-z).exp();
            if b > 1600. {
                return Ok((0., 0.));
            }
            let ne = 1.24e10 * layer.fo_mhz.powi(2) * (0.5 * (1. - z - b)).exp();
            (ne, ne * (b - 1.) / (2. * layer.scale_km))
        }
        Some(DensitySource::Grid(grid)) => grid.radial_derivative(up, h),
        Some(DensitySource::Section { .. } | DensitySource::ScaledGrid { .. }) | None => {
            let z = [h, (h - DX).max(0.), (h + DX).min(top)];
            let mut values = [0.; 3];
            ctx.env.ne_column(up, &z, &mut values);
            let [n, lo, hi] = validate(values)?;
            (n, (hi - lo) / (z[2] - z[1]))
        }
    };
    if n < 0. || !n.is_finite() || !d.is_finite() {
        return Err(Stop::Missing);
    }
    Ok((n * scale, d * scale))
}

#[inline]
fn density(ctx: &Context<'_>, p: Vec3) -> Result<(f64, Vec3), Stop> {
    let r = p.norm();
    if !r.is_finite() || r <= 0. {
        return Err(Stop::Numerical);
    }
    let up = p / r;
    let h = (r - EARTH).clamp(0., ctx.env.top_km());
    if ctx.env.stratified() {
        let (x, dx) = vertical(ctx, up, h)?;
        return Ok((x, up * dx));
    }
    let k = KX / (ctx.settings.mhz * ctx.settings.mhz);
    if let Some(DensitySource::Grid(grid)) = ctx.env.device_density() {
        if up.0 * up.0 + up.1 * up.1 > 1e-12 {
            let (n, d) = grid.spatial_derivative(up, h);
            if n < 0. || !n.is_finite() || !d.finite() {
                return Err(Stop::Missing);
            }
            return Ok((k * n, d * k));
        }
    }
    let p = up * (EARTH + h);
    let x = Vec3(DX, 0., 0.);
    let y = Vec3(0., DX, 0.);
    let z = Vec3(0., 0., DX);
    let probes = [p, p + x, p - x, p + y, p - y, p + z, p - z].map(|v| bounded(ctx, v));
    let mut samples = [0.; 7];
    ctx.env.ne_batch(&probes, &mut samples);
    let [n, a, b, c, d, e, f] = validate(samples)?;
    Ok((n * k, Vec3(a - b, c - d, e - f) * (0.5 * k / DX)))
}
