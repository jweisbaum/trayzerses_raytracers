//! Batched homing and launch proposals for specialist solvers.
use super::Seed;
use crate::{Control, Engine, Geo, Geometry, Hit, Launch, Method, Station, Stop, EARTH};
use std::{collections::HashMap, f64::consts::PI};

// Resolve a signal larger than the roundoff of single-precision ray endpoints.
// Both signs are required. A one-sided difference can cross a fold unnoticed.
const EL: f64 = 0.12;
const AZ: f64 = 0.25;
type Residual = [f64; 2];

fn residual(target: Geo, at: Geo, delta: f64, volume: bool) -> Residual {
    if !volume {
        return [delta, 0.];
    }
    let d = target.distance(at);
    let (s, c) = target.bearing(at).to_radians().sin_cos();
    [d * c, d * s]
}

// The columns express km per probe offset. Reject a weak derivative, a
// reversal, or left/right slope disagreement rather than regularizing a fold.
fn column(low: Residual, mid: Residual, high: Residual) -> Option<Residual> {
    let slope = [(high[0] - low[0]) * 0.5, (high[1] - low[1]) * 0.5];
    let bend = (high[0] + low[0] - 2. * mid[0]).hypot(high[1] + low[1] - 2. * mid[1]);
    let size = slope[0].hypot(slope[1]);
    (size.is_finite() && size > 0.5 && bend < 0.4 * size).then_some(slope)
}

fn correction(
    l: Launch,
    [x, y]: Residual,
    [a, c]: Residual,
    bearing: Option<Residual>,
) -> Option<Launch> {
    let (de, da) = if let Some([b, d]) = bearing {
        let det = a * d - b * c;
        // Bound both near-parallel columns and grossly different scales.
        if det.abs() <= 0.025 * (a * a + b * b + c * c + d * d) {
            return None;
        }
        ((b * y - d * x) / det, (c * x - a * y) / det)
    } else {
        (-x / a, 0.)
    };
    let radius = de.abs().max(da.abs());
    if !de.is_finite() || !da.is_finite() || !(0.01..=8.).contains(&radius) {
        return None;
    }
    // Preserve the Newton direction. Limit either component to two probes.
    let scale = (2. / radius).min(1.);
    let az = if bearing.is_some() {
        (l.az_deg + scale * da * AZ).rem_euclid(360.)
    } else {
        l.az_deg
    };
    let next = Launch::new(az, l.el_deg + scale * de * EL);
    Engine::valid_launch(next).then_some(next)
}

fn branch(h: &Hit, seed: &Seed) -> bool {
    h.hops == seed.modes.len()
        && h.history == seed.modes
        && h.legs.len() == h.hops
        && h.at.valid()
        && h.surface_km.is_finite()
        && h.surface_km > 0.
        && (h.surface_km > PI * EARTH) == (seed.arc > PI * EARTH)
        && h.legs
            .iter()
            .all(|l| l.stop == Stop::Ground && l.apex.finite())
}

pub(super) fn propose(
    engine: &Engine<'_>,
    tx: &Station,
    jobs: &[(Geo, &Seed)],
    options: super::Search,
    ctl: &Control,
) -> Vec<Option<Launch>> {
    let mut out = vec![None; jobs.len()];
    let cfg = engine.settings();
    let volume = cfg.geometry == Geometry::Volume;
    let width = if volume { 5 } else { 3 };
    if jobs.is_empty()
        || ctl.cancelled()
        || matches!(cfg.method, Method::A | Method::B | Method::G)
        || !engine.gpu.enabled(jobs.len().saturating_mul(width))
    {
        return out;
    }

    let mut unique = HashMap::new();
    let mut launches = Vec::new();
    let mut rows = Vec::new();
    let mut hops = 0;
    for (i, &(target, seed)) in jobs.iter().enumerate() {
        if ctl.cancelled() {
            return out;
        }
        let l = seed.launch;
        if !target.valid()
            || !Engine::valid_launch(l)
            || !(1..=cfg.max_hops).contains(&seed.modes.len())
            || !(0. < seed.arc && seed.arc <= cfg.max_km)
            || seed
                .initial
                .as_ref()
                .is_some_and(|h| h.launch != l || !branch(h, seed) || target.distance(h.at) < 0.1)
        {
            continue;
        }
        let probes = [
            l,
            Launch::new(l.az_deg, l.el_deg - EL),
            Launch::new(l.az_deg, l.el_deg + EL),
            Launch::new((l.az_deg - AZ).rem_euclid(360.), l.el_deg),
            Launch::new((l.az_deg + AZ).rem_euclid(360.), l.el_deg),
        ];
        if !probes[..width].iter().all(|&p| options.allows(p)) {
            continue;
        }
        let mut indices = [0; 5];
        for (dst, &p) in indices.iter_mut().zip(&probes[..width]) {
            *dst = *unique
                .entry((p.az_deg.to_bits(), p.el_deg.to_bits()))
                .or_insert_with(|| {
                    launches.push(p);
                    launches.len() - 1
                });
        }
        hops = hops.max(seed.modes.len());
        rows.push((i, indices));
    }
    if !engine.gpu.enabled(launches.len()) || ctl.cancelled() {
        return out;
    }
    let Some(fan) = engine.pilot_fan(tx, &launches, ctl, hops) else {
        return out;
    };
    if fan.len() != launches.len() || ctl.cancelled() {
        return out;
    }
    for (i, indices) in rows {
        if ctl.cancelled() {
            break;
        }
        let (target, seed) = jobs[i];
        let hit = |slot: usize| {
            let k = indices[slot];
            let t = &fan[k];
            if t.launch != launches[k] {
                return None;
            }
            t.hits
                .iter()
                .find(|h| h.launch == t.launch && branch(h, seed))
        };
        let Some(center) = hit(0) else { continue };
        let point = |h: &Hit| residual(target, h.at, h.surface_km - seed.arc, volume);
        let mid = point(center);
        let err = seed.initial.as_ref().map_or(mid, point);
        if err[0].hypot(err[1]) < 0.1 {
            continue;
        }
        let neighbour = |slot| {
            let h = hit(slot)?;
            // Same hop count and modes can still land on different layers.
            h.legs
                .iter()
                .zip(&center.legs)
                .all(|(a, b)| (a.apex.norm() - b.apex.norm()).abs() < 20.)
                .then(|| point(h))
        };
        let derivative = |slot: usize| column(neighbour(slot)?, mid, neighbour(slot + 1)?);
        let Some(elevation) = derivative(1) else {
            continue;
        };
        let bearing = if volume {
            let Some(az) = derivative(3) else { continue };
            Some(az)
        } else {
            None
        };
        out[i] = correction(seed.launch, err, elevation, bearing).filter(|&p| options.allows(p));
    }
    out
}

/// Homing in lockstep. Keep the best valid iterate of each branch. If a
/// Newton step crosses a fold or loses the ground, contract it toward that
/// iterate. Ray integrations (including the final plotted paths) stay on the
/// device. The small 2x2 solves and endpoint tests use host f64 arithmetic.
#[cfg(any(feature = "cubecl", feature = "wgpu"))]
pub(super) fn converge(
    engine: &Engine<'_>,
    tx: &Station,
    jobs: &[(Geo, &Seed)],
    options: super::Search,
    ctl: &Control,
) -> Option<Vec<Option<super::Connection>>> {
    let cfg = engine.settings();
    let volume = cfg.geometry == Geometry::Volume;
    let mut out = vec![None; jobs.len()];
    let Some(fits) = fit_angles(engine, tx, jobs, options, ctl) else {
        return ctl.cancelled().then_some(out);
    };
    let mut selected = Vec::new();
    let mut launches = Vec::new();
    let mut settings = cfg.clone();
    settings.paths |= volume;
    if settings.method == Method::F {
        settings.method = Method::C;
    }
    settings.max_hops = 1;
    for (i, &(best, miss)) in fits.iter().enumerate() {
        if miss <= options.miss_km {
            settings.max_hops = settings.max_hops.max(jobs[i].1.modes.len());
            selected.push(i);
            launches.push(best);
        }
    }
    if launches.is_empty() {
        return Some(out);
    }
    let fan = engine.device_batch(tx, &launches, ctl, &settings)?;
    for (i, t) in selected.into_iter().zip(fan) {
        let (target, seed) = jobs[i];
        if let Some(hit) = t.hits.into_iter().find(|h| branch(h, seed)) {
            out[i] = Engine::checked_connection(tx, target, hit, options, cfg, seed.stationary);
        }
    }
    Some(out)
}

// Diffraction uses these as starting angles only. The double precision
// tube and the final phase and fold checks stay on the host.
#[cfg(any(feature = "cubecl", feature = "wgpu"))]
pub(super) fn fit_angles(
    engine: &Engine<'_>,
    tx: &Station,
    jobs: &[(Geo, &Seed)],
    options: super::Search,
    ctl: &Control,
) -> Option<Vec<(Launch, f64)>> {
    use std::sync::atomic::Ordering::Relaxed;
    struct Fit {
        launch: Launch,
        best: Launch,
        miss: f64,
        width: f64,
        backtracks: usize,
        done: bool,
    }
    let cfg = engine.settings();
    let volume = cfg.geometry == Geometry::Volume;
    let goal = options
        .miss_km
        .min(0.01)
        .min(options.off_gc.threshold_km * 0.1);
    let mut fits: Vec<_> = jobs
        .iter()
        .map(|(_, s)| Fit {
            launch: s.launch,
            best: s.launch,
            miss: f64::INFINITY,
            width: if s.edge { 0.002 } else { 0.02 },
            backtracks: 0,
            done: false,
        })
        .collect();

    for _ in 0..if cfg.method == Method::J { 8 } else { 24 } {
        if ctl.cancelled() {
            return None;
        }
        let mut unique = HashMap::new();
        let mut launches = Vec::new();
        let mut hops = 0;
        let mut rows = Vec::new();
        for (i, f) in fits.iter().enumerate().filter(|(_, f)| !f.done) {
            let l = f.launch;
            let w = f.width;
            let probes = [
                l,
                Launch::new(l.az_deg, l.el_deg - w),
                Launch::new(l.az_deg, l.el_deg + w),
                Launch::new((l.az_deg - w).rem_euclid(360.), l.el_deg),
                Launch::new((l.az_deg + w).rem_euclid(360.), l.el_deg),
            ];
            let mut indices = [usize::MAX; 5];
            for (slot, &p) in indices
                .iter_mut()
                .zip(&probes[..if volume { 5 } else { 3 }])
            {
                if options.allows(p) {
                    *slot = *unique
                        .entry((p.az_deg.to_bits(), p.el_deg.to_bits()))
                        .or_insert_with(|| {
                            launches.push(p);
                            launches.len() - 1
                        });
                }
            }
            hops = hops.max(jobs[i].1.modes.len());
            rows.push((i, indices));
        }
        if launches.is_empty() {
            break;
        }
        let fan = engine.pilot_fan(tx, &launches, ctl, hops)?;
        for (i, indices) in rows {
            let (target, seed) = jobs[i];
            let f = &mut fits[i];
            let hit = |slot: usize| {
                fan.get(indices[slot])?
                    .hits
                    .iter()
                    .find(|h| branch(h, seed))
            };
            let center = hit(0);
            let gap = center.map_or(f64::INFINITY, |h| h.at.distance(target));
            if gap >= f.miss && f.launch != f.best {
                f.backtracks += 1;
                if f.backtracks > 5 {
                    f.done = true;
                    continue;
                }
                let da = (f.launch.az_deg - f.best.az_deg + 180.).rem_euclid(360.) - 180.;
                f.launch = Launch::new(
                    (f.best.az_deg + 0.5 * da).rem_euclid(360.),
                    0.5 * (f.best.el_deg + f.launch.el_deg),
                );
                continue;
            }
            let Some(center) = center else {
                // An interpolated edge seed can lie just beyond penetration.
                if let Some(h) = hit(1).or_else(|| hit(2)) {
                    f.launch = h.launch;
                    f.width *= 0.5;
                } else {
                    f.done = true;
                }
                continue;
            };
            f.miss = gap;
            f.best = f.launch;
            f.backtracks = 0;
            if gap <= goal || (cfg.method == Method::J && gap < 0.1) {
                f.done = true;
                continue;
            }
            let point = |h: &Hit| residual(target, h.at, h.surface_km - seed.arc, volume);
            let [x, y] = point(center);
            let derivative = |idx| {
                let neighbor = |slot| {
                    let h = hit(slot)?;
                    h.legs
                        .iter()
                        .zip(&center.legs)
                        .all(|(a, b)| (a.apex.norm() - b.apex.norm()).abs() < 30.)
                        .then(|| point(h))
                };
                let (low, high, delta) = match (neighbor(idx), neighbor(idx + 1)) {
                    (Some(a), Some(b)) => (a, b, 2. * f.width),
                    (Some(a), None) => (a, [x, y], f.width),
                    (None, Some(b)) => ([x, y], b, f.width),
                    _ => return None,
                };
                Some(((high[0] - low[0]) / delta, (high[1] - low[1]) / delta))
            };
            let az = if volume {
                derivative(3)
            } else {
                Some((0., 1.))
            };
            let elevation = if options.fixed_elevation() {
                if !volume {
                    f.done = true;
                    continue;
                }
                // Supply a unit normal to the azimuth column, then discard
                // its component of the correction to keep elevation fixed.
                az.map(|(b, d)| (d, -b))
            } else {
                derivative(1)
            };
            let (Some((a, c)), Some((b, d))) = (elevation, az) else {
                f.width *= 0.1;
                f.done = f.width < 0.00002;
                continue;
            };
            let det = a * d - b * c;
            if det.abs() < 1e-8 || !det.is_finite() {
                f.done = true;
                continue;
            }
            let de = ((b * y - d * x) / det).clamp(-5., 5.);
            let da = ((c * x - a * y) / det).clamp(-8., 8.);
            if gap < 10. {
                f.width = f.width.min(0.002);
            }
            if gap < 1. {
                f.width = f.width.min(0.0005);
            }
            if seed.edge && gap < 10. {
                f.width = f.width.min(0.0001);
            }
            let l = f.launch;
            f.launch = Launch::new(
                (l.az_deg + da).rem_euclid(360.),
                options.bounded((l.el_deg + de).clamp(l.el_deg * 0.5, 90.)),
            );
            f.done = f.launch == l;
            engine.gpu.homing_proposals.fetch_add(1, Relaxed);
        }
    }
    if ctl.cancelled() {
        return None;
    }
    Some(fits.into_iter().map(|f| (f.best, f.miss)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn section_uses_signed_surface_error() {
        let l = Launch::new(45., 10.);
        let mid = residual(Geo::default(), Geo::default(), -3., false);
        let slope = column([3., 0.], mid, [-9., 0.]).unwrap();
        assert_eq!(
            correction(l, mid, slope, None),
            Some(Launch::new(45., 9.94))
        );
        assert!(correction(Launch::new(45., 0.2), [-20., 0.], slope, None).is_none());
    }
    #[test]
    fn volume_handles_dateline_and_bearing_wrap() {
        let target = Geo::new(40., 179.999);
        let miss = residual(target, target.destination(90., 5.), 0., true);
        let next = correction(Launch::new(0.1, 12.), miss, [8., 0.], Some([0., 5.])).unwrap();
        assert!((next.az_deg - 359.85).abs() < 1e-8);
        assert!((next.el_deg - 12.).abs() < 1e-8);
    }
    #[test]
    fn folds_and_degenerate_jacobians_abstain() {
        assert!(column([2., 0.], [0., 0.], [3., 0.]).is_none());
        assert!(column([-0.01, 0.], [0., 0.], [0.01, 0.]).is_none());
        assert!(correction(Launch::new(0., 10.), [1., 1.], [1., 2.], Some([1., 2.001])).is_none());
    }
}
