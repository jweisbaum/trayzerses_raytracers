//! A fixed-endpoint (Fermat) solver. Each free knot moves in the plane
//! normal to its seed tangent. This removes the redundant longitudinal
//! coordinate without preventing either sign of the second variation.
use crate::gpu::{
    fermat::{self, Estimate},
    Device,
};
use crate::*;
use rayon::prelude::*;
use std::f64::consts::{PI, TAU};
type V = [f64; 2];
type M = [V; 2];
const I: M = [[1., 0.], [0., 1.]];
const Z: M = [[0.; 2]; 2];

fn mv(a: M, v: V) -> V {
    a.map(|r| r[0] * v[0] + r[1] * v[1])
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1]]
}
fn tr(a: M) -> M {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}
fn mm(a: M, b: M) -> M {
    a.map(|r| mv(tr(b), r))
}
fn inv(a: M) -> Option<M> {
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    if !det.is_finite() || det.abs() < 1e-18 {
        return None;
    }
    Some([
        [a[1][1] / det, -a[0][1] / det],
        [-a[1][0] / det, a[0][0] / det],
    ])
}

#[derive(Clone, Copy)]
struct Node {
    p: Vec3,
    basis: [Vec3; 2],
    contact: bool,
}
impl Node {
    fn shifted(self, delta: V) -> Self {
        let p = self.p + self.basis[0] * delta[0] + self.basis[1] * delta[1];
        if self.contact {
            let u = p.unit();
            let a = (self.basis[0] - u * self.basis[0].dot(u)).unit();
            let b = if self.basis[1] == Vec3::default() {
                self.basis[1]
            } else {
                u.cross(a).unit()
            };
            Self {
                p: u * EARTH,
                basis: [a, b],
                ..self
            }
        } else {
            Self { p, ..self }
        }
    }
}

// Sample a derivative stencil together. Prepared 3-D volumes can then
// share their interpolation stencil between adjacent knot perturbations.
const EPS: f64 = 0.05;
fn indices(ctx: &Context<'_>, node: Node, count: usize) -> Option<[f64; 9]> {
    const OFFSETS: [V; 8] = [
        [EPS, 0.],
        [-EPS, 0.],
        [0., EPS],
        [0., -EPS],
        [EPS, EPS],
        [-EPS, EPS],
        [EPS, -EPS],
        [-EPS, -EPS],
    ];
    let mut p = [node.p; 9];
    for (slot, delta) in p[1..count].iter_mut().zip(OFFSETS) {
        *slot = node.shifted(delta).p;
    }
    let top = ctx.env.top_km();
    if p[..count]
        .iter()
        .any(|r| !(-1e-5..=top).contains(&(r.norm() - EARTH)))
    {
        return None;
    }
    let mut n = [0.; 9];
    ctx.env.ne_batch(&p[..count], &mut n[..count]);
    for ne in &mut n[..count] {
        let n2 = 1. - plasma_ratio(*ne, ctx.settings.mhz);
        if !ne.is_finite() || *ne < 0. || n2 <= 1e-9 {
            return None;
        }
        *ne = n2.sqrt();
    }
    Some(n)
}

// Local stratified initializer only. Interpolate (r n/R)^2 linearly in
// R ln(r/R), so each angular integral through the final root is finite.
// No forward tracer is called here or in the stationarity iteration.
struct Column(Vec<(f64, f64, f64)>); // altitude, transformed radius, invariant squared
impl Column {
    fn new(ctx: &Context<'_>, up: Vec3) -> Option<Self> {
        let top = ctx.env.top_km().min(1500.);
        if top < 1. {
            return None;
        }
        let mut out = Vec::with_capacity(1152);
        let mut h = 0.;
        let mut heights = [0.; 64];
        let mut values = [0.; 64];
        while h <= top {
            if ctx.control.cancelled() {
                return None;
            }
            let mut count = 0;
            while count < heights.len() && h <= top {
                heights[count] = h;
                count += 1;
                h += if (65.0..500.).contains(&h) { 0.5 } else { 2. };
            }
            ctx.env
                .ne_column(up, &heights[..count], &mut values[..count]);
            for (&alt, &ne) in heights[..count].iter().zip(&values) {
                if !ne.is_finite() || ne < 0. {
                    return None;
                }
                let k = 1. + alt / EARTH;
                let q = k * k * (1. - plasma_ratio(ne, ctx.settings.mhz));
                out.push((alt, EARTH * k.ln(), q));
                if q <= 0. {
                    return Some(Self(out));
                }
            }
        }
        Some(Self(out))
    }
    fn half(&self, el: f64, mut path: Option<&mut Vec<(f64, f64)>>) -> Option<f64> {
        let p = el.to_radians().cos() * self.0.first()?.2.sqrt();
        let mut d = 0.;
        for pair in self.0.windows(2) {
            let [(h0, z0, q0), (h1, z1, q1)] = [pair[0], pair[1]];
            let (a, b) = (q0 - p * p, q1 - p * p);
            if a <= 0. {
                return None;
            }
            let f = if b <= 0. { a / (a - b) } else { 1. };
            d += 2. * p * (z1 - z0) * f / (a.sqrt() + b.max(0.).sqrt());
            if let Some(v) = path.as_deref_mut() {
                v.push((d, h0 + (h1 - h0) * f));
            }
            if b <= 0. {
                return Some(d);
            }
        }
        None
    }
    // The five default launch guesses are integer members of the same
    // scan. Integrate and bisect each interval once, then rank the resulting
    // roots independently for each requested low/high family.
    fn angles(&self, goals: &[f64], search: Option<Search>) -> Vec<f64> {
        let mut scan = search.and_then(Search::elevation_grid).unwrap_or_else(|| {
            let mut scan: Vec<f64> = (1..90).map(|i| i as f64).collect();
            scan.extend([0.05, 89.95]);
            scan
        });
        if let [el] = goals {
            scan.push(el.clamp(0.05, 89.99));
        }
        for w in self.0.windows(3) {
            let v = w[1].2 / self.0[0].2;
            if w[1].2 <= w[0].2 && w[1].2 < w[2].2 && (0.0..1.).contains(&v) {
                let cut = v.sqrt().acos().to_degrees();
                for e in [0.001, 0.01, 0.05, 0.25, 0.5] {
                    scan.extend([cut - e, cut + e]);
                }
            }
        }
        // Preserve extra critical-angle probes only within the transmitter window.
        let [lo, hi] = search.and_then(|s| s.elevation_deg).unwrap_or([0., 90.]);
        scan.retain(|a| (lo..=hi).contains(a) && *a < 90.);
        scan.sort_by(f64::total_cmp);
        scan
    }
    fn rank(
        &self,
        ctx: &Context<'_>,
        goals: &[f64],
        range: f64,
        scan: &[f64],
        estimates: Option<&[Estimate]>,
    ) -> Option<Vec<Option<f64>>> {
        let mut best = vec![(f64::INFINITY, None); goals.len()];
        let mut last: Option<(f64, f64, bool)> = None;
        let residual = |a| self.half(a, None).map(|d| 2. * d - range);
        for (i, &upper) in scan.iter().enumerate() {
            if ctx.control.cancelled() {
                return None;
            }
            // Only use approximate integrals to eliminate clearly inferior
            // samples. Check each candidate sign change and competitive merit
            // in f64, including ties on either side of a range fold.
            match estimates.map(|v| v[i]) {
                Some(Estimate::Escape) => {
                    last = None;
                    continue;
                }
                Some(Estimate::Half(half)) => {
                    let delta = 2. * half - range;
                    // 0.05 km plus 0.05% of the full predicted range.
                    let guard = 0.05 + 0.001 * half;
                    let lower = (delta.abs() - guard).clamp(0., 1e9) / range * 1000.;
                    if delta.abs() > guard
                        && last.is_none_or(|(_, old, _)| delta * old >= 0.)
                        && best
                            .iter()
                            .zip(goals)
                            .all(|(slot, &goal)| lower + (upper - goal).abs() > slot.0)
                    {
                        last = Some((upper, delta, true));
                        continue;
                    }
                }
                _ => {}
            }
            let Some(r) = residual(upper) else {
                last = None;
                continue;
            };
            let mut e = upper;
            if let Some((mut a, old, approximate)) = last {
                // A skipped left endpoint can only contribute to a bracket.
                let old = if approximate && r * old < 0. {
                    residual(a).unwrap_or(0.)
                } else {
                    old
                };
                if r * old < 0. {
                    let mut b = upper;
                    for _ in 0..22 {
                        let mid = 0.5 * (a + b);
                        let Some(v) = residual(mid) else {
                            break;
                        };
                        if v * old > 0. {
                            a = mid;
                        } else {
                            b = mid;
                        }
                    }
                    e = 0.5 * (a + b);
                }
            }
            last = Some((upper, r, false));
            let err = if upper == e { Some(r) } else { residual(e) };
            // The individual scan also visits its launch angle as a grid
            // sample, even when a bracket just below it yielded a root.
            for (slot, &goal) in best.iter_mut().zip(goals) {
                let mut consider = |angle: f64, delta: f64| {
                    let merit = delta.abs().min(1e9) / range * 1000. + (angle - goal).abs();
                    if merit < slot.0 {
                        *slot = (merit, Some(angle))
                    }
                };
                if let Some(v) = err {
                    consider(e, v)
                }
                if goals.len() > 1 && upper == goal && upper != e {
                    consider(upper, r)
                }
            }
        }
        Some(best.into_iter().map(|(_, angle)| angle).collect())
    }
    fn path(&self, angle: f64, range: f64) -> Option<Vec<(f64, f64)>> {
        let mut half = Vec::with_capacity(self.0.len());
        half.push((0., 0.));
        let distance = self.half(angle, Some(&mut half))?;
        if distance <= 0. || (2. * distance - range).abs() > 0.35 * range {
            return None;
        }
        for (d, _) in &mut half {
            *d *= range / (2. * distance);
        }
        Some(half)
    }
}

// Redistribute each leg by arclength, preserving its exact endpoints.
fn sample_line(points: &[Vec3], n: usize) -> Vec<Vec3> {
    let mut d = vec![0.];
    for w in points.windows(2) {
        d.push(d.last().unwrap() + (w[1] - w[0]).norm());
    }
    let mut j = 1;
    let mut out = vec![points[0]];
    for i in 1..n {
        let t = d[d.len() - 1] * (i as f64 / n as f64);
        while j + 1 < d.len() && d[j] < t {
            j += 1;
        }
        let f = (t - d[j - 1]) / (d[j] - d[j - 1]).max(1e-12);
        out.push(points[j - 1] * (1. - f) + points[j] * f);
    }
    out.push(points[points.len() - 1]);
    out
}

fn knots(points: &[Vec3], stride: usize, side: Vec3, volume: bool) -> Vec<Node> {
    (0..points.len())
        .map(|i| {
            let p = points[i];
            let contact = i % stride == 0;
            let tan = points[(i + 1).min(points.len() - 1)] - points[i.saturating_sub(1)];
            let a = if contact {
                side.cross(p).unit()
            } else {
                tan.cross(side).unit()
            };
            let b = if !volume {
                Vec3::default()
            } else if contact {
                p.cross(a).unit()
            } else {
                a.cross(tan).unit()
            };
            Node {
                p,
                basis: [a, b],
                contact,
            }
        })
        .collect()
}

#[derive(Clone, Copy, Default)]
struct Block {
    grad: V,
    diag: M,
    upper: M,
}

// Discrete action sum |x[j+1]-x[j]| (n[j]+n[j+1])/2. Index derivatives
// along each permitted axis come from symmetric differences. Differentiate
// the segment lengths exactly, including surface curvature at a bounce.
fn assemble(ctx: &Context<'_>, nodes: &[Node], second: bool) -> Option<(Vec<Block>, f64)> {
    let axes = if ctx.settings.geometry == Geometry::Volume {
        2
    } else {
        1
    };
    let len = nodes.len();
    let mut sys = vec![Block::default(); len];
    let mut n = Vec::with_capacity(len);
    let mut dn = vec![[0.; 2]; len];
    let eps = EPS;
    for (j, node) in nodes.iter().enumerate() {
        if ctx.control.cancelled() {
            return None;
        }
        let count = if j == 0 || j + 1 == len {
            1
        } else if second && axes == 2 {
            9
        } else {
            1 + 2 * axes
        };
        let samples = indices(ctx, *node, count)?;
        let f = samples[0];
        n.push(f);
        if j == 0 || j + 1 == len {
            continue;
        }
        let weight = 0.5 * ((node.p - nodes[j - 1].p).norm() + (nodes[j + 1].p - node.p).norm());
        for (axis, derivative) in dn[j].iter_mut().enumerate().take(axes) {
            let (u, v) = (samples[1 + 2 * axis], samples[2 + 2 * axis]);
            *derivative = (u - v) / (2. * eps);
            sys[j].grad[axis] = weight * *derivative;
            sys[j].diag[axis][axis] = weight * (u - 2. * f + v) / (eps * eps);
        }
        if second && axes == 2 {
            let mix = (samples[5] - samples[6] - samples[7] + samples[8]) / (4. * eps * eps);
            sys[j].diag[0][1] = weight * mix;
            sys[j].diag[1][0] = weight * mix;
        }
        if axes == 1 {
            sys[j].diag[1][1] = 1.;
        }
    }
    for i in 0..len - 1 {
        let j = i + 1;
        let d = nodes[j].p - nodes[i].p;
        let l = d.norm();
        if !l.is_finite() || l < 1e-5 {
            return None;
        }
        let t = d / l;
        let m = 0.5 * (n[i] + n[j]);
        let u = nodes[i].basis.map(|a| a.dot(t));
        let v = nodes[j].basis.map(|a| a.dot(t));
        for a in 0..axes {
            sys[i].grad[a] -= m * u[a];
            sys[j].grad[a] += m * v[a];
            if !second {
                continue;
            }
            if nodes[i].contact {
                sys[i].diag[a][a] += m * t.dot(nodes[i].p) / (EARTH * EARTH);
            }
            if nodes[j].contact {
                sys[j].diag[a][a] -= m * t.dot(nodes[j].p) / (EARTH * EARTH);
            }
            for b in 0..axes {
                let id = I[a][b];
                sys[i].diag[a][b] +=
                    m / l * (id - u[a] * u[b]) - 0.5 * (dn[i][a] * u[b] + dn[i][b] * u[a]);
                sys[j].diag[a][b] +=
                    m / l * (id - v[a] * v[b]) + 0.5 * (dn[j][a] * v[b] + dn[j][b] * v[a]);
                let proj = nodes[i].basis[a].dot(nodes[j].basis[b]) - u[a] * v[b];
                sys[i].upper[a][b] = -m / l * proj + 0.5 * (dn[i][a] * v[b] - dn[j][b] * u[a]);
            }
        }
    }
    sys[0] = Block {
        diag: I,
        ..Default::default()
    };
    sys[len - 1] = sys[0];
    sys[len - 2].upper = Z;
    let norm = sys
        .iter()
        .flat_map(|b| b.grad)
        .map(|g| g * g)
        .sum::<f64>()
        .sqrt();
    norm.is_finite().then_some((sys, norm))
}

// Symmetric block-tridiagonal elimination. No positive-definite assumption:
// minimizing the action itself would lose stationary paths at saddles.
fn solve(sys: &[Block], shift: f64) -> Option<Vec<V>> {
    let len = sys.len();
    let mut v = vec![[0.; 2]; len];
    let mut upper = vec![Z; len];
    for i in 1..len - 1 {
        let prev = tr(sys[i - 1].upper);
        let prod = mm(prev, upper[i - 1]);
        let mut a = sys[i].diag;
        for j in 0..2 {
            a[j] = sub(a[j], prod[j]);
            a[j][j] += shift;
        }
        let inv = inv(a)?;
        let rhs = sub(sys[i].grad.map(|g| -g), mv(prev, v[i - 1]));
        v[i] = mv(inv, rhs);
        upper[i] = mm(inv, sys[i].upper);
    }
    for i in (1..len - 1).rev() {
        v[i] = sub(v[i], mv(upper[i], v[i + 1]));
    }
    Some(v)
}

fn stationary(ctx: &Context<'_>, mut nodes: Vec<Node>) -> Option<Vec<Vec3>> {
    let mut trial = nodes.clone();
    for _ in 0..18 {
        let (sys, error) = assemble(ctx, &nodes, true)?;
        if error < 1e-7 {
            return Some(nodes.iter().map(|q| q.p).collect());
        }
        let mut accepted = false;
        for shift in [0., 1e-7, 1e-5, 1e-3] {
            let Some(v) = solve(&sys, shift) else {
                continue;
            };
            let max = v.iter().map(|q| q[0].hypot(q[1])).fold(0., f64::max);
            let mut a = (35. / max).min(1.);
            for _ in 0..10 {
                for i in 1..nodes.len() - 1 {
                    trial[i] = nodes[i].shifted(v[i].map(|x| x * a));
                }
                if let Some((_, res)) = assemble(ctx, &trial, false) {
                    if res < error * (1. - 0.001 * a) {
                        std::mem::swap(&mut nodes, &mut trial);
                        accepted = true;
                        break;
                    }
                }
                if ctx.control.cancelled() {
                    return None;
                }
                a *= 0.5;
            }
            if accepted {
                break;
            }
        }
        if !accepted {
            return (error < 1e-5).then(|| nodes.iter().map(|q| q.p).collect());
        }
    }
    None
}

// A seed family shares the geometry, the density profile and all angular
// integrals at each hop midpoint. Keep one knot chain per distinct sequence
// of roots. Two guesses may coincide early and diverge at a later hop.
struct Initial {
    n: usize,
    station: Geo,
    side: Vec3,
    hops: usize,
    paths: Vec<Vec<Vec3>>,
}

// A route holds only the geometry needed to place the midpoint samples.
// Both the lazy CPU path and a batch share exactly the same construction.
struct Route {
    start: Vec3,
    target: Geo,
    station: Geo,
    up: Vec3,
    forward: Vec3,
    side: Vec3,
    hops: usize,
    d: f64,
}
impl Route {
    fn new(ctx: &Context<'_>, start: Vec3, target: Geo, seed_az: f64, hops: usize) -> Option<Self> {
        if hops == 0
            || hops > ctx.settings.max_hops
            || hops > 32
            || !target.valid()
            || !seed_az.is_finite()
            || ctx.settings.validate().is_err()
            || ctx.control.cancelled()
        {
            return None;
        }
        let station = Geo::from_ecef(start);
        let mut range = station.distance(target);
        if !range.is_finite() || range < 1e-3 {
            return None;
        }
        let mut az = station.bearing(target);
        if (az - seed_az).to_radians().cos() < 0. {
            range = TAU * EARTH - range;
            az += 180.;
        }
        if range > ctx.settings.max_km {
            return None;
        }
        let up = start.unit();
        let forward = station.direction(az, 0.);
        let side = up.cross(forward).unit();
        let d = range / hops as f64;
        Some(Self {
            start,
            target,
            station,
            up,
            forward,
            side,
            hops,
            d,
        })
    }
    fn radial(&self, s: f64) -> Vec3 {
        let (a, b) = (s / EARTH).sin_cos();
        self.up * b + self.forward * a
    }
    fn midpoint(&self, hop: usize) -> Vec3 {
        self.radial(hop as f64 * self.d + 0.5 * self.d)
    }

    // Rotate in the local cross-track direction, preserving each altitude
    // and both endpoints. A single bow over the entire arc lets intermediate
    // ground contacts move as well. The unbounded sine has the requested
    // initial slope. Smoothly limit long bows to the Newton trust region
    // (18 steps of at most 35 km, with room for vertical corrections).
    fn displaced(&self, p: Vec3, skew_deg: f64) -> Vec3 {
        if skew_deg == 0. {
            return p;
        }
        let arc = self.d * self.hops as f64 / EARTH;
        let limit = 300. / EARTH;
        // Positive azimuth is clockwise, while up × forward points left.
        let amplitude = -skew_deg.to_radians().tan() * arc / PI;
        let along = p.dot(self.forward).atan2(p.dot(self.up)).rem_euclid(TAU);
        let offset = amplitude * (PI * along / arc).sin();
        let (s, c) = (limit * (offset / limit).tanh()).sin_cos();
        p * c + self.side * (p.norm() * s)
    }

    fn bowed(&self, points: &[Vec3], skew_deg: f64) -> Vec<Vec3> {
        let mut bowed = points.to_vec();
        for p in &mut bowed[1..points.len() - 1] {
            *p = self.displaced(*p, skew_deg);
        }
        bowed
    }
}

struct Scan {
    col: Column,
    angles: Vec<f64>,
    estimates: Option<Vec<Estimate>>,
}
impl Scan {
    fn new(ctx: &Context<'_>, up: Vec3, goals: &[f64], search: Option<Search>) -> Option<Self> {
        let col = Column::new(ctx, up)?;
        let angles = col.angles(goals, search);
        if angles.is_empty() {
            return None;
        }
        Some(Self {
            col,
            angles,
            estimates: None,
        })
    }
}

fn prepare(
    ctx: &Context<'_>,
    route: &Route,
    goals: &[f64],
    scans: Option<&[Option<Scan>]>,
    profile_skew_deg: f64,
    search: Option<Search>,
) -> Option<Initial> {
    if goals.iter().any(|e| !e.is_finite()) {
        return None;
    }
    let Route {
        start,
        target,
        station,
        side,
        hops,
        d,
        ..
    } = *route;
    let n = (((d / 32.).ceil() as usize).clamp(24, 112) + 1) & !1;
    let mut paths: Vec<_> = goals.iter().map(|_| vec![start]).collect();
    let mut line = Vec::new();
    for h in 0..hops {
        let base = h as f64 * d;
        if ctx.control.cancelled() {
            return None;
        }
        let local;
        let scan = if let Some(saved) = scans {
            saved[h].as_ref()?
        } else {
            let up = route.displaced(route.midpoint(h), profile_skew_deg);
            // Only the first launch is constrained. Elevations after a
            // ground reflection follow the solved path.
            local = Scan::new(ctx, up, goals, if h == 0 { search } else { None })?;
            &local
        };
        let col = &scan.col;
        let angles = col.rank(ctx, goals, d, &scan.angles, scan.estimates.as_deref())?;
        let mut segments: Vec<(f64, Vec<Vec3>)> = Vec::new();
        for (points, angle) in paths.iter_mut().zip(angles) {
            if points.is_empty() {
                continue;
            }
            let Some(angle) = angle else {
                points.clear();
                continue;
            };
            if let Some((_, existing)) = segments.iter().find(|(e, _)| *e == angle) {
                points.extend_from_slice(&existing[1..]);
                continue;
            }
            let Some(half) = col.path(angle, d) else {
                points.clear();
                continue;
            };
            line.clear();
            for &(s, z) in &half {
                line.push(route.radial(base + s) * (EARTH + z));
            }
            for &(s, z) in half.iter().rev().skip(1) {
                line.push(route.radial(base + d - s) * (EARTH + z));
            }
            line[0] = *points.last()?;
            if h + 1 == hops {
                *line.last_mut()? = target.ecef(0.);
            }
            let segment = sample_line(&line, n);
            points.extend_from_slice(&segment[1..]);
            segments.push((angle, segment));
        }
        if segments.is_empty() {
            return None;
        }
    }
    let mut unique = Vec::new();
    for points in paths {
        if !points.is_empty() && !unique.contains(&points) {
            unique.push(points)
        }
    }
    Some(Initial {
        n,
        station,
        side,
        hops,
        paths: unique,
    })
}

/// Solve the scalar stationary optical path between fixed endpoints for
/// the branch nearest a launch seed. The initial bearing selects the arc
/// and, in a varying Volume, the signed bow of the initial knot chain.
/// This is a proposal for forward replay, never proof of a connection.
pub fn variational(
    ctx: &Context<'_>,
    start: Vec3,
    target: Geo,
    seed: Launch,
    hops: usize,
) -> Option<Launch> {
    let route = Route::new(ctx, start, target, seed.az_deg, hops)?;
    let central = prepare(ctx, &route, &[seed.el_deg], None, 0., None);
    if ctx.settings.geometry == Geometry::Volume && !ctx.env.stratified() {
        let dir = route.station.direction(seed.az_deg, 0.);
        let skew = (-dir.dot(route.side))
            .atan2(dir.dot(route.forward))
            .to_degrees();
        if skew.abs() > 1e-8 {
            let initial =
                central.or_else(|| prepare(ctx, &route, &[seed.el_deg], None, skew, None))?;
            return improve(ctx, &initial, &route.bowed(initial.paths.first()?, skew));
        }
    }
    let initial = central?;
    improve(ctx, &initial, initial.paths.first()?)
}

pub(crate) fn family(
    ctx: &Context<'_>,
    start: Vec3,
    target: Geo,
    az: f64,
    hops: usize,
    search: Search,
) -> Vec<Launch> {
    let Some(route) = Route::new(ctx, start, target, az, hops) else {
        return Vec::new();
    };
    solve_family(ctx, &route, None, search)
}

const GOALS: [f64; 5] = [2., 15., 35., 65., 87.];

/// Keep at most 64 native midpoint profiles in flight, even for a long list
/// of targets. The same prepared profiles feed both replay and refinement.
/// Batching affects only the coarse integrals, never the f64 stationary solve.
pub(crate) fn accelerated_families(
    ctx: &Context<'_>,
    start: Vec3,
    jobs: &[(Geo, f64, usize)],
    gpu: &Device,
    search: Search,
) -> Vec<Vec<Launch>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    // Account for the column knots, angle scan and candidate intervals.
    let column_limit = BatchResources::current().rows(512 * 1024);
    let done = AtomicUsize::new(0);
    let report = |_: &Vec<Launch>| {
        if !ctx.control.cancelled() {
            ctx.control.report(
                Stage::Refine,
                done.fetch_add(1, Ordering::Relaxed) + 1,
                jobs.len(),
            );
        }
    };
    let mut results = Vec::with_capacity(jobs.len());
    while results.len() < jobs.len() && !ctx.control.cancelled() {
        let pending = &jobs[results.len()..];
        let mut count = 0;
        let mut columns = 0;
        for &(_, _, hops) in pending {
            let n = hops.clamp(1, 32);
            if count != 0 && columns + n > column_limit {
                break;
            }
            columns += n;
            count += 1;
        }
        let batch = &pending[..count];
        if !gpu.enabled(fermat::max_angles()) {
            if gpu.deny_fallback() {
                break;
            }
            results.par_extend(
                batch
                    .par_iter()
                    .map(|&(target, az, n)| family(ctx, start, target, az, n, search))
                    .inspect(&report),
            );
            continue;
        }
        let mut axes = Vec::with_capacity(columns);
        let plans: Vec<_> = batch
            .iter()
            .map(|&(target, az, hops)| {
                let route = Route::new(ctx, start, target, az, hops)?;
                let first = axes.len();
                axes.extend((0..hops).map(|h| (route.midpoint(h), (h == 0).then_some(search))));
                Some((route, first..axes.len()))
            })
            .collect();
        let mut scans: Vec<_> = axes
            .into_par_iter()
            .map(|(up, window)| Scan::new(ctx, up, &GOALS, window))
            .collect();
        if ctx.control.cancelled() {
            break;
        }
        let queries: Vec<_> = scans
            .iter()
            .flatten()
            .map(|s| (s.col.0.as_slice(), s.angles.as_slice()))
            .collect();
        let estimates = fermat::coarse(gpu, ctx.control, &queries);
        if ctx.control.cancelled() {
            break;
        }
        if queries
            .iter()
            .zip(&estimates)
            .any(|((_, angles), est)| !angles.is_empty() && est.is_none())
            && gpu.deny_fallback()
        {
            break;
        }
        for (scan, values) in scans.iter_mut().flatten().zip(estimates) {
            scan.estimates = values;
        }
        results.par_extend(
            plans
                .into_par_iter()
                .map(|plan| {
                    let Some((route, range)) = plan else {
                        return Vec::new();
                    };
                    solve_family(ctx, &route, Some(&scans[range]), search)
                })
                .inspect(&report),
        );
    }
    results.resize_with(jobs.len(), Vec::new);
    results
}

fn solve_family(
    ctx: &Context<'_>,
    route: &Route,
    scans: Option<&[Option<Scan>]>,
    search: Search,
) -> Vec<Launch> {
    let max_span_deg = search.off_gc.max_span_deg;
    let central = prepare(ctx, route, &GOALS, scans, 0., Some(search));
    let refine = |initial: &Initial, skew: f64| -> Vec<Launch> {
        initial
            .paths
            .par_iter()
            .filter_map(|points| {
                if ctx.control.cancelled() {
                    None
                } else if skew == 0. {
                    improve(ctx, initial, points)
                } else {
                    improve(ctx, initial, &route.bowed(points, skew))
                }
            })
            .collect()
    };
    if ctx.settings.geometry != Geometry::Volume || ctx.env.stratified() || max_span_deg == 0. {
        return central.map_or_else(Vec::new, |initial| refine(&initial, 0.));
    }
    // Start within the requested fan. Stationary points can move farther
    // than these guesses, so the final launch limit is checked at homing.
    let skew = max_span_deg.min(10.);
    // Reuse a single CPU or device midpoint scan for every starting curve.
    // When the central profile has no returning chain, sample once along
    // each bow instead. Never assume a central skip means both sides skip.
    let launches: Vec<_> = [0., -skew, skew]
        .into_par_iter()
        .map(|angle| match &central {
            Some(initial) => refine(initial, angle),
            None if angle != 0. => prepare(ctx, route, &GOALS, None, angle, Some(search))
                .map_or_else(Vec::new, |initial| refine(&initial, angle)),
            None => Vec::new(),
        })
        .collect();
    // Different starting curves often converge to the same stationary
    // point. Keep the central solution first and avoid repeated C homing.
    let mut unique: Vec<Launch> = Vec::new();
    for launch in launches.into_iter().flatten() {
        if !unique.iter().any(|other| {
            let da = (launch.az_deg - other.az_deg + 180.).rem_euclid(360.) - 180.;
            da.abs() < 1e-5 && (launch.el_deg - other.el_deg).abs() < 1e-5
        }) {
            unique.push(launch);
        }
    }
    unique
}

fn improve(ctx: &Context<'_>, initial: &Initial, points: &[Vec3]) -> Option<Launch> {
    let Initial {
        n,
        station,
        side,
        hops,
        ..
    } = *initial;
    let start = points[0];
    let volume = ctx.settings.geometry == Geometry::Volume;
    let coarse = stationary(ctx, knots(points, n, side, volume))?;
    let mut refined = vec![start];
    for h in 0..hops {
        refined.extend(
            sample_line(&coarse[h * n..=(h + 1) * n], 2 * n)
                .into_iter()
                .skip(1),
        );
    }
    let fine = stationary(ctx, knots(&refined, 2 * n, side, volume))?;
    let dir = (fine[1] - start).unit();
    let old = (coarse[1] - start).unit();
    if (dir - old).norm() > 0.03 {
        return None;
    }
    // Remove the leading second-order discretization error in the initial tangent.
    let (az_deg, el_deg) = station.angles((dir * 4. - old).unit());
    (el_deg.is_finite() && az_deg.is_finite() && el_deg > 0.).then_some(Launch { az_deg, el_deg })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn search(span: f64) -> Search {
        let mut opts = Search::default();
        opts.off_gc.max_span_deg = span;
        opts
    }

    fn aim(geometry: Geometry, env: &dyn Medium, range: f64, seed: f64, hops: usize) -> Launch {
        let s = Settings {
            method: Method::F,
            geometry,
            ..Default::default()
        };
        let ctx = Context {
            env,
            settings: &s,
            control: &Control::default(),
            tables: &Tables::default(),
        };
        let station = Geo::new(0., 175.);
        variational(
            &ctx,
            station.ecef(0.),
            station.destination(90., range),
            Launch::new(90., seed),
            hops,
        )
        .unwrap()
    }

    #[test]
    fn coarse_device_intervals_preserve_cpu_roots() {
        let medium = Chapman::default();
        let ctl = Control::default();
        for mhz in [7., 14., 25.] {
            let engine = Engine::new(
                &medium,
                Settings {
                    method: Method::F,
                    mhz,
                    ..Default::default()
                },
            )
            .unwrap();
            let ctx = engine.context(&ctl);
            let col = Column::new(&ctx, Vec3(1., 0., 0.)).unwrap();
            let goals = [2., 15., 35., 65., 87.];
            let scan = col.angles(&goals, None);
            let approx = fermat::simulate(&col.0, &scan);
            let mut used = 0;
            for (&angle, &est) in scan.iter().zip(&approx) {
                match est {
                    Estimate::Half(d) => {
                        used += 1;
                        let expected = col.half(angle, None).unwrap();
                        assert!((d - expected).abs() < 0.025 + 0.0005 * d);
                    }
                    Estimate::Escape => assert!(col.half(angle, None).is_none()),
                    Estimate::Replay => {}
                }
            }
            assert!(used > 0);
            for range in [400., 1180., 1238.18115646, 1771.5, 2800.] {
                assert_eq!(
                    col.rank(&ctx, &goals, range, &scan, Some(&approx)),
                    col.rank(&ctx, &goals, range, &scan, None)
                );
            }
        }
    }

    #[test]
    fn family_batch_keeps_order_and_cancelled_slots() {
        let env = Chapman::default();
        let engine = Engine::new(
            &env,
            Settings {
                method: Method::F,
                ..Default::default()
            },
        )
        .unwrap();
        let ctl = Control::default();
        let ctx = engine.context(&ctl);
        let site = Geo::new(0., 175.);
        let start = site.ecef(0.);
        let target = site.destination(90., 1238.18115646);
        let jobs = [(target, 90., 0), (target, 90., 1), (target, 90., 33)];
        let actual = accelerated_families(&ctx, start, &jobs, &engine.gpu, search(90.));
        assert_eq!(actual.len(), 3);
        assert!(actual[0].is_empty() && actual[2].is_empty());
        assert_eq!(actual[1], family(&ctx, start, target, 90., 1, search(90.)));
        ctl.cancel();
        let cancelled = accelerated_families(&ctx, start, &jobs, &engine.gpu, search(90.));
        assert_eq!(cancelled.len(), 3);
        assert!(cancelled.iter().all(Vec::is_empty));
    }

    #[test]
    fn lateral_chains_preserve_height_and_move_bounces() {
        let env = Chapman::default();
        let engine = Engine::new(
            &env,
            Settings {
                method: Method::F,
                geometry: Geometry::Volume,
                ..Default::default()
            },
        )
        .unwrap();
        let ctl = Control::default();
        let ctx = engine.context(&ctl);
        let site = Geo::new(46., 175.);
        let tx = site.ecef(0.3);
        let target = site.destination(90., 3000.);
        let route = Route::new(&ctx, tx, target, 90., 2).unwrap();
        let initial = prepare(&ctx, &route, &GOALS, None, 0., None).unwrap();
        let points = &initial.paths[0];
        for skew in [-10., 10.] {
            let chain = route.bowed(points, skew);
            assert_eq!(chain.first(), Some(&tx));
            assert_eq!(chain.last(), Some(&target.ecef(0.)));
            assert!(chain[initial.n].dot(route.side) * skew.signum() < -100.);
            let az = site.angles(chain[1] - tx).0;
            assert!((az - (90. + skew)).abs() < 0.1);
            for (p, q) in chain.iter().zip(points) {
                assert!((p.norm() - q.norm()).abs() < 1e-8);
            }
        }
    }

    // Symmetric transverse focusing. A ray on the central plane feels
    // no lateral force, yet there are also roots on either side.
    #[derive(Default)]
    struct Lens {
        scans: AtomicUsize,
        hole: bool,
    }
    impl Medium for Lens {
        fn ne(&self, p: Vec3) -> f64 {
            let ne = Chapman {
                hm_km: 300. - 25. * (1. - (-0.5 * (p.2 / 60.).powi(2)).exp()),
                ..Default::default()
            }
            .ne(p);
            if self.hole {
                ne * (1. - (-0.5 * (p.2 / 10.).powi(2)).exp())
            } else {
                ne
            }
        }
        fn ne_column(&self, up: Vec3, heights: &[f64], values: &mut [f64]) {
            if heights.first() == Some(&0.) {
                self.scans.fetch_add(1, Ordering::Relaxed);
            }
            for (&z, val) in heights.iter().zip(values) {
                *val = self.ne(up * (EARTH + z));
            }
        }
    }

    #[test]
    fn lateral_families_share_midpoint_scans() {
        let env = Lens::default();
        let engine = Engine::new(
            &env,
            Settings {
                method: Method::F,
                geometry: Geometry::Volume,
                ..Default::default()
            },
        )
        .unwrap();
        let ctl = Control::default();
        let ctx = engine.context(&ctl);
        let site = Geo::new(0., 175.);
        let tx = site.ecef(0.);
        let target = site.destination(90., 1500.);
        let launches = family(&ctx, tx, target, 90., 1, search(90.));
        assert_eq!(env.scans.load(Ordering::Relaxed), 1);
        assert_eq!(launches.len(), 6, "{launches:?}");
        let central = family(&ctx, tx, target, 90., 1, search(0.));
        assert_eq!(central, launches[..2]);
        for skew in [-10., 0., 10.] {
            let axis = 90. + skew;
            let proposal = variational(&ctx, tx, target, Launch::new(axis, 15.), 1).unwrap();
            assert!(launches
                .iter()
                .any(|l| (l.az_deg - proposal.az_deg).abs() < 1e-5
                    && (l.el_deg - proposal.el_deg).abs() < 1e-5));
            if skew != 0. {
                assert!((proposal.az_deg - 90.) * skew.signum() > 5.);
            }
        }
        let route = Route::new(&ctx, tx, target, 90., 1).unwrap();
        let mut scan = Scan::new(&ctx, route.midpoint(0), &GOALS, None).unwrap();
        scan.estimates = Some(fermat::simulate(&scan.col.0, &scan.angles));
        env.scans.store(0, Ordering::Relaxed);
        let replay = solve_family(&ctx, &route, Some(&[Some(scan)]), search(90.));
        assert_eq!(env.scans.load(Ordering::Relaxed), 0);
        assert_eq!(launches, replay);
    }

    #[test]
    fn lateral_profiles_home_when_the_central_column_cannot_return_a_ray() {
        let env = Lens {
            hole: true,
            ..Default::default()
        };
        let engine = Engine::new(
            &env,
            Settings {
                method: Method::F,
                geometry: Geometry::Volume,
                max_hops: 1,
                paths: false,
                ..Default::default()
            },
        )
        .unwrap();
        let ctl = Control::default();
        let tx = Station::at(Geo::new(0., 175.));
        let target = tx.at.destination(90., 1500.);
        let ctx = engine.context(&ctl);
        let start = tx.at.ecef(0.);
        assert!(family(&ctx, start, target, 90., 1, search(0.)).is_empty());
        env.scans.store(0, Ordering::Relaxed);
        let search = Search {
            long_path: false,
            ..Default::default()
        };
        let roots = engine.connect(&tx, target, search, &ctl).unwrap();
        assert_eq!(env.scans.load(Ordering::Relaxed), 3);
        for sign in [-1., 1.] {
            assert!(
                roots.paths.iter().any(|root| root.stationary_seed
                    && root.miss_km <= search.miss_km
                    && (root.hit.launch.az_deg - 90.) * sign > 5.),
                "{roots:?}"
            );
            let launch =
                variational(&ctx, start, target, Launch::new(90. + 10. * sign, 15.), 1).unwrap();
            assert!((launch.az_deg - 90.) * sign > 5.);
        }
    }

    #[test]
    fn shared_guesses_preserve_distinct_chains() {
        struct Count(AtomicUsize);
        impl Medium for Count {
            fn ne(&self, p: Vec3) -> f64 {
                self.0.fetch_add(1, Ordering::Relaxed);
                Chapman::default().ne(p)
            }
            fn stratified(&self) -> bool {
                true
            }
        }
        let counter = Count(AtomicUsize::new(0));
        let engine = Engine::new(
            &counter,
            Settings {
                method: Method::F,
                geometry: Geometry::Volume,
                ..Default::default()
            },
        )
        .unwrap();
        let ctl = Control::default();
        let ctx = engine.context(&ctl);
        let at = Geo::new(0., 175.);
        let start = at.ecef(0.);
        for hops in [1, 2] {
            let target = at.destination(90., 1238.18115646 * hops as f64);
            counter.0.store(0, Ordering::Relaxed);
            let combined = family(&ctx, start, target, 90., hops, search(90.));
            let calls = counter.0.swap(0, Ordering::Relaxed);
            let mut independent = vec![];
            for el in [2., 15., 35., 65., 87.] {
                if let Some(l) = variational(&ctx, start, target, Launch::new(90., el), hops) {
                    if !independent.contains(&l) {
                        independent.push(l)
                    }
                }
            }
            assert_eq!(combined, independent);
            assert_eq!(combined.len(), 2);
            assert!(calls * 2 < counter.0.load(Ordering::Relaxed));
        }
        ctl.cancel();
        assert!(family(&ctx, start, at.destination(90., 1300.), 90., 1, search(90.)).is_empty());
    }

    #[test]
    fn high_low_and_multihop() {
        // Independent spherical invariant quadrature for a Chapman layer.
        // h = ht*(1-t²) removes the turning-point endpoint singularity.
        let layer = Chapman::default();
        let lo = aim(Geometry::Section, &layer, 1238.18115646, 13., 1);
        let hi = aim(Geometry::Section, &layer, 1238.18115646, 32., 1);
        assert!((lo.el_deg - 22.54).abs() < 0.06, "{lo:?}");
        assert!((hi.el_deg - 30.).abs() < 0.02, "{hi:?}");
        let two = aim(Geometry::Volume, &layer, 2. * 1771.5891211, 15., 2);
        assert!((two.el_deg - 12.).abs() < 0.02, "{two:?}");
        assert!((two.az_deg - 90.).abs() < 1e-6);
    }
    #[test]
    fn transverse_gradient_changes_bearing_only_in_volume() {
        struct Tilt;
        impl Medium for Tilt {
            fn ne(&self, p: Vec3) -> f64 {
                Chapman {
                    hm_km: 300. + 0.01 * p.2,
                    ..Default::default()
                }
                .ne(p)
            }
        }
        let flat = aim(Geometry::Sweep, &Tilt, 1500., 15., 1);
        let skew = aim(Geometry::Volume, &Tilt, 1500., 15., 1);
        assert!((flat.az_deg - 90.).abs() < 1e-6);
        assert!((skew.az_deg - 90.).abs() > 0.02, "{skew:?}");
    }
}
