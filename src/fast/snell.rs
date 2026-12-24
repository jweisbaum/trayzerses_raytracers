//! G caches the spherical Snell quadrature. H solves the averaged
//! horizontal equations at fixed radial action (Popov, 2020, eqs. 4–5).
//! In Volume, H resolves the transverse impulse by orbital phase.
//! Both methods use direct quadrature of the supplied radial profiles.
use super::*;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy, Debug, Default)]
struct Point {
    h: f64,
    range: f64,
    group: f64,
    length: f64,
    phase: f64,
    loss: f64,
}
impl Point {
    fn lerp(self, b: Self, t: f64) -> Self {
        let f = |x: f64, y: f64| x + (y - x) * t;
        Self {
            h: f(self.h, b.h),
            range: f(self.range, b.range),
            group: f(self.group, b.group),
            length: f(self.length, b.length),
            phase: f(self.phase, b.phase),
            loss: f(self.loss, b.loss),
        }
    }
}
pub(super) type Key = [u64; 9];
#[derive(Clone, Debug)]
pub(super) struct Ray {
    peak: Point,
    end: Point,
    samples: Vec<Point>,
    ground: bool,
    // Half of the closed action, in km. Variation w.r.t. Q is
    // -range/(4 sqrt(Q)) for a complete hop.
    action: f64,
    mixed: bool,
}
impl Ray {
    fn point(&self, phase: f64) -> Point {
        let r = phase * self.end.range;
        let k = self.samples.partition_point(|n| n.range < r);
        if k == 0 {
            return self.samples[0];
        }
        if k >= self.samples.len() {
            return self.end;
        }
        let (lo, hi) = (self.samples[k - 1], self.samples[k]);
        lo.lerp(hi, ((r - lo.range) / (hi.range - lo.range)).clamp(0., 1.))
    }

    // H keeps the averaged radial action, but a whole-hop average of the
    // transverse gradient starts bending the ray even in the vacuum below
    // the layer. Integrate the heading change over this step only. With
    // ground range x and transverse ground displacement y, Hamilton's
    // equations give d(heading)/dx = (r/R)^2 ∂(n²)/∂y / (2 Q).
    fn transverse_turn(
        &self,
        c: &Context<'_>,
        up: Vec3,
        forward: Vec3,
        q: f64,
        start: f64,
        dt: f64,
    ) -> Result<f64, Stop> {
        let dx = dt * self.end.range;
        let side = up.cross(forward).unit();
        let (sin, cos) = (5. / EARTH).sin_cos();
        let mut probes = [Vec3::default(); 8];
        let mut samples = [0.; 8];
        let mut weights = [0.; 4];
        for (i, (u, w)) in GAUSS.into_iter().enumerate() {
            let r = EARTH + self.point(start + u * dt).h;
            let (s, b) = (u * dx / EARTH).sin_cos();
            let center = (up * b + forward * s) * cos;
            probes[2 * i] = (center + side * sin) * r;
            probes[2 * i + 1] = (center - side * sin) * r;
            weights[i] = w * (r / EARTH).powi(2);
        }
        c.env.ne_batch(&probes, &mut samples);
        let mut gradient = 0.;
        for (pair, w) in samples.chunks_exact(2).zip(weights) {
            gradient += w * (from_density(c, pair[0])? - from_density(c, pair[1])?) / 10.;
        }
        Ok(0.5 * dx * gradient / q)
    }
    fn render(&self, c: &Context<'_>, x: Vec3, d: Vec3, q: f64) -> ResultLeg {
        let mut l = initial(c, x, d);
        let up = x.unit();
        let along = tangent(up, d);
        let pos = |p: Point| {
            let (s, b) = (p.range / EARTH).sin_cos();
            (up * b + along * s) * (EARTH + p.h)
        };
        l.apex = pos(self.peak);
        l.end = pos(self.end);
        l.stop = if self.ground {
            Stop::Ground
        } else {
            Stop::Escape
        };
        l.range_km = self.end.range;
        l.group_km = self.end.group;
        l.phase_km = self.end.phase;
        l.absorption_db = self.end.loss.is_finite().then_some(self.end.loss);
        l.length_km = self.end.length;
        l.steps = self.samples.len().max(1);
        if c.settings.paths {
            l.path.extend(self.samples.iter().skip(1).copied().map(pos));
        }
        let (s, b) = (l.range_km / EARTH).sin_cos();
        let n2 = index(c, l.end)?;
        if n2 <= 0. {
            return Err(Stop::Numerical);
        }
        let n = n2.sqrt();
        let horiz = (q.sqrt() * EARTH / l.end.norm() / n).min(1.);
        let vz = (1. - horiz * horiz).max(0.).sqrt();
        l.direction = (along * b - up * s) * horiz
            + (up * b + along * s) * if self.ground { -vz } else { vz };
        Ok(l)
    }
}

// Only the normalized quadrature rule is shared between jobs. Index by
// panel count, never interpolate between turning radii or neighbouring rays.
struct Panel {
    nodes: [(f64, f64); 4],
    edge: f64,
}
fn rule(count: usize) -> &'static [Panel] {
    static RULES: [OnceLock<Vec<Panel>>; 257] = [const { OnceLock::new() }; 257];
    RULES[count].get_or_init(|| {
        let da = std::f64::consts::FRAC_PI_2 / count as f64;
        (0..count)
            .map(|i| Panel {
                nodes: GAUSS.map(|(u, _)| ((i as f64 + u) * da).sin_cos()),
                edge: ((i + 1) as f64 * da).sin().powi(2),
            })
            .collect()
    })
}

// Scratch space belongs to one ray. For a Newton solve the survey grid
// and physical column are fixed. Reuse only these raw density samples,
// rebracketing and integrating with the new Q every time.
const BATCH: usize = 16;
#[derive(Default)]
struct Work {
    survey: Vec<[f64; BATCH]>,
    heights: Vec<f64>,
    densities: Vec<f64>,
}
fn next_height(low: f64, top: f64, limit: f64) -> f64 {
    let step: f64 = if (83.0..148.0).contains(&low) {
        0.5
    } else {
        2.
    };
    (low + step.min(limit)).min(top)
}
struct Column<'a, 'b> {
    c: &'a Context<'b>,
    up: Vec3,
    q: f64,
}
impl Column<'_, '_> {
    fn radial(&self, h: f64) -> Result<f64, Stop> {
        let r = EARTH + h;
        Ok(index(self.c, self.up * r)? - self.q * (EARTH / r).powi(2))
    }

    fn orbit(&self, h0: f64, paths: bool) -> Result<Ray, Stop> {
        self.integrate(h0, paths, &mut Work::default(), false)
    }
    fn integrate(&self, h0: f64, paths: bool, work: &mut Work, reuse: bool) -> Result<Ray, Stop> {
        let c = self.c;
        let top = c.env.top_km();
        let mut lo = h0;
        let mut hi = top;
        let mut ground = false;
        let mut mixed = false;
        let mut max_x: f64 = 0.;
        let mut count = 0;
        let mut last = self.radial(h0)?;
        let mut prior = (lo, last);
        let mut chunk = [0.; BATCH];
        let limit = c.settings.step_km.max(0.1);
        while lo < top {
            if count % BATCH == 0 {
                if c.control.cancelled() {
                    return Err(Stop::Cancelled);
                }
                if let Some(saved) = work.survey.get(count / BATCH) {
                    chunk = *saved;
                } else {
                    let mut heights = [0.; BATCH];
                    let mut z = lo;
                    let mut len = 0;
                    for h in &mut heights {
                        z = next_height(z, top, limit);
                        *h = z;
                        len += 1;
                        if z == top {
                            break;
                        }
                    }
                    c.env.ne_column(self.up, &heights[..len], &mut chunk[..len]);
                    if reuse && work.survey.len() < 128 {
                        work.survey.push(chunk)
                    }
                }
            }
            let mut probe = next_height(lo, top, limit);
            // Validate just the samples consumed before the first turn.
            let n2 = from_density(c, chunk[count % BATCH])?;
            let mut radial = n2 - self.q * (EARTH / (EARTH + probe)).powi(2);
            count += 1;
            // Near the penetration frequency two simple roots can fall
            // between successive samples. Check a resolved minimum before
            // accepting escape or tracing beyond the first accessible turn.
            if prior.1 > last && radial > last && last < (prior.1 + radial - 2. * last).max(1e-7) {
                let (mut a, mut b) = (prior.0, probe);
                for _ in 0..34 {
                    let third = (b - a) / 3.;
                    if self.radial(a + third)? < self.radial(b - third)? {
                        b -= third;
                    } else {
                        a += third;
                    }
                }
                let mid = 0.5 * (a + b);
                let min = self.radial(mid)?;
                if min.abs() < 1e-11 {
                    return Err(Stop::Numerical);
                }
                if min < 0. {
                    lo = prior.0;
                    probe = mid;
                    radial = min;
                }
            }
            if radial <= 0. {
                hi = probe;
                for _ in 0..42 {
                    let mid = (lo + hi) * 0.5;
                    if self.radial(mid)? > 0. {
                        lo = mid
                    } else {
                        hi = mid
                    }
                }
                if self.radial((hi - 0.001).max(h0))? < 1e-9 {
                    return Err(Stop::Numerical); // glancing double root
                }
                ground = true;
                break;
            }
            let x = 1. - radial - self.q * (EARTH / (EARTH + probe)).powi(2);
            if x < max_x - 0.008 {
                mixed = true
            }
            max_x = max_x.max(x);
            prior = (lo, last);
            last = radial;
            lo = probe;
        }
        // Radial momentum w, horizontal normalized angular momentum sqrt(Q).
        // Integrate ds=dh/w. sin² clustering removes the square-root
        // singularity at the turn as well as the horizontal launch limit.
        let mut pt = Point {
            h: h0,
            ..Point::default()
        };
        let panels = (((hi - h0) / 6.).ceil() as usize).clamp(32, 256);
        let mut samples = if paths {
            Vec::with_capacity(2 * panels + 2)
        } else {
            vec![]
        };
        if paths {
            samples.push(pt)
        }
        let mut action = 0.;
        let dz = hi - h0;
        let da = std::f64::consts::FRAC_PI_2 / panels as f64;
        let grid = rule(panels);
        work.heights.clear();
        work.heights.reserve(4 * panels);
        for panel in grid {
            for (s, _) in panel.nodes {
                work.heights.push(h0 + dz * s * s)
            }
        }
        work.densities.resize(work.heights.len(), 0.);
        c.env.ne_column(self.up, &work.heights, &mut work.densities);
        for (i, panel) in grid.iter().enumerate() {
            if i % 16 == 0 && c.control.cancelled() {
                return Err(Stop::Cancelled);
            }
            for (j, &(s, b)) in panel.nodes.iter().enumerate() {
                let k = i * 4 + j;
                let r = EARTH + work.heights[k];
                let ratio = (EARTH / r).powi(2);
                let n2 = from_density(c, work.densities[k])?;
                let w2 = n2 - self.q * ratio;
                if w2 <= 0. {
                    return Err(Stop::Numerical);
                }
                let ds = GAUSS[j].1 * dz * 2. * s * b * da / w2.sqrt();
                pt.group += ds;
                pt.length += ds * n2.sqrt();
                pt.phase += ds * n2;
                pt.range += ds * ratio * self.q.sqrt();
                pt.loss += loss(c, self.up * r, n2, ds)?;
                action += ds * w2;
            }
            pt.h = h0 + dz * panel.edge;
            if paths {
                samples.push(pt)
            }
        }
        let peak = pt;
        if ground {
            // Only the common part of the up- and down-leg is symmetric
            // when launching above ground.
            if paths {
                for i in (0..panels).rev() {
                    let mut q = samples[i].lerp(peak, 2.);
                    q.h = samples[i].h;
                    samples.push(q)
                }
            }
            pt = Point::default().lerp(peak, 2.);
            pt.h = h0;
            if h0 > 0. {
                // Integrate short extra descent with a separate quadrature.
                let dh = h0 / 8.;
                for i in 0..8 {
                    for (u, w) in GAUSS {
                        let z = h0 - (i as f64 + u) * dh;
                        let ratio = (EARTH / (EARTH + z)).powi(2);
                        let n2 = index(c, self.up * (EARTH + z))?;
                        let w2 = n2 - self.q * ratio;
                        if w2 <= 0. {
                            return Err(Stop::Numerical);
                        }
                        let ds = w * dh / w2.sqrt();
                        pt.loss += loss(c, self.up * (EARTH + z), n2, ds)?;
                        pt.group += ds;
                        pt.phase += ds * n2;
                        pt.length += ds * n2.sqrt();
                        pt.range += ds * ratio * self.q.sqrt();
                    }
                }
                pt.h = 0.;
                if paths {
                    samples.push(pt)
                }
            }
        }
        if !pt.group.is_finite() || pt.group > 80_200. {
            return Err(Stop::Numerical);
        }
        Ok(Ray {
            peak,
            end: pt,
            samples,
            ground,
            action,
            mixed,
        })
    }
}

fn invariant(c: &Context<'_>, x: Vec3, d: Vec3) -> Result<(f64, f64), Stop> {
    let h0 = (x.norm() - EARTH).max(0.);
    let h0 = if h0 < 1e-8 { 0. } else { h0 };
    let n2 = index(c, x)?;
    if n2 <= 0. || x.dot(d) < -1e-6 || h0 >= c.env.top_km() {
        return Err(Stop::Numerical);
    }
    let q = n2 * (x.unit().cross(d).norm() * (1. + h0 / EARTH)).powi(2);
    Ok((h0, q))
}

fn node(c: &Context<'_>, up: Vec3, h0: f64, q: f64, paths: bool) -> Result<Arc<Ray>, Stop> {
    // Horizontal covariance is valid only for a declared radial medium.
    // Otherwise reuse the starting orbit at the exact launch column and
    // exact Q; every midpoint and arrival column is checked independently.
    let (up, q) = if c.env.stratified() {
        (Vec3(1., 0., 0.), (q * 1e13).round() / 1e13)
    } else {
        (up, q)
    };
    let key = [
        c.env as *const dyn Medium as *const () as usize as u64,
        c.settings.mhz.to_bits(),
        c.settings.step_km.to_bits(),
        h0.to_bits(),
        q.to_bits(),
        paths as u64,
        up.0.to_bits(),
        up.1.to_bits(),
        up.2.to_bits(),
    ];
    let bucket = &c.tables.radial[shard(q.to_bits())];
    if let Some(r) = bucket.lock().unwrap().get(&key) {
        c.tables.hits.fetch_add(1, Ordering::Relaxed);
        return Ok(Arc::clone(r));
    }
    c.tables.misses.fetch_add(1, Ordering::Relaxed);
    let result = Arc::new(Column { c, up, q }.orbit(h0, paths)?);
    let mut table = bucket.lock().unwrap();
    if table.len() < 2048 / SHARDS {
        table.insert(key, Arc::clone(&result));
    }
    Ok(result)
}

pub(super) fn table(c: &Context<'_>, x: Vec3, d: Vec3) -> ResultLeg {
    let (h0, q) = invariant(c, x, d)?;
    let up = x.unit();
    if c.env.stratified() {
        // Exact sparse nodes preserve isolated folds and never interpolate
        // between an escaped and a returning ray. Fan rotations reuse nodes.
        return node(c, up, h0, q, c.settings.paths)?.render(c, x, d, q);
    }
    let a = node(c, up, h0, q, false)?;
    let (s, b) = (0.5 * a.end.range / EARTH).sin_cos();
    let mid = up * b + tangent(up, d) * s;
    let m = Column { c, up: mid, q }.orbit(h0, c.settings.paths)?;
    if a.ground != m.ground || (m.end.range - a.end.range).abs() > 0.08 * a.end.range + 10. {
        return Err(Stop::Numerical);
    }
    let hit = m.render(c, x, d, q)?;
    let end = Column {
        c,
        up: hit.end.unit(),
        q,
    }
    .orbit(h0, false)?;
    if m.ground != end.ground || (end.end.range - m.end.range).abs() > 0.08 * m.end.range + 10. {
        return Err(Stop::Numerical);
    }
    Ok(hit)
}

/// Solve I(up,Q)=I_launch with dI/dQ=-half_range/(2 sqrt Q).
/// If the lower turn moves above ground, hand off from launch to the
/// unrestricted solver. This reduced model never declares a duct a landing.
fn solve(
    c: &Context<'_>,
    up: Vec3,
    paths: bool,
    mut q: f64,
    target: f64,
    work: &mut Work,
) -> Result<(f64, Ray), Stop> {
    work.survey.clear();
    for _ in 0..6 {
        if !(1e-6..1.).contains(&q) {
            return Err(Stop::Numerical);
        }
        let ray = Column { c, up, q }.integrate(0., paths, work, true)?;
        if !ray.ground || ray.peak.h < 165. || ray.mixed {
            return Err(Stop::Numerical);
        }
        let residual = ray.action - target;
        if residual.abs() < 1e-5 * target.max(1.) {
            return Ok((q, ray));
        }
        q += 2. * q.sqrt() * residual / ray.peak.range;
    }
    Err(Stop::Numerical)
}

pub(super) fn averaged(c: &Context<'_>, x: Vec3, d: Vec3) -> ResultLeg {
    let (h0, q0) = invariant(c, x, d)?;
    let mut up = x.unit();
    let mut fwd = tangent(up, d);
    let column = Column { c, up, q: q0 };
    if c.env.stratified() {
        return node(c, up, h0, q0, c.settings.paths)?.render(c, x, d, q0);
    }
    // The action belongs to the complete ground-to-ground orbit. A real
    // station can sit above the orbit's base and starts at positive phase.
    if !(1e-6..1.).contains(&q0) || column.radial(0.)? <= 0. {
        return Err(Stop::Numerical);
    }
    let first = node(c, up, 0., q0, h0 > 0.)?;
    if !first.ground || first.mixed || first.peak.h < 165. || h0 >= first.peak.h {
        return Err(Stop::Numerical);
    }
    let phase0 = if h0 > 0. {
        let k = first.samples[..=first.samples.len() / 2].partition_point(|p| p.h < h0);
        let (a, b) = (first.samples[k - 1], first.samples[k]);
        a.lerp(b, (h0 - a.h) / (b.h - a.h)).range / first.end.range
    } else {
        0.
    };
    let mut l = initial(c, x, d);
    let mut q = q0;
    // Horizontal eikonal |P|²=Q. A fixed fraction of the local action-angle
    // period advances each step. Symmetric drift/kick in an ECEF tangent
    // frame avoids both pole singularities and longitude discontinuities.
    let parts = 12;
    let mut range = first.end.range;
    let phase = |step: usize| {
        let t = step as f64 / parts as f64;
        if t < 0.5 {
            t + (1. - 2. * t) * phase0
        } else {
            t
        }
    };
    let mut work = Work::default();
    for step in 0..parts {
        let dt = phase(step + 1) - phase(step);
        let (s, b) = (0.5 * dt * range / EARTH).sin_cos();
        let mid = up * b + fwd * s;
        let (next, orbit) = solve(c, mid, true, q, first.action, &mut work)?;
        if (next - q0).abs() > 0.06
            || (orbit.end.range - range).abs() > 0.06 * range + 2.
            || (orbit.peak.h - first.peak.h).abs() > 30.
        {
            return Err(Stop::Numerical);
        }
        range = orbit.end.range;
        q = next;
        let dx = dt * range;
        let dy = if c.settings.geometry == Geometry::Volume {
            orbit.transverse_turn(c, up, fwd, q, phase(step), dt)?
        } else {
            0.
        };
        if dy.abs() > 0.025 {
            return Err(Stop::Numerical);
        }
        let (s, b) = (0.5 * dx / EARTH).sin_cos();
        let center = up * b + fwd * s;
        let heading = fwd * b - up * s;
        let f = heading * dy.cos() + center.cross(heading) * dy.sin();
        up = (center * b + f * s).unit();
        fwd = (f * b - center * s).unit();
        let a = orbit.point(phase(step));
        let z = orbit.point(phase(step + 1));
        l.range_km += dx;
        l.phase_km += z.phase - a.phase;
        l.absorption_db = l
            .absorption_db
            .map(|v| v + (z.loss - a.loss))
            .filter(|v| v.is_finite());
        l.group_km += z.group - a.group;
        l.length_km += z.length - a.length;
        l.end = up * (EARTH + z.h);
        if l.end.norm() > l.apex.norm() {
            l.apex = l.end
        }
        if c.settings.paths {
            l.path.push(l.end)
        }
        l.steps += 1;
    }
    let (q, _) = solve(c, up, false, q, first.action, &mut work)?;
    let n2 = index(c, up * EARTH)?;
    if n2 <= q {
        return Err(Stop::Numerical);
    }
    l.direction = (fwd * q.sqrt() - up * (n2 - q).sqrt()).unit();
    l.stop = Stop::Ground;
    Ok(l)
}

#[cfg(test)]
mod tests {
    use super::*;
    // The two roots at 100.19 km and 100.23 km both fall between the
    // regular 100.0 km and 100.5 km survey points.
    struct Grazing(f64);
    impl Medium for Grazing {
        fn ne(&self, x: Vec3) -> f64 {
            let h = x.norm() - EARTH;
            let center = 100.21_f64;
            let q = 0.25;
            let radial = (1. - q) * ((h - center).powi(2) - self.0.powi(2))
                / (center.powi(2) - self.0.powi(2));
            let index = q * (EARTH / x.norm()).powi(2) + radial;
            1.24e10 * 14f64.powi(2) * (1. - index).max(0.)
        }
    }
    #[test]
    fn resolve_turn_pair_and_reject_double_root() {
        let check = |width| {
            let c = Context {
                env: &Grazing(width),
                control: &Control::default(),
                settings: &Settings::default(),
                tables: &Tables::default(),
            };
            Column {
                c: &c,
                up: Vec3(1., 0., 0.),
                q: 0.25,
            }
            .orbit(0., false)
        };
        let r = check(0.02).unwrap();
        assert!(r.ground);
        assert!((r.peak.h - 100.19).abs() < 1e-6);
        assert_eq!(check(0.).unwrap_err(), Stop::Numerical);
    }
}
