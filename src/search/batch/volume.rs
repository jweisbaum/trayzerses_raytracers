//! Receiver search on the two-dimensional launch surface. A face is a
//! local inverse-map estimate, never a substitute for a verified trajectory.
use super::*;

impl Engine<'_> {
    pub(super) fn spatial_search(&self, options: Search) -> bool {
        self.settings.geometry == Geometry::Volume
            && options.off_gc.max_span_deg > 0.
            // Radial density does not imply radial magnetic dispersion.
            && (!self.env.stratified()
                || self.settings.method.splits_modes(Geometry::Volume)
                    && self.k_mode != Some(Mode::Scalar))
    }
}

pub(super) fn az_delta(to: Launch, from: Launch) -> f64 {
    (to.az_deg - from.az_deg + 180.).rem_euclid(360.) - 180.
}

fn mix(a: Launch, b: Launch, t: f64) -> Launch {
    Launch::new(
        (a.az_deg + az_delta(b, a) * t).rem_euclid(360.),
        a.el_deg + (b.el_deg - a.el_deg) * t,
    )
}

// Dense central fan plus progressively wider guard bands. Keep sampling
// both flanks even if a good central ray has already been found.
fn offsets(search: Search) -> Vec<f64> {
    let cfg = search.off_gc;
    let mut right = vec![0.];
    let mut span = cfg
        .initial_span_deg
        .max(cfg.az_step_deg)
        .min(cfg.max_span_deg);
    // At exactly 180° a shortest signed edge has ambiguous winding.
    let mut step = cfg.az_step_deg.min(90.);
    loop {
        let start = *right.last().unwrap();
        let count = ((span - start) / step).ceil() as usize;
        for i in 1..count {
            right.push(start + step * i as f64);
        }
        right.push(span);
        if span >= cfg.max_span_deg {
            break;
        }
        span = (span * 2.).min(cfg.max_span_deg);
        step = (step * 2.).min(30.);
    }
    right[1..]
        .iter()
        .rev()
        .map(|&a| -a)
        .chain(right.iter().copied())
        .collect()
}

// Retain the best candidate of each resolved family first. A high-count
// mode tree or many nearly identical fold cells must not exhaust the cap
// before a second arc, lateral branch or competing mode gets a chance.
pub(super) fn prioritize(
    mut seeds: Vec<Seed>,
    bearing: f64,
    search: Search,
    limited: &mut bool,
) -> Vec<Seed> {
    let lateral = |s: &Seed| {
        let nominal = bearing + if s.arc > PI * EARTH { 180. } else { 0. };
        let da = az_delta(s.launch, Launch::new(nominal, 0.));
        if da.abs() > 1e-5 {
            da.signum() as i8
        } else {
            0
        }
    };
    // This is only an ordering hint. A nominal launch can still bend
    // sideways, so only the homed geometry determines eligibility.
    match search.off_gc.policy {
        PathPolicy::OffGreatCircleOnly => seeds.sort_by_key(|s| lateral(s) == 0),
        PathPolicy::GreatCircleOnly => seeds.sort_by_key(|s| lateral(s) != 0),
        PathPolicy::Automatic => {}
    }
    let mut first: Vec<Seed> = Vec::new();
    let mut rest = Vec::new();
    // Reserve slots for separated basins before trying secondary estimates
    // within a basin. A second seed nearby can still rescue a close fold.
    for s in seeds {
        if first.len() > search.max_seeds {
            break;
        }
        if first.iter().any(|q| {
            q.modes == s.modes
                && q.arc == s.arc
                && lateral(q) == lateral(&s)
                && az_delta(q.launch, s.launch).abs() < search.off_gc.az_step_deg.min(4.)
                && (q.launch.el_deg - s.launch.el_deg).abs() < search.step_deg.min(2.)
        }) {
            rest.push(s);
        } else {
            first.push(s);
        }
    }
    for s in rest {
        if first.len() > search.max_seeds {
            break;
        }
        if !first.iter().any(|q| {
            q.modes == s.modes
                && q.arc == s.arc
                && az_delta(q.launch, s.launch).abs() < 1e-5
                && (q.launch.el_deg - s.launch.el_deg).abs() < 1e-5
        }) {
            first.push(s);
        }
    }
    if first.len() > search.max_seeds {
        *limited = true;
        first.truncate(search.max_seeds);
    }
    first
}

#[derive(Clone, Copy)]
struct Frame {
    north: Vec3,
    east: Vec3,
    down: Vec3,
    toward_tx: Vec3,
    arc: f64,
}

impl Frame {
    fn new(tx: Geo, target: Geo, arc: f64) -> Self {
        let (north, east, down) = target.ned();
        let (s, c) = target.bearing(tx).to_radians().sin_cos();
        let reverse = if arc > PI * EARTH { -1. } else { 1. };
        Self {
            north,
            east,
            down,
            toward_tx: Vec3(c, s, 0.) * reverse,
            arc,
        }
    }

    // Azimuthal equidistant coordinates at the receiver, in km. Longitude
    // wrapping and polar crossings need no special cases. The far hemisphere
    // would let triangles containing the antipode masquerade as roots.
    fn project(&self, h: &Hit) -> Option<Vec3> {
        // Don't split a bowed short path solely because its accumulated
        // track crossed the half-circumference. Verification checks winding.
        if self.arc > PI * EARTH && h.surface_km < PI * EARTH - 1000. {
            return None;
        }
        let p = h.at.ecef(0.);
        let z = -p.dot(self.down);
        if z <= 0. {
            return None;
        }
        let xy = Vec3(p.dot(self.north), p.dot(self.east), 0.);
        let r = xy.norm();
        Some(if r < 1e-10 {
            xy
        } else {
            xy * (EARTH * r.atan2(z) / r)
        })
    }
}

#[derive(Clone, Copy)]
struct Vertex {
    launch: Launch,
    xy: Option<Vec3>,
}

type Face = [Vertex; 3];
const EDGES: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];

fn area(face: Face) -> Option<f64> {
    let [a, b, c] = face.map(|v| v.xy);
    Some((b? - a?).cross(c? - a?).2)
}

struct Candidate {
    face: Face,
    seed: Seed,
    score: f64,
}

// Invert a triangle containing the origin. Outside the triangle the
// nearest point is on a segment or an isolated surviving vertex. These
// also cover skip edges where a branch vanishes at the other vertices.
fn estimate(
    face: Face,
    folded: bool,
    frame: Frame,
    modes: &[Mode],
    miss: f64,
) -> Option<Candidate> {
    let mut best = f64::INFINITY;
    let mut launch = face[0].launch;
    let mut edge = folded;
    let mut spread = 0_f64;
    for v in face {
        if let Some(p) = v.xy {
            if p.norm() < best {
                best = p.norm();
                launch = v.launch;
            }
        } else {
            edge = true;
        }
    }
    if !best.is_finite() {
        return None;
    }
    let nearest = best;
    for (i, j) in EDGES {
        let (Some(a), Some(b)) = (face[i].xy, face[j].xy) else {
            continue;
        };
        let d = b - a;
        spread = spread.max(d.norm());
        if d.dot(d) <= 1e-14 {
            continue;
        }
        let t = (-a.dot(d) / d.dot(d)).clamp(0., 1.);
        let distance = (a + d * t).norm();
        if distance < best {
            best = distance;
            launch = mix(face[i].launch, face[j].launch, t);
        }
    }
    if let Some(det) = area(face).filter(|d| d.abs() > 1e-10) {
        let [a, b, c] = face.map(|v| v.xy.unwrap());
        let u = c.cross(a).2 / det;
        let v = a.cross(b).2 / det;
        if u >= 0. && v >= 0. && u + v <= 1. {
            let [l, r, t] = face.map(|v| v.launch);
            launch = Launch::new(
                (l.az_deg + u * az_delta(r, l) + v * az_delta(t, l)).rem_euclid(360.),
                l.el_deg + u * (r.el_deg - l.el_deg) + v * (t.el_deg - l.el_deg),
            );
            best = 0.;
        }
    }
    // A crossing of a large jump can be an alias rather than a root.
    // Prefer nearby measured landings and subdivide large/partial faces.
    edge |= spread > 500.;
    // A near-penetration ray can gain several hundred kilometres
    // between the last sampled return and the first escape.
    let partial = face.iter().any(|v| v.xy.is_none());
    let radius = miss
        .max(if partial {
            450.
        } else if edge {
            100.
        } else {
            15.
        })
        .max((0.3 * spread).min(350.));
    // Close to penetration the range derivative can be almost unbounded.
    // Also follow an undershooting return aimed at the receiver even when
    // the last ground probe is outside the normal proximity window.
    let shortfall = partial
        && face.iter().filter_map(|v| v.xy).any(|p| {
            p.dot(frame.toward_tx) > 0.
                && p.cross(frame.toward_tx).norm() <= (frame.arc * 0.08).clamp(50., 250.)
        });
    if !shortfall && (best > radius || nearest > 3000.) {
        return None;
    }
    let score = best * if partial { 0.1 } else { 1. } + 0.002 * nearest + 0.0005 * spread;
    Some(Candidate {
        face,
        seed: Seed {
            launch,
            modes: modes.to_vec(),
            arc: frame.arc,
            stationary: false,
            fallback: false,
            edge,
            initial: None,
        },
        score,
    })
}

struct ArcSearch {
    target: usize,
    frame: Frame,
    cells: Vec<Candidate>,
}

impl ArcSearch {
    fn consider(&mut self, faces: [Face; 2], modes: &[Mode], search: Search) {
        let folded = area(faces[0])
            .zip(area(faces[1]))
            .is_some_and(|(x, y)| x * y <= 0.);
        for face in faces {
            if let Some(candidate) = estimate(face, folded, self.frame, modes, search.miss_km) {
                self.cells.push(candidate);
            }
        }
    }

    fn scan(&mut self, left: &[Trace], right: &[Trace], search: Search, ctl: &Control) {
        // Index the complete mode history once per strip cell. Keep insertion
        // order independent of hash iteration for equal-quality candidates.
        let mut ids = HashMap::new();
        let mut branches = Vec::new();
        // A fixed elevation is a strip of zero height. Reuse each column's
        // sole trace so the bearing edges can still seed a spatial fit.
        for i in 0..left.len().saturating_sub(1).max(1) {
            let j = (i + 1).min(left.len() - 1);
            if ctl.cancelled() {
                return;
            }
            let quad = [&left[i], &right[i], &right[j], &left[j]];
            for (i, ray) in quad.iter().enumerate() {
                for hit in &ray.hits {
                    let Some(xy) = self.frame.project(hit) else {
                        continue;
                    };
                    let modes = hit.history.as_slice();
                    let k = *ids.entry(modes).or_insert_with(|| {
                        branches.push((
                            modes,
                            quad.map(|r| Vertex {
                                launch: r.launch,
                                xy: None,
                            }),
                        ));
                        branches.len() - 1
                    });
                    branches[k].1[i].xy = Some(xy);
                }
            }
            ids.clear();
            for (modes, [a, b, c, d]) in branches.drain(..) {
                self.consider([[a, b, c], [c, d, a]], modes, search);
            }
            // Bound memory even when thousands of fine cells all land
            // inside the miss radius or a polarized branch fans out.
            let keep = search
                .max_seeds
                .saturating_mul(8)
                .saturating_add(search.off_gc.max_extra)
                .max(256);
            if self.cells.len() > keep.saturating_mul(2) {
                self.cells.sort_by(|a, b| a.score.total_cmp(&b.score));
                self.cells.truncate(keep);
            }
        }
    }
}

impl Pilot<'_> {
    pub(super) fn discover_volume(
        &self,
        targets: &mut [Target],
        bearings: &[Bearing],
        angles: &[f64],
    ) {
        let steps = offsets(self.search);
        let chunk = (self.engine.launch_batch_size() / angles.len()).max(1);
        let mut pools: Vec<Vec<(f64, Seed)>> = (0..targets.len()).map(|_| Vec::new()).collect();
        for bearing in bearings {
            let mut arcs: Vec<_> = bearing
                .receivers
                .iter()
                .map(|&(target, arc)| ArcSearch {
                    target,
                    frame: Frame::new(self.tx.at, targets[target].at, arc),
                    cells: Vec::new(),
                })
                .collect();
            let mut previous: Option<PilotColumn> = None;
            // Share each column between receivers on this bearing. Across
            // dispatches only the final column is needed for the next strip.
            for group in steps.chunks(chunk) {
                if self.ctl.cancelled() {
                    return;
                }
                let shots: Vec<_> = group
                    .iter()
                    .flat_map(|&offset| {
                        angles
                            .iter()
                            .map(move |&el| Launch::new((bearing.az + offset).rem_euclid(360.), el))
                    })
                    .collect();
                let (traces, pilot) = self.trace(&shots);
                if self.ctl.cancelled() {
                    return;
                }
                let mut rows = traces.into_iter();
                while rows.len() > 0 {
                    if self.ctl.cancelled() {
                        return;
                    }
                    let mut column =
                        self.column(rows.by_ref().take(angles.len()).collect(), bearing, pilot);
                    for (index, arc) in arcs.iter_mut().enumerate() {
                        let fan = column.for_receiver(index);
                        targets[arc.target].pilot |= pilot;
                        targets[arc.target].limited |= fan.iter().any(|t| !t.complete());
                        if let Some(left) = &mut previous {
                            arc.scan(left.for_receiver(index), fan, self.search, self.ctl);
                        }
                    }
                    previous = Some(column);
                }
            }
            for arc in arcs {
                self.refine(arc, targets, &mut pools);
            }
        }
        for (t, mut pool) in targets.iter_mut().zip(pools) {
            pool.sort_by(|a, b| a.0.total_cmp(&b.0));
            // Thin repeated estimates of the same root at different levels
            // without collapsing high/low pairs on opposite sides of a fold.
            for (_, seed) in pool {
                if !t.seeds.iter().any(|s| {
                    s.arc == seed.arc
                        && s.modes == seed.modes
                        && az_delta(s.launch, seed.launch).abs()
                            < (self.search.off_gc.az_step_deg * 0.35).min(1.)
                        && (s.launch.el_deg - seed.launch.el_deg).abs()
                            < (self.search.step_deg * 0.25).min(0.3)
                }) {
                    t.seeds.push(seed);
                }
            }
        }
    }

    fn refine(&self, mut arc: ArcSearch, targets: &mut [Target], pools: &mut [Vec<(f64, Seed)>]) {
        let cfg = self.search.off_gc;
        let target = &mut targets[arc.target];
        let pool = &mut pools[arc.target];

        let mut remaining = if cfg.adaptive { cfg.max_extra } else { 0 };
        // Bisect the longest edge in normalized launch coordinates. Sharing
        // midpoints keeps the budget in directions, regardless of how many
        // histories return or how many triangles share the same edge.
        const ROUNDS: usize = 6;
        for round in 0..=ROUNDS {
            if self.ctl.cancelled() || arc.cells.is_empty() {
                return;
            }
            arc.cells.sort_by(|a, b| a.score.total_cmp(&b.score));
            let quota = if round == ROUNDS {
                0
            } else {
                remaining.div_ceil(ROUNDS - round)
            };
            let mut shots = Vec::new();
            let mut plans = Vec::new();
            let mut ids = HashMap::new();
            for cell in arc.cells.drain(..) {
                if quota == 0 {
                    pool.push((cell.score, cell.seed));
                    continue;
                }
                let mut face = cell.face;
                let length = |a: Launch, b: Launch| {
                    (az_delta(a, b) / cfg.az_step_deg)
                        .hypot((a.el_deg - b.el_deg) / self.search.step_deg)
                };
                let sizes = EDGES.map(|(i, j)| length(face[i].launch, face[j].launch));
                let k = (0..3)
                    .max_by(|&i, &j| sizes[i].total_cmp(&sizes[j]))
                    .unwrap();
                face.rotate_left(k);
                let mid = mix(face[0].launch, face[1].launch, 0.5);
                let key = (
                    (mid.az_deg * 1e9).round() as u64,
                    (mid.el_deg * 1e9).round() as u64,
                );
                if round < ROUNDS && (shots.len() < quota || ids.contains_key(&key)) {
                    let i = *ids.entry(key).or_insert_with(|| {
                        shots.push(mid);
                        shots.len() - 1
                    });
                    plans.push((i, cell.seed.modes.clone(), face));
                }
                pool.push((cell.score, cell.seed));
            }
            if shots.is_empty() {
                return;
            }
            remaining -= shots.len();

            let limit = self.engine.launch_batch_size();
            for (part, shots) in shots.chunks(limit).enumerate() {
                if self.ctl.cancelled() {
                    return;
                }
                let (traces, pilot) = self.trace(shots);
                if self.ctl.cancelled() {
                    return;
                }
                target.pilot |= pilot;
                target.limited |= traces.iter().any(|t| !t.complete());
                let start = part * limit;
                for &(i, ref modes, [a, b, c]) in &plans {
                    if !(start..start + traces.len()).contains(&i) {
                        continue;
                    }
                    let ray = &traces[i - start];
                    let m = Vertex {
                        launch: ray.launch,
                        xy: ray
                            .hits
                            .iter()
                            .find(|h| h.history == *modes)
                            .and_then(|h| arc.frame.project(h)),
                    };
                    arc.consider([[a, m, c], [m, b, c]], modes, self.search);
                }
            }
        }
    }
}
