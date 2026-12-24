//! An execution failure applies to a batch. An inconclusive orbit stays on
//! the device. Each row owns its own checkpoint, refinement and plot history.
use super::*;
use crate::gpu::{
    batch::{immediate, Wave},
    Kernel,
};
use std::sync::atomic::Ordering::Relaxed;

const HEADER: usize = 44;
const INPUT: usize = 8 + HEADER + 4;
const STEPS: usize = 2048;
// Use the forward solver's budget even when a small configured step
// spans many more dispatches than a normal hop.
const MAX_STEPS: usize = 1_000_000;
const RETRIES: usize = 2;
const TUBE_ANGLE: f64 = 0.0005;

#[derive(Clone, Copy)]
struct Shot {
    start: Vec3,
    direction: Vec3,
    mode: Mode,
}

impl Shot {
    fn input(self, limit: f32, max_km: f64) -> [f32; INPUT] {
        let mut row = [0.; INPUT];
        let Vec3(x, y, z) = self.start;
        let Vec3(u, v, w) = self.direction;
        row[..8].copy_from_slice(&[
            x as f32,
            y as f32,
            z as f32,
            u as f32,
            v as f32,
            w as f32,
            match self.mode {
                Mode::Scalar => 0.,
                Mode::O => 1.,
                Mode::X => -1.,
            },
            (self.start.norm() - EARTH).max(0.) as f32,
        ]);
        // Construct the section normal before reducing coordinates to f32.
        // Near zenith, subtracting two nearly equal f32 products can tilt
        // the integration plane or even project away the radial component.
        let plane = self.start.cross(self.direction);
        let Vec3(a, b, c) = if plane.norm() < 1e-8 {
            Vec3::default()
        } else {
            plane.unit()
        };
        row[INPUT - 1] = max_km as f32;
        row[8 + HEADER..INPUT - 1].copy_from_slice(&[a as f32, b as f32, c as f32]);
        row[8] = -limit;
        row
    }

    // Sample the two orthogonal angular derivatives of a dynamic ray
    // tube. Propagate all four neighbors through their own specular bounces.
    fn tube(self, angle: f64) -> Tube {
        let n = self.start.cross(self.direction);
        let n = if n.norm() > 1e-8 {
            n.unit()
        } else {
            Geo::from_ecef(self.start).ned().1
        };
        let t = n.cross(self.direction);
        let delta = angle
            .min(0.45 * self.direction.dot(self.start.unit()))
            .max(1e-7);
        let shots = [t, -t, n, -n].map(|d| Shot {
            direction: (self.direction + d * delta).unit(),
            ..self
        });
        Tube {
            delta,
            shots,
            live: [true; 4],
        }
    }
}

#[derive(Clone, Copy)]
struct Tube {
    delta: f64,
    shots: [Shot; 4],
    live: [bool; 4],
}

impl Tube {
    // Use the center and the surviving neighbor for a one-sided
    // derivative at a penetration boundary. A lost ray stays excluded at
    // subsequent bounces even though its device slot follows the center.
    fn advance(&mut self, center: &Leg, side: &[Leg]) -> Option<f64> {
        for (i, leg) in side.iter().enumerate() {
            self.live[i] &= leg.stop == Stop::Ground;
            let ray = if self.live[i] { leg } else { center };
            let up = ray.end.unit();
            self.shots[i].start = ray.end;
            self.shots[i].direction = (ray.direction - up * (2. * ray.direction.dot(up))).unit();
        }
        let column = |i: usize| match (self.live[i], self.live[i + 1]) {
            (true, true) => Some((side[i].end - side[i + 1].end) / (2. * self.delta)),
            (true, false) => Some((side[i].end - center.end) / self.delta),
            (false, true) => Some((center.end - side[i + 1].end) / self.delta),
            (false, false) => None,
        };
        let distance = column(0)?
            .cross(column(2)?)
            .dot(center.direction)
            .abs()
            .sqrt();
        distance.is_finite().then_some(distance)
    }
}

// A cache stores unscored, unsubstituted legs. All keys are exact. Even
// nearby directions can be on opposite sides of a penetration boundary.
#[derive(Hash, PartialEq, Eq)]
struct Key {
    state: [u64; 6],
    model: [u64; 4],
    geometry: Geometry,
    mode: Mode,
    paths: bool,
    direct: bool,
    routes: Option<(u64, bool)>,
}
// All interior plot points come directly from the f32 readback. Keep
// those bits in the cache. The launch and projected end remain f64.
struct CachedLeg {
    header: Leg,
    interior: Option<Box<[[f32; 3]]>>,
}
impl CachedLeg {
    fn save(leg: &mut Leg) -> Self {
        let path = std::mem::take(&mut leg.path);
        let header = leg.clone();
        let interior = (path.len() >= 2).then(|| {
            path[1..path.len() - 1]
                .iter()
                .map(|&Vec3(x, y, z)| [x as f32, y as f32, z as f32])
                .collect()
        });
        leg.path = path;
        Self { header, interior }
    }
    fn restore(&self, start: Vec3) -> Leg {
        let mut leg = self.header.clone();
        if let Some(points) = &self.interior {
            leg.path.reserve_exact(points.len() + 2);
            leg.path.push(start);
            leg.path.extend(
                points
                    .iter()
                    .map(|&[x, y, z]| Vec3(x as f64, y as f64, z as f64)),
            );
            leg.path.push(leg.end);
        }
        leg
    }
}

#[derive(Default)]
pub(super) struct Saved {
    legs: std::collections::HashMap<Key, CachedLeg>,
    bytes: usize,
}
struct Job {
    id: usize,
    input: [f32; INPUT],
    segments: usize,
    retry: usize,
    points: Vec<Vec3>,
}

impl Engine<'_> {
    // A None return is reserved for an unavailable execution path. Individual
    // numerical failures are represented by Stop::Numerical inside the batch.
    pub(crate) fn device_batch(
        &self,
        station: &Station,
        launches: &[Launch],
        ctl: &Control,
        s: &Settings,
    ) -> Option<Vec<Trace>> {
        immediate(self.device_wave(station, launches, ctl, s, None))
    }

    pub(super) async fn device_wave(
        &self,
        station: &Station,
        launches: &[Launch],
        ctl: &Control,
        s: &Settings,
        wave: Option<&Wave>,
    ) -> Option<Vec<Trace>> {
        if !self.gpu.enabled(launches.len()) || ctl.cancelled() {
            return None;
        }
        let substitute =
            s.method == Method::G && s.geometry == Geometry::Volume && !self.env.stratified();
        let eligible = matches!(
            s.method,
            Method::A
                | Method::B
                | Method::G
                | Method::H
                | Method::C
                | Method::D
                | Method::E
                | Method::I
                | Method::K
        ) || s.method.magnetic_pilots();
        if !eligible {
            self.gpu
                .issue("method has no matching forward kernel".into());
            return None;
        }
        let scene = self.gpu.field(self)?;
        let ctx = Context {
            env: self.env,
            settings: s,
            control: ctl,
            tables: &self.tables,
        };
        let mut results = Vec::with_capacity(launches.len());
        let tube = s.method == Method::E;
        // Logical wave can span multiple bounded dispatches. Merge all
        // surviving checkpoints before submitting the next wave.
        let resources = crate::BatchResources::current();
        let plotted = s.paths && self.map_routes.is_none();
        let capacity = resources.trace_rows(if plotted { HEADER + 4 } else { HEADER });
        let capacity = (capacity / if tube { 5 } else { 1 })
            .max(1)
            .min(self.launch_batch_size());
        // Four compact probes per returning centre. Keep plots out of all
        // side jobs and honour their own reflection history on later hops.
        for batch in launches.chunks(capacity) {
            let directions = launch_directions(station.at, batch);
            let mut flights: Vec<_> = batch
                .iter()
                .enumerate()
                .map(|(i, &l)| {
                    Flight::new(
                        self,
                        station,
                        l,
                        s,
                        None,
                        directions
                            .get(i)
                            .copied()
                            .unwrap_or_else(|| station.at.direction(l.az_deg, l.el_deg)),
                    )
                })
                .collect();
            let mut neighbors = vec![None; flights.len()];
            loop {
                let mut jobs = Vec::new();
                let mut shots = Vec::new();
                for (id, f) in flights.iter_mut().enumerate() {
                    // All nodes already in the queue are independent. Take a
                    // breadth-first wave, keeping the CPU's branch order.
                    // When exhausted, pop once to account for pruned energy.
                    let width = f
                        .pending
                        .len()
                        .min(s.max_legs.saturating_sub(f.result.legs_evaluated).max(1));
                    for _ in 0..width {
                        let Some(node) = f.pop(ctl, s) else { break };
                        let shot = Shot {
                            start: node.p,
                            direction: node.d,
                            mode: node.mode,
                        };
                        shots.push(shot);
                        jobs.push((id, node));
                    }
                }
                if jobs.is_empty() {
                    break;
                }
                // E adds a tube to a scalar C trajectory. Only the
                // unmodified centre is shared. Probes retain their own
                // angle, reflection history and narrowing decisions.
                let center_settings;
                let center = if substitute || (tube && self.shared.is_some()) {
                    center_settings = Settings {
                        method: Method::C,
                        ..s.clone()
                    };
                    &center_settings
                } else {
                    s
                };
                let centers = self.device_legs(scene, &shots, center, ctl, wave).await?;
                let parts = if tube {
                    let mut probes = Vec::new();
                    for ((&(id, _), shot), center) in jobs.iter().zip(&shots).zip(&centers) {
                        if center.stop == Stop::Ground {
                            let offsets =
                                neighbors[id].get_or_insert_with(|| shot.tube(TUBE_ANGLE));
                            probes.extend_from_slice(&offsets.shots);
                        }
                    }
                    let compact = Settings {
                        paths: false,
                        ..s.clone()
                    };
                    let mut sides = self
                        .device_legs(scene, &probes, &compact, ctl, wave)
                        .await?
                        .into_iter();
                    let mut rows = Vec::with_capacity(5 * centers.len());
                    for center in centers {
                        let ground = center.stop == Stop::Ground;
                        rows.push(center);
                        if ground {
                            rows.extend(sides.by_ref().take(4));
                        } else {
                            rows.extend((0..4).map(|_| Leg::default()));
                        }
                    }
                    self.refine_tubes(scene, &flights, &jobs, &mut neighbors, &mut rows, ctl, wave)
                        .await?;
                    rows
                } else {
                    centers
                };
                let mut parts = parts.into_iter();
                for (id, node) in jobs {
                    let mut part = parts.next().unwrap();
                    if tube {
                        let side: [Leg; 4] = std::array::from_fn(|_| parts.next().unwrap());
                        if part.stop == Stop::Ground {
                            let tube = neighbors[id].as_mut().unwrap();
                            if let Some(distance) = tube.advance(&part, &side) {
                                part.spreading_km = (distance > 1e-4).then_some(distance);
                            } else {
                                part.stop = Stop::Numerical;
                            }
                        }
                    }
                    part.substituted |= substitute;
                    let f = &mut flights[id];
                    match part.stop {
                        Stop::Limit if part.length_km > 0. => {
                            self.gpu.accepted(1);
                            f.accept(node, part, &ctx, None);
                        }
                        Stop::Ground | Stop::Escape => {
                            self.gpu.accepted(1);
                            f.accept(node, part, &ctx, None);
                        }
                        other => {
                            if other != Stop::Cancelled {
                                self.gpu.gpu_unresolved.fetch_add(1, Relaxed);
                            }
                            f.result.stops.push(other);
                        }
                    }
                }
                let done = flights.iter().filter(|f| f.pending.is_empty()).count();
                ctl.report(Stage::Trace, results.len() + done, launches.len());
            }
            results.extend(flights.into_iter().map(|f| f.result));
        }
        Some(results)
    }

    // A returning center can straddle the penetration boundary. Keep its
    // path and narrow the two angular differences together. Reconstruct
    // only the affected neighbors from launch, including all prior bounces.
    async fn refine_tubes(
        &self,
        scene: &[f32],
        flights: &[Flight],
        jobs: &[(usize, Node)],
        tubes: &mut [Option<Tube>],
        parts: &mut [Leg],
        ctl: &Control,
        wave: Option<&Wave>,
    ) -> Option<()> {
        let mut compact = self.settings.clone();
        compact.paths = false;
        // Scalar E advances one non-branching ray per flight in each wave.
        let prior = flights[jobs[0].0].result.hits.len();
        for _ in 0..3 {
            let mut pending = Vec::new();
            for (i, &(id, _)) in jobs.iter().enumerate() {
                let legs = &parts[i * 5..i * 5 + 5];
                if legs[0].stop != Stop::Ground
                    || legs[1..].iter().all(|p| p.stop == Stop::Ground)
                    || tubes[id].unwrap().delta < 1e-5
                {
                    continue;
                }
                let original = Shot {
                    start: flights[id].start,
                    direction: flights[id].launch_dir,
                    mode: Mode::Scalar,
                };
                let smaller = original.tube(tubes[id].unwrap().delta * 0.25);
                tubes[id] = Some(smaller);
                pending.push((i, id));
            }
            if pending.is_empty() || ctl.cancelled() {
                break;
            }
            self.gpu.gpu_retries.fetch_add(pending.len(), Relaxed);
            for hop in 0..=prior {
                if pending.is_empty() || ctl.cancelled() {
                    break;
                }
                let probes: Vec<_> = pending
                    .iter()
                    .flat_map(|&(_, id)| tubes[id].unwrap().shots)
                    .collect();
                let trials = self
                    .device_legs(scene, &probes, &compact, ctl, wave)
                    .await?;
                let mut next = Vec::new();
                for ((i, id), side) in pending.drain(..).zip(trials.chunks_exact(4)) {
                    if hop == prior {
                        parts[i * 5 + 1..i * 5 + 5].clone_from_slice(side);
                    } else {
                        let center = &flights[id].result.hits[hop].legs[hop];
                        if tubes[id].as_mut().unwrap().advance(center, side).is_some() {
                            next.push((i, id));
                        } else {
                            // No valid two-axis derivative through this bounce.
                            for p in &mut parts[i * 5 + 1..i * 5 + 5] {
                                p.stop = Stop::Numerical;
                            }
                        }
                    }
                }
                pending = next;
            }
        }
        Some(())
    }

    async fn device_legs(
        &self,
        scene: &[f32],
        shots: &[Shot],
        s: &Settings,
        ctl: &Control,
        wave: Option<&Wave>,
    ) -> Option<Vec<Leg>> {
        if shots.is_empty() {
            return Some(Vec::new());
        }
        let Some(shared) = &self.shared else {
            return self.orbits(scene, shots, s, ctl, wave).await;
        };
        let magnetic = match s.method {
            Method::C => false,
            Method::D | Method::I => true,
            _ => return self.orbits(scene, shots, s, ctl, wave).await,
        };
        // Only single-frequency ensembles use the unscored-leg cache.
        // A cooperative survey must never suspend with a cache lock held.
        debug_assert!(wave.is_none());
        let route = self.gpu.trace_backend();
        let direct = route == Backend::Wgpu;
        let key = |shot: &Shot, direct: bool| {
            let Vec3(x, y, z) = shot.start;
            let Vec3(a, b, c) = shot.direction;
            Key {
                state: [x, y, z, a, b, c].map(f64::to_bits),
                model: [s.mhz, s.step_km, s.tolerance, s.max_km].map(f64::to_bits),
                geometry: s.geometry,
                mode: shot.mode,
                paths: s.paths,
                direct,
                routes: self.map_routes.map(|t| (t.to_bits(), s.max_hops == 1)),
            }
        };
        // Serialize misses in each family. integrate(C/D/I/G) never asks
        // for another cache, and each dispatch already serializes its device.
        let mut saved = shared.legs[magnetic as usize]
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut missing = Vec::new();
        let mut slots = Vec::new();
        let mut legs = Vec::with_capacity(shots.len());
        for (i, shot) in shots.iter().enumerate() {
            if let Some(leg) = saved.legs.get(&key(shot, direct)) {
                legs.push(leg.restore(shot.start));
            } else {
                missing.push(*shot);
                slots.push(i);
                legs.push(Leg::default());
            }
        }
        if !missing.is_empty() {
            let fresh = immediate(self.orbits(scene, &missing, s, ctl, None))?;
            // The first dispatch can discover that CubeCL cannot open. In
            // that case every successful wave ran on direct wgpu. Never
            // cache a flight that could have switched devices mid-orbit.
            let actual = self.gpu.trace_backend();
            let stable = actual == route || self.gpu.cubecl_unavailable();
            for (i, mut leg) in slots.into_iter().zip(fresh) {
                // Bound retained memory independently of fan or scan size.
                // Leave room for hash table slack and vector allocations.
                let bytes = 2 * std::mem::size_of::<(Key, CachedLeg)>()
                    + leg.path.len() * std::mem::size_of::<[f32; 3]>();
                if stable
                    && matches!(leg.stop, Stop::Ground | Stop::Escape)
                    && !ctl.cancelled()
                    && saved.bytes + bytes <= 128 * 1024 * 1024
                {
                    saved.bytes += bytes;
                    saved.legs.insert(
                        key(&shots[i], actual == Backend::Wgpu),
                        CachedLeg::save(&mut leg),
                    );
                }
                legs[i] = leg;
            }
        }
        self.gpu.reused[direct as usize].fetch_add(shots.len() - missing.len(), Relaxed);
        Some(legs)
    }
    async fn orbits(
        &self,
        scene: &[f32],
        shots: &[Shot],
        s: &Settings,
        ctl: &Control,
        wave: Option<&Wave>,
    ) -> Option<Vec<Leg>> {
        // The map never projects escapes. First resolve compact legs, then
        // recover coordinates for ground contacts alone. Avoid repeating
        // expensive approximation tests: A/B/H already call this routine
        // for their C substitutions and have short native paths.
        if self.map_routes.is_none()
            || s.max_hops > 1
            || !s.paths
            || matches!(s.method, Method::A | Method::B | Method::G | Method::H)
        {
            return self.integrate(scene, shots, s, ctl, None, wave).await;
        }
        let compact = Settings {
            paths: false,
            ..s.clone()
        };
        let mut legs = self
            .integrate(scene, shots, &compact, ctl, None, wave)
            .await?;
        let mut full = Vec::new();
        let mut reduced = Vec::new();
        let mut normals = Vec::new();
        for (i, leg) in legs.iter().enumerate() {
            if leg.stop != Stop::Ground {
                continue;
            }
            let normal = shots[i].start.unit().cross(leg.end.unit());
            // Later landings change the reference plane, and long arcs need
            // ordered points for winding. Preserve all samples in those cases.
            if normal.norm() > 1e-5 && leg.range_km < std::f64::consts::PI * EARTH - 1. {
                reduced.push(i);
                normals.push(normal.unit());
            } else {
                full.push(i);
            }
        }
        if !reduced.is_empty() {
            let rays: Vec<_> = reduced.iter().map(|&i| shots[i]).collect();
            let peaks = self
                .integrate(scene, &rays, s, ctl, Some(&normals), wave)
                .await?;
            for ((i, n), leg) in reduced.into_iter().zip(normals).zip(peaks) {
                let peak = leg
                    .path
                    .iter()
                    .chain([&leg.apex])
                    .map(|p| n.dot(p.unit()).abs())
                    .fold(0., f64::max);
                let cutoff = (self.map_routes.unwrap() / EARTH)
                    .min(std::f64::consts::FRAC_PI_2)
                    .sin();
                // Resolve f32 ties near the user threshold using all the
                // original points. Never combine different endpoint planes.
                if leg.stop != Stop::Ground
                    || (leg.end - legs[i].end).norm() > 1e-6
                    || (peak - cutoff).abs() < 2e-6
                {
                    full.push(i);
                } else {
                    legs[i] = leg;
                }
            }
        }
        if !full.is_empty() {
            let rays: Vec<_> = full.iter().map(|&i| shots[i]).collect();
            let detailed = self.integrate(scene, &rays, s, ctl, None, wave).await?;
            for (i, leg) in full.into_iter().zip(detailed) {
                legs[i] = leg;
            }
        }
        Some(legs)
    }
    async fn integrate(
        &self,
        scene: &[f32],
        shots: &[Shot],
        s: &Settings,
        ctl: &Control,
        planes: Option<&[Vec3]>,
        wave: Option<&Wave>,
    ) -> Option<Vec<Leg>> {
        let step = self.gpu.scene.get()?.as_ref().ok()?.step(s.mhz);
        let kernel = Kernel::orbit(s.method);
        let special = !matches!(kernel, Kernel::Trace);
        let (budget, spacing) = if s.method.magnetic_pilots() {
            (256, 2)
        } else if matches!(s.method, Method::G | Method::H) {
            (16, 1)
        } else {
            (STEPS, 8)
        };
        let stride = HEADER
            + if planes.is_some() {
                3
            } else if s.paths {
                3 * (budget / spacing)
            } else {
                0
            };
        let mut substitutes = Vec::new();
        let mut results = vec![Leg::default(); shots.len()];
        let limit = (s.tolerance / 1e-6).sqrt().clamp(0.0625, 1.) as f32;
        let mut queue: Vec<_> = shots
            .iter()
            .enumerate()
            .map(|(id, shot)| Job {
                id,
                input: shot.input(limit, s.max_km),
                segments: 0,
                retry: 0,
                points: vec![],
            })
            .collect();
        // Fresh launches and continuations interpret the checkpoint words
        // differently. On Intel Metal a restart beside a continuation can
        // read invalid state (WAM-IPE 300°/70°). Batch restarts together
        // after draining live checkpoints, still on the same device.
        let mut restarts = Vec::new();
        while !queue.is_empty() || !restarts.is_empty() {
            if queue.is_empty() {
                queue = std::mem::take(&mut restarts);
            }
            if ctl.cancelled() {
                for job in queue.into_iter().chain(restarts) {
                    results[job.id].stop = Stop::Cancelled;
                }
                break;
            }
            let mut pending = Vec::new();
            let cap = crate::BatchResources::current().trace_rows(stride);
            let cap = self.gpu.batch.as_ref().map_or(cap, |b| b.wave_limit(cap));
            let mut remaining = queue.into_iter();
            while remaining.len() > 0 {
                let queue: Vec<_> = remaining.by_ref().take(cap).collect();
                if ctl.cancelled() {
                    for job in queue {
                        results[job.id].stop = Stop::Cancelled;
                    }
                    continue;
                }
                let mut inputs =
                    Vec::with_capacity((INPUT + if special { 4 } else { 2 }) * queue.len());
                for job in &queue {
                    let offset = inputs.len();
                    inputs.extend_from_slice(&job.input);
                    // The section normal slots are unused in volume mode.
                    if let Some(planes) = planes {
                        let Vec3(x, y, z) = planes[job.id];
                        inputs[offset + 52..offset + 55]
                            .copy_from_slice(&[x as f32, y as f32, z as f32]);
                    }
                    if special {
                        inputs.extend_from_slice(&[
                            s.step_km as f32,
                            s.tolerance as f32,
                            if s.method == Method::G && !self.env.stratified() {
                                2.
                            } else {
                                u8::from(self.env.stratified()) as f32
                            },
                            s.mhz as f32,
                        ]);
                    } else {
                        inputs.extend_from_slice(&[s.mhz as f32, step]);
                    }
                }
                let out = self
                    .gpu
                    .dispatch_wave(
                        kernel,
                        scene,
                        &inputs,
                        stride * queue.len(),
                        queue.len(),
                        wave,
                    )
                    .await?;
                let mut timer = crate::gpu::Timer::start();
                for (mut job, row) in queue.into_iter().zip(out.chunks_exact(stride)) {
                    let id = job.id;
                    let shot = shots[id];
                    // Same model-domain decision as fast::leg. Do not splice
                    // partial trajectories. Restart a full C leg on the GPU.
                    if row[0] == 4.
                        && matches!(s.method, Method::A | Method::B | Method::G | Method::H)
                    {
                        substitutes.push(id);
                        continue;
                    }
                    let is_checkpoint = row[0] == 2.;
                    let steps = row[14] as usize;
                    let done = matches!(row[0], 1.0 | -1.0 | 3.0);
                    let valid = row.iter().all(|x| x.is_finite())
                        && row[15] <= 0.002
                        && (1..=budget).contains(&steps)
                        && (!is_checkpoint || steps == budget);
                    if valid && (done || is_checkpoint) {
                        let count = (steps - usize::from(done)) / spacing;
                        let count = if planes.is_some() {
                            count.min(1)
                        } else {
                            count
                        };
                        let mut ok = true;
                        if s.paths {
                            if job.points.is_empty() {
                                job.points.push(shot.start);
                            }
                            for q in row[HEADER..HEADER + 3 * count].chunks_exact(3) {
                                let p = Vec3(q[0] as f64, q[1] as f64, q[2] as f64);
                                if !(EARTH - 0.002..=EARTH + scene[3] as f64 + 0.002)
                                    .contains(&p.norm())
                                {
                                    ok = false;
                                    break;
                                }
                                job.points.push(p);
                            }
                        }
                        if ok && is_checkpoint {
                            job.segments += 1;
                            if job.segments * budget >= MAX_STEPS || row[7] > 200_000. {
                                results[id].stop = Stop::Limit;
                            } else {
                                job.input[8..8 + HEADER].copy_from_slice(&row[..HEADER]);
                                self.gpu.gpu_continuations.fetch_add(1, Relaxed);
                                pending.push(job);
                            }
                            continue;
                        }
                        if ok && done {
                            if let Some(mut leg) =
                                Self::from_device(&row[..HEADER], shot.start, scene[3] as f64)
                            {
                                leg.steps += job.segments * budget;
                                if s.paths
                                    && (self.map_routes.is_none() || leg.stop == Stop::Ground)
                                {
                                    job.points.push(leg.end);
                                    leg.path = job.points;
                                }
                                results[id] = leg;
                                continue;
                            }
                        }
                    }
                    if job.retry < RETRIES {
                        job.retry += 1;
                        job.input = shot.input(limit * 0.5f32.powi(job.retry as i32), s.max_km);
                        job.points.clear();
                        job.segments = 0;
                        self.gpu.gpu_retries.fetch_add(1, Relaxed);
                        restarts.push(job);
                    }
                }
                timer.mark("assemble_rows");
            }
            queue = pending;
        }
        if !substitutes.is_empty() {
            let selected: Vec<_> = substitutes.iter().map(|&id| shots[id]).collect();
            let scalar = Settings {
                method: Method::C,
                ..s.clone()
            };
            let legs = Box::pin(self.device_legs(scene, &selected, &scalar, ctl, wave)).await?;
            for (id, mut leg) in substitutes.into_iter().zip(legs) {
                leg.substituted = true;
                results[id] = leg;
            }
        }
        Some(results)
    }
    fn from_device(a: &[f32], start: Vec3, top: f64) -> Option<Leg> {
        let stop = if a[0] == 1. {
            Stop::Ground
        } else if a[0] == 3. {
            Stop::Limit
        } else if a[0] == -1. {
            Stop::Escape
        } else {
            return None;
        };
        let vector = |i: usize| Vec3(a[i] as f64, a[i + 1] as f64, a[i + 2] as f64);
        let end = vector(1);
        let dir = vector(4);
        let apex = vector(11);
        let length = a[8] as f64;
        let target = if stop == Stop::Limit {
            end.norm()
        } else if stop == Stop::Ground {
            EARTH
        } else {
            EARTH + top
        };
        // Poorly conditioned or inconsistent device results never continue
        // into the ground and propagation model. Retry on the device.
        if (end.norm() - target).abs() > if stop == Stop::Ground { 0.02 } else { 4. }
            || (stop == Stop::Limit && !(EARTH - 0.002..=EARTH + top + 4.).contains(&target))
            || dir.norm() < 1e-10
            || (stop != Stop::Limit && dir.norm() < 0.1)
            || (stop == Stop::Ground && (dir.norm() - 1.).abs() > 0.002)
            || a[15] > 0.002
            || a[7] <= 0.
            || length <= 0.
            || a[9] < 0.
            || a[10] < 0.
            || length + 0.1 < (end - start).norm()
            || a[14] < 1.
            || a[14] > STEPS as f32
            || apex.norm() < EARTH - 0.002
            || apex.norm() > EARTH + top + 4.
        {
            return None;
        }
        let end = end.unit() * target;
        Some(Leg {
            stop,
            end,
            direction: dir.unit(),
            length_km: length,
            phase_km: a[9] as f64,
            group_km: a[7] as f64,
            range_km: a[10] as f64,
            apex,
            steps: a[14] as usize,
            approximate: true,
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tube_needs_one_ground_neighbor_on_each_axis() {
        let start = Vec3(EARTH, 0., 0.);
        let mut tube = Shot {
            start,
            direction: Vec3(0., 0., 1.),
            mode: Mode::Scalar,
        }
        .tube(TUBE_ANGLE);
        let ray = |x, y| Leg {
            end: Vec3(EARTH, x, y),
            direction: Vec3(-1., 0., 0.),
            stop: Stop::Ground,
            ..Default::default()
        };
        let d = tube.delta;
        let center = ray(0., 0.);
        let mut side = [
            ray(2. * d, 0.),
            ray(-2. * d, 0.),
            ray(0., 8. * d),
            ray(0., -8. * d),
        ];
        side[0].stop = Stop::Escape;
        assert!((tube.advance(&center, &side).unwrap() - 4.).abs() < 1e-8);
        // The unused slot follows the center. Never allow it to contribute
        // to a symmetric derivative on the next bounce.
        side[0] = center.clone();
        assert!((tube.advance(&center, &side).unwrap() - 4.).abs() < 1e-8);
        side[1].stop = Stop::Escape;
        assert!(tube.advance(&center, &side).is_none());
    }
}
