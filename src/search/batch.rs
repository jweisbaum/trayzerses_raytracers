//! Receiver searches with shared launch directions and optional device pilots.
use super::*;
mod volume;
use rayon::prelude::*;
use std::{
    collections::HashMap,
    f64::consts::TAU,
    sync::atomic::{AtomicUsize, Ordering},
};

fn distinct_seeds(mut seeds: Vec<Seed>, options: Search, limited: &mut bool) -> Vec<Seed> {
    seeds.sort_by(|a, b| {
        a.fallback
            .cmp(&b.fallback)
            .then(a.modes.len().cmp(&b.modes.len()))
            .then(a.launch.el_deg.total_cmp(&b.launch.el_deg))
    });
    // Elevation ties need not be adjacent within one mode family. Scan
    // only the recent elevation window, preserving the first seed.
    let mut distinct: Vec<Seed> = Vec::with_capacity(seeds.len().min(options.max_seeds));
    for seed in seeds {
        let duplicate = distinct
            .iter()
            .rev()
            .take_while(|s| {
                s.fallback == seed.fallback
                    && s.modes.len() == seed.modes.len()
                    && seed.launch.el_deg - s.launch.el_deg < 1e-5
            })
            .any(|s| {
                s.modes == seed.modes
                    && s.arc == seed.arc
                    && (s.launch.az_deg - seed.launch.az_deg).abs() < 1e-5
            });
        if duplicate {
            continue;
        }
        if distinct.len() == options.max_seeds {
            *limited = true;
            break;
        }
        distinct.push(seed)
    }
    distinct
}

fn unique_paths(mut paths: Vec<Connection>) -> Vec<Connection> {
    paths.sort_by(|a, b| a.miss_km.total_cmp(&b.miss_km));
    let mut unique: Vec<Connection> = vec![];
    for p in paths {
        if !unique.iter().any(|q| {
            p.hit.history == q.hit.history
                && p.long_path == q.long_path
                && (p.hit.launch.el_deg - q.hit.launch.el_deg).abs() < 0.005
                // At a nearly penetrating root the remaining endpoint miss
                // can account for the entire difference in launch bearing.
                && volume::az_delta(p.hit.launch, q.hit.launch).abs()
                    < 0.00573 + ((p.miss_km+q.miss_km) / p.hit.surface_km.max(1.)).to_degrees().min(0.03)
                // Numerical scatter of an almost penetrating branch can
                // change delay by the remaining endpoint uncertainty.
                && (p.hit.group_km - q.hit.group_km).abs() < 0.1
                    + p.miss_km*(p.hit.group_km/p.hit.surface_km.max(1.)).clamp(1.,2.)
                    + q.miss_km*(q.hit.group_km/q.hit.surface_km.max(1.)).clamp(1.,2.)
        }) {
            unique.push(p)
        }
    }
    unique.sort_by(|a, b| {
        a.hit
            .surface_km
            .total_cmp(&b.hit.surface_km)
            .then(a.hit.launch.el_deg.total_cmp(&b.hit.launch.el_deg))
    });
    unique
}
struct Target {
    at: Geo,
    seeds: Vec<Seed>,
    limited: bool,
    pilot: bool,
    arcs: [ArcDiagnostics; 2],
}
impl Target {
    fn new(at: Geo) -> Self {
        Self {
            at,
            seeds: vec![],
            limited: false,
            pilot: false,
            arcs: Default::default(),
        }
    }

    fn arcs(
        &self,
        tx: Geo,
        settings: &Settings,
        search: Search,
    ) -> impl Iterator<Item = (f64, f64)> {
        let d = tx.distance(self.at);
        let bearing = tx.bearing(self.at);
        let max = settings.max_km;
        [
            (bearing, d),
            ((bearing + 180.).rem_euclid(360.), TAU * EARTH - d),
        ]
        .into_iter()
        .take(if search.long_path { 2 } else { 1 })
        .filter(move |&(_, arc)| arc <= max)
    }

    // Preserve all sampled hop and mode histories. A nearest approach to
    // the receiver also seeds a pair near a skip boundary with no crossing.
    fn collect(&mut self, fan: &[Trace], arc: f64, options: Search, reuse: bool, single_arc: bool) {
        let stats = &mut self.arcs[usize::from(arc > PI * EARTH)];
        for (i, t) in fan.iter().enumerate() {
            self.limited |= !t.complete();
            for h in &t.hits {
                let d = h.surface_km;
                let (min, max) = stats.range_km.unwrap_or((d, d));
                stats.range_km = Some((min.min(d), max.max(d)));
                let neighbour = |k: usize| fan.get(k)?.hits.iter().find(|x| x.history == h.history);
                let prev = i.checked_sub(1).and_then(neighbour);
                let next = neighbour(i + 1);
                let delta = h.surface_km - arc;
                let mut launch = t.launch;
                let bracket = next.filter(|q| (q.surface_km - arc) * delta < 0.);
                if let Some(q) = bracket {
                    launch.el_deg +=
                        delta / (h.surface_km - q.surface_km) * (q.launch.el_deg - launch.el_deg);
                } else if delta.abs() > options.miss_km
                    && [prev, next]
                        .into_iter()
                        .flatten()
                        .any(|p| (p.surface_km - arc).abs() < delta.abs())
                {
                    continue;
                }
                self.seeds.push(Seed {
                    launch,
                    modes: h.history.clone(),
                    arc,
                    stationary: false,
                    fallback: single_arc && bracket.is_none() && delta.abs() > options.miss_km,
                    edge: next.is_none(),
                    initial: (reuse && h.launch == launch).then(|| h.clone()),
                });
            }
        }
    }
}

struct Bearing {
    az: f64,
    receivers: Vec<(usize, f64)>,
}

fn elevations(step: f64) -> Vec<f64> {
    let mut a = vec![0.1];
    let mut e = step * 0.5;
    while e < 90. {
        a.push(e);
        e += step;
    }
    a.sort_by(f64::total_cmp);
    a.dedup();
    a
}

// Compare only rays with the same hop count and polarization history.
fn neighbours(fan: &[Trace], i: usize, h: &Hit) -> (Option<f64>, Option<f64>) {
    let range = |k: usize| {
        fan.get(k)?
            .hits
            .iter()
            .find(|q| q.history == h.history)
            .map(|q| q.surface_km)
    };
    (i.checked_sub(1).and_then(range), range(i + 1))
}

// A single interval can contain two roots near a fold. Refresh suspect
// samples with the native method before selecting seeds. H, O and P
// have different propagation equations from their launch predictors.
fn guards(fan: &[Trace], targets: &[(usize, f64)], method: Method) -> Vec<usize> {
    let mut revisit = vec![false; fan.len()];
    let gradient = matches!(method, Method::O | Method::P);
    let different_model = method == Method::H || gradient;
    for (i, t) in fan.iter().enumerate() {
        for h in &t.hits {
            let (left, right) = neighbours(fan, i, h);
            let d = h.surface_km;
            let fold = match (left, right) {
                (Some(a), Some(b)) => (d - a) * (d - b) >= 0.,
                _ => true,
            };
            let radius = if different_model {
                0.08 * d + 20.
            } else {
                10. * h.hops as f64
            };
            if targets.iter().any(|&(_, arc)| {
                (d - arc).abs() <= radius && (fold || different_model || method == Method::J)
                    || different_model && right.is_some_and(|r| (d - arc) * (r - arc) <= 0.)
                    // A change in the wave angle convention can move the
                    // last returning elevation across a whole launch bin.
                    || gradient && right.is_none() && d < arc
            }) {
                let padding = if gradient { 2 } else { 1 };
                let end = (i + 1 + padding).min(fan.len());
                revisit[i.saturating_sub(padding)..end].fill(true);
            }
        }
    }
    revisit
        .into_iter()
        .enumerate()
        .filter_map(|(i, b)| b.then_some(i))
        .collect()
}

// J corrects pilot samples around a possible fold. Each receiver must
// see exactly its own guard set. Compute the union once, then swap only
// the requested samples into the column without cloning whole fans.
struct PilotColumn {
    rows: Vec<Trace>,
    swaps: Vec<(usize, Trace)>,
    sets: Vec<Vec<usize>>,
    active: Option<usize>,
}
impl PilotColumn {
    fn for_receiver(&mut self, receiver: usize) -> &[Trace] {
        if !self.sets.is_empty() && self.active != Some(receiver) {
            for id in self.active.into_iter().chain([receiver]) {
                for &index in &self.sets[id] {
                    let (i, other) = &mut self.swaps[index];
                    std::mem::swap(&mut self.rows[*i], other);
                }
            }
            self.active = Some(receiver);
        }
        &self.rows
    }
}

struct Pilot<'a> {
    engine: &'a Engine<'a>,
    tx: &'a Station,
    ctl: &'a Control,
    scan: &'a Settings,
    search: Search,
    device: bool,
}

impl Pilot<'_> {
    // Near grazing incidence an entire returning band can fit between two
    // escaping launches. Elsewhere concentrate extra shots at the ends of
    // each hop/mode family and on both sides of its range extrema.
    fn refine_section(&self, fan: &mut Vec<Trace>, bearing: &Bearing) {
        const STEP: f64 = 0.1;
        if self.scan.geometry != Geometry::Section || self.search.step_deg <= STEP {
            return;
        }
        let mut refine = vec![false; fan.len()];
        for (i, t) in fan.iter().enumerate() {
            if t.launch.el_deg < 3. && t.hits.is_empty() {
                refine[i] = true;
            }
            for h in &t.hits {
                let d = h.surface_km;
                let (left, right) = neighbours(fan, i, h);
                let fold = matches!((left, right), (Some(a), Some(b)) if (d - a) * (d - b) >= 0.);
                // As in the volume search, keep undershooting edges even
                // far from the target. Range can soar just before escape.
                let near = bearing
                    .receivers
                    .iter()
                    .any(|&(_, arc)| (d - arc).abs() <= 450.);
                if near && i > 0 && (left.is_none() || fold) {
                    refine[i - 1] = true;
                }
                if near && fold
                    || right.is_none()
                        && (near || bearing.receivers.iter().any(|&(_, arc)| d < arc))
                {
                    refine[i] = true;
                }
            }
        }
        let mut extra = Vec::new();
        for (pair, needed) in fan.windows(2).zip(refine) {
            if !needed {
                continue;
            }
            let start = pair[0].launch;
            let width = pair[1].launch.el_deg - start.el_deg;
            let pieces = (width / STEP).ceil().min(10.) as usize;
            for k in 1..pieces {
                extra.push(Launch::new(
                    start.az_deg,
                    start.el_deg + width * k as f64 / pieces as f64,
                ));
            }
        }
        if !extra.is_empty() && !self.ctl.cancelled() {
            fan.extend(self.trace(&extra).0);
            fan.sort_by(|a, b| a.launch.el_deg.total_cmp(&b.launch.el_deg));
        }
    }

    fn trace(&self, shots: &[Launch]) -> (Vec<Trace>, bool) {
        self.ctl.report(Stage::Trace, 0, shots.len());
        if self.device {
            if let Some(traces) =
                self.engine
                    .pilot_fan(self.tx, shots, self.ctl, self.scan.max_hops)
            {
                return (traces, true);
            }
        }
        if self.engine.gpu.deny_fallback() {
            return (Vec::new(), false);
        }
        (
            self.engine.cpu_batch(self.tx, shots, self.ctl, self.scan),
            false,
        )
    }

    fn column(&self, rows: Vec<Trace>, b: &Bearing, accelerated: bool) -> PilotColumn {
        let mut column = PilotColumn {
            rows,
            swaps: vec![],
            sets: vec![],
            active: None,
        };
        if !accelerated || self.engine.device_orbit() {
            return column;
        }
        let method = self.engine.settings.method;
        let checks = guards(&column.rows, &b.receivers, method);
        if checks.is_empty() {
            return column;
        }
        column.swaps = checks
            .par_iter()
            .map(|&i| {
                let exact =
                    self.engine
                        .run(self.tx, column.rows[i].launch, self.ctl, self.scan, None);
                (i, exact)
            })
            .collect();
        if method == Method::J && b.receivers.len() > 1 {
            column.sets = b
                .receivers
                .iter()
                .map(|r| {
                    guards(&column.rows, std::slice::from_ref(r), method)
                        .into_iter()
                        .map(|i| checks.binary_search(&i).expect("guard in union"))
                        .collect()
                })
                .collect();
        } else {
            for (i, exact) in column.swaps.drain(..) {
                column.rows[i] = exact;
            }
        }
        column
    }
}

impl Connections {
    fn filter_terrain(&mut self, tx: &Station, rx: Option<&Station>) {
        self.paths.retain(|p| {
            let clear = p.hit.clears_terrain(tx, rx);
            if !clear {
                self.arcs[usize::from(p.long_path)].terrain_blocked += 1;
            }
            clear
        });
    }
}

impl Engine<'_> {
    /// Home to a receiver with its own optional terrain profile.
    pub fn connect_station(
        &self,
        tx: &Station,
        rx: &Station,
        options: Search,
        ctl: &Control,
    ) -> Result<Connections, Error> {
        rx.validate(self.settings.mhz)?;
        self.connect_endpoint(tx, rx.at, Some(rx), options, ctl)
    }

    /// Find arrivals for a coordinate with unknown receiver terrain.
    pub fn connect(
        &self,
        tx: &Station,
        target: Geo,
        options: Search,
        ctl: &Control,
    ) -> Result<Connections, Error> {
        self.connect_endpoint(tx, target, None, options, ctl)
    }

    fn connect_endpoint(
        &self,
        tx: &Station,
        target: Geo,
        rx: Option<&Station>,
        options: Search,
        ctl: &Control,
    ) -> Result<Connections, Error> {
        self.validate_search(tx, &[target], options)?;
        // A blocked probe can bracket a clear solution at a high/low fold.
        let mut result = self
            .solve_targets(&tx.without_terrain(), &[target], options, ctl, true, false)?
            .remove(0);
        result.filter_terrain(tx, rx);
        result.select(tx, rx, options.off_gc.policy, self.settings.mhz);
        result.limited |= ctl.cancelled();
        let n = result.paths.len();
        ctl.report(
            if ctl.cancelled() {
                Stage::Cancelled
            } else {
                Stage::Complete
            },
            n,
            n,
        );
        Ok(result)
    }

    /// Identical coordinates share geometry, with a separate horizon
    /// check for each receiver (e.g. different heights at the same site).
    pub fn connect_stations(
        &self,
        tx: &Station,
        receivers: &[Station],
        options: Search,
        ctl: &Control,
    ) -> Result<Vec<Connections>, Error> {
        for rx in receivers {
            rx.validate(self.settings.mhz)?;
        }
        let targets: Vec<_> = receivers.iter().map(|r| r.at).collect();
        self.connect_many(tx, &targets, Some(receivers), options, ctl, false)
    }

    /// Search one transmitter and snapshot for several receivers. Equal
    /// targets share the entire solution. Common bearings share discovery
    /// rays within bounded groups. Results follow the input order.
    /// A cancelled batch returns Error::Cancelled without partial output.
    pub fn connect_batch(
        &self,
        tx: &Station,
        targets: &[Geo],
        options: Search,
        ctl: &Control,
    ) -> Result<Vec<Connections>, Error> {
        self.connect_many(tx, targets, None, options, ctl, false)
    }

    /// Search just the arc selected by `options.long_path`. Each call gets
    /// the full seed budget, independent of whether the other arc is mapped.
    /// Sweep searches prioritize brackets over distant nearest approaches.
    pub fn connect_arc_batch(
        &self,
        tx: &Station,
        targets: &[Geo],
        options: Search,
        ctl: &Control,
    ) -> Result<Vec<Connections>, Error> {
        self.connect_many(tx, targets, None, options, ctl, true)
    }

    fn connect_many(
        &self,
        tx: &Station,
        targets: &[Geo],
        receivers: Option<&[Station]>,
        options: Search,
        ctl: &Control,
        single_arc: bool,
    ) -> Result<Vec<Connections>, Error> {
        self.validate_search(tx, targets, options)?;
        let geometry = tx.without_terrain();
        ctl.report(Stage::Prepare, 0, targets.len());
        let mut ids = HashMap::new();
        let mut unique = Vec::new();
        let mut order = Vec::with_capacity(targets.len());
        for &p in targets {
            if ctl.cancelled() {
                ctl.report(Stage::Cancelled, 0, targets.len());
                return Err(Error::Cancelled);
            }
            let bits = |v: f64| if v == 0. { 0 } else { v.to_bits() };
            let key = (bits(p.lat), bits(p.lon));
            let id = *ids.entry(key).or_insert_with(|| {
                unique.push(p);
                unique.len() - 1
            });
            order.push(id);
        }
        let mut solutions = Vec::with_capacity(unique.len());
        let nested = ctl.child();
        for chunk in unique.chunks(self.receiver_batch_size(options)) {
            if ctl.cancelled() {
                break;
            }
            solutions
                .extend(self.solve_targets(&geometry, chunk, options, &nested, true, single_arc)?);
            ctl.report(Stage::Fit, solutions.len(), unique.len());
        }
        if ctl.cancelled() {
            ctl.report(Stage::Cancelled, solutions.len(), unique.len());
            return Err(Error::Cancelled);
        }
        let mut results = if solutions.len() == targets.len() {
            solutions
        } else {
            order.into_iter().map(|i| solutions[i].clone()).collect()
        };
        for (i, result) in results.iter_mut().enumerate() {
            let rx = receivers.map(|v| &v[i]);
            result.filter_terrain(tx, rx);
            result.select(tx, rx, options.off_gc.policy, self.settings.mhz);
        }
        ctl.report(Stage::Complete, results.len(), targets.len());
        Ok(results)
    }

    fn validate_search(&self, tx: &Station, targets: &[Geo], options: Search) -> Result<(), Error> {
        tx.validate(self.settings.mhz)?;
        options.off_gc.validate()?;
        options.validate_elevations()?;
        if !(0.0001..=500.).contains(&options.miss_km)
            || options.max_seeds == 0
            || targets.iter().any(|p| !p.valid())
        {
            return Err(Error::Invalid("target search"));
        }
        if targets.iter().any(|&p| tx.at.distance(p) < 1e-4) {
            return Err(Error::Invalid("coincident endpoints"));
        }
        Ok(())
    }

    fn discover(
        &self,
        tx: &Station,
        targets: &mut [Target],
        options: Search,
        ctl: &Control,
        device: bool,
        single_arc: bool,
    ) {
        let cfg = &self.settings;
        let skip = usize::from(single_arc && options.long_path);
        if cfg.method == Method::F {
            let start = tx.at.ecef(tx.height_m / 1000.);
            let mut jobs = Vec::new();
            let mut owners = Vec::new();
            for (i, t) in targets.iter().enumerate() {
                for (az, arc) in t.arcs(tx.at, cfg, options).skip(skip) {
                    for n in 1..=cfg.max_hops {
                        jobs.push((t.at, az, n));
                        owners.push((i, arc, n));
                    }
                }
            }
            let ctx = self.context(ctl);
            ctl.report(Stage::Refine, 0, jobs.len());
            let found = if device {
                special::accelerated_families(&ctx, start, &jobs, &self.gpu, options)
            } else {
                let done = AtomicUsize::new(0);
                jobs.par_iter()
                    .map(|&(at, az, n)| {
                        let launches = special::family(&ctx, start, at, az, n, options);
                        ctl.report(
                            Stage::Refine,
                            done.fetch_add(1, Ordering::Relaxed) + 1,
                            jobs.len(),
                        );
                        launches
                    })
                    .collect()
            };
            for ((id, arc, n), launches) in owners.into_iter().zip(found) {
                targets[id]
                    .seeds
                    .extend(launches.into_iter().map(|launch| Seed {
                        launch,
                        arc,
                        modes: vec![Mode::Scalar; n],
                        stationary: true,
                        fallback: false,
                        edge: false,
                        initial: None,
                    }));
            }
            if !ctl.cancelled() {
                ctl.report(Stage::Refine, jobs.len(), jobs.len());
            }
            return;
        }
        let spatial = self.spatial_search(options);
        let scan = Settings {
            paths: false,
            // C follows the central orbit of E/J. A volume estimate carries
            // no initial hit, so the full E system must verify the endpoint.
            method: if cfg.method == Method::J || spatial && cfg.method == Method::E {
                Method::C
            } else {
                cfg.method
            },
            ..cfg.clone()
        };
        let mut directions: Vec<Bearing> = Vec::new();
        let mut by_angle = HashMap::new();
        for (i, t) in targets.iter().enumerate() {
            for (az, arc) in t.arcs(tx.at, cfg, options).skip(skip) {
                // Coalesce roundoff in bearings recovered from geographic
                // coordinates. At Earth scale this is below 0.01 mm.
                let key = (az * 1e10).round() as u64 % 3_600_000_000_000;
                let id = *by_angle.entry(key).or_insert_with(|| {
                    directions.push(Bearing {
                        az,
                        receivers: Vec::new(),
                    });
                    directions.len() - 1
                });
                directions[id].receivers.push((i, arc));
            }
        }
        let angles = options
            .elevation_grid()
            .unwrap_or_else(|| elevations(options.step_deg));
        let pilot = Pilot {
            engine: self,
            tx,
            ctl,
            scan: &scan,
            search: options,
            device,
        };
        if spatial {
            pilot.discover_volume(targets, &directions, &angles);
            return;
        }
        let chunk = (self.launch_batch_size() / angles.len()).max(1);
        for group in directions.chunks(chunk) {
            if ctl.cancelled() {
                break;
            }
            let shots: Vec<_> = group
                .iter()
                .flat_map(|b| angles.iter().map(move |&e| Launch::new(b.az, e)))
                .collect();
            let (traces, accelerated) = pilot.trace(&shots);
            let mut traces = traces.into_iter();
            for b in group {
                if ctl.cancelled() {
                    break;
                }
                let rows = traces.by_ref().take(angles.len()).collect();
                let mut column = pilot.column(rows, b, accelerated);
                let separate_sections = cfg.method == Method::J
                    && cfg.geometry == Geometry::Section
                    && b.receivers.len() > 1;
                if !separate_sections {
                    pilot.refine_section(&mut column.rows, b);
                }
                for (index, &(id, arc)) in b.receivers.iter().enumerate() {
                    let t = &mut targets[id];
                    t.pilot |= accelerated;
                    let mut section;
                    let mut fan = column.for_receiver(index);
                    if separate_sections {
                        section = fan.to_vec();
                        pilot.refine_section(
                            &mut section,
                            &Bearing {
                                az: b.az,
                                receivers: vec![(id, arc)],
                            },
                        );
                        fan = &section;
                    }
                    t.collect(
                        fan,
                        arc,
                        options,
                        !accelerated && cfg.method != Method::J,
                        single_arc,
                    );
                }
            }
        }
    }
    fn solve_targets(
        &self,
        tx: &Station,
        points: &[Geo],
        options: Search,
        ctl: &Control,
        allow_gpu: bool,
        single_arc: bool,
    ) -> Result<Vec<Connections>, Error> {
        let mut targets: Vec<_> = points.iter().copied().map(Target::new).collect();
        let device = allow_gpu
            && (self.device_orbit()
                || !matches!(self.settings.method, Method::A | Method::B | Method::G))
            && self.gpu.requested();
        if self.gpu.strict() && !device {
            return Err(if ctl.cancelled() {
                Error::Cancelled
            } else {
                Error::GpuRequired
            });
        }
        let mut timer = crate::gpu::Timer::start();
        self.discover(tx, &mut targets, options, ctl, device, single_arc);
        if self.gpu.denied() {
            return Err(if ctl.cancelled() {
                Error::Cancelled
            } else {
                Error::GpuRequired
            });
        }
        timer.mark("discovery");
        for target in &mut targets {
            // Reject stationary guesses outside the launch window before
            // assigning the seed budget, on both CPU and GPU.
            target.seeds.retain(|seed| options.allows(seed.launch));
            let seeds = std::mem::take(&mut target.seeds);
            target.seeds = if self.spatial_search(options) {
                volume::prioritize(
                    seeds,
                    tx.at.bearing(target.at),
                    options,
                    &mut target.limited,
                )
            } else {
                distinct_seeds(seeds, options, &mut target.limited)
            };
        }
        let jobs: Vec<_> = targets
            .iter()
            .flat_map(|t| t.seeds.iter().map(move |s| (t.at, s)))
            .collect();
        // For matching equations, retain the device results even when a seed
        // fails to converge or a target has no returns. Only a failed dispatch
        // can abandon this solve and move the batch to the host.
        #[cfg(any(feature = "cubecl", feature = "wgpu"))]
        if device
            && self.device_orbit()
            && self.gpu.enabled(1)
            && !ctl.cancelled()
            && (self.settings.method == Method::F || targets.iter().any(|t| t.pilot))
        {
            let mut roots = Vec::with_capacity(jobs.len());
            for chunk in jobs.chunks((self.launch_batch_size() / 5).max(1)) {
                let Some(paths) = predict::converge(self, tx, chunk, options, ctl) else {
                    self.gpu
                        .homing_retries
                        .fetch_add(points.len(), Ordering::Relaxed);
                    return self.solve_targets(tx, points, options, ctl, false, single_arc);
                };
                roots.extend(paths);
                ctl.report(Stage::Fit, roots.len(), jobs.len());
            }
            drop(jobs);
            let mut roots = roots.into_iter();
            return Ok(targets
                .into_iter()
                .map(|t| {
                    let n = t.seeds.len();
                    let paths = unique_paths(
                        roots
                            .by_ref()
                            .take(n)
                            .flatten()
                            .filter(|p| !single_arc || p.long_path == options.long_path)
                            .collect(),
                    );
                    self.gpu
                        .gpu_connections
                        .fetch_add(paths.len(), Ordering::Relaxed);
                    Connections {
                        best: None,
                        paths,
                        limited: t.limited || ctl.cancelled(),
                        seeds: n,
                        provenance: self.env.provenance(),
                        arcs: t.arcs,
                    }
                })
                .collect());
        }
        let mut proposals = Vec::with_capacity(jobs.len());
        if device && !ctl.cancelled() {
            // Each candidate needs at most five independent probes.
            for chunk in jobs.chunks((self.launch_batch_size() / 5).max(1)) {
                if ctl.cancelled() {
                    break;
                }
                #[cfg(any(feature = "cubecl", feature = "wgpu"))]
                if self.settings.method == Method::J && self.spatial_search(options) {
                    if let Some(angles) = predict::fit_angles(self, tx, chunk, options, ctl) {
                        // Only attempt a second high-precision search from a
                        // promising device fit. Every original seed keeps its
                        // full search if the proposal fails verification.
                        proposals.extend(
                            angles.into_iter().zip(chunk).map(|((l, d), (_, seed))| {
                                (d <= 2. && l != seed.launch).then_some(l)
                            }),
                        );
                        continue;
                    }
                }
                proposals.extend(predict::propose(self, tx, chunk, options, ctl));
            }
            self.gpu
                .homing_proposals
                .fetch_add(proposals.iter().flatten().count(), Ordering::Relaxed);
        }
        if self.gpu.denied() {
            return Err(if ctl.cancelled() {
                Error::Cancelled
            } else {
                Error::GpuRequired
            });
        }
        proposals.resize(jobs.len(), None);
        timer.mark("proposals");
        let count = jobs.len();
        drop(jobs);
        let mut offset = 0;
        let done = AtomicUsize::new(0);
        let ranges: Vec<_> = targets
            .into_iter()
            .map(|t| {
                let start = offset;
                offset += t.seeds.len();
                (start, t)
            })
            .collect();
        let result = ranges
            .into_par_iter()
            .map(|(offset, t)| {
                let n = t.seeds.len();
                let roots = t
                    .seeds
                    .into_par_iter()
                    .enumerate()
                    .filter_map(|(i, seed)| {
                        if ctl.cancelled() {
                            return None;
                        }
                        let proposed = proposals[offset + i].and_then(|launch| {
                            let candidate = Seed {
                                launch,
                                initial: None,
                                ..seed.clone()
                            };
                            self.home(tx, t.at, candidate, options, ctl).filter(|p| {
                                p.long_path == (seed.arc > PI * EARTH)
                                    && options.off_gc.policy.accepts(p.deviation.class)
                            })
                        });
                        // An ill-conditioned or non-converging proposal cannot
                        // consume the original seed's chance to home.
                        let path = proposed.or_else(|| self.home(tx, t.at, seed, options, ctl));
                        ctl.report(Stage::Fit, done.fetch_add(1, Ordering::Relaxed) + 1, count);
                        // A 3D solve can converge to the other arc near an antipode.
                        path.filter(|p| !single_arc || p.long_path == options.long_path)
                    })
                    .collect();
                let paths = unique_paths(roots);
                Connections {
                    best: None,
                    paths,
                    limited: t.limited || ctl.cancelled(),
                    seeds: n,
                    provenance: self.env.provenance(),
                    arcs: t.arcs,
                }
            })
            .collect();
        timer.mark("root_correction");
        Ok(result)
    }
}
