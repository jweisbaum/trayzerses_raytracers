use crate::radio::{conversion, db, lin, pol};
use crate::*;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

mod external;
mod group;
pub use external::*;
pub use group::{Ensemble, FrequencyBatch};

/// A single frequency, solver and immutable environment. Reuse this engine
/// when scoring an existing survey under different radio assumptions.
pub struct Engine<'a> {
    id: Arc<()>,
    map_routes: Option<f64>,
    pub(crate) producers: usize,
    #[cfg(any(feature = "cubecl", feature = "wgpu"))]
    shared: Option<Arc<group::Shared>>,
    pub(crate) k_mode: Option<Mode>,
    pub(crate) gpu: crate::gpu::Device,
    pub(crate) env: &'a dyn Medium,
    pub(crate) settings: Settings,
    pub(crate) tables: Tables,
}
#[derive(Debug, Clone)]
pub struct Hit {
    pub launch: Launch,
    pub at: Geo,
    pub arrival: Launch,
    pub hops: usize,
    pub history: Vec<Mode>,
    pub surface_km: f64,
    pub length_km: f64,
    pub group_km: f64,
    pub phase_km: f64,
    pub absorption_db: f64,
    pub ground_db: f64,
    pub weight: f64,
    pub tx_h: Option<f64>,
    pub rx_h: Option<f64>,
    pub approximate: bool,
    /// At least one leg used the scalar C solver in place of a fast
    /// approximation. This includes G on non-stratified Volume inputs.
    pub substituted: bool,
    pub empirical: bool,
    pub spreading_km: Option<f64>,
    pub legs: Vec<Arc<Leg>>,
}
impl Hit {
    pub fn delay_ms(&self) -> f64 {
        1000. * self.group_km / C_KM_S
    }
    /// Arrival is already an outward look from the receiver, including
    /// the actual final azimuth of a refracted or multi-hop path.
    pub fn clears_terrain(&self, origin: &Station, remote: Option<&Station>) -> bool {
        origin.clears_terrain(self.launch) && remote.is_none_or(|r| r.clears_terrain(self.arrival))
    }
    /// One-watt transfer including endpoint patterns, optional terrain and reflection losses.
    pub fn dbm1(&self, station: &Station, remote: Option<&Station>, mhz: f64) -> Option<f64> {
        let mut gain = station.launch_gain(self.launch, self.tx_h)?;
        if let Some(b) = remote {
            gain += b.gain(self.arrival, self.rx_h)?
        }
        let distance = self.spreading_km.unwrap_or(self.length_km).max(1e-4);
        Some(
            30. + gain + db(self.weight)
                - 20. * (4. * std::f64::consts::PI * distance * mhz * 1e6 / C_KM_S).log10()
                - self.absorption_db
                - self.ground_db,
        )
    }
    pub fn score(&self, station: &Station, service: &Service, mhz: f64) -> Option<Reading> {
        if !(mhz > 0. && mhz <= 70.) {
            return None;
        }
        station.validate(mhz).ok()?;
        service.validate(mhz).ok()?;
        let b = service.remote.as_ref();
        let noise = if service.direction == Direction::Inbound {
            station.noise_figure_db
        } else {
            b.and_then(|r| r.noise_figure_db)
        };
        Some(service.reading(self.dbm1(station, b, mhz)?, mhz, noise))
    }
}
#[derive(Debug, Clone)]
pub struct Trace {
    engine: Arc<()>,
    origin: Geo,
    height_m: f64,
    pub launch: Launch,
    pub hits: Vec<Hit>,
    pub stops: Vec<Stop>,
    pub legs_evaluated: usize,
    /// Sum of power fractions at the pruned nodes. Not a bound on receiver power.
    pub omitted_fraction: f64,
    /// Last non-returning legs for plots, only saved with paths enabled.
    pub exits: Vec<Leg>,
}
impl Trace {
    pub(crate) fn matches(&self, engine: &Engine<'_>, site: &Station) -> bool {
        Arc::ptr_eq(&self.engine, &engine.id)
            && self.origin == site.at
            && self.height_m == site.height_m
            // A skipped ray has no geometry to reuse when terrain is removed.
            && (self.stops != [Stop::Terrain] || !site.clears_terrain(self.launch))
    }

    pub fn complete(&self) -> bool {
        self.omitted_fraction == 0.
            && self
                .stops
                .iter()
                .all(|x| matches!(x, Stop::Ground | Stop::Escape | Stop::Terrain))
    }
}
#[derive(Debug)]
pub struct Survey {
    pub traces: Vec<Trace>,
    pub provenance: String,
    pub requested: usize,
    pub cancelled: bool,
}
#[derive(Clone)]
struct Node {
    p: Vec3,
    d: Vec3,
    mode: Mode,
    prior: Option<usize>,
    ground: f64,
    weight: f64,
}
impl<'a> Engine<'a> {
    pub fn new(env: &'a dyn Medium, settings: Settings) -> Result<Self, Error> {
        settings.validate()?;
        if matches!(settings.method, Method::External(..)) && env.external().is_none() {
            return Err(Error::Missing("external solver"));
        }
        if !env.top_km().is_finite() || env.top_km() <= 0. {
            return Err(Error::Invalid("model ceiling"));
        }
        Ok(Self {
            id: Arc::new(()),
            map_routes: None,
            producers: 1,
            #[cfg(any(feature = "cubecl", feature = "wgpu"))]
            shared: None,
            k_mode: None,
            gpu: Default::default(),
            env,
            settings,
            tables: Tables::default(),
        })
    }
    /// Restrict a PHaRLAP-like volume (method K) to one wave mode. By default,
    /// K splits the available power over O and X when a field is present.
    /// A single selected mode receives all the launch power. Scalar
    /// explicitly suppresses the field. A new mode starts a fresh engine.
    pub fn with_k_mode(mut self, mode: Mode) -> Result<Self, Error> {
        if self.settings.method != Method::K || self.settings.geometry != Geometry::Volume {
            return Err(Error::Unsupported);
        }
        self.k_mode = Some(mode);
        self.id = Arc::new(());
        self.gpu = self.gpu.fresh();
        #[cfg(any(feature = "cubecl", feature = "wgpu"))]
        if let Some(batch) = &self.gpu.batch {
            self.gpu.scene = batch.scene(&self);
        }
        Ok(self)
    }

    /// For geographic fan projection only. Suppress exit coordinates
    /// and keep peak samples for absolute deviation and route classification.
    /// Multi-hop projections need the original paths for each landing plane.
    /// Use an ordinary engine for plotting or homing.
    pub fn with_map_routes(mut self, threshold_km: f64) -> Self {
        self.map_routes = (self.settings.geometry == Geometry::Volume
            && self.settings.paths
            && threshold_km.is_finite()
            && threshold_km > 0.)
            .then_some(threshold_km);
        self
    }
    pub fn settings(&self) -> &Settings {
        &self.settings
    }
    pub fn context<'s>(&'s self, ctl: &'s Control) -> Context<'s> {
        Context {
            env: self.env,
            settings: &self.settings,
            control: ctl,
            tables: &self.tables,
        }
    }
    pub(crate) fn valid_launch(l: Launch) -> bool {
        (0.0..=90.).contains(&l.el_deg) && l.az_deg.is_finite()
    }
    pub fn survey(
        &self,
        station: &Station,
        launches: &[Launch],
        ctl: &Control,
    ) -> Result<Survey, Error> {
        self.validate_launches(station, launches)?;
        let traces = self.batch(station, launches, ctl, &self.settings)?;
        Ok(self.finish_survey(traces, launches.len(), ctl))
    }

    fn validate_launches(&self, station: &Station, launches: &[Launch]) -> Result<(), Error> {
        if matches!(self.settings.method, Method::F | Method::J) {
            return Err(Error::Unsupported);
        }
        station.validate(self.settings.mhz)?;
        if launches.is_empty() || !launches.iter().all(|&l| Self::valid_launch(l)) {
            return Err(Error::Invalid("launch"));
        }
        if self.settings.geometry == Geometry::Section
            && launches
                .iter()
                .any(|l| (l.az_deg - launches[0].az_deg).abs() > 1e-8)
        {
            return Err(Error::Invalid("multiple section bearings"));
        }
        Ok(())
    }

    fn finish_survey(&self, traces: Vec<Trace>, requested: usize, ctl: &Control) -> Survey {
        let cancelled = ctl.cancelled();
        ctl.report(
            if cancelled {
                Stage::Cancelled
            } else {
                Stage::Complete
            },
            traces.len(),
            requested,
        );
        Survey {
            traces,
            cancelled,
            provenance: self.env.provenance(),
            requested,
        }
    }
    pub(crate) fn batch(
        &self,
        station: &Station,
        launches: &[Launch],
        ctl: &Control,
        s: &Settings,
    ) -> Result<Vec<Trace>, Error> {
        ctl.report(Stage::Trace, 0, launches.len());
        if matches!(s.method, Method::External(..)) {
            return self.external_batch(station, launches, ctl, s, None);
        }
        #[cfg(any(feature = "cubecl", feature = "wgpu"))]
        if let Some(rows) = self.device_batch(station, launches, ctl, s) {
            return Ok(rows);
        }
        #[cfg(not(any(feature = "cubecl", feature = "wgpu")))]
        self.gpu.enabled(launches.len()); // record unsupported policy in diagnostics
        if self.gpu.strict() {
            return Err(if ctl.cancelled() {
                Error::Cancelled
            } else {
                Error::GpuRequired
            });
        }
        Ok(self.cpu_batch(station, launches, ctl, s))
    }
    pub(crate) fn cpu_batch(
        &self,
        station: &Station,
        launches: &[Launch],
        ctl: &Control,
        s: &Settings,
    ) -> Vec<Trace> {
        if matches!(s.method, Method::External(..)) {
            // A failed pilot must still occupy its original launch slot.
            // The provider retains the diagnostic for the job owner.
            return self
                .external_batch(station, launches, ctl, s, None)
                .unwrap_or_else(|_| {
                    launches
                        .iter()
                        .map(|&l| self.failed_external(station, l, ctl, s))
                        .collect()
                });
        }
        let n = AtomicUsize::new(0);
        let directions = launch_directions(station.at, launches);
        launches
            .par_iter()
            .enumerate()
            .map(|(i, &l)| {
                let direction = directions
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| station.at.direction(l.az_deg, l.el_deg));
                let flight = Flight::new(self, station, l, s, None, direction);
                let trace = self.propagate(flight, ctl, s, None);
                if !ctl.cancelled() {
                    ctl.report(
                        Stage::Trace,
                        n.fetch_add(1, Ordering::Relaxed) + 1,
                        launches.len(),
                    )
                }
                trace
            })
            .collect()
    }
    pub(crate) fn run(
        &self,
        station: &Station,
        l: Launch,
        ctl: &Control,
        s: &Settings,
        branch: Option<&[Mode]>,
    ) -> Trace {
        let direction = station.at.direction(l.az_deg, l.el_deg);
        if matches!(s.method, Method::External(..)) {
            return self
                .external_batch(station, &[l], ctl, s, branch)
                .ok()
                .and_then(|mut t| t.pop())
                .unwrap_or_else(|| self.failed_external(station, l, ctl, s));
        }
        self.propagate(
            Flight::new(self, station, l, s, branch, direction),
            ctl,
            s,
            branch,
        )
    }
    fn propagate(
        &self,
        mut flight: Flight,
        ctl: &Control,
        s: &Settings,
        branch: Option<&[Mode]>,
    ) -> Trace {
        let ctx = Context {
            env: self.env,
            settings: s,
            control: ctl,
            tables: &self.tables,
        };
        while let Some(node) = flight.pop(ctl, s) {
            let part = flight.cpu(&node, &ctx);
            flight.accept(node, part, &ctx, branch);
        }
        self.gpu.cpu(flight.result.legs_evaluated);
        flight.result
    }
}
// Rotate full packets of independent fan and homing directions into ECEF.
// Keep scalar sin_cos and expression order so grazing launches agree with
// single-ray solves. The caller handles the last zero to three lanes.
fn launch_directions(at: Geo, launches: &[Launch]) -> Vec<Vec3> {
    use wide::f64x4 as V;
    let mut result = Vec::with_capacity(launches.len() / 4 * 4);
    if launches.len() < 4 {
        return result;
    }
    let (north, east, down) = at.ned();
    for packet in launches.chunks_exact(4) {
        let angles: [_; 4] = std::array::from_fn(|i| {
            let l = packet[i];
            let (s, c) = l.az_deg.to_radians().sin_cos();
            let (u, h) = l.el_deg.to_radians().sin_cos();
            [s, c, u, h]
        });
        let lanes = |j: usize| V::from(angles.map(|a| a[j]));
        let (s, c, u, h) = (lanes(0), lanes(1), lanes(2), lanes(3));
        let rotate =
            |n, e, d| ((V::splat(n) * c + V::splat(e) * s) * h - V::splat(d) * u).to_array();
        let x = rotate(north.0, east.0, down.0);
        let y = rotate(north.1, east.1, down.1);
        let z = rotate(north.2, east.2, down.2);
        result.extend((0..4).map(|i| Vec3(x[i], y[i], z[i])));
    }
    result
}
struct Flight {
    result: Trace,
    pending: VecDeque<Node>,
    start: Vec3,
    launch_dir: Vec3,
    split: bool,
}
impl Flight {
    fn new(
        e: &Engine<'_>,
        station: &Station,
        l: Launch,
        s: &Settings,
        branch: Option<&[Mode]>,
        launch_dir: Vec3,
    ) -> Self {
        let mut result = Trace {
            engine: e.id.clone(),
            origin: station.at,
            height_m: station.height_m,
            launch: l,
            hits: vec![],
            stops: vec![],
            legs_evaluated: 0,
            omitted_fraction: 0.,
            exits: vec![],
        };
        let start = station.at.ecef(station.height_m * 0.001);
        if !station.clears_terrain(l) {
            result.stops.push(Stop::Terrain);
            return Self {
                result,
                pending: VecDeque::new(),
                start,
                launch_dir,
                split: false,
            };
        }
        let split = e.k_mode != Some(Mode::Scalar)
            && s.method.splits_modes(s.geometry)
            && e.env.field(start.unit() * (EARTH + 100.)).norm() != 0.;
        let modes: &[Mode] = if let Some(mode) = e.k_mode.as_ref() {
            std::slice::from_ref(mode)
        } else if split {
            &[Mode::O, Mode::X]
        } else {
            &[Mode::Scalar]
        };
        let pending: VecDeque<_> = modes
            .iter()
            .filter(|&&m| branch.is_none_or(|b| b.first() == Some(&m)))
            .map(|&mode| Node {
                p: start,
                d: launch_dir,
                mode,
                prior: None,
                ground: 0.,
                weight: 1. / modes.len() as f64,
            })
            .collect();

        Self {
            result,
            pending,
            start,
            launch_dir,
            split,
        }
    }
    fn pop(&mut self, ctl: &Control, s: &Settings) -> Option<Node> {
        let result = &mut self.result;
        let pending = &mut self.pending;
        let node = pending.pop_front()?;
        if ctl.cancelled() {
            result.stops.push(Stop::Cancelled);
            pending.clear();
            return None;
        }
        if result.legs_evaluated >= s.max_legs {
            result.omitted_fraction += std::iter::once(&node)
                .chain(pending.iter())
                .map(|n| {
                    n.weight
                        * lin(-n.ground - n.prior.map_or(0., |idx| result.hits[idx].absorption_db))
                })
                .sum::<f64>();
            result.stops.push(Stop::Limit);
            pending.clear();
            return None;
        }
        result.legs_evaluated += 1;

        Some(node)
    }
    fn cpu(&self, node: &Node, ctx: &Context<'_>) -> Leg {
        let prev = node.prior.map(|i| &self.result.hits[i]);
        let s = ctx.settings;
        if s.method == Method::E {
            numerical::tube_leg(ctx, node.p, node.d, prev.and_then(|v| v.legs.last()?.tube))
        } else {
            leg(ctx, node.p, node.d, node.mode)
        }
    }
    // Advance both roots before their descendants, even when I is pruned.
    // The two nonbranching modes can finish on different hops. Keep their
    // terminal statuses and plotted exits in launch order for callers.
    fn accept(&mut self, node: Node, part: Leg, ctx: &Context<'_>, branch: Option<&[Mode]>) {
        let ordinary = self.split
            && ctx.settings.method != Method::I
            && node
                .prior
                .map_or(node.mode, |i| self.result.hits[i].history[0])
                == Mode::O;
        let stops = self.result.stops.len();
        let exits = self.result.exits.len();
        self.commit(node, part, ctx, branch);
        if ordinary && stops == 1 && self.result.stops.len() == 2 {
            self.result.stops.swap(0, 1);
            if exits == 1 && self.result.exits.len() == 2 {
                self.result.exits.swap(0, 1);
            }
        }
    }
    fn commit(&mut self, node: Node, mut part: Leg, ctx: &Context<'_>, branch: Option<&[Mode]>) {
        let result = &mut self.result;
        let l = result.launch;
        let pending = &mut self.pending;
        let (start, launch_dir, split) = (self.start, self.launch_dir, self.split);
        let prev = node.prior.map(|i| &result.hits[i]);
        let s = ctx.settings;
        let modes: &[Mode] = &[Mode::O, Mode::X];
        if part.stop == Stop::Ground
            && (!part.end.finite()
                || !part.direction.finite()
                || !part.length_km.is_finite()
                || part.length_km <= 0.
                || !part.group_km.is_finite()
                || !part.phase_km.is_finite()
                || !part.range_km.is_finite())
        {
            part.stop = Stop::Numerical
        }
        if part.stop != Stop::Ground {
            result.stops.push(part.stop);
            if s.paths {
                result.exits.push(part)
            }
            return;
        }
        let surface_km = prev.map_or(0., |v| v.surface_km) + part.range_km;
        if surface_km > s.max_km {
            result.stops.push(Stop::Limit);
            return;
        }
        let at = Geo::from_ecef(part.end);
        let (az, el) = at.angles(-part.direction);
        let loss = part.absorption_db.unwrap_or_else(|| {
            let first = Geo::from_ecef(node.p);
            let at_d = |a: Geo, launch: Vec3| {
                let (bearing, e) = a.angles(launch);
                let r = EARTH + 80.;
                let p = node.p.norm().min(r) * e.to_radians().cos();
                let sin = (1. - (p / r).powi(2)).max(0.).sqrt();
                let delta = (sin.asin() - e.to_radians()).max(0.) * EARTH;
                ctx.env
                    .empirical_loss(a.destination(bearing, delta), s.mhz, sin)
            };
            (at_d(first, node.d) + at_d(at, -part.direction)) / 2.
        });
        if !loss.is_finite() || loss < 0. {
            result.stops.push(Stop::Missing);
            return;
        }
        let mut history = Vec::with_capacity(prev.map_or(1, |v| v.hops + 1));
        if let Some(v) = prev {
            history.extend_from_slice(&v.history)
        }
        history.push(node.mode);
        let hops = history.len();
        let mut legs = Vec::with_capacity(hops);
        if let Some(v) = prev {
            legs.extend_from_slice(&v.legs)
        }
        let p = part.end.unit() * EARTH;
        let up = p.unit();
        let incoming = part.direction.unit();
        let part = Arc::new(part);
        legs.push(part.clone());
        let polarized = matches!(s.method, Method::I | Method::L);
        let arrival = part.arrival_mode.unwrap_or(node.mode);
        let field = if s.method == Method::L {
            auray::polarization
        } else {
            pol
        };
        let polarization =
            (polarized && split).then(|| field(ctx.env, p, incoming, s.mhz, arrival));
        let hit = Hit {
            launch: l,
            at,
            arrival: Launch::new(az, el),
            hops,
            tx_h: if polarized && split {
                prev.map_or_else(
                    || Some(field(ctx.env, start, launch_dir, s.mhz, history[0])[0].norm_sqr()),
                    |h| h.tx_h,
                )
            } else {
                None
            },
            rx_h: polarization.map(|p| p[0].norm_sqr()),
            history,
            surface_km,
            length_km: part.length_km + prev.map_or(0., |v| v.length_km),
            phase_km: part.phase_km + prev.map_or(0., |v| v.phase_km),
            group_km: part.group_km + prev.map_or(0., |v| v.group_km),
            absorption_db: loss + prev.map_or(0., |v| v.absorption_db),
            ground_db: node.ground,
            weight: node.weight,
            approximate: part.approximate || polarized || prev.is_some_and(|v| v.approximate),
            substituted: part.substituted || prev.is_some_and(|v| v.substituted),
            empirical: part.absorption_db.is_none() || prev.is_some_and(|v| v.empirical),
            spreading_km: part.spreading_km,
            legs,
        };
        let prior = result.hits.len();
        result.hits.push(hit);
        if hops >= s.max_hops || branch.is_some_and(|b| b.len() == hops) {
            result.stops.push(Stop::Ground);
            return;
        }
        let outgoing = (incoming - up * (2. * incoming.dot(up))).unit();
        let soil = ctx.env.ground(at);
        if !soil.epsilon.is_finite()
            || soil.epsilon < 1.
            || !soil.sigma.is_finite()
            || soil.sigma < 0.
        {
            result.stops.push(Stop::Missing);
            return;
        }
        let refl = soil.fresnel(s.mhz, incoming.dot(up));
        // AU-Ray retains just the stronger reflected characteristic wave.
        // Choose before matching the requested history on a homing replay.
        let chosen;
        let next = if s.method == Method::L && split {
            let incident = polarization.unwrap();
            chosen = auray::dominant(arrival, |m| {
                conversion(incident, refl, field(ctx.env, p, outgoing, s.mhz, m))
            });
            std::slice::from_ref(&chosen)
        } else if polarized && split {
            modes
        } else {
            std::slice::from_ref(&node.mode)
        };
        for &m in next {
            if branch.is_some_and(|b| b.get(hops) != Some(&m)) {
                continue;
            }
            let factor = if let Some(incident) = polarization {
                conversion(incident, refl, field(ctx.env, p, outgoing, s.mhz, m))
            } else {
                (refl[0].norm_sqr() + refl[1].norm_sqr()) * 0.5
            };
            if !factor.is_finite() {
                result.stops.push(Stop::Missing);
                continue;
            }
            if factor <= 0. {
                continue;
            }
            let ground = node.ground - db(factor);
            let remaining = node.weight * lin(-ground - result.hits[prior].absorption_db);
            if s.method == Method::I && remaining < s.branch_floor && branch.is_none() {
                result.omitted_fraction += remaining;
                continue;
            }
            pending.push_back(Node {
                p,
                d: outgoing,
                mode: m,
                prior: Some(prior),
                ground,
                weight: node.weight,
            })
        }
    }
}
#[cfg(any(feature = "cubecl", feature = "wgpu"))]
mod device;
impl Engine<'_> {
    /// Methods whose final forward equations are represented on the device.
    /// F uses the scalar Hamiltonian for the final stationary-path check.
    pub(crate) fn device_orbit(&self) -> bool {
        matches!(
            self.settings.method,
            Method::A
                | Method::B
                | Method::H
                | Method::L
                | Method::M
                | Method::N
                | Method::O
                | Method::P
                | Method::C
                | Method::D
                | Method::E
                | Method::F
                | Method::I
                | Method::K
                | Method::G
        )
    }
    /// Temporary shots for homing. The scalar predictor represents the
    /// centre ray for E/F/J. Never use a
    /// hit from this method as a homed ray. Final paths use the selected equations.
    pub(crate) fn pilot_fan(
        &self,
        tx: &Station,
        launches: &[Launch],
        ctl: &Control,
        max_hops: usize,
    ) -> Option<Vec<Trace>> {
        if ctl.cancelled() || !self.gpu.enabled(launches.len()) {
            return None;
        }
        #[cfg(not(any(feature = "cubecl", feature = "wgpu")))]
        {
            let _ = (tx, max_hops);
            None
        }
        #[cfg(any(feature = "cubecl", feature = "wgpu"))]
        {
            let method = match self.settings.method {
                Method::C | Method::E | Method::F | Method::J => Method::C,
                Method::A | Method::B | Method::H => self.settings.method,
                Method::D | Method::I | Method::K => self.settings.method,
                Method::G => Method::G,
                m if m.magnetic_pilots() => m,
                _ => return None,
            };
            let cfg = Settings {
                method,
                max_hops: max_hops.min(self.settings.max_hops),
                paths: false,
                ..self.settings.clone()
            };
            let fan = self.device_batch(tx, launches, ctl, &cfg)?;
            self.gpu
                .homing_launches
                .fetch_add(fan.len(), Ordering::Relaxed);
            Some(fan)
        }
    }
}

#[cfg(test)]
mod mode_tests {
    use super::*;

    #[test]
    fn every_magnetic_solver_advances_both_roots_before_descendants() {
        let env = Chapman::default();
        let tx = Station::at(Geo::new(0., 175.));
        for geometry in [Geometry::Section, Geometry::Sweep, Geometry::Volume] {
            for method in Method::ALL {
                if !method.splits_modes(geometry) {
                    continue;
                }
                let settings = Settings {
                    method,
                    geometry,
                    max_hops: 6,
                    max_legs: 2,
                    mhz: 10.,
                    ..Settings::default()
                };
                let engine = Engine::new(&env, settings)
                    .unwrap()
                    .with_acceleration(Backend::Cpu);
                let survey = engine
                    .survey(&tx, &[Launch::new(90., 22.)], &Control::default())
                    .unwrap();
                let trace = &survey.traces[0];
                assert_eq!(trace.legs_evaluated, 2);
                let histories: Vec<_> = trace.hits.iter().map(|h| h.history.as_slice()).collect();
                assert_eq!(
                    histories,
                    [[Mode::O], [Mode::X]],
                    "{method:?} {geometry:?} {:?}",
                    trace.stops
                );
            }
        }
    }
}
