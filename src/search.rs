use crate::radio::{db, lin};
use crate::*;
mod batch;
mod predict;
mod routes;
pub use routes::*;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct Search {
    /// Inclusive transmitter elevation limits. None preserves the original
    /// full-sky pilot grid used by map searches.
    pub elevation_deg: Option<[f64; 2]>,
    /// Initial launch spacing. Refinement can use smaller steps within bounds.
    pub step_deg: f64,
    pub miss_km: f64,
    pub long_path: bool,
    pub max_seeds: usize,
    pub off_gc: OffGreatCircle,
}
impl Default for Search {
    fn default() -> Self {
        Self {
            elevation_deg: None,
            step_deg: 1.,
            miss_km: 0.5,
            long_path: true,
            max_seeds: 96,
            off_gc: OffGreatCircle::default(),
        }
    }
}
impl Search {
    /// Validate once before allocating a pilot fan or starting a frequency scan.
    pub fn validate_elevations(self) -> Result<(), Error> {
        let max_step = if self.elevation_deg.is_some() {
            90.
        } else {
            10.
        };
        if !(0.05..=max_step).contains(&self.step_deg)
            || self
                .elevation_deg
                .is_some_and(|[lo, hi]| !(0. <= lo && lo <= hi && hi <= 90.))
        {
            return Err(Error::Invalid("homing elevation limits or increment"));
        }
        Ok(())
    }

    pub(crate) fn elevation_grid(self) -> Option<Vec<f64>> {
        let [start, stop] = self.elevation_deg?;
        // Multiplication avoids the drift of repeated additions. Include the
        // requested endpoint once, even when the last interval is shorter.
        let n = ((stop - start) / self.step_deg).ceil() as usize;
        let mut angles = vec![start];
        for i in 1..n {
            let angle = start + i as f64 * self.step_deg;
            if angle < stop - 1e-10 {
                angles.push(angle);
            }
        }
        if stop > start {
            angles.push(stop);
        }
        Some(angles)
    }

    fn allows(self, launch: Launch) -> bool {
        Engine::valid_launch(launch)
            && self
                .elevation_deg
                .is_none_or(|[lo, hi]| (lo..=hi).contains(&launch.el_deg))
    }

    fn bounded(self, el: f64) -> f64 {
        self.elevation_deg.map_or(el, |[lo, hi]| el.clamp(lo, hi))
    }

    fn fixed_elevation(self) -> bool {
        self.elevation_deg.is_some_and(|[lo, hi]| lo == hi)
    }
}

#[derive(Clone, Debug)]
pub struct Connection {
    pub hit: Hit,
    pub miss_km: f64,
    pub long_path: bool,
    pub stationary_seed: bool,
    pub deviation: PathDeviation,
}
#[derive(Clone, Debug)]
pub struct Connections {
    pub paths: Vec<Connection>,
    /// Index of the strongest eligible single path at the supplied stations.
    pub best: Option<usize>,
    pub limited: bool,
    pub seeds: usize,
    pub provenance: String,
    /// Search observations for the short and long arcs, respectively.
    pub arcs: [ArcDiagnostics; 2],
}
#[derive(Clone, Copy, Debug, Default)]
pub struct ArcDiagnostics {
    /// Ground range extrema in the initial elevation scan, before terrain.
    /// Missing for methods that do not scan a fan, or if no ray returned.
    pub range_km: Option<(f64, f64)>,
    /// Number of verified arrivals excluded by either station's horizon.
    pub terrain_blocked: usize,
}
#[derive(Clone)]
struct Seed {
    launch: Launch,
    modes: Vec<Mode>,
    arc: f64,
    stationary: bool,
    // In a single-arc map search, range brackets precede nearest approaches.
    fallback: bool,
    // This sampled family ends at the next elevation. A return near
    // penetration can have an exceptionally large range derivative.
    edge: bool,
    // A launch retained without interpolation already has a valid first
    // iterate, provided the scan used the homing kernel and tolerance.
    initial: Option<Hit>,
}
impl Engine<'_> {
    fn home(
        &self,
        tx: &Station,
        target: Geo,
        seed: Seed,
        options: Search,
        ctl: &Control,
    ) -> Option<Connection> {
        let mut cfg = self.settings.clone();
        if cfg.method == Method::F {
            cfg.method = Method::C
        }
        if cfg.method == Method::J {
            cfg.method = Method::E;
            cfg.tolerance = cfg.tolerance.min(1e-9)
        }
        // On native 3D fields loose integration tolerances can make
        // nearby finite differences noisier than the requested miss.
        let mut seed = seed;
        if (cfg.method.magnetic_pilots()
            || matches!(
                cfg.method,
                Method::C | Method::D | Method::E | Method::G | Method::I | Method::K
            ))
            && !self.env.stratified()
            && matches!(self.env.device_density(), Some(DensitySource::Grid(_)))
        {
            let tol = cfg.tolerance.min(if seed.edge { 1e-9 } else { 1e-8 });
            if tol < cfg.tolerance {
                cfg.tolerance = tol;
                seed.initial = None;
            }
            if cfg.method == Method::E {
                // E and J's central orbit obeys C. Avoid evaluating the
                // curvature of two launch variations for every failed
                // angle. The returning ray must still satisfy the full
                // E equations and endpoint tolerance.
                let central = Settings {
                    method: Method::C,
                    paths: false,
                    ..cfg.clone()
                };
                seed.initial = None;
                let shot = self.shoot(tx, target, seed.clone(), options, ctl, &central)?;
                seed.launch = shot.hit.launch;
            }
        }
        self.shoot(tx, target, seed, options, ctl, &cfg)
    }

    fn shoot(
        &self,
        tx: &Station,
        target: Geo,
        seed: Seed,
        options: Search,
        ctl: &Control,
        cfg: &Settings,
    ) -> Option<Connection> {
        // Preserve the coordinates of a successful forward iteration.
        // Finite differences never need to allocate a plotted path.
        let miss = options.miss_km;
        let mut probes = cfg.clone();
        probes.paths = false;
        let trace = |l, s: &Settings| {
            if !options.allows(l) {
                return None;
            }
            self.run(tx, l, ctl, s, Some(&seed.modes))
                .hits
                .pop()
                .filter(|h| h.history == seed.modes)
        };
        let mut l = seed.launch;
        let volume = cfg.geometry == Geometry::Volume;
        let residual = |h: &Hit| -> (f64, f64) {
            if !volume {
                return (h.surface_km - seed.arc, 0.);
            }
            let (sin, cos) = target.bearing(h.at).to_radians().sin_cos();
            let d = target.distance(h.at);
            (d * cos, d * sin)
        };
        let mut h = seed.initial.or_else(|| trace(l, cfg))?;
        let mut best = h.at.distance(target);
        for _ in 0..24 {
            if ctl.cancelled() {
                return None;
            }
            if best <= miss.min(0.01).min(options.off_gc.threshold_km * 0.1) {
                break;
            }
            let (x, y) = residual(&h);
            let deriv = |az: bool| {
                let step_deg = if seed.edge && cfg.tolerance <= 1e-9 && best < 10. {
                    0.00002
                } else {
                    0.002
                };
                for step in [step_deg, -step_deg, 0.05 * step_deg, -0.05 * step_deg] {
                    let mut q = l;
                    if az {
                        q.az_deg += step
                    } else {
                        q.el_deg += step
                    }
                    if options.allows(q) {
                        if let Some(r) = trace(q, &probes) {
                            let (a, b) = residual(&r);
                            return Some(((a - x) / step, (b - y) / step));
                        }
                    }
                }
                None
            };
            let elevation = deriv(false);
            let (b, d) = if volume {
                let Some(column) = deriv(true) else { break };
                column
            } else {
                (0., 1.)
            };
            let (de, da) = if volume && options.fixed_elevation() {
                // At a fixed takeoff angle only the bearing can move.
                (0., -(b * x + d * y) / (b * b + d * d + 1e-8))
            } else {
                let Some((a, c)) = elevation else { break };
                let det = a * d - b * c;
                if det.abs() < 1e-8 {
                    (
                        -(a * x + c * y) / (a * a + c * c + 1e-8),
                        -(b * x + d * y) / (b * b + d * d + 1e-8),
                    )
                } else {
                    ((b * y - d * x) / det, (c * x - a * y) / det)
                }
            };
            let mut improved = false;
            for k in 0..10 {
                let t = 0.5f64.powi(k);
                let next = Launch::new(
                    (l.az_deg + da.clamp(-8., 8.) * t).rem_euclid(360.),
                    options.bounded(l.el_deg + de.clamp(-5., 5.) * t),
                );
                if next == l || !options.allows(next) {
                    continue;
                }
                if let Some(trial) = trace(next, if k == 0 { cfg } else { &probes }) {
                    let gap = trial.at.distance(target);
                    if gap < best {
                        h = trial;
                        best = gap;
                        l = next;
                        improved = true;
                        break;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        if best > miss {
            return None;
        }
        // Plot retention must never change classification. Replay only accepted
        // compact volume hits, avoiding path storage for grid and Newton probes.
        let hit = if (volume || cfg.paths) && h.legs.iter().any(|leg| leg.path.is_empty()) {
            trace(
                l,
                &Settings {
                    paths: true,
                    ..cfg.clone()
                },
            )?
        } else {
            h
        };
        Self::checked_connection(tx, target, hit, options, cfg, seed.stationary)
    }

    fn checked_connection(
        tx: &Station,
        target: Geo,
        mut hit: Hit,
        options: Search,
        cfg: &Settings,
        stationary: bool,
    ) -> Option<Connection> {
        let volume = cfg.geometry == Geometry::Volume;
        let miss = options.miss_km;
        let miss_km = hit.at.distance(target);
        if !options.allows(hit.launch) || !miss_km.is_finite() || miss_km > miss {
            return None;
        }
        let (long_path, deviation) =
            PathDeviation::measure(tx.at, target, &hit, options.off_gc.threshold_km);
        // A loose endpoint tolerance alone must never qualify an off-axis
        // result. In particular a missed straight launch is not evidence of a
        // displaced route if its largest departure is the landing itself.
        if (deviation.class == PathClass::OffGreatCircle
            && deviation
                .peak_km
                .is_some_and(|peak| peak.abs() <= miss_km + 1e-8))
            || (long_path && !options.long_path)
            || (volume
                && deviation
                    .tx_offset_deg
                    .is_some_and(|v| v.abs() > options.off_gc.max_span_deg + 1e-6))
        {
            return None;
        }
        if !cfg.paths {
            for leg in &mut hit.legs {
                if !leg.path.is_empty() {
                    std::sync::Arc::make_mut(leg).path = Vec::new();
                }
            }
        }
        Some(Connection {
            long_path,
            deviation,
            hit,
            miss_km,
            stationary_seed: stationary,
        })
    }
}
// Bracket an isolated range extremum between two homed rays. Golden
// section retains one evaluation per contraction. A missing ray or a
// reversal of the offset's sign invalidates the assumed fold. After 15
// contractions the bracket is narrower than 16 ternary subdivisions.
fn fold_offset(at: impl Fn(f64) -> Option<f64>) -> Option<f64> {
    let mid = at(0.5)?;
    if !mid.is_finite() || mid.abs() < 0.001 {
        return None;
    }
    let checked = |x| {
        let y = at(x)? * mid.signum();
        (y.is_finite() && y >= 0.).then_some(y)
    };
    const PHI: f64 = 0.6180339887498949;
    let (mut a, mut b) = (0., 1.);
    let (mut u, mut v) = (1. - PHI, PHI);
    let (mut fu, mut fv) = (checked(u)?, checked(v)?);
    let mut best = mid.abs().max(fu).max(fv);
    for _ in 0..15 {
        if fu > fv {
            b = v;
            v = u;
            fv = fu;
            u = b - PHI * (b - a);
            fu = checked(u)?;
        } else {
            a = u;
            u = v;
            fu = fv;
            v = a + PHI * (b - a);
            fv = checked(v)?;
        }
        best = best.max(fu).max(fv);
    }
    Some(best)
}

mod fold;

/// Two verified geometric solutions and a finite uniform field near their fold.
#[derive(Debug)]
pub struct FoldResult {
    pub lower: Connection,
    pub upper: Connection,
    pub uniform: special::UniformFold,
    pub center_dbm1: f64,
    pub mean_dbm1: f64,
    pub reference_offset_km: f64,
}
impl Engine<'_> {
    /// Recover a pair of scalar rays at an isolated fold. In 3D the offset
    /// is measured in the receiver's tangent plane, including lateral folds.
    /// Both rays must pass the selected path policy and both terrain masks.
    pub fn diffraction(
        &self,
        tx: &Station,
        rx: &Station,
        service: &Service,
        width_km: f64,
        options: Search,
        ctl: &Control,
    ) -> Result<Vec<FoldResult>, Error> {
        self.diffraction_many(
            tx,
            std::slice::from_ref(rx),
            service,
            width_km,
            options,
            ctl,
            false,
        )
        .map(|mut rows| rows.remove(0).0)
    }

    /// Search just the arc selected by `options.long_path` and return the
    /// underlying search's limited flag, including when no pair survived.
    pub fn diffraction_arc(
        &self,
        tx: &Station,
        rx: &Station,
        service: &Service,
        width_km: f64,
        options: Search,
        ctl: &Control,
    ) -> Result<(Vec<FoldResult>, bool), Error> {
        self.diffraction_arc_batch(
            tx,
            std::slice::from_ref(rx),
            service,
            width_km,
            options,
            ctl,
        )
        .map(|mut rows| rows.remove(0))
    }

    /// Solve one arc for a receiver grid. Discovery shares launch fans within
    /// each bearing. Pairing, terrain and antenna gains remain station-specific.
    /// There is one row in input order even for an empty or limited search.
    pub fn diffraction_arc_batch(
        &self,
        tx: &Station,
        receivers: &[Station],
        service: &Service,
        width_km: f64,
        options: Search,
        ctl: &Control,
    ) -> Result<Vec<(Vec<FoldResult>, bool)>, Error> {
        self.diffraction_many(tx, receivers, service, width_km, options, ctl, true)
    }

    fn diffraction_many(
        &self,
        tx: &Station,
        receivers: &[Station],
        service: &Service,
        width_km: f64,
        options: Search,
        ctl: &Control,
        single_arc: bool,
    ) -> Result<Vec<(Vec<FoldResult>, bool)>, Error> {
        use rayon::prelude::*;
        if self.settings.method != Method::J {
            return Err(Error::Unsupported);
        }
        if width_km < 0. || !width_km.is_finite() {
            return Err(Error::Invalid("cell width"));
        }
        service.validate(self.settings.mhz)?;
        for rx in receivers {
            rx.validate(self.settings.mhz)?;
        }
        let mut cfg = self.settings.clone();
        cfg.method = Method::C;
        cfg.paths = false;
        cfg.tolerance = cfg.tolerance.min(1e-9);
        let mut search = options;
        search.miss_km = search.miss_km.min(0.0002);
        search.off_gc.policy = PathPolicy::Automatic;
        let nested = ctl.child();
        tx.validate(cfg.mhz)?;
        // Class and terrain selection must not make unrelated roots adjacent.
        let geometry = tx.without_terrain();
        let mut rows = Vec::with_capacity(receivers.len());
        for chunk in receivers.chunks(self.receiver_batch_size(search)) {
            if ctl.cancelled() {
                return Err(Error::Cancelled);
            }
            let targets: Vec<_> = chunk.iter().map(|rx| rx.at).collect();
            let connections = if single_arc {
                self.connect_arc_batch(&geometry, &targets, search, &nested)?
            } else {
                self.connect_batch(&geometry, &targets, search, &nested)?
            };
            // Use indexed parallel iteration. There can be several folds at
            // one receiver and none at the next, even on the same bearing.
            let mut timer = crate::gpu::Timer::start();
            let pairs: Vec<_> = chunk
                .par_iter()
                .zip(connections)
                .map(|(rx, connections)| {
                    let ctl = &nested;
                    let result = self.pair_folds(
                        &geometry,
                        tx,
                        rx,
                        service,
                        width_km,
                        options,
                        &cfg,
                        connections.paths,
                        ctl,
                    );
                    (result, connections.limited || ctl.cancelled())
                })
                .collect();
            if ctl.cancelled() {
                return Err(Error::Cancelled);
            }
            timer.mark("fold_pairing");
            rows.extend(pairs);
            ctl.report(Stage::Refine, rows.len(), receivers.len());
        }
        ctl.report(Stage::Complete, rows.len(), receivers.len());
        Ok(rows)
    }
    #[allow(clippy::too_many_arguments)]
    fn pair_folds(
        &self,
        geometry: &Station,
        tx: &Station,
        rx: &Station,
        service: &Service,
        width_km: f64,
        options: Search,
        cfg: &Settings,
        mut paths: Vec<Connection>,
        ctl: &Control,
    ) -> Vec<FoldResult> {
        paths.sort_by(|a, b| {
            a.hit
                .hops
                .cmp(&b.hit.hops)
                .then(a.long_path.cmp(&b.long_path))
                .then(a.hit.launch.el_deg.total_cmp(&b.hit.launch.el_deg))
        });
        let mut result = vec![];
        let volume = cfg.geometry == Geometry::Volume;
        let candidates = if volume {
            fold::candidates(geometry.at, &paths, ctl)
        } else {
            (1..paths.len()).map(|j| (j - 1, j)).collect()
        };
        let count = candidates.len();
        let mut paths: Vec<_> = paths.into_iter().map(Some).collect();
        let mut done = 0;
        for (i, j) in candidates {
            if ctl.cancelled() {
                break;
            }
            done += 1;
            ctl.report(Stage::Refine, done, count);
            let Some(lo) = paths[i].take() else { continue };
            let Some(hi) = paths[j].as_ref() else {
                continue;
            };
            if lo.long_path != hi.long_path || lo.hit.history != hi.hit.history {
                continue;
            }
            let (l, h) = (&lo.hit, &hi.hit);
            if l.spreading_km.is_none() || h.spreading_km.is_none() {
                continue;
            }
            let (Some(a), Some(b)) = (l.dbm1(tx, Some(rx), cfg.mhz), h.dbm1(tx, Some(rx), cfg.mhz))
            else {
                continue;
            };
            // First-order action correction for the finite homing residual.
            let phase = |p: &Hit| {
                let end = p.at.ecef(0.);
                let n = (1. - plasma_ratio(self.env.ne(end), cfg.mhz)).sqrt();
                p.phase_km + n * p.legs.last().unwrap().direction.dot(rx.at.ecef(0.) - end)
            };
            let Some(uniform) =
                special::UniformFold::from_pair(cfg.mhz, [phase(l), phase(h)], [lin(a), lin(b)])
            else {
                continue;
            };
            let trace = |q| {
                if !options.allows(q) {
                    return None;
                }
                self.run(geometry, q, ctl, cfg, Some(&l.history))
                    .hits
                    .pop()
                    .filter(|p| p.history == l.history)
            };
            let offset = if volume {
                fold::offset(geometry.at, rx.at, l.launch, h.launch, |q| {
                    Some(trace(q)?.at)
                })
            } else {
                let da = (h.launch.az_deg - l.launch.az_deg + 180.).rem_euclid(360.) - 180.;
                fold_offset(|t| {
                    let q = Launch::new(
                        l.launch.az_deg + da * t,
                        l.launch.el_deg + (h.launch.el_deg - l.launch.el_deg) * t,
                    );
                    Some(trace(q)?.surface_km - l.surface_km)
                })
            };
            let Some(offset) = offset else { continue };
            let mean = uniform.mean_power(1., width_km / offset, service.bandwidth_hz);
            if !mean.is_finite() || mean <= 0. {
                continue;
            }
            // Consume the entire pair even if a strict policy rejects one.
            let hi = paths[j].take().expect("paired upper ray");
            if !options.off_gc.policy.accepts(lo.deviation.class)
                || !options.off_gc.policy.accepts(hi.deviation.class)
            {
                continue;
            }
            result.push(FoldResult {
                lower: lo,
                upper: hi,
                uniform,
                center_dbm1: db(uniform.field(0.).norm_sqr()),
                mean_dbm1: db(mean),
                reference_offset_km: offset,
            });
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::fold_offset;
    use std::cell::Cell;

    #[test]
    fn folded_pair_reuses_samples_and_detects_invalid_brackets() {
        let calls = Cell::new(0);
        // One interior maximum away from the midpoint, at t=1/sqrt(3).
        let offset = fold_offset(|t| {
            calls.set(calls.get() + 1);
            Some(t * t * t - t)
        })
        .unwrap();
        assert!((offset - 2. / (3. * 3f64.sqrt())).abs() < 1e-6);
        assert!(calls.get() <= 18);
        assert!(fold_offset(|x| (x < 0.6).then_some(1.)).is_none());
        assert!(fold_offset(|x| Some(x - 0.45)).is_none());
        assert!(fold_offset(|_| Some(f64::NAN)).is_none());
    }
}

#[cfg(test)]
mod elevation_tests {
    use super::*;

    fn bounded(start: f64, stop: f64, step_deg: f64) -> Search {
        Search {
            elevation_deg: Some([start, stop]),
            step_deg,
            long_path: false,
            ..Default::default()
        }
    }

    #[test]
    fn inclusive_grid_starts_at_the_requested_angle_and_never_overshoots() {
        assert_eq!(Search::default().elevation_grid(), None);
        assert_eq!(
            bounded(2., 7., 2.).elevation_grid().unwrap(),
            [2., 4., 6., 7.]
        );
        assert_eq!(bounded(23., 23., 1.).elevation_grid().unwrap(), [23.]);
        assert_eq!(bounded(0., 90., 90.).elevation_grid().unwrap(), [0., 90.]);
        let fine = bounded(0., 90., 0.05).elevation_grid().unwrap();
        assert_eq!(fine.len(), 1801);
        assert_eq!(fine.last(), Some(&90.));
        for bad in [
            bounded(4., 3., 1.),
            bounded(-1., 10., 1.),
            bounded(1., 91., 1.),
            bounded(1., 5., 0.),
            bounded(1., 5., f64::NAN),
            bounded(f64::NAN, 5., 1.),
        ] {
            assert!(bad.validate_elevations().is_err());
        }
    }

    #[test]
    fn transmitter_limits_apply_to_the_pilot_and_verified_paths() {
        let tx = Station::at(Geo::new(0., 175.));
        let env = Chapman::default();
        let ctl = Control::default();
        let engine = Engine::new(
            &env,
            Settings {
                max_hops: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let fan = engine.survey(&tx, &[Launch::new(90., 12.)], &ctl).unwrap();
        let target = fan.traces[0].hits[0].at;
        let search = |s| engine.connect(&tx, target, s, &ctl).unwrap();
        let fixed = search(bounded(12., 12., 1.));
        assert!(!fixed.paths.is_empty());
        assert!(fixed.paths.iter().all(|p| p.hit.launch.el_deg == 12.));
        let narrow = search(bounded(11.7, 12.3, 0.5));
        assert!(narrow
            .paths
            .iter()
            .any(|p| (p.hit.launch.el_deg - 12.).abs() < 0.01));
        assert!(narrow
            .paths
            .iter()
            .all(|p| (11.7..=12.3).contains(&p.hit.launch.el_deg)));
        // Newton from a nearby seed would recover the 12° ray without a hard bound.
        assert!(search(bounded(12.5, 13., 0.25)).paths.is_empty());
    }

    #[test]
    fn fixed_elevation_still_searches_bearings_in_a_volume() {
        struct Field;
        impl Medium for Field {
            fn ne(&self, p: Vec3) -> f64 {
                Chapman::default().ne(p)
            }
        }
        let tx = Station::at(Geo::new(0., 175.));
        let ctl = Control::default();
        let engine = Engine::new(
            &Field,
            Settings {
                geometry: Geometry::Volume,
                max_hops: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let fan = engine.survey(&tx, &[Launch::new(90., 12.)], &ctl).unwrap();
        let paths = engine
            .connect(&tx, fan.traces[0].hits[0].at, bounded(12., 12., 1.), &ctl)
            .unwrap()
            .paths;
        assert!(!paths.is_empty());
        assert!(paths.iter().all(|p| p.hit.launch.el_deg == 12.));
    }
}
