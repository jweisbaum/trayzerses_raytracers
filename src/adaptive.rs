//! Optional refinement of a map's angular launch grid. Each selected
//! edge costs one more launch, shared by all its adjacent triangles.
use crate::*;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

/// Limits and sensitivity for [Engine::survey_adaptive]. Setting either
/// budget to zero preserves the original launch grid and triangle order.
/// The budgets count additional launch directions. A single launch may
/// produce multiple hops or magnetoionic branches.
#[derive(Clone, Copy, Debug)]
pub struct Adaptive {
    /// Maximum launches in addition to the base [Grid]. The total must
    /// fit the same two-million-launch limit as the uniform grid.
    pub max_extra: usize,
    /// Number of refinement passes. Each pass reuses every previous ray.
    pub max_rounds: usize,
    /// Refine edges whose matched paths differ by this surface distance.
    pub range_km: f64,
    /// Refine by one-watt transfer change, including the local antenna.
    pub gain_db: f64,
}

impl Default for Adaptive {
    fn default() -> Self {
        Self {
            max_extra: 1024,
            max_rounds: 3,
            range_km: 350.,
            gain_db: 6.,
        }
    }
}

/// A reusable endpoint survey with a conforming angular triangulation.
/// The base launch order is unchanged and added directions follow it.
/// No path coordinate arrays are retained. Refinement is a sampling
/// heuristic and cannot guarantee detection of lobes with no sampled hits.
#[derive(Debug)]
pub struct AdaptiveSurvey {
    grid: Grid,
    traces: Vec<Trace>,
    faces: Vec<[usize; 3]>,
    rounds: usize,
}
impl AdaptiveSurvey {
    /// Original launch grid and output pixel layout.
    pub fn grid(&self) -> &Grid {
        &self.grid
    }
    /// Endpoints in the same order as the vertex indices in [Self::triangles].
    pub fn traces(&self) -> &[Trace] {
        &self.traces
    }
    /// Indices into [Self::traces]. Faces include the periodic seam.
    pub fn triangles(&self) -> &[[usize; 3]] {
        &self.faces
    }
    /// Number of additional launches actually traced.
    pub fn added(&self) -> usize {
        self.traces.len() - self.grid.bearings * self.grid.elevations.len()
    }
    /// Number of passes that traced new launches.
    pub fn rounds(&self) -> usize {
        self.rounds
    }
    /// Reuse the adaptive triangles for horizon, antenna and arc selection.
    /// For volumes, deviations must be in the order visited by the survey.
    pub fn deposit_arc_paths<T: Send + Default>(
        &self,
        engine: &Engine<'_>,
        station: &Station,
        service: &Service,
        projection: ArcProjection<'_>,
        ctl: &Control,
        reduce: impl Fn(&[Contribution]) -> T + Sync,
    ) -> Result<Vec<T>, Error> {
        engine.deposit_arc_mesh(
            station,
            service,
            &self.grid,
            &self.traces,
            &self.faces,
            Some(projection),
            ctl,
            reduce,
        )
    }

    /// Re-score without tracing. Reuse the same engine, origin and height.
    /// Power, noise or pattern changes are allowed. Edge selection remains
    /// tied to the original survey's local antenna and terrain.
    pub fn deposit(
        &self,
        engine: &Engine<'_>,
        station: &Station,
        service: &Service,
        ctl: &Control,
    ) -> Result<Raster, Error> {
        engine.deposit_mesh(station, service, &self.grid, &self.traces, &self.faces, ctl)
    }
}

type Edge = [usize; 2];
fn edge(a: usize, b: usize) -> Edge {
    [a.min(b), a.max(b)]
}

fn midpoint(a: Launch, b: Launch) -> Launch {
    let az = (b.az_deg - a.az_deg + 180.).rem_euclid(360.) - 180.;
    Launch::new(
        (a.az_deg + az * 0.5).rem_euclid(360.),
        (a.el_deg + b.el_deg) * 0.5,
    )
}

// Order comparable histories by their variation. Any change of family,
// including a skip boundary, outranks a continuous interpolation error.
// Each history prefix is also a hit, so compare only the last apex here.
fn priority(
    a: &Trace,
    b: &Trace,
    fa: &[Option<f64>],
    fb: &[Option<f64>],
    settings: &Adaptive,
) -> f64 {
    if a.hits.len() != b.hits.len() {
        return 10.;
    }
    let mut score = 0_f64;
    for (i, (p, q)) in a.hits.iter().zip(&b.hits).enumerate() {
        if p.history != q.history {
            return 10.;
        }
        let dh = (p.legs[p.hops - 1].apex.norm() - q.legs[q.hops - 1].apex.norm()).abs();
        score = score
            .max(dh / 85.)
            .max((p.surface_km - q.surface_km).abs() / settings.range_km);
        match (fa[i], fb[i]) {
            (Some(x), Some(y)) => score = score.max((x - y).abs() / settings.gain_db),
            (None, None) => (),
            _ => score = score.max(9.),
        }
    }
    score.min(9.)
}

impl AdaptiveSurvey {
    fn candidates(
        &self,
        levels: &[Vec<Option<f64>>],
        settings: &Adaptive,
        quota: usize,
        ctl: &Control,
    ) -> Vec<Edge> {
        let low = self.grid.elevations[0];
        let high = *self.grid.elevations.last().unwrap();
        // The two occurrences of every interior edge have opposite
        // orientation, including at 0/360. Keep one occurrence and both
        // open boundaries. Never bisect the collapsed zenith boundary.
        let mut ranked: Vec<_> = self
            .faces
            .par_iter()
            .flat_map_iter(|&[a, b, c]| {
                [(a, b), (b, c), (c, a)]
                    .into_iter()
                    .filter_map(move |(i, j)| {
                        if ctl.cancelled() {
                            return None;
                        }
                        let u = &self.traces[i];
                        let v = &self.traces[j];
                        let x = u.launch;
                        let y = v.launch;
                        let boundary =
                            x.el_deg == y.el_deg && (x.el_deg == low || x.el_deg == high);
                        if (i > j && !boundary) || (x.el_deg == 90. && y.el_deg == 90.) {
                            return None;
                        }
                        let severity = priority(u, v, &levels[i], &levels[j], settings);
                        if severity < 1. {
                            return None;
                        }
                        let mid = midpoint(x, y);
                        if mid == x || mid == y {
                            return None;
                        }
                        let da = (x.az_deg - y.az_deg + 180.).rem_euclid(360.) - 180.;
                        let span = (da * mid.el_deg.to_radians().cos()).hypot(x.el_deg - y.el_deg);
                        Some((severity, span, edge(i, j)))
                    })
            })
            .collect();
        // Resolve equal scores deterministically. Reverse bits distribute
        // ties around the globe instead of exhausting the budget near north.
        let compare = |a: &(f64, f64, Edge), b: &(f64, f64, Edge)| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2[0].reverse_bits().cmp(&b.2[0].reverse_bits()))
                .then_with(|| a.2[1].cmp(&b.2[1]))
        };
        if ranked.len() > quota {
            ranked.select_nth_unstable_by(quota, compare);
            ranked.truncate(quota);
        }
        ranked.sort_unstable_by(compare);
        ranked.into_iter().map(|(_, _, pair)| pair).collect()
    }
}

/// Replace each parent face exactly once. Cyclic rotation keeps winding
/// consistent even when just one of two neighbours requested a cut.
fn subdivide(faces: &[[usize; 3]], cuts: &HashMap<Edge, usize>) -> Vec<[usize; 3]> {
    let mut out = Vec::with_capacity(faces.len() + 2 * cuts.len());
    for &[a, b, c] in faces {
        let mut vertices = [a, b, c];
        let mut split = [edge(a, b), edge(b, c), edge(c, a)].map(|k| cuts.get(&k).copied());
        match split {
            [None, None, None] => out.push(vertices),
            [Some(u), Some(v), Some(w)] => out.extend([[a, u, w], [u, b, v], [w, v, c], [u, v, w]]),
            _ => {
                // Rotate to bisected AB and unbisected CA. BC is optional.
                while split[0].is_none() || split[2].is_some() {
                    vertices.rotate_left(1);
                    split.rotate_left(1);
                }
                let [a, b, c] = vertices;
                let u = split[0].unwrap();
                out.push([a, u, c]);
                if let Some(v) = split[1] {
                    out.extend([[u, b, v], [u, v, c]])
                } else {
                    out.push([u, b, c])
                }
            }
        }
    }
    out
}

impl Engine<'_> {
    /// Launch a base fan, then refine skip boundaries, mode changes and
    /// large endpoint or transfer changes within the requested budget.
    /// Supports Sweep and Volume for the forward survey methods.
    pub fn survey_adaptive(
        &self,
        station: &Station,
        grid: &Grid,
        settings: &Adaptive,
        ctl: &Control,
    ) -> Result<AdaptiveSurvey, Error> {
        let result = self.refine_grid(station, grid, settings, ctl)?;
        ctl.report(Stage::Complete, result.traces.len(), result.traces.len());
        Ok(result)
    }

    /// Trace and rasterize an adaptive launch grid. For many power or
    /// antenna configurations, keep [Engine::survey_adaptive] and call
    /// [AdaptiveSurvey::deposit] for each configuration.
    pub fn map_adaptive(
        &self,
        station: &Station,
        service: &Service,
        grid: &Grid,
        settings: &Adaptive,
        ctl: &Control,
    ) -> Result<Raster, Error> {
        service.validate(self.settings.mhz)?;
        station.validate(self.settings.mhz)?;
        // As in map(), keep bracketing geometry and test the horizon
        // on interpolated directions during deposit.
        self.refine_grid(&station.without_terrain(), grid, settings, ctl)?
            .deposit(self, station, service, ctl)
    }

    fn refine_grid(
        &self,
        station: &Station,
        grid: &Grid,
        settings: &Adaptive,
        ctl: &Control,
    ) -> Result<AdaptiveSurvey, Error> {
        self.sample_grid(
            station,
            grid,
            settings,
            ctl,
            self.launch_batch_size(),
            false,
            |_| {},
        )
    }

    /// Keep full trajectories only for the current batch. Visit all traces
    /// in mesh order, including new edge midpoints, before discarding paths.
    /// A zero adaptive budget retains the uniform mesh and the same visitor.
    pub fn survey_adaptive_batched(
        &self,
        station: &Station,
        grid: &Grid,
        settings: &Adaptive,
        ctl: &Control,
        batch_size: usize,
        visit: impl FnMut(&Trace),
    ) -> Result<AdaptiveSurvey, Error> {
        self.sample_grid(
            station,
            grid,
            settings,
            ctl,
            batch_size,
            self.settings.paths,
            visit,
        )
    }

    fn sample_grid(
        &self,
        station: &Station,
        grid: &Grid,
        settings: &Adaptive,
        ctl: &Control,
        batch_size: usize,
        paths: bool,
        mut visit: impl FnMut(&Trace),
    ) -> Result<AdaptiveSurvey, Error> {
        if batch_size == 0 {
            return Err(Error::Invalid("empty launch batch"));
        }
        if self.settings.geometry == Geometry::Section
            || matches!(self.settings.method, Method::F | Method::J)
        {
            return Err(Error::Unsupported);
        }
        station.validate(self.settings.mhz)?;
        let launches = grid.launches()?;
        let passes = settings.max_rounds.min(settings.max_extra);
        let budget = if passes == 0 { 0 } else { settings.max_extra };
        if budget > 2_000_000 - launches.len() {
            return Err(Error::Budget);
        }
        if budget > 0
            && ![settings.range_km, settings.gain_db]
                .iter()
                .all(|v| v.is_finite() && *v > 0.)
        {
            return Err(Error::Invalid("adaptive thresholds"));
        }
        let check = |n: usize| {
            if ctl.cancelled() {
                ctl.report(Stage::Cancelled, n, launches.len() + budget);
                Err(Error::Cancelled)
            } else {
                Ok(())
            }
        };
        check(0)?;
        let cfg = Settings {
            paths,
            ..self.settings.clone()
        };
        // The same backend and refinement rules apply to the initial fan
        // and each round of new angular samples.
        let mut sample = |shots: &[Launch], stage: Stage, baseline: usize, total: usize| {
            let mut rows = Vec::with_capacity(shots.len());
            for batch in shots.chunks(batch_size) {
                check(baseline + rows.len())?;
                let progress = ctl.clone();
                let offset = baseline + rows.len();
                let nested = ctl.child().on_progress(move |p| {
                    if p.stage == Stage::Trace {
                        progress.report(stage, offset + p.done, total);
                    }
                });
                for mut trace in self.batch(station, batch, &nested, &cfg)? {
                    check(baseline + rows.len())?;
                    visit(&trace);
                    if paths {
                        trace.exits = Vec::new();
                        // Hops can share a prefix across polarization branches.
                        let mut compact = HashMap::new();
                        for leg in trace.hits.iter_mut().flat_map(|h| &mut h.legs) {
                            let key = Arc::as_ptr(leg);
                            if let Some(old) = compact.get(&key) {
                                *leg = Arc::clone(old);
                            } else {
                                let shared = Arc::strong_count(leg) > 1;
                                Arc::make_mut(leg).path = Vec::new();
                                if shared {
                                    compact.insert(key, Arc::clone(leg));
                                }
                            }
                        }
                    }
                    rows.push(trace);
                }
            }
            Ok::<_, Error>(rows)
        };
        let traces = sample(&launches, Stage::Trace, 0, launches.len())?;
        check(traces.len())?;
        let mut survey = AdaptiveSurvey {
            grid: grid.clone(),
            faces: crate::map::triangles(grid),
            traces,
            rounds: 0,
        };
        if budget == 0 {
            return Ok(survey);
        }
        let mut levels = Vec::new();
        for round in 0..passes {
            let remaining = budget - survey.added();
            if remaining == 0 {
                break;
            }
            ctl.report(Stage::Refine, survey.added(), budget);
            check(survey.traces.len())?;
            // Compute the transfer only once per new hit. These values
            // never enter the output raster, which can use another pattern.
            levels.par_extend(survey.traces[levels.len()..].par_iter().map(|t| {
                t.hits
                    .iter()
                    .map(|h| h.dbm1(station, None, cfg.mhz))
                    .collect::<Vec<_>>()
            }));
            let quota = remaining.div_ceil(passes - round);
            let edges = survey.candidates(&levels, settings, quota, ctl);
            check(survey.traces.len())?;
            if edges.is_empty() {
                break;
            }
            let start = survey.traces.len();
            let cuts: HashMap<_, _> = edges
                .iter()
                .enumerate()
                .map(|(i, &e)| (e, start + i))
                .collect();
            let shots: Vec<_> = edges
                .iter()
                .map(|&[i, j]| midpoint(survey.traces[i].launch, survey.traces[j].launch))
                .collect();
            let extra = sample(&shots, Stage::Refine, survey.added(), budget)?;
            survey.traces.extend(extra);
            survey.faces = subdivide(&survey.faces, &cuts);
            survey.rounds += 1;
            check(survey.traces.len())?;
        }
        Ok(survey)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    fn setup(m: &dyn Medium) -> (Engine<'_>, Station, Grid) {
        let engine = Engine::new(
            m,
            Settings {
                method: Method::G,
                geometry: Geometry::Sweep,
                max_hops: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let tx = Station::at(Geo::new(42., -70.));
        let grid = Grid {
            bearings: 8,
            elevations: vec![5., 15., 25., 50.],
            columns: 64,
            ranges: 80,
            radius_km: 4000.,
        };
        (engine, tx, grid)
    }

    // Check orientation and total area on the unwrapped cylinder. Every
    // edge is either paired with its reverse or on an elevation boundary.
    fn assert_conforming(s: &AdaptiveSurvey) {
        let launches: Vec<_> = s.traces().iter().map(|t| t.launch).collect();
        let distinct: HashSet<_> = launches
            .iter()
            .map(|l| (l.az_deg.to_bits(), l.el_deg.to_bits()))
            .collect();
        assert_eq!(distinct.len(), launches.len());
        let mut area = 0.;
        let mut edges = HashSet::new();
        for &[a, b, c] in s.triangles() {
            let p = launches[a];
            let side = |i: usize| {
                let q = launches[i];
                (
                    (q.az_deg - p.az_deg + 180.).rem_euclid(360.) - 180.,
                    q.el_deg - p.el_deg,
                )
            };
            let (u, v) = side(b);
            let (w, z) = side(c);
            let det = u * z - v * w;
            assert!(det > 0.);
            area += 0.5 * det;
            for e in [(a, b), (b, c), (c, a)] {
                assert!(edges.insert(e));
            }
        }
        let lo = s.grid().elevations[0];
        let hi = *s.grid().elevations.last().unwrap();
        assert!((area - 360. * (hi - lo)).abs() < 1e-6);
        for &(a, b) in &edges {
            let el = launches[a].el_deg;
            let boundary = (el == lo || el == hi) && el == launches[b].el_deg;
            assert_eq!(edges.contains(&(b, a)), !boundary);
        }
    }

    #[test]
    fn zero_budget_preserves_uniform_map_exactly() {
        let m = Chapman::default();
        let (engine, tx, grid) = setup(&m);
        let service = Service::default();
        let ctl = Control::default();
        let uniform = engine.map(&tx, &service, &grid, &ctl).unwrap();
        let cfg = Adaptive {
            max_extra: 0,
            ..Default::default()
        };
        let adaptive = engine
            .map_adaptive(&tx, &service, &grid, &cfg, &ctl)
            .unwrap();
        let bytes = |r: &Raster| {
            let mut v = Vec::new();
            r.csv(&mut v).unwrap();
            v
        };
        assert!(uniform.cells.iter().any(Option::is_some));
        assert_eq!(uniform.rejected_triangles, adaptive.rejected_triangles);
        assert_eq!(uniform.incomplete, adaptive.incomplete);
        assert_eq!(bytes(&uniform), bytes(&adaptive));
    }

    #[test]
    fn refine_skip_boundary_including_seam_and_rescore() {
        let m = Chapman::default();
        let (engine, tx, mut grid) = setup(&m);
        grid.elevations = vec![5., 50.];
        let cfg = Adaptive {
            max_extra: 16,
            max_rounds: 1,
            range_km: 1e9,
            gain_db: 1e9,
        };
        let ctl = Control::default();
        let s = engine.survey_adaptive(&tx, &grid, &cfg, &ctl).unwrap();
        assert_eq!(s.added(), 16);
        assert_eq!(s.triangles().len(), 48);
        assert!(s
            .traces()
            .iter()
            .any(|t| t.launch == Launch::new(337.5, 27.5)));
        assert_conforming(&s);
        let mut service = Service::default();
        let a = s.deposit(&engine, &tx, &service, &ctl).unwrap();
        service.watts *= 10.;
        let b = s.deposit(&engine, &tx, &service, &ctl).unwrap();
        assert!(a.cells.iter().any(Option::is_some));
        for (x, y) in a.cells.iter().zip(b.cells.iter()) {
            if let Some(x) = x {
                assert_eq!(x.paths, 1);
                assert!((y.as_ref().unwrap().reading.snr_db - x.reading.snr_db - 10.).abs() < 1e-9);
            }
        }
        let other = Station::at(Geo::new(43., -70.));
        assert!(matches!(
            s.deposit(&engine, &other, &service, &ctl),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn irregular_multi_pass_refinement_preserves_shared_edges_and_bound() {
        let m = Chapman::default();
        let (engine, tx, grid) = setup(&m);
        let cfg = Adaptive {
            max_extra: 53,
            max_rounds: 4,
            range_km: 10.,
            gain_db: 1.,
        };
        let run = || {
            engine
                .survey_adaptive(&tx, &grid, &cfg, &Control::default())
                .unwrap()
        };
        let a = run();
        assert_eq!(a.rounds(), 4);
        assert_eq!(a.added(), 53);
        assert_conforming(&a);
        let b = run();
        assert_eq!(a.triangles(), b.triangles());
        assert!(a
            .traces()
            .iter()
            .zip(b.traces())
            .all(|(x, y)| x.launch == y.launch));
    }

    #[test]
    fn all_split_patterns_preserve_area_and_winding() {
        let p = [(0., 0.), (2., 0.), (0., 2.), (1., 0.), (1., 1.), (0., 1.)];
        for mask in 0_u32..8 {
            let cuts = [[0, 1], [1, 2], [0, 2]]
                .into_iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(i, k)| (k, i + 3))
                .collect();
            let faces = subdivide(&[[0, 1, 2]], &cuts);
            assert_eq!(faces.len(), 1 + mask.count_ones() as usize);
            let mut area = 0.;
            for [a, b, c] in faces {
                let det =
                    (p[b].0 - p[a].0) * (p[c].1 - p[a].1) - (p[c].0 - p[a].0) * (p[b].1 - p[a].1);
                assert!(det > 0.);
                area += det;
            }
            assert_eq!(area, 4.);
        }
    }

    #[test]
    fn cancellation_and_size_guard() {
        let m = Chapman::default();
        let (engine, tx, grid) = setup(&m);
        let ctl = Control::default();
        let flag = ctl.clone();
        let ctl = ctl.on_progress(move |p| {
            if p.stage == Stage::Refine {
                flag.cancel()
            }
        });
        let invalid = Adaptive {
            max_extra: usize::MAX,
            ..Default::default()
        };
        assert!(matches!(
            engine.survey_adaptive(&tx, &grid, &invalid, &ctl),
            Err(Error::Budget)
        ));
        assert!(matches!(
            engine.survey_adaptive(&tx, &grid, &Adaptive::default(), &ctl),
            Err(Error::Cancelled)
        ));
    }
}
