use crate::radio::{db, lin};
use crate::*;
use rayon::prelude::*;
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct Grid {
    pub bearings: usize,
    pub elevations: Vec<f64>,
    pub columns: usize,
    pub ranges: usize,
    pub radius_km: f64,
}
impl Default for Grid {
    fn default() -> Self {
        Self {
            bearings: 180,
            elevations: vec![
                0.5, 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 12., 14., 16., 18., 20., 23., 26.,
                30., 35., 40., 47., 55., 65., 77., 89.,
            ],
            columns: 360,
            ranges: 200,
            radius_km: EARTH * PI,
        }
    }
}
impl Grid {
    pub fn launches(&self) -> Result<Vec<Launch>, Error> {
        if self.bearings < 4
            || self.elevations.len() < 2
            || self
                .bearings
                .checked_mul(self.elevations.len())
                .is_none_or(|n| n > 2_000_000)
            || self.columns < 4
            || self.ranges == 0
            || self
                .columns
                .checked_mul(self.ranges)
                .is_none_or(|n| n > 4_000_000)
            || !(1.0..=PI * EARTH).contains(&self.radius_km)
            || !self
                .elevations
                .windows(2)
                .all(|v| v[0] >= 0. && v[1] <= 90. && v[0] < v[1])
        {
            return Err(Error::Invalid("raster grid"));
        }
        Ok((0..self.bearings)
            .flat_map(|i| {
                self.elevations
                    .iter()
                    .map(move |&el| Launch::new(360. * i as f64 / self.bearings as f64, el))
            })
            .collect())
    }
    pub fn point(&self, origin: Geo, col: usize, range: usize) -> Geo {
        origin.destination(
            360. * (col as f64 + 0.5) / self.columns as f64,
            (range as f64 + 0.5) * self.radius_km / self.ranges as f64,
        )
    }
}
#[derive(Debug, Clone)]
pub struct Cell {
    pub reading: Reading,
    pub one_watt_dbm: f64,
    pub strongest_hops: usize,
    pub fewest_usable_hops: Option<usize>,
    pub arrival_el: f64,
    pub delay_spread_ms: f64,
    pub paths: usize,
    pub approximate: bool,
    pub substituted: bool,
    pub best_launch: Launch,
}
#[derive(Debug)]
pub struct Raster {
    pub mhz: f64,
    pub grid: Grid,
    pub origin: Geo,
    pub cells: Vec<Option<Cell>>,
    pub incomplete: bool,
    pub rejected_triangles: usize,
    pub provenance: String,
    /// Inbound maps approximate reciprocal geometry. Recheck a cell forward for precision.
    pub inbound: bool,
}
impl Raster {
    pub fn at(&self, col: usize, range: usize) -> Option<&Cell> {
        if col >= self.grid.columns || range >= self.grid.ranges {
            return None;
        }
        self.cells[col * self.grid.ranges + range].as_ref()
    }
    pub fn csv(&self, mut out: impl std::io::Write) -> std::io::Result<()> {
        writeln!(out,"lat,lon,signal_dbm,snr_db,margin_db,receivable,s_units,over_s9_db,required_w,conditional_reliability,hops,arrival_el_deg,delay_spread_ms,paths,approximate,substituted")?;
        for (i, c) in self.cells.iter().enumerate() {
            let g = self
                .grid
                .point(self.origin, i / self.grid.ranges, i % self.grid.ranges);
            write!(out, "{:.6},{:.6}", g.lat, g.lon)?;
            if let Some(c) = c {
                let v = c.reading;
                writeln!(
                    out,
                    ",{:.3},{:.3},{:.3},{},{:.3},{:.3},{:.8e},{:.6},{},{:.3},{:.5},{},{},{}",
                    v.dbm,
                    v.snr_db,
                    v.margin_db,
                    v.receivable,
                    v.s_units,
                    v.over_s9_db,
                    v.required_w,
                    v.reliability,
                    c.strongest_hops,
                    c.arrival_el,
                    c.delay_spread_ms,
                    c.paths,
                    c.approximate,
                    c.substituted
                )?
            } else {
                writeln!(out, ",,,,,,,,,,,,,,")?
            }
        }
        Ok(())
    }
}
/// Select a single map arc while retaining its bracketing launch samples.
/// For Volume, supply each trace's (long arc, absolute peak excursion in km)
/// in hit order. Use NaN for an undefined plane. Sweep ignores this table.
#[derive(Clone, Copy)]
pub struct ArcProjection<'a> {
    pub long_path: bool,
    pub off_gc: OffGreatCircle,
    pub deviations: &'a [Vec<(bool, f64)>],
}

/// One interpolated arrival in a map pixel, before combining path powers.
#[derive(Clone)]
pub struct Contribution {
    pub launch: Launch,
    /// Route at the receiver after interpolation. Without an arc projection
    /// there is no reference plane or threshold for classification.
    pub class: PathClass,
    /// One-watt received level, in dBm, including the endpoint patterns.
    pub dbm: f64,
    pub hops: usize,
    /// Receiver elevation angle in degrees.
    pub arrival: f64,
    /// Group delay in milliseconds.
    pub delay: f64,
    /// Horizontal power fraction at the transmitter, if polarized.
    pub tx_h: Option<f64>,
    /// Minimum and maximum hop apex height above the surface.
    pub apex_span_km: (f64, f64),
    pub(crate) history: u32,
    pub(crate) approx: bool,
    pub(crate) sub: bool,
}
pub(crate) fn summarize(
    mut v: Vec<Contribution>,
    service: &Service,
    mhz: f64,
    noise: Option<f64>,
) -> Option<Cell> {
    v.sort_by(|a, b| b.dbm.total_cmp(&a.dbm));
    let best = v.first()?;
    let level = db(v.iter().map(|a| lin(a.dbm)).sum());
    let reading = service.reading(level, mhz, noise);
    let mut fewest = None;
    let (mut first, mut last) = (best.delay, best.delay);
    for q in &v {
        let margin = reading.margin_db + (q.dbm - level);
        if margin >= 0. {
            fewest = Some(fewest.map_or(q.hops, |x: usize| x.min(q.hops)))
        }
        if q.dbm >= best.dbm - 10. && margin >= -10. {
            first = first.min(q.delay);
            last = last.max(q.delay)
        }
    }
    Some(Cell {
        reading,
        one_watt_dbm: level,
        strongest_hops: best.hops,
        fewest_usable_hops: fewest,
        arrival_el: best.arrival,
        delay_spread_ms: last - first,
        paths: v.len(),
        best_launch: best.launch,
        approximate: v.iter().any(|q| q.approx),
        substituted: v.iter().any(|q| q.sub),
    })
}
pub(crate) fn triangles(grid: &Grid) -> Vec<[usize; 3]> {
    let m = grid.elevations.len();
    let mut out = Vec::with_capacity(2 * grid.bearings * (m - 1));
    for i in 0..grid.bearings {
        let a = i * m;
        let b = (i + 1) % grid.bearings * m;
        for j in 0..m - 1 {
            out.push([a + j, b + j, a + j + 1]);
            out.push([b + j, b + j + 1, a + j + 1]);
        }
    }
    out
}
impl Engine<'_> {
    pub fn map(
        &self,
        station: &Station,
        service: &Service,
        grid: &Grid,
        ctl: &Control,
    ) -> Result<Raster, Error> {
        if self.settings.geometry == Geometry::Section
            || matches!(self.settings.method, Method::F | Method::J)
        {
            return Err(Error::Unsupported);
        }
        station.validate(self.settings.mhz)?;
        service.validate(self.settings.mhz)?;
        let launches = grid.launches()?;
        let mut cfg = self.settings.clone();
        cfg.paths = false;
        // Keep bracketing vertices even where the vertex itself is blocked.
        let traces = self.batch(&station.without_terrain(), &launches, ctl, &cfg)?;
        self.deposit(station, service, grid, &traces, ctl)
    }
    /// Re-score the same full angular survey at a new power, orientation or noise.
    /// Traces must come from this engine with the same origin and height.
    pub fn deposit(
        &self,
        station: &Station,
        service: &Service,
        grid: &Grid,
        traces: &[Trace],
        ctl: &Control,
    ) -> Result<Raster, Error> {
        self.validate_survey(station, service, grid, traces)?;
        self.deposit_mesh(station, service, grid, traces, &triangles(grid), ctl)
    }
    /// Same projection and terrain tests as `deposit`, with a caller-provided
    /// reduction of the individual arrivals at each cell. The result is
    /// column-major. Cancelled maps do not return partial results.
    pub fn deposit_paths<T: Send + Default>(
        &self,
        station: &Station,
        service: &Service,
        grid: &Grid,
        traces: &[Trace],
        ctl: &Control,
        reduce: impl Fn(&[Contribution]) -> T + Sync,
    ) -> Result<Vec<T>, Error> {
        self.deposit_arc_paths(station, service, grid, traces, None, ctl, reduce)
    }
    /// As `deposit_paths`, with optional arc and cross-track selection.
    pub fn deposit_arc_paths<T: Send + Default>(
        &self,
        station: &Station,
        service: &Service,
        grid: &Grid,
        traces: &[Trace],
        projection: Option<ArcProjection<'_>>,
        ctl: &Control,
        reduce: impl Fn(&[Contribution]) -> T + Sync,
    ) -> Result<Vec<T>, Error> {
        self.validate_survey(station, service, grid, traces)?;
        self.deposit_arc_mesh(
            station,
            service,
            grid,
            traces,
            &triangles(grid),
            projection,
            ctl,
            reduce,
        )
    }

    pub(crate) fn deposit_arc_mesh<T: Send + Default>(
        &self,
        station: &Station,
        service: &Service,
        grid: &Grid,
        traces: &[Trace],
        faces: &[[usize; 3]],
        projection: Option<ArcProjection<'_>>,
        ctl: &Control,
        reduce: impl Fn(&[Contribution]) -> T + Sync,
    ) -> Result<Vec<T>, Error> {
        if let Some(arc) = projection {
            if self.settings.geometry == Geometry::Volume
                && (traces.len() != arc.deviations.len()
                    || traces
                        .iter()
                        .zip(arc.deviations)
                        .any(|(t, d)| t.hits.len() != d.len()))
            {
                return Err(Error::Invalid("missing volume deviations"));
            }
        }
        let (cells, _) = self.reduce_mesh(
            station,
            service,
            grid,
            traces,
            faces,
            projection,
            ctl,
            |paths, _| reduce(&paths),
        )?;
        if ctl.cancelled() {
            return Err(Error::Cancelled);
        }
        Ok(cells)
    }
    fn validate_survey(
        &self,
        station: &Station,
        service: &Service,
        grid: &Grid,
        traces: &[Trace],
    ) -> Result<(), Error> {
        let freq = self.settings.mhz;
        station.validate(freq)?;
        service.validate(freq)?;
        let launches = grid.launches()?;
        if launches.len() != traces.len()
            || traces
                .iter()
                .zip(launches)
                .any(|(t, l)| t.launch != l || !t.matches(self, station))
        {
            return Err(Error::Invalid(
                "survey engine, site or launch grid mismatch",
            ));
        }
        Ok(())
    }
}
/// Combine matched service forecasts. Missing support is unknown unless the
/// caller supplies a separate physical closure mask for a given scenario.
#[derive(Clone, Copy, Debug)]
pub struct Scenario<'a> {
    pub raster: &'a Raster,
    pub weight: f64,
    pub closed: Option<&'a [bool]>,
}
#[derive(Clone, Copy, Debug)]
pub struct Reliability {
    pub lower: f64,
    pub upper: f64,
    pub known_weight: f64,
    /// Weighted power quantile. None when missing scenarios could change it.
    pub required_w: Option<f64>,
}
pub fn ensemble(scenarios: &[Scenario<'_>], quantile: f64) -> Result<Vec<Reliability>, Error> {
    let Some(example) = scenarios.first() else {
        return Err(Error::Invalid("no scenarios"));
    };
    let base = example.raster;
    let total = scenarios.iter().map(|s| s.weight).sum::<f64>();
    if !total.is_finite()
        || total <= 0.
        || !(0.0..=1.).contains(&quantile)
        || quantile == 0.
        || scenarios.iter().any(|s| {
            let r = s.raster;
            s.weight < 0.
                || r.cells.len() != base.cells.len()
                || r.mhz != base.mhz
                || r.origin != base.origin
                || r.grid.columns != base.grid.columns
                || r.grid.ranges != base.grid.ranges
                || r.grid.radius_km != base.grid.radius_km
                || r.inbound != base.inbound
                || s.closed.is_some_and(|c| c.len() != r.cells.len())
        })
    {
        return Err(Error::Invalid("incompatible scenarios"));
    }
    Ok((0..base.cells.len())
        .into_par_iter()
        .map(|i| {
            let mut lower = 0.;
            let mut unknown = 0.;
            let mut ps = vec![];
            for s in scenarios {
                if s.weight == 0. {
                    continue;
                }
                let weight = s.weight / total;
                if s.closed.is_some_and(|c| c[i]) {
                    ps.push((f64::INFINITY, weight));
                    continue;
                }
                if let Some(v) = &s.raster.cells[i] {
                    lower += weight * v.reading.reliability;
                    ps.push((v.reading.required_w, weight))
                } else {
                    unknown += weight
                }
            }
            ps.sort_by(|(a, _), (b, _)| a.total_cmp(b));
            let mut cdf = 0.;
            let required_w = if unknown > 0. {
                None
            } else {
                ps.into_iter().find_map(|(w, p)| {
                    cdf += p;
                    (cdf + 1e-12 >= quantile).then_some(w)
                })
            };
            Reliability {
                lower: lower.min(1.),
                upper: (lower + unknown).min(1.),
                known_weight: (1. - unknown).max(0.),
                required_w,
            }
        })
        .collect())
}
