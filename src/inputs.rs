use crate::*;
mod sampling;
mod section;
use rayon::prelude::*;
pub use section::{section_blend, SectionStencil};
use std::sync::atomic::{AtomicUsize, Ordering};
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Provider {
    Iri2026,
    NeQuick2,
    Sami3,
    WamIpe,
    Nedm,
    Smi,
    EChaim,
    Glotec,
    Ionosonde,
    Other,
    /// Global Ionospheric Specification (TROPS Level 3).
    Gis,
    /// ICON Level 4.4 SAMI3 geographic grid (I-2).
    IconSami3,
}
#[derive(Clone, Debug)]
pub struct Source {
    pub provider: Provider,
    pub config: String,
    /// Unix UTC. Preserve actual valid time, including on historical replays.
    pub utc: i64,
}
impl Source {
    pub fn new(provider: Provider, config: impl Into<String>, utc: i64) -> Self {
        Self {
            provider,
            config: config.into(),
            utc,
        }
    }
    pub fn require_fresh(&self, epoch: i64, max_age_seconds: u64) -> Result<(), Error> {
        if self.utc.abs_diff(epoch) > max_age_seconds {
            Err(Error::Missing("stale source"))
        } else {
            Ok(())
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DensityUnit {
    PerM3,
    PerCm3,
}
/// One independent layer constraint. Densities are in electrons/m³.
#[derive(Clone, Copy, Debug, Default)]
pub struct Peak {
    pub hm_km: Option<f64>,
    pub nm: Option<f64>,
    pub lo_km: Option<f64>,
    pub hi_km: Option<f64>,
}
impl Peak {
    pub fn frequency(mhz: f64) -> Option<f64> {
        (mhz > 0. && mhz.is_finite()).then_some(1.24e10 * mhz * mhz)
    }
    fn constrain(&mut self, n: f64, rel: f64) -> Result<(), Error> {
        if self.nm.is_some_and(|old| (old - n).abs() > rel * n) {
            return Err(Error::Invalid("conflicting peak amplitudes"));
        }
        self.nm = Some(n);
        Ok(())
    }
}
#[derive(Clone, Debug, Default)]
pub struct Anchors {
    pub d: Peak,
    pub e: Peak,
    pub es: Peak,
    pub f1: Peak,
    pub f2: Peak,
    pub ym_f2: Option<f64>,
    pub tecu: Option<f64>,
}
impl Anchors {
    /// Bind app Model::eval values by output key. GloTEC uses raw density.
    /// Unavailable values are left unbound. Returns false for a diagnostic.
    pub fn bind(&mut self, provider: Provider, key: &str, v: f64) -> Result<bool, Error> {
        if !v.is_finite() {
            return Ok(false);
        }
        let screen_density = if provider == Provider::Glotec {
            v
        } else {
            v * 1e11
        };
        if v <= 0.
            && matches!(
                key,
                "fof2"
                    | "fo_f2"
                    | "fof2_user"
                    | "hmf2"
                    | "hmF2"
                    | "hm_f2"
                    | "hmf2_user"
                    | "nmf2"
                    | "ym_f2"
                    | "fof1"
                    | "fo_f1"
                    | "hmf1"
                    | "hm_f1"
                    | "foe"
                    | "foE"
                    | "fo_e"
                    | "nme"
                    | "NmE"
                    | "hme"
                    | "hm_e"
                    | "foes"
                    | "e_lo"
                    | "e_hi"
                    | "f1_lo"
                    | "f1_hi"
            )
        {
            return Err(Error::Invalid("nonpositive layer constraint"));
        }
        match key {
            "fof2" | "fo_f2" | "fof2_user" => {
                self.f2.constrain(Peak::frequency(v).unwrap(), 0.002)?
            }
            "hmf2" | "hmF2" | "hm_f2" | "hmf2_user" => self.f2.hm_km = Some(v),
            "nmf2" => self.f2.constrain(screen_density, 0.002)?,
            "ym_f2" => self.ym_f2 = Some(v),
            "fof1" | "fo_f1" => self.f1.constrain(Peak::frequency(v).unwrap(), 0.002)?,
            "hmf1" | "hm_f1" => self.f1.hm_km = Some(v),
            "foe" | "foE" | "fo_e" => self.e.constrain(Peak::frequency(v).unwrap(), 0.002)?,
            "nme" | "NmE" => self.e.constrain(screen_density, 0.002)?,
            "hme" | "hm_e" => self.e.hm_km = Some(v),
            "foes" => self.es.nm = Peak::frequency(v),
            "e_lo" => self.e.lo_km = Some(v),
            "e_hi" => self.e.hi_km = Some(v),
            "f1_lo" => self.f1.lo_km = Some(v),
            "f1_hi" => self.f1.hi_km = Some(v),
            "tec" => self.tecu = Some(v),
            _ => return Ok(false),
        }
        if provider == Provider::Nedm && matches!(key, "foE" | "NmE") {
            self.e.hm_km = Some(110.)
        }
        Ok(true)
    }
    /// Adjust a sampled background. Smoothly warp each layer independently,
    /// preserving the lower region during a pure F2 correction.
    fn apply(&self, z: &[f64], y: &mut [f64]) -> Result<(), Error> {
        let mut f2 = self.f2;
        if self.tecu.is_some_and(|t| !t.is_finite() || t < 0.)
            || [self.d, self.e, self.f1, self.f2]
                .windows(2)
                .any(|p| p[0].hm_km.zip(p[1].hm_km).is_some_and(|(a, b)| a >= b))
        {
            return Err(Error::Invalid("TEC or layer ordering"));
        }
        if let (Some(h), Some(w)) = (f2.hm_km, self.ym_f2) {
            if !(0.0..h).contains(&w) {
                return Err(Error::Invalid("F2 semi-thickness"));
            }
            f2.lo_km = Some(h - w / std::f64::consts::SQRT_2);
        }
        for (p, l, r, hm, width) in [
            (self.d, 50., 98., 80., 7.),
            (self.e, 90., 152., 110., 10.),
            (self.f1, 130., 240., 180., 24.),
            (f2, 170., 900., 300., 48.),
        ] {
            if p.hm_km.is_none() && p.nm.is_none() {
                continue;
            }
            let k = (1..z.len() - 1)
                .filter(|&i| {
                    z[i] > l && z[i] < r && y[i] > 0. && y[i] >= y[i - 1] && y[i] > y[i + 1]
                })
                .max_by(|&a, &b| y[a].total_cmp(&y[b]));
            let old = k.map_or(hm, |i| z[i]);
            let new = p.hm_km.unwrap_or(old);
            let n = k.map_or(0., |i| y[i]);
            let goal = p.nm.unwrap_or(n);
            if !new.is_finite()
                || new <= l
                || new >= r
                || !goal.is_finite()
                || goal <= 0.
                || p.lo_km.is_some_and(|x| !x.is_finite() || x >= new)
                || p.hi_km.is_some_and(|x| !x.is_finite() || x <= new)
            {
                return Err(Error::Invalid("incompatible layer anchors"));
            }
            let orig = y.to_vec();
            for (i, &h) in z.iter().enumerate() {
                if h <= l || h >= r {
                    continue;
                }
                let u = if h < new {
                    (new - h) / (new - l)
                } else {
                    (h - new) / (r - new)
                };
                let w = (1. - u).powi(2) * (1. + 2. * u);
                let edge = if h < new { p.lo_km } else { p.hi_km };
                if k.is_none() {
                    let dz = (h - new) / width;
                    let extra = goal * (0.5 * (1. - dz - (-dz).exp())).exp();
                    y[i] = (1. - w) * orig[i] + w * extra;
                } else {
                    let old_h = if h < new {
                        old - (old - l) * u
                    } else {
                        old + (r - old) * u
                    };
                    y[i] = sample(z, &orig, old_h) * (w * (goal / n).ln()).exp();
                }
                if let Some(bound) = edge {
                    let t = (h - new) / (bound - new);
                    let blend = if t <= 1. { 1. } else { (2. - t).clamp(0., 1.) };
                    y[i] += w * blend * (goal * 2f64.powf(-t * t) - y[i]);
                }
            }
        }
        if let Some(n) = self.es.nm {
            let hm = self.es.hm_km.unwrap_or(105.);
            if !(90.0..=140.).contains(&hm) || !n.is_finite() || n <= 0. {
                return Err(Error::Invalid("Es"));
            }
            for (&h, x) in z.iter().zip(y) {
                *x = x.max(n * (-0.5 * ((h - hm) / 1.8).powi(2)).exp())
            }
        }
        Ok(())
    }
}
fn slope(a: f64, b: f64) -> f64 {
    if a * b <= 0. {
        0.
    } else {
        2. * a * b / (a + b)
    }
}
fn cubic(a: f64, b: f64, c: f64, d: f64, t: f64) -> f64 {
    b + (c - b) * t * t * (3. - 2. * t) + t * (1. - t) * ((1. - t) * a - t * d)
}
fn sample(z: &[f64], y: &[f64], h: f64) -> f64 {
    let j = z.partition_point(|x| *x < h).clamp(1, z.len() - 1);
    let i = j - 1;
    let len = z[j] - z[i];
    let t = ((h - z[i]) / len).clamp(0., 1.);
    let delta = |i: usize| (y[i + 1] - y[i]) / (z[i + 1] - z[i]);
    let m = delta(i);
    let a = if i == 0 { m } else { slope(delta(i - 1), m) };
    let d = if j == z.len() - 1 {
        m
    } else {
        slope(m, delta(j))
    };
    cubic(a * len, y[i], y[j], d * len, t).max(0.)
}
/// Longitude-periodic geographic field. One node means a stratified column.
/// Longitude wraps without a duplicated meridian. Native grid nodes are
/// kept at their original coordinates, including cell-centered rows.
pub struct Volume {
    z: Vec<f64>,
    nlat: usize,
    nlon: usize,
    pub(crate) lat0: f64,
    pub(crate) dlat: f64,
    pub(crate) lon0: f64,
    values: Vec<f64>,
    slopes: Vec<f64>,
    pub sources: Vec<Source>,
    pub tec_residuals: Vec<Option<f64>>,
}
impl Volume {
    pub fn column(
        source: Source,
        z: Vec<f64>,
        values: Vec<f64>,
        unit: DensityUnit,
        anchors: Anchors,
    ) -> Result<Self, Error> {
        if z.len() != values.len() {
            return Err(Error::Invalid("column length"));
        }
        Self::prepare(
            vec![source],
            z,
            (1, 1),
            unit,
            |_, _, out| {
                out.copy_from_slice(&values);
                Ok(anchors.clone())
            },
            &Control::default(),
        )
    }
    /// Fill each column using the host evaluator. The sampler is called once per grid node.
    /// Missing data is an error. Supply a named background explicitly where required.
    pub fn prepare(
        sources: Vec<Source>,
        z: Vec<f64>,
        shape: (usize, usize),
        unit: DensityUnit,
        sampler: impl Fn(Geo, &[f64], &mut [f64]) -> Result<Anchors, Error> + Sync,
        ctl: &Control,
    ) -> Result<Self, Error> {
        let (ny, nx) = shape;
        if shape != (1, 1) && (ny < 3 || nx < 4) {
            return Err(Error::Invalid("field grid"));
        }
        let dlat = 180. / ny.saturating_sub(1).max(1) as f64;
        Self::prepare_columns(
            sources,
            z,
            shape,
            [-90., dlat, -180.],
            unit,
            |i, heights, out| {
                let at = if nx == 1 {
                    Geo::default()
                } else {
                    Geo::new(
                        -90. + 180. * (i / nx) as f64 / (ny - 1) as f64,
                        if i / nx == 0 || i / nx == ny - 1 {
                            0.
                        } else {
                            -180. + 360. * (i % nx) as f64 / nx as f64
                        },
                    )
                };
                sampler(at, heights, out)
            },
            ctl,
        )
    }

    /// Import global, periodic samples by their original indices. Latitude
    /// is (southernmost node, positive spacing, rows), longitude is
    /// (first node, eastward columns). No duplicated wrap column.
    pub fn prepare_native(
        source: Source,
        z: Vec<f64>,
        latitude: (f64, f64, usize),
        longitude: (f64, usize),
        unit: DensityUnit,
        sampler: impl Fn(usize, usize, &mut [f64]) -> Result<(), Error> + Sync,
        ctl: &Control,
    ) -> Result<Self, Error> {
        let (lat0, dlat, ny) = latitude;
        let (lon0, nx) = longitude;
        let last = lat0 + dlat * ny.saturating_sub(1) as f64;
        if ny < 2
            || nx < 2
            || !lon0.is_finite()
            || !lat0.is_finite()
            || !dlat.is_finite()
            || dlat <= 0.
            || lat0 < -90.0001
            || last > 90.0001
            || lat0 > -90. + dlat
            || last < 90. - dlat
        {
            return Err(Error::Invalid("native geographic axes"));
        }
        Self::prepare_columns(
            vec![source],
            z,
            (ny, nx),
            [lat0, dlat, lon0],
            unit,
            |i, _, out| {
                sampler(i / nx, i % nx, out)?;
                Ok(Anchors::default())
            },
            ctl,
        )
    }

    fn prepare_columns(
        sources: Vec<Source>,
        z: Vec<f64>,
        shape: (usize, usize),
        [lat0, dlat, lon0]: [f64; 3],
        unit: DensityUnit,
        sampler: impl Fn(usize, &[f64], &mut [f64]) -> Result<Anchors, Error> + Sync,
        ctl: &Control,
    ) -> Result<Self, Error> {
        let (ny, nx) = shape;
        if sources.iter().any(|s| s.config.trim().is_empty())
            || sources.is_empty()
            || z.len() < 3
            || z[0] != 0.
            || !z.windows(2).all(|w| w[1].is_finite() && w[1] > w[0])
        {
            return Err(Error::Invalid("field grid"));
        }
        let count = ny.checked_mul(nx).ok_or(Error::Budget)?;
        let size = count
            .checked_mul(z.len())
            .filter(|&n| n <= 67_108_864)
            .ok_or(Error::Budget)?;
        let mut values = vec![f64::NAN; size];
        let done = AtomicUsize::new(0);
        let tec_residuals = values
            .par_chunks_mut(z.len())
            .enumerate()
            .map(|(i, out)| {
                if ctl.cancelled() {
                    return Err(Error::Cancelled);
                }
                let anchors = sampler(i, &z, out)?;
                for n in out.iter_mut() {
                    if unit == DensityUnit::PerCm3 {
                        *n *= 1e6
                    }
                    if !n.is_finite() || *n < 0. {
                        return Err(Error::Missing("density column"));
                    }
                }
                anchors.apply(&z, out)?;
                if out.iter().any(|x| !x.is_finite() || *x < 0.) {
                    return Err(Error::Invalid("reconstruction"));
                }
                ctl.report(
                    Stage::Prepare,
                    done.fetch_add(1, Ordering::Relaxed) + 1,
                    count,
                );
                Ok(anchors.tecu.map(|v| {
                    z.windows(2)
                        .zip(out.windows(2))
                        .map(|(a, b)| (a[1] - a[0]) * (b[1] + b[0]) * 0.5e-13)
                        .sum::<f64>()
                        - v
                }))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        // Derivatives are cached only at native knots, with a fixed memory ceiling.
        let slopes = sampling::vertical_slopes(&values, &z, ctl)?;
        Ok(Self {
            slopes,
            z,
            nlat: ny,
            nlon: nx,
            lat0,
            dlat,
            lon0,
            values,
            sources,
            tec_residuals,
        })
    }
}
impl Volume {
    #[cfg(any(test, feature = "cubecl", feature = "wgpu"))]
    pub(crate) fn nodes(&self) -> &[f64] {
        &self.values
    }
}
impl Medium for Volume {
    fn device_density(&self) -> Option<DensitySource<'_>> {
        Some(DensitySource::Grid(self))
    }
    fn top_km(&self) -> f64 {
        *self.z.last().unwrap()
    }
    fn stratified(&self) -> bool {
        self.nlon == 1
    }
    fn uses_default_dipole(&self) -> bool {
        true
    }
    fn ne(&self, p: Vec3) -> f64 {
        self.lookup(p)
    }
    fn ne_batch(&self, points: &[Vec3], values: &mut [f64]) {
        self.batch(points, values)
    }
    fn ne_column(&self, up: Vec3, heights_km: &[f64], values: &mut [f64]) {
        self.column_at(up, heights_km, values)
    }
    fn provenance(&self) -> String {
        format!("prepared columns {:?}", self.sources)
    }
}
