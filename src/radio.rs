use crate::*;
use num_complex::Complex64 as Z;
use std::sync::Arc;
pub(crate) fn lin(db: f64) -> f64 {
    10_f64.powf(0.1 * db)
}
pub(crate) fn db(power: f64) -> f64 {
    10. * power.log10()
}
impl Soil {
    /// Estimate soil from volumetric moisture (ECMWF or SoilGrids water fraction).
    pub fn moisture(v: f64) -> Self {
        let t = v.clamp(0., 0.55);
        let epsilon = 3.03 + t * (9.3 + t * (146. - 76.7 * t));
        let data: [(f64, f64); 6] = [
            (3., 1e-4),
            (7., 3e-4),
            (15., 1e-3),
            (22., 3e-3),
            (30., 1e-2),
            (40., 3e-2),
        ];
        let mut sigma = 0.03;
        for w in data.windows(2) {
            let [(a, x), (b, y)] = [w[0], w[1]];
            if epsilon <= b {
                sigma = x * (y / x).powf((epsilon - a) / (b - a));
                break;
            }
        }
        Self { epsilon, sigma }
    }
    pub fn soilgrids(field_capacity: f64, wilting_point: f64) -> Self {
        Self::moisture((field_capacity + wilting_point) / 2.)
    }
    /// H/V amplitude reflection for an air to lossy dielectric boundary.
    pub fn fresnel(self, mhz: f64, sin_grazing: f64) -> [Z; 2] {
        let s = sin_grazing.abs().clamp(1e-10, 1.);
        let dielectric = Z::new(
            self.epsilon,
            -self.sigma / (std::f64::consts::TAU * mhz * 1e6 * 8.8541878128e-12),
        );
        let root = (dielectric - (1. - s * s)).sqrt();
        [
            (s - root) / (s + root),
            (dielectric * s - root) / (dielectric * s + root),
        ]
    }
}
/// The host's solved one-degree pattern. All grids are elevation-major,
/// model azimuth 0..359. Missing component information gives total gain only.
#[derive(Clone, Debug)]
pub struct Pattern {
    pub mhz: f64,
    pub el_min: i32,
    total: Vec<f32>,
    hv: Option<[Vec<f32>; 2]>,
}
impl Pattern {
    pub(crate) fn has_components(&self) -> bool {
        self.hv.is_some()
    }
    pub fn new(
        mhz: f64,
        el_min: i32,
        total: Vec<f32>,
        hv: Option<[Vec<f32>; 2]>,
    ) -> Result<Self, Error> {
        if !matches!(el_min, 0 | -90) || !mhz.is_finite() || mhz <= 0. {
            return Err(Error::Invalid("antenna definition"));
        }
        let valid =
            |x: &[f32]| x.len() == 360 * (91 - el_min) as usize && x.iter().all(|v| v.is_finite());
        if !valid(&total) || hv.as_ref().is_some_and(|a| a.iter().any(|v| !valid(v))) {
            return Err(Error::Invalid("antenna grid"));
        }
        Ok(Self {
            mhz,
            el_min,
            total,
            hv,
        })
    }
    fn gain(&self, az: f64, el: f64, h_frac: Option<f64>) -> f64 {
        let a = az.rem_euclid(360.);
        let i = (a as usize) % 360;
        let b = (i + 1) % 360;
        let e = el.clamp(self.el_min as f64, 90.) - self.el_min as f64;
        let j = (e as usize).min((90 - self.el_min) as usize - 1);
        let sample = |x: &[f32]| {
            let row = |j: usize| {
                f64::from(x[j * 360 + i]) * (1. - a.fract()) + f64::from(x[j * 360 + b]) * a.fract()
            };
            row(j) + (row(j + 1) - row(j)) * (e - j as f64)
        };
        if let (Some([h, v]), Some(f)) = (&self.hv, h_frac) {
            db(f * lin(sample(h)) + (1. - f) * lin(sample(v)))
        } else {
            sample(&self.total)
        }
    }
}
#[derive(Clone, Debug, Default)]
pub struct Station {
    pub at: Geo,
    pub height_m: f64,
    pub orientation_deg: f64,
    pub antenna: Option<Arc<Pattern>>,
    /// Periodic, uniformly spaced elevation angles clockwise from true north
    /// (no duplicate 360°). NaN means unknown. Accepts native 0.25° profiles.
    pub horizon: Option<Arc<[f32]>>,
    pub noise_figure_db: Option<f64>,
}
impl Station {
    pub fn at(at: Geo) -> Self {
        Self {
            at,
            ..Self::default()
        }
    }
    pub(crate) fn validate(&self, mhz: f64) -> Result<(), Error> {
        if !self.at.valid()
            || !(0.0..=12000.).contains(&self.height_m)
            || !self.orientation_deg.is_finite()
            || self.noise_figure_db.is_some_and(|x| !x.is_finite())
            || self
                .horizon
                .as_ref()
                .is_some_and(|v| v.is_empty() || v.iter().any(|x| x.is_infinite()))
        {
            return Err(Error::Invalid("station"));
        }
        if self
            .antenna
            .as_ref()
            .is_some_and(|p| (p.mhz - mhz).abs() > 1e-6)
        {
            return Err(Error::Invalid("antenna frequency mismatch"));
        }
        Ok(())
    }
    /// Interpolate only between known adjacent bearings. Do not extend a
    /// ridge across missing data, including across north.
    pub fn horizon_deg(&self, az_deg: f64) -> Option<f64> {
        let h = self.horizon.as_deref()?;
        if h.is_empty() || !az_deg.is_finite() {
            return None;
        }
        let x = az_deg.rem_euclid(360.) * h.len() as f64 / 360.;
        let i = x as usize % h.len();
        let a = f64::from(h[i]);
        let t = x.fract();
        let floor = if t == 0. {
            a
        } else {
            a + t * (f64::from(h[(i + 1) % h.len()]) - a)
        };
        floor.is_finite().then_some(floor)
    }

    /// True for unknown terrain and for looks exactly on the horizon.
    pub fn clears_terrain(&self, look: Launch) -> bool {
        self.horizon_deg(look.az_deg)
            .is_none_or(|h| look.el_deg >= h)
    }

    pub(crate) fn without_terrain(&self) -> Self {
        Self {
            horizon: None,
            ..self.clone()
        }
    }

    pub fn gain(&self, look: Launch, h_fraction: Option<f64>) -> Option<f64> {
        if !self.clears_terrain(look) {
            return None;
        }
        Some(self.antenna.as_ref().map_or(0., |p| {
            p.gain(self.orientation_deg - look.az_deg, look.el_deg, h_fraction)
        }))
    }

    // A polarized launch already has half the power in its branch weight.
    // A component pattern supplies the actual split instead.
    pub(crate) fn launch_gain(&self, look: Launch, h_fraction: Option<f64>) -> Option<f64> {
        let mut gain = self.gain(look, h_fraction)?;
        if h_fraction.is_some() && self.antenna.as_ref().is_some_and(|a| a.has_components()) {
            gain += db(2.);
        }
        Some(gain)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Outbound,
    Inbound,
}
#[derive(Clone, Debug)]
pub struct Service {
    pub watts: f64,
    pub bandwidth_hz: f64,
    pub noise_figure_db: f64,
    pub required_snr_db: f64,
    pub sigma_db: f64,
    pub direction: Direction,
    pub remote: Option<Station>,
}
impl Default for Service {
    fn default() -> Self {
        Self {
            watts: 100.,
            bandwidth_hz: 2500.,
            noise_figure_db: 30.,
            required_snr_db: -10.,
            sigma_db: 8.,
            direction: Direction::Outbound,
            remote: None,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    pub dbm: f64,
    pub snr_db: f64,
    pub margin_db: f64,
    pub required_w: f64,
    /// Conditional on the modeled paths, for Gaussian signal variability.
    pub reliability: f64,
    pub receivable: bool,
    pub s_units: f64,
    pub over_s9_db: f64,
}
impl Service {
    pub(crate) fn validate(&self, mhz: f64) -> Result<(), Error> {
        if !(0.0..=1500.).contains(&self.watts)
            || !self.noise_figure_db.is_finite()
            || !self.required_snr_db.is_finite()
            || !self.bandwidth_hz.is_finite()
            || self.bandwidth_hz <= 0.
            || !self.sigma_db.is_finite()
            || self.sigma_db < 0.
        {
            return Err(Error::Invalid("service"));
        }
        if let Some(r) = &self.remote {
            r.validate(mhz)?
        }
        Ok(())
    }
    pub fn reading(&self, dbm_at_one_watt: f64, mhz: f64, noise_figure: Option<f64>) -> Reading {
        let noise = -174. + db(self.bandwidth_hz) + noise_figure.unwrap_or(self.noise_figure_db);
        let dbm = if self.watts == 0. {
            f64::NEG_INFINITY
        } else {
            dbm_at_one_watt + db(self.watts)
        };
        let snr_db = dbm - noise;
        let margin_db = snr_db - self.required_snr_db;
        let required_w = lin(self.required_snr_db + noise - dbm_at_one_watt);
        let excess = dbm + if mhz <= 30. { 73. } else { 93. };
        let receivable = margin_db >= 0.;
        let reliability = if self.sigma_db > 0. {
            0.5 * libm::erfc(-margin_db / (self.sigma_db * 2_f64.sqrt()))
        } else {
            u8::from(receivable) as f64
        };
        Reading {
            dbm,
            snr_db,
            margin_db,
            required_w,
            receivable,
            reliability,
            s_units: (9. + excess / 6.).clamp(0., 9.),
            over_s9_db: excess.max(0.),
        }
    }
}
/// Approximate magnetoionic transverse eigenpolarization just inside a
/// weakly ionized boundary. Components are in local H/V, unit flux.
pub(crate) fn pol(env: &dyn Medium, at: Vec3, dir: Vec3, mhz: f64, mode: Mode) -> [Z; 2] {
    let up = at.unit();
    let hh = up.cross(dir);
    let h = if hh.norm() < 1e-10 {
        Geo::from_ecef(at).ned().1
    } else {
        hh.unit()
    };
    let v = dir.cross(h);
    let b = env.field(up * (EARTH + 95.));
    let y = b * (27992.49 / mhz);
    let t = y.dot(dir);
    let (a, c) = (y.dot(h), y.dot(v));
    let q = a.hypot(c);
    let (a, c) = if q > 1e-14 { (a / q, c / q) } else { (1., 0.) };
    let r = 0.5 * q * q;
    let ratio = if t == 0. { 0. } else { t / (r.hypot(t) + r) };
    let norm = (1. + ratio * ratio).sqrt();
    let o = [Z::new(a, -ratio * c) / norm, Z::new(c, ratio * a) / norm];
    if mode == Mode::X {
        [-o[1].conj(), o[0].conj()]
    } else {
        o
    }
}
pub(crate) fn conversion(incoming: [Z; 2], surface: [Z; 2], outgoing: [Z; 2]) -> f64 {
    (incoming[0] * surface[0] * outgoing[0].conj() + incoming[1] * surface[1] * outgoing[1].conj())
        .norm_sqr()
        .min(1.)
}
