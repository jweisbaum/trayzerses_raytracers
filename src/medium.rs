/// Layout of a sampled magnetic field. Coordinates are degrees and km.
/// Columns and rows are one degree apart. Include both meridians for a
/// global table. A regional table extends by its edge values outside it.
#[derive(Clone, Copy, Debug)]
pub struct MagneticGrid {
    pub west: i32,
    pub south: i32,
    pub columns: usize,
    pub rows: usize,
    pub base_km: f64,
    pub spacing_km: f64,
    pub levels: usize,
}

use crate::*;
#[derive(Debug, Clone, Copy)]
pub struct Soil {
    pub epsilon: f64,
    pub sigma: f64,
}
impl Soil {
    pub const SEA: Self = Self {
        epsilon: 80.,
        sigma: 5.,
    };
    pub const LAND: Self = Self {
        epsilon: 13.,
        sigma: 0.005,
    };
}
impl Default for Soil {
    fn default() -> Self {
        Self::LAND
    }
}
/// The default is a synthetic tilted dipole, suitable for examples.
pub fn dipole(p: Vec3) -> Vec3 {
    let m = Geo::new(80., -72.).ecef(0.) / EARTH;
    let r = p.unit();
    (m - r * (3. * r.dot(m))) * (3.1e-5 * (EARTH / p.norm()).powi(3))
}
/// One immutable snapshot. Missing densities are NaN, never zero-filled plasma.
pub trait Medium: Send + Sync {
    /// One external propagator bound to this immutable run, if requested.
    fn external(&self) -> Option<&dyn ExternalSolver> {
        None
    }
    fn ne(&self, p: Vec3) -> f64;
    /// Only return a native field when it exactly describes this medium's
    /// density and the medium uses per-leg empirical absorption.
    fn device_density(&self) -> Option<DensitySource<'_>> {
        None
    }
    /// Independent samples. Callers can optimize shared interpolation stencils.
    fn ne_batch(&self, points: &[Vec3], values: &mut [f64]) {
        assert_eq!(points.len(), values.len());
        for (v, &p) in values.iter_mut().zip(points) {
            *v = self.ne(p);
        }
    }
    /// Samples on a geographic vertical. No resampling of input grid nodes.
    fn ne_column(&self, up: Vec3, heights_km: &[f64], values: &mut [f64]) {
        assert_eq!(heights_km.len(), values.len());
        for (v, &h) in values.iter_mut().zip(heights_km) {
            *v = self.ne(up * (EARTH + h));
        }
    }
    /// Explicit opt-in to the analytical derivatives of the built-in field.
    fn uses_default_dipole(&self) -> bool {
        false
    }
    /// Override the global one-degree magnetic table for a regional model.
    /// The default covers the full atmosphere with eleven vertical levels.
    fn magnetic_grid(&self) -> MagneticGrid {
        MagneticGrid {
            west: -180,
            south: -90,
            columns: 361,
            rows: 181,
            base_km: 0.,
            spacing_km: self.top_km() / 10.,
            levels: 11,
        }
    }
    /// Opt a smooth field into the GPU magnetic table.
    fn allow_field_table(&self) -> bool {
        false
    }
    fn field(&self, p: Vec3) -> Vec3 {
        dipole(p)
    }
    fn collision_hz(&self, _p: Vec3) -> Option<f64> {
        None
    }
    fn top_km(&self) -> f64 {
        1000.
    }
    /// Return true only if density and collision frequency are both radial.
    fn stratified(&self) -> bool {
        false
    }
    fn ground_sample(&self, at: Geo) -> (Soil, &'static str) {
        (self.ground(at), "Unknown")
    }
    fn ground(&self, _at: Geo) -> Soil {
        Soil::LAND
    }
    fn empirical_loss(&self, _at: Geo, mhz: f64, sine: f64) -> f64 {
        90. / (mhz * mhz * sine.max(0.1))
    }
    fn provenance(&self) -> String {
        "caller medium".to_string()
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Chapman {
    pub fo_mhz: f64,
    pub hm_km: f64,
    pub scale_km: f64,
}
impl Default for Chapman {
    fn default() -> Self {
        Self {
            fo_mhz: 8.,
            hm_km: 300.,
            scale_km: 45.,
        }
    }
}
impl Medium for Chapman {
    fn device_density(&self) -> Option<DensitySource<'_>> {
        Some(DensitySource::Chapman(*self))
    }
    fn uses_default_dipole(&self) -> bool {
        true
    }
    fn ne(&self, p: Vec3) -> f64 {
        let z = (p.norm() - EARTH - self.hm_km) / self.scale_km;
        1.24e10 * self.fo_mhz.powi(2) * (0.5 * (1. - z - (-z).exp())).exp()
    }
    /// Return true only if density and collision frequency are both radial.
    fn stratified(&self) -> bool {
        true
    }
    fn provenance(&self) -> String {
        format!("synthetic Chapman {self:?} with dipole and empirical loss")
    }
}
