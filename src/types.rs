use crate::*;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum Method {
    /// Segmented quasi-parabolic local shells.
    A,
    /// Piecewise affine density on a simplex mesh.
    B,
    /// Adaptive scalar Hamiltonian. Default choice for maps.
    C,
    /// Appleton–Hartree ordinary and extraordinary rays.
    D,
    /// Scalar dynamic ray tubes with launch derivatives.
    E,
    /// Stationary point-to-point paths. Use Engine::connect or Engine::fit.
    F,
    /// Spherical Snell quadrature with reuse. In Volume, non-radial
    /// media use C for the whole leg and set `substituted`.
    G,
    /// Adiabatic radial action with phase-resolved transverse bending.
    H,
    /// Polarized magnetoionic rays with branching at ground bounces.
    I,
    /// Uniform Airy field at a paired fold. Use Engine::diffraction.
    J,
    /// PHaRLAP-like tracing with Coleman sections and 3D Haselgrove rays.
    K,
    /// AU-Ray magnetoionic ray with dominant-mode reflection.
    L,
    /// IONORT predictor/corrector propagation.
    M,
    /// IonoTrace collisional magnetoionic propagation.
    N,
    /// AutoNVIS refractive-index gradient integration.
    O,
    /// PyRayHF spherical gradient solver with a spatial extension.
    P,
    /// Local solver registration key and whether it traces both O and X.
    /// Excluded from ALL so built-in ensembles never execute external code.
    External(u64, bool),
}
impl Method {
    pub const ALL: [Self; 16] = [
        Self::A,
        Self::B,
        Self::C,
        Self::D,
        Self::E,
        Self::F,
        Self::G,
        Self::H,
        Self::I,
        Self::J,
        Self::K,
        Self::L,
        Self::M,
        Self::N,
        Self::O,
        Self::P,
    ];

    /// In a nonzero magnetic field these methods launch both wave modes.
    pub fn splits_modes(self, geometry: Geometry) -> bool {
        matches!(
            self,
            Self::External(_, true)
                | Self::D
                | Self::I
                | Self::L
                | Self::M
                | Self::N
                | Self::O
                | Self::P
        ) || (self == Self::K && geometry == Geometry::Volume)
    }

    /// Methods with dedicated magnetic forward and discovery kernels.
    pub fn magnetic_pilots(self) -> bool {
        matches!(self, Self::L | Self::M | Self::N | Self::O | Self::P)
    }
    /// All methods accept all geometries. F and J still require endpoints.
    pub fn supports(self, _geometry: Geometry) -> bool {
        true
    }
}
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum Geometry {
    /// One vertical great-circle plane (2D).
    Section,
    /// Independent great-circle sections for multiple bearings (2.5D).
    Sweep,
    /// Free three-dimensional trajectories in Earth-centered coordinates.
    Volume,
}
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum Mode {
    Scalar,
    O,
    X,
}
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum Stop {
    Ground,
    /// The launch was below the origin's known local horizon.
    Terrain,
    Escape,
    Limit,
    Cancelled,
    Missing,
    #[default]
    Numerical,
    Unsupported,
}
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Error {
    GpuRequired,
    NoCarrier,
    Invalid(&'static str),
    Unsupported,
    Missing(&'static str),
    Cancelled,
    Budget,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if matches!(self, Self::GpuRequired) {
            return f.write_str(
                "Force GPU could not run this calculation on the GPU. CPU fallback is disabled.",
            );
        }
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Launch {
    pub az_deg: f64,
    pub el_deg: f64,
}
impl Launch {
    pub fn new(az_deg: f64, el_deg: f64) -> Self {
        Self { az_deg, el_deg }
    }
}
#[derive(Clone, Debug)]
pub struct Settings {
    pub method: Method,
    pub geometry: Geometry,
    pub mhz: f64,
    pub max_hops: usize,
    pub max_km: f64,
    pub step_km: f64,
    pub tolerance: f64,
    pub paths: bool,
    /// Per launch, including all descendants of polarized branches.
    pub max_legs: usize,
    /// Minimum fraction of emitted power used to continue a mode history.
    pub branch_floor: f64,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            method: Method::C,
            geometry: Geometry::Section,
            mhz: 14.,
            max_hops: 3,
            max_km: 40100.,
            step_km: 20.,
            tolerance: 1e-6,
            paths: true,
            max_legs: 512,
            branch_floor: 1e-9,
        }
    }
}
impl Settings {
    pub fn validate(&self) -> Result<(), Error> {
        if self.mhz == 0. {
            return Err(Error::NoCarrier);
        }
        if !(0.0..=70.).contains(&self.mhz) {
            return Err(Error::Invalid("frequency MHz"));
        }
        if !self.method.supports(self.geometry) {
            return Err(Error::Unsupported);
        }
        if !(1..=32).contains(&self.max_hops)
            || !(1.0..=40100.).contains(&self.max_km)
            || !(0.01..=100.).contains(&self.step_km)
            || !(1e-12..=0.01).contains(&self.tolerance)
            || !(0.0..=1.).contains(&self.branch_floor)
            || self.max_legs == 0
        {
            return Err(Error::Invalid("trace limits"));
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Prepare,
    Trace,
    Refine,
    Raster,
    Fit,
    Complete,
    Cancelled,
}
#[derive(Debug, Clone, Copy)]
pub struct Progress {
    pub stage: Stage,
    pub done: usize,
    pub total: usize,
}
type Listener = Arc<dyn Fn(Progress) + Send + Sync>;
#[derive(Clone, Default)]
pub struct Control {
    cancelled: Arc<AtomicBool>,
    deadline: Option<Instant>,
    listener: Option<Listener>,
    last: Arc<Mutex<Option<(Stage, usize, Instant)>>>,
}
impl Control {
    pub fn with_timeout(mut self, d: Duration) -> Self {
        if let Some(end) = Instant::now().checked_add(d) {
            self.deadline = Some(self.deadline.map_or(end, |t| t.min(end)));
        }
        self
    }
    pub fn on_progress(mut self, f: impl Fn(Progress) + Send + Sync + 'static) -> Self {
        self.listener = Some(Arc::new(f));
        self
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed)
    }
    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed) || self.deadline.is_some_and(|t| Instant::now() >= t)
    }
    pub(crate) fn report(&self, stage: Stage, done: usize, total: usize) {
        if let Some(cb) = &self.listener {
            let mut last = self.last.lock().unwrap_or_else(|p| p.into_inner());
            if let Some((s, n, t)) = *last {
                if stage == s && (n >= done || (done < total && t.elapsed().as_millis() < 100)) {
                    return;
                }
            }
            *last = Some((stage, done, Instant::now()));
            cb(Progress { stage, done, total });
        }
    }
}
pub struct Context<'a> {
    pub env: &'a dyn Medium,
    pub settings: &'a Settings,
    pub control: &'a Control,
    pub tables: &'a Tables,
}
#[derive(Clone, Debug, Default)]
pub struct Leg {
    pub stop: Stop,
    pub end: Vec3,
    pub direction: Vec3,
    pub range_km: f64,
    pub length_km: f64,
    pub group_km: f64,
    pub phase_km: f64,
    pub apex: Vec3,
    pub path: Vec<Vec3>,
    pub spreading_km: Option<f64>,
    pub absorption_db: Option<f64>,
    pub steps: usize,
    pub approximate: bool,
    /// A fast method used a full scalar C trace, including G on a
    /// non-stratified Volume where the radial invariant does not apply.
    pub substituted: bool,
    // L can change characteristic sheets in flight. Homing still replays
    // the launch signs recorded in Hit::history.
    pub(crate) arrival_mode: Option<Mode>,
    pub(crate) tube: Option<numerical::Tube>,
}

impl Control {
    /// Share cancellation and deadlines while the caller aggregates progress.
    pub(crate) fn quiet(&self) -> Self {
        Self {
            listener: None,
            ..self.clone()
        }
    }
    pub(crate) fn child(&self) -> Self {
        let mut nested = self.clone();
        nested.listener = self.listener.clone().map(|cb| {
            let f: Listener = Arc::new(move |p| {
                if !matches!(p.stage, Stage::Complete | Stage::Cancelled) {
                    cb(p)
                }
            });
            f
        });
        nested.last = Arc::default();
        nested
    }
}
