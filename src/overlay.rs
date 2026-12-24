//! Read-only adapters for host model outputs. Samplers operate on an
//! immutable snapshot and must be safe to call from multiple workers.
use crate::*;

type Map<'a, T> = Box<dyn Fn(Geo) -> Option<T> + Send + Sync + 'a>;
type Profile<'a, T> = Box<dyn Fn(Geo, f64) -> Option<T> + Send + Sync + 'a>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MagneticUnit {
    NanoTesla,
    Gauss,
}

struct Magnetic<'a>(Source, MagneticUnit, Profile<'a, Vec3>);
impl Magnetic<'_> {
    fn vector(&self, p: Vec3) -> Vec3 {
        let at = Geo::from_ecef(p);
        let h = (p.norm() - EARTH).max(0.);
        let Some(Vec3(n, e, d)) = (self.2)(at, h) else {
            return Vec3(f64::NAN, f64::NAN, f64::NAN);
        };
        let (north, east, down) = at.ned();
        (north * n + east * e + down * d)
            * match self.1 {
                MagneticUnit::NanoTesla => 1e-9,
                MagneticUnit::Gauss => 1e-4,
            }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroundOrigin {
    Base,
    Sea,
    SoilGrids,
    Moisture,
    Land,
}

/// A cached point estimate. For solved dashboard estimates pass the stored
/// permittivity and S/m directly. The constructor below accepts water fractions.
#[derive(Debug, Clone, Copy)]
pub struct SoilPoint {
    pub at: Geo,
    pub soil: Soil,
}
impl SoilPoint {
    /// Use volumetric fractions after the product's unit and depth conversion.
    pub fn from_water(at: Geo, field_capacity: f64, wilting_point: f64) -> Result<Self, Error> {
        if !at.valid()
            || !(0.0..=1.).contains(&field_capacity)
            || !(0.0..=field_capacity).contains(&wilting_point)
        {
            return Err(Error::Invalid("SoilGrids water fractions"));
        }
        Ok(Self {
            at,
            soil: Soil::soilgrids(field_capacity, wilting_point),
        })
    }
}

/// Intermediate reflection policy. Ocean wins over land data. On land,
/// prefer the nearest cached SoilGrids point within 30 km, then a moisture
/// fraction (ECMWF), then the selected land default. Omit unwanted providers.
/// Missing land mask samples cannot be classified as ocean or dry land.
pub struct SoilMap<'a> {
    mask: (Source, Map<'a, bool>),
    points: Option<(Source, Vec<SoilPoint>)>,
    water: Option<(Source, Map<'a, f64>)>,
    fallback: Soil,
}
impl<'a> SoilMap<'a> {
    /// The mask returns Some(true) for land and Some(false) for sea.
    pub fn new(source: Source, land: impl Fn(Geo) -> Option<bool> + Send + Sync + 'a) -> Self {
        Self {
            mask: (source, Box::new(land)),
            points: None,
            water: None,
            fallback: Soil::LAND,
        }
    }
    pub fn soilgrids(mut self, source: Source, points: Vec<SoilPoint>) -> Self {
        self.points = Some((source, points));
        self
    }
    /// None explicitly authorizes fallback to average land. An invalid
    /// supplied value is a data error and never treated as a water fraction.
    pub fn moisture(
        mut self,
        source: Source,
        water: impl Fn(Geo) -> Option<f64> + Send + Sync + 'a,
    ) -> Self {
        self.water = Some((source, Box::new(water)));
        self
    }
    pub fn land_default(mut self, soil: Soil) -> Self {
        self.fallback = soil;
        self
    }
    fn validate(&self) -> Result<(), Error> {
        let valid = |s: Soil| {
            s.epsilon.is_finite() && s.epsilon >= 1. && s.sigma.is_finite() && s.sigma >= 0.
        };
        if !valid(self.fallback)
            || self
                .points
                .as_ref()
                .is_some_and(|(_, v)| v.iter().any(|p| !p.at.valid() || !valid(p.soil)))
        {
            return Err(Error::Invalid("ground estimate"));
        }
        Ok(())
    }
    fn sample(&self, at: Geo) -> Option<(Soil, GroundOrigin)> {
        if !(self.mask.1)(at)? {
            return Some((Soil::SEA, GroundOrigin::Sea));
        }
        if let Some((_, points)) = &self.points {
            if let Some((_, soil)) = points
                .iter()
                .map(|p| (p.at.distance(at), p.soil))
                .filter(|(d, _)| *d <= 30.)
                .min_by(|a, b| a.0.total_cmp(&b.0))
            {
                return Some((soil, GroundOrigin::SoilGrids));
            }
        }
        if let Some(w) = self.water.as_ref().and_then(|(_, f)| f(at)) {
            return (0.0..=1.)
                .contains(&w)
                .then(|| (Soil::moisture(w), GroundOrigin::Moisture));
        }
        Some((self.fallback, GroundOrigin::Land))
    }
}

/// App-compatible George–Bradley quiet absorption and optional D-RAP and
/// OVATION terms. The engine averages the two D-region samples per hop.
/// Supply selected R12 and Kp, subsolar point and the dipole north pole
/// from the same snapshot as the host. No network access or clock reads.
pub struct Empirical<'a> {
    source: Source,
    subsolar: Geo,
    pole: Geo,
    r12: f64,
    kp: f64,
    haf: Option<(Source, Map<'a, f64>)>,
    aurora: Option<(Source, Map<'a, f64>)>,
}
impl<'a> Empirical<'a> {
    pub fn new(source: Source, subsolar: Geo, pole: Geo, r12: f64, kp: f64) -> Self {
        Self {
            source,
            subsolar,
            pole,
            r12,
            kp,
            haf: None,
            aurora: None,
        }
    }
    /// Highest affected frequency in MHz. Supply zero for quiet samples.
    pub fn drap(
        mut self,
        source: Source,
        haf_mhz: impl Fn(Geo) -> Option<f64> + Send + Sync + 'a,
    ) -> Self {
        self.haf = Some((source, Box::new(haf_mhz)));
        self
    }
    /// Probability in percent, not a fraction.
    pub fn ovation(
        mut self,
        source: Source,
        percent: impl Fn(Geo) -> Option<f64> + Send + Sync + 'a,
    ) -> Self {
        self.aurora = Some((source, Box::new(percent)));
        self
    }
    fn loss(&self, at: Geo, mhz: f64, sine: f64) -> Option<f64> {
        if !at.valid()
            || !mhz.is_finite()
            || mhz <= 0.
            || !sine.is_finite()
            || sine <= 0.
            || sine > 1.
        {
            return None;
        }
        let chi = self.subsolar.distance(at) / EARTH;
        let lat_sin = (self.pole.distance(at) / EARTH).cos();
        let gyro =
            2.8e-5 * 31000. * (EARTH / (EARTH + 100.)).powi(3) * (1. + 3. * lat_sin.powi(2)).sqrt();
        let daylight = (0.881 * chi).cos().max(0.).powf(1.3).max(0.04);
        let mut db = 677.2 * (1. + 0.0037 * self.r12) * daylight / ((mhz + gyro).powf(1.98) + 10.2);
        if let Some((_, sample)) = &self.haf {
            let h = sample(at)?;
            if h < 0. || !h.is_finite() {
                return None;
            }
            db += (h / mhz).powf(1.5)
        }
        if let Some((_, sample)) = &self.aurora {
            if (58.0..=78.).contains(&lat_sin.asin().to_degrees().abs()) {
                let pct = sample(at)?;
                if !(0.0..=100.).contains(&pct) {
                    return None;
                }
                if pct > 5. {
                    db += 0.3 * self.kp.max(0.5) * (pct / 50.) * (10. / mhz).powi(2)
                }
            }
        }
        Some(db / sine)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollisionPolicy {
    /// A missing sample inside plasma invalidates the propagation leg.
    Required,
    /// At a gap discard the entire distributed integral for this leg, and
    /// use the configured empirical model, or the base medium's estimate.
    EmpiricalFallback,
}
/// Numeric metadata retained in provenance only. Examples include Dst,
/// solar-wind measurements, GSM Bz, F10.7 and a scalar magnetic anomaly.
#[derive(Clone, Debug)]
pub struct ContextValue {
    pub source: Source,
    pub name: String,
    pub value: f64,
    pub units: String,
}

/// Immutable model overlays. The base density and model ceiling are unchanged.
/// The provenance report records provider configuration, valid time, selected
/// units and context-only inputs. Select suitable ages with Source::require_fresh
/// before building a job that mixes independently dated products.
///
/// ```
/// use hf_raytracers::*;
/// # fn run() -> Result<(), Error> {
/// let plasma = Chapman::default();
/// let source = |name| Source::new(Provider::Other, name, 1_797_261_300);
/// let ground = SoilMap::new(source("synthetic land mask"), |_| Some(true))
///     .moisture(source("sample water fraction"), |_| Some(0.25));
/// let loss = Empirical::new(source("selected R12 and Kp"),
///     Geo::new(-23., -49.), Geo::new(80., -73.), 80., 2.)
///     .drap(source("quiet HAF"), |_| Some(0.));
/// let env = Environment::builder(&plasma)
///     .field(source("synthetic NED"), MagneticUnit::NanoTesla,
///         |_, _km| Some(Vec3(23000., 100., 42000.)))
///     .soil(ground).empirical(loss).build()?;
/// let engine = Engine::new(&env, Settings::default())?;
/// let station = Station::at(Geo::new(42., -71.));
/// let report = engine.survey(&station, &[Launch::new(90., 15.)], &Control::default())?;
/// assert_eq!(report.requested, 1);
/// # Ok(()) }
/// # run().unwrap();
/// ```
pub struct Environment<'a> {
    base: &'a dyn Medium,
    main: Option<Magnetic<'a>>,
    perturbation: Option<Magnetic<'a>>,
    ground: Option<SoilMap<'a>>,
    empirical: Option<Empirical<'a>>,
    collisions: Option<(Source, CollisionPolicy, Profile<'a, f64>)>,
    context: Vec<ContextValue>,
}
pub struct EnvironmentBuilder<'a>(Environment<'a>);
impl<'a> Environment<'a> {
    pub fn builder(base: &'a dyn Medium) -> EnvironmentBuilder<'a> {
        EnvironmentBuilder(Self {
            base,
            main: None,
            perturbation: None,
            ground: None,
            empirical: None,
            collisions: None,
            context: Vec::new(),
        })
    }
    pub fn diagnostics(&self) -> &[ContextValue] {
        &self.context
    }
    pub fn ground_sample(&self, at: Geo) -> Option<(Soil, GroundOrigin)> {
        if !at.valid() {
            return None;
        }
        if let Some(map) = &self.ground {
            map.sample(at)
        } else {
            Some((self.base.ground(at), GroundOrigin::Base))
        }
    }
    fn sources(&self) -> Vec<(&'static str, &Source)> {
        let mut rows = Vec::new();
        if let Some(f) = &self.main {
            rows.push(("main field", &f.0))
        }
        if let Some(f) = &self.perturbation {
            rows.push(("vector perturbation", &f.0))
        }
        if let Some((s, _, _)) = &self.collisions {
            rows.push(("collision frequency s^-1", s))
        }
        if let Some(g) = &self.ground {
            rows.push(("land mask", &g.mask.0));
            if let Some((s, _)) = &g.water {
                rows.push(("volumetric moisture", s))
            }
            if let Some((s, _)) = &g.points {
                rows.push(("SoilGrids within 30 km", s))
            }
        }
        if let Some(e) = &self.empirical {
            rows.push(("empirical", &e.source));
            if let Some((s, _)) = &e.haf {
                rows.push(("D-RAP HAF MHz", s))
            }
            if let Some((s, _)) = &e.aurora {
                rows.push(("OVATION percent", s))
            }
        }
        for d in &self.context {
            rows.push(("context only", &d.source))
        }
        rows
    }
}
impl<'a> EnvironmentBuilder<'a> {
    /// WMM (nT) or IGRF (gauss) vector in local north, east, down order.
    /// The host sampler accepts geographic coordinates and height above the
    /// spherical surface in km. Reject unsupported epochs and heights with
    /// None. As elsewhere in this crate geographic latitudes use a sphere.
    pub fn field(
        mut self,
        source: Source,
        unit: MagneticUnit,
        ned: impl Fn(Geo, f64) -> Option<Vec3> + Send + Sync + 'a,
    ) -> Self {
        self.0.main = Some(Magnetic(source, unit, Box::new(ned)));
        self
    }
    /// Add only a local vector perturbation defined at the requested height.
    /// Scalar and nonlocal indices belong in context().
    pub fn perturbation(
        mut self,
        source: Source,
        unit: MagneticUnit,
        ned: impl Fn(Geo, f64) -> Option<Vec3> + Send + Sync + 'a,
    ) -> Self {
        self.0.perturbation = Some(Magnetic(source, unit, Box::new(ned)));
        self
    }
    pub fn soil(mut self, map: SoilMap<'a>) -> Self {
        self.0.ground = Some(map);
        self
    }
    /// Replaces the base loss policy. If collisions are supplied as well,
    /// empirical loss is used only on a permitted fallback.
    pub fn empirical(mut self, loss: Empirical<'a>) -> Self {
        self.0.empirical = Some(loss);
        self
    }
    /// Local effective electron collision rate ν in s^-1. Return None
    /// outside the provider's coverage and Some(0.) in known vacuum.
    pub fn collisions(
        mut self,
        source: Source,
        policy: CollisionPolicy,
        rate: impl Fn(Geo, f64) -> Option<f64> + Send + Sync + 'a,
    ) -> Self {
        self.0.collisions = Some((source, policy, Box::new(rate)));
        self
    }
    pub fn context(
        mut self,
        source: Source,
        name: impl Into<String>,
        value: f64,
        units: impl Into<String>,
    ) -> Self {
        self.0.context.push(ContextValue {
            source,
            name: name.into(),
            value,
            units: units.into(),
        });
        self
    }
    pub fn build(self) -> Result<Environment<'a>, Error> {
        let env = self.0;
        if !env.base.top_km().is_finite() || env.base.top_km() <= 0. {
            return Err(Error::Invalid("model ceiling"));
        }
        if env
            .sources()
            .iter()
            .any(|(_, s)| s.config.trim().is_empty())
        {
            return Err(Error::Invalid("unnamed overlay source"));
        }
        if env
            .context
            .iter()
            .any(|c| !c.value.is_finite() || c.name.trim().is_empty() || c.units.trim().is_empty())
        {
            return Err(Error::Invalid("context parameter"));
        }
        if let Some(map) = &env.ground {
            map.validate()?
        }
        if let Some(e) = &env.empirical {
            if !e.subsolar.valid()
                || !e.pole.valid()
                || !e.r12.is_finite()
                || e.r12 < 0.
                || !(0.0..=9.).contains(&e.kp)
            {
                return Err(Error::Invalid("solar or geomagnetic driver"));
            }
            if matches!(env.collisions, Some((_, CollisionPolicy::Required, _))) {
                return Err(Error::Invalid(
                    "empirical loss disabled by required collision rate",
                ));
            }
        }
        Ok(env)
    }
}
impl Medium for Environment<'_> {
    fn device_density(&self) -> Option<DensitySource<'_>> {
        if self.collisions.is_some() {
            None
        } else {
            self.base.device_density()
        }
    }
    fn uses_default_dipole(&self) -> bool {
        self.main.is_none() && self.perturbation.is_none() && self.base.uses_default_dipole()
    }
    fn ne_batch(&self, points: &[Vec3], values: &mut [f64]) {
        self.base.ne_batch(points, values)
    }
    fn ne_column(&self, up: Vec3, heights_km: &[f64], values: &mut [f64]) {
        self.base.ne_column(up, heights_km, values)
    }
    fn ne(&self, p: Vec3) -> f64 {
        self.base.ne(p)
    }
    fn top_km(&self) -> f64 {
        self.base.top_km()
    }
    fn stratified(&self) -> bool {
        // The radial table caches path-integrated absorption as well as
        // geometry. A geographic collision profile invalidates that symmetry.
        self.collisions.is_none() && self.base.stratified()
    }
    fn field(&self, p: Vec3) -> Vec3 {
        let main = self
            .main
            .as_ref()
            .map_or_else(|| self.base.field(p), |f| f.vector(p));
        self.perturbation
            .as_ref()
            .map_or(main, |f| main + f.vector(p))
    }
    fn collision_hz(&self, p: Vec3) -> Option<f64> {
        if let Some((_, policy, rate)) = &self.collisions {
            match rate(Geo::from_ecef(p), (p.norm() - EARTH).max(0.)) {
                None if *policy == CollisionPolicy::Required && self.ne(p) > 0. => Some(f64::NAN),
                v => v,
            }
        } else if self.empirical.is_some() {
            None
        } else {
            self.base.collision_hz(p)
        }
    }
    fn empirical_loss(&self, at: Geo, mhz: f64, sine: f64) -> f64 {
        self.empirical.as_ref().map_or_else(
            || self.base.empirical_loss(at, mhz, sine),
            |e| e.loss(at, mhz, sine).unwrap_or(f64::NAN),
        )
    }
    fn ground(&self, at: Geo) -> Soil {
        self.ground_sample(at).map_or(
            Soil {
                epsilon: f64::NAN,
                sigma: f64::NAN,
            },
            |v| v.0,
        )
    }
    fn provenance(&self) -> String {
        format!("base {:?}, overlays {:?}, NED units (main, perturbation) {:?}, land default {:?}, (subsolar, pole, R12, Kp) {:?}, collisions {:?}, context only {:?}",
            self.base.provenance(),self.sources(),(self.main.as_ref().map(|x|x.1),self.perturbation.as_ref().map(|x|x.1)),
            self.ground.as_ref().map(|x|x.fallback),self.empirical.as_ref().map(|x|(x.subsolar,x.pole,x.r12,x.kp)),self.collisions.as_ref().map(|x|x.1),self.context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn src(name: &str) -> Source {
        Source::new(Provider::Other, name, 1_797_261_300)
    }

    #[test]
    fn rotate_field_and_ignore_scalar_context() {
        let base = Volume::column(
            src("column"),
            vec![0., 250., 700.],
            vec![0., 4e11, 1e10],
            DensityUnit::PerM3,
            Anchors::default(),
        )
        .unwrap();
        let env = Environment::builder(&base)
            .field(src("WMM test"), MagneticUnit::NanoTesla, |_, h| {
                (h < 500.).then_some(Vec3(30000., 1000., 40000.))
            })
            .perturbation(src("local correction"), MagneticUnit::Gauss, |_, _| {
                Some(Vec3(0., -0.01, 0.))
            })
            .context(src("GSM"), "IMF Bz", -50., "nT")
            .build()
            .unwrap();
        let p = Geo::new(0., 90.).ecef(250.);
        assert!((env.field(p) - Vec3(0., -4e-5, 3e-5)).norm() < 1e-15);
        assert_eq!(env.ne(p), 4e11);
        assert_eq!(env.top_km(), 700.);
        assert!(!env.field(Geo::new(0., 0.).ecef(620.)).finite());
        assert!(env.provenance().contains("IMF Bz"));
        assert_eq!(env.diagnostics()[0].value, -50.);
        for g in [
            Geo::new(32., -170.),
            Geo::new(76., 45.),
            Geo::new(-89.9, 4.),
        ] {
            let (n, _, d) = g.ned();
            assert!((env.field(g.ecef(120.)) - (n * 3e-5 + d * 4e-5)).norm() < 1e-15)
        }
    }

    #[test]
    fn ground_precedence_and_missing_samples() {
        let base = Chapman::default();
        let point = SoilPoint::from_water(Geo::new(0., 179.95), 0.36, 0.18).unwrap();
        let map = SoilMap::new(src("land"), |g| (g.lat < 30.).then_some(g.lat >= 0.))
            .soilgrids(src("point cache"), vec![point])
            .moisture(src("ECMWF"), |g| (g.lat < 10.).then_some(0.19));
        let env = Environment::builder(&base).soil(map).build().unwrap();
        for (g, origin, soil) in [
            (Geo::new(-0.1, 179.95), GroundOrigin::Sea, Soil::SEA),
            (
                Geo::new(0., -179.95),
                GroundOrigin::SoilGrids,
                Soil::moisture(0.27),
            ),
            (
                Geo::new(0., -179.),
                GroundOrigin::Moisture,
                Soil::moisture(0.19),
            ),
            (Geo::new(19., 130.), GroundOrigin::Land, Soil::LAND),
        ] {
            assert_eq!(env.ground_sample(g).unwrap().1, origin);
            assert!((env.ground(g).sigma - soil.sigma).abs() < 1e-12);
        }
        assert!(env.ground_sample(Geo::new(55., 0.)).is_none());
        assert!(SoilPoint::from_water(Geo::default(), 36., 18.).is_err());
    }

    fn loss(kp: f64) -> Empirical<'static> {
        Empirical::new(
            src("selected"),
            Geo::new(65., 0.),
            Geo::new(90., 0.),
            100.,
            kp,
        )
    }
    #[test]
    fn empirical_crossing_budget() {
        let base = Chapman::default();
        let quiet = Environment::builder(&base)
            .empirical(loss(3.))
            .build()
            .unwrap();
        let active = Environment::builder(&base)
            .empirical(
                loss(3.)
                    .drap(src("D-RAP"), |_| Some(10.))
                    .ovation(src("OVATION"), |_| Some(50.)),
            )
            .build()
            .unwrap();
        let at = Geo::new(65., 0.);
        let q = quiet.empirical_loss(at, 10., 0.5);
        let extra = active.empirical_loss(at, 10., 0.5) - q;
        assert!((extra - 3.8).abs() < 1e-10);
        assert!((quiet.empirical_loss(Geo::new(-65., 180.), 10., 0.5) / q - 0.04).abs() < 1e-10);
        let low = Geo::new(10., 10.);
        assert!(
            (active.empirical_loss(low, 10., 1.) - quiet.empirical_loss(low, 10., 1.) - 1.).abs()
                < 1e-10
        );
        assert!(Environment::builder(&base)
            .empirical(loss(15.))
            .build()
            .is_err());
    }

    #[test]
    fn loss_policy_at_a_profile_gap() {
        let base = Chapman::default();
        let run = |policy, complete| {
            let env = Environment::builder(&base)
                .collisions(src("nu"), policy, move |_, h| {
                    (complete || h < 150.).then_some(100.)
                })
                .build()
                .unwrap();
            assert!(!env.stratified());
            let e = Engine::new(
                &env,
                Settings {
                    max_hops: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            e.survey(
                &Station::default(),
                &[Launch::new(30., 15.)],
                &Control::default(),
            )
            .unwrap()
            .traces
            .remove(0)
        };
        assert_eq!(run(CollisionPolicy::Required, false).stops, [Stop::Missing]);
        let fallback = run(CollisionPolicy::EmpiricalFallback, false);
        assert!(fallback.hits[0].empirical);
        let distributed = run(CollisionPolicy::Required, true);
        assert!(!distributed.hits[0].empirical);
        assert!(distributed.hits[0].absorption_db > 0.);
    }
}
