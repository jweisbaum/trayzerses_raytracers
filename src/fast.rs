//! Scalar methods. All fast paths use group range in km and dimensionless
//! wave momentum. The field is stationary for the lifetime of a Context.
use crate::*;
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

mod mesh;
mod shell;
mod snell;

// Keep independent elevations off the same mutex during large sweeps.
// Hash only to select a shard. Full keys still decide whether a hit is valid.
const SHARDS: usize = 16;
type Cache<K, V> = [Mutex<HashMap<K, Arc<V>>>; SHARDS];
fn shard(bits: u64) -> usize {
    (bits.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SHARDS.ilog2())) as usize
}

/// One job's memoized radial orbits. The medium snapshot, including
/// its collision rates, must remain immutable for the table's lifetime.
/// Construct a fresh table when changing the propagation environment.
#[derive(Default)]
pub struct Tables {
    // In a spatially varying snapshot, the key also contains the full
    // radial axis. Never group neighbouring geographical columns.
    radial: Cache<snell::Key, snell::Ray>,
    // Rotational covariance also applies to A and B when the underlying
    // field is radial. Keep just the short descriptor, never path vectors.
    local: Cache<[u64; 9], Leg>,
    hits: AtomicUsize,
    misses: AtomicUsize,
}
impl Tables {
    pub fn nodes(&self) -> usize {
        self.radial
            .iter()
            .map(|m| m.lock().unwrap().len())
            .sum::<usize>()
            + self
                .local
                .iter()
                .map(|m| m.lock().unwrap().len())
                .sum::<usize>()
    }
    pub fn hits(&self) -> usize {
        self.hits.load(Ordering::Relaxed)
    }
    pub fn misses(&self) -> usize {
        self.misses.load(Ordering::Relaxed)
    }
}
type ResultLeg = Result<Leg, Stop>;
fn index(c: &Context<'_>, x: Vec3) -> Result<f64, Stop> {
    from_density(c, c.env.ne(x))
}
#[inline]
fn from_density(c: &Context<'_>, ne: f64) -> Result<f64, Stop> {
    if !ne.is_finite() || ne < 0.0 {
        return Err(Stop::Missing);
    }
    let n2 = 1. - plasma_ratio(ne, c.settings.mhz);
    if n2.is_finite() {
        Ok(n2)
    } else {
        Err(Stop::Numerical)
    }
}

// Same first-order weak-damping approximation and validity guards as C.
// dL_dB = (10/ln(10)) X ν dσ / c along the scalar group path dσ.
// Missing collisions in plasma invalidate the integral for the entire leg.
fn loss(c: &Context<'_>, pos: Vec3, n2: f64, ds: f64) -> Result<f64, Stop> {
    let x = (1. - n2).max(0.);
    match c.env.collision_hz(pos) {
        None if x < 1e-13 => Ok(0.),
        None => Ok(f64::NAN),
        Some(nu) if !nu.is_finite() || nu < 0. => Err(Stop::Missing),
        Some(nu) => {
            let z = nu / (std::f64::consts::TAU * c.settings.mhz * 1e6);
            if x > 1e-9 && (z > 0.1 || z * x > 0.1) {
                return Err(Stop::Unsupported);
            }
            Ok(10. * std::f64::consts::LOG10_E * x * nu / C_KM_S * ds)
        }
    }
}

fn tangent(up: Vec3, d: Vec3) -> Vec3 {
    let v = d - up * d.dot(up);
    if v.norm() > 1e-12 {
        v.unit()
    } else {
        Geo::from_ecef(up).ned().0
    }
}
fn initial(c: &Context<'_>, x: Vec3, d: Vec3) -> Leg {
    Leg {
        end: x,
        apex: x,
        direction: d,
        path: if c.settings.paths { vec![x] } else { vec![] },
        approximate: true,
        absorption_db: Some(0.),
        ..Leg::default()
    }
}
// In a radially stratified medium every A/B chart and K section is related by a rigid
// rotation. Solve in a canonical frame. Soil and antenna effects still
// apply in the real launch frame. Remove only rotation roundoff in
// elevation (at most 5e-15 rad); keep grazing and vertical rays intact.
pub(crate) fn symmetric(c: &Context<'_>, x: Vec3, d: Vec3) -> ResultLeg {
    let up = x.unit();
    let axis = up.cross(d);
    let along = if axis.norm() > 1e-12 {
        axis.cross(up).unit()
    } else {
        tangent(up, d)
    };
    let across = up.cross(along);
    let angle = up.dot(d).atan2(axis.norm());
    let angle = if (1e-6..std::f64::consts::FRAC_PI_2 - 1e-6).contains(&angle) {
        (angle * 1e14).round() / 1e14
    } else {
        angle
    };
    let r = x.norm();
    let r = if (r - EARTH).abs() < 1e-8 { EARTH } else { r };
    let key = [
        c.env as *const dyn Medium as *const () as usize as u64,
        Method::ALL
            .iter()
            .position(|m| *m == c.settings.method)
            .unwrap() as u64,
        c.settings.geometry as u64,
        c.settings.mhz.to_bits(),
        c.settings.step_km.to_bits(),
        c.settings.tolerance.to_bits(),
        c.settings.max_km.to_bits(),
        r.to_bits(),
        angle.to_bits(),
    ];
    let compute = || {
        let (s, b) = angle.sin_cos();
        let y = Vec3(r, 0., 0.);
        let k = Vec3(s, b, 0.);
        if c.settings.method == Method::K {
            Ok(crate::pharlap_like::canonical(c, y, k))
        } else if c.settings.method == Method::A {
            shell::trace(c, y, k)
        } else {
            mesh::trace(c, y, k)
        }
    };
    let mut l = if c.settings.paths {
        compute()?
    } else {
        let bucket = &c.tables.local[shard(angle.to_bits())];
        let cached = bucket.lock().unwrap().get(&key).cloned();
        if let Some(value) = cached {
            c.tables.hits.fetch_add(1, Ordering::Relaxed);
            (*value).clone()
        } else {
            c.tables.misses.fetch_add(1, Ordering::Relaxed);
            let value = compute()?;
            let mut table = bucket.lock().unwrap();
            if table.len() < 4096 / SHARDS && matches!(value.stop, Stop::Ground | Stop::Escape) {
                table.insert(key, Arc::new(value.clone()));
            }
            value
        }
    };
    let rotate = |u: Vec3| up * u.0 + along * u.1 + across * u.2;
    l.direction = rotate(l.direction).unit();
    l.end = rotate(l.end);
    l.apex = rotate(l.apex);
    for v in &mut l.path {
        *v = rotate(*v)
    }
    if let Some(origin) = l.path.first_mut() {
        *origin = x;
    }
    Ok(l)
}

// Always trace the complete leg from launch. Stitching the two solvers
// mid-flight would leave the action, group delay and direction inconsistent.
fn scalar_substitute(c: &Context<'_>, x: Vec3, d: Vec3) -> Leg {
    let settings = Settings {
        method: Method::C,
        ..c.settings.clone()
    };
    let sub = Context {
        settings: &settings,
        ..*c
    };
    let mut l = crate::numerical::leg(&sub, x, d, Mode::Scalar);
    l.approximate = true;
    l.substituted = true;
    l
}

pub(crate) fn leg(c: &Context<'_>, x: Vec3, d: Vec3, m: Mode) -> Leg {
    let out = if c.control.cancelled() {
        Err(Stop::Cancelled)
    } else if m != Mode::Scalar || !c.settings.method.supports(c.settings.geometry) {
        Err(Stop::Unsupported)
    } else {
        match c.settings.method {
            Method::A | Method::B if c.env.stratified() => symmetric(c, x, d),
            Method::A => shell::trace(c, x, d),
            Method::B => mesh::trace(c, x, d),
            // A launch-column table cannot represent transverse refraction.
            // Keep the cached radial quadrature wherever its symmetry holds.
            Method::G if c.settings.geometry == Geometry::Volume && !c.env.stratified() => {
                return scalar_substitute(c, x, d);
            }
            Method::G => snell::table(c, x, d),
            Method::H => snell::averaged(c, x, d),
            _ => Err(Stop::Unsupported),
        }
    };
    match out {
        Ok(l) => l,
        Err(Stop::Numerical) => scalar_substitute(c, x, d),
        Err(stop) => Leg {
            stop,
            ..initial(c, x, d)
        },
    }
}

// Four-point Gauss-Legendre rule on [0,1]. Arc costs share the same nodes.
const GAUSS: [(f64, f64); 4] = [
    (0.06943184420297371, 0.17392742256872692),
    (0.33000947820757187, 0.32607257743127305),
    (0.6699905217924281, 0.32607257743127305),
    (0.9305681557970262, 0.17392742256872692),
];

/// Resolve events inside one bounded arc. The third element is ds/dt,
/// since a shell uses a Sundman transform and the mesh uses s directly.
fn append(
    c: &Context<'_>,
    l: &mut Leg,
    mut t: f64,
    endpoint: (Vec3, Vec3, f64),
    arc: impl Fn(f64) -> (Vec3, Vec3, f64),
) -> Result<bool, Stop> {
    let upper = EARTH + c.env.top_km();
    let (x, p, _) = endpoint;
    if !x.finite() || !p.finite() {
        return Err(Stop::Numerical);
    }
    let mut stop = None;
    let root = |mut hi: f64, predicate: &dyn Fn(Vec3, Vec3) -> bool| {
        let mut lo = 0.;
        for _ in 0..43 {
            let mid = 0.5 * (lo + hi);
            let (q, k, _) = arc(mid);
            if predicate(q, k) {
                hi = mid
            } else {
                lo = mid
            }
        }
        0.5 * (lo + hi)
    };
    if x.norm() <= EARTH && x.dot(p) < 0. {
        t = root(t, &|q, _| q.norm() <= EARTH);
        stop = Some(Stop::Ground);
    } else if x.norm() >= upper {
        t = root(t, &|q, _| q.norm() >= upper);
        stop = Some(Stop::Escape);
    }
    let (end, mom, _) = if stop.is_some() { arc(t) } else { endpoint };
    if l.end.dot(l.direction) > 0. && end.dot(mom) <= 0. {
        let a = arc(root(t, &|q, k| q.dot(k) <= 0.)).0;
        if a.norm() > l.apex.norm() {
            l.apex = a;
        }
        if c.settings.paths {
            l.path.push(a)
        }
    }
    if end.norm() > l.apex.norm() {
        l.apex = end
    }
    for (s, w) in GAUSS {
        let (pos, k, rate) = arc(t * s);
        let ds = w * t * rate;
        l.group_km += ds;
        l.length_km += ds * k.norm();
        l.phase_km += ds * k.dot(k);
        let dl = loss(c, pos, k.dot(k), ds)?;
        l.absorption_db = l.absorption_db.map(|v| v + dl).filter(|v| v.is_finite());
    }
    l.range_km += EARTH * l.end.cross(end).norm().atan2(l.end.dot(end));
    l.end = end;
    l.direction = if mom.norm() > 1e-14 {
        mom.unit()
    } else {
        -end.unit()
    };
    l.steps += 1;
    if c.settings.paths {
        l.path.push(end)
    }
    if let Some(reason) = stop {
        l.stop = reason;
        return Ok(true);
    }
    if l.group_km > 80_200. || l.steps >= 150_000 {
        l.stop = Stop::Limit;
        return Ok(true);
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run_on(env: &dyn Medium, method: Method, geom: Geometry, frequency: f64, el: f64) -> Leg {
        let site = Geo::new(0., 0.);
        let x = site.ecef(0.);
        let d = site.direction(90., el);
        let settings = Settings {
            method,
            geometry: geom,
            mhz: frequency,
            ..Settings::default()
        };
        let c = Context {
            settings: &settings,
            control: &Control::default(),
            tables: &Tables::default(),
            env,
        };
        let result = match method {
            Method::A => shell::trace(&c, x, d),
            Method::B => mesh::trace(&c, x, d),
            Method::G => snell::table(&c, x, d),
            Method::H => snell::averaged(&c, x, d),
            _ => unreachable!(),
        };
        let r = result.unwrap_or_else(|s| panic!("{method:?} {geom:?} {frequency} {el} {s:?}"));
        assert!(r.end.finite() && r.direction.finite());
        assert_eq!(r.path[0], x);
        assert!((r.end - *r.path.last().unwrap()).norm() < 1e-7);
        assert!(r.group_km + 1e-7 >= r.length_km && r.length_km + 1e-7 >= r.phase_km);
        r
    }
    #[test]
    fn independent_scalar_paths() {
        let env = Chapman::default();
        for (freq, el) in [
            (14., 5.),
            (14., 20.),
            (5., 70.),
            (7., 89.5),
            (21., 50.),
            (50., 3.),
            (10., 12.),
        ] {
            let reference = run_on(&env, Method::G, Geometry::Section, freq, el);
            for method in [Method::A, Method::B, Method::H] {
                for geom in [Geometry::Section, Geometry::Volume] {
                    let r = run_on(&env, method, geom, freq, el);
                    assert_eq!(r.stop, reference.stop, "{method:?} {geom:?} {freq} {el}");
                    let err = (r.end - reference.end).norm();
                    assert!(err < 20.0, "{method:?} {geom:?} {freq} {el} error {err}");
                    assert!((r.group_km - reference.group_km).abs() < 20.);
                }
            }
        }
    }
    #[test]
    fn vacuum_exit() {
        let env = Chapman {
            fo_mhz: 0.,
            ..Chapman::default()
        };
        let x = Geo::new(0., 0.).ecef(0.);
        let d = Geo::new(0., 0.).direction(90., 5.);
        let g = x.dot(d);
        let range = (g * g + (EARTH + env.top_km()).powi(2) - EARTH.powi(2)).sqrt() - g;
        for m in [Method::A, Method::B, Method::G, Method::H] {
            let r = run_on(&env, m, Geometry::Section, 14., 5.);
            assert_eq!(r.stop, Stop::Escape);
            assert!(
                (r.end - (x + d * range)).norm() < 1e-5,
                "{m:?} {}",
                (r.end - (x + d * range)).norm()
            );
            assert!((r.group_km - range).abs() < 1e-5);
        }
    }
    struct Slope(f64);
    impl Medium for Slope {
        fn ne(&self, x: Vec3) -> f64 {
            Chapman {
                hm_km: 300. + self.0 * x.2,
                ..Chapman::default()
            }
            .ne(x)
        }
    }
    #[test]
    fn tilt_and_section() {
        for m in [Method::A, Method::B, Method::H] {
            let a = run_on(&Slope(0.005), m, Geometry::Volume, 14., 15.);
            let b = run_on(&Slope(-0.005), m, Geometry::Volume, 14., 15.);
            let flat = run_on(&Slope(0.005), m, Geometry::Section, 14., 15.);
            assert!(flat.end.2.abs() < 1e-6);
            assert!(
                a.end.2 > 1. && b.end.2 < -1.,
                "{m:?} {} {}",
                a.end.2,
                b.end.2
            );
            assert!(
                (a.end.2 + b.end.2).abs() < 2.,
                "{m:?} {} {}",
                a.end.2,
                b.end.2
            );
        }
    }
    #[test]
    fn h_transverse_bending_tracks_the_layer_instead_of_the_vacuum() {
        let env = Slope(0.02);
        let site = Geo::new(0., 0.);
        let x = site.ecef(0.);
        let d = site.direction(90., 15.);
        let engine = Engine::new(
            &env,
            Settings {
                method: Method::C,
                geometry: Geometry::Volume,
                ..Settings::default()
            },
        )
        .unwrap();
        let ctl = Control::default();
        let reference = crate::leg(&engine.context(&ctl), x, d, Mode::Scalar);
        let averaged = run_on(&env, Method::H, Geometry::Volume, 14., 15.);
        assert_eq!(averaged.stop, Stop::Ground);
        assert_eq!(reference.stop, Stop::Ground);
        assert!(averaged.path[1].norm() - EARTH < 85.);
        assert!(averaged.path[1].2.abs() < 1e-5);
        let excursion = |l: &Leg| {
            let normal = x.cross(l.end).unit();
            l.path
                .iter()
                .map(|p| EARTH * p.unit().dot(normal).abs())
                .fold(0., f64::max)
        };
        assert!(excursion(&reference) > 5.);
        assert!((excursion(&reference) - excursion(&averaged)).abs() < 0.5);
    }
    #[test]
    fn g_volume_preserves_radial_orbits_and_marks_scalar_substitution() {
        let tx = Station::at(Geo::new(0., 175.));
        let trace = |env: &dyn Medium, method, geometry, paths| {
            let engine = Engine::new(
                env,
                Settings {
                    method,
                    geometry,
                    paths,
                    max_hops: 2,
                    ..Settings::default()
                },
            )
            .unwrap();
            let survey = engine
                .survey(&tx, &[Launch::new(90., 15.)], &Control::default())
                .unwrap();
            let hits = &survey.traces[0].hits;
            assert_eq!(hits.len(), 2);
            hits[1].clone()
        };
        let radial = Chapman::default();
        let flat = trace(&radial, Method::G, Geometry::Section, true);
        let volume = trace(&radial, Method::G, Geometry::Volume, true);
        assert!(!volume.substituted);
        assert_eq!(flat.group_km, volume.group_km);
        assert_eq!(flat.at, volume.at);
        for slope in [-0.005, 0.005] {
            let field = Slope(slope);
            let section = trace(&field, Method::G, Geometry::Sweep, true);
            assert!(!section.substituted && section.at.ecef(0.).2.abs() < 1e-6);
            let reference = trace(&field, Method::C, Geometry::Volume, true);
            for paths in [false, true] {
                let g = trace(&field, Method::G, Geometry::Volume, paths);
                assert!(g.substituted && g.approximate);
                assert!(g
                    .legs
                    .iter()
                    .all(|l| l.substituted && l.path.is_empty() != paths));
                assert!(g.at.ecef(0.).2 * slope.signum() > 1.);
                assert_eq!(g.at, reference.at);
                assert_eq!(g.group_km, reference.group_km);
                assert_eq!(g.phase_km, reference.phase_km);
            }
        }
    }
    #[test]
    fn radial_table_symmetry() {
        let env = Chapman::default();
        let c = Context {
            settings: &Settings {
                method: Method::G,
                ..Settings::default()
            },
            control: &Control::default(),
            tables: &Tables::default(),
            env: &env,
        };
        let x = Geo::new(30., 179.);
        for az in [30., 70., 100.] {
            assert_eq!(
                snell::table(&c, x.ecef(0.), x.direction(az, 17.))
                    .unwrap()
                    .stop,
                Stop::Ground
            )
        }
        assert_eq!(c.tables.nodes(), 1);
        assert_eq!(c.tables.hits(), 2);
    }

    #[test]
    fn elevated_averaged_launch() {
        let site = Geo::new(72., 178.);
        let x = site.ecef(0.4);
        let d = site.direction(52., 15.);
        let ctl = Control::default();
        let tbl = Tables::default();
        let c = Context {
            control: &ctl,
            tables: &tbl,
            env: &Slope(0.),
            settings: &Settings {
                method: Method::H,
                geometry: Geometry::Volume,
                ..Settings::default()
            },
        };
        let a = snell::averaged(&c, x, d).unwrap();
        let b = snell::table(
            &Context {
                env: &Chapman::default(),
                ..c
            },
            x,
            d,
        )
        .unwrap();
        assert_eq!(a.stop, Stop::Ground);
        assert!(a.path.contains(&a.apex));
        assert!((a.end - b.end).norm() < 0.02);
        assert!((a.group_km - b.group_km).abs() < 0.02);
    }

    struct Constant;
    impl Medium for Constant {
        fn ne(&self, _: Vec3) -> f64 {
            1.24e10 * 49.
        }
        fn collision_hz(&self, _: Vec3) -> Option<f64> {
            Some(10_000.)
        }
        fn stratified(&self) -> bool {
            true
        }
    }
    #[test]
    fn weak_damping_in_uniform_slab() {
        for m in [Method::A, Method::B, Method::G, Method::H] {
            let r = run_on(&Constant, m, Geometry::Section, 14., 90.);
            let n = 0.75f64.sqrt();
            let expected = 10. * std::f64::consts::LOG10_E * 0.25 * 10_000. * 1000. / (C_KM_S * n);
            assert_eq!(r.stop, Stop::Escape);
            assert!((r.absorption_db.unwrap() - expected).abs() < 1e-6);
            assert!((r.group_km - 1000. / n).abs() < 1e-6);
        }
    }

    struct Parabolic;
    impl Medium for Parabolic {
        fn ne(&self, x: Vec3) -> f64 {
            let rb = EARTH + 225.;
            let rm = EARTH + 300.;
            1.24e10 * 8f64.powi(2) * (1. - ((1. - rm / x.norm()) * rb / 75.).powi(2)).max(0.)
        }
        fn stratified(&self) -> bool {
            true
        }
    }
    #[test]
    fn analytic_qp_ground_range() {
        // Independent reciprocal-radius integral for a single QP slab,
        // plus straight vacuum legs to and from its bottom edge.
        let beta = 8f64.to_radians();
        let rb = EARTH + 225.;
        let rm = EARTH + 300.;
        let p = EARTH * beta.cos();
        let gamma = (p / rb).acos();
        let z = (rb / (2. * 75.)).powi(2);
        let a = 0.75 + z;
        let b = -2. * rm * z;
        let c = rm.powi(2) * z - p.powi(2);
        let disc = b.powi(2) - 4. * a * c;
        let u = gamma.sin() + c.sqrt() / rb + b / (2. * c.sqrt());
        let range =
            2. * EARTH * ((gamma - beta) - p / (2. * c.sqrt()) * (disc / (4. * c * u * u)).ln());
        for m in [Method::A, Method::B, Method::G, Method::H] {
            let r = run_on(&Parabolic, m, Geometry::Section, 16., 8.);
            assert_eq!(r.stop, Stop::Ground);
            assert!(
                (r.range_km - range).abs() < 0.5,
                "{m:?} expected {range}, measured {}",
                r.range_km
            );
        }
    }
}

#[cfg(test)]
mod workloads;
