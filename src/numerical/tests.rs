use super::*;

const SITE: Geo = Geo {
    lat: 37.,
    lon: -115.,
};

fn trace(m: &dyn Medium, s: &Settings, mode: Mode, az: f64, el: f64, hops: usize) -> Leg {
    let ctx = Context {
        env: m,
        settings: s,
        control: &Control::default(),
        tables: &Tables::default(),
    };
    let mut p = SITE.ecef(0.);
    let mut dir = SITE.direction(az, el);
    let mut prev = None;
    let mut out = Leg::default();
    for i in 0..hops {
        out = if s.method == Method::E {
            tube_leg(&ctx, p, dir, prev)
        } else {
            leg(&ctx, p, dir, mode)
        };
        if i + 1 < hops {
            assert_eq!(out.stop, Stop::Ground)
        }
        let up = out.end.unit();
        p = up * EARTH;
        dir = out.direction - 2. * up * up.dot(out.direction);
        prev = out.tube;
    }
    out
}

struct Uniform;
impl Medium for Uniform {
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
fn constant_density_group_phase_and_collisional_power_loss() {
    let s = Settings::default();
    let t = trace(&Uniform, &s, Mode::Scalar, 0., 90., 1);
    assert_eq!(t.stop, Stop::Escape);
    let n = f64::sqrt(0.75);
    assert!((t.phase_km - 1000. * n).abs() < 1e-6);
    assert!((t.group_km - 1000. / n).abs() < 1e-6);
    assert!((t.length_km - 1000.).abs() < 1e-6);
    let expected = 10. * std::f64::consts::LOG10_E * 0.25 * 10_000. * 1000. / (C_KM_S * n);
    assert!((t.absorption_db.unwrap() - expected).abs() < 1e-6);
}

struct Tilt;
impl Medium for Tilt {
    fn ne(&self, r: Vec3) -> f64 {
        let slope = SITE.ned().0;
        Chapman::default().ne(r) * (1. + 0.7 * slope.dot(r.unit()))
    }
}

#[test]
fn volume_bends_across_section_and_sweep_holds_plane() {
    let mut s = Settings {
        geometry: Geometry::Sweep,
        ..Settings::default()
    };
    let ray = |s: &Settings| trace(&Tilt, s, Mode::Scalar, 90., 10., 1);
    let plane = SITE.ned().0;
    let section = ray(&s);
    s.geometry = Geometry::Volume;
    let volume = ray(&s);
    assert_eq!(section.stop, Stop::Ground);
    assert_eq!(volume.stop, Stop::Ground);
    assert!(section.end.dot(plane).abs() < 1e-5);
    assert!(volume.end.dot(plane) < -1.);
    assert!(volume.path.contains(&volume.apex));
    assert_eq!(volume.path.last(), Some(&volume.end));
    assert!((volume.end.norm() - EARTH).abs() < 1e-8);
    assert!(volume.phase_km < volume.length_km && volume.length_km < volume.group_km);
    assert_eq!(volume.absorption_db, None);
}

#[test]
fn ray_tube_matches_independent_launch_derivatives_over_two_hops() {
    for (m, geometry) in [
        (&Chapman::default() as &dyn Medium, Geometry::Section),
        (&Tilt as &dyn Medium, Geometry::Sweep),
        (&Tilt as &dyn Medium, Geometry::Volume),
    ] {
        let mut s = Settings {
            geometry,
            method: Method::E,
            tolerance: 1e-7,
            paths: false,
            ..Settings::default()
        };
        let az = 60.;
        let el = 10.;
        let beam = trace(m, &s, Mode::Scalar, az, el, 2);
        assert_eq!(beam.stop, Stop::Ground);
        assert!(beam.path.is_empty());
        s.method = Method::C;
        s.tolerance = 1e-9;
        let h = 2e-4_f64;
        let end = |a: f64, e: f64| {
            let t = trace(m, &s, Mode::Scalar, a, e, 2);
            assert_eq!(t.stop, Stop::Ground);
            t.end
        };
        let da = (end(az + h.to_degrees(), el) - end(az - h.to_degrees(), el))
            / (2. * h * el.to_radians().cos());
        let de = (end(az, el + h.to_degrees()) - end(az, el - h.to_degrees())) / (2. * h);
        let reference = da.cross(de).dot(beam.direction).abs().sqrt();
        let effective = beam.spreading_km.unwrap();
        assert!(
            (effective / reference - 1.).abs() < 0.002,
            "{geometry:?}: {effective} vs {reference}"
        );
    }
}

struct Unmagnetized;
impl Medium for Unmagnetized {
    fn ne(&self, r: Vec3) -> f64 {
        Chapman::default().ne(r)
    }
    fn field(&self, _: Vec3) -> Vec3 {
        Vec3::default()
    }
    fn stratified(&self) -> bool {
        true
    }
}

#[test]
fn magnetoionic_walkoff_and_zero_field_limit() {
    let mut s = Settings {
        geometry: Geometry::Volume,
        method: Method::D,
        tolerance: 1e-8,
        ..Settings::default()
    };
    // An oblique magnetic bearing gives opposite O and X walkoff. At
    // due east their ascent and descent contributions nearly cancel.
    let az = 60.;
    let across = SITE.direction(az + 90., 0.);
    let shot = |s: &Settings, m: &dyn Medium, mode: Mode| trace(m, s, mode, az, 10., 1);
    let scalar = shot(&s, &Unmagnetized, Mode::Scalar);
    assert_eq!(scalar.stop, Stop::Ground);
    let mut landings = Vec::new();
    for mode in [Mode::O, Mode::X] {
        let zero = shot(&s, &Unmagnetized, mode);
        assert_eq!(zero.stop, Stop::Ground);
        assert!((scalar.end - zero.end).norm() < 0.001);
        assert!((scalar.group_km - zero.group_km).abs() < 0.001);
        let full = shot(&s, &Chapman::default(), mode);
        assert_eq!(full.stop, Stop::Ground);
        let sign = if mode == Mode::O { 1. } else { -1. };
        assert!(sign * full.end.dot(across) > 0.1);
        assert!(full.phase_km < full.length_km && full.length_km < full.group_km);
        landings.push(full.end);
    }
    assert!((landings[0] - landings[1]).norm() > 1.);
    s.geometry = Geometry::Section;
    let section = shot(&s, &Chapman::default(), Mode::X);
    assert!(section.approximate);
    assert!(section.end.dot(across).abs() < 1e-5);
}

#[test]
fn vertical_turning_point_and_range_stop() {
    let mut s = Settings {
        mhz: 5.,
        tolerance: 1e-8,
        ..Settings::default()
    };
    let m = Chapman::default();
    let vertical = trace(&m, &s, Mode::Scalar, 25., 90., 1);
    assert_eq!(vertical.stop, Stop::Ground);
    assert!(vertical.range_km < 1e-6);
    assert!((vertical.end - SITE.ecef(0.)).norm() < 1e-6);
    assert!((plasma_ratio(m.ne(vertical.apex), s.mhz) - 1.).abs() < 1e-5);
    assert!((vertical.length_km - 2. * (vertical.apex.norm() - EARTH)).abs() < 0.001);
    s.max_km = 100.;
    let part = trace(&m, &s, Mode::Scalar, 25., 10., 1);
    assert_eq!(part.stop, Stop::Limit);
    assert!((part.range_km - s.max_km).abs() < 1e-7);
}

#[test]
fn full_circuit_matches_radial_quadrature() {
    // This low-angle Chapman trajectory passes the transmitter longitude
    // again in hop 13, landing just inside the default 40,100 km budget.
    let m = Chapman::default();
    let tx = Station::at(SITE);
    let launch = Launch::new(60., 1.84);
    let run = |method, geometry| {
        let s = Settings {
            method,
            geometry,
            max_hops: 13,
            paths: false,
            ..Settings::default()
        };
        let job = Engine::new(&m, s).unwrap();
        let survey = job.survey(&tx, &[launch], &Control::default()).unwrap();
        let t = &survey.traces[0];
        assert_eq!(t.stops, [Stop::Ground]);
        assert_eq!(t.hits.len(), 13);
        let last = t.hits.last().unwrap();
        assert!(!last.substituted);
        assert!(
            last.surface_km > std::f64::consts::TAU * EARTH,
            "{} km",
            last.surface_km
        );
        (last.surface_km, last.group_km, last.at)
    };
    let (surface, group, at) = run(Method::C, Geometry::Volume);
    let (reference, delay, landing) = run(Method::G, Geometry::Section);
    assert!((surface - reference).abs() < 1.);
    assert!((group - delay).abs() < 1.);
    assert!(at.distance(landing) < 1.);
}

#[test]
fn spitze_degeneracy_stops_without_changing_mode() {
    // At X=1, parallel wave normal, and n²=Y/(1+Y), the ordinary
    // characteristic has a zero group-range denominator. A smooth
    // continuation to the other sheet would need conversion physics.
    let mhz = 10.;
    let gyro_ratio = 0.2_f64;
    let env = Environment::builder(&Uniform)
        .field(
            Source::new(Provider::Other, "test vertical", 0),
            MagneticUnit::NanoTesla,
            move |_, _| Some(Vec3(0., 0., -1e9 * mhz * gyro_ratio / 27_992.490_9)),
        )
        .build()
        .unwrap();
    let r = Geo::new(0., 0.).ecef(300.);
    let solver = Solver {
        env: &env,
        mhz,
        stratified: true,
        dipole: false,
        ceiling: EARTH + 1000.,
        mode: Mode::O,
        plane: None,
        plane_j: [Vec3::default(); 2],
    };
    let p = EX * (gyro_ratio / (1. + gyro_ratio)).sqrt();
    assert!(matches!(
        solver.flow(r, p, 1., EX * 0.02),
        Err(Stop::Numerical)
    ));
    let regular = solver.flow(r, Vec3::default(), 1., EX * 0.02).unwrap();
    assert!(regular.v.finite() && regular.a.finite());
}

#[test]
fn batched_stencils_share_the_centre_and_reuse_radial_probes() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Counter(AtomicUsize);
    impl Medium for Counter {
        fn ne(&self, p: Vec3) -> f64 {
            Chapman::default().ne(p)
        }
        fn ne_batch(&self, points: &[Vec3], values: &mut [f64]) {
            assert_eq!(
                self.0.swap(points.len(), Ordering::Relaxed),
                0,
                "duplicate stencil"
            );
            assert_eq!(points.len(), values.len());
            for (p, v) in points.iter().zip(values) {
                assert!(p.norm() >= EARTH - 1e-9 && p.norm() <= EARTH + self.top_km() + 1e-9);
                *v = self.ne(*p);
            }
        }
    }
    let env = Counter(AtomicUsize::new(0));
    let mut solver = Solver {
        env: &env,
        mhz: 14.,
        stratified: false,
        dipole: false,
        ceiling: EARTH + env.top_km(),
        mode: Mode::Scalar,
        plane: None,
        plane_j: [Vec3::default(); 2],
    };
    let take = || env.0.swap(0, Ordering::Relaxed);
    let mut cols = [Column::default(); 2];
    solver.density(SITE.ecef(0.), &[]).unwrap();
    assert_eq!(take(), 7);
    solver.density(SITE.ecef(0.), &cols).unwrap();
    assert_eq!(take(), 7);
    cols[0].dr = EX;
    solver.density(SITE.ecef(env.top_km()), &cols).unwrap();
    assert_eq!(take(), 19);
    cols[1].dr = EZ;
    let r = SITE.ecef(245.);
    let full = solver.density(r, &cols).unwrap();
    assert_eq!(take(), 31);
    solver.stratified = true;
    let radial = solver.density(r, &cols).unwrap();
    assert_eq!(take(), 3);
    assert!((radial.grad - full.grad).norm() < 1e-9);
    for (a, b) in radial.curvature.iter().zip(full.curvature) {
        assert!((*a - b).norm() < 1e-9);
    }
}

#[test]
fn default_dipole_agrees_with_custom_field_finite_differences() {
    struct Reference;
    impl Medium for Reference {
        fn ne(&self, p: Vec3) -> f64 {
            Chapman::default().ne(p)
        }
        fn stratified(&self) -> bool {
            true
        }
    }
    let job = |m: &dyn Medium, mode| {
        let s = Settings {
            method: Method::D,
            geometry: Geometry::Volume,
            paths: false,
            tolerance: 1e-8,
            ..Default::default()
        };
        let ctx = Context {
            env: m,
            settings: &s,
            control: &Control::default(),
            tables: &Tables::default(),
        };
        // Exact magnetic equator of the default tilted dipole.
        let site = Geo::new(-10., -72.);
        leg(&ctx, site.ecef(0.), site.direction(90., 10.), mode)
    };
    for mode in [Mode::O, Mode::X] {
        let fast = job(&Chapman::default(), mode);
        let reference = job(&Reference, mode);
        assert_eq!(fast.stop, Stop::Ground);
        assert_eq!(reference.stop, Stop::Ground);
        assert!((fast.end - reference.end).norm() < 1e-5);
        assert!((fast.group_km - reference.group_km).abs() < 1e-5);
    }
}

#[test]
fn gridded_batches_match_individual_probes_on_nonuniform_heights() {
    // Delegate only scalar density lookups to force the trait's independent
    // sampling path. Both solvers use the very same prepared field.
    struct Pointwise<'a>(&'a Volume);
    impl Medium for Pointwise<'_> {
        fn ne(&self, p: Vec3) -> f64 {
            self.0.ne(p)
        }
        fn top_km(&self) -> f64 {
            self.0.top_km()
        }
        fn uses_default_dipole(&self) -> bool {
            true
        }
    }
    let field = Volume::prepare(
        vec![Source::new(Provider::Other, "tilted test grid", 0)],
        vec![
            0., 80., 120., 160., 185., 200., 210., 217., 225., 235., 245., 260., 280., 300., 350.,
            500.,
        ],
        (10, 18),
        DensityUnit::PerM3,
        |geo, z, samples| {
            for (&h, v) in z.iter().zip(samples) {
                *v = Tilt.ne(geo.ecef(h));
            }
            Ok(Anchors::default())
        },
        &Control::default(),
    )
    .unwrap();
    for (method, mode) in [
        (Method::C, Mode::Scalar),
        (Method::D, Mode::O),
        (Method::D, Mode::X),
        (Method::E, Mode::Scalar),
    ] {
        let settings = Settings {
            method,
            geometry: Geometry::Volume,
            paths: false,
            ..Default::default()
        };
        let run = |m: &dyn Medium| trace(m, &settings, mode, 60., 10., 1);
        let batch = run(&field);
        let scalar = run(&Pointwise(&field));
        assert_eq!(batch.stop, Stop::Ground);
        assert_eq!(scalar.stop, Stop::Ground);
        assert!((batch.end - scalar.end).norm() < 1e-5);
        assert!((batch.group_km - scalar.group_km).abs() < 1e-5);
        if method == Method::E {
            assert!((batch.spreading_km.unwrap() / scalar.spreading_km.unwrap() - 1.).abs() < 1e-5);
        }
    }
}
