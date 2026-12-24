//! Local, isolated scalar folds of the two-dimensional landing map.
use super::*;

fn direction(tx: Geo, q: Launch) -> Vec3 {
    tx.direction(q.az_deg, q.el_deg)
}

// Elevation order can interleave unrelated 3D branches. Only try mutual
// nearest neighbours on the launch hemisphere, within one hop/mode/arc
// family. Ambiguous groups are outside the isolated-pair approximation.
pub(super) fn candidates(tx: Geo, paths: &[Connection], ctl: &Control) -> Vec<(usize, usize)> {
    let dirs: Vec<_> = paths.iter().map(|p| direction(tx, p.hit.launch)).collect();
    let mut nearest = vec![None; paths.len()];
    for (i, a) in paths.iter().enumerate() {
        if ctl.cancelled() {
            return Vec::new();
        }
        let mut best = f64::INFINITY;
        for (j, b) in paths.iter().enumerate() {
            if i == j || a.long_path != b.long_path || a.hit.history != b.hit.history {
                continue;
            }
            let d = (dirs[j] - dirs[i]).norm();
            if d < best {
                nearest[i] = Some(j);
                best = d;
            } else if d == best {
                nearest[i] = None;
            }
        }
    }
    nearest
        .iter()
        .enumerate()
        .filter_map(|(i, &j)| {
            let j = j?;
            (i < j && nearest[j] == Some(i)).then_some((i, j))
        })
        .collect()
}

pub(super) fn offset(
    tx: Geo,
    rx: Geo,
    lo: Launch,
    hi: Launch,
    trace: impl Fn(Launch) -> Option<Geo>,
) -> Option<f64> {
    // Use directions rather than azimuth differences, even at the seam or
    // near zenith. t runs between the roots and u is transverse in radians.
    let (a, b) = (direction(tx, lo), direction(tx, hi));
    let cross = a.cross(b);
    let span = cross.norm().atan2(a.dot(b));
    if span < 1e-8 || a.dot(b) <= 0. {
        return None;
    }
    let across = cross.unit();
    measure(span, |t, u| {
        let axis = (a * (1. - t) + b * t).unit();
        let (az, el) = tx.angles(axis + across * u.tan());
        let q = Launch::new(az, el);
        if !Engine::valid_launch(q) {
            return None;
        }
        let at = trace(q)?;
        // Receiver-centred azimuthal equidistant coordinates, in km.
        let distance = rx.distance(at);
        let (s, c) = rx.bearing(at).to_radians().sin_cos();
        (distance < PI * EARTH * 0.5).then_some(Vec3(c, s, 0.) * distance)
    })
}

fn measure(span: f64, landing: impl Fn(f64, f64) -> Option<Vec3>) -> Option<f64> {
    let du = 0.001_f64.to_radians().min(0.01 * span);
    let transverse = |t, u| {
        let d = (landing(t, u + du)? - landing(t, u - du)?) / (2. * du);
        (d.finite() && d.norm() > 1e-6).then_some(d)
    };
    // A simple fold reverses the orientation of the landing map. Sample
    // from the inside, since a probe outside the pair may escape.
    let det = |t, dt| {
        let r = landing(t, 0.)?;
        let along = (landing(t + dt, 0.)? - r) / dt;
        Some(transverse(t, 0.)?.cross(along).2)
    };
    let dt = du / span;
    let left = det(0., dt)?;
    let right = det(1., -dt)?;
    if !left.is_finite() || !right.is_finite() || left * right >= 0. {
        return None;
    }

    // On each transverse slice find the closest landing to the receiver
    // by projecting out the tangential miss. At an interior maximum of
    // this distance the residual is normal to BOTH map derivatives. The
    // landing Jacobian therefore loses rank at a nonzero normal offset.
    let profile = |t| {
        let mut u = 0.;
        for _ in 0..6 {
            let r = landing(t, u)?;
            let d = transverse(t, u)?;
            let tangent = d.unit();
            let error = tangent.dot(r);
            if error.abs() <= 0.0002_f64.max(0.0001 * r.norm()) {
                let normal = tangent.cross(r).2 * left.signum();
                return (normal > 0.).then_some(normal);
            }
            u -= error / d.norm();
            if !u.is_finite() || u.abs() > span * 0.5 {
                return None;
            }
        }
        None
    };
    // Reject sampled secondary extrema and holes before narrowing the
    // bracket. A single Airy field is inappropriate for multiple folds.
    let mut last = 0.;
    let mut falling = false;
    for i in 1..8 {
        let r = profile(i as f64 / 8.)?;
        if falling && r > last + 0.0002 {
            return None;
        }
        falling |= r < last - 0.0002;
        last = r;
    }
    fold_offset(profile)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lateral_fold_at_equal_elevation_across_north() {
        let tx = Geo::new(0., 170.);
        let rx = Geo::new(0., -170.);
        let (lo, hi) = (Launch::new(359., 25.), Launch::new(1., 25.));
        let (a, b) = (direction(tx, lo), direction(tx, hi));
        let along = (b - a).unit();
        let across = a.cross(b).unit();
        let distance = offset(tx, rx, lo, hi, |q| {
            let d = direction(tx, q);
            let x = d.dot(along) * 2. / (b - a).norm();
            // The uncorrected middle launch misses by 20 km east of
            // the caustic. Only the 5 km north component is normal.
            let north = 5. * (1. - x * x);
            let east = 4. * north + 5000. * d.dot(across);
            Some(rx.destination(east.atan2(north).to_degrees(), north.hypot(east)))
        });
        assert!((distance.unwrap() - 5.).abs() < 0.0001);
    }

    #[test]
    fn rejects_extra_roots_missing_rays_and_multiple_or_singular_folds() {
        let p = |t: f64| t * (1. - t);
        let map = |x, u| Vec3(x, 1000. * u, 0.);
        assert!(measure(0.1, |t, u| Some(map(p(t) * (t - 0.25), u))).is_none());
        assert!(measure(0.1, |t, u| (t != 0.25).then_some(map(p(t), u))).is_none());
        assert!(measure(0.1, |t, u| Some(map(p(t) * (1. - 3. * p(t)), u))).is_none());
        assert!(measure(0.1, |t, _| Some(map(p(t), 0.))).is_none());
    }

    fn diffraction(env: &dyn Medium, search: Search) -> Vec<FoldResult> {
        let tx = Station::at(Geo::new(0., 175.));
        let rx = Station::at(tx.at.destination(90., 1238.18115646));
        let settings = Settings {
            method: Method::J,
            geometry: Geometry::Volume,
            max_hops: 1,
            paths: false,
            ..Default::default()
        };
        Engine::new(env, settings)
            .unwrap()
            .diffraction(
                &tx,
                &rx,
                &Service::default(),
                1.,
                Search {
                    long_path: false,
                    ..search
                },
                &Control::default(),
            )
            .unwrap()
    }

    #[test]
    fn batch_preserves_folds_order_duplicates_and_empty_cells() {
        let tx = Station::at(Geo::new(0., 175.));
        let env = Chapman::default();
        let engine = Engine::new(
            &env,
            Settings {
                method: Method::J,
                geometry: Geometry::Volume,
                max_hops: 1,
                paths: false,
                ..Default::default()
            },
        )
        .unwrap();
        let receivers = [1238.18115646, 200., 1230., 1238.18115646]
            .map(|km| Station::at(tx.at.destination(90., km)));
        let options = Search {
            long_path: false,
            ..Default::default()
        };
        let svc = Service::default();
        let ctl = Control::default();
        let batch = engine
            .diffraction_arc_batch(&tx, &receivers, &svc, 1., options, &ctl)
            .unwrap();
        assert_eq!(batch.len(), receivers.len());
        assert_eq!(batch[0].0.len(), 1);
        assert!(batch[1].0.is_empty());
        for ((pairs, limited), rx) in batch.into_iter().zip(&receivers) {
            let (single, flag) = engine
                .diffraction_arc(&tx, rx, &svc, 1., options, &ctl)
                .unwrap();
            assert_eq!((pairs.len(), limited), (single.len(), flag));
            for (a, b) in pairs.iter().zip(single) {
                assert!((a.reference_offset_km - b.reference_offset_km).abs() < 1e-6);
                assert!((a.mean_dbm1 - b.mean_dbm1).abs() < 1e-6);
            }
        }
        assert!(engine
            .diffraction_arc_batch(&tx, &[], &svc, 1., options, &ctl)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn radial_volume_agrees_with_section_and_pairs_by_direction() {
        let mut search = Search::default();
        search.off_gc.policy = PathPolicy::GreatCircleOnly;
        let pairs = diffraction(&Chapman::default(), search);
        assert_eq!(pairs.len(), 1);
        let pair = &pairs[0];
        assert!((pair.reference_offset_km - 82.516796772).abs() < 0.002);
        assert!((pair.mean_dbm1 + 84.726860005).abs() < 0.02);

        // Interleaved elevations must not cause cross-pairing.
        let mut paths = vec![
            pair.lower.clone(),
            pair.lower.clone(),
            pair.upper.clone(),
            pair.upper.clone(),
        ];
        paths[1].hit.launch.az_deg += 35.;
        paths[3].hit.launch.az_deg += 35.;
        assert_eq!(
            candidates(Geo::new(0., 175.), &paths, &Control::default()),
            [(0, 2), (1, 3)]
        );
        paths.truncate(2);
        paths[1].long_path = true;
        assert!(candidates(Geo::new(0., 175.), &paths, &Control::default()).is_empty());
        paths[1].long_path = false;
        paths[1].hit.history.push(Mode::Scalar);
        assert!(candidates(Geo::new(0., 175.), &paths, &Control::default()).is_empty());
        search.off_gc.policy = PathPolicy::OffGreatCircleOnly;
        assert!(diffraction(&Chapman::default(), search).is_empty());
    }

    #[test]
    fn tilted_volume_requires_both_members_for_a_strict_policy() {
        struct Tilt;
        impl Medium for Tilt {
            fn ne(&self, p: Vec3) -> f64 {
                Chapman::default().ne(p) * (1. + 2. * p.unit().2)
            }
        }
        let mut search = Search::default();
        search.off_gc.initial_span_deg = 6.;
        search.off_gc.max_span_deg = 6.;
        search.off_gc.max_extra = 32;
        let pairs = diffraction(&Tilt, search);
        assert_eq!(pairs.len(), 1);
        let pair = &pairs[0];
        assert!(pair.reference_offset_km > 0. && pair.mean_dbm1.is_finite());
        let [a, b] = [&pair.lower, &pair.upper].map(|p| {
            assert!(p.miss_km <= 0.0002);
            p.deviation.peak_km.unwrap().abs()
        });
        assert!(a.min(b) > 1. && (a - b).abs() > 0.1, "{a} {b}");
        search.off_gc.threshold_km = a.min(b) / 2.;
        search.off_gc.policy = PathPolicy::OffGreatCircleOnly;
        assert_eq!(diffraction(&Tilt, search).len(), 1);
        search.off_gc.threshold_km = (a + b) / 2.;
        assert!(diffraction(&Tilt, search).is_empty());
        search.off_gc.policy = PathPolicy::GreatCircleOnly;
        assert!(diffraction(&Tilt, search).is_empty());
    }
}
