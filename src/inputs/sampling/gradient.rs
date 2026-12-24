//! Differentiate one native Hermite stencil for Method K. The outer
//! slope limiters depend on the inner samples, so differentiate those too.
//! Section rays only propagate the first derivative (height).
use super::*;

#[derive(Clone, Copy)]
struct Jet<const N: usize> {
    value: f64,
    partial: [f64; N],
}

#[inline]
fn tangent<const N: usize>(a: Jet<N>, b: Jet<N>, c: Jet<N>) -> Jet<N> {
    let u = b.value - a.value;
    let v = c.value - b.value;
    if u * v <= 0. {
        return Jet {
            value: 0.,
            partial: [0.; N],
        };
    }
    // Compute bounded ratios first. Squared slopes near the base of
    // a Chapman layer can be subnormal even when their ratio is near 1.
    let du = 2. * (v / (u + v)).powi(2);
    let dv = 2. * (u / (u + v)).powi(2);
    Jet {
        value: 2. * u * v / (u + v),
        partial: std::array::from_fn(|j| {
            du * (b.partial[j] - a.partial[j]) + dv * (c.partial[j] - b.partial[j])
        }),
    }
}

#[inline]
fn derivative(a: f64, b: f64, c: f64, d: f64, t: f64) -> f64 {
    let s = 1. - t;
    (c - b) * 6. * t * s + s * (1. - 3. * t) * a + t * (3. * t - 2.) * d
}

#[inline]
fn row<const N: usize>([w, b, c, e]: [Jet<N>; 4], t: f64, axis: usize) -> Jet<N> {
    let a = tangent(w, b, c);
    let d = tangent(b, c, e);
    let mut out = Jet {
        value: cubic(a.value, b.value, c.value, d.value, t),
        partial: std::array::from_fn(|j| {
            cubic(a.partial[j], b.partial[j], c.partial[j], d.partial[j], t)
        }),
    };
    if axis < N {
        out.partial[axis] = derivative(a.value, b.value, c.value, d.value, t);
    }
    out
}

impl Volume {
    #[inline]
    fn differential<const N: usize>(&self, up: Vec3, h: f64) -> Jet<N> {
        let i = self.interval(h);
        let width = self.z[i + 1] - self.z[i];
        let t = ((h - self.z[i]) / width).clamp(0., 1.);
        let vertical = |offset| {
            let q = self.vertical(offset, i);
            let mut j = Jet {
                value: q.value(t),
                partial: [0.; N],
            };
            j.partial[0] = derivative(q.a, q.b, q.c, q.d, t) / width;
            j
        };
        if self.nlon == 1 {
            return vertical(0);
        }
        let p = self.position(up);
        let rows = self
            .indices(p)
            .map(|indices| row(indices.map(vertical), p.x.fract(), 1));
        row(rows, p.y.fract(), 2)
    }
    pub(crate) fn radial_derivative(&self, up: Vec3, h: f64) -> (f64, f64) {
        let q = self.differential::<1>(up, h);
        (q.value, q.partial[0])
    }

    pub(crate) fn spatial_derivative(&self, up: Vec3, h: f64) -> (f64, Vec3) {
        let q = self.differential::<3>(up, h);
        let [radial, dx, dy] = q.partial;
        let r = EARTH + h;
        let cos_lat = (up.0 * up.0 + up.1 * up.1).sqrt();
        // At the geographic pole longitude has no unique derivative.
        // Callers use Cartesian probes there.
        let east = Vec3(-up.1, up.0, 0.) / cos_lat;
        let north = up.cross(east);
        let eastward = dx * self.nlon as f64 / (std::f64::consts::TAU * r * cos_lat);
        let northward = dy / (self.dlat.to_radians() * r);
        (q.value, up * radial + east * eastward + north * northward)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tiny_plasma_tail_has_finite_tangent() {
        let point = |x| Jet {
            value: x,
            partial: [x],
        };
        let d = tangent(point(0.), point(1e-157), point(2e-157));
        assert!(d.value.is_finite() && (d.partial[0] - 1e-157).abs() < 1e-167);
    }
    #[test]
    fn native_gradients_follow_the_sampled_interpolant() {
        let mut medium = Volume::prepare(
            vec![Source::new(Provider::Other, "nonuniform", 0)],
            vec![0., 60., 115., 155., 228., 296., 317., 409., 672., 900.],
            (13, 24),
            DensityUnit::PerM3,
            |g, h, y| {
                for (&z, n) in h.iter().zip(y) {
                    let u = g.ecef(0.).unit();
                    *n = 1e12
                        * (1.4 + 0.4 * u.0 + 0.3 * u.1 - 0.2 * u.2)
                        * (1.2 + (z / 55. + u.0).sin());
                }
                Ok(Anchors::default())
            },
            &Control::default(),
        )
        .unwrap();
        for _ in 0..2 {
            for (lat, lon, h) in [
                (31.2, 178.4, 111.),
                (-53.1, -179.98, 256.3),
                (2.1, -72.3, 312.),
                (84.6, 59.8, 408.),
            ] {
                let p = Geo::new(lat, lon).ecef(h);
                let (n, g) = medium.spatial_derivative(p.unit(), h);
                let (v, d) = medium.radial_derivative(p.unit(), h);
                assert!((medium.ne(p) - n).abs() < 1.);
                assert_eq!(n, v);
                assert!((d - g.dot(p.unit())).abs() < 1e-4);
                for a in [Vec3(1., 0., 0.), Vec3(0., 1., 0.), Vec3(0., 0., 1.)] {
                    let expected = (medium.ne(p + 0.001 * a) - medium.ne(p - 0.001 * a)) / 0.002;
                    assert!((expected - g.dot(a)).abs() < 200. + 1e-6 * expected.abs());
                }
            }
            medium.slopes.clear();
        }
    }
}
