//! Same monotone cubic interpolation as the reference sampler. Search the
//! vertical axis once per stencil, reuse the 16 column locations and slopes,
//! and vectorize nearby derivative probes without smoothing across cells.
mod gradient;
use super::*;
use wide::f64x4 as V;

pub(super) fn vertical_slopes(values: &[f64], z: &[f64], ctl: &Control) -> Result<Vec<f64>, Error> {
    if values.len() > 8 * 1024 * 1024 {
        return Ok(vec![]);
    }
    let mut out = vec![0.; values.len()];
    out.par_chunks_mut(z.len())
        .zip(values.par_chunks(z.len()))
        .try_for_each(|(r, col)| {
            if ctl.cancelled() {
                return Err(Error::Cancelled);
            }
            let diff = |i: usize| (col[i + 1] - col[i]) / (z[i + 1] - z[i]);
            let mut prev = diff(0);
            r[0] = prev;
            for (i, slot) in r.iter_mut().enumerate().take(z.len() - 1).skip(1) {
                let next = diff(i);
                *slot = slope(prev, next);
                prev = next;
            }
            r[z.len() - 1] = prev;
            Ok(())
        })?;
    Ok(out)
}
#[derive(Clone, Copy)]
struct Point {
    x: f64,
    y: f64,
    h: f64,
}
impl Point {
    #[inline]
    fn fraction(self, z: &[f64], i: usize) -> f64 {
        ((self.h - z[i]) / (z[i + 1] - z[i])).clamp(0., 1.)
    }
}
#[inline]
fn horizontal([a, b, c, d]: [f64; 4], t: f64) -> f64 {
    cubic(slope(b - a, c - b), b, c, slope(c - b, d - c), t)
}
#[inline]
fn v_cubic(a: V, b: V, c: V, d: V, t: V) -> V {
    let w = V::ONE - t;
    b + (c - b) * t * t * (V::splat(3.) - V::splat(2.) * t) + t * w * (w * a - t * d)
}
#[inline]
fn v_horizontal([a, b, c, d]: [V; 4], t: V) -> V {
    let slope = |u: V, v: V| {
        let m = (u * v).simd_gt(V::ZERO);
        m.select(V::splat(2.) * u * v / m.select(u + v, V::ONE), V::ZERO)
    };
    v_cubic(slope(b - a, c - b), b, c, slope(c - b, d - c), t)
}
#[derive(Clone, Copy)]
struct Column {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
}
impl Column {
    #[inline]
    fn value(self, t: f64) -> f64 {
        cubic(self.a, self.b, self.c, self.d, t).max(0.)
    }
    #[inline]
    fn vector(self, t: V) -> V {
        v_cubic(
            V::splat(self.a),
            V::splat(self.b),
            V::splat(self.c),
            V::splat(self.d),
            t,
        )
        .max(V::ZERO)
    }
}
type Stencil = [[Column; 4]; 4];
impl Volume {
    /// Number of latitude, longitude and altitude samples supplied by the host.
    pub fn native_shape(&self) -> (usize, usize, usize) {
        (self.nlat, self.nlon, self.z.len())
    }
    pub fn heights_km(&self) -> &[f64] {
        &self.z
    }
    #[inline]
    fn interval(&self, h: f64) -> usize {
        self.z
            .partition_point(|x| *x < h)
            .clamp(1, self.z.len() - 1)
            - 1
    }
    #[inline]
    fn position(&self, p: Vec3) -> Point {
        let g = Geo::from_ecef(p);
        Point {
            x: (g.lon - self.lon0).rem_euclid(360.) / 360. * self.nlon as f64,
            y: ((g.lat - self.lat0) / self.dlat).clamp(0., (self.nlat - 1) as f64),
            h: p.norm() - EARTH,
        }
    }
    #[inline]
    fn indices(&self, p: Point) -> [[usize; 4]; 4] {
        let x = p.x as isize;
        let y = p.y as isize;
        let lon: [usize; 4] =
            std::array::from_fn(|k| (x + k as isize - 1).rem_euclid(self.nlon as isize) as usize);
        std::array::from_fn(|k| {
            let a = (y + k as isize - 1).clamp(0, self.nlat as isize - 1) as usize * self.nlon;
            lon.map(|j| (a + j) * self.z.len())
        })
    }
    #[inline]
    fn vertical(&self, k: usize, i: usize) -> Column {
        let j = k + i;
        let b = self.values[j];
        let c = self.values[j + 1];
        let len = self.z[i + 1] - self.z[i];
        let (a, d) = if !self.slopes.is_empty() {
            (self.slopes[j], self.slopes[j + 1])
        } else {
            let m = (c - b) / len;
            let a = if i == 0 {
                m
            } else {
                slope((b - self.values[j - 1]) / (self.z[i] - self.z[i - 1]), m)
            };
            let d = if i + 2 == self.z.len() {
                m
            } else {
                slope(
                    m,
                    (self.values[j + 2] - c) / (self.z[i + 2] - self.z[i + 1]),
                )
            };
            (a, d)
        };
        Column {
            a: a * len,
            b,
            c,
            d: d * len,
        }
    }
    /// Interpolate four adjacent profiles even for a single lookup or a
    /// derivative stencil crossing a cell boundary.
    #[inline]
    fn vertical_lanes(&self, offsets: [usize; 4], i: usize) -> [V; 4] {
        if self.slopes.is_empty() {
            let cols = offsets.map(|k| self.vertical(k, i));
            return V::transpose(cols.map(|c| V::from_array([c.a, c.b, c.c, c.d])));
        }
        let len = self.z[i + 1] - self.z[i];
        let get = |data: &[f64], j| V::from_array(offsets.map(|k| data[k + j]));
        [
            get(&self.slopes, i) * len,
            get(&self.values, i),
            get(&self.values, i + 1),
            get(&self.slopes, i + 1) * len,
        ]
    }
    #[inline]
    fn at(&self, p: Point, cols: &[[usize; 4]; 4], i: usize) -> f64 {
        let t = V::splat(p.fraction(&self.z, i));
        let rows = std::array::from_fn(|x| {
            let [a, b, c, d] = self.vertical_lanes(cols.map(|r| r[x]), i);
            v_cubic(a, b, c, d, t).max(V::ZERO)
        });
        horizontal(
            v_horizontal(rows, V::splat(p.x.fract())).to_array(),
            p.y.fract(),
        )
    }
    pub(super) fn lookup(&self, p: Vec3) -> f64 {
        if !p.finite() {
            return f64::NAN;
        }
        if self.nlon == 1 {
            return sample(&self.z, &self.values, p.norm() - EARTH);
        }
        let q = self.position(p);
        self.at(q, &self.indices(q), self.interval(q.h))
    }
    pub(super) fn column_at(&self, up: Vec3, heights: &[f64], out: &mut [f64]) {
        assert_eq!(heights.len(), out.len());
        if !up.finite() {
            out.fill(f64::NAN);
            return;
        }
        let mut q = self.position(up);
        let cols = self.indices(q);
        for (&h, value) in heights.iter().zip(out) {
            q.h = (up * (EARTH + h)).norm() - EARTH;
            *value = if !q.h.is_finite() {
                f64::NAN
            } else if self.nlon == 1 {
                sample(&self.z, &self.values, q.h)
            } else {
                self.at(q, &cols, self.interval(q.h))
            };
        }
    }
    pub(super) fn batch(&self, points: &[Vec3], out: &mut [f64]) {
        assert_eq!(points.len(), out.len());
        if points.len() < 3 || self.nlon == 1 || !points.iter().all(|p| p.finite()) {
            for (&p, value) in points.iter().zip(out) {
                *value = self.lookup(p)
            }
            return;
        }
        let q = self.position(points[0]);
        let i = self.interval(q.h);
        let cols = self.indices(q);
        let cell: Stencil = cols.map(|row| row.map(|k| self.vertical(k, i)));
        for (ps, dst) in points.chunks(4).zip(out.chunks_mut(4)) {
            let mut a = [q; 4];
            for (slot, &p) in a.iter_mut().zip(ps) {
                *slot = if p == points[0] { q } else { self.position(p) };
            }
            let same = |r: Point| {
                r.x as usize == q.x as usize
                    && r.y as usize == q.y as usize
                    && (r.h > self.z[i] || i == 0)
                    && (r.h <= self.z[i + 1] || i == self.z.len() - 2)
            };
            if dst.len() == 1 || !a.iter().all(|&r| same(r)) {
                for (d, r) in dst.iter_mut().zip(a) {
                    *d = if same(r) {
                        let t = r.fraction(&self.z, i);
                        horizontal(
                            cell.map(|row| horizontal(row.map(|v| v.value(t)), r.x.fract())),
                            r.y.fract(),
                        )
                    } else {
                        self.at(r, &self.indices(r), self.interval(r.h))
                    };
                }
                continue;
            }
            let t = V::from_array(a.map(|r| r.fraction(&self.z, i)));
            let x = V::from_array(a.map(|r| r.x.fract()));
            let y = V::from_array(a.map(|r| r.y.fract()));
            let result = v_horizontal(cell.map(|row| v_horizontal(row.map(|v| v.vector(t)), x)), y);
            dst.copy_from_slice(&result.to_array()[..dst.len()]);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    /// Baseline interpolation, independent of the accelerated stencil.
    fn reference(v: &Volume, p: Vec3) -> f64 {
        let q = v.position(p);
        let base_x = q.x.floor() as isize;
        let base_y = q.y.floor() as isize;
        let rows = std::array::from_fn(|j| {
            let a = (base_y + j as isize - 1).clamp(0, v.nlat as isize - 1) as usize;
            let vals = std::array::from_fn(|k| {
                let b = (base_x + k as isize - 1).rem_euclid(v.nlon as isize) as usize;
                let i = (a * v.nlon + b) * v.z.len();
                sample(&v.z, &v.values[i..i + v.z.len()], q.h)
            });
            horizontal(vals, q.x.fract())
        });
        horizontal(rows, q.y.fract())
    }
    #[test]
    fn exact_native_stencils_and_irregular_axes() {
        let calls = AtomicUsize::new(0);
        let z = vec![
            0., 55., 85., 95., 99.5, 102., 103.1, 135., 251.1, 400., 570., 1000.,
        ];
        let mut field = Volume::prepare(
            vec![Source::new(Provider::Other, "test native", 0)],
            z.clone(),
            (7, 11),
            DensityUnit::PerM3,
            |p, h, y| {
                calls.fetch_add(1, Ordering::Relaxed);
                for (&a, n) in h.iter().zip(y) {
                    *n = (0.7 + p.ecef(0.).unit().0 * 0.23 + p.ecef(0.).unit().1 * 0.44)
                        * (1.1 + (a / 41.).cos())
                        * 1e12;
                }
                Ok(Anchors::default())
            },
            &Control::default(),
        )
        .unwrap();
        assert_eq!(field.native_shape(), (7, 11, 12));
        assert_eq!(z, field.heights_km());
        assert_eq!(calls.load(Ordering::Relaxed), 77);
        for _ in 0..2 {
            for lat in [-90., -89.99, -13., 0., 33., 89.99, 90.] {
                for lon in [-180., -179.9999, 2., 179.9999] {
                    let pos = Geo::new(lat, lon);
                    for &height in &[0., 54.9999, 99.51, 100., 102., 178.56, 1000.] {
                        let p = pos.ecef(height);
                        let pts: Vec<_> = (0..31)
                            .map(|k| p + Vec3(k as f64 * 0.0003, 0.001, -0.002))
                            .collect();
                        let mut results = [0.; 31];
                        field.ne_batch(&pts, &mut results);
                        for (&r, &point) in results.iter().zip(&pts) {
                            assert_eq!(r, reference(&field, point));
                            assert_eq!(r, field.ne(point));
                        }
                    }
                }
            }
            field.slopes.clear();
        }
    }
}
