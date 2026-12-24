//! Face-to-face ray march on a conforming local gnomonic mesh. Cube
//! permutations split each prism consistently, including on chart diagonals.
//! Keep only the vertices of the current simplex.
use super::*;

#[derive(Clone, Copy)]
struct Cell {
    base: [i32; 3],
    axes: [usize; 3],
}
impl Cell {
    fn across(&mut self, dim: usize, face: usize) {
        if face == 0 {
            self.base[self.axes[0]] += 1;
            self.axes[..dim].rotate_left(1);
        } else if face == dim {
            self.base[self.axes[dim - 1]] -= 1;
            self.axes[..dim].rotate_right(1);
        } else {
            self.axes.swap(face, face - 1)
        }
    }
}
struct Chart {
    up: Vec3,
    along: Vec3,
    across: Vec3,
    dim: usize,
    width: f64,
    depth: f64,
    n0: i32,
    n1: i32,
}
impl Chart {
    fn height(&self, k: i32) -> f64 {
        let m = k.clamp(self.n0, self.n1) - self.n0;
        self.depth * ((k - m) as f64 + 0.25 * m as f64)
    }
    fn vertex(&self, i: [i32; 3]) -> Vec3 {
        let east = self.width * (i[0] as f64 - 0.37);
        let north = if self.dim == 3 {
            self.width * (i[2] as f64 - 0.63)
        } else {
            0.
        };
        (self.up * EARTH + self.along * east + self.across * north).unit()
            * (EARTH + self.height(i[1]))
    }
    fn simplex(&self, cell: Cell) -> Simplex {
        let mut v = [Vec3::default(); 4];
        let mut idx = cell.base;
        v[0] = self.vertex(idx);
        for i in 0..self.dim {
            idx[cell.axes[i]] += 1;
            v[i + 1] = self.vertex(idx);
        }
        self.frame(v)
    }
    fn frame(&self, v: [Vec3; 4]) -> Simplex {
        let a = v[1] - v[0];
        let b = v[2] - v[0];
        let c = if self.dim == 3 {
            v[3] - v[0]
        } else {
            self.across
        };
        let bc = b.cross(c);
        let vol = a.dot(bc);
        let mut g = [Vec3::default(); 4];
        g[1] = bc / vol;
        g[2] = c.cross(a) / vol;
        if self.dim == 3 {
            g[3] = a.cross(b) / vol
        }
        g[0] = -g[1] - g[2] - g[3];
        Simplex { v, g }
    }
    // A conforming neighbour has exactly one new vertex. A face crossing
    // shifts the ordered vertex sequence only for the two outer faces.
    fn advance(&self, cell: &mut Cell, face: usize, v: &mut [Vec3; 4], n: &mut [f64; 4]) -> usize {
        cell.across(self.dim, face);
        let slot = if face == 0 {
            v[..=self.dim].rotate_left(1);
            n[..=self.dim].rotate_left(1);
            self.dim
        } else if face == self.dim {
            v[..=self.dim].rotate_right(1);
            n[..=self.dim].rotate_right(1);
            0
        } else {
            face
        };
        let mut idx = cell.base;
        for &axis in &cell.axes[..slot] {
            idx[axis] += 1
        }
        v[slot] = self.vertex(idx);
        slot
    }
    fn first(&self, x: Vec3) -> Option<(Cell, Simplex)> {
        let h = x.norm() - EARTH;
        let mut k = (h / self.depth).floor() as i32;
        if k >= self.n0 {
            k = self.n0 + ((h / self.depth - self.n0 as f64) * 4.).floor() as i32;
            if k >= self.n1 {
                k = self.n1 + ((h - self.height(self.n1)) / self.depth).floor() as i32;
            }
        }
        for height in k..=k + 1 {
            for axes in [
                [0, 1, 2],
                [1, 0, 2],
                [2, 1, 0],
                [2, 0, 1],
                [0, 2, 1],
                [1, 2, 0],
            ] {
                if self.dim == 2 && axes[2] != 2 {
                    break;
                }
                let c = Cell {
                    base: [0, height, 0],
                    axes,
                };
                let t = self.simplex(c);
                if (0..=self.dim).all(|i| t.beta(i, x) >= -1e-10) {
                    return Some((c, t));
                }
            }
        }
        None
    }
}

struct Simplex {
    v: [Vec3; 4], // vertices
    g: [Vec3; 4], // barycentric gradients
}
impl Simplex {
    fn beta(&self, i: usize, x: Vec3) -> f64 {
        self.g[i].dot(x - self.v[0]) + if i == 0 { 1. } else { 0. }
    }
}

/// Earliest outward crossing of a + b s + c s² = 0. An inward
/// re-entry on a face can still leave through that same face later.
fn outward(a: f64, b: f64, c: f64) -> f64 {
    if a <= 1e-10 && (b < -1e-11 || (b.abs() < 1e-11 && c < 0.)) {
        return 0.;
    }
    let a = a.max(0.);
    let disc = b * b - 4. * a * c;
    if disc <= 0. {
        return f64::INFINITY;
    }
    if b < 0. {
        2. * a / (disc.sqrt() - b)
    } else if c < 0. {
        (-b - disc.sqrt()) / (2. * c)
    } else {
        f64::INFINITY
    }
}

pub(super) fn trace(c: &Context<'_>, x: Vec3, d: Vec3) -> ResultLeg {
    let mut l = initial(c, x, d);
    let up = x.unit();
    let along = tangent(up, d);
    let width = c.settings.step_km.clamp(1., 30.);
    let depth = (width / 10.).clamp(0.1, 2.);
    let chart = Chart {
        up,
        along,
        across: up.cross(along).unit(),
        dim: if c.settings.geometry == Geometry::Volume {
            3
        } else {
            2
        },
        width,
        depth,
        n0: (84. / depth) as i32,
        n1: (84. / depth) as i32 + (248. / depth) as i32,
    };
    let (mut cell, mut t) = chart.first(x).ok_or(Stop::Numerical)?;
    let mut cached = [0.; 4];
    let top = EARTH + c.env.top_km();
    let probe = |v: Vec3| v.unit() * v.norm().clamp(EARTH, top);
    let pts = t.v.map(|v| if v == Vec3::default() { v } else { probe(v) });
    c.env
        .ne_batch(&pts[..=chart.dim], &mut cached[..=chart.dim]);
    let mut n2 = 0.;
    for (i, n) in cached.iter_mut().enumerate().take(chart.dim + 1) {
        *n = from_density(c, *n)?;
        n2 += t.beta(i, x) * *n;
    }
    if n2 <= 0. {
        return Err(Stop::Numerical);
    }
    let mut p = d * n2.sqrt();
    let mut ties = 0;
    loop {
        if c.control.cancelled() {
            return Err(Stop::Cancelled);
        }
        if l.end.dot(up) < 0.45 * l.end.norm() {
            return Err(Stop::Numerical);
        }
        let mut grad = Vec3::default();
        for (g, n) in t.g.iter().zip(cached).take(chart.dim + 1) {
            grad = grad + *g * n
        }
        let mut exit = f64::INFINITY;
        let mut which = 0;
        for i in 0..=chart.dim {
            let a = t.beta(i, l.end);
            if a < -1e-7 {
                return Err(Stop::Numerical);
            }
            let s = outward(a, t.g[i].dot(p), t.g[i].dot(grad) * 0.25);
            if s < exit {
                which = i;
                exit = s
            }
        }
        if !exit.is_finite() || exit > 10000. {
            return Err(Stop::Numerical);
        }
        if exit > 1e-9 {
            let pos = l.end;
            let arc = |s: f64| (pos + (p + grad * (s * 0.25)) * s, p + grad * (s * 0.5), 1.);
            let endpoint = arc(exit);
            if append(c, &mut l, exit, endpoint, arc)? {
                return Ok(l);
            }
            p = endpoint.1;
            ties = 0;
        } else {
            ties += 1;
            if ties > 8 {
                return Err(Stop::Numerical);
            }
        }
        let slot = chart.advance(&mut cell, which, &mut t.v, &mut cached);
        cached[slot] = index(c, probe(t.v[slot]))?;
        t = chart.frame(t.v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn face_quadratic() {
        assert_eq!(outward(2., -1., 0.), 2.);
        assert_eq!(outward(0., 1., -0.5), 2.);
        assert_eq!(outward(0., -1., 0.), 0.);
        assert!(outward(1., -2., 1.).is_infinite());
        assert!((outward(4., -4., 0.75) - 4. / 3.).abs() < 1e-12);
    }

    #[test]
    fn face_cache_matches_rebuilt_simplex() {
        for dim in [2, 3] {
            let chart = Chart {
                up: Vec3(1., 0., 0.),
                along: Vec3(0., 1., 0.),
                across: Vec3(0., 0., 1.),
                width: 20.,
                depth: 2.,
                dim,
                n0: 42,
                n1: 166,
            };
            let mut cell = Cell {
                base: [71, 158, 28],
                axes: [0, 1, 2],
            };
            let mut v = chart.simplex(cell).v;
            let value = |p: Vec3| p.0 + 2. * p.1 - 4. * p.2;
            let mut n = v.map(value);
            let mut state = 42_u32;
            for _ in 0..512 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let face = (state as usize >> 8) % (dim + 1);
                let slot = chart.advance(&mut cell, face, &mut v, &mut n);
                n[slot] = value(v[slot]);
                let ref_v = chart.simplex(cell).v;
                assert_eq!(v, ref_v);
                assert_eq!(n, ref_v.map(value));
            }
        }
    }
}
