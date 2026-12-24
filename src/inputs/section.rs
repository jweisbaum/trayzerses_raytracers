//! Periodic great-circle grids with uniform vertical spacing. A stencil
//! can be reused for every height at one horizontal position.
use wide::f64x4 as V;

/// Blend adjacent quadratics with matching first and second derivatives
/// at grid nodes. The ray-tube solvers depend on this smoothness.
#[inline]
pub fn section_blend<T>(a: T, b: T, c: T, d: T, t: f64) -> T
where
    T: Copy
        + std::ops::Add<Output = T>
        + std::ops::Sub<Output = T>
        + std::ops::Mul<f64, Output = T>,
{
    let first = c - b;
    let left = first - (b - a);
    let right = (d - c) - first;
    let curvature = left + (right - left) * t * t * (3. - 2. * t);
    b + (first + curvature * (0.5 * (t - 1.))) * t
}

/// Four neighboring density profiles on a periodic great-circle section.
pub struct SectionStencil<'a> {
    columns: [&'a [f64]; 4],
    fraction: f64,
}
impl<'a> SectionStencil<'a> {
    /// `cell` is the left endpoint and `fraction` its fractional offset.
    /// Supply a nonempty grid of equal-length profiles with at least two levels.
    #[inline]
    pub fn new(columns: &'a [Vec<f64>], cell: usize, fraction: f64) -> Self {
        let n = columns.len();
        let i = cell % n;
        let next = |j| if j + 1 == n { 0 } else { j + 1 };
        let prev = if i == 0 { n - 1 } else { i - 1 };
        let columns = [prev, i, next(i), next(next(i))].map(|k| columns[k].as_slice());
        debug_assert!(columns
            .iter()
            .all(|c| c.len() == columns[0].len() && c.len() >= 2));
        Self { columns, fraction }
    }

    /// Height is expressed in grid intervals above the first level.
    #[inline]
    pub fn sample(&self, level: f64) -> f64 {
        let last = self.columns[0].len() - 1;
        let h = level.clamp(0., last as f64);
        let j = (h as usize).min(last - 1);
        let lo = j.saturating_sub(1);
        let hi = (j + 2).min(last);
        // Each lane interpolates one profile. Clamp undershoot only after
        // blending horizontally, as in the scalar section and device code.
        let [a, b, c, d] = V::transpose(
            self.columns
                .map(|v| V::from_array([v[lo], v[j], v[j + 1], v[hi]])),
        );
        let [w, x, y, z] = section_blend(a, b, c, d, h - j as f64).to_array();
        section_blend(w, x, y, z, self.fraction).max(0.)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_matches_scalar_at_wrap_edges_and_between_levels() {
        for n in [1, 2, 4, 9] {
            let columns: Vec<Vec<f64>> = (0..n)
                .map(|x| {
                    (0..11)
                        .map(|j| ((x * 19 + j * 13) as f64).sin().abs() * 1e11)
                        .collect()
                })
                .collect();
            for cell in 0..2 * n {
                for t in [0., 0.03, 0.7, 0.999999] {
                    let stencil = SectionStencil::new(&columns, cell, t);
                    for level in [-1., 0., 0.06, 2.91, 5., 9.12, 10., 11.] {
                        let h = f64::clamp(level, 0., 10.);
                        let j = (h as usize).min(9);
                        let at = |k: usize| {
                            let v = &columns[k % n];
                            section_blend(
                                v[j.saturating_sub(1)],
                                v[j],
                                v[j + 1],
                                v[(j + 2).min(10)],
                                h - j as f64,
                            )
                        };
                        let expected = section_blend(
                            at(cell + n - 1),
                            at(cell),
                            at(cell + 1),
                            at(cell + 2),
                            t,
                        )
                        .max(0.);
                        assert_eq!(stencil.sample(level).to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }
}
