//! Independent midpoint-column integrals for method F's initial angle scan.
//! The field, quadrature intervals and angle list are identical to the CPU's.
//! Uncertain turns return to f64 before any root or seed can be chosen.
use super::{Device, Kernel};

kernels! { []
    pub fn kernel(scene: &[f32], inputs: &[f32], output: &mut [f32]) {
        let offset = ABSOLUTE_POS * 5usize;
        if offset < inputs.len() {
            let out = ABSOLUTE_POS * 2usize;
            let p = inputs[offset];
            let hi = inputs[offset + 1usize];
            let lo = inputs[offset + 2usize];
            let begin = inputs[offset + 3usize] as usize;
            let end = inputs[offset + 4usize] as usize;
            let mut a = (scene[begin] - hi) + (scene[begin + 1usize] - lo);
            let mut root = a.max(0.0f32).sqrt();
            let mut distance = 0.0f32;
            let mut correction = 0.0f32;
            let mut turn = 0.0f32;
            let mut j = begin + 3usize;
            while j < end {
                if a <= 0.0f32 {
                    turn = -1.0f32;
                    break;
                }
                let b = (scene[j] - hi) + (scene[j + 1usize] - lo);
                let factor = 2.0f32 * p * scene[j + 2usize];
                if b <= 0.0f32 {
                    // The final interval ends at the simple root.
                    distance += factor * root / (a - b) - correction;
                    turn = ((j - begin) / 3usize) as f32;
                    break;
                }
                let next = b.sqrt();
                let term = factor / (root + next) - correction;
                let sum = distance + term;
                correction = (sum - distance) - term;
                distance = sum;
                a = b;
                root = next;
                j += 3usize;
            }
            output[out] = distance;
            output[out + 1usize] = turn;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Estimate {
    Escape,
    Half(f64),
    Replay,
}

// Splitting both invariants retains the small radial momentum when q and
// p² nearly agree. Store transformed interval widths after differencing in f64.
fn split(q: f64) -> [f32; 2] {
    let high = q as f32;
    [high, (q - high as f64) as f32]
}

pub(crate) type Query<'a> = (&'a [(f64, f64, f64)], &'a [f64]);
pub(crate) fn max_angles() -> usize {
    crate::BatchResources::current().device_rows(2048)
}

pub(crate) fn coarse(
    gpu: &Device,
    ctl: &crate::Control,
    queries: &[Query<'_>],
) -> Vec<Option<Vec<Estimate>>> {
    let mut output = vec![None; queries.len()];
    let mut first = 0;
    let limit = max_angles();
    while first < queries.len() && !ctl.cancelled() {
        let mut end = first;
        let mut count = 0;
        while end < queries.len() && queries[end].1.len() <= limit - count {
            count += queries[end].1.len();
            end += 1;
        }
        let dispatch = |jobs: &[Query<'_>], n: usize| {
            if !gpu.enabled(n) || ctl.cancelled() {
                return None;
            }
            integrate(jobs, |scene, inputs| {
                if ctl.cancelled() {
                    return None;
                }
                gpu.dispatch(Kernel::Fermat, scene, inputs, 2 * n, n)
            })
        };
        if end == first {
            // On a memory-constrained host a single column may need several
            // dispatches. Preserve the angle order and retry the whole column
            // on CPU if any one of the pieces fails.
            let (column, angles) = queries[first];
            output[first] =
                angles
                    .chunks(limit)
                    .try_fold(Vec::with_capacity(angles.len()), |mut acc, part| {
                        let mut rows = dispatch(&[(column, part)], part.len())?;
                        acc.append(rows.first_mut()?);
                        Some(acc)
                    });
            end += 1;
        } else if let Some(scans) = dispatch(&queries[first..end], count) {
            for (slot, scan) in output[first..end].iter_mut().zip(scans) {
                *slot = Some(scan)
            }
        }
        first = end;
    }
    output
}

fn integrate(
    queries: &[Query<'_>],
    run: impl FnOnce(&[f32], &[f32]) -> Option<Vec<f32>>,
) -> Option<Vec<Vec<Estimate>>> {
    let knots: usize = queries.iter().map(|(col, _)| col.len()).sum();
    let count: usize = queries.iter().map(|(_, angles)| angles.len()).sum();
    // Element offsets in the f32 argument record must be exactly representable.
    if knots > (1 << 24) / 3 {
        return None;
    }
    let mut scene = Vec::with_capacity(3 * knots);
    let mut minima = Vec::with_capacity(knots);
    let mut inputs = Vec::with_capacity(5 * count);
    let mut invariants = Vec::with_capacity(count);
    for &(column, angles) in queries {
        let n0 = column.first()?.2.sqrt();
        if !n0.is_finite() || n0 <= 0. || column.len() < 2 {
            return None;
        }
        let begin = scene.len() as f32;
        let mut last = column[0].1;
        let mut low = f64::INFINITY;
        for &(_, z, q) in column {
            let [hi, lo] = split(q);
            scene.extend([hi, lo, (z - last) as f32]);
            low = low.min(q);
            minima.push(low);
            last = z;
        }
        let end = scene.len() as f32;
        for &angle in angles {
            let p = angle.to_radians().cos() * n0;
            let [hi, lo] = split(p * p);
            inputs.extend([p as f32, hi, lo, begin, end]);
            invariants.push(p * p);
        }
    }
    if !scene.iter().all(|x| x.is_finite()) {
        return None;
    }
    let output = run(&scene, &inputs)?;
    if output.len() != 2 * count {
        return None;
    }
    // Checking prefix minima verifies the *first* accessible root in O(1)
    // per angle. Near a tangent or knot, classify and integrate on the CPU.
    const GUARD: f64 = 2e-6;
    let mut pairs = output.chunks_exact(2).zip(invariants);
    let mut minima = minima.as_slice();
    let mut scans = Vec::with_capacity(queries.len());
    for &(column, angles) in queries {
        let (prefix, rest) = minima.split_at(column.len());
        minima = rest;
        let low = prefix[column.len() - 1];
        let scan = pairs
            .by_ref()
            .take(angles.len())
            .map(|(pair, q)| {
                let d = pair[0] as f64;
                let turn = pair[1] as usize;
                if pair[1] == 0. && low - q > GUARD {
                    return Estimate::Escape;
                }
                if turn > 0
                    && turn < column.len()
                    && pair[1] == turn as f32
                    && prefix[turn - 1] - q > GUARD
                    && q - column[turn].2 > GUARD
                    && d.is_finite()
                    && d > 0.
                {
                    Estimate::Half(d)
                } else {
                    Estimate::Replay
                }
            })
            .collect();
        scans.push(scan);
    }
    Some(scans)
}

#[cfg(test)]
fn emulate(scene: &[f32], inputs: &[f32]) -> Option<Vec<f32>> {
    let mut out = vec![0.; 2 * (inputs.len() / 5)];
    for (args, pair) in inputs.chunks_exact(5).zip(out.chunks_exact_mut(2)) {
        host::kernel(scene, args, pair);
    }
    Some(out)
}

#[cfg(test)]
pub(crate) fn simulate(column: &[(f64, f64, f64)], angles: &[f64]) -> Vec<Estimate> {
    integrate(&[(column, angles)], emulate).unwrap().remove(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn first_turn_escape_and_ambiguous_knot() {
        let layer = [
            (0., 0., 1.),
            (100., 98., 0.75),
            (110., 108., 0.9),
            (300., 292., 0.5),
        ];
        let result = simulate(&layer, &[20., 30., 40., 60.]);
        assert!(matches!(result[0], Estimate::Half(_)));
        assert!(matches!(result[1], Estimate::Replay));
        assert!(matches!(result[2], Estimate::Half(_)));
        assert!(matches!(result[3], Estimate::Escape));
        // A later crossing cannot be accepted through an intervening layer.
        let bad = integrate(&[(&layer, &[20.])], |_, _| Some(vec![1., 3.])).unwrap();
        assert!(matches!(bad[0][0], Estimate::Replay));
    }

    #[test]
    fn packed_scans_use_local_turn_indices_and_independent_ceilings() {
        let a = [(0., 0., 1.), (100., 98., 0.9)];
        let b = [
            (0., 0., 1.),
            (100., 98., 0.8),
            (180., 175., 0.4),
            (300., 288., 0.1),
        ];
        let first = [15., 30.];
        let second = [28., 50., 75.];
        let scans = integrate(&[(&a, &first), (&b, &second), (&a, &second)], emulate).unwrap();
        assert_eq!(
            scans,
            [
                simulate(&a, &first),
                simulate(&b, &second),
                simulate(&a, &second)
            ]
        );
        assert!(matches!(scans[0][1], Estimate::Escape));
        assert!(matches!(scans[1][1], Estimate::Half(_)));
    }
}
