//! Per-engine GPU scene. Preserve the native latitude, longitude and
//! height knots. Geographic nodes store X and its vertical slope.
//! Great-circle sections store X directly and differentiate the interpolant.
use crate::{DensitySource, Engine, Geo, Geometry, Method, Vec3, Volume, EARTH};
use rayon::prelude::*;

const HEADER: usize = 16;
const STRIDE: usize = 2;
// A full 1° global grid with 143 height levels takes 71 MiB. Each
// backend also checks the actual adapter's binding and buffer limits.
const MAX_WORDS: usize = super::MAX_SCENE_BYTES / std::mem::size_of::<f32>();

fn size(ny: usize, nx: usize, nz: usize) -> Result<usize, String> {
    ny.checked_mul(nx)
        .and_then(|n| n.checked_mul(nz))
        .and_then(|n| n.checked_mul(STRIDE))
        .and_then(|n| n.checked_add(nz))
        .and_then(|n| n.checked_add(HEADER))
        .filter(|&n| n <= MAX_WORDS)
        .ok_or_else(|| "native density scene exceeds 192 MiB".into())
}

// Same monotone Hermite slope as the CPU vertical interpolant. There is
// no averaging across an extremum or a flat interval.
fn slope(left: f64, right: f64) -> f64 {
    if left * right <= 0. {
        0.
    } else {
        2. * left * right / (left + right)
    }
}

// The optional factor grid has its own header and knots immediately
// after the base grid. Only the base is normalized by carrier frequency.
fn append_grid(
    scene: &mut Vec<f32>,
    grid: &Volume,
    mhz: f64,
    factor: bool,
    thin: &mut Vec<(f64, f32)>,
) -> Result<(), String> {
    let (ny, nx, nz) = grid.native_shape();
    let words = size(ny, nx, nz)?;
    let offset = if factor { scene.len() } else { 0 };
    let end = offset
        .checked_add(words)
        .filter(|&n| n <= MAX_WORDS)
        .ok_or("combined density and correction grids exceed 192 MiB")?;
    let radial = nx == 1 && ny == 1;
    let z = grid.heights_km();
    let nodes = grid.nodes();
    if (!radial && (ny < 2 || nx < 2))
        || nz < 3
        || z.len() != nz
        || z[0] != 0.
        // The tracing ceiling may fall between knots. Keep the overlying
        // nodes so interpolation and slopes agree with the CPU there.
        || (z[nz - 1] as f32) < scene[3]
        || nodes.len() != (words - HEADER - nz) / STRIDE
    {
        return Err("invalid native density grid or ceiling".into());
    }
    // The byte cap bounds each dimension below 2²⁴, so integer counts
    // in the header are exactly representable.
    scene
        .try_reserve_exact(end - scene.len())
        .map_err(|_| "could not allocate GPU density scene")?;
    scene.resize(end, 0.);
    let norm = if factor {
        1.
    } else if scene[13] != 0. {
        mhz * mhz / crate::pharlap_like::KX
    } else {
        1.24e10 * mhz * mhz
    };
    let block = &mut scene[offset..];
    block[..3].copy_from_slice(&[nx as f32, ny as f32, nz as f32]);
    if !radial {
        block[10] = (grid.lon0 / 360.) as f32;
        block[11] = grid.lat0 as f32;
        block[12] = grid.dlat as f32;
    }
    for (k, &height) in z.iter().enumerate() {
        let h = height as f32;
        if !h.is_finite()
            || (k > 0
                && (h <= block[HEADER + k - 1]
                    || EARTH as f32 + h <= EARTH as f32 + block[HEADER + k - 1]))
        {
            return Err("native height knots cannot be distinguished in f32".into());
        }
        block[HEADER + k] = h;
    }
    // Keep the largest jump on each thin interval. A shared density grid
    // must not impose the first carrier's integration bound on every ray.
    let jumps: Vec<_> = (0..nz)
        .map(|_| std::sync::atomic::AtomicU64::new(0))
        .collect();
    let cap = block[HEADER + nz..]
        .par_chunks_mut(STRIDE * nz)
        .enumerate()
        .map(|(i, column)| {
            let base = i * nz;
            let mut prev = 0.;
            let mut step = 2_f64;
            for (k, out) in column.chunks_exact_mut(STRIDE).enumerate() {
                let ne = nodes[base + k];
                if !ne.is_finite() || ne < 0. {
                    return Err("missing electron density in native grid");
                }
                let dz = if k + 1 == nz {
                    prev
                } else {
                    let dh = z[k + 1] - z[k];
                    let delta = nodes[base + k + 1] - ne;
                    // Keep at least two steps across a thin, steep layer.
                    // Flat, closely spaced levels need no global step reduction.
                    if dh < 4. && !factor {
                        let bits = delta.abs().to_bits();
                        if bits > jumps[k].load(std::sync::atomic::Ordering::Relaxed) {
                            jumps[k].fetch_max(bits, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    if factor && dh < 4. && delta.abs() > 0.02 * norm {
                        step = step.min(0.5 * dh)
                    }
                    let next = delta / dh;
                    let value = if k == 0 { next } else { slope(prev, next) };
                    prev = next;
                    value
                };
                let values = [ne, dz].map(|q| (q / norm) as f32);
                if !values.iter().all(|v| v.is_finite()) {
                    return Err("non-finite density or derivative in GPU scene");
                }
                out.copy_from_slice(&values);
            }
            Ok(step)
        })
        .try_reduce(|| 2_f64, |a, b| Ok(a.min(b)))?;
    for (z, delta) in z.windows(2).zip(jumps) {
        let diff = f64::from_bits(delta.into_inner());
        if diff > 0. {
            thin.push((diff, (0.5 * (z[1] - z[0])) as f32));
        }
    }
    scene[5] = scene[5].min(cap as f32);
    Ok(())
}

// A zero row count with nonzero nz distinguishes a periodic section from
// a geographic grid. Pad only in height to match clamped CPU end stencils.
fn append_section(
    scene: &mut Vec<f32>,
    up: Vec3,
    along: Vec3,
    step_km: f64,
    columns: &[Vec<f64>],
    mhz: f64,
    thin: &mut Vec<(f64, f32)>,
) -> Result<(), String> {
    let nx = columns.len();
    let nz = columns.first().map_or(0, Vec::len);
    if scene[9] == 0.
        || nx < 4
        || nz < 4
        || !step_km.is_finite()
        || step_km < 0.02
        || step_km * ((nz - 1) as f64) < scene[3] as f64
        || !up.finite()
        || !along.finite()
        || (up.norm() - 1.).abs() > 1e-8
        || (along.norm() - 1.).abs() > 1e-8
        || up.dot(along).abs() > 1e-8
    {
        return Err("invalid GPU great-circle section".into());
    }
    let size = nx
        .checked_mul(nz + 2)
        .and_then(|v| v.checked_add(HEADER + 6))
        .filter(|&n| n <= MAX_WORDS)
        .ok_or("section exceeds GPU buffer limit")?;
    scene
        .try_reserve_exact(size - HEADER)
        .map_err(|_| "could not allocate GPU section")?;
    scene[0] = nx as f32;
    scene[2] = nz as f32;
    scene[10] = step_km.recip() as f32;
    scene.extend([up.0, up.1, up.2, along.0, along.1, along.2].map(|x| x as f32));
    scene.resize(size, 0.);
    let norm = if scene[13] == 1. {
        mhz * mhz / crate::pharlap_like::KX
    } else {
        1.24e10 * mhz * mhz
    };
    let cap = scene[HEADER + 6..]
        .par_chunks_mut(nz + 2)
        .zip(columns.par_iter())
        .map(|(out, column)| {
            if column.len() != nz {
                return Err("inconsistent GPU section heights");
            }
            let mut jump = 0_f64;
            for (i, &n) in column.iter().enumerate() {
                let x = (n / norm) as f32;
                if !x.is_finite() || n < 0. {
                    return Err("invalid GPU section density");
                }
                if i > 0 && step_km < 4. {
                    jump = jump.max((n - column[i - 1]).abs());
                }
                out[i + 1] = x;
            }
            out[0] = out[1];
            out[nz + 1] = out[nz];
            Ok(jump)
        })
        .try_reduce(|| 0_f64, |a, b| Ok(a.max(b)))?;
    if cap > 0. {
        thin.push((cap, (0.5 * step_km) as f32));
    }
    Ok(())
}

// ECEF vector triples with altitude planes outermost. A seven-word trailer
// makes the sampling and gradient kernels independent of the field extent.
fn append_magnetic(scene: &mut Vec<f32>, e: &Engine<'_>) -> Result<(), String> {
    let g = e.env.magnetic_grid();
    if !(4..=361).contains(&g.columns)
        || !(4..=181).contains(&g.rows)
        || g.levels < 4
        || g.west < -180
        || g.south < -90
        || g.west > 181 - g.columns as i32
        || g.south > 91 - g.rows as i32
        || !(g.spacing_km > 0. && (1. / g.spacing_km as f32).is_normal())
        || !(g.base_km as f32).is_finite()
    {
        return Err("invalid one-degree magnetic grid".into());
    }
    let plane = g.columns * g.rows;
    let start = scene.len();
    let words = (plane * 3)
        .checked_mul(g.levels)
        .filter(|&n| n <= MAX_WORDS.saturating_sub(start + 7))
        .ok_or("density and magnetic fields exceed 192 MiB")?;
    let factor = if e.settings.method == Method::K {
        crate::pharlap_like::KY
    } else {
        27_992.492_47
    } / scene[4] as f64;
    scene
        .try_reserve_exact(words + 7)
        .map_err(|_| "could not allocate field grid")?;
    scene[15] += 1.; // Bit 0 selects the magnetic table.
    scene.resize(start + words, 0.);
    scene[start..]
        .par_chunks_exact_mut(3)
        .enumerate()
        .try_for_each(|(i, v)| {
            let lat = g.south as f64 + ((i % plane) / g.columns) as f64;
            let lon = g.west as f64 + (i % g.columns) as f64;
            let p = Geo::new(lat, lon).ecef(g.base_km + g.spacing_km * (i / plane) as f64);
            let b = e.env.field(p) * factor;
            v.copy_from_slice(&[b.0 as f32, b.1 as f32, b.2 as f32]);
            if v.iter().all(|x| x.is_finite()) {
                Ok(())
            } else {
                Err("invalid magnetic field")
            }
        })?;
    scene.extend([
        g.west as f32,
        g.south as f32,
        g.base_km as f32,
        (1. / g.spacing_km) as f32,
        g.columns as f32,
        g.rows as f32,
        g.levels as f32,
    ]);
    Ok(())
}

pub(crate) struct Packed {
    pub(crate) words: Vec<f32>,
    thin: Vec<(f64, f32)>,
}
impl Packed {
    pub(crate) fn step(&self, mhz: f64) -> f32 {
        let threshold = 0.02
            * if self.words[13] != 0. {
                mhz * mhz / crate::pharlap_like::KX
            } else {
                1.24e10 * mhz * mhz
            };
        self.thin
            .iter()
            .filter(|(jump, _)| *jump > threshold)
            .fold(self.words[5], |cap, (_, dz)| cap.min(*dz))
    }
}

#[cfg(test)]
pub(super) fn pack(e: &Engine<'_>) -> Result<Vec<f32>, String> {
    let mut field = prepare(e)?;
    field.words[5] = field.step(e.settings.mhz);
    if field.words[5] < 0.01 {
        return Err("native layer needs a sub-10 m GPU step".into());
    }
    Ok(field.words)
}

pub(super) fn magnetic(e: &Engine<'_>) -> bool {
    let s = &e.settings;
    s.method.magnetic_pilots()
        || matches!(s.method, Method::D | Method::I)
        || (s.method == Method::K
            && s.geometry == Geometry::Volume
            && e.k_mode != Some(crate::Mode::Scalar))
}

pub(super) fn prepare(e: &Engine<'_>) -> Result<Packed, String> {
    let s = &e.settings;
    let magnetic = magnetic(e);
    let mut thin = Vec::new();
    // Store X and Y at a reference carrier. Jobs convert them to their
    // actual carrier in the shader. A fixed reference even for single rays
    // makes interpolation and turning decisions independent of batch size.
    let mhz = 10.;
    if magnetic && !e.env.uses_default_dipole() && !e.env.allow_field_table() {
        return Err("magnetic field does not support GPU sampling".into());
    }
    let source = e
        .env
        .device_density()
        .ok_or("GPU requires a native density field with empirical absorption")?;
    let mut scene = vec![0.; HEADER];
    let m = Geo::new(80., -72.).ecef(0.) / EARTH;
    scene[3] = e.env.top_km() as f32;
    scene[4] = mhz as f32;
    scene[5] = s.step_km.min(2.) as f32;
    scene[6..9].copy_from_slice(&[m.0 as f32, m.1 as f32, m.2 as f32]);
    scene[9] = if s.geometry == Geometry::Volume {
        0.
    } else {
        1.
    };
    if !scene[3..6].iter().all(|f| f.is_normal() && *f > 0.) {
        return Err("invalid ceiling, frequency or step for GPU".into());
    }
    if s.method == Method::K {
        // K needs a separate plasma normalization and radial Q in sections.
        scene[13] = if s.geometry == Geometry::Volume {
            2.
        } else {
            1.
        };
        scene[14] = (crate::pharlap_like::KY * 3.1e-5) as f32;
    }
    match source {
        DensitySource::Grid(grid) => append_grid(&mut scene, grid, mhz, false, &mut thin)?,
        DensitySource::ScaledGrid { base, factors } => {
            scene[15] = 2.; // Bit 1 selects a second, dimensionless grid.
            append_grid(&mut scene, base, mhz, false, &mut thin)?;
            append_grid(&mut scene, factors, mhz, true, &mut thin)?;
        }
        DensitySource::Section {
            up,
            along,
            step_km,
            columns,
        } => {
            if s.geometry != Geometry::Section {
                return Err("a great-circle density profile requires section geometry".into());
            }
            append_section(&mut scene, up, along, step_km, columns, mhz, &mut thin)?;
        }
        DensitySource::Chapman(c) => {
            let norm = if s.method == Method::K {
                1.24e10 * crate::pharlap_like::KX
            } else {
                1.
            };
            scene[10] = (norm * (c.fo_mhz / mhz).powi(2)) as f32;
            scene[11] = c.hm_km as f32;
            scene[12] = c.scale_km as f32;
            if c.fo_mhz < 0.
                || !scene[10].is_finite()
                || !scene[11..13].iter().all(|f| f.is_normal() && *f > 0.)
            {
                return Err("invalid Chapman layer for GPU".into());
            }
            scene[5] = scene[5].min(0.5 * scene[12]);
        }
    }
    if magnetic && !e.env.uses_default_dipole() {
        let mut timer = super::Timer::start();
        append_magnetic(&mut scene, e)?;
        timer.mark("magnetic_field");
    }
    if scene[5] < 0.01 {
        return Err("native layer needs a sub-10 m GPU step".into());
    }
    Ok(Packed { words: scene, thin })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Anchors, Chapman, Control, DensityUnit, Medium, Provider, Settings, Source};

    const NORM: f64 = 1.24e10 * 100.;
    fn source() -> Source {
        Source::new(Provider::Other, "native GPU fixture", 0)
    }
    fn build(env: &dyn Medium, method: Method) -> Result<Vec<f32>, String> {
        let s = Settings {
            mhz: 10.,
            method,
            geometry: Geometry::Volume,
            ..Default::default()
        };
        pack(&Engine::new(env, s).unwrap())
    }

    #[test]
    fn chapman_layout_and_constrained_geometry() {
        let m = Chapman::default();
        let scene = build(&m, Method::D).unwrap();
        assert_eq!(scene.len(), HEADER);
        assert_eq!(&scene[..6], &[0., 0., 0., 1000., 10., 2.]);
        assert_eq!(&scene[9..], &[0., 0.64, 300., 45., 0., 0., 0.]);
        let axis = Geo::new(80., -72.).ecef(0.) / EARTH;
        assert_eq!(&scene[6..9], &[axis.0 as f32, axis.1 as f32, axis.2 as f32]);
        let settings = Settings {
            step_km: 0.75,
            geometry: Geometry::Sweep,
            ..Default::default()
        };
        let section = pack(&Engine::new(&m, settings).unwrap()).unwrap();
        assert_eq!(section[5], 0.75);
        assert_eq!(section[9], 1.);
    }

    #[test]
    fn radial_nonuniform_knots_and_monotone_slopes() {
        let v = Volume::column(
            source(),
            vec![0., 100., 101., 301.],
            vec![0., 0.25 * NORM, 0.5 * NORM, 0.],
            DensityUnit::PerM3,
            Anchors::default(),
        )
        .unwrap();
        let p = build(&v, Method::C).unwrap();
        assert_eq!(&p[..6], &[1., 1., 4., 301., 10., 0.5]);
        assert_eq!(&p[16..20], &[0., 100., 101., 301.]);
        let middle = 2. * 0.0025 * 0.25 / (0.0025 + 0.25);
        assert_eq!(
            &p[20..],
            &[0., 0.0025, 0.25, middle as f32, 0.5, 0., 0., -0.0025]
        );
    }

    #[test]
    fn geographic_order_and_finite_poles() {
        let field = Volume::prepare(
            vec![source()],
            vec![0., 100., 500.],
            (5, 8),
            DensityUnit::PerM3,
            |site, _, col| {
                let r = site.ecef(0.) / EARTH;
                col.fill(NORM * (0.5 + 0.1 * r.1 + 0.2 * r.2));
                Ok(Anchors::default())
            },
            &Control::default(),
        )
        .unwrap();
        let p = build(&field, Method::C).unwrap();
        assert_eq!(&p[..4], &[8., 5., 3., 500.]);
        assert!(p.iter().all(|x| x.is_finite()));
        for (i, &ne) in field.nodes().iter().enumerate() {
            assert_eq!(p[19 + STRIDE * i], (ne / NORM) as f32);
        }
    }

    #[test]
    fn refuses_unrepresentable_or_unsupported_inputs() {
        assert!(size(181, 360, 143).is_ok());
        assert!(size(1024, 1024, 12).is_ok());
        assert!(size(1024, 1024, 25).is_err());
        assert!(size(usize::MAX, 2, 4).is_err());
        let z = vec![0., 100., 100. + 1e-10, 500.];
        let v = Volume::column(
            source(),
            z,
            vec![0.; 4],
            DensityUnit::PerM3,
            Anchors::default(),
        )
        .unwrap();
        assert!(build(&v, Method::C).is_err());
        let bad = Chapman {
            fo_mhz: f64::NAN,
            ..Default::default()
        };
        assert!(build(&bad, Method::C).is_err());
        struct NoSource;
        impl Medium for NoSource {
            fn ne(&self, _: crate::Vec3) -> f64 {
                0.
            }
        }
        assert!(build(&NoSource, Method::C).is_err());
        struct CustomField;
        impl Medium for CustomField {
            fn ne(&self, p: crate::Vec3) -> f64 {
                Chapman::default().ne(p)
            }
            fn device_density(&self) -> Option<DensitySource<'_>> {
                Some(DensitySource::Chapman(Chapman::default()))
            }
            fn field(&self, _: crate::Vec3) -> crate::Vec3 {
                crate::Vec3::default()
            }
        }
        assert!(build(&CustomField, Method::C).is_ok());
        for method in [Method::D, Method::I, Method::K] {
            assert!(build(&CustomField, method).is_err());
        }
    }
}
