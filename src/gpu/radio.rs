//! Postprocess one-watt transfer levels without recomputing propagation.
use crate::{Cell, Control, Direction, Engine, Error, Raster, Reading, Service, Stage};
use rayon::prelude::*;

const STRIDE: usize = 7;

// The host precomputes frequency- and service-dependent log terms once.
// Gaussian CDF via Abramowitz & Stegun 26.2.17. Calculate the small tail
// directly to avoid subtracting two nearly equal numbers below threshold.
kernels! { []
    pub fn kernel(scene: &[f32], inputs: &[f32], output: &mut [f32]) {
        if ABSOLUTE_POS < inputs.len() {
            let i = ABSOLUTE_POS;
            let j = i * 7usize;
            let signal = inputs[i] + scene[0usize];
            // A geographic batch may append one receiver floor per input.
            let mut floor = scene[1usize];
            if scene.len() > 5usize {
                floor = scene[5usize + i];
            }
            let snr = signal - floor;
            let margin = snr - scene[2usize];
            let sigma = scene[3usize];
            let excess = signal + scene[4usize];
            let exponent = (scene[2usize] + floor - inputs[i]) * 0.23025851f32;
            let mut chance = 0.0f32;
            if margin >= 0.0f32 {
                chance = 1.0f32;
            }
            if sigma > 0.0f32 {
                let z = (margin.abs() / sigma).min(10.0f32);
                let t = 1.0f32 / (1.0f32 + 0.2316419f32 * z);
                let p = 0.31938153f32
                    + t * (-0.35656378f32 + t * (1.781478f32 + t * (-1.821256f32 + t * 1.3302744f32)));
                let tail = 0.39894228f32 * (-0.5f32 * z * z).exp() * t * p;
                chance = tail;
                if margin >= 0.0f32 {
                    chance = 1.0f32 - tail;
                }
            }
            output[j] = signal;
            output[j + 1usize] = snr;
            output[j + 2usize] = margin;
            output[j + 3usize] = exponent.max(-80.0f32).min(80.0f32).exp();
            output[j + 4usize] = chance.max(0.0f32).min(1.0f32);
            output[j + 5usize] = (9.0f32 + excess / 6.0f32).max(0.0f32).min(9.0f32);
            output[j + 6usize] = excess.max(0.0f32);
        }
    }
}

// Flattening every raster into a second f64 array would penalize CPU jobs
// and duplicate the support mask. Keep both APIs on the same indexed path.
trait Transfer: Sync {
    type Output: Send;
    fn level(&self) -> Option<f64>;
    fn local_noise(&self) -> Option<f64> {
        None
    }
    fn apply(&self, f: impl FnOnce(f64) -> Reading) -> Self::Output;
}
impl Transfer for (f64, f64) {
    type Output = Reading;
    fn level(&self) -> Option<f64> {
        Some(self.0)
    }
    fn local_noise(&self) -> Option<f64> {
        Some(self.1)
    }
    fn apply(&self, f: impl FnOnce(f64) -> Reading) -> Reading {
        f(self.0)
    }
}
impl Transfer for f64 {
    type Output = Reading;
    fn level(&self) -> Option<f64> {
        Some(*self)
    }
    fn apply(&self, f: impl FnOnce(f64) -> Reading) -> Reading {
        f(*self)
    }
}
impl Transfer for Option<Cell> {
    type Output = Option<Reading>;
    fn level(&self) -> Option<f64> {
        self.as_ref().map(|cell| cell.one_watt_dbm)
    }
    fn apply(&self, f: impl FnOnce(f64) -> Reading) -> Option<Reading> {
        self.level().map(f)
    }
}

fn constants(service: &Service, mhz: f64, noise: Option<f64>) -> Option<[f32; 5]> {
    // Finite GPU placeholder for the zero-power case. Required watts still
    // depend on the transfer, while the received level is exactly -infinity.
    let power = if service.watts > 0. {
        10. * service.watts.log10()
    } else {
        0.
    };
    let floor =
        -174. + 10. * service.bandwidth_hz.log10() + noise.unwrap_or(service.noise_figure_db);
    let scene = [
        power as f32,
        floor as f32,
        service.required_snr_db as f32,
        service.sigma_db as f32,
        if mhz <= 30. { 73. } else { 93. },
    ];
    if scene.iter().any(|x| x.abs() > 1000.) || (service.sigma_db > 0. && service.sigma_db < 1.) {
        return None;
    }
    Some(scene)
}

fn decode(y: &[f32], powered: bool) -> Option<Reading> {
    // Reevaluate close decisions and the tails of f32 power range with
    // Service::reading. No finite surrogate for a closed path is reported.
    if y.iter().any(|v| !v.is_finite())
        || y[3] < 1e-34
        || y[3] > 1e34
        || !(0.0..=1.).contains(&y[4])
        || y[2].abs() < 0.001
    {
        return None;
    }
    let level = |x: f32| if powered { x as f64 } else { f64::NEG_INFINITY };
    let metric = |x: f32| if powered { x as f64 } else { 0. };
    Some(Reading {
        dbm: level(y[0]),
        snr_db: level(y[1]),
        margin_db: level(y[2]),
        required_w: y[3] as f64,
        reliability: metric(y[4]),
        receivable: powered && y[2] >= 0.,
        s_units: metric(y[5]),
        over_s9_db: metric(y[6]),
    })
}

impl Engine<'_> {
    /// Convert one-watt transfer levels (dBm) to readings at this engine's
    /// frequency. Noise and bandwidth have the same meaning as in
    /// Service::reading. A negative infinite transfer is a closed path.
    pub fn readings(
        &self,
        service: &Service,
        dbm_per_watt: &[f64],
        override_noise: Option<f64>,
        ctl: &Control,
    ) -> Result<Vec<Reading>, Error> {
        self.score_levels(service, dbm_per_watt, override_noise, None, ctl)
    }

    /// Score (one-watt dBm, receiver noise figure in dB) pairs in input
    /// order. Each noise figure overrides the service default for that link.
    pub fn readings_with_noise(
        &self,
        service: &Service,
        links: &[(f64, f64)],
        ctl: &Control,
    ) -> Result<Vec<Reading>, Error> {
        self.score_levels(service, links, None, None, ctl)
    }

    /// Recompute supported cells in the existing raster order. The
    /// frequency, direction, geometry and antenna patterns must be unchanged.
    /// Rebuild the raster to change orientation, terrain or endpoint gains.
    /// Pass the local receiver noise as override_noise for an inbound map.
    /// An explicit override applies uniformly. Without it, a remote receiver
    /// contributes its noise figure only within 2 km on outbound maps.
    pub fn score_raster(
        &self,
        raster: &Raster,
        service: &Service,
        override_noise: Option<f64>,
        ctl: &Control,
    ) -> Result<Vec<Option<Reading>>, Error> {
        if raster.mhz != self.settings.mhz
            || raster.inbound != (service.direction == Direction::Inbound)
            || raster.grid.columns == 0
            || raster.grid.ranges == 0
            || raster.grid.columns.checked_mul(raster.grid.ranges) != Some(raster.cells.len())
        {
            return Err(Error::Invalid("raster dimensions, frequency or direction"));
        }
        self.score_levels(service, &raster.cells, override_noise, Some(raster), ctl)
    }

    fn score_levels<T: Transfer>(
        &self,
        service: &Service,
        levels: &[T],
        noise: Option<f64>,
        raster: Option<&Raster>,
        ctl: &Control,
    ) -> Result<Vec<T::Output>, Error> {
        let mhz = self.settings.mhz;
        service.validate(mhz)?;
        if noise.is_some_and(|x| !x.is_finite()) {
            return Err(Error::Invalid("receiver noise figure"));
        }
        let total = levels.len();
        ctl.report(Stage::Raster, 0, total);
        let check = |done| {
            if ctl.cancelled() {
                ctl.report(Stage::Cancelled, done, total);
                Err(Error::Cancelled)
            } else {
                Ok(())
            }
        };
        check(0)?;
        // Localized remote noise needs geodesic distance tests. Retain the
        // exact CPU policy used in deposition for this uncommon case.
        let remote = raster
            .filter(|r| !r.inbound && noise.is_none())
            .and_then(|r| {
                let station = service.remote.as_ref()?;
                Some((r, station.at, station.noise_figure_db?))
            });
        let scene = constants(service, mhz, noise).filter(|_| remote.is_none());
        let mut results = Vec::new();
        results
            .try_reserve_exact(total)
            .map_err(|_| Error::Budget)?;
        for chunk in levels.chunks(crate::BatchResources::current().radio_rows()) {
            let base = results.len();
            check(base)?;
            if chunk
                .iter()
                .any(|x| x.local_noise().is_some_and(|v| !v.is_finite()))
            {
                return Err(Error::Invalid("receiver noise figure"));
            }
            if chunk
                .iter()
                .any(|x| x.level().is_some_and(|d| d.is_nan() || d == f64::INFINITY))
            {
                return Err(Error::Invalid("one-watt transfer"));
            }
            let n = chunk.len();
            let gpu = scene
                .as_ref()
                .filter(|_| self.gpu.enabled(n))
                .and_then(|s| {
                    let mut constants = s.to_vec();
                    if chunk[0].local_noise().is_some() {
                        let thermal = -174. + 10. * service.bandwidth_hz.log10();
                        constants.reserve(n);
                        for x in chunk {
                            let floor = thermal + x.local_noise()?;
                            if floor.abs() > 1000. {
                                return None;
                            }
                            constants.push(floor as f32);
                        }
                    }
                    let input: Vec<f32> = chunk
                        .iter()
                        .map(|x| x.level().unwrap_or(0.).clamp(-4096., 4096.) as f32)
                        .collect();
                    self.gpu
                        .dispatch(super::Kernel::Radio, &constants, &input, STRIDE * n, n)
                        .filter(|v| v.len() == STRIDE * n)
                });
            check(base)?;
            // A missing dispatch is a backend failure. The exact checks
            // below for close decisions and f32 tails remain mandatory.
            if self.gpu.strict() && gpu.is_none() {
                return Err(Error::GpuRequired);
            }
            results.par_extend(chunk.par_iter().enumerate().map(|(i, x)| {
                x.apply(|dbm| {
                    if let Some(v) = &gpu {
                        if dbm.abs() <= 4096. {
                            let j = STRIDE * i;
                            if let Some(reading) = decode(&v[j..j + STRIDE], service.watts > 0.) {
                                return reading;
                            }
                        }
                    }
                    use std::sync::atomic::Ordering::Relaxed;
                    if !self.gpu.cpu_scoring.load(Relaxed) {
                        self.gpu.cpu_scoring.store(true, Relaxed);
                    }
                    let figure = if let Some((r, at, local)) = remote {
                        let j = base + i;
                        let p = r.grid.point(r.origin, j / r.grid.ranges, j % r.grid.ranges);
                        (at.distance(p) <= 2.).then_some(local)
                    } else {
                        noise
                    };
                    service.reading(dbm, mhz, x.local_noise().or(figure))
                })
            }));
            ctl.report(Stage::Raster, results.len(), total);
        }
        check(total)?;
        ctl.report(Stage::Complete, total, total);
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Backend, Chapman, Geo, Grid, Launch, Settings, Station};

    fn compare(a: Reading, b: Reading) {
        for (got, want) in [
            (a.dbm, b.dbm),
            (a.snr_db, b.snr_db),
            (a.margin_db, b.margin_db),
            (a.s_units, b.s_units),
            (a.over_s9_db, b.over_s9_db),
        ] {
            assert!(
                got == want || (got - want).abs() < 0.0001,
                "{got} vs {want}"
            );
        }
        assert!(
            a.required_w == b.required_w || (a.required_w / b.required_w - 1.).abs() < 2e-5,
            "{a:?} vs {b:?}"
        );
        assert!(
            (a.reliability - b.reliability).abs() < 5e-6,
            "{a:?} vs {b:?}"
        );
        assert_eq!(a.receivable, b.receivable);
    }

    fn endpoints(backend: Backend) {
        let m = Chapman::default();
        for mhz in [30., 70.] {
            let engine = Engine::new(
                &m,
                Settings {
                    mhz,
                    ..Default::default()
                },
            )
            .unwrap()
            .with_acceleration(backend)
            .with_gpu_threshold(1);
            for watts in [0., 1., 1500.] {
                for sigma_db in [0., 8.] {
                    let service = Service {
                        watts,
                        sigma_db,
                        ..Default::default()
                    };
                    let noise = Some(23.);
                    let limit =
                        -174. + 10. * service.bandwidth_hz.log10() + 23. + service.required_snr_db;
                    let mut levels: Vec<_> = (0..257).map(|i| i as f64 - 240.).collect();
                    levels.extend([limit, limit - 1e-8, limit + 1e-8, f64::NEG_INFINITY, -900.]);
                    let scores = engine
                        .readings(&service, &levels, noise, &Control::default())
                        .unwrap();
                    assert_eq!(scores.len(), levels.len());
                    for (r, d) in scores.into_iter().zip(levels) {
                        compare(r, service.reading(d, mhz, noise))
                    }
                }
            }
            let stats = engine.acceleration_stats();
            match backend {
                Backend::Cpu => assert_eq!(stats.wgpu_batches + stats.cubecl_batches, 0),
                Backend::Wgpu => assert_eq!(stats.wgpu_batches, 6),
                Backend::CubeCl => assert_eq!(stats.cubecl_batches, 6),
                _ => {}
            }
        }
    }

    #[test]
    fn cpu_radio_endpoints() {
        endpoints(Backend::Cpu)
    }

    #[test]
    fn host_radio_kernel_matches_double_precision() {
        for mhz in [14., 30., 70.] {
            for watts in [0., 1., 1500.] {
                for sigma_db in [0., 1., 8.] {
                    let service = Service {
                        watts,
                        sigma_db,
                        ..Default::default()
                    };
                    let scene = constants(&service, mhz, None).unwrap();
                    for step in 0..=1000 {
                        let d = -240.2 + step as f64 / 4.;
                        let mut y = [0.; STRIDE];
                        host::kernel(&scene, &[d as f32], &mut y);
                        let got =
                            decode(&y, watts > 0.).expect("ordinary level should use GPU result");
                        compare(got, service.reading(d, mhz, None));
                    }
                }
            }
        }
        let service = Service {
            watts: 1.,
            bandwidth_hz: 1.,
            ..Default::default()
        };
        let scene = constants(&service, 14., None).unwrap();
        for d in [-154., -900.] {
            let mut y = [0.; STRIDE];
            host::kernel(&scene, &[d], &mut y);
            assert!(
                decode(&y, true).is_none(),
                "recheck threshold and out-of-range watts"
            );
        }
    }

    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "requires a physical wgpu adapter"]
    fn wgpu_radio_endpoints() {
        endpoints(Backend::Wgpu)
    }
    #[cfg(feature = "cubecl")]
    #[test]
    #[ignore = "requires a CubeCL GPU"]
    fn cubecl_radio_endpoints() {
        endpoints(Backend::CubeCl)
    }

    #[test]
    fn sparse_raster_respects_local_noise_and_direction() {
        let env = Chapman::default();
        let engine = Engine::new(&env, Settings::default())
            .unwrap()
            .with_acceleration(Backend::Cpu);
        let ctl = Control::default();
        let grid = Grid {
            columns: 4,
            ranges: 1,
            radius_km: 120.,
            ..Default::default()
        };
        let origin = Geo::new(42., 178.);
        let mut remote = Station::at(grid.point(origin, 0, 0));
        remote.noise_figure_db = Some(40.);
        let mut svc = Service {
            watts: 5.,
            remote: Some(remote),
            ..Default::default()
        };
        let level = -140.;
        let cell = Cell {
            one_watt_dbm: level,
            reading: svc.reading(level, 14., None),
            strongest_hops: 1,
            fewest_usable_hops: None,
            arrival_el: 35.,
            delay_spread_ms: 0.,
            paths: 1,
            approximate: false,
            substituted: false,
            best_launch: Launch::new(20., 10.),
        };
        let mut raster = Raster {
            mhz: 14.,
            grid,
            origin,
            cells: vec![Some(cell.clone()), None, Some(cell), None],
            incomplete: false,
            rejected_triangles: 0,
            provenance: String::new(),
            inbound: false,
        };
        let scored = engine.score_raster(&raster, &svc, None, &ctl).unwrap();
        compare(scored[0].unwrap(), svc.reading(level, 14., Some(40.)));
        compare(scored[2].unwrap(), svc.reading(level, 14., None));
        assert!(scored[1].is_none() && scored[3].is_none());
        svc.watts = 0.;
        let off = engine.score_raster(&raster, &svc, Some(16.), &ctl).unwrap();
        compare(off[0].unwrap(), svc.reading(level, 14., Some(16.)));
        assert!(!off[0].unwrap().receivable);
        assert!(raster.cells[0].as_ref().unwrap().reading.dbm.is_finite());
        svc.direction = Direction::Inbound;
        assert!(engine.score_raster(&raster, &svc, None, &ctl).is_err());
        raster.inbound = true;
        assert!(engine.score_raster(&raster, &svc, Some(21.), &ctl).is_ok());
        raster.mhz = 21.;
        assert!(engine.score_raster(&raster, &svc, None, &ctl).is_err());
    }

    #[test]
    fn chunking_invalid_levels_and_cancellation() {
        let env = Chapman::default();
        let e = Engine::new(&env, Settings::default())
            .unwrap()
            .with_acceleration(Backend::Cpu);
        let svc = Service::default();
        let ctl = Control::default();
        assert!(e.readings(&svc, &[f64::NAN], None, &ctl).is_err());
        assert!(e.readings(&svc, &[0.], Some(f64::INFINITY), &ctl).is_err());
        let batch = crate::BatchResources::current().radio_rows();
        let levels: Vec<_> = (0..batch + 3).map(|i| -100. - (i % 70) as f64).collect();
        let out = e.readings(&svc, &levels, None, &ctl).unwrap();
        for i in [0, batch - 1, batch, batch + 2] {
            compare(out[i], svc.reading(levels[i], 14., None))
        }
        ctl.cancel();
        assert!(matches!(
            e.readings(&svc, &levels, None, &ctl),
            Err(Error::Cancelled)
        ))
    }
}
