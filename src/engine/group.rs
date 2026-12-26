//! Geometry reuse is scoped to a frozen medium. Engines still own their
//! flight queues, antenna calculations, cancellation and backend policy.
use super::*;

pub struct Ensemble<'a> {
    producers: usize,
    backend: Backend,
    #[cfg(any(feature = "cubecl", feature = "wgpu"))]
    batch: Option<Arc<crate::gpu::batch::Batch>>,
    env: &'a dyn Medium,
    #[cfg(any(feature = "cubecl", feature = "wgpu"))]
    shared: Arc<Shared>,
}
impl<'a> Ensemble<'a> {
    pub fn new(env: &'a dyn Medium) -> Self {
        Self {
            env,
            backend: Backend::Cpu,
            producers: 1,
            #[cfg(any(feature = "cubecl", feature = "wgpu"))]
            batch: None,
            #[cfg(any(feature = "cubecl", feature = "wgpu"))]
            shared: Arc::default(),
        }
    }

    pub fn engine(&self, settings: Settings) -> Result<Engine<'a>, Error> {
        let mut engine = Engine::new(self.env, settings)?.with_acceleration(self.backend);
        engine.producers = self.producers;
        #[cfg(any(feature = "cubecl", feature = "wgpu"))]
        let engine = {
            let mut e = engine;
            if let Some(batch) = &self.batch {
                return Ok(attach(e, batch));
            }
            let s = &e.settings;
            // K packs a different plasma normalization. All other methods
            // have one of two layouts, with or without the magnetic table.
            if s.method != Method::K {
                let magnetic =
                    s.method.magnetic_pilots() || matches!(s.method, Method::D | Method::I);
                let key = (s.step_km.to_bits(), s.geometry);
                let mut slot = self.shared.scenes[magnetic as usize]
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if slot.as_ref().is_none_or(|(k, _)| *k != key) {
                    *slot = Some((key, Arc::default()));
                }
                e.gpu.scene = slot.as_ref().unwrap().1.clone();
                e.shared = Some(self.shared.clone());
            }
            e
        };
        Ok(engine)
    }
}

#[cfg(any(feature = "cubecl", feature = "wgpu"))]
type SceneSlot = std::sync::Mutex<Option<((u64, Geometry), crate::gpu::Scene)>>;

#[cfg(any(feature = "cubecl", feature = "wgpu"))]
#[derive(Default)]
pub(super) struct Shared {
    scenes: [SceneSlot; 2],
    pub(super) legs: [std::sync::Mutex<super::device::Saved>; 2],
}

fn attach<'a>(mut e: Engine<'a>, batch: &Arc<crate::gpu::Batch>) -> Engine<'a> {
    #[cfg(any(feature = "wgpu", feature = "cubecl"))]
    {
        e.gpu.scene = batch.scene(&e);
        e.gpu.mhz = e.settings.mhz;
    }
    e.gpu.batch = Some(batch.clone());
    e
}

/// A bounded sweep over a single immutable medium. Use `engine` and `surveys`
/// for known launches, or `map` for adaptive searches such as homing.
/// Results are returned in input order, independent of completion order.
pub struct FrequencyBatch<'a> {
    env: &'a dyn Medium,
    backend: Backend,
    batch: Arc<crate::gpu::Batch>,
}

impl<'a> FrequencyBatch<'a> {
    pub fn new(env: &'a dyn Medium, backend: Backend) -> Self {
        Self {
            env,
            backend,
            batch: Arc::default(),
        }
    }
    /// Physical propagation submissions and submissions with multiple carriers.
    /// Per-engine diagnostics count participation in a shared submission.
    pub fn submissions(&self) -> (usize, usize) {
        #[cfg(any(feature = "wgpu", feature = "cubecl"))]
        return self.batch.stats();
        #[cfg(not(any(feature = "wgpu", feature = "cubecl")))]
        (0, 0)
    }
    /// Build an engine for `surveys`. The engine owns its results and
    /// counters and can be reused for projection or subsequent searches.
    pub fn engine(&self, settings: Settings) -> Result<Engine<'a>, Error> {
        let e = Engine::new(self.env, settings)?.with_acceleration(self.backend);
        Ok(attach(e, &self.batch))
    }

    /// Trace complete launch sets in one work queue. Compatible launches
    /// from any carrier share dispatches, including later hops and retries.
    /// The returned surveys have the same order as the supplied jobs.
    pub fn surveys(
        &self,
        jobs: &[(&Engine<'a>, &Station, &[Launch])],
        ctl: &Control,
    ) -> Result<Vec<Survey>, Error> {
        for &(e, station, launches) in jobs {
            if !e
                .gpu
                .batch
                .as_ref()
                .is_some_and(|b| Arc::ptr_eq(b, &self.batch))
            {
                return Err(Error::Invalid("engine from another frequency batch"));
            }
            e.validate_launches(station, launches)?;
        }
        let total = jobs.iter().map(|job| job.2.len()).sum();
        let done = AtomicUsize::new(0);
        let progress = |n| {
            if !ctl.cancelled() {
                let completed = done.fetch_add(n, Ordering::Relaxed) + n;
                ctl.report(Stage::Trace, completed, total);
            }
        };
        ctl.report(Stage::Trace, 0, total);
        let nested = ctl.quiet();
        #[cfg(any(feature = "wgpu", feature = "cubecl"))]
        // Route mixed/native and external jobs through each engine's batch
        // dispatcher. Only the native engines participate in GPU waves.
        let resolved = (self.backend != Backend::Cpu
            && jobs
                .iter()
                .all(|(e, _, _)| !matches!(e.settings.method, Method::External(..))))
        .then(|| {
            let wave = crate::gpu::batch::Wave::default();
            let wave = &wave;
            let ctl = &nested;
            let tasks = jobs.iter().map(|&(e, tx, launches)| {
                let slots = if e.settings.paths { 4 } else { 1 };
                (launches.len().saturating_mul(slots), async move {
                    let rows = e
                        .device_wave(tx, launches, ctl, &e.settings, Some(wave))
                        .await;
                    if rows.is_some() {
                        progress(launches.len());
                    }
                    rows
                })
            });
            wave.run(&self.batch, tasks)
        });
        #[cfg(not(any(feature = "wgpu", feature = "cubecl")))]
        let resolved: Option<Vec<Option<Vec<Trace>>>> = None;
        let surveys = match resolved {
            // Only unsuccessful jobs need CPU work. Preserve each engine's
            // results and counters even when a neighboring job falls back.
            Some(rows) => jobs
                .par_iter()
                .zip(rows)
                .map(|(&(e, tx, ls), gpu)| {
                    if gpu.is_none() && e.gpu.strict() {
                        return Err(if nested.cancelled() {
                            Error::Cancelled
                        } else {
                            Error::GpuRequired
                        });
                    }
                    let traces = gpu.unwrap_or_else(|| {
                        let traces = e.cpu_batch(tx, ls, &nested, &e.settings);
                        progress(ls.len());
                        traces
                    });
                    Ok(e.finish_survey(traces, ls.len(), &nested))
                })
                .collect(),
            None => jobs
                .par_iter()
                .map(|&(e, tx, ls)| {
                    let traces = e.batch(tx, ls, &nested, &e.settings)?;
                    progress(ls.len());
                    Ok(e.finish_survey(traces, ls.len(), &nested))
                })
                .collect(),
        };
        ctl.report(
            if ctl.cancelled() {
                Stage::Cancelled
            } else {
                Stage::Complete
            },
            done.load(Ordering::Relaxed),
            total,
        );
        surveys
    }

    /// General solver callbacks (including adaptive searches) may require
    /// the result of one survey before they can prepare the next one.
    pub fn map<T: Sync, R: Send>(
        &self,
        jobs: &[T],
        solve: impl Fn(&Ensemble<'a>, &T) -> R + Sync,
    ) -> Vec<R> {
        // Keep adaptive producers on the existing pool. Unlike a fixed
        // chunk with one OS thread per carrier, workers pull more jobs
        // whenever a search finishes. Nested Rayon calls reuse this pool.
        let producers = jobs.len().min(rayon::current_num_threads()).max(1);
        let run = |item: &T| {
            #[cfg(any(feature = "wgpu", feature = "cubecl"))]
            let shared = self.backend != Backend::Cpu && jobs.len() > 1;
            #[cfg(any(feature = "wgpu", feature = "cubecl"))]
            let _participant = shared.then(|| self.batch.enter());
            let group = Ensemble {
                producers,
                backend: self.backend,
                #[cfg(any(feature = "wgpu", feature = "cubecl"))]
                batch: shared.then(|| self.batch.clone()),
                ..Ensemble::new(self.env)
            };
            solve(&group, item)
        };
        if jobs.len() < 2 {
            jobs.iter().map(run).collect()
        } else {
            jobs.par_iter().map(run).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn survey_queue_preserves_order_validation_and_cancellation() {
        let env = Chapman::default();
        let tx = Station::at(Geo::new(15., 176.));
        let batch = FrequencyBatch::new(&env, Backend::Cpu);
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = events.clone();
        let ctl = Control::default().on_progress(move |p| log.lock().unwrap().push(p));
        let fan = [Launch::new(45., 12.), Launch::new(45., 35.)];
        let engines = [18., 7., 18.].map(|mhz| {
            batch
                .engine(Settings {
                    method: Method::K,
                    mhz,
                    ..Default::default()
                })
                .unwrap()
        });
        let jobs: Vec<_> = engines.iter().map(|e| (e, &tx, fan.as_slice())).collect();
        let rows = batch.surveys(&jobs, &ctl).unwrap();
        {
            let events = events.lock().unwrap();
            assert!(events.iter().all(|p| p.total == 6));
            assert_eq!(
                events.iter().filter(|p| p.stage == Stage::Complete).count(),
                1
            );
            assert_eq!(events.last().unwrap().done, 6);
        }
        let other = FrequencyBatch::new(&env, Backend::Cpu);
        assert!(other.surveys(&jobs, &ctl).is_err());
        assert!(batch.surveys(&[], &ctl).unwrap().is_empty());
        assert_eq!(rows.len(), jobs.len());
        for (row, e) in rows.iter().zip(&engines) {
            assert_eq!(row.traces.len(), fan.len());
            assert!(row.traces.iter().all(|t| t.matches(e, &tx)));
            let reference = e.survey(&tx, &fan, &ctl).unwrap();
            for (a, b) in row.traces.iter().zip(reference.traces) {
                assert_eq!(a.stops, b.stops);
                assert_eq!(a.hits.len(), b.hits.len());
                for (a, b) in a.hits.iter().zip(b.hits) {
                    assert_eq!(a.group_km, b.group_km);
                }
            }
        }
        let invalid = [Launch::new(60., 12.), fan[0]];
        assert!(batch
            .surveys(&[jobs[0], (&engines[1], &tx, &invalid)], &ctl)
            .is_err());
        ctl.cancel();
        assert!(batch
            .surveys(&jobs, &ctl)
            .unwrap()
            .iter()
            .all(|r| r.cancelled));
        assert_eq!(batch.submissions(), (0, 0));
    }

    #[test]
    fn direction_packets_match_scalar_launches() {
        for at in [
            Geo::new(-90., 0.),
            Geo::new(45., 179.),
            Geo::new(90., -118.),
        ] {
            let fan =
                [0., 0.001, 4., 30., 45., 88., 89.999, 90., 12.].map(|el| Launch::new(4. * el, el));
            let lanes = launch_directions(at, &fan);
            assert_eq!(lanes.len(), 8);
            for (l, v) in fan.iter().zip(lanes) {
                assert_eq!(v, at.direction(l.az_deg, l.el_deg));
            }
        }
    }

    #[test]
    fn cpu_frequencies_keep_order_and_scalar_results() {
        let field = Chapman::default();
        let batch = FrequencyBatch::new(&field, Backend::Cpu);
        let tx = Station::at(Geo::new(15., 176.));
        let target = tx.at.destination(82., 1600.);
        let ctl = Control::default();
        let search = Search {
            step_deg: 10.,
            max_seeds: 4,
            long_path: false,
            ..Default::default()
        };
        let frequencies = [12., 9., 12.];
        for method in Method::ALL {
            for geometry in [Geometry::Section, Geometry::Sweep, Geometry::Volume] {
                let solve = |g: &Ensemble<'_>, &mhz: &f64| {
                    let e = g
                        .engine(Settings {
                            method,
                            geometry,
                            mhz,
                            max_hops: 1,
                            paths: false,
                            ..Settings::default()
                        })
                        .unwrap();
                    let links = e.connect(&tx, target, search, &ctl).unwrap();
                    let stats = e.acceleration_stats();
                    assert_eq!(stats.cubecl_batches + stats.wgpu_batches, 0);
                    let signature = links
                        .paths
                        .iter()
                        .map(|p| {
                            (
                                p.hit.launch,
                                p.hit.history.clone(),
                                p.hit.group_km,
                                p.miss_km,
                            )
                        })
                        .collect::<Vec<_>>();
                    (mhz, signature)
                };
                let outputs = batch.map(&frequencies, solve);
                let single = Ensemble::new(&field);
                assert_eq!(outputs[0], outputs[2]);
                for i in 0..2 {
                    assert_eq!(
                        outputs[i],
                        solve(&single, &frequencies[i]),
                        "{method:?} {geometry:?}"
                    );
                }
            }
        }
        assert_eq!(batch.submissions(), (0, 0));
    }
}
