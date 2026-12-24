//! Working-set budgets. Never truncate a survey to meet a memory target.
//! A row, angle family or launch still runs when it alone exceeds the estimate.
use crate::{Engine, Hit, Leg, Method, Search, Vec3};
use std::mem::size_of;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub struct BatchResources {
    pub workers: usize,
    pub working_bytes: usize,
    staging_bytes: usize,
}

impl BatchResources {
    pub fn current() -> Self {
        // Avoid querying the OS in the inner loop of a homing search. Query the
        // pool separately because callers can install a private Rayon pool.
        static MEMORY: OnceLock<Mutex<Option<(Instant, u64, u64)>>> = OnceLock::new();
        let mut cache = MEMORY
            .get_or_init(Mutex::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (total, free) = match *cache {
            Some((at, total, free)) if at.elapsed() < Duration::from_secs(2) => (total, free),
            _ => {
                let mut sys = sysinfo::System::new();
                sys.refresh_memory();
                let pair = (sys.total_memory(), sys.available_memory());
                *cache = Some((Instant::now(), pair.0, pair.1));
                pair
            }
        };
        Self::from_host(total, free, rayon::current_num_threads())
    }

    fn from_host(total: u64, free: u64, workers: usize) -> Self {
        // Leave room for the live map, ionosphere, returned paths and other
        // applications. Staging is transient and replicated during readback.
        let host = (total / 32).min(free / 8);
        let staging = (total / 4096).min(free / 512);
        Self {
            workers: workers.max(1),
            working_bytes: usize::try_from(host).unwrap_or(usize::MAX).max(1),
            staging_bytes: usize::try_from(staging).unwrap_or(usize::MAX).max(1),
        }
    }

    pub fn rows(self, bytes: usize) -> usize {
        (self.working_bytes / bytes.max(1)).max(1)
    }

    pub fn parallel_jobs(self, bytes: usize) -> usize {
        self.rows(bytes).min(self.workers)
    }

    pub fn radio_rows(self) -> usize {
        self.device_rows(256)
    }

    pub(crate) fn device_rows(self, bytes: usize) -> usize {
        let (binding, invocations) = device_limits();
        (self.staging_bytes.min(binding) / bytes.max(1))
            .min(invocations)
            .max(1)
    }

    #[cfg(any(feature = "wgpu", feature = "cubecl"))]
    pub(crate) fn trace_rows(self, stride: usize) -> usize {
        // Include the checkpoint, propagation state, staging and plotted path.
        self.device_rows((4 * (stride + 62) + 256).max(if stride > 47 { 4096 } else { 1024 }))
    }
}

#[cfg(any(feature = "wgpu", feature = "cubecl"))]
mod adapter {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static BINDING: AtomicUsize = AtomicUsize::new(usize::MAX);
    static INVOCATIONS: AtomicUsize = AtomicUsize::new(usize::MAX);
    pub(super) fn limits() -> (usize, usize) {
        if BINDING.load(Relaxed) == usize::MAX {
            return bounds(&wgpu::Limits::downlevel_defaults());
        }
        (BINDING.load(Relaxed), INVOCATIONS.load(Relaxed))
    }
    fn bounds(l: &wgpu::Limits) -> (usize, usize) {
        let bytes = l.max_buffer_size.min(l.max_storage_buffer_binding_size);
        (
            usize::try_from(bytes).unwrap_or(usize::MAX),
            (l.max_compute_workgroups_per_dimension as usize).saturating_mul(64),
        )
    }
    pub(crate) fn record(l: &wgpu::Limits) {
        let (bytes, n) = bounds(l);
        INVOCATIONS.fetch_min(n, Relaxed);
        BINDING.fetch_min(bytes, Relaxed);
    }
}
#[cfg(any(feature = "wgpu", feature = "cubecl"))]
use adapter::limits as device_limits;
#[cfg(any(feature = "wgpu", feature = "cubecl"))]
pub(crate) use adapter::record as record_device;
#[cfg(not(any(feature = "wgpu", feature = "cubecl")))]
fn device_limits() -> (usize, usize) {
    (usize::MAX, usize::MAX)
}

impl Engine<'_> {
    /// Estimate the live flight tree, including history copies at each return.
    pub fn launch_bytes(&self) -> usize {
        let s = &self.settings;
        let legs = match s.method {
            Method::I => (1usize
                .checked_shl(s.max_hops as u32 + 1)
                .unwrap_or(usize::MAX)
                .saturating_sub(2))
            .min(s.max_legs),
            m if m.splits_modes(s.geometry) => 2 * s.max_hops,
            Method::E => 5 * s.max_hops,
            _ => s.max_hops,
        };
        let path = if s.paths {
            256 * size_of::<Vec3>() * (s.max_hops + 1) / 2
        } else {
            0
        };
        legs.saturating_mul(size_of::<Hit>() + size_of::<Leg>() + path)
            .saturating_add(1024)
    }

    pub fn launch_batch_size(&self) -> usize {
        let rows = BatchResources::current().rows(self.launch_bytes());
        #[cfg(any(feature = "wgpu", feature = "cubecl"))]
        if let Some(batch) = &self.gpu.batch {
            return batch.wave_limit(rows);
        }
        (rows / self.producers).max(1)
    }

    pub fn receiver_batch_size(&self, search: Search) -> usize {
        (self.launch_batch_size() / search.max_seeds.max(1)).max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budgets_respond_to_memory_pressure_and_worker_count() {
        let ample = BatchResources::from_host(64 << 30, 32 << 30, 24);
        let busy = BatchResources::from_host(64 << 30, 1 << 30, 24);
        assert_eq!(ample.parallel_jobs(1024), 24);
        assert!(ample.device_rows(4096) > 3000);
        assert!(busy.device_rows(4096) < ample.device_rows(4096));
        assert!(busy.rows(1024) < ample.rows(1024));
        let tiny = BatchResources::from_host(0, 0, 1);
        assert_eq!(tiny.rows(usize::MAX), 1);
        assert_eq!(tiny.device_rows(4096), 1);
    }
}
