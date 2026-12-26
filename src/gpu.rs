//! Opt-in mixed precision. The default has no GPU dependency or probing.
//! Both shader backends share the same equations. Device failures leave the
//! immutable medium untouched. Backend::Gpu rejects CPU fallback.
use crate::{Chapman, Engine, Volume};
use std::sync::{
    atomic::{AtomicUsize, Ordering::Relaxed},
    Mutex,
};

// Optional wall-clock instrumentation. A blocking read includes device
// execution and synchronization. Do not present it as pure kernel time.
pub(crate) fn profiling() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("HF_GPU_PROFILE").is_some())
}
pub(crate) struct Timer(Option<std::time::Instant>);
impl Timer {
    pub(crate) fn start() -> Self {
        Self(profiling().then(std::time::Instant::now))
    }
    pub(crate) fn mark(&mut self, stage: &str) {
        if let Some(t) = &mut self.0 {
            let now = std::time::Instant::now();
            eprintln!("hf_profile,{stage},{}", now.duration_since(*t).as_nanos());
            *t = std::time::Instant::now();
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    #[default]
    Cpu,
    /// Try CubeCL, direct wgpu, then CPU.
    Auto,
    /// Try both GPU implementations, but reject a CPU fallback. CPU-only
    /// algorithm stages such as stationary-path verification still run.
    Gpu,
    /// Try only CubeCL before using CPU.
    CubeCl,
    /// Try direct wgpu before using CPU.
    Wgpu,
}
pub enum DensitySource<'a> {
    Chapman(Chapman),
    Grid(&'a Volume),
    /// Multiply a native density by a dimensionless geographic correction
    /// at each probe. The volumes may have different axes and altitude knots.
    ScaledGrid {
        base: &'a Volume,
        factors: &'a Volume,
    },
    /// Periodic great-circle columns in m⁻³, sampled from ground at a
    /// uniform height interval. The two unit vectors define angle zero
    /// and the positive direction in the section's Earth-fixed plane.
    Section {
        up: crate::Vec3,
        along: crate::Vec3,
        step_km: f64,
        columns: &'a [Vec<f64>],
    },
}
#[derive(Debug, Clone)]
pub struct AccelerationStats {
    pub requested: Backend,
    pub cubecl_batches: usize,
    pub wgpu_batches: usize,
    /// Actual bytes returned by successful device submissions, including checkpoints.
    pub readback_bytes: usize,
    pub gpu_legs: usize,
    pub cpu_legs: usize,
    /// At least one bulk link was scored on the host.
    pub cpu_scoring: bool,
    /// Reused geometry by producing backend, included in gpu_legs. No new dispatch.
    pub reused_cubecl_legs: usize,
    pub reused_wgpu_legs: usize,
    /// Receiver solutions converged with device trajectories.
    pub gpu_connections: usize,
    /// Device acquisition, dispatch or readback failures.
    pub backend_failures: usize,
    /// Checkpoints resumed on the device, including long plotted legs.
    pub gpu_continuations: usize,
    /// Leg restarts at smaller step limits on the same GPU.
    pub gpu_retries: usize,
    /// Device legs still unresolved after bounded GPU refinement.
    pub gpu_unresolved: usize,
    /// Launches in successful homing discovery and predictor fans.
    pub homing_launches: usize,
    /// GPU-derived updates attempted during homing.
    pub homing_proposals: usize,
    /// Target searches repeated with the native CPU discovery solver.
    pub homing_retries: usize,
    /// Hardware dispatches for F's initial angular integrals.
    pub fermat_batches: usize,
    pub last_issue: Option<String>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum Kernel {
    Trace,
    Radio,
    Fermat,
    Shell,
    Mesh,
    Action,
    AuRay,
    Ionort,
    Ionotrace,
    AutoNvis,
    PyRay,
}
#[cfg(any(feature = "cubecl", feature = "wgpu"))]
pub(crate) type Scene = std::sync::Arc<std::sync::OnceLock<Result<scene::Packed, String>>>;
// Every supported scene must fit in the upload cache on its own. Otherwise
// each dispatch of a long ray has to upload the entire density grid again.
#[cfg(any(test, feature = "cubecl", feature = "wgpu"))]
const MAX_SCENE_BYTES: usize = 192 << 20;

// A weak reference keeps the allocation identity unique even after its
// snapshot drops. Two slots accommodate the scalar and magnetic layouts.
// The cache never keeps the host volume alive and never hashes its samples.
#[cfg(any(feature = "cubecl", feature = "wgpu"))]
struct Uploads<T>(
    Vec<(
        std::sync::Weak<std::sync::OnceLock<Result<scene::Packed, String>>>,
        usize,
        T,
    )>,
);
#[cfg(any(feature = "cubecl", feature = "wgpu"))]
impl<T: Clone> Uploads<T> {
    fn get(&mut self, owner: Option<&Scene>) -> Option<T> {
        let owner = std::sync::Arc::downgrade(owner?);
        let i = self.0.iter().position(|(k, _, _)| k.ptr_eq(&owner))?;
        let slot = self.0.remove(i);
        let value = slot.2.clone();
        self.0.push(slot);
        Some(value)
    }
    fn save(&mut self, owner: Option<&Scene>, bytes: usize, value: T) {
        let Some(owner) = owner else { return };
        if bytes > MAX_SCENE_BYTES {
            return;
        }
        self.0.retain(|(k, _, _)| k.strong_count() > 0);
        while self.0.len() >= 2
            || self.0.iter().map(|x| x.1).sum::<usize>() + bytes > MAX_SCENE_BYTES
        {
            self.0.remove(0);
        }
        self.0
            .push((std::sync::Arc::downgrade(owner), bytes, value));
    }
}
pub(crate) struct Device {
    pub(crate) reused: [AtomicUsize; 2],
    readback_bytes: AtomicUsize,
    policy: Backend,
    denied: std::sync::atomic::AtomicBool,
    cpu_scoring: std::sync::atomic::AtomicBool,
    threshold: usize,
    counts: [AtomicUsize; 4],
    pub(crate) gpu_unresolved: AtomicUsize,
    pub(crate) gpu_retries: AtomicUsize,
    pub(crate) gpu_continuations: AtomicUsize,
    pub(crate) backend_failures: AtomicUsize,
    pub(crate) gpu_connections: AtomicUsize,
    pub(crate) homing_launches: AtomicUsize,
    pub(crate) homing_proposals: AtomicUsize,
    pub(crate) homing_retries: AtomicUsize,
    fermat_batches: AtomicUsize,
    error: Mutex<Option<String>>,
    #[cfg(any(feature = "wgpu", feature = "cubecl"))]
    pub(crate) scene: Scene,
    pub(crate) batch: Option<std::sync::Arc<Batch>>,
    #[cfg(any(feature = "cubecl", feature = "wgpu"))]
    pub(crate) mhz: f64,
    #[cfg(any(feature = "wgpu", feature = "cubecl"))]
    disabled: [std::sync::atomic::AtomicBool; 2 * (Kernel::PyRay as usize + 1)],
}
impl Default for Device {
    fn default() -> Self {
        Self {
            readback_bytes: Default::default(),
            policy: Backend::Cpu,
            denied: Default::default(),
            cpu_scoring: Default::default(),
            threshold: 1,
            counts: Default::default(),
            reused: Default::default(),
            gpu_unresolved: Default::default(),
            gpu_retries: Default::default(),
            gpu_continuations: Default::default(),
            backend_failures: Default::default(),
            gpu_connections: Default::default(),
            homing_launches: Default::default(),
            homing_proposals: Default::default(),
            homing_retries: Default::default(),
            fermat_batches: Default::default(),
            error: Default::default(),
            #[cfg(any(feature = "wgpu", feature = "cubecl"))]
            scene: Default::default(),
            batch: None,
            #[cfg(any(feature = "cubecl", feature = "wgpu"))]
            mhz: 0.,
            #[cfg(any(feature = "wgpu", feature = "cubecl"))]
            disabled: Default::default(),
        }
    }
}
impl Engine<'_> {
    /// Opt in to approximate forward surveys and fast bulk radio scoring.
    /// Matching forward solvers also use device orbits for homing.
    /// Specialist methods retain their own integrators.
    pub fn with_acceleration(mut self, request: Backend) -> Self {
        // The external provider negotiates its own device policy. Never send
        // its launches through a built-in GPU pilot, retry or orbit kernel.
        self.gpu.policy = if matches!(self.settings.method, crate::Method::External(..)) {
            Backend::Cpu
        } else {
            request
        };
        self
    }
    /// Minimum number of independent jobs in a GPU dispatch (default 1).
    pub fn with_gpu_threshold(mut self, n: usize) -> Self {
        self.gpu.threshold = n.max(1);
        self
    }
    /// Cumulative for this engine. CPU legs include pilots and exact replays.
    pub fn acceleration_stats(&self) -> AccelerationStats {
        let g = &self.gpu;
        AccelerationStats {
            readback_bytes: g.readback_bytes.load(Relaxed),
            requested: g.policy,
            cubecl_batches: g.counts[0].load(Relaxed),
            wgpu_batches: g.counts[1].load(Relaxed),
            gpu_legs: g.counts[2].load(Relaxed),
            cpu_legs: g.counts[3].load(Relaxed),
            cpu_scoring: g.cpu_scoring.load(Relaxed),
            reused_cubecl_legs: g.reused[0].load(Relaxed),
            reused_wgpu_legs: g.reused[1].load(Relaxed),
            gpu_unresolved: g.gpu_unresolved.load(Relaxed),
            gpu_retries: g.gpu_retries.load(Relaxed),
            gpu_continuations: g.gpu_continuations.load(Relaxed),
            backend_failures: g.backend_failures.load(Relaxed),
            gpu_connections: g.gpu_connections.load(Relaxed),
            homing_launches: g.homing_launches.load(Relaxed),
            homing_proposals: g.homing_proposals.load(Relaxed),
            homing_retries: g.homing_retries.load(Relaxed),
            fermat_batches: g.fermat_batches.load(Relaxed),
            last_issue: g.error.lock().unwrap_or_else(|p| p.into_inner()).clone(),
        }
    }
}
impl Device {
    #[cfg(any(feature = "cubecl", feature = "wgpu"))]
    pub(crate) fn cubecl_unavailable(&self) -> bool {
        #[cfg(feature = "cubecl")]
        return cube::initialization_failed();
        #[cfg(not(feature = "cubecl"))]
        true
    }
    #[cfg(any(feature = "cubecl", feature = "wgpu"))]
    pub(crate) fn trace_backend(&self) -> Backend {
        if self.policy == Backend::Wgpu
            || (matches!(self.policy, Backend::Auto | Backend::Gpu)
                && (self.cubecl_unavailable() || self.disabled[0].load(Relaxed)))
        {
            Backend::Wgpu
        } else {
            Backend::CubeCl
        }
    }
    pub(crate) fn fresh(&self) -> Self {
        Self {
            policy: self.policy,
            threshold: self.threshold,
            batch: self.batch.clone(),
            #[cfg(any(feature = "cubecl", feature = "wgpu"))]
            mhz: self.mhz,
            ..Default::default()
        }
    }
    pub(crate) fn enabled(&self, n: usize) -> bool {
        n > 0 && (n >= self.threshold || self.strict()) && self.requested()
    }
    pub(crate) fn strict(&self) -> bool {
        self.policy == Backend::Gpu
    }
    // Internal pilot callbacks return vectors. Propagate a failed GPU request
    // to the enclosing solver without treating it as a valid empty sky.
    pub(crate) fn deny_fallback(&self) -> bool {
        if self.strict() {
            self.denied.store(true, Relaxed);
            return true;
        }
        false
    }
    pub(crate) fn denied(&self) -> bool {
        self.denied.load(Relaxed)
    }
    pub(crate) fn requested(&self) -> bool {
        if self.policy == Backend::Cpu {
            return false;
        }
        let available = match self.policy {
            Backend::Cpu => false,
            Backend::Auto | Backend::Gpu => cfg!(any(feature = "cubecl", feature = "wgpu")),
            Backend::CubeCl => cfg!(feature = "cubecl"),
            Backend::Wgpu => cfg!(feature = "wgpu"),
        };
        if !available {
            self.issue("requested accelerator not compiled".to_string())
        }
        available
    }
    pub(crate) fn issue(&self, s: String) {
        *self.error.lock().unwrap_or_else(|p| p.into_inner()) = Some(s);
    }
    pub(crate) fn cpu(&self, n: usize) {
        self.counts[3].fetch_add(n, Relaxed);
    }
    #[cfg(any(feature = "cubecl", feature = "wgpu"))]
    pub(crate) fn accepted(&self, n: usize) {
        self.counts[2].fetch_add(n, Relaxed);
    }
    #[cfg(any(feature = "cubecl", feature = "wgpu"))]
    pub(crate) fn field(&self, e: &Engine<'_>) -> Option<&[f32]> {
        let packed = self.scene.get().or_else(|| {
            // Packing itself uses parallel iterators. A producer waiting at a
            // Rayon join can steal another frequency that blocks on this very
            // OnceLock. Keep the packing work off the producers' queue and
            // publish the result before allowing the caller to steal work.
            static PACKERS: std::sync::OnceLock<Result<rayon::ThreadPool, String>> =
                std::sync::OnceLock::new();
            let pool = PACKERS.get_or_init(|| {
                rayon::ThreadPoolBuilder::new()
                    .thread_name(|i| format!("ray-grid-{i}"))
                    .build()
                    .map_err(|err| err.to_string())
            });
            let pool = pool.as_ref().map_err(|err| self.issue(err.clone())).ok()?;
            Some(pool.in_place_scope(|scope| {
                self.scene.get_or_init(|| {
                    let (tx, rx) = std::sync::mpsc::channel();
                    scope.spawn(move |_| {
                        let mut timer = Timer::start();
                        let result = scene::prepare(e);
                        timer.mark("pack_scene_including_field");
                        let _ = tx.send(result);
                    });
                    rx.recv()
                        .unwrap_or_else(|_| Err("GPU grid worker stopped".into()))
                })
            }))
        })?;
        match packed {
            Ok(grid) if grid.step(e.settings.mhz) >= 0.01 => Some(&grid.words),
            Ok(_) => {
                self.issue("native layer needs a sub-10 m GPU step".into());
                None
            }
            Err(error) => {
                self.issue(error.clone());
                None
            }
        }
    }
    #[cfg(not(any(feature = "cubecl", feature = "wgpu")))]
    pub(crate) fn dispatch(
        &self,
        _: Kernel,
        _: &[f32],
        _: &[f32],
        _: usize,
        _: usize,
    ) -> Option<Vec<f32>> {
        None
    }
    #[cfg(any(feature = "cubecl", feature = "wgpu"))]
    pub(crate) fn dispatch(
        &self,
        k: Kernel,
        scene: &[f32],
        inputs: &[f32],
        len: usize,
        count: usize,
    ) -> Option<Vec<f32>> {
        batch::immediate(self.dispatch_wave(k, scene, inputs, len, count, None))
    }

    #[cfg(any(feature = "wgpu", feature = "cubecl"))]
    pub(crate) async fn dispatch_wave(
        &self,
        k: Kernel,
        scene: &[f32],
        inputs: &[f32],
        len: usize,
        count: usize,
        wave: Option<&batch::Wave>,
    ) -> Option<Vec<f32>> {
        // Once a fan has started, even the last flight continues on device.
        if count == 0
            || (matches!(k, Kernel::Radio | Kernel::Fermat) && !self.enabled(count))
            || !self.requested()
        {
            return None;
        }
        // Only the complete immutable orbit field has a stable identity.
        // Temporary radio and search tables must not alias this cache.
        let owner = self
            .scene
            .get()
            .and_then(|x| x.as_ref().ok())
            .filter(|grid| std::ptr::eq(grid.words.as_slice(), scene))
            .map(|_| &self.scene);
        for (idx, backend) in [Backend::CubeCl, Backend::Wgpu].into_iter().enumerate() {
            let disabled = &self.disabled[2 * (k as usize) + idx];
            if !matches!(self.policy, Backend::Auto | Backend::Gpu) && self.policy != backend
                || disabled.load(Relaxed)
            {
                continue;
            }
            if (idx == 0 && !cfg!(feature = "cubecl")) || (idx == 1 && !cfg!(feature = "wgpu")) {
                continue;
            }
            let result = if let Some(batch) = self
                .batch
                .as_ref()
                .filter(|_| owner.is_some() || k == Kernel::Fermat)
            {
                batch
                    .dispatch(backend, k, owner, scene, inputs, count, len, self.mhz, wave)
                    .await
            } else {
                submit(backend, k, scene, inputs, len, count, owner)
            };
            match result {
                Ok(out)
                    if out.len() == len
                        && (!matches!(k, Kernel::Radio | Kernel::Fermat)
                            || out.iter().all(|x| x.is_finite())) =>
                {
                    self.readback_bytes.fetch_add(out.len() * 4, Relaxed);
                    self.counts[idx].fetch_add(1, Relaxed);
                    if matches!(k, Kernel::Fermat) {
                        self.fermat_batches.fetch_add(1, Relaxed);
                    }
                    return Some(out);
                }
                Ok(_) => self.issue(format!("{backend:?} {k:?} invalid device result")),
                Err(s) => self.issue(format!("{backend:?} {k:?} {s}")),
            }
            self.backend_failures.fetch_add(1, Relaxed);
            disabled.store(true, Relaxed);
        }
        self.deny_fallback();
        None
    }
}
macro_rules! kernels {
    ([$($helper:item)*] $kernel:item) => {
        #[cfg(feature="cubecl")]
        use cubecl::prelude::*;
        #[cfg(feature="cubecl")]
        kernel_gen::cube_kernels!{$($helper)* $kernel}
        #[cfg(feature="wgpu")]
        pub(super) const SHADER:&str=kernel_gen::shader!{$($helper)* $kernel};
        #[cfg(test)]
        #[allow(dead_code,unused_assignments,clippy::all)]
        mod host {
            const ABSOLUTE_POS:usize=0;
            $($helper)*
            $kernel
        }
    }
}
#[cfg(feature = "cubecl")]
mod cube;
#[cfg(any(feature = "wgpu", feature = "cubecl"))]
mod direct;
pub(crate) mod fermat;
#[cfg(any(feature = "wgpu", feature = "cubecl"))]
mod orbit;
mod radio;
#[cfg(any(test, feature = "cubecl", feature = "wgpu"))]
mod scene;
mod trace;
#[cfg(all(test, any(feature = "wgpu", feature = "cubecl")))]
mod verify;

#[cfg(any(feature = "wgpu", feature = "cubecl"))]
pub(crate) mod batch;
#[cfg(any(feature = "wgpu", feature = "cubecl"))]
pub(crate) use batch::Batch;
// A CPU-only build still uses the Arc identity to check engine ownership.
#[cfg(not(any(feature = "wgpu", feature = "cubecl")))]
pub(crate) type Batch = ();
#[cfg(any(feature = "wgpu", feature = "cubecl"))]
fn submit(
    backend: Backend,
    k: Kernel,
    scene: &[f32],
    inputs: &[f32],
    len: usize,
    count: usize,
    owner: Option<&Scene>,
) -> Result<Vec<f32>, String> {
    let action = || match backend {
        #[cfg(feature = "cubecl")]
        Backend::CubeCl => cube::dispatch(k, scene, inputs, len, count, owner),
        #[cfg(feature = "wgpu")]
        Backend::Wgpu => direct::dispatch(
            match k {
                Kernel::Trace => trace::SHADER,
                Kernel::Radio => radio::SHADER,
                Kernel::Fermat => fermat::SHADER,
                _ => k.native().expect("orbit shader"),
            },
            scene,
            inputs,
            len,
            count,
            owner,
        ),
        _ => Err("backend feature not enabled".to_string()),
    };
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(action)).unwrap_or_else(|p| {
            Err(p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "device panic".into()))
        });
    result
}
