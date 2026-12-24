//! Native WGSL dispatch for the optional wgpu backend. All failures return
//! to the caller, which owns the CPU fallback and progress policy.
#[cfg(feature = "wgpu")]
use std::panic::{catch_unwind, AssertUnwindSafe};
#[cfg(feature = "wgpu")]
use std::sync::Mutex;
use std::sync::{mpsc, Arc, OnceLock};
use std::time::Duration;
#[cfg(feature = "wgpu")]
use wgpu::DeviceType;
use wgpu::{Buffer, BufferUsages, ErrorFilter};

#[cfg(feature = "wgpu")]
const WORKGROUP: u32 = 64;
#[cfg(feature = "wgpu")]
static RUNTIME: OnceLock<Result<Mutex<Runtime>, String>> = OnceLock::new();

struct Pipeline {
    source: &'static str,
    compute: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

pub(super) struct Runtime {
    device: wgpu::Device,
    queue: wgpu::Queue,
    #[cfg(feature = "wgpu")]
    limits: wgpu::Limits,
    failure: Arc<OnceLock<String>>,
    pipelines: Vec<Pipeline>,
    scene: super::Uploads<Buffer>,
    scratch: Option<(Buffer, Buffer, Buffer)>,
}

// Keep byte counts representable in a host slice and WGSL's 32-bit offsets.
// In particular, fail oversized requests before touching the GPU or allocating.
#[cfg(feature = "wgpu")]
fn bytes(n: usize) -> Result<u64, String> {
    n.checked_mul(std::mem::size_of::<f32>())
        .filter(|&v| v != 0 && v <= isize::MAX as usize && v <= u32::MAX as usize)
        .map(|v| v as u64)
        .ok_or_else(|| "wgpu storage buffer is empty or too large".to_owned())
}

#[cfg(feature = "wgpu")]
pub(super) fn dispatch(
    shader: &'static str,
    scene: &[f32],
    inputs: &[f32],
    output_floats: usize,
    count: usize,
    owner: Option<&super::Scene>,
) -> Result<Vec<f32>, String> {
    if count == 0 && output_floats == 0 {
        return Ok(Vec::new());
    }
    if count == 0 || shader.is_empty() {
        return Err("wgpu needs a nonempty kernel and work list".into());
    }
    let groups = u32::try_from(count)
        .map_err(|_| "wgpu invocation count overflow")?
        .div_ceil(WORKGROUP);
    let sizes = [
        bytes(scene.len())?,
        bytes(inputs.len())?,
        bytes(output_floats)?,
    ];

    // Serialise submissions so a second job cannot evict a scene or consume
    // a failure from the first. No callback takes this lock. An unwinding
    // driver panic poisons the mutex and later jobs use the fallback.
    catch_unwind(AssertUnwindSafe(|| {
        let gpu = RUNTIME
            .get_or_init(|| Runtime::open().map(Mutex::new))
            .as_ref()
            .map_err(Clone::clone)?;
        let mut gpu = gpu
            .lock()
            .map_err(|_| "wgpu disabled after a backend panic")?;
        gpu.healthy()?;
        if groups > gpu.limits.max_compute_workgroups_per_dimension {
            return Err("wgpu dispatch exceeds the 1D workgroup limit".into());
        }
        let cap = gpu
            .limits
            .max_storage_buffer_binding_size
            .min(gpu.limits.max_buffer_size);
        if sizes.iter().any(|&n| n > cap) {
            return Err(format!("wgpu storage buffer exceeds {cap} bytes"));
        }
        gpu.run(
            owner,
            shader,
            bytemuck::cast_slice(scene),
            bytemuck::cast_slice(inputs),
            sizes[2],
            groups,
        )
    }))
    .unwrap_or_else(|_| Err("wgpu backend panicked during dispatch".into()))
}

impl Runtime {
    #[cfg(feature = "cubecl")]
    pub(super) fn shared(
        device: wgpu::Device,
        queue: wgpu::Queue,
        failure: Arc<OnceLock<String>>,
    ) -> Self {
        Self {
            #[cfg(feature = "wgpu")]
            limits: device.limits(),
            device,
            queue,
            failure,
            pipelines: vec![],
            scene: super::Uploads(vec![]),
            scratch: None,
        }
    }
    #[cfg(feature = "wgpu")]
    fn open() -> Result<Self, String> {
        let native = if cfg!(target_os = "macos") {
            wgpu::Backends::METAL
        } else {
            wgpu::Backends::VULKAN | wgpu::Backends::DX12
        } & wgpu::Instance::enabled_backend_features();
        let backends = wgpu::Backends::from_env().unwrap_or(native) & native;
        if backends.is_empty() {
            return Err("no native wgpu backend available".into());
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let mut adapters = pollster::block_on(instance.enumerate_adapters(backends));
        let filter = std::env::var("WGPU_ADAPTER_NAME")
            .unwrap_or_default()
            .to_lowercase();
        // Unified-memory Apple GPUs report IntegratedGpu. Exclude software,
        // virtual and unknown adapters rather than dispatching on another CPU.
        adapters.retain(|a| {
            let info = a.get_info();
            matches!(
                info.device_type,
                DeviceType::DiscreteGpu | DeviceType::IntegratedGpu
            ) && info.name.to_lowercase().contains(&filter)
                && a.get_downlevel_capabilities()
                    .flags
                    .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        });
        adapters.sort_by_key(|a| a.get_info().device_type != DeviceType::DiscreteGpu);
        let mut reason = String::from("no compute-capable hardware adapter for wgpu");
        for adapter in adapters {
            let supported = adapter.limits();
            let mut limits = wgpu::Limits::downlevel_defaults().using_alignment(supported.clone());
            limits.max_buffer_size = supported.max_buffer_size;
            limits.max_storage_buffer_binding_size = supported.max_storage_buffer_binding_size;
            limits.max_compute_workgroups_per_dimension =
                supported.max_compute_workgroups_per_dimension;
            limits.max_compute_invocations_per_workgroup = WORKGROUP;
            limits.max_compute_workgroup_size_x = WORKGROUP;
            limits.max_compute_workgroup_size_y = 1;
            limits.max_compute_workgroup_size_z = 1;
            limits.max_storage_buffers_per_shader_stage = 3;
            if !limits.check_limits(&supported) {
                reason = format!("{} lacks required wgpu limits", adapter.get_info().name);
                continue;
            }
            let request = wgpu::DeviceDescriptor {
                label: Some("HF compute"),
                required_limits: limits,
                ..Default::default()
            };
            let (device, queue) = match pollster::block_on(adapter.request_device(&request)) {
                Ok(pair) => pair,
                Err(e) => {
                    reason = format!(
                        "wgpu device request failed on {}: {e}",
                        adapter.get_info().name
                    );
                    continue;
                }
            };
            if super::profiling() {
                eprintln!("HF wgpu adapter {:?}", adapter.get_info());
            }
            let failure = Arc::new(OnceLock::new());
            let lost = failure.clone();
            device.set_device_lost_callback(move |why, msg| {
                let _ = lost.set(format!("wgpu device lost ({why:?}): {msg}"));
            });
            let uncaptured = failure.clone();
            device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
                let _ = uncaptured.set(format!("wgpu device error: {e}"));
            }));
            crate::resources::record_device(&device.limits());
            return Ok(Self {
                limits: device.limits(),
                device,
                queue,
                failure,
                pipelines: Vec::new(),
                scene: super::Uploads(vec![]),
                scratch: None,
            });
        }
        Err(reason)
    }

    fn healthy(&self) -> Result<(), String> {
        match self.failure.get() {
            Some(msg) => Err(msg.clone()),
            None => Ok(()),
        }
    }

    // Check creation errors before trying to use a placeholder handle.
    // ErrorScopeGuard also removes its scope when an operation unwinds.
    fn checked<T>(&self, work: impl FnOnce() -> T) -> Result<T, String> {
        self.healthy()?;
        let oom = self.device.push_error_scope(ErrorFilter::OutOfMemory);
        let internal = self.device.push_error_scope(ErrorFilter::Internal);
        let validation = self.device.push_error_scope(ErrorFilter::Validation);
        let value = work();
        for scope in [validation, internal, oom] {
            if let Some(err) = pollster::block_on(scope.pop()) {
                return Err(format!("wgpu: {err}"));
            }
        }
        self.healthy()?;
        Ok(value)
    }

    fn pipeline(&mut self, source: &'static str) -> Result<usize, String> {
        if let Some(i) = self
            .pipelines
            .iter()
            .position(|p| std::ptr::eq(p.source, source) || p.source == source)
        {
            return Ok(i);
        }
        let module = self.checked(|| {
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("HF shader"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
        })?;
        // State read-only bindings explicitly. A kernel cannot overwrite
        // the scene even if a shader accidentally declares write access.
        let layout = self.checked(|| {
            self.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("HF storage"),
                    entries: &[0, 1, 2].map(|binding| wgpu::BindGroupLayoutEntry {
                        binding,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage {
                                read_only: binding < 2,
                            },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    }),
                })
        })?;
        let pipeline_layout = self.checked(|| {
            self.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("HF bindings"),
                    bind_group_layouts: &[Some(&layout)],
                    ..Default::default()
                })
        })?;
        let compute = self.checked(|| {
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("HF compute"),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
        })?;
        let id = self.pipelines.len();
        self.pipelines.push(Pipeline {
            source,
            compute,
            layout,
        });
        Ok(id)
    }

    fn buffer(
        &self,
        size: u64,
        usage: BufferUsages,
        mapped_at_creation: bool,
    ) -> Result<Buffer, String> {
        self.checked(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("HF buffer"),
                size,
                usage,
                mapped_at_creation,
            })
        })
    }
    fn upload(&self, data: &[u8]) -> Result<Buffer, String> {
        let buf = self.buffer(data.len() as u64, BufferUsages::STORAGE, true)?;
        buf.get_mapped_range_mut(..)
            .map_err(|e| format!("wgpu upload: {e:?}"))?
            .copy_from_slice(data);
        self.checked(|| buf.unmap())?;
        Ok(buf)
    }

    pub(super) fn run(
        &mut self,
        owner: Option<&super::Scene>,
        shader: &'static str,
        scene: &[u8],
        inputs: &[u8],
        size: u64,
        groups: u32,
    ) -> Result<Vec<f32>, String> {
        let mut timer = super::Timer::start();
        let id = self.pipeline(shader)?;
        timer.mark("wgsl_pipeline");
        let scene = if let Some(buf) = self.scene.get(owner) {
            buf
        } else {
            let buf = self.upload(scene)?;
            self.scene.save(owner, scene.len(), buf.clone());
            buf
        };
        // Bind only the live prefix. Shaders use arrayLength to derive
        // both the work count and the variable checkpoint stride.
        let n = inputs.len() as u64;
        let (input, output, staging) = match self.scratch.take() {
            Some(triple) if triple.0.size() >= n && triple.1.size() >= size => triple,
            _ => (
                self.buffer(n, BufferUsages::STORAGE | BufferUsages::COPY_DST, false)?,
                self.buffer(
                    size,
                    BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                    false,
                )?,
                self.buffer(size, BufferUsages::MAP_READ | BufferUsages::COPY_DST, false)?,
            ),
        };
        self.checked(|| self.queue.write_buffer(&input, 0, inputs))?;
        timer.mark("wgsl_upload");
        let pipeline = &self.pipelines[id];
        let bindings = self.checked(|| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("HF dispatch"),
                layout: &pipeline.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: scene.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &input,
                            offset: 0,
                            size: std::num::NonZeroU64::new(n),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &output,
                            offset: 0,
                            size: std::num::NonZeroU64::new(size),
                        }),
                    },
                ],
            })
        })?;
        let commands = self.checked(|| {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            encoder.clear_buffer(&output, 0, Some(size));
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&pipeline.compute);
                pass.set_bind_group(0, &bindings, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
            encoder.finish()
        })?;
        let submitted = self.checked(|| self.queue.submit([commands]))?;
        timer.mark("wgsl_submit");
        let (send, recv) = mpsc::sync_channel(1);
        self.checked(|| {
            staging.map_async(wgpu::MapMode::Read, ..size, move |r| {
                let _ = send.try_send(r);
            })
        })?;
        if let Err(e) = self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submitted),
            timeout: Some(Duration::from_secs(30)),
        }) {
            // Do not queue more work behind a possibly stalled device.
            let msg = format!("wgpu wait failed: {e}");
            let _ = self.failure.set(msg.clone());
            return Err(msg);
        }
        self.healthy()?;
        // PollType::Wait on native devices also processes map callbacks.
        recv.try_recv()
            .map_err(|_| "wgpu readback callback missing")?
            .map_err(|e| format!("wgpu readback failed: {e:?}"))?;
        timer.mark("wgsl_wait_map");
        let view = staging
            .get_mapped_range(..size)
            .map_err(|e| format!("wgpu mapping: {e:?}"))?;
        let values =
            bytemuck::try_cast_slice::<u8, f32>(&view).map_err(|_| "wgpu readback alignment")?;
        let mut out = Vec::new();
        out.try_reserve_exact(values.len())
            .map_err(|_| "wgpu host readback allocation failed")?;
        out.extend_from_slice(values);
        drop(view);
        staging.unmap();
        timer.mark("wgsl_read");
        self.healthy()?;
        if input.size() + 2 * output.size() <= 64 << 20 {
            self.scratch = Some((input, output, staging));
        }
        Ok(out)
    }
}

#[cfg(all(test, feature = "wgpu"))]
mod tests {
    use super::*;
    #[test]
    fn invalid_sizes_fail_without_starting_a_device() {
        assert_eq!(bytes(1), Ok(4));
        assert!(bytes(0).is_err());
        assert!(bytes(usize::MAX).is_err());
        assert!(dispatch("invalid", &[1.], &[1.], usize::MAX, 1, None).is_err());
        assert!(dispatch("invalid", &[], &[1.], 1, 1, None).is_err());
        assert!(dispatch("invalid", &[1.], &[1.], 1, 0, None).is_err());
        assert!(dispatch("", &[], &[], 0, 0, None).unwrap().is_empty());
    }
    #[test]
    #[ignore = "requires a physical wgpu adapter"]
    fn shader_errors_and_replaced_scene() {
        let shader = r#"
            @group(0) @binding(0) var<storage,read> constants:array<f32>;
            @group(0) @binding(1) var<storage,read> src:array<f32>;
            @group(0) @binding(2) var<storage,read_write> dst:array<f32>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) id:vec3<u32>){
                if id.x < arrayLength(&src) { dst[id.x]=src[id.x]+constants[0]; }
            }
        "#;
        assert!(dispatch("invalid", &[0.], &[1.], 1, 1, None).is_err());
        let mut scene = [1.];
        for v in [1., 1., 2.] {
            scene[0] = v;
            assert_eq!(
                dispatch(shader, &scene, &[3.; 65], 65, 65, None).unwrap(),
                vec![v + 3.; 65]
            );
        }
    }
}
