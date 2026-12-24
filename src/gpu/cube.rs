//! Checked CubeCL launches. Auto retries failures through direct wgpu.
use cubecl::{
    prelude::{BufferArg, Client, CubeCount, CubeDim, CubeElement},
    server::Handle,
    wgpu::{try_init_setup, wgpu, AutoGraphicsApi, RuntimeOptions, WgpuDevice},
    Device,
};
use std::{
    mem::size_of,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{Arc, Mutex, OnceLock},
};

const WIDTH: u32 = 64;
static DEVICE: OnceLock<Result<Mutex<Dispatcher>, String>> = OnceLock::new();

// A failed initialization is permanent for this process. A later dispatch
// failure is different, since earlier waves may already have used CubeCL.
pub(super) fn initialization_failed() -> bool {
    matches!(DEVICE.get(), Some(Err(_)))
}

struct Dispatcher {
    client: Client,
    native: super::direct::Runtime,
    failure: Arc<OnceLock<String>>,
    max_bytes: u64,
    max_groups: u32,
    scene: super::Uploads<Handle>,
}

fn byte_count(elements: usize) -> Result<usize, String> {
    elements
        .checked_mul(size_of::<f32>())
        .filter(|&n| n != 0 && n <= isize::MAX as usize && n <= u32::MAX as usize)
        .ok_or_else(|| "CubeCL requires a nonempty buffer with 32-bit offsets".into())
}

// All kernel signatures use scalar f32 slices. The argument API requires a
// length in elements, whereas all Client allocations and handles use bytes.
#[allow(unsafe_code)]
fn floats(handle: Handle, elements: usize) -> Result<BufferArg, String> {
    if handle.size_in_used() != byte_count(elements)? as u64 {
        return Err("CubeCL handle length does not match the f32 slice".into());
    }
    // SAFETY: The exact accessible byte length was checked above, with
    // overflow excluded. The device owns this contiguous allocation, the
    // handle moves into the binding, and we use only checked kernel launches.
    Ok(unsafe { BufferArg::from_raw_parts(handle, elements) })
}

impl Dispatcher {
    fn open() -> Result<Self, String> {
        // The default selector requests the high-performance adapter.
        let device = WgpuDevice::default();
        let options = RuntimeOptions::try_default().map_err(|e| e.to_string())?;
        let setup = try_init_setup::<AutoGraphicsApi>(&device, options)
            .map_err(|e| format!("CubeCL device acquisition failed: {e}"))?;
        // CubeCL normally panics on uncaptured wgpu errors. A callback can
        // run outside our catch_unwind. Keep its device-lost handler, but
        // record validation and allocation failures for the submitting job.
        let failure = Arc::new(OnceLock::new());
        let reported = failure.clone();
        setup
            .device
            .on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
                let _ = reported.set(e.to_string());
            }));
        let info = setup.adapter.get_info();
        let filter = std::env::var("WGPU_ADAPTER_NAME")
            .unwrap_or_default()
            .to_lowercase();
        if !info.name.to_lowercase().contains(&filter)
            || wgpu::Backends::from_env().is_some_and(|b| !b.contains(info.backend.into()))
        {
            return Err("CubeCL adapter excluded by wgpu selection".into());
        }
        if !matches!(
            info.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        ) {
            return Err(format!(
                "CubeCL found no verified hardware GPU ({})",
                info.name
            ));
        }
        if super::profiling() {
            eprintln!("HF CubeCL adapter {info:?}");
        }
        let limits = setup.device.limits();
        crate::resources::record_device(&limits);
        if limits.max_compute_workgroup_size_x < WIDTH
            || limits.max_compute_invocations_per_workgroup < WIDTH
            || limits.max_storage_buffers_per_shader_stage < 3
        {
            return Err("CubeCL device lacks required compute capabilities".into());
        }
        Ok(Self {
            native: super::direct::Runtime::shared(setup.device, setup.queue, failure.clone()),
            client: Device::Wgpu(device).client(),
            failure,
            max_bytes: limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size),
            max_groups: limits.max_compute_workgroups_per_dimension,
            scene: super::Uploads(vec![]),
        })
    }

    fn run(
        &mut self,
        owner: Option<&super::Scene>,
        which: super::Kernel,
        scene: &[f32],
        inputs: &[f32],
        output_floats: usize,
        groups: u32,
        sizes: [usize; 3],
    ) -> Result<Vec<f32>, String> {
        if let Some(error) = self.failure.get() {
            return Err(error.clone());
        }
        if groups > self.max_groups || sizes.iter().any(|&n| n as u64 > self.max_bytes) {
            return Err("CubeCL dispatch exceeds device limits".into());
        }
        if let Some(source) = which.native() {
            // Keep the device, queue, limits, error callback and submission lock
            // of this CubeCL session. No second adapter selection or upload via Client.
            return self.native.run(
                owner,
                source,
                f32::as_bytes(scene),
                f32::as_bytes(inputs),
                sizes[2] as u64,
                groups,
            );
        }
        let mut timer = super::Timer::start();
        let handle = self.scene.get(owner).unwrap_or_else(|| {
            let upload = self.client.create_from_slice(f32::as_bytes(scene));
            self.scene.save(owner, sizes[0], upload.clone());
            upload
        });
        let field = floats(handle, scene.len())?;
        let input = floats(
            self.client.create_from_slice(f32::as_bytes(inputs)),
            inputs.len(),
        )?;
        let result = self.client.empty(sizes[2]);
        let output = floats(result.clone(), output_floats)?;
        timer.mark("cubecl_upload");
        let launch = match which {
            super::Kernel::Trace => super::trace::kernel::launch,
            super::Kernel::Radio => super::radio::kernel::launch,
            super::Kernel::Fermat => super::fermat::kernel::launch,
            _ => unreachable!("native kernel handled above"),
        };
        launch(
            &self.client,
            CubeCount::Static(groups, 1, 1),
            CubeDim::new_1d(WIDTH),
            field,
            input,
            output,
        );

        timer.mark("cubecl_launch");
        // A checked read synchronizes with this output and reports asynchronous
        // compilation or execution failures. Never use unchecked readback.
        let bytes = self
            .client
            .read_one(result)
            .map_err(|e| format!("CubeCL readback failed: {e}"))?;
        if let Some(error) = self.failure.get() {
            return Err(error.clone());
        }
        timer.mark("cubecl_wait_read");
        if bytes.len() != sizes[2] {
            return Err("CubeCL returned an unexpected output length".into());
        }
        Ok(bytes.try_into_vec::<f32>().unwrap_or_else(|b| {
            // A mapped allocation need not have the alignment of a Vec<f32>.
            b.chunks_exact(4)
                .map(|v| f32::from_ne_bytes([v[0], v[1], v[2], v[3]]))
                .collect()
        }))
    }
}

pub(super) fn dispatch(
    which: super::Kernel,
    scene: &[f32],
    inputs: &[f32],
    output_floats: usize,
    count: usize,
    owner: Option<&super::Scene>,
) -> Result<Vec<f32>, String> {
    if count == 0 && output_floats == 0 {
        return Ok(Vec::new());
    }
    if count == 0 {
        return Err("CubeCL cannot produce output with zero invocations".into());
    }
    let groups = u32::try_from(count)
        .map_err(|_| "CubeCL invocation count overflow")?
        .div_ceil(WIDTH);
    let sizes = [
        byte_count(scene.len())?,
        byte_count(inputs.len())?,
        byte_count(output_floats)?,
    ];
    // Serialize a launch with its readback. A driver panic poisons the
    // dispatcher so subsequent requests fall back without reusing its state.
    catch_unwind(AssertUnwindSafe(|| {
        let device = DEVICE
            .get_or_init(|| Dispatcher::open().map(Mutex::new))
            .as_ref()
            .map_err(Clone::clone)?;
        let mut device = device
            .lock()
            .map_err(|_| "CubeCL disabled after a backend panic")?;
        let out = device.run(owner, which, scene, inputs, output_floats, groups, sizes);
        if out.is_err() {
            device.scene.0.clear();
        }
        out
    }))
    .unwrap_or_else(|_| Err("CubeCL backend panicked during dispatch".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Kernel;

    #[test]
    fn invalid_buffers_are_rejected_before_device_initialization() {
        assert_eq!(byte_count(65), Ok(260));
        assert!(byte_count(0).is_err());
        assert!(byte_count(usize::MAX).is_err());
        assert!(byte_count(u32::MAX as usize / 4 + 1).is_err());
        assert!(dispatch(Kernel::Trace, &[0.], &[0.], 1, 0, None).is_err());
        assert!(dispatch(Kernel::Radio, &[], &[0.], 7, 1, None).is_err());
        assert!(dispatch(Kernel::Radio, &[], &[], 0, 0, None)
            .unwrap()
            .is_empty());
    }
}
