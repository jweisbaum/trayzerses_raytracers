//! Vector-valued, method-specific forward solvers. Compile a separate pipeline per
//! method so the driver can remove unused branches and integrator stages.
//! CubeCL exposes its WgpuSetup for native shader interop. Direct wgpu uses
//! the same WGSL and a separate device if CubeCL is unavailable.
use super::Kernel;
use crate::Method;
impl Kernel {
    pub(crate) fn orbit(method: Method) -> Self {
        match method {
            Method::A => Self::Shell,
            Method::B => Self::Mesh,
            Method::G | Method::H => Self::Action,
            Method::L => Self::AuRay,
            Method::M => Self::Ionort,
            Method::N => Self::Ionotrace,
            Method::O => Self::AutoNvis,
            Method::P => Self::PyRay,
            _ => Self::Trace,
        }
    }
    pub(super) fn native(self) -> Option<&'static str> {
        macro_rules! individual {
            ($file:literal) => {
                concat!(include_str!("orbit/common.wgsl"), include_str!($file))
            };
        }
        macro_rules! magnetic {
            ($id:literal) => {
                concat!(
                    include_str!("orbit/common.wgsl"),
                    "const model = ",
                    $id,
                    "u;\n",
                    include_str!("orbit/field.wgsl"),
                    include_str!("orbit/magnetic.wgsl")
                )
            };
        }
        Some(match self {
            Self::Shell => individual!("orbit/shell.wgsl"),
            Self::Mesh => individual!("orbit/mesh.wgsl"),
            Self::Action => individual!("orbit/action.wgsl"),
            Self::AuRay => magnetic!("12"),
            Self::Ionort => magnetic!("13"),
            Self::Ionotrace => magnetic!("14"),
            Self::AutoNvis => magnetic!("15"),
            Self::PyRay => magnetic!("16"),
            _ => return None,
        })
    }
}
