//! Offline HF skywave propagation. Physics uses ECEF kilometres, seconds,
//! electrons/m³ and tesla. Geographic and launch angles are in degrees.
#![doc = include_str!("../README.md")]
#![deny(unsafe_code)]
mod geo;
pub use geo::*;
mod types;
pub use types::*;
mod medium;
pub use medium::*;
mod fast;
pub use fast::Tables;
mod auray;
mod autonvis;
mod index_ray;
mod ionort;
mod ionotrace;
mod numerical;
mod pharlap_like;
mod pyrayhf;
pub mod special;
pub(crate) fn leg(ctx: &Context<'_>, start: Vec3, direction: Vec3, mode: Mode) -> Leg {
    match ctx.settings.method {
        Method::A | Method::B | Method::G | Method::H => fast::leg(ctx, start, direction, mode),
        Method::K => pharlap_like::leg(ctx, start, direction, mode),
        Method::L => auray::leg(ctx, start, direction, mode),
        Method::M => ionort::leg(ctx, start, direction, mode),
        Method::N => ionotrace::leg(ctx, start, direction, mode),
        Method::O => autonvis::leg(ctx, start, direction, mode),
        Method::P => pyrayhf::leg(ctx, start, direction, mode),
        _ => numerical::leg(ctx, start, direction, mode),
    }
}

mod radio;
pub use radio::*;
mod gpu;
pub use gpu::{AccelerationStats, Backend, DensitySource};
mod resources;
pub use resources::BatchResources;
mod engine;
pub use engine::*;
mod inputs;
pub use inputs::*;
mod search;
pub use search::*;
mod overlay;
pub use overlay::*;
mod map;
mod paint;
pub use map::*;
mod fit;
pub use fit::*;
mod plot;
pub use plot::*;
mod polar;
pub use polar::*;
mod adaptive;
pub use adaptive::*;
