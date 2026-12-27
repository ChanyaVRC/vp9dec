//! Prediction processes: intra prediction (spec §8.5.1, `intra`) and inter prediction
//! (spec §8.5.2, `inter`). Both are called per plane by [`crate::tile::TileDecoder`]'s
//! residual path (`src/tile/residual.rs`).

mod inter;
mod intra;

#[cfg(target_arch = "x86_64")]
pub(crate) use inter::RefSample;
pub use inter::{BlockRect, InterPredictParams, RefPlaneView, predict_inter};
#[cfg(test)]
pub(crate) use inter::{SubpelRegion, block_inter_predict_scalar};
#[cfg(test)]
pub(crate) use intra::predict_intra_scalar;
pub use intra::{IntraPredictParams, predict_intra};

#[cfg(test)]
use crate::framebuffer::Plane;
#[cfg(test)]
use crate::prob_tables::{DC_PRED, H_PRED, TM_PRED, V_PRED};

#[cfg(test)]
#[path = "../tests/unit/predict.rs"]
mod tests;
