//! GBFV layouts.

mod batch_encoder;
mod bootstrapping;
mod ciphertext;
pub(crate) mod coeffs;
mod left_operand_prepared;
pub(crate) mod linear_transformation;
pub(crate) mod linear_transformation_prepared;
mod mod_raise;
mod plaintext;
mod plaintext_modulus;
mod plaintext_modulus_prepared;
mod plaintext_scaled;
pub(crate) mod polynomial_prepared;
mod residues;
mod right_operand_prepared;
pub(crate) mod validation;

pub use batch_encoder::GBFVBatchEncoder;
pub use bootstrapping::*;
pub use ciphertext::*;
pub use left_operand_prepared::{
    GBFVLeftOperandPrepared, GBFVLeftOperandPreparedInfos, GBFVLeftOperandPreparedToBackendMut,
    GBFVLeftOperandPreparedToBackendRef, GBFVLeftOperandPreparedViewMut, ScratchArenaTakeGBFVLeftOperandPrepared,
};
pub use linear_transformation::GBFVLinearTransformation;
pub use linear_transformation_prepared::GBFVLinearTransformationPrepared;
pub use mod_raise::GBFVModRaisePrepared;
pub use plaintext::*;
pub use plaintext_modulus::{GBFVPlaintextModulus, GBFVPlaintextModulusId};
pub(crate) use plaintext_modulus_prepared::SPARSE_T_MAX_TERMS;
pub use plaintext_modulus_prepared::{
    GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextModulusPreparedLayout,
};
pub use plaintext_scaled::{
    GBFVPlaintextScaled, GBFVPlaintextScaledAlloc, GBFVPlaintextScaledBytesOf, GBFVPlaintextScaledToBackendMut,
    GBFVPlaintextScaledToBackendRef, GBFVPlaintextScaledViewMut, ScratchArenaTakeGBFVPlaintextScaled,
};
pub use polynomial_prepared::{GBFVPolynomialBabyStep, GBFVPolynomialCoefficient, GBFVPolynomialPrepared};
pub use residues::*;
pub use right_operand_prepared::GBFVRightOperandPrepared;

pub(crate) mod sealed {
    use super::GBFVPlaintextModulusId;

    /// Records the identifier of `t` once a prepared left operand holds a ciphertext scaled by
    /// it, or a scaled plaintext a message scaled by its inverse: only the preparation and the
    /// scaling do.
    pub trait RecordPtxtMod {
        fn record_ptxt_mod_id(&mut self, id: GBFVPlaintextModulusId);
    }
}
