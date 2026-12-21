//! The backend extension points: the `unsafe` traits through which a backend implements the GBFV
//! encoding, encryption, decryption, addition, multiplication, automorphism, scaled trace,
//! polynomial evaluation, linear transformation, modulus switch, plaintext modulus raise and
//! bootstrapping operations, the mod raise among them, and the mod up the mod raise runs.

mod add;
mod automorphism;
mod bootstrapping;
pub(crate) mod derived;
mod encoding;
mod encryption;
mod linear_transformation;
mod mod_switch;
mod mul;
mod polynomial_evaluation;
mod raise_ptxt_mod;
mod scaled_trace;

pub use add::{GBFVAddImpl, impl_gbfv_add_reference_full};
pub use automorphism::{GBFVAutomorphismImpl, impl_gbfv_automorphism_reference_full};
pub use bootstrapping::{
    GBFVBootstrappingImpl, GBFVModUpImpl, impl_gbfv_bootstrapping_reference_full, impl_gbfv_mod_up_reference_full,
};
pub use encoding::GBFVEncodingImpl;
pub use encryption::{GBFVEncryptionImpl, impl_gbfv_encryption_reference_full};
pub use linear_transformation::{GBFVLinearTransformationImpl, impl_gbfv_linear_transformation_reference_full};
pub use mod_switch::{GBFVModSwitchImpl, impl_gbfv_mod_switch_reference_full};
pub use mul::{GBFVMulImpl, impl_gbfv_mul_reference_full};
pub use polynomial_evaluation::{GBFVPolynomialEvaluationImpl, impl_gbfv_polynomial_evaluation_reference_full};
pub use raise_ptxt_mod::{GBFVRaisePtxtModImpl, impl_gbfv_raise_ptxt_mod_reference_full};
pub use scaled_trace::{GBFVScaledTraceImpl, impl_gbfv_scaled_trace_reference_full};

/// Selects the reference implementation of every GBFV family but the encoding, which has a
/// backend kernel: encryption, addition, multiplication, automorphisms, linear transformations,
/// polynomial evaluation, modulus switch, plaintext modulus raise, mod up, scaled trace and
/// bootstrapping, its mod raise included.
///
/// Left out, as it has no reference: the encoding ([`GBFVEncodingImpl`]), which the backend
/// implements beside this macro and the selected families take as a supertrait.
#[macro_export]
macro_rules! impl_gbfv_reference_full {
    ($be:ty) => {
        $crate::impl_gbfv_encryption_reference_full!($be);
        $crate::impl_gbfv_add_reference_full!($be);
        $crate::impl_gbfv_mul_reference_full!($be);
        $crate::impl_gbfv_automorphism_reference_full!($be);
        $crate::impl_gbfv_linear_transformation_reference_full!($be);
        $crate::impl_gbfv_polynomial_evaluation_reference_full!($be);
        $crate::impl_gbfv_mod_switch_reference_full!($be);
        $crate::impl_gbfv_raise_ptxt_mod_reference_full!($be);
        $crate::impl_gbfv_mod_up_reference_full!($be);
        $crate::impl_gbfv_bootstrapping_reference_full!($be);
        $crate::impl_gbfv_scaled_trace_reference_full!($be);
    };
}
pub use crate::impl_gbfv_reference_full;
