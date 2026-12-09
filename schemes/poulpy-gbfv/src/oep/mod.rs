//! The backend extension points: the `unsafe` traits through which a backend implements the GBFV
//! encoding, encryption, decryption, addition, multiplication, automorphism, mod raise, inner
//! product, scaled trace, polynomial evaluation, linear transformation, modulus switch and
//! bootstrapping operations.

mod add;
mod automorphism;
mod bootstrapping;
pub(crate) mod derived;
mod encoding;
mod encryption;
mod inner_product;
mod linear_transformation;
mod mod_raise;
mod mod_switch;
mod mul;
mod polynomial_evaluation;
mod scaled_trace;

pub use add::{GBFVAddImpl, impl_gbfv_add_reference_full};
pub use automorphism::{GBFVAutomorphismImpl, impl_gbfv_automorphism_reference_full};
pub use bootstrapping::{GBFVBootstrappingImpl, impl_gbfv_bootstrapping_reference_full};
pub use encoding::GBFVEncodingImpl;
pub use encryption::{GBFVEncryptionImpl, impl_gbfv_encryption_reference_full};
pub use inner_product::{GBFVInnerProductImpl, impl_gbfv_inner_product_reference_full};
pub use linear_transformation::{GBFVLinearTransformationImpl, impl_gbfv_linear_transformation_reference_full};
pub use mod_raise::{GBFVModRaiseImpl, impl_gbfv_mod_raise_reference_full};
pub use mod_switch::{GBFVModSwitchImpl, impl_gbfv_mod_switch_reference_full};
pub use mul::{GBFVMulImpl, impl_gbfv_mul_reference_full};
pub use polynomial_evaluation::{GBFVPolynomialEvaluationImpl, impl_gbfv_polynomial_evaluation_reference_full};
pub use scaled_trace::{GBFVScaledTraceImpl, impl_gbfv_scaled_trace_reference_full};

/// Selects the reference implementation of every GBFV family but the encoding, which has a
/// backend kernel: encryption, addition, multiplication, automorphisms, linear transformations,
/// polynomial evaluation, modulus switch, mod raise, inner product, scaled trace and
/// bootstrapping.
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
        $crate::impl_gbfv_mod_raise_reference_full!($be);
        $crate::impl_gbfv_inner_product_reference_full!($be);
        $crate::impl_gbfv_bootstrapping_reference_full!($be);
        $crate::impl_gbfv_scaled_trace_reference_full!($be);
    };
}
pub use crate::impl_gbfv_reference_full;
