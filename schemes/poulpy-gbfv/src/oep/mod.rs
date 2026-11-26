//! The backend extension points: the `unsafe` traits through which a backend implements the
//! GBFV encoding, encryption, decryption, addition, multiplication, automorphism, key switch,
//! grid rounding, inner product, scaled trace, polynomial evaluation, linear map and plaintext modulus switch operations.

mod add;
mod automorphism;
mod bootstrapping;
pub(crate) mod derived;
mod encoding;
mod encryption;
mod grid;
mod inner_product;
mod keyswitch;
mod linear_map;
mod mod_switch;
mod mul;
mod polynomial;
mod ptxt_mod_switch;
mod scaled_trace;

pub use add::{GBFVAddImpl, impl_gbfv_add_reference_full};
pub use automorphism::{GBFVAutomorphismImpl, impl_gbfv_automorphism_reference_full};
pub use bootstrapping::{GBFVBootstrappingImpl, impl_gbfv_bootstrapping_derived_full};
pub use encoding::GBFVEncodingImpl;
pub use encryption::{GBFVEncryptionImpl, impl_gbfv_encryption_reference_full};
pub use grid::GBFVGridImpl;
pub use inner_product::{GBFVInnerProductImpl, impl_gbfv_inner_product_derived_full};
pub use keyswitch::{GBFVKeyswitchImpl, impl_gbfv_keyswitch_reference_full};
pub use linear_map::{GBFVLinearMapImpl, impl_gbfv_linear_map_reference_full};
pub use mod_switch::{GBFVModSwitchImpl, impl_gbfv_mod_switch_reference_full};
pub use mul::{GBFVMulImpl, impl_gbfv_mul_reference_full};
pub use polynomial::{GBFVPolynomialImpl, impl_gbfv_polynomial_derived_full};
pub use ptxt_mod_switch::{GBFVPtxtModSwitchImpl, impl_gbfv_ptxt_mod_switch_reference_full};
pub use scaled_trace::{GBFVScaledTraceImpl, impl_gbfv_scaled_trace_reference_full};

/// Selects the reference or derived implementation of every GBFV family but the two with a
/// backend kernel: encryption, addition, multiplication, automorphisms, linear maps, polynomial
/// evaluation, plaintext modulus switch, key switch, modulus switch, inner product, scaled
/// trace and bootstrapping.
///
/// Left out, as they have no reference: the encoding ([`GBFVEncodingImpl`]) and the grid
/// rounding ([`GBFVGridImpl`]), which the backend implements beside this macro and the
/// selected families take as supertraits.
#[macro_export]
macro_rules! impl_gbfv_reference_full {
    ($be:ty) => {
        $crate::impl_gbfv_encryption_reference_full!($be);
        $crate::impl_gbfv_add_reference_full!($be);
        $crate::impl_gbfv_mul_reference_full!($be);
        $crate::impl_gbfv_automorphism_reference_full!($be);
        $crate::impl_gbfv_linear_map_reference_full!($be);
        $crate::impl_gbfv_polynomial_derived_full!($be);
        $crate::impl_gbfv_ptxt_mod_switch_reference_full!($be);
        $crate::impl_gbfv_keyswitch_reference_full!($be);
        $crate::impl_gbfv_mod_switch_reference_full!($be);
        $crate::impl_gbfv_inner_product_derived_full!($be);
        $crate::impl_gbfv_bootstrapping_derived_full!($be);
        $crate::impl_gbfv_scaled_trace_reference_full!($be);
    };
}
pub use crate::impl_gbfv_reference_full;
