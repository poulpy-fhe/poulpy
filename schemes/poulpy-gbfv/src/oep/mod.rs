//! The backend extension points: the `unsafe` traits through which a backend implements the
//! GBFV encoding, encryption, decryption, addition, multiplication, automorphism, polynomial
//! evaluation and linear map operations.

mod add;
mod automorphism;
pub(crate) mod derived;
mod encoding;
mod encryption;
mod linear_map;
mod mul;
mod polynomial;

pub use add::{GBFVAddImpl, impl_gbfv_add_reference_full};
pub use automorphism::{GBFVAutomorphismImpl, impl_gbfv_automorphism_reference_full};
pub use encoding::GBFVEncodingImpl;
pub use encryption::{GBFVEncryptionImpl, impl_gbfv_encryption_reference_full};
pub use linear_map::{GBFVLinearMapImpl, impl_gbfv_linear_map_reference_full};
pub use mul::{GBFVMulImpl, impl_gbfv_mul_reference_full};
pub use polynomial::{GBFVPolynomialImpl, impl_gbfv_polynomial_derived_full};
