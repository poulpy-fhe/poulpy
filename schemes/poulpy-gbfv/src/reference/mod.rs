//! Callable GBFV algorithms built from core and HAL operations.
//!
//! These bodies define the circuit of each reference operation. A backend opts into the
//! matching `impl_gbfv_<family>_reference_full!` macro or calls a reference body from a
//! custom `*Impl`; an override must reproduce the circuit.

pub mod add;
pub mod automorphism;
pub mod bootstrapping;
pub mod encryption;
mod host;
pub mod linear_transformation;
pub mod mod_switch;
pub mod mul;
pub mod polynomial_evaluation;
pub mod raise_ptxt_mod;
pub mod scaled_trace;
mod two_products;

pub use add::GBFVAddReference;
pub use automorphism::GBFVAutomorphismReference;
pub use bootstrapping::{GBFVBootstrappingReference, GBFVModRaiseReference, GBFVModUpReference};
pub use encryption::GBFVEncryptionReference;
pub use linear_transformation::GBFVLinearTransformationReference;
pub use mod_switch::GBFVModSwitchReference;
pub use mul::GBFVMulReference;
pub use polynomial_evaluation::GBFVPolynomialEvaluationReference;
pub use raise_ptxt_mod::GBFVRaisePtxtModReference;
pub use scaled_trace::GBFVScaledTraceReference;
