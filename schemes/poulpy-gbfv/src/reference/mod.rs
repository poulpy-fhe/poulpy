//! Callable GBFV algorithms built from core and HAL operations.
//!
//! These bodies define the circuit of each reference operation. A backend opts into the
//! matching `impl_gbfv_<family>_reference_full!` macro or calls a reference body from a
//! custom `*Impl`; an override must reproduce the circuit.

pub mod add;
pub mod automorphism;
pub mod encryption;
pub mod inner_product;
pub mod linear_map;
pub mod mod_switch;
pub mod mul;
pub mod scaled_trace;

pub use add::GBFVAddReference;
pub use automorphism::GBFVAutomorphismReference;
pub use encryption::GBFVEncryptionReference;
pub use inner_product::GBFVInnerProductReference;
pub use linear_map::GBFVLinearMapReference;
pub use mod_switch::GBFVModSwitchReference;
pub use mul::GBFVMulReference;
pub use scaled_trace::GBFVScaledTraceReference;
