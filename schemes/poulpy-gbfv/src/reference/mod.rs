//! Callable GBFV algorithms built from core and HAL operations.
//!
//! These bodies define the circuit of each reference operation. A backend opts into the
//! matching `impl_gbfv_<family>_reference_full!` macro or calls a reference body from a
//! custom `*Impl`; an override must reproduce the circuit.

pub mod add;
pub mod encryption;

pub use add::GBFVAddReference;
pub use encryption::GBFVEncryptionReference;
