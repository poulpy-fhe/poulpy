//! Explicit backend extension points for binary-FHE operations.
//!
//! # Reference selection
//!
//! Each family follows [core reference selection](poulpy_core::oep::ReferenceCompositions)
//! with matching execution and scratch bounds.
//! Each family supplies its algorithm bounds and any switch observation bound.
//!
//! Outputs follow the core [noise metadata rule](poulpy_core::oep#noise-metadata).
//! Delegates only forward.
//!
//! Backend implementations select callable lower-layer reference algorithms or
//! inherit crate-private same-layer derived defaults. An override must reproduce
//! the reference circuit and pass parity against a caller-selected validated
//! backend. Execution and scratch sizing must be selected together.

// Binary references use i64 coefficients and select CGGI for algorithm parameters.
// Each body's where clause carries its own module requirements.
macro_rules! bin_family {
    ($(#[$doc:meta])* $name:ident $([$algo:path])? $(observe $observer:ident)?
        ($($args:tt)*) => $body:tt;) => {
        $(#[$doc])*
        #[macro_export]
        macro_rules! $name { ($($args)*) => $body; }
        $name!(__RefBE, $($algo,)? [__RefBE: poulpy_core::oep::ReferenceCompositions<ZnxWord = i64>] $(, observe $observer)?);
    };
}

mod bdd;
mod blind_rotation;
mod circuit_bootstrapping;
pub(crate) mod derived;
mod selection;
pub use bdd::*;
pub use blind_rotation::*;
pub use circuit_bootstrapping::*;
pub use selection::*;

/// Selects the supplied binary-FHE circuits for an explicitly opted-in backend.
///
/// Family macros can be selected separately when replacing an operation. The
/// backend's executor picks the blind-rotation schedule
/// (`TaskExecutor::IS_PARALLEL`); it does not alter the canonical reference
/// circuit or the CGGI algorithm marker.
#[macro_export]
macro_rules! impl_bin_fhe_reference_full {
    ($be:ty) => {
        $crate::impl_blind_rotation_reference_full!($be);
        $crate::impl_circuit_bootstrapping_reference_full!($be, $crate::bootstrapping::CGGI);
        $crate::impl_bdd_reference_full!($be, $crate::bootstrapping::CGGI);
    };
}
pub use crate::impl_bin_fhe_reference_full;
