//! Open extension points for `poulpy-core`.
//!
//! # Reference selection
//!
//! Each composition selects its implementation and query together for
//! backends implementing [`crate::oep::ReferenceCompositions`]. The safety
//! argument for these implementations is the same as for explicit selection.
//! They forward unchanged views to the canonical body under its lower kernel
//! contracts and use its matching scratch query. The marker supplies no layout
//! guarantees. Unmarked backends may select individual families and override others.
//!
//! Public [`crate::api`] operations dispatch through backend `*Impl` traits.
//! Unmarked backends implement these traits explicitly, either with their own methods
//! or with the forwarding macros provided here.
//!
//! Core follows the same layer distinction as HAL:
//!
//! - [`crate::reference`] contains algorithms built from HAL operations. Its
//!   `*Reference` methods and free functions remain independently callable.
//! - Crate-private derived helpers compose core operations. Their default bodies
//!   on `*Impl` traits preserve dispatch through the selected backend methods.
//!   A backend may override a derived body and its scratch query together.
//!
//! For example, `GLWERotateReference` rotates each GLWE polynomial through HAL.
//! Derived GGSW rotation calls core GLWE rotation on each row, so it reuses a
//! backend's GLWE rotation override. Trace and packing similarly call
//! other core operations. The polynomial-evaluation schedule composes the
//! caller's `GLWEFactoredOps` arithmetic policy, which owns scheme precision and rounding.
//!
//! A family's supertraits are exactly the OEP families, core or HAL, that
//! its default bodies dispatch through, each listed even when another implies it, as
//! `EncryptionImpl: HalVecZnxImpl + SecretImpl`,
//! so a default reaches each constituent through the backend's selection with no
//! bound on the module. A family that only a reference body composes bounds that
//! reference instead, as `GLWEAutomorphismReference` bounds the module by
//! `GLWEKeyswitch`, and a family without defaults has only `Backend`.
//!
//! # Selecting an implementation
//!
//! `impl_*_reference_full!` macros implement a backend's `*Impl` family with the
//! available reference algorithms and derived defaults. Purely derived families
//! have `impl_*_derived_full!` macros. [`crate::impl_core_reference_full!`] selects
//! the provided implementations for all core families except
//! the families without a ring parameter: the standard-only families (LWE conversion,
//! LWE key switching, the encryption, preparation and decompression of the LWE keys,
//! packing, GLWE/GGSW rotate, `mul_monomial_sum`, `mul_xp_minus_one`), whose traits take standard-ring
//! operands, and
//! [`GLWECIConversionImpl`], whose conversions take one standard and one
//! conjugate-invariant operand, and whose degree switch and conjugate-invariant key
//! encryption and preparation take standard ones.
//!
//! Every other family takes the operand ring as its trait
//! parameter and is implemented once per ring. Its opt-in macro implements both rings
//! with `($be)` and one ring with `($be, $ring)`; `docs/guides/layering-contract.md`
//! describes both arms and a per-ring override.
//!
//! To customize a family, implement its `*Impl` trait yourself. Forward unchanged
//! required methods to reference helpers and inherit the derived defaults you
//! want. Omit the corresponding family macro, or its arm for the overridden ring,
//! to avoid defining the trait twice.
//! Satisfying a reference helper's HAL bounds alone never selects a backend hook.
//!
//! # Layout requirements
//!
//! Reference gadget digit products and GLWE external products form partial DFT
//! views and require [`poulpy_hal::layouts::Backend::DFT_LIMBS_CONTIGUOUS`]. Their
//! bodies assert that capability at monomorphization. A backend with another
//! representation supplies its own [`GGLWEProductDigitsStridedImpl`] and
//! [`GLWEExternalProductImpl`] methods. Other reference algorithms and derived
//! defaults remain available when their individual requirements are met.
//!
//! Internal keyswitch helpers reuse core and HAL operations through their
//! documented bounds. Host-only noise diagnostics have additional
//! storage-access requirements.
//!
//! # Noise metadata
//!
//! Only the [`ComponentNoise`](crate::ComponentNoise) an operation leaves on its
//! outputs is specified. Mutable access to an output clears it, so writing an
//! output leaves `None`; an output returned unwritten or copied from an input is
//! cleared with `set_noise(None)`. Secret-key encryption, key generation included, records
//! [`ComponentNoise::from_secret_at`](crate::ComponentNoise::from_secret_at) with
//! the encrypting secret's distribution and the output's `k` and rank (scalar LWE:
//! its dimension). Public-key encryption records
//! [`public_key_encryption_noise`](crate::public_key_encryption_noise); the derived
//! methods pass [`public_key_sample_precision`](crate::public_key_sample_precision)
//! to `glwe_encrypt_pk_sampled_at`, which leaves recording to them.
//! Copies at equal or wider precision (zero masks appended for a wider rank),
//! preparation, compression, decompression and transfers keep the source's
//! estimate, recorded after their last write. Every other operation leaves `None`.
//! Provenance checks run before any mutation. Delegates only forward.
//!
//! # Correctness
//!
//! Implementors of the unsafe `*Impl` traits are responsible for numerical,
//! layout, aliasing and scratch contracts. Parity tests compare integer results
//! and metadata with a caller-selected validated backend, allowing one backend
//! to bootstrap another through transitive validation.
//! Each backend prepares its own objects and uses its own advertised scratch
//! budget. Encryption parity uses matching seeds, source streams and sampling
//! PRNGs. Stored public mask seeds expand under ChaCha8 on every module.

use poulpy_hal::layouts::Backend;

/// Selects supplied reference compositions wherever their own prerequisites hold.
///
/// This marker promises no kernels or storage layout. A marked type uses the
/// supplied composition and query together. For selective overrides use an
/// unmarked backend and the individual family macros.
pub trait ReferenceCompositions: Backend {}

/// Vector operations on the working ring with standard-ring scratch queries.
#[doc(hidden)]
pub trait ReferenceVectors<R: poulpy_hal::layouts::Ring>:
    Backend<ZnxWord = i64> + poulpy_hal::oep::HalVecZnxImpl<R> + poulpy_hal::oep::HalVecZnxImpl
{
}
impl<B, R: poulpy_hal::layouts::Ring> ReferenceVectors<R> for B where
    B: Backend<ZnxWord = i64> + poulpy_hal::oep::HalVecZnxImpl<R> + poulpy_hal::oep::HalVecZnxImpl
{
}

/// Matrix products and vector operations, including their standard-ring queries.
#[doc(hidden)]
pub trait ReferenceProducts<R: poulpy_hal::layouts::Ring>:
    ReferenceVectors<R> + poulpy_hal::oep::HalVmpImpl<R> + poulpy_hal::oep::HalVmpImpl
{
}
impl<B, R: poulpy_hal::layouts::Ring> ReferenceProducts<R> for B where
    B: ReferenceVectors<R> + poulpy_hal::oep::HalVmpImpl<R> + poulpy_hal::oep::HalVmpImpl
{
}

/// Defines the explicit backend macro and selects the same body for marked backends.
/// The brackets extend the marker bound. A ring family also gets the two-ring shorthand.
/// Capture the declaring crate and the first dollar of the matcher so that the shorthand
/// resolves the exported macro in its own crate, including when a scheme declares it.
#[doc(hidden)]
#[macro_export]
macro_rules! reference_family {
    ($(#[$doc:meta])* $owner:ident::$name:ident<$rg:ident> [$($requires:tt)*]
        ($d:tt $($args:tt)*) => $body:tt; $($extra:tt)*) => {
        $(#[$doc])*
        #[macro_export]
        macro_rules! $name {
            ($be:ty) => {
                $d $owner::$name!($be, ::poulpy_hal::layouts::Standard);
                $d $owner::$name!($be, ::poulpy_hal::layouts::ConjugateInvariant);
            };
            ($d $($args)*) => $body;
            $($extra)*
        }
        pub use $name;
        $name!(__RefBE, $rg, [__RefBE: $crate::oep::ReferenceCompositions $($requires)*, $rg: ::poulpy_hal::layouts::Ring]);
    };
    ($(#[$doc:meta])* $name:ident $(($($prefix:tt)*))? [$($requires:tt)*] $($arms:tt)+) => {
        $(#[$doc])*
        #[macro_export]
        macro_rules! $name { $($arms)+ }
        pub use $name;
        $name!($($($prefix)*)? __RefBE, [__RefBE: $crate::oep::ReferenceCompositions $($requires)*]);
    };
}

mod automorphism;
mod ci_conversion;
mod conversion;
mod decompression;
mod decryption;
pub(crate) mod derived;
mod encryption;
mod external_product;
mod factored_evaluation;
mod keyswitching;
mod linear_transformation;
mod operations;
mod preparation;
mod secret;

pub use automorphism::*;
pub use ci_conversion::*;
pub use conversion::*;
pub use decompression::*;
pub use decryption::*;
#[doc(hidden)]
pub use derived::ci_conversion::glwe_switch_degree_derived;
#[doc(hidden)]
pub use derived::factored_evaluation::glwe_eval_factored_derived;
#[doc(hidden)]
pub use derived::keyswitching::{
    body_of, gglwe_gadget_operands_from_dft_derived, gglwe_product_idft_normalize_automorphism_derived,
    gglwe_product_idft_normalize_automorphism_tmp_bytes_derived, gglwe_product_idft_normalize_witnessed_derived,
    gglwe_products_sum_derived, gglwe_products_sum_tmp_bytes_derived,
};
#[doc(hidden)]
pub use derived::operations::{glwe_mul_monomial_sum_derived, glwe_mul_monomial_sum_tmp_bytes_derived};
pub use encryption::*;
pub use external_product::*;
pub use factored_evaluation::*;
pub use keyswitching::*;
pub use linear_transformation::*;
pub use operations::*;
pub use preparation::*;
pub use secret::*;

/// Forwards every core family except the standard-only families (LWE conversion,
/// LWE key switching, the LWE key encryption, preparation and decompression, packing,
/// GLWE/GGSW rotate, `mul_monomial_sum`, `mul_xp_minus_one`) and the conjugate-invariant conversions.
///
/// Select the individual family macros instead when replacing an operation. The
/// reference gadget-product and external-product bodies require contiguous DFT limbs.
/// `($be)` implements both rings and `($be, $ring)` one ring, as `docs/guides/layering-contract.md` describes.
#[macro_export]
macro_rules! impl_core_reference_full {
    ($be:ty) => {
        $crate::impl_core_reference_full!($be, ::poulpy_hal::layouts::Standard);
        $crate::impl_core_reference_full!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        $crate::impl_ggsw_conversion_reference_full!($be, $ring);
        $crate::impl_decompression_reference_full!($be, $ring);
        $crate::impl_decryption_reference_full!($be, $ring);
        $crate::impl_encryption_reference_full!($be, $ring);
        $crate::impl_operations_reference_full!($be, $ring);
        $crate::impl_glwe_factored_evaluation_derived_full!($be, $ring);
        $crate::impl_preparation_reference_full!($be, $ring);
        $crate::impl_secret_reference_full!($be, $ring);
        $crate::impl_gglwe_external_product_derived_full!($be, $ring);
        $crate::impl_gglwe_keyswitch_derived_full!($be, $ring);
        $crate::impl_ggsw_external_product_derived_full!($be, $ring);
        $crate::impl_ggsw_keyswitch_derived_full!($be, $ring);
        $crate::impl_automorphism_reference_full!($be, $ring);
        $crate::impl_glwe_external_product_reference_full!($be, $ring);
        $crate::impl_glwe_keyswitch_reference_full!($be, $ring);
        $crate::impl_glwe_linear_transformation_reference_full!($be, $ring);
        $crate::impl_glwe_tensoring_reference_full!($be, $ring);
        $crate::impl_gglwe_product_digits_strided_reference_full!($be, $ring);
        $crate::impl_glwe_trace_derived_full!($be, $ring);
    };
}

pub use crate::{
    impl_core_reference_full, impl_gglwe_product_digits_strided_reference, impl_gglwe_product_digits_strided_reference_full,
    impl_operations_reference_full,
    reference::operations::{
        impl_gglwe_copy_reference_full, impl_ggsw_copy_reference_full, impl_glwe_add_reference_full,
        impl_glwe_copy_reference_full, impl_glwe_mul_plain_reference_full, impl_glwe_mul_prepared_plain_sum_reference_full,
        impl_glwe_mul_xp_minus_one_reference_full, impl_glwe_negate_reference_full, impl_glwe_normalize_reference_full,
        impl_glwe_rotate_reference_full, impl_glwe_shift_reference_full, impl_glwe_sub_reference_full,
        impl_glwe_zero_reference_full,
    },
};
