use crate::CKKSResult as Result;
use poulpy_core::layouts::{Base2K, GGLWEInfos, GLWEToBackendRef, LWEInfos};
use poulpy_hal::{
    layouts::{Backend, Module, ScratchArena},
    oep::HalVecZnxDftImpl,
};

use crate::{
    CKKSCtBounds,
    api::CKKSShipScalar,
    layouts::{CKKSCiphertextOwned, HMuxRotKeyPrepared, ShipCoeffEncodings, ShipKeysPrepared, ShipPlan},
    oep::CKKSEncodingImpl,
    reference::ship::ShipMuxPlans,
};

/// Backend extension point for the SHIP coefficient encoding: the bottom
/// ciphertext -> hoisted-plaintext-material transformation consumed by the
/// SHIP pipeline.
///
/// Implementing this trait is the entry requirement for the SHIP operations
/// ([`CKKSShipOps`](crate::api::CKKSShipOps)). The trait imposes no FFT
/// engine, encoder, host codec, or transfer capability; a backend may
/// implement the whole step as one fused native kernel. The complete scheme
/// definition (host ciphertext -> plaintext material) is exposed as
/// [`ckks_ship_coeff_encodings_host`](crate::encoding::ckks_ship_coeff_encodings_host)
/// so host reference implementations derive from the same math.
///
/// # Safety
/// Implementations return material byte-identical with the host definition
/// [`ckks_ship_coeff_encodings_host`](crate::reference::encoding::ckks_ship_coeff_encodings_host) on every backend and
/// platform, report for the `_tmp_bytes` query a bound that covers the body, and refuse as documented. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait CKKSShipCoeffEncodingImpl: Backend {
    /// Scratch bound of [`Self::ckks_ship_coeff_encodings`], in backend-native arena bytes. That method refuses a
    /// smaller arena with `CKKSError::Internal` before any work.
    fn ckks_ship_coeff_encodings_tmp_bytes<F>(
        module: &Module<Self>,
        base2k: Base2K,
        complex: bool,
        plan: &ShipPlan,
    ) -> Result<usize>
    where
        F: CKKSShipScalar,
        Self: CKKSEncodingImpl<F>;

    /// Builds the input-dependent SHIP plaintext
    /// material from the bottom ciphertext's public coefficients, byte-identical with the host definition
    /// [`ckks_ship_coeff_encodings_host`](crate::reference::encoding::ckks_ship_coeff_encodings_host) on every backend and
    /// platform, within [`Self::ckks_ship_coeff_encodings_tmp_bytes`]. Preserves the plan's degree, radix, scales and
    /// backend ownership, and rejects malformed ciphertext layouts before reading their limbs.
    fn ckks_ship_coeff_encodings<F, Src>(
        module: &Module<Self>,
        base2k: Base2K,
        complex: bool,
        ciphertext: &Src,
        plan: &ShipPlan,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<ShipCoeffEncodings<Self::OwnedBuf, Self::ZnxWord>>
    where
        F: CKKSShipScalar,
        Self: CKKSEncodingImpl<F>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds;
}

/// Backend contract of the SHIP bootstrapping operations
/// ([`CKKSShipOps`](crate::api::CKKSShipOps)) beyond the coefficient encoding, on the standard ring. The scalar `F`
/// is a method parameter bounded by `Self: CKKSEncodingImpl<F>`.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait CKKSShipImpl: Backend {
    /// Returns
    /// [`ckks_ship_bootstrap_tmp_bytes_reference`](crate::reference::ship::CKKSShipReference::ckks_ship_bootstrap_tmp_bytes_reference)
    /// or a smaller bound covering the body, refusing as it does. Scratch bound of [`Self::ckks_ship_bootstrap_into`]
    /// and [`Self::ckks_ship_bootstrap_complex_into`].
    fn ckks_ship_bootstrap_tmp_bytes<F, Src>(
        module: &Module<Self>,
        output: &CKKSCiphertextOwned<Self>,
        input: &Src,
        keys: &ShipKeysPrepared<Self::OwnedBuf, Self>,
    ) -> Result<usize>
    where
        F: CKKSShipScalar,
        Self: CKKSEncodingImpl<F>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds;

    /// Reproduces
    /// [`ckks_ship_bootstrap_into_reference`](crate::reference::ship::CKKSShipReference::ckks_ship_bootstrap_into_reference)
    /// bit for bit, within [`Self::ckks_ship_bootstrap_tmp_bytes`]; free in kernels and scratch use.
    fn ckks_ship_bootstrap_into<F, Src>(
        module: &Module<Self>,
        output: &mut CKKSCiphertextOwned<Self>,
        input: &Src,
        keys: &ShipKeysPrepared<Self::OwnedBuf, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        F: CKKSShipScalar,
        Self: CKKSEncodingImpl<F>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds;

    /// Reproduces
    /// [`ckks_ship_bootstrap_complex_into_reference`](crate::reference::ship::CKKSShipReference::ckks_ship_bootstrap_complex_into_reference)
    /// bit for bit, within [`Self::ckks_ship_bootstrap_tmp_bytes`]; free in kernels and scratch use.
    fn ckks_ship_bootstrap_complex_into<F, Src>(
        module: &Module<Self>,
        output: &mut CKKSCiphertextOwned<Self>,
        input: &Src,
        keys: &ShipKeysPrepared<Self::OwnedBuf, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        F: CKKSShipScalar,
        Self: CKKSEncodingImpl<F>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds;

    /// Scratch bound of [`Self::ckks_ship_mux_rotate`] on `ct` for `term_count` keys like `key`; may report less than
    /// the reference, never less than the body takes.
    fn ckks_ship_mux_rotate_tmp_bytes<C, K>(module: &Module<Self>, ct: &C, key: &K, term_count: usize) -> usize
    where
        C: LWEInfos,
        K: GGLWEInfos;

    /// Hook without an API twin. Reproduces
    /// [`ckks_ship_mux_rotate_reference`](crate::reference::ship::CKKSShipReference::ckks_ship_mux_rotate_reference)
    /// bit for bit, within [`Self::ckks_ship_mux_rotate_tmp_bytes`]; free in kernels and scratch use. It computes the
    /// hoisted mux rotation `ct ← Σ_d β_d · Rot_{rot_d}(ct)` over one digit position's `keys`: one gadget
    /// decomposition of `ct` serves every key of the group, each key's product is added by core's `gglwe_product_fused`
    /// under its automorphism, read from `plans`, which the bootstrap builds once
    /// ([`ship_mux_plans`](crate::reference::ship::ship_mux_plans)), and one normalization closes the group. Required:
    /// no core key switch or automorphism shares a decomposition and a normalization across several keys, so this hook
    /// is where a backend fuses the whole group. The caller, the leaf construction of the bootstrap, records the metadata
    /// of `ct`.
    fn ckks_ship_mux_rotate(
        module: &Module<Self>,
        ct: &mut CKKSCiphertextOwned<Self>,
        keys: &[HMuxRotKeyPrepared<Self::OwnedBuf, Self>],
        plans: &ShipMuxPlans<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Self: HalVecZnxDftImpl;
}

poulpy_core::reference_family! {
    /// Selects the reference implementation of `CKKSShipImpl` for `$be`, on the standard ring.
    impl_ckks_ship_reference_full
    [
        + crate::oep::CKKSConjugateImpl + crate::oep::CKKSMulImpl + crate::oep::CKKSImagImpl
        + poulpy_core::oep::GGLWEProductDigitsStridedImpl + poulpy_core::oep::GLWEKeyswitchImpl
        + poulpy_hal::oep::HalCnvImpl + poulpy_hal::oep::HalVecZnxImpl + poulpy_hal::oep::HalVmpImpl
        + crate::oep::CKKSDotProductImpl
    ]
    ($be:ty $(, [$($bounds:tt)*])?) => {
        unsafe impl $(<$($bounds)*>)? $crate::oep::CKKSShipImpl for $be
        where
            $be: ::poulpy_hal::layouts::Backend<ZnxWord = i64> + $crate::oep::CKKSShipCoeffEncodingImpl,
        {
            fn ckks_ship_bootstrap_tmp_bytes<F, Src>(
                module: &::poulpy_hal::layouts::Module<Self>,
                output: &$crate::layouts::CKKSCiphertextOwned<Self>,
                input: &Src,
                keys: &$crate::layouts::ShipKeysPrepared<<Self as ::poulpy_hal::layouts::Backend>::OwnedBuf, Self>,
            ) -> $crate::CKKSResult<usize>
            where
                F: $crate::api::CKKSShipScalar,
                Self: $crate::oep::CKKSEncodingImpl<F>,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<Self> + $crate::CKKSCtBounds,
            {
                $crate::reference::ship::CKKSShipReference::ckks_ship_bootstrap_tmp_bytes_reference::<F, Src>(
                    module, output, input, keys,
                )
            }

            fn ckks_ship_bootstrap_into<F, Src>(
                module: &::poulpy_hal::layouts::Module<Self>,
                output: &mut $crate::layouts::CKKSCiphertextOwned<Self>,
                input: &Src,
                keys: &$crate::layouts::ShipKeysPrepared<<Self as ::poulpy_hal::layouts::Backend>::OwnedBuf, Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::CKKSResult<()>
            where
                F: $crate::api::CKKSShipScalar,
                Self: $crate::oep::CKKSEncodingImpl<F>,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<Self> + $crate::CKKSCtBounds,
            {
                $crate::reference::ship::CKKSShipReference::ckks_ship_bootstrap_into_reference::<F, Src>(
                    module, output, input, keys, scratch,
                )
            }

            fn ckks_ship_bootstrap_complex_into<F, Src>(
                module: &::poulpy_hal::layouts::Module<Self>,
                output: &mut $crate::layouts::CKKSCiphertextOwned<Self>,
                input: &Src,
                keys: &$crate::layouts::ShipKeysPrepared<<Self as ::poulpy_hal::layouts::Backend>::OwnedBuf, Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::CKKSResult<()>
            where
                F: $crate::api::CKKSShipScalar,
                Self: $crate::oep::CKKSEncodingImpl<F>,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<Self> + $crate::CKKSCtBounds,
            {
                $crate::reference::ship::CKKSShipReference::ckks_ship_bootstrap_complex_into_reference::<F, Src>(
                    module, output, input, keys, scratch,
                )
            }

            fn ckks_ship_mux_rotate_tmp_bytes<C, K>(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct: &C,
                key: &K,
                term_count: usize,
            ) -> usize
            where
                C: ::poulpy_core::layouts::LWEInfos,
                K: ::poulpy_core::layouts::GGLWEInfos,
            {
                $crate::reference::ship::CKKSShipReference::ckks_ship_mux_rotate_tmp_bytes_reference(module, ct, key, term_count)
            }

            fn ckks_ship_mux_rotate(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct: &mut $crate::layouts::CKKSCiphertextOwned<Self>,
                keys: &[$crate::layouts::HMuxRotKeyPrepared<<Self as ::poulpy_hal::layouts::Backend>::OwnedBuf, Self>],
                plans: &$crate::reference::ship::ShipMuxPlans<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::CKKSResult<()>
            where
                Self: ::poulpy_hal::oep::HalVecZnxDftImpl,
            {
                $crate::reference::ship::CKKSShipReference::ckks_ship_mux_rotate_reference(module, ct, keys, plans, scratch)
            }
        }
    };
}
