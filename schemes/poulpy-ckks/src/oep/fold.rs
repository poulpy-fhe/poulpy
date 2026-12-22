use crate::CKKSResult as Result;
use poulpy_core::layouts::{Degree, GGLWEInfos, GLWELayout, GetAutomorphismKey, prepared::GGLWEPreparedToBackendRef};
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena, Standard};

use crate::{
    CKKSCtBounds,
    layouts::{CKKSCiphertextOwned, CKKSFoldKeysLayout},
};

/// Backend override hook for [`CKKSFoldLayoutOps`](crate::api::CKKSFoldLayoutOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait CKKSFoldLayoutImpl: Backend {
    /// Reproduces
    /// [`ckks_fold_layout_reference`](crate::reference::fold::CKKSFoldLayoutReference::ckks_fold_layout_reference) bit
    /// for bit; free in kernels. The layout answers for the fold registered with [`CKKSFoldImpl`]: it is the layout of
    /// the folded ciphertexts that fold writes and its unfold reads.
    fn ckks_fold_layout<C>(module: &Module<Self>, degree: Degree, ct_in: &C, keys: &CKKSFoldKeysLayout) -> GLWELayout
    where
        C: CKKSCtBounds;

    /// Scratch bound of [`CKKSFoldImpl::ckks_fold`] and [`CKKSFoldImpl::ckks_unfold`] for the registered fold, for
    /// outputs like `ct_out`, inputs like `ct_in` of any ring folded into `degree` and keys like `keys`; may report
    /// less than the reference, never less than the body takes.
    fn ckks_fold_tmp_bytes<C1, C2>(
        module: &Module<Self>,
        degree: Degree,
        ct_out: &C1,
        ct_in: &C2,
        keys: &CKKSFoldKeysLayout,
    ) -> usize
    where
        C1: CKKSCtBounds,
        C2: CKKSCtBounds;
}

/// Backend override hook for [`CKKSFoldOps`](crate::api::CKKSFoldOps) on inputs of ring `R`.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait CKKSFoldImpl<R: Ring>: Backend {
    /// Reproduces [`ckks_fold_count_reference`](crate::reference::fold::CKKSFoldReference::ckks_fold_count_reference)
    /// bit for bit; free in kernels. It answers for the registered `ckks_fold`: the number of ciphertexts it writes.
    fn ckks_fold_count(module: &Module<Self>, degree: Degree, ins: &[CKKSCiphertextOwned<Self, R>]) -> usize;

    /// Reproduces
    /// [`ckks_unfold_galois_elements_reference`](crate::reference::fold::CKKSFoldReference::ckks_unfold_galois_elements_reference)
    /// bit for bit; free in kernels. It answers for the registered `ckks_unfold`: the Galois elements of the
    /// input-secret automorphism keys it reads.
    fn ckks_unfold_galois_elements<C>(module: &Module<Self>, ct_in: &C) -> Vec<i64>
    where
        C: CKKSCtBounds;

    /// Reproduces [`ckks_fold_reference`](crate::reference::fold::CKKSFoldReference::ckks_fold_reference) bit for bit,
    /// within [`CKKSFoldLayoutImpl::ckks_fold_tmp_bytes`]: CKKS metadata, ciphertext values and refusals as the
    /// reference fold, honoring the key layouts of `inbound`; free in kernels and scratch use.
    fn ckks_fold<S>(
        module: &Module<Self>,
        folded: &mut [CKKSCiphertextOwned<Self, Standard>],
        ins: &[CKKSCiphertextOwned<Self, R>],
        inbound: Option<&S>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        S: GGLWEPreparedToBackendRef<Self, Standard> + GGLWEInfos;

    /// Reproduces [`ckks_unfold_reference`](crate::reference::fold::CKKSFoldReference::ckks_unfold_reference) bit for
    /// bit, within [`CKKSFoldLayoutImpl::ckks_fold_tmp_bytes`]: CKKS metadata, ciphertext values and refusals as the
    /// reference unfold, honoring the key layouts of `outbound` and `automorphisms`; free in kernels and scratch use.
    fn ckks_unfold<S, H>(
        module: &Module<Self>,
        outs: &mut [CKKSCiphertextOwned<Self, R>],
        folded: &mut [CKKSCiphertextOwned<Self, Standard>],
        automorphisms: Option<&H>,
        outbound: Option<&S>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        S: GGLWEPreparedToBackendRef<Self, Standard> + GGLWEInfos,
        H: GetAutomorphismKey<Self, Standard>;
}

poulpy_core::reference_family! {
    /// Selects the reference fold layout and fold scratch query, which serve inputs of either ring.
    impl_ckks_fold_layout_reference_full []
    ($be:ty $(, [$($bounds:tt)*])?) => {
        unsafe impl $(<$($bounds)*>)? $crate::oep::CKKSFoldLayoutImpl for $be
        where
            ::poulpy_hal::layouts::Module<$be>: $crate::reference::fold::CKKSFoldLayoutReference<$be>,
        {
            fn ckks_fold_layout<C>(
                module: &::poulpy_hal::layouts::Module<$be>,
                degree: ::poulpy_core::layouts::Degree,
                ct_in: &C,
                keys: &$crate::layouts::CKKSFoldKeysLayout,
            ) -> ::poulpy_core::layouts::GLWELayout
            where
                C: $crate::CKKSCtBounds,
            {
                $crate::reference::fold::CKKSFoldLayoutReference::ckks_fold_layout_reference(module, degree, ct_in, keys)
            }

            fn ckks_fold_tmp_bytes<C1, C2>(
                module: &::poulpy_hal::layouts::Module<$be>,
                degree: ::poulpy_core::layouts::Degree,
                ct_out: &C1,
                ct_in: &C2,
                keys: &$crate::layouts::CKKSFoldKeysLayout,
            ) -> usize
            where
                C1: $crate::CKKSCtBounds,
                C2: $crate::CKKSCtBounds,
            {
                $crate::reference::fold::CKKSFoldLayoutReference::ckks_fold_tmp_bytes_reference(
                    module, degree, ct_out, ct_in, keys,
                )
            }
        }
    };
}

poulpy_core::reference_family! {
    /// Selects the reference fold into standard ciphertexts and unfold back: `($be)` for both input rings,
    /// `($be, $ring)` for one, beside a hand-written fold of the other.
    crate::impl_ckks_fold_reference_full<Rg> []
    ($be:ty, $ring:ty $(, [$($bounds:tt)*])?) => {
        unsafe impl $(<$($bounds)*>)? $crate::oep::CKKSFoldImpl<$ring> for $be
        where
            ::poulpy_hal::layouts::Module<$be>: $crate::reference::fold::CKKSFoldReference<$be, $ring>,
        {
            fn ckks_fold_count(
                module: &::poulpy_hal::layouts::Module<$be>,
                degree: ::poulpy_core::layouts::Degree,
                ins: &[$crate::layouts::CKKSCiphertextOwned<$be, $ring>],
            ) -> usize {
                $crate::reference::fold::CKKSFoldReference::ckks_fold_count_reference(module, degree, ins)
            }

            fn ckks_unfold_galois_elements<C>(module: &::poulpy_hal::layouts::Module<$be>, ct_in: &C) -> Vec<i64>
            where
                C: $crate::CKKSCtBounds,
            {
                $crate::reference::fold::CKKSFoldReference::<$be, $ring>::ckks_unfold_galois_elements_reference(module, ct_in)
            }

            fn ckks_fold<S>(
                module: &::poulpy_hal::layouts::Module<$be>,
                folded: &mut [$crate::layouts::CKKSCiphertextOwned<$be, ::poulpy_hal::layouts::Standard>],
                ins: &[$crate::layouts::CKKSCiphertextOwned<$be, $ring>],
                inbound: Option<&S>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) -> $crate::CKKSResult<()>
            where
                S: ::poulpy_core::layouts::prepared::GGLWEPreparedToBackendRef<$be, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::GGLWEInfos,
            {
                $crate::reference::fold::CKKSFoldReference::ckks_fold_reference(module, folded, ins, inbound, scratch)
            }

            fn ckks_unfold<S, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                outs: &mut [$crate::layouts::CKKSCiphertextOwned<$be, $ring>],
                folded: &mut [$crate::layouts::CKKSCiphertextOwned<$be, ::poulpy_hal::layouts::Standard>],
                automorphisms: Option<&H>,
                outbound: Option<&S>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) -> $crate::CKKSResult<()>
            where
                S: ::poulpy_core::layouts::prepared::GGLWEPreparedToBackendRef<$be, ::poulpy_hal::layouts::Standard>
                    + ::poulpy_core::layouts::GGLWEInfos,
                H: ::poulpy_core::layouts::GetAutomorphismKey<$be, ::poulpy_hal::layouts::Standard>,
            {
                $crate::reference::fold::CKKSFoldReference::ckks_unfold_reference(
                    module,
                    outs,
                    folded,
                    automorphisms,
                    outbound,
                    scratch,
                )
            }
        }
    };
}
