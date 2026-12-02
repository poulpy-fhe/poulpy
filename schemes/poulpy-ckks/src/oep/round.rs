use crate::CKKSResult as Result;

use poulpy_hal::{
    api::{VecZnxAdd, VecZnxNormalize},
    layouts::{Backend, Module, Ring, ScratchArena, Standard, VecZnxBackendMut, VecZnxBackendRef},
};

use crate::{CKKSCtBounds, GLWEToBackendMut, GLWEToBackendRef, SetCKKSInfos};

/// The rounding family of [`CKKSRoundOps`](crate::api::CKKSRoundOps).
///
/// # Safety
///
/// Both methods reproduce
/// [`CKKSRoundReference::ckks_round_reference`](crate::reference::round::CKKSRoundReference::ckks_round_reference)
/// and its query bit for bit, including validation, metadata and canonical
/// flags, with no more scratch than `ckks_round_tmp_bytes` reports. An override
/// chooses only its kernels and scratch within its own query. Memory, layout,
/// synchrony and aliasing obligations are those of
/// `poulpy-hal/docs/backend_safety_contract.md`.
pub unsafe trait CKKSRoundImpl<Rg: Ring = Standard>: Backend {
    fn ckks_round_tmp_bytes<R, A>(module: &Module<Self>, res: &R, a: &A) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds;

    fn ckks_round<R, A>(module: &Module<Self>, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, Self>) -> Result<()>
    where
        R: GLWEToBackendMut<Self, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<Self, Rg> + CKKSCtBounds;
}

/// Backend steps of shaped precision reduction.
///
/// # Safety
///
/// [`Self::ckks_shaped_round`] writes what
/// [`shaped_round_reference`](crate::reference::round::shaped_round_reference) writes, bit for bit, in every limb of
/// every column of `res`, with no more scratch than the query of
/// [`CKKSRoundImpl::ckks_round`] reports. It reads `a` only.
///
/// [`Self::ckks_shaped_round_correction`]: for `U = profile.coefficients()` and `g = U(Y)`, write
/// `h = centered(U^-1 * low mod 2^lambda)` to `h`, `(low - g*h) / 2^lambda`
/// to limb zero of `carry`, and `-low` to limb one. Products are in the ring
/// `Rg` of the profile's type: negacyclic of degree `N` with `Y = X^(N/(2R))` on the
/// standard ring, and on the conjugate-invariant ring of degree `N` those of
/// `Z[X]/(X^(2N)+1)` with `Y = X^(N/R)`, on the invariant coefficients.
/// Inverse multiplication wraps modulo `2^64`. `low` and `h` have one column
/// and one limb, `carry` one column and two limbs, all at the same degree, a
/// multiple of `profile.period()`. The caller provides
/// `0 < lambda <= profile.max_pass_bits()`, so the correction fits signed
/// 64-bit words. Read every input before overwriting it. `low` is unchanged.
/// No scratch beyond the supplied buffers is needed.
pub unsafe trait CKKSShapedRoundingImpl<Rg: Ring = Standard>: Backend {
    fn ckks_shaped_round_correction(
        module: &Module<Self>,
        carry: &mut VecZnxBackendMut<'_, Self, Rg>,
        h: &mut VecZnxBackendMut<'_, Self, Rg>,
        low: &VecZnxBackendRef<'_, Self, Rg>,
        profile: &crate::shaping::ShapingProfile<Rg>,
        lambda: usize,
    );

    /// Rounds every column of `a`, at radix `a_base2k`, into `res` at radix `res_base2k` and precision `res_k`, with
    /// the shaping correction of `profile` at depth `lambda`. The caller provides
    /// `0 < lambda <= profile.max_pass_bits()`, `res_k + lambda` at most the precision of `a`, `res` and `a` of one
    /// degree, a multiple of `profile.period()`, and as many columns. Defaults to
    /// [`shaped_round_reference`](crate::reference::round::shaped_round_reference), which calls
    /// [`Self::ckks_shaped_round_correction`] once per column.
    #[allow(clippy::too_many_arguments)]
    fn ckks_shaped_round(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        profile: &crate::shaping::ShapingProfile<Rg>,
        lambda: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        Module<Self>: VecZnxNormalize<Self, Rg> + VecZnxAdd<Self, Rg>,
    {
        crate::reference::round::shaped_round_reference(module, res, res_base2k, res_k, a, a_base2k, profile, lambda, scratch)
    }
}

/// Implements [`CKKSRoundImpl`] for `$be` by forwarding to
/// [`CKKSRoundReference`](crate::reference::round::CKKSRoundReference), on both
/// rings from `($be)` and on one from `($be, $ring)`; `$be` implements
/// [`CKKSShapedRoundingImpl`] of each ring itself.
#[macro_export]
macro_rules! impl_ckks_round_reference_full {
    ($be:ty) => {
        $crate::impl_ckks_round_reference_full!($be, ::poulpy_hal::layouts::Standard);
        $crate::impl_ckks_round_reference_full!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        unsafe impl $crate::oep::CKKSRoundImpl<$ring> for $be {
            fn ckks_round_tmp_bytes<R, A>(module: &::poulpy_hal::layouts::Module<Self>, res: &R, a: &A) -> usize
            where
                R: $crate::CKKSCtBounds,
                A: $crate::CKKSCtBounds,
            {
                $crate::reference::round::CKKSRoundReference::<Self, $ring>::ckks_round_tmp_bytes_reference(module, res, a)
            }

            fn ckks_round<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut R,
                a: &A,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::CKKSResult<()>
            where
                R: ::poulpy_core::layouts::GLWEToBackendMut<Self, $ring> + $crate::CKKSCtBounds + $crate::SetCKKSInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<Self, $ring> + $crate::CKKSCtBounds,
            {
                $crate::reference::round::CKKSRoundReference::<Self, $ring>::ckks_round_reference(module, res, a, scratch)
            }
        }
    };
}
pub use crate::impl_ckks_round_reference_full;
