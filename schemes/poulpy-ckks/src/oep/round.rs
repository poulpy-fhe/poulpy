use crate::CKKSResult as Result;
use crate::shaping::ShapingProfile;

use poulpy_hal::{
    api::{VecZnxAdd, VecZnxNormalize, VecZnxNormalizeTmpBytes},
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

/// Backend steps used internally by shaped precision reduction.
///
/// # Safety
///
/// [`Self::ckks_shaped_round`] writes what
/// [`shaped_round_reference`](crate::reference::round::shaped_round_reference) writes, bit for bit, in every limb of
/// every column of `res`. It leaves `a` unchanged and takes no more scratch than
/// [`Self::ckks_shaped_round_tmp_bytes`] reports.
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
/// `0 < lambda <= profile.max_pass_bits()` and coefficients of `low` that
/// can be negated in `i64` (all except `i64::MIN`). Ordinary rounding supplies
/// centered λ-bit digits. The difference may need 65 bits before division.
/// Read every input before overwriting it. `low` is unchanged.
/// No scratch beyond the supplied buffers is needed.
pub unsafe trait CKKSShapedRoundingImpl<Rg: Ring = Standard>: Backend {
    fn ckks_shaped_round_correction(
        module: &Module<Self>,
        carry: &mut VecZnxBackendMut<'_, Self, Rg>,
        h: &mut VecZnxBackendMut<'_, Self, Rg>,
        low: &VecZnxBackendRef<'_, Self, Rg>,
        profile: &ShapingProfile<Rg>,
        lambda: usize,
    );

    /// Scratch of [`Self::ckks_shaped_round`] over `cols` columns of degree `n`, `size` being the larger limb count of
    /// its two operands.
    fn ckks_shaped_round_tmp_bytes(module: &Module<Self>, n: usize, cols: usize, size: usize) -> usize
    where
        Module<Self>: VecZnxNormalizeTmpBytes,
    {
        let _ = cols;
        crate::reference::round::shaped_round_tmp_bytes_reference::<Self, Rg>(module, n, size)
    }

    /// Rounds every column of `a`, at radix `a_base2k`, into `res`, at radix `res_base2k` and precision `res_k`, with
    /// the shaping correction of `profile` at depth `lambda`. The caller provides
    /// `0 < lambda <= profile.max_pass_bits()`, `res_k + lambda` within the limbs of `a`, and operands of as many
    /// columns and of one degree, a multiple of `profile.period()`.
    #[allow(clippy::too_many_arguments)]
    fn ckks_shaped_round(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        profile: &ShapingProfile<Rg>,
        lambda: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        Module<Self>: VecZnxNormalize<Self, Rg> + VecZnxAdd<Self, Rg>,
    {
        crate::reference::round::shaped_round_reference(module, res, res_base2k, res_k, a, a_base2k, profile, lambda, scratch)
    }
}

/// A shaping correction whose centered preimage and exact product can be observed before scratch reuse.
///
/// # Safety
///
/// The result and scratch contract are those of [`CKKSShapedRoundingImpl`].
/// The observer receives the centered preimage and its exact product with the shaping polynomial once.
pub unsafe trait CKKSShapedRoundingObserveImpl<Rg: Ring>: CKKSShapedRoundingImpl<Rg> {
    fn ckks_shaped_round_observe(
        module: &Module<Self>,
        carry: &mut VecZnxBackendMut<'_, Self, Rg>,
        h: &mut VecZnxBackendMut<'_, Self, Rg>,
        low: &VecZnxBackendRef<'_, Self, Rg>,
        profile: &ShapingProfile<Rg>,
        lambda: usize,
        observe: impl FnOnce(VecZnxBackendRef<'_, Self, Rg>, VecZnxBackendRef<'_, Self, Rg>),
    );
}

poulpy_core::reference_family! {
    /// Implements [`CKKSRoundImpl`] for `$be` by forwarding to
    /// [`CKKSRoundReference`](crate::reference::round::CKKSRoundReference), on both
    /// rings from `($be)` and on one from `($be, $ring)`; `$be` implements
    /// [`CKKSShapedRoundingImpl`] of each ring itself.
    crate::impl_ckks_round_reference_full<Rg>
    [
        + crate::oep::CKKSShapedRoundingImpl<Rg> + poulpy_core::oep::GLWENormalizeImpl<Rg>
        + poulpy_core::oep::ReferenceVectors<Rg>
    ]
    ($be:ty, $ring:ty $(, [$($bounds:tt)*])?) => {
        unsafe impl $(<$($bounds)*>)? $crate::oep::CKKSRoundImpl<$ring> for $be {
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
