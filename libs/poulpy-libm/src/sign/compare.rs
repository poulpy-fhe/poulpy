//! Smooth extrema built on `sign`.

use anyhow::Result;
use poulpy_core::{
    GLWEBytesOf,
    layouts::{BSGSMeta, GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey, IntPolyInfos},
};
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena, Standard};

use poulpy_ckks::{
    CKKSCtBounds, SetCKKSInfos,
    api::{
        CKKSAddOps, CKKSAllOpsTmpBytes, CKKSCopyOps, CKKSMulOps, CKKSNegOps, CKKSPolynomialEvaluationOps, CKKSPow2Ops, CKKSSubOps,
    },
    layouts::ScratchArenaTakeCKKSCiphertext,
};

use super::{SignComposite, SignRing, SignRingOps, ckks_sign_into, ckks_sign_tmp_bytes};

/// Smooth extrema and clamp.
///
/// Every operation evaluates `step(d) * d` for a difference `d`, on scratch temporaries with the layout of its first
/// operand, and writes `res` once, with its last call. On the standard ring `keys` answers the conjugation, Galois
/// element `-1`. The conjugate-invariant ring looks up no key.
pub trait CKKSComparisonOps<BE: Backend, Rg: Ring = Standard> {
    /// Scratch bytes for [`Self::ckks_fmax`] and [`Self::ckks_fmin`].
    fn ckks_comparison_tmp_bytes<R, A, B, F, P, T, K>(
        &self,
        res: &R,
        op0: &A,
        op1: &B,
        composite: &SignComposite<F, P>,
        tsk: &T,
        keys: &K,
    ) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        B: CKKSCtBounds,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
        T: GGLWEInfos,
        K: GGLWEInfos;

    /// Scratch bytes for [`Self::ckks_clamp`].
    fn ckks_clamp_tmp_bytes<R, X, F, P, T, K>(&self, res: &R, x: &X, composite: &SignComposite<F, P>, tsk: &T, keys: &K) -> usize
    where
        R: CKKSCtBounds,
        X: CKKSCtBounds,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
        T: GGLWEInfos,
        K: GGLWEInfos;

    /// `res <- fmax(op0, op1)`: `op1 + step(op0 - op1) * (op0 - op1)` for a ciphertext `op1`,
    /// `op0 + step(op1 - op0) * (op1 - op0)` for a plaintext `op1`.
    ///
    /// # Metadata
    ///
    /// As `ckks_add_into` of the correction, computed at the layout of `op0`, and `op1` for a ciphertext `op1`, `op0`
    /// for a plaintext `op1`.
    ///
    /// # Errors
    ///
    /// The errors of [`CKKSSignOps::ckks_sign`](crate::comparison::CKKSSignOps::ckks_sign) on the difference and of the
    /// arithmetic around it. A plaintext `op1` takes only the plaintext route of `ckks_sub_into`, which refuses it
    /// with [`InvalidOperand`](poulpy_ckks::CKKSCompositionError::InvalidOperand) for a slot layout other than
    /// `op0`'s or, on a replicated layout, a finer scale than `op0`'s,
    /// [`PlaintextBase2KMismatch`](poulpy_ckks::CKKSCompositionError::PlaintextBase2KMismatch),
    /// [`PlaintextDegreeMismatch`](poulpy_ckks::CKKSCompositionError::PlaintextDegreeMismatch) for a degree that does
    /// not divide `op0`'s and
    /// [`PlaintextAlignmentImpossible`](poulpy_ckks::CKKSCompositionError::PlaintextAlignmentImpossible). Only the last
    /// call writes `res`, so `res` is untouched on `Err`.
    #[allow(clippy::too_many_arguments)]
    fn ckks_fmax<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        op0: &A,
        op1: &B,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>;

    /// `res <- fmin(op0, op1) = op0 - step(op0 - op1) * (op0 - op1)`, `op1` a ciphertext or a plaintext.
    ///
    /// # Metadata
    ///
    /// As `ckks_add_into` of the negated correction, computed at the layout of `op0`, and `op0`.
    ///
    /// # Errors
    ///
    /// As [`Self::ckks_fmax`], with `res` untouched on `Err`.
    #[allow(clippy::too_many_arguments)]
    fn ckks_fmin<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        op0: &A,
        op1: &B,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>;

    /// `res <- min(max(x, lo), hi)`, `lo` and `hi` constant plaintexts.
    ///
    /// # Metadata
    ///
    /// As `ckks_sub_into` of the upper correction from the lower clamp, both computed at the layout of `x`.
    ///
    /// # Errors
    ///
    /// As [`Self::ckks_fmax`], with `res` untouched on `Err`.
    #[allow(clippy::too_many_arguments)]
    fn ckks_clamp<R, X, F, P, B, H, K>(
        &self,
        res: &mut R,
        x: &X,
        lo: &B,
        hi: &B,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        X: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>;
}

impl<BE: Backend, Rg: SignRingOps<BE>> CKKSComparisonOps<BE, Rg> for Module<BE>
where
    Module<BE>: CKKSAllOpsTmpBytes<BE>
        + CKKSSubOps<BE, Rg>
        + CKKSAddOps<BE, Rg>
        + CKKSCopyOps<BE, Rg>
        + CKKSMulOps<BE, Rg>
        + CKKSNegOps<BE, Rg>
        + CKKSPow2Ops<BE, Rg>
        + CKKSPolynomialEvaluationOps<BE, Rg>
        + GLWEBytesOf<BE>,
{
    fn ckks_comparison_tmp_bytes<R, A, B, F, P, T, K>(
        &self,
        res: &R,
        op0: &A,
        op1: &B,
        composite: &SignComposite<F, P>,
        tsk: &T,
        keys: &K,
    ) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        B: CKKSCtBounds,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
        T: GGLWEInfos,
        K: GGLWEInfos,
    {
        // `op1` enters only the difference and the final sum, sized from their destinations.
        let _ = op1;
        BE::scratch_aligned(self.glwe_bytes_of_from_infos(op0))
            + correction_tmp_bytes(self, op0, composite, tsk, keys).max(self.ckks_add_tmp_bytes(res.size()))
    }

    fn ckks_clamp_tmp_bytes<R, X, F, P, T, K>(&self, res: &R, x: &X, composite: &SignComposite<F, P>, tsk: &T, keys: &K) -> usize
    where
        R: CKKSCtBounds,
        X: CKKSCtBounds,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
        T: GGLWEInfos,
        K: GGLWEInfos,
    {
        // `ckks_clamp` keeps the lower clamp and the upper correction.
        2 * BE::scratch_aligned(self.glwe_bytes_of_from_infos(x))
            + correction_tmp_bytes(self, x, composite, tsk, keys)
                .max(self.ckks_add_tmp_bytes(x.size()))
                .max(self.ckks_add_tmp_bytes(res.size()))
                .max(self.ckks_sub_tmp_bytes(res.size()))
    }

    fn ckks_fmax<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        op0: &A,
        op1: &B,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>,
    {
        scratch.scope(|scratch_local| {
            let (mut corr, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(op0);
            // A plaintext bound enters only the difference, so the last sum adds two ciphertexts.
            if op1.rank().as_usize() == 0 {
                correction_into(self, true, &mut corr, op0, op1, composite, tsk, keys, &mut scratch_local)?;
                self.ckks_add_into(res, &corr, op0, &mut scratch_local)?;
            } else {
                correction_into(self, false, &mut corr, op0, op1, composite, tsk, keys, &mut scratch_local)?;
                self.ckks_add_into(res, &corr, op1, &mut scratch_local)?;
            }
            Ok(())
        })
    }

    fn ckks_fmin<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        op0: &A,
        op1: &B,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>,
    {
        scratch.scope(|scratch_local| {
            let (mut corr, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(op0);
            correction_into(self, false, &mut corr, op0, op1, composite, tsk, keys, &mut scratch_local)?;
            self.ckks_neg_assign(&mut corr)?;
            self.ckks_add_into(res, &corr, op0, &mut scratch_local)?;
            Ok(())
        })
    }

    fn ckks_clamp<R, X, F, P, B, H, K>(
        &self,
        res: &mut R,
        x: &X,
        lo: &B,
        hi: &B,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        X: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>,
    {
        scratch.scope(|scratch_local| {
            let (mut lower, scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(x);
            let (mut corr, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(x);
            // lower = fmax(x, lo)
            correction_into(self, true, &mut corr, x, lo, composite, tsk, keys, &mut scratch_local)?;
            self.ckks_add_into(&mut lower, &corr, x, &mut scratch_local)?;
            // res = lower - step(lower - hi) * (lower - hi)
            correction_into(self, false, &mut corr, &lower, hi, composite, tsk, keys, &mut scratch_local)?;
            self.ckks_sub_into(res, &lower, &corr, &mut scratch_local)?;
            Ok(())
        })
    }
}

/// Query of [`correction_into`] for a minuend with the layout of `x`.
fn correction_tmp_bytes<BE, Rg, X, F, P, T, K>(
    module: &Module<BE>,
    x: &X,
    composite: &SignComposite<F, P>,
    tsk: &T,
    keys: &K,
) -> usize
where
    BE: Backend,
    Rg: SignRing,
    Module<BE>: CKKSAllOpsTmpBytes<BE>
        + CKKSAddOps<BE, Rg>
        + CKKSCopyOps<BE, Rg>
        + CKKSMulOps<BE, Rg>
        + CKKSPow2Ops<BE, Rg>
        + CKKSSubOps<BE, Rg>
        + CKKSPolynomialEvaluationOps<BE, Rg>,
    Module<BE>: GLWEBytesOf<BE>,
    X: CKKSCtBounds,
    P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
    T: GGLWEInfos,
    K: GGLWEInfos,
{
    // The difference, the step and the halved product coexist.
    3 * BE::scratch_aligned(module.glwe_bytes_of_from_infos(x))
        + module
            .ckks_sub_tmp_bytes(x.size())
            .max(ckks_sign_tmp_bytes::<Rg, _, _, _>(module, x, x, composite, tsk, keys))
            .max(module.ckks_add_one_tmp_bytes(x.size()))
            .max(module.ckks_mul_tmp_bytes(x, x, x, tsk))
            .max(module.ckks_div_pow2_tmp_bytes(x.size()))
            .max(module.ckks_copy_tmp_bytes(x, x))
}

/// Writes `step(d) * d` into `corr`, for `d = x - subtrahend`, a ciphertext or a constant plaintext, negated when
/// `reverse` is set.
#[allow(clippy::too_many_arguments)]
fn correction_into<BE, Rg, C, X, S, F, P, H, K>(
    module: &Module<BE>,
    reverse: bool,
    corr: &mut C,
    x: &X,
    subtrahend: &S,
    composite: &SignComposite<F, P>,
    tsk: &H,
    keys: &K,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Rg: SignRingOps<BE>,
    Module<BE>: CKKSSubOps<BE, Rg>
        + CKKSAddOps<BE, Rg>
        + CKKSCopyOps<BE, Rg>
        + CKKSMulOps<BE, Rg>
        + CKKSNegOps<BE, Rg>
        + CKKSPow2Ops<BE, Rg>
        + CKKSPolynomialEvaluationOps<BE, Rg>,
    C: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    X: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    S: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
    H: GetTensorKey<BE, Rg>,
    K: GetAutomorphismKey<BE, Rg>,
{
    scratch.scope(|scratch_local| {
        let (mut diff, scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(x);
        let (mut sgn, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(x);
        module.ckks_sub_into(&mut diff, x, subtrahend, &mut scratch_local)?;
        if reverse {
            module.ckks_neg_assign(&mut diff)?;
        }
        ckks_sign_into(module, false, &mut sgn, &diff, composite, tsk, keys, &mut scratch_local)?;
        module.ckks_add_one_assign(&mut sgn, &mut scratch_local)?;
        module.ckks_mul_into(corr, &sgn, &diff, tsk, &mut scratch_local)?;
        let (mut half, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(&*corr);
        module.ckks_div_pow2_into(1, &mut half, &*corr, &mut scratch_local)?;
        module.ckks_copy(corr, &half, &mut scratch_local)?;
        Ok(())
    })
}
