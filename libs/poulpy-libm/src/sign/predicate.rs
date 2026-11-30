//! Predicates and selection built on `sign`.
//!
//! `gt`/`ge` and `lt`/`le` coincide under smooth CKKS comparison. Sign inputs
//! must lie in `[-1, 1]` outside the composite gap.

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

use super::{SignComposite, SignRingOps, ckks_sign_into, ckks_sign_tmp_bytes, ensure_ciphertext};

/// Sign-based predicates and select.
///
/// The predicates build their terms on scratch temporaries and write `res` once, with their last call. On the standard
/// ring `keys` answers the conjugation, Galois element `-1`. The conjugate-invariant ring looks up no key.
pub trait CKKSPredicateOps<BE: Backend, Rg: Ring = Standard> {
    /// Scratch bytes for the sign-based predicates, whose two ciphertext operands are `a` and `b`: `x` and `y` for
    /// [`Self::ckks_copysign`], `x` for both in [`Self::ckks_fabs`] and [`Self::ckks_indicator`].
    fn ckks_predicate_tmp_bytes<R, A, B, F, P, T, K>(
        &self,
        res: &R,
        a: &A,
        b: &B,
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

    /// `res <- |x|` via `x * sign(x)`.
    ///
    /// # Metadata
    ///
    /// As `ckks_mul_into` of `x` and its sign, computed at the layout of `x`.
    ///
    /// # Errors
    ///
    /// The errors of [`CKKSSignOps::ckks_sign`](crate::comparison::CKKSSignOps::ckks_sign) and of the product, which is
    /// the only write of `res`, so `res` is untouched on `Err`.
    fn ckks_fabs<R, X, F, P, H, K>(
        &self,
        res: &mut R,
        x: &X,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        X: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>;

    /// `res <- sign(a - b)` (`+1`, `-1` or `0` for `a >`, `<` or `= b`).
    ///
    /// # Metadata
    ///
    /// As [`CKKSSignOps::ckks_sign`](crate::comparison::CKKSSignOps::ckks_sign) on the difference, computed at the layout
    /// of `a`.
    ///
    /// # Errors
    ///
    /// The errors of the difference and of `ckks_sign`, with `res` untouched on `Err`.
    #[allow(clippy::too_many_arguments)]
    fn ckks_cmp<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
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

    /// `res <- [a > b] = step(a - b)` (`1`, `0` or `1/2`). `ge` is identical.
    ///
    /// # Metadata
    ///
    /// As [`CKKSSignOps::ckks_step`](crate::comparison::CKKSSignOps::ckks_step) on the difference, computed at the layout
    /// of `a`.
    ///
    /// # Errors
    ///
    /// `InvalidOperand` for a plaintext `a`, and the errors of the difference and of `ckks_step`, with `res` untouched on
    /// `Err`.
    #[allow(clippy::too_many_arguments)]
    fn ckks_gt<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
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

    /// Alias of [`Self::ckks_gt`].
    #[allow(clippy::too_many_arguments)]
    fn ckks_ge<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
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

    /// `res <- [a < b] = step(b - a)`, the difference taken as `-(a - b)`. `le` is identical.
    ///
    /// # Metadata
    ///
    /// As [`CKKSSignOps::ckks_step`](crate::comparison::CKKSSignOps::ckks_step) on the difference, computed at the layout
    /// of `a`.
    ///
    /// # Errors
    ///
    /// `InvalidOperand` for a plaintext `a`, and the errors of the difference and of `ckks_step`, with `res` untouched on
    /// `Err`.
    #[allow(clippy::too_many_arguments)]
    fn ckks_lt<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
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

    /// Alias of [`Self::ckks_lt`].
    #[allow(clippy::too_many_arguments)]
    fn ckks_le<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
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

    /// Smooth membership in `[lo, hi]`, constant plaintexts: `step(x - lo) * step(hi - x)`.
    ///
    /// # Metadata
    ///
    /// As `ckks_mul_into` of the two steps, computed at the layout of `x`.
    ///
    /// # Errors
    ///
    /// The errors of the differences, of the two steps and of the product, which is the only write of `res`, so `res`
    /// is untouched on `Err`.
    #[allow(clippy::too_many_arguments)]
    fn ckks_indicator<R, X, F, P, Q, H, K>(
        &self,
        res: &mut R,
        x: &X,
        lo: &Q,
        hi: &Q,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        X: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        Q: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>;

    /// Smooth equality mask for `|a - b| <= epsilon`, a constant plaintext: `step(a - b + eps) * step(b - a + eps)`.
    ///
    /// # Metadata
    ///
    /// As `ckks_mul_into` of the two steps, computed at the layout of `a`.
    ///
    /// # Errors
    ///
    /// As [`Self::ckks_indicator`], with `res` untouched on `Err`.
    #[allow(clippy::too_many_arguments)]
    fn ckks_eq<R, A, B, F, P, E, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
        epsilon: &E,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        E: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>;

    /// `res <- max(a - b, 0) = (d * sign(d) + d) / 2` for `d = a - b`, which must satisfy the sign plan's domain.
    ///
    /// # Metadata
    ///
    /// The terms run at the layout of `a`, the halving adding one bit to `log_delta`, then `ckks_copy` writes the result
    /// to `res`.
    ///
    /// # Errors
    ///
    /// The errors of the difference, of `ckks_sign` and of the arithmetic. Only the final `ckks_copy` writes `res`, so
    /// `res` is untouched on `Err`.
    #[allow(clippy::too_many_arguments)]
    fn ckks_fdim<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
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

    /// `res <- |x| * sign(y)`, for `x` and `y` in the sign plan's domain.
    ///
    /// # Metadata
    ///
    /// As `ckks_mul_into` of `|x|`, computed at the layout of `x`, and the sign of `y`, at the layout of `y`.
    ///
    /// # Errors
    ///
    /// `InvalidOperand` for a plaintext `x` or `y`, and the errors of the two signs and of the products. Only the last
    /// product writes `res`, so `res` is untouched on `Err`.
    #[allow(clippy::too_many_arguments)]
    fn ckks_copysign<R, X, Y, F, P, H, K>(
        &self,
        res: &mut R,
        x: &X,
        y: &Y,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        X: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        Y: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>;

    /// Scratch bytes for [`Self::ckks_select`].
    fn ckks_select_tmp_bytes<R, M, A, B, T>(&self, res: &R, mask: &M, a: &A, b: &B, tsk: &T) -> usize
    where
        R: CKKSCtBounds,
        M: CKKSCtBounds,
        A: CKKSCtBounds,
        B: CKKSCtBounds,
        T: GGLWEInfos;

    /// `res <- mask * a + (1 - mask) * b` for a smooth binary mask.
    ///
    /// # Metadata
    ///
    /// As `ckks_add_into` of `mask * (a - b)`, computed at the layout of `a`, or of `b` for a plaintext `a`, and `b`.
    ///
    /// # Errors
    ///
    /// `InvalidOperand` for plaintexts `a` and `b`, and the errors of the difference, the product and the sum, which is
    /// the only write of `res`, so `res` is untouched on `Err`.
    fn ckks_select<R, M, A, B, H>(
        &self,
        res: &mut R,
        mask: &M,
        a: &A,
        b: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        M: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        H: GetTensorKey<BE, Rg>;
}

impl<BE: Backend, Rg: SignRingOps<BE>> CKKSPredicateOps<BE, Rg> for Module<BE>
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
    fn ckks_predicate_tmp_bytes<R, A, B, F, P, T, K>(
        &self,
        res: &R,
        a: &A,
        b: &B,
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
        // At most three temporaries, each with the layout of `a` or `b`.
        let ct = BE::scratch_aligned(self.glwe_bytes_of_from_infos(a)).max(BE::scratch_aligned(self.glwe_bytes_of_from_infos(b)));
        let size = a.size().max(b.size());
        3 * ct
            + ckks_sign_tmp_bytes::<Rg, _, _, _>(self, a, a, composite, tsk, keys)
                .max(ckks_sign_tmp_bytes::<Rg, _, _, _>(self, b, b, composite, tsk, keys))
                .max(self.ckks_sub_tmp_bytes(size))
                .max(self.ckks_add_tmp_bytes(size))
                .max(self.ckks_mul_tmp_bytes(a, a, a, tsk))
                .max(self.ckks_mul_tmp_bytes(a, a, b, tsk))
                .max(self.ckks_mul_tmp_bytes(res, a, b, tsk))
                .max(self.ckks_mul_tmp_bytes(res, a, a, tsk))
                .max(self.ckks_copy_tmp_bytes(res, a))
    }

    fn ckks_fabs<R, X, F, P, H, K>(
        &self,
        res: &mut R,
        x: &X,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        X: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>,
    {
        scratch.scope(|scratch_local| {
            let (mut sgn, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(x);
            ckks_sign_into(self, false, &mut sgn, x, composite, tsk, keys, &mut scratch_local)?;
            self.ckks_mul_into(res, x, &sgn, tsk, &mut scratch_local)?;
            Ok(())
        })
    }

    fn ckks_cmp<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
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
            let (mut diff, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(a);
            self.ckks_sub_into(&mut diff, a, b, &mut scratch_local)?;
            ckks_sign_into(self, false, res, &diff, composite, tsk, keys, &mut scratch_local)
        })
    }

    fn ckks_gt<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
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
        step_of_diff(self, res, a, b, false, composite, tsk, keys, scratch)
    }

    fn ckks_ge<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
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
        self.ckks_gt(res, a, b, composite, tsk, keys, scratch)
    }

    fn ckks_lt<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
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
        step_of_diff(self, res, a, b, true, composite, tsk, keys, scratch)
    }

    fn ckks_le<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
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
        self.ckks_lt(res, a, b, composite, tsk, keys, scratch)
    }

    fn ckks_indicator<R, X, F, P, Q, H, K>(
        &self,
        res: &mut R,
        x: &X,
        lo: &Q,
        hi: &Q,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        X: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        Q: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>,
    {
        scratch.scope(|scratch_local| {
            let (mut lower, scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(x);
            let (mut gate, scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(x);
            let (mut diff, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(x);
            self.ckks_sub_into(&mut diff, x, lo, &mut scratch_local)?;
            ckks_sign_into(self, true, &mut lower, &diff, composite, tsk, keys, &mut scratch_local)?;
            self.ckks_sub_into(&mut diff, x, hi, &mut scratch_local)?;
            self.ckks_neg_assign(&mut diff)?;
            ckks_sign_into(self, true, &mut gate, &diff, composite, tsk, keys, &mut scratch_local)?;
            self.ckks_mul_into(res, &lower, &gate, tsk, &mut scratch_local)?;
            Ok(())
        })
    }

    fn ckks_eq<R, A, B, F, P, E, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
        epsilon: &E,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        E: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>,
    {
        scratch.scope(|scratch_local| {
            let (mut lower, scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(a);
            let (mut gate, scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(a);
            let (mut diff, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(a);
            self.ckks_sub_into(&mut diff, a, b, &mut scratch_local)?;
            self.ckks_add_assign(&mut diff, epsilon, &mut scratch_local)?;
            ckks_sign_into(self, true, &mut lower, &diff, composite, tsk, keys, &mut scratch_local)?;
            // `b - a` as `-(a - b)`: `b` may be a plaintext, which only the right operand takes.
            self.ckks_sub_into(&mut diff, a, b, &mut scratch_local)?;
            self.ckks_neg_assign(&mut diff)?;
            self.ckks_add_assign(&mut diff, epsilon, &mut scratch_local)?;
            ckks_sign_into(self, true, &mut gate, &diff, composite, tsk, keys, &mut scratch_local)?;
            self.ckks_mul_into(res, &lower, &gate, tsk, &mut scratch_local)?;
            Ok(())
        })
    }

    fn ckks_fdim<R, A, B, F, P, H, K>(
        &self,
        res: &mut R,
        a: &A,
        b: &B,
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
            let (mut diff, scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(a);
            let (mut sign, scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(a);
            let (mut acc, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(a);
            self.ckks_sub_into(&mut diff, a, b, &mut scratch_local)?;
            ckks_sign_into(self, false, &mut sign, &diff, composite, tsk, keys, &mut scratch_local)?;
            self.ckks_mul_into(&mut acc, &diff, &sign, tsk, &mut scratch_local)?;
            self.ckks_add_assign(&mut acc, &diff, &mut scratch_local)?;
            self.ckks_div_pow2_assign(1, &mut acc)?;
            self.ckks_copy(res, &acc, &mut scratch_local)?;
            Ok(())
        })
    }

    fn ckks_copysign<R, X, Y, F, P, H, K>(
        &self,
        res: &mut R,
        x: &X,
        y: &Y,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        X: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        Y: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>,
    {
        ensure_ciphertext("ckks_copysign", x)?;
        ensure_ciphertext("ckks_copysign", y)?;
        scratch.scope(|scratch_local| {
            let (mut abs, scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(x);
            let (mut sign_x, scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(x);
            let (mut sign_y, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(y);
            ckks_sign_into(self, false, &mut sign_x, x, composite, tsk, keys, &mut scratch_local)?;
            self.ckks_mul_into(&mut abs, x, &sign_x, tsk, &mut scratch_local)?;
            ckks_sign_into(self, false, &mut sign_y, y, composite, tsk, keys, &mut scratch_local)?;
            self.ckks_mul_into(res, &abs, &sign_y, tsk, &mut scratch_local)?;
            Ok(())
        })
    }

    fn ckks_select_tmp_bytes<R, M, A, B, T>(&self, res: &R, mask: &M, a: &A, b: &B, tsk: &T) -> usize
    where
        R: CKKSCtBounds,
        M: CKKSCtBounds,
        A: CKKSCtBounds,
        B: CKKSCtBounds,
        T: GGLWEInfos,
    {
        // The difference and the product have the layout of `a`, or of `b` for a plaintext `a`.
        let (bytes, size, mul) = if a.rank().as_usize() == 0 {
            (
                self.glwe_bytes_of_from_infos(b),
                b.size(),
                self.ckks_mul_tmp_bytes(b, mask, b, tsk),
            )
        } else {
            (
                self.glwe_bytes_of_from_infos(a),
                a.size(),
                self.ckks_mul_tmp_bytes(a, mask, a, tsk),
            )
        };
        2 * BE::scratch_aligned(bytes)
            + self
                .ckks_sub_tmp_bytes(size)
                .max(mul)
                .max(self.ckks_add_tmp_bytes(res.size()))
    }

    fn ckks_select<R, M, A, B, H>(
        &self,
        res: &mut R,
        mask: &M,
        a: &A,
        b: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        M: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        H: GetTensorKey<BE, Rg>,
    {
        // A plaintext `a` enters only the difference, as `-(b - a)`, whose terms are then carved like `b`.
        let plain_a = a.rank().as_usize() == 0;
        if plain_a {
            ensure_ciphertext("ckks_select", b)?;
        }
        scratch.scope(|scratch_local| {
            let (mut diff, scratch_local) = if plain_a {
                scratch_local.take_ckks_ciphertext_like_scratch(b)
            } else {
                scratch_local.take_ckks_ciphertext_like_scratch(a)
            };
            let (mut prod, mut scratch_local) = if plain_a {
                scratch_local.take_ckks_ciphertext_like_scratch(b)
            } else {
                scratch_local.take_ckks_ciphertext_like_scratch(a)
            };
            if plain_a {
                self.ckks_sub_into(&mut diff, b, a, &mut scratch_local)?;
                self.ckks_neg_assign(&mut diff)?;
            } else {
                self.ckks_sub_into(&mut diff, a, b, &mut scratch_local)?;
            }
            self.ckks_mul_into(&mut prod, mask, &diff, tsk, &mut scratch_local)?;
            self.ckks_add_into(res, &prod, b, &mut scratch_local)?;
            Ok(())
        })
    }
}

/// `res <- step(a - b) = (sign(a - b) + 1) / 2`, or `step(b - a)` as `step(-(a - b))` when `negate`: `b` may be a
/// plaintext, which only the right operand takes.
#[allow(clippy::too_many_arguments)]
fn step_of_diff<BE, Rg, R, A, B, F, P, H, K>(
    module: &Module<BE>,
    res: &mut R,
    a: &A,
    b: &B,
    negate: bool,
    composite: &SignComposite<F, P>,
    tsk: &H,
    keys: &K,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Rg: SignRingOps<BE>,
    Module<BE>: CKKSSubOps<BE, Rg> + CKKSAddOps<BE, Rg> + CKKSCopyOps<BE, Rg> + CKKSPow2Ops<BE, Rg> + CKKSNegOps<BE, Rg>,
    Module<BE>: CKKSPolynomialEvaluationOps<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
    H: GetTensorKey<BE, Rg>,
    K: GetAutomorphismKey<BE, Rg>,
{
    ensure_ciphertext(if negate { "ckks_lt" } else { "ckks_gt" }, a)?;
    scratch.scope(|scratch_local| {
        let (mut diff, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(a);
        module.ckks_sub_into(&mut diff, a, b, &mut scratch_local)?;
        if negate {
            module.ckks_neg_assign(&mut diff)?;
        }
        ckks_sign_into(module, true, res, &diff, composite, tsk, keys, &mut scratch_local)
    })
}
