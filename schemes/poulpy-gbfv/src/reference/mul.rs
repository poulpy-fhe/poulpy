//! Reference GBFV multiplication, composed of core operations.
//!
//! A ciphertext holding `m / t + e` times an integer polynomial `r` holds
//! `r m / t + r e`, and `r m / t` is `(r m mod t) / t` modulo 1, so the product encrypts
//! `r m` modulo `t` with the noise `r e`, with no scaling. The plaintext is therefore
//! reduced first to the representative `round(t y)` of its message `y = round_k(pt tau)`,
//! whose coefficients are at most about `|t|_1 / 2`, and prepared once; each multiplication
//! is then one prepared product of the ciphertext by it.
//!
//! Two ciphertexts multiply as in BFV: `t` times the tensor of their lifts, reduced modulo 1,
//! encrypts `m_a m_b` modulo `t`. As `t` is a polynomial, not a power of two, it cannot be a
//! shift of the tensor: the first ciphertext is multiplied by `t 2^-t_k` without wrapping,
//! at `t_k` bits more precision, and the tensor taken at the offset `t_k`, which multiplies
//! it by `2^t_k` and reduces it modulo 1, so by `t` exactly.

use anyhow::Result;
use poulpy_core::{
    GLWEAdd, GLWEMulPreparedPlainSum, GLWENormalize, GLWEPreparedTensoring, GLWERotate, GLWETensoring, ScratchArenaTakeGLWE,
    ScratchArenaTakeGLWEPlaintext,
    api::{GLWEBytesOf, GLWEPlaintextBytesOf},
    gadget::cnv_offset_to_limb_offset,
    glwe_left_operand_prepare, glwe_left_operand_prepare_tmp_bytes, glwe_right_operand_prepare,
    glwe_right_operand_prepare_tmp_bytes,
    layouts::{
        Base2K, GGLWEInfos, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, LWEInfos, TorusPrecision,
    },
};
use poulpy_hal::{
    api::{
        CnvOps, CnvPVecBytesOf, ModuleN, ScratchArenaTakeCnvPVecL, ScratchArenaTakeCnvPVecR, ScratchArenaTakeVecZnxBig,
        VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes,
    },
    layouts::{
        Backend, CnvPVecLToBackendRef, CnvPVecRToBackendRef, Module, PrepareHint, ScratchArena, Standard, VecZnxBigToBackendMut,
        VecZnxBigToBackendRef, vec_znx_backend_ref_from_ref,
    },
};

use crate::{
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVLeftOperandPreparedToBackendMut,
        GBFVLeftOperandPreparedToBackendRef, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
        GBFVPlaintextScaledToBackendRef, GBFVPlaintextToBackendRef, GBFVRightOperandPrepared, SPARSE_T_MAX_TERMS,
        validation::{
            check_left_operand_prepare_operands, check_mul_operands, check_mul_prepared_operands, check_mul_pt_operands,
            check_plaintext_prepare_operands, check_right_operand_prepare_scaled_operands, check_scratch, check_tensor_key,
        },
    },
    reference::encryption::{scale, scale_tmp_bytes, times_t, times_t_tmp_bytes},
};

/// Reference bodies of [`GBFVMulImpl`](crate::oep::GBFVMulImpl), which
/// [`impl_gbfv_mul_reference_full!`](crate::impl_gbfv_mul_reference_full) forwards to; an
/// override reproduces them bit for bit.
pub trait GBFVMulReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_right_operand_prepare_reference`] for a plaintext of the layout of
    /// `pt_infos` through a plaintext modulus prepared at the layout of `ptxt_mod_infos`: the
    /// message beside the larger of its product by the inverse of `t` and the reduced plaintext
    /// with its product by `t` or its preparation.
    fn gbfv_right_operand_prepare_tmp_bytes_reference<P, M>(&self, pt_infos: &P, ptxt_mod_infos: &M) -> usize
    where
        P: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        Self: GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + GLWEPlaintextBytesOf<BE>
            + Sized,
    {
        let y = ptxt_mod_infos.scaled_layout();
        let reduce: usize = multiplier_from_message_tmp_bytes(self, &y, ptxt_mod_infos);
        BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&y))
            .checked_add(scale_tmp_bytes(self, pt_infos, ptxt_mod_infos).max(reduce))
            .expect("gbfv plaintext preparation: scratch size overflows usize")
    }

    /// Prepares the plaintext `pt` into `res` as the multiplier of the ciphertexts under the
    /// plaintext modulus `t` of `ptxt_mod`, on the backend: `y = round_k(pt tau)`, the message
    /// encryption scales `pt` into; `x = round(t y)`, the product decryption takes of the
    /// phase, an integer polynomial congruent to `pt` modulo `t` on the width of `t`; then `x`
    /// prepared as a right operand into `res`, which records `t`. Refuses, before writing,
    /// the operands
    /// [`GBFVRightOperandPreparedFactory::gbfv_right_operand_prepare`](crate::api::GBFVRightOperandPreparedFactory::gbfv_right_operand_prepare)
    /// documents.
    fn gbfv_right_operand_prepare_reference<P>(
        &self,
        res: &mut GBFVRightOperandPrepared<BE>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<BE>,
        Self: GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + GLWEPlaintextBytesOf<BE>
            + Sized,
    {
        const OP: &str = "gbfv_right_operand_prepare";
        let recorded = check_plaintext_prepare_operands(OP, "prepared", &*res, ptxt_mod.t_layout(), pt, ptxt_mod)?.clone();
        check_scratch(
            OP,
            self.gbfv_right_operand_prepare_tmp_bytes_reference(pt, ptxt_mod),
            scratch.available(),
        )?;
        let (mut y, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(&ptxt_mod.scaled_layout());
        scale(self, &mut y, pt, ptxt_mod, &mut rest.borrow());
        multiplier_from_message(self, res, &y, ptxt_mod, &mut rest);
        res.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Scratch of [`Self::gbfv_right_operand_prepare_scaled_reference`] through a plaintext
    /// modulus prepared at the layout of `ptxt_mod_infos`: `round(t y)` beside the larger of its
    /// product and its preparation.
    fn gbfv_right_operand_prepare_scaled_tmp_bytes_reference<M>(&self, ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos,
        Self: GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + GLWEPlaintextBytesOf<BE>
            + Sized,
    {
        multiplier_from_message_tmp_bytes(self, &ptxt_mod_infos.scaled_layout(), ptxt_mod_infos)
    }

    /// Prepares the scaled plaintext `pt`, a message `y` on the torus, into `res` as the
    /// multiplier of the ciphertexts under the plaintext modulus `t` of `ptxt_mod`: the last
    /// step of [`Self::gbfv_right_operand_prepare_reference`], `x = round(t y)` prepared as a right
    /// operand. `res` records `t`. Refuses, before writing, the operands
    /// [`GBFVRightOperandPreparedFactory::gbfv_right_operand_prepare_scaled`](crate::api::GBFVRightOperandPreparedFactory::gbfv_right_operand_prepare_scaled)
    /// documents.
    fn gbfv_right_operand_prepare_scaled_reference<P>(
        &self,
        res: &mut GBFVRightOperandPrepared<BE>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextScaledToBackendRef<BE>,
        Self: GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + GLWEPlaintextBytesOf<BE>
            + Sized,
    {
        const OP: &str = "gbfv_right_operand_prepare_scaled";
        let recorded = check_right_operand_prepare_scaled_operands(OP, &*res, pt, ptxt_mod)?.clone();
        check_scratch(
            OP,
            self.gbfv_right_operand_prepare_scaled_tmp_bytes_reference(ptxt_mod),
            scratch.available(),
        )?;
        multiplier_from_message(self, res, pt, ptxt_mod, scratch);
        res.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Scratch of [`Self::gbfv_mul_pt_reference`] and
    /// [`Self::gbfv_mul_pt_assign_reference`] for a destination of the layout of `res_infos`,
    /// a ciphertext of the layout of `a_infos` (the destination's for the assignment) and a
    /// prepared plaintext of the layout of `pt_infos`: the prepared ciphertext beside the
    /// larger of its preparation and the product.
    fn gbfv_mul_pt_tmp_bytes_reference<R, A, P>(&self, res_infos: &R, a_infos: &A, pt_infos: &P) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        P: GLWEInfos,
        Self: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE> + Sized,
    {
        mul_integer_tmp_bytes(self, res_infos, a_infos, pt_infos.size(), false)
    }

    /// Writes `a pt` into `res`: `a`, prepared as a left operand at its precision, normalized
    /// first if it is not canonical, then one prepared product by the reduced plaintext at
    /// the offset of its width, which multiplies by it exactly; the product is normalized
    /// into `res` at its precision. `res` records `t` and no noise estimate. Refuses, before
    /// writing, the operands
    /// [`GBFVMulOps::gbfv_mul_pt`](crate::api::GBFVMulOps::gbfv_mul_pt) documents.
    fn gbfv_mul_pt_reference<D, A>(
        &self,
        res: &mut D,
        a: &A,
        pt: &GBFVRightOperandPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        Self: ModuleN + GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE> + Sized,
    {
        const OP: &str = "gbfv_mul_pt";
        let recorded = check_mul_pt_operands(OP, self.n(), &*res, a, pt)?.clone();
        check_scratch(OP, self.gbfv_mul_pt_tmp_bytes_reference(&*res, a, pt), scratch.available())?;
        // The offset of an integer operand is its width: the product keeps the scale of the ciphertext.
        mul_integer(self, pt.k().as_usize(), res, a, pt, pt.size(), pt.base2k(), false, scratch);
        res.set_noise(None);
        res.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Multiplies `res` by `pt` in place, as [`Self::gbfv_mul_pt_reference`] does with
    /// `res` as its ciphertext, which is prepared before the product overwrites it. `res`
    /// keeps no noise estimate. Refuses, before writing, the operands
    /// [`GBFVMulOps::gbfv_mul_pt_assign`](crate::api::GBFVMulOps::gbfv_mul_pt_assign)
    /// documents.
    fn gbfv_mul_pt_assign_reference<D>(
        &self,
        res: &mut D,
        pt: &GBFVRightOperandPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        Self: ModuleN + GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE> + Sized,
    {
        const OP: &str = "gbfv_mul_pt_assign";
        check_mul_pt_operands(OP, self.n(), &*res, &*res, pt)?;
        check_scratch(
            OP,
            self.gbfv_mul_pt_tmp_bytes_reference(&*res, &*res, pt),
            scratch.available(),
        )?;
        let (a_size, a_k): (usize, usize) = (res.size(), res.k().as_usize());
        let (mut a_prepared, mut rest) = scratch.borrow().take_cnv_pvec_left_scratch(
            res.n().as_usize(),
            res.rank().as_usize() + 1,
            a_size,
            PrepareHint::OneShot,
        );
        glwe_left_operand_prepare(self, &mut a_prepared, &*res, a_k, &mut rest.borrow());
        product(
            self,
            pt.k().as_usize(),
            res,
            &a_prepared,
            a_size,
            pt,
            pt.size(),
            pt.base2k(),
            false,
            &mut rest,
        );
        res.set_noise(None);
        Ok(())
    }

    /// Scratch of [`Self::gbfv_mul_reference`] and [`Self::gbfv_mul_assign_reference`]
    /// for a destination of the layout of `res_infos`, ciphertexts of the layouts of
    /// `a_infos` (the destination's for the assignment) and `b_infos`, a plaintext modulus
    /// prepared at the layout of `ptxt_mod_infos` and the tensor key of `tsk`: the scaled first
    /// ciphertext beside the larger of its product by `t` and the one-pass product.
    fn gbfv_mul_tmp_bytes_reference<R, A, B, M, T>(
        &self,
        res_infos: &R,
        a_infos: &A,
        b_infos: &B,
        ptxt_mod_infos: &M,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos,
        Self: GLWEMulPreparedPlainSum<BE>
            + VecZnxBigNormalize<BE>
            + VecZnxBigNormalizeTmpBytes
            + GLWERotate<BE>
            + GLWEAdd<BE>
            + GLWETensoring<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + Sized,
    {
        mul_tmp_bytes(self, res_infos, a_infos, b_infos, ptxt_mod_infos, tsk, true)
    }

    /// Writes `a b` into `res`, on the backend: `a' = t a 2^-t_k`, the core
    /// `glwe_mul_prepared_plain_sum` of `a`, prepared as a left operand, by the prepared `t`
    /// of `ptxt_mod` at the offset 0, normalized exactly at the precision `k_a + t_k`, as
    /// `|t a| < 2^(t_k - 1)` does not wrap; then the core one-pass `glwe_mul_relinearize` of
    /// `a'` and `b` at the offset `t_k`, which multiplies their tensor by `2^t_k`, so by `t`
    /// the tensor of `a` and `b`, reduces it modulo 1, rounds it at the precision of `res` and
    /// relinearizes it with `tsk`. `res` records `t` and no noise estimate. Refuses, before
    /// writing, the operands [`GBFVMulOps::gbfv_mul`](crate::api::GBFVMulOps::gbfv_mul)
    /// documents.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_mul_reference<D, A, B, H>(
        &self,
        res: &mut D,
        a: &A,
        b: &B,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        B: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE>,
        Self: ModuleN
            + GLWEMulPreparedPlainSum<BE>
            + VecZnxBigNormalize<BE>
            + VecZnxBigNormalizeTmpBytes
            + GLWERotate<BE>
            + GLWEAdd<BE>
            + GLWETensoring<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + Sized,
    {
        const OP: &str = "gbfv_mul";
        let recorded = check_mul_operands(OP, self.n(), &*res, a, b, ptxt_mod)?.clone();
        let key = check_tensor_key(OP, &*res, tsk, ptxt_mod.scaled_by_t_layout(a).k().max(b.k()))?;
        check_scratch(
            OP,
            self.gbfv_mul_tmp_bytes_reference(&*res, a, b, ptxt_mod, &key),
            scratch.available(),
        )?;
        mul(self, res, a, b, ptxt_mod, tsk, scratch);
        res.set_noise(None);
        res.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Multiplies `res` by `a` in place, as [`Self::gbfv_mul_reference`] does with `res`
    /// as its first ciphertext, which is scaled by `t` into the arena before the product
    /// overwrites it. `res` keeps no noise estimate. Refuses, before writing, the operands
    /// [`GBFVMulOps::gbfv_mul_assign`](crate::api::GBFVMulOps::gbfv_mul_assign) documents.
    fn gbfv_mul_assign_reference<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE>,
        Self: ModuleN
            + GLWEMulPreparedPlainSum<BE>
            + VecZnxBigNormalize<BE>
            + VecZnxBigNormalizeTmpBytes
            + GLWERotate<BE>
            + GLWEAdd<BE>
            + GLWETensoring<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + Sized,
    {
        const OP: &str = "gbfv_mul_assign";
        check_mul_operands(OP, self.n(), &*res, &*res, a, ptxt_mod)?;
        let key = check_tensor_key(OP, &*res, tsk, ptxt_mod.scaled_by_t_layout(&*res).k().max(a.k()))?;
        check_scratch(
            OP,
            self.gbfv_mul_tmp_bytes_reference(&*res, &*res, a, ptxt_mod, &key),
            scratch.available(),
        )?;
        let (mut scaled, mut rest) = scratch.borrow().take_glwe_scratch(&ptxt_mod.scaled_by_t_layout(&*res));
        scale_by_t(self, &mut scaled, &*res, ptxt_mod, &mut rest.borrow());
        let res_k: TorusPrecision = res.k();
        self.glwe_mul_relinearize(ptxt_mod.t_k().as_usize(), res, res_k, &scaled, a, tsk, &mut rest);
        res.set_noise(None);
        Ok(())
    }

    /// Scratch of [`Self::gbfv_square_reference`] and
    /// [`Self::gbfv_square_assign_reference`]: that of the product of `a` by itself, with the
    /// scaled copy of `a` as the left factor of the one-pass product, as the square takes it, or
    /// as the right one, as the assignment takes it, whichever is larger.
    fn gbfv_square_tmp_bytes_reference<R, A, M, T>(&self, res_infos: &R, a_infos: &A, ptxt_mod_infos: &M, tsk: &T) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos,
        Self: GLWEMulPreparedPlainSum<BE>
            + VecZnxBigNormalize<BE>
            + VecZnxBigNormalizeTmpBytes
            + GLWERotate<BE>
            + GLWEAdd<BE>
            + GLWETensoring<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + Sized,
    {
        mul_tmp_bytes(self, res_infos, a_infos, a_infos, ptxt_mod_infos, tsk, true).max(mul_tmp_bytes(
            self,
            res_infos,
            a_infos,
            a_infos,
            ptxt_mod_infos,
            tsk,
            false,
        ))
    }

    /// Writes `a^2` into `res`: [`Self::gbfv_mul_reference`] of `a` by itself. The two
    /// factors of the one-pass product differ, `t a 2^-t_k` and `a`, so the core squaring does
    /// not apply. Refuses, before writing, the operands
    /// [`GBFVMulOps::gbfv_square`](crate::api::GBFVMulOps::gbfv_square) documents.
    fn gbfv_square_reference<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE>,
        Self: ModuleN
            + GLWEMulPreparedPlainSum<BE>
            + VecZnxBigNormalize<BE>
            + VecZnxBigNormalizeTmpBytes
            + GLWERotate<BE>
            + GLWEAdd<BE>
            + GLWETensoring<BE>
            + GLWEPreparedTensoring<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + Sized,
    {
        const OP: &str = "gbfv_square";
        let recorded = check_mul_operands(OP, self.n(), &*res, a, a, ptxt_mod)?.clone();
        let key = check_tensor_key(OP, &*res, tsk, ptxt_mod.scaled_by_t_layout(a).k().max(a.k()))?;
        check_scratch(
            OP,
            self.gbfv_square_tmp_bytes_reference(&*res, a, ptxt_mod, &key),
            scratch.available(),
        )?;
        mul(self, res, a, a, ptxt_mod, tsk, scratch);
        res.set_noise(None);
        res.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Squares `res` in place: `t res 2^-t_k` into the arena, then the core one-pass
    /// `glwe_mul_relinearize_assign` at the offset `t_k`, with `res` as the left factor and
    /// the scaled copy as the right one. `res` keeps no noise estimate. Refuses, before
    /// writing, the operands
    /// [`GBFVMulOps::gbfv_square_assign`](crate::api::GBFVMulOps::gbfv_square_assign)
    /// documents.
    fn gbfv_square_assign_reference<D, H>(
        &self,
        res: &mut D,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        H: GetTensorKey<BE>,
        Self: ModuleN
            + GLWEMulPreparedPlainSum<BE>
            + VecZnxBigNormalize<BE>
            + VecZnxBigNormalizeTmpBytes
            + GLWERotate<BE>
            + GLWEAdd<BE>
            + GLWETensoring<BE>
            + GLWEPreparedTensoring<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + Sized,
    {
        const OP: &str = "gbfv_square_assign";
        check_mul_operands(OP, self.n(), &*res, &*res, &*res, ptxt_mod)?;
        let key = check_tensor_key(OP, &*res, tsk, ptxt_mod.scaled_by_t_layout(&*res).k().max(res.k()))?;
        check_scratch(
            OP,
            self.gbfv_square_tmp_bytes_reference(&*res, &*res, ptxt_mod, &key),
            scratch.available(),
        )?;
        let (mut scaled, mut rest) = scratch.borrow().take_glwe_scratch(&ptxt_mod.scaled_by_t_layout(&*res));
        scale_by_t(self, &mut scaled, &*res, ptxt_mod, &mut rest.borrow());
        let res_k: TorusPrecision = res.k();
        self.glwe_mul_relinearize_assign(ptxt_mod.t_k().as_usize(), res, res_k, &scaled, tsk, &mut rest);
        res.set_noise(None);
        Ok(())
    }

    /// Scratch of [`Self::gbfv_left_operand_prepare_reference`] for a ciphertext of the layout
    /// of `ct_infos` and a plaintext modulus prepared at the layout of `ptxt_mod_infos`: the
    /// scaled ciphertext beside the larger of its product by `t` and its preparation.
    fn gbfv_left_operand_prepare_tmp_bytes_reference<C, M>(&self, ct_infos: &C, ptxt_mod_infos: &M) -> usize
    where
        C: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        Self: GLWEMulPreparedPlainSum<BE>
            + VecZnxBigNormalize<BE>
            + VecZnxBigNormalizeTmpBytes
            + GLWERotate<BE>
            + GLWEAdd<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + Sized,
    {
        let scaled: GLWELayout = ptxt_mod_infos.scaled_by_t_layout(ct_infos);
        let steps: usize = scale_by_t_tmp_bytes(self, ct_infos, ptxt_mod_infos).max(glwe_left_operand_prepare_tmp_bytes(
            self,
            scaled.size(),
            &scaled,
        ));
        BE::scratch_aligned(self.glwe_bytes_of_from_infos(&scaled))
            .checked_add(steps)
            .expect("gbfv ciphertext preparation: scratch size overflows usize")
    }

    /// Prepares the ciphertext `a` into `res` as a factor of ciphertext multiplications, on
    /// the backend: `t a 2^-t_k`, as [`Self::gbfv_mul_reference`] scales its first
    /// operand, prepared as a left operand at the precision `k + t_k`; `res` records `t`.
    /// Refuses, before writing, the operands
    /// [`GBFVLeftOperandPreparedFactory::gbfv_left_operand_prepare`](crate::api::GBFVLeftOperandPreparedFactory::gbfv_left_operand_prepare)
    /// documents.
    fn gbfv_left_operand_prepare_reference<R, A>(
        &self,
        res: &mut R,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GBFVLeftOperandPreparedToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        Self: ModuleN
            + GLWEMulPreparedPlainSum<BE>
            + VecZnxBigNormalize<BE>
            + VecZnxBigNormalizeTmpBytes
            + GLWERotate<BE>
            + GLWEAdd<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + Sized,
    {
        const OP: &str = "gbfv_left_operand_prepare";
        let recorded = check_left_operand_prepare_operands(OP, self.n(), &*res, a, ptxt_mod)?.clone();
        check_scratch(
            OP,
            self.gbfv_left_operand_prepare_tmp_bytes_reference(a, ptxt_mod),
            scratch.available(),
        )?;
        let (mut scaled, mut rest) = scratch.borrow().take_glwe_scratch(&ptxt_mod.scaled_by_t_layout(a));
        scale_by_t(self, &mut scaled, a, ptxt_mod, &mut rest.borrow());
        let scaled_k: usize = scaled.k().as_usize();
        glwe_left_operand_prepare(self, res, &scaled, scaled_k, &mut rest);
        res.record_ptxt_mod(recorded);
        Ok(())
    }

    /// Scratch of [`Self::gbfv_mul_prepared_reference`] and
    /// [`Self::gbfv_mul_prepared_assign_reference`] for a destination of the layout of
    /// `res_infos`, a ciphertext of the layout of `a_infos` (the destination's for the
    /// assignment), a ciphertext of the layout of `b_infos` prepared through a plaintext modulus
    /// prepared at the layout of `ptxt_mod_infos`, and the tensor key of `tsk`: the ciphertext
    /// prepared as a right operand beside the larger of its preparation and the one-pass
    /// product.
    fn gbfv_mul_prepared_tmp_bytes_reference<R, A, B, M, T>(
        &self,
        res_infos: &R,
        a_infos: &A,
        b_infos: &B,
        ptxt_mod_infos: &M,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos,
        Self: GLWEPreparedTensoring<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE> + Sized,
    {
        mul_prepared_tmp_bytes(self, res_infos, a_infos, &ptxt_mod_infos.scaled_by_t_layout(b_infos), tsk)
    }

    /// Writes `a b` into `res`, `b` prepared by [`Self::gbfv_left_operand_prepare_reference`]:
    /// `a` prepared as a right operand at its precision, then the core one-pass
    /// `glwe_mul_prepared_relinearize_sum` of the one pair at the offset `t_k`, which is
    /// [`Self::gbfv_mul_reference`] of `b` by `a`, bit for bit. `res` records `t` and no
    /// noise estimate. Refuses, before writing, the operands
    /// [`GBFVMulOps::gbfv_mul_prepared`](crate::api::GBFVMulOps::gbfv_mul_prepared)
    /// documents.
    fn gbfv_mul_prepared_reference<D, A, B, H>(
        &self,
        res: &mut D,
        a: &A,
        b: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        B: GBFVLeftOperandPreparedToBackendRef<BE>,
        H: GetTensorKey<BE>,
        Self: ModuleN + GLWEPreparedTensoring<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE> + Sized,
    {
        const OP: &str = "gbfv_mul_prepared";
        let recorded = check_mul_prepared_operands::<BE, _, _, _>(OP, self.n(), &*res, a, b)?.clone();
        let key = check_tensor_key(OP, &*res, tsk, b.scaled_k().max(a.k()))?;
        check_scratch(
            OP,
            mul_prepared_tmp_bytes(self, &*res, a, &b.scaled_layout(), &key),
            scratch.available(),
        )?;
        mul_prepared(self, res, a, b, tsk, scratch);
        res.set_noise(None);
        res.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Multiplies `res` by the prepared ciphertext `b` in place, as
    /// [`Self::gbfv_mul_prepared_reference`] does with `res` as its ciphertext, which is
    /// prepared before the product overwrites it. `res` keeps no noise estimate. Refuses,
    /// before writing, the operands
    /// [`GBFVMulOps::gbfv_mul_prepared_assign`](crate::api::GBFVMulOps::gbfv_mul_prepared_assign)
    /// documents.
    fn gbfv_mul_prepared_assign_reference<D, B, H>(
        &self,
        res: &mut D,
        b: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        B: GBFVLeftOperandPreparedToBackendRef<BE>,
        H: GetTensorKey<BE>,
        Self: ModuleN + GLWEPreparedTensoring<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE> + Sized,
    {
        const OP: &str = "gbfv_mul_prepared_assign";
        check_mul_prepared_operands::<BE, _, _, _>(OP, self.n(), &*res, &*res, b)?;
        let key = check_tensor_key(OP, &*res, tsk, b.scaled_k().max(res.k()))?;
        check_scratch(
            OP,
            mul_prepared_tmp_bytes(self, &*res, &*res, &b.scaled_layout(), &key),
            scratch.available(),
        )?;
        let (a_size, a_k): (usize, TorusPrecision) = (res.size(), res.k());
        let (mut a_prepared, mut rest) = scratch.borrow().take_cnv_pvec_right_scratch(
            res.n().as_usize(),
            res.rank().as_usize() + 1,
            a_size,
            PrepareHint::OneShot,
        );
        glwe_right_operand_prepare(self, &mut a_prepared, &*res, a_k.as_usize(), &mut rest.borrow());
        self.glwe_mul_prepared_relinearize_sum(
            b.t_k().as_usize(),
            res,
            a_k,
            [b],
            b.scaled_size(),
            b.scaled_k(),
            [&a_prepared],
            a_size,
            a_k,
            tsk,
            &mut rest,
        );
        res.set_noise(None);
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVMulReference<BE> for Module<BE> {}

/// Scratch of [`mul_prepared`] into a destination of the layout of `res_infos`, of a ciphertext
/// of the layout of `a_infos` by a prepared left operand holding a scaled ciphertext of the layout
/// `b_scaled`, with the tensor key of `tsk`: the ciphertext prepared as a right operand beside
/// the larger of its preparation and the one-pass product.
fn mul_prepared_tmp_bytes<BE, M, R, A, T>(module: &M, res_infos: &R, a_infos: &A, b_scaled: &GLWELayout, tsk: &T) -> usize
where
    BE: Backend,
    M: GLWEPreparedTensoring<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE>,
    R: GLWEInfos,
    A: GLWEInfos,
    T: GGLWEInfos,
{
    let a_size: usize = a_infos.size();
    let a_prepared: usize = module.cnv_pvec_right_bytes_of(
        a_infos.n().as_usize(),
        a_infos.rank().as_usize() + 1,
        a_size,
        PrepareHint::OneShot,
    );
    let tensor_k: TorusPrecision = b_scaled.k().max(a_infos.k());
    let steps: usize = glwe_right_operand_prepare_tmp_bytes(module, a_size, a_infos)
        .max(module.glwe_mul_prepared_relinearize_sum_tmp_bytes(res_infos, b_scaled.size(), a_size, tensor_k, tsk));
    BE::scratch_aligned(a_prepared)
        .checked_add(steps)
        .expect("gbfv multiplication: scratch size overflows usize")
}

/// Writes into `res`, or adds to it with `accumulate`, the product of `a` by the prepared
/// integer polynomial `b`, on `b_size` limbs, at `cnv_offset`: `a` prepared as a left operand
/// at its precision, then [`product`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn mul_integer<BE, M, R, A, BP>(
    module: &M,
    cnv_offset: usize,
    res: &mut R,
    a: &A,
    b: &BP,
    b_size: usize,
    base2k: Base2K,
    accumulate: bool,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + GLWENormalize<BE>,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
    BP: CnvPVecRToBackendRef<BE>,
{
    let a_size: usize = a.size();
    let (mut a_prepared, mut rest) =
        scratch
            .borrow()
            .take_cnv_pvec_left_scratch(a.n().as_usize(), a.rank().as_usize() + 1, a_size, PrepareHint::OneShot);
    glwe_left_operand_prepare(module, &mut a_prepared, a, a.k().as_usize(), &mut rest.borrow());
    product(
        module,
        cnv_offset,
        res,
        &a_prepared,
        a_size,
        b,
        b_size,
        base2k,
        accumulate,
        &mut rest,
    );
}

/// Scratch of [`mul_integer`] of a ciphertext of the layout of `a_infos` into one of the
/// layout of `res_infos`, by an operand of `b_size` limbs.
pub(crate) fn mul_integer_tmp_bytes<BE, M, R, A>(module: &M, res_infos: &R, a_infos: &A, b_size: usize, accumulate: bool) -> usize
where
    BE: Backend,
    M: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE>,
    R: GLWEInfos,
    A: GLWEInfos,
{
    let a_size: usize = a_infos.size();
    let a_prepared: usize = module.cnv_pvec_left_bytes_of(
        a_infos.n().as_usize(),
        a_infos.rank().as_usize() + 1,
        a_size,
        PrepareHint::OneShot,
    );
    let product: usize = if accumulate {
        module.glwe_mul_prepared_plain_sum_add_tmp_bytes(res_infos, a_size, b_size)
    } else {
        module.glwe_mul_prepared_plain_sum_tmp_bytes(res_infos, a_size, b_size)
    };
    let product: usize = glwe_left_operand_prepare_tmp_bytes(module, a_size, a_infos).max(product);
    BE::scratch_aligned(a_prepared)
        .checked_add(product)
        .expect("gbfv multiplication: scratch size overflows usize")
}

/// Writes into `res` the product of the prepared ciphertext `a_prepared`, on `a_size` limbs,
/// by the prepared integer polynomial `b`, on `b_size` limbs, at `cnv_offset`: `a b`
/// times `2^(cnv_offset - b_k)`, `b_k` the width `b` was prepared at, normalized into `res`,
/// or, with `accumulate`, added to `res` before that one normalization.
#[allow(clippy::too_many_arguments)]
fn product<BE, M, R, AP, BP>(
    module: &M,
    cnv_offset: usize,
    res: &mut R,
    a_prepared: &AP,
    a_size: usize,
    b: &BP,
    b_size: usize,
    base2k: Base2K,
    accumulate: bool,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE>,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    AP: CnvPVecLToBackendRef<BE>,
    BP: CnvPVecRToBackendRef<BE>,
{
    if accumulate {
        module.glwe_mul_prepared_plain_sum_add(cnv_offset, res, &[a_prepared], a_size, &[b], b_size, &[1], base2k, scratch);
    } else {
        module.glwe_mul_prepared_plain_sum(cnv_offset, res, &[a_prepared], a_size, &[b], b_size, &[1], base2k, scratch);
    }
}

/// Scratch of [`scale_by_t`] for a ciphertext of the layout of `a_infos` through a plaintext
/// modulus prepared at the layout of `ptxt_mod_infos`: the larger of its two paths, as the
/// layout does not fix the number of terms of `t` that selects one.
fn scale_by_t_tmp_bytes<BE, M, A, Q>(module: &M, a_infos: &A, ptxt_mod_infos: &Q) -> usize
where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE>
        + CnvOps<BE>
        + CnvPVecBytesOf
        + VecZnxBigNormalizeTmpBytes
        + GLWENormalize<BE>
        + GLWEBytesOf<BE>,
    A: GLWEInfos,
    Q: GBFVPlaintextModulusPreparedInfos,
{
    scale_by_t_sparse_tmp_bytes(module, a_infos, ptxt_mod_infos).max(scale_by_t_dense_tmp_bytes(module, a_infos, ptxt_mod_infos))
}

/// Scratch of [`scale_by_t_dense`] for a ciphertext of the layout of `a_infos` through a
/// plaintext modulus prepared at the layout of `ptxt_mod_infos`.
pub(crate) fn scale_by_t_dense_tmp_bytes<BE, M, A, Q>(module: &M, a_infos: &A, ptxt_mod_infos: &Q) -> usize
where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE>,
    A: GLWEInfos,
    Q: GBFVPlaintextModulusPreparedInfos,
{
    mul_integer_tmp_bytes(
        module,
        &ptxt_mod_infos.scaled_by_t_layout(a_infos),
        a_infos,
        ptxt_mod_infos.t_layout().size(),
        false,
    )
}

/// Writes `t a 2^-t_k` into `res`, of the layout [`scaled_by_t`], exactly, as
/// `|t a| < 2^(t_k - 1)`: term by term in the coefficient domain when `t` has at most
/// [`SPARSE_T_MAX_TERMS`] terms ([`scale_by_t_sparse`]), otherwise one product by the
/// prepared `t` at the offset 0 ([`scale_by_t_dense`]). Both normalize the same integer
/// polynomial at the precision of `res`.
fn scale_by_t<BE, M, R, A>(
    module: &M,
    res: &mut R,
    a: &A,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE> + GLWERotate<BE> + CnvOps<BE> + VecZnxBigNormalize<BE> + GLWENormalize<BE>,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
{
    if ptxt_mod.t_terms().len() <= SPARSE_T_MAX_TERMS {
        scale_by_t_sparse(module, res, a, ptxt_mod, scratch);
    } else {
        scale_by_t_dense(module, res, a, ptxt_mod, scratch);
    }
}

/// [`scale_by_t`] through the transform domain: the product of `a` by the prepared `t` at the
/// offset 0.
pub(crate) fn scale_by_t_dense<BE, M, R, A>(
    module: &M,
    res: &mut R,
    a: &A,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + GLWENormalize<BE>,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
{
    mul_integer(
        module,
        0,
        res,
        a,
        ptxt_mod.t(),
        ptxt_mod.t_layout().size(),
        ptxt_mod.base2k(),
        false,
        scratch,
    );
}

/// Scratch of [`scale_by_t_sparse`] for a ciphertext of the layout of `a_infos` through a
/// plaintext modulus prepared at the layout of `ptxt_mod_infos`: `a` normalized and one
/// rotation of it per term of a non-zero exponent, [`SPARSE_T_MAX_TERMS`] at most, beside the
/// larger of a normalization and the accumulator with the larger of its products and its
/// normalization.
pub(crate) fn scale_by_t_sparse_tmp_bytes<BE, M, A, Q>(module: &M, a_infos: &A, ptxt_mod_infos: &Q) -> usize
where
    BE: Backend<ZnxWord = i64>,
    M: CnvOps<BE> + VecZnxBigNormalizeTmpBytes + GLWENormalize<BE> + GLWEBytesOf<BE>,
    A: GLWEInfos,
    Q: GBFVPlaintextModulusPreparedInfos,
{
    let a_bytes: usize = BE::scratch_aligned(module.glwe_bytes_of_from_infos(a_infos));
    let (a_size, t_size): (usize, usize) = (a_infos.size(), ptxt_mod_infos.t_layout().size());
    let acc_size: usize = a_size
        .checked_add(t_size)
        .expect("gbfv multiplication: limb count overflows usize");
    let accumulate: Option<usize> = BE::scratch_aligned(BE::vec_znx_big_bytes_of(a_infos.n().as_usize(), 1, acc_size))
        .checked_add(
            module
                .cnv_by_const_apply_tmp_bytes(0, acc_size, a_size, t_size)
                .max(module.cnv_by_const_apply_add_tmp_bytes(0, acc_size, a_size, t_size))
                .max(module.vec_znx_big_normalize_tmp_bytes()),
        );
    [
        Some(a_bytes),
        SPARSE_T_MAX_TERMS.checked_mul(a_bytes),
        accumulate.map(|accumulate| module.glwe_normalize_tmp_bytes().max(accumulate)),
    ]
    .into_iter()
    .try_fold(0usize, |sum, bytes| sum.checked_add(bytes?))
    .expect("gbfv multiplication: scratch size overflows usize")
}

/// [`scale_by_t`] in the coefficient domain, for a sparse `t = sum_i c_i X^(e_i)`: per column,
/// the terms `c_i X^(e_i) a 2^-t_k`, each the core `glwe_rotate` of `a` by `e_i` times the
/// coefficient `c_i` of `t` at the offset 0 (as core's `glwe_mul_plain` by a constant places it), accumulated with `cnv_by_const_apply` and
/// `cnv_by_const_apply_add`, then normalized once at the precision of `res`, exact. `a`, and a
/// rotation that is not canonical, is normalized first, as core's `glwe_mul_plain` by a constant reads it.
pub(crate) fn scale_by_t_sparse<BE, M, R, A>(
    module: &M,
    res: &mut R,
    a: &A,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<ZnxWord = i64>,
    M: GLWERotate<BE> + GLWENormalize<BE> + CnvOps<BE> + VecZnxBigNormalize<BE>,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
{
    let terms: &[usize] = ptxt_mod.t_terms();
    let (mut normalized, mut rest) = scratch.borrow().take_glwe_scratch(a);
    let canonical: bool = a.is_canonical();
    if !canonical {
        module.glwe_normalize(&mut normalized, a, &mut rest.borrow());
    }
    let mut rotations = Vec::with_capacity(terms.len());
    for &exponent in terms.iter().filter(|&&exponent| exponent != 0) {
        let (mut rotated, mut next) = rest.take_glwe_scratch(a);
        if canonical {
            module.glwe_rotate(exponent as i64, &mut rotated, a);
        } else {
            module.glwe_rotate(exponent as i64, &mut rotated, &normalized);
        }
        if !rotated.is_canonical() {
            module.glwe_normalize_assign(&mut rotated, &mut next.borrow());
        }
        rotations.push(rotated);
        rest = next;
    }

    let base2k: usize = a.base2k().as_usize();
    let res_k: usize = res.k().as_usize();
    // The offset 0 of core's `glwe_mul_plain` by a constant: the product a limb up, normalized back down.
    let (offset_hi, offset_lo) = cnv_offset_to_limb_offset(0, base2k);
    let acc_size: usize = a.size() + ptxt_mod.t_layout().size() - offset_hi;
    let (mut acc, mut rest) = rest.take_vec_znx_big_scratch(a.n().as_usize(), 1, acc_size);
    let a_ref = if canonical {
        a.to_backend_ref()
    } else {
        normalized.to_backend_ref()
    };
    let rotated: Vec<_> = rotations.iter().map(|rotated| rotated.to_backend_ref()).collect();
    let mut rotated_iter = rotated.iter();
    // `a` may be allocated past its precision: the products read its `size()` live limbs only.
    let live: usize = a.size();
    let operands: Vec<_> = terms
        .iter()
        .map(|&exponent| {
            let operand = match exponent {
                0 => a_ref.data(),
                _ => rotated_iter.next().expect("one rotation per non-zero exponent").data(),
            };
            vec_znx_backend_ref_from_ref::<BE, Standard>(operand).window_limbs(0, 1, live)
        })
        .collect();
    // The coefficient of each term, a constant.
    let constants: Vec<_> = ptxt_mod.t_term_coeffs()[..terms.len()]
        .iter()
        .map(|constant| GLWEToBackendRef::<BE>::to_backend_ref(constant))
        .collect();
    let cols: usize = res.rank().as_usize() + 1;
    let mut res_ref = res.to_backend_mut();
    for col in 0..cols {
        for (index, (constant, operand)) in constants.iter().zip(&operands).enumerate() {
            let c = vec_znx_backend_ref_from_ref::<BE, Standard>(constant.data());
            let mut acc = acc.to_backend_mut();
            if index == 0 {
                module.cnv_by_const_apply(offset_hi, &mut acc, 0, operand, col, &c, 0, &mut rest.borrow());
            } else {
                module.cnv_by_const_apply_add(offset_hi, &mut acc, 0, operand, col, &c, 0, &mut rest.borrow());
            }
        }
        module.vec_znx_big_normalize(
            res_ref.data_mut(),
            base2k,
            res_k,
            offset_lo,
            col,
            &acc.to_backend_ref(),
            base2k,
            0,
            &mut rest.borrow(),
        );
    }
    drop(res_ref);
    res.set_canonical(true);
}

/// Scratch of [`mul`] for a destination of the layout of `res_infos`, ciphertexts of the layouts
/// of `a_infos` and `b_infos`, a plaintext modulus prepared at the layout of `ptxt_mod_infos` and
/// the tensor key of `tsk`: the scaled first ciphertext beside the larger of its product by `t`
/// and the one-pass product, with the scaled ciphertext as its left factor when `scaled_left`,
/// as its right one otherwise, as the core query is not symmetric in the factor sizes.
fn mul_tmp_bytes<BE, M, R, A, B, Q, T>(
    module: &M,
    res_infos: &R,
    a_infos: &A,
    b_infos: &B,
    ptxt_mod_infos: &Q,
    tsk: &T,
    scaled_left: bool,
) -> usize
where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE>
        + VecZnxBigNormalizeTmpBytes
        + GLWETensoring<BE>
        + CnvOps<BE>
        + CnvPVecBytesOf
        + GLWENormalize<BE>
        + GLWEBytesOf<BE>,
    R: GLWEInfos,
    A: GLWEInfos,
    B: GLWEInfos,
    Q: GBFVPlaintextModulusPreparedInfos,
    T: GGLWEInfos,
{
    let scaled: GLWELayout = ptxt_mod_infos.scaled_by_t_layout(a_infos);
    let tensor_k: TorusPrecision = scaled.k().max(b_infos.k());
    let (left, right): (usize, usize) = match scaled_left {
        true => (scaled.size(), b_infos.size()),
        false => (b_infos.size(), scaled.size()),
    };
    let one_pass: usize = module.glwe_mul_relinearize_tmp_bytes(res_infos, left, right, tensor_k, tsk);
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(&scaled))
        .checked_add(scale_by_t_tmp_bytes(module, a_infos, ptxt_mod_infos).max(one_pass))
        .expect("gbfv multiplication: scratch size overflows usize")
}

/// Writes `a b` into `res`: [`scale_by_t`] of `a` into the arena, then the one-pass product
/// at the offset `t_k`, rounded at the precision of `res`.
fn mul<BE, M, D, A, B, H>(
    module: &M,
    res: &mut D,
    a: &A,
    b: &B,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE>
        + VecZnxBigNormalize<BE>
        + VecZnxBigNormalizeTmpBytes
        + GLWERotate<BE>
        + GLWEAdd<BE>
        + GLWETensoring<BE>
        + CnvOps<BE>
        + GLWENormalize<BE>,
    D: GLWEToBackendMut<BE> + GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
    B: GLWEToBackendRef<BE> + GLWEInfos,
    H: GetTensorKey<BE>,
{
    let (mut scaled, mut rest) = scratch.borrow().take_glwe_scratch(&ptxt_mod.scaled_by_t_layout(a));
    scale_by_t(module, &mut scaled, a, ptxt_mod, &mut rest.borrow());
    let res_k: TorusPrecision = res.k();
    module.glwe_mul_relinearize(ptxt_mod.t_k().as_usize(), res, res_k, &scaled, b, tsk, &mut rest);
}

/// Writes `a b` into `res`: `a` prepared as a right operand into the arena, then the one-pass
/// product of the one pair, the prepared `b` on the left, at the offset `t_k`, rounded at the
/// precision of `res`.
fn mul_prepared<BE, M, D, A, B, H>(module: &M, res: &mut D, a: &A, b: &B, tsk: &H, scratch: &mut ScratchArena<'_, BE>)
where
    BE: Backend<ZnxWord = i64>,
    M: GLWEPreparedTensoring<BE> + CnvOps<BE> + GLWENormalize<BE>,
    D: GLWEToBackendMut<BE> + GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
    B: GBFVLeftOperandPreparedToBackendRef<BE>,
    H: GetTensorKey<BE>,
{
    let a_size: usize = a.size();
    let (mut a_prepared, mut rest) =
        scratch
            .borrow()
            .take_cnv_pvec_right_scratch(a.n().as_usize(), a.rank().as_usize() + 1, a_size, PrepareHint::OneShot);
    glwe_right_operand_prepare(module, &mut a_prepared, a, a.k().as_usize(), &mut rest.borrow());
    let res_k: TorusPrecision = res.k();
    module.glwe_mul_prepared_relinearize_sum(
        b.t_k().as_usize(),
        res,
        res_k,
        [b],
        b.scaled_size(),
        b.scaled_k(),
        [&a_prepared],
        a_size,
        a.k(),
        tsk,
        &mut rest,
    );
}

/// Scratch of [`multiplier_from_message`] for a message of the layout of `y_infos` through a
/// plaintext modulus prepared at the layout of `ptxt_mod_infos`: `round(t y)` beside the larger
/// of its product and its preparation.
fn multiplier_from_message_tmp_bytes<BE, M, Y, Q>(module: &M, y_infos: &Y, ptxt_mod_infos: &Q) -> usize
where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE> + GLWEPlaintextBytesOf<BE>,
    Y: GLWEInfos,
    Q: GBFVPlaintextModulusPreparedInfos,
{
    let x = ptxt_mod_infos.t_layout();
    BE::scratch_aligned(module.glwe_plaintext_bytes_of_from_infos(&x))
        .checked_add(
            times_t_tmp_bytes(module, y_infos, ptxt_mod_infos).max(glwe_right_operand_prepare_tmp_bytes(module, x.size(), &x)),
        )
        .expect("gbfv plaintext preparation: scratch size overflows usize")
}

/// Prepares into `res` the multiplier of the message `y`, a torus plaintext at the layout
/// `ptxt_mod` serves: `round(t y)`, the product decryption takes of the phase, an integer
/// polynomial on the width of `t`, then prepared as a right operand. For `y = round_k(pt tau)`
/// it is the representative of `pt` modulo `t` with coefficients at most about `|t|_1 / 2`.
fn multiplier_from_message<BE, M, Y>(
    module: &M,
    res: &mut GBFVRightOperandPrepared<BE>,
    y: &Y,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + GLWENormalize<BE>,
    Y: GLWEToBackendRef<BE> + GLWEInfos,
{
    let (mut x, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(&ptxt_mod.t_layout());
    times_t(module, &mut x, y, ptxt_mod, &mut rest.borrow());
    glwe_right_operand_prepare(module, res.cnv_mut(), &x, ptxt_mod.t_k().as_usize(), &mut rest);
}
