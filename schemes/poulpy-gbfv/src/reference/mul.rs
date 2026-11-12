//! Reference GBFV plaintext multiplication, composed of core operations.
//!
//! A ciphertext holding `m / t + e` times an integer polynomial `r` holds
//! `r m / t + r e`, and `r m / t` is `(r m mod t) / t` modulo 1, so the product encrypts
//! `r m` modulo `t` with the noise `r e`, with no scaling. The plaintext is therefore
//! reduced first to the representative `round(t y)` of its message `y = round_k(pt tau)`,
//! whose coefficients are at most about `|t|_1 / 2`, and prepared once; each multiplication
//! is then one prepared product of the ciphertext by it.

use anyhow::Result;
use poulpy_core::{
    GLWEMulPreparedPlainSum, GLWENormalize, ScratchArenaTakeGLWEPlaintext,
    api::{GLWEBytesOf, GLWEPlaintextBytesOf},
    glwe_left_operand_prepare, glwe_left_operand_prepare_tmp_bytes, glwe_right_operand_prepare,
    glwe_right_operand_prepare_tmp_bytes,
    layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, LWEInfos},
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecBytesOf, ModuleN, ScratchArenaTakeCnvPVecL},
    layouts::{Backend, CnvPVecLToBackendRef, Module, PrepareHint, ScratchArena},
};

use crate::{
    layouts::{
        GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextPrepared,
        GBFVPlaintextToBackendRef, SetGBFVInfos,
        validation::{check_mul_pt_operands, check_plaintext_prepare_operands, check_scratch},
    },
    reference::encryption::{scale, scale_tmp_bytes, times_t, times_t_tmp_bytes},
};

/// Reference bodies of [`GBFVMulImpl`](crate::oep::GBFVMulImpl), which
/// [`impl_gbfv_mul_reference_full!`](crate::impl_gbfv_mul_reference_full) forwards to; an
/// override reproduces them bit for bit.
pub trait GBFVMulReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_plaintext_prepare_reference`] for a plaintext of the layout of
    /// `pt_infos`: the message beside the larger of its product by the inverse of `t` and the
    /// reduced plaintext with its product by `t` or its preparation.
    fn gbfv_plaintext_prepare_tmp_bytes_reference<P>(&self, pt_infos: &P, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        P: GLWEInfos,
        Self: GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + GLWEPlaintextBytesOf<BE>
            + Sized,
    {
        let (y, x) = (ptxt_mod.scaled_layout(), ptxt_mod.t_layout());
        let reduce: usize = BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&x))
            .checked_add(times_t_tmp_bytes(self, &y, ptxt_mod).max(glwe_right_operand_prepare_tmp_bytes(self, x.size(), &x)))
            .expect("gbfv plaintext preparation: scratch size overflows usize");
        BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&y))
            .checked_add(scale_tmp_bytes(self, pt_infos, ptxt_mod).max(reduce))
            .expect("gbfv plaintext preparation: scratch size overflows usize")
    }

    /// Prepares the plaintext `pt` into `res` as the multiplier of the ciphertexts under the
    /// plaintext modulus `t` of `ptxt_mod`, on the backend: `y = round_k(pt tau)`, the message
    /// encryption scales `pt` into; `x = round(t y)`, the product decryption takes of the
    /// phase, an integer polynomial congruent to `pt` modulo `t` on the width of `t`; then `x`
    /// prepared as a right operand into `res`, which records `t`. Refuses, before writing,
    /// the operands
    /// [`GBFVMulOps::gbfv_plaintext_prepare`](crate::api::GBFVMulOps::gbfv_plaintext_prepare)
    /// documents.
    fn gbfv_plaintext_prepare_reference<P>(
        &self,
        res: &mut GBFVPlaintextPrepared<BE>,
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
        const OP: &str = "gbfv_plaintext_prepare";
        let recorded =
            check_plaintext_prepare_operands(OP, "prepared", &*res, ptxt_mod.t_layout(), pt, ptxt_mod, BE::MIN_DEGREE)?.clone();
        check_scratch(
            OP,
            self.gbfv_plaintext_prepare_tmp_bytes_reference(pt, ptxt_mod),
            scratch.available(),
        )?;
        let (mut y, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(&ptxt_mod.scaled_layout());
        scale(self, &mut y, pt, ptxt_mod, &mut rest.borrow());
        let (mut x, mut rest) = rest.take_glwe_plaintext_scratch(&ptxt_mod.t_layout());
        times_t(self, &mut x, &y, ptxt_mod, &mut rest.borrow());
        glwe_right_operand_prepare(self, res.cnv_mut(), &x, ptxt_mod.t_k().as_usize(), &mut rest);
        res.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Scratch of [`Self::gbfv_mul_pt_into_reference`] and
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
        let a_size: usize = prepared_size(a_infos);
        let a_prepared: usize = self.cnv_pvec_left_bytes_of(
            a_infos.n().as_usize(),
            a_infos.rank().as_usize() + 1,
            a_size,
            PrepareHint::OneShot,
        );
        let product: usize = glwe_left_operand_prepare_tmp_bytes(self, a_size, a_infos)
            .max(self.glwe_mul_prepared_plain_sum_tmp_bytes(res_infos, a_size, pt_infos.size()));
        BE::scratch_aligned(a_prepared)
            .checked_add(product)
            .expect("gbfv plaintext multiplication: scratch size overflows usize")
    }

    /// Writes `a pt` into `dst`: `a`, prepared as a left operand at its precision, normalized
    /// first if it is not canonical, then one prepared product by the reduced plaintext at
    /// the offset of its width, which multiplies by it exactly; the product is normalized
    /// into `dst` at its precision. `dst` records `t` and no noise estimate. Refuses, before
    /// writing, the operands
    /// [`GBFVMulOps::gbfv_mul_pt_into`](crate::api::GBFVMulOps::gbfv_mul_pt_into) documents.
    fn gbfv_mul_pt_into_reference<D, A>(
        &self,
        dst: &mut D,
        a: &A,
        pt: &GBFVPlaintextPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        Self: ModuleN + GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE> + Sized,
    {
        const OP: &str = "gbfv_mul_pt_into";
        let recorded = check_mul_pt_operands(OP, self.n(), &*dst, a, pt)?.clone();
        check_scratch(OP, self.gbfv_mul_pt_tmp_bytes_reference(&*dst, a, pt), scratch.available())?;
        mul_pt(self, dst, a, pt, scratch);
        dst.set_noise(None);
        dst.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Multiplies `dst` by `pt` in place, as [`Self::gbfv_mul_pt_into_reference`] does with
    /// `dst` as its ciphertext, which is prepared before the product overwrites it. `dst`
    /// keeps no noise estimate. Refuses, before writing, the operands
    /// [`GBFVMulOps::gbfv_mul_pt_assign`](crate::api::GBFVMulOps::gbfv_mul_pt_assign)
    /// documents.
    fn gbfv_mul_pt_assign_reference<D>(
        &self,
        dst: &mut D,
        pt: &GBFVPlaintextPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        Self: ModuleN + GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE> + Sized,
    {
        const OP: &str = "gbfv_mul_pt_assign";
        check_mul_pt_operands(OP, self.n(), &*dst, &*dst, pt)?;
        check_scratch(
            OP,
            self.gbfv_mul_pt_tmp_bytes_reference(&*dst, &*dst, pt),
            scratch.available(),
        )?;
        let (a_size, a_k): (usize, usize) = (prepared_size(&*dst), dst.k().as_usize());
        let (mut a_prepared, mut rest) = scratch.borrow().take_cnv_pvec_left_scratch(
            dst.n().as_usize(),
            dst.rank().as_usize() + 1,
            a_size,
            PrepareHint::OneShot,
        );
        glwe_left_operand_prepare(self, &mut a_prepared, &*dst, a_k, &mut rest.borrow());
        product(self, dst, &a_prepared, a_size, pt, &mut rest);
        dst.set_noise(None);
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVMulReference<BE> for Module<BE> {}

/// The limbs a ciphertext of the layout of `infos` is prepared on: `ceil(k / base2k)`.
fn prepared_size<A: GLWEInfos>(infos: &A) -> usize {
    infos.k().as_usize().div_ceil(infos.base2k().as_usize())
}

/// Writes `a pt` into `res`: `a` prepared as a left operand, then [`product`].
fn mul_pt<BE, M, R, A>(module: &M, res: &mut R, a: &A, pt: &GBFVPlaintextPrepared<BE>, scratch: &mut ScratchArena<'_, BE>)
where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + GLWENormalize<BE>,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
{
    let a_size: usize = prepared_size(a);
    let (mut a_prepared, mut rest) =
        scratch
            .borrow()
            .take_cnv_pvec_left_scratch(a.n().as_usize(), a.rank().as_usize() + 1, a_size, PrepareHint::OneShot);
    glwe_left_operand_prepare(module, &mut a_prepared, a, a.k().as_usize(), &mut rest.borrow());
    product(module, res, &a_prepared, a_size, pt, &mut rest);
}

/// Writes into `res` the product of the prepared ciphertext `a_prepared`, on `a_size` limbs,
/// by the prepared plaintext `pt`. The offset of an integer operand is its width: the
/// product keeps the scale of the ciphertext.
fn product<BE, M, R, AP>(
    module: &M,
    res: &mut R,
    a_prepared: &AP,
    a_size: usize,
    pt: &GBFVPlaintextPrepared<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE>,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    AP: CnvPVecLToBackendRef<BE>,
{
    module.glwe_mul_prepared_plain_sum(
        pt.k().as_usize(),
        res,
        &[a_prepared],
        a_size,
        &[pt],
        pt.size(),
        &[1],
        pt.base2k(),
        scratch,
    );
}
