//! Reference GBFV addition, composed of core operations.
//!
//! The message of a GBFV ciphertext is `m / t` on the torus at every precision, so two
//! ciphertexts under the same `t` add limb by limb with no alignment: the body is the CKKS
//! ciphertext addition with every alignment shift zero. A plaintext `pt` is added as the
//! message `pt / t`: `round_k(pt tau)`, the product encryption adds to a zero encryption,
//! computed once by the scaling and added to the body of the ciphertext.

use anyhow::Result;
use poulpy_core::{GLWEAdd, GLWEMulPreparedPlainSum, GLWENormalize, GLWEShift, api::GLWEBytesOf, layouts::GLWEInfos};
use poulpy_hal::{
    api::{CnvOps, CnvPVecBytesOf, ModuleN},
    layouts::{Backend, Module, ScratchArena},
};

use crate::{
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
        GBFVPlaintextScaled, GBFVPlaintextScaledToBackendMut, GBFVPlaintextToBackendRef,
        validation::{check_add_operands, check_add_pt_operands, check_plaintext_prepare_operands, check_scratch},
    },
    reference::encryption::{scale, scale_tmp_bytes},
};

/// Reference bodies of [`GBFVAddImpl`](crate::oep::GBFVAddImpl), which
/// [`impl_gbfv_add_reference_full!`](crate::impl_gbfv_add_reference_full) forwards to; an
/// override reproduces them bit for bit.
pub trait GBFVAddReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_add_reference`], [`Self::gbfv_add_assign_reference`],
    /// [`Self::gbfv_add_pt_reference`] and [`Self::gbfv_add_pt_assign_reference`] on a
    /// destination of the layout of `res_infos`: the core shift that normalizes an operand into
    /// it.
    fn gbfv_add_tmp_bytes_reference<R>(&self, res_infos: &R) -> usize
    where
        R: GLWEInfos,
        Self: GLWEShift<BE>,
    {
        self.glwe_shift_tmp_bytes(res_infos.size())
    }

    /// Writes `a + b` into `res`, which records the plaintext modulus `t` of `a` and `b`.
    /// When `res` holds every limb of each operand or the operand is canonical, the core
    /// `glwe_add_into` adds them limb by limb; otherwise the operands are normalized into
    /// `res` by `glwe_lsh` and `glwe_lsh_add` with a zero shift, so no carry is lost to the
    /// limbs `res` drops. The sum is not normalized, and its noise estimate is cleared.
    /// Refuses, before writing, the operands
    /// [`GBFVAddOps::gbfv_add`](crate::api::GBFVAddOps::gbfv_add) documents.
    fn gbfv_add_reference<D, A, B>(&self, res: &mut D, a: &A, b: &B, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        B: GBFVCiphertextToBackendRef<BE>,
        Self: ModuleN + GLWEAdd<BE> + GLWEShift<BE>,
    {
        const OP: &str = "gbfv_add";
        let ptxt_mod = check_add_operands(OP, self.n(), &*res, a, b)?.clone();
        check_scratch(OP, self.gbfv_add_tmp_bytes_reference(&*res), scratch.available())?;
        if res.holds_limbs(a) && res.holds_limbs(b) {
            self.glwe_add_into(res, a, b);
        } else {
            self.glwe_lsh(res, a, 0, scratch);
            self.glwe_lsh_add(res, b, 0, scratch);
        }
        res.set_noise(None);
        res.set_ptxt_mod(ptxt_mod);
        Ok(())
    }

    /// Adds `a` to `res` in place, as [`Self::gbfv_add_reference`] does with `res` as its
    /// first operand: the core `glwe_add_assign` when `res` holds every limb of `a` or `a` is
    /// canonical, `glwe_lsh_add` with a zero shift otherwise. The sum is not normalized, and
    /// its noise estimate is cleared. Refuses, before writing, the operands
    /// [`GBFVAddOps::gbfv_add_assign`](crate::api::GBFVAddOps::gbfv_add_assign) documents.
    fn gbfv_add_assign_reference<D, A>(&self, res: &mut D, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        Self: ModuleN + GLWEAdd<BE> + GLWEShift<BE>,
    {
        const OP: &str = "gbfv_add_assign";
        check_add_operands(OP, self.n(), &*res, &*res, a)?;
        check_scratch(OP, self.gbfv_add_tmp_bytes_reference(&*res), scratch.available())?;
        if res.holds_limbs(a) {
            self.glwe_add_assign(res, a);
        } else {
            self.glwe_lsh_add(res, a, 0, scratch);
        }
        res.set_noise(None);
        Ok(())
    }

    /// Scratch of [`Self::gbfv_plaintext_scale_reference`] for a plaintext of the layout of
    /// `pt_infos` through a plaintext modulus prepared at the layout of `ptxt_mod_infos`: the
    /// product by the inverse of `t`.
    fn gbfv_plaintext_scale_tmp_bytes_reference<P, M>(&self, pt_infos: &P, ptxt_mod_infos: &M) -> usize
    where
        P: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        Self: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE> + Sized,
    {
        scale_tmp_bytes(self, pt_infos, ptxt_mod_infos)
    }

    /// Scales the plaintext `pt` into `res` as the addend of the ciphertexts of the layout
    /// `ptxt_mod` is prepared for, on the backend: `round_k(pt tau)`, the product of the
    /// plaintext by the prepared inverse of `t` that encryption adds to a zero encryption,
    /// normalized at the precision `k` of that layout; `res` records `t`. Refuses, before
    /// writing, the operands
    /// [`GBFVAddOps::gbfv_plaintext_scale`](crate::api::GBFVAddOps::gbfv_plaintext_scale)
    /// documents.
    fn gbfv_plaintext_scale_reference<R, P>(
        &self,
        res: &mut R,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GBFVPlaintextScaledToBackendMut<BE>,
        P: GBFVPlaintextToBackendRef<BE>,
        Self: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE> + Sized,
    {
        const OP: &str = "gbfv_plaintext_scale";
        let recorded = check_plaintext_prepare_operands(OP, "scaled", &*res, ptxt_mod.scaled_layout(), pt, ptxt_mod)?.clone();
        check_scratch(
            OP,
            self.gbfv_plaintext_scale_tmp_bytes_reference(pt, ptxt_mod),
            scratch.available(),
        )?;
        scale(self, res, pt, ptxt_mod, scratch);
        res.record_ptxt_mod(recorded);
        Ok(())
    }

    /// Writes `a + pt` into `res`: the scaled plaintext added to the body of `a` by the core
    /// `glwe_add_into`. When `res` cannot hold `a` whole, `a` is first normalized into `res`
    /// by `glwe_lsh` with a zero shift, and the plaintext added by `glwe_add_assign`. The sum
    /// is not normalized, records `t` and keeps no noise estimate. Its scratch is
    /// [`Self::gbfv_add_tmp_bytes_reference`]. Refuses, before writing, the operands
    /// [`GBFVAddOps::gbfv_add_pt`](crate::api::GBFVAddOps::gbfv_add_pt) documents.
    fn gbfv_add_pt_reference<D, A>(
        &self,
        res: &mut D,
        a: &A,
        pt: &GBFVPlaintextScaled<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        Self: ModuleN + GLWEAdd<BE> + GLWEShift<BE>,
    {
        const OP: &str = "gbfv_add_pt";
        let ptxt_mod = check_add_pt_operands(OP, self.n(), &*res, a, pt)?.clone();
        check_scratch(OP, self.gbfv_add_tmp_bytes_reference(&*res), scratch.available())?;
        if res.holds_limbs(a) {
            self.glwe_add_into(res, a, pt);
        } else {
            self.glwe_lsh(res, a, 0, scratch);
            self.glwe_add_assign(res, pt);
        }
        res.set_noise(None);
        res.set_ptxt_mod(ptxt_mod);
        Ok(())
    }

    /// Adds the scaled plaintext `pt` to the body of `res` in place by the core
    /// `glwe_add_assign`. The sum is not normalized and keeps no noise estimate. Its scratch is
    /// [`Self::gbfv_add_tmp_bytes_reference`]. Refuses, before writing, the operands
    /// [`GBFVAddOps::gbfv_add_pt_assign`](crate::api::GBFVAddOps::gbfv_add_pt_assign)
    /// documents.
    fn gbfv_add_pt_assign_reference<D>(
        &self,
        res: &mut D,
        pt: &GBFVPlaintextScaled<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        Self: ModuleN + GLWEAdd<BE> + GLWEShift<BE>,
    {
        const OP: &str = "gbfv_add_pt_assign";
        check_add_pt_operands(OP, self.n(), &*res, &*res, pt)?;
        check_scratch(OP, self.gbfv_add_tmp_bytes_reference(&*res), scratch.available())?;
        self.glwe_add_assign(res, pt);
        res.set_noise(None);
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVAddReference<BE> for Module<BE> {}
