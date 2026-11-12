//! Reference GBFV addition, composed of core operations.
//!
//! The message of a GBFV ciphertext is `m / t` on the torus at every precision, so two
//! ciphertexts under the same `t` add limb by limb with no alignment: the body is the CKKS
//! ciphertext addition with every alignment shift zero. A plaintext `pt` is added as the
//! message `pt / t`: `round_k(pt tau)`, the product encryption adds to a zero encryption,
//! computed once by the scaling and added to the body of the ciphertext.

use anyhow::Result;
use poulpy_core::{
    GLWEAdd, GLWEMulPreparedPlainSum, GLWENormalize, GLWEShift,
    api::GLWEBytesOf,
    layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, LWEInfos},
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecBytesOf, ModuleN},
    layouts::{Backend, Module, ScratchArena},
};

use crate::{
    layouts::{
        GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextScaled, GBFVPlaintextToBackendRef, SetGBFVInfos,
        validation::{check_add_operands, check_add_pt_operands, check_plaintext_prepare_operands, check_scratch},
    },
    reference::encryption::{scale, scale_tmp_bytes},
};

/// Reference bodies of [`GBFVAddImpl`](crate::oep::GBFVAddImpl), which
/// [`impl_gbfv_add_reference_full!`](crate::impl_gbfv_add_reference_full) forwards to; an
/// override reproduces them bit for bit.
pub trait GBFVAddReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_add_into_reference`] and [`Self::gbfv_add_assign_reference`]
    /// on a destination of `res_size` limbs: the larger of the core shift and normalization.
    fn gbfv_add_tmp_bytes_reference(&self, res_size: usize) -> usize
    where
        Self: GLWEShift<BE> + GLWENormalize<BE>,
    {
        self.glwe_shift_tmp_bytes(res_size).max(self.glwe_normalize_tmp_bytes())
    }

    /// Writes `a + b` into `dst`, which records the plaintext modulus `t` of `a` and `b`.
    /// When `dst` holds every limb of each operand or the operand is canonical, the core
    /// `glwe_add_into` adds them limb by limb; otherwise the operands are normalized into
    /// `dst` by `glwe_lsh` and `glwe_lsh_add` with a zero shift, so no carry is lost to the
    /// limbs `dst` drops. The sum is not normalized, and its noise estimate is cleared.
    /// Refuses, before writing, the operands
    /// [`GBFVAddOps::gbfv_add_into`](crate::api::GBFVAddOps::gbfv_add_into) documents.
    fn gbfv_add_into_reference<D, A, B>(&self, dst: &mut D, a: &A, b: &B, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        B: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        Self: ModuleN + GLWEAdd<BE> + GLWEShift<BE> + GLWENormalize<BE>,
    {
        const OP: &str = "gbfv_add_into";
        let ptxt_mod = check_add_operands(OP, self.n(), &*dst, a, b)?.clone();
        check_scratch(OP, self.gbfv_add_tmp_bytes_reference(dst.size()), scratch.available())?;
        if holds_limbs::<BE, _, _>(&*dst, a) && holds_limbs::<BE, _, _>(&*dst, b) {
            self.glwe_add_into(dst, a, b);
        } else {
            self.glwe_lsh(dst, a, 0, scratch);
            self.glwe_lsh_add(dst, b, 0, scratch);
        }
        dst.set_noise(None);
        dst.set_ptxt_mod(ptxt_mod);
        Ok(())
    }

    /// Adds `a` to `dst` in place, as [`Self::gbfv_add_into_reference`] does with `dst` as its
    /// first operand: the core `glwe_add_assign` when `dst` holds every limb of `a` or `a` is
    /// canonical, `glwe_lsh_add` with a zero shift otherwise. The sum is not normalized, and
    /// its noise estimate is cleared. Refuses, before writing, the operands
    /// [`GBFVAddOps::gbfv_add_assign`](crate::api::GBFVAddOps::gbfv_add_assign) documents.
    fn gbfv_add_assign_reference<D, A>(&self, dst: &mut D, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        Self: ModuleN + GLWEAdd<BE> + GLWEShift<BE> + GLWENormalize<BE>,
    {
        const OP: &str = "gbfv_add_assign";
        check_add_operands(OP, self.n(), &*dst, &*dst, a)?;
        check_scratch(OP, self.gbfv_add_tmp_bytes_reference(dst.size()), scratch.available())?;
        if holds_limbs::<BE, _, _>(&*dst, a) {
            self.glwe_add_assign(dst, a);
        } else {
            self.glwe_lsh_add(dst, a, 0, scratch);
        }
        dst.set_noise(None);
        Ok(())
    }

    /// Scratch of [`Self::gbfv_plaintext_scale_reference`] for a plaintext of the layout of
    /// `pt_infos`: the product by the inverse of `t`.
    fn gbfv_plaintext_scale_tmp_bytes_reference<P>(&self, pt_infos: &P, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        P: GLWEInfos,
        Self: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE> + Sized,
    {
        scale_tmp_bytes(self, pt_infos, ptxt_mod)
    }

    /// Scales the plaintext `pt` into `res` as the addend of the ciphertexts of the layout
    /// `ptxt_mod` is prepared for, on the backend: `round_k(pt tau)`, the product of the
    /// plaintext by the prepared inverse of `t` that encryption adds to a zero encryption,
    /// normalized at the precision `k` of that layout; `res` records `t`. Refuses, before
    /// writing, the operands
    /// [`GBFVAddOps::gbfv_plaintext_scale`](crate::api::GBFVAddOps::gbfv_plaintext_scale)
    /// documents.
    fn gbfv_plaintext_scale_reference<P>(
        &self,
        res: &mut GBFVPlaintextScaled<BE>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<BE>,
        Self: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE> + Sized,
    {
        const OP: &str = "gbfv_plaintext_scale";
        let recorded =
            check_plaintext_prepare_operands(OP, "scaled", &*res, ptxt_mod.scaled_layout(), pt, ptxt_mod, BE::MIN_DEGREE)?
                .clone();
        check_scratch(
            OP,
            self.gbfv_plaintext_scale_tmp_bytes_reference(pt, ptxt_mod),
            scratch.available(),
        )?;
        scale(self, res.inner_mut(), pt, ptxt_mod, scratch);
        res.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Writes `a + pt` into `dst`: the scaled plaintext added to the body of `a` by the core
    /// `glwe_add_into`. When `dst` cannot hold `a` whole, `a` is first normalized into `dst`
    /// by `glwe_lsh` with a zero shift, and the plaintext added by `glwe_add_assign`. The sum
    /// is not normalized, records `t` and keeps no noise estimate. Its scratch is
    /// [`Self::gbfv_add_tmp_bytes_reference`]. Refuses, before writing, the operands
    /// [`GBFVAddOps::gbfv_add_pt_into`](crate::api::GBFVAddOps::gbfv_add_pt_into) documents.
    fn gbfv_add_pt_into_reference<D, A>(
        &self,
        dst: &mut D,
        a: &A,
        pt: &GBFVPlaintextScaled<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        Self: ModuleN + GLWEAdd<BE> + GLWEShift<BE> + GLWENormalize<BE>,
    {
        const OP: &str = "gbfv_add_pt_into";
        let ptxt_mod = check_add_pt_operands(OP, self.n(), &*dst, a, pt)?.clone();
        check_scratch(OP, self.gbfv_add_tmp_bytes_reference(dst.size()), scratch.available())?;
        if holds_limbs::<BE, _, _>(&*dst, a) {
            self.glwe_add_into(dst, a, pt);
        } else {
            self.glwe_lsh(dst, a, 0, scratch);
            self.glwe_add_assign(dst, pt);
        }
        dst.set_noise(None);
        dst.set_ptxt_mod(ptxt_mod);
        Ok(())
    }

    /// Adds the scaled plaintext `pt` to the body of `dst` in place by the core
    /// `glwe_add_assign`. The sum is not normalized and keeps no noise estimate. Its scratch is
    /// [`Self::gbfv_add_tmp_bytes_reference`]. Refuses, before writing, the operands
    /// [`GBFVAddOps::gbfv_add_pt_assign`](crate::api::GBFVAddOps::gbfv_add_pt_assign)
    /// documents.
    fn gbfv_add_pt_assign_reference<D>(
        &self,
        dst: &mut D,
        pt: &GBFVPlaintextScaled<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        Self: ModuleN + GLWEAdd<BE> + GLWEShift<BE> + GLWENormalize<BE>,
    {
        const OP: &str = "gbfv_add_pt_assign";
        check_add_pt_operands(OP, self.n(), &*dst, &*dst, pt)?;
        check_scratch(OP, self.gbfv_add_tmp_bytes_reference(dst.size()), scratch.available())?;
        self.glwe_add_assign(dst, pt);
        dst.set_noise(None);
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVAddReference<BE> for Module<BE> {}

/// Whether a limb-wise operation can read `a` into `res` without normalizing it first: `a` is
/// canonical, so the limbs `res` drops carry no pending carry, or `res` holds all its limbs.
fn holds_limbs<BE, R, A>(res: &R, a: &A) -> bool
where
    BE: Backend,
    R: GLWEToBackendRef<BE>,
    A: GLWEToBackendRef<BE>,
{
    a.is_canonical() || res.to_backend_ref().max_size() >= a.to_backend_ref().max_size()
}
