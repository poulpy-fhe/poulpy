//! Reference GBFV modulus switch, composed of core operations.
//!
//! GBFV ciphertexts live on the torus at a precision `k` rather than modulo a ciphertext modulus
//! `q = 2^k`, so Magma's `ModSwitch(Q -> Q')` is a change of precision: the ciphertext is
//! rounded to the precision of the destination, its phase, and so the message `m / t`, kept up
//! to that rounding. Switching to a lower precision makes the ciphertext cheaper to compute with
//! while its noise stays above the rounding. The narrowing is the normalization at the
//! destination's precision with which the GBFV automorphism and inner product narrow their
//! input, bit for bit.

use anyhow::{Result, ensure};
use poulpy_core::{
    GLWECopy, ScratchArenaTakeGLWE,
    api::GLWEBytesOf,
    layouts::{GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, SetK, TorusPrecision},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, ScratchArena},
};

use crate::layouts::{
    GBFVInfos, SetGBFVInfos,
    validation::{check_mod_switch_operands, check_scratch},
};

/// Reference bodies of [`GBFVModSwitchImpl`](crate::oep::GBFVModSwitchImpl), which
/// [`impl_gbfv_mod_switch_reference_full!`](crate::impl_gbfv_mod_switch_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVModSwitchReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_mod_switch_into_reference`] for a destination of the layout of
    /// `res_infos` and a ciphertext of the layout of `a_infos`, and of
    /// [`Self::gbfv_mod_switch_assign_reference`] for `res_infos` and `a_infos` the layout of
    /// `dst`: the larger of the two forms, the temporary of the `_assign` form, at most the
    /// layout of `res_infos`, and the core copies into it at any lower precision and out of it.
    fn gbfv_mod_switch_tmp_bytes_reference<R, A>(&self, res_infos: &R, a_infos: &A) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        Self: GLWECopy<BE> + GLWEBytesOf<BE>,
    {
        let narrowest: GLWELayout = GLWELayout {
            k: TorusPrecision(1),
            ..res_infos.glwe_layout()
        };
        let copies: usize = self
            .glwe_copy_tmp_bytes(res_infos, a_infos)
            .max(self.glwe_copy_tmp_bytes(&narrowest, res_infos))
            .max(self.glwe_copy_tmp_bytes(res_infos, res_infos));
        BE::scratch_aligned(self.glwe_bytes_of_from_infos(res_infos)) + copies
    }

    /// Writes `a` at the precision of `dst` into `dst`: the core `glwe_copy`, which rounds to the
    /// precision of a narrower destination, ties to even, and copies exactly into a wider one.
    /// `dst` records the plaintext modulus of `a` and no noise estimate. Refuses, before writing,
    /// the operands
    /// [`GBFVModSwitchOps::gbfv_mod_switch_into`](crate::api::GBFVModSwitchOps::gbfv_mod_switch_into)
    /// documents.
    fn gbfv_mod_switch_into_reference<D, A>(&self, dst: &mut D, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        Self: ModuleN + GLWECopy<BE> + GLWEBytesOf<BE>,
    {
        const OP: &str = "gbfv_mod_switch_into";
        let recorded = check_mod_switch_operands(OP, self.n(), &*dst, a)?.clone();
        check_scratch(OP, self.gbfv_mod_switch_tmp_bytes_reference(&*dst, a), scratch.available())?;
        self.glwe_copy(dst, a, scratch);
        dst.set_noise(None);
        dst.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Rounds `dst` to the precision `k` in place: the core `glwe_copy` of `dst` into a
    /// temporary at `k`, which rounds it there, ties to even, as
    /// [`Self::gbfv_mod_switch_into_reference`] does, then `dst` narrowed to `k` within its
    /// allocation and the exact copy of the temporary back. `dst` keeps its plaintext modulus and
    /// records no noise estimate. Refuses, before writing, the operands
    /// [`GBFVModSwitchOps::gbfv_mod_switch_assign`](crate::api::GBFVModSwitchOps::gbfv_mod_switch_assign)
    /// documents.
    fn gbfv_mod_switch_assign_reference<D>(
        &self,
        dst: &mut D,
        k: TorusPrecision,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + SetGBFVInfos + SetK,
        Self: ModuleN + GLWECopy<BE> + GLWEBytesOf<BE>,
    {
        const OP: &str = "gbfv_mod_switch_assign";
        let recorded = check_mod_switch_operands(OP, self.n(), &*dst, &*dst)?.clone();
        ensure!(
            k.as_u32() > 0 && k <= dst.k(),
            "{OP}: the precision must be positive and at most the ciphertext's"
        );
        let layout: GLWELayout = GLWELayout { k, ..dst.glwe_layout() };
        check_scratch(
            OP,
            self.gbfv_mod_switch_tmp_bytes_reference(&*dst, &*dst),
            scratch.available(),
        )?;
        let (mut tmp, mut rest) = scratch.borrow().take_glwe_scratch(&layout);
        self.glwe_copy(&mut tmp, &*dst, &mut rest);
        dst.set_k(k);
        self.glwe_copy(dst, &tmp, &mut rest);
        dst.set_noise(None);
        dst.set_ptxt_mod(recorded);
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVModSwitchReference<BE> for Module<BE> {}
