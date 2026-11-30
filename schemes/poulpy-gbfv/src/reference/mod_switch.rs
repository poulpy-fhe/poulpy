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
    layouts::{GLWEInfos, GLWELayout, SetK, TorusPrecision},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, ScratchArena},
};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef,
    validation::{check_mod_switch_operands, check_scratch},
};

/// Reference bodies of [`GBFVModSwitchImpl`](crate::oep::GBFVModSwitchImpl), which
/// [`impl_gbfv_mod_switch_reference_full!`](crate::impl_gbfv_mod_switch_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVModSwitchReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_mod_switch_reference`] for a destination of the layout of
    /// `res_infos` and a ciphertext of the layout of `a_infos`, and of
    /// [`Self::gbfv_mod_switch_assign_reference`] for `res_infos` and `a_infos` the layout of
    /// `res`: the larger of the two forms, the temporary of the `_assign` form, at most the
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
        BE::scratch_aligned(self.glwe_bytes_of_from_infos(res_infos))
            .checked_add(copies)
            .expect("gbfv mod switch: scratch size overflows usize")
    }

    /// Writes `a` at the precision of `res` into `res`: the core `glwe_copy`, which rounds to the
    /// precision of a narrower destination, ties to even, and copies exactly into a wider one.
    /// `res` records the plaintext modulus of `a` and no noise estimate. Refuses, before writing,
    /// the operands
    /// [`GBFVModSwitchOps::gbfv_mod_switch`](crate::api::GBFVModSwitchOps::gbfv_mod_switch)
    /// documents.
    fn gbfv_mod_switch_reference<D, A>(&self, res: &mut D, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        Self: ModuleN + GLWECopy<BE> + GLWEBytesOf<BE>,
    {
        const OP: &str = "gbfv_mod_switch";
        let recorded = check_mod_switch_operands(OP, self.n(), &*res, a)?.clone();
        check_scratch(OP, self.gbfv_mod_switch_tmp_bytes_reference(&*res, a), scratch.available())?;
        self.glwe_copy(res, a, scratch);
        res.set_noise(None);
        res.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Rounds `res` to the precision `k` in place: the core `glwe_copy` of `res` into a
    /// temporary at `k`, which rounds it there, ties to even, as
    /// [`Self::gbfv_mod_switch_reference`] does, then `res` narrowed to `k` within its
    /// allocation and the exact copy of the temporary back. `res` keeps its plaintext modulus and
    /// records no noise estimate. Refuses, before writing, the operands
    /// [`GBFVModSwitchOps::gbfv_mod_switch_assign`](crate::api::GBFVModSwitchOps::gbfv_mod_switch_assign)
    /// documents.
    fn gbfv_mod_switch_assign_reference<D>(
        &self,
        res: &mut D,
        k: TorusPrecision,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE> + SetK,
        Self: ModuleN + GLWECopy<BE> + GLWEBytesOf<BE>,
    {
        const OP: &str = "gbfv_mod_switch_assign";
        let recorded = check_mod_switch_operands(OP, self.n(), &*res, &*res)?.clone();
        ensure!(
            k.as_u32() > 0 && k <= res.k(),
            "{OP}: the precision must be positive and at most the ciphertext's"
        );
        let layout: GLWELayout = GLWELayout { k, ..res.glwe_layout() };
        check_scratch(
            OP,
            self.gbfv_mod_switch_tmp_bytes_reference(&*res, &*res),
            scratch.available(),
        )?;
        let (mut tmp, mut rest) = scratch.borrow().take_glwe_scratch(&layout);
        self.glwe_copy(&mut tmp, &*res, &mut rest.borrow());
        res.set_k(k);
        self.glwe_copy(res, &tmp, &mut rest);
        res.set_noise(None);
        res.set_ptxt_mod(recorded);
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVModSwitchReference<BE> for Module<BE> {}
