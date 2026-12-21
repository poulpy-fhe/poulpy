//! Reference GBFV plaintext modulus raise, the division of a ciphertext by `u = t_sq / t`,
//! composed of two core products by constants.
//!
//! With `1 / u = v / d`, a coefficient `x` becomes `x v / d`, rounded to the precision `k` of the
//! destination. The core `glwe_mul_plain` of the ciphertext by `v` at the offset 0, normalized
//! at the precision of the ciphertext plus the width `w_v` of `v`, holds `x v / 2^w_v` exactly:
//! the ciphertext is read canonical, so `|x v| <= |v|_1 / 2 < 2^(w_v - 1)` does not wrap. The
//! core `glwe_mul_plain` of that by `C = round(2^K / d)` at the offset `w_C + w_v - K` is
//! `x v C / 2^K`, rounded at `k`: as `K = k + bits(|v|_1) + 2`, it lies within `2^-(k + 3)` of
//! `x v / d`.

use anyhow::Result;
use poulpy_core::{
    GLWEMulPlain, ScratchArenaTakeGLWE,
    api::GLWEBytesOf,
    layouts::{GLWEInfos, GLWELayout},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, ScratchArena},
};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVRaisePtxtModPrepared,
    validation::{check_raise_ptxt_mod_operands, check_scratch},
};

/// Reference bodies of [`GBFVRaisePtxtModImpl`](crate::oep::GBFVRaisePtxtModImpl), which
/// [`impl_gbfv_raise_ptxt_mod_reference_full!`](crate::impl_gbfv_raise_ptxt_mod_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVRaisePtxtModReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_raise_ptxt_mod_reference`] for a destination of the layout of
    /// `res_infos` and a ciphertext of the layout of `a_infos`: the product by `v` beside the
    /// larger of the two core products.
    fn gbfv_raise_ptxt_mod_tmp_bytes_reference<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        raise: &GBFVRaisePtxtModPrepared<BE>,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        Self: GLWEMulPlain<BE> + GLWEBytesOf<BE>,
    {
        let multiplied: GLWELayout = raise.multiplied_layout(a_infos);
        let products: usize = self
            .glwe_mul_plain_tmp_bytes(&multiplied, a_infos, raise.multiplier())
            .max(self.glwe_mul_plain_tmp_bytes(res_infos, &multiplied, raise.scale()));
        BE::scratch_aligned(self.glwe_bytes_of_from_infos(&multiplied))
            .checked_add(products)
            .expect("gbfv raise ptxt mod: scratch size overflows usize")
    }

    /// Writes `a` divided by `u` into `res`: the core `glwe_mul_plain` of `a` by `v` at the
    /// offset 0 into a ciphertext carved at the precision of `a` plus the width of `v`, then the
    /// core `glwe_mul_plain` of it by `round(2^K / d)` into `res`, as the module documentation
    /// derives. `res` records `t_sq` and no noise estimate. Refuses, before writing, the operands
    /// [`GBFVRaisePtxtModOps::gbfv_raise_ptxt_mod`](crate::api::GBFVRaisePtxtModOps::gbfv_raise_ptxt_mod)
    /// documents.
    fn gbfv_raise_ptxt_mod_reference<D, A>(
        &self,
        res: &mut D,
        a: &A,
        raise: &GBFVRaisePtxtModPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        Self: ModuleN + GLWEMulPlain<BE> + GLWEBytesOf<BE>,
    {
        const OP: &str = "gbfv_raise_ptxt_mod";
        check_raise_ptxt_mod_operands(OP, self.n(), &*res, a, raise)?;
        check_scratch(
            OP,
            self.gbfv_raise_ptxt_mod_tmp_bytes_reference(&*res, a, raise),
            scratch.available(),
        )?;
        let (mut multiplied, mut rest) = scratch.borrow().take_glwe_scratch(&raise.multiplied_layout(a));
        self.glwe_mul_plain(0, &mut multiplied, a, raise.multiplier(), &mut rest.borrow());
        self.glwe_mul_plain(raise.scale_offset(), res, &multiplied, raise.scale(), &mut rest);
        res.set_noise(None);
        res.set_ptxt_mod_id(raise.t_square().id());
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVRaisePtxtModReference<BE> for Module<BE> {}
