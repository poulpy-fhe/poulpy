//! Reference GBFV mod raise, the rounding to the grid `(1 / M) Z`, composed of two core
//! products by constants.
//!
//! A coefficient `x` becomes `rnd(y 2^k / M) / 2^k`, `y = rnd(M x)`, `k` the precision of the
//! destination. The core `glwe_mul_plain` of the ciphertext by `M` at the offset 0, normalized
//! at the width `w_M` of `M`, holds `y / 2^w_M`: the ciphertext is read canonical, so
//! `|y| <= M / 2 + 1 < 2^(w_M - 1)` does not wrap. The core `glwe_mul_plain` of that by
//! `C = round(2^K / M)` at the offset `w_C + w_M - K` is `y C / 2^K`, rounded at `k`: as
//! `k <= K - 2 bits(M) - 2`, it lies within `1 / (2M)` of `y 2^k / M`, which for an odd `M` is at
//! least that far from a tie, so both round alike; for `M` a power of two `C` is exact. `y` is
//! the rounding of the centred representative of `x`, and any other representative changes it by
//! a multiple of `M`, which `y / M` loses modulo 1, but for the side a tie of `M x` takes.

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
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVModRaisePrepared,
    validation::{check_mod_raise_operands, check_scratch},
};

/// Reference bodies of [`GBFVModRaiseImpl`](crate::oep::GBFVModRaiseImpl), which
/// [`impl_gbfv_mod_raise_reference_full!`](crate::impl_gbfv_mod_raise_reference_full) forwards to;
/// an override reproduces them bit for bit.
pub trait GBFVModRaiseReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_mod_raise_reference`] for a destination of the layout of
    /// `res_infos` and a ciphertext of the layout of `a_infos`: the switched ciphertext beside the
    /// larger of the two core products.
    fn gbfv_mod_raise_tmp_bytes_reference<R, A>(&self, res_infos: &R, a_infos: &A, mod_raise: &GBFVModRaisePrepared<BE>) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        Self: GLWEMulPlain<BE> + GLWEBytesOf<BE>,
    {
        let switched: GLWELayout = mod_raise.switched_layout(a_infos);
        let products: usize = self
            .glwe_mul_plain_tmp_bytes(&switched, a_infos, mod_raise.switch())
            .max(self.glwe_mul_plain_tmp_bytes(res_infos, &switched, mod_raise.scale()));
        BE::scratch_aligned(self.glwe_bytes_of_from_infos(&switched))
            .checked_add(products)
            .expect("gbfv mod raise: scratch size overflows usize")
    }

    /// Writes `a` raised to the modulus of `mod_raise` into `res`: the core `glwe_mul_plain` of `a`
    /// by `M` at the offset 0 into a ciphertext carved at the width of `M`, then the core
    /// `glwe_mul_plain` of it by `round(2^K / M)` into `res`, as the module documentation derives.
    /// `res` records the mod raise's modulus and no noise estimate. Refuses, before writing, the
    /// operands [`GBFVModRaiseOps::gbfv_mod_raise`](crate::api::GBFVModRaiseOps::gbfv_mod_raise)
    /// documents.
    fn gbfv_mod_raise_reference<D, A>(
        &self,
        res: &mut D,
        a: &A,
        mod_raise: &GBFVModRaisePrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        Self: ModuleN + GLWEMulPlain<BE> + GLWEBytesOf<BE>,
    {
        const OP: &str = "gbfv_mod_raise";
        check_mod_raise_operands(OP, self.n(), &*res, a, mod_raise)?;
        check_scratch(
            OP,
            self.gbfv_mod_raise_tmp_bytes_reference(&*res, a, mod_raise),
            scratch.available(),
        )?;
        let (mut switched, mut rest) = scratch.borrow().take_glwe_scratch(&mod_raise.switched_layout(a));
        self.glwe_mul_plain(0, &mut switched, a, mod_raise.switch(), &mut rest.borrow());
        self.glwe_mul_plain(mod_raise.scale_offset(), res, &switched, mod_raise.scale(), &mut rest);
        res.set_noise(None);
        res.set_ptxt_mod_id(mod_raise.modulus().id());
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVModRaiseReference<BE> for Module<BE> {}
