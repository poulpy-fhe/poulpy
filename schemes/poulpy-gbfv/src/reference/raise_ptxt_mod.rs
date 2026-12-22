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
use poulpy_core::{GLWEMulPlain, api::GLWEBytesOf, layouts::GLWEInfos};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, ScratchArena},
};

use crate::{
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVRaisePtxtModPrepared,
        validation::{check_raise_ptxt_mod_operands, check_scratch},
    },
    reference::two_products::{two_products, two_products_tmp_bytes},
};

/// Reference bodies of [`GBFVRaisePtxtModImpl`](crate::oep::GBFVRaisePtxtModImpl), which
/// [`impl_gbfv_raise_ptxt_mod_reference_full!`](crate::impl_gbfv_raise_ptxt_mod_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVRaisePtxtModReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_raise_ptxt_mod_reference`] for a destination of the layout of
    /// `res_infos` and a ciphertext of the layout of `a_infos`.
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
        two_products_tmp_bytes(
            self,
            "gbfv raise ptxt mod",
            res_infos,
            a_infos,
            &raise.multiplied_layout(a_infos),
            raise.multiplier(),
            raise.scale(),
        )
    }

    /// Writes `a` divided by `u` into `res`, the two products the module documentation derives.
    /// `res` records `t_sq` and no noise estimate. Refuses, before writing, the operands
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
        two_products(
            self,
            res,
            a,
            &raise.multiplied_layout(a),
            raise.multiplier(),
            raise.scale(),
            raise.scale_offset(),
            scratch,
        );
        res.set_noise(None);
        res.set_ptxt_mod_id(raise.t_square().id());
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVRaisePtxtModReference<BE> for Module<BE> {}
