//! Reference GBFV modulus switch, composed of core operations.
//!
//! GBFV ciphertexts live on the torus at a precision `k` rather than modulo a ciphertext modulus
//! `q = 2^k`, so Magma's `ModSwitch(Q -> Q')` is a change of precision: the ciphertext is
//! rounded to the precision of the destination, its phase, and so the message `m / t`, kept up
//! to that rounding. Switching to a lower precision makes the ciphertext cheaper to compute with
//! while its noise stays above the rounding; it is the narrowing the key switch of the inner
//! product applies to its input, on its own.

use anyhow::Result;
use poulpy_core::{
    GLWECopy,
    layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, ScratchArena},
};

use crate::layouts::{
    GBFVInfos, SetGBFVInfos,
    validation::{check_keyswitch_operands, check_scratch},
};

/// Reference bodies of [`GBFVModSwitchImpl`](crate::oep::GBFVModSwitchImpl), which
/// [`impl_gbfv_mod_switch_reference_full!`](crate::impl_gbfv_mod_switch_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVModSwitchReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_mod_switch_into_reference`] for a destination of the layout of
    /// `res_infos` and a ciphertext of the layout of `a_infos`: the core copy between them.
    fn gbfv_mod_switch_tmp_bytes_reference<R, A>(&self, res_infos: &R, a_infos: &A) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        Self: GLWECopy<BE>,
    {
        self.glwe_copy_tmp_bytes(res_infos, a_infos)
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
        Self: ModuleN + GLWECopy<BE>,
    {
        const OP: &str = "gbfv_mod_switch_into";
        let recorded = check_keyswitch_operands(OP, self.n(), &*dst, a)?.clone();
        check_scratch(OP, self.gbfv_mod_switch_tmp_bytes_reference(&*dst, a), scratch.available())?;
        self.glwe_copy(dst, a, scratch);
        dst.set_noise(None);
        dst.set_ptxt_mod(recorded);
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVModSwitchReference<BE> for Module<BE> {}
