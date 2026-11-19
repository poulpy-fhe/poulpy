//! Reference GBFV key switches, composed of core operations.
//!
//! A key switch rewrites the mask of a ciphertext from the secret `s_in` to `s_out` and leaves
//! its phase, so the message `m / t`, in place: the body is the core key switch, with the
//! normalization into a narrower destination of the automorphism.

use anyhow::Result;
use poulpy_core::{
    GLWEKeyswitch, GLWEShift,
    layouts::{
        GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, TorusPrecision, prepared::GGLWEPreparedBackendRef,
    },
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, ScratchArena},
};

use crate::layouts::{
    GBFVInfos, SetGBFVInfos,
    validation::{check_keyswitch_key, check_keyswitch_operands, check_scratch},
};

/// Reference bodies of [`GBFVKeyswitchImpl`](crate::oep::GBFVKeyswitchImpl), which
/// [`impl_gbfv_keyswitch_reference_full!`](crate::impl_gbfv_keyswitch_reference_full) forwards
/// to; an override reproduces them bit for bit.
pub trait GBFVKeyswitchReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_keyswitch_into_reference`] and
    /// [`Self::gbfv_keyswitch_assign_reference`] for a destination of the layout of `res_infos`,
    /// a ciphertext of the layout of `a_infos` (the destination's for the assignment) and a
    /// switching key of the layout of `key_infos`: the larger of the core key switch, into the
    /// destination or in place, and the shift that normalizes an operand into a narrower
    /// destination.
    fn gbfv_keyswitch_tmp_bytes_reference<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
        Self: GLWEKeyswitch<BE> + GLWEShift<BE>,
    {
        self.glwe_keyswitch_tmp_bytes(res_infos, a_infos, key_infos)
            .max(self.glwe_keyswitch_tmp_bytes(res_infos, res_infos, key_infos))
            .max(self.glwe_shift_tmp_bytes(res_infos.max_size()))
    }

    /// Writes the switch of `a` with `key` into `dst`: the core `glwe_keyswitch`; when `dst` is
    /// narrower than `a`, `a` is first normalized into it by `glwe_lsh` with a zero shift and the
    /// switch applied in place, so the key covers the narrower width. `dst` records `t` and no
    /// noise estimate. Refuses, before writing, the operands
    /// [`GBFVKeyswitchOps::gbfv_keyswitch_into`](crate::api::GBFVKeyswitchOps::gbfv_keyswitch_into)
    /// documents.
    fn gbfv_keyswitch_into_reference<D, A>(
        &self,
        dst: &mut D,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        Self: ModuleN + GLWEKeyswitch<BE> + GLWEShift<BE>,
    {
        const OP: &str = "gbfv_keyswitch_into";
        let recorded = check_keyswitch_operands(OP, self.n(), &*dst, a)?.clone();
        let switch_k: TorusPrecision = a.k().min(dst.k());
        check_keyswitch_key(OP, &*dst, key, switch_k)?;
        check_scratch(
            OP,
            self.gbfv_keyswitch_tmp_bytes_reference(&*dst, a, key),
            scratch.available(),
        )?;
        if dst.k() < a.k() {
            self.glwe_lsh(dst, a, 0, scratch);
            self.glwe_keyswitch_assign(dst, key, scratch);
        } else {
            self.glwe_keyswitch(dst, a, key, scratch);
        }
        dst.set_noise(None);
        dst.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Switches `dst` in place with `key`: the core `glwe_keyswitch_assign`. `dst` keeps its
    /// plaintext modulus and no noise estimate. Refuses, before writing, the operands
    /// [`GBFVKeyswitchOps::gbfv_keyswitch_assign`](crate::api::GBFVKeyswitchOps::gbfv_keyswitch_assign)
    /// documents.
    fn gbfv_keyswitch_assign_reference<D>(
        &self,
        dst: &mut D,
        key: &GGLWEPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        Self: ModuleN + GLWEKeyswitch<BE> + GLWEShift<BE>,
    {
        const OP: &str = "gbfv_keyswitch_assign";
        check_keyswitch_operands(OP, self.n(), &*dst, &*dst)?;
        check_keyswitch_key(OP, &*dst, key, dst.k())?;
        check_scratch(
            OP,
            self.gbfv_keyswitch_tmp_bytes_reference(&*dst, &*dst, key),
            scratch.available(),
        )?;
        self.glwe_keyswitch_assign(dst, key, scratch);
        dst.set_noise(None);
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVKeyswitchReference<BE> for Module<BE> {}
