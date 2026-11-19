//! Public GBFV key switches.

use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, prepared::GGLWEPreparedBackendRef};
use poulpy_hal::layouts::ScratchArena;

use crate::{
    layouts::{GBFVInfos, SetGBFVInfos},
    oep::GBFVKeyswitchImpl,
};

/// Key switches of GBFV ciphertexts: a ciphertext of `m / t` under the secret `s_in` becomes one
/// of `m / t` under `s_out`, with a switching key from `s_in` to `s_out`, the core key switch.
///
/// With the sparse-secret encapsulation keys that CKKS generates
/// ([`EncapsulationKeysLayout::generate_keys`](poulpy_ckks::layouts::EncapsulationKeysLayout::generate_keys)),
/// a switch with the `denseToSparse` key into a destination of a lower precision `k` moves a
/// ciphertext to the sparse secret at the small modulus `2^k`, Magma's modulus and key switch
/// before the inner product of bootstrapping, and a switch with the `sparseToDense` key moves it
/// back, as the CKKS encapsulated ModUp switches with the same core operation.
///
/// The result is normalized at the precision of the destination, which may be lower than the
/// ciphertext's: the ciphertext is then normalized into it first, and the key needs to cover only
/// the destination's precision. The result records `t` and has no noise estimate.
///
/// # Errors
///
/// Before writing, when the ciphertext records no plaintext modulus, the destination and the
/// ciphertext differ in degree, `base2k` or rank or exceed the module degree, the key does not
/// cover the input, has another degree, `base2k` or rank than the ciphertext, or `scratch` is
/// below the query.
pub trait GBFVKeyswitchOps<BE: GBFVKeyswitchImpl> {
    /// Scratch of [`Self::gbfv_keyswitch_into`] and [`Self::gbfv_keyswitch_assign`] for a
    /// destination of the layout of `res_infos`, a ciphertext of the layout of `a_infos` (the
    /// destination's for the assignment) and a switching key of the layout of `key_infos`.
    fn gbfv_keyswitch_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Switches `a` into `dst` with `key`.
    fn gbfv_keyswitch_into<D, A>(
        &self,
        dst: &mut D,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos;

    /// Switches `dst` in place with `key`.
    fn gbfv_keyswitch_assign<D>(
        &self,
        dst: &mut D,
        key: &GGLWEPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos;
}
