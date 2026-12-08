//! Public GBFV automorphisms.

use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GetAutomorphismKey};
use poulpy_hal::layouts::{Backend, ScratchArena};

use crate::layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef};

/// Ring automorphisms `sigma: X -> X^galois` of GBFV ciphertexts.
///
/// The automorphism maps a ciphertext of `m / t` to one of `sigma(m) / sigma(t)`, after the
/// core key switch from `sigma(s)` back to `s` with an automorphism key for `galois`. It
/// encrypts `sigma(m)` modulo `t` when `sigma` fixes `t`: `t` lies in the subring
/// `Z[X^(N / n_t)]` of degree `n_t` that [`GBFVPlaintextModulus::n`](crate::layouts::GBFVPlaintextModulus::n)
/// reports, the ring of integers of the cyclotomic field of index `m = 2 n_t`, and `sigma`
/// fixes that subring exactly when `galois = 1` modulo `m`. So `galois` must be `1` modulo `m`:
/// any odd element for an integer `t` (`m = 2`), only the identity for a `t` that needs the
/// whole ring (`m = 2N`). The identity takes no key.
///
/// The result is normalized at the precision of the destination, which may be lower than the
/// ciphertext's: the ciphertext is then normalized into it first, and the key needs to cover
/// only the destination's precision. The result records `t` and has no noise estimate.
///
/// # Errors
///
/// Before writing, so that `res` is left untouched, when the ciphertext records no plaintext modulus, the destination and the
/// ciphertext differ in degree, `base2k` or rank, exceed the module degree or lie below the
/// backend's minimum degree, `galois` is even
/// or not `1` modulo the index `m` of the plaintext modulus, `keys` has no key for `galois`
/// covering the input or one of another degree, `base2k` or rank, or `scratch` is below the
/// query.
pub trait GBFVAutomorphismOps<BE: Backend> {
    /// Scratch of [`Self::gbfv_automorphism`] and [`Self::gbfv_automorphism_assign`] for a
    /// destination of the layout of `res_infos`, a ciphertext of the layout of `a_infos` (the
    /// destination's for the assignment) and an automorphism key of the layout of `key_infos`.
    fn gbfv_automorphism_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Computes `res = sigma(a)`, `sigma: X -> X^galois`, with the key of `keys` for `galois`.
    fn gbfv_automorphism<D, A, H>(
        &self,
        galois: i64,
        res: &mut D,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetAutomorphismKey<BE>;

    /// Computes `res = sigma(res)` in place, `sigma: X -> X^galois`.
    fn gbfv_automorphism_assign<D, H>(
        &self,
        galois: i64,
        res: &mut D,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        H: GetAutomorphismKey<BE>;
}
