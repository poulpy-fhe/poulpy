//! Reference GBFV automorphisms, composed of core operations.
//!
//! The automorphism `sigma: X -> X^galois` maps a ciphertext of `m / t` to one of
//! `sigma(m) / sigma(t)`, after the core key switch from `sigma(s)` back to `s`. It encrypts
//! `sigma(m)` modulo `t` when `sigma` fixes `t`: for `t` in the subring of degree `n_t`,
//! `Z[X^(N / n_t)]`, exactly when `galois` is 1 modulo `2 n_t`, the index of its cyclotomic
//! field. The message sits at the same place at every precision, so the body is the CKKS
//! rotation with no alignment shift.

use anyhow::Result;
use poulpy_core::{
    GLWEAutomorphism, GLWEShift,
    layouts::{GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, LWEInfos, TorusPrecision},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, ScratchArena},
};

use crate::layouts::{
    GBFVInfos, SetGBFVInfos,
    validation::{check_automorphism_key, check_automorphism_operands, check_scratch},
};

/// Reference bodies of [`GBFVAutomorphismImpl`](crate::oep::GBFVAutomorphismImpl), which
/// [`impl_gbfv_automorphism_reference_full!`](crate::impl_gbfv_automorphism_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVAutomorphismReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_automorphism_into_reference`] and
    /// [`Self::gbfv_automorphism_assign_reference`] for a destination of the layout of
    /// `res_infos`, a ciphertext of the layout of `a_infos` (the destination's for the
    /// assignment) and an automorphism key of the layout of `key_infos`: the larger of the
    /// core automorphism, into the destination or in place, and the shift that normalizes an
    /// operand into a narrower destination.
    fn gbfv_automorphism_tmp_bytes_reference<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
        Self: GLWEAutomorphism<BE> + GLWEShift<BE>,
    {
        self.glwe_automorphism_tmp_bytes(res_infos, a_infos, key_infos)
            .max(self.glwe_automorphism_tmp_bytes(res_infos, res_infos, key_infos))
            .max(self.glwe_shift_tmp_bytes(res_infos.max_size()))
    }

    /// Writes `sigma(a)` into `dst`, `sigma: X -> X^galois`: the core `glwe_automorphism`
    /// with the key of `keys` for `galois`; when `dst` is narrower than `a`, `a` is first
    /// normalized into it by `glwe_lsh` with a zero shift and the automorphism applied in
    /// place, so the key covers the narrower width. The identity, `galois = 1` modulo `2N`,
    /// takes no key: `a` is normalized into `dst`. `dst` records `t` and no noise estimate.
    /// Refuses, before writing, the operands
    /// [`GBFVAutomorphismOps::gbfv_automorphism_into`](crate::api::GBFVAutomorphismOps::gbfv_automorphism_into)
    /// documents.
    fn gbfv_automorphism_into_reference<D, A, H>(
        &self,
        galois: i64,
        dst: &mut D,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetAutomorphismKey<BE>,
        Self: ModuleN + GLWEAutomorphism<BE> + GLWEShift<BE>,
    {
        const OP: &str = "gbfv_automorphism_into";
        let recorded = check_automorphism_operands(OP, self.n(), &*dst, a, galois)?.clone();
        if is_identity(galois, dst.n().as_usize()) {
            check_scratch(OP, self.glwe_shift_tmp_bytes(dst.max_size()), scratch.available())?;
            self.glwe_lsh(dst, a, 0, scratch);
        } else {
            let switch_k: TorusPrecision = a.k().min(dst.k());
            let key = check_automorphism_key(OP, &*dst, keys, galois, switch_k)?;
            check_scratch(
                OP,
                self.gbfv_automorphism_tmp_bytes_reference(&*dst, a, &key),
                scratch.available(),
            )?;
            if dst.k() < a.k() {
                self.glwe_lsh(dst, a, 0, scratch);
                self.glwe_automorphism_assign(dst, &key, scratch);
            } else {
                self.glwe_automorphism(dst, a, &key, scratch);
            }
        }
        dst.set_noise(None);
        dst.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Applies `sigma: X -> X^galois` to `dst` in place: the core `glwe_automorphism_assign`
    /// with the key of `keys` for `galois`; the identity leaves the digits as they are. `dst`
    /// keeps no noise estimate. Refuses, before writing, the operands
    /// [`GBFVAutomorphismOps::gbfv_automorphism_assign`](crate::api::GBFVAutomorphismOps::gbfv_automorphism_assign)
    /// documents.
    fn gbfv_automorphism_assign_reference<D, H>(
        &self,
        galois: i64,
        dst: &mut D,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        H: GetAutomorphismKey<BE>,
        Self: ModuleN + GLWEAutomorphism<BE> + GLWEShift<BE>,
    {
        const OP: &str = "gbfv_automorphism_assign";
        check_automorphism_operands(OP, self.n(), &*dst, &*dst, galois)?;
        if is_identity(galois, dst.n().as_usize()) {
            dst.set_noise(None);
            return Ok(());
        }
        let key = check_automorphism_key(OP, &*dst, keys, galois, dst.k())?;
        check_scratch(
            OP,
            self.gbfv_automorphism_tmp_bytes_reference(&*dst, &*dst, &key),
            scratch.available(),
        )?;
        self.glwe_automorphism_assign(dst, &key, scratch);
        dst.set_noise(None);
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVAutomorphismReference<BE> for Module<BE> {}

/// Whether `X -> X^galois` is the identity of the ring of degree `n`: `galois = 1` modulo `2n`.
fn is_identity(galois: i64, n: usize) -> bool {
    galois.rem_euclid(2 * n as i64) == 1
}
