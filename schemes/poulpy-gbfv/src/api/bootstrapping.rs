//! Public GBFV bootstrapping.

use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, TorusPrecision};
use poulpy_hal::layouts::ScratchArena;

use crate::{
    layouts::{GBFVBootstrappingKeys, GBFVBootstrappingKeysLayout, GBFVBootstrappingSetupPrepared, GBFVInfos, SetGBFVInfos},
    oep::GBFVBootstrappingImpl,
};

/// GBFV bootstrapping, eprint 2025/1104, as Magma's `RingBootstrapping` runs it.
///
/// [`Self::gbfv_ring_bootstrap`] refreshes a ciphertext of `m` under the GBFV modulus `t` of a
/// [`GBFVBootstrappingSetupPrepared`] of ring bootstrapping into a ciphertext of `m` under `t`,
/// with the keys of [`GBFVBootstrappingSetup::generate_keys`](crate::layouts::GBFVBootstrappingSetup::generate_keys).
/// Its steps, Magma's in order:
/// 1. the switch of the ciphertext to the BFV modulus `p` (Magma's `SetPlaintextModulus`);
/// 2. the SlotToCoeff stages from [`stc_deferred`](GBFVBootstrappingSetupPrepared::stc_deferred) on;
/// 3. the inner product on the grid of `p^2` with the encapsulation keys, at the sparse precision
///    `sparse_k` ([`GBFVInnerProductOps`](crate::api::GBFVInnerProductOps)): the result encrypts
///    `p m + e` under `p^2`, `e` the small rounding error of the sparse secret;
/// 4. the scaled trace onto the subring of the slots ([`GBFVScaledTraceOps`](crate::api::GBFVScaledTraceOps)),
///    Magma's `RevScaledTrace`, whose factor `n / nb_slots` the post-multiplier compensates;
/// 5. the CoeffToSlot stages, `beta^2` folded into the last, or without any the product by `beta^2`
///    ([`cts_multiplier`](GBFVBootstrappingSetupPrepared::cts_multiplier));
/// 6. the switch to `t^2`;
/// 7. the evaluation of the lowest digit removal polynomial, times the post-multiplier, which
///    removes `e`;
/// 8. the switch to `p`, the deferred SlotToCoeff stages and the switch to `t`.
///
/// `dst` must have the layout the setup is prepared for; every intermediate result has it. `a`,
/// of the same degree, `base2k` and rank, may have any precision: the first step reading it is a
/// SlotToCoeff stage or the inner product. `a` is borrowed mutably for its plaintext modulus,
/// which records `p` during the run and `t` again at its end, with the noise estimate it had; its
/// data is not written. The result records `t` and has no noise estimate.
///
/// The operation goes through the extension point [`GBFVBootstrappingImpl`], whose derived
/// defaults compose the GBFV operations; the intermediate ciphertext comes from the arena.
///
/// # Errors
///
/// Before writing, when the setup is not one of ring bootstrapping, the ciphertext does not
/// record the setup's `t`, the setup is prepared for another layout than `dst`, the ciphertext
/// and `dst` differ in degree, `base2k` or rank or exceed the module degree, `sparse_k` is zero,
/// a key of the setup's Galois elements does not cover the wider of the ciphertext and `dst`,
/// the tensor key does not cover the products of the polynomial evaluation, an encapsulation key
/// does not cover its input, or `scratch` is below [`Self::gbfv_ring_bootstrap_tmp_bytes`].
pub trait GBFVBootstrappingOps<BE: GBFVBootstrappingImpl> {
    /// Scratch of [`Self::gbfv_ring_bootstrap`] for a destination of the layout of `res_infos`, a
    /// ciphertext of the layout of `a_infos`, the sparse precision `sparse_k` and keys of the
    /// layouts of `keys_layout`.
    fn gbfv_ring_bootstrap_tmp_bytes<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        sparse_k: TorusPrecision,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Bootstraps `a` into `dst` with the keys `keys`, of the layouts `keys_layout`, which the
    /// scratch check reads.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_ring_bootstrap<D, A, K>(
        &self,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        dst: &mut D,
        a: &mut A,
        sparse_k: TorusPrecision,
        keys: &K,
        keys_layout: &GBFVBootstrappingKeysLayout,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos + SetGBFVInfos,
        A: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos + SetGBFVInfos,
        K: GBFVBootstrappingKeys<BE>;
}
