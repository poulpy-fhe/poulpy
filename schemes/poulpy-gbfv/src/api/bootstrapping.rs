//! Public GBFV bootstrapping: ring and field bootstrapping.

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
/// Without a precision schedule, `dst` must have the layout the setup is prepared for; every
/// intermediate result has it. `a`, of the same degree, `base2k` and rank, may have any
/// precision: the first step reading it is a SlotToCoeff stage or the inner product. `a` is
/// borrowed mutably for its plaintext modulus, which records `p` during the run and `t` again at
/// its end, with the noise estimate it had; its data is not written.
///
/// With the schedule of a setup prepared by
/// [`GBFVBootstrappingSetup::prepare_with_levels`](crate::layouts::GBFVBootstrappingSetup::prepare_with_levels)
/// ([`GBFVBootstrappingLevels`](crate::layouts::GBFVBootstrappingLevels)), `a` is first switched
/// down to `leading_k` ([`GBFVModSwitchOps`](crate::api::GBFVModSwitchOps)) into the arena and
/// is left unchanged, metadata included; the leading SlotToCoeff stages run at `leading_k`, the
/// inner product and the trace at the setup's precision, each CoeffToSlot stage writes its
/// output at its precision of `cts_k`, the polynomial runs at `poly_k` with the drop
/// `poly_level_drop`, and each deferred SlotToCoeff stage writes its output at its precision of
/// `deferred_k`. `dst` has the degree, `base2k` and rank of the setup's layout and any precision
/// up to its `k`; the last step writes it at that precision.
///
/// The result records `t` and has no noise estimate.
///
/// The operation goes through the extension point [`GBFVBootstrappingImpl`], whose derived
/// defaults compose the GBFV operations; the intermediate ciphertexts come from the arena.
///
/// # Errors
///
/// Before writing, when the setup is of the other variant, the ciphertext does not
/// record the setup's `t`, the setup is prepared for another layout than `dst` (with a
/// schedule: another degree, `base2k` or rank, or a lower precision), the ciphertext
/// and `dst` differ in degree, `base2k` or rank or exceed the module degree, `sparse_k` is zero,
/// a key of the setup's Galois elements does not cover the wider of the ciphertext and `dst`,
/// the tensor key does not cover the products of the polynomial evaluation, an encapsulation key
/// does not cover its input, a constant left unfolded (one slot) has no prepared multiplier,
/// or `scratch` is below [`Self::gbfv_ring_bootstrap_tmp_bytes`].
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

    /// Scratch of [`Self::gbfv_field_bootstrap`], as [`Self::gbfv_ring_bootstrap_tmp_bytes`] for
    /// [`Self::gbfv_ring_bootstrap`].
    fn gbfv_field_bootstrap_tmp_bytes<R, A>(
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

    /// Field bootstrapping of `a` into `dst` with the keys `keys`, of the layouts `keys_layout`,
    /// which the scratch check reads: Magma's `FieldBootstrapping`. A ciphertext of `m` under `t`,
    /// its slots in `[0, aux)`, `aux` the auxiliary modulus of the setup, becomes one of `lut[m]`
    /// under `t`. Its steps, Magma's in order:
    /// 1. the switch of the ciphertext to `p`;
    /// 2. the SlotToCoeff stages, the field multiplier folded into the first, or without any the
    ///    product by it ([`stc_multiplier`](GBFVBootstrappingSetupPrepared::stc_multiplier)),
    ///    which scales the slots by `floor(p / aux)`, multiplies by `beta^-1` modulo `t` and
    ///    compensates the trace;
    /// 3. the inner product on the grid of `p`: the result encrypts `floor(p / aux) m + e` under `p`;
    /// 4. the scaled trace onto the subring of the slots;
    /// 5. the CoeffToSlot stages, `beta` folded into the last, or without any the product by `beta`;
    /// 6. the switch to `t`;
    /// 7. the evaluation of the lookup table polynomial, which removes `e` and maps `m` to `lut[m]`.
    ///
    /// The layouts, the borrow of `a`, the metadata of the result and the refusals are those of
    /// [`Self::gbfv_ring_bootstrap`], for a setup of field bootstrapping.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_field_bootstrap<D, A, K>(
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
