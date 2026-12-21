//! Public GBFV bootstrapping: ring and field bootstrapping.

use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::ScratchArena;

use crate::{
    layouts::{
        GBFVBootstrappingKeySource, GBFVBootstrappingKeysLayout, GBFVBootstrappingSetupPrepared, GBFVCiphertextToBackendMut,
        GBFVCiphertextToBackendRef,
    },
    oep::GBFVEncodingImpl,
};

/// GBFV bootstrapping, the ring and field bootstrapping of eprint 2025/1104.
///
/// [`Self::gbfv_bootstrap`] is one operation: the setup decides the variant
/// ([`GBFVBootstrappingVariant`](crate::layouts::GBFVBootstrappingVariant), of the
/// [`GBFVBootstrappingParams`](crate::layouts::GBFVBootstrappingParams) the setup was built
/// with), with the keys of
/// [`GBFVBootstrappingSetup::generate_keys`](crate::layouts::GBFVBootstrappingSetup::generate_keys).
/// [`Self::gbfv_mod_raise`] runs its mod raise alone, on the same setup and keys.
///
/// # Ring bootstrapping
///
/// A ciphertext of `m` under the GBFV modulus `t` of the setup is refreshed into a ciphertext of
/// `m` under `t`. Its steps, in order:
/// 1. the switch of the ciphertext to the BFV modulus `p`, which only changes the plaintext
///    modulus it records ([`GBFVBootstrappingModuli::switch_ptxt_mod`](crate::layouts::GBFVBootstrappingModuli::switch_ptxt_mod));
/// 2. the SlotToCoeff stages from [`stc_deferred`](GBFVBootstrappingSetupPrepared::stc_deferred) on;
/// 3. the mod raise to `p^2` with the encapsulation keys, at the sparse
///    precision `sparse_k` of the schedule ([`Self::gbfv_mod_raise`]): the result encrypts
///    `p m + e` under `p^2`, `e` the small rounding error of the sparse secret;
/// 4. the scaled trace onto the subring of the slots ([`GBFVScaledTraceOps`](crate::api::GBFVScaledTraceOps)),
///    whose factor `n / nb_slots` the post-multiplier compensates;
/// 5. the CoeffToSlot stages, `beta_sq = p^2 / t_sq` folded into the last, or without any the
///    product by `beta_sq`, `t_sq` the generator of `(t^2)` of the setup's moduli
///    ([`GBFVBootstrappingModuli::t_square`](crate::layouts::GBFVBootstrappingModuli::t_square))
///    ([`cts_multiplier`](GBFVBootstrappingSetupPrepared::cts_multiplier));
/// 6. the switch to `t_sq`;
/// 7. the evaluation of the lowest digit removal polynomial, times the post-multiplier, which
///    removes `e`;
/// 8. the switch to `p`, the deferred SlotToCoeff stages and the switch to `t`.
///
/// # Field bootstrapping
///
/// A ciphertext of `m` under `t`, its slots in `[0, aux)`, `aux` the auxiliary modulus of the
/// setup, becomes one of `lut[m]` under `t`. Its steps, in order:
/// 1. the switch of the ciphertext to `p`;
/// 2. the SlotToCoeff stages, the field multiplier folded into the first, or without any the
///    product by it ([`stc_multiplier`](GBFVBootstrappingSetupPrepared::stc_multiplier)),
///    which scales the slots by `floor(p / aux)`, multiplies by `beta^-1` modulo `t` and
///    compensates the trace;
/// 3. the mod raise to `p`: the result encrypts `floor(p / aux) m + e` under
///    `p`;
/// 4. the scaled trace onto the subring of the slots;
/// 5. the CoeffToSlot stages, `beta` folded into the last, or without any the product by `beta`;
/// 6. the switch to `t`;
/// 7. the evaluation of the lookup table polynomial, which removes `e` and maps `m` to `lut[m]`.
///
/// ## Lifted field bootstrapping
///
/// With `lifting` (the field variant's flag), SlotToCoeff runs modulo `p^2`. The input is a
/// ciphertext under `t_sq`, the generator of `(t^2)` of the setup's moduli, whose slots, modulo
/// `p^2`, hold `m + aux v`, `m` in `[0, aux)` and `v` an overflow, such as a sum of field
/// bootstrapping outputs carries; the output is still `lut[m]` under `t`. The steps change as
/// follows:
/// 1. the switch is to `p^2`;
/// 2. SlotToCoeff runs modulo `p^2`, its multiplier scaling the slots by `round(p^2 / aux)`,
///    multiplying by `beta_sq^-1` modulo `t_sq` and compensating the trace;
/// 3. the mod raise to `p` divides by `p`: the result encrypts `round(p^2 / aux) m / p + e`
///    under `p`, the overflow adding at most `|v| aux / (2 p)` to `e`.
///
/// The other steps are those of field bootstrapping. The lookup table polynomial reads the
/// fractional scale `round(p^2 / aux) / p`, and the overflow counts against its noise bound `B`.
/// An even table must satisfy `lut[m] = lut[aux - m]`.
///
/// # Precision schedule
///
/// Every step runs at its precision of the schedule the setup was prepared on
/// ([`GBFVBootstrappingSetup::prepare`](crate::layouts::GBFVBootstrappingSetup::prepare),
/// [`GBFVBootstrappingSetupPrepared::levels`],
/// [`GBFVBootstrappingLevels`](crate::layouts::GBFVBootstrappingLevels)). `a`, of
/// the degree, `base2k` and rank of the setup's layout and any precision, is first switched to
/// `leading_k` ([`GBFVModSwitchOps`](crate::api::GBFVModSwitchOps)) into the arena and is only
/// read; the leading SlotToCoeff stages run at `leading_k`, the mod raise and the trace at
/// the setup's precision, each CoeffToSlot stage writes its output at its precision of `cts_k`,
/// the polynomial runs at `poly_k` with the drop `poly_level_drop`, and each deferred SlotToCoeff
/// stage writes its output at its precision of `deferred_k`. `res` has the degree, `base2k` and
/// rank of the setup's layout and any precision up to its `k`; the last step writes it at that
/// precision.
///
/// The result records `t` and has no noise estimate.
///
/// The operation goes through the extension point
/// [`GBFVBootstrappingImpl`](crate::oep::GBFVBootstrappingImpl), whose reference composes the
/// GBFV operations of the selected backend; the two ciphertexts its steps alternate between
/// come from the arena.
///
/// # Errors
///
/// Before writing, so that `res` is left untouched, when the ciphertext does not record the
/// setup's `t` (`t_sq` for lifted field bootstrapping); the setup is prepared for another degree, `base2k` or rank than `res` or a lower
/// precision; the ciphertext and `res` differ in degree, `base2k` or rank or exceed the module
/// degree; the key of a Galois element of the setup is missing, does not cover the setup's
/// precision `k` ([`GBFVBootstrappingSetupPrepared::layout`]) or has another degree, `base2k` or
/// output rank than `res`; the tensor key does not cover the products of the polynomial
/// evaluation or has another `base2k` or output rank than `res`; an encapsulation key does not
/// cover its input (the sparse precision for the key to the sparse secret, the setup's precision
/// for the key back) or has another degree, `base2k` or ranks than `res`; a constant left
/// unfolded (one slot) has no prepared multiplier; or `scratch` is below
/// [`Self::gbfv_bootstrap_tmp_bytes`].
pub trait GBFVBootstrappingOps<BE: GBFVEncodingImpl> {
    /// Scratch of [`Self::gbfv_bootstrap`] for a destination of the layout of `res_infos`, a
    /// ciphertext of the layout of `a_infos` and keys of the layouts of `keys_layout`.
    fn gbfv_bootstrap_tmp_bytes<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Bootstraps `a` into `res`, ring or field bootstrapping as `setup` was built for, with the
    /// keys `keys`, whose layouts ([`GBFVBootstrappingKeySource::keys_layout`]) the scratch check
    /// reads.
    fn gbfv_bootstrap<D, A, K>(
        &self,
        res: &mut D,
        a: &A,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        K: GBFVBootstrappingKeySource<BE>;

    /// Scratch of [`Self::gbfv_mod_raise`] for a destination of the layout of `res_infos`, a
    /// ciphertext of the layout of `a_infos` and encapsulation keys of the layouts of
    /// `keys_layout`.
    fn gbfv_mod_raise_tmp_bytes<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// The mod raise of bootstrapping, step 3 of either variant, into `res`: a ciphertext `a` of
    /// `m` under the BFV modulus `p` of the setup becomes a nearly noiseless one of `p m + e'`
    /// under `M = p^2` (ring bootstrapping) or of `m + e'` under `M = p` (field bootstrapping),
    /// `M` the modulus of the setup's mod raise
    /// ([`GBFVBootstrappingSetupPrepared::mod_raise`]), with `e'` the small rounding error of a
    /// sparse secret.
    ///
    /// The rounding keeps the phase, so a ciphertext of `x` under the integer modulus `c` becomes
    /// one of `(M / c) x + e'` under `M`, for `c` any of `sqrt(M)`, `M` and `M^2`. In particular,
    /// a ciphertext of `x` under `p^2` becomes, under `M = p`, one of `x / p + e'`: the message is
    /// divided by `p` and its fractional part, below 1 in absolute value, joins the noise.
    ///
    /// It runs three steps with the encapsulation keys of `keys`:
    /// 1. the switch of `a` with the dense-to-sparse key into a sparse ciphertext of the precision
    ///    `sparse_k` of the setup's schedule
    ///    ([`GBFVBootstrappingLevels`](crate::layouts::GBFVBootstrappingLevels)), a modulus switch
    ///    to `2^sparse_k` and a key switch, the core key switch after the normalization of `a` at
    ///    `sparse_k`;
    /// 2. its mod up to `M`, its rounding to the grid `(1 / M) Z`: a modulus switch to `M` and a
    ///    scaling back, which records `M`;
    /// 3. the switch back to the dense secret into `res` with the sparse-to-dense key.
    ///
    /// The rounding multiplies the error of the sparse ciphertext by `M`, so the schedule's
    /// `sparse_k` exceeds `log2(M)` with the margin of that error, and `res` must be wide enough
    /// for the switch back. The result records `M` and has no noise estimate.
    ///
    /// # Errors
    ///
    /// Before writing, so that `res` is left untouched, when the ciphertext records no plaintext
    /// modulus or one that is not an integer `c` with `c^2 = M`, `c = M` or `c = M^2`, the destination and
    /// the ciphertext differ in degree, `base2k` or rank, exceed the module degree or lie below
    /// the backend's minimum degree, the ciphertext's `base2k` is not the setup's, the destination
    /// is more precise than the setup, an encapsulation key does not cover its input (the
    /// dense-to-sparse key the ciphertext at the smaller of its precision and `sparse_k`, the
    /// sparse-to-dense key the destination) or has another degree, `base2k` or rank than the
    /// ciphertext, or `scratch` is below [`Self::gbfv_mod_raise_tmp_bytes`].
    fn gbfv_mod_raise<D, A, K>(
        &self,
        res: &mut D,
        a: &A,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        K: GBFVBootstrappingKeySource<BE>;
}
