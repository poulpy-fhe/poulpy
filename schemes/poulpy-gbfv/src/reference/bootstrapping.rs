//! Reference GBFV bootstrapping, composed of the GBFV operations of the selected backend: ring
//! and field bootstrapping, step by step.

use anyhow::{Result, ensure};
use poulpy_core::{
    ComponentNoise,
    api::GLWEBytesOf,
    layouts::{
        Base2K, Degree, Dnum, GGLWEInfos, GGLWEPreparedToBackendRef, GLWEInfos, GLWELayout, GetTensorKey, LWEInfos, Rank, SetK,
        TorusPrecision, prepared::GLWETensorKeyPreparedBackendRef,
    },
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, ScratchArena},
};

use crate::{
    api::{
        GBFVInnerProductOps, GBFVLinearTransformationOps, GBFVModSwitchOps, GBFVMulOps, GBFVPolynomialEvaluationOps,
        GBFVScaledTraceOps,
    },
    layouts::{
        GBFVBootstrappingKeySource, GBFVBootstrappingKeysLayout, GBFVBootstrappingLevels, GBFVBootstrappingModulus,
        GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef,
        GBFVInfos, GBFVLinearTransformationPrepared, GBFVPlaintextModulusPreparedInfos, ScratchArenaTakeGBFVCiphertext,
        layout_at,
        validation::{check_automorphism_key, check_keyswitch_key, check_scratch, check_tensor_key},
    },
    oep::GBFVEncodingImpl,
};

/// Reference bodies of [`GBFVBootstrappingImpl`](crate::oep::GBFVBootstrappingImpl), which
/// [`impl_gbfv_bootstrapping_reference_full!`](crate::impl_gbfv_bootstrapping_reference_full)
/// forwards to; an override reproduces them bit for bit. They reach every step through the
/// selected implementations of the GBFV operations.
pub trait GBFVBootstrappingReference<BE: GBFVEncodingImpl<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_bootstrap_reference`]: two ciphertexts carved at the setup's
    /// layout beside the largest query of the steps, each at the layouts it reads and writes on
    /// the setup's precision schedule, the last one into the destination, with the automorphism
    /// keys at each layout of `keys_layout`.
    fn gbfv_bootstrap_tmp_bytes_reference<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        setup: &GBFVBootstrappingSetupPrepared<BE>,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        Self: GBFVModSwitchOps<BE>
            + GBFVLinearTransformationOps<BE>
            + GBFVInnerProductOps<BE>
            + GBFVScaledTraceOps<BE>
            + GBFVMulOps<BE>
            + GBFVPolynomialEvaluationOps<BE>
            + GLWEBytesOf<BE>,
    {
        let steps: usize = steps_tmp_bytes(self, res_infos, a_infos, setup, keys_layout);
        BE::scratch_aligned(self.glwe_bytes_of_from_infos(setup.layout()))
            .checked_mul(2)
            .and_then(|buffers| buffers.checked_add(steps))
            .expect("gbfv_bootstrap: scratch size overflows usize")
    }

    /// Bootstraps `a` into `res`: ring or field bootstrapping, as the
    /// variant of `setup`, on its precision schedule ([`GBFVBootstrappingSetupPrepared::levels`]),
    /// the steps [`GBFVBootstrappingOps`](crate::api::GBFVBootstrappingOps) lists, each through
    /// the selected implementation of its operation: the modulus switch of `a` to `leading_k`
    /// into the arena, the relabeling to `p`
    /// ([`GBFVBootstrappingModuli::switch_ptxt_mod`](crate::layouts::GBFVBootstrappingModuli::switch_ptxt_mod)),
    /// the linear transformations of the leading SlotToCoeff stages (or, for a field setup
    /// without any, the product by its multiplier), the inner product on the grid of `p^2`
    /// (ring) or `p` (field), the scaled trace in place, the CoeffToSlot stages (or the product
    /// by `beta^2`, `beta` for a field setup, without any), the switch to `t^2` (ring) or `t`
    /// (field), the modulus switch to `poly_k` when the precision differs, the polynomial
    /// evaluation and, for a ring setup, the switch to `p`, the deferred SlotToCoeff stages and
    /// the switch to `t`, each step written at its precision of the schedule and the last one
    /// into `res`. The steps alternate between two ciphertexts carved at the setup's layout;
    /// `a` is only read. Every step is checked first, so that none refuses after the first
    /// write. `res` records `t` and no noise estimate.
    fn gbfv_bootstrap_reference<D, A, K>(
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
        K: GBFVBootstrappingKeySource<BE>,
        Self: GBFVModSwitchOps<BE>
            + GBFVLinearTransformationOps<BE>
            + GBFVInnerProductOps<BE>
            + GBFVScaledTraceOps<BE>
            + GBFVMulOps<BE>
            + GBFVPolynomialEvaluationOps<BE>
            + GLWEBytesOf<BE>
            + ModuleN,
    {
        const OP: &str = "gbfv_bootstrap";
        let ring: bool = matches!(setup.params().variant, GBFVBootstrappingVariant::Ring { .. });
        let tmp_bytes: usize = self.gbfv_bootstrap_tmp_bytes_reference(&*res, a, setup, keys.keys_layout());
        let resolved: ResolvedKeys<'_, BE, K> =
            check_bootstrap(OP, self.n(), setup, &*res, a, keys, ring, tmp_bytes, scratch.available())?;
        bootstrap_steps(self, setup, res, a, keys, &resolved, ring, &mut (), scratch)
    }
}

impl<BE: GBFVEncodingImpl<ZnxWord = i64>> GBFVBootstrappingReference<BE> for Module<BE> {}

/// A point of the precision schedule at which [`gbfv_bootstrap_observed`] hands its observer the
/// current ciphertext.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GBFVBootstrapPoint {
    /// The input of the inner product, under `p`: the input switched to the leading precision,
    /// after the SlotToCoeff stages before the inner product or the field multiplier.
    InnerProductInput,
    /// The output of the CoeffToSlot stage of this index, under the modulus of the grid.
    CoeffToSlot(usize),
    /// The input of the polynomial, at its precision and under its modulus, `t^2` or `t`.
    PolynomialInput,
    /// The output of the deferred SlotToCoeff stage of this index, under `p`: for the last one,
    /// the destination before its switch to `t`.
    Deferred(usize),
}

/// What [`gbfv_bootstrap_observed`] calls at each [`GBFVBootstrapPoint`]: it reads the current
/// ciphertext with the arena beside the two ciphertexts the steps alternate between, and writes
/// nothing the bootstrapping reads.
pub(crate) trait GBFVBootstrapObserver<BE: Backend> {
    /// Reads `ct` at `point`.
    fn observe<C: GBFVCiphertextToBackendRef<BE>>(
        &mut self,
        point: GBFVBootstrapPoint,
        ct: &C,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;
}

/// No observer: the bootstrapping of the reference.
impl<BE: Backend> GBFVBootstrapObserver<BE> for () {
    fn observe<C: GBFVCiphertextToBackendRef<BE>>(
        &mut self,
        _point: GBFVBootstrapPoint,
        _ct: &C,
        _scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        Ok(())
    }
}

/// Scratch of [`gbfv_bootstrap_observed`]: that of
/// [`GBFVBootstrappingReference::gbfv_bootstrap_tmp_bytes_reference`], with `observer_bytes`, the
/// arena its observer takes, beside the two carved ciphertexts.
pub(crate) fn gbfv_bootstrap_observed_tmp_bytes<BE, M, R, A>(
    module: &M,
    res_infos: &R,
    a_infos: &A,
    setup: &GBFVBootstrappingSetupPrepared<BE>,
    keys_layout: &GBFVBootstrappingKeysLayout,
    observer_bytes: usize,
) -> usize
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    M: GBFVModSwitchOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVInnerProductOps<BE>
        + GBFVScaledTraceOps<BE>
        + GBFVMulOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GLWEBytesOf<BE>,
    R: GLWEInfos,
    A: GLWEInfos,
{
    let steps: usize = steps_tmp_bytes(module, res_infos, a_infos, setup, keys_layout).max(observer_bytes);
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(setup.layout()))
        .checked_mul(2)
        .and_then(|buffers| buffers.checked_add(steps))
        .expect("gbfv_bootstrap: scratch size overflows usize")
}

/// [`GBFVBootstrappingReference::gbfv_bootstrap_reference`], which hands `observer` the current
/// ciphertext at each [`GBFVBootstrapPoint`] of the schedule: the same checks, steps and result,
/// bit for bit. `observer_bytes` is the arena the observer takes, which
/// [`gbfv_bootstrap_observed_tmp_bytes`] counts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gbfv_bootstrap_observed<BE, M, D, A, K, O>(
    module: &M,
    res: &mut D,
    a: &A,
    setup: &GBFVBootstrappingSetupPrepared<BE>,
    keys: &K,
    observer: &mut O,
    observer_bytes: usize,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    M: GBFVModSwitchOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVInnerProductOps<BE>
        + GBFVScaledTraceOps<BE>
        + GBFVMulOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GLWEBytesOf<BE>
        + ModuleN,
    D: GBFVCiphertextToBackendMut<BE>,
    A: GBFVCiphertextToBackendRef<BE>,
    K: GBFVBootstrappingKeySource<BE>,
    O: GBFVBootstrapObserver<BE>,
{
    const OP: &str = "gbfv_bootstrap";
    let ring: bool = matches!(setup.params().variant, GBFVBootstrappingVariant::Ring { .. });
    let tmp_bytes: usize = gbfv_bootstrap_observed_tmp_bytes(module, &*res, a, setup, keys.keys_layout(), observer_bytes);
    let resolved: ResolvedKeys<'_, BE, K> =
        check_bootstrap(OP, module.n(), setup, &*res, a, keys, ring, tmp_bytes, scratch.available())?;
    bootstrap_steps(module, setup, res, a, keys, &resolved, ring, observer, scratch)
}

/// The largest query of the steps of a bootstrapping of a ciphertext of the layout of `a_infos`
/// into a destination of the layout of `res_infos`, each step at the layouts it reads and writes on
/// the setup's schedule: the switch of the input down to the leading precision, the SlotToCoeff
/// stages before the inner product (or the field multiplier) at that precision, the inner product
/// from it to the setup's precision, the trace there, each CoeffToSlot stage from the precision of
/// its input to its own (or the folded constant), the switch to the polynomial's precision when it
/// differs, the polynomial and each deferred SlotToCoeff stage, the last step into the
/// destination.
fn steps_tmp_bytes<BE, M, R, A>(
    module: &M,
    res_infos: &R,
    a_infos: &A,
    setup: &GBFVBootstrappingSetupPrepared<BE>,
    keys_layout: &GBFVBootstrappingKeysLayout,
) -> usize
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    M: ?Sized
        + GBFVModSwitchOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVInnerProductOps<BE>
        + GBFVScaledTraceOps<BE>
        + GBFVMulOps<BE>
        + GBFVPolynomialEvaluationOps<BE>,
    R: GLWEInfos,
    A: GLWEInfos,
{
    let levels: &GBFVBootstrappingLevels = setup.levels();
    let layout: GLWELayout = *setup.layout();
    let at = |k: TorusPrecision| layout_at(&layout, k);
    let ring: bool = matches!(setup.params().variant, GBFVBootstrappingVariant::Ring { .. });
    let deferred: usize = setup.stc_deferred();
    let stage = |res: &GLWELayout, a: &GLWELayout, map: &GBFVLinearTransformationPrepared<BE>| {
        keys_layout
            .automorphism_key_layouts()
            .map(|key| module.gbfv_linear_transformation_eval_tmp_bytes(res, a, map, key))
            .max()
            .unwrap_or(0)
    };
    let leading: GLWELayout = at(levels.leading_k);
    let mut bytes: usize = module.gbfv_mod_switch_tmp_bytes(&leading, a_infos);
    for map in &setup.stc_maps()[deferred..] {
        bytes = bytes.max(stage(&leading, &leading, map));
    }
    if let (true, Some(multiplier)) = (!ring && setup.stc_maps().is_empty(), setup.stc_multiplier()) {
        bytes = bytes.max(module.gbfv_mul_pt_tmp_bytes(&leading, &leading, multiplier));
    }
    bytes = bytes.max(module.gbfv_inner_product_tmp_bytes(
        levels.sparse_k,
        &layout,
        &leading,
        setup.grid(),
        &keys_layout.dense_to_sparse,
        &keys_layout.sparse_to_dense,
    ));
    for key in keys_layout.automorphism_key_layouts() {
        bytes = bytes.max(module.gbfv_scaled_trace_tmp_bytes(&layout, &layout, key));
    }
    let mut current: GLWELayout = layout;
    for (map, &k) in setup.cts_maps().iter().zip(&levels.cts_k) {
        let res: GLWELayout = at(k);
        bytes = bytes.max(stage(&res, &current, map));
        current = res;
    }
    if let (true, Some(multiplier)) = (setup.cts_maps().is_empty(), setup.cts_multiplier()) {
        bytes = bytes.max(module.gbfv_mul_pt_tmp_bytes(&current, &current, multiplier));
    }
    if current.k != levels.poly_k {
        let res: GLWELayout = at(levels.poly_k);
        bytes = bytes.max(module.gbfv_mod_switch_tmp_bytes(&res, &current));
        current = res;
    }
    let last: GLWELayout = res_infos.glwe_layout();
    let res: GLWELayout = if deferred == 0 { last } else { at(levels.poly_k) };
    bytes = bytes.max(module.gbfv_polynomial_eval_tmp_bytes(
        &res,
        &current,
        setup.polynomial(),
        setup.polynomial_ptxt_mod(),
        &keys_layout.tensor_key,
    ));
    current = res;
    for (index, (map, &k)) in setup.stc_maps()[..deferred].iter().zip(&levels.deferred_k).enumerate() {
        let res: GLWELayout = if index + 1 == deferred { last } else { at(k) };
        bytes = bytes.max(stage(&res, &current, map));
        current = res;
    }
    bytes
}

/// The keys of a bootstrapping its checks resolved, which its steps use as resolved: the tensor key
/// of the polynomial evaluation and the encapsulation keys of the inner product.
struct ResolvedKeys<'k, BE: Backend + 'k, K: GBFVBootstrappingKeySource<BE>> {
    tensor_key: ResolvedTensorKey<'k, BE, K>,
    dense_to_sparse: &'k K::SwitchingKey,
    sparse_to_dense: &'k K::SwitchingKey,
}

/// The tensor key the checks resolved, as the polynomial evaluation reads it: of its layout, and
/// looked up again from the same source, at the precision of the products the checks resolved it
/// at, as a prepared key's view cannot be borrowed again.
struct ResolvedTensorKey<'k, BE: Backend + 'k, K> {
    keys: &'k K,
    key: GLWETensorKeyPreparedBackendRef<'k, BE>,
}

impl<BE: Backend, K: GetTensorKey<BE>> GetTensorKey<BE> for ResolvedTensorKey<'_, BE, K> {
    fn lookup_tensor_key(&self, k: TorusPrecision) -> poulpy_core::Result<GLWETensorKeyPreparedBackendRef<'_, BE>> {
        self.keys.lookup_tensor_key(k)
    }
}

impl<BE: Backend, K> LWEInfos for ResolvedTensorKey<'_, BE, K> {
    fn noise(&self) -> Option<ComponentNoise> {
        self.key.noise()
    }

    fn n(&self) -> Degree {
        self.key.n()
    }

    fn k(&self) -> TorusPrecision {
        self.key.k()
    }

    fn size(&self) -> usize {
        self.key.size()
    }

    fn base2k(&self) -> Base2K {
        self.key.base2k()
    }

    fn max_size(&self) -> usize {
        self.key.max_size()
    }
}

impl<BE: Backend, K> GLWEInfos for ResolvedTensorKey<'_, BE, K> {
    fn rank(&self) -> Rank {
        self.key.rank()
    }
}

impl<BE: Backend, K> GGLWEInfos for ResolvedTensorKey<'_, BE, K> {
    fn k_aux(&self) -> TorusPrecision {
        self.key.k_aux()
    }

    fn dnum(&self) -> Dnum {
        self.key.dnum()
    }

    fn k_digit(&self) -> TorusPrecision {
        self.key.k_digit()
    }

    fn rank_in(&self) -> Rank {
        self.key.rank_in()
    }

    fn rank_out(&self) -> Rank {
        self.key.rank_out()
    }

    fn k_offset(&self) -> TorusPrecision {
        self.key.k_offset()
    }

    fn stride(&self) -> usize {
        self.key.stride()
    }
}

/// Refuses, before any write, the operands of a bootstrapping, ring bootstrapping when `ring`:
/// a ciphertext not recording the setup's `t`, a destination of another layout than the setup's
/// or a higher precision, mismatched shapes, a key that does not cover its step, a constant left
/// unfolded without its multiplier, and an arena below `tmp_bytes`. Returns the keys it resolved
/// otherwise.
#[allow(clippy::too_many_arguments)]
fn check_bootstrap<'k, BE, D, A, K>(
    op: &'static str,
    module_n: usize,
    setup: &GBFVBootstrappingSetupPrepared<BE>,
    res: &D,
    a: &A,
    keys: &'k K,
    ring: bool,
    tmp_bytes: usize,
    available: usize,
) -> Result<ResolvedKeys<'k, BE, K>>
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + 'k,
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
    K: GBFVBootstrappingKeySource<BE>,
{
    ensure!(
        a.ptxt_mod().is_some_and(|recorded| **recorded == **setup.moduli().t()),
        "{op}: the ciphertext does not record the plaintext modulus t of the setup"
    );
    let levels: &GBFVBootstrappingLevels = setup.levels();
    let layout: &GLWELayout = setup.layout();
    // The destination has the degree, base2k and rank of the setup's layout and any precision up
    // to its own, at which the last step writes.
    ensure!(
        res.n() == layout.n && res.base2k() == layout.base2k && res.rank() == layout.rank && res.k() <= layout.k,
        "{op}: the setup is prepared for another layout than the destination"
    );
    ensure!(
        a.n() == res.n() && a.base2k() == res.base2k() && a.rank() == res.rank() && res.n().as_usize() <= module_n,
        "{op}: the ciphertext and the destination differ in degree, base2k or rank, or exceed the module degree"
    );
    let sparse_k: TorusPrecision = levels.sparse_k;
    // The keys of every step: the automorphisms of the stages and of the trace, the tensor key of
    // the polynomial evaluation and the encapsulation keys of the inner product. No step reads
    // the input but its switch down to the leading precision, and none writes above the setup's
    // precision.
    let stages_k: TorusPrecision = layout.k;
    for &galois in setup.galois_elements() {
        check_automorphism_key(op, res, keys, galois, stages_k)?;
    }
    let poly_k: TorusPrecision = GBFVPlaintextModulusPreparedInfos::k(setup.polynomial_ptxt_mod());
    let tensor_k: TorusPrecision = setup.polynomial_ptxt_mod().scaled_by_t_layout(&layout_at(res, poly_k)).k;
    let tensor_key = ResolvedTensorKey {
        keys,
        key: check_tensor_key(op, res, keys, tensor_k)?,
    };
    let sparse_input_k: TorusPrecision = levels.leading_k.min(sparse_k);
    let inner_k: TorusPrecision = layout.k;
    let dense_to_sparse = keys.get_dense_to_sparse_key(sparse_input_k).map_err(|e| {
        anyhow::Error::new(e).context(format!("{op}: the dense-to-sparse key does not cover the sparse ciphertext"))
    })?;
    let sparse_to_dense = keys
        .get_sparse_to_dense_key(inner_k)
        .map_err(|e| anyhow::Error::new(e).context(format!("{op}: the sparse-to-dense key does not cover the inner product")))?;
    check_keyswitch_key(op, &layout_at(res, sparse_k), dense_to_sparse, sparse_input_k)?;
    check_keyswitch_key(op, &layout_at(res, inner_k), sparse_to_dense, inner_k)?;
    ensure!(
        !setup.cts_maps().is_empty() || setup.cts_multiplier().is_some(),
        "{op}: the setup has neither CoeffToSlot stages nor their multiplier"
    );
    ensure!(
        ring || !setup.stc_maps().is_empty() || setup.stc_multiplier().is_some(),
        "{op}: the setup has neither SlotToCoeff stages nor their multiplier"
    );
    check_scratch(op, tmp_bytes, available)?;
    Ok(ResolvedKeys {
        tensor_key,
        dense_to_sparse,
        sparse_to_dense,
    })
}

/// Bootstrapping on the setup's precision schedule, ring (`ring`) or field bootstrapping, each
/// step at its precision: a copy of `a` switched down to
/// `levels.leading_k`, which is switched to `p` (`a` is neither written nor relabeled), the
/// SlotToCoeff stages before the inner product at that precision, the inner product and the
/// trace at the setup's precision, each CoeffToSlot stage at its precision, the polynomial at
/// `levels.poly_k` (its input switched to it if needed) and each deferred SlotToCoeff stage at
/// its precision. The steps alternate between two ciphertexts carved at the setup's layout and
/// narrowed in place; the last one writes `res`. `observer` reads the current ciphertext at each
/// [`GBFVBootstrapPoint`]. The operands are checked by the caller.
#[allow(clippy::too_many_arguments)]
fn bootstrap_steps<BE, M, D, A, K, O>(
    module: &M,
    setup: &GBFVBootstrappingSetupPrepared<BE>,
    res: &mut D,
    a: &A,
    keys: &K,
    resolved: &ResolvedKeys<'_, BE, K>,
    ring: bool,
    observer: &mut O,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    M: ?Sized
        + GBFVModSwitchOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVInnerProductOps<BE>
        + GBFVScaledTraceOps<BE>
        + GBFVMulOps<BE>
        + GBFVPolynomialEvaluationOps<BE>,
    D: GBFVCiphertextToBackendMut<BE>,
    A: GBFVCiphertextToBackendRef<BE>,
    K: GBFVBootstrappingKeySource<BE>,
    O: GBFVBootstrapObserver<BE>,
{
    let moduli = setup.moduli();
    let levels: &GBFVBootstrappingLevels = setup.levels();
    let layout: GLWELayout = *setup.layout();
    let (dense_to_sparse, sparse_to_dense) = (
        resolved.dense_to_sparse.to_backend_ref(),
        resolved.sparse_to_dense.to_backend_ref(),
    );
    let (buf_a, rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&layout);
    let (mut buf_b, mut rest) = rest.take_gbfv_ciphertext_scratch(&layout);
    let mut buf_a = buf_a;
    // Where the current ciphertext is: the second buffer, and the destination once the last step
    // wrote it.
    let mut in_b: bool = false;
    let mut in_dst: bool = false;

    // A step from the current ciphertext into the other buffer at the precision `k`, or into
    // `res` for the last one.
    macro_rules! step {
        ($k:expr, $last:expr, |$out:ident, $inp:ident| $body:expr) => {{
            if $last {
                if in_b {
                    let ($out, $inp) = (&mut *res, &buf_b);
                    $body?;
                } else {
                    let ($out, $inp) = (&mut *res, &buf_a);
                    $body?;
                }
                in_dst = true;
            } else if in_b {
                buf_a.set_k($k);
                let ($out, $inp) = (&mut buf_a, &buf_b);
                $body?;
                in_b = false;
            } else {
                buf_b.set_k($k);
                let ($out, $inp) = (&mut buf_b, &buf_a);
                $body?;
                in_b = true;
            }
        }};
    }
    // A step on the current ciphertext in place.
    macro_rules! assign {
        (|$cur:ident| $body:expr) => {{
            if in_dst {
                let $cur = &mut *res;
                $body?;
            } else if in_b {
                let $cur = &mut buf_b;
                $body?;
            } else {
                let $cur = &mut buf_a;
                $body?;
            }
        }};
    }
    // The current ciphertext, handed to the observer at `point`.
    macro_rules! observe {
        ($point:expr) => {{
            if in_dst {
                observer.observe($point, &*res, &mut rest)?;
            } else if in_b {
                observer.observe($point, &buf_b, &mut rest)?;
            } else {
                observer.observe($point, &buf_a, &mut rest)?;
            }
        }};
    }

    // Switch down to the leading precision, then to the BFV domain.
    buf_a.set_k(levels.leading_k);
    module.gbfv_mod_switch(&mut buf_a, a, &mut rest)?;
    assign!(|cur| moduli.switch_ptxt_mod(cur, GBFVBootstrappingModulus::P));

    // SlotToCoeff before the inner product, or the field multiplier without any stage.
    let deferred: usize = setup.stc_deferred();
    for map in &setup.stc_maps()[deferred..] {
        step!(levels.leading_k, false, |out, inp| module
            .gbfv_linear_transformation_eval(out, inp, map, keys, &mut rest));
    }
    if !ring && setup.stc_maps().is_empty() {
        let multiplier = setup.stc_multiplier().expect("checked by the caller");
        assign!(|cur| module.gbfv_mul_pt_assign(cur, multiplier, &mut rest));
    }
    observe!(GBFVBootstrapPoint::InnerProductInput);

    // Inner product and trace, at the setup's precision.
    step!(layout.k, false, |out, inp| module.gbfv_inner_product(
        levels.sparse_k,
        out,
        inp,
        setup.grid(),
        &dense_to_sparse,
        &sparse_to_dense,
        &mut rest,
    ));
    assign!(|cur| module.gbfv_scaled_trace_assign(Degree(setup.nb_slots() as u32), cur, keys, &mut rest));

    // CoeffToSlot, or the folded constant without any stage, and the switch to the GBFV domain.
    for (index, (map, &k)) in setup.cts_maps().iter().zip(&levels.cts_k).enumerate() {
        step!(k, false, |out, inp| module
            .gbfv_linear_transformation_eval(out, inp, map, keys, &mut rest));
        observe!(GBFVBootstrapPoint::CoeffToSlot(index));
    }
    if setup.cts_maps().is_empty() {
        let multiplier = setup.cts_multiplier().expect("checked by the caller");
        assign!(|cur| module.gbfv_mul_pt_assign(cur, multiplier, &mut rest));
    }
    let modulus: GBFVBootstrappingModulus = if ring {
        GBFVBootstrappingModulus::TSquare
    } else {
        GBFVBootstrappingModulus::T
    };
    assign!(|cur| moduli.switch_ptxt_mod(cur, modulus));

    // The polynomial, at the precision it is prepared for.
    let current_k: TorusPrecision = if in_b { buf_b.k() } else { buf_a.k() };
    if current_k != levels.poly_k {
        step!(levels.poly_k, false, |out, inp| module.gbfv_mod_switch(out, inp, &mut rest));
    }
    observe!(GBFVBootstrapPoint::PolynomialInput);
    step!(levels.poly_k, deferred == 0, |out, inp| module.gbfv_polynomial_eval(
        out,
        inp,
        setup.polynomial(),
        setup.polynomial_ptxt_mod(),
        &resolved.tensor_key,
        &mut rest
    ));

    // The deferred SlotToCoeff stages of ring bootstrapping.
    if deferred > 0 {
        assign!(|cur| moduli.switch_ptxt_mod(cur, GBFVBootstrappingModulus::P));
        for (index, (map, &k)) in setup.stc_maps()[..deferred].iter().zip(&levels.deferred_k).enumerate() {
            step!(k, index + 1 == deferred, |out, inp| module
                .gbfv_linear_transformation_eval(out, inp, map, keys, &mut rest));
            observe!(GBFVBootstrapPoint::Deferred(index));
        }
    }
    debug_assert!(in_dst, "the last step wrote the destination");
    moduli.switch_ptxt_mod(res, GBFVBootstrappingModulus::T)
}
