//! Circuits of the suite and their values, computed with `poulpy-hal` operations.

use std::ops::{Deref, DerefMut};

use poulpy_hal::{
    api::{
        ScalarZnxFillDistribution, ScratchOwnedAlloc, ScratchOwnedBorrow, SvpApplyDft, SvpApplyDftTmpBytes, SvpPPolAlloc,
        SvpPPolPrepare, VecZnxAdd, VecZnxAddAssign, VecZnxAddNoise, VecZnxAutomorphism, VecZnxBigAddAssign,
        VecZnxBigAddSmallAssign, VecZnxBigAlloc, VecZnxBigFromSmall, VecZnxBigNormalize, VecZnxBigNormalizeCarryTmpBytes,
        VecZnxBigNormalizeTmpBytes, VecZnxCopy, VecZnxDftAlloc, VecZnxFillUniformSource, VecZnxGadgetDecompose,
        VecZnxGadgetDecomposeTmpBytes, VecZnxIdftApply, VecZnxIdftApplyTmpBytes, VecZnxNormalize, VecZnxNormalizeTmpBytes,
        VecZnxRotate, VecZnxSubAssign, VecZnxSwitchRing,
    },
    layouts::{
        Backend, Module, PrepareHint, Ring, RoundingCarry, RoundingWitness, ScratchArena, ScratchOwned, Standard, SvpPPolOwned,
        SvpPPolToBackendMut, SvpPPolToBackendRef, VecZnx, VecZnxAsScalarBackendMut, VecZnxAsScalarBackendRef, VecZnxBigOwned,
        VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxDftOwned, VecZnxDftToBackendMut, VecZnxDftToBackendRef, ZnxView,
        ZnxViewMut, vec_znx_alloc_zeroed, vec_znx_backend_mut, vec_znx_backend_ref,
    },
    prng::PRNGId,
    sampling::{Distribution, Noise},
    source::{PrivateSeed, PublicSeed, Source},
    test_suite::{TestBackend, download_vec_znx, upload_vec_znx},
};

use crate::{
    derived::rounded_layout,
    layouts::{
        Circuit, CircuitChain, CircuitChainBlock, CircuitFactor, CircuitMask, CircuitNode, CircuitOperand, CircuitOperandRole,
        CircuitOutput, CircuitTerm, CircuitValue, CircuitValueKind, CircuitValueLayout, CircuitWire, Instance, Rounding, Trace,
        VerifierKeys,
    },
    test_suite::VHETestModule,
};

/// Limbs of the values of the suite.
pub(crate) const SIZE: usize = 3;

/// `eta` of the centered binomial the noise of [`encryption_circuit`] is drawn from, that of [`Noise::ENCRYPTION`].
pub(crate) const ETA: usize = 21;

/// Bound on the plaintext of [`encryption_circuit`], in units of its precision.
pub(crate) const PT_BOUND: u64 = 8;

/// Galois element of the automorphism of [`evaluation_circuit`].
pub(crate) const GALOIS: i64 = 5;

/// One value of a circuit on the backend `BE`, shortened for the suite.
pub(crate) type Value<BE, Rg> = VecZnx<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord, Rg>;

/// The values of one block, in the order of its circuit, with the seed of each value the circuit samples.
pub(crate) struct Assignment<BE: Backend, Rg: Ring> {
    values: Vec<Value<BE, Rg>>,
    /// Per value, the seed it was drawn from: `None` for a value that is not sampled.
    pub(crate) seeds: Vec<Option<[u8; 32]>>,
}

impl<BE: Backend, Rg: Ring> From<Vec<Value<BE, Rg>>> for Assignment<BE, Rg> {
    /// Values none of which is sampled.
    fn from(values: Vec<Value<BE, Rg>>) -> Self {
        Self {
            seeds: vec![None; values.len()],
            values,
        }
    }
}

impl<BE: Backend, Rg: Ring> Deref for Assignment<BE, Rg> {
    type Target = Vec<Value<BE, Rg>>;

    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

impl<BE: Backend, Rg: Ring> DerefMut for Assignment<BE, Rg> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.values
    }
}

fn alloc<BE: TestBackend<Rg>, Rg: Ring>(n: usize, size: usize) -> Value<BE, Rg> {
    vec_znx_alloc_zeroed::<BE, Rg>(n, 1, size)
}

/// Scratch for the `poulpy-hal` operations of the fixtures.
pub(crate) fn hal_scratch<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>) -> ScratchOwned<BE>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    ScratchOwned::alloc(
        module
            .svp_apply_dft_tmp_bytes(SIZE + 1)
            .max(module.vec_znx_idft_apply_tmp_bytes())
            .max(module.vec_znx_big_normalize_tmp_bytes())
            .max(module.vec_znx_normalize_tmp_bytes())
            .max(module.vec_znx_gadget_decompose_tmp_bytes()),
    )
}

/// Adds `delta` to coefficient 0 of limb `limb` of `value`.
pub(crate) fn nudge<BE: TestBackend<Rg>, Rg: Ring>(value: &mut Value<BE, Rg>, limb: usize, delta: i64) {
    let mut host = download_vec_znx::<BE, Rg>(value);
    host.at_mut(0, limb)[0] += delta;
    *value = upload_vec_znx::<BE, Rg>(&host);
}

/// Writes `coeff` into coefficient 0 of limb `limb` of `value`.
pub(crate) fn set<BE: TestBackend<Rg>, Rg: Ring>(value: &mut Value<BE, Rg>, limb: usize, coeff: i64) {
    let mut host = download_vec_znx::<BE, Rg>(value);
    host.at_mut(0, limb)[0] = coeff;
    *value = upload_vec_znx::<BE, Rg>(&host);
}

fn uniform<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    k: usize,
    size: usize,
    source: &mut Source,
) -> Value<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut res: Value<BE, Rg> = alloc::<BE, Rg>(module.n(), size);
    module.vec_znx_fill_uniform_source(base2k, k, &mut vec_znx_backend_mut::<BE, Rg>(&mut res), 0, source);
    res
}

/// `canon([[a]], res_base2k, k, size)`.
pub(crate) fn normalize<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    res_base2k: usize,
    k: usize,
    size: usize,
    a: &Value<BE, Rg>,
    a_base2k: usize,
    scratch: &mut ScratchArena<'_, BE>,
) -> Value<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut res: Value<BE, Rg> = alloc::<BE, Rg>(a.n(), size);
    module.vec_znx_normalize(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
        res_base2k,
        k,
        0,
        0,
        &vec_znx_backend_ref::<BE, Rg>(a),
        a_base2k,
        0,
        scratch,
    );
    res
}

/// `canon(2^base2k * [[a]] * [[s]], base2k, a.size() * base2k, a.size())` for `s` the limb `s_limb` of a value,
/// read as a value of one limb: the product of `a` by the integer polynomial `s` holds.
fn mul_scalar<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    a: &Value<BE, Rg>,
    s: &Value<BE, Rg>,
    s_limb: usize,
    scratch: &mut ScratchArena<'_, BE>,
) -> Value<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (n, size): (usize, usize) = (a.n(), a.size());
    let mut s_prepared: SvpPPolOwned<BE, Rg> = module.svp_ppol_alloc(n, 1, PrepareHint::OneShot);
    module.svp_ppol_prepare(
        &mut s_prepared.to_backend_mut(),
        0,
        &VecZnxAsScalarBackendRef::<BE, Rg>::as_scalar_znx_backend_ref(s, 0, s_limb),
        0,
    );
    let mut product_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 1, size);
    module.svp_apply_dft(
        &mut product_dft.to_backend_mut(),
        0,
        &s_prepared.to_backend_ref(),
        0,
        &vec_znx_backend_ref::<BE, Rg>(a),
        0,
        scratch,
    );
    let mut product: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, 1, size);
    module.vec_znx_idft_apply(&mut product.to_backend_mut(), 0, &product_dft.to_backend_ref(), 0, scratch);
    let mut res: Value<BE, Rg> = alloc::<BE, Rg>(n, size);
    module.vec_znx_big_normalize(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
        base2k,
        size * base2k,
        0,
        0,
        &product.to_backend_ref(),
        base2k,
        0,
        None,
        scratch,
    );
    res
}

/// What `factor` reads of `value` in the ring of degree `n`, times `multiplier * X^rotate`: the value or a window of
/// its limbs through the automorphism of the factor, or the constant polynomial of one of its coefficients, at the
/// degree of the value, then included at degree `n`, where the monomial applies.
fn read<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    value: &Value<BE, Rg>,
    factor: &CircuitFactor,
    n: usize,
    rotate: i64,
    multiplier: i64,
) -> Value<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (start, size): (usize, usize) = factor.limbs.map_or((0, value.size()), |limbs| (limbs.start, limbs.size));
    let host = download_vec_znx::<BE, Rg>(value);
    let mut read = download_vec_znx::<BE, Rg>(&alloc::<BE, Rg>(value.n(), size));
    let scaled = |word: i64| multiplier.checked_mul(word).expect("a scaled limb of a fixture fits a word");
    for j in 0..size {
        match factor.coeff {
            Some(coeff) => read.at_mut(0, j)[0] = scaled(host.at(0, start + j)[coeff]),
            None => {
                let limb = read.at_mut(0, j).iter_mut().zip(host.at(0, start + j));
                limb.for_each(|(read, word)| *read = scaled(*word));
            }
        }
    }
    let mut read: Value<BE, Rg> = upload_vec_znx::<BE, Rg>(&read);
    if factor.galois != 1 {
        let mut image: Value<BE, Rg> = alloc::<BE, Rg>(value.n(), size);
        module.vec_znx_automorphism(
            factor.galois,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut image),
            0,
            &vec_znx_backend_ref::<BE, Rg>(&read),
            0,
        );
        read = image;
    }
    if read.n() < n {
        let mut included: Value<BE, Rg> = alloc::<BE, Rg>(n, size);
        module.vec_znx_switch_ring(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut included),
            0,
            &vec_znx_backend_ref::<BE, Rg>(&read),
            0,
        );
        read = included;
    }
    rotate_by(module, rotate, &read)
}

/// The accumulator of node `node` of `circuit` on the assignment `values`, as [`Circuit`] defines it, computed with
/// the operations of the backend: what a computation that does not fuse a product with its normalization holds
/// between the two.
pub(crate) fn accumulator<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    circuit: &Circuit<Rg>,
    node: usize,
    values: &[Value<BE, Rg>],
) -> VecZnxBigOwned<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let CircuitValueLayout { n, base2k, size } = circuit.accumulator(node).expect("the node has an accumulator");
    let mut scratch: ScratchOwned<BE> = hal_scratch::<BE, Rg>(module);
    let scratch: &mut ScratchArena<'_, BE> = &mut scratch.borrow();
    let mut sum: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, 1, size);
    module.vec_znx_big_from_small(
        &mut sum.to_backend_mut(),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&alloc::<BE, Rg>(n, size)),
        0,
    );
    // Limbs `skip..skip + count` of a source of `len` limbs land at limbs `to..to + count` of the sum, when its
    // first limb lands at limb `first`: the limbs above limb 0 and past the last are dropped.
    let window = |first: i128, len: usize| -> Option<(usize, usize, usize)> {
        let skip: usize = usize::try_from(-first).unwrap_or(0);
        let to: usize = usize::try_from(first).unwrap_or(0);
        let count: usize = len.checked_sub(skip)?.min(size.checked_sub(to)?);
        (count > 0).then_some((skip, to, count))
    };

    for term in &circuit.nodes()[node].terms {
        let first: i128 = -(term.shift.div_euclid(base2k as i64) as i128);
        let multiplier: i64 = term
            .coeff
            .checked_mul(1 << term.shift.rem_euclid(base2k as i64))
            .expect("a scaled term of a fixture fits a word");
        let a: Value<BE, Rg> = read(
            module,
            &values[term.factors[0].value],
            &term.factors[0],
            n,
            term.rotation(|v, i| download_vec_znx::<BE, Rg>(&values[v]).at(0, 0)[i]),
            multiplier,
        );
        let Some(factor) = term.factors.get(1) else {
            if let Some((skip, to, count)) = window(first, a.size()) {
                module.vec_znx_big_add_small_assign(
                    &mut sum.to_backend_mut().window_limbs(to, 1, count),
                    0,
                    &vec_znx_backend_ref::<BE, Rg>(&a).window_limbs(skip, 1, count),
                    0,
                );
            }
            continue;
        };
        let b: Value<BE, Rg> = read(module, &values[factor.value], factor, n, 0, 1);
        let mut b_prepared: SvpPPolOwned<BE, Rg> = module.svp_ppol_alloc(n, 1, PrepareHint::Reuse);
        let mut product_dft: VecZnxDftOwned<BE, Rg> = module.vec_znx_dft_alloc(n, 1, a.size());
        let mut product: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, 1, a.size());
        for l in 0..b.size() {
            module.svp_ppol_prepare(
                &mut b_prepared.to_backend_mut(),
                0,
                &VecZnxAsScalarBackendRef::<BE, Rg>::as_scalar_znx_backend_ref(&b, 0, l),
                0,
            );
            module.svp_apply_dft(
                &mut product_dft.to_backend_mut(),
                0,
                &b_prepared.to_backend_ref(),
                0,
                &vec_znx_backend_ref::<BE, Rg>(&a),
                0,
                scratch,
            );
            module.vec_znx_idft_apply(&mut product.to_backend_mut(), 0, &product_dft.to_backend_ref(), 0, scratch);
            if let Some((skip, to, count)) = window(first + l as i128 + 1, a.size()) {
                module.vec_znx_big_add_assign(
                    &mut sum.to_backend_mut().window_limbs(to, 1, count),
                    0,
                    &product.to_backend_ref().window_limbs(skip, 1, count),
                    0,
                );
            }
        }
    }
    sum
}

/// The value node `node` of `circuit` writes on `values`: its accumulator, rounded at the precision of the node.
pub(crate) fn rounded<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    circuit: &Circuit<Rg>,
    node: usize,
    values: &[Value<BE, Rg>],
) -> Value<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let CircuitNode { k, out, .. } = &circuit.nodes()[node];
    let layout = circuit.values()[out.value().expect("the node writes a value")].layout;
    let sum = accumulator(module, circuit, node, values);
    let mut res = alloc::<BE, Rg>(layout.n, layout.size);
    module.vec_znx_big_normalize(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
        layout.base2k,
        *k,
        0,
        0,
        &sum.to_backend_ref(),
        circuit.accumulator(node).expect("the node has an accumulator").base2k,
        0,
        None,
        &mut hal_scratch::<BE, Rg>(module).borrow(),
    );
    res
}

pub(super) fn value(n: usize, base2k: usize, size: usize, kind: CircuitValueKind) -> CircuitValue {
    CircuitValue {
        layout: CircuitValueLayout { n, base2k, size },
        kind,
    }
}

pub(super) fn term(coeff: i64, shift: i64, factors: &[(usize, i64)]) -> CircuitTerm {
    CircuitTerm {
        coeff,
        shift,
        rotate: 0,
        factors: factors
            .iter()
            .map(|&(value, galois)| CircuitFactor::new(value).galois(galois))
            .collect(),
    }
}

pub(super) fn node(terms: Vec<CircuitTerm>, k: usize, out: CircuitOutput) -> CircuitNode {
    CircuitNode { terms, k, out }
}

pub(super) fn operand(role: CircuitOperandRole, start: usize, cols: usize) -> CircuitOperand {
    CircuitOperand { role, start, cols }
}

/// Values of [`encryption_circuit`], in order.
pub(crate) mod encryption {
    pub(crate) const S: usize = 0;
    pub(crate) const E: usize = 1;
    pub(crate) const PT: usize = 2;
    pub(crate) const C: usize = 3;
    pub(crate) const A: usize = 4;
}

/// Precision of the plaintext of [`encryption_circuit`], which leaves low bits of its last limb free.
pub(crate) fn k_pt(base2k: usize) -> usize {
    SIZE * base2k - base2k / 2
}

/// A low-precision sample and its public rounded value. At one and two bits the support
/// crosses the signed range. The input must retain the draw even when the output wraps.
pub(super) fn narrow_sample<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, k: usize) -> (Circuit<Rg>, Assignment<BE, Rg>)
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (n, base2k, eta) = (module.n(), 12, 3);
    let sampled = CircuitValueKind::Sampled {
        prng: module.prng(),
        eta,
        k,
    };
    let circuit = Circuit::new(
        vec![value(n, base2k, 1, sampled), value(n, base2k, 1, CircuitValueKind::Public)],
        vec![
            operand(CircuitOperandRole::Noise, 0, 1),
            operand(CircuitOperandRole::Output, 1, 1),
        ],
        vec![node(vec![term(1, 0, &[(0, 1)])], k, CircuitOutput::Value(1))],
    );
    // The first draw is +2 under both ChaCha8 and Poseidon2. It wraps at both test precisions.
    let seed = PrivateSeed::from([21; 32]);
    let mut raw = alloc::<BE, Rg>(n, 1);
    module.vec_znx_add_noise(
        base2k,
        k,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut raw),
        0,
        Noise::CenteredBinomial { eta },
        &seed,
    );
    let rounded = normalize::<BE, Rg>(
        module,
        base2k,
        k,
        1,
        &raw,
        base2k,
        &mut hal_scratch::<BE, Rg>(module).borrow(),
    );
    let mut values: Assignment<BE, Rg> = vec![raw, rounded].into();
    values.seeds[0] = Some(*seed.as_bytes());
    (circuit, values)
}

/// A secret-key encryption: a secret `s`, a noise `e` sampled from a centered binomial of `eta` under `prng`, a
/// plaintext `pt` the prover hides, within [`PT_BOUND`], and an output of two columns, the body `c` and the mask
/// `a`, with
///
/// ```text
/// c = canon(-a * s + e + pt)
/// ```
///
/// `a` is the one mask of the circuit, drawn at the precision of its limbs under `prng`.
pub(crate) fn encryption_circuit<Rg: Ring>(prng: PRNGId, n: usize, base2k: usize, eta: usize) -> Circuit<Rg> {
    let k: usize = SIZE * base2k;
    let noise = CircuitValueKind::Sampled { prng, eta, k };
    let plaintext = CircuitValueKind::Private {
        k: k_pt(base2k),
        bound: Some(PT_BOUND),
    };
    Circuit::new(
        vec![
            value(n, base2k, 1, CircuitValueKind::Anchored { anchor: 0, col: 0 }),
            value(n, base2k, SIZE, noise),
            value(n, base2k, SIZE, plaintext),
            value(n, base2k, SIZE, CircuitValueKind::Public),
            value(n, base2k, SIZE, CircuitValueKind::Public),
        ],
        vec![
            operand(CircuitOperandRole::Secret, encryption::S, 1),
            operand(CircuitOperandRole::Noise, encryption::E, 1),
            operand(CircuitOperandRole::Plaintext, encryption::PT, 1),
            operand(CircuitOperandRole::Output, encryption::C, 2),
        ],
        vec![node(
            vec![
                term(-1, base2k as i64, &[(encryption::A, 1), (encryption::S, 1)]),
                term(1, 0, &[(encryption::E, 1)]),
                term(1, 0, &[(encryption::PT, 1)]),
            ],
            k,
            CircuitOutput::Value(encryption::C),
        )],
    )
    .with_masks(vec![CircuitMask { value: encryption::A, k }])
}

/// Values of [`masks_circuit`], in order.
pub(crate) mod masks {
    pub(crate) const A0: usize = 2;
    pub(crate) const A1: usize = 3;
    pub(crate) const A2: usize = 4;
    /// The masks of the circuit in the order it draws them, each with its limbs and the bits its precision leaves
    /// free in the last of them.
    pub(crate) const DRAWN: [(usize, usize, usize); 3] = [(A1, 1, 3), (A0, super::SIZE, 0), (A2, 2, 5)];
}

/// A circuit of three masks: `c = canon(a0 * s + e)` with `s` a secret and `e` a noise, and two inputs `a1` and
/// `a2` no node reads, of one and of two limbs. Its masks are `a1`, `a0` and `a2`, in this order, each at the
/// precision [`masks::DRAWN`] states.
pub(crate) fn masks_circuit<Rg: Ring>(prng: PRNGId, n: usize, base2k: usize) -> Circuit<Rg> {
    let k: usize = SIZE * base2k;
    let input = |size: usize| value(n, base2k, size, CircuitValueKind::Public);
    let mask = |&(value, size, free): &(usize, usize, usize)| CircuitMask {
        value,
        k: size * base2k - free,
    };
    Circuit::new(
        vec![
            value(n, base2k, 1, CircuitValueKind::Anchored { anchor: 0, col: 0 }),
            value(n, base2k, SIZE, CircuitValueKind::Sampled { prng, eta: ETA, k }),
            input(SIZE),
            input(1),
            input(2),
            value(n, base2k, SIZE, CircuitValueKind::Public),
        ],
        vec![
            operand(CircuitOperandRole::Secret, 0, 1),
            operand(CircuitOperandRole::Noise, 1, 1),
            operand(CircuitOperandRole::Input, masks::A0, 1),
            operand(CircuitOperandRole::Input, masks::A1, 1),
            operand(CircuitOperandRole::Input, masks::A2, 1),
            operand(CircuitOperandRole::Output, 5, 1),
        ],
        vec![node(
            vec![term(1, base2k as i64, &[(masks::A0, 1), (0, 1)]), term(1, 0, &[(1, 1)])],
            k,
            CircuitOutput::Value(5),
        )],
    )
    .with_masks(masks::DRAWN.iter().map(mask).collect())
}

/// The values of [`masks_circuit`] with its masks the draws of a source of `tag`, in the order `drawn` and each
/// with `free` more bits left free than its precision states, and its other values zero.
pub(crate) fn masks_values<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    tag: &PublicSeed,
    drawn: [usize; 3],
    free: usize,
) -> Vec<Value<BE, Rg>>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut values: Vec<Value<BE, Rg>> = [1, SIZE, SIZE, 1, 2, SIZE]
        .into_iter()
        .map(|size| alloc::<BE, Rg>(module.n(), size))
        .collect();
    let mut source: Source = module.public_mask_source((*tag.as_bytes()).into());
    for (value, size, unused) in drawn.map(|index| masks::DRAWN[index]) {
        values[value] = uniform(module, base2k, size * base2k - unused - free, size, &mut source);
    }
    values
}

/// The distribution of the secret of [`encryption_circuit`] at degree `n`: ternary, of a fixed Hamming weight.
pub(crate) fn secret_dist(n: usize) -> Distribution {
    Distribution::TernaryFixed(n / 2)
}

/// A secret of [`secret_dist`], as the one limb [`encryption_circuit`] anchors.
pub(crate) fn encryption_secret<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, seed: [u8; 32]) -> Value<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut s: Value<BE, Rg> = alloc::<BE, Rg>(module.n(), 1);
    module.scalar_znx_fill_distribution(
        &mut VecZnxAsScalarBackendMut::<BE, Rg>::as_scalar_znx_backend_mut(&mut s, 0, 0),
        0,
        secret_dist(module.n()),
        &module.source(seed).new_private_seed(),
    );
    s
}

/// A plaintext of [`encryption_circuit`] drawn from `seed`, within [`PT_BOUND`].
pub(crate) fn encryption_plaintext<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    seed: &PrivateSeed,
) -> Value<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    // Uniform integers of four bits lie in `[-8, 7]`.
    let mut pt: Value<BE, Rg> = alloc::<BE, Rg>(module.n(), SIZE);
    module.vec_znx_add_noise(
        base2k,
        k_pt(base2k),
        &mut vec_znx_backend_mut::<BE, Rg>(&mut pt),
        0,
        Noise::Uniform { bits: 4 },
        seed,
    );
    pt
}

/// The values of [`encryption_circuit`] with its inputs `a`, `e` and `pt` drawn from `seed`, and `c` left
/// zero: `e` with the seed it is sampled from, and `pt` within [`PT_BOUND`].
pub(crate) fn encryption_inputs<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    s: &Value<BE, Rg>,
    seed: [u8; 32],
) -> Assignment<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut source: Source = module.source(seed);
    let a: Value<BE, Rg> = uniform(module, base2k, SIZE * base2k, SIZE, &mut source);
    let seed_e: PrivateSeed = source.new_private_seed();
    let pt: Value<BE, Rg> = encryption_plaintext(module, base2k, &source.new_private_seed());
    encryption_inputs_from(module, base2k, s, a, &seed_e, pt)
}

/// The values of [`encryption_circuit`] on the plaintext `pt`, with the randomness of the coins of tag `tag` and of
/// seed `seed`, and `c` left zero: `a` is the draw of a source of `tag` under ChaCha8, and `e` that of the first
/// seed a source of `seed` gives under the PRNG of the module.
pub(crate) fn encryption_inputs_coined<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    s: &Value<BE, Rg>,
    pt: Value<BE, Rg>,
    tag: &PublicSeed,
    seed: &PrivateSeed,
) -> Assignment<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let a: Value<BE, Rg> = uniform(
        module,
        base2k,
        SIZE * base2k,
        SIZE,
        &mut module.public_mask_source((*tag.as_bytes()).into()),
    );
    let seed_e: PrivateSeed = module.source(*seed.as_bytes()).new_private_seed();
    encryption_inputs_from(module, base2k, s, a, &seed_e, pt)
}

/// The values of [`encryption_circuit`] with the mask `a`, the noise `seed_e` draws and the plaintext `pt`, and `c` left zero.
fn encryption_inputs_from<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    s: &Value<BE, Rg>,
    a: Value<BE, Rg>,
    seed_e: &PrivateSeed,
    pt: Value<BE, Rg>,
) -> Assignment<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut s_copy: Value<BE, Rg> = alloc::<BE, Rg>(module.n(), 1);
    module.vec_znx_copy(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut s_copy),
        0,
        &vec_znx_backend_ref::<BE, Rg>(s),
        0,
    );
    let mut e: Value<BE, Rg> = alloc::<BE, Rg>(module.n(), SIZE);
    module.vec_znx_add_noise(
        base2k,
        SIZE * base2k,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut e),
        0,
        Noise::CenteredBinomial { eta: ETA },
        seed_e,
    );
    let mut res: Assignment<BE, Rg> = vec![s_copy, e, pt, alloc::<BE, Rg>(module.n(), SIZE), a].into();
    res.seeds[encryption::E] = Some(*seed_e.as_bytes());
    res
}

/// Compute `canon(e + pt - a * s)` independently of the terms in [`encryption_circuit`].
pub(crate) fn encryption_outputs<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, base2k: usize, values: &mut [Value<BE, Rg>])
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut scratch: ScratchOwned<BE> = hal_scratch::<BE, Rg>(module);
    let scratch: &mut ScratchArena<'_, BE> = &mut scratch.borrow();
    // A one-limb secret multiplies each limb of the mask at its current weight. The product
    // is exact at this precision, so normalizing it before the subtraction loses no low bits.
    let product = mul_scalar(module, base2k, &values[encryption::A], &values[encryption::S], 0, scratch);
    let mut sum = alloc::<BE, Rg>(module.n(), SIZE);
    module.vec_znx_add(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut sum),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&values[encryption::E]),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&values[encryption::PT]),
        0,
    );
    module.vec_znx_sub_assign(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut sum),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&product),
        0,
    );
    values[encryption::C] = normalize(module, base2k, SIZE * base2k, SIZE, &sum, base2k, scratch);
}

/// Values of [`unsampled_circuit`], in order.
pub(crate) mod unsampled {
    pub(crate) const S: usize = 0;
    pub(crate) const PT: usize = 1;
    pub(crate) const C: usize = 2;
    pub(crate) const A: usize = 3;
}

/// A circuit with a mask that samples no value: a secret `s`, a plaintext `pt` the prover hides,
/// within [`PT_BOUND`], and an output of two columns, the body `c` and the mask `a`, with
///
/// ```text
/// c = canon(pt - a * s)        rounded at the precision of pt, half a limb above the last bit
/// ```
///
/// `a` is the one mask of the circuit, drawn at the precision of its limbs.
pub(crate) fn unsampled_circuit<Rg: Ring>(n: usize, base2k: usize) -> Circuit<Rg> {
    let plaintext = CircuitValueKind::Private {
        k: k_pt(base2k),
        bound: Some(PT_BOUND),
    };
    Circuit::new(
        vec![
            value(n, base2k, 1, CircuitValueKind::Anchored { anchor: 0, col: 0 }),
            value(n, base2k, SIZE, plaintext),
            value(n, base2k, SIZE, CircuitValueKind::Public),
            value(n, base2k, SIZE, CircuitValueKind::Public),
        ],
        vec![
            operand(CircuitOperandRole::Secret, unsampled::S, 1),
            operand(CircuitOperandRole::Plaintext, unsampled::PT, 1),
            operand(CircuitOperandRole::Output, unsampled::C, 2),
        ],
        // The one limb of `s` weighs `2^-base2k`.
        vec![node(
            vec![
                term(1, 0, &[(unsampled::PT, 1)]),
                term(-1, base2k as i64, &[(unsampled::A, 1), (unsampled::S, 1)]),
            ],
            k_pt(base2k),
            CircuitOutput::Value(unsampled::C),
        )],
    )
    .with_masks(vec![CircuitMask {
        value: unsampled::A,
        k: SIZE * base2k,
    }])
}

/// The values of [`unsampled_circuit`] on the plaintext `pt`, with `a` the draw of a source of `tag`.
pub(crate) fn unsampled_values<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    s: &Value<BE, Rg>,
    pt: Value<BE, Rg>,
    tag: &PublicSeed,
) -> Assignment<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let a: Value<BE, Rg> = uniform(
        module,
        base2k,
        SIZE * base2k,
        SIZE,
        &mut module.public_mask_source((*tag.as_bytes()).into()),
    );
    let mut scratch: ScratchOwned<BE> = hal_scratch::<BE, Rg>(module);
    let scratch: &mut ScratchArena<'_, BE> = &mut scratch.borrow();
    let mut s_copy: Value<BE, Rg> = alloc::<BE, Rg>(module.n(), 1);
    module.vec_znx_copy(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut s_copy),
        0,
        &vec_znx_backend_ref::<BE, Rg>(s),
        0,
    );
    // The product holds, so the rounding of the difference is the one of the sum of the node.
    let t: Value<BE, Rg> = mul_scalar(module, base2k, &a, s, 0, scratch);
    let mut sum: Value<BE, Rg> = alloc::<BE, Rg>(module.n(), SIZE);
    module.vec_znx_copy(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut sum),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&pt),
        0,
    );
    module.vec_znx_sub_assign(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut sum),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&t),
        0,
    );
    let c: Value<BE, Rg> = normalize(module, base2k, k_pt(base2k), SIZE, &sum, base2k, scratch);
    vec![s_copy, pt, c, a].into()
}

/// Values of [`evaluation_circuit`]: its encrypted input, its plaintext, its key and its outputs, in order.
pub(crate) mod evaluation {
    pub(crate) const A: usize = 0;
    pub(crate) const B: usize = 1;
    pub(crate) const U: usize = 2;
    pub(crate) const OUTPUTS: [usize; 4] = [3, 4, 5, 6];
    pub(crate) const G: usize = 6;
}

/// A circuit of public values only, on an encrypted input `a`, a plaintext `b` and a key `u` of one limb, with
/// one output per node:
///
/// ```text
/// c = canon(3 * tau(a) - b)          rounded half a limb above the last bit
/// d = canon(tau(a) * u + b)          rounded to one limb less
/// f = canon(a + b)                   at a radix width three bits below
/// g = canon(a + b)
/// g - a - b is an integer
/// ```
pub(crate) fn evaluation_circuit<Rg: Ring>(n: usize, base2k: usize) -> Circuit<Rg> {
    let k: usize = SIZE * base2k;
    let public = |base2k: usize, size: usize| value(n, base2k, size, CircuitValueKind::Public);
    let sum = || vec![term(1, 0, &[(0, 1)]), term(1, 0, &[(1, 1)])];
    Circuit::new(
        vec![
            public(base2k, SIZE),
            public(base2k, SIZE),
            public(base2k, 1),
            public(base2k, SIZE),
            public(base2k, SIZE - 1),
            public(base2k - 3, SIZE),
            public(base2k, SIZE),
        ],
        vec![
            operand(CircuitOperandRole::Input, 0, 1),
            operand(CircuitOperandRole::Plaintext, 1, 1),
            operand(CircuitOperandRole::Key, 2, 1),
            operand(CircuitOperandRole::Output, 3, 1),
            operand(CircuitOperandRole::Output, 4, 1),
            operand(CircuitOperandRole::Output, 5, 1),
            operand(CircuitOperandRole::Output, 6, 1),
        ],
        vec![
            node(
                vec![term(3, 0, &[(0, GALOIS)]), term(-1, 0, &[(1, 1)])],
                k - base2k / 2,
                CircuitOutput::Value(3),
            ),
            node(
                vec![term(1, base2k as i64, &[(0, GALOIS), (2, 1)]), term(1, 0, &[(1, 1)])],
                k - base2k,
                CircuitOutput::Value(4),
            ),
            node(sum(), SIZE * (base2k - 3), CircuitOutput::Value(5)),
            node(sum(), k, CircuitOutput::Value(6)),
            node(
                vec![term(1, 0, &[(6, 1)]), term(-1, 0, &[(0, 1)]), term(-1, 0, &[(1, 1)])],
                k,
                CircuitOutput::Zero,
            ),
        ],
    )
}

/// A copy of `a`.
pub(crate) fn copy<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, a: &Value<BE, Rg>) -> Value<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut res: Value<BE, Rg> = alloc::<BE, Rg>(a.n(), a.size());
    module.vec_znx_copy(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
        0,
        &vec_znx_backend_ref::<BE, Rg>(a),
        0,
    );
    res
}

/// The values of [`evaluation_circuit`], its inputs drawn from `seed`.
pub(crate) fn evaluation_values<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    seed: [u8; 32],
) -> Assignment<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let k: usize = SIZE * base2k;
    let mut source: Source = module.source(seed);
    let a: Value<BE, Rg> = uniform(module, base2k, k, SIZE, &mut source);
    let b: Value<BE, Rg> = uniform(module, base2k, k, SIZE, &mut source);
    let u: Value<BE, Rg> = uniform(module, base2k, base2k, 1, &mut source);
    evaluation_from(module, base2k, a, b, u)
}

/// The values of the block of [`evaluation_chain`] that follows the block of values `before`: its input is the
/// last output of that block, its key the same, and its plaintext is drawn from `seed`.
pub(crate) fn evaluation_values_after<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    before: &[Value<BE, Rg>],
    seed: [u8; 32],
) -> Assignment<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let b: Value<BE, Rg> = uniform(module, base2k, SIZE * base2k, SIZE, &mut module.source(seed));
    let (a, u) = (copy(module, &before[evaluation::G]), copy(module, &before[evaluation::U]));
    evaluation_from(module, base2k, a, b, u)
}

/// The values of a block of [`evaluation_circuit`] whose input is the last output of the block of values `a`, whose
/// plaintext is the last output of the block of values `b`, and whose key is that of `a`.
pub(crate) fn evaluation_values_from<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    a: &[Value<BE, Rg>],
    b: &[Value<BE, Rg>],
    u: &[Value<BE, Rg>],
) -> Assignment<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let column = |values: &[Value<BE, Rg>], value: usize| copy(module, &values[value]);
    evaluation_from(
        module,
        base2k,
        column(a, evaluation::G),
        column(b, evaluation::G),
        column(u, evaluation::U),
    )
}

/// The values of [`evaluation_circuit`] on the inputs `a`, `b` and `u`.
fn evaluation_from<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    a: Value<BE, Rg>,
    b: Value<BE, Rg>,
    u: Value<BE, Rg>,
) -> Assignment<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (n, k): (usize, usize) = (module.n(), SIZE * base2k);
    let mut scratch: ScratchOwned<BE> = hal_scratch::<BE, Rg>(module);
    let scratch: &mut ScratchArena<'_, BE> = &mut scratch.borrow();

    let mut a_image: Value<BE, Rg> = alloc::<BE, Rg>(n, SIZE);
    module.vec_znx_automorphism(
        GALOIS,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut a_image),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&a),
        0,
    );

    // 3 * tau(a) - b, as limb-wise sums.
    let mut sum: Value<BE, Rg> = alloc::<BE, Rg>(n, SIZE);
    for _ in 0..3 {
        module.vec_znx_add_assign(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut sum),
            0,
            &vec_znx_backend_ref::<BE, Rg>(&a_image),
            0,
        );
    }
    module.vec_znx_sub_assign(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut sum),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&b),
        0,
    );
    let c: Value<BE, Rg> = normalize(module, base2k, k - base2k / 2, SIZE, &sum, base2k, scratch);

    // The product is normalized before `b` joins it: both sums are equal modulo 1 below the rounded bit.
    let mut sum: Value<BE, Rg> = mul_scalar(module, base2k, &a_image, &u, 0, scratch);
    module.vec_znx_add_assign(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut sum),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&b),
        0,
    );
    let d: Value<BE, Rg> = normalize(module, base2k, k - base2k, SIZE - 1, &sum, base2k, scratch);

    let mut sum: Value<BE, Rg> = alloc::<BE, Rg>(n, SIZE);
    module.vec_znx_add(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut sum),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&a),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&b),
        0,
    );
    let f: Value<BE, Rg> = normalize(module, base2k - 3, SIZE * (base2k - 3), SIZE, &sum, base2k, scratch);
    let g: Value<BE, Rg> = normalize(module, base2k, k, SIZE, &sum, base2k, scratch);
    vec![a, b, u, c, d, f, g].into()
}

/// Values of [`digits_circuit`], in order.
pub(crate) mod digits {
    pub(crate) const A: usize = 0;
    pub(crate) const D: usize = 1;
    pub(crate) const E: usize = 2;
}

/// Width of the digits of `d` in [`digits_circuit`]: a limb and a half, so two limbs each.
fn k_digit(base2k: usize) -> usize {
    base2k + base2k / 2
}

/// The operands of two gadget products, of an input `a`:
///
/// ```text
/// d = digits(a)                 two digits of a limb and a half, on two limbs each
/// e = digits(a.limbs(0, 2))     one digit of two limbs
/// ```
pub(crate) fn digits_circuit<Rg: Ring>(n: usize, base2k: usize) -> Circuit<Rg> {
    let read = |factor: CircuitFactor| {
        vec![CircuitTerm {
            coeff: 1,
            shift: 0,
            rotate: 0,
            factors: vec![factor],
        }]
    };
    Circuit::new(
        vec![
            value(n, base2k, SIZE, CircuitValueKind::Public),
            value(n, base2k, 4, CircuitValueKind::Public),
            value(n, base2k, 2, CircuitValueKind::Public),
        ],
        vec![
            operand(CircuitOperandRole::Input, digits::A, 1),
            operand(CircuitOperandRole::Output, digits::D, 1),
            operand(CircuitOperandRole::Output, digits::E, 1),
        ],
        vec![
            node(
                read(CircuitFactor::new(digits::A)),
                k_digit(base2k),
                CircuitOutput::Digits(digits::D),
            ),
            node(
                read(CircuitFactor::new(digits::A).limbs(0, 2)),
                2 * base2k,
                CircuitOutput::Digits(digits::E),
            ),
        ],
    )
}

/// The values of [`digits_circuit`], its input drawn from `seed`.
pub(crate) fn digits_values<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    seed: [u8; 32],
) -> Assignment<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut scratch: ScratchOwned<BE> = hal_scratch::<BE, Rg>(module);
    let a: Value<BE, Rg> = uniform(module, base2k, SIZE * base2k, SIZE, &mut module.source(seed));
    let mut decompose = |size: usize, limbs: usize, k_digit: usize| -> Value<BE, Rg> {
        let mut res: Value<BE, Rg> = alloc::<BE, Rg>(module.n(), size);
        module.vec_znx_gadget_decompose(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
            0,
            &vec_znx_backend_ref::<BE, Rg>(&a).window_limbs(0, 1, limbs),
            0,
            base2k,
            k_digit,
            &mut scratch.borrow(),
        );
        res
    };
    let (d, e) = (decompose(4, SIZE, k_digit(base2k)), decompose(2, 2, 2 * base2k));
    vec![a, d, e].into()
}

/// Values of [`derivation_circuit`], in order.
pub(crate) mod derivation {
    pub(crate) const A: usize = 0;
    pub(crate) const U: usize = 1;
    pub(crate) const E: usize = 2;
    pub(crate) const L: usize = 3;
    pub(crate) const D: usize = 4;
    pub(crate) const T: usize = 5;
    pub(crate) const C: usize = 6;
    pub(crate) const G: usize = 7;
}

/// What the node of `l` of [`derivation_circuit`] reads of its input: its limbs past the first.
fn derivation_input() -> CircuitFactor {
    CircuitFactor::new(derivation::A).limbs(1, SIZE)
}

/// A computation whose values between its operands are each the output of one kernel: on an input `a` of
/// `SIZE + 1` limbs at a radix of `base2k - 1`, a plaintext `u` of one limb and a noise `e` sampled from a centered
/// binomial of `eta` under `prng`,
///
/// ```text
/// l = canon(coeff * a.limbs(1, SIZE) * 2^-(base2k / 2))    internal, at the radix base2k
/// d = digits(l)                                            internal, two digits of a limb and a half
/// t = canon(l * u)                                         internal
/// c = canon(t + e + l)
/// g = canon(d * u)
/// ```
///
/// With `coeff = 1` the node of `l` is a normalization, from a window of its input and across radices, and with
/// another it is the output of no single kernel.
pub(crate) fn derivation_circuit<Rg: Ring>(prng: PRNGId, n: usize, base2k: usize, eta: usize, coeff: i64) -> Circuit<Rg> {
    let k: usize = SIZE * base2k;
    let public = |size: usize| value(n, base2k, size, CircuitValueKind::Public);
    let internal = |size: usize| value(n, base2k, size, CircuitValueKind::Internal);
    Circuit::new(
        vec![
            value(n, base2k - 1, SIZE + 1, CircuitValueKind::Public),
            public(1),
            value(n, base2k, SIZE, CircuitValueKind::Sampled { prng, eta, k }),
            internal(SIZE),
            internal(4),
            internal(SIZE),
            public(SIZE),
            public(4),
        ],
        vec![
            operand(CircuitOperandRole::Input, derivation::A, 1),
            operand(CircuitOperandRole::Plaintext, derivation::U, 1),
            operand(CircuitOperandRole::Noise, derivation::E, 1),
            operand(CircuitOperandRole::Output, derivation::C, 1),
            operand(CircuitOperandRole::Output, derivation::G, 1),
        ],
        vec![
            node(
                vec![CircuitTerm {
                    coeff,
                    shift: -((base2k / 2) as i64),
                    rotate: 0,
                    factors: vec![derivation_input()],
                }],
                k,
                CircuitOutput::Value(derivation::L),
            ),
            node(
                vec![term(1, 0, &[(derivation::L, 1)])],
                k_digit(base2k),
                CircuitOutput::Digits(derivation::D),
            ),
            node(
                vec![term(1, base2k as i64, &[(derivation::L, 1), (derivation::U, 1)])],
                k,
                CircuitOutput::Value(derivation::T),
            ),
            node(
                vec![
                    term(1, 0, &[(derivation::T, 1)]),
                    term(1, 0, &[(derivation::E, 1)]),
                    term(1, 0, &[(derivation::L, 1)]),
                ],
                k,
                CircuitOutput::Value(derivation::C),
            ),
            node(
                vec![term(1, base2k as i64, &[(derivation::D, 1), (derivation::U, 1)])],
                4 * base2k,
                CircuitOutput::Value(derivation::G),
            ),
        ],
    )
}

/// The values of [`derivation_circuit`] with the coefficient `coeff`, its input, its plaintext and the seed of its
/// noise drawn from `seed`.
pub(crate) fn derivation_values<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    coeff: i64,
    seed: [u8; 32],
) -> Assignment<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let k: usize = SIZE * base2k;
    let mut scratch: ScratchOwned<BE> = hal_scratch::<BE, Rg>(module);
    let scratch: &mut ScratchArena<'_, BE> = &mut scratch.borrow();
    let mut source: Source = module.source(seed);
    let a: Value<BE, Rg> = uniform(module, base2k - 1, (SIZE + 1) * (base2k - 1), SIZE + 1, &mut source);
    let u: Value<BE, Rg> = uniform(module, base2k, base2k, 1, &mut source);
    let seed_e = source.new_private_seed();
    let mut e: Value<BE, Rg> = alloc::<BE, Rg>(module.n(), SIZE);
    module.vec_znx_add_noise(
        base2k,
        k,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut e),
        0,
        Noise::CenteredBinomial { eta: ETA },
        &seed_e,
    );

    let mut l: Value<BE, Rg> = alloc::<BE, Rg>(module.n(), SIZE);
    module.vec_znx_normalize(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut l),
        base2k,
        k,
        -((base2k / 2) as i64),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&read(module, &a, &derivation_input(), module.n(), 0, coeff)),
        base2k - 1,
        0,
        scratch,
    );
    let mut d: Value<BE, Rg> = alloc::<BE, Rg>(module.n(), 4);
    module.vec_znx_gadget_decompose(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut d),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&l),
        0,
        base2k,
        k_digit(base2k),
        scratch,
    );
    let t: Value<BE, Rg> = mul_scalar(module, base2k, &l, &u, 0, scratch);
    let mut sum: Value<BE, Rg> = alloc::<BE, Rg>(module.n(), SIZE);
    module.vec_znx_add(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut sum),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&t),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&e),
        0,
    );
    module.vec_znx_add_assign(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut sum),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&l),
        0,
    );
    let c: Value<BE, Rg> = normalize(module, base2k, k, SIZE, &sum, base2k, scratch);
    let g: Value<BE, Rg> = mul_scalar(module, base2k, &d, &u, 0, scratch);
    let mut res: Assignment<BE, Rg> = vec![a, u, e, l, d, t, c, g].into();
    res.seeds[derivation::E] = Some(*seed_e.as_bytes());
    res
}

/// A circuit whose sum reaches the bound its quotient is sized from, when every limb it reads is at the end of the
/// digits of its radix width: `w = canon(a * u * 2^base2k)`, of one limb each, the product on the one limb of its
/// sum.
pub(crate) fn bound_circuit<Rg: Ring>(n: usize, base2k: usize) -> Circuit<Rg> {
    let limb = || value(n, base2k, 1, CircuitValueKind::Public);
    Circuit::new(
        vec![limb(), limb(), limb()],
        vec![
            operand(CircuitOperandRole::Input, 0, 1),
            operand(CircuitOperandRole::Key, 1, 1),
            operand(CircuitOperandRole::Output, 2, 1),
        ],
        vec![node(
            vec![term(1, base2k as i64, &[(0, 1), (1, 1)])],
            base2k,
            CircuitOutput::Value(2),
        )],
    )
}

/// Write the carry by the same normalization that produces the output, including at precision zero.
fn write_carry<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    circuit: &Circuit<Rg>,
    node: usize,
    values: &[Value<BE, Rg>],
    carry: RoundingCarry<'_, BE, Rg>,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let layout = circuit.accumulator(node).expect("a carry requires an accumulator");
    let rounded = rounded_layout(circuit, node, circuit.quotient(node).expect("a product has a quotient"));
    let sum = accumulator(module, circuit, node, values);
    let mut out = alloc::<BE, Rg>(rounded.n, rounded.size);
    let bytes = module.vec_znx_big_normalize_carry_tmp_bytes(
        rounded.size,
        carry.quotient.0.size(),
        carry.remainder.as_ref().map_or(0, |(r, _)| r.size()),
    );
    let mut scratch = ScratchOwned::<BE>::alloc(bytes);
    module.vec_znx_big_normalize(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut out),
        rounded.base2k,
        circuit.nodes()[node].k,
        0,
        0,
        &sum.to_backend_ref(),
        layout.base2k,
        0,
        Some(RoundingWitness::Carry(carry)),
        &mut scratch.borrow().split_at(bytes).0,
    );
}

/// Allocate the quotient at the width propagated through the incoming wires of `chain`.
pub(crate) fn carry<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    chain: &CircuitChain<Rg>,
    block: usize,
    node: usize,
    values: &[Value<BE, Rg>],
) -> (Value<BE, Rg>, Option<Value<BE, Rg>>)
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let circuit = chain.circuit(block);
    let quotient = chain.quotient(block, node).expect("a product has a quotient");
    let mut q = alloc::<BE, Rg>(quotient.n, quotient.size);
    let mut r = circuit.remainder(node).map(|layout| alloc::<BE, Rg>(layout.n, layout.size));
    write_carry(
        module,
        circuit,
        node,
        values,
        RoundingCarry {
            quotient: (vec_znx_backend_mut::<BE, Rg>(&mut q), 0),
            remainder: r.as_mut().map(|r| (vec_znx_backend_mut::<BE, Rg>(r), 0)),
        },
    );
    (q, r)
}

/// What a run of the computation of `circuit` on `values` leaves in a trace that keeps `kept`: of each of its nodes
/// that round a product, in order, the accumulator, or the carry and the output when it is an internal value, or that
/// output alone, and the seed of each value it samples.
pub(crate) fn trace<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    circuit: &Circuit<Rg>,
    values: &Assignment<BE, Rg>,
    kept: Rounding,
) -> Trace<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut res: Trace<BE, Rg> = Trace::alloc(module, circuit, kept);
    fill_trace(module, circuit, values, &mut res);
    res
}

/// Writes the rounding witnesses and seeds of an assignment into a trace at the logical layouts.
pub(crate) fn fill_trace<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    circuit: &Circuit<Rg>,
    values: &Assignment<BE, Rg>,
    res: &mut Trace<BE, Rg>,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    for product in circuit.product_slots() {
        if let Some(mut dest) = res.sum_mut(product.slot) {
            let sum = accumulator(module, circuit, product.node, values);
            module.vec_znx_big_add_assign(&mut dest, 0, &sum.to_backend_ref(), 0);
        }
        if let Some(carry) = res.carry_mut(product.slot) {
            write_carry(module, circuit, product.node, values, carry);
        }
        if let (Some(mut output), Some(out)) = (res.output_mut(product.slot), product.output) {
            module.vec_znx_copy(&mut output, 0, &vec_znx_backend_ref::<BE, Rg>(&values[out]), 0);
        }
    }
    for (seed, value) in res.seeds_mut().iter_mut().zip(circuit.sampled()) {
        seed.copy_from(&PrivateSeed::from(values.seeds[value].expect("a sampled value has a seed")));
    }
}

/// Values of [`switching_circuit`], in order.
pub(crate) mod switching {
    use super::SIZE;

    pub(crate) const A: usize = 0;
    /// The first column of the key, of [`SIZE`] columns.
    pub(crate) const K: usize = 1;
    pub(crate) const C: usize = SIZE + 1;
    pub(crate) const P: usize = SIZE + 2;
    pub(crate) const O: usize = SIZE + 3;
    pub(crate) const E: usize = SIZE + 4;
}

/// The exponent of the monomial of [`switching_circuit`] on the ring `Rg`: a circuit has one in the standard ring
/// only.
fn rotation<Rg: Ring>() -> i64 {
    (Rg::WIRE_TAG == Standard::WIRE_TAG) as i64
}

/// A gadget product: an encrypted input `a`, an evaluation key `k` of one column per limb of `a` and a constant
/// `c`, the key and the constant each public or anchored, with
///
/// ```text
/// p = canon(sum_i a[i] * k_i + X * c)      internal; a[i] is limb i of a, an integer polynomial
/// o = p + a[1..]                           limb by limb, with no carry
/// e = canon(p[0]_1 * c)                    p[0]_1 is coefficient 1 of limb 0 of p, an integer
/// ```
///
/// The monomial `X` is `1` outside the standard ring.
pub(crate) fn switching_circuit<Rg: Ring>(n: usize, base2k: usize, key_anchored: bool, constant_anchored: bool) -> Circuit<Rg> {
    let k: usize = SIZE * base2k;
    let kind = |anchored: bool, anchor: usize, col: usize| match anchored {
        true => CircuitValueKind::Anchored { anchor, col },
        false => CircuitValueKind::Public,
    };
    let mut values: Vec<CircuitValue> = vec![value(n, base2k, SIZE, CircuitValueKind::Public)];
    values.extend((0..SIZE).map(|col| value(n, base2k, SIZE, kind(key_anchored, 0, col))));
    values.push(value(n, base2k, SIZE, kind(constant_anchored, key_anchored as usize, 0)));
    values.push(value(n, base2k, SIZE, CircuitValueKind::Internal));
    values.extend([value(n, base2k, SIZE, CircuitValueKind::Public); 2]);

    let of = |shift: usize, rotate: i64, factors: &[CircuitFactor]| CircuitTerm {
        coeff: 1,
        shift: shift as i64,
        rotate,
        factors: factors.to_vec(),
    };
    let (a, c, p) = (
        CircuitFactor::new(switching::A),
        CircuitFactor::new(switching::C),
        CircuitFactor::new(switching::P),
    );
    let mut product: Vec<CircuitTerm> = (0..SIZE)
        .map(|i| of(base2k, 0, &[a.limbs(i, 1), CircuitFactor::new(switching::K + i)]))
        .collect();
    product.push(of(0, rotation::<Rg>(), &[c]));
    Circuit::new(
        values,
        vec![
            operand(CircuitOperandRole::Input, switching::A, 1),
            operand(CircuitOperandRole::Key, switching::K, SIZE),
            operand(CircuitOperandRole::Constant, switching::C, 1),
            operand(CircuitOperandRole::Output, switching::O, 1),
            operand(CircuitOperandRole::Output, switching::E, 1),
        ],
        vec![
            node(product, k, CircuitOutput::Value(switching::P)),
            node(
                vec![of(0, 0, &[p]), of(0, 0, &[a.limbs(1, SIZE - 1)])],
                0,
                CircuitOutput::Limbs(switching::O),
            ),
            node(
                vec![of(base2k, 0, &[p.limbs(0, 1).coeff(1), c])],
                k,
                CircuitOutput::Value(switching::E),
            ),
        ],
    )
}

/// `X^p * a`, limb by limb. The rotation is of the standard ring: the column is tagged with it, and back.
pub(crate) fn rotate_by<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, p: i64, a: &Value<BE, Rg>) -> Value<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    if p == 0 {
        return copy(module, a);
    }
    assert!(Rg::WIRE_TAG == Standard::WIRE_TAG, "a rotation is of the standard ring");
    let standard: Value<BE, Standard> = VecZnx::from_shape(BE::from_host_bytes(&BE::to_host_bytes(a.data())), a.shape());
    let mut res: Value<BE, Standard> = vec_znx_alloc_zeroed::<BE, Standard>(a.n(), 1, a.size());
    module.vec_znx_rotate(
        p,
        &mut vec_znx_backend_mut::<BE, Standard>(&mut res),
        0,
        &vec_znx_backend_ref::<BE, Standard>(&standard),
        0,
    );
    VecZnx::from_shape(BE::from_host_bytes(&BE::to_host_bytes(res.data())), res.shape())
}

/// The limbs `start..` of `a` as the first limbs of a value of as many limbs, its last limbs zero.
fn limbs_from<BE: TestBackend<Rg>, Rg: Ring>(a: &Value<BE, Rg>, start: usize) -> Value<BE, Rg> {
    let host = download_vec_znx::<BE, Rg>(a);
    let mut res = download_vec_znx::<BE, Rg>(&alloc::<BE, Rg>(a.n(), a.size()));
    for limb in start..a.size() {
        res.at_mut(0, limb - start).copy_from_slice(host.at(0, limb));
    }
    upload_vec_znx::<BE, Rg>(&res)
}

/// The values of [`switching_circuit`], its input, its key and its constant drawn from `seed`.
pub(crate) fn switching_values<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    seed: [u8; 32],
) -> Assignment<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let k: usize = SIZE * base2k;
    let mut source: Source = module.source(seed);
    let mut draw = || uniform(module, base2k, k, SIZE, &mut source);
    let a: Value<BE, Rg> = draw();
    let key: Vec<Value<BE, Rg>> = (0..SIZE).map(|_| draw()).collect();
    let c: Value<BE, Rg> = draw();
    switching_from(module, base2k, a, key, c)
}

/// The values of the block of [`switching_chain`] that follows the block of values `before`: its input is the
/// last output of that block, its constant the same, and its key the same or the one `key` draws.
pub(crate) fn switching_values_after<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    before: &[Value<BE, Rg>],
    key: Option<[u8; 32]>,
) -> Assignment<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let key: Vec<Value<BE, Rg>> = match key {
        Some(seed) => {
            let mut source: Source = module.source(seed);
            (0..SIZE)
                .map(|_| uniform(module, base2k, SIZE * base2k, SIZE, &mut source))
                .collect()
        }
        None => (0..SIZE).map(|i| copy(module, &before[switching::K + i])).collect(),
    };
    let (a, c) = (copy(module, &before[switching::E]), copy(module, &before[switching::C]));
    switching_from(module, base2k, a, key, c)
}

/// The values of [`switching_circuit`] on the input `a`, the key `key` and the constant `c`.
fn switching_from<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    a: Value<BE, Rg>,
    key: Vec<Value<BE, Rg>>,
    c: Value<BE, Rg>,
) -> Assignment<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let n: usize = module.n();
    let mut scratch: ScratchOwned<BE> = hal_scratch::<BE, Rg>(module);
    let scratch: &mut ScratchArena<'_, BE> = &mut scratch.borrow();
    let add_assign = |sum: &mut Value<BE, Rg>, term: &Value<BE, Rg>| {
        module.vec_znx_add_assign(
            &mut vec_znx_backend_mut::<BE, Rg>(sum),
            0,
            &vec_znx_backend_ref::<BE, Rg>(term),
            0,
        );
    };

    // Each product is canonical at the precision of the key, which their sum is modulo 1.
    let mut sum: Value<BE, Rg> = alloc::<BE, Rg>(n, SIZE);
    for (limb, column) in key.iter().enumerate() {
        add_assign(&mut sum, &mul_scalar(module, base2k, column, &a, limb, scratch));
    }
    add_assign(&mut sum, &rotate_by(module, rotation::<Rg>(), &c));
    let p: Value<BE, Rg> = normalize(module, base2k, SIZE * base2k, SIZE, &sum, base2k, scratch);

    let mut o: Value<BE, Rg> = alloc::<BE, Rg>(n, SIZE);
    module.vec_znx_add(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut o),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&p),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&limbs_from::<BE, Rg>(&a, 1)),
        0,
    );

    let mut coefficient: Value<BE, Rg> = alloc::<BE, Rg>(n, 1);
    set::<BE, Rg>(&mut coefficient, 0, download_vec_znx::<BE, Rg>(&p).at(0, 0)[1]);
    let e: Value<BE, Rg> = mul_scalar(module, base2k, &c, &coefficient, 0, scratch);

    let mut values: Vec<Value<BE, Rg>> = vec![a];
    values.extend(key);
    values.extend([c, p, o, e]);
    values.into()
}

/// Two blocks of [`switching_circuit`], the last output of the first the input of the second, block `i` reading
/// the evaluation key `keys[i]` of the chain.
pub(crate) fn switching_chain<Rg: Ring>(
    n: usize,
    base2k: usize,
    key_anchored: bool,
    constant_anchored: bool,
    keys: [usize; 2],
) -> CircuitChain<Rg> {
    let wire = CircuitWire {
        block: 0,
        from: switching::E,
        to: switching::A,
    };
    let circuit: Circuit<Rg> = switching_circuit(n, base2k, key_anchored, constant_anchored);
    let block = |wires: Vec<CircuitWire>, key: usize| CircuitChainBlock::in_order(0, &circuit, wires).with_keys(vec![key]);
    let blocks: Vec<CircuitChainBlock> = vec![block(Vec::new(), keys[0]), block(vec![wire], keys[1])];
    CircuitChain::new(vec![circuit], blocks)
}

/// One vector holding `columns`, of one layout, as its columns: what a commitment to an operand reads.
pub(crate) fn gather<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, columns: &[Value<BE, Rg>]) -> Value<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut res: Value<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(columns[0].n(), columns.len(), columns[0].size());
    for (col, column) in columns.iter().enumerate() {
        module.vec_znx_copy(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
            col,
            &vec_znx_backend_ref::<BE, Rg>(column),
            0,
        );
    }
    res
}

/// A chain of `count` blocks of `circuit` with no wire between them.
pub(crate) fn independent<Rg: Ring>(circuit: &Circuit<Rg>, count: usize) -> CircuitChain<Rg> {
    let block: CircuitChainBlock = CircuitChainBlock::in_order(0, circuit, Vec::new());
    CircuitChain::new(vec![circuit.clone()], vec![block; count])
}

/// Three blocks of [`evaluation_circuit`] that are no straight line: the last output of the first is the input of the
/// second and the plaintext of the third, whose input is the last output of the second.
pub(crate) fn evaluation_graph<Rg: Ring>(n: usize, base2k: usize) -> CircuitChain<Rg> {
    let wire = |block: usize, to: usize| CircuitWire {
        block,
        from: evaluation::G,
        to,
    };
    let circuit: Circuit<Rg> = evaluation_circuit(n, base2k);
    let blocks: Vec<CircuitChainBlock> = [
        Vec::new(),
        vec![wire(0, evaluation::A)],
        vec![wire(1, evaluation::A), wire(0, evaluation::B)],
    ]
    .map(|wires| CircuitChainBlock::in_order(0, &circuit, wires))
    .to_vec();
    CircuitChain::new(vec![circuit], blocks)
}

/// Two blocks of [`evaluation_circuit`], the last output of the first the input of the second.
pub(crate) fn evaluation_chain<Rg: Ring>(n: usize, base2k: usize) -> CircuitChain<Rg> {
    let wire = CircuitWire {
        block: 0,
        from: evaluation::G,
        to: evaluation::A,
    };
    let circuit: Circuit<Rg> = evaluation_circuit(n, base2k);
    let blocks: Vec<CircuitChainBlock> = [Vec::new(), vec![wire]]
        .map(|wires| CircuitChainBlock::in_order(0, &circuit, wires))
        .to_vec();
    CircuitChain::new(vec![circuit], blocks)
}

/// The public values of block `block` of `chain` a verifier holds, copied from `values` at the same index.
pub(crate) fn instance<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    chain: &CircuitChain<Rg>,
    block: usize,
    values: &[Value<BE, Rg>],
) -> Instance<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut res: Instance<BE, Rg> = Instance::alloc(chain, block);
    for (index, value) in values.iter().enumerate() {
        if res.get(index).is_some() {
            module.vec_znx_copy(
                &mut vec_znx_backend_mut::<BE, Rg>(res.at_mut(index)),
                0,
                &vec_znx_backend_ref::<BE, Rg>(value),
                0,
            );
        }
    }
    res
}

/// The evaluation keys and the constants of `chain` a verifier holds, copied from `blocks`, the values of its first
/// blocks, where the blocks name them.
pub(crate) fn verifier_keys<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    chain: &CircuitChain<Rg>,
    blocks: &[&[Value<BE, Rg>]],
) -> VerifierKeys<BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut res: VerifierKeys<BE, Rg> = VerifierKeys::alloc(chain);
    for (block, values) in blocks.iter().enumerate() {
        for (value, column) in values.iter().zip(chain.shared_columns(block)) {
            let Some(column) = column.filter(|column| *column < res.len() && res.get(*column).is_some()) else {
                continue;
            };
            module.vec_znx_copy(
                &mut vec_znx_backend_mut::<BE, Rg>(res.at_mut(column)),
                0,
                &vec_znx_backend_ref::<BE, Rg>(value),
                0,
            );
        }
    }
    res
}
