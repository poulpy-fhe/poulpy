//! The circuits the tracer renders from the reference bodies of `poulpy-core`, against the ones written by hand.

use poulpy_core::{
    GLWEAutomorphismKeyEncryptSk, GLWEEncryptSk, GLWEKeyswitch, GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk,
    api::{GGLWEPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{
        GGLWE, GGLWEAlloc, GGLWEInfos, GGLWELayout, GGLWEToBackendRef, GLWE, GLWEAlloc, GLWEAutomorphismKey,
        GLWEAutomorphismKeyAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWESecret,
        GLWESecretAlloc, GLWESecretLayout, GLWESwitchingKey, GLWESwitchingKeyAlloc, GLWESwitchingKeyLayout, GLWETensorKey,
        GLWETensorKeyAlloc, TorusPrecision,
        prepared::{GGLWEPrepared, GLWESecretPrepared},
    },
    vhe::{
        glwe_automorphism_key_encrypt_sk_circuit, glwe_encrypt_sk_circuit, glwe_keyswitch_circuit,
        glwe_switching_key_encrypt_sk_circuit, glwe_tensor_key_encrypt_sk_circuit,
    },
};
use poulpy_hal::{
    AlignedBuf,
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{
        MatZnx, MatZnxToBackendMut, Module, Ring, ScalarZnx, ScalarZnxToBackendMut, ScratchOwned, Standard, VecZnx,
        VecZnxToBackendMut, VecZnxToBackendRef,
    },
    oep::HalModuleImpl,
    prng::PRNGId,
};
use std::hash::{DefaultHasher, Hash, Hasher};

use poulpy_vhe::layouts::{
    Circuit, CircuitFactor, CircuitMask, CircuitOperandRole, CircuitOutput, CircuitTerm, CircuitValue, CircuitValueKind,
    ProofKind,
};

mod proven;

use crate::{
    Holder, Output, Traced, Tracer, begin, declare_mat_znx, declare_scalar_znx, declare_vec_znx, end, output_mat_znx,
    output_vec_znx,
};

/// What a circuit states, whatever the order of its values, the order of its nodes that have no product, and how
/// the terms of a node group its limbs: a value is named by the operand column it is, or by what the node that
/// writes it states, and a node by its output, its precision, the layout of its accumulator, and what its terms put
/// at each limb of its sum, as the documentation of [`Circuit`] defines it: `coeff * 2^r` times a limb, or times a
/// product of two limbs, the ones above limb 0 dropped. Its masks keep their order, which is the order a run draws
/// them in.
fn canonical<Rg: Ring>(circuit: &Circuit<Rg>) -> Vec<String> {
    let mut names: Vec<String> = vec![String::new(); circuit.values().len()];
    let mut seen: Vec<(CircuitOperandRole, usize)> = Vec::new();
    for operand in circuit.operands() {
        let rank: usize = match seen.iter_mut().find(|(role, _)| *role == operand.role) {
            Some((_, count)) => {
                *count += 1;
                *count - 1
            }
            None => {
                seen.push((operand.role, 1));
                0
            }
        };
        for col in 0..operand.cols {
            names[operand.start + col] = format!("{:?}{rank}[{col}]", operand.role);
        }
    }
    let kind = |value: &CircuitValue| match value.kind {
        CircuitValueKind::Anchored { anchor, col } => format!("Anchored({anchor},{col})"),
        kind => format!("{kind:?}"),
    };
    // What the nodes sum, in order: a node reads values the nodes before it write, and the value a node writes that
    // is no operand column is named by what the node states.
    let mut nodes: Vec<String> = Vec::new();
    let mut products: Vec<String> = Vec::new();
    for (index, node) in circuit.nodes().iter().enumerate() {
        // The limbs a factor reads, each with its name.
        let limbs = |factor: &CircuitFactor| -> Vec<String> {
            assert!(
                !names[factor.value].is_empty(),
                "a node reads a value no node before it writes"
            );
            let size: usize = circuit.values()[factor.value].layout.size;
            let (start, size): (usize, usize) = factor.limbs.map_or((0, size), |limbs| (limbs.start, limbs.size));
            (start..start + size)
                .map(|limb| format!("{}[{limb}]/g{}/{:?}", names[factor.value], factor.galois, factor.coeff))
                .collect()
        };
        let placed = |term: &CircuitTerm| -> Vec<String> {
            let base2k: i64 = circuit.values()[term.factors[0].value].layout.base2k as i64;
            let (q, r): (i64, i64) = (term.shift.div_euclid(base2k), term.shift.rem_euclid(base2k));
            let scale: String = format!("{}*2^{r}*X^{}", term.coeff, term.rotate);
            let a: Vec<String> = limbs(&term.factors[0]);
            let at = |j: i64, product: String| (j >= 0).then(|| format!("{j:03}: {scale}*{product}"));
            match term.factors.get(1) {
                None => (0..a.len()).filter_map(|i| at(i as i64 - q, a[i].clone())).collect(),
                Some(factor) => {
                    let b: Vec<String> = limbs(factor);
                    (0..a.len())
                        .flat_map(|i| (0..b.len()).map(move |l| (i, l)))
                        .filter_map(|(i, l)| at((i + l + 1) as i64 - q, format!("{}*{}", a[i], b[l])))
                        .collect()
                }
            }
        };
        let mut sum: Vec<String> = node.terms.iter().flat_map(placed).collect();
        sum.sort();
        let (output, out): (&str, Option<usize>) = match node.out {
            CircuitOutput::Value(out) => ("Value", Some(out)),
            CircuitOutput::Limbs(out) => ("Limbs", Some(out)),
            CircuitOutput::Digits(out) => ("Digits", Some(out)),
            CircuitOutput::Zero => ("Zero", None),
        };
        let stated: String = format!(
            "{output} k{} {:?}\n  {}",
            node.k,
            circuit.accumulator(index),
            sum.join("\n  ")
        );
        if let Some(out) = out.filter(|out| names[*out].is_empty()) {
            let mut hasher = DefaultHasher::new();
            stated.hash(&mut hasher);
            names[out] = format!("node{:016x}", hasher.finish());
        }
        let entry: String = format!("{} = {stated}", out.map_or("", |out| &names[out]));
        if circuit.accumulator(index).is_some() {
            products.push(entry.lines().next().unwrap().into());
        }
        nodes.push(entry);
    }
    nodes.sort();
    let mut values: Vec<String> = circuit
        .values()
        .iter()
        .zip(&names)
        .map(|(value, name)| format!("{name}: {:?} {}", value.layout, kind(value)))
        .collect();
    values.sort();
    let mask = |mask: &CircuitMask| format!("{} k{}", names[mask.value], mask.k);
    let masks: Vec<String> = circuit.masks().iter().map(mask).collect();
    // The nodes that have a product keep their order, which is the order of the accumulators of a run.
    values
        .into_iter()
        .chain(nodes)
        .chain([
            format!("products: {}", products.join(", ")),
            format!("masks: {}", masks.join(", ")),
        ])
        .collect()
}

fn assert_same<Rg: Ring>(traced: &Circuit<Rg>, written: &Circuit<Rg>) {
    let (traced, written) = (canonical(traced), canonical(written));
    let only = |a: &[String], b: &[String]| -> String {
        let lines = |all: &[String]| -> Vec<String> { all.iter().flat_map(|entry| entry.lines().map(String::from)).collect() };
        let (a, b) = (lines(a), lines(b));
        a.into_iter()
            .filter(|line| !b.contains(line))
            .take(40)
            .collect::<Vec<String>>()
            .join("\n")
    };
    assert!(
        traced == written,
        "the traced circuit is not the written one\nonly traced:\n{}\nonly written:\n{}",
        only(&traced, &written),
        only(&written, &traced)
    );
}

/// A ciphertext, a plaintext and a secret key of the tracer.
type Ct = GLWE<AlignedBuf, i64, Standard>;
type Pt = GLWEPlaintext<AlignedBuf, i64, Standard>;
type Sk = GLWESecretPrepared<AlignedBuf, Tracer, Standard>;

/// The circuit of the reference secret-key encryption of a plaintext of layout `pt_infos` into a ciphertext of
/// layout `glwe_infos`, traced: its secret key is anchored, and its plaintext hidden within `pt_bound` or public.
pub(crate) fn traced_encryption(
    module: &Module<Tracer>,
    glwe_infos: &GLWELayout,
    pt_infos: &GLWEPlaintextLayout,
    pt_bound: Option<u64>,
) -> Traced<Standard> {
    traced_encryption_as(module, glwe_infos, pt_infos, pt_bound, |ct, pt, sk| {
        let mut scratch: ScratchOwned<Tracer> = ScratchOwned::alloc(
            GLWEEncryptSk::<Tracer, Standard>::glwe_encrypt_sk_tmp_bytes(module, glwe_infos),
        );
        module.glwe_encrypt_sk(
            ct,
            pt,
            sk,
            &mut module.source([2; 32]),
            &mut module.source([3; 32]),
            &mut scratch.borrow(),
        );
    })
}

/// The circuit of `encrypt`, a secret-key encryption of a plaintext of layout `pt_infos` into a ciphertext of layout
/// `glwe_infos`, traced: its secret key is anchored, and its plaintext hidden within `pt_bound` or public.
fn traced_encryption_as(
    module: &Module<Tracer>,
    glwe_infos: &GLWELayout,
    pt_infos: &GLWEPlaintextLayout,
    pt_bound: Option<u64>,
    encrypt: impl FnOnce(&mut Ct, &Pt, &Sk),
) -> Traced<Standard> {
    type Rg = Standard;
    let (n, base2k, rank): (usize, usize, usize) = (glwe_infos.n.into(), glwe_infos.base2k.into(), glwe_infos.rank.into());
    // The anchored secret is an input to the run.
    let mut sk: GLWESecret<AlignedBuf, i64, Rg> = module.glwe_secret_alloc_from_infos(glwe_infos);
    *poulpy_core::GetDistributionMut::dist_mut(&mut sk) = poulpy_hal::sampling::Distribution::TernaryFixed(n / 2);
    begin(module);
    declare_scalar_znx(
        module,
        CircuitOperandRole::Secret,
        Holder::Anchored,
        base2k,
        &mut <ScalarZnx<AlignedBuf, i64, Rg> as ScalarZnxToBackendMut<Tracer, Rg>>::to_backend_mut(sk.data_mut()),
        0..rank,
    );
    let mut sk_prepared: GLWESecretPrepared<AlignedBuf, Tracer, Rg> = module.glwe_secret_prepared_alloc(rank.into());
    module.glwe_secret_prepare(&mut sk_prepared, &sk);

    let mut pt: GLWEPlaintext<AlignedBuf, i64, Rg> = module.glwe_plaintext_alloc_from_infos(pt_infos);
    let holder: Holder = match pt_bound {
        Some(bound) => Holder::Private {
            k: pt_infos.k.into(),
            bound: Some(bound),
        },
        None => Holder::Public,
    };
    declare_vec_znx(
        module,
        CircuitOperandRole::Plaintext,
        holder,
        base2k,
        &mut <VecZnx<AlignedBuf, i64, Rg> as VecZnxToBackendMut<Tracer, Rg>>::to_backend_mut(pt.data_mut()),
        0..1,
    );

    let mut ct: GLWE<AlignedBuf, i64, Rg> = module.glwe_alloc_from_infos(glwe_infos);
    encrypt(&mut ct, &pt, &sk_prepared);
    end(
        module,
        &[output_vec_znx(
            &<VecZnx<AlignedBuf, i64, Rg> as VecZnxToBackendRef<Tracer, Rg>>::to_backend_ref(ct.data()),
            base2k,
            0..rank + 1,
        )],
    )
}

/// The reference secret-key encryption on symbols matches the handwritten circuit at ranks 1 through 3,
/// with public and hidden plaintexts, partial limbs and ciphertexts as narrow as one bit.
#[test]
fn the_traced_encryption_is_the_written_circuit() {
    type Rg = Standard;
    let (n, base2k): (usize, usize) = (64, 12);
    let module: Module<Tracer> = <Tracer as HalModuleImpl>::new(n as u64);
    for (rank, pt_bound, k) in [
        (1usize, Some(128u64), 49usize),
        (2, Some(128), 49),
        (1, None, 49),
        (3, None, 49),
        (1, None, 1),
        (2, None, 2),
    ] {
        let glwe_infos = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };
        let pt_infos = GLWEPlaintextLayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.min(2 * base2k + 1).into(),
        };
        let written: Circuit<Rg> = glwe_encrypt_sk_circuit(&glwe_infos, &pt_infos, pt_bound, module.prng());
        let traced: Traced<Rg> = traced_encryption(&module, &glwe_infos, &pt_infos, pt_bound);
        assert_eq!(traced.rounds, [Some(0)]);
        assert_eq!(written.nodes().len(), 1);
        assert_eq!(written.nodes()[0].terms.len(), rank + 2);
        assert_eq!(written.nodes()[0].k, glwe_infos.k.as_usize());
        assert_same(&traced.circuit, &written);
    }
}

/// One key switch: the layouts of its input and of its output, the layout its key is stored at, the digit width
/// the key is read at, and whether the verifier has an anchor to the key.
pub(crate) type KeySwitch = (GLWELayout, GLWELayout, GLWESwitchingKeyLayout, TorusPrecision, bool);

/// Key switches at several ranks, with digits of whole limbs and not, a key read at the digit width it is stored at
/// and at a coarser one, with a row offset and without, an input and an output at another radix than the key, and
/// a key the verifier holds or has an anchor to: the two hops of each case of the test of `poulpy-core`.
pub(crate) fn key_switches(n: usize, base2k: usize) -> Vec<KeySwitch> {
    let narrow: [usize; 3] = [3 * base2k + 1, 4 * base2k + 2, 4 * base2k + 2];
    // Ranks, digit width, stride, row offset, radix of the ciphertext between the two hops, anchored, precisions.
    type Case = ([usize; 3], usize, usize, usize, usize, bool, [usize; 3]);
    let cases: [Case; 10] = [
        ([1, 1, 1], base2k, 1, 0, base2k, false, narrow),
        ([2, 1, 2], 2 * base2k, 1, 0, base2k, true, narrow),
        ([1, 2, 1], 2 * base2k, 1, 0, base2k, false, narrow),
        (
            [1, 1, 1],
            6 * base2k,
            1,
            0,
            base2k,
            true,
            [5 * base2k + 1, 12 * base2k + 2, 12 * base2k + 2],
        ),
        ([1, 2, 1], base2k + base2k / 2, 1, 0, base2k, true, narrow),
        ([2, 1, 1], base2k - 3, 1, 0, base2k, false, narrow),
        ([1, 2, 1], 2 * base2k, 1, 0, base2k - 1, false, narrow),
        ([2, 1, 1], base2k, 1, base2k / 2 + 1, base2k, true, narrow),
        ([1, 2, 1], base2k, 2, 0, base2k, true, narrow),
        ([2, 2, 1], base2k - 3, 2, 5, base2k - 1, false, narrow),
    ];
    let mut all: Vec<KeySwitch> = Vec::new();
    for (ranks, k_digit, stride, k_offset, middle, key_anchored, ks) in cases {
        let glwe = |base2k: usize, k: usize, rank: usize| GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };
        let infos: [GLWELayout; 3] = [
            glwe(base2k, ks[0], ranks[0]),
            glwe(middle, ks[1], ranks[1]),
            glwe(base2k - 2, ks[2], ranks[2]),
        ];
        for hop in 0..2 {
            let key_infos = GLWESwitchingKeyLayout {
                n: n.into(),
                base2k: base2k.into(),
                dnum: (usize::from(infos[hop].k).div_ceil(stride * k_digit) * stride).into(),
                k_aux: (stride * k_digit + n.ilog2() as usize).into(),
                k_digit: k_digit.into(),
                k_offset: k_offset.into(),
                rank_in: ranks[hop].into(),
                rank_out: ranks[hop + 1].into(),
            };
            all.push((infos[hop], infos[hop + 1], key_infos, (stride * k_digit).into(), key_anchored));
        }
    }
    all
}

/// The circuit of the reference key switch `(a_infos, res_infos, key_infos, read, key_anchored)`, traced: its
/// operands are the input, then the key as it is stored, and the output.
pub(crate) fn traced_key_switch(
    module: &Module<Tracer>,
    (a_infos, res_infos, key_infos, read, key_anchored): &KeySwitch,
) -> Traced<Standard> {
    type Rg = Standard;
    let view: GGLWELayout = key_infos.gglwe_layout().at_k_digit(*read).unwrap();
    begin(module);
    let mut a: GLWE<AlignedBuf, i64, Rg> = module.glwe_alloc_from_infos(a_infos);
    declare_vec_znx(
        module,
        CircuitOperandRole::Input,
        Holder::Public,
        a_infos.base2k.into(),
        &mut <VecZnx<AlignedBuf, i64, Rg> as VecZnxToBackendMut<Tracer, Rg>>::to_backend_mut(a.data_mut()),
        0..usize::from(a_infos.rank) + 1,
    );
    a.set_canonical(true);
    let mut key: GGLWE<AlignedBuf, i64, Rg> = module.gglwe_alloc_from_infos(key_infos);
    declare_mat_znx(
        module,
        CircuitOperandRole::Key,
        if *key_anchored { Holder::Anchored } else { Holder::Public },
        key_infos.base2k.into(),
        &mut <MatZnx<AlignedBuf, i64, Rg> as MatZnxToBackendMut<Tracer, Rg>>::to_backend_mut(key.data_mut()),
    );
    let mut key_prepared: GGLWEPrepared<AlignedBuf, Tracer, Rg> = module.gglwe_prepared_alloc_from_infos(key_infos);
    let mut scratch: ScratchOwned<Tracer> =
        ScratchOwned::alloc(GGLWEPreparedFactory::<Tracer, Rg>::gglwe_prepare_tmp_bytes(module, key_infos));
    module.gglwe_prepare(&mut key_prepared, &key, &mut scratch.borrow());

    let mut res: GLWE<AlignedBuf, i64, Rg> = module.glwe_alloc_from_infos(res_infos);
    let mut scratch: ScratchOwned<Tracer> = ScratchOwned::alloc(GLWEKeyswitch::<Tracer, Rg>::glwe_keyswitch_tmp_bytes(
        module, res_infos, a_infos, &view,
    ));
    module.glwe_keyswitch(
        &mut res,
        &a,
        &key_prepared.with_k_digit(*read).unwrap(),
        &mut scratch.borrow(),
    );
    end(
        module,
        &[output_vec_znx(
            &<VecZnx<AlignedBuf, i64, Rg> as VecZnxToBackendRef<Tracer, Rg>>::to_backend_ref(res.data()),
            res_infos.base2k.into(),
            0..usize::from(res_infos.rank) + 1,
        )],
    )
}

/// The reference key switch, run on symbols, renders the circuit written by hand for it, on every layout of
/// [`key_switches`].
#[test]
fn the_traced_key_switch_is_the_written_circuit() {
    let (n, base2k): (usize, usize) = (64, 12);
    let module: Module<Tracer> = <Tracer as HalModuleImpl>::new(n as u64);
    for case in key_switches(n, base2k) {
        let (a_infos, res_infos, key_infos, read, key_anchored) = &case;
        let written: Circuit<Standard> = glwe_keyswitch_circuit(res_infos, a_infos, key_infos, *read, *key_anchored);
        let traced: Traced<Standard> = traced_key_switch(&module, &case);
        // A sum per column of the output, each rounded from wide words, in order.
        let products: usize = usize::from(res_infos.rank) + 1;
        assert_eq!(traced.rounds, (0..products).map(Some).collect::<Vec<Option<usize>>>());
        assert_same(&traced.circuit, &written);
    }
}

#[test]
fn zero_overwrites_arbitrary_scratch_without_reading_handles() {
    use poulpy_hal::{
        api::{ScratchArenaTakeVecZnx, ScratchArenaTakeVecZnxDft, VecZnxDftBytesOf, VecZnxDftZero, VecZnxZero},
        layouts::{VecZnxDftToBackendMut, VecZnxDftToBackendRef, ZnxView},
    };
    let module = Module::<Tracer>::new(16);
    begin(&module);
    let mut scratch = ScratchOwned::<Tracer>::alloc(module.vec_znx_bytes_of(16, 1, 2).max(module.vec_znx_dft_bytes_of(16, 1, 2)));
    scratch.data.fill(0xa5);
    let (mut value, _) = scratch.borrow().take_vec_znx_scratch::<Standard>(16, 1, 2);
    module.vec_znx_zero(&mut value.to_backend_mut(), 0);
    for j in 0..2 {
        assert_eq!(value.to_backend_ref().at(0, j)[0], 0);
    }
    scratch.data.fill(0xa5);
    let (mut dft, _) = scratch.borrow().take_vec_znx_dft_scratch::<Standard>(16, 1, 2);
    module.vec_znx_dft_zero(&mut dft.to_backend_mut(), 0);
    for j in 0..2 {
        assert_eq!(dft.to_backend_ref().at(0, j)[0], 0);
    }
}

#[test]
fn test_symbolic_ternary_order() {
    use poulpy_vhe::CircuitValueLayout;
    let layout = CircuitValueLayout {
        n: 16,
        size: 1,
        base2k: 8,
    };
    for first in [true, false] {
        let mut s = crate::state::State::new();
        let scalar = s.ternary::<Standard>(16);
        let v = s.operand::<Standard>(CircuitOperandRole::Input, Holder::Public, layout, 1)[0];
        let a = s.leaf(v, 0);
        let sum = if first { s.add(scalar, a, 1) } else { s.add(a, scalar, 1) };
        s.normalize::<Standard>(&[sum], 8, 0, 8, layout, false);
        assert_eq!(s.finish(&[]).values[0].layout, layout);
    }
}

#[test]
#[should_panic(expected = "a run spanning maps or rings requires end_chain")]
fn test_replay_event_ring() {
    use poulpy_hal::layouts::ConjugateInvariant;
    use poulpy_vhe::capture::ColumnEvent;
    let t = Module::<Tracer>::new(16);
    crate::backend::state(&t).report::<ConjugateInvariant>(
        ColumnEvent::Limbs { base2k: 8 },
        poulpy_vhe::CircuitValueLayout {
            n: 16,
            size: 1,
            base2k: 8,
        },
        None,
        None,
    );
    crate::end_with_replay::<Standard>(&t, &[]);
}

#[test]
#[should_panic(expected = "a symbolic coefficient overflows a word")]
fn test_symbolic_negation_overflow() {
    let mut s = crate::state::State::new();
    let a = s.leaf(0, 0);
    let mut min = s.neg(a);
    for _ in 0..63 {
        min = s.add(min, min, 1);
    }
    s.neg(min);
}

/// A key generated under secret keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GeneratedKey {
    /// A switching key, from the secret key it switches from and the one it switches to.
    Switching,
    /// The automorphism key of that Galois element, from its secret key.
    Automorphism(i64),
    /// A tensor key, from its secret key.
    Tensor,
}

/// Keys generated under secret keys, each with the layout it is stored at: switching keys at several ranks, with
/// digits of whole limbs and not, with a row offset and without, automorphism keys of a rotation, of its inverse
/// and of one that conjugates, and tensor keys at ranks 1 and 2.
pub(crate) fn generated_keys(n: usize, base2k: usize) -> Vec<(GeneratedKey, GGLWELayout)> {
    let layout = |rank_in: usize, rank_out: usize, dnum: usize, k_digit: usize, k_offset: usize| GGLWELayout {
        n: n.into(),
        base2k: base2k.into(),
        dnum: dnum.into(),
        k_aux: (k_digit + 5).into(),
        rank_in: rank_in.into(),
        rank_out: rank_out.into(),
        k_digit: k_digit.into(),
        k_offset: k_offset.into(),
        stride: 1,
    };
    vec![
        (GeneratedKey::Switching, layout(1, 1, 2, base2k, 0)),
        (GeneratedKey::Switching, layout(2, 1, 2, base2k + 3, 2)),
        (GeneratedKey::Switching, layout(1, 2, 1, 2 * base2k, 0)),
        (GeneratedKey::Automorphism(5), layout(1, 1, 2, base2k, 0)),
        (GeneratedKey::Automorphism(77), layout(2, 2, 1, 2 * base2k, 0)),
        (GeneratedKey::Automorphism(-5), layout(1, 1, 2, base2k - 3, 4)),
        (GeneratedKey::Tensor, layout(1, 1, 2, base2k, 0)),
        (GeneratedKey::Tensor, layout(3, 2, 1, base2k + 3, 0)),
    ]
}

/// The circuit written by hand for the generation of the key `generated` of layout `key_infos`.
pub(crate) fn written_key_generation(generated: GeneratedKey, key_infos: &GGLWELayout, prng: PRNGId) -> Circuit<Standard> {
    match generated {
        GeneratedKey::Switching => glwe_switching_key_encrypt_sk_circuit(key_infos, prng),
        GeneratedKey::Automorphism(p) => glwe_automorphism_key_encrypt_sk_circuit(key_infos, p, prng),
        GeneratedKey::Tensor => glwe_tensor_key_encrypt_sk_circuit(key_infos, prng),
    }
}

/// The key `key` as the output operand of a traced run.
fn key_output<K: GGLWEToBackendRef<Tracer, Standard>>(key: &K, base2k: usize) -> Output {
    output_mat_znx(key.to_backend_ref().data(), base2k)
}

/// The circuit of the reference generation of the key `generated` of layout `key_infos` under secret keys, traced:
/// its secret keys are anchored, the one a switching key switches from first, and its output is the key as it is
/// stored.
pub(crate) fn traced_key_generation(
    module: &Module<Tracer>,
    generated: GeneratedKey,
    key_infos: &GGLWELayout,
) -> Traced<Standard> {
    traced_key_generation_at(module, generated, key_infos, key_infos.n.into())
}

/// As [`traced_key_generation`], under secret keys of degree `secret_n`, which divides the degree of the key: the
/// generation includes them in the ring of the key.
pub(crate) fn traced_key_generation_at(
    module: &Module<Tracer>,
    generated: GeneratedKey,
    key_infos: &GGLWELayout,
    secret_n: usize,
) -> Traced<Standard> {
    type Rg = Standard;
    let base2k: usize = key_infos.base2k.into();
    let (rank_in, rank_out): (usize, usize) = (key_infos.rank_in.into(), key_infos.rank_out.into());
    // The secrets are sampled before the run begins, then declared: the run begins with its operands. The tracer
    // models a ternary draw alone, and the declaration replaces it.
    let secret = |rank: usize, seed: u8| -> GLWESecret<AlignedBuf, i64, Rg> {
        let infos: GLWESecretLayout = GLWESecretLayout {
            n: secret_n.into(),
            rank: rank.into(),
        };
        let mut sk: GLWESecret<AlignedBuf, i64, Rg> = module.glwe_secret_alloc_from_infos(&infos);
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut module.source([seed; 32]));
        sk
    };
    let (mut sk_in, mut sk_out) = (secret(rank_in, 1), secret(rank_out, 2));
    begin(module);
    let declare = |sk: &mut GLWESecret<AlignedBuf, i64, Rg>, rank: usize| {
        declare_scalar_znx(
            module,
            CircuitOperandRole::Secret,
            Holder::Anchored,
            base2k,
            &mut <ScalarZnx<AlignedBuf, i64, Rg> as ScalarZnxToBackendMut<Tracer, Rg>>::to_backend_mut(sk.data_mut()),
            0..rank,
        )
    };
    if generated == GeneratedKey::Switching {
        declare(&mut sk_in, rank_in);
    }
    declare(&mut sk_out, rank_out);
    let (source_xe, source_xa) = (&mut module.source([3; 32]), &mut module.source([4; 32]));
    let output: Output = match generated {
        GeneratedKey::Switching => {
            let mut key: GLWESwitchingKey<AlignedBuf, i64, Rg> = module.glwe_switching_key_alloc_from_infos(key_infos);
            let mut scratch: ScratchOwned<Tracer> = ScratchOwned::alloc(
                GLWESwitchingKeyEncryptSk::<Tracer, Rg>::glwe_switching_key_encrypt_sk_tmp_bytes(module, key_infos),
            );
            module.glwe_switching_key_encrypt_sk(&mut key, &sk_in, &sk_out, source_xe, source_xa, &mut scratch.borrow());
            key_output(&key, base2k)
        }
        GeneratedKey::Automorphism(p) => {
            let mut key: GLWEAutomorphismKey<AlignedBuf, i64, Rg> = module.glwe_automorphism_key_alloc_from_infos(key_infos);
            let mut scratch: ScratchOwned<Tracer> = ScratchOwned::alloc(
                GLWEAutomorphismKeyEncryptSk::<Tracer, Rg>::glwe_automorphism_key_encrypt_sk_tmp_bytes(module, key_infos),
            );
            module.glwe_automorphism_key_encrypt_sk(&mut key, p, &sk_out, source_xe, source_xa, &mut scratch.borrow());
            key_output(&key, base2k)
        }
        GeneratedKey::Tensor => {
            let mut key: GLWETensorKey<AlignedBuf, i64, Rg> = module.glwe_tensor_key_alloc_from_infos(key_infos);
            let mut scratch: ScratchOwned<Tracer> = ScratchOwned::alloc(
                GLWETensorKeyEncryptSk::<Tracer, Rg>::glwe_tensor_key_encrypt_sk_tmp_bytes(module, key_infos),
            );
            module.glwe_tensor_key_encrypt_sk(&mut key, &sk_out, source_xe, source_xa, &mut scratch.borrow());
            key_output(&key, base2k)
        }
    };
    end(module, &[output])
}

/// The reference generations of a switching key, of an automorphism key and of a tensor key under secret keys, run
/// on symbols, render the circuits written by hand for them, on every layout of [`generated_keys`]. Each is the
/// circuit of a proof of encryption.
#[test]
fn the_traced_key_generations_are_the_written_circuits() {
    let (n, base2k): (usize, usize) = (64, 12);
    let module: Module<Tracer> = <Tracer as HalModuleImpl>::new(n as u64);
    for (generated, key_infos) in generated_keys(n, base2k) {
        let written: Circuit<Standard> = written_key_generation(generated, &key_infos, module.prng());
        let traced: Traced<Standard> = traced_key_generation(&module, generated, &key_infos);
        // Tensor products first, then one complete body per ciphertext regardless of rank.
        let (rank_in, dnum): (usize, usize) = (key_infos.rank_in.into(), key_infos.dnum.into());
        let tensor: usize = if generated == GeneratedKey::Tensor { rank_in } else { 0 };
        let products: usize = tensor + rank_in * dnum;
        assert_eq!(traced.rounds, (0..products).map(Some).collect::<Vec<Option<usize>>>());
        assert_eq!(written.products().len(), products);
        assert_same(&traced.circuit, &written);
        assert_eq!(written.kind(), ProofKind::Encryption);
        let anchors: usize = if generated == GeneratedKey::Switching { 2 } else { 1 };
        assert_eq!(written.anchors().len(), anchors, "{generated:?}");
    }
}
