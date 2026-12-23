use std::cell::Cell;

use poulpy_hal::{
    api::{VecZnxCIEmbed, VecZnxCITrace, VecZnxSwitchRing},
    layouts::{Ring, VecZnxOwned, vec_znx_alloc_zeroed},
    sampling::Noise,
};
use poulpy_vhe::{
    CircuitFactor, CircuitNode, CircuitOperand, CircuitOperandRole as Role, CircuitOutput, CircuitTerm, CircuitValue,
    CircuitValueKind, CircuitValueLayout, CircuitWire,
    capture::{ColumnEvent, ColumnMap},
};

use super::*;
use crate::tests::refusal;

type Column<R = Standard> = VecZnxOwned<i64, R>;

fn declare(tracer: &Module<Tracer>, n: usize, size: usize, role: CircuitOperandRole, holder: Holder) -> Column {
    let mut col = vec_znx_alloc_zeroed::<Tracer, Standard>(n, 1, size);
    tracer.declare_vec_znx(role, holder, 8, &mut vec_znx_backend_mut::<Tracer, _>(&mut col), 0..1);
    col
}

fn switch<B, R>(m: &Module<B>, a: &Column<R>, n: usize, size: usize) -> Column<R>
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalVecZnxImpl<R>,
    R: Ring,
{
    let mut out = vec_znx_alloc_zeroed::<B, R>(n, 1, size);
    m.vec_znx_switch_ring(
        &mut vec_znx_backend_mut::<B, _>(&mut out),
        0,
        &vec_znx_backend_ref::<B, _>(a),
        0,
    );
    out
}

fn map_run<B>(m: &Module<B>, a: &Column) -> (Column<ConjugateInvariant>, Column)
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalVecZnxImpl<Standard>,
    Module<B>: VecZnxCITrace<B> + VecZnxCIEmbed<B>,
{
    let large = switch(m, a, 16, 3);
    let mut ci = vec_znx_alloc_zeroed::<B, ConjugateInvariant>(8, 1, 3);
    let mut std = vec_znx_alloc_zeroed::<B, Standard>(16, 1, 2);
    m.vec_znx_ci_trace(
        &mut vec_znx_backend_mut::<B, _>(&mut ci),
        0,
        &vec_znx_backend_ref::<B, _>(&large),
        0,
    );
    m.vec_znx_ci_embed(
        &mut vec_znx_backend_mut::<B, _>(&mut std),
        0,
        &vec_znx_backend_ref::<B, _>(&ci),
        0,
    );
    (ci, switch(m, &std, 8, 2))
}

#[test]
fn mapped_chain() {
    let t = Module::<Tracer>::new(16);
    let mut a = declare(&t, 8, 2, CircuitOperandRole::Input, Holder::Public);
    let (ci, out) = map_run(&t, &a);
    let traced = t.end_chain(&[
        Output::vec_znx(&vec_znx_backend_ref::<Tracer, _>(&ci), 8, 0..1),
        Output::vec_znx(&vec_znx_backend_ref::<Tracer, _>(&out), 8, 0..1),
    ]);
    // The first switch embeds `a`, which its block includes in place: the maps between blocks are the other three.
    assert_eq!(traced.chain.blocks().len(), 4);
    let mut blocks = traced.chain.blocks().to_vec();
    blocks[1] = CircuitChainBlock::new(blocks[1].circuit, vec![]);
    let unlinked = CircuitChain::new(traced.chain.circuits().to_vec(), blocks);

    let m = Module::<BE>::new(16);
    for (i, word) in a.raw_mut().iter_mut().enumerate() {
        *word = i as i64 + 1;
    }
    let (ci, out) = map_run(&m, &a);
    assert_eq!(ci.at(0, 0)[0], 2 * a.at(0, 0)[0]);
    let mut bindings = ChainBindings::alloc(&traced.chain);
    let mut operands = traced.operands.iter().filter(|op| {
        let (block, value) = traced.locations[op.start];
        bindings.get(block, value).is_some()
    });
    let public: [_; 3] = std::array::from_fn(|_| operands.next().unwrap().start);
    assert!(operands.next().is_none());
    for (start, feed) in public.into_iter().zip([
        ByRing::Standard((vec_znx_backend_ref::<BE, _>(&a), 0)),
        ByRing::Invariant((vec_znx_backend_ref::<BE, _>(&ci), 0)),
        ByRing::Standard((vec_znx_backend_ref::<BE, _>(&out), 0)),
    ]) {
        bind_column(&m, &traced, &mut bindings, start, 8, feed);
    }
    let mut traces = traced.replay.allocate(&m, &traced.chain, Rounding::Values);
    let actual = traced.replay.run(&m, &mut traces, |m| map_run(m, &a));
    assert_eq!((actual.0.raw(), actual.1.raw()), (ci.raw(), out.raw()));
    prove_chain::<Values>(&m, &traces, &bindings, None, &[unlinked]).unwrap();

    let undouble = |words: &mut [i64]| {
        assert_eq!(words[0], 2 * a.at(0, 0)[0]);
        words[0] /= 2;
    };
    for output in &public[1..] {
        change_binding(&m, &mut bindings, traced.locations[*output], undouble);
    }
    assert_eq!(replay_verdict(&m, &traces, &bindings), Err(VHEError::Rejected));
    let mut changed = 0;
    for (trace, plan) in traces.iter_mut().zip(&traced.replay.plans) {
        for event in &plan.events {
            if let ColumnEvent::MapOutput(map) = event.kind
                && (map == ColumnMap::RelativeTrace || changed != 0)
            {
                let v = event.value.unwrap();
                match trace {
                    ByRing::Invariant(t) => corrupt_saved(t, v, |a| undouble(a.at_mut(0, 0))),
                    ByRing::Standard(t) => corrupt_saved(t, v, |a| undouble(a.at_mut(0, 0))),
                }
                changed += 1;
            }
        }
    }
    assert_eq!(changed, 3);
    assert_eq!(replay_verdict(&m, &traces, &bindings), Err(VHEError::Rejected));
}

/// The second block reads only column one of the group. Its local anchor zero follows the key in chain order.
#[test]
fn test_reuse_committed_constants_across_a_map() {
    fn encode<B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(m: &Module<B>, n: usize, word: i64) -> Column {
        let mut a = vec_znx_alloc_zeroed::<B, Standard>(n, 1, 1);
        a.raw_mut().fill(word);
        B::declare_encoded(m, EncodedRole::Constant, 8, &mut vec_znx_backend_mut::<B, _>(&mut a), 0);
        a
    }

    fn run<B>(m: &Module<B>, input: &Column, key: &Column, public: &Column, mut second: Column) -> Column
    where
        B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalVecZnxImpl<Standard>,
    {
        let add = |a: &mut Column, b: &Column| {
            B::vec_znx_add_assign(m, &mut vec_znx_backend_mut::<B, _>(a), 0, &vec_znx_backend_ref::<B, _>(b), 0);
        };
        let mut sum = input.clone();
        add(&mut sum, key);
        add(&mut sum, public);
        let mut out = switch(m, &sum, 8, 1);
        // Derivation needs the original column to recover this internal normalization.
        let mut scratch = ScratchOwned::<B>::alloc(B::vec_znx_normalize_tmp_bytes(m));
        B::vec_znx_normalize_assign(
            m,
            8,
            8,
            0,
            &mut vec_znx_backend_mut::<B, _>(&mut second),
            0,
            &mut scratch.borrow(),
        );
        add(&mut out, &second);
        out
    }

    let (t, m) = (Module::<Tracer>::new(16), Module::<BE>::new(16));
    let mut key = declare(&t, 16, 1, Role::Key, Holder::Anchored);
    let mut input = declare(&t, 16, 1, Role::Input, Holder::Public);
    let public = encode(&t, 16, 2);
    let [_, second] = t.with_constants(Holder::Anchored, || [3, 7].map(|word| encode(&t, 8, word)));
    let out = run(&t, &input, &key, &public, second);
    let traced = t.end_chain(&[Output::vec_znx(&vec_znx_backend_ref::<Tracer, _>(&out), 8, 0..1)]);
    let chain = &traced.chain;
    assert_eq!(chain.block_anchors(0), [0, 1]);
    assert_eq!(chain.block_anchors(1), [1]);
    let source = chain.circuit(0).column(Role::Constant, 1, 1);
    let local = chain.circuit(1).column(Role::Constant, 0, 1);
    assert_eq!(chain.anchored_column(1, local), Some((1, 1)));
    assert_eq!(traced.anchored_constant(&m, 0).err(), Some(VHEError::Circuit));
    let ByRing::Standard(group) = traced.anchored_constant(&m, 1).unwrap() else {
        panic!("wrong constant ring")
    };
    assert_eq!((group.at(0, 0), group.at(1, 0)), (&[3; 8][..], &[7; 8][..]));
    key.raw_mut().fill(6);
    let columns = [&key, &group];
    let prover = Prover::<VHEOracle<Values>>::new(&());
    let verifier = Verifier::<VHEOracle<Values>>::new(&());
    let law = AnchorLaw::Canonical;
    let committed = [0, 1].map(|i| {
        let layouts = &chain.anchors()[i].layouts;
        let pair = commit(&prover, &m, layouts, &vec_znx_backend_ref::<BE, _>(columns[i]), law);
        let mut arena = ProofArena::alloc(verifier.vhe_anchor_verify_arena_bytes(layouts));
        verifier.vhe_anchor_verify(law, &pair.0, layouts, &mut arena).unwrap();
        pair
    });
    let anchors = committed.each_ref().map(|(anchor, _)| anchor);
    let mut bindings = ChainBindings::alloc(chain);
    traced.bind_constants(&m, &mut bindings).unwrap();
    let mut traces = traced.replay.allocate(&m, chain, Rounding::Values);
    for word in [10, 23] {
        input.raw_mut().fill(word);
        let out = traced.replay.run(&m, &mut traces, |m| {
            let public = encode(m, 16, 2);
            let [_, second] = [3, 7].map(|word| encode(m, 8, word));
            run(m, &input, &key, &public, second)
        });
        assert_eq!(out.raw(), &[word + 6 + 2 + 7; 8]);
        for (block, role, column) in [(0, Role::Input, &input), (1, Role::Output, &out)] {
            let value = chain.circuit(block).column(role, 0, 0);
            bindings
                .write(&m, block, value, 8, &vec_znx_backend_ref::<BE, _>(column), 0)
                .unwrap();
        }
        let requested = Cell::new(false);
        let read = |block, value| match chain.anchored_column(block, value) {
            Some((anchor, col)) => {
                assert_eq!((block, value, anchor, col), (0, source, 1, 1));
                requested.set(true);
                Some(ByRing::Standard((vec_znx_backend_ref::<BE, _>(columns[anchor]), col)))
            }
            None => bindings.feed(block, value),
        };
        let proof = replay_proof(&m, &prover, &traces, chain, &committed, &read);
        assert!(requested.get());
        verify_chain::<Values>(&m, &bindings, &anchors, &proof).unwrap();
    }
}

#[test]
fn external_input_map_and_ring_are_bound() {
    use CircuitOperandRole::{Input, Key, Output};
    let values = |n| {
        [n, 1, n]
            .map(|n| CircuitValue {
                layout: CircuitValueLayout { n, size: 1, base2k: 8 },
                kind: CircuitValueKind::Public,
            })
            .to_vec()
    };
    let operands = [Input, Key, Output]
        .into_iter()
        .enumerate()
        .map(|(start, role)| CircuitOperand { role, start, cols: 1 })
        .collect::<Vec<_>>();
    let product = || CircuitNode {
        k: 8,
        out: CircuitOutput::Value(2),
        terms: vec![CircuitTerm {
            coeff: 1,
            shift: 0,
            rotate: 0,
            factors: [0, 1].map(CircuitFactor::new).to_vec(),
        }],
    };
    let standard = |n| ByRing::Standard(Circuit::<Standard>::new(values(n), operands.clone(), vec![product()]));
    let invariant = |n| {
        ByRing::Invariant(Circuit::<ConjugateInvariant>::new(
            values(n),
            operands.clone(),
            vec![product()],
        ))
    };
    let wire = CircuitWire {
        block: 0,
        from: 0,
        to: 0,
    };
    let block = |c| CircuitChainBlock::new(c, vec![]).with_keys(vec![0]);
    let first = block(0).external_inputs(vec![0]);
    let second = block(1).mapped(wire, ColumnMap::SwitchDegree);
    let blocks = || vec![first.clone(), second.clone()];
    let statement = |blocks| CircuitChain::new(vec![standard(16), standard(8)], blocks);
    let chain = statement(blocks());
    assert_eq!(chain, statement(vec![block(0), second.clone()]));
    let wrong = [
        CircuitChain::new(
            vec![standard(16)],
            vec![first.clone(), block(0).mapped(wire, ColumnMap::Identity)],
        ),
        statement(vec![
            block(0),
            block(1).mapped(CircuitWire { from: 2, ..wire }, ColumnMap::SwitchDegree),
        ]),
        CircuitChain::new(vec![invariant(16), invariant(8)], blocks()),
    ];
    let m = Module::<BE>::new(16);
    let mut a = vec_znx_alloc_zeroed::<BE, Standard>(16, 1, 1);
    a.raw_mut().fill(7);
    let mut bindings = ChainBindings::alloc(&chain);
    bindings
        .write(&m, 0, 0, 8, &vec_znx_backend_ref::<BE, Standard>(&a), 0)
        .unwrap();
    // The local mapped feed is also a checkpoint. With a zero key both outputs are zero.
    let traces = [0, 1].map(|i| {
        let ByRing::Standard(c) = chain.circuit(i) else {
            unreachable!()
        };
        ByRing::Standard(Trace::alloc(&m, c, Rounding::Values))
    });
    let mapped = switch(&m, &a, 8, 1);
    let checkpoint = ((1, 0), ByRing::Standard((vec_znx_backend_ref::<BE, _>(&mapped), 0)));
    prove_chain::<Values>(&m, &traces, &bindings, Some(&checkpoint), &wrong).unwrap();
}

fn add_after_switch<B>(m: &Module<B>, input: &Column, private: &Column) -> Column
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalVecZnxImpl<Standard>,
{
    let mut noisy = private.clone();
    B::vec_znx_add_noise(
        m,
        8,
        8,
        &mut vec_znx_backend_mut::<B, _>(&mut noisy),
        0,
        Noise::CenteredBinomial { eta: 3 },
        &[7u8; 32].into(),
    );
    let mut out = switch(m, input, private.n(), private.size());
    B::vec_znx_add_assign(
        m,
        &mut vec_znx_backend_mut::<B, _>(&mut out),
        0,
        &vec_znx_backend_ref::<B, _>(&noisy),
        0,
    );
    out
}

/// Traces `add_after_switch` from a public input of degree `n_input` to a private operand of degree `n_private`,
/// checks that the run has `blocks` blocks, and proves it on values.
fn switched_sum(n_input: usize, n_private: usize, blocks: usize) {
    let t = Module::<Tracer>::new(16);
    let mut a = declare(&t, n_input, 1, CircuitOperandRole::Input, Holder::Public);
    let mut b = declare(
        &t,
        n_private,
        1,
        CircuitOperandRole::Plaintext,
        Holder::Private { k: 8, bound: None },
    );
    let output = add_after_switch(&t, &a, &b);
    let traced = t.end_chain(&[Output::vec_znx(&vec_znx_backend_ref::<Tracer, _>(&output), 8, 0..1)]);
    assert_eq!(traced.chain.blocks().len(), blocks);
    a.raw_mut().fill(17);
    b.raw_mut().fill(-9);
    let m = Module::<BE>::new(16);
    let out = add_after_switch(&m, &a, &b);
    let mut bindings = ChainBindings::alloc(&traced.chain);
    let operand = |role| traced.operands.iter().find(|op| op.role == role).unwrap().start;
    for (role, col) in [(CircuitOperandRole::Input, &a), (CircuitOperandRole::Output, &out)] {
        bind_column(
            &m,
            &traced,
            &mut bindings,
            operand(role),
            8,
            ByRing::Standard((vec_znx_backend_ref::<BE, _>(col), 0)),
        );
    }
    let private = traced.locations[operand(CircuitOperandRole::Plaintext)];
    let witness = (private, ByRing::Standard((vec_znx_backend_ref::<BE, _>(&b), 0)));
    check_chain(&m, &traced, &bindings, Some(&witness), &[], |m| {
        assert_eq!(add_after_switch(m, &a, &b).raw(), out.raw());
    });
}

/// A projection to a smaller degree is a map between blocks: the private and sampled operands of the second block
/// are fed there.
#[test]
fn private_and_sampled_operands_cross_a_block_boundary() {
    switched_sum(16, 8, 2);
}

/// An embedding in one ring is an inclusion its block states in place: the run is one block.
#[test]
fn an_embedding_stays_in_its_block() {
    switched_sum(8, 16, 1);
}

/// A map between blocks whose destination retains no column is refused: only an inclusion its block states in
/// place routes nothing.
#[test]
#[should_panic(expected = "missing mapped replay destination")]
fn a_map_between_blocks_names_its_destination() {
    let t = Module::<Tracer>::new(16);
    let a = declare(&t, 8, 2, CircuitOperandRole::Input, Holder::Public);
    let (ci, out) = map_run(&t, &a);
    let traced = t.end_chain(&[
        Output::vec_znx(&vec_znx_backend_ref::<Tracer, _>(&ci), 8, 0..1),
        Output::vec_znx(&vec_znx_backend_ref::<Tracer, _>(&out), 8, 0..1),
    ]);
    let m = Module::<BE>::new(16);
    traced.replay.allocate(&m, &traced.chain, Rounding::Values);
    let mut unnamed = traced.replay.clone();
    let destination = unnamed
        .plans
        .iter_mut()
        .flat_map(|plan| &mut plan.events)
        .find(|event| matches!(event.kind, ColumnEvent::MapOutput(_)) && event.value.is_some())
        .expect("the run maps a column between blocks");
    destination.value = None;
    unnamed.allocate(&m, &traced.chain, Rounding::Values);
}

/// `out = a * secret`, read and rounded at the radix width `base2k`.
fn secret_product<B>(m: &Module<B>, base2k: usize, out: &mut Column, a: &Column, secret: &Column)
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>
        + HalVecZnxImpl<Standard>
        + HalVecZnxDftImpl<Standard>
        + HalSvpImpl<Standard>,
{
    let (n, size) = (a.n(), a.size());
    let scalar = VecZnxAsScalarBackendRef::<B, Standard>::as_scalar_znx_backend_ref(secret, 0, 0);
    let mut prepared = m.svp_ppol_alloc::<Standard>(n, 1, PrepareHint::Reuse);
    B::svp_ppol_prepare(m, &mut prepared.to_backend_mut(), 0, &scalar, 0);
    let mut dft = m.vec_znx_dft_alloc::<Standard>(n, 1, size);
    let dft = &mut dft.to_backend_mut();
    B::vec_znx_dft_apply(m, 1, 0, dft, 0, &vec_znx_backend_ref::<B, _>(a), 0);
    B::svp_apply_dft_to_dft_assign(m, dft, 0, &prepared.to_backend_ref(), 0);
    let res = &mut vec_znx_backend_mut::<B, _>(out);
    let mut scratch: ScratchOwned<B> = ScratchOwned::alloc(B::vec_znx_idft_normalize_tmp_bytes(m, size, size));
    let scratch = &mut scratch.borrow();
    B::vec_znx_idft_normalize(m, res, base2k, size * base2k, 0, 0, dft, 0, base2k, None, None, scratch);
}

/// A secret key read at another radix width than its own before and after a map: each block states the read, since no
/// kernel reports the column to a replay.
#[test]
fn test_secret_read_on_both_sides_of_a_map() {
    fn run<B>(m: &Module<B>, a: &Column, secret: &Column) -> [Column; 3]
    where
        B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>
            + HalVecZnxImpl<Standard>
            + HalVecZnxDftImpl<Standard>
            + HalSvpImpl<Standard>,
    {
        let mut products = [2, 2].map(|size| vec_znx_alloc_zeroed::<B, Standard>(16, 1, size));
        secret_product(m, 8, &mut products[0], a, secret);
        let switched = switch(m, &products[0], 8, 2);
        secret_product(m, 8, &mut products[1], a, secret);
        let [first, second] = products;
        [first, switched, second]
    }
    let t = Module::<Tracer>::new(16);
    let mut a = declare(&t, 16, 2, CircuitOperandRole::Input, Holder::Public);
    let mut secret = vec_znx_alloc_zeroed::<Tracer, Standard>(16, 1, 1);
    let view = &mut vec_znx_backend_mut::<Tracer, _>(&mut secret);
    t.declare_vec_znx(CircuitOperandRole::Secret, Holder::Anchored, 12, view, 0..1);
    let outputs = run(&t, &a, &secret).map(|out| Output::vec_znx(&vec_znx_backend_ref::<Tracer, _>(&out), 8, 0..1));
    let traced = t.end_chain(&outputs);
    assert_eq!(traced.chain.blocks().len(), 2);

    let m = Module::<BE>::new(16);
    let mut source = m.source([9; 32]);
    a.raw_mut().iter_mut().for_each(|word| *word = source.next_i64() >> 56);
    let ternary = |(i, word): (usize, &mut i64)| *word = i as i64 % 3 - 1;
    secret.raw_mut().iter_mut().enumerate().for_each(ternary);
    let outputs = run(&m, &a, &secret);
    let mut bindings = ChainBindings::alloc(&traced.chain);
    let feed = |column| ByRing::Standard((vec_znx_backend_ref::<BE, _>(column), 0));
    let (mut witness, mut written) = (None, Vec::new());
    for operand in &traced.operands {
        let place = traced.locations[operand.start];
        match operand.role {
            CircuitOperandRole::Secret => witness = Some((place, feed(&secret))),
            CircuitOperandRole::Output => {
                bind_column(&m, &traced, &mut bindings, operand.start, 8, feed(&outputs[written.len()]));
                written.push(place);
            }
            _ if operand.start == 0 => bind_column(&m, &traced, &mut bindings, operand.start, 8, feed(&a)),
            _ => {}
        }
    }
    let traces = check_chain_as::<Values>(&m, &traced, &bindings, witness.as_ref(), &[], |m| {
        run(m, &a, &secret);
    });
    assert_eq!(written.len(), outputs.len());
    for place in written {
        change_binding(&m, &mut bindings, place, |words| words[0] ^= 1);
        let verdict = prove_chain::<Values>(&m, &traces, &bindings, witness.as_ref(), &[]);
        assert_eq!(verdict, Err(VHEError::Rejected));
        change_binding(&m, &mut bindings, place, |words| words[0] ^= 1);
    }
}

/// One bit holds `{-1, 0}`: a product refuses to read a secret key of another radix width there, and writes nothing.
#[test]
fn test_secret_read_at_one_bit_refusal() {
    for (own, base2k, refused) in [(8, 1, true), (2, 1, true), (1, 1, false), (1, 8, false), (8, 2, false)] {
        let t = Module::<Tracer>::new(16);
        let mut columns = [2, 1].map(|size| vec_znx_alloc_zeroed::<Tracer, Standard>(16, 1, size));
        for (column, (role, holder, base2k)) in columns.iter_mut().zip([
            (CircuitOperandRole::Input, Holder::Public, base2k),
            (CircuitOperandRole::Secret, Holder::Anchored, own),
        ]) {
            t.declare_vec_znx(role, holder, base2k, &mut vec_znx_backend_mut::<Tracer, _>(column), 0..1);
        }
        let [a, secret] = &columns;
        let mut out = vec_znx_alloc_zeroed::<Tracer, Standard>(16, 1, 2);
        out.raw_mut().fill(7);
        if refused {
            let message = "a product reads a secret key of another radix width at one bit, which has no limb for 1";
            assert_eq!(refusal(|| secret_product(&t, base2k, &mut out, a, secret)), message, "{own}");
            assert!(out.raw().iter().all(|&word| word == 7), "a refused product writes nothing");
        } else {
            secret_product(&t, base2k, &mut out, a, secret);
        }
    }
}
