use super::*;
use poulpy_hal::{
    api::{VecZnxCIEmbed, VecZnxCITrace, VecZnxSwitchRing},
    layouts::{VecZnxOwned, vec_znx_alloc_zeroed},
};
use poulpy_vhe::capture::ColumnMap;
use poulpy_vhe::{CircuitFactor, CircuitNode, CircuitOutput, CircuitTerm, CircuitValue, CircuitValueKind, CircuitValueLayout};

type Column<R = Standard> = VecZnxOwned<i64, R>;

fn declare(tracer: &Module<Tracer>, n: usize, size: usize, role: CircuitOperandRole, holder: Holder) -> Column {
    let mut col = vec_znx_alloc_zeroed::<Tracer, Standard>(n, 1, size);
    declare_vec_znx(tracer, role, holder, 8, &mut vec_znx_backend_mut::<Tracer, _>(&mut col), 0..1);
    col
}

fn switch<B, R>(m: &Module<B>, a: &Column<R>, n: usize, size: usize) -> Column<R>
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalVecZnxImpl<R>,
    R: poulpy_hal::layouts::Ring,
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
    let traced = tracer::end_chain(
        &t,
        &[
            output_vec_znx(&vec_znx_backend_ref::<Tracer, _>(&ci), 8, 0..1),
            output_vec_znx(&vec_znx_backend_ref::<Tracer, _>(&out), 8, 0..1),
        ],
    );
    // The first switch embeds `a`, which its block includes in place: the maps between blocks are the other three.
    assert_eq!(traced.chain.blocks().len(), 4);
    let mut blocks = traced.chain.blocks().to_vec();
    blocks[1] = CircuitChainBlock::new(blocks[1].circuit, vec![]);
    let unlinked = MixedChain::new(traced.chain.circuits().to_vec(), blocks);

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
    let actual = poulpy_vhe::capture::replay_chain(&m, &mut traces, &traced.replay, |m| map_run(m, &a));
    assert_eq!((actual.0.raw(), actual.1.raw()), (ci.raw(), out.raw()));
    prove_mixed::<Values>(&m, &traces, &bindings, None, &[unlinked]).unwrap();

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
            if let poulpy_vhe::capture::ColumnEvent::MapOutput(map) = event.kind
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

#[test]
fn external_input_map_and_ring_are_bound() {
    use CircuitOperandRole::{Input, Key, Output};
    use poulpy_vhe::{CircuitOperand, CircuitWire};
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
    let statement = |blocks| MixedChain::new(vec![standard(16), standard(8)], blocks);
    let chain = statement(blocks());
    assert_eq!(chain, statement(vec![block(0), second.clone()]));
    let wrong = [
        MixedChain::new(
            vec![standard(16)],
            vec![first.clone(), block(0).mapped(wire, ColumnMap::Identity)],
        ),
        statement(vec![
            block(0),
            block(1).mapped(CircuitWire { from: 2, ..wire }, ColumnMap::SwitchDegree),
        ]),
        MixedChain::new(vec![invariant(16), invariant(8)], blocks()),
    ];
    let m = Module::<BE>::new(16);
    let mut a = vec_znx_alloc_zeroed::<BE, Standard>(16, 1, 1);
    a.raw_mut().fill(7);
    let mut bindings = ChainBindings::alloc(&chain);
    bindings
        .write(&m, 0, 0, 8, ByRing::Standard((vec_znx_backend_ref::<BE, _>(&a), 0)))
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
    prove_mixed::<Values>(&m, &traces, &bindings, Some(&checkpoint), &wrong).unwrap();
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
        poulpy_hal::sampling::Noise::CenteredBinomial { eta: 3 },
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
    let traced = tracer::end_chain(&t, &[output_vec_znx(&vec_znx_backend_ref::<Tracer, _>(&output), 8, 0..1)]);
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
    let traced = tracer::end_chain(
        &t,
        &[
            output_vec_znx(&vec_znx_backend_ref::<Tracer, _>(&ci), 8, 0..1),
            output_vec_znx(&vec_znx_backend_ref::<Tracer, _>(&out), 8, 0..1),
        ],
    );
    let m = Module::<BE>::new(16);
    traced.replay.allocate(&m, &traced.chain, Rounding::Values);
    let mut unnamed = traced.replay.clone();
    let destination = unnamed
        .plans
        .iter_mut()
        .flat_map(|plan| &mut plan.events)
        .find(|event| matches!(event.kind, poulpy_vhe::capture::ColumnEvent::MapOutput(_)) && event.value.is_some())
        .expect("the run maps a column between blocks");
    destination.value = None;
    unnamed.allocate(&m, &traced.chain, Rounding::Values);
}
