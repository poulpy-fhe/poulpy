//! Replay schedules and trace reuse on a numeric backend.
//!
//! The larger module has degree `params.size` and the smaller module half that degree, and both draw under the PRNG
//! `P`. Use a power of two at least twice the backend minimum and a radix width in `8..=62`.

use std::mem::swap;

use super::{
    assert_refusal,
    fixtures::{node, operand, term, value},
    poisoned_scratch, refusal,
    retag::capturing_big_ref,
};
use crate::{
    ByRing, ChainBindings, ChainCheckpoints, Circuit, CircuitChain, CircuitChainBlock, CircuitFactor, CircuitOperandRole as Role,
    CircuitOutput, CircuitValueKind as Kind, CircuitWire, Digest, ProofArena, ProverBackend, ProverCircuitPrepared,
    ProverSession, RingFeed, Rounding, Trace, VHEError,
    capture::{
        BlockTrace, Capturing, ChainReplayPlan, ColumnEvent, ColumnMap, ReplayEvent, ReplayPlan, RoundingShape, Tap, TapWitness,
        report, report_constant,
    },
    oep::assert_derive_operands,
};
use poulpy_hal::{
    layouts::{
        Backend, ConjugateInvariant, DataView, DataViewMut, EncodedRole, MAX_RING_DEGREE, Module, Ring, Standard, VecZnx,
        VecZnxBackendMut, VecZnxBackendRef, VecZnxBigOwned, VecZnxBigToBackendRef, VecZnxShape, vec_znx_alloc_zeroed,
        vec_znx_backend_mut, vec_znx_backend_ref,
    },
    oep::{HalModuleImpl, HalSamplingImpl, HalVecZnxBigImpl, HalVecZnxDftImpl, HalVecZnxImpl},
    prng::{PRNG, PRNGId},
    sampling::{Distribution, Noise},
    test_suite::TestParams,
};

fn events_at(n: usize) -> impl Fn(ColumnEvent, Option<usize>, Option<usize>) -> ReplayEvent {
    move |kind, value, product| ReplayEvent {
        kind,
        ring: Standard::WIRE_TAG,
        n,
        size: 1,
        value,
        product,
    }
}

/// Replay of a chain on modules drawing under `P`: a refill replaces the live columns, a repeated constant is
/// reported once per run, and checkpoints keep the feeds after the traces drop and prevent a refill while they hold
/// the saved columns, a product named by value and by index included. A rounding refused or completed by a fused
/// producer consumes its event once. The chain plan refuses, before the first write and leaving the cursors and
/// retained columns as they were: shared or incomplete declarations, a view past its buffer or short of a limb, a
/// block position or allocation of another chain, incomplete manual lists, a degree outside the module, a sampled
/// value of another PRNG, and map endpoints, routes and destinations of another chain.
pub fn test_replay_refill<B, P: PRNG>(params: &TestParams)
where
    B: Backend<ZnxWord = i64>
        + HalModuleImpl
        + HalVecZnxImpl
        + HalVecZnxDftImpl
        + HalVecZnxImpl<ConjugateInvariant>
        + HalVecZnxDftImpl<ConjugateInvariant>
        + HalSamplingImpl<P>
        + 'static,
{
    let (n, base2k) = (params.size / 2, params.base2k);
    let event = events_at(n);
    let module = Module::<B>::with_prng::<P>(n as u64);
    let kind = ColumnEvent::Private { base2k, k: base2k };
    let private = value(n, base2k, 1, Kind::Private { k: base2k, bound: None });
    let public = value(n, base2k, 1, Kind::Public);
    let source = Circuit::<Standard>::new(
        vec![private, private, public, public],
        vec![
            operand(Role::Plaintext, 0, 2),
            operand(Role::Constant, 2, 1),
            operand(Role::Output, 3, 1),
        ],
        vec![node(vec![term(1, 0, &[(0, 1)])], 0, CircuitOutput::Limbs(3))],
    );
    let dest = Circuit::<Standard>::new(
        vec![public, public],
        vec![operand(Role::Input, 0, 1), operand(Role::Constant, 1, 1)],
        vec![],
    );
    let blocks = vec![
        CircuitChainBlock::in_order(0, &source, vec![]),
        CircuitChainBlock::in_order(
            1,
            &dest,
            vec![CircuitWire {
                block: 0,
                from: 3,
                to: 0,
            }],
        ),
    ];
    let chain = CircuitChain::new(vec![ByRing::Standard(source), ByRing::Standard(dest)], blocks);
    let constant = ColumnEvent::Encoded {
        role: EncodedRole::Constant,
        base2k,
    };
    let plan = ChainReplayPlan {
        plans: vec![
            ReplayPlan {
                events: vec![
                    event(kind, Some(0), None),
                    event(kind, Some(1), None),
                    event(constant, Some(2), None),
                ],
                copies: vec![(3, 0)],
            },
            ReplayPlan::default(),
        ],
        order: vec![0; 3],
    };
    // Both blocks name one shared constant, which only one declaration may bind.
    let mut shared = plan.clone();
    shared.plans[1].events.push(event(constant, Some(1), None));
    shared.order.push(1);
    assert_refusal("invalid chain replay declarations", || {
        shared.allocate(&module, &chain, Rounding::Values)
    });
    let partial = ChainReplayPlan {
        plans: vec![plan.plans[0].clone()],
        order: plan.order.clone(),
    };
    assert_refusal("wrong replay block count", || {
        partial.allocate(&module, &chain, Rounding::Values)
    });
    let mut expected = plan.allocate(&module, &chain, Rounding::Values);
    assert!(!plan.is_complete(&chain, &expected));
    let columns = [5i64, 7, 11].map(|word| {
        let mut col = vec_znx_alloc_zeroed::<B, Standard>(n, 1, 1);
        B::copy_from_host(col.data_mut(), &word.to_ne_bytes().repeat(n));
        col
    });
    let check = |source: RingFeed<'_, B>, word: i64| {
        let ByRing::Standard((col, 0)) = source else {
            panic!("expected a Standard column")
        };
        let mut bytes = vec![0; n * 8];
        B::copy_view_to_host(col.data(), &mut bytes);
        assert_eq!(bytes.as_slice(), word.to_ne_bytes().repeat(n));
    };
    // A refused order or an incomplete call must leave the cursors reusable.
    let mut bindings = ChainBindings::alloc(&chain);
    let mut bad = plan.clone();
    bad.order.push(1);
    assert_eq!(
        bindings.write_encodings(&module, &bad, |_, _| panic!("invalid order reached encoder")),
        Err(VHEError::Circuit)
    );
    assert_eq!(bindings.write_encodings(&module, &plan, |_, _| ()), Err(VHEError::Circuit));
    for (col, word) in columns.iter().zip([5, 7]) {
        bindings
            .write_encodings(&module, &plan, |_, next| {
                let expected = Some(plan.plans[0].events[2]);
                assert_eq!((next(), next()), (expected, expected));
                report::<B, Standard, _>(|tap| {
                    tap.column(&module, constant, &vec_znx_backend_ref::<B, _>(col), 0);
                })
                .unwrap();
                assert!(next().is_none());
            })
            .unwrap();
        check(bindings.feed(0, 2).unwrap(), word);
        check(bindings.feed(1, 1).unwrap(), word);
    }
    let run = |index: usize| {
        for col in [&columns[index], &columns[2]] {
            report::<B, Standard, _>(|tap| {
                tap.column(&module, kind, &vec_znx_backend_ref::<B, _>(col), 0);
            })
            .unwrap();
        }
        for _ in 0..2 {
            report_constant::<B, Standard>(&module, base2k, &vec![1; n]);
        }
    };
    let fallback = |block, value| {
        assert_eq!((block, value), (0, 2));
        &columns[2]
    };
    let endpoints = [(0, 0), (0, 1), (0, 3), (1, 0), (1, 1)];
    for (index, first) in [5i64, 7].into_iter().enumerate() {
        plan.run(&module, &mut expected, |_| run(index));
        assert!(plan.is_complete(&chain, &expected));
        assert!(!bad.is_complete(&chain, &expected));
        assert!(!partial.is_complete(&chain, &expected[..1]));
        let ByRing::Standard(trace) = &mut expected[0] else {
            unreachable!()
        };
        // Alternate the fallback workspace just as differently padded products do.
        for size in [2, 3, 2] {
            assert_eq!(trace.spare_sum(&module, n, size).size(), size);
        }
        for (i, word) in [first, 11].into_iter().enumerate() {
            check(ByRing::Standard((trace.saved(i).unwrap(), 0)), word);
        }
        let checkpoints = chain.checkpoints(&expected);
        {
            let read = |b, v| Some(ByRing::Standard((vec_znx_backend_ref::<B, _>(fallback(b, v)), 0)));
            let borrowed = chain.resolve_feeds(&expected, &read);
            for ((block, value), word) in endpoints.into_iter().zip([first, 11, first, first, 11]) {
                check(borrowed(block, value).unwrap(), word);
            }
        }
        assert_refusal("drop the chain checkpoints before capturing into the trace again", || {
            plan.run(&module, &mut expected, |_| run(1 - index));
        });
        assert!(plan.is_complete(&chain, &expected));
        check(checkpoints.feed(1, 0, &|_, _| None).unwrap(), first);
    }
    let mut other = plan.allocate(&module, &chain, Rounding::Values);
    plan.run(&module, &mut other, |_| run(0));
    swap(&mut expected[1], &mut other[1]);
    assert!(!plan.is_complete(&chain, &expected));
    swap(&mut expected[1], &mut other[1]);
    expected.swap(0, 1);
    assert!(!plan.is_complete(&chain, &expected));
    expected.swap(0, 1);
    assert!(plan.is_complete(&chain, &expected));
    let checkpoints: ChainCheckpoints<B> = chain.checkpoints(&expected);
    assert_refusal("a circuit chain has no such block", || checkpoints.feed(2, 0, &|_, _| None));
    drop(expected);
    let read = |b, v| Some(ByRing::Standard((vec_znx_backend_ref::<B, _>(fallback(b, v)), 0)));
    for ((block, value), word) in endpoints.into_iter().zip([7, 11, 7, 7, 11]) {
        check(checkpoints.feed(block, value, &read).unwrap(), word);
    }

    // A replay can name one internal product by both value and product index. A checkpoint
    // must keep that same column alive and exclude mutation through either access path.
    let product = Circuit::<Standard>::new(
        vec![public, value(n, base2k, 1, Kind::Internal)],
        vec![operand(Role::Input, 0, 1)],
        vec![node(vec![term(1, 0, &[(0, 1); 2])], base2k, CircuitOutput::Value(1))],
    );
    let chain = CircuitChain::new(vec![ByRing::Standard(product)], vec![CircuitChainBlock::new(0, vec![])]);
    let shape = RoundingShape {
        n,
        res_size: 1,
        res_k: base2k,
        res_offset: 0,
        res_base2k: base2k,
        a_base2k: base2k,
        a_size: 2,
        idft: false,
    };
    let plan = ChainReplayPlan {
        order: vec![0],
        plans: vec![ReplayPlan {
            events: vec![event(ColumnEvent::Round(shape), Some(1), Some(0))],
            copies: vec![],
        }],
    };
    // A rounding refused into a column out of range writes nothing, and its retry is replayed as a first call.
    let wide = VecZnxBigOwned::<B, Standard>::from_data(B::alloc_zeroed_bytes(B::vec_znx_big_bytes_of(n, 1, 2)), n, 1, 2);
    let budget = <B as HalVecZnxBigImpl<Standard>>::vec_znx_big_normalize_tmp_bytes(&module);
    for kept in [Rounding::Sum, Rounding::Carry, Rounding::Values] {
        let mut traces = plan.allocate(&module, &chain, kept);
        plan.run(&module, &mut traces, |marker| {
            for res_col in [1, 0] {
                let mut out = vec_znx_alloc_zeroed::<B, Standard>(n, 1, 1);
                B::copy_from_host(out.data_mut(), &5i64.to_ne_bytes().repeat(n));
                let refused = refusal(|| {
                    Capturing::<B>::vec_znx_big_normalize(
                        marker,
                        &mut vec_znx_backend_mut::<B, Standard>(&mut out),
                        base2k,
                        base2k,
                        0,
                        res_col,
                        &capturing_big_ref(&wide.to_backend_ref()),
                        base2k,
                        0,
                        None,
                        &mut poisoned_scratch::<B>(budget).arena().into_backend::<Capturing<B>>(),
                    )
                });
                assert_eq!(refused.is_some(), res_col == 1, "a rounding into a column out of range");
                check(
                    ByRing::Standard((vec_znx_backend_ref::<B, _>(&out), 0)),
                    if res_col == 1 { 5 } else { 0 },
                );
            }
        });
    }
    // A fused producer may complete its request directly. Both paths check the output and consume one event.
    let complete = |direct: bool| {
        report::<B, Standard, _>(|tap| {
            drop(tap.witness(&module, &shape));
            let out = vec_znx_backend_ref::<B, _>(&columns[if direct { 0 } else { 1 }]);
            if direct {
                tap.rounded(&module, &out, 0);
            } else {
                tap.column(&module, ColumnEvent::Round(shape), &out, 0);
            }
        })
        .unwrap();
    };
    let ByRing::Standard(circuit) = chain.circuit(0) else {
        unreachable!()
    };
    let mut legacy = Trace::alloc(&module, circuit, Rounding::Values);
    let mut planned = Trace::alloc_for_replay(&module, circuit, Rounding::Values, &plan.plans[0]);
    for (direct, expected) in [(true, 5), (false, 7)] {
        legacy.run(&module, &[Some(0)], |_| complete(direct));
        planned.run_plan(&module, &plan.plans[0], |_| complete(direct));
        for trace in [&legacy, &planned] {
            check(ByRing::Standard((trace.output(0).unwrap(), 0)), expected);
        }
    }
    for kept in [Rounding::Values, Rounding::Carry] {
        let mut traces = plan.allocate(&module, &chain, kept);
        plan.run(&module, &mut traces, |_| complete(true));
        let ByRing::Standard(t) = &mut traces[0] else { unreachable!() };
        check(ByRing::Standard((t.saved(1).unwrap(), 0)), 5);
        B::copy_host_to_view(t.output_mut(0).unwrap().data_mut(), &7i64.to_ne_bytes().repeat(n));
        check(ByRing::Standard((t.saved(1).unwrap(), 0)), 7);
        B::copy_host_to_view(t.saved_mut(1).unwrap().data_mut(), &11i64.to_ne_bytes().repeat(n));
        check(ByRing::Standard((t.output(0).unwrap(), 0)), 11);
        let held = chain.checkpoints(&traces);
        let ByRing::Standard(t) = &mut traces[0] else { unreachable!() };
        assert_refusal("drop the chain checkpoints before capturing into the trace again", || {
            let _ = t.output_mut(0);
        });
        drop(traces);
        check(held.feed(0, 1, &|_, _| None).unwrap(), 11);
    }

    let c = Circuit::<Standard>::new(
        vec![value(n, base2k, 1, Kind::Public); 2],
        vec![operand(Role::Input, 0, 1), operand(Role::Key, 1, 1)],
        vec![],
    );
    let blocks = [
        CircuitChainBlock::in_order(0, &c, vec![]),
        CircuitChainBlock::new(
            0,
            vec![CircuitWire {
                block: 0,
                from: 0,
                to: 0,
            }],
        )
        .with_keys(vec![0]),
    ];
    let chain = CircuitChain::new(vec![ByRing::Standard(c.clone())], blocks.to_vec());
    let traces = [0, 1].map(|_| ByRing::Standard(Trace::alloc(&module, &c, Rounding::Values)));
    let mut bindings = ChainBindings::alloc(&chain);
    let feed = |i, col| ByRing::Standard((vec_znx_backend_ref::<B, _>(&columns[i]), col));
    let read = |b, v| Some(feed(if b == 0 { v } else { 2 }, 0));
    let wide = vec_znx_alloc_zeroed::<B, Standard>(n, 1, 2);
    let ci = vec_znx_alloc_zeroed::<B, ConjugateInvariant>(n, 1, 1);
    let canonical = chain.resolve_feeds(&traces, &read);
    check(canonical(1, 0).unwrap(), 5);
    check(canonical(1, 1).unwrap(), 7);
    assert_refusal("a circuit chain has no such block", || canonical(2, 0));

    let column = |i: usize| vec_znx_backend_ref::<B, Standard>(&columns[i]);
    bindings.write(&module, 0, 0, base2k, &column(0), 0).unwrap();
    let past = column(1).with_shape(VecZnxShape::new(n, 1, 2).window_limbs(1, 1, 1));
    for (radix, source, col) in [
        (base2k - 1, column(1), 0),
        (base2k, column(1), 1),
        (base2k, past, 0),
        (base2k, vec_znx_backend_ref::<B, _>(&wide), 0),
    ] {
        assert_eq!(bindings.write(&module, 0, 0, radix, &source, col), Err(VHEError::Circuit));
        check(bindings.feed(0, 0).unwrap(), 5);
    }
    let ci = vec_znx_backend_ref::<B, ConjugateInvariant>(&ci);
    assert_eq!(bindings.write(&module, 0, 0, base2k, &ci, 0), Err(VHEError::Circuit));
    check(bindings.feed(0, 0).unwrap(), 5);
    assert!(bindings.feed(0, 0).unwrap().typed::<ConjugateInvariant>().is_none());
    assert!(bindings.feed(0, 0).unwrap().typed::<Standard>().is_some());

    // A view whose second limb is missing must leave even the first limb untouched.
    let c = Circuit::<Standard>::new(
        vec![value(n, base2k, 2, Kind::Public)],
        vec![operand(Role::Input, 0, 1)],
        vec![],
    );
    let block = CircuitChainBlock::in_order(0, &c, vec![]);
    let chain = CircuitChain::new(vec![ByRing::Standard(c)], vec![block]);
    let mut bindings = ChainBindings::alloc(&chain);
    bindings
        .write(&module, 0, 0, base2k, &vec_znx_backend_ref::<B, Standard>(&wide), 0)
        .unwrap();
    for shape in [VecZnxShape::new(n, 1, 2), VecZnxShape::new(n, usize::MAX, 2)] {
        let short = vec_znx_backend_ref::<B, _>(&columns[1]).with_shape(shape);
        assert_eq!(bindings.write(&module, 0, 0, base2k, &short, 0), Err(VHEError::Circuit));
        let ByRing::Standard((stored, 0)) = bindings.feed(0, 0).unwrap() else {
            unreachable!()
        };
        let mut bytes = vec![0xff; n * 16];
        B::copy_view_to_host(stored.data(), &mut bytes);
        assert_eq!(bytes, vec![0; n * 16]);
    }

    // A malformed report must also preserve the entire previously retained column.
    let c = Circuit::<Standard>::new(
        vec![value(n, base2k, 2, Kind::Private { k: base2k, bound: None })],
        vec![operand(Role::Plaintext, 0, 1)],
        vec![],
    );
    let plan = ReplayPlan {
        events: vec![ReplayEvent {
            size: 2,
            ..event(kind, Some(0), None)
        }],
        copies: vec![],
    };
    let mut trace = Trace::alloc_for_replay(&module, &c, Rounding::Values, &plan);
    let short = vec_znx_backend_ref::<B, _>(&columns[1]).with_shape(VecZnxShape::new(n, 1, 2));
    assert_refusal("column exceeds the backing buffer", || {
        trace.run_plan(&module, &plan, |_| {
            report::<B, Standard, _>(|tap| tap.column(&module, kind, &short, 0)).unwrap();
        });
    });
    let mut bytes = vec![0xff; n * 16];
    B::copy_view_to_host(trace.saved(0).unwrap().data(), &mut bytes);
    assert_eq!(bytes, vec![0; n * 16]);

    // Repeated circuits share all layout metadata. Only the replay route distinguishes their positions.
    let c = Circuit::<Standard>::new(vec![private], vec![operand(Role::Plaintext, 0, 1)], vec![]);
    let block = CircuitChainBlock::in_order(0, &c, vec![]);
    let chain = CircuitChain::new(vec![ByRing::Standard(c.clone())], vec![block.clone(), block.clone()]);
    let local = ReplayPlan {
        events: vec![event(kind, Some(0), None)],
        copies: vec![],
    };
    let plan = ChainReplayPlan {
        plans: vec![local.clone(); 2],
        order: vec![0, 1],
    };
    let mut traces = plan.allocate(&module, &chain, Rounding::Values);
    traces.swap(0, 1);
    let position = "wrong replay block position";
    assert_refusal(position, || chain.checkpoints(&traces));
    assert_refusal(position, || {
        let _ = chain.resolve_feeds(&traces, &|_, _| None);
    });
    let ByRing::Standard(first) = &mut traces[0] else {
        unreachable!()
    };
    first.progress.remaining = 1;
    let mut ran = false;
    assert_refusal(position, || plan.run(&module, &mut traces, |_| ran = true));
    // A part of one allocation is refused even when each trace keeps its own position.
    let part = ChainReplayPlan {
        plans: vec![local.clone()],
        order: vec![0],
    };
    assert_refusal(position, || part.run(&module, &mut traces[1..], |_| ran = true));
    let ByRing::Standard(first) = &traces[0] else { unreachable!() };
    assert_eq!(first.progress.remaining, 1);
    assert!(!ran);

    // Manual values belong to a specific block. The ordinary allocator still requires complete coverage.
    let manual = Circuit::<Standard>::new(
        vec![
            public,
            value(n, base2k, 1, Kind::Internal),
            value(n, base2k, 1, Kind::Internal),
        ],
        vec![operand(Role::Input, 0, 1)],
        vec![
            node(vec![term(1, 0, &[(0, 1)])], 0, CircuitOutput::Limbs(1)),
            node(vec![term(1, 1, &[(1, 1); 2])], base2k, CircuitOutput::Value(2)),
        ],
    );
    let mixed = CircuitChain::new(
        vec![ByRing::Standard(c.clone()), ByRing::Standard(manual.clone())],
        vec![block.clone(), CircuitChainBlock::in_order(1, &manual, vec![])],
    );
    let shape = RoundingShape {
        n,
        res_size: 1,
        res_k: base2k,
        res_offset: 1,
        res_base2k: base2k,
        a_base2k: base2k,
        a_size: 2,
        idft: false,
    };
    let schedule = ChainReplayPlan {
        plans: vec![
            ReplayPlan::default(),
            ReplayPlan {
                events: vec![event(ColumnEvent::Round(shape), None, Some(0))],
                copies: vec![],
            },
        ],
        order: vec![1],
    };
    assert_refusal("replay omits an internal witness", || {
        schedule.allocate(&module, &mixed, Rounding::Sum)
    });
    for (lists, error) in [
        (&[&[1usize][..]][..], "wrong manual replay block count"),
        (&[&[1][..], &[]], "invalid manual replay value"),
        (&[&[][..], &[]], "replay omits an internal witness"),
    ] {
        assert_refusal(error, || schedule.allocate_with_manual(&module, &mixed, Rounding::Sum, lists));
    }
    let mut traces = schedule.allocate_with_manual(&module, &mixed, Rounding::Sum, &[&[], &[1]]);
    schedule.run(&module, &mut traces, |_| {
        report::<B, Standard, _>(|tap| {
            assert!(matches!(tap.witness(&module, &shape), Some(TapWitness::Sum(..))));
            tap.column(
                &module,
                ColumnEvent::Round(shape),
                &vec_znx_backend_ref::<B, _>(&columns[0]),
                0,
            );
        })
        .unwrap();
    });
    let ByRing::Standard(second) = &traces[1] else {
        unreachable!()
    };
    assert_eq!(second.sum_offset(0), 1);
    assert!(second.saved(1).is_none());

    // A late block can require a larger module even when only a temporary column has that degree.
    let large = Module::<B>::with_prng::<P>((2 * n) as u64);
    let temporary = ReplayPlan {
        events: vec![
            event(ColumnEvent::MapInput(ColumnMap::SwitchDegree), None, None),
            ReplayEvent {
                n: 2 * n,
                ..event(ColumnEvent::MapOutput(ColumnMap::SwitchDegree), None, None)
            },
        ],
        copies: vec![],
    };
    let mut ran = false;
    let mut t = Trace::alloc_for_replay(&large, &c, Rounding::Values, &temporary);
    assert_refusal("capture degree outside module", || {
        t.run_plan(&module, &temporary, |_| ran = true)
    });
    let schedule = ChainReplayPlan {
        plans: vec![local.clone(), temporary],
        order: vec![0, 1, 1],
    };
    let mut traces = schedule.allocate(&large, &chain, Rounding::Values);
    let ByRing::Standard(first) = &mut traces[0] else {
        unreachable!()
    };
    first.progress.remaining = 1;
    assert_refusal("capture degree outside module", || {
        schedule.run(&module, &mut traces, |_| ran = true)
    });
    let ByRing::Standard(first) = &traces[0] else { unreachable!() };
    assert_eq!(first.progress.remaining, 1);
    assert!(!ran);

    // The maximum event degree alone misses a small IDFT in a later block. A coefficient window of
    // the same width remains valid, and an untracked rounding still completes its witness request.
    if B::MIN_DEGREE > 1 {
        let small = B::MIN_DEGREE / 2;
        let round = RoundingShape {
            n: small,
            res_offset: 0,
            idft: true,
            ..shape
        };
        let mut temporary = ReplayPlan {
            events: vec![events_at(small)(ColumnEvent::Round(round), None, None)],
            copies: vec![],
        };
        let mut trace = Trace::alloc_for_replay(&module, &c, Rounding::Values, &temporary);
        assert_refusal("capture degree outside module", || {
            trace.run_plan(&module, &temporary, |_| ran = true)
        });
        let schedule = ChainReplayPlan {
            plans: vec![local.clone(), temporary.clone()],
            order: vec![0, 1],
        };
        let mut traces = schedule.allocate(&module, &chain, Rounding::Values);
        let ByRing::Standard(first) = &mut traces[0] else {
            unreachable!()
        };
        first.progress.remaining = 1;
        assert_refusal("capture degree outside module", || {
            schedule.run(&module, &mut traces, |_| ran = true)
        });
        let ByRing::Standard(first) = &traces[0] else { unreachable!() };
        assert_eq!(first.progress.remaining, 1);
        assert!(!ran);

        let window = RoundingShape { idft: false, ..round };
        temporary.events[0].kind = ColumnEvent::Round(window);
        let mut trace = Trace::alloc_for_replay(&module, &c, Rounding::Values, &temporary);
        trace.run_plan(&module, &temporary, |_| {
            report::<B, Standard, _>(|tap| {
                assert!(tap.witness(&module, &window).is_none());
                tap.rounded(&module, &vec_znx_backend_ref::<B, _>(&columns[0]).window_coeffs(0, small), 0);
            })
            .unwrap()
        });
    }

    let input = Circuit::new(
        vec![value(2 * n, base2k, 1, Kind::Public)],
        vec![operand(Role::Plaintext, 0, 1)],
        vec![],
    );
    let big = CircuitChain::new(vec![ByRing::Standard(input)], vec![CircuitChainBlock::new(0, vec![])]);
    let mut bindings = ChainBindings::alloc(&big);
    let mut column = vec_znx_alloc_zeroed::<B, Standard>(2 * n, 1, 1);
    let initial = 5i64.to_ne_bytes().repeat(2 * n);
    B::copy_from_host(column.data_mut(), &initial);
    bindings
        .write(&large, 0, 0, base2k, &vec_znx_backend_ref::<B, Standard>(&column), 0)
        .unwrap();
    let plaintext = ColumnEvent::Encoded {
        role: EncodedRole::Plaintext,
        base2k,
    };
    let oversized = ChainReplayPlan {
        order: vec![0],
        plans: vec![ReplayPlan {
            events: vec![ReplayEvent {
                n: 2 * n,
                ..event(plaintext, Some(0), None)
            }],
            copies: vec![],
        }],
    };
    assert_eq!(
        bindings.write_encodings(&module, &oversized, |_, _| panic!("unsupported degree reached encoder")),
        Err(VHEError::Circuit)
    );
    B::copy_from_host(column.data_mut(), &7i64.to_ne_bytes().repeat(2 * n));
    let source = vec_znx_backend_ref::<B, Standard>(&column);
    assert_eq!(bindings.write(&module, 0, 0, base2k, &source, 0), Err(VHEError::Circuit));
    let ByRing::Standard((stored, _)) = bindings.feed(0, 0).unwrap() else {
        unreachable!()
    };
    let mut bytes = vec![0xff; n * 16];
    B::copy_view_to_host(stored.data(), &mut bytes);
    assert_eq!(bytes.as_slice(), initial);

    // A different generator is a schedule error even when the draw has the expected shape.
    let other = match P::ID {
        PRNGId::ChaCha8 => PRNGId::Poseidon2,
        PRNGId::Poseidon2 => PRNGId::ChaCha8,
    };
    let sample = value(
        n,
        base2k,
        1,
        Kind::Sampled {
            prng: other,
            eta: 3,
            k: base2k,
        },
    );
    let draw = Circuit::<Standard>::new(vec![sample], vec![operand(Role::Noise, 0, 1)], vec![]);
    let sampled = ReplayPlan {
        events: vec![event(
            ColumnEvent::Sample {
                base2k,
                k: base2k,
                eta: 3,
            },
            Some(0),
            None,
        )],
        copies: vec![],
    };
    let mut ran = false;
    let prng = "a sampled value is not drawn under the PRNG of the module";
    let mut trace = Trace::alloc_for_replay(&module, &draw, Rounding::Values, &sampled);
    assert_refusal(prng, || trace.run_plan(&module, &sampled, |_| ran = true));
    let mut scheduled = Trace::alloc(&module, &draw, Rounding::Values);
    assert_refusal(prng, || scheduled.run(&module, &[], |_| ran = true));
    let last = CircuitChainBlock::in_order(1, &draw, vec![]);
    let chain = CircuitChain::new(vec![ByRing::Standard(c), ByRing::Standard(draw)], vec![block, last]);
    let plan = ChainReplayPlan {
        plans: vec![local, sampled],
        order: vec![0, 1],
    };
    let mut traces = plan.allocate(&module, &chain, Rounding::Values);
    // Mark the first trace so an early reset is observable even if the closure never runs.
    let ByRing::Standard(first) = &mut traces[0] else {
        unreachable!()
    };
    first.progress.remaining = 1;
    assert_refusal(prng, || plan.run(&module, &mut traces, |_| ran = true));
    let ByRing::Standard(first) = &traces[0] else { unreachable!() };
    assert_eq!(first.progress.remaining, 1);
    assert!(!ran);

    // The same interleaving can serve two different map orders. A swapped destination
    // and its local plan agree with each other, but no longer with the source.
    let circuit = |degrees: [usize; 2]| {
        Circuit::<Standard>::new(
            degrees.map(|n| value(n, base2k, 1, Kind::Public)).to_vec(),
            vec![operand(Role::Input, 0, 1), operand(Role::Input, 1, 1)],
            vec![],
        )
    };
    let (src, dst) = ([n, n / 2], [n / 4, n / 8]);
    let map = ColumnMap::SwitchDegree;
    let connected = |to: [usize; 2]| {
        CircuitChain::new(
            vec![ByRing::Standard(circuit(src)), ByRing::Standard(circuit(dst))],
            vec![
                CircuitChainBlock::new(0, vec![]),
                (0..2).fold(CircuitChainBlock::new(1, vec![]), |b, i| {
                    b.mapped(
                        CircuitWire {
                            block: 0,
                            from: i,
                            to: to[i],
                        },
                        map,
                    )
                }),
            ],
        )
    };
    let chain = connected([0, 1]);
    let unmapped = ChainReplayPlan {
        plans: vec![ReplayPlan::default(); 2],
        order: vec![],
    };
    assert_refusal("missing mapped replay endpoint", || {
        unmapped.allocate(&module, &chain, Rounding::Values)
    });
    let schedule = |order: [usize; 2]| ChainReplayPlan {
        order: vec![0, 1, 0, 1],
        plans: [false, true]
            .map(|output| ReplayPlan {
                events: order
                    .map(|i| ReplayEvent {
                        n: if output { dst[i] } else { src[i] },
                        ..event(
                            if output {
                                ColumnEvent::MapOutput(map)
                            } else {
                                ColumnEvent::MapInput(map)
                            },
                            output.then_some(i),
                            None,
                        )
                    })
                    .to_vec(),
                copies: vec![],
            })
            .to_vec(),
    };
    let mut a = schedule([0, 1]);
    let mut b = schedule([1, 0]);
    let mut left = a.allocate(&module, &chain, Rounding::Values);
    // A complete set is usable with an independently rendered chain, but crossing the
    // destinations while keeping both circuits must fail before exposing a saved column.
    let equal = connected([0, 1]);
    drop(equal.checkpoints(&left));
    let _ = equal.resolve_feeds(&left, &|_, _| None);
    let crossed = connected([1, 0]);
    assert_refusal("wrong replay map route", || a.allocate(&module, &crossed, Rounding::Values));
    assert_refusal("replay belongs to another chain", || crossed.checkpoints(&left));
    assert_refusal("replay belongs to another chain", || {
        let _ = crossed.resolve_feeds(&left, &|_, _| None);
    });
    let mut right = b.allocate(&module, &chain, Rounding::Values);
    let ByRing::Standard(t) = &mut left[1] else { unreachable!() };
    assert_refusal("unexpected replay map destination", || {
        t.run_plan(&module, &a.plans[1], |_| ran = true);
    });
    swap(&mut left[1], &mut right[1]);
    swap(&mut a.plans[1], &mut b.plans[1]);
    assert_refusal("wrong replay map route", || a.allocate(&module, &chain, Rounding::Values));
    assert_refusal("mixed replay allocations", || a.run(&module, &mut left, |_| ran = true));
    assert_refusal("mixed replay allocations", || chain.checkpoints(&left));
    assert_refusal("mixed replay allocations", || {
        let _ = chain.resolve_feeds(&left, &|_, _| None);
    });
    assert!(!ran);
}

/// Reject incomplete, mismatched and aliased schedules before the first write.
pub fn test_replay_coverage<B, P: PRNG>(params: &TestParams)
where
    B: Backend
        + HalModuleImpl
        + HalVecZnxImpl
        + HalVecZnxDftImpl
        + HalVecZnxDftImpl<ConjugateInvariant>
        + HalSamplingImpl<P>
        + 'static,
{
    let (n, base2k) = (params.size / 2, params.base2k);
    let event = events_at(n);
    let m = Module::<B>::with_prng::<P>(n as u64);
    let c = Circuit::<Standard>::new(
        vec![value(n, base2k, 1, Kind::Public); 3],
        vec![operand(Role::Input, 0, 1), operand(Role::Output, 1, 2)],
        (1..=2)
            .map(|v| node(vec![term(1, 0, &[(0, 1); 2])], base2k, CircuitOutput::Value(v)))
            .collect(),
    );
    let shape = RoundingShape {
        n,
        res_size: 1,
        res_k: base2k,
        res_offset: 0,
        res_base2k: base2k,
        a_base2k: base2k,
        a_size: 2,
        idft: false,
    };
    for kept in [Rounding::Sum, Rounding::Carry, Rounding::Values] {
        let mut scheduled = Trace::alloc(&m, &c, kept);
        assert_refusal("a logical rounding has a nonzero offset", || {
            scheduled.run(&m, &[Some(0), Some(1)], |_| {
                report::<B, Standard, _>(|tap| {
                    tap.witness(&m, &RoundingShape { res_offset: 1, ..shape });
                })
                .unwrap();
            })
        });
        for bad in [
            RoundingShape {
                res_k: base2k - 1,
                ..shape
            },
            RoundingShape { n: n / 2, ..shape },
            RoundingShape { res_size: 2, ..shape },
            RoundingShape {
                res_base2k: base2k + 1,
                ..shape
            },
            RoundingShape {
                a_base2k: base2k - 1,
                ..shape
            },
        ] {
            let error = if bad.a_base2k != shape.a_base2k {
                "wrong raw accumulator"
            } else {
                "wrong rounding target"
            };
            assert_refusal(error, || {
                scheduled.run(&m, &[Some(0), Some(1)], |_| {
                    report::<B, Standard, _>(|tap| {
                        tap.witness(&m, &bad);
                    })
                    .unwrap();
                });
            });
        }
    }

    // A one-limb input can be read at a different radix, or occupy a window of a
    // padded input. Neither case allows an unaccounted change of weight.
    let linear = Circuit::<Standard>::new(
        vec![value(n, base2k, 1, Kind::Public), value(n, base2k, 1, Kind::Internal)],
        vec![operand(Role::Input, 0, 1)],
        vec![node(vec![term(1, 0, &[(0, 1)])], base2k, CircuitOutput::Value(1))],
    );
    let normalize = |kind: fn(RoundingShape) -> ColumnEvent, a_base2k, a_size, res_offset| {
        let s = RoundingShape {
            a_base2k,
            a_size,
            res_offset,
            ..shape
        };
        let plan = ReplayPlan {
            events: vec![event(kind(s), Some(1), None)],
            copies: vec![],
        };
        Trace::alloc_for_replay(&m, &linear, Rounding::Values, &plan)
    };
    for kind in [ColumnEvent::Normalize, ColumnEvent::Round] {
        normalize(kind, base2k, 1, 0);
        normalize(kind, base2k, 2, base2k as i64);
        for (radix, size, offset) in [
            (base2k, 1, 1),
            (base2k, 1, base2k as i64),
            (base2k, 2, -(base2k as i64)),
            (base2k - 1, 1, 0),
            (base2k - 1, 1, base2k as i64 - 2),
            (base2k - 1, 2, -(base2k as i64)),
        ] {
            assert_refusal("wrong rounding target", || normalize(kind, radix, size, offset));
        }
        normalize(kind, base2k - 1, 1, -1);
        normalize(kind, base2k - 1, 2, base2k as i64 - 2);
    }

    // The low limb can break a tie. A direct window may omit limbs outside the
    // window, and a temporary can have extra zero limbs after the window.
    let digits = |factor: CircuitFactor, size, source| {
        let mut read = term(1, 0, &[(0, 1)]);
        read.factors[0] = factor;
        let circuit = Circuit::<Standard>::new(
            vec![
                value(n, base2k, 2, Kind::Public),
                value(n, base2k, 2, Kind::Public),
                value(n, base2k, 1, Kind::Internal),
            ],
            vec![operand(Role::Input, 0, 1), operand(Role::Output, 1, 1)],
            vec![
                node(vec![term(-1, 0, &[(0, 1)])], 0, CircuitOutput::Limbs(1)),
                node(vec![read], base2k, CircuitOutput::Digits(2)),
            ],
        );
        let plan = ReplayPlan {
            events: vec![
                ReplayEvent {
                    size,
                    ..event(ColumnEvent::DecomposeInput { base2k, k: base2k }, source, None)
                },
                event(ColumnEvent::Digits { base2k, k: base2k }, Some(2), None),
            ],
            copies: vec![],
        };
        Trace::alloc_for_replay(&m, &circuit, Rounding::Values, &plan)
    };
    let full = CircuitFactor::new(0);
    digits(full, 2, None);
    digits(full, 3, None);
    digits(full.limbs(1, 1), 1, None);
    digits(CircuitFactor::new(1), 2, Some(1));
    assert_refusal("wrong replay decomposition source", || digits(full, 1, None));
    assert_refusal("wrong replay decomposition source", || digits(full, 2, Some(1)));

    // An empty limb sum is a valid writer, but has no linear normalization to replay.
    let empty = Circuit::<Standard>::new(
        vec![value(n, base2k, 1, Kind::Internal)],
        vec![],
        vec![node(vec![], 0, CircuitOutput::Limbs(0))],
    );
    let bad = ReplayPlan {
        events: vec![event(ColumnEvent::Round(shape), Some(0), None)],
        copies: vec![],
    };
    assert_refusal("wrong rounding target", || {
        Trace::alloc_for_replay(&m, &empty, Rounding::Values, &bad)
    });

    let sample = value(
        n,
        base2k,
        1,
        Kind::Sampled {
            prng: m.prng(),
            eta: 3,
            k: base2k,
        },
    );
    let draw = Circuit::<Standard>::new(vec![sample], vec![operand(Role::Noise, 0, 1)], vec![]);
    let mut scheduled = Trace::alloc(&m, &draw, Rounding::Values);
    let big = Module::<B>::with_prng::<P>((2 * n) as u64);
    let mut second = sample;
    second.layout.n = 2 * n;
    let draws = Circuit::<Standard>::new(
        vec![sample, second],
        vec![operand(Role::Noise, 0, 1), operand(Role::Noise, 1, 1)],
        vec![],
    );
    let mut samples = Trace::alloc(&big, &draws, Rounding::Values);
    assert_refusal("capture degree outside module", || {
        samples.run(&m, &[], |_| panic!("entered run"))
    });
    let mut source = big.source([0x45; 32]);
    let first = source.new_private_seed();
    let next = source.new_private_seed();
    let sample = |trace: &mut Trace<B>, shape, radix, k, eta, seed: &_| {
        trace.run(&m, &[], |_| {
            report::<B, Standard, _>(|tap| {
                tap.sampled(&m, shape, radix, k, Noise::CenteredBinomial { eta }, seed);
            })
            .unwrap();
        });
    };
    sample(&mut scheduled, (n, 1), base2k, base2k, 3, &first);
    for (shape, radix, k, eta) in [
        ((n, 1), base2k, base2k, 1),
        ((n, 1), base2k, base2k - 1, 3),
        ((n, 1), base2k + 1, base2k, 3),
        ((n / 2, 1), base2k, base2k, 3),
        ((n, 2), base2k, base2k, 3),
    ] {
        assert_refusal("wrong sample", || sample(&mut scheduled, shape, radix, k, eta, &next));
        assert!(scheduled.seeds()[0].as_bytes() == first.as_bytes());
    }
    for (noise, error) in [
        (Noise::Gaussian { sigma: 3.2 }, "unexpected sampling distribution"),
        (
            Noise::CenteredBinomial { eta: 3 },
            "the run samples a value the traced run did not",
        ),
    ] {
        assert_refusal(error, || {
            scheduled.run(&m, &[], |_| {
                report::<B, Standard, _>(|tap| {
                    tap.sampled(&m, (n, 1), base2k, base2k, Noise::CenteredBinomial { eta: 3 }, &first);
                    tap.sampled(&m, (n, 1), base2k, base2k, noise, &next);
                })
                .unwrap();
            })
        });
        assert!(scheduled.seeds()[0].as_bytes() == first.as_bytes());
    }

    let plan = ReplayPlan {
        events: (0..2).map(|p| event(ColumnEvent::Round(shape), None, Some(p))).collect(),
        copies: vec![],
    };
    for endpoints in [(1, usize::MAX), (usize::MAX, 0)] {
        let bad = ReplayPlan {
            copies: vec![endpoints],
            ..plan.clone()
        };
        assert_refusal("unknown replay copy endpoint", || {
            Trace::alloc_for_replay(&m, &c, Rounding::Sum, &bad)
        });
    }
    let mut reversed = plan.clone();
    reversed.events.swap(0, 1);
    let error = reversed.prepare(&c, Rounding::Sum, &[]).unwrap_err();
    assert_eq!(error.event(), Some(0));
    assert_eq!(error.message(), "wrong replay product order");
    let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::new(0, vec![])]);
    let error = plan
        .clone()
        .prepare_for_block::<Standard>(&chain, 1, Rounding::Sum, &[])
        .unwrap_err();
    assert_eq!(error.message(), "unknown replay block");
    let error = plan
        .clone()
        .prepare_for_block::<ConjugateInvariant>(&chain, 0, Rounding::Sum, &[])
        .unwrap_err();
    assert_eq!(error.message(), "the replay block is of another ring");
    assert_refusal("the block is of another ring than the trace", || {
        Trace::<B, ConjugateInvariant>::alloc_for_block(&m, &chain, 0, Rounding::Sum, None)
    });
    let checked = plan
        .clone()
        .prepare_for_block::<Standard>(&chain, 0, Rounding::Sum, &[])
        .unwrap();
    assert_eq!(checked.plan(), &plan);
    let mut trace = checked.allocate(&m);
    assert!(trace.sum(1).is_some() && trace.sum_mut(1).is_some());
    assert_eq!(trace.sum_offset(1), 0);
    assert!(trace.sum(2).is_none() && trace.sum_mut(2).is_none());
    assert_refusal("the trace has no such node that rounds a product", || trace.sum_offset(2));
    let output = vec_znx_alloc_zeroed::<B, Standard>(n, 1, 1);
    // A valid plan still requires the live run to deliver its events, in order.
    assert_refusal("the run does not take the steps of the traced run", || {
        trace.replay(&m, |_| ())
    });
    assert_refusal("misordered or mismatched replay event", || {
        trace.run_plan(&m, &plan, |_| {
            report::<B, Standard, _>(|tap| {
                tap.column(&m, ColumnEvent::Normalize(shape), &vec_znx_backend_ref::<B, _>(&output), 0)
            })
            .unwrap();
        })
    });
    let fill = |trace: &mut Trace<B>, words: [u8; 2]| {
        trace.replay(&m, |_| {
            for word in words {
                report::<B, Standard, _>(|tap| {
                    let Some(TapWitness::Sum(mut a, _)) = tap.witness(&m, &shape) else {
                        panic!()
                    };
                    B::copy_host_to_view(a.data_mut(), &vec![word; B::vec_znx_big_bytes_of(n, 1, 2)]);
                    drop(a);
                    tap.column(&m, ColumnEvent::Round(shape), &vec_znx_backend_ref::<B, _>(&output), 0);
                })
                .unwrap();
            }
        })
    };
    let mut other = checked.allocate(&m);
    drop(checked);
    fill(&mut trace, [3, 7]);
    fill(&mut other, [4, 8]);
    fill(&mut other, [5, 9]);
    let mut bytes = vec![0; B::vec_znx_big_bytes_of(n, 1, 2)];
    B::copy_view_to_host(other.sum(1).unwrap().data(), &mut bytes);
    assert!(bytes.iter().all(|&x| x == 9));
    let mut refuse = |bad: ReplayPlan, error: &str| {
        assert_eq!(bad.clone().prepare(&c, Rounding::Sum, &[]).unwrap_err().message(), error);
        assert_refusal(error, || Trace::alloc_for_replay(&m, &c, Rounding::Sum, &bad));
        let mut ran = false;
        assert_refusal("replay plan differs from allocated trace", || {
            trace.run_plan(&m, &bad, |_| ran = true)
        });
        assert!(!ran);
        let mut bytes = vec![0; B::vec_znx_big_bytes_of(n, 1, 2)];
        B::copy_view_to_host(trace.sum(1).unwrap().data(), &mut bytes);
        assert!(bytes.iter().all(|&x| x == 7));
    };
    refuse(ReplayPlan::default(), "incomplete replay coverage");
    #[allow(clippy::type_complexity)]
    let invalid: [(fn(&mut ReplayPlan, RoundingShape), &str); 8] = [
        (|p, _| p.events[1].product = p.events[0].product, "wrong replay product order"),
        (|p, _| p.events.swap(0, 1), "wrong replay product order"),
        (|p, _| p.copies = vec![(1, 2), (2, 1)], "invalid replay copy source"),
        (|p, _| p.copies = vec![(0, 1)], "copy has no writer"),
        (
            |p, shape| p.events[0].kind = ColumnEvent::Round(RoundingShape { a_size: 1, ..shape }),
            "wrong raw accumulator",
        ),
        (
            |p, shape| p.events[0].kind = ColumnEvent::Normalize(shape),
            "only wide roundings supply products",
        ),
        (|p, _| p.events[0].value = Some(2), "wrong rounding target"),
        (|p, _| p.events[0].size = 2, "invalid replay rounding layout"),
    ];
    for (change, error) in invalid {
        let mut bad = plan.clone();
        change(&mut bad, shape);
        refuse(bad, error);
    }
    let local = Circuit::<Standard>::new(
        vec![value(n, base2k, 1, Kind::Private { k: base2k, bound: None })],
        vec![operand(Role::Plaintext, 0, 1)],
        vec![],
    );
    let single = CircuitChain::new(vec![ByRing::Standard(local.clone())], vec![CircuitChainBlock::new(0, vec![])]);
    let check_events = |events: Vec<ReplayEvent>, errors: Option<(&str, &str)>| {
        let plan = ReplayPlan { events, copies: vec![] };
        let plans = ChainReplayPlan {
            order: vec![0; plan.events.len()],
            plans: vec![plan.clone()],
        };
        let standalone = || Trace::alloc_for_replay(&m, &local, Rounding::Values, &plan);
        let mixed = || plans.allocate(&m, &single, Rounding::Values);
        if let Some((a, b)) = errors {
            assert_refusal(a, standalone);
            assert_refusal(b, mixed);
        } else {
            standalone();
            mixed();
        }
    };
    let invalid = "invalid replay event layout";
    check_events(
        vec![ReplayEvent {
            n: 2 * MAX_RING_DEGREE as usize,
            ..event(ColumnEvent::Limbs { base2k }, None, None)
        }],
        Some((invalid, invalid)),
    );
    let invalid = "invalid replay digit decomposition";
    for (base2k, k) in [(0, base2k), (base2k, 0), (base2k, base2k + 1)] {
        check_events(
            vec![
                event(ColumnEvent::DecomposeInput { base2k, k }, None, None),
                event(ColumnEvent::Digits { base2k, k }, None, None),
            ],
            Some((invalid, invalid)),
        );
    }
    let input = |map| event(ColumnEvent::MapInput(map), None, None);
    let dest = |map| event(ColumnEvent::MapOutput(map), None, None);
    let map = ColumnMap::SwitchDegree;
    let unexpected = "unexpected replay map destination";
    let invalid = "invalid local replay inclusion";
    check_events(
        vec![ReplayEvent {
            value: Some(0),
            ..dest(map)
        }],
        Some((unexpected, unexpected)),
    );
    check_events(
        vec![input(map)],
        Some(("missing replay map destination", "incomplete replay routing")),
    );
    check_events(
        vec![input(map), ReplayEvent { n: n / 2, ..dest(map) }],
        Some((invalid, invalid)),
    );
    check_events(vec![input(map), dest(map)], Some((invalid, invalid)));
    check_events(vec![input(ColumnMap::Identity), dest(ColumnMap::Identity)], None);
    check_events(
        vec![
            ReplayEvent {
                n: n / 2,
                ..input(ColumnMap::Identity)
            },
            dest(ColumnMap::Identity),
        ],
        Some((invalid, invalid)),
    );
    check_events(vec![ReplayEvent { n: n / 2, ..input(map) }, dest(map)], None);
    for map in [ColumnMap::EmbedCI, ColumnMap::RelativeTrace] {
        check_events(vec![input(map), dest(map)], Some((invalid, invalid)));
    }

    // Each retained value names a value of the circuit, once, at its layout and of its kind.
    let retained = |kind, value| event(kind, Some(value), None);
    let sampled = ColumnEvent::Secret(Distribution::TernaryFixed(2));
    let kind = ColumnEvent::Private { base2k, k: base2k };
    for (events, error) in [
        (vec![retained(ColumnEvent::Ternary, 0)], "invalid ternary scalar"),
        (
            vec![retained(ColumnEvent::Private { base2k, k: base2k + 1 }, 0)],
            "wrong private operand",
        ),
        (vec![retained(kind, 0), retained(kind, 0)], "duplicate retained column"),
        (
            vec![ReplayEvent {
                size: 2,
                ..retained(kind, 0)
            }],
            "wrong replay target layout",
        ),
        (vec![retained(kind, 1)], "unknown replay value"),
        (
            vec![retained(
                ColumnEvent::Encoded {
                    role: EncodedRole::Plaintext,
                    base2k,
                },
                0,
            )],
            "invalid replay declaration",
        ),
        (vec![event(kind, None, None)], "missing private operand"),
        (vec![event(ColumnEvent::Ternary, None, None)], "missing private scalar"),
        (vec![retained(sampled, 0)], "invalid sampled secret"),
        (vec![event(sampled, None, None)], "missing sampled secret"),
        (
            vec![retained(ColumnEvent::Limbs { base2k }, 0)],
            "missing replay column writer",
        ),
        (
            vec![event(ColumnEvent::Digits { base2k, k: base2k }, None, None)],
            "missing replay decomposition input",
        ),
        (
            vec![event(
                ColumnEvent::Sample {
                    base2k,
                    k: base2k,
                    eta: 3,
                },
                None,
                None,
            )],
            "unexpected replay sample",
        ),
    ] {
        check_events(events, Some((error, error)));
    }
    let constant = Circuit::<Standard>::new(
        vec![value(n, base2k, 1, Kind::Public)],
        vec![operand(Role::Constant, 0, 1)],
        vec![],
    );
    let encoded = event(
        ColumnEvent::Encoded {
            role: EncodedRole::Constant,
            base2k,
        },
        Some(0),
        None,
    );
    let declared = ReplayPlan {
        events: vec![encoded; 2],
        copies: vec![],
    };
    assert_refusal("duplicate replay declaration", || {
        Trace::alloc_for_replay(&m, &constant, Rounding::Values, &declared)
    });
    // A sampled secret is an anchored secret key. The trace keeps it, and refuses a draw from another distribution.
    let anchored = |role, base2k| {
        let secret = value(n, base2k, 1, Kind::Anchored { anchor: 0, col: 0 });
        Circuit::<Standard>::new(vec![secret], vec![operand(role, 0, 1)], vec![])
    };
    let draws = ReplayPlan {
        events: vec![retained(sampled, 0)],
        copies: vec![],
    };
    for circuit in [anchored(Role::Constant, base2k), anchored(Role::Secret, 1)] {
        assert_refusal("invalid sampled secret", || {
            Trace::alloc_for_replay(&m, &circuit, Rounding::Values, &draws)
        });
    }
    let mut trace = Trace::alloc_for_replay(&m, &anchored(Role::Secret, base2k), Rounding::Values, &draws);
    let mut secret = vec_znx_alloc_zeroed::<B, Standard>(n, 1, 1);
    let words = vec![1; B::vec_znx_bytes_of(n, 1, 1)];
    B::copy_host_to_view(&mut B::view_mut(secret.data_mut()), &words);
    let mut draw = |kind| {
        trace.replay(&m, |_| {
            report::<B, Standard, _>(|tap| tap.column(&m, kind, &vec_znx_backend_ref::<B, _>(&secret), 0)).unwrap()
        });
        let mut kept = vec![0; words.len()];
        B::copy_view_to_host(trace.saved(0).unwrap().data(), &mut kept);
        assert!(kept == words, "the trace holds another secret");
    };
    draw(sampled);
    assert_refusal("misordered or mismatched replay event", || {
        draw(ColumnEvent::Secret(Distribution::TernaryFixed(3)))
    });

    // Both columns of a secret must admit the same anchor, even when two blocks share it.
    let columns = (0..2)
        .map(|col| value(n, base2k, 1, Kind::Anchored { anchor: 0, col }))
        .collect();
    let secret = Circuit::<Standard>::new(columns, vec![operand(Role::Secret, 0, 2)], vec![]);
    let block = CircuitChainBlock::in_order(0, &secret, vec![]);
    let shared = CircuitChain::new(vec![ByRing::Standard(secret.clone())], vec![block; 2]);
    let invalid = "an anchor is to a distribution that has no law at the degree of its columns";
    let inconsistent = "inconsistent sampled secret distributions";
    let heavier = Distribution::TernaryFixed(3);
    for (dist, message) in [
        (Distribution::NONE, invalid),
        (Distribution::ENCAPSULATED("test"), invalid),
        (Distribution::TernaryFixed(n + 1), invalid),
        (Distribution::BinaryBlock(0), invalid),
        (Distribution::BinaryProb(f64::NAN), invalid),
        (
            Distribution::TernaryProb(0.5),
            "a probabilistic ternary fill is a private scalar",
        ),
        (heavier, inconsistent),
    ] {
        let bad = ReplayPlan {
            events: vec![retained(sampled, 0), retained(ColumnEvent::Secret(dist), 1)],
            copies: vec![],
        };
        for error in [
            bad.clone().prepare(&secret, Rounding::Values, &[]).unwrap_err(),
            bad.clone()
                .prepare_for_block::<Standard>(&shared, 0, Rounding::Values, &[])
                .unwrap_err(),
        ] {
            assert_eq!((error.event(), error.value(), error.message()), (Some(1), Some(1), message));
        }
        assert_refusal(message, || Trace::alloc_for_replay(&m, &secret, Rounding::Values, &bad));
    }
    let routed = |second| ChainReplayPlan {
        plans: vec![
            draws.clone(),
            ReplayPlan {
                events: vec![retained(second, 1)],
                copies: vec![],
            },
        ],
        order: vec![0, 1],
    };
    routed(sampled).allocate(&m, &shared, Rounding::Values);
    assert_refusal(inconsistent, || {
        routed(ColumnEvent::Secret(heavier)).allocate(&m, &shared, Rounding::Values)
    });

    // A product output is neither limbs nor digits, and an input has no writer to round.
    let decompose = event(ColumnEvent::DecomposeInput { base2k, k: base2k }, None, None);
    for (events, error) in [
        (vec![retained(ColumnEvent::Limbs { base2k }, 1)], "wrong replay column kind"),
        (
            vec![decompose, retained(ColumnEvent::Digits { base2k, k: base2k }, 1)],
            "wrong replay column kind",
        ),
        (
            vec![retained(ColumnEvent::Normalize(shape), 0)],
            "rounding target has no writer",
        ),
    ] {
        let bad = ReplayPlan { events, copies: vec![] };
        assert_refusal(error, || Trace::alloc_for_replay(&m, &c, Rounding::Values, &bad));
    }
    let twice = Circuit::<Standard>::new(
        vec![
            value(n, base2k, 1, Kind::Public),
            value(n, base2k, 1, Kind::Internal),
            value(n, base2k, 1, Kind::Internal),
        ],
        vec![operand(Role::Input, 0, 1)],
        (1..=2)
            .map(|v| node(vec![term(1, 0, &[(0, 1)])], base2k, CircuitOutput::Value(v)))
            .collect(),
    );
    let linear = ColumnEvent::Normalize(RoundingShape { a_size: 1, ..shape });
    let reversed = ReplayPlan {
        events: vec![retained(linear, 2), retained(linear, 1)],
        copies: vec![],
    };
    assert_refusal("misordered replay roundings", || {
        Trace::alloc_for_replay(&m, &twice, Rounding::Values, &reversed)
    });
    // The quotient of a node without an output takes the radix of what the node reads.
    let zero = Circuit::<Standard>::new(
        vec![value(n, base2k, 1, Kind::Public)],
        vec![operand(Role::Input, 0, 1)],
        vec![node(vec![term(1, 0, &[(0, 1); 2])], base2k, CircuitOutput::Zero)],
    );
    let radix = ReplayPlan {
        events: vec![ReplayEvent {
            size: 2,
            ..event(
                ColumnEvent::Round(RoundingShape {
                    res_base2k: base2k - 1,
                    res_size: 2,
                    ..shape
                }),
                None,
                Some(0),
            )
        }],
        copies: vec![],
    };
    assert_refusal("wrong quotient layout", || {
        Trace::alloc_for_replay(&m, &zero, Rounding::Carry, &radix)
    });

    let chain = CircuitChain::new(vec![ByRing::Standard(c)], vec![CircuitChainBlock::new(0, vec![])]);
    for (order, error) in [
        (vec![0], "incomplete replay routing"),
        (vec![0, 1], "unknown replay block"),
        (vec![0, 0, 0], "unexpected routed event"),
    ] {
        let bad = ChainReplayPlan {
            plans: vec![plan.clone()],
            order,
        };
        assert_refusal(error, || bad.allocate(&m, &chain, Rounding::Sum));
    }
}

/// A schedule, block or route mismatch fails before reset. A wrong first event leaves the
/// saved columns unchanged. A failure at a later event can leave earlier writes in place, and derivation refuses
/// the trace until a run into it finishes. A computation returning an error through fallible capture leaves
/// every started trace unfinished, even after the last scheduled event.
pub fn test_replay_refusals<B, P: PRNG>(params: &TestParams)
where
    B: Backend<ZnxWord = i64>
        + HalModuleImpl
        + HalVecZnxImpl
        + HalVecZnxDftImpl
        + HalVecZnxImpl<ConjugateInvariant>
        + HalVecZnxDftImpl<ConjugateInvariant>
        + HalSamplingImpl<P>
        + 'static,
{
    let (n, base2k) = (params.size / 2, params.base2k);
    let event = events_at(n);
    let m = Module::<B>::with_prng::<P>(n as u64);
    let c = Circuit::<Standard>::new(
        vec![value(n, base2k, 1, Kind::Public); 3],
        vec![operand(Role::Input, 0, 1), operand(Role::Output, 1, 2)],
        (1..=2)
            .map(|v| node(vec![term(1, 0, &[(0, 1); 2])], base2k, CircuitOutput::Value(v)))
            .collect(),
    );
    let shape = RoundingShape {
        n,
        res_size: 1,
        res_k: base2k,
        res_offset: 0,
        res_base2k: base2k,
        a_base2k: base2k,
        a_size: 2,
        idft: false,
    };
    let rounds = [Some(0), Some(1)];
    let plan = ReplayPlan {
        events: (0..2).map(|p| event(ColumnEvent::Round(shape), None, Some(p))).collect(),
        copies: vec![],
    };
    let big = B::vec_znx_big_bytes_of(n, 1, 2);
    let fill = |trace: &mut Trace<B>| {
        for p in 0..2 {
            B::copy_host_to_view(trace.sum_mut(p).unwrap().data_mut(), &vec![7; big]);
        }
    };
    let filled = |trace: &Trace<B>| {
        (0..2).all(|p| {
            let mut bytes = vec![0; big];
            B::copy_view_to_host(trace.sum(p).unwrap().data(), &mut bytes);
            bytes.iter().all(|&x| x == 7)
        })
    };
    let mut scheduled = Trace::alloc(&m, &c, Rounding::Sum);
    let mut replayed = Trace::alloc_for_replay(&m, &c, Rounding::Sum, &plan);
    fill(&mut scheduled);
    fill(&mut replayed);
    // Mark both traces so that a reset is observable even if the run never starts.
    scheduled.progress.remaining = 5;
    replayed.progress.remaining = 5;
    let mut ran = false;
    for bad in [&[Some(1), Some(0)][..], &[Some(0)], &[Some(0), None, Some(1), Some(2)]] {
        assert_refusal("invalid rounding schedule", || scheduled.run(&m, bad, |_| ran = true));
    }
    assert_refusal("a trace allocated for replay is filled by run_plan", || {
        replayed.run(&m, &rounds, |_| ran = true)
    });
    assert_eq!((scheduled.progress.remaining, replayed.progress.remaining), (5, 5));
    assert!(!ran);

    // A proof system whose sessions only book what a derivation would feed.
    struct Booking;
    impl ProverBackend for Booking {
        const WIRE_TAG: u32 = u32::MAX;
        const ROUNDING: Rounding = Rounding::Sum;
        const ZERO_KNOWLEDGE: bool = false;
        const TRANSPARENT_TEST_SYSTEM: bool = true;
        type Params = ();
        type ProverHandle = ();
        type VerifierHandle = ();
        type ProverCircuit = ();
        type VerifierCircuit = ();
        type Opening = ();
        type Arena = ();
        type Session = ();
    }
    const UNFINISHED: &str = "the last run into the trace did not finish";
    // What the shared preflight of a derivation refuses on `trace`, at the first block of a chain of `circuit`.
    let derivable = |trace: &Trace<B>, circuit: &Circuit| {
        let chain = CircuitChain::new(vec![circuit.clone()], vec![CircuitChainBlock::in_order(0, circuit, vec![])]);
        let prepared = ProverCircuitPrepared::<Booking>::from_data(circuit.clone(), Digest::default(), ());
        let circuits = [&prepared];
        let mut arena = ProofArena::<Booking>::from_data(0, ());
        let session = ProverSession::from_data(&circuits, &chain, &mut arena, ());
        refusal(|| assert_derive_operands(&m, &session, trace))
    };
    // A refusal before the run starts leaves the trace as derivable as it was. One after it started, as a run that
    // unwinds, does not.
    assert_eq!(derivable(&scheduled, &c), None);
    assert_refusal("interrupted run", || {
        scheduled.run(&m, &rounds, |_| panic!("interrupted run"))
    });
    assert_eq!(derivable(&scheduled, &c).as_deref(), Some(UNFINISHED));

    // The error needs no trait bounds and wins over the missing steps of a failed computation.
    struct Stopped(usize);
    let mut failed = Trace::alloc(&m, &c, Rounding::Sum);
    assert_eq!(derivable(&failed, &c), None);
    let result = failed.try_run(&m, &rounds, |_| Err::<(), _>(Stopped(0)));
    assert!(matches!(result, Err(Stopped(0))));
    assert_eq!(derivable(&failed, &c).as_deref(), Some(UNFINISHED));

    // The rounding schedule names no shape, so the tap checks each rounding against its node and its request.
    let output = vec_znx_alloc_zeroed::<B, Standard>(n, 1, 1);
    let wide = vec_znx_alloc_zeroed::<B, Standard>(n, 1, 2);
    let (output, wide) = (vec_znx_backend_ref::<B, _>(&output), vec_znx_backend_ref::<B, _>(&wide));
    let shifted = RoundingShape {
        res_offset: base2k as i64,
        a_size: 3,
        ..shape
    };
    let refused = |trace: &mut Trace<B>, replay: Option<&ReplayPlan>, error: &str, run: &dyn Fn(&mut dyn Tap<B, Standard>)| {
        let run = |_: &Module<_>| report::<B, Standard, _>(run).unwrap();
        match replay {
            None => assert_refusal(error, || trace.run(&m, &rounds, run)),
            Some(plan) => assert_refusal(error, || trace.run_plan(&m, plan, run)),
        }
        assert!(filled(trace));
    };
    refused(&mut scheduled, None, "wrong rounding result layout", &|tap| {
        tap.column(&m, ColumnEvent::Round(shape), &wide, 0)
    });
    let wrong_width = |tap: &mut dyn Tap<B, Standard>| {
        tap.witness(&m, &shape);
        tap.rounded(&m, &wide, 0);
    };
    refused(&mut scheduled, None, "wrong rounding result layout", &wrong_width);
    refused(
        &mut replayed,
        Some(&plan),
        "misordered or mismatched replay event",
        &wrong_width,
    );
    refused(&mut scheduled, None, "rounding differs from its witness request", &|tap| {
        tap.witness(&m, &shape);
        tap.column(&m, ColumnEvent::Round(RoundingShape { a_size: 3, ..shape }), &output, 0);
    });
    let offset = "a logical rounding has a nonzero offset";
    refused(&mut scheduled, None, offset, &|tap| {
        tap.witness(&m, &shifted);
    });
    refused(&mut scheduled, None, offset, &|tap| {
        tap.column(&m, ColumnEvent::Round(shifted), &output, 0)
    });
    refused(&mut replayed, Some(&plan), "duplicate rounding witness", &|tap| {
        tap.witness(&m, &shape);
        tap.witness(&m, &shape);
    });
    refused(&mut replayed, Some(&plan), "missing rounding witness", &|tap| {
        tap.column(&m, ColumnEvent::Round(shape), &output, 0)
    });
    refused(&mut replayed, Some(&plan), "unexpected wide rounding witness", &|tap| {
        tap.witness(&m, &shifted);
    });

    // A chain checks its blocks and its route before it resets any trace, and the ring of each report.
    let kind = ColumnEvent::Private { base2k, k: base2k };
    let local = Circuit::<Standard>::new(
        vec![value(n, base2k, 1, Kind::Private { k: base2k, bound: None })],
        vec![operand(Role::Plaintext, 0, 1)],
        vec![],
    );
    let block = CircuitChainBlock::in_order(0, &local, vec![]);
    let chain = CircuitChain::new(vec![ByRing::Standard(local.clone())], vec![block.clone(), block]);
    let single = ReplayPlan {
        events: vec![event(kind, Some(0), None)],
        copies: vec![],
    };
    let plan = ChainReplayPlan {
        plans: vec![single.clone(); 2],
        order: vec![0, 1],
    };
    let mut traces = plan.allocate(&m, &chain, Rounding::Values);
    let word = 9i64.to_ne_bytes().repeat(n);
    for trace in &mut traces {
        let ByRing::Standard(t) = trace else { unreachable!() };
        B::copy_host_to_view(t.saved_mut(0).unwrap().data_mut(), &word);
        t.progress.remaining = 1;
    }
    let kept = |traces: &[BlockTrace<B>]| {
        traces.iter().all(|trace| {
            let ByRing::Standard(t) = trace else { unreachable!() };
            let mut bytes = vec![0; word.len()];
            B::copy_view_to_host(t.saved(0).unwrap().data(), &mut bytes);
            bytes == word
        })
    };
    let mut reordered = plan.clone();
    reordered.order.reverse();
    let mut loose = [0, 1].map(|_| ByRing::Standard(Trace::alloc_for_replay(&m, &local, Rounding::Values, &single)));
    assert_refusal("wrong replay block count", || plan.run(&m, &mut traces[..1], |_| ran = true));
    let route = "replay route differs from allocated trace";
    assert_refusal(route, || reordered.run(&m, &mut traces, |_| ran = true));
    assert_refusal(route, || plan.run(&m, &mut loose, |_| ran = true));
    assert!(!ran && kept(&traces));
    for trace in &traces {
        let ByRing::Standard(t) = trace else { unreachable!() };
        assert_eq!(t.progress.remaining, 1);
    }
    assert_refusal("missing chain replay event", || plan.run(&m, &mut traces, |_| ()));
    // Neither block of an unfinished chain is derivable or available to feed readers.
    let unfinished = |traces: &[BlockTrace<B>]| {
        assert!(!plan.is_complete(&chain, traces));
        assert_refusal(UNFINISHED, || chain.checkpoints(traces));
        assert_refusal(UNFINISHED, || {
            let _ = chain.resolve_feeds(traces, &|_, _| None);
        });
        assert_refusal(UNFINISHED, || crate::CapturedChain::new(&chain, traces, &|_, _| None));
        for trace in traces {
            let ByRing::Standard(t) = trace else { unreachable!() };
            assert_eq!(derivable(t, &local).as_deref(), Some(UNFINISHED));
        }
    };
    unfinished(&traces);
    let ci = vec_znx_alloc_zeroed::<B, ConjugateInvariant>(n, 1, 1);
    let ci = vec_znx_backend_ref::<B, _>(&ci);
    let seed = m.source([0x17; 32]).new_private_seed();
    let mut invariant = |run: &dyn Fn(&mut dyn Tap<B, ConjugateInvariant>)| {
        assert_refusal("wrong replay ring", || {
            plan.run(&m, &mut traces, |_| report::<B, ConjugateInvariant, _>(run).unwrap())
        });
    };
    invariant(&|tap| tap.column(&m, kind, &ci, 0));
    invariant(&|tap| tap.host_column(&m, kind, n, &|_| 1));
    invariant(&|tap| {
        tap.witness(&m, &shape);
    });
    invariant(&|tap| tap.sampled(&m, (n, 1), base2k, base2k, Noise::CenteredBinomial { eta: 3 }, &seed));
    assert_refusal("wrong replay ring", || {
        plan.run(&m, &mut traces, |_| {
            report_constant::<B, ConjugateInvariant>(&m, base2k, &vec![1; n])
        })
    });
    assert!(kept(&traces));

    // Interrupt a refill before, between and after its two events. A fresh success is required each time.
    let emit = || report::<B, Standard, _>(|tap| tap.column(&m, kind, &output, 0)).unwrap();
    for stop in 0..=2 {
        let result = plan.try_run(&m, &mut traces, |_| {
            for _ in 0..stop {
                emit();
            }
            Err::<(), _>(Stopped(stop))
        });
        assert!(matches!(result, Err(Stopped(at)) if at == stop));
        unfinished(&traces);
        let result = plan.try_run(&m, &mut traces, |_| {
            emit();
            emit();
            Ok::<_, Stopped>(stop)
        });
        assert!(matches!(result, Ok(value) if value == stop));
        assert!(plan.is_complete(&chain, &traces));
        for trace in &traces {
            let ByRing::Standard(t) = trace else { unreachable!() };
            assert_eq!(derivable(t, &local), None);
        }
    }
    let one_event = |_: &Module<Capturing<B>>| {
        emit();
        Ok::<_, Stopped>(())
    };
    assert_refusal("missing chain replay event", || plan.try_run(&m, &mut traces, one_event));
    unfinished(&traces);
    // A mismatch as an event arrives still panics before the closure can return its error.
    assert_refusal("wrong replay ring", || {
        plan.try_run(&m, &mut traces, |_| {
            report::<B, ConjugateInvariant, _>(|tap| tap.column(&m, kind, &ci, 0)).unwrap();
            Err::<(), _>(Stopped(1))
        })
    });
    unfinished(&traces);

    // A run that reports past the end of its schedule is refused at the first extra report.
    let mut plain = Trace::alloc(&m, &local, Rounding::Sum);
    assert_refusal("the run rounds a sum the traced run did not", || {
        plain.run(&m, &[], |_| {
            report::<B, Standard, _>(|tap| {
                tap.witness(&m, &shape);
            })
            .unwrap()
        })
    });
    let mut trace = Trace::alloc_for_replay(&m, &local, Rounding::Values, &single);
    let mut extra = |error: &str, run: &dyn Fn(&mut dyn Tap<B, Standard>)| {
        assert_refusal(error, || {
            trace.run_plan(&m, &single, |_| {
                report::<B, Standard, _>(|tap| {
                    tap.column(&m, kind, &output, 0);
                    run(tap);
                })
                .unwrap()
            })
        });
    };
    extra("unexpected replay event", &|tap| tap.column(&m, kind, &output, 0));
    extra("missing rounding witness", &|tap| tap.rounded(&m, &output, 0));
    // A replay refused after its first event leaves a trace derivation refuses, until a replay into it finishes.
    assert_eq!(derivable(&trace, &local).as_deref(), Some(UNFINISHED));
    trace.run_plan(&m, &single, |_| emit());
    assert_eq!(derivable(&trace, &local), None);
    let result = trace.try_replay(&m, |_| Err::<(), _>(Stopped(0)));
    assert!(matches!(result, Err(Stopped(0))));
    assert_eq!(derivable(&trace, &local).as_deref(), Some(UNFINISHED));
    assert!(trace.try_run_plan(&m, &single, one_event).is_ok());
    assert_eq!(derivable(&trace, &local), None);
    let result = trace.try_run_plan(&m, &single, |_| {
        emit();
        Err::<(), _>(Stopped(1))
    });
    assert!(matches!(result, Err(Stopped(1))));
    assert_eq!(derivable(&trace, &local).as_deref(), Some(UNFINISHED));
    assert!(trace.try_replay(&m, one_event).is_ok());
    assert_eq!(derivable(&trace, &local), None);
    assert_refusal("unexpected chain replay event", || {
        plan.run(&m, &mut traces, |_| {
            for _ in 0..3 {
                report::<B, Standard, _>(|tap| tap.column(&m, kind, &output, 0)).unwrap();
            }
        })
    });
}

/// A verifier binding refuses a source its backend's storage check refuses, here a column past the buffer of the
/// vector, with [`VHEError::Circuit`] and before it copies anything.
pub fn test_replay_binding_storage<B, P: PRNG>(params: &TestParams)
where
    B: Backend<ZnxWord = i64> + HalModuleImpl + HalVecZnxImpl + HalVecZnxImpl<ConjugateInvariant> + HalSamplingImpl<P> + 'static,
{
    let (n, base2k) = (params.size / 2, params.base2k);
    let m = Module::<B>::with_prng::<P>(n as u64);
    let circuit = Circuit::<Standard>::new(
        vec![value(n, base2k, 1, Kind::Public)],
        vec![operand(Role::Plaintext, 0, 1)],
        vec![],
    );
    let chain = CircuitChain::new(vec![ByRing::Standard(circuit)], vec![CircuitChainBlock::new(0, vec![])]);
    let mut bindings = ChainBindings::alloc(&chain);
    let mut short = vec_znx_alloc_zeroed::<B, Standard>(n, 1, 1);
    B::copy_from_host(short.data_mut(), &7i64.to_ne_bytes().repeat(n));
    let past: VecZnxBackendRef<'_, B, Standard> = VecZnx::from_data(B::view(short.data()), n, 2, 1);
    assert!(
        B::try_check_znx_column::<i64>(past.data(), past.shape(), 1).is_err(),
        "the backend reads past the buffer of a vector"
    );
    assert_eq!(bindings.write(&m, 0, 0, base2k, &past, 1), Err(VHEError::Circuit));
    let Some(ByRing::Standard(held)) = bindings.get(0, 0) else {
        panic!("the binding of a public input is missing")
    };
    assert_eq!(B::to_host_bytes(held.data()), vec![0u8; B::len_bytes(held.data())]);
}

/// A valued uniform declaration binds the mask an encoder draws under capture to its public plaintext, after a mask
/// exported as an output and drawn on the module itself, outside capture, from the same source. The exported draw
/// made under capture instead fails the bindings. A uniform event of no precision, of a precision past its limbs, or
/// of a radix past 62, and a declaration of another role or another layout, are refused at allocation and at binding.
pub fn test_replay_uniform_declarations<B, P: PRNG>(params: &TestParams)
where
    B: Backend<ZnxWord = i64>
        + HalModuleImpl
        + HalVecZnxImpl
        + HalVecZnxDftImpl
        + HalVecZnxImpl<ConjugateInvariant>
        + HalVecZnxDftImpl<ConjugateInvariant>
        + HalSamplingImpl<P>
        + 'static,
{
    let (n, base2k) = (params.size / 2, params.base2k);
    let module = Module::<B>::with_prng::<P>(n as u64);
    let k = base2k - 1;
    let public = value(n, base2k, 1, Kind::Public);
    let circuit = Circuit::<Standard>::new(
        vec![public, public],
        vec![operand(Role::Plaintext, 0, 1), operand(Role::Constant, 1, 1)],
        vec![],
    );
    let block = CircuitChainBlock::in_order(0, &circuit, vec![]);
    let chain = CircuitChain::new(vec![ByRing::Standard(circuit)], vec![block]);
    let event = events_at(n);
    let uniform = ColumnEvent::Uniform { base2k, k };
    let plan = |events: Vec<ReplayEvent>| ChainReplayPlan {
        order: vec![0; events.len()],
        plans: vec![ReplayPlan { events, copies: vec![] }],
    };
    let declared = plan(vec![event(uniform, Some(0), None)]);
    declared.allocate(&module, &chain, Rounding::Values);

    // The exported mask, then the internal one, drawn from one public source.
    let seed = [0x51; 32];
    let draws = |marker: Option<&Module<Capturing<B>>>, captured: bool| {
        let mut source = module.source(seed);
        let [mut exported, mut internal] = [0; 2].map(|_| vec_znx_alloc_zeroed::<B, Standard>(n, 1, 1));
        {
            let exported = &mut vec_znx_backend_mut::<B, Standard>(&mut exported);
            match marker {
                Some(marker) if captured => {
                    Capturing::<B>::vec_znx_fill_uniform_source(marker, base2k, k, exported, 0, &mut source)
                }
                _ => B::vec_znx_fill_uniform_source(&module, base2k, k, exported, 0, &mut source),
            }
            let internal = &mut vec_znx_backend_mut::<B, Standard>(&mut internal);
            match marker {
                Some(marker) => Capturing::<B>::vec_znx_fill_uniform_source(marker, base2k, k, internal, 0, &mut source),
                None => B::vec_znx_fill_uniform_source(&module, base2k, k, internal, 0, &mut source),
            }
        }
        B::to_host_bytes(internal.data())
    };
    let want = draws(None, false);
    let mut bindings = ChainBindings::alloc(&chain);
    bindings
        .write_encodings(&module, &declared, |marker, next| {
            assert_eq!(next(), Some(declared.plans[0].events[0]));
            assert_eq!(draws(Some(marker), false), want);
            assert!(next().is_none());
        })
        .unwrap();
    let Some(ByRing::Standard(held)) = bindings.get(0, 0) else {
        panic!("the binding of a public plaintext is missing")
    };
    assert_eq!(B::to_host_bytes(held.data()), want);
    assert_eq!(
        ChainBindings::alloc(&chain).write_encodings(&module, &declared, |marker, _| { draws(Some(marker), true) }),
        Err(VHEError::Circuit)
    );

    let invalid = "invalid replay declaration";
    let refused = [
        (event(ColumnEvent::Uniform { base2k, k: 0 }, None, None), invalid),
        (event(ColumnEvent::Uniform { base2k, k: 0 }, Some(0), None), invalid),
        (event(ColumnEvent::Uniform { base2k, k: base2k + 1 }, Some(0), None), invalid),
        (event(ColumnEvent::Uniform { base2k: 63, k: 1 }, Some(0), None), invalid),
        (event(uniform, Some(1), None), invalid),
        (
            ReplayEvent {
                n: n / 2,
                ..event(uniform, Some(0), None)
            },
            "wrong replay target layout",
        ),
    ];
    for (bad, message) in refused {
        let bad_plan = plan(vec![bad]);
        assert_refusal(message, || bad_plan.allocate(&module, &chain, Rounding::Values));
        if bad.value.is_some() {
            let mut bindings = ChainBindings::alloc(&chain);
            assert_eq!(
                bindings.write_encodings(&module, &bad_plan, |_, _| {
                    panic!("an invalid declaration reached the encoder")
                }),
                Err(VHEError::Circuit)
            );
        }
    }
}

/// A declaration of a constant, or of a plaintext the computation fixes, can land on a constant the chain has an anchor
/// to. The encoder still declares it at its place, and the bindings hold nothing for it. One column takes one
/// declaration, whichever block reads it. A declaration on another anchored operand, or of a constant on a plaintext,
/// is refused at allocation and at binding.
pub fn test_replay_committed_constants<B, P: PRNG>(params: &TestParams)
where
    B: Backend<ZnxWord = i64>
        + HalModuleImpl
        + HalVecZnxImpl
        + HalVecZnxDftImpl
        + HalVecZnxImpl<ConjugateInvariant>
        + HalVecZnxDftImpl<ConjugateInvariant>
        + HalSamplingImpl<P>
        + 'static,
{
    let (n, base2k) = (params.size / 2, params.base2k);
    let module = Module::<B>::with_prng::<P>(n as u64);
    let public = value(n, base2k, 1, Kind::Public);
    let anchored = |anchor, col| value(n, base2k, 1, Kind::Anchored { anchor, col });
    let first = Circuit::<Standard>::new(
        vec![public, anchored(0, 0), anchored(1, 0), anchored(1, 1), public],
        vec![
            operand(Role::Constant, 0, 1),
            operand(Role::Key, 1, 1),
            operand(Role::Constant, 2, 2),
            operand(Role::Plaintext, 4, 1),
        ],
        vec![],
    );
    let second = Circuit::<Standard>::new(
        vec![anchored(0, 0), anchored(0, 1)],
        vec![operand(Role::Constant, 0, 2)],
        vec![],
    );
    let blocks = vec![
        CircuitChainBlock::in_order(0, &first, vec![]),
        CircuitChainBlock::new(1, vec![]).with_constants(vec![1]),
    ];
    let chain = CircuitChain::new(vec![ByRing::Standard(first), ByRing::Standard(second)], blocks);
    // The local anchor changes when the second block omits the key.
    assert_eq!(chain.anchored_column(0, 1), Some((0, 0)));
    for col in 0..2 {
        assert_eq!(chain.anchored_column(0, 2 + col), Some((1, col)));
        assert_eq!(chain.anchored_column(1, col), Some((1, col)));
    }
    let event = events_at(n);
    let [constant, plaintext] = [EncodedRole::Constant, EncodedRole::Plaintext].map(|role| ColumnEvent::Encoded { role, base2k });
    let plan = |events: [Vec<ReplayEvent>; 2]| ChainReplayPlan {
        order: events
            .iter()
            .enumerate()
            .flat_map(|(block, events)| vec![block; events.len()])
            .collect(),
        plans: events.map(|events| ReplayPlan { events, copies: vec![] }).into(),
    };
    let declared = vec![
        event(constant, Some(0), None),
        event(plaintext, Some(2), None),
        event(constant, Some(3), None),
        event(plaintext, Some(4), None),
    ];
    let valid = plan([declared.clone(), vec![]]);
    let column = |word: i64, size: usize| {
        let mut a = vec_znx_alloc_zeroed::<B, Standard>(n, 1, size);
        B::copy_from_host(a.data_mut(), &word.to_ne_bytes().repeat(n * size));
        a
    };
    let encode = |kinds: &[ColumnEvent], wrong_size: Option<usize>| {
        for (word, &kind) in kinds.iter().enumerate() {
            let size = 1 + usize::from(wrong_size == Some(word));
            let a = column(word as i64 + 1, size);
            report::<B, Standard, _>(|tap| tap.column(&module, kind, &vec_znx_backend_ref::<B, _>(&a), 0)).unwrap();
        }
    };
    let kinds = [constant, plaintext, constant, plaintext];
    let mut traces = valid.allocate(&module, &chain, Rounding::Values);
    valid.run(&module, &mut traces, |_| encode(&kinds, None));

    let check = |bindings: &ChainBindings<'_, B>, value, word| {
        let Some(ByRing::Standard(held)) = bindings.get(0, value) else {
            panic!("the binding of a public column is missing")
        };
        assert_eq!(B::to_host_bytes(held.data()), B::to_host_bytes(column(word, 1).data()));
    };
    let mut bindings = ChainBindings::alloc(&chain);
    for _ in 0..2 {
        bindings
            .write_encodings(&module, &valid, |_, _| encode(&kinds, None))
            .unwrap();
        check(&bindings, 0, 1);
        check(&bindings, 4, 4);
        for (block, value) in [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1)] {
            assert!(bindings.get(block, value).is_none());
        }
    }
    // A committed column is not written, and its declaration is still checked: its kind, its layout and its presence.
    for (kinds, wrong_size) in [
        (&[constant, constant, constant, plaintext][..], None),
        (&[constant, constant, plaintext][..], None),
        (&kinds[..1], None),
        (&kinds[..], Some(2)),
    ] {
        let mut bindings = ChainBindings::alloc(&chain);
        let verdict = bindings.write_encodings(&module, &valid, |_, _| encode(kinds, wrong_size));
        assert_eq!(verdict, Err(VHEError::Circuit));
        // The first public write preceded the failed declaration. Discard these bindings.
        check(&bindings, 0, 1);
    }

    let refused = [
        // Local anchor 0 in the second block and local anchor 1 in the first name the same column.
        (
            plan([declared, vec![event(constant, Some(1), None)]]),
            "invalid chain replay declarations",
        ),
        (
            plan([vec![event(constant, Some(4), None)], vec![]]),
            "invalid replay declaration",
        ),
        (
            plan([vec![event(constant, Some(1), None)], vec![]]),
            "invalid replay declaration",
        ),
    ];
    for (bad, message) in refused {
        assert_refusal(message, || bad.allocate(&module, &chain, Rounding::Values));
        assert_eq!(
            ChainBindings::alloc(&chain)
                .write_encodings(&module, &bad, |_, _| { panic!("an invalid declaration reached the encoder") }),
            Err(VHEError::Circuit)
        );
    }
}

/// Mutates a retained column for a negative proof test.
pub fn corrupt_saved<BE: Backend, Rg: Ring>(
    trace: &mut Trace<BE, Rg>,
    value: usize,
    corrupt: impl FnOnce(&mut VecZnxBackendMut<'_, BE, Rg>),
) {
    corrupt(&mut trace.saved_mut(value).expect("retained replay value"));
}
