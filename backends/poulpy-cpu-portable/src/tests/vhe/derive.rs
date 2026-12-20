//! Exercise the public default with an observer that records feeds synchronously.
//! The observer never constructs or verifies a proof.

use crate::FFT64Portable as B;
use poulpy_hal::{
    api::ScratchOwnedAlloc,
    layouts::{
        Backend, DataView, Module, Ring, ScratchArena, ScratchOwned, Standard, VecZnx, VecZnxBackendRef, VecZnxBigBackendRef,
        ZnxViewMut, vec_znx_alloc_zeroed, vec_znx_backend_ref,
    },
    source::{PrivateSeed, Source},
};
use poulpy_vhe::{
    Anchor, AnchorLaw, Circuit, CircuitChain, CircuitChainBlock, CircuitFactor, CircuitNode, CircuitOperand, CircuitOperandRole,
    CircuitOutput, CircuitTerm, CircuitValue, CircuitValueKind, CircuitValueLayout, CircuitWire, Digest, Instance, Opening,
    Proof, ProofArena, Prover, ProverBackend, ProverCircuitPrepared, ProverSession, Result, Rounding, Trace, VHESessionDerive,
    VHESessionFeed, Verifier, VerifierCircuitPrepared, VerifierKeys, Wipe,
    capture::{ColumnEvent, ReplayEvent, ReplayPlan},
    oep::{VHEProofImpl, assert_column_storage, assert_derive_operands, assert_module_degree},
};
use std::{
    cell::Cell,
    panic::{AssertUnwindSafe, catch_unwind},
};

#[derive(Default)]
struct Observed {
    feeds: Vec<Feed>,
    stop: bool,
}

impl Wipe for Observed {
    fn wipe(&mut self) {
        self.feeds.clear();
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Feed {
    Value(usize),
    Sample(usize),
    Sum(usize),
    Carry(usize),
}

struct Recording<const R: usize>;
type Model = Recording<0>;
impl<const R: usize> ProverBackend for Recording<R> {
    const WIRE_TAG: u32 = 77;
    const ROUNDING: Rounding = match R {
        1 => Rounding::Sum,
        2 => Rounding::Carry,
        _ => Rounding::Values,
    };
    type Params = ();
    type ProverHandle = ();
    type VerifierHandle = ();
    type ProverCircuit = ();
    type VerifierCircuit = ();
    type Opening = ();
    type Session = Observed;
    type Arena = ();
}
const N: usize = 16;
fn val(kind: CircuitValueKind, size: usize) -> CircuitValue {
    CircuitValue {
        layout: CircuitValueLayout { n: N, base2k: 8, size },
        kind,
    }
}
fn op(role: CircuitOperandRole, start: usize) -> CircuitOperand {
    CircuitOperand { role, start, cols: 1 }
}

// SAFETY: All supported feeds check their borrowed storage and synchronously record only
// public indices. This private fixture has no commitment, proof or verification callers.
unsafe impl<const R: usize> VHEProofImpl<B> for Recording<R> {
    fn vhe_session_feed(
        _: &Prover<Self>,
        m: &Module<B>,
        session: &mut ProverSession<'_, Self>,
        v: usize,
        a: &VecZnxBackendRef<'_, B>,
        col: usize,
    ) {
        assert_module_degree(m, a.n());
        assert_column_storage::<B, i64>(a.data(), a.shape(), col);

        session.accept(v, a, col);
        let state = session.data_mut();
        state.feeds.push(Feed::Value(v));
        assert!(!state.stop, "feed stopped after writing");
    }
    fn vhe_commit(
        _: &Prover<Self>,
        _: &Module<B>,
        _: AnchorLaw,
        _: &mut Anchor,
        _: &mut Opening<Self>,
        _: &[VecZnxBackendRef<'_, B>],
        _: &[CircuitValueLayout],
        _: &mut Source,
        _: &mut ProofArena<Self>,
        _: &mut ScratchArena<'_, B>,
    ) {
        unreachable!()
    }

    fn vhe_session_feed_sampled(
        _: &Prover<Self>,
        m: &Module<B>,
        s: &mut ProverSession<'_, Self>,
        v: usize,
        a: &VecZnxBackendRef<'_, B>,
        col: usize,
        _: &PrivateSeed,
    ) {
        assert_module_degree(m, a.n());
        assert_column_storage::<B, i64>(a.data(), a.shape(), col);
        s.accept_sampled(v, a, col);
        s.data_mut().feeds.push(Feed::Sample(v));
    }
    fn vhe_session_feed_accumulator(
        _: &Prover<Self>,
        _: &Module<B>,
        _: &mut ProverSession<'_, Self>,
        _: usize,
        _: &VecZnxBigBackendRef<'_, B>,
        _: usize,
    ) {
        unreachable!()
    }

    fn vhe_session_feed_accumulator_at(
        _: &Prover<Self>,
        m: &Module<B>,
        s: &mut ProverSession<'_, Self>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, B>,
        col: usize,
        shift: i64,
    ) {
        assert_module_degree(m, a.n());
        assert_column_storage::<B, <B as Backend>::BigWord>(a.data(), a.shape(), col);

        assert_eq!(shift, 0);
        s.accept_padded_accumulator(node, a, col);
        s.data_mut().feeds.push(Feed::Sum(node));
    }
    fn vhe_session_feed_carry(
        _: &Prover<Self>,
        m: &Module<B>,
        s: &mut ProverSession<'_, Self>,
        node: usize,
        q: &VecZnxBackendRef<'_, B>,
        qc: usize,
        rem: Option<(&VecZnxBackendRef<'_, B>, usize)>,
    ) {
        assert_module_degree(m, q.n());
        assert_column_storage::<B, i64>(q.data(), q.shape(), qc);

        if let Some((r, rc)) = rem {
            assert_module_degree(m, r.n());
            assert_column_storage::<B, i64>(r.data(), r.shape(), rc);
        }
        s.accept_carry(node, q, qc, rem);
        s.data_mut().feeds.push(Feed::Carry(node));
    }
    fn vhe_verify_tmp_bytes(_: &Verifier<Self>, _: &Module<B>, _: &[&VerifierCircuitPrepared<Self>], _: &CircuitChain) -> usize {
        unreachable!()
    }
    fn vhe_verify_arena_bytes(
        _: &Verifier<Self>,
        _: &Module<B>,
        _: &[&VerifierCircuitPrepared<Self>],
        _: &CircuitChain,
    ) -> usize {
        unreachable!()
    }
    fn vhe_verify(
        _: &Verifier<Self>,
        _: &Module<B>,
        _: &[&VerifierCircuitPrepared<Self>],
        _: &CircuitChain,
        _: &[&Instance<B>],
        _: &VerifierKeys<B>,
        _: &[&Anchor],
        _: &Proof,
        _: &mut ProofArena<Self>,
        _: &mut ScratchArena<'_, B>,
    ) -> Result<()> {
        unreachable!()
    }
}

#[test]
fn test_derivation_reads_once_checks_before_feeding_and_wipes_on_unwind() {
    let m = Module::<B>::new(16);
    let mut input = val(CircuitValueKind::Public, 2);
    input.layout.n = 8;
    let out = val(CircuitValueKind::Internal, 2);
    let node = |v| CircuitNode {
        terms: vec![CircuitTerm {
            coeff: 1,
            shift: 0,
            rotate: 0,
            factors: vec![CircuitFactor::new(0)],
        }],
        k: 16,
        out: CircuitOutput::Value(v),
    };
    let c: Circuit = Circuit::new(
        vec![input, out, out],
        vec![op(CircuitOperandRole::Input, 0)],
        vec![node(1), node(2)],
    );
    let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
    let pc = ProverCircuitPrepared::<Model>::from_data(c.clone(), Digest::default(), ());
    let pcs = [&pc];
    let prover = Prover::<Model>::from_handle(());
    let mut src = vec_znx_alloc_zeroed::<B, Standard>(16, 2, 4);
    for j in 0..16 {
        src.at_mut(1, 1)[j] = j as i64;
    }
    let trace = Trace::alloc(&m, &c, Rounding::Values);
    let need = prover.vhe_session_derive_tmp_bytes(&m, &c, &trace);
    #[repr(align(8))]
    struct Bytes([u8; 129]);
    let misaligned = Bytes([0; 129]);
    for case in ["short", "missing", "misaligned", "stop", "exact"] {
        let mut a = ProofArena::from_data(0, ());
        let mut sess = ProverSession::from_data(
            &pcs,
            &chain,
            &mut a,
            Observed {
                stop: case == "stop",
                ..Observed::default()
            },
        );
        let mut scratch = ScratchOwned::<B>::alloc(need + 1);
        B::copy_from_host(&mut scratch.data, &vec![0xa5; need + 1]);
        let len = need - usize::from(case == "short");
        let calls = Cell::new(0);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            prover.vhe_session_derive(
                &m,
                &mut sess,
                &trace,
                &|v| {
                    assert_eq!(v, 0);
                    calls.set(calls.get() + 1);
                    if case == "missing" {
                        return None;
                    }
                    if case == "misaligned" {
                        return Some((VecZnx::from_data(&misaligned.0[1..], 8, 1, 2), 0));
                    }
                    Some((
                        vec_znx_backend_ref::<B, Standard>(&src)
                            .window_coeffs(3, 8)
                            .window_limbs(1, 2, 2),
                        1,
                    ))
                },
                &mut scratch.arena().split_at(len).0,
            )
        }));
        let bytes = B::to_host_bytes(&scratch.data);
        let (expected, feeds): (_, &[_]) = match case {
            "short" => (Some("scratch.available() < vhe_session_derive_tmp_bytes"), &[]),
            "missing" => (Some("a value the derivation reads was not given"), &[]),
            "misaligned" => (Some("misaligned coefficient storage"), &[]),
            "stop" => (Some("feed stopped after writing"), &[Feed::Value(1)]),
            _ => (None, &[Feed::Value(1), Feed::Value(2)]),
        };
        let error = outcome.err();
        assert_eq!(
            error.as_ref().map(|err| err
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| err.downcast_ref::<String>().map(String::as_str))
                .unwrap()),
            expected
        );
        assert_eq!(sess.data().feeds, feeds);
        assert_eq!(calls.get(), usize::from(case != "short"));
        let untouched = feeds.is_empty();
        assert!(bytes[..need].iter().all(|&b| b == if untouched { 0xa5 } else { 0 }));
        assert_eq!(bytes[need], 0xa5);
        if untouched {
            assert_eq!(sess.pending(), [0, 1, 2]);
        }
        if case == "exact" {
            assert_eq!(sess.pending(), [0]);
        }
    }
}

#[test]
fn test_manual_results_for_full_width_constants() {
    let m = Module::<B>::new(N as u64);
    let public = val(CircuitValueKind::Public, 1);
    let internal = val(CircuitValueKind::Internal, 1);
    let step = |input, out| CircuitNode {
        terms: vec![CircuitTerm {
            coeff: 1,
            shift: 0,
            rotate: 0,
            factors: vec![CircuitFactor::new(input)],
        }],
        k: 8,
        out,
    };
    let c = Circuit::<Standard>::new(
        vec![public, public, internal, internal, internal],
        vec![op(CircuitOperandRole::Input, 0), op(CircuitOperandRole::Constant, 1)],
        vec![
            step(0, CircuitOutput::Value(2)),
            step(1, CircuitOutput::Digits(3)),
            step(1, CircuitOutput::Value(4)),
        ],
    );
    let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
    let pc = ProverCircuitPrepared::<Model>::from_data(c.clone(), Digest::default(), ());
    let pcs = [&pc];
    let prover = Prover::<Model>::from_handle(());
    let plan = ReplayPlan::default();
    let automatic = Trace::alloc_for_replay(&m, &c, Rounding::Values, &plan);
    let manual = Trace::alloc_for_block_with_manual(&m, &chain, 0, Rounding::Values, &plan, &[3, 4]);
    let query = |t| prover.vhe_session_derive_tmp_bytes(&m, &c, t);
    assert!(query(&manual) < query(&automatic));
    for word in [127, 1 << 61, -(1 << 61), i64::MAX, i64::MIN] {
        let mut src = vec_znx_alloc_zeroed::<B, Standard>(N, 3, 1);
        src.at_mut(1, 0).fill(word);
        // Both one-limb outputs are the centered low byte.
        src.at_mut(2, 0).fill(word as i8 as i64);
        let mut arena = ProofArena::from_data(0, ());
        let mut session = ProverSession::from_data(&pcs, &chain, &mut arena, Observed::default());
        let wide = word.unsigned_abs() > 1 << 61;
        let trace = if wide { &manual } else { &automatic };
        let need = query(trace);
        let mut scratch = ScratchOwned::<B>::alloc(need);
        let mut derive = |session: &mut ProverSession<'_, Model>| {
            prover.vhe_session_derive(
                &m,
                session,
                trace,
                &|v| {
                    assert!(v == 0 || (!wide && v == 1));
                    Some((vec_znx_backend_ref::<B, Standard>(&src), v))
                },
                &mut scratch.arena().split_at(need).0,
            );
        };
        if wide {
            let before = session.pending();
            assert!(catch_unwind(AssertUnwindSafe(|| derive(&mut session))).is_err());
            assert_eq!(session.pending(), before);
            assert!(session.data().feeds.is_empty());
            for v in [4, 3] {
                prover.vhe_session_feed(&m, &mut session, v, &vec_znx_backend_ref::<B, Standard>(&src), 2);
            }
        }
        derive(&mut session);
        assert_eq!(session.pending(), [0, 1]);
        assert_eq!(session.data().feeds.len(), 3);
    }
}

#[test]
fn test_retained_copies_need_no_reader_and_feed_each_pending_value_once() {
    let m = Module::<B>::new(N as u64);
    let private = val(CircuitValueKind::Private { k: 8, bound: None }, 1);
    let node = |value, k, out| CircuitNode {
        terms: vec![CircuitTerm {
            coeff: 1,
            shift: 0,
            rotate: 0,
            factors: vec![CircuitFactor::new(value)],
        }],
        k,
        out,
    };
    let c = Circuit::new(
        vec![private, val(CircuitValueKind::Public, 1), val(CircuitValueKind::Internal, 1)],
        vec![op(CircuitOperandRole::Plaintext, 0), op(CircuitOperandRole::Output, 1)],
        vec![node(0, 0, CircuitOutput::Limbs(1)), node(1, 8, CircuitOutput::Value(2))],
    );
    let plan = ReplayPlan {
        events: vec![ReplayEvent {
            kind: ColumnEvent::Private { base2k: 8, k: 8 },
            ring: Standard::WIRE_TAG,
            n: N,
            size: 1,
            value: Some(0),
            product: None,
        }],
        copies: vec![(1, 0)],
    };
    let trace = Trace::alloc_for_replay(&m, &c, Rounding::Values, &plan);
    assert_eq!(trace.feed_source(1), 0);
    assert!(trace.saved(1).is_some());
    let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
    let pc = ProverCircuitPrepared::<Model>::from_data(c.clone(), Digest::default(), ());
    let prover = Prover::<Model>::from_handle(());
    let pcs = [&pc];
    let mut arena = ProofArena::from_data(0, ());
    let mut session = ProverSession::from_data(&pcs, &chain, &mut arena, Observed::default());
    let bytes = prover.vhe_session_derive_tmp_bytes(&m, &c, &trace);
    let mut scratch = ScratchOwned::<B>::alloc(bytes);
    for pending in [true, false] {
        assert_eq!(assert_derive_operands(&m, &session, &trace), pending);
        prover.vhe_session_derive(
            &m,
            &mut session,
            &trace,
            &|_| panic!("copy read twice"),
            &mut scratch.arena().split_at(bytes).0,
        );
        assert_eq!(session.pending(), [1]);
        assert_eq!(session.data().feeds, [Feed::Value(2), Feed::Value(0)]);
    }
}

#[test]
fn test_sampled_and_raw_witness_feeds_reach_distinct_methods() {
    let m = Module::<B>::new(N as u64);
    let sampled = val(
        CircuitValueKind::Sampled {
            prng: m.prng(),
            eta: 4,
            k: 8,
        },
        1,
    );
    let c = Circuit::new(
        vec![sampled, val(CircuitValueKind::Internal, 1)],
        vec![op(CircuitOperandRole::Noise, 0)],
        vec![CircuitNode {
            terms: vec![CircuitTerm {
                coeff: 1,
                shift: 0,
                rotate: 0,
                factors: vec![CircuitFactor::new(0); 2],
            }],
            k: 8,
            out: CircuitOutput::Value(1),
        }],
    );
    let trace = Trace::alloc(&m, &c, Rounding::Sum);
    let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
    let pc = ProverCircuitPrepared::<Recording<1>>::from_data(c.clone(), Digest::default(), ());
    let pcs = [&pc];
    let prover = Prover::<Recording<1>>::from_handle(());
    let mut arena = ProofArena::from_data(0, ());
    let mut session = ProverSession::from_data(&pcs, &chain, &mut arena, Observed::default());
    let bytes = prover.vhe_session_derive_tmp_bytes(&m, &c, &trace);
    let mut scratch = ScratchOwned::<B>::alloc(bytes);
    prover.vhe_session_derive(&m, &mut session, &trace, &|_| None, &mut scratch.arena().split_at(bytes).0);
    assert_eq!(session.data().feeds, [Feed::Sample(0), Feed::Sum(0), Feed::Value(1)]);
    session.assert_complete();
}

#[test]
fn test_propagated_widths() {
    use CircuitOperandRole::{Input, Output};
    let m = Module::<B>::new(16);
    let x = val(CircuitValueKind::Public, 1);
    let node = |prod| CircuitNode {
        terms: vec![CircuitTerm {
            coeff: if prod { 1 } else { 256 },
            shift: 0,
            rotate: 0,
            factors: vec![CircuitFactor::new(0); if prod { 2 } else { 1 }],
        }],
        k: if prod { 8 } else { 0 },
        out: if prod {
            CircuitOutput::Value(1)
        } else {
            CircuitOutput::Limbs(1)
        },
    };
    let src: Circuit = Circuit::new(vec![x, x], vec![op(Input, 0), op(Output, 1)], vec![node(false)]);
    let dst: Circuit = Circuit::new(
        vec![x, val(CircuitValueKind::Internal, 1)],
        vec![op(Input, 0)],
        vec![node(true)],
    );
    let chain = CircuitChain::new(
        vec![src, dst.clone()],
        vec![
            CircuitChainBlock::new(0, vec![]),
            CircuitChainBlock::new(
                1,
                vec![CircuitWire {
                    block: 0,
                    from: 1,
                    to: 0,
                }],
            ),
        ],
    );
    let pcs = chain
        .circuits()
        .iter()
        .map(|c| ProverCircuitPrepared::<Recording<2>>::from_data(c.clone(), Digest::default(), ()))
        .collect::<Vec<_>>();
    let pcs = [&pcs[0], &pcs[1]];
    let mut arena = ProofArena::from_data(0, ());
    let mut s = ProverSession::from_data(&pcs, &chain, &mut arena, Observed::default());
    let zero = vec_znx_alloc_zeroed::<B, Standard>(16, 1, 1);
    for v in [0, 1] {
        s.accept(v, &zero, 0);
    }
    let p = Prover::<Recording<2>>::from_handle(());
    let narrow = Trace::alloc(&m, &dst, Rounding::Sum);
    let wide = Trace::alloc_for_block(&m, &chain, 1, Rounding::Sum, None);
    assert_eq!(narrow.carry_limbs(0), None);
    assert_eq!(wide.carry_limbs(0), None);
    assert_eq!(narrow.sum(0).unwrap().shape(), wide.sum(0).unwrap().shape());
    assert!(chain.quotient(1, 0).unwrap().size > dst.quotient(0).unwrap().size);
    for (t, expected) in [(&narrow, false), (&wide, true)] {
        let need = p.vhe_session_derive_tmp_bytes(&m, &dst, t);
        let mut scratch = ScratchOwned::<B>::alloc(need);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            p.vhe_session_derive(&m, &mut s, t, &|_| None, &mut scratch.arena().split_at(need).0)
        }));
        assert_eq!(t.quotient(0) == chain.quotient(1, 0), expected);
        assert_eq!(outcome.is_ok(), expected);
        if !expected {
            assert_eq!(
                outcome.unwrap_err().downcast_ref::<&str>(),
                Some(&"trace has the wrong chain carry layout")
            );
            assert_eq!(s.pending_carries(), [0]);
            assert!(s.data().feeds.is_empty());
        }
    }
    assert_eq!(s.data().feeds, [Feed::Carry(0), Feed::Value(1)]);
    s.assert_complete();
}
