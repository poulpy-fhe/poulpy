//! The default of [`vhe_session_derive`](crate::VHESessionDerive::vhe_session_derive) on an arithmetic backend,
//! observed by a proof system that records what it is fed and proves nothing.
//!
//! Each test builds its module of degree `params.n`, which must be at least 16.

use std::{
    cell::Cell,
    panic::{AssertUnwindSafe, catch_unwind},
};

use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxBigAlloc},
    layouts::{
        Backend, DataView, HostBytesBackend, Module, Ring, RoundingCarry, RoundingWitness, ScratchArena, ScratchOwned, Standard,
        VecZnx, VecZnxBackendRef, VecZnxBig, VecZnxBigBackendRef, VecZnxBigToBackendMut, VecZnxBigToBackendRef, ZnxViewMut,
        vec_znx_alloc_zeroed,
    },
    oep::{HalModuleImpl, HalVecZnxBigImpl, HalVecZnxDftImpl, HalVecZnxImpl},
    source::{PrivateSeed, Source},
    test_suite::{TestParams, upload_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref},
};

use super::{
    fixtures::{node, operand, term, value},
    poisoned_scratch, refusal,
};
use crate::{
    Anchor, AnchorLaw, Circuit, CircuitChain, CircuitChainBlock, CircuitFactor, CircuitNode, CircuitOperandRole as Role,
    CircuitOutput, CircuitTerm, CircuitValueKind as Kind, CircuitValueLayout, CircuitWire, Digest, Instance, Opening, Proof,
    ProofArena, Prover, ProverBackend, ProverCircuitPrepared, ProverSession, Result, Rounding, Trace, VHESessionDerive,
    VHESessionFeed, Verifier, VerifierCircuitPrepared, VerifierKeys, Wipe,
    capture::{Capturing, ColumnEvent, ReplayEvent, ReplayPlan, RoundingShape, replay_run},
    oep::{VHEProofImpl, assert_column_storage, assert_derive_operands, assert_module_degree},
};

/// What a [`Recording`] system was fed, in order, and whether its next value feed panics after writing.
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

/// A feed, with the bytes of the columns of a sum or a carry.
#[derive(Debug, PartialEq, Eq)]
enum Feed {
    Value(usize),
    Sample(usize),
    Sum(usize, i64, Vec<u8>),
    Carry(usize, Vec<u8>, Option<Vec<u8>>),
}

/// A transparent proof system that records its feeds: values in mode 0, sums in mode 1, carries in mode 2.
struct Recording<const R: usize>;

impl<const R: usize> ProverBackend for Recording<R> {
    const WIRE_TAG: u32 = 77;
    const ZERO_KNOWLEDGE: bool = false;
    const TRANSPARENT_TEST_SYSTEM: bool = true;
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

type Model = Recording<0>;

/// The bytes of column `col` of `a`, on the host.
fn column_bytes<B: Backend, Rg: Ring>(a: &VecZnx<B::BufRef<'_>, B::ZnxWord, Rg>, col: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; B::len_bytes_ref(a.data())];
    B::copy_view_to_host(a.data(), &mut bytes);
    let per_col = bytes.len() / a.cols();
    bytes[col * per_col..(col + 1) * per_col].to_vec()
}

// SAFETY: every feed checks its degree and storage, then accepts, then records public indices and host copies.
// This system commits, proves and verifies nothing.
unsafe impl<const R: usize, BE: Backend<ZnxWord = i64>> VHEProofImpl<BE> for Recording<R> {
    fn vhe_session_feed(
        _: &Prover<Self>,
        m: &Module<BE>,
        session: &mut ProverSession<'_, Self>,
        v: usize,
        a: &VecZnxBackendRef<'_, BE>,
        col: usize,
    ) {
        assert_module_degree(m, a.n());
        assert_column_storage::<BE, i64>(a.data(), a.shape(), col);
        session.accept(v, a, col);
        let state = session.data_mut();
        state.feeds.push(Feed::Value(v));
        assert!(!state.stop, "feed stopped after writing");
    }

    fn vhe_commit(
        _: &Prover<Self>,
        _: &Module<BE>,
        _: AnchorLaw,
        _: &mut Anchor,
        _: &mut Opening<Self>,
        _: &[VecZnxBackendRef<'_, BE>],
        _: &[CircuitValueLayout],
        _: &mut Source,
        _: &mut ProofArena<Self>,
        _: &mut ScratchArena<'_, BE>,
    ) {
        unreachable!("a recording system commits nothing")
    }

    fn vhe_session_feed_sampled(
        _: &Prover<Self>,
        m: &Module<BE>,
        s: &mut ProverSession<'_, Self>,
        v: usize,
        a: &VecZnxBackendRef<'_, BE>,
        col: usize,
        _: &PrivateSeed,
    ) {
        assert_module_degree(m, a.n());
        assert_column_storage::<BE, i64>(a.data(), a.shape(), col);
        s.accept_sampled(v, a, col);
        s.data_mut().feeds.push(Feed::Sample(v));
    }

    fn vhe_session_feed_accumulator(
        _: &Prover<Self>,
        _: &Module<BE>,
        _: &mut ProverSession<'_, Self>,
        _: usize,
        _: &VecZnxBigBackendRef<'_, BE>,
        _: usize,
    ) {
        unreachable!("the default feeds every sum with its offset")
    }

    fn vhe_session_feed_accumulator_at(
        _: &Prover<Self>,
        m: &Module<BE>,
        s: &mut ProverSession<'_, Self>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, BE>,
        col: usize,
        shift: i64,
    ) {
        assert_module_degree(m, a.n());
        assert_column_storage::<BE, BE::BigWord>(a.data(), a.shape(), col);
        s.accept_padded_accumulator(node, a, col);
        let mut bytes = vec![0u8; BE::len_bytes_ref(a.data())];
        BE::copy_view_to_host(a.data(), &mut bytes);
        let per_col = bytes.len() / a.cols();
        let column = bytes[col * per_col..(col + 1) * per_col].to_vec();
        s.data_mut().feeds.push(Feed::Sum(node, shift, column));
    }

    fn vhe_session_feed_carry(
        _: &Prover<Self>,
        m: &Module<BE>,
        s: &mut ProverSession<'_, Self>,
        node: usize,
        q: &VecZnxBackendRef<'_, BE>,
        qc: usize,
        rem: Option<(&VecZnxBackendRef<'_, BE>, usize)>,
    ) {
        assert_module_degree(m, q.n());
        assert_column_storage::<BE, i64>(q.data(), q.shape(), qc);
        if let Some((r, rc)) = rem {
            assert_module_degree(m, r.n());
            assert_column_storage::<BE, i64>(r.data(), r.shape(), rc);
        }
        s.accept_carry(node, q, qc, rem);
        let (quotient, remainder) = (
            column_bytes::<BE, Standard>(q, qc),
            rem.map(|(r, rc)| column_bytes::<BE, Standard>(r, rc)),
        );
        s.data_mut().feeds.push(Feed::Carry(node, quotient, remainder));
    }

    fn vhe_verify_tmp_bytes(_: &Verifier<Self>, _: &Module<BE>, _: &[&VerifierCircuitPrepared<Self>], _: &CircuitChain) -> usize {
        unreachable!("a recording system verifies nothing")
    }

    fn vhe_verify_arena_bytes(
        _: &Verifier<Self>,
        _: &Module<BE>,
        _: &[&VerifierCircuitPrepared<Self>],
        _: &CircuitChain,
    ) -> usize {
        unreachable!("a recording system verifies nothing")
    }

    fn vhe_verify(
        _: &Verifier<Self>,
        _: &Module<BE>,
        _: &[&VerifierCircuitPrepared<Self>],
        _: &CircuitChain,
        _: &[&Instance<BE>],
        _: &VerifierKeys<BE>,
        _: &[&Anchor],
        _: &Proof,
        _: &mut ProofArena<Self>,
        _: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        unreachable!("a recording system verifies nothing")
    }
}

/// A session of `chain`, on prepared circuits of the recording system `P`, waiting for its first block.
struct Sessions<P: ProverBackend> {
    prepared: Vec<ProverCircuitPrepared<P>>,
    arena: ProofArena<P>,
}

impl<P: ProverBackend<ProverCircuit = (), Arena = (), Session = Observed>> Sessions<P> {
    fn new(chain: &CircuitChain) -> Self {
        Self {
            prepared: chain
                .circuits()
                .iter()
                .map(|c| ProverCircuitPrepared::from_data(c.clone(), Digest::default(), ()))
                .collect(),
            arena: ProofArena::from_data(0, ()),
        }
    }
}

/// A vector of `B` holding the host words `fill` writes.
fn uploaded<B: Backend<ZnxWord = i64>>(
    n: usize,
    cols: usize,
    size: usize,
    fill: impl FnOnce(&mut VecZnx<<HostBytesBackend as Backend>::OwnedBuf, i64, Standard>),
) -> VecZnx<B::OwnedBuf, i64, Standard> {
    let mut host = vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(n, cols, size);
    fill(&mut host);
    upload_vec_znx::<B, Standard>(&host)
}

fn input_node(input: usize, k: usize, out: CircuitOutput) -> CircuitNode {
    CircuitNode {
        terms: vec![CircuitTerm {
            coeff: 1,
            shift: 0,
            rotate: 0,
            factors: vec![CircuitFactor::new(input)],
        }],
        k,
        out,
    }
}

/// The default reads each value it needs once, checks the scratch, the reader and the storage it reads before any
/// feed, feeds in order, and leaves its scratch erased when a feed unwinds after writing.
pub fn test_vhe_session_derive_reads_once_and_erases<B>(params: &TestParams)
where
    B: Backend<ZnxWord = i64> + HalModuleImpl + HalVecZnxImpl + HalVecZnxBigImpl + 'static,
{
    let n = params.n;
    let m = Module::<B>::new(n as u64);
    let mut input = value(n, 8, 2, Kind::Public);
    input.layout.n = n / 2;
    let out = value(n, 8, 2, Kind::Internal);
    let c: Circuit = Circuit::new(
        vec![input, out, out],
        vec![operand(Role::Input, 0, 1)],
        vec![
            input_node(0, 16, CircuitOutput::Value(1)),
            input_node(0, 16, CircuitOutput::Value(2)),
        ],
    );
    let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
    let mut sessions = Sessions::<Model>::new(&chain);
    let pcs: Vec<_> = sessions.prepared.iter().collect();
    let prover = Prover::<Model>::from_handle(());
    let src = uploaded::<B>(n, 2, 4, |host| {
        for j in 0..n {
            host.at_mut(1, 1)[j] = j as i64;
        }
    });
    // One column of one limb: column 1 lies past it.
    let short = uploaded::<B>(n / 2, 1, 1, |_| {});
    let past: VecZnxBackendRef<'_, B> = VecZnx::from_data(B::view(short.data()), n / 2, 2, 2);
    let storage = refusal(|| assert_column_storage::<B, i64>(past.data(), past.shape(), 1));
    assert!(storage.is_some(), "the backend reads past the buffer of a vector");
    let trace = Trace::alloc(&m, &c, Rounding::Values);
    let need = prover.vhe_session_derive_tmp_bytes(&m, &c, &trace);
    for case in ["short", "missing", "past", "stop", "exact"] {
        let mut session = ProverSession::from_data(
            &pcs,
            &chain,
            &mut sessions.arena,
            Observed {
                stop: case == "stop",
                ..Observed::default()
            },
        );
        let mut scratch = poisoned_scratch::<B>(need + 1);
        let len = need - usize::from(case == "short");
        let calls = Cell::new(0);
        let outcome = refusal(|| {
            prover.vhe_session_derive(
                &m,
                &mut session,
                &trace,
                &|v| {
                    assert_eq!(v, 0);
                    calls.set(calls.get() + 1);
                    match case {
                        "missing" => None,
                        "past" => Some((VecZnx::from_data(B::view(short.data()), n / 2, 2, 2), 1)),
                        _ => Some((
                            vec_znx_backend_ref::<B, Standard>(&src)
                                .window_coeffs(3, n / 2)
                                .window_limbs(1, 2, 2),
                            1,
                        )),
                    }
                },
                &mut scratch.arena().split_at(len).0,
            )
        });
        let bytes = B::to_host_bytes(&scratch.data);
        let (expected, feeds): (Option<&str>, &[Feed]) = match case {
            "short" => (Some("scratch.available() < vhe_session_derive_tmp_bytes"), &[]),
            "missing" => (Some("a value the derivation reads was not given"), &[]),
            "past" => (storage.as_deref(), &[]),
            "stop" => (Some("feed stopped after writing"), &[Feed::Value(1)]),
            _ => (None, &[Feed::Value(1), Feed::Value(2)]),
        };
        assert_eq!((case, outcome.as_deref()), (case, expected));
        assert_eq!(session.data().feeds, feeds);
        assert_eq!(calls.get(), usize::from(case != "short"));
        let untouched = feeds.is_empty();
        assert!(bytes[..need].iter().all(|&b| b == if untouched { 0xa5 } else { 0 }));
        assert_eq!(bytes[need], 0xa5);
        if untouched {
            assert_eq!(session.pending(), [0, 1, 2]);
        }
        if case == "exact" {
            assert_eq!(session.pending(), [0]);
        }
    }
}

/// Manual results let the default feed full-width constants its narrow kernels cannot derive: without them it
/// refuses before any feed, with them it derives the rest.
pub fn test_vhe_session_derive_manual_full_width_constants<B>(params: &TestParams)
where
    B: Backend<ZnxWord = i64> + HalModuleImpl + HalVecZnxImpl + HalVecZnxDftImpl + 'static,
{
    let n = params.n;
    let m = Module::<B>::new(n as u64);
    let public = value(n, 8, 1, Kind::Public);
    let internal = value(n, 8, 1, Kind::Internal);
    let c = Circuit::<Standard>::new(
        vec![public, public, internal, internal, internal],
        vec![operand(Role::Input, 0, 1), operand(Role::Constant, 1, 1)],
        vec![
            input_node(0, 8, CircuitOutput::Value(2)),
            input_node(1, 8, CircuitOutput::Digits(3)),
            input_node(1, 8, CircuitOutput::Value(4)),
        ],
    );
    let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
    let mut sessions = Sessions::<Model>::new(&chain);
    let pcs: Vec<_> = sessions.prepared.iter().collect();
    let prover = Prover::<Model>::from_handle(());
    let plan = ReplayPlan::default();
    let automatic = Trace::alloc_for_replay(&m, &c, Rounding::Values, &plan);
    let manual = Trace::alloc_for_block_with_manual(&m, &chain, 0, Rounding::Values, &plan, &[3, 4]);
    let query = |t| prover.vhe_session_derive_tmp_bytes(&m, &c, t);
    assert!(query(&manual) < query(&automatic));
    for word in [127, 1 << 61, -(1 << 61), i64::MAX, i64::MIN] {
        // Both one-limb outputs are the centered low byte.
        let src = uploaded::<B>(n, 3, 1, |host| {
            host.at_mut(1, 0).fill(word);
            host.at_mut(2, 0).fill(word as i8 as i64);
        });
        let mut session = ProverSession::from_data(&pcs, &chain, &mut sessions.arena, Observed::default());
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

/// A replay trace feeds its retained copies without the reader, each pending value once.
pub fn test_vhe_session_derive_retained_copies<B>(params: &TestParams)
where
    B: Backend<ZnxWord = i64> + HalModuleImpl + HalVecZnxImpl + HalVecZnxDftImpl + 'static,
{
    let n = params.n;
    let m = Module::<B>::new(n as u64);
    let private = value(n, 8, 1, Kind::Private { k: 8, bound: None });
    let c = Circuit::new(
        vec![private, value(n, 8, 1, Kind::Public), value(n, 8, 1, Kind::Internal)],
        vec![operand(Role::Plaintext, 0, 1), operand(Role::Output, 1, 1)],
        vec![
            input_node(0, 0, CircuitOutput::Limbs(1)),
            input_node(1, 8, CircuitOutput::Value(2)),
        ],
    );
    let plan = ReplayPlan {
        events: vec![ReplayEvent {
            kind: ColumnEvent::Private { base2k: 8, k: 8 },
            ring: Standard::WIRE_TAG,
            n,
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
    let mut sessions = Sessions::<Model>::new(&chain);
    let pcs: Vec<_> = sessions.prepared.iter().collect();
    let prover = Prover::<Model>::from_handle(());
    let mut session = ProverSession::from_data(&pcs, &chain, &mut sessions.arena, Observed::default());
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

/// A sampled value and a kept sum reach their own feeds: the sample, then the sum, then the output.
pub fn test_vhe_session_derive_sampled_and_raw_feeds<B>(params: &TestParams)
where
    B: Backend<ZnxWord = i64> + HalModuleImpl + HalVecZnxImpl + HalVecZnxDftImpl + 'static,
{
    let n = params.n;
    let m = Module::<B>::new(n as u64);
    let sampled = value(
        n,
        8,
        1,
        Kind::Sampled {
            prng: m.prng(),
            eta: 4,
            k: 8,
        },
    );
    let c = Circuit::new(
        vec![sampled, value(n, 8, 1, Kind::Internal)],
        vec![operand(Role::Noise, 0, 1)],
        vec![node(vec![term(1, 0, &[(0, 1), (0, 1)])], 8, CircuitOutput::Value(1))],
    );
    let trace = Trace::alloc(&m, &c, Rounding::Sum);
    let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
    let mut sessions = Sessions::<Recording<1>>::new(&chain);
    let pcs: Vec<_> = sessions.prepared.iter().collect();
    let prover = Prover::<Recording<1>>::from_handle(());
    let mut session = ProverSession::from_data(&pcs, &chain, &mut sessions.arena, Observed::default());
    let bytes = prover.vhe_session_derive_tmp_bytes(&m, &c, &trace);
    let mut scratch = ScratchOwned::<B>::alloc(bytes);
    prover.vhe_session_derive(&m, &mut session, &trace, &|_| None, &mut scratch.arena().split_at(bytes).0);
    let sum = bytes_of_big::<B>(trace.sum(0).expect("a sum trace keeps the sum"));
    assert_eq!(session.data().feeds, [Feed::Sample(0), Feed::Sum(0, 0, sum), Feed::Value(1)]);
    session.assert_complete();
}

/// The bytes of column 0 of a wide vector of `B`.
fn bytes_of_big<B: Backend>(a: VecZnxBigBackendRef<'_, B>) -> Vec<u8> {
    let mut bytes = vec![0u8; B::len_bytes_ref(a.data())];
    B::copy_view_to_host(a.data(), &mut bytes);
    bytes.truncate(bytes.len() / a.cols());
    bytes
}

/// A trace allocated for one block of a chain keeps quotients of the width the chain propagates: one of the
/// circuit alone is refused before any feed.
pub fn test_vhe_session_derive_propagated_widths<B>(params: &TestParams)
where
    B: Backend<ZnxWord = i64> + HalModuleImpl + HalVecZnxImpl + HalVecZnxDftImpl + 'static,
{
    let n = params.n;
    let m = Module::<B>::new(n as u64);
    let x = value(n, 8, 1, Kind::Public);
    let src: Circuit = Circuit::new(
        vec![x, x],
        vec![operand(Role::Input, 0, 1), operand(Role::Output, 1, 1)],
        vec![node(vec![term(256, 0, &[(0, 1)])], 0, CircuitOutput::Limbs(1))],
    );
    let dst: Circuit = Circuit::new(
        vec![x, value(n, 8, 1, Kind::Internal)],
        vec![operand(Role::Input, 0, 1)],
        vec![node(vec![term(1, 0, &[(0, 1), (0, 1)])], 8, CircuitOutput::Value(1))],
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
    let mut sessions = Sessions::<Recording<2>>::new(&chain);
    let pcs: Vec<_> = sessions.prepared.iter().collect();
    let mut s = ProverSession::from_data(&pcs, &chain, &mut sessions.arena, Observed::default());
    let zero = vec_znx_alloc_zeroed::<B, Standard>(n, 1, 1);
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
        let outcome = refusal(|| p.vhe_session_derive(&m, &mut s, t, &|_| None, &mut scratch.arena().split_at(need).0));
        assert_eq!(t.quotient(0) == chain.quotient(1, 0), expected);
        if expected {
            assert_eq!(outcome, None);
        } else {
            assert_eq!(outcome.as_deref(), Some("trace has the wrong chain carry layout"));
            assert_eq!(s.pending_carries(), [0]);
            assert!(s.data().feeds.is_empty());
        }
    }
    assert!(matches!(s.data().feeds.as_slice(), [Feed::Carry(0, ..), Feed::Value(1)]));
    s.assert_complete();
}

/// A raw sum replayed at a signed offset past one limb through the wide normalization of [`Capturing<B>`]: a sum
/// system is fed it with its offset, and a carry system the carry derived from it, which is the carry `B` hands
/// over for that rounding.
pub fn test_vhe_session_derive_signed_raw_sums<B>(params: &TestParams)
where
    B: Backend<ZnxWord = i64> + HalModuleImpl + HalVecZnxImpl + HalVecZnxDftImpl + 'static,
    Module<B>: VecZnxBigAlloc<B>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    let (n, base2k) = (params.n, params.base2k);
    let m = Module::<B>::new(n as u64);
    let res_size: usize = 2;
    let width = base2k as i64;
    let mut source = m.source([37; 32]);
    for (shift, a_size, k) in [(-(width + 3), 3, 2 * base2k - 5), (width + 3, 2, 2 * base2k - 5)] {
        let c = Circuit::<Standard>::new(
            vec![value(n, base2k, 1, Kind::Public), value(n, base2k, res_size, Kind::Internal)],
            vec![operand(Role::Input, 0, 1)],
            vec![node(vec![term(1, shift, &[(0, 1), (0, 1)])], k, CircuitOutput::Value(1))],
        );
        let shape = RoundingShape {
            n,
            res_size,
            res_base2k: base2k,
            res_k: k,
            res_offset: shift,
            a_size,
            a_base2k: base2k,
            idft: false,
        };
        let plan = ReplayPlan {
            events: vec![ReplayEvent {
                kind: ColumnEvent::Round(shape),
                ring: Standard::WIRE_TAG,
                n,
                size: res_size,
                value: Some(1),
                product: Some(0),
            }],
            copies: vec![],
        };
        let mut small = vec_znx_alloc_zeroed::<B, Standard>(n, 1, a_size);
        B::vec_znx_fill_uniform_source_all(&m, base2k, a_size * base2k, &mut small, &mut source);
        let mut sum = m.vec_znx_big_alloc::<Standard>(n, 1, a_size);
        B::vec_znx_big_from_small(&mut sum.to_backend_mut(), 0, &vec_znx_backend_ref::<B, Standard>(&small), 0);

        // The carry `B` hands over, in the layout a carry trace keeps.
        let (quotient_size, remainder_size) = Trace::alloc_for_replay(&m, &c, Rounding::Carry, &plan)
            .carry_limbs(0)
            .expect("a carry trace keeps the carry of its product");
        let mut quotient = vec_znx_alloc_zeroed::<B, Standard>(n, 1, quotient_size);
        let mut remainder = vec_znx_alloc_zeroed::<B, Standard>(n, 1, remainder_size.max(1));
        let mut want = vec_znx_alloc_zeroed::<B, Standard>(n, 1, res_size);
        let carry_bytes = shape.carry_tmp_bytes::<B, Standard>(&m, quotient_size, remainder_size > 0);
        B::vec_znx_big_normalize(
            &m,
            &mut vec_znx_backend_mut::<B, Standard>(&mut want),
            base2k,
            k,
            shift,
            0,
            &sum.to_backend_ref(),
            base2k,
            0,
            Some(RoundingWitness::Carry(RoundingCarry {
                quotient: (vec_znx_backend_mut::<B, Standard>(&mut quotient), 0),
                remainder: (remainder_size > 0).then(|| (vec_znx_backend_mut::<B, Standard>(&mut remainder), 0)),
            })),
            &mut ScratchOwned::<B>::alloc(carry_bytes).borrow(),
        );
        let want_carry = (
            B::to_host_bytes(quotient.data()),
            (remainder_size > 0).then(|| B::to_host_bytes(remainder.data())),
        );

        // The raw sum, replayed on the plain budget of the caller.
        let mut trace = Trace::alloc_for_replay(&m, &c, Rounding::Sum, &plan);
        replay_run(&m, &mut trace, &plan, |marker| {
            let mut out = vec_znx_alloc_zeroed::<B, Standard>(n, 1, res_size);
            let budget = B::vec_znx_big_normalize_tmp_bytes(&m);
            let a = sum.to_backend_ref();
            <Capturing<B> as HalVecZnxBigImpl>::vec_znx_big_normalize(
                marker,
                &mut vec_znx_backend_mut::<B, Standard>(&mut out),
                base2k,
                k,
                shift,
                0,
                &VecZnxBig::from_shape(B::view_ref(a.data()), a.shape()),
                base2k,
                0,
                None,
                &mut ScratchOwned::<Capturing<B>>::alloc(budget).borrow(),
            );
        });
        assert_eq!(trace.sum_offset(0), shift);
        let raw = bytes_of_big::<B>(trace.sum(0).expect("a sum trace keeps the sum"));

        let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
        let input = vec_znx_alloc_zeroed::<B, Standard>(n, 1, 1);
        macro_rules! derive {
            ($mode:literal) => {{
                let mut sessions = Sessions::<Recording<$mode>>::new(&chain);
                let pcs: Vec<_> = sessions.prepared.iter().collect();
                let prover = Prover::<Recording<$mode>>::from_handle(());
                let mut session = ProverSession::from_data(&pcs, &chain, &mut sessions.arena, Observed::default());
                session.accept(0, &input, 0);
                let need = prover.vhe_session_derive_tmp_bytes(&m, &c, &trace);
                let mut scratch = ScratchOwned::<B>::alloc(need);
                prover.vhe_session_derive(
                    &m,
                    &mut session,
                    &trace,
                    &|_| None,
                    &mut scratch.arena().split_at(need).0,
                );
                session.assert_complete();
                std::mem::take(&mut session.data_mut().feeds)
            }};
        }
        let feeds = derive!(1);
        assert_eq!(
            (shift, &feeds[..1]),
            (shift, &[Feed::Sum(0, shift, raw)][..]),
            "a raw sum fed"
        );
        let feeds = derive!(2);
        let [Feed::Carry(0, quotient, remainder), Feed::Value(1)] = feeds.as_slice() else {
            panic!("a carry system is fed the carry, then the output");
        };
        assert_eq!(
            (shift, (quotient.clone(), remainder.clone())),
            (shift, want_carry),
            "a derived carry"
        );
    }
}
