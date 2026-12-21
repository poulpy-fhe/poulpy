//! The default of [`vhe_session_derive`](crate::VHESessionDerive::vhe_session_derive) on an arithmetic backend,
//! observed by a proof system that records what it is fed and proves nothing.
//!
//! Each test but [`test_vhe_session_derive_mixed_prngs`] builds its module of degree `params.n`, which must be at
//! least 16, drawing under the PRNG `P`, and runs on the ring `Rg`. Every column a derivation feeds is compared with
//! the one the statement gives, computed on the host or with `poulpy-hal` operations, and every derivation runs on
//! exactly its queried scratch, poisoned.

use std::cell::Cell;

use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAddNoise, VecZnxBigAlloc, VecZnxBigNormalize},
    layouts::{
        Backend, DataView, HostBytesBackend, Module, Ring, RoundingCarry, RoundingWitness, ScratchOwned, Standard, VecZnx,
        VecZnxBackendRef, VecZnxBig, VecZnxBigBackendRef, VecZnxBigToBackendMut, VecZnxBigToBackendRef, ZnxViewMut,
        vec_znx_alloc_zeroed,
    },
    oep::{HalModuleImpl, HalSamplingImpl, HalVecZnxBigImpl, HalVecZnxDftImpl, HalVecZnxImpl},
    prng::PRNG,
    sampling::Noise,
    source::PrivateSeed,
    test_suite::{TestBackend, TestParams, upload_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref},
};

use super::{
    VHETestModule,
    fixtures::{Assignment, Value, accumulator, carry, copy, fill_trace, hal_scratch, node, normalize, operand, term, value},
    poisoned_scratch, refusal,
};
use crate::{
    Circuit, CircuitChain, CircuitChainBlock, CircuitFactor, CircuitNode, CircuitOperandRole as Role, CircuitOutput, CircuitTerm,
    CircuitValueKind as Kind, CircuitWire, Digest, ProofArena, Prover, ProverBackend, ProverCircuitPrepared, ProverSession,
    Rounding, Trace, VHESessionDerive, VHESessionFeed, Wipe,
    capture::{Capturing, ColumnEvent, ReplayEvent, ReplayPlan, RoundingShape, replay_run},
    oep::{VHESessionFeedImpl, assert_column_storage, assert_derive_operands, assert_module_degree},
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

/// A feed, with the bytes of what it was given: a value or a sample as a dense column, the storage of the column
/// of a sum or a carry.
#[derive(Debug, PartialEq, Eq)]
enum Feed {
    Value(usize, Vec<u8>),
    Sample(usize, Vec<u8>),
    // Only the raw sum feed carries an explicit offset, including when it is zero.
    Sum(usize, Option<i64>, Vec<u8>),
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

/// The storage of column `col` of a sum or carry, on the host.
fn column_bytes<B: Backend>(data: &B::BufRef<'_>, cols: usize, col: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; B::len_bytes_ref(data)];
    B::copy_view_to_host(data, &mut bytes);
    let per_col = bytes.len() / cols;
    bytes[col * per_col..(col + 1) * per_col].to_vec()
}

/// The bytes of column `col` of `a` copied into a dense column, whatever the view: what a value feed is given.
fn dense_bytes<B: Backend<ZnxWord = i64> + HalVecZnxImpl<Rg>, Rg: Ring>(
    m: &Module<B>,
    a: &VecZnxBackendRef<'_, B, Rg>,
    col: usize,
) -> Vec<u8> {
    let mut dense = vec_znx_alloc_zeroed::<B, Rg>(a.n(), 1, a.size());
    B::vec_znx_copy(m, &mut vec_znx_backend_mut::<B, Rg>(&mut dense), 0, a, col);
    B::to_host_bytes(dense.data())
}

/// The bytes of a column of one column, on the host.
fn host_bytes<B: Backend, Rg: Ring>(a: &Value<B, Rg>) -> Vec<u8> {
    B::to_host_bytes(a.data())
}

// SAFETY: every feed checks its degree and storage, then accepts, then records public indices and host copies.
// This system commits, proves and verifies nothing.
unsafe impl<const R: usize, BE: Backend<ZnxWord = i64> + HalVecZnxImpl<Rg>, Rg: Ring> VHESessionFeedImpl<BE, Rg>
    for Recording<R>
{
    fn vhe_session_feed(
        _: &Prover<Self>,
        m: &Module<BE>,
        session: &mut ProverSession<'_, Self, Rg>,
        v: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        col: usize,
    ) {
        assert_module_degree(m, a.n());
        assert_column_storage::<BE, i64>(a.data(), a.shape(), col);
        session.record_feed(
            |s| s.accept(v, a, col),
            |s, _| {
                let state = s.data_mut();
                state.feeds.push(Feed::Value(v, dense_bytes(m, a, col)));
                assert!(!state.stop, "feed stopped after writing");
            },
            |_, _| {},
        );
    }

    fn vhe_session_feed_sampled(
        _: &Prover<Self>,
        m: &Module<BE>,
        s: &mut ProverSession<'_, Self, Rg>,
        v: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        col: usize,
        _: &PrivateSeed,
    ) {
        assert_module_degree(m, a.n());
        assert_column_storage::<BE, i64>(a.data(), a.shape(), col);
        s.record_feed(
            |s| s.accept_sampled(v, a, col),
            |s, _| s.data_mut().feeds.push(Feed::Sample(v, dense_bytes(m, a, col))),
            |_, _| {},
        );
    }

    fn vhe_session_feed_accumulator(
        _: &Prover<Self>,
        m: &Module<BE>,
        s: &mut ProverSession<'_, Self, Rg>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, BE, Rg>,
        col: usize,
    ) {
        assert_module_degree(m, a.n());
        assert_column_storage::<BE, BE::BigWord>(a.data(), a.shape(), col);
        s.record_feed(
            |s| s.accept_accumulator(node, a, col),
            |s, _| {
                let column = column_bytes::<BE>(a.data(), a.cols(), col);
                s.data_mut().feeds.push(Feed::Sum(node, None, column));
            },
            |_, _| {},
        );
    }

    fn vhe_session_feed_accumulator_at(
        _: &Prover<Self>,
        m: &Module<BE>,
        s: &mut ProverSession<'_, Self, Rg>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, BE, Rg>,
        col: usize,
        shift: i64,
    ) {
        assert_module_degree(m, a.n());
        assert_column_storage::<BE, BE::BigWord>(a.data(), a.shape(), col);
        s.record_feed(
            |s| s.accept_padded_accumulator(node, a, col),
            |s, _| {
                let column = column_bytes::<BE>(a.data(), a.cols(), col);
                s.data_mut().feeds.push(Feed::Sum(node, Some(shift), column));
            },
            |_, _| {},
        );
    }

    fn vhe_session_feed_carry(
        _: &Prover<Self>,
        m: &Module<BE>,
        s: &mut ProverSession<'_, Self, Rg>,
        node: usize,
        q: &VecZnxBackendRef<'_, BE, Rg>,
        qc: usize,
        rem: Option<(&VecZnxBackendRef<'_, BE, Rg>, usize)>,
    ) {
        assert_module_degree(m, q.n());
        if let Some((r, _)) = rem {
            assert_module_degree(m, r.n());
        }
        assert_column_storage::<BE, i64>(q.data(), q.shape(), qc);
        if let Some((r, rc)) = rem {
            assert_column_storage::<BE, i64>(r.data(), r.shape(), rc);
        }
        s.record_feed(
            |s| s.accept_carry(node, q, qc, rem),
            |s, _| {
                let quotient = column_bytes::<BE>(q.data(), q.cols(), qc);
                let remainder = rem.map(|(r, rc)| column_bytes::<BE>(r.data(), r.cols(), rc));
                s.data_mut().feeds.push(Feed::Carry(node, quotient, remainder));
            },
            |_, _| {},
        );
    }
}

/// A session of `chain`, on prepared circuits of the recording system `P`, waiting for its first block.
struct Sessions<P: ProverBackend, Rg: Ring> {
    prepared: Vec<ProverCircuitPrepared<P, Rg>>,
    arena: ProofArena<P>,
}

impl<P: ProverBackend<ProverCircuit = (), Arena = (), Session = Observed>, Rg: Ring> Sessions<P, Rg> {
    fn new(chain: &CircuitChain<Rg>) -> Self {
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
fn uploaded<B: Backend<ZnxWord = i64>, Rg: Ring>(
    n: usize,
    cols: usize,
    size: usize,
    fill: impl FnOnce(&mut VecZnx<<HostBytesBackend as Backend>::OwnedBuf, i64, Rg>),
) -> VecZnx<B::OwnedBuf, i64, Rg> {
    let mut host = vec_znx_alloc_zeroed::<HostBytesBackend, Rg>(n, cols, size);
    fill(&mut host);
    upload_vec_znx::<B, Rg>(&host)
}

/// A column of degree `n` and one limb holding `word(j)` at coefficient `j`.
fn words<B: Backend<ZnxWord = i64>, Rg: Ring>(n: usize, word: impl Fn(usize) -> i64) -> Value<B, Rg> {
    uploaded::<B, Rg>(n, 1, 1, |host| {
        for (j, coeff) in host.at_mut(0, 0).iter_mut().enumerate() {
            *coeff = word(j);
        }
    })
}

/// An odd word, which no rounding to its limb ties, outside the digit range at most coefficients.
fn odd_word(j: usize) -> i64 {
    2002 * j as i64 - 3997
}

/// What a one-limb value of radix width 8 rounds to at precision 8: the centered low byte of its word.
fn low_byte(word: i64) -> i64 {
    word as i8 as i64
}

/// The value node `node` of `circuit` writes on `values`: its accumulator, as the fixtures compute it, rounded at the
/// precision of the node.
fn rounded<B, Rg: Ring>(m: &Module<B>, circuit: &Circuit<Rg>, node: usize, values: &[Value<B, Rg>]) -> Value<B, Rg>
where
    B: TestBackend<Rg>,
    Module<B>: VHETestModule<B, Rg>,
{
    let CircuitNode { k, out, .. } = &circuit.nodes()[node];
    let layout = circuit.values()[out.value().expect("the node writes a value")].layout;
    let sum = accumulator(m, circuit, node, values);
    let mut res = vec_znx_alloc_zeroed::<B, Rg>(layout.n, 1, layout.size);
    m.vec_znx_big_normalize(
        &mut vec_znx_backend_mut::<B, Rg>(&mut res),
        layout.base2k,
        *k,
        0,
        0,
        &sum.to_backend_ref(),
        circuit.accumulator(node).expect("the node has an accumulator").base2k,
        0,
        None,
        &mut hal_scratch::<B, Rg>(m).borrow(),
    );
    res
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
/// feed, feeds in order the normalization of the window it read, included at the degree of the output, and leaves
/// its scratch erased when a feed unwinds after writing.
pub fn test_vhe_session_derive_reads_once_and_erases<B, P: PRNG, Rg: Ring>(params: &TestParams)
where
    B: TestBackend<Rg> + HalModuleImpl + HalVecZnxBigImpl<Rg> + HalVecZnxDftImpl<Rg> + HalSamplingImpl<P> + 'static,
    Module<B>: VHETestModule<B, Rg>,
{
    let n = params.n;
    let m = Module::<B>::with_prng::<P>(n as u64);
    let mut input = value(n, 8, 2, Kind::Public);
    input.layout.n = n / 2;
    let out = value(n, 8, 2, Kind::Internal);
    let c = Circuit::<Rg>::new(
        vec![input, out, out],
        vec![operand(Role::Input, 0, 1)],
        vec![
            input_node(0, 16, CircuitOutput::Value(1)),
            input_node(0, 16, CircuitOutput::Value(2)),
        ],
    );
    let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
    let mut sessions = Sessions::<Model, Rg>::new(&chain);
    let pcs: Vec<_> = sessions.prepared.iter().collect();
    let prover = Prover::<Model>::from_handle(());
    let src = uploaded::<B, Rg>(n, 2, 4, |host| {
        for j in 0..n {
            host.at_mut(1, 1)[j] = j as i64;
        }
    });
    // The reader gives coefficients 3.. of limbs 1 and 3 of column 1: included at degree n, coefficient i lands at 2i.
    let included = uploaded::<B, Rg>(n, 1, 2, |host| {
        for i in 0..n / 2 {
            host.at_mut(0, 0)[2 * i] = 3 + i as i64;
        }
    });
    let want = host_bytes::<B, Rg>(&normalize::<B, Rg>(
        &m,
        8,
        16,
        2,
        &included,
        8,
        &mut hal_scratch::<B, Rg>(&m).borrow(),
    ));
    // One column of one limb: column 1 lies past it.
    let short = uploaded::<B, Rg>(n / 2, 1, 1, |_| {});
    let past: VecZnxBackendRef<'_, B, Rg> = VecZnx::from_data(B::view(short.data()), n / 2, 2, 2);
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
                            vec_znx_backend_ref::<B, Rg>(&src)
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
        let (expected, feeds): (Option<&str>, Vec<Feed>) = match case {
            "short" => (Some("scratch.available() < vhe_session_derive_tmp_bytes"), vec![]),
            "missing" => (Some("a value the derivation reads was not given"), vec![]),
            "past" => (storage.as_deref(), vec![]),
            "stop" => (Some("feed stopped after writing"), vec![Feed::Value(1, want.clone())]),
            _ => (None, vec![Feed::Value(1, want.clone()), Feed::Value(2, want.clone())]),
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
/// refuses before any feed, with them it derives the rest, the centered low byte of each one-limb input.
pub fn test_vhe_session_derive_manual_full_width_constants<B, P: PRNG, Rg: Ring>(params: &TestParams)
where
    B: TestBackend<Rg> + HalModuleImpl + HalVecZnxBigImpl<Rg> + HalVecZnxDftImpl<Rg> + HalSamplingImpl<P> + 'static,
    Module<B>: VHETestModule<B, Rg>,
{
    let n = params.n;
    let m = Module::<B>::with_prng::<P>(n as u64);
    let public = value(n, 8, 1, Kind::Public);
    let internal = value(n, 8, 1, Kind::Internal);
    let c = Circuit::<Rg>::new(
        vec![public, public, internal, internal, internal],
        vec![operand(Role::Input, 0, 1), operand(Role::Constant, 1, 1)],
        vec![
            input_node(0, 8, CircuitOutput::Value(2)),
            input_node(1, 8, CircuitOutput::Digits(3)),
            input_node(1, 8, CircuitOutput::Value(4)),
        ],
    );
    let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
    let mut sessions = Sessions::<Model, Rg>::new(&chain);
    let pcs: Vec<_> = sessions.prepared.iter().collect();
    let prover = Prover::<Model>::from_handle(());
    let plan = ReplayPlan::default();
    let automatic = Trace::alloc_for_replay(&m, &c, Rounding::Values, &plan);
    let manual = Trace::alloc_for_block_with_manual(&m, &chain, 0, Rounding::Values, &plan, &[3, 4]);
    let checked = plan
        .prepare_for_block(&chain, 0, Rounding::Values, &[3, 4])
        .unwrap()
        .allocate(&m);
    let query = |t| prover.vhe_session_derive_tmp_bytes(&m, &c, t);
    assert_eq!(query(&manual), query(&checked));
    assert!(query(&manual) < query(&automatic));
    let input = host_bytes::<B, Rg>(&words::<B, Rg>(n, |j| low_byte(odd_word(j))));
    for word in [127, 1 << 61, -(1 << 61), i64::MAX, i64::MIN] {
        // Column 0 is the input, column 1 the constant and column 2 its centered low byte.
        let src = uploaded::<B, Rg>(n, 3, 1, |host| {
            for j in 0..n {
                host.at_mut(0, 0)[j] = odd_word(j);
            }
            host.at_mut(1, 0).fill(word);
            host.at_mut(2, 0).fill(low_byte(word));
        });
        let constant = host_bytes::<B, Rg>(&words::<B, Rg>(n, |_| low_byte(word)));
        let mut session = ProverSession::from_data(&pcs, &chain, &mut sessions.arena, Observed::default());
        let wide = word.unsigned_abs() > 1 << 61;
        let trace = if wide { &manual } else { &automatic };
        let need = query(trace);
        let mut scratch = poisoned_scratch::<B>(need);
        let derive = |session: &mut ProverSession<'_, Model, Rg>, scratch: &mut ScratchOwned<B>| {
            refusal(|| {
                prover.vhe_session_derive(
                    &m,
                    session,
                    trace,
                    &|v| {
                        assert!(v == 0 || (!wide && v == 1));
                        Some((vec_znx_backend_ref::<B, Rg>(&src), v))
                    },
                    &mut scratch.arena().split_at(need).0,
                )
            })
        };
        if wide {
            let before = session.pending();
            assert_eq!(
                derive(&mut session, &mut scratch).as_deref(),
                Some("an internal value must be fed before derivation")
            );
            assert_eq!(session.pending(), before);
            assert!(session.data().feeds.is_empty());
            assert!(B::to_host_bytes(&scratch.data)[..need].iter().all(|&b| b == 0xA5));
            for v in [4, 3] {
                prover.vhe_session_feed(&m, &mut session, v, &vec_znx_backend_ref::<B, Rg>(&src), 2);
            }
        }
        assert_eq!(derive(&mut session, &mut scratch), None);
        assert_eq!(session.pending(), [0, 1]);
        assert!(B::to_host_bytes(&scratch.data)[..need].iter().all(|&b| b == 0));
        let fed = |v: usize| Feed::Value(v, if v == 2 { input.clone() } else { constant.clone() });
        let order = if wide { [4, 3, 2] } else { [2, 3, 4] };
        assert_eq!((word, &session.data().feeds), (word, &Vec::from(order.map(fed))));
    }
}

/// A replay trace feeds its retained copies without the reader, each pending value once: the private value as the
/// run left it, and the normalization of its copy.
pub fn test_vhe_session_derive_retained_copies<B, P: PRNG, Rg: Ring>(params: &TestParams)
where
    B: TestBackend<Rg> + HalModuleImpl + HalVecZnxBigImpl<Rg> + HalVecZnxDftImpl<Rg> + HalSamplingImpl<P> + 'static,
    Module<B>: VHETestModule<B, Rg>,
{
    let n = params.n;
    let m = Module::<B>::with_prng::<P>(n as u64);
    let private = value(n, 8, 1, Kind::Private { k: 8, bound: None });
    let c = Circuit::<Rg>::new(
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
            ring: Rg::WIRE_TAG,
            n,
            size: 1,
            value: Some(0),
            product: None,
        }],
        copies: vec![(1, 0)],
    };
    let mut trace = Trace::alloc_for_replay(&m, &c, Rounding::Values, &plan);
    assert_eq!(trace.feed_source(1), 0);
    // The run retained words its normalization changes, so a feed of the copy itself shows.
    let retained = words::<B, Rg>(n, odd_word);
    B::vec_znx_copy(
        &m,
        &mut trace.saved_mut(0).expect("a replay trace retains its private value"),
        0,
        &vec_znx_backend_ref::<B, Rg>(&retained),
        0,
    );
    assert!(trace.saved(1).is_some());
    let normalized = host_bytes::<B, Rg>(&words::<B, Rg>(n, |j| low_byte(odd_word(j))));
    let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
    let mut sessions = Sessions::<Model, Rg>::new(&chain);
    let pcs: Vec<_> = sessions.prepared.iter().collect();
    let prover = Prover::<Model>::from_handle(());
    let mut session = ProverSession::from_data(&pcs, &chain, &mut sessions.arena, Observed::default());
    let bytes = prover.vhe_session_derive_tmp_bytes(&m, &c, &trace);
    let mut scratch = poisoned_scratch::<B>(bytes);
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
        assert_eq!(
            session.data().feeds,
            [
                Feed::Value(2, normalized.clone()),
                Feed::Value(0, host_bytes::<B, Rg>(&retained))
            ]
        );
        assert!(B::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0));
    }
}

/// A sampled value and a kept sum reach their own feeds: the sample drawn again from its seed, then the sum, then
/// the output rounded from it.
pub fn test_vhe_session_derive_sampled_and_raw_feeds<B, P: PRNG, Rg: Ring>(params: &TestParams)
where
    B: TestBackend<Rg> + HalModuleImpl + HalVecZnxBigImpl<Rg> + HalVecZnxDftImpl<Rg> + HalSamplingImpl<P> + 'static,
    Module<B>: VHETestModule<B, Rg>,
{
    let n = params.n;
    let m = Module::<B>::with_prng::<P>(n as u64);
    // Noise of precision 4 puts its square on the bits the output keeps, so the rounding of the output shows.
    let (eta, k) = (4, 4);
    let sampled = value(n, 8, 1, Kind::Sampled { prng: m.prng(), eta, k });
    let c = Circuit::<Rg>::new(
        vec![sampled, value(n, 8, 1, Kind::Internal)],
        vec![operand(Role::Noise, 0, 1)],
        vec![node(vec![term(1, 0, &[(0, 1), (0, 1)])], 8, CircuitOutput::Value(1))],
    );
    // The run drew the noise from its seed, and left its sum and that seed in the trace.
    let seed = PrivateSeed::from([0x29; 32]);
    let mut noise = vec_znx_alloc_zeroed::<B, Rg>(n, 1, 1);
    m.vec_znx_add_noise(
        8,
        k,
        &mut vec_znx_backend_mut::<B, Rg>(&mut noise),
        0,
        Noise::CenteredBinomial { eta },
        &seed,
    );
    let output = rounded(&m, &c, 0, &[copy(&m, &noise), vec_znx_alloc_zeroed::<B, Rg>(n, 1, 1)]);
    let mut values: Assignment<B, Rg> = vec![noise, output].into();
    values.seeds[0] = Some(*seed.as_bytes());
    let mut trace = Trace::alloc(&m, &c, Rounding::Sum);
    fill_trace(&m, &c, &values, &mut trace);
    let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
    let mut sessions = Sessions::<Recording<1>, Rg>::new(&chain);
    let pcs: Vec<_> = sessions.prepared.iter().collect();
    let prover = Prover::<Recording<1>>::from_handle(());
    let mut session = ProverSession::from_data(&pcs, &chain, &mut sessions.arena, Observed::default());
    let bytes = prover.vhe_session_derive_tmp_bytes(&m, &c, &trace);
    let mut scratch = poisoned_scratch::<B>(bytes);
    prover.vhe_session_derive(&m, &mut session, &trace, &|_| None, &mut scratch.arena().split_at(bytes).0);
    let sum = bytes_of_big::<B, Rg>(trace.sum(0).expect("a sum trace keeps the sum"));
    assert_eq!(
        session.data().feeds,
        [
            Feed::Sample(0, host_bytes::<B, Rg>(&values[0])),
            Feed::Sum(0, Some(0), sum.clone()),
            Feed::Value(1, host_bytes::<B, Rg>(&values[1]))
        ]
    );
    assert!(B::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0));
    session.assert_complete();
    drop(session);

    // Supply the same complete accumulator explicitly using the trace slot and the statement node.
    let product = c.product_slots().next().expect("the sampled square");
    let column = trace.sum(product.slot).expect("a sum trace keeps the sum");
    let mut session = ProverSession::from_data(&pcs, &chain, &mut sessions.arena, Observed::default());
    prover.vhe_session_feed_accumulator(&m, &mut session, product.node, &column, 0);
    assert_eq!(session.data().feeds, [Feed::Sum(0, None, sum)]);
}

/// The bytes of column 0 of a wide vector of `B`.
fn bytes_of_big<B: Backend, Rg: Ring>(a: VecZnxBigBackendRef<'_, B, Rg>) -> Vec<u8> {
    let mut bytes = vec![0u8; B::len_bytes_ref(a.data())];
    B::copy_view_to_host(a.data(), &mut bytes);
    bytes.truncate(bytes.len() / a.cols());
    bytes
}

/// A trace allocated for one block of a chain keeps quotients of the width the chain propagates: one of the
/// circuit alone is refused before any feed, and the other gives the carry of its sum at that width, then the
/// output.
pub fn test_vhe_session_derive_propagated_widths<B, P: PRNG, Rg: Ring>(params: &TestParams)
where
    B: TestBackend<Rg> + HalModuleImpl + HalVecZnxBigImpl<Rg> + HalVecZnxDftImpl<Rg> + HalSamplingImpl<P> + 'static,
    Module<B>: VHETestModule<B, Rg>,
{
    let n = params.n;
    let m = Module::<B>::with_prng::<P>(n as u64);
    let x = value(n, 8, 1, Kind::Public);
    let src = Circuit::<Rg>::new(
        vec![x, x],
        vec![operand(Role::Input, 0, 1), operand(Role::Output, 1, 1)],
        vec![node(vec![term(256, 0, &[(0, 1)])], 0, CircuitOutput::Limbs(1))],
    );
    let dst = Circuit::<Rg>::new(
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
    // The first block scales its input by 256 into the input of the second, which rounds its square.
    let small = |j: usize| (j % 7) as i64 - 3;
    let input = words::<B, Rg>(n, small);
    let wired = words::<B, Rg>(n, |j| 256 * small(j));
    let output = rounded(&m, &dst, 0, &[copy(&m, &wired), vec_znx_alloc_zeroed::<B, Rg>(n, 1, 1)]);
    let values: Assignment<B, Rg> = vec![wired, output].into();
    let (quotient, remainder) = carry(&m, &chain, 1, 0, &values);
    let mut sessions = Sessions::<Recording<2>, Rg>::new(&chain);
    let pcs: Vec<_> = sessions.prepared.iter().collect();
    let mut s = ProverSession::from_data(&pcs, &chain, &mut sessions.arena, Observed::default());
    s.accept(0, &input, 0);
    s.accept(1, &values[0], 0);
    let p = Prover::<Recording<2>>::from_handle(());
    let narrow = Trace::alloc(&m, &dst, Rounding::Sum);
    let mut wide = Trace::alloc_for_block(&m, &chain, 1, Rounding::Sum, None);
    fill_trace(&m, &dst, &values, &mut wide);
    assert_eq!(narrow.carry_limbs(0), None);
    assert_eq!(wide.carry_limbs(0), None);
    assert_eq!(narrow.sum(0).unwrap().shape(), wide.sum(0).unwrap().shape());
    assert!(chain.quotient(1, 0).unwrap().size > dst.quotient(0).unwrap().size);
    let product = dst.product_slots().next().unwrap();
    let plan = ReplayPlan {
        events: vec![ReplayEvent {
            kind: ColumnEvent::Round(RoundingShape {
                n,
                res_size: 1,
                res_base2k: 8,
                res_k: 8,
                res_offset: 0,
                a_base2k: 8,
                a_size: 2,
                idft: false,
            }),
            ring: Rg::WIRE_TAG,
            n,
            size: 1,
            value: product.output,
            product: Some(product.slot),
        }],
        copies: vec![],
    };
    let standalone = plan.clone().prepare(&dst, Rounding::Carry, &[]).unwrap();
    let block = plan.prepare_for_block(&chain, 1, Rounding::Carry, &[]).unwrap();
    assert_eq!(standalone.allocate(&m).quotient(product.node), dst.quotient(product.node));
    assert_eq!(block.allocate(&m).quotient(product.node), chain.quotient(1, product.node));
    for (t, expected) in [(&narrow, false), (&wide, true)] {
        let need = p.vhe_session_derive_tmp_bytes(&m, &dst, t);
        let mut scratch = poisoned_scratch::<B>(need);
        let outcome = refusal(|| p.vhe_session_derive(&m, &mut s, t, &|_| None, &mut scratch.arena().split_at(need).0));
        assert_eq!(t.quotient(0) == chain.quotient(1, 0), expected);
        let erased = B::to_host_bytes(&scratch.data)[..need].iter().all(|&b| b == 0);
        if expected {
            assert_eq!(outcome, None);
            assert!(erased);
        } else {
            assert_eq!(outcome.as_deref(), Some("trace has the wrong chain carry layout"));
            assert_eq!(s.pending_carries(), [0]);
            assert!(s.data().feeds.is_empty());
            assert!(B::to_host_bytes(&scratch.data)[..need].iter().all(|&b| b == 0xA5));
        }
    }
    assert_eq!(
        s.data().feeds,
        [
            Feed::Carry(0, host_bytes::<B, Rg>(&quotient), remainder.as_ref().map(host_bytes::<B, Rg>)),
            Feed::Value(1, host_bytes::<B, Rg>(&values[1]))
        ]
    );
    s.assert_complete();
}

/// A raw sum replayed at a signed offset past one limb through the wide normalization of [`Capturing<B>`]: a sum
/// system is fed it with its offset, and a carry system the carry derived from it, which is the carry `B` hands
/// over for that rounding. Both are then fed the output `B` rounds from it.
pub fn test_vhe_session_derive_signed_raw_sums<B, P: PRNG, Rg: Ring>(params: &TestParams)
where
    B: TestBackend<Rg> + HalModuleImpl + HalVecZnxBigImpl<Rg> + HalVecZnxDftImpl<Rg> + HalSamplingImpl<P> + 'static,
    Module<B>: VHETestModule<B, Rg> + VecZnxBigAlloc<B>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    let (n, base2k) = (params.n, params.base2k);
    let m = Module::<B>::with_prng::<P>(n as u64);
    let res_size: usize = 2;
    let width = base2k as i64;
    let mut source = m.source([37; 32]);
    for (shift, a_size, k) in [(-(width + 3), 3, 2 * base2k - 5), (width + 3, 2, 2 * base2k - 5)] {
        let c = Circuit::<Rg>::new(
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
                ring: Rg::WIRE_TAG,
                n,
                size: res_size,
                value: Some(1),
                product: Some(0),
            }],
            copies: vec![],
        };
        let mut small = vec_znx_alloc_zeroed::<B, Rg>(n, 1, a_size);
        <B as HalVecZnxImpl<Rg>>::vec_znx_fill_uniform_source_all(&m, base2k, a_size * base2k, &mut small, &mut source);
        let mut sum = m.vec_znx_big_alloc::<Rg>(n, 1, a_size);
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_from_small(
            &mut sum.to_backend_mut(),
            0,
            &vec_znx_backend_ref::<B, Rg>(&small),
            0,
        );

        // The carry `B` hands over, in the layout a carry trace keeps, and the output it rounds.
        let (quotient_size, remainder_size) = Trace::alloc_for_replay(&m, &c, Rounding::Carry, &plan)
            .carry_limbs(0)
            .expect("a carry trace keeps the carry of its product");
        let mut quotient = vec_znx_alloc_zeroed::<B, Rg>(n, 1, quotient_size);
        let mut remainder = vec_znx_alloc_zeroed::<B, Rg>(n, 1, remainder_size.max(1));
        let mut want = vec_znx_alloc_zeroed::<B, Rg>(n, 1, res_size);
        let carry_bytes = shape.carry_tmp_bytes::<B, Rg>(&m, quotient_size, remainder_size > 0);
        <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize(
            &m,
            &mut vec_znx_backend_mut::<B, Rg>(&mut want),
            base2k,
            k,
            shift,
            0,
            &sum.to_backend_ref(),
            base2k,
            0,
            Some(RoundingWitness::Carry(RoundingCarry {
                quotient: (vec_znx_backend_mut::<B, Rg>(&mut quotient), 0),
                remainder: (remainder_size > 0).then(|| (vec_znx_backend_mut::<B, Rg>(&mut remainder), 0)),
            })),
            &mut ScratchOwned::<B>::alloc(carry_bytes).borrow(),
        );
        let want_carry = (
            B::to_host_bytes(quotient.data()),
            (remainder_size > 0).then(|| B::to_host_bytes(remainder.data())),
        );
        let output = Feed::Value(1, host_bytes::<B, Rg>(&want));

        // The raw sum, replayed on the plain budget of the caller.
        let mut trace = Trace::alloc_for_replay(&m, &c, Rounding::Sum, &plan);
        replay_run(&m, &mut trace, &plan, |marker| {
            let mut out = vec_znx_alloc_zeroed::<B, Rg>(n, 1, res_size);
            let budget = B::vec_znx_big_normalize_tmp_bytes(&m);
            let a = sum.to_backend_ref();
            <Capturing<B> as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize(
                marker,
                &mut vec_znx_backend_mut::<B, Rg>(&mut out),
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
        let raw = bytes_of_big::<B, Rg>(trace.sum(0).expect("a sum trace keeps the sum"));

        let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
        let input = vec_znx_alloc_zeroed::<B, Rg>(n, 1, 1);
        macro_rules! derive {
            ($mode:literal) => {{
                let mut sessions = Sessions::<Recording<$mode>, Rg>::new(&chain);
                let pcs: Vec<_> = sessions.prepared.iter().collect();
                let prover = Prover::<Recording<$mode>>::from_handle(());
                let mut session = ProverSession::from_data(&pcs, &chain, &mut sessions.arena, Observed::default());
                session.accept(0, &input, 0);
                let need = prover.vhe_session_derive_tmp_bytes(&m, &c, &trace);
                let mut scratch = poisoned_scratch::<B>(need);
                prover.vhe_session_derive(
                    &m,
                    &mut session,
                    &trace,
                    &|_| None,
                    &mut scratch.arena().split_at(need).0,
                );
                session.assert_complete();
                assert!(B::to_host_bytes(&scratch.data)[..need].iter().all(|&b| b == 0));
                std::mem::take(&mut session.data_mut().feeds)
            }};
        }
        let feeds = derive!(1);
        assert_eq!(
            (shift, feeds),
            (shift, vec![Feed::Sum(0, Some(shift), raw), output]),
            "a raw sum fed, then the output"
        );
        let feeds = derive!(2);
        let [Feed::Carry(0, quotient, remainder), Feed::Value(1, value)] = feeds.as_slice() else {
            panic!("a carry system is fed the carry, then the output");
        };
        assert_eq!(
            (shift, (quotient.clone(), remainder.clone()), value),
            (shift, want_carry, &host_bytes::<B, Rg>(&want)),
            "a derived carry, then the output"
        );
    }
}

/// A module that draws its noise under another PRNG than its seeds is refused before any feed when a sampled value
/// is pending, the session and the scratch unchanged. `module` is such a module, of degree at least 16, which needs
/// a backend that samples under two PRNGs.
pub fn test_vhe_session_derive_mixed_prngs<B>(module: &Module<B>)
where
    B: TestBackend + HalModuleImpl + HalVecZnxBigImpl + 'static,
{
    assert!(
        module.sampling_prngs().noise != module.prng(),
        "the module draws its noise under the PRNG of its seeds"
    );
    let n = module.n();
    let sampled = value(
        n,
        8,
        1,
        Kind::Sampled {
            prng: module.prng(),
            eta: 4,
            k: 8,
        },
    );
    let c = Circuit::<Standard>::new(vec![sampled], vec![operand(Role::Noise, 0, 1)], vec![]);
    let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, &c, vec![])]);
    let mut sessions = Sessions::<Model, Standard>::new(&chain);
    let pcs: Vec<_> = sessions.prepared.iter().collect();
    let prover = Prover::<Model>::from_handle(());
    let mut session = ProverSession::from_data(&pcs, &chain, &mut sessions.arena, Observed::default());
    let trace = Trace::alloc(module, &c, Rounding::Values);
    let need = prover.vhe_session_derive_tmp_bytes(module, &c, &trace);
    assert!(need > 0);
    let mut scratch = poisoned_scratch::<B>(need);
    let pending = session.pending();
    let outcome =
        refusal(|| prover.vhe_session_derive(module, &mut session, &trace, &|_| None, &mut scratch.arena().split_at(need).0));
    assert_eq!(
        outcome.as_deref(),
        Some("a proven module draws its seeds and its noise under one PRNG")
    );
    assert_eq!(session.pending(), pending);
    assert!(session.data().feeds.is_empty());
    assert!(B::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
}
