//! A prover that can read later blocks before processing the first one. It has no session implementation.

use std::sync::Mutex;

use poulpy_cpu_portable::NTT4x30Portable;
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxCITrace},
    layouts::{
        ConjugateInvariant, Module, Ring, ScratchArena, ScratchOwned, Standard, ZnxView, ZnxViewMut, vec_znx_alloc_zeroed,
        vec_znx_backend_mut, vec_znx_backend_ref,
    },
    source::Source,
    wipe_bytes,
};
use poulpy_vhe::{
    Anchor, CapturedChain, Circuit, CircuitChain, CircuitChainBlock, CircuitOperand, CircuitOperandRole, CircuitValue,
    CircuitValueKind, CircuitValueLayout, CircuitWire, ColumnSource, Digest, Opening, Proof, ProofArena, Prover, ProverBackend,
    ProverCircuitPrepared, Result, RingCircuit, RingFeed, Rounding, VHEError, VHEProveChain, Wipe,
    capture::{Capturing, ChainReplayPlan, ColumnEvent, ColumnMap, ReplayEvent, ReplayPlan},
    oep::{VHEProveChainImpl, assert_column_storage, vhe_prove_chain_preflight},
    test_suite::refusal,
};

type BE = NTT4x30Portable;
const N: usize = 32;
const TMP_BYTES: usize = 64;
const ARENA_BYTES: usize = size_of::<i64>();

#[derive(Debug, PartialEq, Eq)]
enum Visit {
    Mapped,
    Block(usize),
}

struct Workspace {
    word: Vec<u8>,
}

impl Wipe for Workspace {
    fn wipe(&mut self) {
        wipe_bytes(&mut self.word);
    }
}

struct Recording;

fn first<Rg: Ring>(feed: RingFeed<'_, BE>) -> i64 {
    let (a, col) = feed.typed::<Rg>().expect("wrong endpoint ring");
    assert_column_storage::<BE, i64>(a.data(), a.shape(), col);
    a.at(col, 0)[0]
}

impl ProverBackend for Recording {
    const WIRE_TAG: u32 = 77;
    const ROUNDING: Rounding = Rounding::Values;
    const ZERO_KNOWLEDGE: bool = false;
    const TRANSPARENT_TEST_SYSTEM: bool = true;
    type Params = ();
    type ProverHandle = Mutex<Vec<Visit>>;
    type VerifierHandle = ();
    type ProverCircuit = ();
    type VerifierCircuit = ();
    type Opening = ();
    type Session = ();
    type Arena = Workspace;
}

// SAFETY: The probe checks the common preconditions, erases its workspaces and never emits a proof.
unsafe impl VHEProveChainImpl<BE> for Recording {
    fn vhe_prove_chain_tmp_bytes(
        _: &Prover<Self>,
        _: &Module<BE>,
        _: &[&ProverCircuitPrepared<Self>],
        _: &CapturedChain<'_, BE>,
    ) -> usize {
        TMP_BYTES
    }

    fn vhe_prove_chain_arena_bytes(
        _: &Prover<Self>,
        _: &Module<BE>,
        _: &[&ProverCircuitPrepared<Self>],
        _: &CapturedChain<'_, BE>,
    ) -> usize {
        ARENA_BYTES
    }

    fn vhe_prove_chain(
        prover: &Prover<Self>,
        module: &Module<BE>,
        circuits: &[&ProverCircuitPrepared<Self>],
        capture: CapturedChain<'_, BE>,
        anchors: &[&Anchor],
        openings: &[&Opening<Self>],
        _: &mut Source,
        arena: &mut ProofArena<Self>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<Proof> {
        vhe_prove_chain_preflight(prover, module, circuits, &capture, anchors, openings, arena, scratch)?;
        struct Guard<'a>(&'a mut Workspace);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                self.0.wipe();
            }
        }

        let guard = Guard(arena.data_mut());
        scratch.with_wipe(TMP_BYTES, |_| {
            let mut visits = prover.handle().lock().unwrap();
            let fail_early = visits.is_empty();
            // Read both ends of each wire before block zero, with no caller-supplied columns.
            let chain = capture.chain();
            let mut expected = [(1, 2, ColumnMap::RelativeTrace), (2, 3, ColumnMap::Identity)].into_iter();
            for block in 0..chain.blocks().len() {
                for route in chain.column_routes(block) {
                    let ColumnSource::Wire { wire, map } = route.source else {
                        continue;
                    };
                    assert_eq!(expected.next(), Some((wire.block, block, map)));
                    assert_eq!((wire.from, wire.to, route.value), (0, 0, 0));
                    let source = capture.feed(wire.block, wire.from).unwrap();
                    match map {
                        ColumnMap::RelativeTrace => assert_eq!(first::<Standard>(source), 7),
                        ColumnMap::Identity => assert_eq!(first::<ConjugateInvariant>(source), 14),
                        _ => unreachable!(),
                    }
                    let word = first::<ConjugateInvariant>(capture.feed(block, route.value).unwrap());
                    assert_eq!(word, 14);
                    guard.0.word.copy_from_slice(&word.to_ne_bytes());
                }
            }
            assert_eq!(expected.next(), None);
            visits.push(Visit::Mapped);
            capture.try_for_each_block(|block, _, feed| {
                visits.push(Visit::Block(block));
                if block == 0 && fail_early {
                    return Err(VHEError::Proving);
                }
                if block == 3 {
                    // In the consuming run both preceding nonempty traces have now been released.
                    assert_eq!(first::<Standard>(feed(1, 0).unwrap()), 7);
                    assert_eq!(first::<ConjugateInvariant>(feed(3, 0).unwrap()), 14);
                }
                Ok(())
            })?;
            // This probe also stops at finalization so no dummy proof can escape.
            Err(VHEError::Proving)
        })
    }
}

/// Block zero is immediately complete. The last block aliases the image from block two.
fn fixture() -> (CircuitChain, ChainReplayPlan) {
    fn input<Rg: Ring>(n: usize) -> RingCircuit {
        let value = CircuitValue {
            layout: CircuitValueLayout { n, size: 1, base2k: 8 },
            kind: CircuitValueKind::Public,
        };
        let operand = CircuitOperand {
            role: CircuitOperandRole::Input,
            start: 0,
            cols: 1,
        };
        Circuit::<Rg>::new(vec![value], vec![operand], vec![]).into()
    }
    let empty = Circuit::<Standard>::new(vec![], vec![], vec![]);
    let wire = |block| CircuitWire { block, from: 0, to: 0 };
    let map = ColumnMap::RelativeTrace;
    let chain = CircuitChain::new(
        vec![empty.into(), input::<Standard>(N), input::<ConjugateInvariant>(N / 2)],
        vec![
            CircuitChainBlock::new(0, vec![]),
            CircuitChainBlock::new(1, vec![]),
            CircuitChainBlock::new(2, vec![]).mapped(wire(1), map),
            CircuitChainBlock::new(2, vec![wire(2)]),
        ],
    );
    let mut plans = vec![ReplayPlan::default(); 4];
    for (block, kind) in [(1, ColumnEvent::MapInput(map)), (2, ColumnEvent::MapOutput(map))] {
        let circuit = chain.circuit(block);
        plans[block].events.push(ReplayEvent {
            kind,
            ring: circuit.ring(),
            n: circuit.values()[0].layout.n,
            size: 1,
            value: Some(0),
            product: None,
        });
    }
    (
        chain,
        ChainReplayPlan {
            plans,
            order: vec![1, 2],
        },
    )
}

#[test]
fn test_vhe_prove_chain_override() {
    use Visit::{Block, Mapped};
    let module = Module::<BE>::new(N as u64);
    let (chain, plan) = fixture();
    let run = || {
        let mut traces = plan.allocate(&module, &chain, Recording::ROUNDING);
        plan.run(&module, &mut traces, |captured| {
            let mut source = vec_znx_alloc_zeroed::<BE, Standard>(N, 1, 1);
            source.at_mut(0, 0)[0] = 7;
            let mut mapped = vec_znx_alloc_zeroed::<BE, ConjugateInvariant>(N / 2, 1, 1);
            captured.vec_znx_ci_trace(
                &mut vec_znx_backend_mut::<Capturing<BE>, _>(&mut mapped),
                0,
                &vec_znx_backend_ref::<Capturing<BE>, _>(&source),
                0,
            );
        });
        traces
    };
    let traces = run();
    let prover = Prover::<Recording>::from_handle(Mutex::default());
    let prepared: Vec<_> = chain
        .circuits()
        .iter()
        .map(|c| ProverCircuitPrepared::from_data(c, Digest::default(), ()))
        .collect();
    let circuits: Vec<_> = prepared.iter().collect();
    let read = |_, _| None;
    let capture = || CapturedChain::new(&chain, &traces, &read);
    let tmp = prover.vhe_prove_chain_tmp_bytes(&module, &circuits, &capture());
    let bytes = prover.vhe_prove_chain_arena_bytes(&module, &circuits, &capture());
    assert_eq!((tmp, bytes), (TMP_BYTES, ARENA_BYTES));
    let mut scratch = ScratchOwned::<BE>::alloc(tmp);
    scratch.data.fill(0xa5);
    let workspace = |size| ProofArena::from_data(size, Workspace { word: vec![0xa5; size] });
    let mut arena = workspace(bytes);
    let prove = |capture: CapturedChain<'_, BE>, arena: &mut ProofArena<Recording>, scratch: &mut ScratchArena<'_, BE>| {
        prover.vhe_prove_chain(
            &module,
            &circuits,
            capture,
            &[],
            &[],
            &mut module.source([3; 32]),
            arena,
            scratch,
        )
    };
    let mut short = workspace(bytes - 1);
    assert_eq!(
        refusal(|| prove(capture(), &mut short, &mut scratch.borrow())).as_deref(),
        Some("the proof arena is smaller than the operation requires")
    );
    assert_eq!(
        refusal(|| prove(capture(), &mut arena, &mut scratch.borrow().split_at(tmp - 1).0)).as_deref(),
        Some("scratch.available() < vhe_prove_chain_tmp_bytes")
    );
    assert!(prover.handle().lock().unwrap().is_empty());
    assert_eq!(short.data_mut().word, [0xa5; ARENA_BYTES - 1]);
    assert_eq!(arena.data_mut().word, [0xa5; ARENA_BYTES]);
    assert_eq!(scratch.data[..tmp], [0xa5; TMP_BYTES]);
    assert_eq!(
        prove(capture(), &mut arena, &mut scratch.borrow().split_at(tmp).0).err(),
        Some(VHEError::Proving)
    );
    assert_eq!(*prover.handle().lock().unwrap(), [Mapped, Block(0)]);
    assert_eq!(arena.data_mut().word, [0; ARENA_BYTES]);
    assert_eq!(scratch.data[..tmp], [0; TMP_BYTES]);

    scratch.data.fill(0xa5);
    let checkpoints = chain.checkpoints(&traces);
    let read = |_, _| None;
    // Identical values and routes from another run do not belong to these checkpoints.
    let other = run();
    assert_eq!(
        refusal(|| CapturedChain::from_owned(&chain, other, &checkpoints, &read)).as_deref(),
        Some("checkpoints do not belong to these traces")
    );
    let owned = CapturedChain::from_owned(&chain, traces, &checkpoints, &read);
    assert_eq!(
        prove(owned, &mut arena, &mut scratch.borrow().split_at(tmp).0).err(),
        Some(VHEError::Proving)
    );
    assert_eq!(
        *prover.handle().lock().unwrap(),
        [Mapped, Block(0), Mapped, Block(0), Block(1), Block(2), Block(3)]
    );
    assert_eq!(arena.data_mut().word, [0; ARENA_BYTES]);
    assert_eq!(scratch.data[..tmp], [0; TMP_BYTES]);
}
