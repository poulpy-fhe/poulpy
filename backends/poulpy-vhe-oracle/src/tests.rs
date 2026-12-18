//! The `poulpy-vhe` suite on the oracle, fed values the portable backends computed, and on the oracle that asks
//! for accumulators.

poulpy_vhe::vhe_backend_test_suite!(
    mod vhe_fft64portable,
    prover = crate::VHEOracle,
    params = (),
    backend = poulpy_cpu_portable::FFT64Portable,
    n = 64,
    base2k = 12,
);

poulpy_vhe::vhe_backend_test_suite!(
    mod vhe_ci_fft64portable,
    prover = crate::VHEOracle,
    params = (),
    backend = poulpy_cpu_portable::FFT64Portable,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    n = 64,
    base2k = 12,
);

poulpy_vhe::vhe_backend_test_suite!(
    mod vhe_ntt4x30portable,
    prover = crate::VHEOracle,
    params = (),
    backend = poulpy_cpu_portable::NTT4x30Portable,
    n = 32,
    base2k = 50,
);

poulpy_vhe::vhe_backend_test_suite!(
    mod vhe_ci_ntt4x30portable,
    prover = crate::VHEOracle,
    params = (),
    backend = poulpy_cpu_portable::NTT4x30Portable,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    n = 32,
    base2k = 50,
);

poulpy_vhe::vhe_backend_test_suite!(
    mod vhe_accumulating_fft64portable,
    prover = crate::VHEOracle<crate::Sums>,
    params = (),
    backend = poulpy_cpu_portable::FFT64Portable,
    n = 64,
    base2k = 12,
);

poulpy_vhe::vhe_backend_test_suite!(
    mod vhe_accumulating_ci_fft64portable,
    prover = crate::VHEOracle<crate::Sums>,
    params = (),
    backend = poulpy_cpu_portable::FFT64Portable,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    n = 64,
    base2k = 12,
);

poulpy_vhe::vhe_backend_test_suite!(
    mod vhe_accumulating_ntt4x30portable,
    prover = crate::VHEOracle<crate::Sums>,
    params = (),
    backend = poulpy_cpu_portable::NTT4x30Portable,
    n = 32,
    base2k = 50,
);

poulpy_vhe::vhe_backend_test_suite!(
    mod vhe_accumulating_ci_ntt4x30portable,
    prover = crate::VHEOracle<crate::Sums>,
    params = (),
    backend = poulpy_cpu_portable::NTT4x30Portable,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    n = 32,
    base2k = 50,
);

poulpy_vhe::vhe_backend_test_suite!(
    mod vhe_carrying_fft64portable,
    prover = crate::VHEOracle<crate::Carries>,
    params = (),
    backend = poulpy_cpu_portable::FFT64Portable,
    n = 64,
    base2k = 12,
);

poulpy_vhe::vhe_backend_test_suite!(
    mod vhe_carrying_ci_fft64portable,
    prover = crate::VHEOracle<crate::Carries>,
    params = (),
    backend = poulpy_cpu_portable::FFT64Portable,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    n = 64,
    base2k = 12,
);

poulpy_vhe::vhe_backend_test_suite!(
    mod vhe_carrying_ntt4x30portable,
    prover = crate::VHEOracle<crate::Carries>,
    params = (),
    backend = poulpy_cpu_portable::NTT4x30Portable,
    n = 32,
    base2k = 50,
);

poulpy_vhe::vhe_backend_test_suite!(
    mod vhe_carrying_ci_ntt4x30portable,
    prover = crate::VHEOracle<crate::Carries>,
    params = (),
    backend = poulpy_cpu_portable::NTT4x30Portable,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    n = 32,
    base2k = 50,
);

poulpy_vhe::vhe_backend_transfer_test_suite!(
    mod vhe_transfer_fft64portable,
    from = crate::VHEOracle,
    from_params = (),
    to = crate::VHEOracle,
    to_params = (),
    backend = poulpy_cpu_portable::FFT64Portable,
    ring = ::poulpy_hal::layouts::Standard,
    n = 64,
    base2k = 12,
);

poulpy_vhe::vhe_backend_transfer_test_suite!(
    mod vhe_transfer_ci_fft64portable,
    from = crate::VHEOracle,
    from_params = (),
    to = crate::VHEOracle,
    to_params = (),
    backend = poulpy_cpu_portable::FFT64Portable,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    n = 64,
    base2k = 12,
);

poulpy_vhe::vhe_backend_transfer_test_suite!(
    mod vhe_transfer_ntt4x30portable,
    from = crate::VHEOracle,
    from_params = (),
    to = crate::VHEOracle,
    to_params = (),
    backend = poulpy_cpu_portable::NTT4x30Portable,
    ring = ::poulpy_hal::layouts::Standard,
    n = 32,
    base2k = 50,
);

poulpy_vhe::vhe_backend_transfer_test_suite!(
    mod vhe_transfer_ci_ntt4x30portable,
    from = crate::VHEOracle,
    from_params = (),
    to = crate::VHEOracle,
    to_params = (),
    backend = poulpy_cpu_portable::NTT4x30Portable,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    n = 32,
    base2k = 50,
);

poulpy_vhe::vhe_backend_transfer_test_suite!(
    mod vhe_accumulating_transfer_fft64portable,
    from = crate::VHEOracle<crate::Sums>,
    from_params = (),
    to = crate::VHEOracle<crate::Sums>,
    to_params = (),
    backend = poulpy_cpu_portable::FFT64Portable,
    ring = ::poulpy_hal::layouts::Standard,
    n = 64,
    base2k = 12,
);

#[test]
fn ntt4x30_signed_permutations() {
    use poulpy_cpu_portable::NTT4x30Portable;
    use poulpy_hal::layouts::{ConjugateInvariant, Module, Standard};
    use poulpy_vhe::test_suite::proof::test_vhe_signed_permutations;
    let m = Module::<NTT4x30Portable>::new(16);
    test_vhe_signed_permutations::<crate::VHEOracle, _, Standard>(&m, &());
    test_vhe_signed_permutations::<crate::VHEOracle, _, ConjugateInvariant>(&m, &());
    poulpy_vhe::test_suite::proof::empty_blocks_and_reused_shared_columns::<crate::VHEOracle, _>(&m, &());
}

// Replay checks concern the arithmetic backend alone, independent of proof mode and ring.
#[test]
fn ntt4x30portable_replay() {
    use poulpy_cpu_portable::NTT4x30Portable;
    use poulpy_vhe::test_suite::replay::{test_replay_coverage, test_replay_refill, test_replay_refusals};
    test_replay_refill::<NTT4x30Portable>();
    test_replay_coverage::<NTT4x30Portable>();
    test_replay_refusals::<NTT4x30Portable>();
}

mod mixed_chain {
    use crate::{OracleRounding, VHEOracle, eval::Arith, mixed};
    use poulpy_hal::{
        api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxBigAlloc, VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes},
        layouts::{
            Module, Ring, ScratchOwned, Standard, VecZnxBigToBackendMut, VecZnxBigToBackendRef, ZnxView, ZnxViewMut,
            vec_znx_alloc_zeroed, vec_znx_backend_mut, vec_znx_backend_ref,
        },
        sampling::Distribution,
    };
    use poulpy_vhe::capture::{Capturing, ColumnEvent, RoundingShape};
    use poulpy_vhe::{
        Anchor, AnchorLaw, ByRing, ChainBindings, Circuit, CircuitChainBlock, CircuitFactor, CircuitNode, CircuitOperand,
        CircuitOperandRole, CircuitOutput, CircuitTerm, CircuitValue, CircuitValueKind, CircuitValueLayout, MixedChain, Opening,
        ProofArena, Prover, Rounding, Trace, VHEError, Verifier,
        capture::{ReplayEvent, ReplayPlan, replay_run},
        test_suite::proof::commit_view,
    };

    use poulpy_vhe::{CircuitChain, Instance, Proof, VHESessionDerive, VHEVerifierCircuitPrepare, VHEVerify, VerifierKeys};

    const LAYOUT: CircuitValueLayout = CircuitValueLayout {
        n: 8,
        size: 1,
        base2k: 8,
    };

    fn operand(role: CircuitOperandRole, start: usize) -> CircuitOperand {
        CircuitOperand { role, start, cols: 1 }
    }

    fn prove_and_verify<'a, W: OracleRounding>(
        module: &Module<Arith>,
        bindings: &'a ChainBindings<Arith>,
        traces: &'a [poulpy_vhe::capture::BlockTrace<Arith>],
        anchors: &[&Anchor],
        openings: &[&Opening<VHEOracle<W>>],
        read: &'a dyn Fn(usize, usize) -> Option<poulpy_vhe::RingFeed<'a, Arith>>,
        check_short: bool,
    ) -> (Proof, Result<(), VHEError>) {
        let chain = bindings.chain();
        let prover = Prover::<VHEOracle<W>>::new(&());
        let verifier = Verifier::<VHEOracle<W>>::new(&());
        let pc = mixed::prepare_prover(chain, &prover);
        let vc = mixed::prepare_verifier(chain, &verifier);
        let bytes = mixed::prove_tmp_bytes(&prover, module, &pc, traces);
        let mut scratch = ScratchOwned::alloc(bytes);
        let mut arena = ProofArena::alloc(mixed::prove_arena_bytes());
        let mut prove = |size| {
            mixed::prove(
                &prover,
                module,
                &pc,
                traces,
                read,
                anchors,
                openings,
                &mut module.source([3; 32]),
                &mut arena,
                &mut scratch.borrow().split_at(size).0,
            )
        };
        if check_short && bytes > 0 {
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prove(bytes - 1))).is_err());
        }
        let proof = prove(bytes);
        let verdict = verify_chain(&vc, bindings, anchors, &proof);
        (proof, verdict)
    }

    #[test]
    fn mixed_chain_places_secret_and_key_in_local_anchor_order() {
        let module = Module::<Arith>::new(8);
        let key = CircuitValueLayout { size: 2, ..LAYOUT };
        let anchor = |anchor, layout| CircuitValue {
            layout,
            kind: CircuitValueKind::Anchored { anchor, col: 0 },
        };
        let values = [
            anchor(0, LAYOUT),
            anchor(1, key),
            CircuitValue {
                layout: LAYOUT,
                kind: CircuitValueKind::Public,
            },
        ];
        let operands = [
            CircuitOperandRole::Secret,
            CircuitOperandRole::Key,
            CircuitOperandRole::Output,
        ];
        let circuit = |count, nodes| {
            let roles = operands[..count].iter().enumerate().map(|(i, &role)| operand(role, i));
            Circuit::<Standard>::new(values[..count].to_vec(), roles.collect(), nodes)
        };
        let zero = CircuitNode {
            terms: vec![],
            out: CircuitOutput::Limbs(2),
            k: 0,
        };
        let prover = Prover::<VHEOracle>::new(&());
        let commit = |layout: CircuitValueLayout, law| {
            let column = vec_znx_alloc_zeroed::<Arith, Standard>(layout.n, 1, layout.size);
            commit_view(&prover, &module, &[layout], &vec_znx_backend_ref::<Arith, _>(&column), law)
        };
        let (secret_anchor, secret_opening) = commit(LAYOUT, AnchorLaw::Secret(Distribution::TernaryProb(0.5)));
        let (key_anchor, key_opening) = commit(key, AnchorLaw::Canonical);
        for c in [circuit(3, vec![zero]), circuit(2, vec![])] {
            let trace = Trace::alloc(&module, &c, Rounding::Values);
            let block = CircuitChainBlock::in_order(0, &c, vec![]);
            let chain = MixedChain::new(vec![ByRing::Standard(c)], vec![block]);
            assert_eq!(chain.block_anchors(0), [1, 0]);
            let bindings = ChainBindings::alloc(&chain);
            prove_and_verify(
                &module,
                &bindings,
                &[ByRing::Standard(trace)],
                &[&key_anchor, &secret_anchor],
                &[&key_opening, &secret_opening],
                &|b, v| bindings.feed(b, v),
                true,
            )
            .1
            .unwrap();
        }
    }

    #[test]
    fn padded_raw_sum_replays_and_derives_its_carry() {
        let module = Module::<Arith>::new(8);
        let circuit = Circuit::<Standard>::new(
            vec![
                CircuitValue {
                    layout: LAYOUT,
                    kind: CircuitValueKind::Public
                };
                3
            ],
            vec![
                operand(CircuitOperandRole::Input, 0),
                operand(CircuitOperandRole::Input, 1),
                operand(CircuitOperandRole::Output, 2),
            ],
            vec![CircuitNode {
                terms: vec![CircuitTerm {
                    coeff: 1,
                    shift: 0,
                    rotate: 0,
                    factors: vec![CircuitFactor::new(0), CircuitFactor::new(1)],
                }],
                out: CircuitOutput::Value(2),
                k: 8,
            }],
        );
        let block = CircuitChainBlock::in_order(0, &circuit, vec![]);
        let rounding = RoundingShape {
            n: 8,
            res_size: 1,
            res_base2k: 8,
            res_k: 8,
            res_offset: 8,
            a_size: 9,
            a_base2k: 8,
            idft: false,
        };
        assert_eq!(circuit.remainder(0).unwrap().size, 2);
        assert_eq!(rounding.remainder_size(), 8);
        let chain = MixedChain::new(vec![ByRing::Standard(circuit.clone())], vec![block]);
        let mut bindings = ChainBindings::alloc(&chain);
        let column = |word| {
            let mut col = vec_znx_alloc_zeroed::<Arith, Standard>(LAYOUT.n, 1, LAYOUT.size);
            col.at_mut(0, 0)[0] = word;
            col
        };
        for (value, word) in [(0, 2), (1, 3)] {
            let input = column(word);
            let feed = ByRing::Standard((vec_znx_backend_ref::<Arith, _>(&input), 0));
            bindings.write(&module, 0, value, LAYOUT.base2k, feed).unwrap();
        }
        let short = RoundingShape {
            a_size: 1,
            res_offset: -8,
            ..rounding
        };
        let event = ReplayEvent {
            kind: ColumnEvent::Round(rounding),
            ring: Standard::WIRE_TAG,
            n: LAYOUT.n,
            size: LAYOUT.size,
            value: None,
            product: Some(0),
        };
        let mut scratch = ScratchOwned::<Arith>::alloc(module.vec_znx_big_normalize_tmp_bytes());
        for (rounding, limb) in [(rounding, 2), (short, 0)] {
            let event = ReplayEvent {
                kind: ColumnEvent::Round(rounding),
                ..event
            };
            let plan = ReplayPlan {
                events: vec![event],
                copies: vec![],
            };
            let mut sum = module.vec_znx_big_alloc::<Standard>(LAYOUT.n, 1, rounding.a_size);
            let mut wide = sum.to_backend_mut();
            wide.raw_mut().fill(0);
            wide.at_mut(0, limb)[0] = 6;
            for keep in [Rounding::Carry, Rounding::Sum] {
                let mut trace = Trace::alloc_for_replay(&module, &circuit, keep, &plan);
                let mut output = column(0);
                replay_run(&module, &mut trace, &plan, |m: &Module<Capturing<Arith>>| {
                    m.vec_znx_big_normalize(
                        &mut vec_znx_backend_mut::<Capturing<Arith>, _>(&mut output),
                        rounding.res_base2k,
                        rounding.res_k,
                        rounding.res_offset,
                        0,
                        &poulpy_vhe::capture::retag::capturing_big_ref(&sum.to_backend_ref()),
                        rounding.a_base2k,
                        0,
                        None,
                        &mut scratch.borrow().into_backend::<Capturing<Arith>>(),
                    );
                });
                assert_eq!(output.at(0, 0)[0], 0);
                if keep == Rounding::Sum && limb == 2 {
                    let p = Prover::<VHEOracle<crate::Carries>>::new(&());
                    let logical = Trace::alloc(&module, &circuit, Rounding::Sum);
                    assert!(
                        p.vhe_session_derive_tmp_bytes(&module, &circuit, &trace)
                            > p.vhe_session_derive_tmp_bytes(&module, &circuit, &logical)
                    );
                }
                let traces = [ByRing::Standard(trace)];
                let read = |b, v| bindings.feed(b, v);
                prove_and_verify::<crate::Carries>(&module, &bindings, &traces, &[], &[], &read, true)
                    .1
                    .unwrap();
                if keep == Rounding::Sum {
                    let (proof, verdict) = prove_and_verify::<crate::Sums>(&module, &bindings, &traces, &[], &[], &read, true);
                    verdict.unwrap();
                    if limb == 2 {
                        check_framing(&module, &circuit, &bindings, proof);
                    }
                }
            }
        }
    }

    fn check_framing(m: &Module<Arith>, c: &Circuit<Standard>, bindings: &ChainBindings<Arith>, mixed: Proof) {
        use poulpy_hal::layouts::WriterTo;
        use poulpy_vhe::CircuitProof;
        let typed = Proof::read_from(&mut mixed.proof().payload()).unwrap();
        let mut bytes = Vec::new();
        mixed.write_to(&mut bytes).unwrap();
        assert_eq!(&bytes[5..9], b"OMS2");
        assert_eq!(&bytes[54..58], b"ORS2");
        let p = typed.proof().payload();
        let mut expected = vec![0; 1 + 2 * 8 * 16];
        expected[1 + 8 * 16] = 6;
        assert_eq!(&p[40..], expected);
        let verifier = Verifier::<VHEOracle<crate::Sums>>::new(&());
        let chain = CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, c, vec![])]);
        let pc = verifier.vhe_verifier_circuit_prepare(c);
        let mut instance = Instance::<Arith>::alloc(&chain, 0);
        for i in 0..2 {
            let ByRing::Standard(input) = bindings.get(0, i).unwrap() else {
                unreachable!()
            };
            instance.at_mut(i).raw_mut().copy_from_slice(input.raw());
        }
        let verify = |proof: &Proof| {
            verifier.vhe_verify(
                m,
                &[&pc],
                &chain,
                &[&instance],
                &VerifierKeys::alloc(&chain),
                &[],
                proof,
                &mut ProofArena::alloc(0),
                &mut ScratchOwned::alloc(0).borrow(),
            )
        };
        let mixed_circuit = mixed::prepare_verifier(bindings.chain(), &verifier);
        let verify_mixed = |proof: &Proof| verify_chain(&mixed_circuit, bindings, &[], proof);
        verify(&typed).unwrap();
        assert_eq!(verify(&mixed), Err(VHEError::System));
        assert_eq!(verify_mixed(&typed), Err(VHEError::System));
        let replace = |proof: &Proof, system, payload| {
            let tags = proof.proof().tags().to_vec();
            Proof::Circuit(CircuitProof::new(system, *proof.proof().circuit(), vec![], tags, payload))
        };
        let mut legacy = p.to_vec();
        legacy.remove(40);
        let old = replace(&typed, u32::from_le_bytes(*b"ORCA"), legacy.clone());
        assert_eq!(verify(&old), Err(VHEError::System));
        let mut shift = p.to_vec();
        shift[40] = 8;
        for payload in [legacy, shift, [p, &[0]].concat()] {
            assert_eq!(
                verify(&replace(&typed, typed.proof().system(), payload)),
                Err(VHEError::Malformed)
            );
        }
        let p = mixed.proof().payload();
        for payload in [p[..p.len() - 1].to_vec(), [p, &[0]].concat()] {
            let proof = replace(&mixed, mixed.proof().system(), payload);
            assert_eq!(verify_mixed(&proof), Err(VHEError::Malformed));
        }
    }

    #[test]
    fn exact_export_through_repeated_relative_trace() {
        let m = Module::<Arith>::new(16);
        poulpy_vhe::test_suite::proof::test_mapped_carry_chain(&m, |bindings, traces, read| {
            prove_and_verify::<crate::Carries>(&m, bindings, traces, &[], &[], read, false).1
        });
    }

    fn verify_chain<W: OracleRounding>(
        pc: &mixed::PreparedVerifier<'_, W>,
        bindings: &ChainBindings<Arith>,
        anchors: &[&Anchor],
        proof: &Proof,
    ) -> Result<(), VHEError> {
        mixed::verify(
            pc,
            bindings,
            anchors,
            proof,
            &mut ProofArena::alloc(mixed::verify_arena_bytes()),
            &mut ScratchOwned::alloc(mixed::verify_tmp_bytes()).borrow(),
        )
    }
}

/// The tests of the suite that draw noise, on values of a module whose sampling follows the Poseidon2 PRNG: the
/// oracle samples under the PRNG a circuit names.
mod vhe_poseidon2_fft64portable {
    use poulpy_cpu_portable::FFT64Portable;
    use poulpy_cpu_portable::Poseidon2;
    use poulpy_hal::layouts::{Module, Standard};
    use poulpy_vhe::test_suite::proof::{test_vhe_coins, test_vhe_encryption_proof, test_vhe_session_derive};

    use crate::VHEOracle;

    fn module() -> Module<FFT64Portable> {
        Module::<FFT64Portable>::with_prng::<Poseidon2>(64)
    }

    #[test]
    fn vhe_encryption_proof() {
        test_vhe_encryption_proof::<VHEOracle, FFT64Portable, Standard>(&module(), 12, &());
    }

    #[test]
    fn vhe_coins() {
        test_vhe_coins::<VHEOracle, FFT64Portable, Standard>(&module(), 12, &());
    }

    #[test]
    fn vhe_session_derive() {
        test_vhe_session_derive::<VHEOracle, FFT64Portable, Standard>(&module(), 12, &());
    }
}
