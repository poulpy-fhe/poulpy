//! The generation of a whole bootstrapping key set, proven. The dense secret can be declared or drawn in the run.
//! The run samples the sparse secret of the encapsulation and the secret of EvalMod on the conjugate-invariant ring.

use super::*;
use secrets::{commit_secrets, prove_secrets, verify_secrets};

const DENSE: Distribution = Distribution::TernaryFixed(N / 2);

/// The generation of the keys of a plan, traced, with the numeric operands of its prover.
struct Generation {
    m: Module<BE>,
    plan: BootstrappingPlan,
    layout: BootstrappingKeysLayout,
    traced: TracedChain,
    dense: Option<GLWESecret<AlignedBuf, i64>>,
}

impl Generation {
    fn new(plan: BootstrappingPlan, declared_seed: Option<u8>) -> Self {
        let layout = keys_layout(&plan);
        let degree = if plan.eval_mod_ring() == EvalModRing::Standard {
            N
        } else {
            2 * N
        };
        let (t, m) = (Module::<Tracer>::new(degree as u64), Module::<BE>::new(degree as u64));
        let secret = declared_seed.map(|_| t.declare_secret(DENSE, RADIX.into(), &SECRET));
        let keys = generate(&t, &plan, &layout, secret.as_ref(), &mut sources(&t));
        let traced = t.end_chain(&Output::bootstrapping_keys(&keys));
        let dense = declared_seed.map(|seed| dense_secret(&m, &mut m.source([seed; 32])));
        Self {
            m,
            plan,
            layout,
            traced,
            dense,
        }
    }

    /// Compare the returned keys and draw order independently of the proof, which reads public outputs from bindings.
    fn run<W: OracleRounding>(&self) -> (Vec<BlockTrace<BE>>, ChainBindings<'_, BE>) {
        let Self {
            m,
            plan,
            layout,
            traced,
            dense,
        } = self;
        let mut traces = traced.replay.allocate(m, &traced.chain, W::ROUNDING);
        let (mut captured, mut direct) = (sources(m), sources(m));
        let keys = traced
            .replay
            .run(m, &mut traces, |m| generate(m, plan, layout, dense.as_ref(), &mut captured));
        let expected = generate(m, plan, layout, dense.as_ref(), &mut direct);
        assert!(keys.rotation_keys == expected.rotation_keys);
        assert!(keys.tensor_key == expected.tensor_key);
        assert!(keys.ci_tensor_key == expected.ci_tensor_key);
        assert!(keys.encapsulation_keys == expected.encapsulation_keys);
        assert!(keys.first_factor_keys == expected.first_factor_keys);
        assert!(keys.conversion_keys == expected.conversion_keys);
        for (a, b) in captured.iter_mut().zip(&mut direct) {
            assert!(a.next_i64() == b.next_i64());
        }
        let mut bindings = ChainBindings::alloc(&traced.chain);
        let role = CircuitOperandRole::Output;
        traced.bind_bootstrapping_keys(m, &mut bindings, role, 0, &keys).unwrap();
        (traces, bindings)
    }

    fn accepts<W: OracleRounding>(&self) {
        let Self { m, traced, dense, .. } = self;
        let (traces, bindings) = self.run::<W>();
        let committed = commit_secrets::<W>(m, traced, &traces, dense.as_ref());
        let proof = prove_secrets(m, &traces, &bindings, &committed, dense.as_ref());
        assert_eq!(verify_secrets(m, &bindings, &committed, &proof), Ok(()));
    }
}

/// The generation is proven for every witness of the oracle, with an anchor per secret: the dense one, then those
/// the run samples from `sampled`. The proof is refused for another key, and under an anchor to another dense secret.
fn check(plan: BootstrappingPlan, sampled: &[Distribution]) {
    let generation = Generation::new(plan, Some(1));
    let Generation { m, traced, dense, .. } = &generation;
    let dense = dense.as_ref();
    let laws: Vec<_> = (0..traced.chain.anchors().len()).map(|i| traced.anchor_law(i)).collect();
    let secrets = [DENSE].iter().chain(sampled);
    let expected: Vec<_> = secrets.map(|&dist| Some(AnchorLaw::Secret(dist))).collect();
    assert_eq!(laws, expected);
    generation.accepts::<Sums>();
    generation.accepts::<Carries>();

    let (traces, mut bindings) = generation.run::<Values>();
    let committed = commit_secrets::<Values>(m, traced, &traces, dense);
    let proof = prove_secrets(m, &traces, &bindings, &committed, dense);
    assert_eq!(verify_secrets(m, &bindings, &committed, &proof), Ok(()));
    for operand in traced.operands.iter().filter(|op| op.role == CircuitOperandRole::Output) {
        let place = traced.locations[operand.start];
        change_binding(m, &mut bindings, place, |words| words[0] ^= 1);
        assert_eq!(verify_secrets(m, &bindings, &committed, &proof), Err(VHEError::Rejected));
        change_binding(m, &mut bindings, place, |words| words[0] ^= 1);
    }
    let other_dense = dense_secret(m, &mut m.source([9; 32]));
    let other = commit_secrets::<Values>(m, traced, &traces, Some(&other_dense));
    let proof = prove_secrets(m, &traces, &bindings, &other, dense);
    assert_eq!(verify_secrets(m, &bindings, &other, &proof), Err(VHEError::Rejected));
}

#[test]
fn test_key_generation() {
    check(plan(Pipeline::C2SFirst, plain(), transform(DFTType::Encode, &[3])), &[]);
}

/// The first rotation key reads the fresh secret as a one-bit gadget input before its first mask product.
#[test]
fn test_key_generation_with_a_fresh_dense_secret() {
    let plan = plan(Pipeline::C2SFirst, plain(), transform(DFTType::Encode, &[3]));
    let generation = Generation::new(plan, None);
    assert_eq!(generation.traced.anchor_law(0), Some(AnchorLaw::Secret(DENSE)));
    generation.accepts::<Values>();
    generation.accepts::<Sums>();
    generation.accepts::<Carries>();
}

#[test]
fn test_key_generation_with_encapsulation() {
    let plan = plan(Pipeline::S2CFirst, encapsulated(), transform(DFTType::Encode, &[3]));
    check(plan, &[Distribution::TernaryFixed(2)]);
}

#[test]
fn test_key_generation_with_the_first_factor_on_the_raise() {
    let coeffs_to_slots = transform(DFTType::Encode, &[1, 2]).with_first_factor_on_raise();
    let plan = plan(Pipeline::S2CFirst, encapsulated(), coeffs_to_slots);
    check(plan, &[Distribution::TernaryFixed(2)]);
}

/// The run samples the sparse secret in a ring of half the degree and embeds it.
#[test]
fn test_key_generation_with_a_secret_of_a_subring() {
    let coeffs_to_slots = transform(DFTType::Encode, &[2, 1]).with_first_factor_on_raise();
    let plan = plan(Pipeline::S2CFirst, encapsulated(), coeffs_to_slots);
    check(plan.with_log_subring_gap(1).unwrap(), &[Distribution::TernaryFixed(2)]);
}

#[test]
fn test_key_generation_across_rings() {
    check(on_the_invariant_ring(), &[DENSE]);
}
