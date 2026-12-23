//! The generation of a whole bootstrapping key set, proven. The dense secret is declared. The run samples the sparse
//! secret of the encapsulation and the secret of EvalMod on the conjugate-invariant ring.

use super::*;
use secrets::{commit_secrets, prove_secrets, verify_secrets};

const DENSE: Distribution = Distribution::TernaryFixed(N / 2);

/// The generation of the keys of a plan, traced, with the numeric operands of its prover.
struct Generation {
    m: Module<BE>,
    plan: BootstrappingPlan,
    layout: BootstrappingKeysLayout,
    traced: TracedChain,
    dense: GLWESecret<AlignedBuf, i64>,
}

impl Generation {
    fn new(plan: BootstrappingPlan, layout: BootstrappingKeysLayout) -> Self {
        let degree = if plan.eval_mod_ring() == EvalModRing::Standard {
            N
        } else {
            2 * N
        };
        let (t, m) = (Module::<Tracer>::new(degree as u64), Module::<BE>::new(degree as u64));
        let secret = t.declare_secret(DENSE, RADIX.into(), &SECRET);
        let keys = generate(&t, &plan, &layout, &secret, sources(&t));
        let traced = t.end_chain(&Output::bootstrapping_keys(&keys));
        let dense = dense_secret(&m, 1);
        Self {
            m,
            plan,
            layout,
            traced,
            dense,
        }
    }

    /// The traces of a run and the keys, bound as the outputs of the chain. Another run generates the keys without
    /// capture, so a proof says that both write the same.
    fn run<W: OracleRounding>(&self) -> (Vec<BlockTrace<BE>>, ChainBindings<'_, BE>) {
        let Self {
            m,
            plan,
            layout,
            traced,
            dense,
        } = self;
        let mut traces = traced.replay.allocate(m, &traced.chain, W::ROUNDING);
        let run = |captured: &Module<Capturing<BE>>| generate(captured, plan, layout, dense, sources(m));
        traced.replay.run(m, &mut traces, run);
        let keys = generate(m, plan, layout, dense, sources(m));
        let mut bindings = ChainBindings::alloc(&traced.chain);
        let role = CircuitOperandRole::Output;
        traced.bind_bootstrapping_keys(m, &mut bindings, role, 0, &keys).unwrap();
        (traces, bindings)
    }

    fn accepts<W: OracleRounding>(&self) {
        let Self { m, traced, dense, .. } = self;
        let (traces, bindings) = self.run::<W>();
        let committed = commit_secrets::<W>(m, traced, &traces, dense);
        let proof = prove_secrets(m, &traces, &bindings, &committed, dense);
        assert_eq!(verify_secrets(m, &bindings, &committed, &proof), Ok(()));
    }
}

/// The generation is proven for every witness of the oracle, with an anchor per secret: the dense one, then those
/// the run samples from `sampled`. The proof is refused for another key, and under an anchor to another dense secret.
fn check(plan: BootstrappingPlan, sampled: &[Distribution]) {
    let layout = keys_layout(&plan);
    let generation = Generation::new(plan, layout);
    let Generation { m, traced, dense, .. } = &generation;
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
    let other = commit_secrets::<Values>(m, traced, &traces, &dense_secret(m, 9));
    let proof = prove_secrets(m, &traces, &bindings, &other, dense);
    assert_eq!(verify_secrets(m, &bindings, &other, &proof), Err(VHEError::Rejected));
}

#[test]
fn test_key_generation() {
    check(plan(Pipeline::C2SFirst, plain(), transform(DFTType::Encode, &[3])), &[]);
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
