//! Whole bootstraps at a degree of sixteen, proven from the input ciphertext to the refreshed one.
//!
//! Each plan keeps every stage of a bootstrap and shrinks it to a few bits. The input is random, since a proof states
//! what the operations compute and not what the result decrypts to.

use poulpy_ckks::{
    api::CKKSBootstrappingOps,
    layouts::{
        BootstrappingContextPrepared, BootstrappingPipeline as Pipeline, BootstrappingPlan, BootstrappingTechniques,
        CIConversion, DFTType, EncapsulationKeysLayout, EvalModRing, EvalRoundPlus, SparseSecretEncapsulation,
    },
    presets::first_factor::first_factor_work,
};
use poulpy_core::{
    GLWECIKeyEncryptSk,
    layouts::{Degree, GLWEAutomorphismKeyLayout, GLWESwitchingKeyLayout, GLWETensorKeyLayout, ModuleCoreAlloc, Rank},
};
use poulpy_hal::{
    api::{VecZnxAutomorphism, VecZnxSwitchRing},
    layouts::CyclotomicOrder,
};

use super::*;
use crate::CKKSTracing;

mod key_generation;

const LOG_N: usize = 4;
const N: usize = 1 << LOG_N;
const RADIX: usize = 8;
/// Bits of the message scale, and of the modulus the raise reads above it.
const SCALE: usize = 6;
const MESSAGE_RATIO: usize = 2;
/// Width of the raised ciphertext.
const RAISED: usize = 80;

type KeySet = BootstrappingKeySet<AlignedBuf, i64>;

/// A transform on all slots, whose factors merge `levels` butterfly levels each.
fn transform(kind: DFTType, levels: &[usize]) -> DFTPlan {
    DFTPlan::new(
        kind,
        levels.iter().map(|&levels| (levels, 2)).collect::<Vec<_>>(),
        DFTOutputFormat::SplitRealAndImag,
        CoeffsMeta::from_delta_budget(RADIX, 2),
    )
    .unwrap()
}

/// CoeffsToSlots, a cosine with one double angle and SlotsToCoeffs, each product at the scale of a limb.
fn plan(pipeline: Pipeline, techniques: BootstrappingTechniques, coeffs_to_slots: DFTPlan) -> BootstrappingPlan {
    let scaling = match pipeline {
        Pipeline::C2SFirst => (1 << MESSAGE_RATIO) as f64,
        Pipeline::S2CFirst => 0.5,
    };
    BootstrappingPlan::new(
        pipeline,
        techniques,
        coeffs_to_slots,
        EvalModPlan {
            eval_mod_type: EvalModType::CosHK,
            log_msg_ratio: MESSAGE_RATIO,
            f_mod_degree: 3,
            f_mod_interval: 2,
            f_mod_log_interval_reduction: 1,
            f_mod_inv_degree: None,
            scaling: None,
            split_strategy: SplitStrategy::MinDepth,
            coeffs_meta: CoeffsMeta::from_delta_budget(RADIX, 4),
            f_mod_log_delta: SCALE + MESSAGE_RATIO,
            packed: false,
        },
        transform(DFTType::Decode, &[3]).with_scaling(scaling).unwrap(),
    )
    .unwrap()
}

fn plain() -> BootstrappingTechniques {
    BootstrappingTechniques {
        sparse_secret_encapsulation: None,
        eval_round_plus: None,
    }
}

fn encapsulated() -> BootstrappingTechniques {
    BootstrappingTechniques {
        sparse_secret_encapsulation: Some(SparseSecretEncapsulation { hamming_weight: 2 }),
        ..plain()
    }
}

/// Keys of one digit per limb that cover the raised ciphertext.
fn keys_layout(plan: &BootstrappingPlan) -> BootstrappingKeysLayout {
    let (n, base2k, k_digit) = (N.into(), RADIX.into(), RADIX.into());
    let (dnum, k_aux, rank) = (RAISED.div_ceil(RADIX).into(), (2 * RADIX).into(), 1usize.into());
    let rotation = GLWEAutomorphismKeyLayout {
        n,
        base2k,
        dnum,
        k_aux,
        rank,
        k_digit,
    };
    let switching = GLWESwitchingKeyLayout {
        n,
        base2k,
        dnum,
        k_aux,
        rank_in: rank,
        rank_out: rank,
        k_digit,
        k_offset: 0usize.into(),
    };
    let widths = plan.key_widths(LOG_N, RAISED, plan.input_k(SCALE + MESSAGE_RATIO), SCALE);
    let on_raise = plan.mod_raise().first_factor_on_raise();
    let conversion = GLWESwitchingKeyLayout {
        n: (2 * N).into(),
        ..switching
    };
    BootstrappingKeysLayout {
        rotation_keys: widths.rotation_keys.into_keys().map(|p| (p, rotation)).collect(),
        tensor_key: GLWETensorKeyLayout {
            n,
            base2k,
            dnum,
            k_aux,
            rank,
            k_digit,
        },
        encapsulation: plan.sparse_secret_hamming_weight().map(|_| EncapsulationKeysLayout {
            dense_to_sparse: switching,
            sparse_to_dense: (!on_raise).then_some(switching),
        }),
        // The rows end at the width the raise sums the terms of the factor at.
        first_factor_key: on_raise.then(|| GLWESwitchingKeyLayout {
            dnum: first_factor_work(RADIX, RAISED).0.into(),
            ..switching
        }),
        conversion_keys: (plan.eval_mod_ring() != EvalModRing::Standard).then_some((conversion, conversion)),
    }
}

const SECRET: GLWESecretLayout = GLWESecretLayout {
    n: Degree(N as u32),
    rank: Rank(1),
};

fn dense_secret<B>(m: &Module<B>, secrets: &mut Source) -> GLWESecret<AlignedBuf, i64>
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<B>: GLWESecretSampling<B>,
{
    let mut secret = m.glwe_secret_alloc_from_infos(&SECRET);
    m.glwe_secret_fill_ternary_hw(&mut secret, N / 2, secrets);
    secret
}

/// The sources of the secrets a generation samples, of its noise and of its masks.
fn sources<B: Backend>(m: &Module<B>) -> [Source; 3] {
    [2, 3, 4].map(|seed| m.source([seed; 32]))
}

fn generate<B>(
    m: &Module<B>,
    plan: &BootstrappingPlan,
    layout: &BootstrappingKeysLayout,
    secret: Option<&GLWESecret<AlignedBuf, i64>>,
    [secrets, noise, masks]: &mut [Source; 3],
) -> KeySet
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<B>: ModuleCoreAlloc<OwnedBuf = AlignedBuf, ZnxWord = i64>
        + CyclotomicOrder
        + GLWEAutomorphismKeyEncryptSk<B>
        + GLWETensorKeyEncryptSk<B>
        + GLWESwitchingKeyEncryptSk<B>
        + GLWESecretSampling<B>
        + VecZnxAutomorphism<B>
        + VecZnxSwitchRing<B>
        + GLWECIKeyEncryptSk<B>
        + GLWETensorKeyEncryptSk<B, ConjugateInvariant>
        + GLWESecretSampling<B, ConjugateInvariant>,
{
    let drawn;
    let secret = match secret {
        Some(secret) => secret,
        None => {
            drawn = dense_secret(m, secrets);
            &drawn
        }
    };
    let mut scratch = ScratchOwned::<B>::alloc(layout.generate_tmp_bytes(m));
    plan.generate_keys(m, secret, layout, secrets, noise, masks, &mut scratch.borrow())
        .unwrap()
}

fn generate_keys(m: &Module<BE>, plan: &BootstrappingPlan, layout: &BootstrappingKeysLayout) -> KeySet {
    let dense = dense_secret(m, &mut m.source([1; 32]));
    generate(m, plan, layout, Some(&dense), &mut sources(m))
}

/// The setup of a bootstrap, which encodes its matrices and its polynomials.
macro_rules! context {
    ($be:ty, $m:expr, $plan:expr) => {{
        type Context = BootstrappingContextPrepared<$be, f64>;
        let (m, plan): (&Module<$be>, &BootstrappingPlan) = ($m, $plan);
        let mut scratch = ScratchOwned::<$be>::alloc(Context::compile_unprepared_tmp_bytes(m, plan).unwrap());
        Context::compile_unprepared(m, RADIX.into(), plan, &mut scratch.borrow()).unwrap()
    }};
}

macro_rules! bootstrap {
    ($be:ty, $m:expr, $plan:expr, $layout:expr, $context:expr, $input:expr, $keys:expr) => {{
        let (m, plan, layout): (&Module<$be>, &BootstrappingPlan, &BootstrappingKeysLayout) = ($m, $plan, $layout);
        let context = $context;
        let mut scratch = ScratchOwned::<$be>::alloc(context.prepare_tmp_bytes(m));
        let context = context.prepare(m, &mut scratch.borrow()).unwrap();
        let mut scratch = ScratchOwned::<$be>::alloc(layout.prepare_tmp_bytes(m));
        let keys = $keys.prepare(m, &mut scratch.borrow()).unwrap();
        let mut input = $input.clone();
        input.set_k(plan.input_k(SCALE + MESSAGE_RATIO).into());
        input.set_scale(Scale::Log(SCALE));
        let mut output = m.ckks_ciphertext_alloc_from_glwe_infos::<_, Standard>(&$input.glwe_layout());
        let bytes = m.ckks_bootstrap_tmp_bytes(&output, &input, &context, layout);
        let mut scratch = ScratchOwned::<$be>::alloc(bytes);
        m.ckks_bootstrap(&mut output, &input, &context, &keys, &mut scratch.borrow())
            .unwrap();
        output
    }};
}

/// Traces a bootstrap along `plan` and proves it on its numeric run, which leaves the only output the proof accepts.
///
/// With `holder`, the constants of its setup are grouped and held as it says. Anchored, each group is committed to
/// from the digits the tracer kept, and a proof under an anchor to other digits is refused.
fn check(plan: BootstrappingPlan, holder: Option<Holder>) {
    let one_ring = plan.eval_mod_ring() == EvalModRing::Standard;
    let degree = if one_ring { N } else { 2 * N };
    let (t, m) = (Module::<Tracer>::new(degree as u64), Module::<BE>::new(degree as u64));
    let layout = keys_layout(&plan);
    let mut input = traced_input::<Standard>(&t, N, RADIX, RAISED);
    let keys = t.declare_bootstrapping_keys(Holder::Public, &plan, &layout).unwrap();
    let context = match holder {
        Some(holder) => t.with_constants(holder, || context!(Tracer, &t, &plan)),
        None => context!(Tracer, &t, &plan),
    };
    let output = bootstrap!(Tracer, &t, &plan, &layout, context, &input, &keys);
    let traced = t.end_chain(&[Output::glwe(&output)]);
    assert_eq!(traced.chain.blocks().len() == 1, one_ring);
    let anchors = traced.chain.anchors().len();
    assert_eq!(anchors != 0, holder == Some(Holder::Anchored));
    let mut constants: Vec<RingColumn<BE>> = (0..anchors)
        .map(|anchor| traced.anchored_constant(&m, anchor).unwrap())
        .collect();

    fill_input(&mut input, RADIX, RAISED, &mut t.source([12; 32]));
    let keys = generate_keys(&m, &plan, &layout);
    let output = bootstrap!(BE, &m, &plan, &layout, context!(BE, &m, &plan), &input, &keys);
    let mut bindings = ChainBindings::<BE>::alloc(&traced.chain);
    traced.bind_constants(&m, &mut bindings).unwrap();
    traced
        .bind_glwe(&m, &mut bindings, CircuitOperandRole::Input, 0, &input)
        .unwrap();
    traced
        .bind_bootstrapping_keys(&m, &mut bindings, CircuitOperandRole::Key, 0, &keys)
        .unwrap();
    traced
        .bind_glwe(&m, &mut bindings, CircuitOperandRole::Output, 0, &output)
        .unwrap();
    let run = |m: &Module<Capturing<BE>>| {
        let context = context!(Capturing<BE>, m, &plan);
        same_cipher(&output, &bootstrap!(Capturing<BE>, m, &plan, &layout, context, &input, &keys));
    };
    macro_rules! prove {
        ($rounding:ident) => {{
            let mut traces = traced.replay.allocate(&m, &traced.chain, $rounding::ROUNDING);
            traced.replay.run(&m, &mut traces, run);
            prove_committed::<$rounding>(&m, &traces, &bindings, &constants).unwrap();
            traces
        }};
    }
    let traces = prove!(Values);
    prove!(Sums);
    prove!(Carries);

    let result = traced
        .operands
        .iter()
        .find(|op| op.role == CircuitOperandRole::Output)
        .unwrap();
    for col in result.start..result.start + result.cols {
        let flip = |words: &mut [i64]| words[0] ^= 1;
        change_binding(&m, &mut bindings, traced.locations[col], flip);
        let verdict = prove_committed::<Values>(&m, &traces, &bindings, &constants);
        assert_eq!(verdict, Err(VHEError::Rejected));
        change_binding(&m, &mut bindings, traced.locations[col], flip);
    }
    for anchor in 0..anchors {
        let flip = |columns: &mut RingColumn<BE>| match columns {
            ByRing::Standard(a) => a.at_mut(0, 0)[0] ^= 1,
            ByRing::Invariant(a) => a.at_mut(0, 0)[0] ^= 1,
        };
        flip(&mut constants[anchor]);
        let verdict = prove_committed::<Values>(&m, &traces, &bindings, &constants);
        assert_eq!(verdict, Err(VHEError::Rejected), "anchor {anchor}");
        flip(&mut constants[anchor]);
    }
}

#[test]
fn test_keys_that_do_not_fit_the_plan_are_refused() {
    let (t, m) = (Module::<Tracer>::new(N as u64), Module::<BE>::new(N as u64));
    let plan = plan(Pipeline::C2SFirst, plain(), transform(DFTType::Encode, &[3]));
    let layout = keys_layout(&plan);
    let mut short = keys_layout(&plan);
    short.rotation_keys.pop_first();
    assert!(t.declare_bootstrapping_keys(Holder::Public, &plan, &short).is_err());
    t.declare_bootstrapping_keys(Holder::Public, &plan, &layout).unwrap();
    let traced = t.end_chain(&[]);
    // The refused set left no operand.
    assert_eq!(traced.operands.len(), layout.rotation_keys.len() + 1);

    let keys = generate_keys(&m, &plan, &layout);
    let mut bindings = ChainBindings::<BE>::alloc(&traced.chain);
    let key = CircuitOperandRole::Key;
    traced.bind_bootstrapping_keys(&m, &mut bindings, key, 0, &keys).unwrap();
    assert_eq!(
        traced.bind_bootstrapping_keys(&m, &mut bindings, key, 1, &keys),
        Err(VHEError::Circuit)
    );
}

#[test]
fn test_bootstrap_coeffs_to_slots_first() {
    let plan = || plan(Pipeline::C2SFirst, plain(), transform(DFTType::Encode, &[3]));
    check(plan(), None);
    check(plan(), Some(Holder::Public));
}

#[test]
fn test_bootstrap_slots_to_coeffs_first_with_encapsulation() {
    check(
        plan(Pipeline::S2CFirst, encapsulated(), transform(DFTType::Encode, &[3])),
        None,
    );
}

#[test]
fn test_bootstrap_with_committed_constants() {
    let coeffs_to_slots = transform(DFTType::Encode, &[1, 1, 1]);
    check(plan(Pipeline::C2SFirst, plain(), coeffs_to_slots), Some(Holder::Anchored));
}

#[test]
fn test_bootstrap_with_a_bypass_of_eval_mod() {
    let techniques = BootstrappingTechniques {
        eval_round_plus: Some(EvalRoundPlus {
            coeffs_to_slots_bypass: transform(DFTType::Encode, &[1, 1, 1]).with_scaling(1.0).unwrap(),
        }),
        ..plain()
    };
    check(plan(Pipeline::C2SFirst, techniques, transform(DFTType::Encode, &[3])), None);
}

#[test]
fn test_bootstrap_with_the_first_factor_on_the_raise() {
    let coeffs_to_slots = transform(DFTType::Encode, &[1, 2]).with_first_factor_on_raise();
    check(plan(Pipeline::S2CFirst, encapsulated(), coeffs_to_slots), None);
}

fn on_the_invariant_ring() -> BootstrappingPlan {
    let conversion = CIConversion::Product { log_delta: RADIX };
    let ring = EvalModRing::ConjugateInvariant {
        pre: conversion,
        post: conversion,
    };
    let plan = plan(Pipeline::S2CFirst, plain(), transform(DFTType::Encode, &[3]));
    plan.with_eval_mod_ring(ring).unwrap()
}

#[test]
fn test_bootstrap_with_eval_mod_on_the_invariant_ring() {
    check(on_the_invariant_ring(), None);
}

#[test]
fn test_bootstrap_across_rings_with_committed_constants() {
    check(on_the_invariant_ring(), Some(Holder::Anchored));
}
