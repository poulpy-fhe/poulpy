//! Whole bootstraps at a degree of sixteen, proven from the input ciphertext to the refreshed one.
//!
//! Each plan keeps every stage of a bootstrap and shrinks it to a few bits. The input and the keys are random, since a
//! proof states what the operations compute and not what the result decrypts to.

use std::iter;

use poulpy_ckks::{
    api::CKKSBootstrappingOps,
    layouts::{
        BootstrappingContextPrepared, BootstrappingPipeline as Pipeline, BootstrappingPlan, BootstrappingTechniques,
        CIConversion, DFTType, EncapsulationKeysLayout, EvalModRing, EvalRoundPlus, SparseSecretEncapsulation,
        ckks_plaintext_one,
    },
    presets::first_factor::first_factor_work,
};
use poulpy_core::layouts::{GLWEAutomorphismKeyLayout, GLWESwitchingKeyLayout, GLWETensorKeyLayout};

use super::*;

const LOG_N: usize = 4;
const N: usize = 1 << LOG_N;
const RADIX: usize = 8;
/// Bits of the message scale, and of the modulus the raise reads above it.
const SCALE: usize = 6;
const MESSAGE_RATIO: usize = 2;
/// Width of the raised ciphertext.
const RAISED: usize = 80;

type KeyRow<'a, 'b> =
    ByRing<&'a mut VecZnxBackendMut<'b, Tracer, Standard>, &'a mut VecZnxBackendMut<'b, Tracer, ConjugateInvariant>>;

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

struct BootstrapKeys {
    plan: BootstrappingPlan,
    layout: BootstrappingKeysLayout,
    raw: BootstrappingKeySet<AlignedBuf, i64>,
}

impl BootstrapKeys {
    fn new(m: &Module<Tracer>, plan: BootstrappingPlan) -> Self {
        let layout = keys_layout(&plan);
        let mut raw = plan.alloc_keys(m, &layout).unwrap();
        for (p, key) in &mut raw.rotation_keys {
            key.set_p(*p);
        }
        let set_degrees = |key: &mut dyn GLWESwitchingKeyDegreesMut, n: usize| {
            *key.input_degree() = n.into();
            *key.output_degree() = n.into();
        };
        if let Some(keys) = &mut raw.encapsulation_keys {
            for key in [Some(&mut keys.dense_to_sparse), keys.sparse_to_dense.as_mut()]
                .into_iter()
                .flatten()
            {
                set_degrees(key, N);
            }
        }
        for key in raw.first_factor_keys.values_mut() {
            set_degrees(key, N);
        }
        if let Some((trace, embed)) = &mut raw.conversion_keys {
            set_degrees(trace, 2 * N);
            set_degrees(embed, 2 * N);
        }
        Self { plan, layout, raw }
    }

    /// Hands every row to `visit`, in the same order at each call.
    fn rows(&mut self, visit: &mut dyn FnMut(KeyRow<'_, '_>)) {
        fn each<R: Ring, K: GGLWEToBackendMut<Tracer, R>>(
            key: &mut K,
            visit: &mut dyn FnMut(&mut VecZnxBackendMut<'_, Tracer, R>),
        ) {
            visit_matrix(key.to_backend_mut().data_mut(), &mut |_, _, row| visit(row));
        }
        let raw = &mut self.raw;
        if let Some(key) = &mut raw.ci_tensor_key {
            each::<ConjugateInvariant, _>(key, &mut |row| visit(ByRing::Invariant(row)));
        }
        let mut standard = |row: &mut VecZnxBackendMut<'_, Tracer>| visit(ByRing::Standard(row));
        let mut rotations: Vec<_> = raw.rotation_keys.iter_mut().collect();
        rotations.sort_by_key(|(p, _)| **p);
        for (_, key) in rotations {
            each::<Standard, _>(key, &mut standard);
        }
        if let Some(key) = &mut raw.tensor_key {
            each::<Standard, _>(key, &mut standard);
        }
        if let Some(keys) = &mut raw.encapsulation_keys {
            each::<Standard, _>(&mut keys.dense_to_sparse, &mut standard);
            if let Some(key) = &mut keys.sparse_to_dense {
                each::<Standard, _>(key, &mut standard);
            }
        }
        let mut factors: Vec<_> = raw.first_factor_keys.iter_mut().collect();
        factors.sort_by_key(|(p, _)| **p);
        for (_, key) in factors {
            each::<Standard, _>(key, &mut standard);
        }
        if let Some((trace, embed)) = &mut raw.conversion_keys {
            each::<Standard, _>(trace, &mut standard);
            each::<Standard, _>(embed, &mut standard);
        }
    }
}

macro_rules! compile {
    ($be:ty, $m:expr, $plan:expr) => {{
        type Context = BootstrappingContextPrepared<$be, f64>;
        let bytes = Context::compile_unprepared_tmp_bytes($m, $plan).unwrap();
        let mut scratch = ScratchOwned::<$be>::alloc(bytes);
        let context = Context::compile_unprepared($m, RADIX.into(), $plan, &mut scratch.borrow()).unwrap();
        let mut scratch = ScratchOwned::<$be>::alloc(context.prepare_tmp_bytes($m));
        context.prepare($m, &mut scratch.borrow()).unwrap()
    }};
}

macro_rules! bootstrap {
    ($be:ty, $m:expr, $input:expr, $keys:expr) => {{
        let (m, keys): (&Module<$be>, &BootstrapKeys) = ($m, $keys);
        let context = compile!($be, m, &keys.plan);
        let mut input = $input.clone();
        input.set_k(keys.plan.input_k(SCALE + MESSAGE_RATIO).into());
        input.set_scale(Scale::Log(SCALE));
        let mut output = m.ckks_ciphertext_alloc_from_glwe_infos::<_, Standard>(&$input.glwe_layout());
        let mut scratch = ScratchOwned::<$be>::alloc(keys.layout.prepare_tmp_bytes(m));
        let prepared = keys.raw.prepare(m, &mut scratch.borrow()).unwrap();
        let bytes = m.ckks_bootstrap_tmp_bytes(&output, &input, &context, &keys.layout);
        let mut scratch = ScratchOwned::<$be>::alloc(bytes);
        m.ckks_bootstrap(&mut output, &input, &context, &prepared, &mut scratch.borrow())
            .unwrap();
        output
    }};
}

/// Traces a bootstrap along `plan` and proves it on its numeric run, which leaves the only output the proof accepts.
fn check(plan: BootstrappingPlan) {
    let one_ring = plan.eval_mod_ring() == EvalModRing::Standard;
    let degree = if one_ring { N } else { 2 * N };
    let (t, m) = (Module::<Tracer>::new(degree as u64), Module::<BE>::new(degree as u64));
    let mut input = traced_input::<Standard>(&t, N, RADIX, RAISED);
    let mut keys = BootstrapKeys::new(&t, plan);
    keys.rows(&mut |row| {
        let (role, holder) = (CircuitOperandRole::Key, Holder::Public);
        match row {
            ByRing::Standard(row) => declare_vec_znx(&t, role, holder, RADIX, row, 0..2),
            ByRing::Invariant(row) => declare_vec_znx(&t, role, holder, RADIX, row, 0..2),
        }
    });
    let output = bootstrap!(Tracer, &t, &input, &keys);
    let output = output_vec_znx(&vec_znx_backend_ref::<Tracer, Standard>(output.data()), RADIX, 0..2);
    let traced = crate::end_chain(&t, &[output]);
    assert_eq!(traced.chain.blocks().len() == 1, one_ring);

    let mut source = t.source([12; 32]);
    fill_input(&mut input, RADIX, RAISED, &mut source);
    let mut rows = Vec::new();
    keys.rows(&mut |row| {
        rows.push(match row {
            ByRing::Standard(row) => {
                fill_key(CircuitOperandRole::Key, row, RADIX, &mut source);
                ByRing::Standard(row.to_owned_deep())
            }
            ByRing::Invariant(row) => {
                fill_key(CircuitOperandRole::Key, row, RADIX, &mut source);
                ByRing::Invariant(row.to_owned_deep())
            }
        });
    });
    let output = bootstrap!(BE, &m, &input, &keys);
    let mut bindings = ChainBindings::<BE>::alloc(&traced.chain);
    poulpy_vhe::capture::bind_encodings(&m, &traced.replay, &mut bindings, |m, next| {
        compile!(Capturing<BE>, m, &keys.plan);
        // The double angle adds a one on the ring EvalMod runs on.
        match next().expect("a bootstrap adds a one").ring {
            Standard::WIRE_TAG => units::<_, Standard>(m, &input, next),
            _ => drop(ckks_plaintext_one::<_, ConjugateInvariant>(m, RADIX.into(), SlotLayout::Full, 0).unwrap()),
        }
    })
    .unwrap();
    let secret = bind_program(
        &m,
        RADIX,
        &traced,
        &mut bindings,
        iter::once(ByRing::Standard(input.data())),
        iter::once(ByRing::Standard(output.data())),
        rows.iter().map(|row| match row {
            ByRing::Standard(row) => ByRing::Standard(row),
            ByRing::Invariant(row) => ByRing::Invariant(row),
        }),
    );
    assert!(secret.is_none());
    let run = |m: &Module<Capturing<BE>>| same_cipher(&output, &bootstrap!(Capturing<BE>, m, &input, &keys));
    let traces = check_chain_as::<Values>(&m, &traced, &bindings, None, &[], run);
    check_chain_as::<Sums>(&m, &traced, &bindings, None, &[], run);
    check_chain_as::<Carries>(&m, &traced, &bindings, None, &[], run);

    let result = traced
        .operands
        .iter()
        .find(|op| op.role == CircuitOperandRole::Output)
        .unwrap();
    for col in result.start..result.start + result.cols {
        let flip = |words: &mut [i64]| words[0] ^= 1;
        change_binding(&m, &mut bindings, traced.locations[col], flip);
        assert_eq!(replay_verdict(&m, &traces, &bindings), Err(VHEError::Rejected));
        change_binding(&m, &mut bindings, traced.locations[col], flip);
    }
}

#[test]
fn test_bootstrap_coeffs_to_slots_first() {
    check(plan(Pipeline::C2SFirst, plain(), transform(DFTType::Encode, &[3])));
}

#[test]
fn test_bootstrap_slots_to_coeffs_first_with_encapsulation() {
    check(plan(Pipeline::S2CFirst, encapsulated(), transform(DFTType::Encode, &[3])));
}

#[test]
fn test_bootstrap_with_a_bypass_of_eval_mod() {
    let techniques = BootstrappingTechniques {
        eval_round_plus: Some(EvalRoundPlus {
            coeffs_to_slots_bypass: transform(DFTType::Encode, &[1, 1, 1]).with_scaling(1.0).unwrap(),
        }),
        ..plain()
    };
    check(plan(Pipeline::C2SFirst, techniques, transform(DFTType::Encode, &[3])));
}

#[test]
fn test_bootstrap_with_the_first_factor_on_the_raise() {
    let coeffs_to_slots = transform(DFTType::Encode, &[1, 2]).with_first_factor_on_raise();
    check(plan(Pipeline::S2CFirst, encapsulated(), coeffs_to_slots));
}

#[test]
fn test_bootstrap_with_eval_mod_on_the_invariant_ring() {
    let conversion = CIConversion::Product { log_delta: RADIX };
    let ring = EvalModRing::ConjugateInvariant {
        pre: conversion,
        post: conversion,
    };
    let plan = plan(Pipeline::S2CFirst, plain(), transform(DFTType::Encode, &[3]));
    check(plan.with_eval_mod_ring(ring).unwrap());
}
