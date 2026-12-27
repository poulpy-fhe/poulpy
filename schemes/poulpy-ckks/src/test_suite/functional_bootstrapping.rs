use crate::Scale;
use poulpy_core::layouts::{GLWEPlaintextInfos, SetGLWEPlaintextInfos};
use poulpy_core::{
    GLWEBytesOf, GLWECIKeyEncryptSk,
    api::GLWECIKeyPreparedFactory,
    layouts::{
        GGLWEInfos, GLWETensorKeyPrepared, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, SetK,
        prepared::GLWETensorKeyPreparedToBackendRef,
    },
};
use poulpy_hal::AlignedBuf;
use poulpy_hal::{
    api::{ReimNew, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{
        Backend, ConjugateInvariant, HostBytesBackend, HostDataMut, HostDataRef, Module, Ring, ScratchArena, ScratchOwned,
        Standard,
    },
    source::Source,
};

use crate::{
    CKKSCompositionError, CKKSCtBounds, CKKSInfos, CoeffsMeta, GLWEPlaintextMeta, SetCKKSInfos, SlotLayout, SlotsKind,
    api::{
        CKKSAllOpsTmpBytes, CKKSBootstrappingOps, CKKSDFTMatrixOps, CKKSDFTMatrixPreparedFactory, CKKSDFTOps, CKKSEncodingOps,
        CKKSEvalModOps, CKKSPolynomialEvaluationOps, CKKSPow2Ops,
    },
    layouts::{
        BootstrappingKeysLayout, BootstrappingPipeline, BootstrappingPlan, BootstrappingTechniques, CKKSCiphertextAlloc,
        CKKSCiphertextOwned, CKKSEvalModInfos, CKKSPlaintextOwned, DFTOutputFormat, DFTPlan, DFTType, EncapsulationKeysLayout,
        EncodedLut, EvalRoundPlus, SparseSecretEncapsulation,
        eval_mod::{EvalMod, EvalModPlan, EvalModType},
    },
    polynomial::SplitStrategy,
    shaping::ShapingUnit,
    test_suite::{
        CKKSTestParams,
        eval_mod::compact_cosine_plan,
        helpers::{
            LoggedBootstrappingKeys, TestContextBackend, TestContextModule, TestContextSharedModule, TestScalar,
            assert_ckks_error, assert_invalid_operand, ckks_decrypt_decode, ckks_encrypt_with_prec, ckks_spec, gen_sk_with_raw,
            precision_stats,
        },
        parity::helpers::{fixture_ciphertext, snapshot, with_scratch},
        presets::compile_context,
        reference_encoder::ReferenceEncoder,
    },
};

const K_INTERVAL: usize = 16;
const LOG_INTERVAL_REDUCTION: usize = 3;
const EXP_DEGREE: usize = 31;
const INPUT_LOG_DELTA: usize = 40;
const EVAL_LOG_DELTA: usize = 50;
const LUT_LOG_DELTA: usize = 55;

#[derive(Clone, Copy)]
enum Case {
    General,
    Multi,
    Binary([usize; 2]),
    GeneralModulus(usize),
    MultiModulus(usize),
}

/// What `run`, a call of [`CKKSBootstrappingOps::ckks_eval_lut`], refuses on a zero-byte arena, which puts the check
/// before the scratch check, having left `res` as it was.
fn eval_lut_refusal<BE, Rg: Ring>(
    res: &mut [CKKSCiphertextOwned<BE, Rg>],
    a: &CKKSCiphertextOwned<BE, Rg>,
    run: impl FnOnce(
        &mut [CKKSCiphertextOwned<BE, Rg>],
        &CKKSCiphertextOwned<BE, Rg>,
        &mut ScratchArena<'_, BE>,
    ) -> crate::CKKSResult<()>,
) -> crate::CKKSError
where
    BE: Backend<ZnxWord = i64>,
    CKKSCiphertextOwned<BE, Rg>: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
{
    let before: Vec<_> = res.iter().map(snapshot::<BE, _, Rg>).collect();
    let err = with_scratch::<BE, _>(0, |s| run(res, a, s)).unwrap_err();
    let after: Vec<_> = res.iter().map(snapshot::<BE, _, Rg>).collect();
    assert_eq!(after, before, "a refused step wrote res");
    err
}

pub fn test_functional_bootstrapping_e2e<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend + Backend<OwnedBuf = AlignedBuf>,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingOps<BE, F, ConjugateInvariant>,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE>
        + GLWECIKeyEncryptSk<BE>
        + GLWECIKeyPreparedFactory<BE>
        + TestContextModule<BE>
        + CKKSEncodingOps<BE, F>
        + CKKSBootstrappingOps<BE>
        + CKKSDFTOps<BE>
        + CKKSEvalModOps<BE>
        + CKKSDFTMatrixOps<BE, F>
        + CKKSPolynomialEvaluationOps<BE>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    for guard_bits in [0, 6] {
        run_case::<BE, F, E>(Case::General, params, module, host_module, guard_bits, false);
    }
    // The first CoeffsToSlots factor applied by the raise, after SlotsToCoeffs.
    run_case::<BE, F, E>(Case::General, params, module, host_module, 6, true);
}

pub fn test_functional_bootstrapping_non_power_of_two_e2e<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend + Backend<OwnedBuf = AlignedBuf>,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingOps<BE, F, ConjugateInvariant>,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE>
        + GLWECIKeyEncryptSk<BE>
        + GLWECIKeyPreparedFactory<BE>
        + TestContextModule<BE>
        + CKKSEncodingOps<BE, F>
        + CKKSBootstrappingOps<BE>
        + CKKSDFTOps<BE>
        + CKKSEvalModOps<BE>
        + CKKSDFTMatrixOps<BE, F>
        + CKKSPolynomialEvaluationOps<BE>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    for p in [2, 3, 5, 6, 7, 9, 17] {
        for guard_bits in [0, 6] {
            run_case::<BE, F, E>(Case::GeneralModulus(p), params, module, host_module, guard_bits, false);
        }
    }
    for p in [5, 6, 7] {
        run_case::<BE, F, E>(Case::MultiModulus(p), params, module, host_module, 6, false);
    }
}

pub fn test_functional_bootstrapping_multi_e2e<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend + Backend<OwnedBuf = AlignedBuf>,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingOps<BE, F, ConjugateInvariant>,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE>
        + GLWECIKeyEncryptSk<BE>
        + GLWECIKeyPreparedFactory<BE>
        + TestContextModule<BE>
        + CKKSEncodingOps<BE, F>
        + CKKSBootstrappingOps<BE>
        + CKKSDFTOps<BE>
        + CKKSEvalModOps<BE>
        + CKKSDFTMatrixOps<BE, F>
        + CKKSPolynomialEvaluationOps<BE>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    for guard_bits in [0, 6] {
        run_case::<BE, F, E>(Case::Multi, params, module, host_module, guard_bits, false);
    }
}

pub fn test_functional_bootstrapping_binary_e2e<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend + Backend<OwnedBuf = AlignedBuf>,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingOps<BE, F, ConjugateInvariant>,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE>
        + GLWECIKeyEncryptSk<BE>
        + GLWECIKeyPreparedFactory<BE>
        + TestContextModule<BE>
        + CKKSEncodingOps<BE, F>
        + CKKSBootstrappingOps<BE>
        + CKKSDFTOps<BE>
        + CKKSEvalModOps<BE>
        + CKKSDFTMatrixOps<BE, F>
        + CKKSPolynomialEvaluationOps<BE>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    for guard_bits in [0, 6] {
        run_case::<BE, F, E>(Case::Binary([3, 1]), params, module, host_module, guard_bits, false);
    }
    // `f0 < f1` subtracts the last square, and `f0 == f1` folds to a zero polynomial.
    for table in [[1, 3], [2, 2]] {
        run_case::<BE, F, E>(Case::Binary(table), params, module, host_module, 0, false);
    }
}

fn run_case<BE, F, E>(
    case: Case,
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
    guard_bits: usize,
    first_factor_on_raise: bool,
) where
    BE: TestContextBackend + Backend<OwnedBuf = AlignedBuf>,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingOps<BE, F, ConjugateInvariant>,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE>
        + GLWECIKeyEncryptSk<BE>
        + GLWECIKeyPreparedFactory<BE>
        + TestContextModule<BE>
        + CKKSEncodingOps<BE, F>
        + CKKSBootstrappingOps<BE>
        + CKKSDFTOps<BE>
        + CKKSPow2Ops<BE>
        + CKKSEvalModOps<BE>
        + CKKSDFTMatrixOps<BE, F>
        + CKKSPolynomialEvaluationOps<BE>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    let native_tables: Vec<Vec<usize>> = match case {
        Case::Binary(table) => vec![table.to_vec()],
        Case::GeneralModulus(p) => vec![(0..p).map(|m| (m * m + 3 * m + 2) % 7).collect()],
        Case::MultiModulus(p) => vec![
            (0..p).map(|m| (m * m + 3 * m + 2) % 7).collect(),
            (0..p).collect(),
            vec![0; p],
        ],
        _ => Vec::new(),
    };
    let table_values: Vec<&[usize]> = match case {
        Case::General => vec![&[0, 1, 0, 0]],
        Case::Binary(_) | Case::GeneralModulus(_) | Case::MultiModulus(_) => native_tables.iter().map(Vec::as_slice).collect(),
        Case::Multi => vec![
            &[5, 2, 7, 0, 3, 6, 1, 4],
            &[0, 1, 2, 3, 4, 5, 6, 7],
            &[0, 0, 0, 0, 0, 0, 0, 0],
        ],
    };
    let tables: Vec<Vec<F>> = table_values
        .iter()
        .map(|table| table.iter().map(|&value| F::from_usize(value).unwrap()).collect())
        .collect();
    let p = tables[0].len();
    let plan = fbt_plan(params.base2k, guard_bits, first_factor_on_raise);
    let coeffs_meta = CoeffsMeta::from_delta_budget(LUT_LOG_DELTA, params.base2k);

    let host_luts: Vec<EncodedLut<CKKSPlaintextOwned<HostBytesBackend>>> = match case {
        Case::Binary(_) => vec![
            EncodedLut::binary(
                host_module,
                tables[0][0],
                tables[0][1],
                EXP_DEGREE,
                K_INTERVAL,
                LOG_INTERVAL_REDUCTION,
                params.base2k.into(),
                coeffs_meta,
                SplitStrategy::MinDepth,
            )
            .unwrap(),
        ],
        Case::General | Case::Multi | Case::GeneralModulus(_) | Case::MultiModulus(_) => tables
            .iter()
            .enumerate()
            .map(|(index, table)| {
                // A later LUT with a lower coefficient scale retains more
                // output width than the LUT evaluated before it.
                let coeffs_meta = if index == 1 {
                    CoeffsMeta::from_delta_budget(LUT_LOG_DELTA - 5, params.base2k)
                } else {
                    coeffs_meta
                };
                EncodedLut::general(host_module, table, params.base2k.into(), coeffs_meta, SplitStrategy::MinDepth).unwrap()
            })
            .collect(),
    };
    for lut in &host_luts {
        assert_eq!(lut.message_modulus(), p);
        if let Some(series) = lut.general_series() {
            assert_eq!(series.degree(), p - 1);
        }
    }
    let padded_luts: Vec<_> = if p.is_power_of_two() {
        Vec::new()
    } else {
        tables
            .iter()
            .enumerate()
            .map(|(index, table)| {
                let mut padded = table.clone();
                padded.resize(p.next_power_of_two(), F::zero());
                let lut = EncodedLut::general(
                    host_module,
                    &padded,
                    params.base2k.into(),
                    CoeffsMeta::from_delta_budget(if index == 1 { LUT_LOG_DELTA - 5 } else { LUT_LOG_DELTA }, params.base2k),
                    SplitStrategy::MinDepth,
                )
                .unwrap();
                let scale = INPUT_LOG_DELTA + lut.log_msg_ratio();
                assert!(host_luts[index].consumed_bits(scale) <= lut.consumed_bits(scale));
                assert!(host_luts[index].general_series().unwrap().degree() < lut.general_series().unwrap().degree());
                lut.transfer_to(module)
            })
            .collect()
    };
    let plan = plan.with_functional_bootstrap(&host_luts[0]).unwrap();
    let log_msg_ratio = host_luts[0].log_msg_ratio();
    let log_modulus_in = INPUT_LOG_DELTA + log_msg_ratio;
    let k_in = plan.input_k(log_modulus_in);
    let output_k = log_modulus_in + 2 * INPUT_LOG_DELTA;
    let functional_k = plan.functional_bootstrap_k(output_k, INPUT_LOG_DELTA, &host_luts[0]).unwrap();
    // A first factor applied by the raise consumes no modulus.
    let free = if first_factor_on_raise {
        plan.coeffs_to_slots().coeffs_meta().log_delta()
    } else {
        0
    };
    match case {
        Case::General => assert_eq!(functional_k, 769 + guard_bits - free),
        Case::Multi => assert_eq!(functional_k, 814 + guard_bits),
        Case::Binary(_) => assert_eq!(functional_k, 613 + guard_bits),
        Case::GeneralModulus(_) | Case::MultiModulus(_) => {}
    }
    let k_boot = functional_k.next_multiple_of(2 * params.base2k);
    let backend_luts: Vec<_> = host_luts.iter().map(|lut| lut.transfer_to(module)).collect();
    let tp = CKKSTestParams {
        k: k_boot,
        prec_meta: GLWEPlaintextMeta {
            scale: Scale::Log(INPUT_LOG_DELTA),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        },
        prec_log_budget: 10,
        hw: 192,
        dsize: 2,
        rank: 1,
        ..params
    };
    let encoder = ReferenceEncoder::<E>::new::<F>(params.n / 2).unwrap();

    let initial_tmp;
    let mut scratch = {
        let mut ct = module.ckks_ciphertext_alloc::<Standard>(params.base2k.into(), k_boot.into());
        ct.set_meta(tp.prec().meta);
        initial_tmp = <Module<BE> as CKKSAllOpsTmpBytes<BE>>::ckks_all_ops_with_atk_tmp_bytes(
            module,
            &ct,
            &ckks_spec(params.n, params.base2k, EVAL_LOG_DELTA, params.base2k),
            &tp.tsk_layout(),
            &tp.atk_layout(),
        );
        ScratchOwned::<BE>::alloc(initial_tmp)
    };
    let ctx = compile_context::<BE, F>(module, params.base2k.into(), &plan);
    let padded_ctx = if padded_luts.is_empty() {
        None
    } else {
        let plan = fbt_plan(params.base2k, guard_bits, first_factor_on_raise);
        Some(compile_context::<BE, F>(module, params.base2k.into(), &plan))
    };
    let keys_layout = BootstrappingKeysLayout {
        rotation_keys: plan
            .key_widths(tp.log_n(), k_boot, k_in, INPUT_LOG_DELTA)
            .rotation_keys
            .into_keys()
            .map(|p| (p, tp.atk_layout()))
            .collect(),
        first_factor_key: first_factor_on_raise.then(|| tp.first_factor_key_layout(&plan, k_boot, log_modulus_in)),
        conversion_keys: None,
        tensor_key: tp.tsk_layout(),
        // The first-factor keys switch back to the dense secret.
        encapsulation: plan.sparse_secret_hamming_weight().map(|_| EncapsulationKeysLayout {
            dense_to_sparse: tp.ksk_layout(log_modulus_in),
            sparse_to_dense: (!first_factor_on_raise).then(|| tp.ksk_layout(k_boot)),
        }),
    };
    let output_spec = ckks_spec(params.n, params.base2k, INPUT_LOG_DELTA, k_boot - INPUT_LOG_DELTA);
    let input_spec = ckks_spec(params.n, params.base2k, INPUT_LOG_DELTA, k_in - INPUT_LOG_DELTA);
    let boot_tmp = module.ckks_functional_bootstrap_tmp_bytes(&output_spec, &input_spec, &ctx, &backend_luts, &keys_layout);
    if backend_luts.iter().any(|lut| lut.requires_eval_mod()) {
        let boot_layout = crate::CKKSLayout {
            glwe_layout: output_spec.glwe_layout,
            meta: GLWEPlaintextMeta::default(),
        };
        let boot_ct_bytes = module.glwe_bytes_of_from_infos(&boot_layout);
        let eval_mod_tmp =
            module.ckks_eval_mod_tmp_bytes(&boot_layout, &boot_layout, ctx.eval_mod().unwrap(), &keys_layout.tensor_key);
        assert!(boot_tmp >= 4 * boot_ct_bytes + eval_mod_tmp);
    }

    let (sk_raw, sk) = gen_sk_with_raw(&tp, module, host_module, [0u8; 32]);
    let (mut xs, mut xe, mut xa) = (module.source([7u8; 32]), module.source([2u8; 32]), module.source([1u8; 32]));
    let mut keys = ctx
        .generate_keys(
            module,
            &sk_raw,
            &keys_layout,
            &mut xs,
            &mut xe,
            &mut xa,
            &mut scratch.borrow(),
        )
        .unwrap()
        .prepare(module, &mut scratch.borrow())
        .unwrap();

    let mut source = module.source([9u8; 32]);
    let sample = |source: &mut Source| ((source.next_f64(0.0, 1.0) * (3 * p) as f64) as isize) - p as isize;
    for slots_kind in [SlotsKind::Complex, SlotsKind::Real] {
        let messages_re: Vec<_> = (0..params.n / 2)
            .map(|i| {
                if i < 3 * p {
                    i as isize - p as isize
                } else {
                    sample(&mut source)
                }
            })
            .collect();
        let messages_im: Vec<_> = (0..params.n / 2)
            .map(|_| {
                if slots_kind == SlotsKind::Real {
                    0
                } else {
                    sample(&mut source)
                }
            })
            .collect();
        let re: Vec<F> = messages_re.iter().map(|&value| F::from_isize(value).unwrap()).collect();
        let im: Vec<F> = messages_im.iter().map(|&value| F::from_isize(value).unwrap()).collect();
        let mut ct = ckks_encrypt_with_prec(
            &tp,
            module,
            host_module,
            &encoder,
            &sk,
            k_in,
            &re,
            &im,
            input_spec,
            &mut scratch.borrow(),
        );
        ct.set_slots(slots_kind);

        // One entry point for one LUT or many; the slot kind of the input
        // selects the pipeline.
        let mut outputs: Vec<_> = backend_luts
            .iter()
            .map(|_| module.ckks_ciphertext_alloc(params.base2k.into(), k_boot.into()))
            .collect();
        let logged = LoggedBootstrappingKeys::new::<BE>(&keys);
        with_scratch::<BE, _>(boot_tmp, |s| {
            module.ckks_functional_bootstrap(&mut outputs, &ct, &ctx, &backend_luts, &logged, s)
        })
        .unwrap();
        let widths = plan.key_widths(tp.log_n(), k_boot, k_in, INPUT_LOG_DELTA);
        logged.assert_lookups_at(&widths, "functional bootstrap");

        // The steps by hand give the whole op, labels included, and stamp nothing.
        let run = ctx.run(ct.meta());
        let mut coeffs = module.ckks_ciphertext_alloc_from_infos(&ct);
        let mut raised = module.ckks_ciphertext_alloc(params.base2k.into(), k_boot.into());
        let mut stepped: Vec<_> = backend_luts
            .iter()
            .map(|_| fixture_ciphertext(module, &output_spec, 43))
            .collect();
        with_scratch::<BE, _>(boot_tmp, |s| {
            module.ckks_double_into(&mut coeffs, &ct, s)?;
            module.ckks_slots_to_coeffs_assign(&mut coeffs, &run, &keys, s)?;
            module.ckks_mod_raise(&mut raised, &mut coeffs, &run, &keys, s)?;
            module.ckks_coeffs_to_slots_assign(&mut raised, &run, &keys, s)?;
            module.ckks_eval_lut(&mut stepped, &raised, &run, &backend_luts, &keys, s)
        })
        .unwrap();
        for (got, want) in stepped.iter().zip(&outputs) {
            assert_eq!(snapshot::<BE, _, Standard>(got), snapshot::<BE, _, Standard>(want));
        }

        // The step runs on exactly the scratch it advertises, and refuses one byte less.
        let mut exact: Vec<_> = backend_luts
            .iter()
            .map(|_| fixture_ciphertext(module, &output_spec, 47))
            .collect();
        let lut_tmp = module.ckks_eval_lut_tmp_bytes(&exact[0], &raised, &run, &backend_luts, &keys_layout);
        with_scratch::<BE, _>(lut_tmp, |s| {
            module.ckks_eval_lut(&mut exact, &raised, &run, &backend_luts, &keys, s)
        })
        .unwrap();
        for (got, want) in exact.iter().zip(&stepped) {
            assert_eq!(snapshot::<BE, _, Standard>(got), snapshot::<BE, _, Standard>(want));
        }
        let mut short: Vec<_> = backend_luts
            .iter()
            .map(|_| fixture_ciphertext(module, &output_spec, 53))
            .collect();
        let before: Vec<_> = short.iter().map(snapshot::<BE, _, Standard>).collect();
        let error = with_scratch::<BE, _>(lut_tmp - 1, |s| {
            module.ckks_eval_lut(&mut short, &raised, &run, &backend_luts, &keys, s)
        })
        .unwrap_err();
        assert!(
            error.composition().is_none() && error.to_string().contains("needs a scratch arena"),
            "{error}"
        );
        let after: Vec<_> = short.iter().map(snapshot::<BE, _, Standard>).collect();
        assert_eq!(after, before, "a refused step wrote res");

        let mut refused: Vec<_> = backend_luts
            .iter()
            .map(|_| fixture_ciphertext(module, &output_spec, 23))
            .collect();
        let mut other_radix = output_spec;
        other_radix.glwe_layout.base2k = (params.base2k - 1).into();
        let a_radix = fixture_ciphertext(module, &other_radix, 29);
        let error = eval_lut_refusal(&mut refused, &a_radix, |res, a, s| {
            module.ckks_eval_lut(res, a, &run, &backend_luts, &keys, s)
        });
        assert_invalid_operand("two radices", &error, "ckks_eval_lut", "takes ciphertexts of one base2k");
        if guard_bits > 0 {
            let a_scale = fixture_ciphertext(
                module,
                &ckks_spec(params.n, params.base2k, guard_bits - 1, k_boot - guard_bits + 1),
                31,
            );
            let error = eval_lut_refusal(&mut refused, &a_scale, |res, a, s| {
                module.ckks_eval_lut(res, a, &run, &backend_luts, &keys, s)
            });
            assert_invalid_operand(
                "guard bits above the scale",
                &error,
                "ckks_eval_lut",
                "the input holds fewer scale bits than the plan's guard bits",
            );
            crate::test_suite::bootstrapping::assert_eval_mod_refuses(
                &mut refused[0],
                &a_scale,
                "the input holds fewer scale bits than the plan's guard bits",
                |res, a, s| module.ckks_bootstrap_eval_mod(res, a, &run, &keys, s),
            );
        }
        let conjugation = keys.rotation_keys.remove(&-1).unwrap();
        let error = eval_lut_refusal(&mut refused, &raised, |res, a, s| {
            module.ckks_eval_lut(res, a, &run, &backend_luts, &keys, s)
        });
        assert!(
            matches!(
                error.composition(),
                Some(CKKSCompositionError::MissingAutomorphismKey { op: "ckks_eval_lut", .. })
            ),
            "{error}"
        );
        keys.rotation_keys.insert(-1, conjugation);
        let mut narrow: Vec<_> = backend_luts
            .iter()
            .map(|_| fixture_ciphertext(module, &ckks_spec(params.n, params.base2k, INPUT_LOG_DELTA, 0), 37))
            .collect();
        let error = eval_lut_refusal(&mut narrow, &raised, |res, a, s| {
            module.ckks_eval_lut(res, a, &run, &backend_luts, &keys, s)
        });
        assert_invalid_operand(
            "outputs narrower than their width",
            &error,
            "ckks_eval_lut",
            "takes outputs of at least",
        );
        let one_bit_short = ckks_spec(
            params.n,
            params.base2k,
            INPUT_LOG_DELTA,
            raised.k().as_usize() - 1 - INPUT_LOG_DELTA,
        );
        let mut narrow: Vec<_> = backend_luts
            .iter()
            .map(|_| fixture_ciphertext(module, &one_bit_short, 39))
            .collect();
        let error = eval_lut_refusal(&mut narrow, &raised, |res, a, s| {
            module.ckks_eval_lut(res, a, &run, &backend_luts, &keys, s)
        });
        assert_invalid_operand(
            "outputs one bit narrower than the input",
            &error,
            "ckks_eval_lut",
            "takes an input no wider than its output",
        );
        if slots_kind == SlotsKind::Complex {
            let c2s_plan = fbt_plan_on(BootstrappingPipeline::C2SFirst, params.base2k, false, false);
            let c2s_ctx = compile_context::<BE, F>(module, params.base2k.into(), &c2s_plan);
            let c2s_run = c2s_ctx.run(ct.meta());
            let error = eval_lut_refusal(&mut refused, &raised, |res, a, s| {
                module.ckks_eval_lut(res, a, &c2s_run, &backend_luts, &keys, s)
            });
            // A C2S-first plan takes no exponential, which a general LUT refuses first.
            let reason = if backend_luts.iter().any(|lut| lut.requires_eval_mod()) {
                "general LUT evaluation requires an ExpCmplx EvalMod plan"
            } else {
                "EvalLut requires an S2C-first run"
            };
            assert_invalid_operand("a C2S-first run", &error, "ckks_eval_lut", reason);
        }
        // The budget of a LUT refuses before the first write.
        let starved = fixture_ciphertext(module, &ckks_spec(params.n, params.base2k, raised.log_delta(), 1), 41);
        let error = eval_lut_refusal(&mut refused, &starved, |res, a, s| {
            module.ckks_eval_lut(res, a, &run, &backend_luts, &keys, s)
        });
        assert!(
            matches!(
                error.composition(),
                Some(CKKSCompositionError::InsufficientHomomorphicCapacity { op: "ckks_eval_lut", .. })
            ),
            "{error}"
        );

        // The message picks the route: the same raised input bound to a complex message takes the split and gives other
        // digits.
        if slots_kind == SlotsKind::Real {
            let mut as_complex: Vec<_> = backend_luts
                .iter()
                .map(|_| module.ckks_ciphertext_alloc(params.base2k.into(), k_boot.into()))
                .collect();
            let complex_run = ctx.run(GLWEPlaintextMeta {
                slots: SlotsKind::Complex,
                ..ct.meta()
            });
            with_scratch::<BE, _>(boot_tmp, |s| {
                module.ckks_eval_lut(&mut as_complex, &raised, &complex_run, &backend_luts, &keys, s)
            })
            .unwrap();
            assert!(
                as_complex
                    .iter()
                    .zip(&stepped)
                    .any(|(got, want)| snapshot::<BE, _, Standard>(got).digits != snapshot::<BE, _, Standard>(want).digits),
                "real and complex labels took one route"
            );
        }

        for (index, (output, table)) in outputs.iter().zip(&tables).enumerate() {
            let lut = &backend_luts[index];
            let output_log_delta = INPUT_LOG_DELTA + lut.log_msg_ratio();
            let eval_mod_bits = if lut.requires_eval_mod() {
                plan.eval_mod().consumed_bits()
            } else {
                0
            };
            let expected_k = k_boot
                - plan.c2s_guard_bits()
                - plan.coeffs_to_slots().consumed_bits()
                - eval_mod_bits
                - lut.consumed_bits(output_log_delta);
            assert_eq!(output.k().as_usize(), expected_k);
            assert_eq!(output.log_delta(), output_log_delta);
            assert_eq!(output.slots(), slots_kind);
            let (got_re, got_im) =
                ckks_decrypt_decode::<BE, F, E, Standard>(&tp, module, &encoder, output, &sk, &mut scratch.borrow());
            let want_re: Vec<F> = messages_re
                .iter()
                .map(|&message| table[message.rem_euclid(p as isize) as usize])
                .collect();
            let want_im: Vec<F> = if slots_kind == SlotsKind::Real {
                vec![F::zero(); messages_im.len()]
            } else {
                messages_im
                    .iter()
                    .map(|&message| table[message.rem_euclid(p as isize) as usize])
                    .collect()
            };
            for (got, want, part) in [(&got_re, &want_re, "re"), (&got_im, &want_im, "im")] {
                let stats = precision_stats(got, want, output.log_delta());
                assert!(
                    stats.min_log2_prec >= 8.0,
                    "functional bootstrapping [{index}] ({part}) worst slot had {:.1} bits (average {:.1})",
                    stats.min_log2_prec,
                    stats.avg_log2_prec
                );
            }
        }

        if let Some(padded_ctx) = &padded_ctx {
            let mut rejected = vec![module.ckks_ciphertext_alloc(params.base2k.into(), k_boot.into())];
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_functional_bootstrap(&mut rejected, &ct, padded_ctx, &backend_luts[..1], &keys, s)
            })
            .unwrap_err();
            assert_invalid_operand(
                "functional bootstrap refusal",
                &error,
                "ckks_functional_bootstrap",
                "context must be configured",
            );
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_functional_bootstrap(&mut rejected, &ct, &ctx, &padded_luts[..1], &keys, s)
            })
            .unwrap_err();
            assert_invalid_operand(
                "functional bootstrap refusal",
                &error,
                "ckks_functional_bootstrap",
                "context must be configured",
            );
            let error = with_scratch::<BE, _>(0, |s| module.ckks_bootstrap(&mut rejected[0], &ct, &ctx, &keys, s)).unwrap_err();
            assert_ckks_error(
                "functional bootstrap refusal",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_bootstrap",
                    reason: "requires an identity bootstrapping context".into(),
                },
            );
            let encode_padded = |messages: &[isize]| {
                messages
                    .iter()
                    .map(|&m| F::from_usize(m.rem_euclid(p as isize) as usize).unwrap())
                    .collect::<Vec<_>>()
            };
            let mut padded_ct = ckks_encrypt_with_prec(
                &tp,
                module,
                host_module,
                &encoder,
                &sk,
                k_in,
                &encode_padded(&messages_re),
                &encode_padded(&messages_im),
                input_spec,
                &mut scratch.borrow(),
            );
            padded_ct.set_slots(slots_kind);
            let mut padded_outputs: Vec<_> = padded_luts
                .iter()
                .map(|_| module.ckks_ciphertext_alloc(params.base2k.into(), k_boot.into()))
                .collect();
            let padded_tmp =
                module.ckks_functional_bootstrap_tmp_bytes(&output_spec, &input_spec, padded_ctx, &padded_luts, &keys_layout);
            with_scratch::<BE, _>(padded_tmp, |s| {
                module.ckks_functional_bootstrap(&mut padded_outputs, &padded_ct, padded_ctx, &padded_luts, &keys, s)
            })
            .unwrap();
            for (native, padded) in outputs.iter().zip(&padded_outputs) {
                let (native_re, native_im) =
                    ckks_decrypt_decode::<BE, F, E, Standard>(&tp, module, &encoder, native, &sk, &mut scratch.borrow());
                let (padded_re, padded_im) =
                    ckks_decrypt_decode::<BE, F, E, Standard>(&tp, module, &encoder, padded, &sk, &mut scratch.borrow());
                for (got, want) in [(&native_re, &padded_re), (&native_im, &padded_im)] {
                    let stats = precision_stats(got, want, native.log_delta());
                    assert!(
                        stats.min_log2_prec >= 8.0,
                        "native/padded p={p}: {:.1} bits",
                        stats.min_log2_prec
                    );
                }
            }
        }

        if slots_kind == SlotsKind::Complex && matches!(case, Case::General) {
            let wrong_ratio_lut = EncodedLut::binary(
                host_module,
                F::zero(),
                F::from_usize(1).unwrap(),
                EXP_DEGREE,
                K_INTERVAL,
                LOG_INTERVAL_REDUCTION,
                params.base2k.into(),
                coeffs_meta,
                SplitStrategy::MinDepth,
            )
            .unwrap();
            let mut output = module.ckks_ciphertext_alloc(params.base2k.into(), k_boot.into());
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_functional_bootstrap(
                    std::slice::from_mut(&mut output),
                    &ct,
                    &ctx,
                    std::slice::from_ref(&wrong_ratio_lut),
                    &keys,
                    s,
                )
            })
            .unwrap_err();
            assert_invalid_operand(
                "functional bootstrap refusal",
                &error,
                "ckks_functional_bootstrap",
                "log_msg_ratio",
            );

            // The LUT step runs no EvalRound+ bypass: a plan with one refuses the functional bootstrap, and an identity
            // context with one refuses the functional bootstrap and the LUT step.
            let bypass = "the functional bootstrap does not run the EvalRound+ bypass";
            let bypass_plan = fbt_plan_on(BootstrappingPipeline::S2CFirst, params.base2k, false, true);
            let error = bypass_plan.clone().with_functional_bootstrap(&host_luts[0]).unwrap_err();
            assert_eq!(
                error.downcast_ref::<CKKSCompositionError>(),
                Some(&CKKSCompositionError::InvalidPlan {
                    plan: "BootstrappingPlan",
                    reason: bypass.into(),
                }),
                "a functional plan with EvalRound+: {error}"
            );
            let bypass_ctx = compile_context::<BE, F>(module, params.base2k.into(), &bypass_plan);
            let mut bypass_outputs: Vec<_> = backend_luts
                .iter()
                .map(|_| fixture_ciphertext(module, &output_spec, 59))
                .collect();
            let before: Vec<_> = bypass_outputs.iter().map(snapshot::<BE, _, Standard>).collect();
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_functional_bootstrap(&mut bypass_outputs, &ct, &bypass_ctx, &backend_luts, &keys, s)
            })
            .unwrap_err();
            assert_ckks_error(
                "a functional bootstrap on an EvalRound+ context",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_functional_bootstrap",
                    reason: bypass.into(),
                },
            );
            let after: Vec<_> = bypass_outputs.iter().map(snapshot::<BE, _, Standard>).collect();
            assert_eq!(after, before, "a refused functional bootstrap wrote its outputs");
            let bypass_run = bypass_ctx.run(ct.meta());
            let error = eval_lut_refusal(&mut refused, &raised, |res, a, s| {
                module.ckks_eval_lut(res, a, &bypass_run, &backend_luts, &keys, s)
            });
            assert_ckks_error(
                "a LUT step of an EvalRound+ run",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_eval_lut",
                    reason: bypass.into(),
                },
            );

            // A wider allocation reused at a narrower effective width runs on the scratch queried for that output, whose
            // polynomial destinations are sized at the allocation.
            let mut wide_output = module.ckks_ciphertext_alloc(params.base2k.into(), (k_boot + 4 * params.base2k).into());
            wide_output.set_k(k_boot.into());
            let wide_tmp =
                module.ckks_functional_bootstrap_tmp_bytes(&wide_output, &input_spec, &ctx, &backend_luts, &keys_layout);
            with_scratch::<BE, _>(wide_tmp, |s| {
                module.ckks_functional_bootstrap(std::slice::from_mut(&mut wide_output), &ct, &ctx, &backend_luts, &keys, s)
            })
            .unwrap();
        }

        // The transform feeding a compact cosine does not scale by the `1/K` the cosine of a binary LUT reads: an
        // identity context with one refuses the functional bootstrap and the LUT step.
        if slots_kind == SlotsKind::Complex && matches!(case, Case::Binary(_)) {
            let identity = fbt_plan(params.base2k, guard_bits, first_factor_on_raise);
            let compact = BootstrappingPlan::new(
                BootstrappingPipeline::S2CFirst,
                BootstrappingTechniques {
                    sparse_secret_encapsulation: Some(SparseSecretEncapsulation { hamming_weight: 32 }),
                    eval_round_plus: None,
                },
                identity.coeffs_to_slots().clone(),
                compact_cosine_plan(EVAL_LOG_DELTA),
                identity.slots_to_coeffs().clone(),
            )
            .and_then(|plan| plan.with_c2s_guard_bits(guard_bits))
            .unwrap();
            let reason = compact.eval_mod().lut_refusal().unwrap();
            let compact_ctx = compile_context::<BE, F>(module, params.base2k.into(), &compact);
            let mut output = [fixture_ciphertext(module, &output_spec, 61)];
            let before = snapshot::<BE, _, Standard>(&output[0]);
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_functional_bootstrap(&mut output, &ct, &compact_ctx, &backend_luts, &keys, s)
            })
            .unwrap_err();
            assert_ckks_error(
                "a functional bootstrap on a compact cosine",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_functional_bootstrap",
                    reason: reason.into(),
                },
            );
            assert_eq!(
                snapshot::<BE, _, Standard>(&output[0]),
                before,
                "a refused functional bootstrap wrote its output"
            );
            let compact_run = compact_ctx.run(ct.meta());
            let error = eval_lut_refusal(&mut refused, &raised, |res, a, s| {
                module.ckks_eval_lut(res, a, &compact_run, &backend_luts, &keys, s)
            });
            assert_ckks_error(
                "a LUT step on a compact cosine",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_eval_lut",
                    reason: reason.into(),
                },
            );
        }

        if slots_kind == SlotsKind::Complex && matches!(case, Case::Multi | Case::MultiModulus(_)) {
            let luts = &backend_luts;
            let mut outputs: Vec<_> = luts
                .iter()
                .map(|_| module.ckks_ciphertext_alloc(params.base2k.into(), k_boot.into()))
                .collect();
            outputs[1].set_k((k_boot - params.base2k).into());
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_functional_bootstrap(&mut outputs, &ct, &ctx, luts, &keys, s)
            })
            .unwrap_err();
            assert_ckks_error(
                "functional bootstrap refusal",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_functional_bootstrap",
                    reason: "LUT outputs must share one rank-1 layout".into(),
                },
            );
            let error =
                with_scratch::<BE, _>(0, |s| module.ckks_functional_bootstrap(&mut [], &ct, &ctx, &[], &keys, s)).unwrap_err();
            assert_ckks_error(
                "functional bootstrap without LUTs",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_functional_bootstrap",
                    reason: "needs at least one LUT".into(),
                },
            );
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_functional_bootstrap(&mut outputs[..1], &ct, &ctx, luts, &keys, s)
            })
            .unwrap_err();
            assert_ckks_error(
                "functional bootstrap of fewer outputs than LUTs",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_functional_bootstrap",
                    reason: format!("the number of outputs differs from the number of LUTs (1 vs {})", luts.len()),
                },
            );

            outputs[1].set_k(k_boot.into());
            let mixed_ratio_luts = vec![
                EncodedLut::general(
                    host_module,
                    &tables[0],
                    params.base2k.into(),
                    coeffs_meta,
                    SplitStrategy::MinDepth,
                )
                .unwrap(),
                EncodedLut::general(
                    host_module,
                    &tables[0][..p - 1],
                    params.base2k.into(),
                    coeffs_meta,
                    SplitStrategy::MinDepth,
                )
                .unwrap(),
            ];
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_functional_bootstrap(&mut outputs[..2], &ct, &ctx, &mixed_ratio_luts, &keys, s)
            })
            .unwrap_err();
            assert_ckks_error(
                "functional bootstrap refusal",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_functional_bootstrap",
                    reason: "LUTs must have the same message modulus".into(),
                },
            );

            // The LUT step refuses on an empty arena and leaves every output as it was.
            let before: Vec<_> = outputs.iter().map(|ct| snapshot::<BE, _, Standard>(ct)).collect();
            let run = ctx.run(ct.meta());
            let error =
                with_scratch::<BE, _>(0, |s| module.ckks_eval_lut(&mut outputs[..0], &raised, &run, &[], &keys, s)).unwrap_err();
            assert_ckks_error(
                "LUT step without LUTs",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_eval_lut",
                    reason: "needs at least one LUT".into(),
                },
            );
            let error =
                with_scratch::<BE, _>(0, |s| module.ckks_eval_lut(&mut outputs[..1], &raised, &run, luts, &keys, s)).unwrap_err();
            assert_ckks_error(
                "LUT step of fewer outputs than LUTs",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_eval_lut",
                    reason: format!("the number of outputs differs from the number of LUTs (1 vs {})", luts.len()),
                },
            );
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_eval_lut(&mut outputs[..2], &raised, &run, &mixed_ratio_luts, &keys, s)
            })
            .unwrap_err();
            assert_ckks_error(
                "LUT step of unequal moduli",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_eval_lut",
                    reason: "LUTs must have the same message modulus".into(),
                },
            );
            let replicated_meta = CoeffsMeta {
                meta: GLWEPlaintextMeta {
                    slot_layout: SlotLayout::Replicated(ShapingUnit::U16_40.layout(1).unwrap()),
                    ..coeffs_meta.meta
                },
                ..coeffs_meta
            };
            let replicated_luts = vec![
                EncodedLut::general(
                    host_module,
                    &tables[0],
                    params.base2k.into(),
                    replicated_meta,
                    SplitStrategy::MinDepth,
                )
                .unwrap(),
            ];
            let other_layout = "the constants are encoded for another slot layout than the input's";
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_functional_bootstrap(&mut outputs[..1], &ct, &ctx, &replicated_luts, &keys, s)
            })
            .unwrap_err();
            assert_ckks_error(
                "replicated LUT constants",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_functional_bootstrap",
                    reason: other_layout.into(),
                },
            );
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_eval_lut(&mut outputs[..1], &raised, &run, &replicated_luts, &keys, s)
            })
            .unwrap_err();
            assert_ckks_error(
                "LUT step of replicated constants",
                &error,
                CKKSCompositionError::InvalidOperand {
                    op: "ckks_eval_lut",
                    reason: other_layout.into(),
                },
            );
            let off_circle = OffCirclePlan {
                ctx: &ctx,
                plan: EvalModPlan {
                    scaling: Some(1.0),
                    ..*ctx.eval_mod_plan()
                },
                runs_eval_mod: true,
            };
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_eval_lut(&mut outputs[..luts.len()], &raised, &off_circle, luts, &keys, s)
            })
            .unwrap_err();
            assert_invalid_operand(
                "LUT step of a plan off the unit circle",
                &error,
                "ckks_eval_lut",
                "unit-circle ExpCmplx",
            );
            let no_eval_mod = OffCirclePlan {
                ctx: &ctx,
                plan: *ctx.eval_mod_plan(),
                runs_eval_mod: false,
            };
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_eval_lut(&mut outputs[..luts.len()], &raised, &no_eval_mod, luts, &keys, s)
            })
            .unwrap_err();
            assert_invalid_operand(
                "LUT step of a plan without EvalMod",
                &error,
                "ckks_eval_lut",
                "the plan runs no EvalMod on the standard ring",
            );
            for (ct, snap) in outputs.iter().zip(&before) {
                assert_eq!(&snapshot::<BE, _, Standard>(ct), snap);
            }

            let binary_luts = vec![
                EncodedLut::general(
                    host_module,
                    &tables[0][..2],
                    params.base2k.into(),
                    coeffs_meta,
                    SplitStrategy::MinDepth,
                )
                .unwrap(),
                EncodedLut::binary(
                    host_module,
                    tables[0][0],
                    tables[0][1],
                    EXP_DEGREE,
                    K_INTERVAL,
                    LOG_INTERVAL_REDUCTION,
                    params.base2k.into(),
                    coeffs_meta,
                    SplitStrategy::MinDepth,
                )
                .unwrap(),
            ];
            let error = with_scratch::<BE, _>(0, |s| {
                module.ckks_functional_bootstrap(&mut outputs[..2], &ct, &ctx, &binary_luts, &keys, s)
            })
            .unwrap_err();
            assert_invalid_operand(
                "functional bootstrap refusal",
                &error,
                "ckks_functional_bootstrap",
                "log_msg_ratio",
            );
        }
    }

    if matches!(case, Case::General) {
        let insufficient_k = INPUT_LOG_DELTA + plan.pre_mod_up_consumed_bits() - 1;
        let zeros = vec![F::zero(); params.n / 2];
        let ct = ckks_encrypt_with_prec(
            &tp,
            module,
            host_module,
            &encoder,
            &sk,
            insufficient_k,
            &zeros,
            &zeros,
            ckks_spec(params.n, params.base2k, INPUT_LOG_DELTA, insufficient_k - INPUT_LOG_DELTA),
            &mut scratch.borrow(),
        );
        let mut output = module.ckks_ciphertext_alloc(params.base2k.into(), k_boot.into());
        let error = with_scratch::<BE, _>(0, |s| {
            module.ckks_functional_bootstrap(std::slice::from_mut(&mut output), &ct, &ctx, &backend_luts, &keys, s)
        })
        .unwrap_err();
        assert_ckks_error(
            "functional bootstrap refusal",
            &error,
            CKKSCompositionError::InsufficientHomomorphicCapacity {
                op: "ckks_functional_bootstrap",
                available_log_budget: ct.log_budget(),
                required_bits: plan.slots_to_coeffs().consumed_bits(),
            },
        );
    }
}

/// A plan that reads as `ctx` except for its EvalMod recipe, which it may not run.
struct OffCirclePlan<'a, BE: Backend, F> {
    ctx: &'a crate::layouts::BootstrappingContextPrepared<BE, F>,
    plan: EvalModPlan,
    runs_eval_mod: bool,
}

impl<BE: Backend, F> CKKSEvalModInfos<BE, F> for OffCirclePlan<'_, BE, F> {
    fn eval_mod_plan(&self) -> &EvalModPlan {
        &self.plan
    }

    fn eval_mod_standard(&self) -> Option<&EvalMod<F, CKKSPlaintextOwned<BE>>> {
        self.ctx.eval_mod().filter(|_| self.runs_eval_mod)
    }

    fn eval_mod_ci(&self) -> Option<&crate::layouts::EvalModCIPrepared<BE, F>> {
        None
    }

    fn c2s_guard_bits(&self) -> usize {
        self.ctx.c2s_guard_bits()
    }

    fn real_part_on_real_slots(&self) -> bool {
        true
    }

    fn eval_round_plus(&self) -> bool {
        false
    }

    fn message(&self) -> Option<GLWEPlaintextMeta> {
        None
    }

    fn stamp_eval_mod_output<C: SetCKKSInfos>(&self, _op: &'static str, _res: &mut C) -> crate::CKKSResult<()> {
        Ok(())
    }

    fn eval_lut_output(
        &self,
        _op: &'static str,
        _lut: &EncodedLut<CKKSPlaintextOwned<BE>>,
        _a_k: usize,
    ) -> crate::CKKSResult<Option<(GLWEPlaintextMeta, usize)>> {
        Ok(None)
    }
}

fn fbt_plan(base2k: usize, guard_bits: usize, first_factor_on_raise: bool) -> BootstrappingPlan {
    fbt_plan_on(BootstrappingPipeline::S2CFirst, base2k, first_factor_on_raise, false)
        .with_c2s_guard_bits(guard_bits)
        .unwrap()
}

fn fbt_plan_on(
    pipeline: BootstrappingPipeline,
    base2k: usize,
    first_factor_on_raise: bool,
    eval_round_plus: bool,
) -> BootstrappingPlan {
    let slots_to_coeffs = DFTPlan::new(
        DFTType::Decode,
        vec![(2, 4), (3, 4), (2, 4)],
        DFTOutputFormat::SplitRealAndImag,
        CoeffsMeta::from_delta_budget(45, 2),
    )
    .unwrap()
    .with_scaling(0.5)
    .unwrap();
    let coeffs_to_slots = DFTPlan::new(
        DFTType::Encode,
        vec![(2, 4), (3, 4), (2, 4)],
        DFTOutputFormat::SplitRealAndImag,
        CoeffsMeta::from_delta_budget(50, 2),
    )
    .unwrap();
    let coeffs_to_slots = if first_factor_on_raise {
        coeffs_to_slots.with_first_factor_on_raise()
    } else {
        coeffs_to_slots
    };
    BootstrappingPlan::new(
        pipeline,
        BootstrappingTechniques {
            sparse_secret_encapsulation: Some(SparseSecretEncapsulation { hamming_weight: 32 }),
            eval_round_plus: eval_round_plus.then(|| EvalRoundPlus {
                coeffs_to_slots_bypass: DFTPlan::new(
                    DFTType::Encode,
                    vec![(2, 4), (3, 4), (2, 4)],
                    DFTOutputFormat::SplitRealAndImag,
                    CoeffsMeta::from_delta_budget(55, 2),
                )
                .unwrap(),
            }),
        },
        coeffs_to_slots,
        exponential_or_cosine(pipeline == BootstrappingPipeline::S2CFirst && !eval_round_plus, base2k),
        slots_to_coeffs,
    )
    .unwrap()
}

/// The complex exponential, or, off the route of one EvalMod that the plan refuses it on, a cosine of its fit.
fn exponential_or_cosine(one_eval_mod: bool, base2k: usize) -> EvalModPlan {
    let exponential = EvalModPlan::complex_exponential(
        EXP_DEGREE,
        K_INTERVAL,
        LOG_INTERVAL_REDUCTION,
        SplitStrategy::MinDepth,
        CoeffsMeta::from_delta_budget(EVAL_LOG_DELTA, base2k),
        EVAL_LOG_DELTA,
    );
    if one_eval_mod {
        exponential
    } else {
        EvalModPlan {
            eval_mod_type: EvalModType::CosCheby,
            scaling: None,
            ..exponential
        }
    }
}
