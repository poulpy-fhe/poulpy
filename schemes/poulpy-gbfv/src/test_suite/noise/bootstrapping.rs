//! Ring and field bootstrapping: at small parameters, step by step, on a precision schedule, with a client
//! backend, and at Magma's parameters.

use std::sync::Arc;

use anyhow::Result;
use dashu_int::{IBig, UBig, ops::RemEuclid};
use poulpy_core::{
    Distribution,
    api::{GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{GLWELayout, GLWESecretAlloc, GLWEToBackendMut, IntPolyInfos, LWEInfos, Parity, TorusPrecision},
    security::{RlweParams, SecretSpec, ValidateSecurity},
    test_suite::{assert_wipes_scratch, with_scratch},
};
use poulpy_hal::{
    layouts::{CopyFromHost, CopyToHost, Module},
    source::Source,
};

use crate::{
    api::{
        GBFVBootstrappingOps, GBFVLinearTransformationHostOps, GBFVLinearTransformationOps, GBFVMulOps,
        GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory,
    },
    bootstrapping::{eval_map::slot_to_coeff_position, polynomial::LutSymmetry},
    layouts::{
        GBFVBootstrappingKeysPrepared, GBFVBootstrappingLevels, GBFVBootstrappingModulus, GBFVBootstrappingSecrets,
        GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos,
        GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextOwned, SetGBFVInfos,
    },
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl, GBFVPolynomialEvaluationImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        Host, HostCiphertext,
        bootstrapping::{
            GBFVBootstrappingStep, TestBootstrapping, bootstrapped_slots, bootstrapping_input, bootstrapping_steps, fresh_passes,
            magma_field_variant, small_bootstrapping, small_bootstrapping_and_keys, small_bootstrapping_with_keys, small_levels,
            small_worst_case, transfer_key_set,
        },
        bootstrapping_n14::{
            BOOT_BASE2K, BOOT_K, MAGMA_DENSE_H, MAGMA_LOG_N, MAGMA_LUT, MAGMA_SPARSE_H, gbfv_bootstrapping_n14_steps, n14_setup,
        },
        encoding::EncodingTestOps,
        encryption::{
            CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, PreparedSecret,
            RawSecret, decrypt, noise_budget,
        },
        mul::MulTestOps,
    },
};

/// Bootstraps `ct` into `dst` on `prepared`, in an arena of `bytes`.
fn magma_bootstrap<BE>(
    module: &Module<BE>,
    prepared: &GBFVBootstrappingSetupPrepared<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    ct: &GBFVCiphertextOwned<BE>,
    keys: &GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>,
    bytes: usize,
) -> Result<()>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVBootstrappingOps<BE>,
{
    with_scratch::<BE, _>(bytes, |scratch| module.gbfv_bootstrap(dst, ct, prepared, keys, scratch))
}

/// Ring bootstrapping with Magma's parameters and its test (`Ring_bootstrapping_test.m`), see
/// `magma_bootstrap_run`: random slots in `[0, p)`, decomposition without `stc_first`,
/// the output decrypting to the same slots.
pub fn test_gbfv_bootstrap_ring<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    magma_bootstrap_run(module, GBFVBootstrappingVariant::Ring { stc_first: false });
}

/// Field bootstrapping with Magma's parameters and its test (`Field_bootstrapping_test.m`), see
/// `magma_bootstrap_run`: random slots in `[0, 4)`, the auxiliary modulus, and the
/// lookup table `[3, 0, 1, 2]`, the output decrypting to `lut[m]`.
pub fn test_gbfv_bootstrap_field<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    magma_bootstrap_run(
        module,
        GBFVBootstrappingVariant::Field {
            lut: MAGMA_LUT.iter().map(|&v| UBig::from(v)).collect(),
            symmetry: LutSymmetry::None,
        },
    );
}

/// Bootstrapping with Magma's parameters and its tests (`Ring_bootstrapping_test.m`,
/// `Field_bootstrapping_test.m`): the whole ring of degree `2^14` (conductor `2^15`),
/// `p = 2^16 + 1`, `t = X^2048 - 4`, so 2048 slots, the SlotToCoeff and CoeffToSlot
/// decompositions `[5, 5, 4]` and `[4, 5, 5]`, `K = 15`, and ternary secrets of Hamming weight
/// 1024 (dense) and 32 (sparse), for the bootstrapping `variant`. As Magma's tests, it encrypts
/// random slots, bootstraps and decrypts them back, `lut[m]` for field bootstrapping.
///
/// Poulpy has no ciphertext modulus: the ciphertexts have 323 bits of precision and every key
/// under the dense secret at most 408, within Magma's `q = 2^420`, with 5 digits as Magma's
/// `dnum` (the bootstrapping constants of this module); the sparse ciphertext of the inner
/// product 51 bits and its key 68,
/// near Magma's `sparse_q = 2^60`. The encryption noise has deviation 3.2, core's, Magma's being
/// `sqrt(20 / 2)`. The ciphertexts and every key are within the 128-bit bounds of their secrets,
/// 424 bits for the dense secret and 77 for the sparse one, which the test validates against
/// core's `RlweParams` table, as the CKKS presets do.
///
/// Before the bootstrapping it checks the refusals, each leaving both ciphertexts unchanged: a
/// ciphertext that does not record `t`, a missing automorphism key and an arena below its
/// query. After it, the ciphertext is unchanged, and the result
/// records `t` and decrypts to the expected slots. It prints the
/// noise budget before and after.
///
/// It then bootstraps again on the calibrated precision schedule preset of these parameters
/// (that of [`test_gbfv_bootstrapping_calibration_n14`]), into a destination at the precision of
/// the last step, prints both timings and asserts the same slots and a noise budget within 5 bits
/// of its own without a schedule or of the worst case the calibration measured without one.
///
/// It then measures the computational budget a bootstrapped ciphertext leaves: the smallest
/// input budget that still bootstraps, found by adding to the body of the input noise of
/// increasing size, two bits at a time, until the result no longer decrypts to the expected
/// slots. That threshold covers both what the next bootstrapping needs before its digit
/// extraction (the leading SlotToCoeff stages) and the headroom that keeps the noise inside the
/// domain the polynomial interpolates (`|e| <= K` after the inner product). The output budget
/// less the threshold is what computation may spend between two bootstraps, which the test
/// prints and asserts positive.
///
/// [`test_gbfv_bootstrapping_calibration_n14`]: super::bootstrapping_calibration::test_gbfv_bootstrapping_calibration_n14
fn magma_bootstrap_run<BE>(module: &Module<BE>, variant: GBFVBootstrappingVariant)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
    const OP: &str = "gbfv_bootstrap";
    let name: &str = if ring { "ring bootstrapping" } else { "field bootstrapping" };
    let n: usize = 1 << MAGMA_LOG_N;
    assert_eq!(module.n(), n, "the Magma parameters take a module of degree 2^14");
    let start = std::time::Instant::now();
    let (moduli, setup, layout, prepared, keys_layout) = n14_setup(module, variant.clone(), &GBFVBootstrappingPreset::N14_MAGMA);
    let t: &GBFVPlaintextModulus = moduli.t();
    let nb_slots: usize = setup.nb_slots();
    assert_eq!(nb_slots, 2048);
    // Without `stc_first`, the stages of 5 and 5 factors keep the slots in place and are
    // deferred; field bootstrapping defers none.
    assert_eq!(setup.stc_deferred(), if ring { 2 } else { 0 });
    assert_eq!(bootstrapping_steps(&prepared), gbfv_bootstrapping_n14_steps(ring));
    eprintln!("{name}: setup in {:?}", start.elapsed());

    // The dense secret of Hamming weight 1024.
    let mut raw: RawSecret<BE> = module.glwe_secret_alloc_from_infos(&layout);
    module.glwe_secret_fill_ternary_hw(&mut raw, MAGMA_DENSE_H, &mut Source::new([0xD5; 32]));
    let mut sk: PreparedSecret<BE> = module.glwe_secret_prepared_alloc_from_infos(&layout);
    module.glwe_secret_prepare(&mut sk, &raw);

    let galois: Vec<i64> = setup.galois_elements(module, layout.n);
    // 128 bits of security against core's table, as the CKKS presets validate: the ciphertexts
    // and every key under the dense secret, the dense-to-sparse key under the sparse one.
    let dense = SecretSpec::of(&raw);
    let secrets = GBFVBootstrappingSecrets {
        dense,
        sparse: SecretSpec::new(n, Distribution::TernaryFixed(MAGMA_SPARSE_H)),
    };
    layout.validate_security_128(&dense, &RlweParams).unwrap();
    keys_layout.validate_security_128(&secrets, &RlweParams).unwrap();
    let start = std::time::Instant::now();
    let mut set = None;
    assert_wipes_scratch::<BE>(setup.generate_keys_tmp_bytes(module, &keys_layout), |scratch| {
        set = Some(
            setup
                .generate_keys(
                    module,
                    &raw,
                    &keys_layout,
                    &mut Source::new([0x81; 32]),
                    &mut Source::new([0x82; 32]),
                    &mut Source::new([0x83; 32]),
                    scratch,
                )
                .unwrap(),
        )
    });
    let set = set.unwrap();
    let mut keys: GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> =
        with_scratch::<BE, _>(set.prepare_tmp_bytes(module), |scratch| set.prepare(module, scratch)).unwrap();
    drop(set);
    eprintln!(
        "{name}: {} automorphism keys generated and prepared in {:?}",
        galois.len(),
        start.elapsed()
    );

    // Random slots, in `[0, p)` for ring bootstrapping and in `[0, 4)` for field bootstrapping,
    // embedded in the slots of `t` and encrypted under `t`, as Magma's tests; the bootstrapping
    // returns them, through the lookup table for field bootstrapping.
    let p: UBig = moduli.encoder().characteristic().clone();
    let sparsity: usize = n / nb_slots;
    let vector: Vec<UBig> = match &variant {
        GBFVBootstrappingVariant::Ring { .. } => Host::reduced(&Host::pseudo_random(nb_slots, 0xB0, 20), &p),
        GBFVBootstrappingVariant::Field { lut, .. } => {
            Host::reduced(&Host::pseudo_random(nb_slots, 0xB0, 20), &UBig::from(lut.len()))
        }
    };
    let expected: Vec<UBig> = match &variant {
        GBFVBootstrappingVariant::Ring { .. } => vector.clone(),
        GBFVBootstrappingVariant::Field { lut, .. } => {
            vector.iter().map(|m| lut[usize::try_from(m).unwrap()].clone() % &p).collect()
        }
    };
    let embedded: Vec<IBig> = module
        .embed(
            moduli.encoder(),
            &vector.iter().cloned().map(IBig::from).collect::<Vec<IBig>>(),
            sparsity,
            BOOT_BASE2K,
        )
        .unwrap()
        .into_iter()
        .map(IBig::from)
        .collect();
    let (pt, _) = module.flattened_plaintext(t, &embedded);
    let t_prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(t, &layout, pt.encoded_k());
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut ct, &pt, &t_prepared, &sk, &mut EncryptionSources::new(0xB1));
    ct.set_ptxt_mod(moduli.t().clone());
    let before: f64 = noise_budget(module, &ct, &sk);

    let bytes: usize = module.gbfv_bootstrap_tmp_bytes(&layout, &layout, &prepared, &keys_layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let refused = |dst: &mut GBFVCiphertextOwned<BE>,
                   ct: &GBFVCiphertextOwned<BE>,
                   keys: &GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>,
                   bytes: usize,
                   message: &str| {
        let (dst_before, ct_before) = (CiphertextState::of::<BE>(dst), CiphertextState::of::<BE>(ct));
        let Err(err) = magma_bootstrap(module, &prepared, dst, ct, keys, bytes) else {
            panic!("{message}: the bootstrapping accepted invalid operands");
        };
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert!(
            CiphertextState::of::<BE>(dst) == dst_before,
            "{message}: wrote the destination"
        );
        assert!(CiphertextState::of::<BE>(ct) == ct_before, "{message}: wrote the ciphertext");
    };
    let mut under_p: GBFVCiphertextOwned<BE> = module.copy_ciphertext(&ct);
    under_p.set_ptxt_mod(moduli.p().clone());
    refused(
        &mut dst,
        &under_p,
        &keys,
        bytes,
        "the ciphertext does not record the plaintext modulus t of the setup",
    );
    let missing: i64 = galois[0];
    let key = keys.automorphism_keys.remove(&missing).unwrap();
    refused(
        &mut dst,
        &ct,
        &keys,
        bytes,
        &format!("no automorphism key for X -> X^{missing} covering the input"),
    );
    keys.automorphism_keys.insert(missing, key);
    refused(&mut dst, &ct, &keys, bytes - 1, "scratch below its query");

    let input = CiphertextState::of::<BE>(&ct);
    let start = std::time::Instant::now();
    magma_bootstrap(module, &prepared, &mut dst, &ct, &keys, bytes).unwrap();
    eprintln!("{name}: bootstrapped in {:?}", start.elapsed());
    assert!(CiphertextState::of::<BE>(&ct) == input, "the ciphertext is unchanged");
    assert!(
        dst.ptxt_mod().is_some_and(|recorded| Arc::ptr_eq(recorded, moduli.t())),
        "the result records the setup's t"
    );
    assert!(dst.noise().is_none(), "no noise estimate");
    let after: f64 = noise_budget(module, &dst, &sk);
    eprintln!("{name}: noise budget {before:.1} bits before, {after:.1} bits after, of {BOOT_K}");

    let decrypted: Vec<IBig> = decrypt(module, &dst, &t_prepared, &sk, BOOT_BASE2K);
    let result: Vec<UBig> = module
        .retrieve(moduli.encoder(), &decrypted, sparsity)
        .unwrap()
        .into_iter()
        .map(|slot| slot % &p)
        .collect();
    assert!(
        result == expected,
        "the bootstrapped ciphertext decrypts to the expected slots"
    );

    // The same bootstrapping on the calibrated precision schedule of these parameters.
    let levels: GBFVBootstrappingLevels = GBFVBootstrappingPreset::N14_MAGMA.levels(ring);
    let leveled: GBFVBootstrappingSetupPrepared<BE> =
        with_scratch::<BE, _>(setup.prepare_with_levels_tmp_bytes(module, &layout, &levels), |scratch| {
            setup.prepare_with_levels(module, &layout, &levels, scratch)
        })
        .unwrap();
    let out_layout: GLWELayout = GLWELayout {
        k: levels.deferred_k.last().copied().unwrap_or(levels.poly_k),
        ..layout
    };
    let leveled_bytes: usize = module.gbfv_bootstrap_tmp_bytes(&out_layout, &layout, &leveled, &keys_layout);
    let mut leveled_dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&out_layout);
    let start = std::time::Instant::now();
    magma_bootstrap(module, &leveled, &mut leveled_dst, &ct, &keys, leveled_bytes).unwrap();
    eprintln!("{name}: bootstrapped on the precision schedule in {:?}", start.elapsed());
    assert!(
        CiphertextState::of::<BE>(&ct) == input,
        "the schedule leaves the ciphertext unchanged"
    );
    let leveled_after: f64 = noise_budget(module, &leveled_dst, &sk);
    eprintln!(
        "{name}: noise budget {leveled_after:.1} bits after bootstrapping on the schedule, of {}",
        out_layout.k.as_usize()
    );
    let t_out: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(t, &out_layout, pt.encoded_k());
    let decrypted: Vec<IBig> = decrypt(module, &leveled_dst, &t_out, &sk, BOOT_BASE2K);
    let result: Vec<UBig> = module
        .retrieve(moduli.encoder(), &decrypted, sparsity)
        .unwrap()
        .into_iter()
        .map(|slot| slot % &p)
        .collect();
    assert!(result == expected, "the schedule decrypts to the expected slots");
    // Within 5 bits of its own budget without a schedule, or of the worst case the calibration
    // measured without one: a ciphertext of lower noise than usual loses a few bits of its own.
    assert!(
        fresh_passes(
            leveled_after,
            after,
            GBFVBootstrappingPreset::N14_MAGMA.worst_case_budget(ring)
        ),
        "the schedule keeps the budget: {leveled_after:.1} bits against {after:.1}"
    );

    // The smallest input budget that still bootstraps: noise of `2^level` added to the body.
    let bootstraps = |input: &GBFVCiphertextOwned<BE>| -> bool {
        let mut out: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        magma_bootstrap(module, &prepared, &mut out, input, &keys, bytes).unwrap();
        let decrypted: Vec<IBig> = decrypt(module, &out, &t_prepared, &sk, BOOT_BASE2K);
        let slots: Vec<UBig> = module
            .retrieve(moduli.encoder(), &decrypted, sparsity)
            .unwrap()
            .into_iter()
            .map(|slot| slot % &p)
            .collect();
        slots == expected
    };
    let mut threshold: Option<f64> = None;
    for level in (-60i64..=-10).step_by(2) {
        // `2^level` on the torus: up to `2^b` units of limb `j`, `2^(b - 17 (j + 1)) = 2^level`.
        let limb: usize = ((-level) as usize).div_ceil(BOOT_BASE2K) - 1;
        let bits: usize = (level + (BOOT_BASE2K * (limb + 1)) as i64) as usize;
        let mut digits: Vec<Vec<i64>> = HostCiphertext::digits::<BE>(&ct);
        let half: i64 = 1 << bits;
        for (coeff, e) in digits[limb].iter_mut().zip(Host::pseudo_random(n, 0xE0 + limb as u64, 32)) {
            // Uniform in `[-2^b, 2^b)`.
            *coeff += i64::try_from(e.rem_euclid(&IBig::from(2 * half))).unwrap() - half;
        }
        let mut noisy: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        HostCiphertext::upload_digits::<BE>(&mut noisy, &digits);
        GLWEToBackendMut::<BE>::set_canonical(&mut noisy, false);
        noisy.set_ptxt_mod(moduli.t().clone());
        let budget: f64 = noise_budget(module, &noisy, &sk);
        let ok: bool = bootstraps(&noisy);
        eprintln!(
            "{name}: input noise 2^{level}, budget {budget:.1} bits: {}",
            if ok { "bootstraps" } else { "fails" }
        );
        if !ok {
            break;
        }
        threshold = Some(budget);
    }
    let threshold: f64 = threshold.expect("an input with noise 2^-60 bootstraps");
    eprintln!(
        "{name}: computational budget {:.1} bits ({after:.1} after bootstrapping, {threshold:.1} needed to bootstrap)",
        after - threshold
    );
    assert!(after > threshold, "a bootstrapped ciphertext bootstraps again");
}

/// The step-by-step replay of [`GBFVBootstrappingRun`] reproduces the bootstrapping bit for bit:
/// ring and field bootstrapping at small parameters, with SlotToCoeff and CoeffToSlot stages
/// (deferred ones for ring) and without any (the multipliers), each without a schedule and on the
/// schedule of [`test_gbfv_bootstrap_levels`]. The replay stops before each step it lists.
///
/// [`GBFVBootstrappingRun`]: crate::test_suite::GBFVBootstrappingRun
pub fn test_gbfv_bootstrap_steps<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    use GBFVBootstrappingStep::*;
    for (dim, stc, cts) in [(64usize, vec![1usize, 1, 2], vec![2usize, 1, 1]), (16, vec![], vec![])] {
        for variant in [
            GBFVBootstrappingVariant::Ring { stc_first: false },
            magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
        ] {
            let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
            let mut boot: TestBootstrapping<BE> = small_bootstrapping(module, dim, &stc, &cts, variant.clone());
            let p: UBig = boot.moduli.encoder().characteristic().clone();
            let vector: Vec<UBig> = bootstrapping_input(&variant, boot.setup.nb_slots(), &p, 0xC3);
            let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0xC4);
            for scheduled in [false, true] {
                let context: String = format!("{variant:?}, dim {dim}, scheduled {scheduled}");
                if scheduled {
                    let levels: GBFVBootstrappingLevels = small_levels(ring, dim == 16, boot.sparse_k);
                    boot.prepared = with_scratch::<BE, _>(
                        boot.setup.prepare_with_levels_tmp_bytes(module, &boot.layout, &levels),
                        |scratch| boot.setup.prepare_with_levels(module, &boot.layout, &levels, scratch),
                    )
                    .unwrap();
                }
                let steps: Vec<GBFVBootstrappingStep> = bootstrapping_steps(&boot.prepared);
                let expected: Vec<GBFVBootstrappingStep> = match (dim, ring) {
                    (64, true) => vec![
                        SlotToCoeff(2),
                        InnerProduct,
                        ScaledTrace,
                        CoeffToSlot(0),
                        CoeffToSlot(1),
                        CoeffToSlot(2),
                        Polynomial,
                        SlotToCoeff(0),
                        SlotToCoeff(1),
                    ],
                    (64, false) => vec![
                        SlotToCoeff(0),
                        SlotToCoeff(1),
                        SlotToCoeff(2),
                        InnerProduct,
                        ScaledTrace,
                        CoeffToSlot(0),
                        CoeffToSlot(1),
                        CoeffToSlot(2),
                        Polynomial,
                    ],
                    (_, true) => vec![InnerProduct, ScaledTrace, CtsMultiplier, Polynomial],
                    (_, false) => vec![StcMultiplier, InnerProduct, ScaledTrace, CtsMultiplier, Polynomial],
                };
                assert_eq!(steps, expected, "{context}: the steps");
                let levels: &GBFVBootstrappingLevels = boot.prepared.levels();
                let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
                let (replayed, k) = boot.replay(module, &ct, None);
                assert_eq!(k, out_k, "{context}: the precision of the replay");
                let bootstrapped: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, &ct, out_k);
                assert!(
                    CiphertextState::of::<BE>(&replayed) == CiphertextState::of::<BE>(&bootstrapped),
                    "{context}: the replay reproduces the bootstrapping"
                );
                for step in steps {
                    let (input, _) = boot.replay(module, &ct, Some(step));
                    assert_eq!(input.n(), boot.layout.n, "{context}: the input of {step}");
                }
            }
        }
    }
}

/// Bootstrapping with one slot, at small parameters: `t = X^32 - 2` of degree 16 and the setup
/// in the subring of degree 16, so no SlotToCoeff or CoeffToSlot factor. Ring bootstrapping then
/// multiplies by `beta^2` after the trace and field bootstrapping by the field multiplier before
/// the inner product and by `beta` after the trace, Magma's `MulConstant`, with the multipliers
/// the preparation holds. The result decrypts to the slot, `lut[m]` for field bootstrapping, and
/// lives in the subring of degree 16.
pub fn test_gbfv_bootstrap_one_slot<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
    ] {
        let boot: TestBootstrapping<BE> = small_bootstrapping(module, 16, &[], &[], variant.clone());
        assert_eq!(boot.setup.nb_slots(), 1);
        let prepared = &boot.prepared;
        assert!(prepared.stc_maps().is_empty() && prepared.cts_maps().is_empty());
        assert!(prepared.cts_multiplier().is_some(), "{variant:?}: the CoeffToSlot multiplier");
        assert_eq!(
            prepared.stc_multiplier().is_some(),
            matches!(variant, GBFVBootstrappingVariant::Field { .. }),
            "{variant:?}: the SlotToCoeff multiplier"
        );
        let p: UBig = boot.moduli.encoder().characteristic().clone();
        for seed in 0..3u8 {
            let vector: Vec<UBig> = bootstrapping_input(&variant, 1, &p, 0x51 + seed as u64);
            let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0x60 + seed);
            let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
            assert_eq!(
                boot.slots(module, &out, 1),
                bootstrapped_slots(&variant, &vector, &p),
                "{variant:?}: slot {vector:?}"
            );
        }
    }
}

/// Field bootstrapping with a lookup table of each symmetry, at small parameters (4 slots in
/// the subring of degree 64): an odd table, `[0, 5, 0, -5]`, which vanishes where a message
/// interval meets its own negation, and an even one, `[3, 1, 4, 1]`. The polynomial has the
/// table's parity, and the result decrypts to `lut[m]`.
pub fn test_gbfv_bootstrap_field_lut_symmetry<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let p: u64 = 65_537;
    for (symmetry, lut, parity) in [
        (LutSymmetry::Odd, [0, 5, 0, p - 5], Parity::Odd),
        (LutSymmetry::Even, [3, 1, 4, 1], Parity::Even),
    ] {
        let variant: GBFVBootstrappingVariant = magma_field_variant(symmetry, &lut);
        let boot: TestBootstrapping<BE> = small_bootstrapping(module, 64, &[1, 1, 2], &[2, 1, 1], variant.clone());
        assert_eq!(boot.setup.polynomial().parity(), parity, "{symmetry:?}");
        let p: UBig = UBig::from(p);
        let vector: Vec<UBig> = bootstrapping_input(&variant, boot.setup.nb_slots(), &p, 0x71);
        let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0x72);
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
        assert_eq!(
            boot.slots(module, &out, boot.setup.nb_slots()),
            bootstrapped_slots(&variant, &vector, &p),
            "{symmetry:?}"
        );
    }
}

/// The CoeffToSlot stages of a setup act on ciphertexts as the map they factor: a ring element
/// of the subring of degree `nb_slots`, encrypted under the modulus CoeffToSlot runs under,
/// `p^2` for ring bootstrapping and `p` for field bootstrapping, becomes, once switched to `t^2`
/// or `t`, one whose slot `sp k` holds its coefficient at `sp j(k)` modulo `p^2` or `p`,
/// `sp = dim / nb_slots`, `j` `slot_to_coeff_position`. The constant folded into the last
/// stage, `beta^2` or `beta`, cancels the switch: a plaintext `x` modulo `p` is `x / beta`
/// modulo `t`. For ring bootstrapping this checks the lifted defining moduli, from `t^2` and
/// `p^2`: their flattening of the constants keeps these slots modulo `p^2`.
pub fn test_gbfv_bootstrap_defining_moduli_on_ciphertexts<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let (dim, n): (usize, usize) = (64, module.n());
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: true },
        magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
    ] {
        let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
        let boot: TestBootstrapping<BE> = small_bootstrapping(module, dim, &[1, 1, 2], &[2, 1, 1], variant.clone());
        let moduli = &boot.moduli;
        let nb: usize = boot.setup.nb_slots();
        let sp: usize = dim / nb;
        let (input, output) = if ring {
            (moduli.p_square(), moduli.t_square())
        } else {
            (moduli.p(), moduli.t())
        };
        let m: UBig = input.characteristic().clone();

        // The coefficients of the subring of degree `nb`, at the positions `sp i` of degree `dim`.
        let coeffs: Vec<UBig> = Host::reduced(&Host::pseudo_random(nb, 0x81, 40), &m);
        let mut poly: Vec<IBig> = vec![IBig::ZERO; dim];
        for (i, c) in coeffs.iter().enumerate() {
            poly[sp * i] = IBig::from(c.clone());
        }
        let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::embedded(&poly, n), CT_BASE2K);
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&boot.layout);
        module.encrypt(
            &mut ct,
            &pt,
            &module.prepare_ptxt_mod(input, &boot.layout, pt.encoded_k()),
            boot.sk(),
            &mut EncryptionSources::new(0x82),
        );
        ct.set_ptxt_mod(input.clone());

        for map in boot.prepared.cts_maps() {
            let mut y: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&boot.layout);
            let key = boot.keys_layout.automorphism_keys.values().next().unwrap();
            with_scratch::<BE, _>(module.gbfv_linear_transformation_eval_tmp_bytes(&y, &ct, map, key), |s| {
                module.gbfv_linear_transformation_eval(&mut y, &ct, map, boot.keys(), s)
            })
            .unwrap();
            ct = y;
        }
        let which = if ring {
            GBFVBootstrappingModulus::TSquare
        } else {
            GBFVBootstrappingModulus::T
        };
        moduli.switch_ptxt_mod(&mut ct, which).unwrap();

        let decrypted: Vec<IBig> = decrypt(
            module,
            &ct,
            &module.prepare_ptxt_mod(output, &boot.layout, TorusPrecision(64)),
            boot.sk(),
            CT_BASE2K,
        );
        let subring: Vec<IBig> = decrypted.into_iter().step_by(n / dim).collect();
        let got: Vec<UBig> = module.retrieve(moduli.encoder(), &subring, 1).unwrap();
        for k in 0..nb {
            assert_eq!(
                &got[sp * k] % &m,
                coeffs[slot_to_coeff_position(k, dim, nb)],
                "ring={ring}: slot {k}"
            );
        }
    }
}

/// Ring and field bootstrapping split as an application runs them, at small parameters (4 slots
/// in the subring of degree 64): the client `client` samples the secret, generates the keys and
/// encrypts the input; `module` receives the keys and the input, prepares its own keys and setup
/// and bootstraps, without the secret; the client decrypts the result, moved back, to the
/// expected slots. It exercises the transfers both ways between two backends.
pub fn test_gbfv_bootstrap_small_with_client<BE, BC>(module: &Module<BE>, client: &Module<BC>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    BC: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    BE::OwnedBuf: CopyToHost + CopyFromHost,
    BC::OwnedBuf: CopyToHost + CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
    Module<BC>: GBFVEncryptionTestModule<BC>
        + GBFVLinearTransformationHostOps<BC>
        + GBFVLinearTransformationOps<BC>
        + GBFVPolynomialEvaluationOps<BC>
        + GBFVPolynomialPreparedFactory<BC>
        + GBFVMulOps<BC>
        + GBFVBootstrappingOps<BC>,
{
    let p: UBig = UBig::from(65_537u32);
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
    ] {
        let vector: Vec<UBig> = bootstrapping_input(&variant, 4, &p, 0x94);
        let (client_boot, set) = small_bootstrapping_and_keys(client, 64, &[1, 1, 2], &[2, 1, 1], variant.clone());
        let boot: TestBootstrapping<BE> = small_bootstrapping_with_keys(
            module,
            64,
            &[1, 1, 2],
            &[2, 1, 1],
            variant.clone(),
            &transfer_key_set::<BC, BE>(module, &set),
        );
        drop(set);
        let input: GBFVCiphertextOwned<BE> = module.transfer_ciphertext::<BC>(&client_boot.encrypt(client, &vector, 0x95));
        let out: GBFVCiphertextOwned<BC> = client.transfer_ciphertext::<BE>(&boot.bootstrap(module, &input));
        assert_eq!(
            client_boot.slots(client, &out, client_boot.setup.nb_slots()),
            bootstrapped_slots(&variant, &vector, client_boot.moduli.encoder().characteristic()),
            "{variant:?}: the slots bootstrapped on the backend, decrypted on the client"
        );
    }
}

/// Bootstrapping on a precision schedule, at small parameters: ring and field bootstrapping
/// with 4 slots (deferred SlotToCoeff stages for ring) and with one slot, against the same
/// bootstrapping without a schedule. Each decrypts to the expected slots into a destination at
/// the precision of its last step, with a noise budget within 5 bits of the run without a
/// schedule or of the worst case the calibration measured without one; the input is left
/// unchanged. The preparation refuses a schedule with another
/// number of stages or with a precision of zero or above the ciphertexts'.
pub fn test_gbfv_bootstrap_levels<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    for (dim, stc, cts) in [(64usize, vec![1usize, 1, 2], vec![2usize, 1, 1]), (16, vec![], vec![])] {
        for variant in [
            GBFVBootstrappingVariant::Ring { stc_first: false },
            magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
        ] {
            let mut boot: TestBootstrapping<BE> = small_bootstrapping(module, dim, &stc, &cts, variant.clone());
            let context: String = format!("{variant:?}, dim {dim}");
            let nb: usize = boot.setup.nb_slots();
            let p: UBig = boot.moduli.encoder().characteristic().clone();
            let vector: Vec<UBig> = bootstrapping_input(&variant, nb, &p, 0xC1);
            let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0xC2);
            let plain: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
            let plain_budget: f64 = noise_budget(module, &plain, boot.sk());

            let levels: GBFVBootstrappingLevels = small_levels(
                matches!(variant, GBFVBootstrappingVariant::Ring { .. }),
                dim == 16,
                boot.sparse_k,
            );
            let leveled = with_scratch::<BE, _>(
                boot.setup.prepare_with_levels_tmp_bytes(module, &boot.layout, &levels),
                |scratch| boot.setup.prepare_with_levels(module, &boot.layout, &levels, scratch),
            )
            .unwrap();
            assert_eq!(leveled.levels(), &levels, "{context}");
            boot.prepared = leveled;
            let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
            let input = CiphertextState::of::<BE>(&ct);
            let out: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, &ct, out_k);
            assert!(CiphertextState::of::<BE>(&ct) == input, "{context}: the input is unchanged");
            assert_eq!(out.k(), out_k, "{context}: the destination's precision");
            assert_eq!(
                boot.slots(module, &out, nb),
                bootstrapped_slots(&variant, &vector, &p),
                "{context}: the slots"
            );
            let budget: f64 = noise_budget(module, &out, boot.sk());
            assert!(
                fresh_passes(
                    budget,
                    plain_budget,
                    small_worst_case(matches!(variant, GBFVBootstrappingVariant::Ring { .. }), dim == 16)
                ),
                "{context}: budget {budget} on the schedule against {plain_budget} without"
            );

            // Refusals of the schedule.
            let refused = |levels: &GBFVBootstrappingLevels, message: &str| {
                let Err(err) = with_scratch::<BE, _>(
                    boot.setup.prepare_with_levels_tmp_bytes(module, &boot.layout, levels),
                    |scratch| boot.setup.prepare_with_levels(module, &boot.layout, levels, scratch),
                ) else {
                    panic!("{context}: accepted an invalid schedule");
                };
                assert_eq!(err.to_string(), format!("gbfv bootstrapping setup preparation: {message}"));
            };
            let mut wrong: GBFVBootstrappingLevels = levels.clone();
            wrong.cts_k.push(levels.poly_k);
            refused(&wrong, "the schedule has another number of stages than the setup");
            let precision: &str = "every precision of the schedule must be positive and at most the ciphertexts'";
            let mut wrong: GBFVBootstrappingLevels = levels.clone();
            wrong.poly_k = TorusPrecision(boot.layout.k.as_u32() + 1);
            refused(&wrong, precision);
            let mut wrong: GBFVBootstrappingLevels = levels.clone();
            wrong.leading_k = TorusPrecision(0);
            refused(&wrong, precision);
        }
    }
}
