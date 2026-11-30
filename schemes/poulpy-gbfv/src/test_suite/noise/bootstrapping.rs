//! Ring and field bootstrapping: at small parameters, step by step, on a precision schedule, its
//! refusals, and at Magma's parameters.

use std::sync::Arc;

use dashu_int::{IBig, UBig, ops::RemEuclid};
use poulpy_core::{
    Distribution,
    api::{GLWESecretPreparedFactory, GLWESecretSampling, GLWESwitchingKeyPreparedFactory, GLWETensorKeyPreparedFactory},
    layouts::{
        Base2K, Degree, Dnum, GLWELayout, GLWESecretAlloc, GLWESwitchingKeyLayout, GLWETensorKeyLayout, GLWEToBackendMut,
        IntPolyInfos, LWEInfos, Parity, Rank, TorusPrecision,
    },
    security::{RlweParams, SecretSpec, ValidateSecurity},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    api::{GBFVBootstrappingOps, GBFVLinearTransformationOps},
    bootstrapping::polynomial::LutSymmetry,
    layouts::{
        GBFVBootstrappingLevels, GBFVBootstrappingModulus, GBFVBootstrappingSecrets, GBFVBootstrappingVariant,
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared,
        GBFVPlaintextOwned, SetGBFVInfos, layout_at,
    },
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        Host, HostCiphertext,
        bootstrapping::{
            BootstrappingTestOps, GBFVBootstrappingStep, GBFVBootstrappingTestModule, MAGMA_LUT, TestBootstrapping,
            WORST_CASE_FLOOR_BITS,
        },
        encoding::EncodingTestOps,
        encryption::{
            CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, PreparedSecret, RawSecret, SeedRole, decrypt,
            noise_budget,
        },
        mul::MulTestOps,
    },
};

/// The insecure parameter sets of the small tests: 4 slots in the subring of degree 64, and one
/// slot.
const SMALL: [&GBFVBootstrappingPreset; 2] = [
    &GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS,
    &GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT,
];

/// The variants of the small tests: ring bootstrapping with deferred SlotToCoeff stages, with every
/// stage first, and field bootstrapping with Magma's lookup table.
fn small_variants() -> [GBFVBootstrappingVariant; 3] {
    [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        GBFVBootstrappingVariant::Ring { stc_first: true },
        Host::field_variant(LutSymmetry::None, &MAGMA_LUT),
    ]
}

/// Ring bootstrapping with Magma's parameters and its test (`Ring_bootstrapping_test.m`), see
/// `magma_bootstrap_run`: random slots in `[0, p)`, decomposition without `stc_first`,
/// the output decrypting to the same slots.
pub fn test_gbfv_bootstrap_ring<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    magma_bootstrap_run(module, GBFVBootstrappingVariant::Ring { stc_first: false });
}

/// Field bootstrapping with Magma's parameters and its test (`Field_bootstrapping_test.m`), see
/// `magma_bootstrap_run`: random slots in `[0, 4)`, the auxiliary modulus, and the
/// lookup table `[3, 0, 1, 2]`, the output decrypting to `lut[m]`.
pub fn test_gbfv_bootstrap_field<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    magma_bootstrap_run(module, Host::field_variant(LutSymmetry::None, &MAGMA_LUT));
}

/// Bootstrapping with Magma's parameters and its tests (`Ring_bootstrapping_test.m`,
/// `Field_bootstrapping_test.m`): the whole ring of degree `2^14` (conductor `2^15`),
/// `p = 2^16 + 1`, `t = X^2048 - 4`, so 2048 slots, the SlotToCoeff and CoeffToSlot
/// decompositions `[5, 5, 4]` and `[4, 5, 5]`, `K = 15`, and ternary secrets of Hamming weight
/// 1024 (dense) and 32 (sparse), for the bootstrapping `variant`
/// ([`GBFVBootstrappingPreset::N14_MAGMA`]). As Magma's tests, it encrypts random slots,
/// bootstraps and decrypts them back, `lut[m]` for field bootstrapping.
///
/// Poulpy has no ciphertext modulus: the ciphertexts have 323 bits of precision and every key
/// under the dense secret at most 408, within Magma's `q = 2^420`, with 5 digits as Magma's
/// `dnum`; the sparse ciphertext of the inner product 51 bits and its key 68, near Magma's
/// `sparse_q = 2^60`. The encryption noise has deviation 3.2, core's, Magma's being
/// `sqrt(20 / 2)`. The ciphertexts and every key are within the 128-bit bounds of their secrets,
/// 424 bits for the dense secret and 77 for the sparse one, which the test validates against
/// core's `RlweParams` table, as the CKKS presets do.
///
/// After the bootstrapping, the ciphertext is unchanged, and the result records `t` and decrypts
/// to the expected slots. It prints the noise budget before and after.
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
/// [`test_gbfv_bootstrapping_calibration_n14`]: super::bootstrapping_setup::test_gbfv_bootstrapping_calibration_n14
fn magma_bootstrap_run<BE>(module: &Module<BE>, variant: GBFVBootstrappingVariant)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let preset: &GBFVBootstrappingPreset = &GBFVBootstrappingPreset::N14_MAGMA;
    let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
    let name: &str = if ring { "ring bootstrapping" } else { "field bootstrapping" };
    let n: usize = 1 << preset.log_n();
    let base2k: usize = preset.base2k();
    let start = std::time::Instant::now();
    let mut boot: TestBootstrapping<BE> = TestBootstrapping::without_keys(module, preset, variant.clone());
    let t: Arc<GBFVPlaintextModulus> = boot.moduli.t().clone();
    let nb_slots: usize = boot.setup.nb_slots();
    assert_eq!(nb_slots, 2048);
    // Without `stc_first`, the stages of 5 and 5 factors keep the slots in place and are
    // deferred; field bootstrapping defers none.
    assert_eq!(boot.setup.stc_deferred(), if ring { 2 } else { 0 });
    assert_eq!(boot.steps(), GBFVBootstrappingStep::n14(ring));
    eprintln!("{name}: setup in {:?}", start.elapsed());

    // The dense secret of Hamming weight 1024.
    let layout: GLWELayout = boot.layout;
    let mut raw: RawSecret<BE> = module.glwe_secret_alloc_from_infos(&layout);
    module.glwe_secret_fill_ternary_hw(&mut raw, preset.dense_hamming_weight(), &mut SeedRole::Secret.source(0xD5));
    let mut sk: PreparedSecret<BE> = module.glwe_secret_prepared_alloc_from_infos(&layout);
    module.glwe_secret_prepare(&mut sk, &raw);

    // 128 bits of security against core's table, as the CKKS presets validate: the ciphertexts
    // and every key under the dense secret, the dense-to-sparse key under the sparse one.
    let dense = SecretSpec::of(&raw);
    let secrets = GBFVBootstrappingSecrets {
        dense,
        sparse: SecretSpec::new(n, Distribution::TernaryFixed(preset.sparse_hamming_weight())),
    };
    layout.validate_security_128(&dense, &RlweParams).unwrap();
    boot.keys_layout.validate_security_128(&secrets, &RlweParams).unwrap();
    let start = std::time::Instant::now();
    let bytes: usize = boot.setup.generate_keys_tmp_bytes(module, &boot.keys_layout);
    let set = module.bootstrapping_keys(&boot.setup, &raw, &boot.keys_layout, bytes, 0xD5);
    boot.receive(module, &set);
    drop(set);
    boot.sk = Some(sk);
    eprintln!(
        "{name}: {} automorphism keys generated and prepared in {:?}",
        boot.prepared.galois_elements().len(),
        start.elapsed()
    );

    // Random slots, in `[0, p)` for ring bootstrapping and in `[0, 4)` for field bootstrapping,
    // embedded in the slots of `t` and encrypted under `t`, as Magma's tests; the bootstrapping
    // returns them, through the lookup table for field bootstrapping.
    let p: UBig = boot.p();
    let sparsity: usize = n / nb_slots;
    let vector: Vec<UBig> = boot.input(0xB0);
    let expected: Vec<UBig> = boot.expected(&vector);
    let embedded: Vec<IBig> = module
        .embed(
            boot.moduli.encoder(),
            &vector.iter().cloned().map(IBig::from).collect::<Vec<IBig>>(),
            sparsity,
            base2k,
        )
        .unwrap()
        .into_iter()
        .map(IBig::from)
        .collect();
    let (pt, _) = module.flattened_plaintext(&t, &embedded);
    let t_prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&t, &layout, pt.encoded_k());
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut ct, &pt, &t_prepared, boot.sk(), &mut EncryptionSources::new(0xB1));
    ct.set_ptxt_mod(boot.moduli.t().clone());
    let before: f64 = noise_budget(module, &ct, boot.sk());

    let input = CiphertextState::of::<BE>(&ct);
    let start = std::time::Instant::now();
    let dst: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
    eprintln!("{name}: bootstrapped in {:?}", start.elapsed());
    assert!(CiphertextState::of::<BE>(&ct) == input, "the ciphertext is unchanged");
    assert!(
        dst.ptxt_mod().is_some_and(|recorded| Arc::ptr_eq(recorded, boot.moduli.t())),
        "the result records the setup's t"
    );
    assert!(dst.noise().is_none(), "no noise estimate");
    let after: f64 = noise_budget(module, &dst, boot.sk());
    eprintln!(
        "{name}: noise budget {before:.1} bits before, {after:.1} bits after, of {}",
        layout.k.as_usize()
    );
    let retrieve =
        |boot: &TestBootstrapping<BE>, ct: &GBFVCiphertextOwned<BE>, t: &GBFVPlaintextModulusPrepared<BE>| -> Vec<UBig> {
            let decrypted: Vec<IBig> = decrypt(module, ct, t, boot.sk(), base2k);
            module
                .retrieve(boot.moduli.encoder(), &decrypted, sparsity)
                .unwrap()
                .into_iter()
                .map(|slot| slot % &p)
                .collect()
        };
    assert!(
        retrieve(&boot, &dst, &t_prepared) == expected,
        "the bootstrapped ciphertext decrypts to the expected slots"
    );

    // The same bootstrapping on the calibrated precision schedule of these parameters.
    let full: GBFVBootstrappingLevels = boot.prepared.levels().clone();
    let levels: GBFVBootstrappingLevels = preset.levels(ring);
    boot.schedule(module, &levels);
    let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
    let start = std::time::Instant::now();
    let leveled_dst: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, &ct, out_k);
    eprintln!("{name}: bootstrapped on the precision schedule in {:?}", start.elapsed());
    assert!(
        CiphertextState::of::<BE>(&ct) == input,
        "the schedule leaves the ciphertext unchanged"
    );
    let leveled_after: f64 = noise_budget(module, &leveled_dst, boot.sk());
    eprintln!(
        "{name}: noise budget {leveled_after:.1} bits after bootstrapping on the schedule, of {}",
        out_k.as_usize()
    );
    let t_out: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&t, &layout_at(&layout, out_k), pt.encoded_k());
    assert!(
        retrieve(&boot, &leveled_dst, &t_out) == expected,
        "the schedule decrypts to the expected slots"
    );
    // Within 5 bits of its own budget without a schedule, or of the worst case the calibration
    // measured without one: a ciphertext of lower noise than usual loses a few bits of its own.
    assert!(
        Host::fresh_passes(leveled_after, after, preset.worst_case_budget(ring)),
        "the schedule keeps the budget: {leveled_after:.1} bits against {after:.1}"
    );
    boot.schedule(module, &full);

    // The smallest input budget that still bootstraps: noise of `2^level` added to the body.
    let mut threshold: Option<f64> = None;
    for level in (-60i64..=-10).step_by(2) {
        // `2^level` on the torus: up to `2^b` units of limb `j`, `2^(b - base2k (j + 1)) = 2^level`.
        let limb: usize = ((-level) as usize).div_ceil(base2k) - 1;
        let bits: usize = (level + (base2k * (limb + 1)) as i64) as usize;
        let mut digits: Vec<Vec<i64>> = HostCiphertext::digits::<BE>(&ct);
        let half: i64 = 1 << bits;
        for (coeff, e) in digits[limb].iter_mut().zip(Host::pseudo_random(n, 0xE0 + limb as u64, 32)) {
            // Uniform in `[-2^b, 2^b)`.
            *coeff += i64::try_from(e.rem_euclid(&IBig::from(2 * half))).unwrap() - half;
        }
        let mut noisy: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        HostCiphertext::upload_digits::<BE>(&mut noisy, &digits);
        GLWEToBackendMut::<BE>::set_canonical(&mut noisy, false);
        noisy.set_ptxt_mod(boot.moduli.t().clone());
        let budget: f64 = noise_budget(module, &noisy, boot.sk());
        let ok: bool = retrieve(&boot, &boot.bootstrap(module, &noisy), &t_prepared) == expected;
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

/// The bootstrapping refuses, before any write, each check of its body on a small setup (one slot,
/// ring bootstrapping): an input that does not record the setup's `t`, a destination of another
/// `base2k` or of a precision above the setup's, an input of another degree, `base2k` or rank than
/// the destination, a missing automorphism key, a tensor key and encapsulation keys that do not
/// cover their inputs, each on a zero-byte arena as they precede the scratch check, and an arena
/// one byte below its query. Each refusal leaves the destination and the input unchanged. The
/// accepted bootstrapping records the setup's `t` and no noise estimate.
pub fn test_gbfv_bootstrap_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    const OP: &str = "gbfv_bootstrap";
    let mut boot: TestBootstrapping<BE> = TestBootstrapping::new(
        module,
        &GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT,
        GBFVBootstrappingVariant::Ring { stc_first: false },
        0xD0,
    );
    let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &boot.input(0xD1), 0xD2);
    let layout: GLWELayout = boot.layout;
    let bytes: usize = module.gbfv_bootstrap_tmp_bytes(&layout, &layout, &boot.prepared, &boot.keys_layout);
    let refused =
        |boot: &TestBootstrapping<BE>, dst_layout: &GLWELayout, ct: &GBFVCiphertextOwned<BE>, bytes: usize, message: &str| {
            let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(dst_layout);
            HostCiphertext::dirty::<BE>(&mut dst, 0x5D);
            let (dst_before, ct_before) = (CiphertextState::of::<BE>(&dst), CiphertextState::of::<BE>(ct));
            let Err(err) = with_scratch::<BE, _>(bytes, |scratch| {
                module.gbfv_bootstrap(&mut dst, ct, &boot.prepared, boot.keys(), scratch)
            }) else {
                panic!("{message}: the bootstrapping accepted invalid operands");
            };
            assert_eq!(err.to_string(), format!("{OP}: {message}"));
            assert!(
                CiphertextState::of::<BE>(&dst) == dst_before,
                "{message}: wrote the destination"
            );
            assert!(CiphertextState::of::<BE>(ct) == ct_before, "{message}: wrote the ciphertext");
        };

    let mut under_p: GBFVCiphertextOwned<BE> = module.copy_ciphertext(&ct);
    under_p.set_ptxt_mod(boot.moduli.p().clone());
    refused(
        &boot,
        &layout,
        &under_p,
        0,
        "the ciphertext does not record the plaintext modulus t of the setup",
    );
    let other_radix: Base2K = Base2K(layout.base2k.as_u32() - 1);
    let setup_layout: &str = "the setup is prepared for another layout than the destination";
    refused(
        &boot,
        &layout_at(&layout, TorusPrecision(layout.k.as_u32() + 1)),
        &ct,
        0,
        setup_layout,
    );
    refused(
        &boot,
        &GLWELayout {
            base2k: other_radix,
            ..layout
        },
        &ct,
        0,
        setup_layout,
    );
    let shapes: &str = "the ciphertext and the destination differ in degree, base2k or rank, or exceed the module degree";
    for other in [
        GLWELayout {
            n: Degree(layout.n.as_u32() / 2),
            ..layout
        },
        GLWELayout {
            base2k: other_radix,
            ..layout
        },
        GLWELayout { rank: Rank(2), ..layout },
    ] {
        let mut a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&other);
        a.set_ptxt_mod(boot.moduli.t().clone());
        refused(&boot, &layout, &a, 0, shapes);
    }

    let missing: i64 = boot.prepared.galois_elements()[0];
    let key = boot.keys.as_mut().unwrap().automorphism_keys.remove(&missing).unwrap();
    refused(
        &boot,
        &layout,
        &ct,
        0,
        &format!("no automorphism key for X -> X^{missing} covering the input"),
    );
    boot.keys.as_mut().unwrap().automorphism_keys.insert(missing, key);

    // Keys of one digit cover none of the inputs they switch.
    let narrow: GLWESwitchingKeyLayout = GLWESwitchingKeyLayout {
        dnum: Dnum(1),
        ..boot.keys_layout.dense_to_sparse
    };
    let tensor: GLWETensorKeyLayout = GLWETensorKeyLayout {
        dnum: Dnum(1),
        ..boot.keys_layout.tensor_key
    };
    let keys = boot.keys.as_mut().unwrap();
    let full = std::mem::replace(
        &mut keys.tensor_key,
        module.glwe_tensor_key_prepared_alloc_from_infos(&tensor),
    );
    refused(&boot, &layout, &ct, 0, "the tensor key does not cover the product");
    boot.keys.as_mut().unwrap().tensor_key = full;
    let keys = boot.keys.as_mut().unwrap();
    let full = std::mem::replace(
        &mut keys.dense_to_sparse,
        module.glwe_switching_key_prepared_alloc_from_infos(&narrow),
    );
    refused(
        &boot,
        &layout,
        &ct,
        0,
        "the dense-to-sparse key does not cover the sparse ciphertext",
    );
    boot.keys.as_mut().unwrap().dense_to_sparse = full;
    let keys = boot.keys.as_mut().unwrap();
    let full = std::mem::replace(
        &mut keys.sparse_to_dense,
        module.glwe_switching_key_prepared_alloc_from_infos(&narrow),
    );
    refused(
        &boot,
        &layout,
        &ct,
        0,
        "the sparse-to-dense key does not cover the inner product",
    );
    boot.keys.as_mut().unwrap().sparse_to_dense = full;

    refused(&boot, &layout, &ct, bytes - 1, "scratch below its query");

    let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
    assert!(
        out.ptxt_mod().is_some_and(|recorded| Arc::ptr_eq(recorded, boot.moduli.t())),
        "the result records the setup's t"
    );
    assert!(out.noise().is_none(), "the result carries no noise estimate");
}

/// The step-by-step replay of [`GBFVBootstrappingRun`] reproduces the bootstrapping bit for bit:
/// ring bootstrapping with deferred SlotToCoeff stages and with every stage first, and field
/// bootstrapping, at small parameters, with SlotToCoeff and CoeffToSlot stages and without any (the
/// multipliers), each without a schedule and on the schedule of [`test_gbfv_bootstrap_levels`].
/// One replay records the input of every step, and each step applied to its input gives, after
/// the switches between them, the input of the next one, and the last the result.
///
/// [`GBFVBootstrappingRun`]: crate::test_suite::GBFVBootstrappingRun
pub fn test_gbfv_bootstrap_steps<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    use GBFVBootstrappingStep::*;
    for preset in SMALL {
        for variant in small_variants() {
            let mut boot: TestBootstrapping<BE> = TestBootstrapping::new(module, preset, variant.clone(), 0xC0);
            let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &boot.input(0xC3), 0xC4);
            let four: bool = boot.setup.nb_slots() == 4;
            let expected: Vec<GBFVBootstrappingStep> = match (four, &variant) {
                (true, GBFVBootstrappingVariant::Ring { stc_first: false }) => vec![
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
                (true, _) => vec![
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
                (false, GBFVBootstrappingVariant::Ring { .. }) => vec![InnerProduct, ScaledTrace, CtsMultiplier, Polynomial],
                (false, _) => vec![StcMultiplier, InnerProduct, ScaledTrace, CtsMultiplier, Polynomial],
            };
            let levels: GBFVBootstrappingLevels = boot.levels(preset);
            for scheduled in [false, true] {
                let context: String = format!("{variant:?}, {}, scheduled {scheduled}", preset.name());
                if scheduled {
                    boot.schedule(module, &levels);
                }
                assert_eq!(boot.steps(), expected, "{context}: the steps");
                let schedule: &GBFVBootstrappingLevels = boot.prepared.levels();
                let out_k: TorusPrecision = schedule.deferred_k.last().copied().unwrap_or(schedule.poly_k);
                let (replayed, result) = boot.replay(module, &ct);
                assert_eq!(result.k(), out_k, "{context}: the precision of the replay");
                let bootstrapped: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, &ct, out_k);
                assert!(
                    CiphertextState::of::<BE>(&result) == CiphertextState::of::<BE>(&bootstrapped),
                    "{context}: the replay reproduces the bootstrapping"
                );
                for (index, step) in replayed.iter().enumerate() {
                    let out: GBFVCiphertextOwned<BE> = boot.apply(module, step.step, &step.input, step.out_k);
                    let next: GBFVCiphertextOwned<BE> = match replayed.get(index + 1) {
                        Some(next) => {
                            let got: GBFVCiphertextOwned<BE> = boot.before(module, Some(step.step), next.step, out);
                            assert!(
                                CiphertextState::of::<BE>(&got) == CiphertextState::of::<BE>(&next.input),
                                "{context}: {} gives the input of {}",
                                step.step,
                                next.step
                            );
                            continue;
                        }
                        None => out,
                    };
                    let mut last: GBFVCiphertextOwned<BE> = next;
                    boot.moduli.switch_ptxt_mod(&mut last, GBFVBootstrappingModulus::T).unwrap();
                    assert!(
                        CiphertextState::of::<BE>(&last) == CiphertextState::of::<BE>(&result),
                        "{context}: {} gives the result",
                        step.step
                    );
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
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        Host::field_variant(LutSymmetry::None, &MAGMA_LUT),
    ] {
        let boot: TestBootstrapping<BE> =
            TestBootstrapping::new(module, &GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT, variant.clone(), 0x50);
        assert_eq!(boot.setup.nb_slots(), 1);
        let prepared = &boot.prepared;
        assert!(prepared.stc_maps().is_empty() && prepared.cts_maps().is_empty());
        assert!(prepared.cts_multiplier().is_some(), "{variant:?}: the CoeffToSlot multiplier");
        assert_eq!(
            prepared.stc_multiplier().is_some(),
            matches!(variant, GBFVBootstrappingVariant::Field { .. }),
            "{variant:?}: the SlotToCoeff multiplier"
        );
        for seed in 0..3u8 {
            let vector: Vec<UBig> = boot.input(0x51 + seed as u64);
            let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0x60 + seed);
            let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
            assert_eq!(
                boot.slots(module, &out),
                boot.expected(&vector),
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
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let p: u64 = 65_537;
    for (symmetry, lut, parity) in [
        (LutSymmetry::Odd, [0, 5, 0, p - 5], Parity::Odd),
        (LutSymmetry::Even, [3, 1, 4, 1], Parity::Even),
    ] {
        let boot: TestBootstrapping<BE> = TestBootstrapping::new(
            module,
            &GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS,
            Host::field_variant(symmetry, &lut),
            0x70,
        );
        assert_eq!(boot.setup.polynomial().parity(), parity, "{symmetry:?}");
        let vector: Vec<UBig> = boot.input(0x71);
        let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0x72);
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
        assert_eq!(boot.slots(module, &out), boot.expected(&vector), "{symmetry:?}");
    }
}

/// The CoeffToSlot stages of a setup act on ciphertexts as the map they factor: a ring element
/// of the subring of degree `nb_slots`, encrypted under the modulus CoeffToSlot runs under,
/// `p^2` for ring bootstrapping and `p` for field bootstrapping, becomes, once switched to `t^2`
/// or `t`, one whose slot `sp k` holds its coefficient at `sp j(k)` modulo `p^2` or `p`,
/// `sp = dim / nb_slots`, `j` [`Host::slot_to_coeff_position`]. The constant folded into the last
/// stage, `beta^2` or `beta`, cancels the switch: a plaintext `x` modulo `p` is `x / beta`
/// modulo `t`. For ring bootstrapping this checks the lifted defining moduli, from `t^2` and
/// `p^2`: their flattening of the constants keeps these slots modulo `p^2`.
pub fn test_gbfv_bootstrap_defining_moduli_on_ciphertexts<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let n: usize = module.n();
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: true },
        Host::field_variant(LutSymmetry::None, &MAGMA_LUT),
    ] {
        let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
        let boot: TestBootstrapping<BE> = TestBootstrapping::new(
            module,
            &GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS,
            variant.clone(),
            0x80,
        );
        let moduli = &boot.moduli;
        let (dim, nb): (usize, usize) = (boot.setup.params().dim, boot.setup.nb_slots());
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
                coeffs[Host::slot_to_coeff_position(k, dim, nb)],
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
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    BC: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    BE::OwnedBuf: CopyToHost + CopyFromHost,
    BC::OwnedBuf: CopyToHost + CopyFromHost,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
    Module<BC>: GBFVBootstrappingTestModule<BC>,
{
    let preset: &GBFVBootstrappingPreset = &GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS;
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        Host::field_variant(LutSymmetry::None, &MAGMA_LUT),
    ] {
        let mut client_boot: TestBootstrapping<BC> = TestBootstrapping::without_keys(client, preset, variant.clone());
        let set = client_boot.key_set(client, 0x2B);
        let mut boot: TestBootstrapping<BE> = TestBootstrapping::without_keys(module, preset, variant.clone());
        boot.receive(module, &module.transfer_bootstrapping_keys::<BC>(&set));
        drop(set);
        let vector: Vec<UBig> = client_boot.input(0x94);
        let input: GBFVCiphertextOwned<BE> = module.transfer_ciphertext::<BC>(&client_boot.encrypt(client, &vector, 0x95));
        let out: GBFVCiphertextOwned<BC> = client.transfer_ciphertext::<BE>(&boot.bootstrap(module, &input));
        assert_eq!(
            client_boot.slots(client, &out),
            client_boot.expected(&vector),
            "{variant:?}: the slots bootstrapped on the backend, decrypted on the client"
        );
    }
}

/// Bootstrapping on a precision schedule, at small parameters: ring bootstrapping with deferred
/// SlotToCoeff stages and with every stage first, and field bootstrapping, with 4 slots and with
/// one slot, against the same bootstrapping without a schedule. Each decrypts to the expected slots
/// into a destination at the precision of its last step, with a noise budget within 5 bits of the
/// run without a schedule or of the worst case the calibration measured without one, and the run
/// without a schedule keeps its budget above that worst case less [`WORST_CASE_FLOOR_BITS`]; the
/// input is left unchanged. The preparation refuses a schedule with another number of stages or
/// with a precision of zero or above the ciphertexts'.
pub fn test_gbfv_bootstrap_levels<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    for preset in SMALL {
        for variant in small_variants() {
            let mut boot: TestBootstrapping<BE> = TestBootstrapping::new(module, preset, variant.clone(), 0xC0);
            let context: String = format!("{variant:?}, {}", preset.name());
            let ring: bool = boot.ring();
            let vector: Vec<UBig> = boot.input(0xC1);
            let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0xC2);
            let plain: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
            let plain_budget: f64 = noise_budget(module, &plain, boot.sk());
            let worst_case: f64 = preset.worst_case_budget(ring);
            assert!(
                plain_budget >= worst_case - WORST_CASE_FLOOR_BITS,
                "{context}: budget {plain_budget} without a schedule below the pinned worst case {worst_case}"
            );

            let levels: GBFVBootstrappingLevels = boot.levels(preset);
            boot.schedule(module, &levels);
            assert_eq!(boot.prepared.levels(), &levels, "{context}");
            let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
            let input = CiphertextState::of::<BE>(&ct);
            let out: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, &ct, out_k);
            assert!(CiphertextState::of::<BE>(&ct) == input, "{context}: the input is unchanged");
            assert_eq!(out.k(), out_k, "{context}: the destination's precision");
            assert_eq!(boot.slots(module, &out), boot.expected(&vector), "{context}: the slots");
            let budget: f64 = noise_budget(module, &out, boot.sk());
            assert!(
                Host::fresh_passes(budget, plain_budget, worst_case),
                "{context}: budget {budget} on the schedule against {plain_budget} without"
            );

            // Refusals of the schedule.
            let refused = |levels: &GBFVBootstrappingLevels, message: &str| {
                let Err(err) = module.prepare_bootstrapping_setup(&boot.setup, &boot.layout, levels) else {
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
