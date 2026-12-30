use crate::{
    api::{
        BlindRotationKeyPreparedFactory, CircuitBootstrappingExecute, CircuitBootstrappingKeyEncryptSk,
        CircuitBootstrappingKeyPreparedFactory,
    },
    bootstrapping::BlindRotationAlgo,
    layouts::{
        BlindRotationKeyLayout, CircuitBootstrappingKey, CircuitBootstrappingKeyLayout, CircuitBootstrappingKeyPrepared,
        CircuitBootstrappingOutput,
    },
    test_suite::parity::{assert_short_scratch_panics, snapshot_ggsw},
};
use poulpy_core::{
    GGSWNoise, GLWEDecrypt, GLWEEncryptSk, GLWEExternalProduct, LWEEncryptSk,
    api::{
        GGLWEToGGSWKeyPreparedFactory, GGSWPreparedFactory, GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory,
        GLWESecretSampling, LWESecretSampling,
    },
    layouts::{
        Base2K, Degree, Dnum, GGLWELayout, GGSW, GGSWAlloc, GGSWInfos, GGSWLayout, GLWE, GLWEAlloc, GLWEAutomorphismKeyAlloc,
        GLWEAutomorphismKeyLayout, GLWEInfos, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWESecret, GLWESecretAlloc,
        GLWETensorKeyAlloc, GLWETensorKeyLayout, LWE, LWEAlloc, LWEInfos, LWELayout, LWEPlaintext, LWEPlaintextAlloc, LWESecret,
        LWESecretAlloc, ModuleCoreAlloc, Rank, SetGaloisElement, TorusPrecision,
        prepared::{GGSWPrepared, GGSWPreparedToBackendRef, GLWESecretPrepared},
    },
    test_suite::{assert_refuses_before_scratch, noise::glwe_decrypt_checked, with_scratch},
};
use poulpy_hal::{
    AlignedBuf,
    api::{ModuleN, ModuleNew, ModuleSource, ScalarZnxAlloc, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{
        Backend, HostBackend, HostDataMut, HostDataRef, Module, ReaderFrom, ScalarZnx, ScratchArena, ScratchOwned, WriterTo,
        ZnxView, ZnxViewMut,
    },
    oep::HalModuleImpl,
    source::Source,
};

struct TestPreset {
    log_domain: usize,
    input_k: TorusPrecision,
    output: CircuitBootstrappingOutput,
    extension_factor: usize,
}

impl TestPreset {
    const INSECURE_CONSTANT: Self = Self {
        log_domain: 1,
        input_k: TorusPrecision(13),
        output: CircuitBootstrappingOutput::Constant,
        extension_factor: 1,
    };
    const INSECURE_EXPONENT: Self = Self {
        log_domain: 4,
        input_k: TorusPrecision(22),
        output: CircuitBootstrappingOutput::Exponent { log_gap_out: 1 },
        extension_factor: 2,
    };
    const BLOCK_SIZE: usize = 7;
    const GLWE_TERNARY_PROB: f64 = 0.5;

    fn layouts(&self, n: usize) -> (LWELayout, GGSWLayout, CircuitBootstrappingKeyLayout) {
        let input = LWELayout {
            n: Degree(77),
            k: self.input_k,
            base2k: Base2K(14),
        };
        let output = GGSWLayout {
            n: n.into(),
            base2k: Base2K(15),
            k_aux: TorusPrecision(15 + n.ilog2()),
            dnum: Dnum(3),
            k_digit: TorusPrecision(15),
            rank: Rank(1),
        };
        let key = |k, base2k| {
            let mut key = GGLWELayout::covering(&GLWELayout {
                n: output.n,
                base2k,
                k,
                rank: output.rank,
            });
            key.k_aux = key.k_digit + n.ilog2();
            key
        };
        // Blind rotation reads the LUT at gadget precision. Row expansion switches the guard too.
        let brk = key(output.k() - output.k_aux, Base2K(13));
        let keys = CircuitBootstrappingKeyLayout {
            brk_layout: BlindRotationKeyLayout {
                n_glwe: output.n,
                n_lwe: input.n,
                base2k: brk.base2k,
                dnum: brk.dnum,
                k_aux: brk.k_aux,
                rank: output.rank,
            },
            atk_layout: key(TorusPrecision(44), Base2K(11)).into(),
            tsk_layout: key(output.k(), Base2K(12)).into(),
        };
        (input, output, keys)
    }
}

macro_rules! preset_test {
    ($name:ident, $preset:ident, $doc:literal) => {
        #[doc = $doc]
        pub fn $name<BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend, M, BRA: BlindRotationAlgo>(module: &M)
        where
            M: GLWEAutomorphismKeyAlloc
                + GLWETensorKeyAlloc
                + ModuleN
                + ModuleSource
                + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
                + GGSWAlloc
                + GLWEAlloc
                + GLWEPlaintextAlloc
                + GLWESecretAlloc
                + LWEAlloc
                + LWEPlaintextAlloc
                + LWESecretAlloc
                + GLWESecretPreparedFactory<BE>
                + GLWEExternalProduct<BE>
                + GLWEDecrypt<BE>
                + LWEEncryptSk<BE>
                + CircuitBootstrappingKeyEncryptSk<BRA, BE>
                + CircuitBootstrappingKeyPreparedFactory<BRA, BE>
                + BlindRotationKeyPreparedFactory<BRA, BE>
                + CircuitBootstrappingExecute<BRA, BE>
                + GGSWPreparedFactory<BE>
                + GGLWEToGGSWKeyPreparedFactory<BE>
                + GLWEAutomorphismKeyPreparedFactory<BE>
                + GGSWNoise<BE>
                + GLWEEncryptSk<BE>
                + ScalarZnxAlloc<BE>
                + GLWESecretSampling<BE>
                + LWESecretSampling<BE>,
            ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
            BE::OwnedBuf: HostDataRef + HostDataMut,
            for<'a> BE::BufRef<'a>: HostDataRef,
            for<'a> BE::BufMut<'a>: HostDataMut + AsMut<[u8]> + AsRef<[u8]> + Sync,
        {
            let preset = TestPreset::$preset;
            let (lwe_infos, ggsw_infos, cbt_infos) = preset.layouts(module.n());
            let log_domain = preset.log_domain;
            let block_size = TestPreset::BLOCK_SIZE;

            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                module
                    .lwe_encrypt_sk_tmp_bytes(&lwe_infos)
                    .max(module.circuit_bootstrapping_key_encrypt_sk_tmp_bytes(&cbt_infos))
                    .max(module.circuit_bootstrapping_key_prepare_tmp_bytes(&cbt_infos))
                    .max(module.ggsw_noise_tmp_bytes(&ggsw_infos))
                    .max(module.glwe_encrypt_sk_tmp_bytes(&ggsw_infos))
                    .max(module.ggsw_prepare_tmp_bytes(&ggsw_infos))
                    .max(module.glwe_external_product_tmp_bytes(&ggsw_infos, &ggsw_infos, &ggsw_infos))
                    .max(module.glwe_decrypt_tmp_bytes(&ggsw_infos)),
            );

            let mut source_xs: Source = module.source([1u8; 32]);
            let mut key_xa: Source = module.source([2u8; 32]);
            let mut key_xe: Source = module.source([3u8; 32]);

            let mut sk_lwe: LWESecret<AlignedBuf, i64> = module.lwe_secret_alloc(lwe_infos.n);
            module.lwe_secret_fill_binary_block(&mut sk_lwe, block_size, &mut source_xs);

            let mut sk_glwe: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc_from_infos(&ggsw_infos);
            module.glwe_secret_fill_ternary_prob(&mut sk_glwe, TestPreset::GLWE_TERNARY_PROB, &mut source_xs);

            let mut sk_glwe_prepared: GLWESecretPrepared<BE::OwnedBuf, BE> =
                module.glwe_secret_prepared_alloc_from_infos(&ggsw_infos);
            module.glwe_secret_prepare(&mut sk_glwe_prepared, &sk_glwe);

            let mut cbt_key: CircuitBootstrappingKey<AlignedBuf, BRA, i64> =
                CircuitBootstrappingKey::alloc_from_infos(module, &cbt_infos);
            module.circuit_bootstrapping_key_encrypt_sk(
                &mut cbt_key,
                &sk_lwe,
                &sk_glwe,
                &mut key_xe,
                &mut key_xa,
                &mut scratch.borrow(),
            );

            let mut cbt_prepared: CircuitBootstrappingKeyPrepared<BE::OwnedBuf, BRA, BE> =
                CircuitBootstrappingKeyPrepared::alloc_from_infos(module, &cbt_infos);
            cbt_prepared.prepare(module, &cbt_key, &mut scratch.borrow());

            let mut input_xa = module.source([4; 32]);
            let mut input_xe = module.source([5; 32]);
            let mut source_xa = module.source([6; 32]);
            let mut source_xe = module.source([7; 32]);
            let mut pt_lwe: LWEPlaintext<AlignedBuf, i64> = module.lwe_plaintext_alloc(lwe_infos.base2k, log_domain.into());
            let mut ct_lwe: LWE<AlignedBuf, i64> = module.lwe_alloc_from_infos(&lwe_infos);
            let mut res: GGSW<AlignedBuf, i64> = module.ggsw_alloc_from_infos(&ggsw_infos);
            let mut res_prepared: GGSWPrepared<BE::OwnedBuf, BE> = module.ggsw_prepared_alloc_from_infos(&res);
            let mut ct_glwe: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&ggsw_infos);
            let mut pt_glwe: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&ggsw_infos);
            let first_limb_scale = 1i64 << ggsw_infos.base2k.as_usize();
            pt_glwe.data_mut().at_mut(0, 0)[0] = first_limb_scale / 4;

            let standard = (preset.extension_factor > 1).then_some((1, 1));
            let domain = (0..1i64 << log_domain)
                .rev()
                .map(|data| (data, preset.extension_factor));
            for (data, extension_factor) in standard.into_iter().chain(domain) {
                let execute_bytes = match preset.output {
                    CircuitBootstrappingOutput::Constant => module.circuit_bootstrapping_execute_to_constant_tmp_bytes(
                        block_size,
                        extension_factor,
                        &ggsw_infos,
                        &cbt_infos,
                    ),
                    CircuitBootstrappingOutput::Exponent { log_gap_out } => module
                        .circuit_bootstrapping_execute_to_exponent_tmp_bytes(
                            log_gap_out,
                            log_domain,
                            block_size,
                            extension_factor,
                            &ggsw_infos,
                            &cbt_infos,
                        ),
                };
                pt_lwe.encode_i64(data, (log_domain + 1).into());
                module.lwe_encrypt_sk(
                    &mut ct_lwe,
                    &pt_lwe,
                    &sk_lwe,
                    &mut input_xe,
                    &mut input_xa,
                    &mut scratch.borrow(),
                );
                let execute = |res: &mut GGSW<AlignedBuf, i64>, s: &mut ScratchArena<'_, BE>| match preset.output {
                    CircuitBootstrappingOutput::Constant => {
                        cbt_prepared.execute_to_constant(module, log_domain, extension_factor, res, &ct_lwe, s)
                    }
                    CircuitBootstrappingOutput::Exponent { log_gap_out } => {
                        cbt_prepared.execute_to_exponent(module, log_gap_out, log_domain, extension_factor, res, &ct_lwe, s)
                    }
                };
                let input = ct_lwe.clone();
                let before = snapshot_ggsw::<BE, _>(&res);
                assert_short_scratch_panics::<BE, _>(execute_bytes, "insufficient circuit-bootstrapping scratch", |s| {
                    execute(&mut res, s)
                });
                assert_eq!(before, snapshot_ggsw::<BE, _>(&res));
                assert_eq!(ct_lwe, input);
                with_scratch::<BE, _>(execute_bytes, |s| execute(&mut res, s));
                assert_eq!(ct_lwe, input);

                let (index, coefficient) = match preset.output {
                    CircuitBootstrappingOutput::Constant => (0, data),
                    CircuitBootstrappingOutput::Exponent { log_gap_out } => ((data as usize) << log_gap_out, 1),
                };
                let mut pt_ggsw: ScalarZnx<AlignedBuf, i64> = module.scalar_znx_alloc(module.n(), 1);
                pt_ggsw.at_mut(0, 0)[index] = coefficient;
                for row in 0..res.dnum().as_usize() {
                    for col in 0..=res.rank().as_usize() {
                        let noise = res.noise_stats(
                            module,
                            row,
                            col,
                            &pt_ggsw.to_ref(),
                            &sk_glwe_prepared,
                            &mut scratch.borrow(),
                        );
                        assert!(
                            noise.max() * (first_limb_scale as f64) < 0.5,
                            "input {data}, row {row}, column {col}"
                        );
                    }
                }

                module.glwe_encrypt_sk(
                    &mut ct_glwe,
                    &pt_glwe,
                    &sk_glwe_prepared,
                    &mut source_xe,
                    &mut source_xa,
                    &mut scratch.borrow(),
                );
                module.ggsw_prepare(&mut res_prepared, &res, &mut scratch.borrow());
                module.glwe_external_product_assign(&mut ct_glwe, &res_prepared.to_backend_ref(), &mut scratch.borrow());
                let mut pt_res: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&ggsw_infos);
                glwe_decrypt_checked(module, &ct_glwe, &mut pt_res, &sk_glwe_prepared, &mut scratch.borrow());

                let mut expected = vec![0i64; module.n()];
                expected[index] = pt_glwe.data().at(0, 0)[0] * coefficient;
                assert_eq!(pt_res.data().at(0, 0), expected, "input {data}");
            }
        }
    };
}

preset_test!(
    test_circuit_bootstrapping_to_exponent,
    INSECURE_EXPONENT,
    "Checks exponent 1 with a standard LUT and every exponent with an extended LUT."
);
preset_test!(
    test_circuit_bootstrapping_to_constant,
    INSECURE_CONSTANT,
    "Checks both encrypted bits as constant GGSW selectors."
);

/// Each refusal of the key encryption, on its full query poisoned and once one byte short, before any scratch write
/// or draw: an LWE secret of another dimension than the blind rotation key, a GLWE secret of another degree than the
/// blind rotation, automorphism and tensor keys, then of another rank than each key, an unset GLWE secret, an LWE
/// secret of a distribution other than binary, mismatched module degree or sub-key layouts. An automorphism key
/// with another Galois element than its entry's is refused by `read_from` before reading the key and by `write_to`
/// before any write.
pub fn test_circuit_bootstrapping_key_encrypt_sk_rejects_secret_shape<
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalModuleImpl,
    BRA: BlindRotationAlgo,
>(
    module: &Module<BE>,
) where
    Module<BE>: ModuleNew<BE>
        + CircuitBootstrappingKeyEncryptSk<BRA, BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + GLWESecretAlloc
        + LWESecretAlloc,
{
    let n = module.n();
    let half = Module::<BE>::new((n / 2) as u64);
    let wide = Module::<BE>::new((2 * n) as u64);
    let shaped = |n: [usize; 3], rank: [usize; 3]| CircuitBootstrappingKeyLayout {
        brk_layout: BlindRotationKeyLayout {
            n_glwe: n[0].into(),
            n_lwe: 8_usize.into(),
            base2k: 13_usize.into(),
            dnum: 2_usize.into(),
            k_aux: 20_usize.into(),
            rank: rank[0].into(),
        },
        atk_layout: GLWEAutomorphismKeyLayout {
            n: n[1].into(),
            base2k: 11_usize.into(),
            dnum: 2_usize.into(),
            k_aux: 20_usize.into(),
            rank: rank[1].into(),
            k_digit: 11_usize.into(),
        },
        tsk_layout: GLWETensorKeyLayout {
            n: n[2].into(),
            base2k: 12_usize.into(),
            dnum: 2_usize.into(),
            k_aux: 20_usize.into(),
            k_digit: 12_usize.into(),
            rank: rank[2].into(),
        },
    };
    let layout = |n_brk: usize, n_atk: usize, n_tsk: usize| shaped([n_brk, n_atk, n_tsk], [1, 1, 1]);
    let mut source_xs = half.source([1u8; 32]);
    let mut sk_lwe = |n_lwe: usize, binary: bool| {
        let mut sk: LWESecret<AlignedBuf, i64> = module.lwe_secret_alloc(n_lwe.into());
        if binary {
            module.lwe_secret_fill_binary_block(&mut sk, 1, &mut source_xs);
        } else {
            module.lwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
        }
        sk
    };
    let sk_unset: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(1_usize.into());
    let mut sk_full: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(1_usize.into());
    module.glwe_secret_fill_ternary_prob(&mut sk_full, 0.5, &mut half.source([4u8; 32]));
    let sk_half: GLWESecret<AlignedBuf, i64> = half.glwe_secret_alloc(1_usize.into());
    let refusals = [
        "the key count differs from the LWE secret dimension",
        "operand degrees differ",
        "the GLWE secret degree differs from the automorphism key's",
        "the GLWE secret degree differs from the tensor key's",
        "the GLWE secret rank differs from the key rank",
        "the GLWE secret rank differs from the tensor key's",
        "the GLWE secret rank differs from the automorphism key's",
        "glwe secret distribution is NONE (have you prepared the key?)",
        "invalid GLWESecret distribution: must be BinaryBlock, BinaryFixed or BinaryProb (or ZERO for debugging)",
        "circuit_bootstrapping_key_encrypt_sk: insufficient scratch",
        "operand degrees differ",
        "blind rotation key layouts differ",
        "blind rotation key digit width differs from its radix",
        "invalid automorphism key element or layout",
    ];
    for (case, message) in refusals.into_iter().enumerate() {
        let infos = match case {
            2 => layout(n, n / 2, n),
            3 => layout(n, n, n / 2),
            4 => shaped([n; 3], [2, 1, 1]),
            5 => shaped([n; 3], [1, 1, 2]),
            6 => shaped([n; 3], [1, 2, 1]),
            _ => layout(n, n, n),
        };
        let sk_lwe = sk_lwe(if case == 0 { 9 } else { 8 }, case != 8);
        let sk_glwe = match case {
            1 => &sk_half,
            7 => &sk_unset,
            _ => &sk_full,
        };
        let mut res: CircuitBootstrappingKey<AlignedBuf, BRA, i64> = CircuitBootstrappingKey::alloc_from_infos(module, &infos);
        let module = if case == 10 { &wide } else { module };
        if case == 11 {
            let mut row = infos.brk_layout;
            row.k_aux = 19usize.into();
            res.brk.keys_mut()[3] = module.ggsw_alloc_from_infos(&row);
        }
        if case == 12 {
            let mut row = infos.brk_layout.ggsw_layout();
            row.k_digit = 12usize.into();
            for entry in res.brk.keys_mut() {
                *entry = module.ggsw_alloc_from_infos(&row);
            }
        }
        if case == 13 {
            let mut row = infos.atk_layout;
            row.k_aux = 19usize.into();
            let p = *res.atk.keys().max().unwrap();
            let key = res.atk.get_mut(&p).unwrap();
            *key = module.glwe_automorphism_key_alloc_from_infos(&row);
            key.set_p(p);
        }
        let bytes = |key: &CircuitBootstrappingKey<AlignedBuf, BRA, i64>| {
            let mut out = Vec::new();
            key.write_to(&mut out).unwrap();
            out
        };
        let before = bytes(&res);
        let mut source_xe = half.source([3u8; 32]);
        let mut source_xa = half.source([2u8; 32]);
        let query = module.circuit_bootstrapping_key_encrypt_sk_tmp_bytes(&infos) - usize::from(case == 9);
        assert_refuses_before_scratch::<BE>(query, message, |s| {
            module.circuit_bootstrapping_key_encrypt_sk(&mut res, &sk_lwe, sk_glwe, &mut source_xe, &mut source_xa, s)
        });
        assert!(bytes(&res) == before, "a refused key encryption changed its destination");
        assert!(
            source_xe.new_public_seed() == half.source([3u8; 32]).new_public_seed()
                && source_xa.new_public_seed() == half.source([2u8; 32]).new_public_seed(),
            "a refused key encryption drew from its sources"
        );
    }

    let mut key: CircuitBootstrappingKey<AlignedBuf, BRA, i64> =
        CircuitBootstrappingKey::alloc_from_infos(module, &layout(n, n, n));
    let mut gal_els: Vec<i64> = key.atk.keys().copied().collect();
    gal_els.sort_unstable();
    let (first, other) = (gal_els[0], gal_els[1]);
    let mut stream = Vec::new();
    key.write_to(&mut stream).unwrap();
    let mut brk = Vec::new();
    key.brk.write_to(&mut brk).unwrap();
    // The first entry's key opens after the blind rotation key, the entry count and the entry's Galois element.
    let at = brk.len() + 16;
    assert!(stream[at..at + 8] == first.to_le_bytes());
    stream[at..at + 8].copy_from_slice(&other.to_le_bytes());
    let err = key.read_from(&mut stream.as_slice()).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    assert_eq!(key.atk[&first].p(), first);
    key.atk.get_mut(&first).unwrap().set_p(other);
    let mut out = Vec::new();
    assert_eq!(key.write_to(&mut out).unwrap_err().kind(), std::io::ErrorKind::InvalidInput);
    assert!(out.is_empty());
}

#[cfg(test)]
mod tests {
    use super::*;
    use poulpy_core::{
        CoreError, Distribution,
        layouts::GGLWEInfos,
        security::{RlweParams, SecretDescription, SecurityTable, ValidateSecurity},
    };

    #[test]
    fn test_circuit_bootstrapping_presets() {
        let n = 256;
        let secret = SecretDescription::new(n, Distribution::TernaryProb(TestPreset::GLWE_TERNARY_PROB));
        for (preset, domain, input_k, extension) in [
            (TestPreset::INSECURE_CONSTANT, 1, 13, 1),
            (TestPreset::INSECURE_EXPONENT, 4, 22, 2),
        ] {
            let (input, output, keys) = preset.layouts(n);
            assert_eq!(preset.log_domain, domain);
            assert_eq!(preset.extension_factor, extension);
            assert_eq!((input.n, input.k), (Degree(77), TorusPrecision(input_k)));
            assert_eq!(input.n.as_usize() % TestPreset::BLOCK_SIZE, 0);
            assert_eq!(keys.brk_layout.n_lwe, input.n);
            assert_eq!(keys.atk_layout.gglwe_layout().max_input_k(), TorusPrecision(44));
            assert_eq!(output.k(), TorusPrecision(68));
            assert!(keys.tsk_layout.gglwe_layout().max_input_k() >= output.k());

            let moduli = keys.moduli(&secret);
            assert_eq!(keys.brk_layout.moduli(&secret), moduli[..1]);
            assert_eq!(keys.atk_layout.moduli(&secret), moduli[1..2]);
            assert_eq!(keys.tsk_layout.moduli(&secret), moduli[2..]);
            assert!(moduli.iter().all(|m| m.secret == secret && m.n == n));
            assert_eq!(moduli.iter().map(|m| m.log_q).collect::<Vec<_>>(), [73, 63, 92]);
            assert!(matches!(
                keys.validate_security_128(secret),
                Err(CoreError::SecurityUnsupported { .. })
            ));
        }
    }

    #[test]
    #[should_panic(expected = "key precision overflows u32")]
    fn key_moduli_reject_overflowing_digit_product() {
        let n = 1 << 12;
        let (_, _, mut keys) = TestPreset::INSECURE_CONSTANT.layouts(n);
        keys.atk_layout.dnum = (1usize << 31).into();
        keys.atk_layout.k_digit = TorusPrecision(2);
        let _ = keys.validate_security_128(SecretDescription::new(n, Distribution::TernaryFixed(1024)));
    }

    #[test]
    #[should_panic(expected = "key precision overflows u32")]
    fn key_moduli_reject_overflowing_guard() {
        let n = 1 << 12;
        let (_, _, mut keys) = TestPreset::INSECURE_CONSTANT.layouts(n);
        keys.brk_layout.k_aux = TorusPrecision(u32::MAX);
        let _ = keys.validate_security_128(SecretDescription::new(n, Distribution::TernaryFixed(1024)));
    }

    #[test]
    fn test_circuit_bootstrapping_key_moduli() {
        let n = 1 << 12;
        let (_, _, keys) = TestPreset::INSECURE_CONSTANT.layouts(n);
        let secret = SecretDescription::new(n, Distribution::TernaryFixed(1024));
        let limit = RlweParams.max_log_q(128, secret).unwrap();
        keys.validate_security_128(secret).unwrap();
        for (i, label) in ["blind rotation key", "automorphism key", "tensor key"]
            .into_iter()
            .enumerate()
        {
            let mut oversized = keys;
            let excess = (limit + 1 - keys.moduli(&secret)[i].log_q) as u32;
            let guard = match i {
                0 => &mut oversized.brk_layout.k_aux,
                1 => &mut oversized.atk_layout.k_aux,
                _ => &mut oversized.tsk_layout.k_aux,
            };
            *guard = *guard + excess;
            assert!(matches!(
                oversized.validate_security_128(secret),
                Err(CoreError::SecurityBoundExceeded { what, log_q, .. }) if what == label && log_q == limit + 1
            ));
        }
    }
}
