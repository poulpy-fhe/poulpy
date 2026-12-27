//! Circuit-bootstrap parity over transferred coefficient-domain inputs and keys.
use super::{ParityBackend, assert_panics_with, fixture_ggsw, gglwe_prepared_bytes, snapshot_ggsw};
use crate::{
    api::{
        BlindRotationKeyPreparedFactory, CircuitBootstrappingExecute, CircuitBootstrappingKeyEncryptSk,
        CircuitBootstrappingKeyPreparedFactory,
    },
    blind_rotation::{BlindRotationKeyLayout, CGGI},
    circuit_bootstrapping::{
        CircuitBootstrappingKey, CircuitBootstrappingKeyInfos, CircuitBootstrappingKeyLayout, CircuitBootstrappingKeyPrepared,
    },
};
use poulpy_core::test_suite::{assert_refuses_before_scratch, with_scratch};
use poulpy_core::{
    LWEEncryptSk, TransferInto,
    api::{
        GGLWEToGGSWKeyPreparedFactory, GGSWPreparedFactory, GLWEAutomorphismKeyPreparedFactory, GLWESecretSampling,
        LWESecretSampling,
    },
    layouts::{
        GGSWLayout, GLWEAutomorphismKeyLayout, GLWEInfos, GLWESecretAlloc, GLWETensorKeyLayout, LWEAlloc, LWELayout,
        LWEPlaintextAlloc, LWESecretAlloc,
    },
};
use poulpy_hal::layouts::{DataView, HostBytesBackend, Module};

/// Bytes of the backend buffers of a prepared circuit-bootstrapping key.
pub(crate) fn prepared_key_bytes<BE: ParityBackend>(key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, CGGI, BE>) -> usize {
    let brk: usize = key.brk.data.iter().map(|ggsw| BE::len_bytes(ggsw.data().data())).sum();
    let tsk: usize = (0..key.tsk.rank().as_usize())
        .map(|i| BE::len_bytes(key.tsk.at(i).data().data()))
        .sum();
    let atk: usize = key.atk.values().map(gglwe_prepared_bytes::<BE, _>).sum();
    brk + tsk + atk
}

/// The byte query counts the allocated components, and both forms refuse an
/// automorphism or tensor-switching key of another degree than the module's.
fn check_prepared_allocation<BE: ParityBackend>(
    module: &Module<BE>,
    layout: &CircuitBootstrappingKeyLayout,
    key: &CircuitBootstrappingKeyPrepared<BE::OwnedBuf, CGGI, BE>,
) where
    Module<BE>: CircuitBootstrappingKeyPreparedFactory<CGGI, BE>
        + BlindRotationKeyPreparedFactory<CGGI, BE>
        + GGSWPreparedFactory<BE>
        + GGLWEToGGSWKeyPreparedFactory<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>,
{
    assert_eq!(
        module.circuit_bootstrapping_key_prepared_bytes_of_from_infos(layout),
        prepared_key_bytes(key)
    );
    let mut trace_layout = *layout;
    trace_layout.atk_layout.base2k = 17usize.into();
    let mut mixed = module.circuit_bootstrapping_key_prepared_alloc_from_infos(&trace_layout);
    let id = *mixed.atk.keys().max().unwrap();
    assert!(mixed.atk.len() > 1);
    trace_layout.atk_layout.base2k = 13usize.into();
    mixed.atk.insert(
        id,
        module.glwe_automorphism_key_prepared_alloc_from_infos(&trace_layout.atk_layout),
    );
    assert_panics_with("inconsistent circuit-bootstrap automorphism key layouts", || {
        mixed.atk_infos()
    });
    assert_panics_with("inconsistent circuit-bootstrap automorphism key layouts", || {
        CircuitBootstrappingKeyPrepared::from_parts(mixed.brk, mixed.tsk, mixed.atk)
    });
    let half = (module.n() / 2).into();
    let foreign_atk = CircuitBootstrappingKeyLayout {
        atk_layout: GLWEAutomorphismKeyLayout {
            n: half,
            ..layout.atk_layout
        },
        ..*layout
    };
    let foreign_tsk = CircuitBootstrappingKeyLayout {
        tsk_layout: GLWETensorKeyLayout {
            n: half,
            ..layout.tsk_layout
        },
        ..*layout
    };
    for foreign in [foreign_atk, foreign_tsk] {
        assert_panics_with(
            "circuit_bootstrapping_key_prepared_alloc_from_infos: key degree differs from the module degree",
            || module.circuit_bootstrapping_key_prepared_alloc_from_infos(&foreign),
        );
        assert_panics_with(
            "circuit_bootstrapping_key_prepared_bytes_of_from_infos: key degree differs from the module degree",
            || module.circuit_bootstrapping_key_prepared_bytes_of_from_infos(&foreign),
        );
    }
}

/// Compares direct and reusable-plan constant/exponent execution, including
/// equal-gap and repacking paths, different key radices, and extended domains.
/// Both backends prepare the same transferred raw key independently. Each call
/// receives exactly its own advertised scratch budget, poisoned and guarded.
/// No host-readable view is required from either backend.
pub fn test_circuit_bootstrapping_parity<BR: ParityBackend, BT: ParityBackend>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    Module<BR>: CircuitBootstrappingExecute<CGGI, BR>
        + CircuitBootstrappingKeyEncryptSk<CGGI, BR>
        + CircuitBootstrappingKeyPreparedFactory<CGGI, BR>
        + BlindRotationKeyPreparedFactory<CGGI, BR>
        + GGSWPreparedFactory<BR>
        + GGLWEToGGSWKeyPreparedFactory<BR>
        + GLWEAutomorphismKeyPreparedFactory<BR>
        + GLWESecretSampling<BR>
        + LWESecretSampling<BR>
        + LWEEncryptSk<BR>,
    Module<BT>: CircuitBootstrappingExecute<CGGI, BT>
        + CircuitBootstrappingKeyPreparedFactory<CGGI, BT>
        + BlindRotationKeyPreparedFactory<CGGI, BT>
        + GGSWPreparedFactory<BT>
        + GGLWEToGGSWKeyPreparedFactory<BT>
        + GLWEAutomorphismKeyPreparedFactory<BT>,
{
    assert_eq!(module_ref.n(), module_test.n());
    let n = module_ref.n();
    assert!(n >= 32);
    let host = Module::<HostBytesBackend>::new(n as u64);
    for (rank, block_size) in [(1usize, 1usize), (2, 3)] {
        let layout = CircuitBootstrappingKeyLayout {
            brk_layout: BlindRotationKeyLayout {
                n_glwe: n.into(),
                n_lwe: 6usize.into(),
                base2k: 13usize.into(),
                dnum: 3usize.into(),
                k_aux: (13 + n.ilog2() as usize).into(),
                rank: rank.into(),
            },
            atk_layout: GLWEAutomorphismKeyLayout {
                n: n.into(),
                base2k: 11usize.into(),
                dnum: 4usize.into(),
                k_aux: (11 + n.ilog2() as usize).into(),
                k_digit: 11usize.into(),
                rank: rank.into(),
            },
            // Covers the output GGSW, which the row expansion switches.
            tsk_layout: GLWETensorKeyLayout {
                n: n.into(),
                base2k: 12usize.into(),
                dnum: 5usize.into(),
                k_aux: (12 + n.ilog2() as usize).into(),
                k_digit: 12usize.into(),
                rank: rank.into(),
            },
        };
        let output = GGSWLayout {
            n: n.into(),
            base2k: 15usize.into(),
            dnum: 2usize.into(),
            k_digit: 15usize.into(),
            k_aux: (15 + n.ilog2() as usize).into(),
            rank: rank.into(),
        };
        let mut source = module_ref.source([11; 32]);
        let mut sk_glwe = module_ref.glwe_secret_alloc(rank.into());
        module_ref.glwe_secret_fill_ternary_prob(&mut sk_glwe, 0.5, &mut source);
        let mut sk_lwe = module_ref.lwe_secret_alloc(6usize.into());
        module_ref.lwe_secret_fill_binary_block(&mut sk_lwe, block_size, &mut source);
        let mut raw_ref = CircuitBootstrappingKey::alloc_from_infos(module_ref, &layout);

        with_scratch::<BR, _>(
            module_ref.circuit_bootstrapping_key_encrypt_sk_tmp_bytes(&layout),
            |scratch| {
                module_ref.circuit_bootstrapping_key_encrypt_sk(
                    &mut raw_ref,
                    &sk_lwe,
                    &sk_glwe,
                    &mut module_ref.source([19; 32]),
                    &mut module_ref.source([23; 32]),
                    scratch,
                );
            },
        );
        let mut raw_test = CircuitBootstrappingKey::alloc_from_infos(module_test, &layout);
        raw_ref.transfer_into(&mut raw_test);
        assert_eq!(raw_ref.block_size(), raw_test.block_size());
        assert_eq!(raw_ref.brk_infos(), raw_test.brk_infos());
        assert_eq!(raw_ref.atk_infos(), raw_test.atk_infos());
        assert_eq!(raw_ref.tsk_infos(), raw_test.tsk_infos());
        let mut key_ref = module_ref.circuit_bootstrapping_key_prepared_alloc_from_infos(&layout);
        let mut key_test = module_test.circuit_bootstrapping_key_prepared_alloc_from_infos(&layout);
        check_prepared_allocation(module_ref, &layout, &key_ref);
        check_prepared_allocation(module_test, &layout, &key_test);
        with_scratch::<BR, _>(module_ref.circuit_bootstrapping_key_prepare_tmp_bytes(&layout), |s| {
            module_ref.circuit_bootstrapping_key_prepare(&mut key_ref, &raw_ref, s)
        });
        with_scratch::<BT, _>(module_test.circuit_bootstrapping_key_prepare_tmp_bytes(&layout), |s| {
            module_test.circuit_bootstrapping_key_prepare(&mut key_test, &raw_test, s)
        });
        assert_eq!(key_ref.block_size(), block_size);
        assert_eq!(key_ref.block_size(), key_test.block_size());
        assert_eq!(key_ref.brk_infos(), key_test.brk_infos());
        assert_eq!(key_ref.atk_infos(), key_test.atk_infos());
        assert_eq!(key_ref.tsk_infos(), key_test.tsk_infos());
        let lwe_infos = LWELayout {
            n: 6usize.into(),
            base2k: 14usize.into(),
            k: 28usize.into(),
        };
        let mut plain_host = host.lwe_plaintext_alloc(14usize.into(), 3usize.into());
        plain_host.encode_i64(1, 2usize.into());
        let mut plain = module_ref.lwe_plaintext_alloc(14usize.into(), 3usize.into());
        plain_host.transfer_into(&mut plain);
        let mut input_ref = module_ref.lwe_alloc_from_infos(&lwe_infos);
        with_scratch::<BR, _>(module_ref.lwe_encrypt_sk_tmp_bytes(&lwe_infos), |s| {
            module_ref.lwe_encrypt_sk(
                &mut input_ref,
                &plain,
                &sk_lwe,
                &mut module_ref.source([29; 32]),
                &mut module_ref.source([31; 32]),
                s,
            )
        });
        let mut input_test = module_test.lwe_alloc_from_infos(&lwe_infos);
        input_ref.transfer_into(&mut input_test);
        for extension in [0, 3] {
            assert_panics_with("extension_factor must be a non-zero power of two", || {
                key_test.prepare_to_constant(module_test, 1, extension, &output)
            });
        }
        assert_panics_with("circuit-bootstrap LUT domain exceeds the available polynomial domain", || {
            key_test.prepare_to_constant(module_test, n.ilog2() as usize - 1, 1, &output)
        });
        if rank == 1 {
            // The first row fits before the 16-bit alignment shift, then exceeds i64.
            let mut scaled = layout;
            scaled.brk_layout.base2k = 20usize.into();
            scaled.brk_layout.k_aux = 26usize.into();
            scaled.tsk_layout.dnum = 10usize.into();
            let key = module_test.circuit_bootstrapping_key_prepared_alloc_from_infos(&scaled);
            let wide = GGSWLayout {
                base2k: 16usize.into(),
                k_digit: 16usize.into(),
                dnum: 4usize.into(),
                ..output
            };
            let message = "LUT coefficient overflow after alignment to the blind rotation radix";
            assert_panics_with(message, || key.prepare_to_constant(module_test, 2, 1, &wide));
            assert_panics_with(message, || key.prepare_to_exponent(module_test, 1, 2, 1, &wide));
        }
        for extension in [1, 2] {
            for gap in [None, Some(n.ilog2() as usize - 1), Some(1)] {
                let plan_ref = match gap {
                    None => key_ref.prepare_to_constant(module_ref, 1, extension, &output),
                    Some(gap) => key_ref.prepare_to_exponent(module_ref, gap, 1, extension, &output),
                };
                let plan_test = match gap {
                    None => key_test.prepare_to_constant(module_test, 1, extension, &output),
                    Some(gap) => key_test.prepare_to_exponent(module_test, gap, 1, extension, &output),
                };
                assert_eq!(plan_ref.output_layout(), output);
                assert_eq!(plan_ref.output_layout(), plan_test.output_layout());
                let mut invalid_layout = output;
                invalid_layout.dnum = 1usize.into();
                let mut invalid = fixture_ggsw(module_test, &invalid_layout, 47);
                let before = snapshot_ggsw::<BT, _>(&invalid);
                let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    with_scratch::<BT, _>(plan_test.execute_tmp_bytes(module_test, &key_test), |s| {
                        plan_test.execute(module_test, &mut invalid, &input_test, &key_test, s)
                    });
                }));
                assert!(failure.is_err(), "prepared plan accepted incompatible output layout");
                assert_eq!(snapshot_ggsw::<BT, _>(&invalid), before, "invalid output was modified");
                let mut expected = fixture_ggsw(module_ref, &output, 37);
                let mut actual = fixture_ggsw(module_test, &output, 37);
                with_scratch::<BR, _>(plan_ref.execute_tmp_bytes(module_ref, &key_ref), |s| {
                    plan_ref.execute(module_ref, &mut expected, &input_ref, &key_ref, s)
                });
                with_scratch::<BT, _>(plan_test.execute_tmp_bytes(module_test, &key_test), |s| {
                    plan_test.execute(module_test, &mut actual, &input_test, &key_test, s)
                });
                let want = snapshot_ggsw::<BR, _>(&expected);
                super::assert_untagged("circuit bootstrapping", &want.rows);
                assert_eq!(want, snapshot_ggsw::<BT, _>(&actual));
                // Reuse the same prepared plan after replacing every output coefficient.
                actual = fixture_ggsw(module_test, &output, 41);
                with_scratch::<BT, _>(plan_test.execute_tmp_bytes(module_test, &key_test), |s| {
                    plan_test.execute(module_test, &mut actual, &input_test, &key_test, s)
                });
                let want = snapshot_ggsw::<BR, _>(&expected);
                super::assert_untagged("circuit bootstrapping", &want.rows);
                assert_eq!(want, snapshot_ggsw::<BT, _>(&actual));
                for legacy in [false, true] {
                    let bytes = match gap {
                        None if legacy => module_test
                            .circuit_bootstrapping_execute_to_constant_tmp_bytes(block_size, extension, &output, &key_test),
                        None => module_test
                            .circuit_bootstrapping_execute_to_constant_tmp_bytes(block_size, extension, &output, &key_test),
                        Some(gap) => module_test.circuit_bootstrapping_execute_to_exponent_tmp_bytes(
                            gap, 1, block_size, extension, &output, &key_test,
                        ),
                    };
                    actual = fixture_ggsw(module_test, &output, 43);
                    if !legacy && bytes > 0 {
                        let before = snapshot_ggsw::<BT, _>(&actual);
                        assert_refuses_before_scratch::<BT>(
                            bytes - 1,
                            "insufficient circuit-bootstrapping scratch",
                            |s| match gap {
                                None => key_test.execute_to_constant(module_test, 1, extension, &mut actual, &input_test, s),
                                Some(gap) => {
                                    key_test.execute_to_exponent(module_test, gap, 1, extension, &mut actual, &input_test, s)
                                }
                            },
                        );
                        assert_eq!(before, snapshot_ggsw::<BT, _>(&actual));
                    }
                    with_scratch::<BT, _>(bytes, |s| match gap {
                        None => key_test.execute_to_constant(module_test, 1, extension, &mut actual, &input_test, s),
                        Some(gap) => key_test.execute_to_exponent(module_test, gap, 1, extension, &mut actual, &input_test, s),
                    });
                    let want = snapshot_ggsw::<BR, _>(&expected);
                    super::assert_untagged("circuit bootstrapping", &want.rows);
                    assert_eq!(want, snapshot_ggsw::<BT, _>(&actual));
                    if gap.is_some() {
                        break;
                    }
                }
            }
        }
    }
}
