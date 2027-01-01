//! Blind rotation compares coefficient-domain fixtures prepared separately.
use super::{ParityBackend, assert_panics_with, fixture_ggsw, fixture_glwe, snapshot_glwe};
use crate::{
    api::*,
    bootstrapping::CGGI,
    layouts::{
        BlindRotationKey, BlindRotationKeyCompressed, BlindRotationKeyLayout, BlindRotationKeyPrepared,
        LookUpTableRotationDirection, LookupTable,
    },
    oep::BlindRotationDeclare,
    reference::blind_rotation::*,
};
use poulpy_core::test_suite::{assert_refuses_before_scratch, with_scratch};
use poulpy_core::{api::GGSWPreparedFactory, layouts::*, *};
use poulpy_hal::api::VecZnxSwitchRing;
use poulpy_hal::layouts::*;
use std::marker::PhantomData;

fn key<BE: ParityBackend>(
    module: &Module<BE>,
    layout: &BlindRotationKeyLayout,
    distribution: Distribution,
) -> BlindRotationKey<BE::OwnedBuf, CGGI, i64> {
    BlindRotationKey {
        keys: (0..layout.n_lwe.as_usize())
            .map(|i| fixture_ggsw(module, layout, 20 + i as u8))
            .collect(),
        dist: distribution,
        _phantom: PhantomData,
    }
}
fn lut<BE: ParityBackend>(
    module: &Module<BE>,
    layout: &GLWELayout,
    extension: usize,
    direction: LookUpTableRotationDirection,
) -> LookupTable<BE::OwnedBuf, i64> {
    let layout = GLWELayout {
        rank: 0usize.into(),
        ..*layout
    };
    LookupTable {
        data: (0..extension).map(|i| fixture_glwe(module, &layout, 50 + i as u8)).collect(),
        rot_dir: direction,
        base2k: layout.base2k,
        k: layout.k,
        drift: 0,
    }
}

fn reject_mismatched_preparation<BE: ParityBackend>(
    module: &Module<BE>,
    prepared: &mut BlindRotationKeyPrepared<BE::OwnedBuf, CGGI, BE>,
    layout: &BlindRotationKeyLayout,
) where
    Module<BE>: BlindRotationKeyPreparedFactory<CGGI, BE>,
{
    let snapshot = |key: &BlindRotationKeyPrepared<BE::OwnedBuf, CGGI, BE>| {
        (
            key.dist,
            key.data
                .iter()
                .map(|element| (element.ggsw_layout(), BE::to_host_bytes(element.data().data())))
                .collect::<Vec<_>>(),
            key.x_pow_a.as_ref().map(|table| {
                table
                    .iter()
                    .map(|element| BE::to_host_bytes(element.data()))
                    .collect::<Vec<_>>()
            }),
        )
    };
    let before = snapshot(prepared);
    let short = BlindRotationKeyLayout {
        n_lwe: (layout.n_lwe.as_usize() - 1).into(),
        ..*layout
    };
    let mut invalid = key(module, &short, Distribution::BinaryBlock(1));
    let mut reject = |key: &BlindRotationKey<BE::OwnedBuf, CGGI, i64>, message| {
        assert_refuses_before_scratch::<BE>(module.blind_rotation_key_prepare_tmp_bytes(layout), message, |scratch| {
            module.blind_rotation_key_prepare(prepared, key, scratch)
        });
        assert_eq!(before, snapshot(prepared), "failed preparation changed the destination");
    };
    reject(&invalid, "blind-rotation key dimensions differ");
    let mut last = layout.ggsw_layout();
    last.k_aux = (last.k_aux.as_usize() + 1).into();
    invalid.keys.push(fixture_ggsw(module, &last, 44));
    reject(&invalid, "blind-rotation key layout or module degree mismatch");
}

/// The byte query counts the allocated GGSWs, and both forms refuse a key of
/// another degree than the module's.
fn check_prepared_allocation<BE: ParityBackend>(
    module: &Module<BE>,
    layout: &BlindRotationKeyLayout,
    key: &BlindRotationKeyPrepared<BE::OwnedBuf, CGGI, BE>,
) where
    Module<BE>: BlindRotationKeyPreparedFactory<CGGI, BE> + GGSWPreparedFactory<BE>,
{
    let bytes: usize = key.data.iter().map(|ggsw| BE::len_bytes(ggsw.data().data())).sum();
    assert_eq!(module.blind_rotation_key_prepared_bytes_of_from_infos(layout), bytes);
    let foreign = BlindRotationKeyLayout {
        n_glwe: (module.n() / 2).into(),
        ..*layout
    };
    assert_panics_with(
        "blind_rotation_key_prepared_alloc_from_infos: key degree differs from the module degree",
        || module.blind_rotation_key_prepared_alloc_from_infos(&foreign),
    );
    assert_panics_with(
        "blind_rotation_key_prepared_bytes_of_from_infos: key degree differs from the module degree",
        || module.blind_rotation_key_prepared_bytes_of_from_infos(&foreign),
    );
}

fn output_fixture<BE: ParityBackend>(
    module: &Module<BE>,
    allocation: &GLWELayout,
    precision: TorusPrecision,
) -> GLWE<BE::OwnedBuf, i64> {
    let mut output = fixture_glwe(module, allocation, 88);
    output.set_k(precision);
    let mut host = output.to_host_owned::<BE>();
    super::canonicalize(&mut host);
    host.transfer_into(&mut output);
    output
}

/// Exact coefficient, metadata, and scratch parity for standard, block, and
/// extended CGGI, including both rotation directions, spare output capacity,
/// and key preparation reuse.
pub fn test_blind_rotation_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: ParityBackend,
    BT: ParityBackend,
    Module<BT>: BlindRotationExecute<CGGI, BT>
        + BlindRotationKeyPreparedFactory<CGGI, BT>
        + GGSWPreparedFactory<BT>
        + BlindRotationModSwitch<BT>,
    Module<BR>: BlindRotationExecute<CGGI, BR>
        + BlindRotationKeyPreparedFactory<CGGI, BR>
        + GGSWPreparedFactory<BR>
        + BlindRotationModSwitch<BR>,
{
    assert_eq!(module_ref.n(), module_test.n());
    let host = Module::<HostBytesBackend>::new(module_ref.n() as u64);
    for rank in [1usize, 2] {
        let output_layout = GLWELayout {
            n: module_ref.n().into(),
            base2k: 12usize.into(),
            k: 24usize.into(),
            rank: rank.into(),
        };
        let key_layout = BlindRotationKeyLayout {
            n_glwe: module_ref.n().into(),
            n_lwe: 4usize.into(),
            base2k: 12usize.into(),
            dnum: 2usize.into(),
            k_aux: 12usize.into(),
            rank: rank.into(),
        };
        let lwe_layout = LWELayout {
            n: 4usize.into(),
            base2k: 4usize.into(),
            k: 16usize.into(),
        };
        let mut lwe_host = host.lwe_alloc_from_infos(&lwe_layout);
        super::fill_digits(lwe_host.mask_mut().raw_mut(), 4, &mut module_ref.source([77; 32]));
        let mut lwe_r = module_ref.lwe_alloc_from_infos(&lwe_layout);
        lwe_host.transfer_into(&mut lwe_r);
        let mut lwe_t = module_test.lwe_alloc_from_infos(&lwe_layout);
        lwe_host.transfer_into(&mut lwe_t);
        let mut prepared_r = module_ref.blind_rotation_key_prepared_alloc_from_infos(&key_layout);
        let mut prepared_t = module_test.blind_rotation_key_prepared_alloc_from_infos(&key_layout);
        check_prepared_allocation(module_ref, &key_layout, &prepared_r);
        check_prepared_allocation(module_test, &key_layout, &prepared_t);
        // Block first, then standard exercises clearing stale monomial tables.
        for (distribution, extension) in [
            (Distribution::BinaryBlock(2), 1usize),
            (Distribution::BinaryBlock(4), 2),
            (Distribution::BinaryBlock(2), 4),
            (Distribution::BinaryBlock(1), 2),
            (Distribution::BinaryFixed(2), 1),
            (Distribution::BinaryProb(0.5), 1),
            (Distribution::ZERO, 1),
        ] {
            let key_r = key(module_ref, &key_layout, distribution);
            let key_t = key(module_test, &key_layout, distribution);
            with_scratch::<BR, _>(module_ref.blind_rotation_key_prepare_tmp_bytes(&key_layout), |s| {
                module_ref.blind_rotation_key_prepare(&mut prepared_r, &key_r, s)
            });
            with_scratch::<BT, _>(module_test.blind_rotation_key_prepare_tmp_bytes(&key_layout), |s| {
                module_test.blind_rotation_key_prepare(&mut prepared_t, &key_t, s)
            });
            assert_eq!(prepared_r.dist, prepared_t.dist);
            assert_eq!(prepared_r.x_pow_a.is_some(), prepared_t.x_pow_a.is_some());
            for direction in [LookUpTableRotationDirection::Left, LookUpTableRotationDirection::Right] {
                // Distinct source/destination capacities exercise both copy directions.
                // A copy override may need more scratch for either compact or spare storage.
                for (precision, capacity) in [(24usize, 24usize), (24, 60), (60, 84)] {
                    let logical_layout = GLWELayout {
                        k: precision.into(),
                        ..output_layout
                    };
                    let allocation = GLWELayout {
                        k: capacity.into(),
                        ..logical_layout
                    };
                    let lut_r = lut(module_ref, &logical_layout, extension, direction);
                    let lut_t = lut(module_test, &logical_layout, extension, direction);
                    let mut switched_r = vec![0; 5];
                    let mut switched_t = vec![0; 5];
                    module_ref.blind_rotation_mod_switch(2 * module_ref.n() * extension, direction, &mut switched_r, &lwe_r);
                    module_test.blind_rotation_mod_switch(2 * module_test.n() * extension, direction, &mut switched_t, &lwe_t);
                    assert_eq!(switched_r, switched_t, "modulus-switch parity");
                    let mut output_r = output_fixture(module_ref, &allocation, logical_layout.k);
                    let mut output_t = output_fixture(module_test, &allocation, logical_layout.k);
                    with_scratch::<BR, _>(
                        module_ref.blind_rotation_execute_tmp_bytes(key_r.block_size(), extension, &output_r, &key_layout),
                        |s| module_ref.blind_rotation_execute(&mut output_r, &lwe_r, &lut_r, &prepared_r, s),
                    );
                    with_scratch::<BT, _>(
                        module_test.blind_rotation_execute_tmp_bytes(key_t.block_size(), extension, &output_t, &key_layout),
                        |s| module_test.blind_rotation_execute(&mut output_t, &lwe_t, &lut_t, &prepared_t, s),
                    );
                    let want = snapshot_glwe::<BR, _>(&output_r);
                    super::assert_untagged("blind rotation", [&want]);
                    assert_eq!(want, snapshot_glwe::<BT, _>(&output_t), "blind-rotation parity");
                }
            }
            if distribution == Distribution::BinaryBlock(2) && extension == 1 {
                let table = lut(module_test, &output_layout, extension, LookUpTableRotationDirection::Right);
                let mut out = output_fixture(module_test, &output_layout, output_layout.k);
                let before = snapshot_glwe::<BT, _>(&out);
                prepared_t.x_pow_a.as_mut().unwrap().pop();
                for message in ["incomplete monomial table", "x_pow_a has not been initialized"] {
                    let bytes = module_test.blind_rotation_execute_tmp_bytes(2, 1, &out, &key_layout);
                    assert_refuses_before_scratch::<BT>(bytes, message, |s| {
                        module_test.blind_rotation_execute(&mut out, &lwe_t, &table, &prepared_t, s)
                    });
                    assert_eq!(snapshot_glwe::<BT, _>(&out), before);
                    prepared_t.set_monomials(None);
                }
            }
        }
        reject_mismatched_preparation(module_ref, &mut prepared_r, &key_layout);
        reject_mismatched_preparation(module_test, &mut prepared_t, &key_layout);
    }
}

/// Bytes of the backend buffer of a compressed GGSW, read through its row views.
fn compressed_ggsw_bytes<BE: ParityBackend>(ggsw: &GGSWCompressed<BE::OwnedBuf, i64>) -> usize {
    let view = poulpy_core::layouts::compressed::GGSWCompressedToBackendRef::<BE>::to_backend_ref(ggsw);
    let mut bytes = 0;
    for row in 0..view.dnum().as_usize() {
        for col in 0..=view.rank().as_usize() {
            bytes += BE::len_bytes_ref(view.at_view(row, col).data().data());
        }
    }
    bytes
}

/// Checks key encryption and decompression against their independently callable
/// compositions on the same backend, from the same seeds.
pub fn test_blind_rotation_key_lifecycle<BE>(module: &Module<BE>)
where
    BE: ParityBackend + BlindRotationDeclare,
    Module<BE>: VecZnxSwitchRing<BE>
        + BlindRotationKeyEncryptSk<CGGI, BE>
        + BlindRotationKeyCompressedEncryptSk<CGGI, BE>
        + BlindRotationKeyCompressedFactory<CGGI, BE>
        + BlindRotationKeyDecompress<CGGI, BE>
        + GGSWEncryptSk<BE>
        + GGSWCompressedEncryptSk<BE>
        + GLWESecretPreparedFactory<BE>
        + GGSWDecompress<BE>,
{
    let host = Module::<HostBytesBackend>::new(module.n() as u64);
    let layout = BlindRotationKeyLayout {
        n_glwe: module.n().into(),
        n_lwe: 4usize.into(),
        base2k: 12usize.into(),
        dnum: 2usize.into(),
        k_aux: 12usize.into(),
        rank: 1usize.into(),
    };

    let mut secret_host = host.glwe_secret_alloc_from_infos(&layout);
    for (i, word) in secret_host.data_mut().at_mut(0, 0).iter_mut().enumerate() {
        *word = (i % 3) as i64 - 1;
    }
    *secret_host.dist_mut() = Distribution::TernaryProb(0.5);
    let mut secret = module.glwe_secret_alloc_from_infos(&layout);
    secret_host.transfer_into(&mut secret);
    let mut secret_prepared = module.glwe_secret_prepared_alloc_from_infos(&layout);
    module.glwe_secret_prepare(&mut secret_prepared, &secret);
    for distribution in [
        Distribution::BinaryBlock(2),
        Distribution::BinaryFixed(2),
        Distribution::BinaryProb(0.5),
        Distribution::ZERO,
    ] {
        let mut lwe_secret_host = host.lwe_secret_alloc(4usize.into());
        lwe_secret_host
            .data_mut()
            .at_mut(0, 0)
            .copy_from_slice(if matches!(distribution, Distribution::ZERO) {
                &[0, 0, 0, 0]
            } else {
                &[0, 1, 1, 0]
            });
        *lwe_secret_host.dist_mut() = distribution;
        let mut lwe_secret = module.lwe_secret_alloc(4usize.into());
        lwe_secret_host.transfer_into(&mut lwe_secret);
        let mut expected = BlindRotationKey::<BE::OwnedBuf, CGGI, i64>::alloc(module, &layout);
        let mut actual = BlindRotationKey::<BE::OwnedBuf, CGGI, i64>::alloc(module, &layout);
        poulpy_core::test_suite::assert_wipes_scratch::<BE>(
            BlindRotationKeyEncryptSkReference::<CGGI, BE>::blind_rotation_key_encrypt_sk_tmp_bytes_reference(module, &layout),
            |s| {
                module.blind_rotation_key_encrypt_sk_reference(
                    &mut expected,
                    &lwe_secret,
                    &secret_prepared,
                    &mut module.source([21; 32]),
                    &mut module.source([22; 32]),
                    s,
                );
            },
        );
        with_scratch::<BE, _>(module.blind_rotation_key_encrypt_sk_tmp_bytes(&layout), |s| {
            module.blind_rotation_key_encrypt_sk(
                &mut actual,
                &lwe_secret,
                &secret_prepared,
                &mut module.source([21; 32]),
                &mut module.source([22; 32]),
                s,
            );
        });
        assert_eq!(actual.dist, expected.dist);
        for (a, b) in actual.keys.iter().zip(&expected.keys) {
            assert_eq!(
                super::snapshot_ggsw::<BE, _>(a),
                super::snapshot_ggsw::<BE, _>(b),
                "key encryption parity"
            );
        }
        let mut compressed_expected = module.blind_rotation_key_compressed_alloc_from_infos(&layout);
        let mut compressed_actual = BlindRotationKeyCompressed::<poulpy_hal::AlignedBuf, CGGI, i64>::alloc(module, &layout);
        let ggsw_bytes = module.ggsw_compressed_bytes_of_from_infos(&layout);
        for ggsw in &compressed_actual.keys {
            assert_eq!(compressed_ggsw_bytes::<BE>(ggsw), ggsw_bytes);
        }
        assert_eq!(
            module.blind_rotation_key_compressed_bytes_of_from_infos(&layout),
            layout.n_lwe.as_usize() * ggsw_bytes
        );
        poulpy_core::test_suite::assert_wipes_scratch::<BE>(
            BlindRotationKeyCompressedEncryptSkReference::<CGGI, BE>::blind_rotation_key_compressed_encrypt_sk_tmp_bytes_reference(
                module, &layout,
            ),
            |s| {
                module.blind_rotation_key_compressed_encrypt_sk_reference(
                    &mut compressed_expected,
                    &lwe_secret,
                    &secret_prepared,
                    [33; 32].into(),
                    &mut module.source([34; 32]),
                    s,
                );
            },
        );
        with_scratch::<BE, _>(module.blind_rotation_key_compressed_encrypt_sk_tmp_bytes(&layout), |s| {
            module.blind_rotation_key_compressed_encrypt_sk(
                &mut compressed_actual,
                &lwe_secret,
                &secret_prepared,
                [33; 32].into(),
                &mut module.source([34; 32]),
                s,
            );
        });
        assert_eq!(compressed_actual.dist, compressed_expected.dist);
        // Decompression checks every body limb and recreated mask rather than
        // requiring the prepared representation to be shared across backends.
        with_scratch::<BE, _>(
            BlindRotationKeyDecompressReference::<CGGI, BE>::blind_rotation_key_decompress_tmp_bytes_reference(module, &layout),
            |s| module.blind_rotation_key_decompress_reference(&mut expected, &compressed_expected, s),
        );
        with_scratch::<BE, _>(module.blind_rotation_key_decompress_tmp_bytes(&layout), |s| {
            module.blind_rotation_key_decompress(&mut actual, &compressed_actual, s)
        });
        assert_eq!(actual.dist, expected.dist);
        for (a, b) in actual.keys.iter().zip(&expected.keys) {
            assert_eq!(
                super::snapshot_ggsw::<BE, _>(a),
                super::snapshot_ggsw::<BE, _>(b),
                "compressed key/decompression parity"
            );
        }
    }
    let foreign = BlindRotationKeyLayout {
        n_glwe: (module.n() / 2).into(),
        ..layout
    };
    assert_panics_with(
        "blind_rotation_key_compressed_alloc_from_infos: key degree differs from the module degree",
        || module.blind_rotation_key_compressed_alloc_from_infos(&foreign),
    );
    assert_panics_with(
        "blind_rotation_key_compressed_bytes_of_from_infos: key degree differs from the module degree",
        || module.blind_rotation_key_compressed_bytes_of_from_infos(&foreign),
    );
}
