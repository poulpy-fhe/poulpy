//! The upstream `poulpy-bin-fhe` suites, with `NTT4x30Portable` as the comparison backend.

poulpy_bin_fhe::bin_fhe_parity_test_suite!(mod parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::tests::Gpu);
poulpy_bin_fhe::bin_fhe_reference_test_suite!(mod reference, backend = crate::tests::Gpu);

use poulpy_bench::schemes::bdd::{Gadget, Gadgets};
use poulpy_bin_fhe::{
    api::{BDDKeyEncryptSk, FheUintPrepare, FheUintPreparedEncryptSk},
    bdd_arithmetic::{
        BDDKey, BDDKeyPreparedFactory, FheUint, FheUintPrepared, FheUintPreparedFactory, GetGGSWBit, UnsignedInteger,
    },
    blind_rotation::{BlindRotationKey, BlindRotationKeyLayout, CGGI},
    reference::bdd::FheUintPrepareReference,
};
use poulpy_core::{
    Distribution,
    api::{GLWESecretPreparedFactory, GLWESecretSampling, LWESecretSampling},
    layouts::{GLWEAlloc, GLWESecretAlloc, LWESecretAlloc, SetK},
    test_suite::assert_refuses_before_scratch,
};
use poulpy_hal::{
    api::{ModuleSynchronize, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, DataView, Module, ScratchOwned},
};

type Gpu = crate::tests::Gpu;
type Buf = <Gpu as Backend>::OwnedBuf;
type Rotation = poulpy_bench::schemes::bdd::Rotation<Gpu>;
type Preparation<T> = poulpy_bench::schemes::bdd::Preparation<T, Gpu>;

/// The output of the backend and of the reference body on the same operands.
fn outputs(rotation: &Rotation) -> [Vec<u8>; 2] {
    [false, true].map(|reference| {
        let mut res = rotation.module.glwe_alloc_from_infos(&rotation.output);
        let mut scratch = rotation.scratch(reference, &res);
        rotation.execute(reference, &mut res, &mut scratch.borrow());
        Gpu::to_host_bytes(res.data().data())
    })
}
fn layout(n: usize, n_lwe: usize, base2k: usize, dnum: usize, k_aux: usize, rank: usize) -> BlindRotationKeyLayout {
    BlindRotationKeyLayout {
        n_glwe: n.into(),
        n_lwe: n_lwe.into(),
        base2k: base2k.into(),
        dnum: dnum.into(),
        k_aux: k_aux.into(),
        rank: rank.into(),
    }
}

/// The launches of the block product of a rotation.
fn block_products(rotation: &Rotation) -> u64 {
    crate::reset_launch_counters();
    let [fused, reference] = outputs(rotation);
    assert_eq!(fused, reference, "blind rotation differs from its reference");
    crate::launch_breakdown()
        .iter()
        .find(|kernel| kernel.label == crate::runtime::Label::VmpBlockProduct.name())
        .map_or(0, |kernel| kernel.launches)
}

/// The fused rotation against the reference body: blocks within a launch and past it, results of one run of limbs and of
/// several, accumulators of fewer limbs than the keys have rows and of more, and transforms of one launch and of two.
#[test]
fn blind_rotation_matches_reference() {
    for (n, block, dnum, k_aux, rank, k, launches) in [
        (64, 7, 3, 17, 1, 34, 1),
        (64, 8, 2, 17, 1, 34, 1),
        (64, 9, 2, 17, 1, 34, 2),
        (64, 2, 2, 17, 1, 51, 1),
        (64, 7, 3, 17, 2, 45, 2),
        (64, 17, 4, 34, 3, 60, 9),
        (4096, 7, 3, 17, 1, 34, 1),
    ] {
        let layout = layout(n, 2 * block, 17, dnum, k_aux, rank);
        let rotation = Rotation::new(layout, Distribution::BinaryBlock(block), 1, k);
        assert_eq!(
            block_products(&rotation),
            2 * launches,
            "launches at n={n} block={block} rank={rank}"
        );
    }
}

#[test]
fn blind_rotation_refuses_short_fused_scratch_before_writing() {
    let rotation = Rotation::new(layout(64, 14, 17, 3, 17, 1), Distribution::BinaryBlock(7), 1, 34);
    let mut res = rotation.module.glwe_alloc_from_infos(&rotation.output);
    let mut exact = rotation.scratch(false, &res);
    let bytes = exact.borrow().available();
    assert!(bytes < rotation.scratch(true, &res).borrow().available());
    let before = Gpu::to_host_bytes(res.data().data());
    assert_refuses_before_scratch::<Gpu>(bytes - 1, "insufficient scratch", |s| rotation.execute(false, &mut res, s));
    assert_eq!(before, Gpu::to_host_bytes(res.data().data()));
    rotation.execute(false, &mut res, &mut exact.borrow());
    assert_ne!(before, Gpu::to_host_bytes(res.data().data()));
}

/// The rotations left to the reference: an extended table, blocks of one coefficient and a key without blocks.
#[test]
fn blind_rotation_falls_back() {
    for (distribution, extension) in [
        (Distribution::BinaryBlock(4), 2),
        (Distribution::BinaryBlock(1), 1),
        (Distribution::BinaryProb(0.5), 1),
    ] {
        let rotation = Rotation::new(layout(64, 8, 17, 3, 17, 1), distribution, extension, 34);
        assert_eq!(block_products(&rotation), 0, "{distribution:?} extended by {extension}");
    }
}

#[test]
fn blind_rotation_zero_rows_matches_reference() {
    let rotation = Rotation::new(layout(64, 6, 17, 0, 17, 1), Distribution::BinaryBlock(3), 1, 17);
    let [got, expected] = outputs(&rotation);
    assert!(got == expected, "zero-row blind rotation differs from its reference");
}

/// An output narrowed to no precision keeps its limbs, as with the reference body.
#[test]
fn blind_rotation_without_precision() {
    let rotation = Rotation::new(layout(64, 14, 17, 3, 17, 1), Distribution::BinaryBlock(7), 1, 34);
    let [fused, reference] = [false, true].map(|reference| {
        let mut res = rotation.module.glwe_alloc_from_infos(&rotation.output);
        rotation.execute(false, &mut res, &mut rotation.scratch(false, &rotation.output).borrow());
        res.set_k(0usize.into());
        let mut scratch = rotation.scratch(reference, &res);
        rotation.execute(reference, &mut res, &mut scratch.borrow());
        Gpu::to_host_bytes(res.data().data())
    });
    assert_eq!(fused, reference);
}

/// The words of every prepared bit, from the backend or from the reference body on the same operands.
fn prepared_bits<T: UnsignedInteger>(
    prep: &Preparation<T>,
    reference: bool,
    start: usize,
    count: usize,
    threads: usize,
) -> Vec<Vec<u8>> {
    let mut res: FheUintPrepared<Buf, T, Gpu> = prep.module.fhe_uint_prepared_alloc_from_infos(&prep.output);
    let (module, input, key, mut scratch) = (&prep.module, &prep.input, &prep.key, prep.scratch(reference));
    let scratch = &mut scratch.borrow();
    if reference {
        module.fhe_uint_prepare_custom_multi_thread_reference(threads, &mut res, input, start, count, key, scratch);
    } else {
        module.fhe_uint_prepare_custom_multi_thread(threads, &mut res, input, start, count, key, scratch);
    }
    (0..T::BITS as usize)
        .map(|bit| Gpu::to_host_bytes(GetGGSWBit::<Gpu>::get_bit(&res, bit).data().data()))
        .collect()
}

/// Compares the bits `start..start + count` with the reference body, and returns the launches of the block
/// product, and of the batch product of the steps after the rotations.
fn check<T: UnsignedInteger>(prep: &Preparation<T>, start: usize, count: usize, threads: usize) -> (u64, u64) {
    crate::reset_launch_counters();
    let bits = prepared_bits(prep, false, start, count, threads);
    let breakdown = crate::launch_breakdown();
    let launches = |label: crate::runtime::Label| {
        breakdown
            .iter()
            .find(|kernel| kernel.label == label.name())
            .map_or(0, |kernel| kernel.launches)
    };
    let launches = (
        launches(crate::runtime::Label::VmpBlockProduct),
        launches(crate::runtime::Label::VmpBatchProduct),
    );
    let expected = prepared_bits(prep, true, start, count, threads);
    for (bit, (got, want)) in bits.iter().zip(&expected).enumerate() {
        assert!(
            got == want,
            "bit {bit} of {start}..{} differs from its reference",
            start + count
        );
    }
    if count > 1 {
        assert_ne!(bits[start], bits[start + 1], "the bits do not tell their rotations apart");
    }
    launches
}

/// The rotations of an integer against the reference body, which rotates bit after bit: batches of one bit, of part of a
/// batch, of a whole one and of several, both ranks of the switched integer, and every thread count in the same launches.
#[test]
fn fhe_uint_prepare_matches_reference() {
    // Two blocks: two products per batch, and twice as many past eight result limbs.
    let byte = Preparation::<u8>::new(64, 6, 3, 1, false);
    for (start, count, threads, launches) in [(0, 8, 1, 2), (0, 8, 4, 2), (3, 1, 1, 2), (2, 5, 2, 2), (4, 0, 1, 0)] {
        let (blocks, batches) = check(&byte, start, count, threads);
        assert_eq!(blocks, launches, "bits {start}+{count}");
        assert_eq!(batches > 0, count > 0, "bits {start}+{count}");
    }
    let switched = Preparation::<u8>::new(64, 6, 3, 2, true);
    assert_eq!(check(&switched, 0, 8, 1).0, 4);
    let word = Preparation::<u64>::new(64, 4, 2, 1, true);
    assert_eq!(check(&word, 0, 64, 1).0, 4);
    assert_eq!(check(&word, 5, 33, 1).0, 4);
}

#[test]
fn fhe_uint_prepare_refuses_incomplete_key_before_clearing_bits() {
    let mut byte = Preparation::<u8>::new(64, 6, 3, 1, false);
    let module = &byte.module;
    let mut res: FheUintPrepared<Buf, u8, Gpu> = module.fhe_uint_prepared_alloc_from_infos(&byte.output);
    let mut scratch = byte.scratch(false);
    module.fhe_uint_prepare(&mut res, &byte.input, &byte.key, &mut scratch.borrow());
    let snapshot = |word: &FheUintPrepared<Buf, u8, Gpu>| {
        std::array::from_fn::<_, 8, _>(|i| Gpu::to_host_bytes(GetGGSWBit::<Gpu>::get_bit(word, i).data().data()))
    };
    let before = snapshot(&res);
    assert!(before[0].iter().any(|&b| b != 0));
    byte.key
        .parts_mut()
        .0
        .blind_rotation_key_mut()
        .set_monomials(Some(Vec::new()));
    assert_refuses_before_scratch::<Gpu>(scratch.borrow().available(), "incomplete monomial table", |s| {
        module.fhe_uint_prepare_custom_multi_thread(1, &mut res, &byte.input, 1, 1, &byte.key, s);
    });
    assert!(snapshot(&res) == before);
}

#[test]
fn fhe_uint_prepare_extended_scratch_bound() {
    let byte = Preparation::<u8>::new(64, 6, 3, 1, false);
    let module = &byte.module;
    let size = module.fhe_uint_prepare_tmp_bytes(3, 2, &byte.output, &byte.input, &byte.layout);
    let mut scratch = ScratchOwned::<Gpu>::alloc(size);
    let mut res: FheUintPrepared<Buf, u8, Gpu> = module.fhe_uint_prepared_alloc_from_infos(&byte.output);
    module.fhe_uint_prepare(&mut res, &byte.input, &byte.key, &mut scratch.borrow());
    let expected = prepared_bits(&byte, true, 0, 8, 1);
    for (bit, want) in expected.iter().enumerate() {
        let got = Gpu::to_host_bytes(GetGGSWBit::<Gpu>::get_bit(&res, bit).data().data());
        assert!(&got == want, "bit {bit} differs from its reference");
    }
}

/// Every key and the outputs at a radix of their own, the last limb of the outputs partial: the steps after the rotations
/// change radix and precision as the reference body.
#[test]
fn fhe_uint_prepare_changes_radix() {
    let gadget = |base2k, dnum| Gadget {
        base2k,
        k_digit: base2k,
        dnum,
    };
    let (atk, tsk) = (gadget(13, 5), gadget(11, 5));
    for (atk, tsk, res, k_aux) in [
        (atk, tsk, gadget(15, 2), 22),
        (tsk, atk, gadget(12, 3), 16),
        (atk, gadget(15, 4), gadget(15, 2), 20),
    ] {
        for (rank, bridge) in [(1, false), (2, true)] {
            let gadgets = Gadgets { atk, tsk, res, k_aux };
            let byte = Preparation::<u8>::with_gadgets(64, 6, 3, rank, bridge, gadgets);
            assert!(check(&byte, 0, 8, 1).1 > 0);
        }
    }
}

/// A key of one coefficient per block, and digits of several limbs, prepare through the reference body.
#[test]
fn fhe_uint_prepare_falls_back() {
    let single = Preparation::<u8>::new(64, 4, 1, 1, false);
    assert_eq!(check(&single, 0, 8, 1), (0, 0));
    let two_limbs = Gadget {
        base2k: 17,
        k_digit: 34,
        dnum: 2,
    };
    let gadgets = Gadgets::default();
    for gadgets in [
        Gadgets {
            atk: two_limbs,
            ..gadgets
        },
        Gadgets {
            tsk: two_limbs,
            ..gadgets
        },
    ] {
        let wide = Preparation::<u8>::with_gadgets(64, 6, 3, 1, false, gadgets);
        assert_eq!(check(&wide, 0, 8, 1).1, 0);
    }
}

/// The keys of the BDD example, encrypted and prepared: the launches and the time of each.
#[test]
#[ignore = "measurement: run in release, alone"]
fn bdd_keys_launches() {
    let layout = Preparation::<u32>::new(1024, 567, 7, 1, true).layout;
    let module = Module::<Gpu>::new(1024);
    let mut source = module.source([5; 32]);
    let mut sk = module.glwe_secret_alloc(layout.cbt_layout.brk_layout.rank);
    module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source);
    let mut sk_lwe = module.lwe_secret_alloc(layout.cbt_layout.brk_layout.n_lwe);
    module.lwe_secret_fill_binary_block(&mut sk_lwe, 7, &mut source);
    let mut raw: BDDKey<Buf, CGGI, i64> = BDDKey::alloc_from_infos(&module, &layout);
    let mut key = module.bdd_key_prepared_alloc_from_infos(&layout);
    let [encrypt, prepare] = [
        module.bdd_key_encrypt_sk_tmp_bytes(&layout),
        module.bdd_key_prepare_tmp_bytes(&layout),
    ];
    let mut scratch = ScratchOwned::<Gpu>::alloc(encrypt.max(prepare));
    for prepared in [false, true] {
        let mut run = || {
            if prepared {
                module.bdd_key_prepare(&mut key, &raw, &mut scratch.borrow());
            } else {
                let (mut xe, mut xa) = (module.source([6; 32]), module.source([7; 32]));
                module.bdd_key_encrypt_sk(&mut raw, &sk_lwe, &sk, &mut xe, &mut xa, &mut scratch.borrow());
            }
            module.synchronize();
        };
        run();
        crate::reset_launch_counters();
        run();
        let (counters, breakdown) = (crate::launch_counters(), crate::launch_breakdown());
        let mut times: Vec<f64> = (0..5)
            .map(|_| {
                let start = std::time::Instant::now();
                run();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "KEYS prepared={prepared} launches={} MB={:.1} min={:.2} median={:.2} ms scratch={} bytes",
            counters.launches,
            counters.bytes as f64 / 1e6,
            times[0],
            times[times.len() / 2],
            if prepared { prepare } else { encrypt },
        );
        for kernel in breakdown {
            println!("  {} {} {:.1} MB", kernel.label, kernel.launches, kernel.bytes as f64 / 1e6);
        }
    }
}

/// The binary-FHE client runs on the device. The host uploads one polynomial to prepare the keys, the encoded word or
/// each of its bits, and reads the decrypted plaintext.
#[test]
fn client_stays_on_the_device() {
    use super::host_events;

    let Preparation {
        module,
        layout,
        input,
        output,
        ..
    } = Preparation::<u32>::new(256, 77, 7, 2, true);
    let mut keys = None;
    let events = host_events(|| keys = Some(Preparation::<u32>::keys(&module, &layout, 7)));
    // The base of the LWE secret, and the seeds of the three batches of the blind-rotation key.
    assert_eq!(events, (0, 4, 0), "keys");
    let (secret, key) = keys.unwrap();
    let mut sk = module.glwe_secret_prepared_alloc_from_infos(&secret);
    module.glwe_secret_prepare(&mut sk, &secret);
    let (mut xe, mut xa) = (module.source([8; 32]), module.source([9; 32]));
    let word = 0x9e37_79b9u32;

    let mut packed: FheUint<Buf, u32, i64> = FheUint::alloc_from_infos(&module, &input);
    let mut bits: FheUintPrepared<Buf, u32, Gpu> = module.fhe_uint_prepared_alloc_from_infos(&output);
    let mut scratch = ScratchOwned::<Gpu>::alloc(
        packed
            .encrypt_sk_tmp_bytes::<_, Gpu>(&module)
            .max(packed.decrypt_tmp_bytes::<_, Gpu>(&module))
            .max(FheUintPreparedEncryptSk::<u32, Gpu>::fhe_uint_prepared_encrypt_sk_tmp_bytes(
                &module, &output,
            )),
    );
    poulpy_core::test_suite::assert_wipes_scratch::<Gpu>(packed.encrypt_sk_tmp_bytes(&module), |work| {
        let events = host_events(|| packed.encrypt_sk(&module, word, &sk, &mut xe, &mut xa, work));
        assert_eq!(events, (0, 1, 0), "encryption");
    });
    let mut got = 0;
    poulpy_core::test_suite::assert_wipes_scratch::<Gpu>(packed.decrypt_tmp_bytes(&module), |work| {
        let events = host_events(|| got = packed.decrypt(&module, &sk, work));
        assert_eq!((events, got), ((1, 0, 0), word), "decryption");
    });

    let events =
        host_events(|| module.fhe_uint_prepared_encrypt_sk(&mut bits, word, &sk, &mut xe, &mut xa, &mut scratch.borrow()));
    assert_eq!(events, (0, 32, 0), "encryption of the prepared bits");
    got = 0;
    // Packing reuses the public unit from preparation. Only the decrypted word is downloaded.
    poulpy_core::test_suite::assert_wipes_scratch::<Gpu>(bits.decrypt_tmp_bytes(&module, &key), |work| {
        let events = host_events(|| got = bits.decrypt(&module, &sk, &key, work));
        assert_eq!((events, got), ((1, 0, 0), word), "decryption of the prepared bits");
    });
}

/// The blind-rotation key is that of `NTT4x30Portable`, limb for limb, with its noise estimates and its distribution. The
/// sources advance alike, and the scratch is left erased.
#[test]
fn blind_rotation_key_matches_portable() {
    use poulpy_bin_fhe::api::BlindRotationKeyEncryptSk;
    use poulpy_core::{layouts::LWEInfos, test_suite::assert_wipes_scratch};
    use poulpy_cpu_portable::NTT4x30Portable;

    // More coefficients than a batch, an incomplete last limb, one coefficient, noise wider than the last limb, and a batch
    // that the largest buffer of a browser does not hold whole.
    for infos in [
        layout(256, 35, 17, 3, 17, 1),
        layout(64, 33, 12, 2, 5, 2),
        layout(64, 1, 52, 1, 60, 3),
        layout(64, 3, 62, 2, 3, 1),
        layout(4096, 33, 17, 3, 17, 1),
    ] {
        macro_rules! key {
            ($backend:ty) => {{
                let module = Module::<$backend>::new(infos.n_glwe.as_usize() as u64);
                let mut secret = module.glwe_secret_alloc(infos.rank);
                module.glwe_secret_fill_ternary_prob(&mut secret, 0.5, &mut module.source([7; 32]));
                let mut sk = module.glwe_secret_prepared_alloc_from_infos(&secret);
                module.glwe_secret_prepare(&mut sk, &secret);
                let mut sk_lwe = module.lwe_secret_alloc(infos.n_lwe);
                module.lwe_secret_fill_binary_prob(&mut sk_lwe, 0.5, &mut module.source([6; 32]));
                let mut key = BlindRotationKey::<<$backend as Backend>::OwnedBuf, CGGI, i64>::alloc(&module, &infos);
                let (mut xe, mut xa) = (module.source([8; 32]), module.source([9; 32]));
                assert_wipes_scratch::<$backend>(module.blind_rotation_key_encrypt_sk_tmp_bytes(&infos), |scratch| {
                    module.blind_rotation_key_encrypt_sk(&mut key, &sk_lwe, &sk, &mut xe, &mut xa, scratch)
                });
                (
                    key.keys()
                        .iter()
                        .map(|key| (<$backend>::to_host_bytes(key.data().data()), key.noise()))
                        .collect::<Vec<_>>(),
                    key.distribution(),
                    [*xe.new_private_seed().as_bytes(), *xa.new_private_seed().as_bytes()],
                )
            }};
        }
        let (expected, got) = (key!(NTT4x30Portable), key!(Gpu));
        for (i, (expected, got)) in expected.0.iter().zip(&got.0).enumerate() {
            assert!(expected.0 == got.0, "{infos:?}: element {i} differs");
            assert!(
                got.1.is_some() && expected.1 == got.1,
                "{infos:?}: the noise of element {i} differs"
            );
        }
        assert_eq!(expected.0.len(), got.0.len());
        assert!(expected.1 == got.1, "{infos:?}: the distributions differ");
        assert!(expected.2 == got.2, "{infos:?}: the sources differ");
    }
}

/// A key without elements, a layout without rows and one past the module degree meet the outcome of `NTT4x30Portable`.
#[test]
fn blind_rotation_key_refusals_match_portable() {
    use poulpy_bin_fhe::api::BlindRotationKeyEncryptSk;
    use poulpy_cpu_portable::NTT4x30Portable;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    macro_rules! outcome {
        ($backend:ty, $degree:expr, $infos:expr) => {{
            let infos: BlindRotationKeyLayout = $infos;
            catch_unwind(AssertUnwindSafe(|| {
                let module = Module::<$backend>::new($degree);
                let mut scratch = ScratchOwned::<$backend>::alloc(module.blind_rotation_key_encrypt_sk_tmp_bytes(&infos));
                let mut secret = module.glwe_secret_alloc(infos.rank);
                module.glwe_secret_fill_ternary_prob(&mut secret, 0.5, &mut module.source([7; 32]));
                let mut sk = module.glwe_secret_prepared_alloc_from_infos(&secret);
                module.glwe_secret_prepare(&mut sk, &secret);
                let mut sk_lwe = module.lwe_secret_alloc(1usize.into());
                module.lwe_secret_fill_binary_prob(&mut sk_lwe, 0.5, &mut module.source([6; 32]));
                let mut key = BlindRotationKey::<<$backend as Backend>::OwnedBuf, CGGI, i64>::alloc(&module, &infos);
                let (mut xe, mut xa) = (module.source([8; 32]), module.source([9; 32]));
                module.blind_rotation_key_encrypt_sk(&mut key, &sk_lwe, &sk, &mut xe, &mut xa, &mut scratch.borrow());
            }))
            .map_err(|panic| match panic.downcast::<String>() {
                Ok(message) => *message,
                Err(panic) => panic.downcast_ref::<&str>().expect("a message").to_string(),
            })
        }};
    }
    for (degree, infos, refused) in [
        (64, layout(64, 0, 17, 3, 17, 1), true),
        (64, layout(64, 1, 17, 0, 17, 1), false),
        (64, layout(128, 1, 17, 3, 17, 1), true),
    ] {
        let (expected, got) = (outcome!(NTT4x30Portable, degree, infos), outcome!(Gpu, degree, infos));
        assert_eq!(expected.is_err(), refused, "{infos:?}");
        assert_eq!(expected, got, "{infos:?}");
    }
}

/// The encryption of a packed word and its decryption are those of `NTT4x30Portable`, limb for limb.
#[test]
fn client_matches_portable() {
    use poulpy_core::{
        GLWECopy,
        api::GLWEDecrypt,
        layouts::{GLWELayout, GLWEPlaintextAlloc},
    };
    use poulpy_cpu_portable::NTT4x30Portable;

    let input = GLWELayout {
        n: 256usize.into(),
        base2k: 17usize.into(),
        k: 34usize.into(),
        rank: 2usize.into(),
    };
    let word = 0x9e37_79b9u32;
    macro_rules! client {
        ($backend:ty) => {{
            let module = Module::<$backend>::new(256);
            let mut secret = module.glwe_secret_alloc(input.rank);
            module.glwe_secret_fill_ternary_prob(&mut secret, 0.5, &mut module.source([7; 32]));
            let mut sk = module.glwe_secret_prepared_alloc_from_infos(&secret);
            module.glwe_secret_prepare(&mut sk, &secret);
            let mut packed: FheUint<<$backend as Backend>::OwnedBuf, u32, i64> = FheUint::alloc_from_infos(&module, &input);
            let mut scratch = ScratchOwned::<$backend>::alloc(
                packed
                    .encrypt_sk_tmp_bytes::<_, $backend>(&module)
                    .max(packed.decrypt_tmp_bytes::<_, $backend>(&module))
                    .max(GLWEDecrypt::<$backend>::glwe_decrypt_tmp_bytes(&module, &packed))
                    .max(GLWECopy::<$backend>::glwe_copy_tmp_bytes(&module, &input, &packed)),
            );
            let (mut xe, mut xa) = (module.source([8; 32]), module.source([9; 32]));
            packed.encrypt_sk(&module, word, &sk, &mut xe, &mut xa, &mut scratch.borrow());
            let mut phase = module.glwe_plaintext_alloc_from_infos(&packed);
            module.glwe_decrypt(&packed, &mut phase, &sk, &mut scratch.borrow());
            let mut ciphertext = module.glwe_alloc_from_infos(&input);
            module.glwe_copy(&mut ciphertext, &packed, &mut scratch.borrow());
            (
                <$backend>::to_host_bytes(ciphertext.data().data()),
                <$backend>::to_host_bytes(phase.data().data()),
                packed.decrypt(&module, &sk, &mut scratch.borrow()),
            )
        }};
    }
    let (expected, got) = (client!(NTT4x30Portable), client!(Gpu));
    assert!(expected.0 == got.0, "the ciphertexts differ");
    assert!(expected.1 == got.1, "the phases differ");
    assert_eq!((expected.2, got.2), (word, word));
}
