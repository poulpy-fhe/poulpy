//! The upstream `poulpy-gbfv` suites, with `NTT4x30Portable` as the comparison and encryption
//! reference.

use dashu_int::{UBig, fast_div::ConstDivisor, ops::BitTest};
use poulpy_core::layouts::{GLWEToBackendMut, GLWEToBackendRef};
use poulpy_gbfv::layouts::{
    GBFVPlaintextAlloc, GBFVPlaintextOwned, GBFVResiduesAlloc, GBFVResiduesToBackendMut, GBFVResiduesToBackendRef,
};
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Module, ScratchOwned},
};

poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv, backend = crate::tests::Gpu, base2k_47);
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::tests::Gpu);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_encryption_parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::tests::Gpu);

/// The plaintext and the slots that `BE` computes under the modulus `q` and `roots`: those encoding the residues
/// `slots`, and those of the polynomial of digits `digits`. `observe` runs each of the two transforms.
fn transforms<BE: poulpy_gbfv::oep::GBFVEncodingImpl<ZnxWord = i64> + poulpy_hal::oep::HalModuleImpl>(
    q: &UBig,
    roots: &[UBig],
    base2k: usize,
    slots: &[u64],
    digits: &[i64],
    mut observe: impl FnMut(&mut dyn FnMut()),
) -> (Vec<i64>, Vec<u64>) {
    let n = 1usize << (roots.len() - 1);
    let limbs = slots.len() / n;
    let module = Module::<BE>::new(n.max(16) as u64);
    let plans = BE::gbfv_encoding_plans_create(&module, q, roots);
    let mut scratch = ScratchOwned::<BE>::alloc(BE::gbfv_encoding_with_plan_tmp_bytes(&module, n, &plans));
    let mut residues = module.gbfv_residues_alloc(n, limbs);
    let bytes = size_of_val(slots);
    BE::copy_host_to_view(
        &mut BE::region_mut(residues.data_mut(), 0, bytes),
        bytemuck::cast_slice(slots),
    );
    let k = base2k * digits.len() / n;
    let mut poly: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(n.into(), base2k.into(), k.into());
    let (mut encoded, mut decoded) = (vec![0i64; digits.len()], vec![0u64; slots.len()]);
    {
        let mut poly = GLWEToBackendMut::<BE>::to_backend_mut(&mut poly);
        observe(&mut || {
            BE::gbfv_encode_slots_with_plan(
                &module,
                &plans,
                &mut poly,
                &GBFVResiduesToBackendRef::<BE>::to_backend_ref(&residues),
                &mut scratch.borrow(),
            )
        });
        let data = poly.data_mut().data_mut();
        BE::copy_view_to_host(&BE::view_ref_mut(data), bytemuck::cast_slice_mut(&mut encoded));
        BE::copy_host_to_view(data, bytemuck::cast_slice(digits));
    }
    let poly = GLWEToBackendRef::<BE>::to_backend_ref(&poly);
    observe(&mut || {
        BE::gbfv_decode_slots_with_plan(
            &module,
            &plans,
            &mut GBFVResiduesToBackendMut::<BE>::to_backend_mut(&mut residues),
            &poly,
            &mut scratch.borrow(),
        )
    });
    BE::copy_view_to_host(&BE::region(residues.data(), 0, bytes), bytemuck::cast_slice_mut(&mut decoded));
    (encoded, decoded)
}

/// `p^e` and its roots of every degree to `2^log_n`, for `generator` of the units modulo the prime `p`.
fn prime_power(p: u64, generator: u64, e: usize, log_n: usize) -> (UBig, Vec<UBig>) {
    let q = UBig::from(p).pow(e);
    let ring = ConstDivisor::new(q.clone());
    let exponent = UBig::from(p).pow(e - 1) * UBig::from((p - 1) >> (log_n + 1));
    let root = ring.reduce(UBig::from(generator)).pow(&exponent);
    let roots = (0..=log_n)
        .map(|d| root.pow(&UBig::from(1u64 << (log_n - d))).residue())
        .collect();
    (q, roots)
}

/// Encoding and decoding return the words of the portable backend at every word count, for moduli that fill their
/// words or not and digits that are not canonical, without a host read, write or synchronization.
#[test]
fn encoding_stays_on_the_device() {
    // The Goldilocks prime fills its words at every power.
    let (small, full) = ((65537u64, 3u64), (0xffff_ffff_0000_0001u64, 7u64));
    for ((p, generator), e, log_n, base2k) in [
        (small, 1usize, 14usize, 47usize),
        (small, 3, 0, 17),
        (small, 3, 4, 65),
        (small, 5, 1, 50),
        (small, 9, 9, 47),
        (small, 13, 6, 62),
        (full, 1, 12, 47),
        (full, 2, 5, 13),
        (full, 3, 14, 47),
        (full, 4, 11, 52),
        (full, 4, 2, 1),
        (full, 4, 8, 63),
        (full, 4, 8, 64),
    ] {
        let (q, roots) = prime_power(p, generator, e, log_n);
        let (n, limbs, size) = (1usize << log_n, q.bit_len().div_ceil(64), (q.bit_len() + 2).div_ceil(base2k));
        let mut state = (e * 64 + log_n) as u64;
        let mut random = || {
            state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            state ^ (state >> 29)
        };
        let mut slots = Vec::with_capacity(n * limbs);
        for pos in 0..n {
            let words: Vec<u64> = (0..limbs).map(|_| random()).collect();
            let value = if pos % 7 == 0 {
                &q - UBig::ONE
            } else {
                UBig::from_words(&words) % &q
            };
            let start = slots.len();
            slots.extend_from_slice(value.as_words());
            slots.resize(start + limbs, 0);
        }
        let size = if base2k > 64 { size + 1 } else { size };
        let digits: Vec<i64> = (0..n * size)
            .map(|i| if i % 11 == 0 { i64::MIN } else { random() as i64 })
            .collect();
        let expected =
            transforms::<poulpy_cpu_portable::NTT4x30Portable>(&q, &roots, base2k, &slots, &digits, |transform| transform());
        let got = transforms::<crate::tests::Gpu>(&q, &roots, base2k, &slots, &digits, |transform| {
            let tracer = crate::runtime::Tracer::start(false);
            transform();
            let (trace, _) = tracer.finish();
            assert_eq!((trace.host.reads, trace.host.writes, trace.host.syncs), (0, 0, 0));
        });
        assert!(got.0 == expected.0, "digits differ: {p}^{e}, n={n}, base2k={base2k}");
        assert!(got.1 == expected.1, "slots differ: {p}^{e}, n={n}, base2k={base2k}");
    }
}

#[test]
fn wide_radix_balances_across_words() {
    let (q, roots) = prime_power(0xffff_ffff_0000_0001, 7, 2, 0);
    // 2^65 - 1 carries into the next digit. Positive 2^63 cannot fit in a signed word.
    let encode = |words: [u64; 2]| transforms::<crate::tests::Gpu>(&q, &roots, 65, &words, &[1, -1], |run| run());
    let expected = transforms::<poulpy_cpu_portable::NTT4x30Portable>(&q, &roots, 65, &[u64::MAX, 1], &[1, -1], |run| run());
    assert_eq!(encode([u64::MAX, 1]), expected);
    assert_eq!(expected, (vec![1, -1], vec![u64::MAX, 1]));
    assert!(std::panic::catch_unwind(|| encode([1 << 63, 0])).is_err());
}

/// The GBFV client runs on the device: the host uploads the slots to encrypt and reads the decrypted ones, and nothing
/// else once the plaintext modulus and the encoder are set up.
#[test]
fn client_stays_on_the_device() {
    use super::host_events;
    use dashu_int::IBig;
    use poulpy_core::{
        api::{GLWESecretPreparedFactory, GLWESecretSampling},
        layouts::{GLWELayout, GLWESecretAlloc, LWEInfos},
    };
    use poulpy_gbfv::{
        api::{GBFVDecryptOps, GBFVEncodingHostOps, GBFVEncryptOps, GBFVPlaintextModulusPreparedFactory},
        layouts::{
            GBFVBatchEncoder, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulus, GBFVPlaintextModulusPreparedLayout,
        },
    };
    type Gpu = crate::tests::Gpu;

    // `X^1024 - 2`, of characteristic `2^16 + 1`.
    let (n, terms, base2k, k) = (1usize << 14, 1024, 47usize, 188usize);
    let module = Module::<Gpu>::new(n as u64);
    let mut coeffs = vec![0i64; n];
    (coeffs[0], coeffs[terms]) = (-2, 1);
    let modulus = GBFVPlaintextModulus::new(&coeffs).unwrap();
    let encoder = GBFVBatchEncoder::<Gpu>::new(&module, &modulus, 1, 14).unwrap();
    let mut prepared = module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&GBFVPlaintextModulusPreparedLayout {
        n: n.into(),
        base2k: base2k.into(),
        k: k.into(),
        pt_k: base2k.into(),
        t_k: base2k.into(),
    });
    let layout = GLWELayout {
        n: n.into(),
        base2k: base2k.into(),
        k: k.into(),
        rank: 1usize.into(),
    };
    let mut pt: GBFVPlaintextOwned<Gpu> = module.gbfv_plaintext_alloc(n.into(), base2k.into(), base2k.into());
    let mut ct: GBFVCiphertextOwned<Gpu> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut scratch = ScratchOwned::<Gpu>::alloc(
        module
            .gbfv_plaintext_modulus_prepare_host_tmp_bytes(&prepared)
            .max(module.gbfv_encoding_host_tmp_bytes(n, &encoder))
            .max(module.gbfv_encrypt_sk_tmp_bytes(&ct, &pt, &prepared))
            .max(module.gbfv_decrypt_tmp_bytes(&ct, &prepared)),
    );
    module
        .gbfv_plaintext_modulus_prepare_host(&mut prepared, &modulus, &mut scratch.borrow())
        .unwrap();

    let mut sk = module.glwe_secret_prepared_alloc(1usize.into());
    let events = host_events(|| {
        let mut secret = module.glwe_secret_alloc(1usize.into());
        module.glwe_secret_fill_ternary_hw(&mut secret, 192, &mut module.source([1; 32]));
        module.glwe_secret_prepare(&mut sk, &secret);
    });
    assert_eq!(events, (0, 0, 0), "secret");

    let slots: Vec<IBig> = (0..n / terms).map(|i| IBig::from(4096 * i + 1)).collect();
    let events = host_events(|| {
        let scratch = &mut scratch.borrow();
        module
            .gbfv_encode_slots_host(&mut pt, &slots, terms, &encoder, scratch)
            .unwrap();
        let (mut xe, mut xa) = (module.source([2; 32]), module.source([3; 32]));
        module
            .gbfv_encrypt_sk(&mut ct, &pt, &prepared, &sk, &mut xe, &mut xa, scratch)
            .unwrap();
    });
    assert_eq!(events, (0, 1, 0), "encryption");

    let width = modulus.plaintext_min_k().as_usize().next_multiple_of(base2k);
    let mut opened: GBFVPlaintextOwned<Gpu> = module.gbfv_plaintext_alloc(ct.n(), base2k.into(), width.into());
    let mut got = vec![UBig::ZERO; slots.len()];
    let events = host_events(|| {
        let scratch = &mut scratch.borrow();
        module.gbfv_decrypt(&mut opened, &ct, &prepared, &sk, scratch).unwrap();
        module
            .gbfv_decode_slots_host(&mut got, &opened, terms, &encoder, scratch)
            .unwrap();
    });
    assert_eq!(events, (1, 0, 0), "decryption");
    assert!(got.iter().zip(&slots).all(|(got, slot)| IBig::from(got.clone()) == *slot));
}

/// One ring and one field bootstrapping on the parameter set of the NTT backends, recorded and
/// replayed: the recording is a graph that reads, writes and synchronizes nothing and records
/// every launch of the bootstrapping, a replay issues no launch, moves no byte and allocates
/// nothing, the output a replay produces decrypts, on the client, to the expected slots with the
/// noise budget of the plain bootstrapping, and the closure repeats its recording.
#[test]
#[ignore = "full-size bootstrapping at degree 2^14: a minute of setup; run in release with --test-threads=1"]
fn gbfv_bootstrap_replay() {
    let _serial = super::FULL_SIZE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    use poulpy_core::layouts::GLWELayout;
    use poulpy_gbfv::{
        api::GBFVBootstrappingOps,
        layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned},
        presets::GBFVBootstrappingPreset,
        test_suite::GBFVBootstrappingRun,
    };
    use poulpy_hal::{
        api::{ModuleSynchronize, ScratchOwnedAlloc, ScratchOwnedBorrow},
        layouts::{Module, ScratchOwned},
    };
    use std::cell::{Cell, RefCell};
    type Gpu = crate::tests::Gpu;

    for ring in [true, false] {
        let module: Module<Gpu> = Module::<Gpu>::new(1 << 14);
        let client = Module::<poulpy_cpu_portable::NTT4x30Portable>::new(1 << 14);
        let run = GBFVBootstrappingRun::n14_with_client(&module, client, ring, false, &GBFVBootstrappingPreset::N14_BASE2K_47);
        let out_layout: GLWELayout = run.output_layout();
        let dst: RefCell<GBFVCiphertextOwned<Gpu>> = RefCell::new(module.gbfv_ciphertext_alloc_from_infos(&out_layout));
        let bytes: usize = module.gbfv_bootstrap_tmp_bytes(&out_layout, run.input(), run.context(), run.keys_layout());
        let scratch: RefCell<ScratchOwned<Gpu>> = RefCell::new(ScratchOwned::<Gpu>::alloc(bytes));
        let bootstrap = || {
            let (mut dst, mut scratch) = (dst.borrow_mut(), scratch.borrow_mut());
            module
                .gbfv_bootstrap(&mut *dst, run.input(), run.context(), run.keys(), &mut scratch.borrow())
                .unwrap();
        };
        // Compiles the kernels and checks a plain bootstrapping.
        bootstrap();
        module.synchronize();
        let plain: f64 = run.check(&module, &dst.borrow());

        crate::reset_launch_counters();
        let calls = Cell::new(0u64);
        let mut replay = crate::Replay::<super::Runtime>::record(|| {
            calls.set(calls.get() + 1);
            bootstrap();
        });
        let recording = crate::launch_counters();
        // The trace leaves out the deferred zero fills of fresh buffers, which the counters include.
        let fills = crate::launch_breakdown()
            .iter()
            .find(|kernel| kernel.label == crate::runtime::Label::BufferFill.name())
            .map_or(0, |kernel| kernel.launches);
        println!(
            "REPLAY ring={ring} launches={} counted={} fills={} graph={} host_events={:?} retained_bytes={}",
            replay.launches(),
            recording.launches,
            fills,
            replay.is_graph(),
            replay.host_events(),
            replay.retained_bytes()
        );
        assert!(replay.is_graph(), "ring={ring}: the bootstrapping is recorded as a graph");
        assert!(replay.launches() > 0);
        assert_eq!(
            recording.launches - fills,
            calls.get() * replay.launches() as u64,
            "ring={ring}: the recording holds every launch of the bootstrapping"
        );
        for _ in 0..3 {
            crate::reset_launch_counters();
            replay.replay();
            module.synchronize();
            // A graph replay issues no launch of its own: the counters report it as a replay.
            let counters = crate::launch_counters();
            assert_eq!(
                (counters.launches, counters.bytes, counters.allocations, counters.replays),
                (0, 0, 0, 1),
                "ring={ring}"
            );
        }
        let replayed: f64 = run.check(&module, &dst.borrow());
        assert_eq!(replayed, plain, "ring={ring}: a replay reproduces the plain bootstrapping");
        // Allocations are the closure's temporaries, which the recording keeps reserved.
        let events = replay.host_events();
        assert_eq!(
            (events.reads, events.writes, events.syncs),
            (0, 0, 0),
            "ring={ring}: device work only"
        );
        replay.check();
    }
}
