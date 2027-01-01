//! The upstream `poulpy-ckks` suites, with `NTT4x30Portable` as the comparison backend.

use poulpy_ckks::{
    CKKSCompositionError,
    api::{CKKSAddOps, CKKSSubOps},
    test_suite::{
        helpers::{assert_ckks_error, ckks_spec},
        parity::helpers::{fixture_ciphertext, snapshot, with_scratch},
    },
};
use poulpy_core::{GLWEFill, layouts::LWEInfos};
use poulpy_cpu_portable::NTT4x30Portable;
use poulpy_hal::layouts::{ConjugateInvariant, Module, Ring, Standard};

type Gpu = crate::NTT4x30Gpu<super::Runtime>;

// The encoding fixtures every CKKS type reproduces byte for byte.
poulpy_ckks::ckks_determinism_test_suite!(mod ckks_determinism, backend = super::Gpu, f32);

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_f64,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 52, ..poulpy_ckks::test_suite::BASE52_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        plaintext => poulpy_ckks::test_suite::parity::test_plaintext_parity,
        encoding => poulpy_ckks::test_suite::parity::test_encoding_parity,
        slot_encoding => poulpy_ckks::test_suite::parity::test_slot_encoding_parity,
        real_polynomial => poulpy_ckks::test_suite::parity::test_real_polynomial_parity,
        factored_polynomial => poulpy_ckks::test_suite::parity::test_eval_poly_factored_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    },
    ring_free_tests = {
        imag => poulpy_ckks::test_suite::parity::test_imag_parity,
        conjugate => poulpy_ckks::test_suite::parity::test_conjugate_parity,
        paco_encoding => poulpy_ckks::test_suite::parity::test_paco_encoding_parity,
        ship_encoding => poulpy_ckks::test_suite::parity::test_ship_encoding_parity,
        dft => poulpy_ckks::test_suite::parity::test_dft_parity,
        polynomial_eval_mod => poulpy_ckks::test_suite::parity::test_polynomial_eval_mod_parity,
        encapsulated_mod_up => poulpy_ckks::test_suite::parity::test_encapsulated_mod_up_parity,
        bootstrapping => poulpy_ckks::test_suite::parity::test_bootstrapping_parity,
        fold => poulpy_ckks::test_suite::parity::test_fold_parity,
    }
}

// The suite at the degree of the bootstrapping presets.
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_n65536,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 1 << 16, hw: 192, base2k: 52, ..poulpy_ckks::test_suite::BASE52_PARAMS_F64 },
    tests = {
        #[ignore = "full degree; run in release with --ignored"]
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        #[ignore = "full degree; run in release with --ignored"]
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        #[ignore = "full degree; run in release with --ignored"]
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        #[ignore = "full degree; run in release with --ignored"]
        plaintext => poulpy_ckks::test_suite::parity::test_plaintext_parity,
        #[ignore = "full degree; run in release with --ignored"]
        encoding => poulpy_ckks::test_suite::parity::test_encoding_parity,
        #[ignore = "full degree; run in release with --ignored"]
        slot_encoding => poulpy_ckks::test_suite::parity::test_slot_encoding_parity,
        #[ignore = "full degree; run in release with --ignored"]
        real_polynomial => poulpy_ckks::test_suite::parity::test_real_polynomial_parity,
        #[ignore = "full degree; run in release with --ignored"]
        factored_polynomial => poulpy_ckks::test_suite::parity::test_eval_poly_factored_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    },
    ring_free_tests = {
        #[ignore = "full degree; run in release with --ignored"]
        imag => poulpy_ckks::test_suite::parity::test_imag_parity,
        #[ignore = "full degree; run in release with --ignored"]
        conjugate => poulpy_ckks::test_suite::parity::test_conjugate_parity,
        #[ignore = "full degree; run in release with --ignored"]
        paco_encoding => poulpy_ckks::test_suite::parity::test_paco_encoding_parity,
        #[ignore = "full degree; run in release with --ignored"]
        ship_encoding => poulpy_ckks::test_suite::parity::test_ship_encoding_parity,
        #[ignore = "full degree; run in release with --ignored"]
        dft => poulpy_ckks::test_suite::parity::test_dft_parity,
        #[ignore = "full degree; run in release with --ignored"]
        polynomial_eval_mod => poulpy_ckks::test_suite::parity::test_polynomial_eval_mod_parity,
        #[ignore = "full degree; run in release with --ignored"]
        encapsulated_mod_up => poulpy_ckks::test_suite::parity::test_encapsulated_mod_up_parity,
        #[ignore = "full degree; run in release with --ignored"]
        bootstrapping => poulpy_ckks::test_suite::parity::test_bootstrapping_parity,
        #[ignore = "full degree; run in release with --ignored"]
        fold => poulpy_ckks::test_suite::parity::test_fold_parity,
    }
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_quad,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    scalar = poulpy_ckks::Quad,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 52, ..poulpy_ckks::test_suite::BASE52_PARAMS_QUAD },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        plaintext => poulpy_ckks::test_suite::parity::test_plaintext_parity,
        encoding => poulpy_ckks::test_suite::parity::test_encoding_parity,
        slot_encoding => poulpy_ckks::test_suite::parity::test_slot_encoding_parity,
        real_polynomial => poulpy_ckks::test_suite::parity::test_real_polynomial_parity,
        factored_polynomial => poulpy_ckks::test_suite::parity::test_eval_poly_factored_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    },
    ring_free_tests = {
        imag => poulpy_ckks::test_suite::parity::test_imag_parity,
        conjugate => poulpy_ckks::test_suite::parity::test_conjugate_parity,
        paco_encoding => poulpy_ckks::test_suite::parity::test_paco_encoding_parity,
        ship_encoding => poulpy_ckks::test_suite::parity::test_ship_encoding_parity,
        dft => poulpy_ckks::test_suite::parity::test_dft_parity,
        polynomial_eval_mod => poulpy_ckks::test_suite::parity::test_polynomial_eval_mod_parity,
        encapsulated_mod_up => poulpy_ckks::test_suite::parity::test_encapsulated_mod_up_parity,
        bootstrapping => poulpy_ckks::test_suite::parity::test_bootstrapping_parity,
        fold => poulpy_ckks::test_suite::parity::test_fold_parity,
    }
}

// Explicit rank-2 contracts.
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_rank2,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 52, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        plaintext => poulpy_ckks::test_suite::parity::test_plaintext_parity,
        encoding => poulpy_ckks::test_suite::parity::test_encoding_parity,
        slot_encoding => poulpy_ckks::test_suite::parity::test_slot_encoding_parity,
        real_polynomial => poulpy_ckks::test_suite::parity::test_real_polynomial_parity,
        factored_polynomial => poulpy_ckks::test_suite::parity::test_eval_poly_factored_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    },
    ring_free_tests = {
        imag => poulpy_ckks::test_suite::parity::test_imag_parity,
        conjugate => poulpy_ckks::test_suite::parity::test_conjugate_parity,
        paco_encoding => poulpy_ckks::test_suite::parity::test_paco_encoding_parity,
        ship_encoding => poulpy_ckks::test_suite::parity::test_ship_encoding_parity,
        dft => poulpy_ckks::test_suite::parity::test_dft_parity,
        polynomial_eval_mod => poulpy_ckks::test_suite::parity::test_polynomial_eval_mod_parity,
        encapsulated_mod_up => poulpy_ckks::test_suite::parity::test_encapsulated_mod_up_parity,
        bootstrapping => poulpy_ckks::test_suite::parity::test_bootstrapping_parity,
        fold => poulpy_ckks::test_suite::parity::test_fold_parity,
    }
}

poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_encryption,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_encryption_rank2,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

// The families of the conjugate-invariant ring, as `NTT4x30Portable` registers them.
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_f64,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 52, ..poulpy_ckks::test_suite::BASE52_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        plaintext => poulpy_ckks::test_suite::parity::test_plaintext_parity,
        encoding => poulpy_ckks::test_suite::parity::test_encoding_parity,
        slot_encoding => poulpy_ckks::test_suite::parity::test_slot_encoding_parity,
        real_polynomial => poulpy_ckks::test_suite::parity::test_real_polynomial_parity,
        factored_polynomial => poulpy_ckks::test_suite::parity::test_eval_poly_factored_parity,
    }
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_quad,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    scalar = poulpy_ckks::Quad,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 52, ..poulpy_ckks::test_suite::BASE52_PARAMS_QUAD },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        plaintext => poulpy_ckks::test_suite::parity::test_plaintext_parity,
        encoding => poulpy_ckks::test_suite::parity::test_encoding_parity,
        slot_encoding => poulpy_ckks::test_suite::parity::test_slot_encoding_parity,
        real_polynomial => poulpy_ckks::test_suite::parity::test_real_polynomial_parity,
        factored_polynomial => poulpy_ckks::test_suite::parity::test_eval_poly_factored_parity,
    }
}

poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_encryption,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_rank2,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 52, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
    }
}

poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_encryption_rank2,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = super::Gpu,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

/// The insecure `N = 2^11` S2C-first preset, keys and ciphertexts from the
/// portable client, on both rings: small enough for a default test run.
#[test]
fn small_s2c_preset_meets_precision() {
    poulpy_ckks::test_suite::presets::small_s2c_preset_meets_precision_with_client::<Gpu, NTT4x30Portable>();
}

/// The derived `ckks_bootstrap` of the small preset, on the full and a replicated layout, records as a graph and issues
/// no host read, write or synchronization, so every step stays on the device.
#[test]
fn small_s2c_bootstrap_records_without_host_events() {
    let replicated = poulpy_ckks::shaping::ShapingUnit::U16_40.layout(3).unwrap();
    for slot_layout in [poulpy_ckks::SlotLayout::Full, poulpy_ckks::SlotLayout::Replicated(replicated)] {
        let mut run = poulpy_ckks::test_suite::presets::small_preset_run_with_client::<Gpu, NTT4x30Portable>(slot_layout);
        // Compiles the kernels and fills the pools, so the recording is of a steady-state bootstrap.
        run.bootstrap();
        let run = std::cell::RefCell::new(run);
        let replay = crate::Replay::<super::Runtime>::record(|| run.borrow_mut().bootstrap_queued());
        assert!(replay.launches() > 0, "{slot_layout:?}");
        let host = replay.host_events();
        assert_eq!((host.reads, host.writes, host.syncs), (0, 0, 0), "{slot_layout:?}");
    }
}

/// The device draws the secrets, generates the bootstrapping keys of the portable backend and prepares them with no host
/// read, write or synchronization.
#[test]
fn bootstrapping_keys_stay_on_the_device() {
    poulpy_ckks::test_suite::presets::test_bootstrapping_keys_parity::<NTT4x30Portable, Gpu>(|label, run| {
        let tracer = crate::runtime::Tracer::start(false);
        run();
        let (trace, _) = tracer.finish();
        assert!(!trace.launches.is_empty(), "{label}");
        assert_eq!((trace.host.reads, trace.host.writes, trace.host.syncs), (0, 0, 0), "{label}");
    });
}

/// Decoding returns the bytes of the portable backend at every slot count, on limbs that need not encode anything, and
/// once a slot count has its twiddles the slots are computed with no host read, write or synchronization.
fn decoding_stays_on_the_device<F, R>()
where
    F: poulpy_ckks::api::CKKSEncodingScalar,
    R: Ring + poulpy_ckks::reference::encoding::CKKSSlotEmbedding,
    Gpu: poulpy_ckks::oep::CKKSEncodingImpl<F, R>,
    NTT4x30Portable: poulpy_ckks::oep::CKKSEncodingImpl<F, R>,
    Module<Gpu>: GLWEFill<Gpu, R>,
    Module<NTT4x30Portable>: GLWEFill<NTT4x30Portable, R>,
{
    use poulpy_ckks::{
        CKKSLayout, CKKSModuleInfos, GLWEPlaintextMeta, Scale, layouts::CKKSEncodingBuffer, oep::CKKSEncodingImpl,
        test_suite::parity::helpers::fixture_plaintext,
    };
    use poulpy_core::layouts::GLWELayout;
    use poulpy_hal::layouts::Backend;

    // The transform changes its schedule above 2^11 slots.
    let n = 1 << 14;
    let (device, portable) = (Module::<Gpu>::new(n as u64), Module::<NTT4x30Portable>::new(n as u64));
    let degree_per_slot = n / device.ckks_max_slots::<R>();
    for log_slots in 0..=device.ckks_max_slots::<R>().ilog2() {
        let slots = 1usize << log_slots;
        for (base2k, k, log_delta) in [(19usize, 57usize, 40usize), (52, 104, 45), (52, 104, 90)] {
            let layout = CKKSLayout {
                glwe_layout: GLWELayout {
                    n: (slots * degree_per_slot).into(),
                    base2k: base2k.into(),
                    k: k.into(),
                    rank: 0usize.into(),
                },
                meta: GLWEPlaintextMeta {
                    scale: Scale::Log(log_delta),
                    ..Default::default()
                },
            };
            let stale = vec![F::nan(); 2 * slots];
            let pt = fixture_plaintext::<_, R>(&portable, &layout, 29);
            let mut expected =
                CKKSEncodingBuffer::<<NTT4x30Portable as Backend>::OwnedBuf, F>::from_host::<NTT4x30Portable>(&stale);
            NTT4x30Portable::ckks_decode_slots_into(&portable, &pt, &mut expected).unwrap();
            let expected = expected.to_host::<NTT4x30Portable>();

            let pt = fixture_plaintext::<_, R>(&device, &layout, 29);
            let mut decoded = CKKSEncodingBuffer::<<Gpu as Backend>::OwnedBuf, F>::from_host::<Gpu>(&stale);
            Gpu::ckks_decode_slots_into(&device, &pt, &mut decoded).unwrap();
            let tracer = crate::runtime::Tracer::start(false);
            Gpu::ckks_decode_slots_into(&device, &pt, &mut decoded).unwrap();
            let (trace, _) = tracer.finish();
            assert!(!trace.launches.is_empty());
            assert_eq!(trace.host.allocations, 0);
            assert_eq!(
                (trace.host.reads, trace.host.writes, trace.host.syncs),
                (0, 0, 0),
                "{slots} slots"
            );
            assert!(
                bytemuck::cast_slice::<F, u8>(&decoded.to_host::<Gpu>()) == bytemuck::cast_slice::<F, u8>(&expected),
                "decoded values differ at {slots} slots, radix {base2k}, scale {log_delta}"
            );
        }
    }
}

#[test]
fn quad_decoding_stays_on_the_device() {
    decoding_stays_on_the_device::<poulpy_ckks::Quad, Standard>();
    decoding_stays_on_the_device::<poulpy_ckks::Quad, ConjugateInvariant>();
}

#[test]
fn f64_decoding_stays_on_the_device() {
    decoding_stays_on_the_device::<f64, Standard>();
    decoding_stays_on_the_device::<f64, ConjugateInvariant>();
}

#[test]
fn f32_decoding_stays_on_the_device() {
    decoding_stays_on_the_device::<f32, Standard>();
    decoding_stays_on_the_device::<f32, ConjugateInvariant>();
}

/// Encoding returns the plaintexts and the coefficients of the portable backend at every slot count, on full and
/// replicated layouts, and once a slot count has its tables the host only reads the verdict of the range check.
fn encoding_stays_on_the_device<F, R>()
where
    F: poulpy_ckks::api::CKKSEncodingScalar,
    R: Ring + poulpy_ckks::reference::encoding::CKKSSlotEmbedding,
    Gpu: poulpy_ckks::oep::CKKSEncodingImpl<F, R>,
    NTT4x30Portable: poulpy_ckks::oep::CKKSEncodingImpl<F, R>,
    Module<Gpu>: GLWEFill<Gpu, R>,
    Module<NTT4x30Portable>: GLWEFill<NTT4x30Portable, R>,
{
    use poulpy_ckks::{
        CKKSLayout, CKKSModuleInfos, GLWEPlaintextMeta, Scale, SlotLayout,
        layouts::CKKSEncodingBuffer,
        oep::CKKSEncodingImpl,
        shaping::{ShapingProfile, ShapingUnit},
        test_suite::parity::helpers::fixture_plaintext,
    };
    use poulpy_core::layouts::GLWELayout;
    use poulpy_hal::layouts::Backend;

    let n = 1 << 14;
    let (device, portable) = (Module::<Gpu>::new(n as u64), Module::<NTT4x30Portable>::new(n as u64));
    let max_slots = device.ckks_max_slots::<R>();
    let check = |slots: usize, slot_layout: SlotLayout, base2k: usize, k: usize, log_delta: usize| {
        let layout = CKKSLayout {
            glwe_layout: GLWELayout {
                n: (slots * (n / max_slots)).into(),
                base2k: base2k.into(),
                k: k.into(),
                rank: 0usize.into(),
            },
            meta: GLWEPlaintextMeta {
                scale: Scale::Log(log_delta),
                slot_layout,
                ..Default::default()
            },
        };
        let values: Vec<F> = (0..2 * slots as u64)
            .map(|i| {
                let word = (i + 11).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(i as u32 % 64) as i64;
                F::from_i64(word).unwrap() / F::from_f64(9.3e18).unwrap()
            })
            .collect();
        let mut expected = fixture_plaintext::<_, R>(&portable, &layout, 29);
        let mut coeffs = CKKSEncodingBuffer::<<NTT4x30Portable as Backend>::OwnedBuf, F>::from_host::<NTT4x30Portable>(&values);
        NTT4x30Portable::ckks_encode_slots_into(&portable, &mut expected, &mut coeffs).unwrap();
        let coeffs = coeffs.to_host::<NTT4x30Portable>();

        let mut pt = fixture_plaintext::<_, R>(&device, &layout, 29);
        let mut buffer = CKKSEncodingBuffer::<<Gpu as Backend>::OwnedBuf, F>::from_host::<Gpu>(&values);
        Gpu::ckks_encode_slots_into(&device, &mut pt, &mut buffer).unwrap();
        let mut pt = fixture_plaintext::<_, R>(&device, &layout, 31);
        let mut buffer = CKKSEncodingBuffer::<<Gpu as Backend>::OwnedBuf, F>::from_host::<Gpu>(&values);
        let tracer = crate::runtime::Tracer::start(false);
        Gpu::ckks_encode_slots_into(&device, &mut pt, &mut buffer).unwrap();
        let (trace, _) = tracer.finish();
        assert_eq!(trace.host.allocations, 0);
        assert_eq!(
            (trace.host.reads, trace.host.writes, trace.host.syncs),
            (1, 0, 0),
            "{slots} slots"
        );
        assert!(
            snapshot::<Gpu, _, R>(&pt) == snapshot::<NTT4x30Portable, _, R>(&expected),
            "plaintexts differ at {slots} slots, {slot_layout:?}, radix {base2k}, width {k}, scale {log_delta}"
        );
        assert!(
            bytemuck::cast_slice::<F, u8>(&buffer.to_host::<Gpu>()) == bytemuck::cast_slice::<F, u8>(&coeffs),
            "coefficients differ at {slots} slots"
        );
    };
    for log_slots in 0..=max_slots.ilog2() {
        for (base2k, k, log_delta) in [(19usize, 60usize, 40usize), (52, 104, 45), (52, 110, 90)] {
            check(1 << log_slots, SlotLayout::Full, base2k, k, log_delta);
        }
    }
    let mut replicated = 0;
    for unit in ShapingUnit::ALL {
        let layout = unit.layout(2).unwrap();
        if ShapingProfile::<R>::try_new(&layout).is_err() {
            continue;
        }
        for (base2k, k, log_delta) in [(19usize, 57usize, 40usize), (52, 70, 45)] {
            check(1 << 9, SlotLayout::Replicated(layout), base2k, k, log_delta);
        }
        replicated += 1;
    }
    assert!(replicated > 0);
}

#[test]
fn quad_encoding_stays_on_the_device() {
    encoding_stays_on_the_device::<poulpy_ckks::Quad, Standard>();
    encoding_stays_on_the_device::<poulpy_ckks::Quad, ConjugateInvariant>();
}

#[test]
fn f64_encoding_stays_on_the_device() {
    encoding_stays_on_the_device::<f64, Standard>();
    encoding_stays_on_the_device::<f64, ConjugateInvariant>();
}

#[test]
fn f32_encoding_stays_on_the_device() {
    encoding_stays_on_the_device::<f32, Standard>();
    encoding_stays_on_the_device::<f32, ConjugateInvariant>();
}

/// [`crate::ckks_encode_slots`] writes the plaintext and the coefficients of the blocking encoding, and returns its refusal,
/// the slots and the plaintext left as they were.
#[test]
fn asynchronous_encoding_matches_the_blocking_one() {
    use poulpy_ckks::{
        CKKSLayout, GLWEPlaintextMeta, Scale, layouts::CKKSEncodingBuffer, oep::CKKSEncodingImpl,
        test_suite::parity::helpers::fixture_plaintext,
    };
    use poulpy_core::layouts::GLWELayout;
    use poulpy_hal::layouts::Backend;

    type Buffer = CKKSEncodingBuffer<<Gpu as Backend>::OwnedBuf, f64>;

    let n = 64;
    let module = Module::<Gpu>::new(n);
    let layout = CKKSLayout {
        glwe_layout: GLWELayout {
            n: (n as usize).into(),
            base2k: 52usize.into(),
            k: 104usize.into(),
            rank: 0usize.into(),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(45),
            ..Default::default()
        },
    };
    let mut values: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin()).collect();
    for held in [true, false] {
        if !held {
            values[5] = 1e30;
        }
        let encode = |blocking: bool| {
            let mut pt = fixture_plaintext::<_, Standard>(&module, &layout, 31);
            let mut slots = Buffer::from_host::<Gpu>(&values);
            let result = if blocking {
                <Gpu as CKKSEncodingImpl<f64, Standard>>::ckks_encode_slots_into(&module, &mut pt, &mut slots)
            } else {
                pollster::block_on(crate::ckks_encode_slots(&module, &mut pt, &mut slots))
            };
            (
                result.map_err(|error| error.to_string()),
                snapshot::<Gpu, _, Standard>(&pt),
                slots.to_host::<Gpu>(),
            )
        };
        let (blocking, asynchronous) = (encode(true), encode(false));
        assert_eq!(asynchronous.0.is_ok(), held);
        assert_eq!(asynchronous.0.is_ok(), blocking.0.is_ok());
        assert!(asynchronous.1 == blocking.1, "plaintexts differ");
        assert_eq!(asynchronous.2, blocking.2);
        assert_eq!(asynchronous.2 == values, !held);
    }
}

#[test]
fn asynchronous_codec_reuses_workspace() {
    use poulpy_ckks::{
        GLWEPlaintextMeta, Scale, SetCKKSInfos,
        layouts::{
            CKKSEncodingBuffer, CKKSEncodingBufferToBackendMut, CKKSPlaintextAlloc, CKKSPlaintextOwned,
            ScratchArenaTakeCKKSEncodingBuffer,
        },
        oep::CKKSEncodingImpl,
    };
    use poulpy_hal::{
        api::ScratchOwnedAlloc,
        layouts::{Backend, CopyFromHost, ScratchOwned},
    };

    fn run(
        module: &Module<Gpu>,
        pt: &mut CKKSPlaintextOwned<Gpu, Standard>,
        buffer: &mut impl CKKSEncodingBufferToBackendMut<Gpu, f32>,
    ) {
        pollster::block_on(crate::ckks_encode_slots(module, pt, buffer)).unwrap();
        pollster::block_on(crate::ckks_decode_slots(module, pt, buffer)).unwrap();
    }

    let module = Module::<Gpu>::new(64);
    let mut pt = module.ckks_plaintext_alloc_from_slots::<Standard>(32, 52usize.into(), 127usize.into());
    pt.set_meta(GLWEPlaintextMeta {
        scale: Scale::Log(0),
        ..Default::default()
    });
    let mut values = [0.0f32; 64];
    values[..32].fill(1.0);
    let mut owned = CKKSEncodingBuffer::<<Gpu as Backend>::OwnedBuf, f32>::from_host::<Gpu>(&values);
    run(&module, &mut pt, &mut owned);
    let bytes = <Gpu as CKKSEncodingImpl<f32, Standard>>::ckks_encoding_buffer_tmp_bytes(values.len());
    let mut scratch = ScratchOwned::<Gpu>::alloc(bytes);
    let poison = vec![0xa5; Gpu::len_bytes(&scratch.data)];
    Gpu::copy_from_host(&mut scratch.data, &poison);
    let (mut carved, _) = scratch
        .arena()
        .take_ckks_encoding_buffer_with_workspace::<f32>(values.len(), bytes);
    carved.to_backend_mut().data.copy_from_host(bytemuck::cast_slice(&values));
    let tracer = crate::runtime::Tracer::start(false);
    run(&module, &mut pt, &mut owned);
    run(&module, &mut pt, &mut carved);
    let (trace, _) = tracer.finish();
    assert_eq!(trace.host.allocations, 0);
    assert_eq!(owned.to_host::<Gpu>(), values);
    let used = Gpu::to_host_bytes(&scratch.data);
    let decoded = bytemuck::cast_slice::<u8, f32>(&used[..size_of_val(&values)]);
    assert_eq!(decoded, values);
    let fft = Gpu::scratch_aligned(size_of_val(&values));
    assert!(used[fft..fft + size_of_val(&values)].iter().all(|&b| b == 0));
    assert_eq!(&used[bytes - 4..bytes], &[0; 4]);
}

#[test]
fn test_decode_slots_wide_f32() {
    use poulpy_ckks::{
        CKKSLayout, GLWEPlaintextMeta, Scale, layouts::CKKSEncodingBuffer, oep::CKKSEncodingImpl,
        test_suite::parity::helpers::fixture_plaintext,
    };
    use poulpy_core::layouts::GLWELayout;

    fn check<R: Ring + poulpy_ckks::reference::encoding::CKKSSlotEmbedding>()
    where
        Module<Gpu>: GLWEFill<Gpu, R>,
        Module<NTT4x30Portable>: GLWEFill<NTT4x30Portable, R>,
        NTT4x30Portable: CKKSEncodingImpl<f32, R>,
    {
        use poulpy_ckks::CKKSModuleInfos;
        let device = Module::<Gpu>::new(64);
        let portable = Module::<NTT4x30Portable>::new(64);
        for k in [104usize, 127] {
            let layout = CKKSLayout {
                glwe_layout: GLWELayout {
                    n: 64usize.into(),
                    base2k: 52usize.into(),
                    k: k.into(),
                    rank: 0usize.into(),
                },
                meta: GLWEPlaintextMeta {
                    scale: Scale::Log(0),
                    ..Default::default()
                },
            };
            let dirty = vec![f32::NAN; 2 * device.ckks_max_slots::<R>()];
            let mut expected = CKKSEncodingBuffer::from_host::<NTT4x30Portable>(&dirty);
            let host = fixture_plaintext::<_, R>(&portable, &layout, 29);
            NTT4x30Portable::ckks_decode_slots_into(&portable, &host, &mut expected).unwrap();
            let pt = fixture_plaintext::<_, R>(&device, &layout, 29);
            let mut slots = CKKSEncodingBuffer::from_host::<Gpu>(&dirty);
            pollster::block_on(crate::ckks_decode_slots(&device, &pt, &mut slots)).unwrap();
            assert_eq!(
                bytemuck::cast_slice::<f32, u32>(&slots.to_host::<Gpu>()),
                bytemuck::cast_slice::<f32, u32>(&expected.to_host::<NTT4x30Portable>())
            );
        }
    }
    check::<Standard>();
    check::<ConjugateInvariant>();
}

/// A refusal names the operation called, blocking or not, and the decoding of a precision that the host codec refuses reads
/// nothing back.
#[test]
fn codec_refusals_match_the_blocking_ones() {
    use poulpy_ckks::{
        CKKSCompositionError, CKKSLayout, GLWEPlaintextMeta, Scale, layouts::CKKSEncodingBuffer, oep::CKKSEncodingImpl,
        test_suite::parity::helpers::fixture_plaintext,
    };
    use poulpy_core::layouts::GLWELayout;
    use poulpy_hal::layouts::Backend;

    let n = 64usize;
    let module = Module::<Gpu>::new(n as u64);
    let layout = |base2k: usize, k: usize, log_delta: usize| CKKSLayout {
        glwe_layout: GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
            rank: 0usize.into(),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(log_delta),
            ..Default::default()
        },
    };
    let buffer = |value: f64| CKKSEncodingBuffer::<<Gpu as Backend>::OwnedBuf, f64>::from_host::<Gpu>(&vec![value; n]);

    for blocking in [true, false] {
        let mut pt = fixture_plaintext::<_, Standard>(&module, &layout(8, 8, 0), 31);
        let mut slots = buffer(256.0);
        let result = if blocking {
            <Gpu as CKKSEncodingImpl<f64, Standard>>::ckks_encode_slots_into(&module, &mut pt, &mut slots)
        } else {
            pollster::block_on(crate::ckks_encode_slots(&module, &mut pt, &mut slots))
        };
        let error = result.unwrap_err();
        assert!(
            matches!(
                error.composition(),
                Some(CKKSCompositionError::PlaintextCoefficientOverflow {
                    op: "ckks_encode_slots_into",
                    ..
                })
            ),
            "{error:?}"
        );
    }

    let pt = fixture_plaintext::<_, Standard>(&module, &layout(52, 156, 45), 31);
    let mut slots = buffer(0.0);
    let events = super::host_events(|| {
        let result = <Gpu as CKKSEncodingImpl<f64, Standard>>::ckks_decode_slots_into(&module, &pt, &mut slots);
        let error = result.unwrap_err().to_string();
        assert!(error.contains("at most 127 torus bits"));
        let result = pollster::block_on(crate::ckks_decode_slots(&module, &pt, &mut slots));
        assert_eq!(result.unwrap_err().to_string(), error);
    });
    assert_eq!(events, (0, 0, 0));
}

/// The codec of `f32` takes a plaintext and values of one scratch arena, which a device without 64-bit integers cannot bind
/// together.
#[test]
fn f32_codec_shares_an_arena() {
    use poulpy_ckks::{
        CKKSLayout, GLWEPlaintextMeta, Scale,
        layouts::{
            CKKSEncodingBuffer, CKKSEncodingBufferToBackendMut, ScratchArenaTakeCKKSEncodingBuffer, ScratchArenaTakeCKKSPlaintext,
        },
        oep::CKKSEncodingImpl,
        test_suite::parity::helpers::fixture_plaintext,
    };
    use poulpy_core::layouts::GLWELayout;
    use poulpy_hal::{
        api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
        layouts::{Backend, CopyFromHost, CopyToHost, ScratchOwned},
    };

    let n = 64usize;
    let module = Module::<Gpu>::new(n as u64);
    let layout = CKKSLayout {
        glwe_layout: GLWELayout {
            n: n.into(),
            base2k: 17usize.into(),
            k: 51usize.into(),
            rank: 0usize.into(),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(30),
            ..Default::default()
        },
    };
    let values: Vec<f32> = (0..n).map(|i| (i as f32 * 0.7).sin()).collect();
    for slots in [false, true] {
        let mut expected = fixture_plaintext::<_, Standard>(&module, &layout, 31);
        let mut buffer = CKKSEncodingBuffer::<<Gpu as Backend>::OwnedBuf, f32>::from_host::<Gpu>(&values);
        let mut scratch = ScratchOwned::<Gpu>::alloc(1 << 16);
        let (mut pt, arena) = scratch.borrow().take_ckks_plaintext_like_scratch::<_, Standard>(&expected);
        let (mut carved, _) = arena.take_ckks_encoding_buffer_scratch::<f32>(n);
        carved.to_backend_mut().data.copy_from_host(bytemuck::cast_slice(&values));
        if slots {
            Gpu::ckks_encode_slots_into(&module, &mut expected, &mut buffer).unwrap();
            Gpu::ckks_encode_slots_into(&module, &mut pt, &mut carved).unwrap();
        } else {
            Gpu::ckks_encode_coeffs_into(&module, &mut expected, &buffer).unwrap();
            Gpu::ckks_encode_coeffs_into(&module, &mut pt, &carved).unwrap();
        }
        assert!(
            snapshot::<Gpu, _, Standard>(&pt) == snapshot::<Gpu, _, Standard>(&expected),
            "plaintexts differ"
        );
        if slots {
            Gpu::ckks_decode_slots_into(&module, &expected, &mut buffer).unwrap();
            Gpu::ckks_decode_slots_into(&module, &pt, &mut carved).unwrap();
        } else {
            Gpu::ckks_decode_coeffs_into(&module, &expected, &mut buffer).unwrap();
            Gpu::ckks_decode_coeffs_into(&module, &pt, &mut carved).unwrap();
        }
        let decoded = buffer.to_host::<Gpu>();
        let mut bytes = vec![0; size_of_val(decoded.as_slice())];
        carved.to_backend_mut().data.copy_to_host(&mut bytes);
        assert!(bytes == bytemuck::cast_slice::<f32, u8>(&decoded));
        assert!(decoded.iter().zip(&values).all(|(got, value)| (got - value).abs() < 1e-5));
    }
}

/// Coefficients at the ends of the range of a plaintext and of its integers, one ulp and one unit past them, halfway
/// between two integers and not finite: the device writes the limbs of the portable backend or returns its error,
/// leaving the plaintext as it was. A replicated plaintext bounds the integers before their shaping.
#[test]
fn coefficient_range_matches_portable() {
    use poulpy_ckks::{
        CKKSLayout, GLWEPlaintextMeta, Scale, SlotLayout,
        layouts::CKKSEncodingBuffer,
        oep::CKKSEncodingImpl,
        shaping::{ShapingProfile, ShapingUnit},
        test_suite::parity::helpers::fixture_plaintext,
    };
    use poulpy_core::layouts::GLWELayout;
    use poulpy_hal::layouts::Backend;

    let n = 64usize;
    let (device, portable) = (Module::<Gpu>::new(n as u64), Module::<NTT4x30Portable>::new(n as u64));
    let (mut accepted, mut refused) = (0, 0);
    let replicated = SlotLayout::Replicated(ShapingUnit::ALL[0].layout(2).unwrap());
    for (base2k, k, log_delta, slot_layout) in [
        (2usize, 7usize, 0usize, SlotLayout::Full),
        (4, 8, 3, SlotLayout::Full),
        (13, 39, 20, SlotLayout::Full),
        (19, 45, 1, SlotLayout::Full),
        (52, 52, 30, SlotLayout::Full),
        (31, 62, 0, SlotLayout::Full),
        (32, 63, 0, SlotLayout::Full),
        (32, 64, 10, SlotLayout::Full),
        (52, 104, 60, SlotLayout::Full),
        (62, 124, 0, SlotLayout::Full),
        (43, 127, 100, SlotLayout::Full),
        (62, 127, 127, SlotLayout::Full),
        (19, 45, 10, replicated),
        (52, 70, 45, replicated),
        (52, 104, 60, replicated),
    ] {
        let layout = CKKSLayout {
            glwe_layout: GLWELayout {
                n: n.into(),
                base2k: base2k.into(),
                k: k.into(),
                rank: 0usize.into(),
            },
            meta: GLWEPlaintextMeta {
                scale: Scale::Log(log_delta),
                slot_layout,
                ..Default::default()
            },
        };
        let lambda = match &slot_layout {
            SlotLayout::Full => 0,
            SlotLayout::Replicated(layout) => ShapingProfile::<Standard>::try_new(layout)
                .unwrap()
                .max_pass_bits()
                .min(126 - k),
        };
        // The balanced digits of a plaintext reach just above and below these powers of two.
        let width = k.div_ceil(base2k) * base2k;
        let digits: f64 = (1..=k.div_ceil(base2k))
            .map(|j| ((base2k - 1) as f64).exp2() * ((width - j * base2k) as f64).exp2())
            .sum();
        let mut edges = vec![
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            f64::MIN_POSITIVE,
            0.5,
            1.5,
            -2.5,
            -0.0,
        ];
        for edge in [digits, 63f64.exp2(), 127f64.exp2(), ((width - 1) as f64).exp2()] {
            for value in [
                edge,
                edge.next_down(),
                edge.next_up(),
                edge - 1.0,
                edge + 1.0,
                edge - 0.5,
                edge / 2.0,
                edge / 3.0,
            ] {
                edges.extend([value, -value]);
            }
        }
        for edge in edges {
            let mut values: Vec<f64> = (0..n).map(|i| (i as f64 - 31.5) / 64.0).collect();
            values[37] = edge / ((log_delta + lambda) as f64).exp2();
            if lambda != 0 && edge == -(127f64.exp2()) {
                // The portable shaping of the smallest `i128` overflows.
                continue;
            }
            let host = CKKSEncodingBuffer::<<NTT4x30Portable as Backend>::OwnedBuf, f64>::from_host::<NTT4x30Portable>(&values);
            let buffer = CKKSEncodingBuffer::<<Gpu as Backend>::OwnedBuf, f64>::from_host::<Gpu>(&values);
            let mut expected = fixture_plaintext::<_, Standard>(&portable, &layout, 5);
            let mut pt = fixture_plaintext::<_, Standard>(&device, &layout, 5);
            let reference = NTT4x30Portable::ckks_encode_coeffs_into(&portable, &mut expected, &host);
            let result = Gpu::ckks_encode_coeffs_into(&device, &mut pt, &buffer);
            assert_eq!(
                result.as_ref().map_err(|e| format!("{e:#}")),
                reference.as_ref().map_err(|e| format!("{e:#}")),
                "{edge:e} at radix {base2k}, width {k}, scale {log_delta}"
            );
            assert!(
                snapshot::<Gpu, _, Standard>(&pt) == snapshot::<NTT4x30Portable, _, Standard>(&expected),
                "{edge:e} at radix {base2k}, width {k}, scale {log_delta}"
            );
            if result.is_ok() { accepted += 1 } else { refused += 1 }
        }
    }
    assert!(accepted > 100 && refused > 100, "{accepted} accepted, {refused} refused");
}

/// The device generates the SHIP keys of the portable backend from its own dense secret. The host writes the slots of
/// each selector mask and reads the verdict of its encoding, and writes three secrets: the two mux inputs and the
/// sparse one.
#[test]
fn ship_keys_stay_on_the_device() {
    poulpy_ckks::test_suite::ship::test_ship_keys_parity::<NTT4x30Portable, Gpu>(|masks, run| {
        let tracer = crate::runtime::Tracer::start(false);
        run();
        let (trace, _) = tracer.finish();
        assert_eq!((trace.host.reads, trace.host.writes), (masks as u32, masks as u32 + 3));
    });
}

/// The bytes of a plaintext and its layout.
fn plaintext_snapshots<BE: poulpy_hal::layouts::Backend<ZnxWord = i64>>(
    plaintexts: &[poulpy_ckks::layouts::CKKSPlaintextOwned<BE>],
) -> Vec<poulpy_ckks::test_suite::parity::helpers::Snapshot> {
    plaintexts.iter().map(snapshot::<BE, _, Standard>).collect()
}

/// The PaCo coefficient encodings are the plaintexts of the portable backend for every slot order and several block
/// sizes and radices, and once the twiddles are uploaded they issue no host read, write or synchronization.
#[test]
fn f64_paco_encodings_stay_on_the_device() {
    paco_encodings::<f64>(0);
}

#[test]
fn quad_paco_encodings_match_portable_with_one_phase_transfer() {
    paco_encodings::<poulpy_ckks::Quad>(1);
}

fn paco_encodings<F>(phase_transfers: u32)
where
    F: poulpy_ckks::api::CKKSPaCoScalar,
    NTT4x30Portable: poulpy_ckks::oep::CKKSEncodingImpl<F>,
{
    use poulpy_ckks::{
        encoding::ckks_paco_coeff_encodings_host,
        layouts::{PaCoDFTPlan, PaCoPlan, PaCoSlotOrder},
    };
    use poulpy_core::layouts::{GLWEAlloc, GLWELayout, GLWEToBackendRef};

    for (log_n, h, c, log_q, base2k) in [
        (6usize, 2usize, 2usize, 17u32, 19usize),
        (8, 2, 8, 30, 13),
        (12, 16, 4, 38, 52),
        (12, 16, 4, 62, 52),
        (13, 32, 64, 36, 45),
    ] {
        let n = 1usize << log_n;
        let (device, portable) = (Module::<Gpu>::new(n as u64), Module::<NTT4x30Portable>::new(n as u64));
        for order in [PaCoSlotOrder::Natural, PaCoSlotOrder::BitRevLow] {
            let plan = PaCoPlan::new(log_n, h, c, log_q).unwrap();
            let (c2s, stc) = (plan.c2s_units(), plan.stc_units());
            let plan = plan
                .with_evaluation(
                    45.max(log_q as usize + 2),
                    12,
                    PaCoDFTPlan::uniform(c2s, 1, 1, 30, 8).unwrap(),
                    PaCoDFTPlan::uniform(stc, 1, 1, 30, 8).unwrap(),
                )
                .unwrap()
                .with_slot_order(order);
            let layout = GLWELayout {
                n: n.into(),
                base2k: base2k.into(),
                k: (log_q as usize).into(),
                rank: 1usize.into(),
            };
            let mut ct = device.glwe_alloc_from_infos(&layout);
            GLWEFill::<Gpu, Standard>::glwe_fill_from_source(&device, &mut ct, &mut device.source([11; 32]));
            let host = ct.to_host_owned::<Gpu>();
            let expected =
                ckks_paco_coeff_encodings_host::<NTT4x30Portable, _, F>(&portable, 52usize.into(), &host, &plan).unwrap();
            let view = GLWEToBackendRef::<Gpu, Standard>::to_backend_ref(&ct);
            let bytes = crate::ckks_phase::paco_workspace_bytes::<F>(&plan).unwrap();
            let encoded = with_scratch::<Gpu, _>(bytes, |scratch| {
                let mut encode = || {
                    crate::ckks_phase::paco_coeff_encodings(
                        &device,
                        crate::ckks_decode::format_of::<F>(),
                        52usize.into(),
                        &view,
                        &plan,
                        scratch,
                    )
                    .unwrap()
                    .expect("served on the device")
                };
                encode();
                let tracer = crate::runtime::Tracer::start(false);
                let encoded = encode();
                let (trace, _) = tracer.finish();
                assert_eq!(
                    (trace.host.reads, trace.host.writes, trace.host.syncs),
                    (phase_transfers, phase_transfers, 0)
                );
                encoded
            });
            assert!(
                plaintext_snapshots::<Gpu>(&encoded) == plaintext_snapshots::<NTT4x30Portable>(&expected),
                "PaCo plaintexts differ at degree {n}, {h} blocks of {c}, {order:?}"
            );
        }
    }
}

/// The SHIP coefficient encodings are the plaintexts of the portable backend, and once the twiddles are uploaded they
/// issue no host read, write or synchronization.
#[test]
fn f64_ship_encodings_stay_on_the_device() {
    ship_encodings::<f64>(0);
}

#[test]
fn quad_ship_encodings_match_portable_with_one_phase_transfer() {
    ship_encodings::<poulpy_ckks::Quad>(1);
}

fn ship_encodings<F>(phase_transfers: u32)
where
    F: poulpy_ckks::api::CKKSShipScalar,
    NTT4x30Portable: poulpy_ckks::oep::CKKSEncodingImpl<F>,
{
    use poulpy_ckks::{encoding::ckks_ship_coeff_encodings_host, layouts::ShipPlan};
    use poulpy_core::layouts::{GLWEAlloc, GLWELayout, GLWEToBackendRef};

    for (log_n, base2k, theta) in [(6usize, 19usize, 2usize), (12, 40, 4), (10, 52, 16)] {
        let n = 1usize << log_n;
        let (device, portable) = (Module::<Gpu>::new(n as u64), Module::<NTT4x30Portable>::new(n as u64));
        let plan = ShipPlan::new(log_n, 6, 40, 3, 4, theta, 2, theta).unwrap();
        let layout = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: base2k.into(),
            rank: 1usize.into(),
        };
        let mut ct = device.glwe_alloc_from_infos(&layout);
        GLWEFill::<Gpu, Standard>::glwe_fill_from_source(&device, &mut ct, &mut device.source([12; 32]));
        let host = ct.to_host_owned::<Gpu>();
        for complex in [false, true] {
            let radix = base2k.into();
            let expected =
                ckks_ship_coeff_encodings_host::<NTT4x30Portable, _, F>(&portable, radix, complex, &host, &plan).unwrap();
            let view = GLWEToBackendRef::<Gpu, Standard>::to_backend_ref(&ct);
            let bytes = crate::ckks_phase::ship_workspace_bytes::<F>(&plan).unwrap();
            let encoded = with_scratch::<Gpu, _>(bytes, |scratch| {
                let mut encode = || {
                    crate::ckks_phase::ship_coeff_encodings(
                        &device,
                        crate::ckks_decode::format_of::<F>(),
                        radix,
                        complex,
                        &view,
                        &plan,
                        scratch,
                    )
                    .unwrap()
                    .expect("served on the device")
                };
                encode();
                let tracer = crate::runtime::Tracer::start(false);
                let encoded = encode();
                let (trace, _) = tracer.finish();
                assert_eq!(
                    (trace.host.reads, trace.host.writes, trace.host.syncs),
                    (phase_transfers, phase_transfers, 0)
                );
                encoded
            });
            let at = format!("degree {n}, radix {base2k}, complex {complex}");
            assert!(
                snapshot::<Gpu, _, Standard>(&encoded.pt0) == snapshot::<NTT4x30Portable, _, Standard>(&expected.pt0),
                "SHIP body differs at {at}"
            );
            assert!(
                encoded.pt0_2.as_ref().map(snapshot::<Gpu, _, Standard>)
                    == expected.pt0_2.as_ref().map(snapshot::<NTT4x30Portable, _, Standard>),
                "SHIP second body differs at {at}"
            );
            assert_eq!(encoded.pi.len(), expected.pi.len());
            for (encoded, expected) in encoded.pi.iter().zip(&expected.pi) {
                assert!(
                    plaintext_snapshots::<Gpu>(encoded) == plaintext_snapshots::<NTT4x30Portable>(expected),
                    "SHIP masks differ at {at}"
                );
            }
        }
    }
}

/// Both replicated conversions, onto the layout and back, record as a graph and issue no host read, write or
/// synchronization.
#[test]
fn replicated_conversions_record_without_host_events() {
    let params = poulpy_ckks::test_suite::CKKSTestParams {
        n: 64,
        hw: 48,
        base2k: 52,
        ..poulpy_ckks::test_suite::BASE52_PARAMS_F64
    };
    let module = Module::<Gpu>::new(params.n as u64);
    let mut run =
        poulpy_ckks::test_suite::parity::replicated_conversions_run::<Gpu, f64, poulpy_hal::layouts::Standard>(params, &module);
    // Compiles the kernels and fills the pools, so the recording is of a steady-state run.
    run();
    poulpy_hal::api::ModuleSynchronize::synchronize(&module);
    let run = std::cell::RefCell::new(run);
    let replay = crate::Replay::<super::Runtime>::record(|| (run.borrow_mut())());
    assert!(replay.launches() > 0);
    let host = replay.host_events();
    assert_eq!((host.reads, host.writes, host.syncs), (0, 0, 0));
}

/// The cached unit shifts refuse a ciphertext above the module's degree as their default bodies do, under their own
/// names, on both rings.
#[test]
fn unit_shifts_refuse_as_their_default_bodies() {
    unit_shift_refusals::<Standard>();
    unit_shift_refusals::<ConjugateInvariant>();
}

fn unit_shift_refusals<Rg: Ring>()
where
    Module<Gpu>: GLWEFill<Gpu, Rg> + CKKSAddOps<Gpu, Rg> + CKKSSubOps<Gpu, Rg>,
{
    let module = Module::<Gpu>::new(64);
    let small = Module::<Gpu>::new(32);
    let layout = ckks_spec(64, 52, 40, 64);
    for (op, add) in [("ckks_add_one_assign", true), ("ckks_sub_one_assign", false)] {
        let mut dst = fixture_ciphertext::<Gpu, Rg>(&module, &layout, 7);
        let before = snapshot::<Gpu, _, Rg>(&dst);
        let size = dst.max_size();
        let bytes = if add {
            <Module<Gpu> as CKKSAddOps<Gpu, Rg>>::ckks_add_one_tmp_bytes(&small, size)
        } else {
            <Module<Gpu> as CKKSSubOps<Gpu, Rg>>::ckks_sub_one_tmp_bytes(&small, size)
        };
        let err = with_scratch::<Gpu, _>(bytes, |s| {
            if add {
                <Module<Gpu> as CKKSAddOps<Gpu, Rg>>::ckks_add_one_assign(&small, &mut dst, s)
            } else {
                <Module<Gpu> as CKKSSubOps<Gpu, Rg>>::ckks_sub_one_assign(&small, &mut dst, s)
            }
        })
        .unwrap_err();
        let reason = "operand degree exceeds the module degree".into();
        assert_ckks_error(op, &err, CKKSCompositionError::InvalidOperand { op, reason });
        assert_eq!(snapshot::<Gpu, _, Rg>(&dst), before, "{op}: refused call changed dst");
    }
}

/// The bootstrapping presets at full size: keys generated and inputs
/// encrypted by the portable client, context compiled, keys prepared and
/// bootstrap evaluated on the device.
#[test]
#[ignore = "full-size presets: minutes and about 20 GB of device memory; run in release"]
fn bootstrapping_presets_meet_precision() {
    let _serial = super::FULL_SIZE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    poulpy_ckks::test_suite::presets::bootstrapping_presets_meet_precision_with_client::<Gpu, NTT4x30Portable>();
}

/// The replicated bootstrapping presets at full size: keys generated, inputs
/// encrypted and outputs decrypted by the portable client, bootstraps evaluated on the device.
#[test]
#[ignore = "full-size logN14 to logN16 replicated presets: minutes on the device; run in release"]
fn ckks_bootstrap_replicated_presets() {
    let _serial = super::FULL_SIZE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    poulpy_ckks::test_suite::presets::test_ckks_bootstrap_replicated_presets_with_client::<Gpu, NTT4x30Portable>(52);
}

/// One preset at full size: its measured precision, then the kernel launches
/// of one steady-state bootstrap (after a warm-up that compiles the kernels).
#[test]
#[ignore = "full-size preset: minutes and about 20 GB of device memory; run in release with --test-threads=1"]
fn bootstrapping_n16_d35_k733_p20_s2c_precision_and_launches() {
    let _serial = super::FULL_SIZE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    use poulpy_ckks::test_suite::presets::{BootstrappingPresetRun, preset_for_backend};
    let preset = poulpy_ckks::presets::bootstrapping::n16_d35_k733_p20_s2c().unwrap();
    let preset = preset_for_backend::<Gpu>(&preset).unwrap();
    let mut run = BootstrappingPresetRun::<Gpu, NTT4x30Portable>::setup(preset);
    // What the device holds once the keys are prepared, and what the pools reserve for it.
    {
        use crate::runtime::RuntimeDevice;
        let usage = super::Runtime::client().memory_report(cubecl::MemoryScope::Device).usage();
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        println!(
            "MEMORY in_use={:.2}GiB reserved={:.2}GiB",
            gib(usage.in_use_bytes),
            gib(usage.reserved_bytes)
        );
    }
    run.bootstrap();
    let (re, im) = run.precision();
    println!(
        "PRECISION preset={} base2k={} re_min={:.2}b re_avg={:.2}b im_min={:.2}b im_avg={:.2}b (advertised {:?}b)",
        run.preset().name().unwrap_or("derived"),
        run.preset().base2k(),
        re.min_log2_prec,
        re.avg_log2_prec,
        im.min_log2_prec,
        im.avg_log2_prec,
        run.preset().log2_precision(),
    );
    crate::reset_launch_counters();
    let start = std::time::Instant::now();
    run.bootstrap();
    let elapsed = start.elapsed();
    let counters = crate::launch_counters();
    println!(
        "LAUNCHES preset={} launches={} bytes={} allocations={} elapsed={:.1}ms",
        run.preset().name().unwrap_or("derived"),
        counters.launches,
        counters.bytes,
        counters.allocations,
        elapsed.as_secs_f64() * 1e3
    );
    for kernel in crate::launch_breakdown() {
        println!(
            "KERNEL {:<24} launches={:>5} bytes={:>13} share={:>5.1}%",
            kernel.label,
            kernel.launches,
            kernel.bytes,
            100.0 * kernel.bytes as f64 / counters.bytes as f64
        );
    }
    // The same bootstrap with a synchronization around every launch: the time of each kernel alone.
    crate::runtime::profile::set(true);
    run.bootstrap();
    let mut seconds = crate::runtime::profile::seconds();
    crate::runtime::profile::set(false);
    seconds.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = seconds.iter().map(|kernel| kernel.1).sum();
    println!("PROFILE total={:.1}ms", total * 1e3);
    for (label, kernel) in seconds {
        println!("PROFILE {label:<24} {:>7.1}ms {:>5.1}%", kernel * 1e3, 100.0 * kernel / total);
    }
    let advertised = run.preset().log2_precision().unwrap() as f64;
    assert!(re.min_log2_prec >= advertised && im.min_log2_prec >= advertised);
}

/// The bootstrap of one preset at full size, recorded and replayed: the
/// recording runs the body several times, each replay issues no launch and no
/// allocation, and the output decrypted and measured is the one a graph
/// replay produced. The closure is then checked against its recording.
#[test]
#[ignore = "full-size preset: minutes and about 20 GB of device memory; run in release with --test-threads=1"]
fn bootstrapping_n16_d35_k733_p20_s2c_replay() {
    let _serial = super::FULL_SIZE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    use poulpy_ckks::test_suite::presets::{BootstrappingPresetRun, preset_for_backend};
    use std::cell::{Cell, RefCell};

    let preset = poulpy_ckks::presets::bootstrapping::n16_d35_k733_p20_s2c().unwrap();
    let preset = preset_for_backend::<Gpu>(&preset).unwrap();
    let advertised = preset.log2_precision().unwrap() as f64;
    let run = RefCell::new(BootstrappingPresetRun::<Gpu, NTT4x30Portable>::setup(preset));
    // Compiles the kernels, so that the counters below are those of a steady-state bootstrap.
    run.borrow_mut().bootstrap();
    let meets_precision = |what: &str| {
        let (re, im) = run.borrow_mut().precision();
        println!(
            "REPLAY {what:<10} re_min={:.2}b im_min={:.2}b",
            re.min_log2_prec, im.min_log2_prec
        );
        assert!(re.min_log2_prec >= advertised && im.min_log2_prec >= advertised, "{what}");
    };

    crate::reset_launch_counters();
    let calls = Cell::new(0u64);
    let mut replay = crate::Replay::<super::Runtime>::record(|| {
        calls.set(calls.get() + 1);
        run.borrow_mut().bootstrap_queued();
    });
    let recording = crate::launch_counters();
    // The trace leaves out the deferred zero fills of fresh buffers, which the counters include.
    let fills = crate::launch_breakdown()
        .iter()
        .find(|kernel| kernel.label == crate::runtime::Label::BufferFill.name())
        .map_or(0, |kernel| kernel.launches);
    println!(
        "REPLAY recording  launches={} counted={} fills={} graph={} retained_bytes={}",
        replay.launches(),
        recording.launches,
        fills,
        replay.is_graph(),
        replay.retained_bytes()
    );
    assert!(replay.is_graph());
    // Every run of the body issues the launches of the first.
    assert!(replay.launches() > 0);
    assert_eq!(recording.launches - fills, calls.get() * replay.launches() as u64);
    meets_precision("recording");
    for _ in 0..4 {
        crate::reset_launch_counters();
        let start = std::time::Instant::now();
        replay.replay();
        run.borrow().synchronize();
        let elapsed = start.elapsed();
        let counters = crate::launch_counters();
        println!("REPLAY replay     elapsed={:.1}ms", elapsed.as_secs_f64() * 1e3);
        // A graph replay issues no launch of its own: the counters report it as a replay.
        assert_eq!(
            (counters.launches, counters.bytes, counters.allocations, counters.replays),
            (0, 0, 0, 1)
        );
        meets_precision("replay");
    }
    replay.check();
    meets_precision("check");
}

/// Slot encoding on the conjugate-invariant ring, staged through the host:
/// the plaintexts are those of the portable backend, limb for limb, and
/// decode to the encoded values. (The upstream conjugate-invariant CKKS suite
/// reads backend allocations as host slices, which a device backend does not have.)
#[test]
fn conjugate_invariant_encoding_matches_portable() {
    use poulpy_ckks::{
        GLWEPlaintextInfos, GLWEPlaintextMeta, Scale, SetCKKSInfos, SlotsKind,
        api::{CKKSEncodingHostOps, CKKSEncodingOps},
        layouts::CKKSPlaintextAlloc,
    };
    use poulpy_core::layouts::GLWEToBackendRef;
    use poulpy_hal::{
        api::{ModuleN, ScratchOwnedAlloc},
        layouts::{Backend, HostBytesBackend, ScratchOwned},
    };

    /// The limbs of the plaintext and the values it decodes to.
    type Encoded = (Vec<u8>, Vec<f64>);

    fn encode<BE>(module: &Module<BE>, slots: usize, re: &[f64]) -> Encoded
    where
        BE: Backend<ZnxWord = i64>,
        Module<BE>: ModuleN
            + CKKSPlaintextAlloc<BE>
            + CKKSEncodingOps<BE, f64, ConjugateInvariant>
            + CKKSEncodingHostOps<BE, f64, ConjugateInvariant>,
        ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
    {
        let bytes =
            <Module<BE> as CKKSEncodingHostOps<BE, f64, ConjugateInvariant>>::ckks_encoding_host_tmp_bytes(module, module.n());
        let mut scratch = ScratchOwned::<BE>::alloc(bytes);
        let mut pt = module.ckks_plaintext_alloc_from_slots::<ConjugateInvariant>(slots, 19usize.into(), 76usize.into());
        pt.set_meta(GLWEPlaintextMeta {
            scale: Scale::Log(40),
            ..Default::default()
        });
        let im = vec![0.25; slots];
        module
            .ckks_encode_slots_host_into(&mut pt, re, &im, &mut scratch.arena())
            .unwrap();
        assert_eq!(pt.slots(), SlotsKind::Real);
        let (mut got_re, mut got_im) = (vec![0.0; slots], vec![1.0; slots]);
        module
            .ckks_decode_slots_host_into(&pt, &mut got_re, &mut got_im, &mut scratch.arena())
            .unwrap();
        assert!(got_im.iter().all(|&value| value == 0.0));
        let host = pt.to_host_owned::<BE>();
        let limbs = GLWEToBackendRef::<HostBytesBackend, ConjugateInvariant>::to_backend_ref(&host);
        (limbs.data().data().to_vec(), got_re)
    }

    let n = 64;
    let device = Module::<crate::NTT4x30Gpu<super::Runtime>>::new(n);
    let portable = Module::<NTT4x30Portable>::new(n);
    // A vector plaintext has the degree of its slots on this ring, at least the backend's minimum.
    let min_log_slots = <crate::NTT4x30Gpu<super::Runtime> as Backend>::MIN_DEGREE.ilog2();
    for log_slots in min_log_slots..=n.ilog2() {
        let slots = 1usize << log_slots;
        let re: Vec<f64> = (0..slots).map(|i| ((17 * i + 3) % 31) as f64 / 37.0).collect();
        let (have, have_re) = encode(&device, slots, &re);
        let (want, want_re) = encode(&portable, slots, &re);
        assert!(have == want, "plaintexts differ at {slots} slots");
        assert_eq!(have_re, want_re, "decoded values differ at {slots} slots");
        for (got, expected) in have_re.iter().zip(&re) {
            assert!((got - expected).abs() < 1e-8);
        }
    }
}

/// The CKKS client runs on the device: the host uploads the slots to encrypt, reads the verdict of their range check and
/// reads the decrypted ones, and nothing else once the first encoding and decoding have their tables.
#[test]
fn client_stays_on_the_device() {
    use super::host_events;
    use poulpy_ckks::{
        CKKSModuleInfos, GLWEPlaintextMeta, Scale, SetCKKSInfos,
        api::{CKKSDecryptOps, CKKSEncodingHostOps, CKKSEncryptOps},
        layouts::{CKKSCiphertextAlloc, CKKSPlaintextAlloc},
    };
    use poulpy_core::{
        api::{GLWESecretPreparedFactory, GLWESecretSampling},
        layouts::{GLWELayout, GLWESecretAlloc},
    };
    use poulpy_hal::{
        api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
        layouts::ScratchOwned,
    };

    let (n, base2k, k) = (1usize << 14, 52usize, 156usize);
    let module = Module::<Gpu>::new(n as u64);
    let slots = module.ckks_max_slots::<Standard>();
    let layout = GLWELayout {
        n: n.into(),
        base2k: base2k.into(),
        k: k.into(),
        rank: 1usize.into(),
    };
    let meta = GLWEPlaintextMeta {
        scale: Scale::Log(45),
        ..Default::default()
    };
    let mut pt = module.ckks_plaintext_alloc_from_slots::<Standard>(slots, base2k.into(), (2 * base2k).into());
    pt.set_meta(meta);
    let mut ct = module.ckks_ciphertext_alloc_from_glwe_infos::<_, Standard>(&layout);
    let mut scratch = ScratchOwned::<Gpu>::alloc(
        CKKSEncodingHostOps::<Gpu, f64>::ckks_encoding_host_tmp_bytes(&module, slots)
            .max(CKKSEncryptOps::<Gpu, Standard>::ckks_encrypt_sk_tmp_bytes(&module, &ct))
            .max(CKKSDecryptOps::<Gpu, Standard>::ckks_decrypt_tmp_bytes(&module, &pt, &ct)),
    );

    let mut sk = module.glwe_secret_prepared_alloc(1usize.into());
    let events = host_events(|| {
        let mut secret = module.glwe_secret_alloc(1usize.into());
        module.glwe_secret_fill_ternary_hw(&mut secret, 192, &mut module.source([1; 32]));
        module.glwe_secret_prepare(&mut sk, &secret);
    });
    assert_eq!(events, (0, 0, 0), "secret");

    let re: Vec<f64> = (0..slots).map(|i| (i as f64).cos()).collect();
    let im: Vec<f64> = (0..slots).map(|i| (i as f64).sin()).collect();
    let (mut re_out, mut im_out) = (vec![0.0f64; slots], vec![0.0f64; slots]);
    for tables in [false, true] {
        let events = host_events(|| {
            let scratch = &mut scratch.borrow();
            module.ckks_encode_slots_host_into(&mut pt, &re, &im, scratch).unwrap();
            let (mut xe, mut xa) = (module.source([2; 32]), module.source([3; 32]));
            module.ckks_encrypt_sk(&mut ct, &pt, &sk, &mut xe, &mut xa, scratch).unwrap();
        });
        assert!(!tables || events == (1, 2, 0), "encryption: {events:?}");
        let events = host_events(|| {
            let scratch = &mut scratch.borrow();
            module.ckks_decrypt(&mut pt, &ct, &sk, scratch).unwrap();
            module
                .ckks_decode_slots_host_into(&pt, &mut re_out, &mut im_out, scratch)
                .unwrap();
        });
        assert!(!tables || events == (2, 0, 0), "decryption: {events:?}");
    }
    let error = (re.iter().zip(&re_out).chain(im.iter().zip(&im_out)))
        .map(|(want, got)| (want - got).abs())
        .fold(0.0, f64::max);
    assert!(error < f64::exp2(-30.0), "largest error {error}");
}

#[test]
fn codec_uses_the_queried_arena() {
    use poulpy_ckks::{GLWEPlaintextMeta, Scale, SetCKKSInfos, api::CKKSEncodingHostOps, layouts::CKKSPlaintextAlloc};
    use poulpy_hal::{
        api::ScratchOwnedAlloc,
        layouts::{Backend, ScratchOwned},
    };

    let slots = 32;
    let module = Module::<Gpu>::new(2 * slots as u64);
    let mut pt = module.ckks_plaintext_alloc_from_slots::<Standard>(slots, 19usize.into(), 57usize.into());
    pt.set_meta(GLWEPlaintextMeta {
        scale: Scale::Log(32),
        ..Default::default()
    });
    let bytes = CKKSEncodingHostOps::<Gpu, f64>::ckks_encoding_host_tmp_bytes(&module, slots);
    let mut scratch = ScratchOwned::<Gpu>::alloc(bytes);
    let (re, im) = ([0.75; 32], [-0.5; 32]);
    let (mut out_re, mut out_im) = ([0.0; 32], [0.0; 32]);
    // Run once to populate the immutable transform tables before counting allocations.
    for warm in [false, true] {
        let poison = vec![0xa5; Gpu::len_bytes(&scratch.data)];
        Gpu::copy_from_host(&mut scratch.data, &poison);
        let before = snapshot::<Gpu, _, Standard>(&pt);
        let mut short = scratch.arena().split_at(bytes - 1).0;
        assert!(module.ckks_encode_slots_host_into(&mut pt, &re, &im, &mut short).is_err());
        assert!(
            module
                .ckks_decode_slots_host_into(&pt, &mut out_re, &mut out_im, &mut short)
                .is_err()
        );
        assert_eq!(snapshot::<Gpu, _, Standard>(&pt), before);
        assert_eq!(Gpu::to_host_bytes(&scratch.data), poison);
        let mut exact = scratch.arena().split_at(bytes).0;
        let tracer = crate::runtime::Tracer::start(false);
        module.ckks_encode_slots_host_into(&mut pt, &re, &im, &mut exact).unwrap();
        module
            .ckks_decode_slots_host_into(&pt, &mut out_re, &mut out_im, &mut exact)
            .unwrap();
        let (trace, _) = tracer.finish();
        if warm {
            assert_eq!(trace.host.allocations, 0);
        }
        assert_eq!((out_re, out_im), (re, im));
        let fft_len = 2 * slots * size_of::<f64>();
        let fft_start = Gpu::scratch_aligned(fft_len);
        let used = Gpu::to_host_bytes(&scratch.data);
        assert!(used[fft_start..fft_start + fft_len].iter().all(|&b| b == 0));
        assert_eq!(&used[bytes - 4..bytes], &[0; 4]);
        assert_eq!(used[bytes..], poison[bytes..]);
    }
}

#[test]
fn host_fallback_wipes_stages_on_success_and_refusal() {
    use poulpy_ckks::{GLWEPlaintextMeta, Scale, SetCKKSInfos, api::CKKSEncodingHostOps, layouts::CKKSPlaintextAlloc};
    use poulpy_hal::{api::ScratchOwnedAlloc, layouts::ScratchOwned};
    let module = Module::<Gpu>::new(64);
    let mut pt = module.ckks_plaintext_alloc_from_slots::<Standard>(32, 63usize.into(), 63usize.into());
    pt.set_meta(GLWEPlaintextMeta {
        scale: Scale::Log(26),
        ..Default::default()
    });
    let mut scratch = ScratchOwned::<Gpu>::alloc(CKKSEncodingHostOps::<Gpu, f64>::ckks_encoding_host_tmp_bytes(&module, 32));
    let wiped = &crate::ckks_impl::WIPED_HOST_STAGES;
    for value in [0.5, f64::NAN] {
        let before = snapshot::<Gpu, _, Standard>(&pt);
        wiped.set(0);
        let result = module.ckks_encode_slots_host_into(&mut pt, &[value; 32], &[-0.25; 32], &mut scratch.arena());
        assert_eq!(result.is_err(), value.is_nan());
        assert_eq!(wiped.get(), 2, "both scalar and limb staging allocations must be erased");
        if value.is_nan() {
            assert_eq!(snapshot::<Gpu, _, Standard>(&pt), before);
        }
    }
}
