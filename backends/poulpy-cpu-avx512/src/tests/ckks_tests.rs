/// The small S2C-first and C2S-first presets at their 52-bit radix, the bootstrap key plan and the
/// conjugate-invariant bootstrap refusals, by default.
mod small_bootstrapping_presets {
    use poulpy_ckks::test_suite::presets::{
        bootstrapping_plan_keys_match_context, ci_bootstrap_refuses_invalid_inputs, small_c2s_preset_meets_precision,
        small_s2c_preset_meets_precision, test_bootstrapping_key_set_serialization,
    };

    #[test]
    fn ntt4x30_bootstrapping_plan_keys_match_context() {
        bootstrapping_plan_keys_match_context::<crate::NTT4x30Avx512>();
    }

    #[test]
    fn ntt4x30_bootstrapping_key_set_serialization() {
        test_bootstrapping_key_set_serialization::<crate::NTT4x30Avx512>();
    }

    /// The bootstrapping keys of the portable backend from the same seeds.
    #[test]
    fn ntt4x30_bootstrapping_keys_match_portable() {
        poulpy_ckks::test_suite::presets::test_bootstrapping_keys_parity::<
            poulpy_cpu_portable::NTT4x30Portable,
            crate::NTT4x30Avx512,
        >(|_, run| run());
    }

    /// This backend generates the SHIP keys of the portable backend.
    #[test]
    fn ship_keys_parity() {
        poulpy_ckks::test_suite::ship::test_ship_keys_parity::<poulpy_cpu_portable::NTT4x30Portable, crate::NTT4x30Avx512>(
            |_, run| run(),
        );
    }

    #[test]
    fn ntt4x30_ci_bootstrap_refuses_invalid_inputs() {
        ci_bootstrap_refuses_invalid_inputs::<crate::NTT4x30Avx512>();
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    fn ntt4x30_rayon_ci_bootstrap_refuses_invalid_inputs() {
        ci_bootstrap_refuses_invalid_inputs::<crate::NTT4x30Avx512Rayon>();
    }

    #[test]
    fn ntt4x30_small_s2c_preset_meets_precision() {
        small_s2c_preset_meets_precision::<crate::NTT4x30Avx512>();
    }

    #[test]
    fn ntt4x30_small_c2s_preset_meets_precision() {
        small_c2s_preset_meets_precision::<crate::NTT4x30Avx512>();
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    fn ntt4x30_rayon_small_c2s_preset_meets_precision() {
        small_c2s_preset_meets_precision::<crate::NTT4x30Avx512Rayon>();
    }

    #[test]
    fn ntt4x30_ckks_coeffs_mask() {
        poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask::<crate::NTT4x30Avx512>();
    }

    #[test]
    fn ntt4x30_ckks_bootstrap_eval_mod_exponential() {
        poulpy_ckks::test_suite::presets::test_ckks_bootstrap_eval_mod_exponential::<crate::NTT4x30Avx512>();
    }

    #[test]
    fn ntt4x30_ckks_coeffs_mask_rejects_invalid_inputs() {
        poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask_rejects_invalid_inputs::<crate::NTT4x30Avx512>();
    }

    #[test]
    fn ntt4x30_ckks_coeffs_mask_subring() {
        poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask_subring::<crate::NTT4x30Avx512>();
    }

    #[test]
    fn ntt4x30_merged_s2c_factor() {
        poulpy_ckks::test_suite::presets::test_merged_s2c_factor::<crate::NTT4x30Avx512>();
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    fn ntt4x30_rayon_ckks_coeffs_mask() {
        poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask::<crate::NTT4x30Avx512Rayon>();
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    fn ntt4x30_rayon_ckks_bootstrap_eval_mod_exponential() {
        poulpy_ckks::test_suite::presets::test_ckks_bootstrap_eval_mod_exponential::<crate::NTT4x30Avx512Rayon>();
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    fn ntt4x30_rayon_ckks_coeffs_mask_rejects_invalid_inputs() {
        poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask_rejects_invalid_inputs::<crate::NTT4x30Avx512Rayon>();
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    fn ntt4x30_rayon_ckks_coeffs_mask_subring() {
        poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask_subring::<crate::NTT4x30Avx512Rayon>();
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    fn ntt4x30_rayon_merged_s2c_factor() {
        poulpy_ckks::test_suite::presets::test_merged_s2c_factor::<crate::NTT4x30Avx512Rayon>();
    }
}

#[cfg(feature = "enable-ifma")]
mod bootstrapping_presets {
    use poulpy_ckks::{
        layouts::EvalModRing,
        test_suite::presets::{BOOTSTRAP_FAILURE_BITS, bootstrapping_presets_meet_precision, preset_for_backend},
    };
    use poulpy_core::security::ValidateSecurity;

    #[test]
    fn ifma_radix() {
        let presets = poulpy_ckks::presets::bootstrapping::all().unwrap().into_iter();
        for preset in presets.filter(|preset| preset.plan().eval_mod_ring() == EvalModRing::Standard) {
            let ntt = preset.max_backend_base2k::<crate::NTT4x30Avx512>(BOOTSTRAP_FAILURE_BITS);
            let max = preset.max_backend_base2k::<crate::NTT3x42Ifma>(BOOTSTRAP_FAILURE_BITS);
            // Six extra CRT bits buy three radix bits, sometimes four with fewer limbs.
            assert!((ntt + 3..=ntt + 4).contains(&max));
            let adapted = preset_for_backend::<crate::NTT3x42Ifma>(&preset).unwrap();
            assert_eq!(adapted.base2k(), max);
            // Building the adapted preset validated its keys at the new radix.
            assert_eq!(adapted.validate_security_128(adapted.dense_secret()), Ok(()));
        }
    }

    #[test]
    #[ignore = "full logN16 bootstrapping presets"]
    fn ifma() {
        bootstrapping_presets_meet_precision::<crate::NTT3x42Ifma>();
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    #[ignore = "full logN16 bootstrapping presets"]
    fn ifma_rayon() {
        bootstrapping_presets_meet_precision::<crate::NTT3x42IfmaRayon>();
    }
}

mod replicated_bootstrapping_presets {
    use poulpy_ckks::test_suite::presets::test_ckks_bootstrap_replicated_presets_with_client;
    // FFT64 backends do not register it: no FFT64 radix is measured against the replicated presets.

    #[test]
    #[ignore = "full logN14 to logN16 replicated bootstrapping presets"]
    fn ntt4x30() {
        test_ckks_bootstrap_replicated_presets_with_client::<crate::NTT4x30Avx512, crate::NTT4x30Avx512>(52);
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    #[ignore = "full logN14 to logN16 replicated bootstrapping presets"]
    fn ntt4x30_rayon() {
        test_ckks_bootstrap_replicated_presets_with_client::<crate::NTT4x30Avx512Rayon, crate::NTT4x30Avx512Rayon>(52);
    }

    #[cfg(feature = "enable-ifma")]
    #[test]
    #[ignore = "full logN14 to logN16 replicated bootstrapping presets"]
    fn ifma() {
        test_ckks_bootstrap_replicated_presets_with_client::<crate::NTT3x42Ifma, crate::NTT3x42Ifma>(52);
    }

    #[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
    #[test]
    #[ignore = "full logN14 to logN16 replicated bootstrapping presets"]
    fn ifma_rayon() {
        test_ckks_bootstrap_replicated_presets_with_client::<crate::NTT3x42IfmaRayon, crate::NTT3x42IfmaRayon>(52);
    }
}

// Paired OEP validation. Serial backends follow AVX -> AVX-512 -> IFMA.
// Rayon backends validate against their serial counterparts.
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_fft64avx512_f64,
    backend_ref = poulpy_cpu_avx::FFT64Avx,
    backend_test = crate::FFT64Avx512,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 19, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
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

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_fft64avx512_quad,
    backend_ref = poulpy_cpu_avx::FFT64Avx,
    backend_test = crate::FFT64Avx512,
    scalar = poulpy_ckks::Quad,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 19, ..poulpy_ckks::test_suite::BASE52_PARAMS_QUAD },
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
    mod ckks_parity_fft64avx512_encryption,
    backend_ref = poulpy_cpu_avx::FFT64Avx,
    backend_test = crate::FFT64Avx512,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt4x30avx512_f64,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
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

// Keys of two limbs per digit, as the presets build them, whose first-factor switches the fused kernels sum in one pass.
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt4x30avx512_dsize2,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Avx512,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 52, dsize: 2, ..poulpy_ckks::test_suite::BASE52_PARAMS_F64 },
    ring_free_tests = {
        bootstrapping => poulpy_ckks::test_suite::parity::test_bootstrapping_parity,
    }
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt4x30avx512_quad,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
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

poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ntt4x30avx512_encryption,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-ifma")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt3x42ifma_f64,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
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

#[cfg(feature = "enable-ifma")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt3x42ifma_quad,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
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

#[cfg(feature = "enable-ifma")]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ntt3x42ifma_encryption,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_fft64avx512rayon_f64,
    backend_ref = crate::FFT64Avx512,
    backend_test = crate::FFT64Avx512Rayon,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 19, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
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

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_fft64avx512rayon_quad,
    backend_ref = crate::FFT64Avx512,
    backend_test = crate::FFT64Avx512Rayon,
    scalar = poulpy_ckks::Quad,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 19, ..poulpy_ckks::test_suite::BASE52_PARAMS_QUAD },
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

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_fft64avx512rayon_encryption,
    backend_ref = crate::FFT64Avx512,
    backend_test = crate::FFT64Avx512Rayon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt4x30avx512rayon_f64,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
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

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt4x30avx512rayon_quad,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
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

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ntt4x30avx512rayon_encryption,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt3x42ifmarayon_f64,
    backend_ref = crate::NTT3x42Ifma,
    backend_test = crate::NTT3x42IfmaRayon,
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

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt3x42ifmarayon_quad,
    backend_ref = crate::NTT3x42Ifma,
    backend_test = crate::NTT3x42IfmaRayon,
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

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ntt3x42ifmarayon_encryption,
    backend_ref = crate::NTT3x42Ifma,
    backend_test = crate::NTT3x42IfmaRayon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

// Explicit rank-2 contracts. A caller can select another supported rank through params.
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_fft64avx512_rank2,
    backend_ref = poulpy_cpu_avx::FFT64Avx,
    backend_test = crate::FFT64Avx512,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 19, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    },
    ring_free_tests = {
        imag => poulpy_ckks::test_suite::parity::test_imag_parity,
        conjugate => poulpy_ckks::test_suite::parity::test_conjugate_parity,
    }
}

poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_fft64avx512_encryption_rank2,
    backend_ref = poulpy_cpu_avx::FFT64Avx,
    backend_test = crate::FFT64Avx512,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt4x30avx512_rank2,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 52, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    },
    ring_free_tests = {
        imag => poulpy_ckks::test_suite::parity::test_imag_parity,
        conjugate => poulpy_ckks::test_suite::parity::test_conjugate_parity,
    }
}

poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ntt4x30avx512_encryption_rank2,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-ifma")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt3x42ifma_rank2,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 52, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    },
    ring_free_tests = {
        imag => poulpy_ckks::test_suite::parity::test_imag_parity,
        conjugate => poulpy_ckks::test_suite::parity::test_conjugate_parity,
    }
}

#[cfg(feature = "enable-ifma")]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ntt3x42ifma_encryption_rank2,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_fft64avx512rayon_rank2,
    backend_ref = crate::FFT64Avx512,
    backend_test = crate::FFT64Avx512Rayon,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 19, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    },
    ring_free_tests = {
        imag => poulpy_ckks::test_suite::parity::test_imag_parity,
        conjugate => poulpy_ckks::test_suite::parity::test_conjugate_parity,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_fft64avx512rayon_encryption_rank2,
    backend_ref = crate::FFT64Avx512,
    backend_test = crate::FFT64Avx512Rayon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt4x30avx512rayon_rank2,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 52, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    },
    ring_free_tests = {
        imag => poulpy_ckks::test_suite::parity::test_imag_parity,
        conjugate => poulpy_ckks::test_suite::parity::test_conjugate_parity,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ntt4x30avx512rayon_encryption_rank2,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt3x42ifmarayon_rank2,
    backend_ref = crate::NTT3x42Ifma,
    backend_test = crate::NTT3x42IfmaRayon,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 52, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    },
    ring_free_tests = {
        imag => poulpy_ckks::test_suite::parity::test_imag_parity,
        conjugate => poulpy_ckks::test_suite::parity::test_conjugate_parity,
    }
}

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ntt3x42ifmarayon_encryption_rank2,
    backend_ref = crate::NTT3x42Ifma,
    backend_test = crate::NTT3x42IfmaRayon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

// The same pairs run the ring-generic suites on the conjugate-invariant ring.
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_fft64avx512_f64,
    backend_ref = poulpy_cpu_avx::FFT64Avx,
    backend_test = crate::FFT64Avx512,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 19, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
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
    }
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_fft64avx512_quad,
    backend_ref = poulpy_cpu_avx::FFT64Avx,
    backend_test = crate::FFT64Avx512,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    scalar = poulpy_ckks::Quad,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 19, ..poulpy_ckks::test_suite::BASE52_PARAMS_QUAD },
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
    }
}

poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_fft64avx512_encryption,
    backend_ref = poulpy_cpu_avx::FFT64Avx,
    backend_test = crate::FFT64Avx512,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30avx512_f64,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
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
    }
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30avx512_quad,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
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
    }
}

poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30avx512_encryption,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-ifma")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt3x42ifma_f64,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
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
    }
}

#[cfg(feature = "enable-ifma")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt3x42ifma_quad,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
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
    }
}

#[cfg(feature = "enable-ifma")]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_ntt3x42ifma_encryption,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_fft64avx512rayon_f64,
    backend_ref = crate::FFT64Avx512,
    backend_test = crate::FFT64Avx512Rayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 19, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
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
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_fft64avx512rayon_quad,
    backend_ref = crate::FFT64Avx512,
    backend_test = crate::FFT64Avx512Rayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    scalar = poulpy_ckks::Quad,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 19, ..poulpy_ckks::test_suite::BASE52_PARAMS_QUAD },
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
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_fft64avx512rayon_encryption,
    backend_ref = crate::FFT64Avx512,
    backend_test = crate::FFT64Avx512Rayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30avx512rayon_f64,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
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
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30avx512rayon_quad,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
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
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30avx512rayon_encryption,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt3x42ifmarayon_f64,
    backend_ref = crate::NTT3x42Ifma,
    backend_test = crate::NTT3x42IfmaRayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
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
    }
}

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt3x42ifmarayon_quad,
    backend_ref = crate::NTT3x42Ifma,
    backend_test = crate::NTT3x42IfmaRayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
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
    }
}

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_ntt3x42ifmarayon_encryption,
    backend_ref = crate::NTT3x42Ifma,
    backend_test = crate::NTT3x42IfmaRayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_fft64avx512_rank2,
    backend_ref = poulpy_cpu_avx::FFT64Avx,
    backend_test = crate::FFT64Avx512,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 19, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    }
}

poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_fft64avx512_encryption_rank2,
    backend_ref = poulpy_cpu_avx::FFT64Avx,
    backend_test = crate::FFT64Avx512,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30avx512_rank2,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 52, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    }
}

poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30avx512_encryption_rank2,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT4x30Avx512,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-ifma")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt3x42ifma_rank2,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 52, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    }
}

#[cfg(feature = "enable-ifma")]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_ntt3x42ifma_encryption_rank2,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT3x42Ifma,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_fft64avx512rayon_rank2,
    backend_ref = crate::FFT64Avx512,
    backend_test = crate::FFT64Avx512Rayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 19, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_fft64avx512rayon_encryption_rank2,
    backend_ref = crate::FFT64Avx512,
    backend_test = crate::FFT64Avx512Rayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30avx512rayon_rank2,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 52, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    }
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30avx512rayon_encryption_rank2,
    backend_ref = crate::NTT4x30Avx512,
    backend_test = crate::NTT4x30Avx512Rayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt3x42ifmarayon_rank2,
    backend_ref = crate::NTT3x42Ifma,
    backend_test = crate::NTT3x42IfmaRayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 52, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
    tests = {
        arithmetic => poulpy_ckks::test_suite::parity::test_arithmetic_parity,
        multiplication => poulpy_ckks::test_suite::parity::test_multiplication_parity,
        rotate => poulpy_ckks::test_suite::parity::test_rotate_parity,
        replicated => poulpy_ckks::test_suite::parity::test_replicated_parity,
    }
}

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_ckks::ckks_encryption_parity_test_suite! {
    mod ckks_parity_ci_ntt3x42ifmarayon_encryption_rank2,
    backend_ref = crate::NTT3x42Ifma,
    backend_test = crate::NTT3x42IfmaRayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ifma_prepared_large,
    backend_ref = poulpy_cpu_avx::NTT4x30Avx,
    backend_test = crate::NTT3x42IfmaRayon,
    scalar = f64,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 1 << 16, base2k: 52, rank: 1, ..poulpy_ckks::test_suite::BASE52_PARAMS_F64 },
    ring_free_tests = {
        multiplication => poulpy_ckks::test_suite::parity::test_prepared_multiplication_parity,
    }
}
