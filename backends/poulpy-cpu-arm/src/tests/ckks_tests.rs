#[test]
fn ntt4x30_neon_bootstrapping_plan_keys_match_context() {
    poulpy_ckks::test_suite::presets::bootstrapping_plan_keys_match_context::<crate::NTT4x30Neon>();
}

#[test]
fn ntt4x30_neon_bootstrapping_key_set_serialization() {
    poulpy_ckks::test_suite::presets::test_bootstrapping_key_set_serialization::<crate::NTT4x30Neon>();
}

/// The bootstrapping keys of the portable backend from the same seeds.
#[test]
fn ntt4x30_neon_bootstrapping_keys_match_portable() {
    poulpy_ckks::test_suite::presets::test_bootstrapping_keys_parity::<poulpy_cpu_portable::NTT4x30Portable, crate::NTT4x30Neon>(
        |_, run| run(),
    );
}

/// This backend generates the SHIP keys of the portable backend.
#[test]
fn ship_keys_parity() {
    poulpy_ckks::test_suite::ship::test_ship_keys_parity::<poulpy_cpu_portable::NTT4x30Portable, crate::NTT4x30Neon>(|_, run| {
        run()
    });
}

#[test]
fn ntt4x30_neon_small_s2c_preset_meets_precision() {
    poulpy_ckks::test_suite::presets::small_s2c_preset_meets_precision::<crate::NTT4x30Neon>();
}

#[test]
fn ntt4x30_neon_small_c2s_preset_meets_precision() {
    poulpy_ckks::test_suite::presets::small_c2s_preset_meets_precision::<crate::NTT4x30Neon>();
}

/// Keys and ciphertexts from a portable client: the transfers both ways between two backends.
#[test]
fn ntt4x30_neon_small_s2c_preset_meets_precision_with_portable_client() {
    poulpy_ckks::test_suite::presets::small_s2c_preset_meets_precision_with_client::<
        crate::NTT4x30Neon,
        poulpy_cpu_portable::NTT4x30Portable,
    >();
}

#[test]
fn ntt4x30_neon_ci_bootstrap_refuses_invalid_inputs() {
    poulpy_ckks::test_suite::presets::ci_bootstrap_refuses_invalid_inputs::<crate::NTT4x30Neon>();
}

#[test]
fn ntt4x30_neon_ckks_coeffs_mask() {
    poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask::<crate::NTT4x30Neon>();
}

#[test]
fn ntt4x30_neon_ckks_bootstrap_eval_mod_exponential() {
    poulpy_ckks::test_suite::presets::test_ckks_bootstrap_eval_mod_exponential::<crate::NTT4x30Neon>();
}

#[test]
fn ntt4x30_neon_ckks_coeffs_mask_rejects_invalid_inputs() {
    poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask_rejects_invalid_inputs::<crate::NTT4x30Neon>();
}

#[test]
fn ntt4x30_neon_ckks_coeffs_mask_subring() {
    poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask_subring::<crate::NTT4x30Neon>();
}

#[test]
fn ntt4x30_neon_merged_s2c_factor() {
    poulpy_ckks::test_suite::presets::test_merged_s2c_factor::<crate::NTT4x30Neon>();
}

#[cfg(feature = "enable-rayon")]
#[test]
fn ntt4x30_neon_rayon_ckks_coeffs_mask() {
    poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask::<crate::NTT4x30NeonRayon>();
}

#[cfg(feature = "enable-rayon")]
#[test]
fn ntt4x30_neon_rayon_ckks_bootstrap_eval_mod_exponential() {
    poulpy_ckks::test_suite::presets::test_ckks_bootstrap_eval_mod_exponential::<crate::NTT4x30NeonRayon>();
}

#[cfg(feature = "enable-rayon")]
#[test]
fn ntt4x30_neon_rayon_ckks_coeffs_mask_rejects_invalid_inputs() {
    poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask_rejects_invalid_inputs::<crate::NTT4x30NeonRayon>();
}

#[cfg(feature = "enable-rayon")]
#[test]
fn ntt4x30_neon_rayon_ckks_coeffs_mask_subring() {
    poulpy_ckks::test_suite::presets::test_ckks_coeffs_mask_subring::<crate::NTT4x30NeonRayon>();
}

#[cfg(feature = "enable-rayon")]
#[test]
fn ntt4x30_neon_rayon_merged_s2c_factor() {
    poulpy_ckks::test_suite::presets::test_merged_s2c_factor::<crate::NTT4x30NeonRayon>();
}

#[cfg(feature = "enable-rayon")]
#[test]
fn ntt4x30_neon_rayon_ci_bootstrap_refuses_invalid_inputs() {
    poulpy_ckks::test_suite::presets::ci_bootstrap_refuses_invalid_inputs::<crate::NTT4x30NeonRayon>();
}

#[cfg(feature = "enable-rayon")]
#[test]
fn ntt4x30_neon_rayon_small_c2s_preset_meets_precision() {
    poulpy_ckks::test_suite::presets::small_c2s_preset_meets_precision::<crate::NTT4x30NeonRayon>();
}

/// Full logN14 to logN16 bootstraps per preset: slow, so opt in with `--ignored`.
mod bootstrapping_presets {
    #[cfg(feature = "enable-rayon")]
    use poulpy_ckks::test_suite::presets::bootstrapping_presets_meet_precision;
    use poulpy_ckks::test_suite::presets::bootstrapping_presets_meet_precision_with_client;
    use poulpy_ckks::test_suite::presets::test_ckks_bootstrap_replicated_presets_with_client;

    /// Keys and ciphertexts come from another backend and reach the evaluated one by transfer.
    #[test]
    #[ignore = "full logN16 bootstrapping presets with a portable client"]
    fn ntt4x30_neon_with_portable_client() {
        bootstrapping_presets_meet_precision_with_client::<crate::NTT4x30Neon, poulpy_cpu_portable::NTT4x30Portable>();
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    #[ignore = "full logN16 bootstrapping presets"]
    fn ntt4x30_neon_rayon() {
        bootstrapping_presets_meet_precision::<crate::NTT4x30NeonRayon>();
    }

    // FFT64 types do not run the replicated presets: no FFT64 radix is measured against them.
    #[test]
    #[ignore = "full logN14 to logN16 replicated bootstrapping presets with a portable client"]
    fn ntt4x30_neon_replicated_with_portable_client() {
        test_ckks_bootstrap_replicated_presets_with_client::<crate::NTT4x30Neon, poulpy_cpu_portable::NTT4x30Portable>(52);
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    #[ignore = "full logN14 to logN16 replicated bootstrapping presets"]
    fn ntt4x30_neon_rayon_replicated() {
        test_ckks_bootstrap_replicated_presets_with_client::<crate::NTT4x30NeonRayon, crate::NTT4x30NeonRayon>(52);
    }
}

// Paired OEP validation. Serial backends validate against portable implementations;
// Rayon backends validate against their serial counterparts.
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_fft64neon_f64,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64Neon,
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
    mod ckks_parity_fft64neon_quad,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64Neon,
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
    mod ckks_parity_fft64neon_encryption,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64Neon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt4x30neon_f64,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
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

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt4x30neon_quad,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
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
    mod ckks_parity_ntt4x30neon_encryption,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::NTT4x30Neon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_fft64neonrayon_f64,
    backend_ref = crate::FFT64Neon,
    backend_test = crate::FFT64NeonRayon,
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
    mod ckks_parity_fft64neonrayon_quad,
    backend_ref = crate::FFT64Neon,
    backend_test = crate::FFT64NeonRayon,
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
    mod ckks_parity_fft64neonrayon_encryption,
    backend_ref = crate::FFT64Neon,
    backend_test = crate::FFT64NeonRayon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt4x30neonrayon_f64,
    backend_ref = crate::NTT4x30Neon,
    backend_test = crate::NTT4x30NeonRayon,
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
    mod ckks_parity_ntt4x30neonrayon_quad,
    backend_ref = crate::NTT4x30Neon,
    backend_test = crate::NTT4x30NeonRayon,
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
    mod ckks_parity_ntt4x30neonrayon_encryption,
    backend_ref = crate::NTT4x30Neon,
    backend_test = crate::NTT4x30NeonRayon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

// Explicit rank-2 contracts. A caller can select another supported rank through params.
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_fft64neon_rank2,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64Neon,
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
    mod ckks_parity_fft64neon_encryption_rank2,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64Neon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt4x30neon_rank2,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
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
    mod ckks_parity_ntt4x30neon_encryption_rank2,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::NTT4x30Neon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_fft64neonrayon_rank2,
    backend_ref = crate::FFT64Neon,
    backend_test = crate::FFT64NeonRayon,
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
    mod ckks_parity_fft64neonrayon_encryption_rank2,
    backend_ref = crate::FFT64Neon,
    backend_test = crate::FFT64NeonRayon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ntt4x30neonrayon_rank2,
    backend_ref = crate::NTT4x30Neon,
    backend_test = crate::NTT4x30NeonRayon,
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
    mod ckks_parity_ntt4x30neonrayon_encryption_rank2,
    backend_ref = crate::NTT4x30Neon,
    backend_test = crate::NTT4x30NeonRayon,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

// The same pairs run the ring-generic suites on the conjugate-invariant ring.
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_fft64neon_f64,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64Neon,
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
    mod ckks_parity_ci_fft64neon_quad,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64Neon,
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
    mod ckks_parity_ci_fft64neon_encryption,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64Neon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30neon_f64,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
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
    mod ckks_parity_ci_ntt4x30neon_quad,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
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
    mod ckks_parity_ci_ntt4x30neon_encryption,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::NTT4x30Neon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_fft64neonrayon_f64,
    backend_ref = crate::FFT64Neon,
    backend_test = crate::FFT64NeonRayon,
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
    mod ckks_parity_ci_fft64neonrayon_quad,
    backend_ref = crate::FFT64Neon,
    backend_test = crate::FFT64NeonRayon,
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
    mod ckks_parity_ci_fft64neonrayon_encryption,
    backend_ref = crate::FFT64Neon,
    backend_test = crate::FFT64NeonRayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30neonrayon_f64,
    backend_ref = crate::NTT4x30Neon,
    backend_test = crate::NTT4x30NeonRayon,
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
    mod ckks_parity_ci_ntt4x30neonrayon_quad,
    backend_ref = crate::NTT4x30Neon,
    backend_test = crate::NTT4x30NeonRayon,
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
    mod ckks_parity_ci_ntt4x30neonrayon_encryption,
    backend_ref = crate::NTT4x30Neon,
    backend_test = crate::NTT4x30NeonRayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_fft64neon_rank2,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64Neon,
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
    mod ckks_parity_ci_fft64neon_encryption_rank2,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::FFT64Neon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30neon_rank2,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::NTT4x30Neon,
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
    mod ckks_parity_ci_ntt4x30neon_encryption_rank2,
    backend_ref = poulpy_cpu_portable::FFT64Portable,
    backend_test = crate::NTT4x30Neon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_fft64neonrayon_rank2,
    backend_ref = crate::FFT64Neon,
    backend_test = crate::FFT64NeonRayon,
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
    mod ckks_parity_ci_fft64neonrayon_encryption_rank2,
    backend_ref = crate::FFT64Neon,
    backend_test = crate::FFT64NeonRayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}

#[cfg(feature = "enable-rayon")]
poulpy_ckks::ckks_parity_test_suite! {
    mod ckks_parity_ci_ntt4x30neonrayon_rank2,
    backend_ref = crate::NTT4x30Neon,
    backend_test = crate::NTT4x30NeonRayon,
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
    mod ckks_parity_ci_ntt4x30neonrayon_encryption_rank2,
    backend_ref = crate::NTT4x30Neon,
    backend_test = crate::NTT4x30NeonRayon,
    ring = ::poulpy_hal::layouts::ConjugateInvariant,
    params = poulpy_ckks::test_suite::CKKSTestParams { n: 64, hw: 48, rank: 2, base2k: 12, ..poulpy_ckks::test_suite::BASE19_PARAMS_F64 },
}
