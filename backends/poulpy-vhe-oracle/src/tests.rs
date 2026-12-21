//! The proof suite of `poulpy-vhe` on each oracle, fed the values the portable backends compute.

/// The suite and the opening transfer of the oracle fed `$rounding`, on both rings of `$backend`.
macro_rules! oracle_test_suite {
    (mod $modname:ident, rounding = $rounding:ty, backend = $backend:ty, n = $n:expr, base2k = $base2k:expr $(,)?) => {
        mod $modname {
            poulpy_vhe::vhe_backend_test_suite!(
                mod standard,
                prover = crate::VHEOracle<$rounding>,
                params = (),
                backend = $backend,
                n = $n,
                base2k = $base2k,
            );

            poulpy_vhe::vhe_backend_test_suite!(
                mod invariant,
                prover = crate::VHEOracle<$rounding>,
                params = (),
                backend = $backend,
                ring = ::poulpy_hal::layouts::ConjugateInvariant,
                n = $n,
                base2k = $base2k,
            );

            poulpy_vhe::vhe_backend_transfer_test_suite!(
                mod transfer_standard,
                from = crate::VHEOracle<$rounding>,
                from_params = (),
                to = crate::VHEOracle<$rounding>,
                to_params = (),
                backend = $backend,
                n = $n,
                base2k = $base2k,
            );

            poulpy_vhe::vhe_backend_transfer_test_suite!(
                mod transfer_invariant,
                from = crate::VHEOracle<$rounding>,
                from_params = (),
                to = crate::VHEOracle<$rounding>,
                to_params = (),
                backend = $backend,
                ring = ::poulpy_hal::layouts::ConjugateInvariant,
                n = $n,
                base2k = $base2k,
            );
        }
    };
}

oracle_test_suite!(
    mod values_fft64portable,
    rounding = crate::Values,
    backend = ::poulpy_cpu_portable::FFT64Portable,
    n = 64,
    base2k = 12,
);

oracle_test_suite!(
    mod values_ntt4x30portable,
    rounding = crate::Values,
    backend = ::poulpy_cpu_portable::NTT4x30Portable,
    n = 32,
    base2k = 50,
);

oracle_test_suite!(
    mod sums_fft64portable,
    rounding = crate::Sums,
    backend = ::poulpy_cpu_portable::FFT64Portable,
    n = 64,
    base2k = 12,
);

oracle_test_suite!(
    mod sums_ntt4x30portable,
    rounding = crate::Sums,
    backend = ::poulpy_cpu_portable::NTT4x30Portable,
    n = 32,
    base2k = 50,
);

oracle_test_suite!(
    mod carries_fft64portable,
    rounding = crate::Carries,
    backend = ::poulpy_cpu_portable::FFT64Portable,
    n = 64,
    base2k = 12,
);

oracle_test_suite!(
    mod carries_ntt4x30portable,
    rounding = crate::Carries,
    backend = ::poulpy_cpu_portable::NTT4x30Portable,
    n = 32,
    base2k = 50,
);

/// The tests of the suite that draw noise, on a module that draws under Poseidon2: the suite's own draw under ChaCha8.
macro_rules! poseidon2_test_suite {
    (mod $modname:ident, backend = $backend:ty, n = $n:expr, base2k = $base2k:expr $(,)?) => {
        mod $modname {
            use poulpy_cpu_portable::Poseidon2;
            use poulpy_hal::layouts::{ConjugateInvariant, Module, Standard};
            use poulpy_vhe::test_suite::proof::{test_vhe_session_coins, test_vhe_session_derive, test_vhe_verify_encryption};

            use crate::{Carries, Sums, VHEOracle, Values};

            poseidon2_test_suite!(@each $backend, $n, $base2k,
                test_values_standard: Values, Standard;
                test_values_invariant: Values, ConjugateInvariant;
                test_sums_standard: Sums, Standard;
                test_sums_invariant: Sums, ConjugateInvariant;
                test_carries_standard: Carries, Standard;
                test_carries_invariant: Carries, ConjugateInvariant;
            );
        }
    };
    (@each $backend:ty, $n:expr, $base2k:expr, $($test:ident: $rounding:ty, $ring:ty;)*) => {
        $(
            #[test]
            fn $test() {
                let module = Module::<$backend>::with_prng::<Poseidon2>($n);
                test_vhe_verify_encryption::<VHEOracle<$rounding>, _, $ring>(&module, $base2k, &());
                test_vhe_session_coins::<VHEOracle<$rounding>, _, $ring>(&module, $base2k, &());
                test_vhe_session_derive::<VHEOracle<$rounding>, _, $ring>(&module, $base2k, &());
            }
        )*
    };
}

poseidon2_test_suite!(
    mod poseidon2_fft64portable,
    backend = ::poulpy_cpu_portable::FFT64Portable,
    n = 64,
    base2k = 12,
);

poseidon2_test_suite!(
    mod poseidon2_ntt4x30portable,
    backend = ::poulpy_cpu_portable::NTT4x30Portable,
    n = 32,
    base2k = 50,
);
