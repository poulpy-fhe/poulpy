//! The capturing backend of each backend of the crate: its kernels that report, and the key switch and the
//! encryption of `poulpy-core` run on it, whose roundings hand over their sums or their carries. The parallel
//! backends run at a degree their normalizations split at.

use poulpy_core::test_suite::capture::{test_glwe_encrypt_sk_captured, test_glwe_keyswitch_captured};
use poulpy_hal::{
    layouts::{ConjugateInvariant, Module, Standard},
    test_suite::TestParams,
};
use poulpy_vhe::test_suite::capture::test_capture;

macro_rules! captured {
    ($($(#[$attr:meta])* $name:ident: $be:ty, n = $n:expr, base2k = $base2k:expr;)+) => {$(
        $(#[$attr])*
        #[test]
        fn $name() {
            let params = TestParams { size: $n, base2k: $base2k, n: $n };
            let module = Module::<$be>::new($n as u64);
            test_capture::<$be, poulpy_cpu_portable::ChaCha8, Standard>(&params, &module);
            test_capture::<$be, poulpy_cpu_portable::ChaCha8, ConjugateInvariant>(&params, &module);
            test_glwe_keyswitch_captured::<$be, Standard>(&module, $base2k);
            test_glwe_encrypt_sk_captured::<$be, Standard>(&module, $base2k);
            test_glwe_keyswitch_captured::<$be, ConjugateInvariant>(&module, $base2k);
            test_glwe_encrypt_sk_captured::<$be, ConjugateInvariant>(&module, $base2k);
        }
    )+};
}

captured! {
    fft64: crate::FFT64Avx512, n = 64, base2k = 17;
    ntt4x30: crate::NTT4x30Avx512, n = 64, base2k = 50;
    #[cfg(feature = "enable-ifma")]
    ntt3x42_ifma: crate::NTT3x42Ifma, n = 64, base2k = 50;
    #[cfg(feature = "enable-rayon")]
    fft64_rayon: crate::FFT64Avx512Rayon, n = 1 << 13, base2k = 17;
    #[cfg(feature = "enable-rayon")]
    ntt4x30_rayon: crate::NTT4x30Avx512Rayon, n = 1 << 13, base2k = 50;
    #[cfg(all(feature = "enable-ifma", feature = "enable-rayon"))]
    ntt3x42_ifma_rayon: crate::NTT3x42IfmaRayon, n = 1 << 13, base2k = 50;
}
