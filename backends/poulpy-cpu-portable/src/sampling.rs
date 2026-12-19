//! Host implementation of the HAL sampling operations.

// Select the implementation here. A cfg inside an exported macro would read
// the caller's features, which may differ from those of poulpy-cpu-portable.
#[doc(hidden)]
#[cfg(feature = "enable-poseidon2")]
#[macro_export]
macro_rules! dispatch_poseidon2 {
    (@supported) => {
        true
    };
    ($call:expr) => {
        $call
    };
}

#[doc(hidden)]
#[cfg(not(feature = "enable-poseidon2"))]
#[macro_export]
macro_rules! dispatch_poseidon2 {
    (@supported) => {
        false
    };
    ($call:expr) => {
        ::poulpy_hal::prng::refuse_prng(::poulpy_hal::prng::PRNGId::Poseidon2)
    };
}

/// Implements [`HalSamplingImpl`](poulpy_hal::oep::HalSamplingImpl) for a CPU
/// backend, for every enabled PRNG and both rings, with this crate's host kernels,
/// [`scalar_znx_fill_distribution_portable`](crate::scalar_znx_fill_distribution_portable) and the portable noise
/// kernels, all applied straight to the backend buffer.
///
/// The last argument selects the `VecZnxBig` word family: `fft64` for
/// `BigWord = i64`, `ntt4x30` for `BigWord = i128`.
///
/// ```ignore
/// poulpy_cpu_portable::impl_sampling_host!(FFT64Avx, fft64);
/// poulpy_cpu_portable::impl_sampling_host!(NTT4x30Avx, ntt4x30);
/// ```
#[macro_export]
macro_rules! impl_sampling_host {
    ($be:ty, fft64) => {
        $crate::impl_sampling_host!(
            @impl $be,
            $crate::kernels::fft64::vec_znx_big::vec_znx_big_add_noise_portable::<P, _, $be, Rg>
        );
    };
    ($be:ty, ntt4x30) => {
        $crate::impl_sampling_host!(
            @impl $be,
            $crate::kernels::ntt4x30::vec_znx_big::ntt4x30_vec_znx_big_add_noise_portable::<P, _, $be, Rg>
        );
    };
    (@dispatch $ring:ty, $role:ident, $op:ident($module:ident, $($arg:ident),+)) => {
        match $module.sampling_prngs().$role {
            ::poulpy_hal::prng::PRNGId::ChaCha8 => {
                <Self as ::poulpy_hal::oep::HalSamplingImpl<$crate::ChaCha8, $ring>>::$op($module, $($arg),+)
            }
            ::poulpy_hal::prng::PRNGId::Poseidon2 => $crate::dispatch_poseidon2!(
                <Self as ::poulpy_hal::oep::HalSamplingImpl<$crate::Poseidon2, $ring>>::$op($module, $($arg),+)
            ),
        }
    };
    (@impl $be:ty, $big_kernel:expr) => {
        impl ::poulpy_hal::oep::HalSamplingPrngs for $be {
            fn prepare_prng_id(id: ::poulpy_hal::prng::PRNGId) {
                use ::poulpy_hal::{oep::HalSamplingImpl, prng::PRNGId};
                match id {
                    PRNGId::ChaCha8 => <Self as HalSamplingImpl<$crate::ChaCha8>>::prepare_module_prng(),
                    PRNGId::Poseidon2 => $crate::dispatch_poseidon2!(
                        <Self as HalSamplingImpl<$crate::Poseidon2>>::prepare_module_prng()
                    ),
                }
            }
        }

        unsafe impl<P: ::poulpy_hal::prng::PRNG, Rg: ::poulpy_hal::layouts::Ring>
            ::poulpy_hal::oep::HalSamplingImpl<P, Rg> for $be
        {
            const MODULE_SUPPORTED: bool = match P::ID {
                ::poulpy_hal::prng::PRNGId::ChaCha8 => true,
                ::poulpy_hal::prng::PRNGId::Poseidon2 => $crate::dispatch_poseidon2!(@supported),
            };

            fn prepare_prng() {
                if P::ID == ::poulpy_hal::prng::PRNGId::Poseidon2 {
                    $crate::dispatch_poseidon2!($crate::Poseidon2::prepare());
                }
            }

            fn scalar_znx_fill_distribution(
                _module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut ::poulpy_hal::layouts::ScalarZnxBackendMut<'_, $be, Rg>,
                res_col: usize,
                dist: ::poulpy_hal::sampling::Distribution,
                seed: &::poulpy_hal::source::PrivateSeed,
            ) {
                $crate::scalar_znx_fill_distribution_portable::<P, _, _, _>(res, res_col, dist, seed);
            }

            fn vec_znx_add_noise(
                module: &::poulpy_hal::layouts::Module<$be>,
                base2k: usize,
                k: usize,
                res: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, $be, Rg>,
                res_col: usize,
                noise: ::poulpy_hal::sampling::Noise,
                seed: &::poulpy_hal::source::PrivateSeed,
            ) {
                $crate::kernels::vec_znx::vec_znx_add_noise_portable::<P, $be, Rg>(module, base2k, k, res, res_col, noise, seed);
            }

            fn vec_znx_big_add_noise(
                module: &::poulpy_hal::layouts::Module<$be>,
                base2k: usize,
                k: usize,
                mut res: &mut ::poulpy_hal::layouts::VecZnxBigBackendMut<'_, $be, Rg>,
                res_col: usize,
                noise: ::poulpy_hal::sampling::Noise,
                seed: &::poulpy_hal::source::PrivateSeed,
            ) {
                $big_kernel(module, base2k, k, &mut res, res_col, noise, seed);
            }
        }
    };
}
