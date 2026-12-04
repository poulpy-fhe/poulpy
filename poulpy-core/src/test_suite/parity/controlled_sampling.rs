//! Optional controlled draws for encryption parity between arbitrary backends.
//!
//! A caller-selected comparison backend may opt into the tested backend's
//! realized samples, so that a backend whose draws are not those the sampling
//! laws fix is compared without selecting a particular comparison
//! implementation. Backends that follow the laws draw the same values from a
//! seed and need no such backend.
use crate::{Distribution, Noise};
use poulpy_hal::{
    api::*,
    layouts::*,
    oep::{HalScalarZnxImpl, HalVecZnxBigImpl, HalVecZnxImpl},
    source::PrivateSeed,
    test_suite::{download_scalar_znx, download_vec_znx, scalar_znx_backend_mut, vec_znx_backend_mut},
};
use std::sync::{Arc, Mutex, RwLock};

trait SampleProvider: Send + Sync {
    fn scalar(&self, n: usize, dist: Distribution, seed: &PrivateSeed) -> Vec<i64>;
    fn noise(&self, n: usize, base2k: usize, k: usize, noise: Noise, seed: &PrivateSeed, big: bool) -> Vec<i64>;
}
// The sampling laws guarantee that selected columns and spare allocation do not
// change a seeded draw, so the provider can use minimal single-column buffers.
struct BackendSamples<B: Backend>(Module<B>);
impl<B> SampleProvider for BackendSamples<B>
where
    B: Backend<ZnxWord = i64> + HalVecZnxImpl + HalVecZnxBigImpl + HalScalarZnxImpl,
{
    fn scalar(&self, n: usize, dist: Distribution, seed: &PrivateSeed) -> Vec<i64> {
        let mut out = self.0.scalar_znx_alloc(n, 1);
        B::scalar_znx_fill_distribution(&self.0, &mut scalar_znx_backend_mut::<B, Standard>(&mut out), 0, dist, seed);
        download_scalar_znx::<B, Standard>(&out).at(0, 0).to_vec()
    }
    fn noise(&self, n: usize, base2k: usize, k: usize, noise: Noise, seed: &PrivateSeed, big: bool) -> Vec<i64> {
        let size = k.div_ceil(base2k);
        let mut out = self.0.vec_znx_alloc(n, 1, size);
        self.0.vec_znx_zero(&mut vec_znx_backend_mut::<B, Standard>(&mut out), 0);
        if big {
            let mut wide = self.0.vec_znx_big_alloc(n, 1, size);
            // From-small initializes every limb in the backend's own representation.
            self.0.vec_znx_big_from_small(
                &mut wide.to_backend_mut(),
                0,
                &VecZnxToBackendRef::<B, Standard>::to_backend_ref(&out),
                0,
            );
            B::vec_znx_big_add_noise(&self.0, base2k, k, &mut wide.to_backend_mut(), 0, noise, seed);
            let mut scratch = ScratchOwned::<B>::alloc(self.0.vec_znx_big_normalize_tmp_bytes());
            self.0.vec_znx_big_normalize(
                &mut VecZnxToBackendMut::<B, Standard>::to_backend_mut(&mut out),
                base2k,
                size * base2k,
                0,
                0,
                &wide.to_backend_ref(),
                base2k,
                0,
                &mut scratch.borrow(),
            );
        } else {
            B::vec_znx_add_noise(
                &self.0,
                base2k,
                k,
                &mut vec_znx_backend_mut::<B, Standard>(&mut out),
                0,
                noise,
                seed,
            );
        }
        let host = download_vec_znx::<B, Standard>(&out);
        (0..size).flat_map(|limb| host.at(0, limb).iter().copied()).collect()
    }
}
// The provider is process-wide, not thread-local: a backend is free to sample
// from a worker thread, and a scope that only the calling thread could see would
// turn that into a panic. `ACTIVE` keeps concurrently running test functions from
// overwriting each other's scope.
static ACTIVE: Mutex<()> = Mutex::new(());
static SAMPLES: RwLock<Option<Arc<dyn SampleProvider>>> = RwLock::new(None);

struct Scope;
impl Drop for Scope {
    fn drop(&mut self) {
        *SAMPLES.write().unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    }
}

/// Exposes backend `B`'s realized samples to a comparison backend's sampling adapter.
///
/// The caller supplies the module the draws are taken on and gets it back for the
/// test body. The scope is cleared on return or unwind, and other scopes wait for
/// it, so scopes do not nest. It changes no production sampler; an adapter opts in
/// by calling [`scalar_samples`] and [`noise_samples`]. The backend under test
/// keeps its own sampling and encryption.
pub fn with_backend_samples<B, R>(tested: Module<B>, test: impl FnOnce(&Module<B>) -> R) -> R
where
    B: Backend<ZnxWord = i64> + HalVecZnxImpl + HalVecZnxBigImpl + HalScalarZnxImpl + 'static,
{
    let _active = ACTIVE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let samples: Arc<BackendSamples<B>> = Arc::new(BackendSamples::<B>(tested));
    *SAMPLES.write().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(samples.clone() as Arc<dyn SampleProvider>);
    let _scope = Scope;
    test(&samples.0)
}

fn provider() -> Arc<dyn SampleProvider> {
    SAMPLES
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .as_ref()
        .expect("controlled sampling needs with_backend_samples")
        .clone()
}
/// Returns a scalar draw from the backend selected by [`with_backend_samples`].
/// A comparison backend's sampling adapter writes these values into its own storage.
///
/// # Panics
///
/// Outside a [`with_backend_samples`] scope.
pub fn scalar_samples(n: usize, dist: Distribution, seed: &PrivateSeed) -> Vec<i64> {
    provider().scalar(n, dist, seed)
}

/// Returns the placed noise digits from the selected backend's ordinary
/// (`big = false`) or wide (`big = true`) sampler, in limb-major order.
///
/// # Panics
///
/// Outside a [`with_backend_samples`] scope.
pub fn noise_samples(n: usize, base2k: usize, k: usize, noise: Noise, seed: &PrivateSeed, big: bool) -> Vec<i64> {
    provider().noise(n, base2k, k, noise, seed, big)
}

/// Adds [`noise_samples`] to column `col` of `res` through `add`, after the
/// checks every sampler makes before writing.
///
/// # Panics
///
/// On invalid noise or placement, or outside a [`with_backend_samples`] scope.
#[allow(clippy::too_many_arguments)]
pub fn add_noise_samples<R: ZnxViewMut>(
    res: &mut R,
    base2k: usize,
    k: usize,
    col: usize,
    noise: Noise,
    seed: &PrivateSeed,
    big: bool,
    add: impl Fn(&mut R::Scalar, i64),
) {
    noise.validate();
    assert!((1..=63).contains(&base2k), "noise radix must be in 1..=63");
    assert!(
        k > 0 && k.div_ceil(base2k) <= res.size(),
        "noise precision exceeds destination allocation"
    );
    assert!(col < res.cols(), "noise column exceeds destination allocation");
    let n = res.n();
    for (limb, digits) in noise_samples(n, base2k, k, noise, seed, big).chunks(n).enumerate() {
        for (dst, &digit) in res.at_mut(col, limb).iter_mut().zip(digits) {
            add(dst, digit);
        }
    }
}

/// Registers encryption parity for a caller-selected comparison and tested backend.
///
/// The pair must receive identical realized random draws. Backends that follow
/// the sampling laws can be selected directly; otherwise select a sampling
/// adapter that uses [`scalar_samples`] and [`noise_samples`]. No comparison
/// backend is fixed by this suite. Sampling distributions are validated
/// separately.
///
/// `params` is optional and defaults to degree 256 with radix 12. Callers may
/// select another supported degree; both modules use the supplied module size.
/// The ring-generic entries run on `ring`, optional and `::poulpy_hal::layouts::Standard` by default; the form
/// without `ring` also runs the LWE-matrix decryption case, which needs standard-ring operands for
/// `glwe_expand_lwe_matrix`, so that a pair registered on both rings runs it once.
#[macro_export]
macro_rules! core_encryption_parity_test_suite {
    (mod $name:ident, backend_ref = $backend_ref:ty, backend_test = $backend_test:ty $(,)?) => {
        $crate::core_encryption_parity_test_suite!(
            mod $name,
            backend_ref = $backend_ref,
            backend_test = $backend_test,
            params = ::poulpy_hal::test_suite::TestParams { size: 256, n: 256, base2k: 12 },
        );
    };
    (
        mod $name:ident,
        backend_ref = $backend_ref:ty,
        backend_test = $backend_test:ty,
        params = $params:expr
        $(, test_size = $test_size:expr)? $(,)?
    ) => {
        mod $name {
            $crate::core_encryption_parity_test_suite!(
                @ring_tests backend_ref = $backend_ref,
                backend_test = $backend_test,
                ring = ::poulpy_hal::layouts::Standard,
                params = $params
                $(, test_size = $test_size)?
            );

            #[test]
            fn lwe_key_encryption() {
                use ::poulpy_hal::{layouts::Module, test_suite::TestParams};
                use $crate::test_suite::parity::{ParityShapes, test_lwe_key_encryption_parity};
                let params: TestParams = $params;
                $crate::test_suite::parity::controlled_sampling::with_backend_samples(
                    Module::<$backend_test>::new({
                        #[allow(unused_mut)]
                        let mut size = params.size;
                        $( size = $test_size; )?
                        size
                    } as u64),
                    |tested| {
                        let reference = Module::<$backend_ref>::new(params.size as u64);
                        test_lwe_key_encryption_parity(&params, &ParityShapes::default(), &reference, tested);
                    },
                );
            }
            #[test]
            fn lwe_matrix_decrypt() {
                use ::poulpy_hal::{layouts::Module, test_suite::TestParams};
                use $crate::test_suite::parity::{ParityShapes, test_lwe_matrix_decrypt_parity};
                let params: TestParams = $params;
                $crate::test_suite::parity::controlled_sampling::with_backend_samples(
                    Module::<$backend_test>::new({
                        #[allow(unused_mut)]
                        let mut size = params.size;
                        $( size = $test_size; )?
                        size
                    } as u64),
                    |tested| {
                        let reference = Module::<$backend_ref>::new(params.size as u64);
                        test_lwe_matrix_decrypt_parity(&params, &ParityShapes::default(), &reference, tested);
                    },
                );
            }
        }
    };
    (
        mod $name:ident,
        backend_ref = $backend_ref:ty,
        backend_test = $backend_test:ty,
        ring = $ring:ty,
        params = $params:expr
        $(, test_size = $test_size:expr)? $(,)?
    ) => {
        mod $name {
            $crate::core_encryption_parity_test_suite!(
                @ring_tests backend_ref = $backend_ref,
                backend_test = $backend_test,
                ring = $ring,
                params = $params
                $(, test_size = $test_size)?
            );
        }
    };
    (
        @ring_tests backend_ref = $backend_ref:ty,
        backend_test = $backend_test:ty,
        ring = $ring:ty,
        params = $params:expr
        $(, test_size = $test_size:expr)?
    ) => {
        #[test]
        fn glwe_encrypt_degree_mismatch() {
            $crate::test_suite::encryption::test_glwe_encrypt_degree_mismatch::<$backend_test, $ring>();
        }

        #[test]
        fn glwe_decrypt_degree_mismatch() {
            $crate::test_suite::decryption::test_glwe_decrypt_degree_mismatch::<$backend_test, $ring>();
        }

        #[test]
        fn glwe_encryption() {
            use ::poulpy_hal::{layouts::Module, test_suite::TestParams};
            use $crate::test_suite::parity::{ParityShapes, test_glwe_encryption_parity};
            let params: TestParams = $params;
            $crate::test_suite::parity::controlled_sampling::with_backend_samples(
                Module::<$backend_test>::new({
                    #[allow(unused_mut)]
                    let mut size = params.size;
                    $( size = $test_size; )?
                    size
                } as u64),
                |tested| {
                    let reference = Module::<$backend_ref>::new(params.size as u64);
                    test_glwe_encryption_parity::<_, _, $ring>(&params, &ParityShapes::default(), &reference, tested);
                },
            );
        }

        #[test]
        fn key_encryption() {
            use ::poulpy_hal::{layouts::Module, test_suite::TestParams};
            use $crate::test_suite::parity::{ParityShapes, test_key_encryption_parity};
            let params: TestParams = $params;
            $crate::test_suite::parity::controlled_sampling::with_backend_samples(
                Module::<$backend_test>::new({
                    #[allow(unused_mut)]
                    let mut size = params.size;
                    $( size = $test_size; )?
                    size
                } as u64),
                |tested| {
                    let reference = Module::<$backend_ref>::new(params.size as u64);
                    test_key_encryption_parity::<_, _, $ring>(&params, &ParityShapes::default(), &reference, tested);
                },
            );
        }

        #[test]
        fn lwe_encryption() {
            use ::poulpy_hal::{layouts::Module, test_suite::TestParams};
            use $crate::test_suite::parity::{ParityShapes, test_lwe_encryption_parity};
            let params: TestParams = $params;
            $crate::test_suite::parity::controlled_sampling::with_backend_samples(
                Module::<$backend_test>::new({
                    #[allow(unused_mut)]
                    let mut size = params.size;
                    $( size = $test_size; )?
                    size
                } as u64),
                |tested| {
                    let reference = Module::<$backend_ref>::new(params.size as u64);
                    test_lwe_encryption_parity::<_, _, $ring>(&params, &ParityShapes::default(), &reference, tested);
                },
            );
        }
    };
}
