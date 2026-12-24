//! Counting probes of the GBFV encoding hooks and of the core product by a sparse polynomial, which run the portable kernels behind a marked region their queries
//! add. Every operation over a hook enters it on exactly its query and matches the oracle, and no call the API refuses
//! enters it.
use std::cell::Cell;

use dashu_int::{IBig, UBig};
use poulpy_core::{
    layouts::{GLWEBackendMut, GLWEBackendRef, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos, LWEInfos},
    oep::{GLWERotateImpl, glwe_mul_sparse_plain_derived, glwe_mul_sparse_plain_tmp_bytes_derived},
    reference::operations::GLWERotateReference,
    test_suite::with_scratch,
};
use poulpy_cpu_oracle::FFT64Oracle;
use poulpy_gbfv::{
    api::{GBFVEncodingHostOps, GBFVEncodingOps},
    layouts::{
        GBFVBatchEncoder, GBFVPlaintextAlloc, GBFVPlaintextModulus, GBFVPlaintextOwned, GBFVResiduesBackendMut,
        GBFVResiduesBackendRef,
    },
    oep::GBFVEncodingImpl,
    test_suite::{
        noise::linear_transformation::test_gbfv_linear_transformation_encode_host,
        parity::{test_gbfv_bootstrap_parity, test_gbfv_encode_decode_slots_parity, test_gbfv_mul_parity},
    },
};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::{
    FFT64Portable, gbfv_encoding::GBFVEncodingPlans, hal_defaults::take_host_typed,
    hal_impl::delegating_backend::GBFVHookProbeFFT64 as Probe,
};

crate::impl_sampling_host!(Probe, fft64);
poulpy_core::impl_core_reference_full!(Probe);
poulpy_core::impl_conversion_reference_full!(Probe);
poulpy_core::impl_lwe_keyswitch_reference_full!(Probe);
poulpy_core::impl_lwe_key_encryption_reference_full!(Probe);
poulpy_core::impl_lwe_key_preparation_derived_full!(Probe);
poulpy_core::impl_lwe_key_decompression_derived_full!(Probe);
poulpy_core::impl_glwe_pack_derived_full!(Probe);
poulpy_core::impl_ggsw_rotate_derived_full!(Probe);
poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(Probe);
poulpy_core::impl_glwe_ci_conversion_reference_full!(Probe);
poulpy_gbfv::impl_gbfv_reference_full!(Probe);

/// Bytes each hook reserves before the portable kernel's workspace, filled with [`PATTERN`] and checked intact.
const EXTRA: usize = 448;
const PATTERN: u8 = 0x3C;

thread_local! {
    static ENCODE_CALLS: Cell<usize> = const { Cell::new(0) };
    static DECODE_CALLS: Cell<usize> = const { Cell::new(0) };
    static SPARSE_CALLS: Cell<usize> = const { Cell::new(0) };
}

/// The probe's counters and its marked region.
struct Hooks;

impl Hooks {
    /// `(encode, decode)` hook calls on this thread since the last [`Self::reset`].
    fn calls() -> (usize, usize) {
        (ENCODE_CALLS.get(), DECODE_CALLS.get())
    }

    fn reset() {
        ENCODE_CALLS.set(0);
        DECODE_CALLS.set(0);
    }

    fn count(counter: &'static std::thread::LocalKey<Cell<usize>>) {
        counter.with(|calls| calls.set(calls.get() + 1));
    }

    /// Runs `body` on the rest of `scratch` behind [`EXTRA`] bytes of [`PATTERN`], which it must leave intact.
    fn behind_marker<R>(scratch: &mut ScratchArena<'_, Probe>, body: impl FnOnce(&mut ScratchArena<'_, Probe>) -> R) -> R {
        let (mut marker, mut rest) = scratch.borrow().take_region(EXTRA);
        Probe::copy_host_to_view(&mut marker, &[PATTERN; EXTRA]);
        let result = body(&mut rest);
        assert!(
            marker.iter().all(|&b| b == PATTERN),
            "a hook's kernel wrote its marked region"
        );
        result
    }
}

unsafe impl GBFVEncodingImpl for Probe {
    type Plans = GBFVEncodingPlans;

    fn gbfv_encoding_plans_create(_module: &Module<Self>, q: &UBig, roots: &[UBig]) -> Self::Plans {
        GBFVEncodingPlans::new(q, roots)
    }

    fn gbfv_encoding_with_plan_tmp_bytes(_module: &Module<Self>, n: usize, plans: &Self::Plans) -> usize {
        EXTRA + plans.tmp_words(n) * size_of::<u64>()
    }

    fn gbfv_encode_slots_with_plan(
        _module: &Module<Self>,
        plans: &Self::Plans,
        res: &mut GLWEBackendMut<'_, Self>,
        a: &GBFVResiduesBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        Hooks::count(&ENCODE_CALLS);
        let (base2k, n): (usize, usize) = (res.base2k().as_usize(), res.n().as_usize());
        Hooks::behind_marker(scratch, |rest| {
            let (tmp, _) = take_host_typed::<Self, u64>(rest.borrow(), plans.tmp_words(n));
            plans.encode_slots(res.data_mut(), base2k, a.data(), tmp);
        });
    }

    fn gbfv_decode_slots_with_plan(
        _module: &Module<Self>,
        plans: &Self::Plans,
        res: &mut GBFVResiduesBackendMut<'_, Self>,
        a: &GLWEBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        Hooks::count(&DECODE_CALLS);
        let (base2k, n): (usize, usize) = (a.base2k().as_usize(), a.n().as_usize());
        Hooks::behind_marker(scratch, |rest| {
            let (tmp, _) = take_host_typed::<Self, u64>(rest.borrow(), plans.tmp_words(n));
            plans.decode_slots(res.data_mut(), a.data(), base2k, tmp);
        });
    }
}

unsafe impl GLWERotateImpl for Probe {
    fn glwe_rotate_tmp_bytes(module: &Module<Self>) -> usize {
        module.glwe_rotate_tmp_bytes_reference()
    }

    fn glwe_rotate<R, A>(module: &Module<Self>, k: i64, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self>,
        A: GLWEToBackendRef<Self>,
    {
        module.glwe_rotate_reference(k, res, a);
    }

    fn glwe_rotate_assign<R>(module: &Module<Self>, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self>,
    {
        module.glwe_rotate_assign_reference(k, res, scratch);
    }

    fn glwe_mul_sparse_plain_tmp_bytes<R, A, B>(module: &Module<Self>, res: &R, a: &A, b: &B, terms: usize) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: IntPolyInfos + GLWEInfos,
    {
        EXTRA + glwe_mul_sparse_plain_tmp_bytes_derived::<Self, _, _, _>(module, res, a, b, terms)
    }

    fn glwe_mul_sparse_plain<R, A, B>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        a: &A,
        exponents: &[usize],
        b: &[&B],
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self> + GLWEInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos,
        B: GLWEToBackendRef<Self> + IntPolyInfos + GLWEInfos,
    {
        Hooks::count(&SPARSE_CALLS);
        Hooks::behind_marker(scratch, |rest| {
            glwe_mul_sparse_plain_derived::<Self, _, _, _>(module, cnv_offset, res, a, exponents, b, rest)
        });
    }
}

/// The product of ciphertexts multiplies by a sparse `t` through the core product by a sparse polynomial, on its query.
#[test]
fn gbfv_mul_enters_the_sparse_product() {
    SPARSE_CALLS.set(0);
    test_gbfv_mul_parity(&Module::<FFT64Oracle>::new(512), &Module::<Probe>::new(512));
    assert!(
        SPARSE_CALLS.get() > 0,
        "the multiplication by t did not enter glwe_mul_sparse_plain"
    );
}

/// The encoder of `t = 29 * 2^57 + 1` with `e = 3` at degree `2^6`: `p^e` has 186 bits, three words.
fn wide_encoder<BE: GBFVEncodingImpl>(module: &Module<BE>) -> GBFVBatchEncoder<BE> {
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
    GBFVBatchEncoder::new(module, &t, 3, 6).unwrap()
}

/// Encoding and decoding enter their hook once each on exactly the host adapters' query, which holds the hook's
/// marked region, round-trip the slots and match the oracle; a refused call, a short arena included, enters no hook.
#[test]
fn gbfv_encoding_hooks_are_entered_on_their_query() {
    let n: usize = 64;
    let module: Module<Probe> = Module::<Probe>::new(n as u64);
    let encoder: GBFVBatchEncoder<Probe> = wide_encoder(&module);
    let portable: Module<FFT64Portable> = Module::<FFT64Portable>::new(n as u64);
    assert_eq!(
        module.gbfv_encoding_tmp_bytes(n, &encoder),
        portable.gbfv_encoding_tmp_bytes(n, &wide_encoder(&portable)) + EXTRA,
        "the query covers the marked region"
    );
    let q: &UBig = encoder.modulus();
    let slots: Vec<IBig> = (0..n as u64)
        .map(|i| IBig::from((UBig::from(i) * UBig::from(0x9E37_79B9_7F4A_7C15u64) + UBig::ONE).pow(3) % q))
        .collect();
    let bytes: usize = module.gbfv_encoding_host_tmp_bytes(n, &encoder);
    let mut pt: GBFVPlaintextOwned<Probe> = module.gbfv_plaintext_alloc(n.into(), 47usize.into(), encoder.plaintext_min_k());

    Hooks::reset();
    with_scratch::<Probe, _>(bytes, |scratch| {
        module.gbfv_encode_slots_host(&mut pt, &slots, 1, &encoder, scratch)
    })
    .unwrap();
    assert_eq!(Hooks::calls(), (1, 0), "an embedding enters the encode hook once");
    let mut decoded: Vec<UBig> = vec![UBig::ZERO; n];
    with_scratch::<Probe, _>(bytes, |scratch| {
        module.gbfv_decode_slots_host(&mut decoded, &pt, 1, &encoder, scratch)
    })
    .unwrap();
    assert_eq!(Hooks::calls(), (1, 1), "a retrieval enters the decode hook once");
    assert!(
        decoded.iter().zip(&slots).all(|(got, want)| IBig::from(got.clone()) == *want),
        "the slots round-trip"
    );

    Hooks::reset();
    with_scratch::<Probe, _>(bytes, |scratch| {
        let refused = module.gbfv_encode_slots_host(&mut pt, &slots, 0, &encoder, scratch);
        assert_eq!(refused.unwrap_err().to_string(), "batch encoder: sparsity must be positive");
        let refused = module.gbfv_decode_slots_host(&mut decoded[..n - 1], &pt, 1, &encoder, scratch);
        assert_eq!(
            refused.unwrap_err().to_string(),
            "batch encoder: destination must hold one value per slot"
        );
    });
    with_scratch::<Probe, _>(bytes - 1, |scratch| {
        let refused = module.gbfv_encode_slots_host(&mut pt, &slots, 1, &encoder, scratch);
        assert_eq!(refused.unwrap_err().to_string(), "batch encoder: scratch below its query");
        let refused = module.gbfv_decode_slots_host(&mut decoded, &pt, 1, &encoder, scratch);
        assert_eq!(refused.unwrap_err().to_string(), "batch encoder: scratch below its query");
    });
    assert_eq!(Hooks::calls(), (0, 0), "a refused call entered a hook");

    test_gbfv_encode_decode_slots_parity(&Module::<FFT64Oracle>::new(512), &Module::<Probe>::new(512));
    let (encodes, decodes) = Hooks::calls();
    assert!(encodes > 0 && decodes > 0, "the encoding parity runs over both hooks");
}

/// The compositions over the hooks reach the probe's: the linear transformation encoding and bootstrapping enter both
/// encoding hooks, each on exactly its query and matching the oracle.
#[test]
fn gbfv_compositions_reach_the_hooks() {
    Hooks::reset();
    test_gbfv_linear_transformation_encode_host(&Module::<Probe>::new(512));
    let (encodes, decodes) = Hooks::calls();
    assert!(
        encodes > 0 && decodes > 0,
        "the linear transformation encoding runs over the encoding hooks"
    );

    Hooks::reset();
    test_gbfv_bootstrap_parity(&Module::<FFT64Oracle>::new(512), &Module::<Probe>::new(512));
    let (encodes, decodes) = Hooks::calls();
    assert!(
        encodes > 0 && decodes > 0,
        "bootstrapping runs over the encoding hooks in its setup"
    );
}
