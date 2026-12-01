//! Counting probes of the GBFV hooks: encoding and grid rounding hooks that run the portable kernels behind a marked
//! region their queries add. Every operation over a hook enters it on exactly its query and matches the oracle, and
//! no call the API refuses enters it.
use std::{cell::Cell, sync::Arc};

use dashu_int::{IBig, UBig};
use poulpy_core::{
    layouts::{GLWEBackendMut, GLWEBackendRef, GLWELayout, LWEInfos, Rank},
    test_suite::with_scratch,
};
use poulpy_cpu_oracle::FFT64Oracle;
use poulpy_gbfv::{
    api::{GBFVEncodingHostOps, GBFVEncodingOps, GBFVGridOps},
    layouts::{
        GBFVBatchEncoder, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVGrid, GBFVPlaintextAlloc, GBFVPlaintextModulus,
        GBFVPlaintextOwned, GBFVResiduesBackendMut, GBFVResiduesBackendRef, SetGBFVInfos,
    },
    oep::{GBFVEncodingImpl, GBFVGridImpl},
    test_suite::{
        noise::linear_transformation::test_gbfv_linear_transformation_encode_host,
        parity::{
            test_gbfv_bootstrap_parity, test_gbfv_encode_decode_slots_parity, test_gbfv_inner_product_parity,
            test_gbfv_round_to_grid_parity,
        },
    },
};
use poulpy_hal::layouts::{Backend, Module, ScratchArena, ZnxViewMut};

use crate::{
    FFT64Portable, gbfv_encoding::GBFVEncodingPlans, gbfv_grid::GBFVGridPlan, hal_defaults::take_host_typed,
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
poulpy_core::impl_glwe_rotate_reference_full!(Probe);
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
    static GRID_CALLS: Cell<usize> = const { Cell::new(0) };
}

/// The probe's counters and its marked region.
struct Hooks;

impl Hooks {
    /// `(encode, decode, grid)` hook calls on this thread since the last [`Self::reset`].
    fn calls() -> (usize, usize, usize) {
        (ENCODE_CALLS.get(), DECODE_CALLS.get(), GRID_CALLS.get())
    }

    fn reset() {
        ENCODE_CALLS.set(0);
        DECODE_CALLS.set(0);
        GRID_CALLS.set(0);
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

unsafe impl GBFVGridImpl for Probe {
    type GridPlan = GBFVGridPlan;

    fn gbfv_grid_plan_create(_module: &Module<Self>, m: &UBig) -> Self::GridPlan {
        GBFVGridPlan::new(m)
    }

    fn gbfv_round_to_grid_with_plan_tmp_bytes(_module: &Module<Self>, _n: usize, _plan: &Self::GridPlan) -> usize {
        EXTRA
    }

    fn gbfv_round_to_grid_with_plan(
        _module: &Module<Self>,
        plan: &Self::GridPlan,
        res: &mut GLWEBackendMut<'_, Self>,
        a: &GLWEBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        Hooks::count(&GRID_CALLS);
        let (res_base2k, res_k, a_base2k): (usize, usize, usize) =
            (res.base2k().as_usize(), res.k().as_usize(), a.base2k().as_usize());
        Hooks::behind_marker(scratch, |_| {
            plan.round_to_grid(res.data_mut(), res_base2k, res_k, a.data(), a_base2k)
        });
    }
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
    assert_eq!(Hooks::calls(), (1, 0, 0), "an embedding enters the encode hook once");
    let mut decoded: Vec<UBig> = vec![UBig::ZERO; n];
    with_scratch::<Probe, _>(bytes, |scratch| {
        module.gbfv_decode_slots_host(&mut decoded, &pt, 1, &encoder, scratch)
    })
    .unwrap();
    assert_eq!(Hooks::calls(), (1, 1, 0), "a retrieval enters the decode hook once");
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
    assert_eq!(Hooks::calls(), (0, 0, 0), "a refused call entered a hook");

    test_gbfv_encode_decode_slots_parity(&Module::<FFT64Oracle>::new(512), &Module::<Probe>::new(512));
    let (encodes, decodes, _) = Hooks::calls();
    assert!(encodes > 0 && decodes > 0, "the encoding parity runs over both hooks");
}

/// The grid rounding enters its hook once on exactly its query, which holds the hook's marked region, and matches the
/// oracle; a refused call, a short arena included, enters no hook.
#[test]
fn gbfv_grid_hook_is_entered_on_its_query() {
    let n: usize = 64;
    let module: Module<Probe> = Module::<Probe>::new(n as u64);
    let modulus: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[65_537]).unwrap());
    let grid: GBFVGrid<Probe> = GBFVGrid::new(&module, &modulus).unwrap();
    let portable: Module<FFT64Portable> = Module::<FFT64Portable>::new(n as u64);
    let bytes: usize = module.gbfv_round_to_grid_tmp_bytes(n, &grid);
    assert_eq!(
        bytes,
        portable.gbfv_round_to_grid_tmp_bytes(n, &GBFVGrid::new(&portable, &modulus).unwrap()) + EXTRA,
        "the query covers the marked region"
    );
    let layout: GLWELayout = GLWELayout {
        n: n.into(),
        base2k: 17u32.into(),
        k: 34u32.into(),
        rank: Rank(1),
    };
    let mut a: GBFVCiphertextOwned<Probe> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    for (i, digit) in a.data_mut().raw_mut().iter_mut().enumerate() {
        *digit = (i as i64 * 7919) % (1 << 16) - (1 << 15);
    }
    let mut res: GBFVCiphertextOwned<Probe> = module.gbfv_ciphertext_alloc_from_infos(&GLWELayout {
        k: 136u32.into(),
        ..layout
    });

    Hooks::reset();
    with_scratch::<Probe, _>(bytes, |scratch| {
        let refused = module.gbfv_round_to_grid(&mut res, &a, &grid, scratch);
        assert_eq!(
            refused.unwrap_err().to_string(),
            "gbfv_round_to_grid: the ciphertext records no plaintext modulus"
        );
    });
    a.set_ptxt_mod(modulus.clone());
    with_scratch::<Probe, _>(bytes - 1, |scratch| {
        let refused = module.gbfv_round_to_grid(&mut res, &a, &grid, scratch);
        assert_eq!(
            refused.unwrap_err().to_string(),
            "gbfv_round_to_grid: scratch below its query"
        );
    });
    assert_eq!(Hooks::calls(), (0, 0, 0), "a refused call entered the hook");
    with_scratch::<Probe, _>(bytes, |scratch| module.gbfv_round_to_grid(&mut res, &a, &grid, scratch)).unwrap();
    assert_eq!(Hooks::calls(), (0, 0, 1), "a rounding enters the hook once");

    test_gbfv_round_to_grid_parity(&Module::<FFT64Oracle>::new(512), &Module::<Probe>::new(512));
    assert!(Hooks::calls().2 > 1, "the grid parity runs over the hook");
}

/// The compositions over the hooks reach the probe's: the linear transformation encoding enters both encoding hooks,
/// and the inner product and bootstrapping the grid hook, each on exactly its query and matching the oracle.
#[test]
fn gbfv_compositions_reach_the_hooks() {
    Hooks::reset();
    test_gbfv_linear_transformation_encode_host(&Module::<Probe>::new(512));
    let (encodes, decodes, _) = Hooks::calls();
    assert!(
        encodes > 0 && decodes > 0,
        "the linear transformation encoding runs over the encoding hooks"
    );

    Hooks::reset();
    test_gbfv_inner_product_parity(&Module::<FFT64Oracle>::new(512), &Module::<Probe>::new(512));
    assert!(Hooks::calls().2 > 0, "the inner product runs over the grid hook");

    Hooks::reset();
    test_gbfv_bootstrap_parity(&Module::<FFT64Oracle>::new(512), &Module::<Probe>::new(512));
    let (encodes, decodes, grids) = Hooks::calls();
    assert!(
        encodes > 0 && decodes > 0 && grids > 0,
        "bootstrapping runs over the encoding hooks in its setup and the grid hook in its inner product"
    );
}
