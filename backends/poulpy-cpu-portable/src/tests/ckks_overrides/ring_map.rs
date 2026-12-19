//! The conjugate-invariant ring maps enter the selected core maps, are sized by
//! their queries and match the oracle.
use super::OverrideBackend;
use super::carry::{self, with_marked_region};
use crate::FFT64Portable;
use poulpy_ckks::reference::imag::CKKSImagReference;
use poulpy_ckks::{
    CKKSCompositionError, CKKSCtBounds, SetCKKSInfos, SlotLayout, SlotsKind,
    api::CKKSCIRingMapOps,
    layouts::CKKSCiphertext,
    shaping::ShapingUnit,
    test_suite::{
        CKKSTestParams,
        parity::{
            helpers::{Snapshot, assert_untagged, fixture_ciphertext, snapshot, with_scratch},
            layout,
        },
    },
};
use poulpy_core::{
    GLWEBytesOf, GLWECIKeyEncryptSk, GLWEKeyswitch, GLWESecretSampling,
    api::GLWECIKeyPreparedFactory,
    layouts::{
        GLWECIEmbedKey, GLWECIEmbedKeyAlloc, GLWECIEmbedKeyPrepared, GLWECITraceKey, GLWECITraceKeyAlloc, GLWECITraceKeyPrepared,
        GLWEInfos, GLWELayout, GLWEPlaintextInfos, GLWESecretAlloc, GLWESecretToBackendMut, GLWESecretToBackendRef,
        GLWEToBackendMut, GLWEToBackendRef, LWEInfos, SetGLWEPlaintextInfos,
    },
    reference::ci_conversion::GLWECIConversionReference,
};
use poulpy_cpu_oracle::FFT64Oracle;
use poulpy_hal::{
    AlignedBuf,
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, ConjugateInvariant, Module, ScratchArena, ScratchOwned, Standard},
};
use std::cell::Cell;

thread_local! {
    static CI_EMBED_CALLS: Cell<usize> = const { Cell::new(0) };
    static CI_TRACE_CALLS: Cell<usize> = const { Cell::new(0) };
    static SWITCH_DEGREE_CALLS: Cell<usize> = const { Cell::new(0) };
    static DIV_I_CALLS: Cell<usize> = const { Cell::new(0) };
    static DIV_I_EXTRA: Cell<usize> = const { Cell::new(0) };
}
const CI_TRACE_EXTRA: usize = 640;
/// The extra of the division by `i` while the fold probe runs, which the fold's query must take.
const DIV_I_EXTRA_RUN: usize = 704;

unsafe impl poulpy_hal::oep::HalVecZnxCIImpl for OverrideBackend {
    crate::hal_impl_vec_znx_ci!();
}

unsafe impl poulpy_hal::oep::HalScalarZnxCIImpl for OverrideBackend {}

unsafe impl poulpy_core::oep::GLWECIConversionImpl for OverrideBackend {
    fn glwe_ci_embed<R, A>(module: &Module<Self>, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self> + GLWEInfos,
        A: GLWEToBackendRef<Self, ConjugateInvariant> + GLWEInfos,
    {
        CI_EMBED_CALLS.set(CI_EMBED_CALLS.get() + 1);
        module.glwe_ci_embed_reference(res, a)
    }

    fn glwe_secret_ci_embed<R, S>(module: &Module<Self>, res: &mut R, src: &S)
    where
        R: GLWESecretToBackendMut<Self> + poulpy_core::GetDistributionMut,
        S: GLWESecretToBackendRef<Self, ConjugateInvariant>,
    {
        module.glwe_secret_ci_embed_reference(res, src)
    }

    // The derived body is crate-private to core, so the override runs its same column switches.
    fn glwe_switch_degree<R, A>(module: &Module<Self>, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self> + GLWEInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos,
    {
        SWITCH_DEGREE_CALLS.set(SWITCH_DEGREE_CALLS.get() + 1);
        assert_eq!((res.rank(), res.base2k()), (a.rank(), a.base2k()));
        let a = a.to_backend_ref();
        {
            let mut view = res.to_backend_mut();
            for col in 0..=a.rank().as_usize() {
                poulpy_hal::api::VecZnxSwitchRing::vec_znx_switch_ring(module, view.data_mut(), col, a.data(), col);
            }
        }
        res.set_canonical(a.is_canonical());
    }

    fn glwe_ci_trace_tmp_bytes<R, A>(module: &Module<Self>, res_infos: &R, a_infos: &A) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        CI_TRACE_EXTRA + module.glwe_ci_trace_tmp_bytes_reference(res_infos, a_infos)
    }

    fn glwe_ci_trace<R, A>(module: &Module<Self>, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, ConjugateInvariant> + GLWEInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos,
    {
        CI_TRACE_CALLS.set(CI_TRACE_CALLS.get() + 1);
        with_marked_region::<CI_TRACE_EXTRA, _>(scratch, |rest| module.glwe_ci_trace_reference(res, a, rest))
    }
}
poulpy_ckks::impl_ckks_ci_ring_map_reference_full!(OverrideBackend);
poulpy_ckks::impl_ckks_fold_layout_reference_full!(OverrideBackend);
poulpy_ckks::impl_ckks_fold_reference_full!(OverrideBackend);

/// Runs `body` on the arena, behind the division's extra when the fold probe sets one.
fn with_div_i_extra(
    scratch: &mut ScratchArena<'_, OverrideBackend>,
    body: impl FnOnce(&mut ScratchArena<'_, OverrideBackend>) -> poulpy_ckks::CKKSResult<()>,
) -> poulpy_ckks::CKKSResult<()> {
    DIV_I_CALLS.set(DIV_I_CALLS.get() + 1);
    match DIV_I_EXTRA.get() {
        0 => body(scratch),
        extra => carry::with_marked_bytes(extra, scratch, body),
    }
}

// The multiplication by `i` forwards to the reference, the division counts its calls behind the probe's extra.
unsafe impl poulpy_ckks::oep::CKKSImagImpl for OverrideBackend {
    fn ckks_mul_i_tmp_bytes(module: &Module<Self>, res_size: usize) -> usize {
        CKKSImagReference::ckks_mul_i_tmp_bytes_reference(module, res_size)
    }

    fn ckks_mul_i_into<Dst, Src>(
        module: &Module<Self>,
        dst: &mut Dst,
        src: &Src,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        Dst: GLWEToBackendMut<Self> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendRef<Self> + GLWEInfos + CKKSCtBounds,
    {
        CKKSImagReference::ckks_mul_i_into_reference(module, dst, src, scratch)
    }

    fn ckks_mul_i_assign<Dst>(
        module: &Module<Self>,
        dst: &mut Dst,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        Dst: GLWEToBackendMut<Self> + CKKSCtBounds + SetCKKSInfos,
    {
        CKKSImagReference::ckks_mul_i_assign_reference(module, dst, scratch)
    }

    fn ckks_div_i_tmp_bytes(module: &Module<Self>, res_size: usize) -> usize {
        DIV_I_EXTRA.get() + CKKSImagReference::ckks_div_i_tmp_bytes_reference(module, res_size)
    }

    fn ckks_div_i_into<Dst, Src>(
        module: &Module<Self>,
        dst: &mut Dst,
        src: &Src,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        Dst: GLWEToBackendMut<Self> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendRef<Self> + GLWEInfos + CKKSCtBounds,
    {
        with_div_i_extra(scratch, |rest| {
            CKKSImagReference::ckks_div_i_into_reference(module, dst, src, rest)
        })
    }

    fn ckks_div_i_assign<Dst>(
        module: &Module<Self>,
        dst: &mut Dst,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        Dst: GLWEToBackendMut<Self> + CKKSCtBounds + SetCKKSInfos,
    {
        with_div_i_extra(scratch, |rest| {
            CKKSImagReference::ckks_div_i_assign_reference(module, dst, rest)
        })
    }
}

/// The fold and unfold of both rings, on their exact queries with the division's extra, switch degrees through the
/// selected `glwe_switch_degree` and divide by `i` through the selected `ckks_div_i_into` or `ckks_div_i_assign`, and
/// give the oracle's outputs bit for bit.
#[test]
fn fold_and_unfold_enter_the_selected_degree_switch_and_division() {
    let params = CKKSTestParams {
        n: 64,
        hw: 48,
        base2k: 12,
        ..poulpy_ckks::test_suite::BASE19_PARAMS_F64
    };
    let module_ref = Module::<FFT64Oracle>::new(params.n as u64);
    let module_test = Module::<OverrideBackend>::new(params.n as u64);
    SWITCH_DEGREE_CALLS.set(0);
    DIV_I_CALLS.set(0);
    DIV_I_EXTRA.set(DIV_I_EXTRA_RUN);
    poulpy_ckks::test_suite::parity::test_fold_parity::<FFT64Oracle, OverrideBackend, f64>(params, &module_ref, &module_test);
    DIV_I_EXTRA.set(0);
    assert!(SWITCH_DEGREE_CALLS.get() > 0, "the fold skipped the selected degree switch");
    assert!(DIV_I_CALLS.get() > 0, "the unfold skipped the selected division by i");
}

/// The width of the fixture keys: the 49 bits of the sources and the shaping depth 40 of the replicated one.
const KEY_K: usize = 89;

fn params(n: usize) -> CKKSTestParams {
    CKKSTestParams {
        n,
        base2k: 16,
        k: 49,
        prec_meta: Default::default(),
        prec_log_budget: 16,
        hw: 8,
        dsize: 1,
        rank: 1,
    }
}

/// Coefficient-domain inputs every backend starts from: a uniform conjugate-invariant
/// source, uniform outputs to overwrite and switching keys encrypted on the oracle.
struct Fixtures {
    src: CKKSCiphertext<AlignedBuf, i64, ConjugateInvariant>,
    extended: CKKSCiphertext<AlignedBuf, i64, Standard>,
    back: CKKSCiphertext<AlignedBuf, i64, ConjugateInvariant>,
    embed: GLWECIEmbedKey<AlignedBuf, i64>,
    trace: GLWECITraceKey<AlignedBuf, i64>,
}

fn fixtures(module_ref: &Module<FFT64Oracle>, ci: &Module<FFT64Portable>) -> Fixtures {
    let infos = params(64).ksk_layout(KEY_K);
    let mut ci_sk = ci.glwe_secret_alloc_from_infos(&params(32).glwe_layout());
    ci.glwe_secret_fill_ternary_hw(&mut ci_sk, 8, &mut module_ref.source([1; 32]));
    let mut sk = module_ref.glwe_secret_alloc_from_infos(&params(64).glwe_layout());
    module_ref.glwe_secret_fill_ternary_hw(&mut sk, 16, &mut module_ref.source([2; 32]));
    let (mut xe, mut xa) = (module_ref.source([3; 32]), module_ref.source([4; 32]));
    let mut scratch = ScratchOwned::<FFT64Oracle>::alloc(module_ref.glwe_ci_key_encrypt_sk_tmp_bytes(&infos));
    let mut embed = module_ref.glwe_ci_embed_key_alloc_from_infos(&infos);
    module_ref.glwe_ci_embed_key_encrypt_sk(&mut embed, &ci_sk, &sk, &mut xe, &mut xa, &mut scratch.borrow());
    let mut trace = module_ref.glwe_ci_trace_key_alloc_from_infos(&infos);
    module_ref.glwe_ci_trace_key_encrypt_sk(&mut trace, &ci_sk, &sk, &mut xe, &mut xa, &mut scratch.borrow());
    Fixtures {
        src: fixture_ciphertext(ci, &layout(params(32), 1, 49, 16, 0, SlotsKind::Real), 51),
        extended: fixture_ciphertext(module_ref, &layout(params(64), 1, 49, 16, 0, SlotsKind::Complex), 52),
        back: fixture_ciphertext(ci, &layout(params(32), 1, 48, 16, 0, SlotsKind::Complex), 53),
        embed,
        trace,
    }
}

/// The fixture keys prepared on `module`.
fn prepared_keys<BE>(module: &Module<BE>, fixtures: &Fixtures) -> PreparedKeys<BE>
where
    BE: Backend<ZnxWord = i64, OwnedBuf = AlignedBuf>,
    Module<BE>: GLWECIKeyPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let infos = params(64).ksk_layout(KEY_K);
    let mut scratch = ScratchOwned::<BE>::alloc(module.glwe_ci_key_prepare_tmp_bytes(&infos));
    let mut embed = module.glwe_ci_embed_key_prepared_alloc_from_infos(&infos);
    module.glwe_ci_key_prepare(&mut embed, &fixtures.embed, &mut scratch.borrow());
    let mut trace = module.glwe_ci_trace_key_prepared_alloc_from_infos(&infos);
    module.glwe_ci_key_prepare(&mut trace, &fixtures.trace, &mut scratch.borrow());
    (embed, trace)
}

type PreparedKeys<BE> = (GLWECIEmbedKeyPrepared<AlignedBuf, BE>, GLWECITraceKeyPrepared<AlignedBuf, BE>);

/// Embeds `src` into the standard fixture, then traces it back into the conjugate-invariant one, each map on its own
/// query.
fn round_trip<BE>(
    module: &Module<BE>,
    fixtures: &Fixtures,
    src: &CKKSCiphertext<AlignedBuf, i64, ConjugateInvariant>,
) -> (Snapshot, Snapshot)
where
    BE: Backend<ZnxWord = i64, OwnedBuf = AlignedBuf>,
    Module<BE>: CKKSCIRingMapOps<BE> + GLWECIKeyPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let (embed_key, trace_key) = prepared_keys(module, fixtures);
    let mut extended = fixtures.extended.clone();
    let bytes = module.ckks_ci_embed_tmp_bytes(&extended, src, &embed_key);
    with_scratch::<BE, _>(bytes, |s| module.ckks_ci_embed(&mut extended, src, &embed_key, s)).unwrap();
    let mut back = fixtures.back.clone();
    let bytes = module.ckks_ci_trace_tmp_bytes(&back, &extended, &trace_key);
    with_scratch::<BE, _>(bytes, |s| module.ckks_ci_trace(&mut back, &extended, &trace_key, s)).unwrap();
    (
        snapshot::<BE, _, Standard>(&extended),
        snapshot::<BE, _, ConjugateInvariant>(&back),
    )
}

#[test]
fn ring_maps_enter_the_selected_core_maps() {
    let ci = Module::<FFT64Portable>::new(32);
    let module_ref = Module::<FFT64Oracle>::new(64);
    let module_test = Module::<OverrideBackend>::new(64);
    let fixtures = fixtures(&module_ref, &ci);

    let (extended, back) = (&fixtures.extended, &fixtures.back);
    let key_infos = params(64).ksk_layout(KEY_K);
    let allocated = GLWELayout {
        n: extended.n(),
        base2k: extended.base2k(),
        k: extended.max_k(),
        rank: extended.rank(),
    };
    assert_eq!(
        module_test.ckks_ci_embed_tmp_bytes(extended, &fixtures.src, &key_infos),
        <Module<OverrideBackend> as GLWEKeyswitch<OverrideBackend>>::glwe_keyswitch_tmp_bytes(
            &module_test,
            &allocated,
            &allocated,
            &key_infos
        )
    );
    let trace_bytes = module_test.ckks_ci_trace_tmp_bytes(back, extended, &key_infos);
    assert_eq!(
        trace_bytes,
        OverrideBackend::scratch_aligned(module_test.glwe_bytes_of_from_infos(extended))
            + <Module<OverrideBackend> as GLWEKeyswitch<OverrideBackend>>::glwe_keyswitch_tmp_bytes(
                &module_test,
                extended,
                extended,
                &key_infos
            )
            .max(poulpy_core::GLWECITrace::glwe_ci_trace_tmp_bytes(
                &module_test,
                back,
                extended
            ))
    );
    assert!(
        poulpy_core::GLWECITrace::glwe_ci_trace_tmp_bytes(&module_test, back, extended)
            == poulpy_core::GLWECITrace::glwe_ci_trace_tmp_bytes(&module_ref, back, extended) + CI_TRACE_EXTRA
    );

    // A replicated source maps at its shaping depth, each map rounding into its output through the round hook of its
    // output's ring, which both queries take.
    let shaped = SlotLayout::Replicated(ShapingUnit::U16_20.layout(1).unwrap());
    let (mut replicated, mut replicated_extended) = (fixtures.src.clone(), extended.clone());
    replicated.set_slot_layout(shaped);
    replicated_extended.set_slot_layout(shaped);
    carry::assert_query_takes_extra(
        "ckks_ci_embed_tmp_bytes",
        |bytes| super::ROUND_EXTRA.set(bytes),
        || module_test.ckks_ci_embed_tmp_bytes(extended, &replicated, &key_infos),
    );
    carry::assert_query_takes_extra(
        "ckks_ci_trace_tmp_bytes",
        |bytes| super::ROUND_EXTRA.set(bytes),
        || module_test.ckks_ci_trace_tmp_bytes(back, &replicated_extended, &key_infos),
    );
    super::ROUND_EXTRA.set(super::ROUND_EXTRA_DEFAULT);
    for src in [&fixtures.src, &replicated] {
        let want = round_trip(&module_ref, &fixtures, src);
        assert_untagged("ring maps", [&want.0, &want.1]);
        let counters = [&CI_EMBED_CALLS, &CI_TRACE_CALLS, &super::ROUND_CALLS];
        counters.iter().for_each(|calls| calls.set(0));
        let got = round_trip(&module_test, &fixtures, src);
        let rounds = 2 * usize::from(src.slot_layout() != SlotLayout::Full);
        assert_eq!(counters.map(|calls| calls.get()), [1, 1, rounds]);
        assert_eq!(got, want);
    }

    // A conjugate-invariant output of the wrong degree is refused before the trace is entered.
    let (_, trace_key) = prepared_keys(&module_test, &fixtures);
    let mut wrong = fixture_ciphertext::<_, ConjugateInvariant>(
        &Module::<FFT64Portable>::new(16),
        &layout(params(16), 1, 48, 16, 0, SlotsKind::Complex),
        54,
    );
    let unchanged = snapshot::<FFT64Portable, _, ConjugateInvariant>(&wrong);
    CI_TRACE_CALLS.set(0);
    let err =
        with_scratch::<OverrideBackend, _>(0, |s| module_test.ckks_ci_trace(&mut wrong, extended, &trace_key, s)).unwrap_err();
    assert!(
        matches!(
            err.composition(),
            Some(CKKSCompositionError::InvalidOperand { op: "ckks_ci_trace", .. })
        ),
        "wrong output degree: {err}"
    );
    assert_eq!(CI_TRACE_CALLS.get(), 0);
    assert_eq!(snapshot::<FFT64Portable, _, ConjugateInvariant>(&wrong), unchanged);
}
