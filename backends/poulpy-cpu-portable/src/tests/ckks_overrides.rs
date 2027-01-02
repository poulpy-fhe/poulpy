//! Downstream specialization probes: reference families remain available while
//! polynomial kernels and EvalMod independently select execution and scratch.
use crate::hal_impl::delegating_backend::CKKSOverrideFFT64 as OverrideBackend;
use poulpy_ckks::api::{BSGSPolynomialInfos, CKKSCopyOps, CKKSEvalModOps, CKKSPolynomialEvaluationOps, PowerBasisHelper};
use poulpy_ckks::layouts::eval_mod::EvalMod;
use poulpy_ckks::layouts::{CKKSCiphertextAlloc, CKKSPlaintextAlloc, CKKSPlaintextOwned};
use poulpy_ckks::oep::{
    CKKSCopyImpl, CKKSEvalModImpl, CKKSPolynomialEvaluationImpl, CKKSRoundImpl, ckks_eval_poly_from_power_basis_derived,
    ckks_eval_poly_from_power_basis_tmp_bytes_derived,
};
use poulpy_ckks::polynomial::{BSGSPolynomial, Basis, Parity, SplitStrategy};
use poulpy_ckks::power_basis::PowerBasis;
use poulpy_ckks::reference::conjugate::CKKSConjugateReference;
use poulpy_ckks::reference::copy::CKKSCopyReference;
use poulpy_ckks::reference::eval_mod::CKKSEvalModReference;
use poulpy_ckks::reference::imag::CKKSImagReference;
use poulpy_ckks::reference::rotate::CKKSRotateReference;
use poulpy_ckks::reference::round::CKKSRoundReference;
use poulpy_ckks::test_suite::{
    helpers::{assert_ckks_error, assert_ckks_internal},
    parity::helpers::{fixture_ciphertext, snapshot, with_scratch},
};
use poulpy_ckks::{
    CKKSCompositionError, CKKSCtBounds, CKKSLayout, CKKSModuleInfos, CKKSResult, CoeffsMeta, GLWEPlaintextMeta, Scale,
    SetCKKSInfos, SlotLayout,
};
use poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef;
use poulpy_core::layouts::{
    BSGSMeta, BSGSProgram, GGLWEInfos, GLWEInfos, GLWELayout, GLWEPlaintextInfos, GLWETensorKeyLayout, GLWEToBackendMut,
    GLWEToBackendRef, GetTensorKey, IntPolyInfos, LWEInfos, SetBSGSMeta, SetGLWEPlaintextInfos, SetK, TorusPrecision,
    prepared::GLWETensorKeyPreparedBackendRef,
};
use poulpy_core::{GLWEAutomorphism, GLWECopy, GLWEFill, GLWERotate, GLWEShift};
use poulpy_cpu_oracle::FFT64Oracle;
use poulpy_hal::api::ModuleN;
use poulpy_hal::layouts::{Backend, ConjugateInvariant, HostBytesBackend, Module, ScratchArena, Standard};
use std::cell::{Cell, RefCell};
crate::impl_sampling_host!(OverrideBackend, fft64);

#[test]
fn slot_encoding_commits_only_on_success() {
    use poulpy_ckks::{api::CKKSEncodingOps, layouts::CKKSEncodingBuffer};
    use {crate::hal_impl::delegating_backend::take_declarations, poulpy_hal::layouts::EncodedRole};

    let module = Module::<OverrideBackend>::new(64);
    let mut pt = module.ckks_plaintext_alloc_from_slots::<Standard>(32, 8usize.into(), 8usize.into());
    let mut values = CKKSEncodingBuffer::from_host::<OverrideBackend>(&[0.0f64; 64]);
    take_declarations();
    module.ckks_encode_slots_into(&mut pt, &mut values).unwrap();
    module
        .ckks_encode_coeffs_with_role(&mut pt, &values, EncodedRole::Constant)
        .unwrap();

    let original = [1024.0; 64];
    values.copy_from_host::<OverrideBackend>(&original);
    let before = snapshot::<OverrideBackend, _, Standard>(&pt);
    let check = |op, result: CKKSResult<()>| {
        assert_ckks_error(
            op,
            &result.unwrap_err(),
            CKKSCompositionError::PlaintextCoefficientOverflow { op, encoded_k: 8 },
        )
    };
    check("ckks_encode_slots_into", module.ckks_encode_slots_into(&mut pt, &mut values));
    assert_eq!(values.as_slice(), original);
    check(
        "ckks_encode_slots_with_role",
        module.ckks_encode_slots_with_role(&mut pt, &mut values, EncodedRole::Constant),
    );
    assert_eq!(values.as_slice(), original);
    assert_eq!(take_declarations(), [EncodedRole::Plaintext, EncodedRole::Constant]);
    assert_eq!(snapshot::<OverrideBackend, _, Standard>(&pt), before);
}

thread_local! {
 static FACTORED_CALLS: Cell<usize> = const { Cell::new(0) };
 static FACTORED_EXTRA: Cell<usize> = const { Cell::new(FACTORED_EXTRA_DEFAULT) };
 static POLY_CALLS: Cell<usize> = const { Cell::new(0) };
 static POLY_EXTRA: Cell<usize> = const { Cell::new(POLY_EXTRA_DEFAULT) };
 static EVAL_MOD_CALLS: Cell<usize> = const { Cell::new(0) };
 static SHAPING_CALLS: Cell<usize> = const { Cell::new(0) };
 static SHAPED_ROUND_CALLS: Cell<usize> = const { Cell::new(0) };
 static SHAPED_ROUND_EXTRA: Cell<usize> = const { Cell::new(SHAPED_ROUND_EXTRA_DEFAULT) };
 /// Whether the EvalMod hook runs the reference behind its marked region instead of failing, for probes that need a
 /// whole bootstrap.
 static EVAL_MOD_FORWARD: Cell<bool> = const { Cell::new(false) };
 static MAX_COPY_CAPACITY: Cell<usize> = const { Cell::new(0) };
 static NARROW_COPY_CALLS: Cell<Option<usize>> = const { Cell::new(None) };
 static COPY_CALLS: Cell<usize> = const { Cell::new(0) };
 static ROUND_CALLS: Cell<usize> = const { Cell::new(0) };
 static ROUND_EXTRA: Cell<usize> = const { Cell::new(ROUND_EXTRA_DEFAULT) };
}
const OVERRIDE_SCRATCH: usize = 256;
const FACTORED_EXTRA_DEFAULT: usize = 320;
/// The extra of `ckks_dot_product_pt` while the factored probe runs its weighted sums through it.
const DOT_PT_EXTRA_RUN: usize = 416;
const POLY_EXTRA_DEFAULT: usize = 192;
poulpy_ckks::impl_ckks_plaintext_vec_reference_full!(OverrideBackend);
const COPY_WORKSPACE: usize = 1 << 20;

fn copy_workspace(dst: &impl CKKSCtBounds, src: &impl CKKSCtBounds) -> usize {
    // EvalRound+ copies the sum back after both paths have narrowed.
    if NARROW_COPY_CALLS.get().is_some() && dst.k() == src.k() && dst.size() < dst.max_size() && src.size() < src.max_size() {
        return 64 * COPY_WORKSPACE;
    }
    COPY_WORKSPACE * dst.max_size()
}

unsafe impl CKKSCopyImpl<Standard> for OverrideBackend {
    fn ckks_copy_tmp_bytes<Dst: CKKSCtBounds, Src: CKKSCtBounds>(module: &Module<Self>, dst: &Dst, src: &Src) -> usize {
        copy_workspace(dst, src) + <_ as CKKSCopyReference<_, Standard>>::ckks_copy_tmp_bytes_reference(module, dst, src)
    }
    fn ckks_copy<Dst, Src>(
        module: &Module<Self>,
        dst: &mut Dst,
        src: &Src,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> CKKSResult<()>
    where
        Dst: GLWEToBackendMut<Self, Standard> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendRef<Self, Standard> + CKKSCtBounds,
    {
        COPY_CALLS.set(COPY_CALLS.get() + 1);
        MAX_COPY_CAPACITY.with(|capacity| capacity.set(capacity.get().max(dst.max_size())));
        let workspace = copy_workspace(dst, src);
        if workspace > COPY_WORKSPACE * dst.max_size() {
            NARROW_COPY_CALLS.set(NARROW_COPY_CALLS.get().map(|n| n + 1));
        }
        // The reference refuses before any scratch use, so an arena short of the workspace goes to it and must refuse.
        if scratch.available() < workspace {
            let result = CKKSCopyReference::ckks_copy_reference(module, dst, src, scratch);
            assert!(result.is_err(), "ckks_copy: scratch below the probe's query");
            return result;
        }
        let (mut region, mut remaining) = scratch.borrow().take_region(workspace);
        Self::copy_host_to_view(&mut region, &vec![0x5A; workspace]);
        CKKSCopyReference::ckks_copy_reference(module, dst, src, &mut remaining)
    }
}
mod carry;
mod ckks_first_factor;
mod composite;
mod counted_trace;
mod dft;
mod paco_ship;
mod replicated;
mod ring_map;
poulpy_ckks::impl_ckks_neg_reference_full!(OverrideBackend);
poulpy_ckks::impl_ckks_pow2_reference_full!(OverrideBackend);
poulpy_ckks::impl_ckks_rotate_reference_full!(OverrideBackend);
poulpy_ckks::impl_ckks_inner_sum_reference_full!(OverrideBackend, ConjugateInvariant);
poulpy_ckks::impl_ckks_conjugate_reference_full!(OverrideBackend);
poulpy_ckks::impl_ckks_encryption_reference_full!(OverrideBackend);
poulpy_ckks::impl_ckks_mul_reference_full!(OverrideBackend);
poulpy_ckks::impl_ckks_linear_transformation_reference_full!(OverrideBackend, ConjugateInvariant);
poulpy_ckks::impl_ckks_dot_product_reference_full!(OverrideBackend, ConjugateInvariant);
poulpy_ckks::impl_ckks_add_many_reference_full!(OverrideBackend);
poulpy_ckks::impl_ckks_mul_add_derived_full!(OverrideBackend);
poulpy_ckks::impl_ckks_affine_derived_full!(OverrideBackend);
poulpy_ckks::impl_ckks_mul_sub_derived_full!(OverrideBackend);
poulpy_ckks::impl_ckks_approximation_derived_full!(OverrideBackend);
// The shaped round counts its calls and runs the reference behind a marked region its query adds.
const SHAPED_ROUND_EXTRA_DEFAULT: usize = 448;
unsafe impl<Rg: poulpy_hal::layouts::Ring> poulpy_ckks::oep::CKKSShapedRoundingImpl<Rg> for OverrideBackend {
    fn ckks_shaped_round_correction(
        _module: &Module<Self>,
        carry: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, Rg>,
        h: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, Rg>,
        low: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, Rg>,
        profile: &poulpy_ckks::shaping::ShapingProfile<Rg>,
        lambda: usize,
    ) {
        SHAPING_CALLS.with(|calls| calls.set(calls.get() + 1));
        crate::ckks_round::shaped_round_correction::<Self, Rg>(carry, h, low, profile, lambda);
    }

    fn ckks_shaped_round_tmp_bytes(module: &Module<Self>, n: usize, _cols: usize, size: usize) -> usize {
        SHAPED_ROUND_EXTRA.get() + poulpy_ckks::reference::round::shaped_round_tmp_bytes_reference::<Self, Rg>(module, n, size)
    }

    fn ckks_shaped_round(
        module: &Module<Self>,
        res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        a: &poulpy_hal::layouts::VecZnxBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        profile: &poulpy_ckks::shaping::ShapingProfile<Rg>,
        lambda: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        Module<Self>: poulpy_hal::api::VecZnxNormalize<Self, Rg> + poulpy_hal::api::VecZnxAdd<Self, Rg>,
    {
        SHAPED_ROUND_CALLS.set(SHAPED_ROUND_CALLS.get() + 1);
        carry::with_marked_bytes(SHAPED_ROUND_EXTRA.get(), scratch, |rest| {
            poulpy_ckks::reference::round::shaped_round_reference(
                module, res, res_base2k, res_k, a, a_base2k, profile, lambda, rest,
            )
        })
    }
}
// The round of either ring counts its calls and runs behind a marked region its query adds.
const ROUND_EXTRA_DEFAULT: usize = 960;
macro_rules! impl_counted_round {
    ($ring:ty) => {
        unsafe impl CKKSRoundImpl<$ring> for OverrideBackend {
            fn ckks_round_tmp_bytes<R: CKKSCtBounds, A: CKKSCtBounds>(module: &Module<Self>, res: &R, a: &A) -> usize {
                ROUND_EXTRA.get() + CKKSRoundReference::<Self, $ring>::ckks_round_tmp_bytes_reference(module, res, a)
            }

            fn ckks_round<R, A>(module: &Module<Self>, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, Self>) -> CKKSResult<()>
            where
                R: GLWEToBackendMut<Self, $ring> + CKKSCtBounds + SetCKKSInfos,
                A: GLWEToBackendRef<Self, $ring> + CKKSCtBounds,
            {
                ROUND_CALLS.with(|calls| calls.set(calls.get() + 1));
                carry::with_marked_bytes(ROUND_EXTRA.get(), scratch, |rest| {
                    CKKSRoundReference::<Self, $ring>::ckks_round_reference(module, res, a, rest)
                })
            }
        }
    };
}
impl_counted_round!(Standard);
impl_counted_round!(ConjugateInvariant);
::poulpy_ckks::impl_ckks_replicated_derived_full!(OverrideBackend);
// The conjugate-invariant ring, on which a bootstrap's EvalMod runs, takes the reference of the overridden families,
// the addition aside.
poulpy_ckks::impl_ckks_copy_reference_full!(OverrideBackend, ConjugateInvariant);
poulpy_ckks::impl_ckks_sub_reference_full!(OverrideBackend, ConjugateInvariant);
poulpy_ckks::impl_ckks_factored_polynomial_evaluation_reference_full!(OverrideBackend, ConjugateInvariant);

unsafe impl poulpy_ckks::oep::CKKSFactoredPolynomialEvaluationImpl for OverrideBackend {
    fn ckks_eval_poly_factored_tmp_bytes<R, A, P, T>(
        module: &Module<Self>,
        res: &R,
        a: &[&A],
        poly: &poulpy_ckks::polynomial::EncodedFactoredPolynomial<'_, P>,
        tsk: &T,
    ) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        P: CKKSCtBounds + IntPolyInfos,
        T: GGLWEInfos,
    {
        FACTORED_EXTRA.get()
            + poulpy_ckks::reference::CKKSFactoredPolynomialEvaluationReference::<_, Standard>::ckks_eval_poly_factored_tmp_bytes_reference(
                module, res, a, poly, tsk,
            )
    }
    fn ckks_eval_poly_factored<R, A, P, H>(
        module: &Module<Self>,
        res: &mut R,
        a: &[&A],
        poly: &poulpy_ckks::polynomial::EncodedFactoredPolynomial<'_, P>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> CKKSResult<()>
    where
        R: GLWEToBackendMut<Self> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<Self> + CKKSCtBounds,
        P: GLWEToBackendRef<Self> + CKKSCtBounds + IntPolyInfos,
        H: GetTensorKey<Self>,
    {
        FACTORED_CALLS.set(FACTORED_CALLS.get() + 1);
        carry::with_marked_bytes(FACTORED_EXTRA.get(), scratch, |rest| {
            poulpy_ckks::reference::CKKSFactoredPolynomialEvaluationReference::ckks_eval_poly_factored_reference(
                module, res, a, poly, tsk, rest,
            )
        })
    }
}
poulpy_ckks::impl_ckks_polynomial_evaluation_derived_full!(OverrideBackend, ConjugateInvariant);

// The derived bodies have no reference, so the override forwards to them behind its marked region and keeps the
// derived one-shot form.
unsafe impl CKKSPolynomialEvaluationImpl<Standard> for OverrideBackend {
    fn ckks_eval_poly_from_power_basis_tmp_bytes<R, A, B, T>(module: &Module<Self>, res: &R, x: &A, poly: &B, tsk: &T) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        B: BSGSPolynomialInfos<Self, Standard>,
        B::Coeffs: CKKSCtBounds,
        T: GGLWEInfos,
    {
        POLY_EXTRA.get() + ckks_eval_poly_from_power_basis_tmp_bytes_derived(module, res, x, poly, tsk)
    }

    fn ckks_eval_poly_from_power_basis<R, B, A, G, H>(
        module: &Module<Self>,
        res: &mut R,
        power_basis: &G,
        poly: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> CKKSResult<()>
    where
        R: GLWEToBackendMut<Self, Standard> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
        B: BSGSPolynomialInfos<Self, Standard>,
        B::Coeffs: CKKSCtBounds + GLWEToBackendRef<Self, Standard>,
        A: GLWEToBackendRef<Self, Standard> + CKKSCtBounds + BSGSMeta,
        G: PowerBasisHelper<Self, A, Standard>,
        H: GetTensorKey<Self, Standard>,
    {
        POLY_CALLS.set(POLY_CALLS.get() + 1);
        carry::with_marked_bytes(POLY_EXTRA.get(), scratch, |rest| {
            ckks_eval_poly_from_power_basis_derived(module, res, power_basis, poly, tsk, rest)
        })
    }
}
poulpy_ckks::impl_ckks_eval_mod_reference_full!(OverrideBackend, ConjugateInvariant);

unsafe impl CKKSEvalModImpl<Standard> for OverrideBackend {
    fn ckks_eval_mod_tmp_bytes<R, C, P, F, T>(module: &Module<Self>, res: &R, ct: &C, params: &EvalMod<F, P>, tsk: &T) -> usize
    where
        R: CKKSCtBounds,
        C: CKKSCtBounds,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
        T: GGLWEInfos,
    {
        if EVAL_MOD_FORWARD.get() {
            return OVERRIDE_SCRATCH
                + <_ as CKKSEvalModReference<_, Standard>>::ckks_eval_mod_tmp_bytes_reference(module, res, ct, params, tsk);
        }
        OVERRIDE_SCRATCH
    }
    fn ckks_eval_mod<R, C, P, F, H>(
        module: &Module<Self>,
        res: &mut R,
        ct: &mut C,
        params: &EvalMod<F, P>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> CKKSResult<()>
    where
        R: GLWEToBackendMut<Self, Standard> + GLWEToBackendRef<Self, Standard> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
        C: GLWEToBackendMut<Self, Standard> + GLWEToBackendRef<Self, Standard> + CKKSCtBounds,
        P: IntPolyInfos + CKKSCtBounds + BSGSMeta + GLWEToBackendRef<Self>,
        H: GetTensorKey<Self, Standard>,
    {
        EVAL_MOD_CALLS.with(|calls| calls.set(calls.get() + 1));
        if EVAL_MOD_FORWARD.get() {
            return carry::with_marked_region::<OVERRIDE_SCRATCH, _>(scratch, |rest| {
                CKKSEvalModReference::ckks_eval_mod_reference(module, res, ct, params, tsk, rest)
            });
        }
        let (mut region, _remaining) = scratch.borrow().take_region(OVERRIDE_SCRATCH);
        Self::copy_host_to_view(&mut region, &[0x5A; OVERRIDE_SCRATCH]);
        Err(anyhow::anyhow!("EvalMod override probe").into())
    }
}

struct NoTensorKey;
impl<BE: Backend> GetTensorKey<BE, Standard> for NoTensorKey {
    fn lookup_tensor_key(&self, _: TorusPrecision) -> poulpy_core::Result<GLWETensorKeyPreparedBackendRef<'_, BE, Standard>> {
        panic!("linear polynomial dispatch must not request a tensor key")
    }
}

fn polynomial() -> BSGSPolynomial<CKKSPlaintextOwned<OverrideBackend>> {
    polynomial_of(&[0.0, 1.0])
}

fn polynomial_of(coeffs: &[f64]) -> BSGSPolynomial<CKKSPlaintextOwned<OverrideBackend>> {
    use poulpy_ckks::polynomial::{CKKSPolynomialEncode, Polynomial};
    Polynomial::new(Basis::Monomial, coeffs.to_vec())
        .encode_bsgs_with(
            &Module::<HostBytesBackend>::new(64),
            16usize.into(),
            CoeffsMeta::from_delta_budget(8, 24),
            SplitStrategy::MinDepth,
        )
        .unwrap()
}

/// A polynomial reporting no baby step, which a custom [`BSGSPolynomialInfos`] may.
struct NoBabyStep<'a>(&'a BSGSPolynomial<CKKSPlaintextOwned<OverrideBackend>>);

impl BSGSPolynomialInfos<OverrideBackend, Standard> for NoBabyStep<'_> {
    type Coeffs = CKKSPlaintextOwned<OverrideBackend>;

    fn degree(&self) -> usize {
        self.0.degree()
    }

    fn baby_steps(&self) -> usize {
        0
    }

    fn baby_step(&self, i: usize) -> &[Self::Coeffs] {
        self.0.baby_step(i)
    }

    fn basis(&self) -> Basis {
        self.0.basis()
    }

    fn parity(&self) -> Parity {
        self.0.parity()
    }

    fn log_split(&self) -> usize {
        self.0.log_split()
    }

    fn split_strategy(&self) -> SplitStrategy {
        BSGSPolynomialInfos::<OverrideBackend, Standard>::split_strategy(self.0)
    }

    fn program(&self, folded: bool) -> Option<&BSGSProgram> {
        self.0.program(folded)
    }
}

/// [`polynomial`] with the same imaginary part, each constant one complex plaintext.
fn complex_polynomial() -> BSGSPolynomial<CKKSPlaintextOwned<OverrideBackend>> {
    use poulpy_ckks::polynomial::ComplexPolynomial;
    ComplexPolynomial::new(Basis::Monomial, vec![0.0f64, 1.0], vec![0.0f64, 1.0])
        .encode_bsgs_with(
            &Module::<HostBytesBackend>::new(64),
            16usize.into(),
            CoeffsMeta::from_delta_budget(8, 24),
            SplitStrategy::MinDepth,
        )
        .unwrap()
}

/// One-shot evaluations of real and complex constants enter the selected polynomial and factored hooks, and core's
/// factored evaluation, once each, the hooks behind their marked regions, on exactly their query, which takes each
/// hook's extra and the overriding copy's, and give the oracle's outputs; calls the one-shot entry refuses enter no hook,
/// and evaluations from a power basis it refuses go no further than the hook they call, the destination untouched.
#[test]
fn one_shot_polynomials_enter_the_selected_polynomial_and_factored_hooks() {
    let module_ref = Module::<FFT64Oracle>::new(64);
    let module_test = Module::<OverrideBackend>::new(64);
    let layout = CKKSLayout {
        glwe_layout: GLWELayout {
            n: 64usize.into(),
            base2k: 16usize.into(),
            k: 64usize.into(),
            rank: 1usize.into(),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(16),
            ..Default::default()
        },
    };
    let src = fixture_ciphertext(&module_test, &layout, 61);
    let key_infos = GLWETensorKeyLayout {
        n: 64usize.into(),
        base2k: 16usize.into(),
        k_aux: 16usize.into(),
        rank: 1usize.into(),
        dnum: 4usize.into(),
        k_digit: 16usize.into(),
    };
    let copy_bytes =
        <Module<OverrideBackend> as CKKSCopyOps<OverrideBackend, Standard>>::ckks_copy_tmp_bytes(&module_test, &src, &src);
    let core = &counted_trace::CORE_FACTORED_CALLS;
    let calls = || (POLY_CALLS.get(), FACTORED_CALLS.get(), core.get());
    let reset = || [&POLY_CALLS, &FACTORED_CALLS, core].iter().for_each(|counter| counter.set(0));
    let dot_pt_extra = &paco_ship::DOT_PT_EXTRA;
    for (poly, label) in [(polynomial(), "real constants"), (complex_polynomial(), "complex constants")] {
        dot_pt_extra.set(DOT_PT_EXTRA_RUN);
        let mut want = fixture_ciphertext(&module_ref, &layout, 62);
        let bytes_ref = <Module<FFT64Oracle> as CKKSPolynomialEvaluationOps<FFT64Oracle, Standard>>::ckks_eval_poly_tmp_bytes(
            &module_ref,
            &want,
            &src,
            &poly,
            &key_infos,
        );
        with_scratch::<FFT64Oracle, _>(bytes_ref, |s| {
            module_ref.ckks_eval_poly(&mut want, &src, &poly, &NoTensorKey, s)
        })
        .unwrap();
        let mut dst = fixture_ciphertext(&module_test, &layout, 62);
        let bytes = <Module<OverrideBackend> as CKKSPolynomialEvaluationOps<OverrideBackend, Standard>>::ckks_eval_poly_tmp_bytes(
            &module_test,
            &dst,
            &src,
            &poly,
            &key_infos,
        );
        // The ordinary reference families use less than COPY_WORKSPACE here.
        assert!(bytes >= copy_bytes, "{label}: the query misses the overriding copy's");
        for (extra, default) in [
            (&POLY_EXTRA, POLY_EXTRA_DEFAULT),
            (&FACTORED_EXTRA, FACTORED_EXTRA_DEFAULT),
            (dot_pt_extra, DOT_PT_EXTRA_RUN),
        ] {
            carry::assert_query_takes_extra(
                label,
                |bytes| extra.set(bytes),
                || {
                    <Module<OverrideBackend> as CKKSPolynomialEvaluationOps<OverrideBackend, Standard>>::ckks_eval_poly_tmp_bytes(
                        &module_test,
                        &dst,
                        &src,
                        &poly,
                        &key_infos,
                    )
                },
            );
            extra.set(default);
        }
        reset();
        paco_ship::DOT_PT_CALLS.set(0);
        with_scratch::<OverrideBackend, _>(bytes, |s| module_test.ckks_eval_poly(&mut dst, &src, &poly, &NoTensorKey, s))
            .unwrap();
        assert_eq!(calls(), (1, 1, 1), "{label}");
        assert!(
            paco_ship::DOT_PT_CALLS.get() > 0,
            "{label}: the weighted sums skipped the selected dot product"
        );
        assert_eq!(
            snapshot::<OverrideBackend, _, Standard>(&dst),
            snapshot::<FFT64Oracle, _, Standard>(&want),
            "ckks_eval_poly, {label}"
        );

        reset();
        let before = snapshot::<OverrideBackend, _, Standard>(&dst);
        let short = with_scratch::<OverrideBackend, _>(bytes - 1, |s| {
            module_test.ckks_eval_poly(&mut dst, &src, &poly, &NoTensorKey, s)
        })
        .unwrap_err();
        assert_ckks_internal(
            label,
            &short,
            &format!("ckks_eval_poly needs a scratch arena of {bytes} bytes, got {}", bytes - 1),
        );
        assert_eq!(
            snapshot::<OverrideBackend, _, Standard>(&dst),
            before,
            "{label}: a refused evaluation wrote dst"
        );
        let mut wide = fixture_ciphertext(
            &module_test,
            &CKKSLayout {
                glwe_layout: GLWELayout {
                    n: 128usize.into(),
                    ..layout.glwe_layout
                },
                meta: layout.meta,
            },
            63,
        );
        let wide_before = snapshot::<OverrideBackend, _, Standard>(&wide);
        let above =
            with_scratch::<OverrideBackend, _>(0, |s| module_test.ckks_eval_poly(&mut wide, &src, &poly, &NoTensorKey, s))
                .unwrap_err();
        assert_ckks_error(
            label,
            &above,
            CKKSCompositionError::InvalidOperand {
                op: "ckks_eval_poly",
                reason: "operand degree exceeds the module degree".into(),
            },
        );
        assert_eq!(
            snapshot::<OverrideBackend, _, Standard>(&wide),
            wide_before,
            "{label}: a refused evaluation wrote its destination"
        );
        let no_baby_step = with_scratch::<OverrideBackend, _>(0, |s| {
            module_test.ckks_eval_poly(&mut dst, &src, &NoBabyStep(&poly), &NoTensorKey, s)
        })
        .unwrap_err();
        assert_ckks_error(
            label,
            &no_baby_step,
            CKKSCompositionError::InvalidOperand {
                op: "ckks_eval_poly",
                reason: "the polynomial has no baby step".into(),
            },
        );
        assert_eq!(
            snapshot::<OverrideBackend, _, Standard>(&dst),
            before,
            "{label}: a refused evaluation wrote dst"
        );
        assert_eq!(calls(), (0, 0, 0), "{label}: a refused evaluation entered a hook");
        dot_pt_extra.set(0);
    }

    let quadratic = polynomial_of(&[0.125, -0.25, 0.0625]);
    let mut dst = fixture_ciphertext(&module_test, &layout, 62);
    let before = snapshot::<OverrideBackend, _, Standard>(&dst);
    for (label, basis, reason) in [
        (
            "basis mismatch",
            PowerBasis::new(Basis::Chebyshev, src.clone()),
            "polynomial basis Monomial does not match power basis Chebyshev",
        ),
        (
            "missing power",
            PowerBasis::new(Basis::Monomial, src.clone()),
            "the power basis lacks a power the polynomial reads",
        ),
    ] {
        reset();
        let err = with_scratch::<OverrideBackend, _>(0, |s| {
            module_test.ckks_eval_poly_from_power_basis(&mut dst, &basis, &quadratic, &NoTensorKey, s)
        })
        .unwrap_err();
        assert_ckks_error(
            label,
            &err,
            CKKSCompositionError::InvalidOperand {
                op: "ckks_eval_poly_from_power_basis",
                reason: reason.into(),
            },
        );
        assert_eq!(
            snapshot::<OverrideBackend, _, Standard>(&dst),
            before,
            "{label}: a refused evaluation wrote res"
        );
        assert_eq!(
            calls(),
            (1, 0, 0),
            "{label}: a refused evaluation went past the hook it calls"
        );
    }
}

/// A dot product whose query charges its extra only to a destination ending inside a limb: the one-shot evaluation of an
/// input of 59 bits in a 64-bit allocation into a result of 59 bits, on exactly its query, runs its weighted sum into a
/// temporary of the input's width behind that extra and gives the oracle's output.
#[test]
fn factored_query_sizes_the_dot_product_at_the_widths_it_runs() {
    let module_ref = Module::<FFT64Oracle>::new(64);
    let module_test = Module::<OverrideBackend>::new(64);
    let layout = CKKSLayout {
        glwe_layout: GLWELayout {
            n: 64usize.into(),
            base2k: 16usize.into(),
            k: 64usize.into(),
            rank: 1usize.into(),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(16),
            ..Default::default()
        },
    };
    let key_infos = GLWETensorKeyLayout {
        n: 64usize.into(),
        base2k: 16usize.into(),
        k_aux: 16usize.into(),
        rank: 1usize.into(),
        dnum: 4usize.into(),
        k_digit: 16usize.into(),
    };
    let poly = polynomial();
    let mut src = fixture_ciphertext(&module_test, &layout, 61);
    src.set_k(59usize.into());
    let mut want = fixture_ciphertext(&module_ref, &layout, 62);
    want.set_k(59usize.into());
    let bytes_ref = <Module<FFT64Oracle> as CKKSPolynomialEvaluationOps<FFT64Oracle, Standard>>::ckks_eval_poly_tmp_bytes(
        &module_ref,
        &want,
        &src,
        &poly,
        &key_infos,
    );
    with_scratch::<FFT64Oracle, _>(bytes_ref, |s| {
        module_ref.ckks_eval_poly(&mut want, &src, &poly, &NoTensorKey, s)
    })
    .unwrap();

    let mut dst = fixture_ciphertext(&module_test, &layout, 62);
    dst.set_k(59usize.into());
    // Above the overriding copy's workspace, so that the extra sets the arena.
    paco_ship::DOT_PT_PARTIAL_ONLY.set(true);
    paco_ship::DOT_PT_EXTRA.set(8 * COPY_WORKSPACE);
    let bytes = <Module<OverrideBackend> as CKKSPolynomialEvaluationOps<OverrideBackend, Standard>>::ckks_eval_poly_tmp_bytes(
        &module_test,
        &dst,
        &src,
        &poly,
        &key_infos,
    );
    paco_ship::DOT_PT_CALLS.set(0);
    let result =
        with_scratch::<OverrideBackend, _>(bytes, |s| module_test.ckks_eval_poly(&mut dst, &src, &poly, &NoTensorKey, s));
    paco_ship::DOT_PT_EXTRA.set(0);
    paco_ship::DOT_PT_PARTIAL_ONLY.set(false);
    result.unwrap();
    assert!(
        paco_ship::DOT_PT_CALLS.get() > 0,
        "the weighted sum skipped the selected dot product"
    );
    assert_eq!(
        snapshot::<OverrideBackend, _, Standard>(&dst),
        snapshot::<FFT64Oracle, _, Standard>(&want),
        "ckks_eval_poly into a partial-limb result"
    );
}

#[test]
fn eval_mod_dispatch_uses_its_independent_scratch_query() {
    use poulpy_ckks::layouts::eval_mod::{EvalMod, EvalModBase, EvalModPlan, EvalModPoly};
    use poulpy_ckks::polynomial::{Basis, Polynomial, SplitStrategy};
    let module = Module::<OverrideBackend>::new(64);
    let mut src = module.ckks_ciphertext_alloc(16usize.into(), 64usize.into());
    src.set_meta(GLWEPlaintextMeta {
        scale: Scale::Log(16),
        ..Default::default()
    });
    let mut dst = module.ckks_ciphertext_alloc_from_infos(&src);
    let params = EvalMod {
        plan: EvalModPlan::complex_exponential(
            1,
            1,
            0,
            SplitStrategy::MinDepth,
            CoeffsMeta {
                k: 32usize.into(),
                meta: GLWEPlaintextMeta {
                    scale: Scale::Log(8),
                    ..Default::default()
                },
                fewest_limbs: false,
            },
            16,
        ),
        range_extension_consts: None,
        f_mod_input_offset: None,
        f_mod_base: EvalModBase::Bsgs(polynomial()),
        f_mod_inv_bsgs: None,
        f_mod_poly: EvalModPoly::Real(Polynomial::new(Basis::Monomial, vec![0.0f64, 1.0])),
        f_mod_inv_poly: None,
    };
    let key_infos = GLWETensorKeyLayout {
        n: 64usize.into(),
        base2k: 16usize.into(),
        k_aux: 16usize.into(),
        rank: 1usize.into(),
        dnum: 4usize.into(),
        k_digit: 16usize.into(),
    };
    let bytes = <Module<OverrideBackend> as CKKSEvalModOps<OverrideBackend, Standard>>::ckks_eval_mod_tmp_bytes(
        &module, &dst, &src, &params, &key_infos,
    );
    assert_eq!(bytes, OVERRIDE_SCRATCH);
    module.glwe_fill_from_source(&mut dst, &mut module.source([5u8; 32]));
    let unchanged = snapshot::<OverrideBackend, _, Standard>(&dst);
    EVAL_MOD_CALLS.with(|calls| calls.set(0));
    let err = with_scratch::<OverrideBackend, _>(bytes, |s| {
        module.ckks_eval_mod(&mut dst, &mut src.clone(), &params, &NoTensorKey, s)
    })
    .unwrap_err();
    assert_ckks_internal("ckks_eval_mod", &err, "EvalMod override probe");
    assert_eq!(EVAL_MOD_CALLS.with(Cell::get), 1);
    assert_eq!(
        snapshot::<OverrideBackend, _, Standard>(&dst),
        unchanged,
        "the probe wrote the destination"
    );
}

#[test]
fn eval_mod_reference_sizes_the_final_destination_copy() {
    use poulpy_ckks::{
        CKKSInfos,
        layouts::eval_mod::{EvalMod, EvalModBase, EvalModPlan, EvalModPoly, EvalModType},
        polynomial::{Basis, CKKSPolynomialEncode, ComplexPolynomial, Polynomial, SplitStrategy},
        reference::eval_mod::{CKKSEvalModReference, ckks_eval_mod_tmp_bytes_reference},
    };
    use poulpy_hal::layouts::ZnxViewMut;
    let module_test = Module::<OverrideBackend>::new(64);
    let module_ref = Module::<FFT64Oracle>::new(64);
    let host = Module::<HostBytesBackend>::new(64);
    let coeff_meta = CoeffsMeta::from_delta_budget(8, 8);
    let poly = || Polynomial::new(Basis::Monomial, vec![0.125f64, 0.5]);
    let encoded = || {
        poly()
            .encode_bsgs_with(&host, 16usize.into(), coeff_meta, SplitStrategy::MinDepth)
            .unwrap()
    };
    let complex_poly = || ComplexPolynomial::new(Basis::Monomial, vec![0.125, 0.5], vec![0.125, 0.5]);
    let key_infos = GLWETensorKeyLayout {
        n: 64usize.into(),
        base2k: 16usize.into(),
        k_aux: 16usize.into(),
        rank: 1usize.into(),
        dnum: 4usize.into(),
        k_digit: 16usize.into(),
    };
    let mut src = module_test.ckks_ciphertext_alloc(16usize.into(), 64usize.into());
    src.set_meta(GLWEPlaintextMeta {
        scale: Scale::Log(16),
        ..Default::default()
    });
    src.data_mut().at_mut(0, 0)[0] = 128;
    src.data_mut().at_mut(1, 0)[1] = -64;
    let source_before = snapshot::<OverrideBackend, _, Standard>(&src);
    for (complex, inverse) in [(false, false), (true, false), (false, true)] {
        let params = EvalMod {
            plan: EvalModPlan {
                // A real polynomial takes a cosine plan, whose range extension composes the inverse.
                eval_mod_type: if complex {
                    EvalModType::ExpCmplx
                } else {
                    EvalModType::CosCheby
                },
                ..EvalModPlan::complex_exponential(1, 1, 0, SplitStrategy::MinDepth, coeff_meta, 16)
            },
            range_extension_consts: None,
            f_mod_input_offset: None,
            f_mod_base: EvalModBase::Bsgs(if complex {
                complex_poly()
                    .encode_bsgs_with(&host, 16usize.into(), coeff_meta, SplitStrategy::MinDepth)
                    .unwrap()
            } else {
                encoded()
            }),
            f_mod_inv_bsgs: inverse.then(encoded),
            f_mod_poly: if complex {
                EvalModPoly::Complex(complex_poly())
            } else {
                EvalModPoly::Real(poly())
            },
            f_mod_inv_poly: inverse.then(poly),
        };
        for capacity_k in [128usize, 192] {
            let mut dst = module_test.ckks_ciphertext_alloc(src.base2k(), capacity_k.into());
            dst.set_meta(src.meta());
            dst.set_k(src.k());
            dst.data_mut().raw_mut().fill(0x55);
            assert!(dst.max_size() > src.max_size());
            let capacity = dst.max_size();
            let mut expected = dst.clone();
            let expected_bytes = <Module<FFT64Oracle> as CKKSEvalModOps<FFT64Oracle, Standard>>::ckks_eval_mod_tmp_bytes(
                &module_ref,
                &expected,
                &src,
                &params,
                &key_infos,
            );
            with_scratch::<FFT64Oracle, _>(expected_bytes, |s| {
                module_ref.ckks_eval_mod(&mut expected, &mut src.clone(), &params, &NoTensorKey, s)
            })
            .unwrap();

            // Bypass the independent EvalMod dispatch probe and exercise its
            // real reference circuit with the destination-dependent copy override.
            let query =
                || ckks_eval_mod_tmp_bytes_reference::<_, _, _, _, _, _, Standard>(&module_test, &dst, &src, &params, &key_infos);
            for (extra, default) in [(&POLY_EXTRA, POLY_EXTRA_DEFAULT), (&FACTORED_EXTRA, FACTORED_EXTRA_DEFAULT)] {
                carry::assert_query_takes_extra("ckks_eval_mod_tmp_bytes", |bytes| extra.set(bytes), query);
                extra.set(default);
            }
            let bytes = query();
            MAX_COPY_CAPACITY.set(0);
            with_scratch::<OverrideBackend, _>(bytes, |s| {
                module_test.ckks_eval_mod_reference(&mut dst, &mut src.clone(), &params, &NoTensorKey, s)
            })
            .unwrap();
            assert_eq!(MAX_COPY_CAPACITY.get(), capacity);
            assert_eq!(
                snapshot::<OverrideBackend, _, Standard>(&dst),
                snapshot::<FFT64Oracle, _, Standard>(&expected),
                "EvalMod differs from the oracle's"
            );
            assert_eq!(dst.max_size(), capacity);
            assert_eq!(
                snapshot::<OverrideBackend, _, Standard>(&src),
                source_before,
                "EvalMod changed its source"
            );
        }
    }
}

/// A one-term sum and an empty window copy: both queries are their documented maxima, which the overriding copy sets,
/// both enter that copy at the destination's capacity and give the oracle's outputs, and calls the API refuses before
/// any scratch never reach it.
#[test]
fn add_many_and_inner_sum_queries_cover_the_selected_copy() {
    use poulpy_ckks::api::{CKKSAddManyOps, CKKSAddOps, CKKSInnerSumOps};
    use poulpy_core::GLWETrace;
    use poulpy_core::layouts::{GLWEAutomorphismKeyLayout, GLWEAutomorphismKeyPrepared};
    use poulpy_hal::layouts::ZnxViewMut;
    use std::collections::HashMap;
    let module_test = Module::<OverrideBackend>::new(64);
    let module_ref = Module::<FFT64Oracle>::new(64);
    let mut a = module_test.ckks_ciphertext_alloc(16usize.into(), 64usize.into());
    a.set_meta(GLWEPlaintextMeta {
        scale: Scale::Log(16),
        ..Default::default()
    });
    a.data_mut().at_mut(0, 0)[0] = 128;
    a.data_mut().at_mut(1, 0)[1] = -64;
    let key = GLWEAutomorphismKeyLayout {
        n: 64usize.into(),
        base2k: 16usize.into(),
        dnum: 4usize.into(),
        k_aux: 16usize.into(),
        rank: 1usize.into(),
        k_digit: 16usize.into(),
    };
    let no_keys: HashMap<i64, GLWEAutomorphismKeyPrepared<_, OverrideBackend>> = HashMap::new();
    let no_keys_ref: HashMap<i64, GLWEAutomorphismKeyPrepared<_, FFT64Oracle>> = HashMap::new();
    let destination = || {
        let mut res = module_test.ckks_ciphertext_alloc(16usize.into(), 128usize.into());
        res.data_mut().raw_mut().fill(0x55);
        res
    };

    let mut res = destination();
    let mut expected = destination();
    let bytes =
        <Module<FFT64Oracle> as CKKSAddManyOps<FFT64Oracle, Standard>>::ckks_add_many_tmp_bytes(&module_ref, &expected, &a);
    with_scratch::<FFT64Oracle, _>(bytes, |s| module_ref.ckks_add_many(usize::MAX, &mut expected, &[&a], s)).unwrap();
    let bytes =
        <Module<OverrideBackend> as CKKSAddManyOps<OverrideBackend, Standard>>::ckks_add_many_tmp_bytes(&module_test, &res, &a);
    let copy = <Module<OverrideBackend> as CKKSCopyOps<OverrideBackend, Standard>>::ckks_copy_tmp_bytes(&module_test, &res, &a);
    assert_eq!(
        bytes,
        <Module<OverrideBackend> as CKKSAddOps<OverrideBackend, Standard>>::ckks_add_tmp_bytes(&module_test, res.max_size())
            .max(<Module<OverrideBackend> as poulpy_core::GLWENormalize<
                OverrideBackend,
                Standard,
            >>::glwe_normalize_tmp_bytes(&module_test))
            .max(copy)
    );
    assert_eq!(bytes, copy, "the overriding copy does not bound the sum");
    MAX_COPY_CAPACITY.set(0);
    with_scratch::<OverrideBackend, _>(bytes, |s| module_test.ckks_add_many(usize::MAX, &mut res, &[&a], s)).unwrap();
    assert_eq!(MAX_COPY_CAPACITY.get(), res.max_size());
    assert_eq!(
        snapshot::<OverrideBackend, _, Standard>(&res),
        snapshot::<FFT64Oracle, _, Standard>(&expected),
        "ckks_add_many"
    );

    let mut res = destination();
    let mut expected = destination();
    let bytes = <Module<FFT64Oracle> as CKKSInnerSumOps<FFT64Oracle, Standard>>::ckks_inner_sum_tmp_bytes(
        &module_ref,
        &expected,
        &a,
        &key,
    );
    with_scratch::<FFT64Oracle, _>(bytes, |s| {
        module_ref.ckks_inner_sum(0, 0, false, &mut expected, &a, &no_keys_ref, s)
    })
    .unwrap();
    let bytes = <Module<OverrideBackend> as CKKSInnerSumOps<OverrideBackend, Standard>>::ckks_inner_sum_tmp_bytes(
        &module_test,
        &res,
        &a,
        &key,
    );
    let copy = <Module<OverrideBackend> as CKKSCopyOps<OverrideBackend, Standard>>::ckks_copy_tmp_bytes(&module_test, &res, &a);
    assert_eq!(
        bytes,
        copy.max(
            <Module<OverrideBackend> as GLWETrace<OverrideBackend, Standard>>::glwe_trace_assign_tmp_bytes(
                &module_test,
                &res,
                &key
            )
        )
    );
    assert_eq!(bytes, copy, "the overriding copy does not bound the inner sum");
    MAX_COPY_CAPACITY.set(0);
    with_scratch::<OverrideBackend, _>(bytes, |s| module_test.ckks_inner_sum(0, 0, false, &mut res, &a, &no_keys, s)).unwrap();
    assert_eq!(MAX_COPY_CAPACITY.get(), res.max_size());
    assert_eq!(
        snapshot::<OverrideBackend, _, Standard>(&res),
        snapshot::<FFT64Oracle, _, Standard>(&expected),
        "ckks_inner_sum"
    );

    MAX_COPY_CAPACITY.set(0);
    let mut res = destination();
    let unchanged = snapshot::<OverrideBackend, _, Standard>(&res);
    let err = with_scratch::<OverrideBackend, _>(0, |s| module_test.ckks_add_many(0, &mut res, &[&a], s)).unwrap_err();
    assert_ckks_error(
        "ckks_add_many with normalize_after 0",
        &err,
        CKKSCompositionError::InvalidOperand {
            op: "ckks_add_many",
            reason: "normalize_after must be at least 1".into(),
        },
    );
    assert_eq!(
        snapshot::<OverrideBackend, _, Standard>(&res),
        unchanged,
        "a refused sum wrote res"
    );
    let err = with_scratch::<OverrideBackend, _>(0, |s| module_test.ckks_inner_sum(32, 1, false, &mut res, &a, &no_keys, s))
        .unwrap_err();
    assert_ckks_error(
        "ckks_inner_sum past the slots",
        &err,
        CKKSCompositionError::InvalidOperand {
            op: "ckks_inner_sum",
            reason: format!(
                "2^1 batches of 2^32 slots exceed the {} slots",
                module_test.ckks_max_slots::<Standard>()
            ),
        },
    );
    assert_eq!(
        snapshot::<OverrideBackend, _, Standard>(&res),
        unchanged,
        "a refused inner sum wrote res"
    );
    assert_eq!(MAX_COPY_CAPACITY.get(), 0);
}

// The query proxy keeps actual lower-layer arithmetic while independently
// increasing copy, shift, and rotation workspaces. No concrete backend layout is changed.
struct CoreQueryOverrides<'a> {
    module: &'a Module<OverrideBackend>,
    rotate_workspace: usize,
    copy_calls: RefCell<Vec<(TorusPrecision, usize)>>,
    imag_calls: RefCell<Vec<ImagCoreCall>>,
}

#[derive(Debug, PartialEq, Eq)]
enum ImagCoreCall {
    LeftShift(usize),
    Rotate(i64),
    RotateAssign(i64),
}
const CORE_COPY_WORKSPACE: usize = 3 << 20;
const CORE_SHIFT_WORKSPACE: usize = 2 << 20;
impl CKKSCopyReference<OverrideBackend, Standard> for CoreQueryOverrides<'_> {}
impl CKKSRotateReference<OverrideBackend, Standard> for CoreQueryOverrides<'_> {}
impl CKKSConjugateReference<OverrideBackend> for CoreQueryOverrides<'_> {}
impl CKKSImagReference<OverrideBackend> for CoreQueryOverrides<'_> {}

impl poulpy_ckks::api::CKKSRoundOps<OverrideBackend> for CoreQueryOverrides<'_> {
    fn ckks_round_tmp_bytes<Dst: poulpy_ckks::CKKSCtBounds, Src: poulpy_ckks::CKKSCtBounds>(
        &self,
        dst: &Dst,
        src: &Src,
    ) -> usize {
        poulpy_ckks::api::CKKSRoundOps::<OverrideBackend>::ckks_round_tmp_bytes(self.module, dst, src)
    }

    fn ckks_round<Dst, Src>(
        &self,
        dst: &mut Dst,
        src: &Src,
        scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, OverrideBackend>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        Dst: poulpy_core::layouts::GLWEToBackendMut<OverrideBackend> + poulpy_ckks::CKKSCtBounds + poulpy_ckks::SetCKKSInfos,
        Src: poulpy_core::layouts::GLWEToBackendRef<OverrideBackend> + poulpy_ckks::CKKSCtBounds,
    {
        self.module.ckks_round(dst, src, scratch)
    }
}

impl GLWECopy<OverrideBackend, Standard> for CoreQueryOverrides<'_> {
    fn glwe_copy_tmp_bytes<R: GLWEInfos, A: GLWEInfos>(&self, res: &R, a: &A) -> usize {
        self.copy_calls.borrow_mut().push((res.k(), res.max_size()));
        CORE_COPY_WORKSPACE
            + (res.k().as_usize() + res.max_size()) * 64
            + <_ as GLWECopy<_, Standard>>::glwe_copy_tmp_bytes(self.module, res, a)
    }
    fn glwe_copy<R, A>(&self, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, OverrideBackend>)
    where
        R: GLWEToBackendMut<OverrideBackend, Standard>,
        A: GLWEToBackendRef<OverrideBackend, Standard>,
    {
        let layout = {
            let res = res.to_backend_ref();
            (res.k(), res.max_size())
        };
        self.copy_calls.borrow_mut().push(layout);
        let (_workspace, mut remaining) = scratch
            .borrow()
            .take_region(CORE_COPY_WORKSPACE + (layout.0.as_usize() + layout.1) * 64);
        GLWECopy::glwe_copy(self.module, res, a, &mut remaining)
    }
    fn glwe_extract_int_tmp_bytes(&self) -> usize {
        <_ as GLWECopy<_, Standard>>::glwe_extract_int_tmp_bytes(self.module)
    }
    fn glwe_extract_int<R, A>(&self, res: &mut R, a: &A, a_k: TorusPrecision, scratch: &mut ScratchArena<'_, OverrideBackend>)
    where
        R: GLWEToBackendMut<OverrideBackend, Standard> + IntPolyInfos,
        A: GLWEToBackendRef<OverrideBackend, Standard>,
    {
        GLWECopy::glwe_extract_int(self.module, res, a, a_k, scratch)
    }
}

impl GLWEShift<OverrideBackend, Standard> for CoreQueryOverrides<'_> {
    fn glwe_shift_tmp_bytes(&self, res_size: usize) -> usize {
        CORE_SHIFT_WORKSPACE + <_ as GLWEShift<_, Standard>>::glwe_shift_tmp_bytes(self.module, res_size)
    }
    fn glwe_rsh_assign<R>(&self, k: usize, res: &mut R, scratch: &mut ScratchArena<'_, OverrideBackend>)
    where
        R: GLWEToBackendMut<OverrideBackend, Standard>,
    {
        let (_workspace, mut remaining) = scratch.borrow().take_region(CORE_SHIFT_WORKSPACE);
        GLWEShift::glwe_rsh_assign(self.module, k, res, &mut remaining)
    }
    fn glwe_lsh_assign<R>(&self, res: &mut R, k: usize, scratch: &mut ScratchArena<'_, OverrideBackend>)
    where
        R: GLWEToBackendMut<OverrideBackend, Standard>,
    {
        let (_workspace, mut remaining) = scratch.borrow().take_region(CORE_SHIFT_WORKSPACE);
        GLWEShift::glwe_lsh_assign(self.module, res, k, &mut remaining)
    }
    fn glwe_lsh<R, A>(&self, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, OverrideBackend>)
    where
        R: GLWEToBackendMut<OverrideBackend, Standard>,
        A: GLWEToBackendRef<OverrideBackend, Standard>,
    {
        self.imag_calls.borrow_mut().push(ImagCoreCall::LeftShift(k));
        let (_workspace, mut remaining) = scratch.borrow().take_region(CORE_SHIFT_WORKSPACE);
        GLWEShift::glwe_lsh(self.module, res, a, k, &mut remaining)
    }
    fn glwe_lsh_add<R, A>(&self, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, OverrideBackend>)
    where
        R: GLWEToBackendMut<OverrideBackend, Standard>,
        A: GLWEToBackendRef<OverrideBackend, Standard>,
    {
        let (_workspace, mut remaining) = scratch.borrow().take_region(CORE_SHIFT_WORKSPACE);
        GLWEShift::glwe_lsh_add(self.module, res, a, k, &mut remaining)
    }
    fn glwe_lsh_sub<R, A>(&self, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, OverrideBackend>)
    where
        R: GLWEToBackendMut<OverrideBackend, Standard>,
        A: GLWEToBackendRef<OverrideBackend, Standard>,
    {
        let (_workspace, mut remaining) = scratch.borrow().take_region(CORE_SHIFT_WORKSPACE);
        GLWEShift::glwe_lsh_sub(self.module, res, a, k, &mut remaining)
    }
}

impl ModuleN for CoreQueryOverrides<'_> {
    fn n(&self) -> usize {
        ModuleN::n(self.module)
    }
}

impl GLWERotate<OverrideBackend> for CoreQueryOverrides<'_> {
    fn glwe_rotate_tmp_bytes(&self) -> usize {
        self.rotate_workspace + GLWERotate::glwe_rotate_tmp_bytes(self.module)
    }
    fn glwe_rotate<R, A>(&self, k: i64, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<OverrideBackend>,
        A: GLWEToBackendRef<OverrideBackend>,
    {
        self.imag_calls.borrow_mut().push(ImagCoreCall::Rotate(k));
        GLWERotate::glwe_rotate(self.module, k, res, a)
    }
    fn glwe_rotate_assign<R>(&self, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, OverrideBackend>)
    where
        R: GLWEToBackendMut<OverrideBackend>,
    {
        self.imag_calls.borrow_mut().push(ImagCoreCall::RotateAssign(k));
        let (_workspace, mut remaining) = scratch.borrow().take_region(self.rotate_workspace);
        GLWERotate::glwe_rotate_assign(self.module, k, res, &mut remaining)
    }
}

impl GLWEAutomorphism<OverrideBackend, Standard> for CoreQueryOverrides<'_> {
    fn glwe_automorphism_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        <_ as GLWEAutomorphism<_, Standard>>::glwe_automorphism_tmp_bytes(self.module, res_infos, a_infos, key_infos)
    }
    fn glwe_automorphism<R, A>(
        &self,
        res: &mut R,
        a: &A,
        key: &GLWEAutomorphismKeyPreparedBackendRef<'_, OverrideBackend, Standard>,
        scratch: &mut ScratchArena<'_, OverrideBackend>,
    ) where
        R: GLWEToBackendMut<OverrideBackend, Standard> + GLWEInfos,
        A: GLWEToBackendRef<OverrideBackend, Standard> + GLWEInfos,
    {
        GLWEAutomorphism::glwe_automorphism(self.module, res, a, key, scratch)
    }
    fn glwe_automorphism_assign<R>(
        &self,
        res: &mut R,
        key: &GLWEAutomorphismKeyPreparedBackendRef<'_, OverrideBackend, Standard>,
        scratch: &mut ScratchArena<'_, OverrideBackend>,
    ) where
        R: GLWEToBackendMut<OverrideBackend, Standard> + GLWEInfos,
    {
        GLWEAutomorphism::glwe_automorphism_assign(self.module, res, key, scratch)
    }
    fn glwe_automorphism_add<R, A>(
        &self,
        res: &mut R,
        a: &A,
        key: &GLWEAutomorphismKeyPreparedBackendRef<'_, OverrideBackend, Standard>,
        scratch: &mut ScratchArena<'_, OverrideBackend>,
    ) where
        R: GLWEToBackendMut<OverrideBackend, Standard> + GLWEInfos,
        A: GLWEToBackendRef<OverrideBackend, Standard> + GLWEInfos,
    {
        GLWEAutomorphism::glwe_automorphism_add(self.module, res, a, key, scratch)
    }
    fn glwe_automorphism_add_assign<R>(
        &self,
        res: &mut R,
        key: &GLWEAutomorphismKeyPreparedBackendRef<'_, OverrideBackend, Standard>,
        scratch: &mut ScratchArena<'_, OverrideBackend>,
    ) where
        R: GLWEToBackendMut<OverrideBackend, Standard> + GLWEInfos,
    {
        GLWEAutomorphism::glwe_automorphism_add_assign(self.module, res, key, scratch)
    }
    fn glwe_automorphism_sub<R, A>(
        &self,
        res: &mut R,
        a: &A,
        key: &GLWEAutomorphismKeyPreparedBackendRef<'_, OverrideBackend, Standard>,
        scratch: &mut ScratchArena<'_, OverrideBackend>,
    ) where
        R: GLWEToBackendMut<OverrideBackend, Standard> + GLWEInfos,
        A: GLWEToBackendRef<OverrideBackend, Standard> + GLWEInfos,
    {
        GLWEAutomorphism::glwe_automorphism_sub(self.module, res, a, key, scratch)
    }
    fn glwe_automorphism_sub_negate<R, A>(
        &self,
        res: &mut R,
        a: &A,
        key: &GLWEAutomorphismKeyPreparedBackendRef<'_, OverrideBackend, Standard>,
        scratch: &mut ScratchArena<'_, OverrideBackend>,
    ) where
        R: GLWEToBackendMut<OverrideBackend, Standard> + GLWEInfos,
        A: GLWEToBackendRef<OverrideBackend, Standard> + GLWEInfos,
    {
        GLWEAutomorphism::glwe_automorphism_sub_negate(self.module, res, a, key, scratch)
    }
    fn glwe_automorphism_sub_assign<R>(
        &self,
        res: &mut R,
        key: &GLWEAutomorphismKeyPreparedBackendRef<'_, OverrideBackend, Standard>,
        scratch: &mut ScratchArena<'_, OverrideBackend>,
    ) where
        R: GLWEToBackendMut<OverrideBackend, Standard> + GLWEInfos,
    {
        GLWEAutomorphism::glwe_automorphism_sub_assign(self.module, res, key, scratch)
    }
    fn glwe_automorphism_sub_negate_assign<R>(
        &self,
        res: &mut R,
        key: &GLWEAutomorphismKeyPreparedBackendRef<'_, OverrideBackend, Standard>,
        scratch: &mut ScratchArena<'_, OverrideBackend>,
    ) where
        R: GLWEToBackendMut<OverrideBackend, Standard> + GLWEInfos,
    {
        GLWEAutomorphism::glwe_automorphism_sub_negate_assign(self.module, res, key, scratch)
    }
    fn glwe_automorphism_many_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        <_ as GLWEAutomorphism<_, Standard>>::glwe_automorphism_many_tmp_bytes(self.module, res_infos, a_infos, key_infos)
    }
    fn glwe_automorphism_many<R, A>(
        &self,
        res: &mut [&mut R],
        a: &A,
        keys: &[&GLWEAutomorphismKeyPreparedBackendRef<'_, OverrideBackend, Standard>],
        scratch: &mut ScratchArena<'_, OverrideBackend>,
    ) where
        R: GLWEToBackendMut<OverrideBackend, Standard> + GLWEInfos,
        A: GLWEToBackendRef<OverrideBackend, Standard> + GLWEInfos,
    {
        GLWEAutomorphism::glwe_automorphism_many(self.module, res, a, keys, scratch)
    }
}

#[test]
fn reference_queries_follow_independent_core_copy_and_shift_workspaces() {
    use poulpy_ckks::CKKSInfos;
    use poulpy_ckks::reference::{conjugate::CKKSConjugateReference, copy::CKKSCopyReference, rotate::CKKSRotateReference};
    use poulpy_core::{GLWECopy, GLWEShift};
    use poulpy_hal::layouts::ZnxViewMut;
    let module = Module::<OverrideBackend>::new(64);
    let query = CoreQueryOverrides {
        module: &module,
        rotate_workspace: 0,
        copy_calls: RefCell::default(),
        imag_calls: RefCell::default(),
    };
    let mut src = module.ckks_ciphertext_alloc::<Standard>(16usize.into(), 64usize.into());
    src.set_meta(GLWEPlaintextMeta {
        scale: Scale::Log(16),
        ..Default::default()
    });
    for source_k in [64usize, 61] {
        SetK::set_k(&mut src, source_k.into());
        for col in 0..2 {
            for limb in 0..src.max_size() {
                let padding = ((limb + 1) * 16).saturating_sub(source_k);
                for (j, digit) in src.data_mut().at_mut(col, limb).iter_mut().enumerate() {
                    let value = [-32768i64, -9, 7, 32767][(j + col + limb) % 4];
                    *digit = (value >> padding) << padding;
                }
            }
        }
        for base in [16usize, 15, 17] {
            let mut dst = module.ckks_ciphertext_alloc(base.into(), 128usize.into());
            dst.data_mut().raw_mut().fill(0x55);
            let original_layout = (dst.k(), dst.max_size());
            // The previous ordering stamped the final width before copying.
            let mut expected = dst.clone();
            expected.set_meta(src.meta());
            expected.set_log_budget(src.log_budget());
            with_scratch::<OverrideBackend, _>(
                <Module<OverrideBackend> as GLWECopy<OverrideBackend, Standard>>::glwe_copy_tmp_bytes(&module, &expected, &src),
                |s| module.glwe_copy(&mut expected, &src, s),
            );

            query.copy_calls.borrow_mut().clear();
            let bytes = query.ckks_copy_tmp_bytes_reference(&dst, &src);
            with_scratch::<OverrideBackend, _>(bytes, |s| query.ckks_copy_reference(&mut dst, &src, s)).unwrap();
            assert_eq!(*query.copy_calls.borrow(), [original_layout, original_layout]);
            assert!(dst.data() == expected.data(), "the copy differs from glwe_copy");
            assert_eq!(dst.meta(), src.meta());
            assert_eq!(dst.k(), src.k());
            assert_eq!(dst.max_size(), original_layout.1);
        }
    }
    let key = GLWETensorKeyLayout {
        n: 64usize.into(),
        base2k: 16usize.into(),
        k_aux: 16usize.into(),
        rank: 1usize.into(),
        dnum: 4usize.into(),
        k_digit: 16usize.into(),
    };
    // Both queries are the larger of the automorphism's and the aligning shift's, the overriding shift here.
    let shift_bytes = query.glwe_shift_tmp_bytes(src.max_size());
    let automorphism_bytes = GLWEAutomorphism::glwe_automorphism_tmp_bytes(&query, &src, &src, &key);
    assert!(shift_bytes > automorphism_bytes);
    assert_eq!(query.ckks_rotate_with_key_tmp_bytes_reference(&src, &key), shift_bytes);
    assert_eq!(query.ckks_conjugate_with_key_tmp_bytes_reference(&src, &key), shift_bytes);
}

#[test]
fn division_by_i_uses_negative_monomials_and_selected_core_workspaces() {
    use poulpy_ckks::{CKKSInfos, SlotsKind, reference::imag::CKKSImagReference};
    use poulpy_core::{GLWERotate, GLWEShift};

    let module = Module::<OverrideBackend>::new(64);
    let mut src = module.ckks_ciphertext_alloc(16usize.into(), 64usize.into());
    src.set_meta(GLWEPlaintextMeta {
        scale: Scale::Log(16),
        slots: SlotsKind::Real,
        log_sparsity: 1,
        slot_layout: SlotLayout::Full,
    });
    // Exercise both choices of dominant constituent workspace. The proxy has
    // no CKKS multiplication-by-i or negation contract to compose through.
    for rotate_workspace in [1 << 20, 4 << 20] {
        let query = CoreQueryOverrides {
            module: &module,
            rotate_workspace,
            copy_calls: RefCell::default(),
            imag_calls: RefCell::default(),
        };
        for output_k in [64usize, 47] {
            let mut dst = module.ckks_ciphertext_alloc(16usize.into(), output_k.into());
            let shift_bytes =
                <CoreQueryOverrides<'_> as GLWEShift<OverrideBackend, Standard>>::glwe_shift_tmp_bytes(&query, dst.max_size());
            let rotate_bytes = query.glwe_rotate_tmp_bytes();
            assert_eq!(rotate_bytes > shift_bytes, rotate_workspace > CORE_SHIFT_WORKSPACE);
            let bytes = query.ckks_div_i_tmp_bytes_reference(dst.max_size());
            assert_eq!(bytes, shift_bytes.max(rotate_bytes));
            query.imag_calls.borrow_mut().clear();
            with_scratch::<OverrideBackend, _>(bytes, |s| query.ckks_div_i_into_reference(&mut dst, &src, s)).unwrap();
            let expected = if output_k == 64 {
                vec![ImagCoreCall::Rotate(-32)]
            } else {
                vec![ImagCoreCall::LeftShift(64 - output_k), ImagCoreCall::RotateAssign(-32)]
            };
            assert_eq!(*query.imag_calls.borrow(), expected);
            assert_eq!(dst.log_delta(), src.log_delta());
            assert_eq!(dst.log_budget(), output_k - src.log_delta());
            assert_eq!(dst.log_sparsity(), src.log_sparsity());
            assert_eq!(dst.slots(), SlotsKind::Complex);

            dst.set_slots(SlotsKind::Real);
            let meta = GLWEPlaintextMeta {
                slots: SlotsKind::Complex,
                ..dst.meta()
            };
            let k = dst.k();
            query.imag_calls.borrow_mut().clear();
            with_scratch::<OverrideBackend, _>(bytes, |s| query.ckks_div_i_assign_reference(&mut dst, s)).unwrap();
            assert_eq!(*query.imag_calls.borrow(), [ImagCoreCall::RotateAssign(-32)]);
            assert_eq!(dst.meta(), meta);
            assert_eq!(dst.k(), k);
        }
    }
}

#[test]
fn decrypt_query_is_the_full_plaintext_beside_its_steps() {
    use poulpy_ckks::api::CKKSDecryptOps;
    use poulpy_ckks::reference::CKKSPlaintextVecReference;
    use poulpy_core::{GLWEDecrypt, GLWEPlaintextBytesOf};

    let module = Module::<OverrideBackend>::new(64);
    let ct = module.ckks_ciphertext_alloc::<Standard>(16usize.into(), 64usize.into());
    let pt =
        module.ckks_plaintext_alloc_from_slots::<Standard>(module.ckks_max_slots::<Standard>(), 16usize.into(), 64usize.into());
    assert_eq!(
        <Module<OverrideBackend> as CKKSDecryptOps<OverrideBackend, Standard>>::ckks_decrypt_tmp_bytes(&module, &pt, &ct),
        module.glwe_plaintext_bytes_of_from_infos(&ct)
            + <Module<OverrideBackend> as GLWEDecrypt<OverrideBackend, Standard>>::glwe_decrypt_tmp_bytes(&module, &ct)
                .max(<Module<OverrideBackend> as CKKSPlaintextVecReference<
                OverrideBackend,
                Standard,
            >>::ckks_extract_pt_tmp_bytes_reference(&module, pt.max_size()))
    );
}

#[test]
fn ckks_round_reference_dispatches_shaped_rounding() {
    use poulpy_ckks::test_suite::parity::helpers::{fixture_ciphertext, snapshot, with_scratch};
    use poulpy_ckks::{CKKSLayout, api::CKKSRoundOps, shaping::ShapingUnit};
    use poulpy_core::layouts::GLWELayout;
    let module = Module::<OverrideBackend>::new(64);
    let reference = Module::<crate::FFT64Portable>::new(64);
    let layout = CKKSLayout {
        glwe_layout: GLWELayout {
            n: 64usize.into(),
            base2k: 12usize.into(),
            k: 72usize.into(),
            rank: 1usize.into(),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(40),
            slot_layout: SlotLayout::Replicated(ShapingUnit::U32_45.layout(0).unwrap()),
            ..Default::default()
        },
    };
    let src = fixture_ciphertext::<_, Standard>(&module, &layout, 91);
    let src_ref = fixture_ciphertext::<_, Standard>(&reference, &layout, 91);
    let dst_layout = CKKSLayout {
        glwe_layout: GLWELayout {
            k: 60usize.into(),
            ..layout.glwe_layout
        },
        ..layout
    };
    let mut dst = fixture_ciphertext::<_, Standard>(&module, &dst_layout, 93);
    let mut expected = fixture_ciphertext::<_, Standard>(&reference, &dst_layout, 93);
    let query = || CKKSRoundOps::<OverrideBackend, Standard>::ckks_round_tmp_bytes(&module, &dst, &src);
    carry::assert_query_takes_extra("ckks_round_tmp_bytes", |bytes| SHAPED_ROUND_EXTRA.set(bytes), query);
    SHAPED_ROUND_EXTRA.set(SHAPED_ROUND_EXTRA_DEFAULT);
    let bytes = query();
    let calls = || (SHAPED_ROUND_CALLS.get(), SHAPING_CALLS.get());
    SHAPED_ROUND_CALLS.set(0);
    SHAPING_CALLS.set(0);
    let mut wide = fixture_ciphertext::<_, Standard>(&module, &layout, 95);
    with_scratch::<OverrideBackend, _>(bytes, |scratch| module.ckks_round(&mut wide, &dst, scratch)).unwrap_err();
    assert_eq!(calls(), (0, 0), "a refused rounding entered a hook");
    with_scratch::<OverrideBackend, _>(bytes, |scratch| module.ckks_round(&mut dst, &src, scratch)).unwrap();
    assert_eq!(calls(), (1, 2));
    with_scratch::<crate::FFT64Portable, _>(
        CKKSRoundOps::<crate::FFT64Portable, Standard>::ckks_round_tmp_bytes(&reference, &expected, &src_ref),
        |scratch| reference.ckks_round(&mut expected, &src_ref, scratch),
    )
    .unwrap();
    assert_eq!(
        snapshot::<OverrideBackend, _, _>(&dst),
        snapshot::<crate::FFT64Portable, _, _>(&expected)
    );
}
