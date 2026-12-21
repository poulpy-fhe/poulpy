//! The PaCo and SHIP drivers enter the selected coefficient encoding, masking dot product and
//! mux hooks, their queries take the hooks' workspaces one for one, and their outputs equal
//! the oracle's bit for bit on the same keys and inputs.
use super::OverrideBackend;
use super::carry::{assert_query_takes_extra, with_marked_bytes};
#[cfg(feature = "enable-capture-tests")]
use crate::hal_impl::delegating_backend::take_declarations;
use poulpy_ckks::{
    CKKSCompositionError, CKKSCtBounds,
    api::{CKKSPaCoScalar, CKKSShipScalar},
    layouts::{
        CKKSCiphertextOwned, CKKSPlaintextOwned, HMuxRotKeyPrepared, PaCoContext, PaCoKeys, PaCoWorker, ShipKeysPrepared,
        ShipPlan,
    },
    layouts::{CKKSLeftOperandPrepared, CKKSRightOperandPrepared},
    oep::{CKKSCopyImpl, CKKSEncodingImpl, with_paco_branch, with_paco_branch_tmp_bytes},
    reference::{CKKSDotProductReference, paco::CKKSPaCoReference, ship::CKKSShipReference},
    test_suite::{
        BASE19_PARAMS_F64,
        helpers::{assert_ckks_error, assert_ckks_internal},
        parity::helpers::{poisoned_scratch, snapshot, with_scratch},
    },
};
use poulpy_core::{
    GLWEFill,
    layouts::{
        GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey, IntPolyInfos, LWEInfos,
    },
    oep::GLWERotateImpl,
    test_suite::refuse_before_scratch,
};
use poulpy_cpu_oracle::FFT64Oracle;
use poulpy_hal::{
    api::ScratchOwnedBorrow,
    layouts::{Backend, HostBytesBackend, Module, ScratchArena, ScratchOwned, Standard, VecZnxDftBackendMut},
};
use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
};

// The ordered backend must visit all scheduled branches on the calling thread.
thread_local! {
    static PACO_SHIFTS: RefCell<Vec<i64>> = const { RefCell::new(Vec::new()) };
}
static PROBE: Mutex<()> = Mutex::new(());
static PACO_ENCODING_CALLS: AtomicUsize = AtomicUsize::new(0);
static SHIP_MASKING_CALLS: AtomicUsize = AtomicUsize::new(0);
static SHIP_MUX_CALLS: AtomicUsize = AtomicUsize::new(0);
const PACO_ENCODING_DEFAULT: usize = 4352;
const PACO_BRANCH_DEFAULT: usize = 5120;
const SHIP_MASKING_DEFAULT: usize = 4608;
const SHIP_MUX_DEFAULT: usize = 4864;
static PACO_ENCODING_EXTRA: AtomicUsize = AtomicUsize::new(PACO_ENCODING_DEFAULT);
static PACO_BRANCH_EXTRA: AtomicUsize = AtomicUsize::new(PACO_BRANCH_DEFAULT);
static SHIP_MASKING_EXTRA: AtomicUsize = AtomicUsize::new(SHIP_MASKING_DEFAULT);
static SHIP_MUX_EXTRA: AtomicUsize = AtomicUsize::new(SHIP_MUX_DEFAULT);

/// Takes the probe and restores its default workspaces.
fn probe() -> MutexGuard<'static, ()> {
    let guard = PROBE.lock().unwrap_or_else(PoisonError::into_inner);
    PACO_BRANCH_EXTRA.store(PACO_BRANCH_DEFAULT, Relaxed);
    PACO_ENCODING_EXTRA.store(PACO_ENCODING_DEFAULT, Relaxed);
    SHIP_MASKING_EXTRA.store(SHIP_MASKING_DEFAULT, Relaxed);
    SHIP_MUX_EXTRA.store(SHIP_MUX_DEFAULT, Relaxed);
    guard
}

/// Runs `call` with the hook counters zeroed and returns them, in the order given.
fn count<const N: usize, R>(counters: [&AtomicUsize; N], call: impl FnOnce() -> R) -> (R, [usize; N]) {
    counters.iter().for_each(|calls| calls.store(0, Relaxed));
    let result = call();
    (result, counters.map(|calls| calls.load(Relaxed)))
}

unsafe impl poulpy_ckks::oep::CKKSPaCoCoeffEncodingImpl for OverrideBackend {
    fn ckks_paco_branch_coeff_encodings_tmp_bytes<F, Src>(
        module: &Module<Self>,
        input: &Src,
        context: &PaCoContext<Self, F>,
        shifted: bool,
    ) -> poulpy_ckks::CKKSResult<usize>
    where
        F: CKKSPaCoScalar,
        Src: CKKSCtBounds,
        Self: CKKSEncodingImpl<F> + CKKSCopyImpl + GLWERotateImpl,
    {
        Ok(PACO_BRANCH_EXTRA.load(Relaxed) + with_paco_branch_tmp_bytes(module, input, context, shifted)?)
    }

    fn ckks_paco_branch_coeff_encodings<F, Src>(
        module: &Module<Self>,
        source: &Src,
        context: &PaCoContext<Self, F>,
        shift: i64,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<[CKKSPlaintextOwned<Self>; 4]>
    where
        F: CKKSPaCoScalar,
        Self: CKKSEncodingImpl<F> + CKKSCopyImpl + GLWERotateImpl,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds,
    {
        with_paco_branch(module, source, context, shift, scratch, |ct, rest| {
            PACO_SHIFTS.with_borrow_mut(|shifts| shifts.push(shift));
            with_marked_bytes(PACO_BRANCH_EXTRA.load(Relaxed), rest, |s| {
                Self::ckks_paco_coeff_encodings(module, ct, context, s)
            })
        })
    }

    fn ckks_paco_coeff_encodings_tmp_bytes<F, A>(
        module: &Module<Self>,
        _context: &PaCoContext<Self, F>,
        input: &A,
    ) -> poulpy_ckks::CKKSResult<usize>
    where
        F: CKKSPaCoScalar,
        Self: CKKSEncodingImpl<F>,
        A: GLWEInfos,
    {
        Ok(PACO_ENCODING_EXTRA.load(Relaxed) + crate::ckks_paco::paco_coeff_encodings_staged_tmp_bytes(module, input))
    }

    fn ckks_paco_coeff_encodings<F, Src>(
        module: &Module<Self>,
        ciphertext: &Src,
        context: &PaCoContext<Self, F>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<[CKKSPlaintextOwned<Self>; 4]>
    where
        F: CKKSPaCoScalar,
        Self: CKKSEncodingImpl<F>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds,
    {
        PACO_ENCODING_CALLS.fetch_add(1, Relaxed);
        with_marked_bytes(PACO_ENCODING_EXTRA.load(Relaxed), scratch, |scratch| {
            crate::ckks_paco::paco_coeff_encodings_staged::<Self, F, Src>(
                module,
                context.base2k(),
                ciphertext,
                context.plan(),
                scratch,
            )
            .map_err(poulpy_ckks::CKKSError::from)
        })
    }
}
// Every method forwards to its reference.
unsafe impl poulpy_ckks::oep::CKKSPaCoImpl for OverrideBackend {
    const ORDERED_BRANCHES: bool = true;

    fn ckks_paco_bootstrap_direct_tmp_bytes<F, K, Src>(
        module: &Module<Self>,
        output: &CKKSCiphertextOwned<Self>,
        input: &Src,
        context: &PaCoContext<Self, F>,
        keys: &K,
    ) -> poulpy_ckks::CKKSResult<usize>
    where
        F: CKKSPaCoScalar,
        Self: CKKSEncodingImpl<F>,
        K: PaCoKeys<Self>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds,
    {
        module.ckks_paco_bootstrap_direct_tmp_bytes_reference(output, input, context, keys)
    }

    fn ckks_paco_bootstrap_tmp_bytes<F, K, Src>(
        module: &Module<Self>,
        output: &CKKSCiphertextOwned<Self>,
        input: &Src,
        context: &PaCoContext<Self, F>,
        keys: &K,
    ) -> poulpy_ckks::CKKSResult<usize>
    where
        F: CKKSPaCoScalar,
        Self: CKKSEncodingImpl<F>,
        K: PaCoKeys<Self>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds,
    {
        module.ckks_paco_bootstrap_tmp_bytes_reference(output, input, context, keys)
    }

    fn ckks_paco_bootstrap_direct_into<F, K, Src>(
        module: &Module<Self>,
        output: &mut CKKSCiphertextOwned<Self>,
        input: &Src,
        context: &PaCoContext<Self, F>,
        keys: &K,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        F: CKKSPaCoScalar,
        Self: CKKSEncodingImpl<F>,
        K: PaCoKeys<Self>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds,
    {
        module.ckks_paco_bootstrap_direct_into_reference(output, input, context, keys, scratch)
    }

    fn ckks_paco_bootstrap_into<F, K, Src>(
        module: &Module<Self>,
        output: &mut CKKSCiphertextOwned<Self>,
        input: &Src,
        context: &PaCoContext<Self, F>,
        keys: &K,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        F: CKKSPaCoScalar,
        Self: CKKSEncodingImpl<F>,
        K: PaCoKeys<Self>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds,
    {
        module.ckks_paco_bootstrap_into_reference(output, input, context, keys, scratch)
    }

    fn ckks_paco_bootstrap_parallel_direct_into<F, K, Src>(
        module: &Module<Self>,
        output: &mut CKKSCiphertextOwned<Self>,
        input: &Src,
        context: &PaCoContext<Self, F>,
        keys: &K,
        workers: &mut [PaCoWorker<Self>],
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        F: CKKSPaCoScalar,
        Self: CKKSEncodingImpl<F>,
        K: PaCoKeys<Self> + Sync,
        ScratchOwned<Self>: ScratchOwnedBorrow<Self>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds + Sync,
    {
        module.ckks_paco_bootstrap_parallel_direct_into_reference(output, input, context, keys, workers, scratch)
    }

    fn ckks_paco_bootstrap_parallel_into<F, K, Src>(
        module: &Module<Self>,
        output: &mut CKKSCiphertextOwned<Self>,
        input: &Src,
        context: &PaCoContext<Self, F>,
        keys: &K,
        workers: &mut [PaCoWorker<Self>],
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        F: CKKSPaCoScalar,
        Self: CKKSEncodingImpl<F>,
        K: PaCoKeys<Self> + Sync,
        ScratchOwned<Self>: ScratchOwnedBorrow<Self>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds,
    {
        module.ckks_paco_bootstrap_parallel_into_reference(output, input, context, keys, workers, scratch)
    }

    fn ckks_slot_product_assign_tmp_bytes<C, K, T>(module: &Module<Self>, ct_infos: &C, key_infos: &K, tsk_infos: &T) -> usize
    where
        C: CKKSCtBounds,
        K: GGLWEInfos,
        T: GGLWEInfos,
    {
        module.ckks_slot_product_assign_tmp_bytes_reference(ct_infos, key_infos, tsk_infos)
    }

    fn ckks_slot_product_assign<Dst, H, TH>(
        module: &Module<Self>,
        ct: &mut Dst,
        a: usize,
        b: usize,
        keys: &H,
        tsk: &TH,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        Dst: GLWEToBackendMut<Self> + GLWEToBackendRef<Self> + CKKSCtBounds + poulpy_ckks::SetCKKSInfos,
        H: GetAutomorphismKey<Self>,
        TH: GetTensorKey<Self>,
    {
        module.ckks_slot_product_assign_reference(ct, a, b, keys, tsk, scratch)
    }
}
crate::impl_ckks_ship_coeff_encoding!(OverrideBackend);

unsafe impl poulpy_ckks::oep::CKKSShipImpl for OverrideBackend {
    fn ckks_ship_bootstrap_tmp_bytes<F, Src>(
        module: &Module<Self>,
        output: &CKKSCiphertextOwned<Self>,
        input: &Src,
        keys: &ShipKeysPrepared<<Self as Backend>::OwnedBuf, Self>,
    ) -> poulpy_ckks::CKKSResult<usize>
    where
        F: CKKSShipScalar,
        Self: CKKSEncodingImpl<F>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds,
    {
        module.ckks_ship_bootstrap_tmp_bytes_reference::<F, Src>(output, input, keys)
    }

    fn ckks_ship_bootstrap_into<F, Src>(
        module: &Module<Self>,
        output: &mut CKKSCiphertextOwned<Self>,
        input: &Src,
        keys: &ShipKeysPrepared<<Self as Backend>::OwnedBuf, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        F: CKKSShipScalar,
        Self: CKKSEncodingImpl<F>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds,
    {
        module.ckks_ship_bootstrap_into_reference::<F, Src>(output, input, keys, scratch)
    }

    fn ckks_ship_bootstrap_complex_into<F, Src>(
        module: &Module<Self>,
        output: &mut CKKSCiphertextOwned<Self>,
        input: &Src,
        keys: &ShipKeysPrepared<<Self as Backend>::OwnedBuf, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        F: CKKSShipScalar,
        Self: CKKSEncodingImpl<F>,
        Src: GLWEToBackendRef<Self> + CKKSCtBounds,
    {
        module.ckks_ship_bootstrap_complex_into_reference::<F, Src>(output, input, keys, scratch)
    }

    fn ckks_ship_mux_rotate_tmp_bytes<C, K>(module: &Module<Self>, ct: &C, key: &K, term_count: usize) -> usize
    where
        C: LWEInfos,
        K: GGLWEInfos,
    {
        SHIP_MUX_EXTRA.load(Relaxed) + module.ckks_ship_mux_rotate_tmp_bytes_reference(ct, key, term_count)
    }

    fn ckks_ship_mux_rotate(
        module: &Module<Self>,
        ct: &mut CKKSCiphertextOwned<Self>,
        keys: &[HMuxRotKeyPrepared<<Self as Backend>::OwnedBuf, Self>],
        plans: &poulpy_ckks::reference::ship::ShipMuxPlans<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        Self: poulpy_hal::oep::HalVecZnxDftImpl,
    {
        SHIP_MUX_CALLS.fetch_add(1, Relaxed);
        super::counted_trace::IN_SHIP_MUX.set(true);
        let result = with_marked_bytes(SHIP_MUX_EXTRA.load(Relaxed), scratch, |rest| {
            module.ckks_ship_mux_rotate_reference(ct, keys, plans, rest)
        });
        super::counted_trace::IN_SHIP_MUX.set(false);
        result
    }
}

thread_local! {
    pub(super) static DOT_PT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static DOT_PT_EXTRA: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// When set, the extra is taken only by a destination whose width ends inside a limb.
    pub(super) static DOT_PT_PARTIAL_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The extra of `ckks_dot_product_pt` into a destination of `k` bits at radix `base2k`.
fn dot_pt_extra(k: usize, base2k: usize) -> usize {
    if DOT_PT_PARTIAL_ONLY.get() && k.is_multiple_of(base2k) {
        0
    } else {
        DOT_PT_EXTRA.get()
    }
}

// SHIP masks each leaf through `ckks_dot_product_prepared_pt`, which only SHIP calls on this backend: that method runs
// behind a marked region its query adds. `ckks_dot_product_pt` counts its calls on the thread and runs behind the
// thread's extra, which the factored evaluation's probe sets. The other methods forward to the references.
unsafe impl poulpy_ckks::oep::CKKSDotProductImpl<Standard> for OverrideBackend {
    fn ckks_dot_product_tmp_bytes<R: CKKSCtBounds, A: CKKSCtBounds, B: CKKSCtBounds, T: GGLWEInfos>(
        module: &Module<Self>,
        n: usize,
        res: &R,
        a: &A,
        b: &B,
        tsk: &T,
    ) -> usize {
        CKKSDotProductReference::<Self, Standard>::ckks_dot_product_tmp_bytes_reference(module, n, res, a, b, tsk)
    }

    fn ckks_dot_product<Dst, A, B, H>(
        module: &Module<Self>,
        dst: &mut Dst,
        a: &[&A],
        b: &[&B],
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        Dst: GLWEToBackendMut<Self> + CKKSCtBounds + poulpy_ckks::SetCKKSInfos,
        A: GLWEToBackendRef<Self> + CKKSCtBounds,
        B: GLWEToBackendRef<Self> + CKKSCtBounds,
        H: GetTensorKey<Self>,
    {
        CKKSDotProductReference::<Self, Standard>::ckks_dot_product_reference(module, dst, a, b, tsk, scratch)
    }

    fn ckks_dot_product_pt_tmp_bytes<R: CKKSCtBounds, A: CKKSCtBounds, P: poulpy_ckks::CKKSInfos>(
        module: &Module<Self>,
        res: &R,
        a: &A,
        b: &P,
    ) -> usize {
        dot_pt_extra(res.k().as_usize(), res.base2k().as_usize())
            + CKKSDotProductReference::<Self, Standard>::ckks_dot_product_pt_tmp_bytes_reference(module, res, a, b)
    }

    fn ckks_dot_product_pt<Dst, A, B>(
        module: &Module<Self>,
        dst: &mut Dst,
        a: &[&A],
        b: &[&B],
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        Dst: GLWEToBackendMut<Self> + CKKSCtBounds + poulpy_ckks::SetCKKSInfos,
        A: GLWEToBackendRef<Self> + CKKSCtBounds,
        B: GLWEToBackendRef<Self> + CKKSCtBounds + IntPolyInfos,
    {
        DOT_PT_CALLS.set(DOT_PT_CALLS.get() + 1);
        with_marked_bytes(dot_pt_extra(dst.k().as_usize(), dst.base2k().as_usize()), scratch, |rest| {
            CKKSDotProductReference::<Self, Standard>::ckks_dot_product_pt_reference(module, dst, a, b, rest)
        })
    }

    fn ckks_dot_product_prepared<Dst, H>(
        module: &Module<Self>,
        dst: &mut Dst,
        a: &[&CKKSLeftOperandPrepared<Self>],
        b: &[&CKKSRightOperandPrepared<Self>],
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        Dst: GLWEToBackendMut<Self> + CKKSCtBounds + poulpy_ckks::SetCKKSInfos,
        H: GetTensorKey<Self>,
    {
        CKKSDotProductReference::<Self, Standard>::ckks_dot_product_prepared_reference(module, dst, a, b, tsk, scratch)
    }

    fn ckks_dot_product_prepared_pt_tmp_bytes<R: CKKSCtBounds, A: GLWEInfos, P: GLWEInfos>(
        module: &Module<Self>,
        res: &R,
        a: &A,
        b: &P,
    ) -> usize {
        SHIP_MASKING_EXTRA.load(Relaxed)
            + CKKSDotProductReference::<Self, Standard>::ckks_dot_product_prepared_pt_tmp_bytes_reference(module, res, a, b)
    }

    fn ckks_dot_product_prepared_pt<Dst>(
        module: &Module<Self>,
        dst: &mut Dst,
        a: &[&CKKSLeftOperandPrepared<Self>],
        b: &[&CKKSRightOperandPrepared<Self>],
        galois: &[i64],
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        Dst: GLWEToBackendMut<Self> + CKKSCtBounds + poulpy_ckks::SetCKKSInfos,
    {
        SHIP_MASKING_CALLS.fetch_add(1, Relaxed);
        with_marked_bytes(SHIP_MASKING_EXTRA.load(Relaxed), scratch, |rest| {
            CKKSDotProductReference::<Self, Standard>::ckks_dot_product_prepared_pt_reference(module, dst, a, b, galois, rest)
        })
    }

    fn ckks_dot_product_prepared_pt_add_tmp_bytes<R: CKKSCtBounds, A: GLWEInfos, P: GLWEInfos>(
        module: &Module<Self>,
        res: &R,
        a: &A,
        b: &P,
    ) -> usize {
        CKKSDotProductReference::<Self, Standard>::ckks_dot_product_prepared_pt_add_tmp_bytes_reference(module, res, a, b)
    }

    fn ckks_dot_product_prepared_pt_add<R>(
        module: &Module<Self>,
        res: &mut R,
        a: &[&CKKSLeftOperandPrepared<Self>],
        b: &[&CKKSRightOperandPrepared<Self>],
        galois: &[i64],
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        R: GLWEToBackendMut<Self> + CKKSCtBounds + poulpy_ckks::SetCKKSInfos,
    {
        CKKSDotProductReference::<Self, Standard>::ckks_dot_product_prepared_pt_add_reference(module, res, a, b, galois, scratch)
    }

    fn ckks_dot_product_prepared_pt_dft_tmp_bytes<R: CKKSCtBounds, A: GLWEInfos, P: GLWEInfos>(
        module: &Module<Self>,
        res: &R,
        a: &A,
        b: &P,
    ) -> usize {
        CKKSDotProductReference::<Self, Standard>::ckks_dot_product_prepared_pt_dft_tmp_bytes_reference(module, res, a, b)
    }

    fn ckks_dot_product_prepared_pt_dft<R>(
        module: &Module<Self>,
        acc: &mut VecZnxDftBackendMut<'_, Self>,
        res: &R,
        a: &[&CKKSLeftOperandPrepared<Self>],
        b: &[&CKKSRightOperandPrepared<Self>],
        galois: &[i64],
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        R: CKKSCtBounds,
    {
        CKKSDotProductReference::<Self, Standard>::ckks_dot_product_prepared_pt_dft_reference(
            module, acc, res, a, b, galois, scratch,
        )
    }

    fn ckks_dot_product_prepared_pt_dft_add_tmp_bytes<R: CKKSCtBounds, A: GLWEInfos, P: GLWEInfos>(
        module: &Module<Self>,
        res: &R,
        a: &A,
        b: &P,
    ) -> usize {
        CKKSDotProductReference::<Self, Standard>::ckks_dot_product_prepared_pt_dft_add_tmp_bytes_reference(module, res, a, b)
    }

    fn ckks_dot_product_prepared_pt_dft_add<R>(
        module: &Module<Self>,
        acc: &mut VecZnxDftBackendMut<'_, Self>,
        res: &R,
        a: &[&CKKSLeftOperandPrepared<Self>],
        b: &[&CKKSRightOperandPrepared<Self>],
        galois: &[i64],
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        R: CKKSCtBounds,
    {
        CKKSDotProductReference::<Self, Standard>::ckks_dot_product_prepared_pt_dft_add_reference(
            module, acc, res, a, b, galois, scratch,
        )
    }

    fn ckks_dot_product_prepared_pt_from_dft_tmp_bytes<R: CKKSCtBounds, A: GLWEInfos, P: GLWEInfos>(
        module: &Module<Self>,
        res: &R,
        a: &A,
        b: &P,
    ) -> usize {
        CKKSDotProductReference::<Self, Standard>::ckks_dot_product_prepared_pt_from_dft_tmp_bytes_reference(module, res, a, b)
    }

    fn ckks_dot_product_prepared_pt_from_dft<Dst>(
        module: &Module<Self>,
        res: &mut Dst,
        acc: &mut VecZnxDftBackendMut<'_, Self>,
        a: &CKKSLeftOperandPrepared<Self>,
        b: &CKKSRightOperandPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> poulpy_ckks::CKKSResult<()>
    where
        Dst: GLWEToBackendMut<Self> + CKKSCtBounds + poulpy_ckks::SetCKKSInfos,
    {
        CKKSDotProductReference::<Self, Standard>::ckks_dot_product_prepared_pt_from_dft_reference(
            module, res, acc, a, b, scratch,
        )
    }
}

/// Key material and inputs are built once on the oracle and shared with the probe. Each PaCo driver, sequential and
/// parallel, direct and encapsulated, visits each scheduled shift on the caller thread with the exact poisoned
/// query and checks any worker's branch share. The queries take each hook's workspace one for one,
/// the outputs equal the oracle's sequential ones bit for bit, and a refused input, arena or worker enters no hook.
#[test]
fn paco_drivers_enter_the_selected_coefficient_encoding() {
    use poulpy_ckks::{
        CKKSInfos, SetCKKSInfos,
        api::CKKSPaCoOps,
        layouts::{CKKSCiphertextAlloc, PaCoDFTPlan, PaCoKeySet, PaCoPlan, PaCoSecretSpec, PaCoWorker},
        test_suite::{
            CKKSTestParams,
            helpers::{alloc_scratch, ckks_encrypt, ckks_encrypt_coeffs, ckks_spec, gen_sk_with_raw},
            parity::helpers::Snapshot,
            reference_encoder::ReferenceEncoder,
        },
    };
    use poulpy_core::{
        GLWEAutomorphismKeyEncryptSk, GLWEBytesOf, GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk, TransferInto,
        layouts::{GLWEAutomorphismKeyAlloc, GLWESecretAlloc, GLWESwitchingKeyAlloc, GLWETensorKeyAlloc, SetGLWEPlaintextInfos},
    };
    type Out = CKKSCiphertextOwned<OverrideBackend>;
    type Run<'a> = &'a mut dyn FnMut(&mut Out, &mut ScratchArena<'_, OverrideBackend>) -> poulpy_ckks::CKKSResult<()>;
    let _probe = probe();

    let base = BASE19_PARAMS_F64;
    let log_delta = base.prec().log_delta();
    let k_in = (log_delta - 2).min(52);
    let log_msg = k_in - 10;
    let kappa = 2usize;
    let plan = PaCoPlan::new(base.n.trailing_zeros() as usize, 4, 8, k_in as u32)
        .unwrap()
        .with_evaluation(
            log_delta,
            16,
            PaCoDFTPlan::new(vec![4, 1], vec![2, 2], log_delta, 16, 1.0).unwrap(),
            PaCoDFTPlan::uniform(3, 2, 2, log_delta, 16).unwrap(),
        )
        .unwrap();
    let k_boot = plan.k_boot(base.base2k, log_msg + 8).unwrap();
    let params = CKKSTestParams { k: k_boot, ..base };

    let module_ref = Module::<FFT64Oracle>::new(params.n as u64);
    let module_test = Module::<OverrideBackend>::new(params.n as u64);
    let host = Module::<HostBytesBackend>::new(params.n as u64);
    let encoder_full = ReferenceEncoder::<crate::ckks_encoding::EncodingFFTTable<f64>>::new::<f64>(params.n / 2).unwrap();
    let mut scratch = alloc_scratch::<_, Standard>(&params, &module_ref);

    let (sk_dense_raw, sk_dense) = gen_sk_with_raw(&params, &module_ref, &host, [21u8; 32]);
    let spec = PaCoSecretSpec::sample(&plan, &mut module_ref.source([22u8; 32])).unwrap();
    let glwe_infos = params.glwe_layout();
    let mut sk_paco_host = host.glwe_secret_alloc_from_infos(&glwe_infos);
    spec.fill_glwe_secret(&plan, &mut sk_paco_host).unwrap();
    let mut sk_paco_raw = module_ref.glwe_secret_alloc_from_infos(&sk_paco_host);
    sk_paco_host.transfer_into(&mut sk_paco_raw);

    let (mut xa, mut xe) = (module_ref.source([1u8; 32]), module_ref.source([2u8; 32]));
    let mut rotation_keys = HashMap::new();
    for element in plan.galois_elements() {
        let mut atk = module_ref.glwe_automorphism_key_alloc_from_infos(&params.atk_layout());
        module_ref.glwe_automorphism_key_encrypt_sk(&mut atk, element, &sk_dense_raw, &mut xe, &mut xa, &mut scratch.borrow());
        rotation_keys.insert(element, atk);
    }
    let mut tensor_key = module_ref.glwe_tensor_key_alloc_from_infos(&params.tsk_layout());
    module_ref.glwe_tensor_key_encrypt_sk(&mut tensor_key, &sk_dense_raw, &mut xe, &mut xa, &mut scratch.borrow());
    let mut dense_to_paco = module_ref.glwe_switching_key_alloc_from_infos(&params.ksk_layout(k_in));
    module_ref.glwe_switching_key_encrypt_sk(
        &mut dense_to_paco,
        &sk_dense_raw,
        &sk_paco_raw,
        &mut xe,
        &mut xa,
        &mut scratch.borrow(),
    );
    // Any four ciphertexts at the bootstrapping-key scale and width serve a bit-exact comparison.
    let bsk = std::array::from_fn(|t| {
        let re: Vec<f64> = (0..params.n / 2).map(|i| ((i + t) % 7) as f64 / 16.0).collect();
        let im = vec![0.0f64; params.n / 2];
        ckks_encrypt(
            &params,
            &module_ref,
            &host,
            &encoder_full,
            &sk_dense,
            k_boot,
            &re,
            &im,
            &mut scratch.borrow(),
        )
    });
    let keyset = PaCoKeySet::new(&plan, bsk, rotation_keys, tensor_key, Some(dense_to_paco)).unwrap();

    let coeffs: Vec<f64> = (0..params.n)
        .map(|i| 0.4 * (((i.wrapping_mul(2654435761) % 1024) as f64) / 512.0 - 1.0))
        .collect();
    let mut ct_in = ckks_encrypt_coeffs(
        &params,
        &module_ref,
        &host,
        &sk_dense,
        k_in,
        &coeffs,
        ckks_spec(params.n, params.base2k, log_msg, 10),
        &mut scratch.borrow(),
    );
    ct_in.set_log_sparsity((plan.n() / (kappa * plan.c())).trailing_zeros() as usize);

    // The oracle's sequential outputs, which every driver of the probe must reproduce.
    let keys_ref = keyset.prepare(&plan, &module_ref, &mut scratch.borrow()).unwrap();
    let ctx_ref =
        PaCoContext::<FFT64Oracle, f64>::compile(&module_ref, params.base2k.into(), plan.clone(), &mut scratch.borrow()).unwrap();
    let out_k = ctx_ref.max_output_k(&keys_ref).unwrap();
    let oracle = |direct: bool| -> Snapshot {
        let mut out = module_ref.ckks_ciphertext_alloc(ctx_ref.base2k(), out_k);
        let bytes = if direct {
            module_ref.ckks_paco_bootstrap_direct_tmp_bytes(&out, &ct_in, &ctx_ref, &keys_ref)
        } else {
            module_ref.ckks_paco_bootstrap_tmp_bytes(&out, &ct_in, &ctx_ref, &keys_ref)
        }
        .unwrap();
        with_scratch::<FFT64Oracle, _>(bytes, |s| {
            if direct {
                module_ref.ckks_paco_bootstrap_direct_into(&mut out, &ct_in, &ctx_ref, &keys_ref, s)
            } else {
                module_ref.ckks_paco_bootstrap_into(&mut out, &ct_in, &ctx_ref, &keys_ref, s)
            }
        })
        .unwrap();
        snapshot::<FFT64Oracle, _, Standard>(&out)
    };
    let (want_encapsulated, want_direct) = (oracle(false), oracle(true));

    let mut setup = alloc_scratch::<_, Standard>(&params, &module_test);
    let keys = keyset.prepare(&plan, &module_test, &mut setup.borrow()).unwrap();
    let ctx = PaCoContext::<OverrideBackend, f64>::compile(&module_test, params.base2k.into(), plan.clone(), &mut setup.borrow())
        .unwrap();
    assert_eq!(ctx.max_output_k(&keys).unwrap(), out_k);
    // A destination holding other digits, so a write or a refused call that writes shows.
    let dirty = || -> Out {
        let mut out = module_test.ckks_ciphertext_alloc(ctx.base2k(), out_k);
        module_test.glwe_fill_from_source(&mut out, &mut module_ref.source([5u8; 32]));
        out
    };
    let out = dirty();
    for (extra, default) in [
        (&PACO_ENCODING_EXTRA, PACO_ENCODING_DEFAULT),
        (&PACO_BRANCH_EXTRA, PACO_BRANCH_DEFAULT),
    ] {
        let set = |bytes| extra.store(bytes, Relaxed);
        assert_query_takes_extra("ckks_paco_bootstrap_direct_tmp_bytes", set, || {
            module_test
                .ckks_paco_bootstrap_direct_tmp_bytes(&out, &ct_in, &ctx, &keys)
                .unwrap()
        });
        assert_query_takes_extra("ckks_paco_bootstrap_tmp_bytes", set, || {
            module_test.ckks_paco_bootstrap_tmp_bytes(&out, &ct_in, &ctx, &keys).unwrap()
        });
        set(default);
    }
    let encapsulated_bytes = module_test.ckks_paco_bootstrap_tmp_bytes(&out, &ct_in, &ctx, &keys).unwrap();
    let direct_bytes = module_test
        .ckks_paco_bootstrap_direct_tmp_bytes(&out, &ct_in, &ctx, &keys)
        .unwrap();
    // A worker runs one branch, without the branch output the sequential driver carves.
    let branch_bytes = direct_bytes - OverrideBackend::scratch_aligned(module_test.glwe_bytes_of_from_infos(&out));
    let worker = |bytes| {
        [PaCoWorker::new(
            Module::<OverrideBackend>::new(params.n as u64),
            poisoned_scratch::<OverrideBackend>(bytes),
        )]
    };
    let hooks = [&PACO_ENCODING_CALLS];
    let shifts = ctx.branch_shifts(ct_in.meta().log_sparsity).unwrap().collect::<Vec<_>>();

    let mut drivers: [(&str, &Snapshot, usize, Run<'_>); 4] = [
        (
            "ckks_paco_bootstrap_into",
            &want_encapsulated,
            encapsulated_bytes,
            &mut |out, s| module_test.ckks_paco_bootstrap_into(out, &ct_in, &ctx, &keys, s),
        ),
        (
            "ckks_paco_bootstrap_direct_into",
            &want_direct,
            direct_bytes,
            &mut |out, s| module_test.ckks_paco_bootstrap_direct_into(out, &ct_in, &ctx, &keys, s),
        ),
        (
            "ckks_paco_bootstrap_parallel_into",
            &want_encapsulated,
            encapsulated_bytes,
            &mut |out, s| module_test.ckks_paco_bootstrap_parallel_into(out, &ct_in, &ctx, &keys, &mut worker(branch_bytes), s),
        ),
        (
            "ckks_paco_bootstrap_parallel_direct_into",
            &want_direct,
            direct_bytes,
            &mut |out, s| {
                module_test.ckks_paco_bootstrap_parallel_direct_into(out, &ct_in, &ctx, &keys, &mut worker(branch_bytes), s)
            },
        ),
    ];
    for (label, want, bytes, run) in drivers.iter_mut() {
        let mut out = dirty();
        let unchanged = snapshot::<OverrideBackend, _, Standard>(&out);
        let (result, calls) = count(hooks, || with_scratch::<OverrideBackend, _>(*bytes - 1, |s| run(&mut out, s)));
        assert_ckks_internal(
            &format!("{label}: one byte short"),
            &result.unwrap_err(),
            &format!(
                "PaCo bootstrap needs {bytes} scratch bytes, but only {} are available",
                *bytes - 1
            ),
        );
        assert_eq!(calls, [0], "{label}: a refused arena entered a hook");
        assert!(PACO_SHIFTS.take().is_empty());
        assert_eq!(
            snapshot::<OverrideBackend, _, Standard>(&out),
            unchanged,
            "{label}: a refused arena wrote the output"
        );
        let (result, calls) = count(hooks, || with_scratch::<OverrideBackend, _>(*bytes, |s| run(&mut out, s)));
        result.unwrap();
        assert_eq!(calls, [kappa], "{label}: hook calls");
        assert_eq!(PACO_SHIFTS.take(), shifts, "{label}: ordered branches");
        assert_eq!(
            &snapshot::<OverrideBackend, _, Standard>(&out),
            *want,
            "{label}: output differs from the oracle's"
        );
    }

    // An input at another width than the plan's modulus is refused before any scratch or encoding.
    let mut wide = module_test.ckks_ciphertext_alloc(params.base2k.into(), (k_in + 1).into());
    SetCKKSInfos::set_meta(&mut wide, ct_in.meta());
    let width = format!("PaCo input torus width {} does not match plan log_q {k_in}", k_in + 1);
    // Standalone replay checks the original input and schedule before the first copy or encoding.
    let shift = shifts[1];
    let replay = |ct: &Out, shift| {
        let bytes = module_test
            .ckks_paco_branch_coeff_encodings_tmp_bytes(ct, &ctx, shift != 0)
            .unwrap();
        super::COPY_CALLS.set(0);
        let (result, [calls]) = count(hooks, || {
            with_scratch::<OverrideBackend, _>(bytes, |s| {
                module_test.ckks_paco_branch_coeff_encodings(ct, &ctx, shift, s).map(|_| ())
            })
        });
        (result, calls, super::COPY_CALLS.get())
    };
    let (result, calls, copies) = replay(&ct_in, shift);
    result.unwrap();
    assert_eq!(PACO_SHIFTS.take(), [shift]);
    assert_eq!((calls, copies), (1, 1));
    let mut sparse = ct_in.clone();
    sparse.set_log_sparsity(plan.log_n());
    for (ct, shift) in [(&wide, shift), (&ct_in, -1), (&sparse, 0)] {
        let (result, calls, copies) = replay(ct, shift);
        assert!(matches!(
            result,
            Err(poulpy_ckks::CKKSError::Composition(CKKSCompositionError::InvalidOperand {
                op: "ckks_paco_branch_coeff_encodings",
                ..
            }))
        ));
        assert_eq!((calls, copies), (0, 0));
        assert!(PACO_SHIFTS.take().is_empty());
    }
    let mut refusals: [(&str, Run<'_>); 4] = [
        ("ckks_paco_bootstrap_into", &mut |out, s| {
            module_test.ckks_paco_bootstrap_into(out, &wide, &ctx, &keys, s)
        }),
        ("ckks_paco_bootstrap_direct_into", &mut |out, s| {
            module_test.ckks_paco_bootstrap_direct_into(out, &wide, &ctx, &keys, s)
        }),
        ("ckks_paco_bootstrap_parallel_into", &mut |out, s| {
            module_test.ckks_paco_bootstrap_parallel_into(out, &wide, &ctx, &keys, &mut worker(branch_bytes), s)
        }),
        ("ckks_paco_bootstrap_parallel_direct_into", &mut |out, s| {
            module_test.ckks_paco_bootstrap_parallel_direct_into(out, &wide, &ctx, &keys, &mut worker(branch_bytes), s)
        }),
    ];
    for (label, run) in refusals.iter_mut() {
        let mut out = dirty();
        let unchanged = snapshot::<OverrideBackend, _, Standard>(&out);
        let (result, calls) = count(hooks, || with_scratch::<OverrideBackend, _>(0, |s| run(&mut out, s)));
        assert_ckks_error(
            &format!("{label}: wide input"),
            &result.unwrap_err(),
            CKKSCompositionError::InvalidOperand {
                op: label,
                reason: width.clone(),
            },
        );
        assert_eq!(calls, [0], "{label}: a refused input entered a hook");
        assert!(PACO_SHIFTS.take().is_empty());
        assert_eq!(
            snapshot::<OverrideBackend, _, Standard>(&out),
            unchanged,
            "{label}: a refused input wrote the output"
        );
    }

    // Owned arenas round up to the alignment, so the short worker lacks one alignment unit.
    let short = branch_bytes - OverrideBackend::SCRATCH_ALIGN;
    let mut refusals: [(&str, usize, Run<'_>); 2] = [
        ("ckks_paco_bootstrap_parallel_into", encapsulated_bytes, &mut |out, s| {
            module_test.ckks_paco_bootstrap_parallel_into(out, &ct_in, &ctx, &keys, &mut worker(short), s)
        }),
        ("ckks_paco_bootstrap_parallel_direct_into", direct_bytes, &mut |out, s| {
            module_test.ckks_paco_bootstrap_parallel_direct_into(out, &ct_in, &ctx, &keys, &mut worker(short), s)
        }),
    ];
    for (label, bytes, run) in refusals.iter_mut() {
        let mut out = dirty();
        let unchanged = snapshot::<OverrideBackend, _, Standard>(&out);
        // Even the encapsulating key switch must leave caller scratch untouched on refusal.
        let (result, calls) = count(hooks, || {
            refuse_before_scratch::<OverrideBackend, _>(*bytes, |s| run(&mut out, s)).unwrap()
        });
        assert_ckks_internal(
            &format!("{label}: short worker"),
            &result.unwrap_err(),
            &format!("PaCo worker 1 needs {branch_bytes} scratch bytes, but only {short} are available"),
        );
        assert_eq!(calls, [0], "{label}: a refused worker entered a hook");
        assert!(PACO_SHIFTS.take().is_empty());
        assert_eq!(
            snapshot::<OverrideBackend, _, Standard>(&out),
            unchanged,
            "{label}: a refused worker wrote the output"
        );
    }
}

/// Key material and inputs are built once on the probe and shared with the oracle. The real and complex SHIP drivers,
/// each on its own key layout, enter the masking dot product once per index key and coefficient half and the mux hook
/// once per digit group, index key and half, on their exact poisoned query, which takes both hooks' workspaces one for
/// one, their outputs equal the oracle's bit for bit, and an input wider than one limb or an arena one byte short is
/// refused before either hook.
#[test]
fn ship_drivers_enter_the_selected_masking_and_mux() {
    use poulpy_ckks::layouts::CKKSPlaintextVecHostCodec;
    use poulpy_ckks::{
        CKKSInfos, CKKSModuleInfos, SetCKKSInfos,
        api::CKKSShipOps,
        layouts::{CKKSPlaintextAlloc, ShipKeySet, ShipKeysLayout, ShipSecretSpec},
        test_suite::{
            CKKSTestParams,
            helpers::{alloc_ct, alloc_scratch, ckks_encrypt_pt, ckks_spec, gen_sk_with_raw},
        },
    };
    use poulpy_core::{TransferInto, layouts::GLWESecretAlloc};
    let _probe = probe();

    let params = BASE19_PARAMS_F64;
    let (n, base2k) = (params.n, params.base2k);
    let plan = ShipPlan::new(
        params.log_n(),
        6,
        params.prec().log_delta().min(40),
        2 * base2k,
        32,
        (n / 32) / 2,
        4,
        4,
    )
    .unwrap();
    let kk = plan.raised_k(base2k);
    let big = CKKSTestParams { k: kk, ..params };

    let module_ref = Module::<FFT64Oracle>::new(n as u64);
    let module_test = Module::<OverrideBackend>::new(n as u64);
    let host = Module::<HostBytesBackend>::new(n as u64);
    let mut scratch = alloc_scratch::<_, Standard>(&big, &module_test);
    let (sk_raw, sk) = gen_sk_with_raw(&big, &module_test, &host, [0u8; 32]);
    let mut sk_host = host.glwe_secret_alloc_from_infos(&big.glwe_layout());
    sk_raw.transfer_into(&mut sk_host);
    let spec = ShipSecretSpec::sample(&plan, &mut module_ref.source([9u8; 32]));
    let gamma = 2f64.powi(plan.log_gamma() as i32);
    let hooks = [&SHIP_MASKING_CALLS, &SHIP_MUX_CALLS];

    for complex in [false, true] {
        let op = if complex {
            "ckks_ship_bootstrap_complex_into"
        } else {
            "ckks_ship_bootstrap_into"
        };
        let keys_layout = ShipKeysLayout {
            mux_dsize: params.dsize,
            tensor_key: big.tsk_layout(),
            conjugation_key: big.atk_layout(),
            complex,
        };
        #[cfg(feature = "enable-capture-tests")]
        take_declarations();
        let key_set = ShipKeySet::generate::<OverrideBackend, f64>(
            &module_test,
            &host,
            &plan,
            base2k.into(),
            &spec,
            &sk_host,
            &keys_layout,
            &mut module_ref.source([11u8; 32]),
            &mut module_ref.source([12u8; 32]),
            &mut scratch.borrow(),
        )
        .unwrap();

        #[cfg(feature = "enable-capture-tests")]
        assert!(take_declarations().is_empty(), "private SHIP selectors were declared");

        // Real cleartexts in the first half of the coefficients, their imaginary parts in the second when complex.
        let coeffs: Vec<f64> = (0..n)
            .map(|i| match (i < n / 2, complex) {
                (true, _) => ((i as f64 * 0.7639) % 1.0 - 0.5) * 0.9 / gamma,
                (false, true) => ((i as f64 * 0.4117 + 0.31) % 1.0 - 0.5) * 0.9 / gamma,
                (false, false) => 0.0,
            })
            .collect();
        let bottom = ckks_spec(n, base2k, base2k, 0);
        let mut host_pt = host.ckks_plaintext_alloc_from_slots(host.ckks_max_slots::<Standard>(), base2k.into(), bottom.k());
        host_pt.set_meta(bottom.meta());
        host_pt.encode_host_floats(&coeffs).unwrap();
        let ct0 = ckks_encrypt_pt(&big, &module_test, &sk, base2k, &host_pt, &mut scratch.borrow());

        macro_rules! bootstrap {
            ($module:expr, $be:ty, $keys:expr, $out:expr, $input:expr, $bytes:expr) => {
                with_scratch::<$be, _>($bytes, |s| {
                    if complex {
                        CKKSShipOps::<$be, f64>::ckks_ship_bootstrap_complex_into($module, $out, $input, $keys, s)
                    } else {
                        CKKSShipOps::<$be, f64>::ckks_ship_bootstrap_into($module, $out, $input, $keys, s)
                    }
                })
            };
        }
        let keys_ref = key_set
            .prepare(&module_ref, &mut alloc_scratch::<_, Standard>(&big, &module_ref).borrow())
            .unwrap();
        let mut want = alloc_ct(&big, &module_ref, kk);
        let bytes = CKKSShipOps::<FFT64Oracle, f64>::ckks_ship_bootstrap_tmp_bytes(&module_ref, &want, &ct0, &keys_ref).unwrap();
        bootstrap!(&module_ref, FFT64Oracle, &keys_ref, &mut want, &ct0, bytes).unwrap();

        let keys = key_set.prepare(&module_test, &mut scratch.borrow()).unwrap();
        let mut out = alloc_ct(&big, &module_test, kk);
        module_test.glwe_fill_from_source(&mut out, &mut module_ref.source([5u8; 32]));
        let unchanged = snapshot::<OverrideBackend, _, Standard>(&out);
        for (label, extra, default) in [
            ("masking", &SHIP_MASKING_EXTRA, SHIP_MASKING_DEFAULT),
            ("mux", &SHIP_MUX_EXTRA, SHIP_MUX_DEFAULT),
        ] {
            assert_query_takes_extra(
                &format!("{op}, {label}"),
                |bytes| extra.store(bytes, Relaxed),
                || CKKSShipOps::<OverrideBackend, f64>::ckks_ship_bootstrap_tmp_bytes(&module_test, &out, &ct0, &keys).unwrap(),
            );
            extra.store(default, Relaxed);
        }
        let bytes = CKKSShipOps::<OverrideBackend, f64>::ckks_ship_bootstrap_tmp_bytes(&module_test, &out, &ct0, &keys).unwrap();

        // An input wider than one limb is refused before any scratch, masking or mux.
        let wide = alloc_ct(&big, &module_test, 2 * base2k);
        let (result, calls) = count(hooks, || bootstrap!(&module_test, OverrideBackend, &keys, &mut out, &wide, 0));
        assert_ckks_error(
            &format!("{op}: wide input"),
            &result.unwrap_err(),
            CKKSCompositionError::InvalidOperand {
                op,
                reason: format!(
                    "{op}: input must span a single limb of base2k {base2k}, got base2k {base2k} and width {}",
                    2 * base2k
                ),
            },
        );
        assert_eq!(calls, [0, 0], "{op}: a refused input entered a hook");
        assert_eq!(
            snapshot::<OverrideBackend, _, Standard>(&out),
            unchanged,
            "{op}: a refused input wrote the output"
        );
        let (result, calls) = count(hooks, || {
            bootstrap!(&module_test, OverrideBackend, &keys, &mut out, &ct0, bytes - 1)
        });
        assert_ckks_internal(
            &format!("{op}: one byte short"),
            &result.unwrap_err(),
            &format!("{op}: scratch below its query"),
        );
        assert_eq!(calls, [0, 0], "{op}: a refused arena entered a hook");
        assert_eq!(
            snapshot::<OverrideBackend, _, Standard>(&out),
            unchanged,
            "{op}: a refused arena wrote the output"
        );

        let fused = &super::counted_trace::SHIP_MUX_FUSED_CALLS;
        fused.store(0, Relaxed);
        let (result, calls) = count(hooks, || {
            bootstrap!(&module_test, OverrideBackend, &keys, &mut out, &ct0, bytes)
        });
        result.unwrap();
        let halves = if complex { 2 } else { 1 };
        let groups: usize = keys.index_keys().iter().map(|index| index.mux_keys().len()).sum();
        assert_eq!(calls, [halves * keys.index_keys().len(), halves * groups], "{op}: hook calls");
        // The mux adds each key's product through the selected fused product.
        let mux_keys: usize = keys
            .index_keys()
            .iter()
            .flat_map(|index| index.mux_keys())
            .map(|group| group.len())
            .sum();
        assert_eq!(fused.load(Relaxed), halves * mux_keys, "{op}: fused products of the mux");
        assert_eq!(
            snapshot::<OverrideBackend, _, Standard>(&out),
            snapshot::<FFT64Oracle, _, Standard>(&want),
            "{op}: output differs from the oracle's"
        );
    }
}
