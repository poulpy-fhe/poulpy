//! Backend handle and module initialisation for [`NTT4x30Avx512`](super::NTT4x30Avx512).
//!
//! This module defines:
//!
//! - [`NTT4x30Avx512Handle`]: the opaque handle stored inside a `Module<NTT4x30Avx512>`,
//!   holding precomputed NTT and iNTT twiddle-factor tables and multiply-accumulate metadata.
//! - The [`Backend`] trait implementation, which defines scalar types and the
//!   handle destruction path.
//! - The [`NttHandleFactory`] implementation, which allocates the handle on the heap
//!   and verifies AVX-512F availability at runtime.
//! - The [`NttHandleProvider`] impl for [`NTT4x30Avx512Handle`], wiring the handle into
//!   the blanket `NttModuleHandle` impl provided by `poulpy-hal`.

use std::ptr::NonNull;

use poulpy_cpu_portable::kernels::ntt4x30::{
    mat_vec::{BbbMeta, BbcMeta},
    primes::Primes30,
    vec_znx_dft::{NttHandleFactory, NttHandleProvider, NttMetaProvider, NttPlan, NttPlanNew},
};
use poulpy_cpu_portable::kernels::{NttPlans, PerRing};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{Backend, CrtWord, Module, Ring},
};

use super::{NTT4x30Avx512, split::SplitTables};

/// Opaque handle for the [`NTT4x30Avx512`](super::NTT4x30Avx512) backend.
///
/// Holds the twiddle-factor tables of the forward and inverse NTT of every
/// degree the module serves on both rings, all built with the module, the
/// conjugate-invariant plan of a degree sharing the twiddles of the standard one,
/// the tables of the split transform that every AVX-512 transform runs,
/// and the lazy-accumulation metadata for `q120b × q120c` and `q120b × q120b` products.
///
/// This struct is heap-allocated during module creation and freed when the
/// `Module<NTT4x30Avx512>` is dropped (via [`Backend::destroy`]).
#[repr(C)]
pub struct NTT4x30Avx512Handle {
    ring_plans: PerRing<NttPlans<Primes30>>,
    split: SplitTables,
    meta_bbc: BbcMeta<Primes30>,
    meta_bbb: BbbMeta<Primes30>,
    table_cache: ::poulpy_cpu_portable::table_cache::ModuleTableCache,
}

impl poulpy_hal::execution::ScratchWorkers for NTT4x30Avx512 {}

impl poulpy_hal::layouts::MaxBase2k for NTT4x30Avx512 {
    fn max_base2k<Rg: Ring>(n: usize, products: usize, failure_bits: usize, squaring: bool) -> usize {
        poulpy_hal::layouts::max_base2k_ntt::<Self, Rg>(
            <Primes30 as poulpy_hal::layouts::PrimeSet>::LOG_Q_PRODUCT,
            n,
            products,
            failure_bits,
            squaring,
        )
    }

    fn max_base2k_squares<Rg: Ring>(n: usize, products: usize, squares: usize, failure_bits: usize) -> usize {
        poulpy_hal::layouts::max_base2k_ntt_squares::<Self, Rg>(
            <Primes30 as poulpy_hal::layouts::PrimeSet>::LOG_Q_PRODUCT,
            n,
            products,
            squares,
            failure_bits,
        )
    }
}

impl Backend for NTT4x30Avx512 {
    const DFT_LIMBS_CONTIGUOUS: bool = true;

    type TaskExecutor = poulpy_hal::execution::SerialTaskExecutor;
    type DftWord = CrtWord<Primes30, u32>;
    type ZnxWord = i64;
    type BigWord = i128;
    type OwnedBuf = AlignedBuf;
    type BufRef<'a> = &'a [u8];
    type BufMut<'a> = &'a mut [u8];
    type Handle = NTT4x30Avx512Handle;
    type Location = poulpy_hal::layouts::Host;
    fn alloc_bytes(len: usize) -> Self::OwnedBuf {
        alloc_aligned::<u8>(len)
    }
    fn from_host_bytes(bytes: &[u8]) -> Self::OwnedBuf {
        AlignedBuf::from(bytes)
    }
    fn to_host_bytes(buf: &Self::OwnedBuf) -> Vec<u8> {
        buf.to_vec()
    }
    fn copy_to_host(buf: &Self::OwnedBuf, dst: &mut [u8]) {
        assert!(buf.len() >= dst.len());
        dst.copy_from_slice(&buf[..dst.len()]);
    }
    fn copy_from_host(buf: &mut Self::OwnedBuf, src: &[u8]) {
        assert!(buf.len() >= src.len());
        let src_len = src.len();
        buf[..src_len].copy_from_slice(src);
        buf[src_len..].fill(0);
    }
    fn copy_view_to_host(buf: &Self::BufRef<'_>, dst: &mut [u8]) {
        assert!(buf.len() >= dst.len());
        dst.copy_from_slice(&buf[..dst.len()]);
    }
    fn copy_host_to_view(buf: &mut Self::BufMut<'_>, src: &[u8]) {
        assert!(buf.len() >= src.len());
        let src_len = src.len();
        buf[..src_len].copy_from_slice(src);
        buf[src_len..].fill(0);
    }

    fn wipe_view(buf: &mut Self::BufMut<'_>) {
        poulpy_hal::wipe_bytes(buf);
    }
    fn len_bytes(buf: &Self::OwnedBuf) -> usize {
        buf.len()
    }

    fn len_bytes_ref(buf: &Self::BufRef<'_>) -> usize {
        buf.len()
    }

    fn len_bytes_mut(buf: &Self::BufMut<'_>) -> usize {
        buf.len()
    }
    fn view(buf: &Self::OwnedBuf) -> Self::BufRef<'_> {
        buf.as_slice()
    }
    fn view_ref<'a, 'b>(buf: &'a Self::BufRef<'b>) -> Self::BufRef<'a>
    where
        Self: 'b,
    {
        buf
    }
    fn view_ref_mut<'a, 'b>(buf: &'a Self::BufMut<'b>) -> Self::BufRef<'a>
    where
        Self: 'b,
    {
        &buf[..]
    }
    fn view_mut_ref<'a, 'b>(buf: &'a mut Self::BufMut<'b>) -> Self::BufMut<'a>
    where
        Self: 'b,
    {
        &mut buf[..]
    }
    fn view_mut(buf: &mut Self::OwnedBuf) -> Self::BufMut<'_> {
        buf.as_mut_slice()
    }
    fn region(buf: &Self::OwnedBuf, offset: usize, len: usize) -> Self::BufRef<'_> {
        &buf[offset..offset + len]
    }
    fn region_mut(buf: &mut Self::OwnedBuf, offset: usize, len: usize) -> Self::BufMut<'_> {
        buf.region_mut(offset, len)
    }
    fn region_ref<'a, 'b>(buf: &'a Self::BufRef<'b>, offset: usize, len: usize) -> Self::BufRef<'a>
    where
        Self: 'b,
    {
        &buf[offset..offset + len]
    }
    fn region_ref_mut<'a, 'b>(buf: &'a Self::BufMut<'b>, offset: usize, len: usize) -> Self::BufRef<'a>
    where
        Self: 'b,
    {
        &buf[offset..offset + len]
    }
    fn region_mut_ref<'a, 'b>(buf: &'a mut Self::BufMut<'b>, offset: usize, len: usize) -> Self::BufMut<'a>
    where
        Self: 'b,
    {
        &mut buf[offset..offset + len]
    }

    unsafe fn destroy(handle: NonNull<Self::Handle>) {
        unsafe {
            drop(Box::from_raw(handle.as_ptr()));
        }
    }
}

/// # Safety
///
/// The returned handle must be fully initialized for `n`.
///
/// # Panics
///
/// Panics if the runtime CPU does not support the AVX-512F instruction set.
unsafe impl NttHandleFactory for NTT4x30Avx512Handle {
    fn create_ntt_handle(n: usize) -> Self {
        NTT4x30Avx512Handle {
            table_cache: Default::default(),
            ring_plans: PerRing::new(NTT4x30Avx512::MIN_DEGREE, n, NttPlan::new, |standard, _| {
                NttPlan::from_standard(standard)
            }),
            split: SplitTables::new(NTT4x30Avx512::MIN_DEGREE, n),
            meta_bbc: BbcMeta::new(),
            meta_bbb: BbbMeta::new(),
        }
    }

    fn assert_ntt_runtime_support() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            panic!("NTT4x30Avx512 requires x86_64 with AVX-512F support")
        }
    }
}

/// # Safety
///
/// The returned references are valid for the lifetime of `&self`: the plans of both rings are built in
/// [`NttHandleFactory::create_ntt_handle`] and never change.
unsafe impl<Rg: Ring> NttHandleProvider<Rg> for NTT4x30Avx512Handle {
    fn get_ntt_plan(&self, n: usize) -> &NttPlan<Primes30, Rg> {
        self.ring_plans.on_ring::<Rg>(n)
    }
}

/// # Safety
///
/// The metadata is built with the handle and lives as long as it.
unsafe impl NttMetaProvider for NTT4x30Avx512Handle {
    fn get_bbc_meta(&self) -> &BbcMeta<Primes30> {
        &self.meta_bbc
    }

    fn get_bbb_meta(&self) -> &BbbMeta<Primes30> {
        &self.meta_bbb
    }
}

unsafe impl ::poulpy_cpu_portable::table_cache::ModuleTableCacheProvider for NTT4x30Avx512Handle {
    fn module_plan_cache(&self) -> &::poulpy_cpu_portable::table_cache::ModuleTableCache {
        &self.table_cache
    }
}

/// The split transform's tables of `module`, built with it.
pub(crate) fn split_tables(module: &Module<NTT4x30Avx512>) -> &SplitTables {
    // SAFETY: `ptr()` points to the handle `create_ntt_handle` built, which lives as long as `module`.
    unsafe { &(*module.ptr()).split }
}
