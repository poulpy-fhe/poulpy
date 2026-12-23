//! Backend handle and module initialisation for [`NTT4x30Avx`](super::NTT4x30Avx).
//!
//! This module defines:
//!
//! - [`NTT4x30AvxHandle`]: the opaque handle stored inside a `Module<NTT4x30Avx>`,
//!   holding the tables of the split transform and multiply-accumulate metadata.
//! - The [`Backend`] trait implementation, which defines scalar types and the
//!   handle destruction path.
//! - The [`NttHandleFactory`] implementation, which allocates the handle on the heap
//!   and verifies AVX2 availability at runtime.

use std::{any::TypeId, ptr::NonNull, sync::OnceLock};

use poulpy_cpu_portable::kernels::ntt4x30::{
    fused::SplitTables,
    mat_vec::{BbbMeta, BbcMeta},
    primes::Primes30,
    vec_znx_dft::{NttHandleFactory, NttMetaProvider},
};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{Backend, ConjugateInvariant, CrtWord, Host, Module, Ring, VecZnxShape},
};

use super::{
    NTT4x30Avx,
    packed::{MIN_DEGREE as PACKED_MIN_DEGREE, PackedTable},
};

/// Opaque handle for the [`NTT4x30Avx`](super::NTT4x30Avx) backend.
///
/// Holds the tables of the split transform that every AVX2 transform runs, built with the module,
/// and the lazy-accumulation metadata for `q120b × q120c` and `q120b × q120b` products.
///
/// This struct is heap-allocated during module creation and freed when the
/// `Module<NTT4x30Avx>` is dropped (via [`Backend::destroy`]).
#[repr(C)]
pub struct NTT4x30AvxHandle {
    split: SplitTables,
    /// The packed transform's tables of the module's degree, standard ring first, built on first use.
    packed: [OnceLock<PackedTable>; 2],
    meta_bbc: BbcMeta<Primes30>,
    meta_bbb: BbbMeta<Primes30>,
    table_cache: ::poulpy_cpu_portable::table_cache::ModuleTableCache,
}

impl poulpy_hal::execution::ScratchWorkers for NTT4x30Avx {}

impl poulpy_hal::layouts::MaxBase2k for NTT4x30Avx {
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

impl Backend for NTT4x30Avx {
    const DFT_LIMBS_CONTIGUOUS: bool = true;

    type TaskExecutor = poulpy_hal::execution::SerialTaskExecutor;
    type DftWord = CrtWord<Primes30, u32>;
    type ZnxWord = i64;
    type BigWord = i128;
    type OwnedBuf = AlignedBuf;
    type BufRef<'a> = &'a [u8];
    type BufMut<'a> = &'a mut [u8];
    type Handle = NTT4x30AvxHandle;
    type Location = Host;

    fn source(
        _module: &poulpy_hal::layouts::Module<Self>,
        prng: poulpy_hal::prng::PRNGId,
        seed: [u8; 32],
    ) -> poulpy_hal::source::Source {
        poulpy_cpu_portable::source_under(prng, seed)
    }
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

    fn try_check_znx_column<W>(view: &Self::BufRef<'_>, shape: VecZnxShape, col: usize) -> Result<(), &'static str> {
        shape.try_check_host_column::<W>(view, col)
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
/// Panics if the runtime CPU does not support the AVX2 instruction set.
unsafe impl NttHandleFactory for NTT4x30AvxHandle {
    fn create_ntt_handle(n: usize) -> Self {
        NTT4x30AvxHandle {
            table_cache: Default::default(),
            split: SplitTables::new(NTT4x30Avx::MIN_DEGREE, n),
            packed: Default::default(),
            meta_bbc: BbcMeta::new(),
            meta_bbb: BbbMeta::new(),
        }
    }

    fn assert_ntt_runtime_support() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            panic!("arch must support avx2")
        }
    }
}

/// # Safety
///
/// The metadata is built in [`NttHandleFactory::create_ntt_handle`] and lives as long as the handle.
unsafe impl NttMetaProvider for NTT4x30AvxHandle {
    fn get_bbc_meta(&self) -> &BbcMeta<Primes30> {
        &self.meta_bbc
    }

    fn get_bbb_meta(&self) -> &BbbMeta<Primes30> {
        &self.meta_bbb
    }
}

unsafe impl ::poulpy_cpu_portable::table_cache::ModuleTableCacheProvider for NTT4x30AvxHandle {
    fn module_plan_cache(&self) -> &::poulpy_cpu_portable::table_cache::ModuleTableCache {
        &self.table_cache
    }
}

/// The packed transform's tables of `module` on ring `R`, built on first use, which serve degree `n`; `None` at the
/// degrees the packed transform does not take.
pub(crate) fn packed_table<R: Ring>(module: &Module<NTT4x30Avx>, n: usize) -> Option<&PackedTable> {
    if !(n.is_power_of_two() && PACKED_MIN_DEGREE <= n && n <= module.n()) {
        return None;
    }
    let ci = TypeId::of::<R>() == TypeId::of::<ConjugateInvariant>();
    // SAFETY: `ptr()` points to the handle `create_ntt_handle` built, which lives as long as `module`.
    let handle = unsafe { &*module.ptr() };
    Some(handle.packed[ci as usize].get_or_init(|| PackedTable::new(module.n(), ci)))
}

/// The split transform's tables of `module`, built with it.
pub(crate) fn split_tables(module: &Module<NTT4x30Avx>) -> &SplitTables {
    // SAFETY: `ptr()` points to the handle `create_ntt_handle` built, which lives as long as `module`.
    unsafe { &(*module.ptr()).split }
}
