//! Backend handle and module initialisation for [`NTT3x42Ifma`](super::NTT3x42Ifma).
//!
//! - [`NTT3x42IfmaHandle`]: the opaque handle stored inside a `Module<NTT3x42Ifma>`,
//!   holding precomputed NTT and iNTT twiddle-factor tables and multiply-accumulate metadata.
//! - The [`Backend`] trait implementation, which defines scalar types and the
//!   handle destruction path.
//! - [`module_new`]: constructor used by the OEP `HalImpl::new` shim.

use std::ptr::NonNull;

use crate::NTT3x42Ifma;
use crate::ntt3x42_ifma::{
    bbc_meta::Bbc126IfmaMeta,
    primes::Primes42,
    tables::{Ntt3x42IfmaTable, Ntt3x42IfmaTableInv},
    types::Q126Scalar,
};
use poulpy_cpu_portable::kernels::{PerRing, RingFamily, ntt4x30::vec_znx_dft::NttHandleFactory};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{Backend, MAX_RING_DEGREE, Module, PrepareHint, Ring, VecZnxShape},
};

/// Opaque handle for the [`NTT3x42Ifma`](super::NTT3x42Ifma) backend.
///
/// Holds precomputed twiddle-factor tables for the forward NTT and inverse NTT
/// of both rings and every degree the module serves, all built with the handle,
/// and the lazy-accumulation metadata for IFMA prep-format products. A
/// conjugate-invariant table shares the twiddles of the standard table of its degree.
///
/// This struct is heap-allocated during module creation and freed when the
/// `Module<NTT3x42Ifma>` is dropped (via [`Backend::destroy`]).
#[repr(C)]
pub struct NTT3x42IfmaHandle {
    tables: PerRing<IfmaTables>,
    pub(crate) meta_bbc: Bbc126IfmaMeta<Primes42>,
    table_cache: ::poulpy_cpu_portable::table_cache::ModuleTableCache,
}

/// The forward and inverse tables of one ring and one degree.
pub(super) struct DegreeTables<R: Ring> {
    pub(super) ntt: Ntt3x42IfmaTable<Primes42, R>,
    pub(super) intt: Ntt3x42IfmaTableInv<Primes42, R>,
}

struct IfmaTables;

impl RingFamily for IfmaTables {
    type Of<R: Ring> = DegreeTables<R>;
}

impl NTT3x42IfmaHandle {
    pub(crate) fn table_ntt_for<R: Ring>(&self, n: usize) -> &Ntt3x42IfmaTable<Primes42, R> {
        &self.tables.on_ring::<R>(n).ntt
    }

    pub(crate) fn table_intt_for<R: Ring>(&self, n: usize) -> &Ntt3x42IfmaTableInv<Primes42, R> {
        &self.tables.on_ring::<R>(n).intt
    }
}

/// # Safety
///
/// The returned handle is fully built: it holds the tables of both rings for every degree from
/// [`Backend::MIN_DEGREE`] to `n`.
unsafe impl NttHandleFactory for NTT3x42IfmaHandle {
    fn create_ntt_handle(n: usize) -> Self {
        NTT3x42IfmaHandle {
            table_cache: Default::default(),
            tables: PerRing::new(
                <NTT3x42Ifma as Backend>::MIN_DEGREE,
                n,
                super::standard::tables,
                |standard, _| super::conjugate_invariant::tables(standard),
            ),
            meta_bbc: Bbc126IfmaMeta::new(),
        }
    }
}

impl poulpy_hal::layouts::MaxBase2k for NTT3x42Ifma {
    fn max_base2k<Rg: Ring>(n: usize, products: usize, failure_bits: usize, squaring: bool) -> usize {
        poulpy_hal::layouts::max_base2k_ntt::<Self, Rg>(
            <Primes42 as poulpy_hal::layouts::PrimeSet>::LOG_Q_PRODUCT,
            n,
            products,
            failure_bits,
            squaring,
        )
    }

    fn max_base2k_squares<Rg: Ring>(n: usize, products: usize, squares: usize, failure_bits: usize) -> usize {
        poulpy_hal::layouts::max_base2k_ntt_squares::<Self, Rg>(
            <Primes42 as poulpy_hal::layouts::PrimeSet>::LOG_Q_PRODUCT,
            n,
            products,
            squares,
            failure_bits,
        )
    }
}

impl Backend for NTT3x42Ifma {
    const MIN_DEGREE: usize = 8;
    const DFT_LIMBS_CONTIGUOUS: bool = true;

    type TaskExecutor = poulpy_hal::execution::SerialTaskExecutor;
    type DftWord = Q126Scalar;
    type ZnxWord = i64;
    type BigWord = i128;
    type OwnedBuf = AlignedBuf;
    type BufRef<'a> = &'a [u8];
    type BufMut<'a> = &'a mut [u8];
    type Handle = NTT3x42IfmaHandle;
    type Location = poulpy_hal::layouts::Host;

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
    fn alloc_zeroed_bytes(len: usize) -> Self::OwnedBuf {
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

    fn try_check_znx_column<W>(view: &Self::BufRef<'_>, shape: VecZnxShape, col: usize) -> std::result::Result<(), &'static str> {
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

    fn svp_ppol_bytes_of(n: usize, cols: usize, _hint: PrepareHint) -> usize {
        // Three canonical residues followed by their three Harvey quotients.
        [n, cols, 6, size_of::<u64>()]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .expect("IFMA SvpPPol byte size overflows usize")
    }

    fn vec_znx_dft_bytes_of(n: usize, cols: usize, size: usize) -> usize {
        [n, cols, size, 2, size_of::<u64>()]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .expect("IFMA VecZnxDft byte size overflows usize")
    }

    fn vmp_pmat_bytes_of(n: usize, rows: usize, cols_in: usize, cols_out: usize, size: usize, _hint: PrepareHint) -> usize {
        // Packed prime-major layout: the three 42-bit CRT residues per
        // coefficient are packed into 2 × u64 (126 of 128 bits), unpacked
        // in registers by the apply kernel.
        [n, rows, cols_in, cols_out, size, 2, size_of::<u64>()]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .expect("IFMA VmpPMat byte size overflows usize")
    }

    fn cnv_pvec_left_bytes_of(n: usize, cols: usize, size: usize, _hint: PrepareHint) -> usize {
        [n, cols, size, 2, size_of::<u64>()]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .expect("IFMA CnvPVecL byte size overflows usize")
    }

    fn cnv_pvec_right_bytes_of(n: usize, cols: usize, size: usize, _hint: PrepareHint) -> usize {
        [n, cols, size, 2, size_of::<u64>()]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .expect("IFMA CnvPVecR byte size overflows usize")
    }

    unsafe fn destroy(handle: NonNull<Self::Handle>) {
        unsafe {
            drop(Box::from_raw(handle.as_ptr()));
        }
    }
}

/// Borrow the backend handle stored inside the module.
///
/// # Safety considerations
///
/// `Module<NTT3x42Ifma>` owns a `NonNull<NTT3x42IfmaHandle>` pointing to a
/// fully-initialised, heap-allocated handle (set up by [`module_new`]).
/// The borrow lives for `&Module<NTT3x42Ifma>` and is sound under the
/// no-aliasing assumption documented on `Module`.
#[inline(always)]
pub(crate) fn handle(module: &Module<NTT3x42Ifma>) -> &NTT3x42IfmaHandle {
    unsafe { &*module.ptr() }
}

/// Verify that the host CPU supports the AVX-512-IFMA family at runtime.
///
/// # Panics
///
/// Panics if any required feature is missing.
fn assert_runtime_support() {
    #[cfg(target_arch = "x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            panic!("NTT3x42Ifma requires x86_64 with AVX512-F support");
        }
        if !std::arch::is_x86_feature_detected!("avx512ifma") {
            panic!("NTT3x42Ifma requires x86_64 with AVX512-IFMA support");
        }
        if !std::arch::is_x86_feature_detected!("avx512vl") {
            panic!("NTT3x42Ifma requires x86_64 with AVX512-VL support");
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    panic!("NTT3x42Ifma requires x86_64 with AVX512-F + AVX512-IFMA + AVX512-VL support");
}

/// Allocate a fully-initialised `Module<NTT3x42Ifma>` of ring dimension `n`.
///
/// Verifies AVX-512-IFMA availability at runtime, then heap-allocates a
/// [`NTT3x42IfmaHandle`] containing the forward / inverse NTT tables of both
/// rings for every degree from [`Backend::MIN_DEGREE`] to `n`, and the BBC metadata.
pub(crate) fn module_new(n: u64) -> Module<NTT3x42Ifma> {
    assert_runtime_support();
    assert!(
        n as usize >= <NTT3x42Ifma>::MIN_DEGREE,
        "NTT3x42Ifma requires n >= {}, got {n}",
        <NTT3x42Ifma>::MIN_DEGREE
    );
    // Checked before the build: the prime set has no conjugate-invariant tables above this degree.
    assert!(
        n <= MAX_RING_DEGREE,
        "ring degree {n} exceeds the supported maximum {MAX_RING_DEGREE}"
    );
    let handle = NTT3x42IfmaHandle::create_ntt_handle(n as usize);
    let ptr: NonNull<NTT3x42IfmaHandle> = NonNull::from(Box::leak(Box::new(handle)));
    unsafe { Module::from_nonnull(ptr, n) }
}

unsafe impl ::poulpy_cpu_portable::table_cache::ModuleTableCacheProvider for NTT3x42IfmaHandle {
    fn module_plan_cache(&self) -> &::poulpy_cpu_portable::table_cache::ModuleTableCache {
        &self.table_cache
    }
}
