//! Backend handle and module initialisation for [`NTT4x30Neon`](super::NTT4x30Neon).

use std::ptr::NonNull;

use poulpy_cpu_portable::kernels::ntt4x30::{
    mat_vec::{BbbMeta, BbcMeta},
    primes::Primes30,
    vec_znx_dft::{NttHandleFactory, NttHandleProvider, NttMetaProvider, NttPlan, NttPlanNew},
};
use poulpy_cpu_portable::kernels::{NttPlans, PerRing, RingFamily};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{Backend, CrtWord, Host, Ring, VecZnxShape},
};

use super::NTT4x30Neon;
use crate::neon::ntt4x30_ntt32::Ntt32Table;

/// Opaque handle for the [`NTT4x30Neon`](super::NTT4x30Neon) backend.
/// Holds the tables of the packed NTT of both rings for every degree up to `n`, all built with the module; the
/// conjugate-invariant table of a degree shares the twiddles of the standard one.
/// The q120 plans and metadata are kept for the reference bodies that are generic over the q120 layout.
#[repr(C)]
pub struct NTT4x30NeonHandle {
    ring_plans: PerRing<NttPlans<Primes30>>,
    meta_bbc: BbcMeta<Primes30>,
    meta_bbb: BbbMeta<Primes30>,
    table_cache: ::poulpy_cpu_portable::table_cache::ModuleTableCache,
    packed: PerRing<PackedTables>,
}

/// The packed NTT table of one degree on each ring.
struct PackedTables;

impl RingFamily for PackedTables {
    type Of<R: Ring> = Ntt32Table;
}

impl NTT4x30NeonHandle {
    /// Tables of the packed NTT of degree `n` on ring `Rg`.
    ///
    /// Panics unless `n` is a power of two between the smallest degree of the backend and the module degree.
    #[inline]
    pub(crate) fn packed_table<Rg: Ring>(&self, n: usize) -> &Ntt32Table {
        self.packed.on_ring::<Rg>(n)
    }
}

impl poulpy_hal::execution::ScratchWorkers for NTT4x30Neon {}

impl poulpy_hal::layouts::MaxBase2k for NTT4x30Neon {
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

impl Backend for NTT4x30Neon {
    const DFT_LIMBS_CONTIGUOUS: bool = true;

    type TaskExecutor = poulpy_hal::execution::SerialTaskExecutor;
    type DftWord = CrtWord<Primes30, u32>;
    type ZnxWord = i64;
    type BigWord = i128;
    type OwnedBuf = AlignedBuf;
    type BufRef<'a> = &'a [u8];
    type BufMut<'a> = &'a mut [u8];
    type Handle = NTT4x30NeonHandle;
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
    unsafe fn destroy(handle: NonNull<Self::Handle>) {
        unsafe {
            drop(Box::from_raw(handle.as_ptr()));
        }
    }
}

/// # Safety
/// The returned handle must be fully initialized for `n`.
/// NEON/ASIMD is part of the AArch64 baseline; the runtime check is a no-op.
unsafe impl NttHandleFactory for NTT4x30NeonHandle {
    fn create_ntt_handle(n: usize) -> Self {
        NTT4x30NeonHandle {
            table_cache: Default::default(),
            packed: PerRing::new(NTT4x30Neon::MIN_DEGREE, n, Ntt32Table::new, |standard, _| {
                Ntt32Table::from_standard(standard)
            }),
            ring_plans: PerRing::new(NTT4x30Neon::MIN_DEGREE, n, NttPlan::new, |standard, _| {
                NttPlan::from_standard(standard)
            }),
            meta_bbc: BbcMeta::new(),
            meta_bbb: BbbMeta::new(),
        }
    }
}

/// # Safety
/// The returned references are valid for the lifetime of `&self`: the plans of both rings are built in
/// [`NttHandleFactory::create_ntt_handle`] and never change.
unsafe impl<Rg: Ring> NttHandleProvider<Rg> for NTT4x30NeonHandle {
    fn get_ntt_plan(&self, n: usize) -> &NttPlan<Primes30, Rg> {
        self.ring_plans.on_ring::<Rg>(n)
    }
}

/// # Safety
///
/// The metadata is built with the handle and lives as long as it.
unsafe impl NttMetaProvider for NTT4x30NeonHandle {
    fn get_bbc_meta(&self) -> &BbcMeta<Primes30> {
        &self.meta_bbc
    }

    fn get_bbb_meta(&self) -> &BbbMeta<Primes30> {
        &self.meta_bbb
    }
}

unsafe impl ::poulpy_cpu_portable::table_cache::ModuleTableCacheProvider for NTT4x30NeonHandle {
    fn module_plan_cache(&self) -> &::poulpy_cpu_portable::table_cache::ModuleTableCache {
        &self.table_cache
    }
}
