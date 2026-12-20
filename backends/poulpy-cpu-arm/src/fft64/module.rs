//! Backend handle and module initialisation for [`FFT64Neon`](super::FFT64Neon).

use std::ptr::NonNull;

use poulpy_cpu_portable::kernels::fft64::module::{FFT64HandleFactory, FFT64Plan, FFT64PlanNew, FFTHandleProvider};
use poulpy_cpu_portable::kernels::{FFT64Plans, PerRing};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{Backend, Host, Ring, VecZnxShape},
};

use super::FFT64Neon;

/// Opaque handle for the [`FFT64Neon`](super::FFT64Neon) backend, holding the plans of both rings.
/// Holds precomputed twiddle-factor tables for the forward FFT and inverse FFT
/// of size `m = n / 2` of both rings for every degree `n` from [`Backend::MIN_DEGREE`] to the ring dimension
/// passed to [`Module::new`](poulpy_hal::api::ModuleNew::new), all built with the module.
#[repr(C)]
pub struct FFT64NeonHandle {
    ring_plans: PerRing<FFT64Plans>,
    table_cache: ::poulpy_cpu_portable::table_cache::ModuleTableCache,
}

impl poulpy_hal::execution::ScratchWorkers for FFT64Neon {}

impl poulpy_hal::layouts::MaxBase2k for FFT64Neon {
    fn max_base2k<Rg: Ring>(n: usize, products: usize, failure_bits: usize, squaring: bool) -> usize {
        poulpy_hal::layouts::max_base2k_fft64::<Self, Rg>(n, products, failure_bits, squaring)
    }
}

impl Backend for FFT64Neon {
    const DFT_LIMBS_CONTIGUOUS: bool = true;

    type TaskExecutor = poulpy_hal::execution::SerialTaskExecutor;
    type DftWord = f64;
    type ZnxWord = i64;
    type BigWord = i64;
    type OwnedBuf = AlignedBuf;
    type BufRef<'a> = &'a [u8];
    type BufMut<'a> = &'a mut [u8];
    type Handle = FFT64NeonHandle;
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
unsafe impl FFT64HandleFactory for FFT64NeonHandle {
    fn create_fft64_handle(n: usize) -> Self {
        FFT64NeonHandle {
            table_cache: Default::default(),
            ring_plans: PerRing::new(FFT64Neon::MIN_DEGREE, n, FFT64Plan::new, |_, n| FFT64Plan::new(n)),
        }
    }
}

/// # Safety
///
/// The returned references are valid for the lifetime of `&self`: the plans of both rings are built in
/// [`FFT64HandleFactory::create_fft64_handle`] and never change.
unsafe impl<Rg: Ring> FFTHandleProvider<f64, Rg> for FFT64NeonHandle {
    fn get_fft_plan(&self, n: usize) -> &FFT64Plan<f64, Rg> {
        self.ring_plans.on_ring::<Rg>(n)
    }
}

unsafe impl ::poulpy_cpu_portable::table_cache::ModuleTableCacheProvider for FFT64NeonHandle {
    fn module_plan_cache(&self) -> &::poulpy_cpu_portable::table_cache::ModuleTableCache {
        &self.table_cache
    }
}
