//! Data layout types and trait definitions for the hardware abstraction layer.
//!
//! This module aggregates all layout-related types and re-exports them from
//! their respective sub-modules, including convolution kernels, matrix and
//! vector representations over polynomial rings, serialization support,
//! statistical utilities, and scratch-space management.
//!
//! It also defines the shared storage trait aliases used throughout the crate.
//! `Data` models backend-owned storage in the abstract, while
//! `HostDataRef`/`HostDataMut` capture host-byte-readable buffers for the
//! portions of the API that still require direct byte access.
//!
//! # Value model
//!
//! A vector-shaped container is a map `(col, limb, coeff) -> word` on a box
//! `cols x size x n`. [`VecZnx`](crate::layouts::VecZnx) holds
//! coefficient-domain words, [`VecZnxBig`](crate::layouts::VecZnxBig) wide
//! accumulator words, [`VecZnxDft`](crate::layouts::VecZnxDft) backend-defined
//! transform words. [`ScalarZnx`](crate::layouts::ScalarZnx) is a single-limb
//! `VecZnx`. Prepared types ([`SvpPPol`](crate::layouts::SvpPPol),
//! [`VmpPMat`](crate::layouts::VmpPMat), [`CnvPVecL`](crate::layouts::CnvPVecL),
//! [`CnvPVecR`](crate::layouts::CnvPVecR)) denote `prep(s)` or `prep(M)`:
//! opaque values fixed only by the equations the apply operations satisfy, in
//! the representation their [`PrepareHint`](crate::layouts::PrepareHint)
//! selected at allocation.
//!
//! Every container takes the ring of its polynomials as its last type
//! parameter `Rg`, [`Standard`](crate::layouts::Standard) by default or
//! [`ConjugateInvariant`](crate::layouts::ConjugateInvariant), both defined in
//! the [operation value model](crate::api#value-model). The ring fixes what the
//! words denote, not their count: a shape takes the same bytes on both rings.
//!
//! # Windows
//!
//! A window is an affine restriction of the box: coefficients
//! `coeff_offset..coeff_offset + n` of limbs `limb_offset + k * limb_step`.
//! The value read through a window is the restricted map. Windows are built
//! with `window_coeffs` and `window_limbs` on [`VecZnx`](crate::layouts::VecZnx)
//! and [`VecZnxBig`](crate::layouts::VecZnxBig); coefficient-wise operations,
//! including `normalize` and the shifts, accept them; ring operations and
//! DFT-domain operations require `n == n_full == N`. Flat accessors
//! (`raw`, `as_ptr`) panic on a window.

mod base2k;
mod convolution;
mod crt;
mod encoding;
mod layout_compat;
mod mat_znx;
mod module;
mod plan_cache;
mod prepare_hint;
mod rounding;
mod scalar_znx;
mod scratch;
mod scratch_views;
mod serialization;
mod stats;
mod svp_ppol;
mod vec_znx;
mod vec_znx_big;
mod vec_znx_dft;
mod vmp_pmat;
mod word;
mod znx_base;

pub use base2k::{MaxBase2k, max_base2k_fft64, max_base2k_ntt, max_base2k_ntt_squares};
pub use convolution::*;
pub use crt::*;
pub use encoding::{encode_i64_by_limb, encode_i128_by_limb};
pub use layout_compat::*;
pub use mat_znx::*;
pub use module::*;
pub use plan_cache::*;
pub use prepare_hint::*;
pub use rounding::*;
pub use scalar_znx::*;
pub use scratch::*;
pub use scratch_views::*;
pub use serialization::*;
pub use stats::*;
pub use svp_ppol::*;
pub use vec_znx::*;
pub use vec_znx_big::*;
pub use vec_znx_dft::*;
pub use vmp_pmat::*;
pub use word::*;
pub use znx_base::*;

use std::ptr::NonNull;

use crate::{AlignedBuf, oep::HalModuleImpl};

/// Base trait alias for all data containers.
///
/// Requires equality comparison ([`PartialEq`], [`Eq`]), a known size at
/// compile time ([`Sized`]), and a default value ([`Default`]). Every
/// layout type that holds raw data must satisfy at least this bound.
pub trait Data = PartialEq + Eq + Sized + Default;

/// Trait alias for read-only host-byte-accessible containers.
///
/// Extends [`Data`] with byte-level shared access via [`AsRef<[u8]>`] and
/// thread-safe sharing via [`Sync`]. Types satisfying this bound can be
/// borrowed immutably and read across threads.
pub trait HostDataRef = Data + AsRef<[u8]> + Sync;

/// Trait alias for mutable host-byte-accessible containers.
///
/// Extends [`HostDataRef`] with byte-level mutable access via [`AsMut<[u8]>`]
/// and cross-thread transfer via [`Send`]. Types satisfying this bound
/// support in-place modification and can be moved between threads.
pub trait HostDataMut = HostDataRef + AsMut<[u8]> + Send;

#[inline]
pub(crate) fn checked_product(factors: &[usize], context: &str) -> usize {
    factors
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .unwrap_or_else(|| {
            panic!("{context} overflows usize");
        })
}

mod private {
    pub trait Sealed {}
}

/// Sealed trait identifying the residency of a [`Backend`]'s buffers.
///
/// Implemented only by [`Host`] and [`Device`]. Each [`Backend`] declares
/// its residency via its [`Backend::Location`] associated type, which lets
/// generic code discriminate host- and device-resident backends at the
/// type level.
pub trait Location: private::Sealed {}

/// Marker type for host-resident buffers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Host;

/// Marker type for device-resident buffers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Device;

impl private::Sealed for Host {}
impl private::Sealed for Device {}
impl Location for Host {}
impl Location for Device {}

/// Convenience marker for host-resident backends.
pub trait HostBackend: Backend<Location = Host> {}
impl<BE: Backend<Location = Host>> HostBackend for BE {}

/// Convenience marker for host-resident backends whose borrowed views are directly readable and writable as host bytes.
pub trait HostVisibleBackend: HostBackend
where
    for<'a> Self::BufRef<'a>: AsRef<[u8]>,
    for<'a> Self::BufMut<'a>: AsRef<[u8]> + AsMut<[u8]>,
{
}

impl<BE> HostVisibleBackend for BE
where
    BE: HostBackend,
    for<'a> BE::BufRef<'a>: AsRef<[u8]>,
    for<'a> BE::BufMut<'a>: AsRef<[u8]> + AsMut<[u8]>,
{
}

/// Host backend: the [`Module`] entry point for host-side allocation and
/// encoding, and the default backend of host byte-slice views.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct HostBytesBackend;

// Shared byte-storage implementation for the host adapter and layout test fixtures.
macro_rules! impl_host_byte_storage {
    () => {
        type OwnedBuf = $crate::AlignedBuf;
        type BufRef<'a> = &'a [u8];
        type BufMut<'a> = &'a mut [u8];
        type Handle = ();
        type Location = $crate::layouts::Host;

        fn alloc_bytes(len: usize) -> Self::OwnedBuf {
            $crate::alloc_aligned::<u8>(len)
        }

        fn alloc_zeroed_bytes(len: usize) -> Self::OwnedBuf {
            $crate::alloc_aligned::<u8>(len)
        }

        fn from_host_bytes(bytes: &[u8]) -> Self::OwnedBuf {
            $crate::AlignedBuf::from(bytes)
        }

        fn to_host_bytes(buf: &Self::OwnedBuf) -> Vec<u8> {
            buf.to_vec()
        }

        fn copy_to_host(buf: &Self::OwnedBuf, dst: &mut [u8]) {
            assert!(
                buf.len() >= dst.len(),
                "backend buffer is smaller than the destination host slice"
            );
            dst.copy_from_slice(&buf[..dst.len()]);
        }

        fn copy_from_host(buf: &mut Self::OwnedBuf, src: &[u8]) {
            assert!(
                buf.len() >= src.len(),
                "backend buffer is smaller than the source host slice"
            );
            let src_len = src.len();
            buf[..src_len].copy_from_slice(src);
            buf[src_len..].fill(0);
        }

        fn copy_view_to_host(buf: &Self::BufRef<'_>, dst: &mut [u8]) {
            assert!(
                buf.len() >= dst.len(),
                "backend view is smaller than the destination host slice"
            );
            dst.copy_from_slice(&buf[..dst.len()]);
        }

        fn copy_host_to_view(buf: &mut Self::BufMut<'_>, src: &[u8]) {
            assert!(
                buf.len() >= src.len(),
                "backend view is smaller than the source host slice"
            );
            let src_len = src.len();
            buf[..src_len].copy_from_slice(src);
            buf[src_len..].fill(0);
        }

        fn wipe_view(buf: &mut Self::BufMut<'_>) {
            $crate::wipe_bytes(buf);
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

        fn try_check_znx_column<W>(
            view: &Self::BufRef<'_>,
            shape: $crate::layouts::VecZnxShape,
            col: usize,
        ) -> ::core::result::Result<(), &'static str> {
            shape.try_check_host_column::<W>(view, col)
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
            buf
        }

        fn view_mut_ref<'a, 'b>(buf: &'a mut Self::BufMut<'b>) -> Self::BufMut<'a>
        where
            Self: 'b,
        {
            buf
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

        unsafe fn destroy(_handle: std::ptr::NonNull<Self::Handle>) {}
    };
}
#[cfg(test)]
pub(crate) use impl_host_byte_storage;

impl Backend for HostBytesBackend {
    // Storage/normalization only; this backend does not perform products.
    const DFT_LIMBS_CONTIGUOUS: bool = true;

    type TaskExecutor = crate::execution::SerialTaskExecutor;
    type ZnxWord = i64;
    type BigWord = i128;
    type DftWord = i64;
    impl_host_byte_storage!();

    // Storage only: it samples under no PRNG.
    fn source(_module: &crate::layouts::Module<Self>, prng: crate::prng::PRNGId, _seed: [u8; 32]) -> crate::source::Source {
        crate::prng::refuse_prng(prng)
    }
}

unsafe impl HalModuleImpl for HostBytesBackend {
    fn new(n: u64) -> crate::layouts::Module<Self> {
        assert!(n.is_power_of_two(), "n must be a power of two, got {n}");
        unsafe { crate::layouts::Module::from_nonnull(NonNull::dangling(), n) }
    }
}

/// Convenience marker for device-resident backends.
pub trait DeviceBackend: Backend<Location = Device> {}
impl<BE: Backend<Location = Device>> DeviceBackend for BE {}

/// Deep-clone a borrowed layout into a fully owned variant.
///
/// Unlike the standard [`Clone`] trait, `ToOwnedDeep` is intended for
/// types that may borrow their underlying storage. Calling
/// [`to_owned_deep`](ToOwnedDeep::to_owned_deep) produces an independent
/// copy whose lifetime is not tied to the original.
pub trait ToOwnedDeep {
    type Owned;
    fn to_owned_deep(&self) -> Self::Owned;
}

/// Compute a `u64` hash digest of a layout's contents.
///
/// Provides a lightweight fingerprint suitable for fast equality checks
/// and debugging. This is **not** cryptographically secure; it is a
/// convenience mechanism for detecting whether two values hold identical
/// data without performing a full byte-by-byte comparison.
pub trait DigestU64 {
    fn digest_u64(&self) -> u64;
}

/// Backend-owned byte buffer type alias.
pub type OwnedBuf<BE> = <BE as Backend>::OwnedBuf;

/// A buffer whose bytes can be read out to the host.
///
/// Implemented by the buffer rather than the backend: a transfer needs to know
/// how to read its donor and write its receiver, not which backend each came
/// from. That is what lets the layout-level move infer everything from its two
/// operands, with no backend named anywhere.
pub trait CopyToHost {
    /// Bytes spanned by this buffer.
    fn len_bytes(&self) -> usize;

    /// Reads the whole buffer into `dst`, which must be [`Self::len_bytes`] long.
    fn copy_to_host(&self, dst: &mut [u8]);

    /// Host buffers lend their bytes directly; device buffers cannot, and
    /// return `None` so the move stages through [`Self::copy_to_host`].
    fn as_host_bytes(&self) -> Option<&[u8]> {
        None
    }
}

/// A buffer whose bytes can be written from the host. Counterpart of [`CopyToHost`].
pub trait CopyFromHost {
    /// Bytes spanned by this buffer.
    fn len_bytes(&self) -> usize;

    /// Overwrites the whole buffer from `src`, which must be [`Self::len_bytes`] long.
    fn copy_from_host(&mut self, src: &[u8]);

    /// Host buffers lend their bytes directly; device buffers return `None`.
    fn as_host_bytes_mut(&mut self) -> Option<&mut [u8]> {
        None
    }
}

impl CopyToHost for Vec<u8> {
    fn len_bytes(&self) -> usize {
        self.len()
    }
    fn copy_to_host(&self, dst: &mut [u8]) {
        dst.copy_from_slice(self);
    }
    fn as_host_bytes(&self) -> Option<&[u8]> {
        Some(self)
    }
}

impl CopyFromHost for Vec<u8> {
    fn len_bytes(&self) -> usize {
        self.len()
    }
    fn copy_from_host(&mut self, src: &[u8]) {
        self.copy_from_slice(src);
    }
    fn as_host_bytes_mut(&mut self) -> Option<&mut [u8]> {
        Some(self)
    }
}

impl CopyToHost for AlignedBuf {
    fn len_bytes(&self) -> usize {
        self.len()
    }
    fn copy_to_host(&self, dst: &mut [u8]) {
        dst.copy_from_slice(self);
    }
    fn as_host_bytes(&self) -> Option<&[u8]> {
        Some(self)
    }
}

impl CopyFromHost for AlignedBuf {
    fn len_bytes(&self) -> usize {
        self.len()
    }
    fn copy_from_host(&mut self, src: &[u8]) {
        self.copy_from_slice(src);
    }
    fn as_host_bytes_mut(&mut self) -> Option<&mut [u8]> {
        Some(self)
    }
}

impl CopyToHost for &[u8] {
    fn len_bytes(&self) -> usize {
        <[u8]>::len(self)
    }
    fn copy_to_host(&self, dst: &mut [u8]) {
        dst.copy_from_slice(self);
    }
    fn as_host_bytes(&self) -> Option<&[u8]> {
        Some(self)
    }
}

impl CopyToHost for &mut [u8] {
    fn len_bytes(&self) -> usize {
        <[u8]>::len(self)
    }
    fn copy_to_host(&self, dst: &mut [u8]) {
        dst.copy_from_slice(self);
    }
    fn as_host_bytes(&self) -> Option<&[u8]> {
        Some(self)
    }
}

impl CopyFromHost for &mut [u8] {
    fn len_bytes(&self) -> usize {
        <[u8]>::len(self)
    }
    fn copy_from_host(&mut self, src: &[u8]) {
        self.copy_from_slice(src);
    }
    fn as_host_bytes_mut(&mut self) -> Option<&mut [u8]> {
        Some(self)
    }
}

/// Moves `Self` into an already-allocated destination, of another backend or of the same.
///
/// A crate implements it for its own layouts: a check that the two values agree on shape, then the move of their
/// buffers with [`transfer_buf_into`], or of what a backend holds through a hook of that backend.
pub trait TransferInto<Dst> {
    /// # Panics
    ///
    /// If the two values do not agree on shape.
    fn transfer_into(&self, dst: &mut Dst);
}

/// Moves `src`'s bytes into `dst`, which the caller has already allocated.
///
/// One copy whenever either side is host-visible, which covers host to host,
/// host to device and device to host. Only device to device stages, and a
/// device backend that can move directly should offer its own path.
///
/// # Panics
///
/// If the two buffers do not span the same number of bytes.
pub fn transfer_buf_into<S: CopyToHost + ?Sized, D: CopyFromHost + ?Sized>(src: &S, dst: &mut D) {
    let len: usize = src.len_bytes();
    assert_eq!(
        len,
        dst.len_bytes(),
        "transfer_buf_into: source is {} bytes, destination is {}",
        len,
        dst.len_bytes()
    );
    if let Some(bytes) = src.as_host_bytes() {
        dst.copy_from_host(bytes);
        return;
    }
    if let Some(bytes) = dst.as_host_bytes_mut() {
        src.copy_to_host(bytes);
        return;
    }
    let mut staging: Vec<u8> = vec![0u8; len];
    src.copy_to_host(&mut staging);
    dst.copy_from_host(&staging);
}

/// A backend that can exchange coefficient data with host [`AlignedBuf`] storage.
///
/// Bundles the two requirements of a host-staged transfer: buffers that can be
/// read out to and written from host bytes, and agreement on the coefficient
/// word, since the move is a byte copy and cannot re-decompose limbs.
pub trait HostStaged: Backend<ZnxWord = i64, OwnedBuf: CopyToHost + CopyFromHost> {}

impl<BE> HostStaged for BE where BE: Backend<ZnxWord = i64, OwnedBuf: CopyToHost + CopyFromHost> {}

// Select the forwarding method here. A cfg in impl_backend_from! would
// inspect the calling crate's features instead of poulpy-hal's.
#[cfg(feature = "capture")]
#[doc(hidden)]
#[macro_export]
macro_rules! __impl_encoded_from {
    ($from:ty) => {
        fn declare_encoded<Rg: $crate::layouts::Ring>(
            module: &$crate::layouts::Module<Self>,
            role: $crate::layouts::EncodedRole,
            base2k: usize,
            a: &mut $crate::layouts::VecZnxBackendMut<'_, Self, Rg>,
            col: usize,
        ) {
            <$from as $crate::layouts::Backend>::declare_encoded::<Rg>(module.reinterpret::<$from>(), role, base2k, a, col)
        }
    };
}

#[cfg(not(feature = "capture"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __impl_encoded_from {
    ($from:ty) => {};
}

/// Implement a backend marker by forwarding all storage- and handle-level
/// behavior to an existing backend.
///
/// This is useful for proof or delegating backends that want to remain a
/// distinct backend type while reusing the same owned buffer, borrowed views,
/// scalar types, and handle representation as a source backend.
#[macro_export]
macro_rules! impl_backend_from {
    (@executor $from:ty, $executor:ty) => { $executor };
    (@executor $from:ty) => { <$from as $crate::layouts::Backend>::TaskExecutor };
    ($be:ty, $from:ty $(, $executor:ty)?) => {
        // A delegating backend forwards all storage behavior verbatim, so every
        // container layout is shared with the source backend by construction.
        unsafe impl $crate::layouts::VecZnxDftLayoutCompatible<$from> for $be {}
        unsafe impl $crate::layouts::VecZnxDftLayoutCompatible<$be> for $from {}
        unsafe impl $crate::layouts::VecZnxBigLayoutCompatible<$from> for $be {}
        unsafe impl $crate::layouts::VecZnxBigLayoutCompatible<$be> for $from {}
        unsafe impl $crate::layouts::SvpPPolLayoutCompatible<$from> for $be {}
        unsafe impl $crate::layouts::SvpPPolLayoutCompatible<$be> for $from {}
        unsafe impl $crate::layouts::VmpPMatLayoutCompatible<$from> for $be {}
        unsafe impl $crate::layouts::VmpPMatLayoutCompatible<$be> for $from {}
        unsafe impl $crate::layouts::CnvPVecLayoutCompatible<$from> for $be {}
        unsafe impl $crate::layouts::CnvPVecLayoutCompatible<$be> for $from {}
        impl $crate::layouts::Backend for $be {
            $crate::impl_backend_from!(@storage $from $(, $executor)?);

            // A storage-only implementation can supply its own coefficient layout.
            // A full delegate must pass the source backend's entire allocation to its hooks.
            fn vec_znx_bytes_of(n: usize, cols: usize, size: usize) -> usize {
                <$from as $crate::layouts::Backend>::vec_znx_bytes_of(n, cols, size)
            }

            fn scalar_znx_bytes_of(n: usize, cols: usize) -> usize {
                <$from as $crate::layouts::Backend>::scalar_znx_bytes_of(n, cols)
            }

            fn mat_znx_bytes_of(n: usize, rows: usize, cols_in: usize, cols_out: usize, size: usize) -> usize {
                <$from as $crate::layouts::Backend>::mat_znx_bytes_of(n, rows, cols_in, cols_out, size)
            }

            $crate::__impl_encoded_from!($from);

            fn source(
                module: &$crate::layouts::Module<Self>,
                prng: $crate::prng::PRNGId,
                seed: [u8; 32],
            ) -> $crate::source::Source {
                <$from as $crate::layouts::Backend>::source(module.reinterpret::<$from>(), prng, seed)
            }
        }
    };
    (@storage $from:ty $(, $executor:ty)?) => {
        const MIN_DEGREE: usize = <$from as $crate::layouts::Backend>::MIN_DEGREE;
        const DFT_LIMBS_CONTIGUOUS: bool = <$from as $crate::layouts::Backend>::DFT_LIMBS_CONTIGUOUS;

        type TaskExecutor = $crate::impl_backend_from!(@executor $from $(, $executor)?);
        type ZnxWord = <$from as $crate::layouts::Backend>::ZnxWord;
        type BigWord = <$from as $crate::layouts::Backend>::BigWord;
        type DftWord = <$from as $crate::layouts::Backend>::DftWord;
        type OwnedBuf = <$from as $crate::layouts::Backend>::OwnedBuf;
        type BufRef<'a> = <$from as $crate::layouts::Backend>::BufRef<'a>;
        type BufMut<'a> = <$from as $crate::layouts::Backend>::BufMut<'a>;
        type Handle = <$from as $crate::layouts::Backend>::Handle;
        type Location = <$from as $crate::layouts::Backend>::Location;

        fn alloc_bytes(len: usize) -> Self::OwnedBuf {
            <$from as $crate::layouts::Backend>::alloc_bytes(len)
        }

        fn alloc_zeroed_bytes(len: usize) -> Self::OwnedBuf {
            <$from as $crate::layouts::Backend>::alloc_zeroed_bytes(len)
        }

        fn from_host_bytes(bytes: &[u8]) -> Self::OwnedBuf {
            <$from as $crate::layouts::Backend>::from_host_bytes(bytes)
        }

        fn to_host_bytes(buf: &Self::OwnedBuf) -> Vec<u8> {
            <$from as $crate::layouts::Backend>::to_host_bytes(buf)
        }

        fn copy_to_host(buf: &Self::OwnedBuf, dst: &mut [u8]) {
            <$from as $crate::layouts::Backend>::copy_to_host(buf, dst)
        }

        fn copy_from_host(buf: &mut Self::OwnedBuf, src: &[u8]) {
            <$from as $crate::layouts::Backend>::copy_from_host(buf, src)
        }

        fn copy_view_to_host(buf: &Self::BufRef<'_>, dst: &mut [u8]) {
            <$from as $crate::layouts::Backend>::copy_view_to_host(buf, dst)
        }

        fn copy_host_to_view(buf: &mut Self::BufMut<'_>, src: &[u8]) {
            <$from as $crate::layouts::Backend>::copy_host_to_view(buf, src)
        }

        fn wipe_view(buf: &mut Self::BufMut<'_>) {
            <$from as $crate::layouts::Backend>::wipe_view(buf)
        }

        fn len_bytes(buf: &Self::OwnedBuf) -> usize {
            <$from as $crate::layouts::Backend>::len_bytes(buf)
        }

        fn len_bytes_ref(buf: &Self::BufRef<'_>) -> usize {
            <$from as $crate::layouts::Backend>::len_bytes_ref(buf)
        }

        fn len_bytes_mut(buf: &Self::BufMut<'_>) -> usize {
            <$from as $crate::layouts::Backend>::len_bytes_mut(buf)
        }

        fn try_check_znx_column<W>(
            view: &Self::BufRef<'_>,
            shape: $crate::layouts::VecZnxShape,
            col: usize,
        ) -> ::core::result::Result<(), &'static str> {
            <$from as $crate::layouts::Backend>::try_check_znx_column::<W>(view, shape, col)
        }

        fn check_znx_column<W>(view: &Self::BufRef<'_>, shape: $crate::layouts::VecZnxShape, col: usize) {
            <$from as $crate::layouts::Backend>::check_znx_column::<W>(view, shape, col);
        }

        fn view(buf: &Self::OwnedBuf) -> Self::BufRef<'_> {
            <$from as $crate::layouts::Backend>::view(buf)
        }

        fn view_ref<'a, 'b>(buf: &'a Self::BufRef<'b>) -> Self::BufRef<'a>
        where
            Self: 'b,
        {
            <$from as $crate::layouts::Backend>::view_ref(buf)
        }

        fn view_ref_mut<'a, 'b>(buf: &'a Self::BufMut<'b>) -> Self::BufRef<'a>
        where
            Self: 'b,
        {
            <$from as $crate::layouts::Backend>::view_ref_mut(buf)
        }

        fn view_mut_ref<'a, 'b>(buf: &'a mut Self::BufMut<'b>) -> Self::BufMut<'a>
        where
            Self: 'b,
        {
            <$from as $crate::layouts::Backend>::view_mut_ref(buf)
        }

        fn view_mut(buf: &mut Self::OwnedBuf) -> Self::BufMut<'_> {
            <$from as $crate::layouts::Backend>::view_mut(buf)
        }

        fn region(buf: &Self::OwnedBuf, offset: usize, len: usize) -> Self::BufRef<'_> {
            <$from as $crate::layouts::Backend>::region(buf, offset, len)
        }

        fn region_mut(buf: &mut Self::OwnedBuf, offset: usize, len: usize) -> Self::BufMut<'_> {
            <$from as $crate::layouts::Backend>::region_mut(buf, offset, len)
        }

        fn region_ref<'a, 'b>(buf: &'a Self::BufRef<'b>, offset: usize, len: usize) -> Self::BufRef<'a>
        where
            Self: 'b,
        {
            <$from as $crate::layouts::Backend>::region_ref(buf, offset, len)
        }

        fn region_ref_mut<'a, 'b>(buf: &'a Self::BufMut<'b>, offset: usize, len: usize) -> Self::BufRef<'a>
        where
            Self: 'b,
        {
            <$from as $crate::layouts::Backend>::region_ref_mut(buf, offset, len)
        }

        fn region_mut_ref<'a, 'b>(buf: &'a mut Self::BufMut<'b>, offset: usize, len: usize) -> Self::BufMut<'a>
        where
            Self: 'b,
        {
            <$from as $crate::layouts::Backend>::region_mut_ref(buf, offset, len)
        }

        unsafe fn destroy(handle: std::ptr::NonNull<Self::Handle>) {
            // SAFETY: the handle is one of `$from`, under the contract of this method.
            unsafe { <$from as $crate::layouts::Backend>::destroy(handle) }
        }

        // Sizing must be forwarded explicitly: these are defaulted trait
        // methods, so without forwarding the delegate would silently get
        // the word-derived defaults instead of the source backend's
        // overrides (e.g. a backend's packed `vmp_pmat_bytes_of`), breaking
        // the layout compatibility asserted by the markers below.
        const SCRATCH_ALIGN: usize = <$from as $crate::layouts::Backend>::SCRATCH_ALIGN;

        fn vec_znx_dft_bytes_of(n: usize, cols: usize, size: usize) -> usize {
            <$from as $crate::layouts::Backend>::vec_znx_dft_bytes_of(n, cols, size)
        }

        fn vec_znx_big_bytes_of(n: usize, cols: usize, size: usize) -> usize {
            <$from as $crate::layouts::Backend>::vec_znx_big_bytes_of(n, cols, size)
        }

        fn svp_ppol_bytes_of(n: usize, cols: usize, hint: $crate::layouts::PrepareHint) -> usize {
            <$from as $crate::layouts::Backend>::svp_ppol_bytes_of(n, cols, hint)
        }

        fn vmp_pmat_bytes_of(
            n: usize,
            rows: usize,
            cols_in: usize,
            cols_out: usize,
            size: usize,
            hint: $crate::layouts::PrepareHint,
        ) -> usize {
            <$from as $crate::layouts::Backend>::vmp_pmat_bytes_of(n, rows, cols_in, cols_out, size, hint)
        }

        fn cnv_pvec_left_bytes_of(n: usize, cols: usize, size: usize, hint: $crate::layouts::PrepareHint) -> usize {
            <$from as $crate::layouts::Backend>::cnv_pvec_left_bytes_of(n, cols, size, hint)
        }

        fn cnv_pvec_right_bytes_of(n: usize, cols: usize, size: usize, hint: $crate::layouts::PrepareHint) -> usize {
            <$from as $crate::layouts::Backend>::cnv_pvec_right_bytes_of(n, cols, size, hint)
        }
    };
}

/// The byte length of an owned allocation of `len` bytes: `len` rounded up to
/// the [`DEFAULTALIGN`](crate::DEFAULTALIGN) padding of
/// [`alloc_aligned`](crate::alloc_aligned), what a layout's `from_bytes`
/// compares its buffer against.
pub fn padded_bytes(len: usize) -> usize {
    len.next_multiple_of(crate::DEFAULTALIGN)
}

#[cfg(test)]
mod host_transfer_tests {
    use super::*;

    /// A layout whose `bytes_of` is not a multiple of the padding accepts a
    /// buffer of exactly that many bytes: it is padded on the way in.
    #[test]
    fn layout_from_bytes_accepts_an_unpadded_byte_count() {
        let bytes = VecZnx::<AlignedBuf, i64>::bytes_of(4, 1, 1);
        assert_eq!(bytes, 32);
        let v = VecZnx::<AlignedBuf, i64>::from_bytes(4, 1, 1, vec![0u8; bytes]);
        assert_eq!((v.n(), v.data().len()), (4, padded_bytes(bytes)));
    }

    /// `from_bytes` always copies into aligned storage, padding the length up
    /// to the allocation granularity and zeroing the tail.
    #[test]
    fn from_bytes_pads_and_zeroes() {
        let input = vec![1u8; 100];
        let buf = <HostBytesBackend as Backend>::from_bytes(input.clone());
        assert_eq!(buf.len(), 128, "input is copied into a padded buffer");
        assert!(buf[..100] == input[..], "input bytes not preserved");
        assert!(buf[100..].iter().all(|&b| b == 0), "padding tail not zero");
    }

    /// `from_host_bytes` always copies, so an unaligned length is padded and
    /// the tail zeroed; the view-based copies round trip over the padded
    /// buffer and leave the tail zero as well.
    #[test]
    fn from_host_bytes_unaligned_length_pads_and_zeroes() {
        let src = [7u8; 100];
        let buf = <HostBytesBackend as Backend>::from_host_bytes(&src);
        assert_eq!(buf.len(), 128);
        assert!(buf[..100] == src[..], "input bytes not preserved");
        assert!(buf[100..].iter().all(|&b| b == 0), "padding tail not zero");

        let mut owned = <HostBytesBackend as Backend>::alloc_bytes(100);
        let src2 = [9u8; 100];
        <HostBytesBackend as Backend>::copy_host_to_view(&mut <HostBytesBackend as Backend>::view_mut(&mut owned), &src2);
        let mut dst = vec![0u8; 100];
        <HostBytesBackend as Backend>::copy_view_to_host(&<HostBytesBackend as Backend>::view(&owned), &mut dst);
        assert!(dst == src2, "copy_host_to_view/copy_view_to_host round trip");

        let mut all = vec![0xffu8; 128];
        <HostBytesBackend as Backend>::copy_to_host(&owned, &mut all);
        assert!(all[..100] == src2[..], "round trip bytes differ");
        assert!(all[100..].iter().all(|&b| b == 0), "tail not zero after copy_host_to_view");
    }

    /// `transfer_buf_into` writes into a destination the caller already owns, so a
    /// loop can hoist the allocation out.
    #[test]
    fn transfer_buf_into_reuses_destination() {
        let len = 256usize;
        let mut a = <HostBytesBackend as Backend>::alloc_bytes(len);
        let mut b = <HostBytesBackend as Backend>::alloc_bytes(len);
        a.iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x = (i as u8).wrapping_mul(17).wrapping_add(3));
        b.iter_mut().enumerate().for_each(|(i, x)| *x = (i as u8).wrapping_mul(31));
        let mut dst = <HostBytesBackend as Backend>::alloc_bytes(len);

        transfer_buf_into(&a, &mut dst);
        assert!(dst == a, "destination does not hold the source");

        // Same destination, different source: no bytes of `a` survive.
        transfer_buf_into(&b, &mut dst);
        assert!(dst == b, "destination does not hold the new source");
        assert_ne!(dst, a);
    }

    /// The size check lives in the shared move, so no implementor can skip it.
    #[test]
    fn transfer_buf_into_rejects_size_mismatch() {
        let src = <HostBytesBackend as Backend>::alloc_bytes(256);
        let mut dst = <HostBytesBackend as Backend>::alloc_bytes(128);
        dst.fill(0x5a);
        let before = dst.clone();
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| transfer_buf_into(&src, &mut dst)))
            .expect_err("a size mismatch was accepted");
        let message = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| err.downcast_ref::<&str>().copied())
            .unwrap_or_default();
        assert!(
            message.contains("transfer_buf_into: source is 256 bytes, destination is 128"),
            "rejection does not name the size mismatch"
        );
        assert!(dst == before, "a refused transfer wrote into the destination");
    }
}
