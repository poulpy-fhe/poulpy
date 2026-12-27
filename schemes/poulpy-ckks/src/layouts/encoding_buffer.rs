//! Backend-resident scalar workspace for CKKS encoding transforms.
//!
//! The buffer carries a scalar count and opaque backend storage. It is
//! deliberately not a Rust slice: a device backend can keep the values in
//! device memory and run its FFT, slot permutation, and plaintext codec there.

use std::marker::PhantomData;

use anyhow::{Result, ensure};
use bytemuck::Pod;
use poulpy_hal::layouts::{Backend, Data, HostDataMut, HostDataRef, Ring};

/// Shape information shared by owned and borrowed encoding buffers.
pub trait CKKSEncodingBufferInfos {
    /// Number of scalar values in the buffer.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A one-dimensional array of CKKS encoding scalars in backend storage.
///
/// Slot values use planar layout `[re_0, ..., re_{m-1}, im_0, ..., im_{m-1}]`.
/// After the slot-to-coefficient transform, a standard ring uses all `2m`
/// entries as coefficients. An invariant ring uses the first `m` entries for
/// its independent coefficients and the second half as transform workspace.
#[repr(C)]
pub struct CKKSEncodingBuffer<D: Data, F> {
    /// Opaque host- or device-resident bytes.
    pub data: D,
    pub(crate) workspace: Option<D>,
    len: usize,
    _scalar: PhantomData<F>,
    // Reused by direct slot encodes. Disposable staging buffers opt out.
    saved: Option<Vec<u8>>,
}

impl<D: Data, F> CKKSEncodingBuffer<D, F> {
    pub fn from_data(data: D, len: usize) -> Self {
        Self {
            data,
            workspace: None,
            len,
            _scalar: PhantomData,
            saved: Some(Vec::new()),
        }
    }

    /// Auxiliary storage supplied by the caller's arena, disjoint from the scalar values.
    pub fn workspace(&self) -> Option<&D> {
        self.workspace.as_ref()
    }

    pub fn bytes_of(len: usize) -> usize {
        len.checked_mul(std::mem::size_of::<F>())
            .expect("CKKS encoding buffer size overflow")
    }
}

impl<D: Data, F> CKKSEncodingBufferInfos for CKKSEncodingBuffer<D, F> {
    fn len(&self) -> usize {
        self.len
    }
}

impl<D: HostDataRef, F: Pod> CKKSEncodingBuffer<D, F> {
    /// Host view used by host backend implementations.
    pub fn as_slice(&self) -> &[F] {
        let values: &[F] = bytemuck::cast_slice(self.data.as_ref());
        assert!(values.len() >= self.len, "encoding buffer shorter than its length");
        &values[..self.len]
    }
}

impl<D: HostDataMut, F: Pod> CKKSEncodingBuffer<D, F> {
    /// Mutable host view used by host backend implementations.
    pub fn as_mut_slice(&mut self) -> &mut [F] {
        let values: &mut [F] = bytemuck::cast_slice_mut(self.data.as_mut());
        assert!(values.len() >= self.len, "encoding buffer shorter than its length");
        &mut values[..self.len]
    }
}

impl<D: Data, F: Pod> CKKSEncodingBuffer<D, F> {
    /// Uploads a host scalar array into a backend-owned encoding buffer.
    pub fn from_host<BE: Backend<OwnedBuf = D>>(values: &[F]) -> Self {
        Self::from_data(BE::from_host_bytes(bytemuck::cast_slice(values)), values.len())
    }

    /// Downloads a backend-owned encoding buffer into host scalars.
    pub fn to_host<BE: Backend<OwnedBuf = D>>(&self) -> Vec<F> {
        let mut values = vec![F::zeroed(); self.len];
        BE::copy_to_host(&self.data, bytemuck::cast_slice_mut(&mut values));
        values
    }

    /// Replaces the values without reallocating the backend buffer.
    pub fn copy_from_host<BE: Backend<OwnedBuf = D>>(&mut self, values: &[F]) {
        assert_eq!(values.len(), self.len);
        BE::copy_from_host(&mut self.data, bytemuck::cast_slice(values));
    }
}

/// Coefficients a transformed `len`-scalar slot buffer holds: `len` on the standard ring, `len / 2` on the invariant ring.
pub(crate) fn slot_coeff_count<Rg: Ring>(len: usize) -> usize {
    len / crate::slots_of_degree::<Rg>(2)
}

pub type CKKSEncodingBufferBackendRef<'a, BE, F> = CKKSEncodingBuffer<<BE as Backend>::BufRef<'a>, F>;
pub type CKKSEncodingBufferBackendMut<'a, BE, F> = CKKSEncodingBuffer<<BE as Backend>::BufMut<'a>, F>;

/// Mutable encoding-buffer view carved from a backend scratch arena.
pub struct CKKSEncodingBufferViewMut<'a, BE: Backend + 'a, F> {
    inner: CKKSEncodingBufferBackendMut<'a, BE, F>,
}

impl<'a, BE: Backend + 'a, F> CKKSEncodingBufferViewMut<'a, BE, F> {
    pub(crate) fn from_inner(inner: CKKSEncodingBufferBackendMut<'a, BE, F>) -> Self {
        Self { inner }
    }

    /// The slot values were staged for this call and have no lifetime after it.
    pub(crate) fn disposable(&mut self) {
        self.inner.saved = None;
    }

    pub(crate) fn with_workspace(mut self, work: Option<BE::BufMut<'a>>) -> Self {
        self.inner.workspace = work;
        self
    }

    pub fn into_inner(self) -> CKKSEncodingBufferBackendMut<'a, BE, F> {
        self.inner
    }
}

impl<BE: Backend, F> CKKSEncodingBufferInfos for CKKSEncodingBufferViewMut<'_, BE, F> {
    fn len(&self) -> usize {
        self.inner.len
    }
}

/// Converts owned or borrowed encoding storage to a shared backend-native view.
pub trait CKKSEncodingBufferToBackendRef<BE: Backend, F>: CKKSEncodingBufferInfos {
    fn to_backend_ref(&self) -> CKKSEncodingBufferBackendRef<'_, BE, F>;
}

/// Converts owned or scratch-borrowed encoding storage to a mutable backend-native view.
pub trait CKKSEncodingBufferToBackendMut<BE: Backend, F>: CKKSEncodingBufferToBackendRef<BE, F> {
    fn to_backend_mut(&mut self) -> CKKSEncodingBufferBackendMut<'_, BE, F>;

    /// Take and return the reusable rollback storage for a fallible slot transform.
    /// A disposable staging view needs no rollback. Custom buffers can retain the
    /// storage across calls by implementing both methods.
    #[doc(hidden)]
    fn take_saved_slots(&mut self) -> Option<Vec<u8>> {
        Some(Vec::new())
    }

    #[doc(hidden)]
    fn put_saved_slots(&mut self, _saved: Vec<u8>) {}
}

impl<BE: Backend, F> CKKSEncodingBufferToBackendRef<BE, F> for CKKSEncodingBuffer<BE::OwnedBuf, F> {
    fn to_backend_ref(&self) -> CKKSEncodingBufferBackendRef<'_, BE, F> {
        CKKSEncodingBuffer {
            workspace: self.workspace.as_ref().map(BE::view),
            ..CKKSEncodingBuffer::from_data(BE::view(&self.data), self.len)
        }
    }
}

impl<BE: Backend, F> CKKSEncodingBufferToBackendMut<BE, F> for CKKSEncodingBuffer<BE::OwnedBuf, F> {
    fn to_backend_mut(&mut self) -> CKKSEncodingBufferBackendMut<'_, BE, F> {
        CKKSEncodingBuffer {
            workspace: self.workspace.as_mut().map(BE::view_mut),
            ..CKKSEncodingBuffer::from_data(BE::view_mut(&mut self.data), self.len)
        }
    }

    fn take_saved_slots(&mut self) -> Option<Vec<u8>> {
        self.saved.as_mut().map(std::mem::take)
    }

    fn put_saved_slots(&mut self, saved: Vec<u8>) {
        self.saved = Some(saved);
    }
}

impl<BE: Backend, F> CKKSEncodingBufferToBackendRef<BE, F> for CKKSEncodingBufferViewMut<'_, BE, F> {
    fn to_backend_ref(&self) -> CKKSEncodingBufferBackendRef<'_, BE, F> {
        CKKSEncodingBuffer {
            workspace: self.inner.workspace.as_ref().map(BE::view_ref_mut),
            ..CKKSEncodingBuffer::from_data(BE::view_ref_mut(&self.inner.data), self.inner.len)
        }
    }
}

impl<BE: Backend, F> CKKSEncodingBufferToBackendMut<BE, F> for CKKSEncodingBufferViewMut<'_, BE, F> {
    fn to_backend_mut(&mut self) -> CKKSEncodingBufferBackendMut<'_, BE, F> {
        CKKSEncodingBuffer {
            workspace: self.inner.workspace.as_mut().map(BE::view_mut_ref),
            ..CKKSEncodingBuffer::from_data(BE::view_mut_ref(&mut self.inner.data), self.inner.len)
        }
    }

    fn take_saved_slots(&mut self) -> Option<Vec<u8>> {
        self.inner.saved.as_mut().map(std::mem::take)
    }

    fn put_saved_slots(&mut self, saved: Vec<u8>) {
        self.inner.saved = Some(saved);
    }
}

/// Explicit host-to-backend transfer into an owned or arena-borrowed encoding
/// buffer.
pub(crate) fn copy_host_into_encoding_buffer<BE, F, C>(dst: &mut C, values: &[F]) -> Result<()>
where
    BE: Backend,
    F: Pod,
    C: CKKSEncodingBufferToBackendMut<BE, F>,
{
    ensure!(dst.len() == values.len(), "encoding buffer length does not match host input");
    let mut dst = dst.to_backend_mut();
    BE::copy_host_to_view(&mut dst.data, bytemuck::cast_slice(values));
    Ok(())
}

/// Host values on their way to or from an encoding buffer, which they cross in one copy. They can be private, as the
/// SHIP selectors are, so they are erased when dropped.
pub(super) struct HostStage<F: Pod>(pub(super) Vec<F>);

impl<F: Pod> Drop for HostStage<F> {
    fn drop(&mut self) {
        poulpy_hal::wipe_bytes(bytemuck::cast_slice_mut(&mut self.0));
    }
}

impl<F: Pod> HostStage<F> {
    fn download<BE: Backend>(src: &CKKSEncodingBufferBackendRef<'_, BE, F>, len: usize) -> Self {
        let mut values = Self(vec![F::zeroed(); len]);
        let bytes = CKKSEncodingBuffer::<BE::BufRef<'_>, F>::bytes_of(len);
        BE::copy_view_to_host(&BE::region_ref(&src.data, 0, bytes), bytemuck::cast_slice_mut(&mut values.0));
        values
    }

    fn upload<BE: Backend>(&self, dst: &mut CKKSEncodingBufferBackendMut<'_, BE, F>) {
        let bytes = CKKSEncodingBuffer::<BE::BufMut<'_>, F>::bytes_of(self.0.len());
        let mut region = BE::region_mut_ref(&mut dst.data, 0, bytes);
        BE::copy_host_to_view(&mut region, bytemuck::cast_slice(&self.0));
    }
}

/// Uploads `value(i)` to every index `i` of `dst`.
pub(crate) fn upload_into_encoding_buffer<BE, F, C>(dst: &mut C, value: impl FnMut(usize) -> F)
where
    BE: Backend,
    F: Pod,
    C: CKKSEncodingBufferToBackendMut<BE, F>,
{
    let mut values = HostStage(Vec::with_capacity(dst.len()));
    values.0.extend((0..dst.len()).map(value));
    values.upload::<BE>(&mut dst.to_backend_mut());
}

/// Downloads every index `i` of `src` to `sink(i, value)`.
pub(crate) fn download_from_encoding_buffer<BE, F, C>(src: &C, mut sink: impl FnMut(usize, F))
where
    BE: Backend,
    F: Pod,
    C: CKKSEncodingBufferToBackendRef<BE, F>,
{
    let values = HostStage::download::<BE>(&src.to_backend_ref(), src.len());
    for (i, &v) in values.0.iter().enumerate() {
        sink(i, v);
    }
}

/// Maps `src` into the prefix of `dst` on the host. A refused value stops the map before any write.
pub(crate) fn map_encoding_buffer_host<BE, F, S, D>(src: &S, dst: &mut D, mut f: impl FnMut(F) -> Option<F>) -> Option<()>
where
    BE: Backend,
    F: Pod,
    S: CKKSEncodingBufferToBackendRef<BE, F>,
    D: CKKSEncodingBufferToBackendMut<BE, F>,
{
    let count = src.len();
    assert!(count <= dst.len(), "map past an encoding buffer");
    let mut values = HostStage::download::<BE>(&src.to_backend_ref(), count);
    for v in &mut values.0 {
        *v = f(*v)?;
    }
    values.upload::<BE>(&mut dst.to_backend_mut());
    Some(())
}

/// The first `len` scalars of `buf`.
pub(crate) fn encoding_buffer_prefix<'a, BE: Backend + 'a, F>(
    buf: &'a mut CKKSEncodingBufferBackendMut<'_, BE, F>,
    len: usize,
) -> CKKSEncodingBufferViewMut<'a, BE, F> {
    let bytes = CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(len);
    CKKSEncodingBufferViewMut::from_inner(CKKSEncodingBuffer::from_data(
        BE::region_mut_ref(&mut buf.data, 0, bytes),
        len,
    ))
    .with_workspace(buf.workspace.as_mut().map(BE::view_mut_ref))
}

/// Explicit backend-to-host transfer from an owned or arena-borrowed encoding
/// buffer.
pub(crate) fn copy_encoding_buffer_into_host<BE, F, C>(src: &C, values: &mut [F]) -> Result<()>
where
    BE: Backend,
    F: Pod,
    C: CKKSEncodingBufferToBackendRef<BE, F>,
{
    ensure!(src.len() == values.len(), "encoding buffer length does not match host output");
    let src = src.to_backend_ref();
    BE::copy_view_to_host(&src.data, bytemuck::cast_slice_mut(values));
    Ok(())
}

/// Explicitly uploads separate real and imaginary host slices into the planar
/// backend layout `[re | im]`.
pub(crate) fn copy_reim_host_into_encoding_buffer<BE, F, C>(dst: &mut C, re: &[F], im: &[F]) -> Result<()>
where
    BE: Backend,
    F: Pod,
    C: CKKSEncodingBufferToBackendMut<BE, F>,
{
    ensure!(re.len() == im.len(), "real and imaginary slot counts differ");
    let len = re
        .len()
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("CKKS slot count overflows usize"))?;
    ensure!(dst.len() == len, "encoding buffer must contain twice the slot count");
    let half_bytes = CKKSEncodingBuffer::<BE::BufMut<'_>, F>::bytes_of(re.len());
    let mut dst = dst.to_backend_mut();
    {
        let mut re_dst = BE::region_mut_ref(&mut dst.data, 0, half_bytes);
        BE::copy_host_to_view(&mut re_dst, bytemuck::cast_slice(re));
    }
    {
        let mut im_dst = BE::region_mut_ref(&mut dst.data, half_bytes, half_bytes);
        BE::copy_host_to_view(&mut im_dst, bytemuck::cast_slice(im));
    }
    Ok(())
}

/// Explicitly downloads planar backend slots `[re | im]` into separate host
/// slices.
pub(crate) fn copy_encoding_buffer_into_reim_host<BE, F, C>(src: &C, re: &mut [F], im: &mut [F]) -> Result<()>
where
    BE: Backend,
    F: Pod,
    C: CKKSEncodingBufferToBackendRef<BE, F>,
{
    ensure!(re.len() == im.len(), "real and imaginary slot counts differ");
    let len = re
        .len()
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("CKKS slot count overflows usize"))?;
    ensure!(src.len() == len, "encoding buffer must contain twice the slot count");
    let half_bytes = CKKSEncodingBuffer::<BE::BufRef<'_>, F>::bytes_of(re.len());
    let src = src.to_backend_ref();
    let re_src = BE::region_ref(&src.data, 0, half_bytes);
    BE::copy_view_to_host(&re_src, bytemuck::cast_slice_mut(re));
    let im_src = BE::region_ref(&src.data, half_bytes, half_bytes);
    BE::copy_view_to_host(&im_src, bytemuck::cast_slice_mut(im));
    Ok(())
}
