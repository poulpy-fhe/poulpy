use std::{
    fmt,
    hash::{DefaultHasher, Hasher},
    marker::PhantomData,
};

use crate::AlignedBuf;
use crate::layouts::{
    Backend, Data, DataView, DataViewMut, DftWord, DigestU64, HostDataMut, HostDataRef, Ring, Standard, VecZnxBig, VecZnxInfos,
    VecZnxShape, ZnxInfos, ZnxView, ZnxViewMut, ZnxZero,
};

/// Polynomial vector in DFT (evaluation) domain.
///
/// `VecZnxDft` has the same structural shape as [`VecZnx`](crate::layouts::VecZnx)
/// but stores coefficients as [`DftWord`] values in the frequency domain
/// rather than [`ZnxWord`](crate::layouts::ZnxWord) values in the coefficient
/// domain.
///
/// The word type `W` names the byte-layout convention of the buffer (see
/// [`DftWord`]); the backend `B` pins which implementation produced it.
/// Containers of different backends are distinct types even when their words
/// match — cross-backend movement is explicit, via the zero-copy re-tag
/// guarded by the layout-compatibility markers or via a transfer/re-prepare.
///
/// Multiplication and scalar-vector/vector-matrix products are performed
/// in this representation to exploit FFT-based convolution. Use
/// [`VecZnxDftApply`](crate::api::VecZnxDftApply) /
/// [`VecZnxIdftApply`](crate::api::VecZnxIdftApply) to convert
/// between coefficient and DFT domains.
///
/// See [layouts](crate::layouts#value-model) for how this fits the container
/// value model; its contracts are stated through `idft` (see the
/// [`api`](crate::api#exactness) module doc).
#[repr(C)]
pub struct VecZnxDft<D: Data, W: DftWord, B: Backend<DftWord = W>, Rg: Ring = Standard> {
    pub data: D,
    shape: VecZnxShape,
    pub _phantom: PhantomData<(W, B, Rg)>,
}

// Equality (and hashing, where provided) is defined directly on the
// representation: same shape, same buffer bytes. No `W`/`B` value is ever
// compared, so no bound on them is needed — in particular `Eq` holds even
// for non-`Eq` words like `f64` (byte equality is a total equivalence).
impl<D: Data, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> PartialEq for VecZnxDft<D, W, B, Rg> {
    fn eq(&self, other: &Self) -> bool {
        crate::layouts::assert_dense(self, "VecZnxDft::eq");
        crate::layouts::assert_dense(other, "VecZnxDft::eq");
        self.shape == other.shape && self.data == other.data
    }
}

impl<D: Data, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> Eq for VecZnxDft<D, W, B, Rg> {}

/// The shape only: the representation is opaque.
impl<D: Data, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> std::fmt::Debug for VecZnxDft<D, W, B, Rg> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VecZnxDft").field("shape", &self.shape).finish()
    }
}

impl<D: HostDataRef, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> DigestU64 for VecZnxDft<D, W, B, Rg> {
    fn digest_u64(&self) -> u64 {
        crate::layouts::assert_dense(self, "VecZnxDft::digest_u64");
        let mut h: DefaultHasher = DefaultHasher::new();
        h.write(self.data.as_ref());
        h.write_usize(self.n());
        h.write_usize(self.cols());
        h.write_usize(self.size());
        h.finish()
    }
}

impl<D: HostDataRef, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> ZnxView for VecZnxDft<D, W, B, Rg> {
    type Scalar = W;
}

impl<D: Data, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> VecZnxDft<D, W, B, Rg> {
    pub fn n(&self) -> usize {
        self.shape.n()
    }

    pub fn cols(&self) -> usize {
        self.shape.cols()
    }

    pub fn size(&self) -> usize {
        self.shape.size()
    }

    /// Reinterprets this DFT vector as a [`VecZnxBig`], consuming `self`.
    ///
    /// This is a zero-copy conversion that changes only the type tag; the
    /// underlying data buffer is moved as-is. The backend `B` declares both
    /// words, which guarantees the buffer is large enough for the big-domain
    /// interpretation.
    pub fn into_big(self) -> VecZnxBig<D, B::BigWord, B, Rg> {
        crate::layouts::assert_dense(&self, "VecZnxDft::into_big");
        let shape = self.shape;
        assert!(
            B::vec_znx_big_bytes_of(shape.n(), shape.cols(), shape.size())
                <= B::vec_znx_dft_bytes_of(shape.n(), shape.cols(), shape.size()),
            "into_big: big-domain buffer would exceed the DFT-domain allocation"
        );
        VecZnxBig::<D, B::BigWord, B, Rg>::from_shape(self.data, shape)
    }
}

impl<D: Data, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> ZnxInfos for VecZnxDft<D, W, B, Rg> {
    fn n(&self) -> usize {
        self.shape.n()
    }

    fn size(&self) -> usize {
        self.shape.size()
    }

    fn poly_count(&self) -> usize {
        crate::layouts::checked_product(&[self.cols(), self.size()], "polynomial count")
    }
}

impl<D: Data, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> VecZnxInfos for VecZnxDft<D, W, B, Rg> {
    fn cols(&self) -> usize {
        self.shape.cols()
    }
    fn n_full(&self) -> usize {
        self.shape.n_full()
    }
    fn coeff_offset(&self) -> usize {
        self.shape.coeff_offset()
    }
    fn limb_offset(&self) -> usize {
        self.shape.limb_offset()
    }
    fn limb_step(&self) -> usize {
        self.shape.limb_step()
    }
}

impl<D: Data, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> DataView for VecZnxDft<D, W, B, Rg> {
    type D = D;
    fn data(&self) -> &Self::D {
        &self.data
    }
}

impl<D: Data, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> DataViewMut for VecZnxDft<D, W, B, Rg> {
    fn data_mut(&mut self) -> &mut Self::D {
        &mut self.data
    }
}

impl<D: Data, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> VecZnxDft<D, W, B, Rg> {
    pub fn shape(&self) -> VecZnxShape {
        self.shape
    }

    /// Whether the backend's physical representation can be viewed as `W`
    /// elements. Packed backends may use `W` only as an identity marker.
    fn has_element_view(&self) -> bool {
        let element_bytes = crate::layouts::element_view_span(self)
            .checked_mul(size_of::<W>())
            .expect("VecZnxDft element-view byte size overflows usize");
        element_bytes == B::vec_znx_dft_bytes_of(self.n(), self.cols(), self.size())
    }
}

impl<B: Backend, Rg: Ring> VecZnxDftBackendMut<'_, B, Rg> {
    /// Reborrows this buffer as a mutable view with a temporary compute size.
    ///
    /// The returned view addresses the same allocation, but HAL
    /// kernels see `size` as the active limb count. Dropping the view leaves
    /// `self`'s metadata unchanged.
    /// Narrowing requires [`Backend::DFT_LIMBS_CONTIGUOUS`].
    ///
    /// # Panics
    ///
    /// Panics if `size > self.size()`, or if narrowing a layout that does not
    /// declare contiguous DFT limbs.
    pub fn with_size_mut(&mut self, size: usize) -> VecZnxDftBackendMut<'_, B, Rg> {
        self.with_limb_range_mut(0, size)
    }

    /// Reborrows a contiguous range of DFT limbs as a mutable vector.
    ///
    /// The returned view contains limbs `start..end` for every column and
    /// renumbers `start` as limb zero. Dropping it leaves `self` unchanged.
    /// Partial ranges require [`Backend::DFT_LIMBS_CONTIGUOUS`]: each limb must
    /// occupy one contiguous block containing every column. The full range
    /// reborrows the buffer unchanged and supports every backend layout.
    ///
    /// # Panics
    ///
    /// Panics unless `start <= end <= self.size()`, or if a partial range is
    /// requested from a layout that does not declare contiguous DFT limbs.
    pub fn with_limb_range_mut(&mut self, start: usize, end: usize) -> VecZnxDftBackendMut<'_, B, Rg> {
        crate::layouts::assert_dense(self, "VecZnxDft::with_limb_range_mut");
        assert!(start <= end, "DFT limb range start ({start}) exceeds end ({end})");
        assert!(
            end <= self.size(),
            "DFT limb range end ({end}) exceeds size ({})",
            self.size()
        );

        let n = self.n();
        let cols = self.cols();
        if start == 0 && end == self.size() {
            return vec_znx_dft_backend_mut_from_mut(self);
        }
        assert!(
            B::DFT_LIMBS_CONTIGUOUS,
            "VecZnxDft::with_limb_range_mut: partial ranges require contiguous DFT limbs"
        );
        let offset = B::vec_znx_dft_bytes_of(n, cols, start);
        let len = B::vec_znx_dft_bytes_of(n, cols, end - start);
        VecZnxDft {
            data: B::region_mut_ref(&mut self.data, offset, len),
            shape: VecZnxShape::new(n, cols, end - start),
            _phantom: PhantomData,
        }
    }
}

impl<D: HostDataMut, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> ZnxZero for VecZnxDft<D, W, B, Rg> {
    fn zero(&mut self) {
        if self.has_element_view() {
            self.raw_mut().fill(W::zero());
            return;
        }

        let byte_len = B::vec_znx_dft_bytes_of(self.n(), self.cols(), self.size());
        let data = self.data.as_mut();
        assert!(
            byte_len <= data.len(),
            "VecZnxDft backend representation ({byte_len} bytes) exceeds the {}-byte buffer",
            data.len()
        );
        data[..byte_len].fill(0);
    }

    fn zero_at(&mut self, i: usize, j: usize) {
        assert!(
            B::DFT_LIMBS_CONTIGUOUS,
            "VecZnxDft::zero_at: indexed zeroing requires contiguous DFT limbs and columns"
        );
        if self.has_element_view() {
            self.at_mut(i, j).fill(W::zero());
            return;
        }

        assert!(i < self.cols(), "cols: {} >= self.cols(): {}", i, self.cols());
        assert!(j < self.size(), "size: {} >= self.size(): {}", j, self.size());

        let block_bytes = B::vec_znx_dft_bytes_of(self.n(), 1, 1);
        let byte_len = crate::layouts::checked_product(&[block_bytes, self.cols(), self.size()], "VecZnxDft packed byte size");
        assert_eq!(
            byte_len,
            B::vec_znx_dft_bytes_of(self.n(), self.cols(), self.size()),
            "VecZnxDft backend representation is not block-linear"
        );

        let block = j
            .checked_mul(self.cols())
            .and_then(|x| x.checked_add(i))
            .expect("VecZnxDft packed block index overflows usize");
        let offset = block
            .checked_mul(block_bytes)
            .expect("VecZnxDft packed block offset overflows usize");
        let end = offset
            .checked_add(block_bytes)
            .expect("VecZnxDft packed block end overflows usize");
        let data = self.data.as_mut();
        assert!(
            end <= data.len(),
            "VecZnxDft packed block ({i}, {j}) exceeds the {}-byte buffer",
            data.len()
        );
        data[offset..end].fill(0);
    }
}

impl<B: Backend, Rg: Ring> VecZnxDft<B::OwnedBuf, B::DftWord, B, Rg> {
    /// Allocates a zero-initialized backend-owned `VecZnxDft`.
    pub fn alloc(n: usize, cols: usize, size: usize) -> VecZnxDftOwned<B, Rg> {
        let data: <B as Backend>::OwnedBuf = B::alloc_zeroed_bytes(B::vec_znx_dft_bytes_of(n, cols, size));
        VecZnxDft {
            data,
            shape: VecZnxShape::new(n, cols, size),
            _phantom: PhantomData,
        }
    }

    /// Uploads a host byte buffer into a backend-owned `VecZnxDft`.
    ///
    /// # Panics
    ///
    /// Panics if the buffer length does not equal `B::vec_znx_dft_bytes_of(n, cols, size)`;
    /// a `Vec<u8>` argument is first copied into storage padded to a 64-byte multiple, so
    /// its padded length is what is compared.
    pub fn from_bytes(n: usize, cols: usize, size: usize, bytes: impl Into<AlignedBuf>) -> VecZnxDftOwned<B, Rg> {
        let data: AlignedBuf = bytes.into();
        assert!(data.len() == crate::layouts::padded_bytes(B::vec_znx_dft_bytes_of(n, cols, size)));
        let data: <B as Backend>::OwnedBuf = B::from_host_bytes(&data);
        VecZnxDft {
            data,
            shape: VecZnxShape::new(n, cols, size),
            _phantom: PhantomData,
        }
    }
}

/// Owned `VecZnxDft` backed by a backend-owned buffer.
pub type VecZnxDftOwned<B, Rg = Standard> = VecZnxDft<<B as Backend>::OwnedBuf, <B as Backend>::DftWord, B, Rg>;
/// Shared backend-native borrow of a `VecZnxDft`.
pub type VecZnxDftBackendRef<'a, B, Rg = Standard> = VecZnxDft<<B as Backend>::BufRef<'a>, <B as Backend>::DftWord, B, Rg>;
/// Mutable backend-native borrow of a `VecZnxDft`.
pub type VecZnxDftBackendMut<'a, B, Rg = Standard> = VecZnxDft<<B as Backend>::BufMut<'a>, <B as Backend>::DftWord, B, Rg>;

/// Reborrow a mutable backend-native `VecZnxDft` view as a shared backend-native view.
pub fn vec_znx_dft_backend_ref_from_mut<'a, 'b, B: Backend + 'b, Rg: Ring>(
    vec: &'a VecZnxDftBackendMut<'b, B, Rg>,
) -> VecZnxDftBackendRef<'a, B, Rg> {
    VecZnxDft {
        data: B::view_ref_mut(&vec.data),
        shape: vec.shape,
        _phantom: PhantomData,
    }
}

pub fn vec_znx_dft_backend_mut_from_mut<'a, 'b, B: Backend + 'b, Rg: Ring>(
    vec: &'a mut VecZnxDftBackendMut<'b, B, Rg>,
) -> VecZnxDftBackendMut<'a, B, Rg> {
    VecZnxDft {
        data: B::view_mut_ref(&mut vec.data),
        shape: vec.shape,
        _phantom: PhantomData,
    }
}

impl<D: Data, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> VecZnxDft<D, W, B, Rg> {
    /// Constructs a `VecZnxDft` from raw parts without validation.
    pub fn from_data(data: D, n: usize, cols: usize, size: usize) -> Self {
        Self {
            data,
            shape: VecZnxShape::new(n, cols, size),
            _phantom: PhantomData,
        }
    }
}

impl<D: Data, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> VecZnxDft<D, W, B, Rg> {
    /// Wraps `data` with an explicit dense shape. Element access is
    /// bounds-checked against the buffer.
    ///
    /// # Panics
    ///
    /// Panics if `shape` is a window. The DFT representation is backend-owned
    /// and packed, so a coefficient or limb offset has no meaning in it:
    /// `zero` and the transform kernels size their work from the visible
    /// dimensions and would touch the wrong bytes. Window support on
    /// `VecZnxDft` arrives with its kernels in a later PR.
    pub fn from_shape(data: D, shape: VecZnxShape) -> Self {
        assert!(shape.is_dense(), "VecZnxDft::from_shape: windowed shapes are not supported");
        Self {
            data,
            shape,
            _phantom: PhantomData,
        }
    }

    /// Re-tags this container with a dense `shape`, keeping the buffer.
    ///
    /// # Panics
    ///
    /// Panics if `shape` is a window (see [`Self::from_shape`]).
    pub fn with_shape(self, shape: VecZnxShape) -> Self {
        assert!(shape.is_dense(), "VecZnxDft::with_shape: windowed shapes are not supported");
        Self {
            data: self.data,
            shape,
            _phantom: PhantomData,
        }
    }
}

/// Borrow a backend-owned `VecZnxDft` using the backend's native view type.
pub trait VecZnxDftToBackendRef<B: Backend, Rg: Ring = Standard> {
    fn to_backend_ref(&self) -> VecZnxDftBackendRef<'_, B, Rg>;
}

impl<B: Backend, Rg: Ring> VecZnxDftToBackendRef<B, Rg> for VecZnxDft<B::OwnedBuf, B::DftWord, B, Rg> {
    fn to_backend_ref(&self) -> VecZnxDftBackendRef<'_, B, Rg> {
        VecZnxDft {
            data: B::view(&self.data),
            shape: self.shape,
            _phantom: std::marker::PhantomData,
        }
    }
}

impl<B: Backend, Rg: Ring> VecZnxDftToBackendRef<B, Rg> for &VecZnxDft<B::BufRef<'_>, B::DftWord, B, Rg> {
    fn to_backend_ref(&self) -> VecZnxDftBackendRef<'_, B, Rg> {
        VecZnxDft {
            data: B::view_ref(&self.data),
            shape: self.shape,
            _phantom: std::marker::PhantomData,
        }
    }
}

/// Reborrow an already backend-borrowed `VecZnxDft` as a shared backend-native view.
pub trait VecZnxDftReborrowBackendRef<B: Backend, Rg: Ring = Standard> {
    fn reborrow_backend_ref(&self) -> VecZnxDftBackendRef<'_, B, Rg>;
}

impl<B: Backend, Rg: Ring> VecZnxDftReborrowBackendRef<B, Rg> for VecZnxDft<B::BufMut<'_>, B::DftWord, B, Rg> {
    fn reborrow_backend_ref(&self) -> VecZnxDftBackendRef<'_, B, Rg> {
        vec_znx_dft_backend_ref_from_mut::<B, Rg>(self)
    }
}

/// Mutably borrow a backend-owned `VecZnxDft` using the backend's native view type.
pub trait VecZnxDftToBackendMut<B: Backend, Rg: Ring = Standard> {
    fn to_backend_mut(&mut self) -> VecZnxDftBackendMut<'_, B, Rg>;
}

impl<B: Backend, Rg: Ring> VecZnxDftToBackendMut<B, Rg> for VecZnxDft<B::OwnedBuf, B::DftWord, B, Rg> {
    fn to_backend_mut(&mut self) -> VecZnxDftBackendMut<'_, B, Rg> {
        VecZnxDft {
            data: B::view_mut(&mut self.data),
            shape: self.shape,
            _phantom: std::marker::PhantomData,
        }
    }
}

impl<B: Backend, Rg: Ring> VecZnxDftToBackendMut<B, Rg> for &mut VecZnxDft<B::BufMut<'_>, B::DftWord, B, Rg> {
    fn to_backend_mut(&mut self) -> VecZnxDftBackendMut<'_, B, Rg> {
        vec_znx_dft_backend_mut_from_mut::<B, Rg>(self)
    }
}

/// Reborrow an already backend-borrowed `VecZnxDft` as a mutable backend-native view.
pub trait VecZnxDftReborrowBackendMut<B: Backend, Rg: Ring = Standard> {
    fn reborrow_backend_mut(&mut self) -> VecZnxDftBackendMut<'_, B, Rg>;
}

impl<B: Backend, Rg: Ring> VecZnxDftReborrowBackendMut<B, Rg> for VecZnxDft<B::BufMut<'_>, B::DftWord, B, Rg> {
    fn reborrow_backend_mut(&mut self) -> VecZnxDftBackendMut<'_, B, Rg> {
        vec_znx_dft_backend_mut_from_mut::<B, Rg>(self)
    }
}

impl<D: HostDataRef, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> fmt::Display for VecZnxDft<D, W, B, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "VecZnxDft(n={}, cols={}, size={})", self.n(), self.cols(), self.size())?;

        if !self.has_element_view() {
            return writeln!(
                f,
                "  <backend-packed representation: {} bytes>",
                B::vec_znx_dft_bytes_of(self.n(), self.cols(), self.size())
            );
        }

        for col in 0..self.cols() {
            writeln!(f, "Column {col}:")?;
            for size in 0..self.size() {
                let coeffs = self.at(col, size);
                write!(f, "  Size {size}: [")?;

                let max_show = 100;
                let show_count = coeffs.len().min(max_show);

                for (i, &coeff) in coeffs.iter().take(show_count).enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{coeff}")?;
                }

                if coeffs.len() > max_show {
                    write!(f, ", ... ({} more)", coeffs.len() - max_show)?;
                }

                writeln!(f, "]")?;
            }
        }
        Ok(())
    }
}

impl<D: Data, W: DftWord, B: Backend<DftWord = W>, Rg: Ring> VecZnxDft<D, W, B, Rg> {
    /// Zero-copy re-tag of this container to a layout-compatible backend `B2`.
    ///
    /// The buffer moves as-is; only the type tag changes. Requires the
    /// [`VecZnxDftLayoutCompatible`](crate::layouts::VecZnxDftLayoutCompatible) marker declared by the backend
    /// pair. `D` is kept, so for further backend-native use `B2`'s buffer
    /// types must match `D` (true for every backend in the workspace).
    pub fn into_backend<B2>(self) -> VecZnxDft<D, W, B2, Rg>
    where
        B2: Backend<DftWord = W>,
        B: crate::layouts::VecZnxDftLayoutCompatible<B2>,
    {
        crate::layouts::assert_dense(&self, "VecZnxDft::into_backend");
        let shape = self.shape;
        assert_eq!(
            B::vec_znx_dft_bytes_of(shape.n(), shape.cols(), shape.size()),
            B2::vec_znx_dft_bytes_of(shape.n(), shape.cols(), shape.size()),
            "into_backend: byte sizes diverge despite declared layout compatibility"
        );
        VecZnxDft {
            data: self.data,
            shape,
            _phantom: PhantomData,
        }
    }
}

#[cfg(test)]
mod limb_range_tests {
    use super::*;
    use crate::layouts::{HostBytesBackend, VecZnxDftToBackendMut};

    // Capability-only fixtures, not a simulated column-major transform. PACKED
    // changes the byte count to exercise the packed and element-sized cases.
    #[derive(PartialEq, Eq)]
    struct NonContiguousDft<const PACKED: bool>;

    impl<const PACKED: bool> Backend for NonContiguousDft<PACKED> {
        type TaskExecutor = crate::execution::SerialTaskExecutor;
        type ZnxWord = i64;
        type BigWord = i128;
        type DftWord = i64;
        crate::layouts::impl_host_byte_storage!();

        fn vec_znx_dft_bytes_of(n: usize, cols: usize, size: usize) -> usize {
            n * cols * size * if PACKED { 4 } else { size_of::<i64>() }
        }
        fn source(_module: &crate::layouts::Module<Self>, prng: crate::prng::PRNGId, _seed: [u8; 32]) -> crate::source::Source {
            crate::prng::refuse_prng(prng)
        }
    }

    fn assert_non_contiguous_operations<const PACKED: bool>() {
        let (n, cols, size) = (4, 2, 4);
        let bytes = NonContiguousDft::<PACKED>::vec_znx_dft_bytes_of(n, cols, size);
        let mut dft = VecZnxDft::<AlignedBuf, i64, NonContiguousDft<PACKED>>::from_shape(
            AlignedBuf::from(vec![0xA5; bytes]),
            VecZnxShape::new(n, cols, size),
        );
        let original = dft.data.clone();
        let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut backend = dft.to_backend_mut();
            let middle = backend.with_limb_range_mut(1, 3);
            middle.data.fill(0);
        }));
        assert!(rejected.is_err());
        assert_eq!(dft.data, original);

        // Both physical sizes are block-linear, so byte-count equality alone
        // cannot authorize indexed access to an unknown layout.
        assert_eq!(NonContiguousDft::<PACKED>::vec_znx_dft_bytes_of(n, 1, 1) * cols * size, bytes);
        let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dft.zero_at(1, 1)));
        assert!(rejected.is_err());
        assert_eq!(dft.data, original);
        assert_eq!((dft.n(), dft.cols(), dft.size()), (n, cols, size));

        let ptr = dft.data.as_ptr();
        {
            let mut backend = dft.to_backend_mut();
            let full = backend.with_size_mut(size);
            assert_eq!((full.n(), full.cols(), full.size()), (n, cols, size));
            assert_eq!(full.data.as_ptr(), ptr);
            assert_eq!(full.data, original.as_slice());
            full.data[bytes / 2..bytes].fill(0);
        }
        assert_eq!(&dft.data[..bytes / 2], &original[..bytes / 2]);
        assert!(dft.data[bytes / 2..bytes].iter().all(|byte| *byte == 0));

        dft.zero();
        assert!(dft.data[..bytes].iter().all(|byte| *byte == 0));
        assert_eq!((dft.n(), dft.cols(), dft.size()), (n, cols, size));
    }

    #[test]
    fn non_contiguous_element_sized_layout_rejects_indexed_mutation() {
        assert_non_contiguous_operations::<false>();
    }

    #[test]
    fn non_contiguous_packed_layout_rejects_indexed_mutation() {
        assert_non_contiguous_operations::<true>();
    }

    #[test]
    fn mutable_limb_range_rebases_a_nonzero_start() {
        let (n, cols, size) = (4, 2, 4);
        let mut dft = VecZnxDft::<AlignedBuf, i64, HostBytesBackend>::alloc(n, cols, size);
        dft.data.fill(0xA5);

        {
            let mut backend = dft.to_backend_mut();
            let middle = backend.with_limb_range_mut(1, 3);
            assert_eq!((middle.n(), middle.cols(), middle.size()), (n, cols, 2));
            middle.data.fill(0);
        }

        let limb_bytes = <HostBytesBackend>::vec_znx_dft_bytes_of(n, cols, 1);
        assert!(dft.data[..limb_bytes].iter().all(|byte| *byte == 0xA5));
        assert!(dft.data[limb_bytes..3 * limb_bytes].iter().all(|byte| *byte == 0));
        assert!(dft.data[3 * limb_bytes..].iter().all(|byte| *byte == 0xA5));
    }

    #[test]
    #[should_panic(expected = "VecZnxDft::from_shape: windowed shapes are not supported")]
    fn from_shape_rejects_a_coefficient_window() {
        let shape = VecZnxShape::new(8, 1, 2).window_coeffs(4, 4);
        let bytes = <HostBytesBackend>::vec_znx_dft_bytes_of(8, 1, 2);
        let _ = VecZnxDft::<AlignedBuf, i64, HostBytesBackend>::from_shape(AlignedBuf::from(vec![0u8; bytes]), shape);
    }

    #[test]
    #[should_panic(expected = "VecZnxDft::with_shape: windowed shapes are not supported")]
    fn with_shape_rejects_a_limb_window() {
        let dft = VecZnxDft::<AlignedBuf, i64, HostBytesBackend>::alloc(8, 1, 4);
        let shape = dft.shape().window_limbs(1, 2, 2);
        let _ = dft.with_shape(shape);
    }
}
