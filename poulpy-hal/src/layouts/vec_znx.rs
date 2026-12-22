use std::{
    fmt,
    hash::{DefaultHasher, Hasher},
    marker::PhantomData,
};

use crate::{
    AlignedBuf, alloc_aligned,
    layouts::{
        Backend, Data, DataView, DataViewMut, DigestU64, HostDataMut, HostDataRef, ReaderFrom, Ring, ScalarZnx, Standard,
        ToOwnedDeep, VecZnxInfos, WriterTo, ZnxInfos, ZnxView, ZnxViewMut, ZnxWord, ZnxZero, read_ring_tag, read_usize_fields,
        serialized_byte_len, write_ring_tag,
    },
};

use byteorder::{LittleEndian, WriteBytesExt};

/// Geometry of a vector-shaped container plus an optional window onto it.
///
/// The dense buffer holds `cols` columns of limbs of `n_full` coefficients,
/// limb-major, column-minor: limb `j` of column `i` starts at scalar offset
/// `(j * cols + i) * n_full`. A window restricts what a view sees:
/// coefficients `coeff_offset..coeff_offset + n` of limbs
/// `limb_offset, limb_offset + limb_step, ...` (`size` of them). A freshly
/// constructed shape is dense (`is_dense()`), and every window is an affine
/// restriction of the box, so windows compose.
#[repr(C)]
#[derive(PartialEq, Eq, Clone, Copy, Hash, Debug)]
pub struct VecZnxShape {
    n_full: usize,
    cols: usize,
    coeff_offset: usize,
    n: usize,
    limb_offset: usize,
    limb_step: usize,
    size: usize,
}

impl Default for VecZnxShape {
    fn default() -> Self {
        Self::new(0, 0, 0)
    }
}

impl VecZnxShape {
    /// Dense shape: `n` coefficients per limb, `cols` columns, `size` limbs.
    pub const fn new(n: usize, cols: usize, size: usize) -> Self {
        Self {
            n_full: n,
            cols,
            coeff_offset: 0,
            n,
            limb_offset: 0,
            limb_step: 1,
            size,
        }
    }

    /// Visible coefficients per limb.
    pub const fn n(self) -> usize {
        self.n
    }
    pub const fn cols(self) -> usize {
        self.cols
    }
    /// Visible limb count.
    pub const fn size(self) -> usize {
        self.size
    }
    /// Coefficients per limb in the dense buffer.
    pub const fn n_full(self) -> usize {
        self.n_full
    }
    pub const fn coeff_offset(self) -> usize {
        self.coeff_offset
    }
    pub const fn limb_offset(self) -> usize {
        self.limb_offset
    }
    pub const fn limb_step(self) -> usize {
        self.limb_step
    }

    /// True when the view is a contiguous prefix of the dense buffer.
    pub const fn is_dense(self) -> bool {
        self.coeff_offset == 0 && self.n == self.n_full && self.limb_offset == 0 && self.limb_step == 1
    }

    /// Index of the `(col, limb)` block in the dense buffer, in blocks of `n_full` scalars.
    ///
    /// # Panics
    ///
    /// Panics if the index overflows `usize`. All shape arithmetic is checked in every
    /// build: a wrapped offset would land inside the allocation and read the wrong
    /// coefficients silently.
    pub const fn block_index(self, col: usize, limb: usize) -> usize {
        self.checked_block_index(col, limb)
            .expect("VecZnxShape::block_index: block index overflows usize")
    }

    const fn checked_block_index(self, col: usize, limb: usize) -> Option<usize> {
        let Some(row) = limb.checked_mul(self.limb_step) else {
            return None;
        };
        let Some(row) = row.checked_add(self.limb_offset) else {
            return None;
        };
        let Some(start) = row.checked_mul(self.cols) else {
            return None;
        };
        start.checked_add(col)
    }

    /// The scalar offset of a block, or `None` if computing the offset overflows.
    /// The caller checks the visible column and limb indices separately.
    pub const fn checked_scalar_offset(self, col: usize, limb: usize) -> Option<usize> {
        let Some(block) = self.checked_block_index(col, limb) else {
            return None;
        };
        let Some(start) = block.checked_mul(self.n_full) else {
            return None;
        };
        start.checked_add(self.coeff_offset)
    }

    /// Scalar offset of visible coefficient 0 of the `(col, limb)` block.
    ///
    /// # Panics
    ///
    /// Panics if the offset overflows `usize` (see [`Self::block_index`]).
    pub const fn scalar_offset(self, col: usize, limb: usize) -> usize {
        self.checked_scalar_offset(col, limb)
            .expect("VecZnxShape::scalar_offset: scalar offset overflows usize")
    }

    // A window's offsets increase with the limb. Only the last block sets the bound.
    pub(crate) fn try_check_column_bytes<W>(self, col: usize, len: usize) -> Result<(), &'static str> {
        if self.size != 0 {
            let end = self
                .checked_scalar_offset(col, self.size - 1)
                .ok_or("VecZnxShape::scalar_offset: scalar offset overflows usize")?
                .checked_add(self.n)
                .and_then(|end| end.checked_mul(size_of::<W>()))
                .ok_or("element view byte size overflows usize")?;
            if end > len {
                return Err("element view of block exceeds the backing buffer");
            }
        }
        Ok(())
    }

    /// Host implementation of [`Backend::try_check_znx_column`] for word-addressed views.
    /// The caller checks the logical column index separately.
    ///
    /// # Errors
    ///
    /// Returns the diagnostic for a nonempty misaligned or out-of-bounds column.
    pub fn try_check_host_column<W>(self, view: &[u8], col: usize) -> Result<(), &'static str> {
        self.try_check_column_bytes::<W>(col, view.len())?;
        if self.size != 0 && !view.as_ptr().cast::<W>().is_aligned() {
            return Err("misaligned coefficient storage");
        }
        Ok(())
    }

    /// Restricts the view to coefficients `offset..offset + len` of every visible limb.
    ///
    /// # Panics
    ///
    /// Panics if `len == 0`, if `offset + len` overflows, or if `offset + len > self.n()`.
    pub const fn window_coeffs(self, offset: usize, len: usize) -> Self {
        assert!(len >= 1, "window_coeffs: len must be >= 1");
        let end = offset.checked_add(len).expect("window_coeffs: offset + len overflows usize");
        assert!(end <= self.n, "window_coeffs: offset + len exceeds visible n");
        Self {
            coeff_offset: self
                .coeff_offset
                .checked_add(offset)
                .expect("window_coeffs: coefficient offset overflows usize"),
            n: len,
            ..self
        }
    }

    /// Restricts the view to visible limbs `offset, offset + step, ...` (`count` of them).
    ///
    /// # Panics
    ///
    /// Panics if `step == 0`, `count == 0`, if the last selected limb overflows, or if it
    /// is outside the view.
    pub const fn window_limbs(self, offset: usize, step: usize, count: usize) -> Self {
        assert!(step >= 1, "window_limbs: step must be >= 1");
        assert!(count >= 1, "window_limbs: count must be >= 1");
        const LAST: &str = "window_limbs: last limb overflows usize";
        let last = (count - 1).checked_mul(step).expect(LAST).checked_add(offset).expect(LAST);
        assert!(last < self.size, "window_limbs: last limb exceeds visible size");
        Self {
            limb_offset: offset
                .checked_mul(self.limb_step)
                .expect("window_limbs: limb offset overflows usize")
                .checked_add(self.limb_offset)
                .expect("window_limbs: limb offset overflows usize"),
            limb_step: self
                .limb_step
                .checked_mul(step)
                .expect("window_limbs: limb step overflows usize"),
            size: count,
            ..self
        }
    }

    /// Narrows the working width. Views can only ever shrink.
    pub(crate) const fn with_size(self, size: usize) -> Self {
        assert!(size <= self.size);
        Self { size, ..self }
    }
}

// A shape describes a view without its storage, so checks on view geometry accept either.
impl ZnxInfos for VecZnxShape {
    fn n(&self) -> usize {
        self.n
    }

    fn size(&self) -> usize {
        self.size
    }

    fn poly_count(&self) -> usize {
        crate::layouts::checked_product(&[self.cols, self.size], "polynomial count")
    }
}

impl VecZnxInfos for VecZnxShape {
    fn cols(&self) -> usize {
        self.cols
    }
    fn n_full(&self) -> usize {
        self.n_full
    }
    fn coeff_offset(&self) -> usize {
        self.coeff_offset
    }
    fn limb_offset(&self) -> usize {
        self.limb_offset
    }
    fn limb_step(&self) -> usize {
        self.limb_step
    }
}

/// A vector of polynomials of the ring `Rg` with limb-decomposed
/// (base-2^k) representation.
///
/// This is the central data type of the crate. Each `VecZnx` contains
/// `cols` independent polynomial columns, each decomposed into `size`
/// limbs of `N` coefficients. Coefficients are [`ZnxWord`] values; the
/// word is always supplied by the backend via [`Backend::ZnxWord`] and has
/// no default, so the coefficient domain cannot silently decouple from it.
///
/// **Memory layout:** see [`VecZnxShape`].
///
/// The type parameter `D` controls ownership: `AlignedBuf` for owned,
/// `&[u8]` for shared borrows, `&mut [u8]` for mutable borrows.
/// The type parameter `W` names the coefficient word (byte-layout
/// contract) of the buffer, and `Rg` the ring of the polynomials.
///
/// **Invariant:** `size` is both the working width and the allocated width, and
/// is fixed at construction. Operating on a narrower width is done through a
/// borrowed view (see [`vec_znx_backend_mut_with_size`]), never by mutating the
/// owner.
///
/// See [layouts](crate::layouts#value-model) for the container value model
/// this type implements, and [windows](crate::layouts#windows) for the
/// semantics of `window_coeffs`/`window_limbs`.
#[repr(C)]
#[derive(PartialEq, Eq, Clone, Hash)]
pub struct VecZnx<D: Data, W: ZnxWord, Rg: Ring = Standard> {
    data: D,
    shape: VecZnxShape,
    pub _phantom: PhantomData<(W, Rg)>,
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> VecZnx<D, W, Rg> {
    /// Returns a read-only [`ScalarZnx`] view of a single limb of a single column.
    pub fn as_scalar_znx_ref(&self, col: usize, limb: usize) -> ScalarZnx<&[u8], W, Rg> {
        ScalarZnx::from_data(bytemuck::cast_slice(self.at(col, limb)), self.n(), 1)
    }
}

impl<D: HostDataMut, W: ZnxWord, Rg: Ring> VecZnx<D, W, Rg> {
    /// Returns a mutable [`ScalarZnx`] view of a single limb of a single column.
    pub fn as_scalar_znx_mut(&mut self, col: usize, limb: usize) -> ScalarZnx<&mut [u8], W, Rg> {
        let n = self.n();
        ScalarZnx::from_data(bytemuck::cast_slice_mut(self.at_mut(col, limb)), n, 1)
    }
}

impl<D: Data + Default, W: ZnxWord, Rg: Ring> Default for VecZnx<D, W, Rg> {
    fn default() -> Self {
        Self {
            data: D::default(),
            shape: VecZnxShape::default(),
            _phantom: PhantomData,
        }
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> DigestU64 for VecZnx<D, W, Rg> {
    fn digest_u64(&self) -> u64 {
        crate::layouts::assert_dense(self, "VecZnx::digest_u64");
        let mut h: DefaultHasher = DefaultHasher::new();
        h.write(self.data.as_ref());
        h.write_usize(self.n());
        h.write_usize(self.cols());
        h.write_usize(self.size());
        h.finish()
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> ToOwnedDeep for VecZnx<D, W, Rg> {
    type Owned = VecZnx<AlignedBuf, W, Rg>;
    fn to_owned_deep(&self) -> Self::Owned {
        crate::layouts::assert_dense(self, "VecZnx::to_owned_deep");
        VecZnx {
            data: AlignedBuf::from(self.data.as_ref()),
            shape: self.shape,
            _phantom: PhantomData,
        }
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> VecZnx<D, W, Rg> {
    /// Rebuilds this backend-owned vector as a host-owned [`VecZnx<AlignedBuf>`].
    pub fn to_host_owned<BE>(&self) -> VecZnx<AlignedBuf, W, Rg>
    where
        BE: Backend<OwnedBuf = D>,
    {
        crate::layouts::assert_dense(self, "VecZnx::to_host_owned");
        let shape = self.shape();
        VecZnx::from_shape(AlignedBuf::from(BE::to_host_bytes(&self.data)), shape)
    }

    /// Formats this backend-owned vector through the existing host [`fmt::Display`] implementation.
    pub fn display_host<BE>(&self) -> String
    where
        BE: Backend<OwnedBuf = D>,
    {
        self.to_host_owned::<BE>().to_string()
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> fmt::Debug for VecZnx<D, W, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> ZnxInfos for VecZnx<D, W, Rg> {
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

impl<D: Data, W: ZnxWord, Rg: Ring> VecZnxInfos for VecZnx<D, W, Rg> {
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

impl<D: Data, W: ZnxWord, Rg: Ring> DataView for VecZnx<D, W, Rg> {
    type D = D;
    fn data(&self) -> &Self::D {
        &self.data
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> DataViewMut for VecZnx<D, W, Rg> {
    fn data_mut(&mut self) -> &mut Self::D {
        &mut self.data
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> ZnxView for VecZnx<D, W, Rg> {
    type Scalar = W;
}

impl<D: Data, W: ZnxWord, Rg: Ring> VecZnx<D, W, Rg> {
    pub fn n(&self) -> usize {
        self.shape.n()
    }

    pub fn cols(&self) -> usize {
        self.shape.cols()
    }

    pub fn size(&self) -> usize {
        self.shape.size()
    }

    pub fn shape(&self) -> VecZnxShape {
        self.shape
    }

    pub fn data(&self) -> &D {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut D {
        &mut self.data
    }

    pub fn into_data(self) -> D {
        crate::layouts::assert_dense(&self, "VecZnx::into_data");
        self.data
    }
}

impl<D: HostDataMut, W: ZnxWord, Rg: Ring> ZnxZero for VecZnx<D, W, Rg> {
    fn zero(&mut self) {
        if self.is_dense() {
            self.raw_mut().fill(W::zero());
            return;
        }
        for j in 0..self.size() {
            for i in 0..self.cols() {
                self.at_mut(i, j).fill(W::zero());
            }
        }
    }
    fn zero_at(&mut self, i: usize, j: usize) {
        self.at_mut(i, j).fill(W::zero());
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> VecZnx<D, W, Rg> {
    /// Returns the number of bytes required: `n * cols * size * size_of::<W>()`.
    pub fn bytes_of(n: usize, cols: usize, size: usize) -> usize {
        crate::layouts::checked_product(&[n, cols, size, size_of::<W>()], "VecZnx byte size")
    }
}

impl<W: ZnxWord, Rg: Ring> VecZnx<AlignedBuf, W, Rg> {
    /// Allocates a zero-initialized `VecZnx` aligned to [`DEFAULTALIGN`](crate::DEFAULTALIGN).
    pub(crate) fn alloc(n: usize, cols: usize, size: usize) -> Self {
        let data: AlignedBuf = alloc_aligned::<u8>(Self::bytes_of(n, cols, size));
        Self {
            data,
            shape: VecZnxShape::new(n, cols, size),
            _phantom: PhantomData,
        }
    }

    /// Wraps an existing byte buffer into a `VecZnx`.
    ///
    /// # Panics
    ///
    /// Panics if the buffer length is not `bytes_of(n, cols, size)` rounded up to the
    /// allocation padding ([`padded_bytes`](crate::layouts::padded_bytes)); a `Vec<u8>`
    /// argument is first copied into padded storage.
    pub fn from_bytes(n: usize, cols: usize, size: usize, bytes: impl Into<AlignedBuf>) -> Self {
        let data: AlignedBuf = bytes.into();
        assert!(
            data.len() == crate::layouts::padded_bytes(Self::bytes_of(n, cols, size)),
            "from_bytes: data.len()={} != padded bytes_of({}, {}, {})={}",
            data.len(),
            n,
            cols,
            size,
            crate::layouts::padded_bytes(Self::bytes_of(n, cols, size))
        );
        Self {
            data,
            shape: VecZnxShape::new(n, cols, size),
            _phantom: PhantomData,
        }
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> VecZnx<D, W, Rg> {
    /// Constructs a `VecZnx` from raw parts without validation.
    pub fn from_data(data: D, n: usize, cols: usize, size: usize) -> Self {
        Self {
            data,
            shape: VecZnxShape::new(n, cols, size),
            _phantom: PhantomData,
        }
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> VecZnx<D, W, Rg> {
    /// Wraps `data` with an explicit shape, windowed or dense. No validation;
    /// element access is bounds-checked against the buffer.
    pub fn from_shape(data: D, shape: VecZnxShape) -> Self {
        Self {
            data,
            shape,
            _phantom: PhantomData,
        }
    }

    /// Re-tags this container with `shape`, keeping the buffer.
    pub fn with_shape(self, shape: VecZnxShape) -> Self {
        Self {
            data: self.data,
            shape,
            _phantom: PhantomData,
        }
    }

    /// View of coefficients `offset..offset + len` of every visible limb. See [`VecZnxShape::window_coeffs`].
    pub fn window_coeffs(self, offset: usize, len: usize) -> Self {
        let shape = self.shape.window_coeffs(offset, len);
        self.with_shape(shape)
    }

    /// View of visible limbs `offset, offset + step, ...` (`count` of them). See [`VecZnxShape::window_limbs`].
    pub fn window_limbs(self, offset: usize, step: usize, count: usize) -> Self {
        let shape = self.shape.window_limbs(offset, step, count);
        self.with_shape(shape)
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> fmt::Display for VecZnx<D, W, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "VecZnx(n={}, cols={}, size={})", self.n(), self.cols(), self.size())?;

        for col in 0..self.cols() {
            writeln!(f, "Column {col}:")?;
            for size in 0..self.size() {
                let coeffs = self.at(col, size);
                write!(f, "  Size {size}: [")?;

                let max_show = 16;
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

/// Owned `VecZnx` backed by an `AlignedBuf`.
pub type VecZnxOwned<W, Rg = Standard> = VecZnx<AlignedBuf, W, Rg>;
/// Mutably borrowed `VecZnx`.
pub type VecZnxMut<'a, W, Rg = Standard> = VecZnx<&'a mut [u8], W, Rg>;
/// Immutably borrowed `VecZnx`.
pub type VecZnxRef<'a, W, Rg = Standard> = VecZnx<&'a [u8], W, Rg>;
/// Shared backend-native borrow of a `VecZnx`.
pub type VecZnxBackendRef<'a, B, Rg = Standard> = VecZnx<<B as Backend>::BufRef<'a>, <B as Backend>::ZnxWord, Rg>;
/// Mutable backend-native borrow of a `VecZnx`.
pub type VecZnxBackendMut<'a, B, Rg = Standard> = VecZnx<<B as Backend>::BufMut<'a>, <B as Backend>::ZnxWord, Rg>;

/// Allocates a zero-initialized backend-owned `VecZnx`.
pub fn vec_znx_alloc_zeroed<B: Backend, Rg: Ring>(n: usize, cols: usize, size: usize) -> VecZnx<B::OwnedBuf, B::ZnxWord, Rg> {
    VecZnx {
        data: B::alloc_zeroed_bytes(B::vec_znx_bytes_of(n, cols, size)),
        shape: VecZnxShape::new(n, cols, size),
        _phantom: PhantomData,
    }
}

/// Returns a shared backend-native scalar view into a backend-owned `VecZnx`.
pub trait VecZnxAsScalarBackendRef<B: Backend, Rg: Ring = Standard> {
    fn as_scalar_znx_backend_ref(&self, col: usize, limb: usize) -> ScalarZnx<B::BufRef<'_>, B::ZnxWord, Rg>;
}

impl<B: Backend, Rg: Ring> VecZnxAsScalarBackendRef<B, Rg> for VecZnx<B::OwnedBuf, B::ZnxWord, Rg> {
    fn as_scalar_znx_backend_ref(&self, col: usize, limb: usize) -> ScalarZnx<B::BufRef<'_>, B::ZnxWord, Rg> {
        assert!(limb < self.size(), "size: {limb} >= {}", self.size());
        assert!(col < self.cols(), "cols: {col} >= {}", self.cols());
        let start: usize = self
            .shape
            .scalar_offset(col, limb)
            .checked_mul(B::size_of_znx_word())
            .expect("VecZnx scalar backend view offset overflows usize");
        let len: usize = self
            .n()
            .checked_mul(B::size_of_znx_word())
            .expect("VecZnx scalar backend view length overflows usize");
        ScalarZnx::from_data(B::region(&self.data, start, len), self.n(), 1)
    }
}

/// Returns a mutable backend-native scalar view into a backend-owned `VecZnx`.
pub trait VecZnxAsScalarBackendMut<B: Backend, Rg: Ring = Standard> {
    fn as_scalar_znx_backend_mut(&mut self, col: usize, limb: usize) -> ScalarZnx<B::BufMut<'_>, B::ZnxWord, Rg>;
}

impl<B: Backend, Rg: Ring> VecZnxAsScalarBackendMut<B, Rg> for VecZnx<B::OwnedBuf, B::ZnxWord, Rg> {
    fn as_scalar_znx_backend_mut(&mut self, col: usize, limb: usize) -> ScalarZnx<B::BufMut<'_>, B::ZnxWord, Rg> {
        let n = self.n();
        assert!(limb < self.size(), "size: {limb} >= {}", self.size());
        assert!(col < self.cols(), "cols: {col} >= {}", self.cols());
        let start: usize = self
            .shape
            .scalar_offset(col, limb)
            .checked_mul(B::size_of_znx_word())
            .expect("VecZnx scalar backend view offset overflows usize");
        let len: usize = n
            .checked_mul(B::size_of_znx_word())
            .expect("VecZnx scalar backend view length overflows usize");
        ScalarZnx::from_data(B::region_mut(&mut self.data, start, len), n, 1)
    }
}

/// Borrow a backend-owned `VecZnx` using the backend's native view type.
pub trait VecZnxToBackendRef<B: Backend = crate::layouts::HostBytesBackend, Rg: Ring = Standard> {
    fn to_backend_ref(&self) -> VecZnxBackendRef<'_, B, Rg>;
}

impl<B: Backend, Rg: Ring> VecZnxToBackendRef<B, Rg> for VecZnx<B::OwnedBuf, B::ZnxWord, Rg> {
    fn to_backend_ref(&self) -> VecZnxBackendRef<'_, B, Rg> {
        VecZnx {
            data: B::view(&self.data),
            shape: self.shape,
            _phantom: PhantomData,
        }
    }
}

impl<B: Backend, Rg: Ring> VecZnxToBackendRef<B, Rg> for &VecZnx<B::BufRef<'_>, B::ZnxWord, Rg> {
    fn to_backend_ref(&self) -> VecZnxBackendRef<'_, B, Rg> {
        vec_znx_backend_ref_from_ref::<B, Rg>(self)
    }
}

impl<Rg: Ring> VecZnxToBackendRef<crate::layouts::HostBytesBackend, Rg> for VecZnx<&mut [u8], i64, Rg> {
    fn to_backend_ref(&self) -> VecZnxBackendRef<'_, crate::layouts::HostBytesBackend, Rg> {
        VecZnx {
            data: self.data,
            shape: self.shape,
            _phantom: PhantomData,
        }
    }
}

impl<Rg: Ring> VecZnxToBackendRef<crate::layouts::HostBytesBackend, Rg> for VecZnx<&[u8], i64, Rg> {
    fn to_backend_ref(&self) -> VecZnxBackendRef<'_, crate::layouts::HostBytesBackend, Rg> {
        VecZnx {
            data: self.data,
            shape: self.shape,
            _phantom: PhantomData,
        }
    }
}

/// Reborrow an already backend-borrowed `VecZnx` as a shared backend-native view.
pub trait VecZnxReborrowBackendRef<B: Backend = crate::layouts::HostBytesBackend, Rg: Ring = Standard> {
    fn reborrow_backend_ref(&self) -> VecZnxBackendRef<'_, B, Rg>;
}

pub fn vec_znx_backend_ref_from_ref<'a, 'b, B: Backend + 'b, Rg: Ring>(
    vec: &'a VecZnx<B::BufRef<'b>, B::ZnxWord, Rg>,
) -> VecZnxBackendRef<'a, B, Rg> {
    VecZnx {
        data: B::view_ref(&vec.data),
        shape: vec.shape,
        _phantom: PhantomData,
    }
}

pub fn vec_znx_backend_ref_from_mut<'a, 'b, B: Backend + 'b, Rg: Ring>(
    vec: &'a VecZnx<B::BufMut<'b>, B::ZnxWord, Rg>,
) -> VecZnxBackendRef<'a, B, Rg> {
    VecZnx {
        data: B::view_ref_mut(&vec.data),
        shape: vec.shape,
        _phantom: PhantomData,
    }
}

impl<B: Backend, Rg: Ring> VecZnxReborrowBackendRef<B, Rg> for VecZnx<B::BufMut<'_>, B::ZnxWord, Rg> {
    fn reborrow_backend_ref(&self) -> VecZnxBackendRef<'_, B, Rg> {
        vec_znx_backend_ref_from_mut::<B, Rg>(self)
    }
}

/// Mutably borrow a backend-owned `VecZnx` using the backend's native view type.
pub trait VecZnxToBackendMut<B: Backend = crate::layouts::HostBytesBackend, Rg: Ring = Standard> {
    fn to_backend_mut(&mut self) -> VecZnxBackendMut<'_, B, Rg>;
}

impl<B: Backend, Rg: Ring> VecZnxToBackendMut<B, Rg> for VecZnx<B::OwnedBuf, B::ZnxWord, Rg> {
    fn to_backend_mut(&mut self) -> VecZnxBackendMut<'_, B, Rg> {
        VecZnx {
            data: B::view_mut(&mut self.data),
            shape: self.shape,
            _phantom: PhantomData,
        }
    }
}

impl<B: Backend, Rg: Ring> VecZnxToBackendMut<B, Rg> for &mut VecZnx<B::BufMut<'_>, B::ZnxWord, Rg> {
    fn to_backend_mut(&mut self) -> VecZnxBackendMut<'_, B, Rg> {
        vec_znx_backend_mut_from_mut::<B, Rg>(self)
    }
}

impl<Rg: Ring> VecZnxToBackendMut<crate::layouts::HostBytesBackend, Rg> for VecZnx<&mut [u8], i64, Rg> {
    fn to_backend_mut(&mut self) -> VecZnxBackendMut<'_, crate::layouts::HostBytesBackend, Rg> {
        VecZnx {
            data: self.data,
            shape: self.shape,
            _phantom: PhantomData,
        }
    }
}

/// Reborrow an already backend-borrowed `VecZnx` as a mutable backend-native view.
pub trait VecZnxReborrowBackendMut<B: Backend = crate::layouts::HostBytesBackend, Rg: Ring = Standard> {
    fn reborrow_backend_mut(&mut self) -> VecZnxBackendMut<'_, B, Rg>;
}

pub fn vec_znx_backend_mut_from_mut<'a, 'b, B: Backend + 'b, Rg: Ring>(
    vec: &'a mut VecZnx<B::BufMut<'b>, B::ZnxWord, Rg>,
) -> VecZnxBackendMut<'a, B, Rg> {
    VecZnx {
        data: B::view_mut_ref(&mut vec.data),
        shape: vec.shape,
        _phantom: PhantomData,
    }
}

impl<B: Backend, Rg: Ring> VecZnxReborrowBackendMut<B, Rg> for VecZnx<B::BufMut<'_>, B::ZnxWord, Rg> {
    fn reborrow_backend_mut(&mut self) -> VecZnxBackendMut<'_, B, Rg> {
        vec_znx_backend_mut_from_mut::<B, Rg>(self)
    }
}

/// Narrows a mutable backend view to a smaller working size.
///
/// The returned view addresses the same allocation, but HAL kernels see `size`
/// as the active limb count. This is the only way to operate on fewer limbs
/// than a `VecZnx` was allocated with: the owner's own size never changes.
///
/// Free-standing rather than inherent because `VecZnxBackendMut<'_, B>` reaches
/// `B` only through associated types, which leaves `B` unconstrained in an
/// `impl` header.
///
/// Borrows a backend-owned `VecZnx` as the backend's native shared view.
///
/// [`VecZnxToBackendRef`] is keyed on `B::OwnedBuf`, a projection the compiler
/// cannot invert, so `vec.to_backend_ref()` cannot infer `B` the way the
/// backend-keyed containers (`VecZnxDft`, `VecZnxBig`) can. This names the
/// backend once, as a turbofish, instead of spelling the qualified path.
pub fn vec_znx_backend_ref<'a, B: Backend, Rg: Ring>(
    vec: &'a VecZnx<B::OwnedBuf, B::ZnxWord, Rg>,
) -> VecZnxBackendRef<'a, B, Rg> {
    <VecZnx<B::OwnedBuf, B::ZnxWord, Rg> as VecZnxToBackendRef<B, Rg>>::to_backend_ref(vec)
}

/// Reborrows an existing native mutable view for a shorter lifetime.
///
/// Same inference problem as [`vec_znx_backend_mut`]: the impl is keyed on
/// `B::BufMut`, so the backend is named once here instead of at each call.
pub fn vec_znx_reborrow_backend_mut<'a, B: Backend, Rg: Ring>(
    vec: &'a mut VecZnxBackendMut<'_, B, Rg>,
) -> VecZnxBackendMut<'a, B, Rg> {
    <VecZnx<B::BufMut<'_>, B::ZnxWord, Rg> as VecZnxReborrowBackendMut<B, Rg>>::reborrow_backend_mut(vec)
}

/// Borrows a backend-owned `VecZnx` as the backend's native mutable view.
///
/// See [`vec_znx_backend_ref`] for why this exists rather than a bare
/// `to_backend_mut()`.
pub fn vec_znx_backend_mut<'a, B: Backend, Rg: Ring>(
    vec: &'a mut VecZnx<B::OwnedBuf, B::ZnxWord, Rg>,
) -> VecZnxBackendMut<'a, B, Rg> {
    <VecZnx<B::OwnedBuf, B::ZnxWord, Rg> as VecZnxToBackendMut<B, Rg>>::to_backend_mut(vec)
}

/// # Panics
///
/// Panics if `size > vec.size()`.
pub fn vec_znx_backend_mut_with_size<'a, B: Backend, Rg: Ring>(
    vec: VecZnxBackendMut<'a, B, Rg>,
    size: usize,
) -> VecZnxBackendMut<'a, B, Rg> {
    VecZnx {
        data: vec.data,
        shape: vec.shape.with_size(size),
        _phantom: PhantomData,
    }
}

impl<D: HostDataMut, W: ZnxWord, Rg: Ring> ReaderFrom for VecZnx<D, W, Rg> {
    /// Reads the format of [`WriterTo::write_to`] into this vector, which takes the stream's shape. A stream of another
    /// ring, whose shape and byte length disagree, or larger than this vector's buffer is
    /// [`std::io::ErrorKind::InvalidData`], refused before its coefficients.
    fn read_from<R: std::io::Read>(&mut self, reader: &mut R) -> std::io::Result<()> {
        crate::layouts::assert_dense(self, "VecZnx::read_from");
        read_ring_tag::<Rg, R>(reader)?;
        // Read into temporaries first to avoid leaving self in an inconsistent state on error.
        let [new_n, new_cols, new_size, len] = read_usize_fields::<4, R>(reader)?;

        let expected_len: usize = serialized_byte_len::<W>(&[new_n, new_cols, new_size])?;
        if expected_len != len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "VecZnx metadata inconsistent: n={new_n} * cols={new_cols} * size={new_size} * {} = {expected_len} != data len={len}",
                    size_of::<W>()
                ),
            ));
        }

        let buf: &mut [u8] = self.data.as_mut();
        if buf.len() < len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("VecZnx buffer too small: self.data.len()={} < read len={len}", buf.len()),
            ));
        }
        reader.read_exact(&mut buf[..len])?;

        // Only commit metadata after successful read.
        self.shape = VecZnxShape::new(new_n, new_cols, new_size);
        Ok(())
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> WriterTo for VecZnx<D, W, Rg> {
    /// Writes the ring's [`Ring::WIRE_TAG`] (one byte), then `n`, `cols`, `size` and the byte length
    /// `n * cols * size * size_of::<W>()` as little-endian `u64`, then the coefficients in buffer order.
    fn write_to<Wr: std::io::Write>(&self, writer: &mut Wr) -> std::io::Result<()> {
        crate::layouts::assert_dense(self, "VecZnx::write_to");
        let coeff_bytes: usize = crate::layouts::checked_product(
            &[self.n(), self.cols(), self.size(), size_of::<W>()],
            "VecZnx logical byte size",
        );
        let buf: &[u8] = self.data.as_ref();
        if buf.len() < coeff_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "VecZnx buffer too small: self.data.len()={} < coeff_bytes={coeff_bytes}",
                    buf.len()
                ),
            ));
        }
        write_ring_tag::<Rg, Wr>(writer)?;
        writer.write_u64::<LittleEndian>(self.n() as u64)?;
        writer.write_u64::<LittleEndian>(self.cols() as u64)?;
        writer.write_u64::<LittleEndian>(self.size() as u64)?;
        writer.write_u64::<LittleEndian>(coeff_bytes as u64)?;
        writer.write_all(&buf[..coeff_bytes])?;
        Ok(())
    }
}

#[cfg(test)]
mod window_shape_tests {
    use super::{AlignedBuf, VecZnxShape};

    #[test]
    fn dense_shape_matches_legacy_formula() {
        let s = VecZnxShape::new(16, 3, 4);
        assert!(s.is_dense());
        for limb in 0..4 {
            for col in 0..3 {
                assert_eq!(s.scalar_offset(col, limb), (limb * 3 + col) * 16);
            }
        }
    }

    #[test]
    fn coefficient_window_offsets_and_compose() {
        let s = VecZnxShape::new(16, 3, 4).window_coeffs(5, 8);
        assert!(!s.is_dense());
        assert_eq!(s.n(), 8);
        assert_eq!(s.n_full(), 16);
        assert_eq!(s.scalar_offset(1, 2), (2 * 3 + 1) * 16 + 5);
        let t = s.window_coeffs(2, 3);
        assert_eq!(t.n(), 3);
        assert_eq!(t.coeff_offset(), 7);
    }

    #[test]
    fn limb_window_offsets_and_compose() {
        let s = VecZnxShape::new(16, 3, 8).window_limbs(1, 2, 3);
        assert_eq!(s.size(), 3);
        assert_eq!(s.scalar_offset(0, 2), ((1 + 2 * 2) * 3) * 16);
        let t = s.window_limbs(1, 2, 1);
        assert_eq!(t.limb_offset(), 3);
        assert_eq!(t.limb_step(), 4);
        assert_eq!(t.size(), 1);
    }

    #[test]
    #[should_panic]
    fn coefficient_window_out_of_range_panics() {
        let _ = VecZnxShape::new(16, 1, 1).window_coeffs(10, 8);
    }

    #[test]
    #[should_panic]
    fn limb_window_out_of_range_panics() {
        let _ = VecZnxShape::new(16, 1, 4).window_limbs(2, 2, 2);
    }

    use crate::layouts::{VecZnx, ZnxView, ZnxViewMut, ZnxZero};

    fn ramp(n: usize, cols: usize, size: usize) -> VecZnx<AlignedBuf, i64> {
        let mut v = VecZnx::<AlignedBuf, i64>::alloc(n, cols, size);
        for j in 0..size {
            for i in 0..cols {
                for (k, x) in v.at_mut(i, j).iter_mut().enumerate() {
                    *x = (j * 1000 + i * 100 + k) as i64;
                }
            }
        }
        v
    }

    #[test]
    fn window_view_reads_the_expected_elements() {
        let v = ramp(8, 2, 4);
        let shape = v.shape().window_coeffs(3, 2).window_limbs(1, 2, 2);
        let w = VecZnx::<&[u8], i64>::from_shape(v.data().as_slice(), shape);
        assert_eq!(w.at(1, 0), &[1103, 1104]);
        assert_eq!(w.at(0, 1), &[3003, 3004]);
    }

    #[test]
    fn zero_on_window_touches_only_the_window() {
        let mut v = ramp(8, 2, 4);
        let before = v.clone();
        let shape = before.shape().window_coeffs(3, 2).window_limbs(1, 2, 2);
        {
            let mut w = VecZnx::<&mut [u8], i64>::from_shape(v.data_mut().as_mut_slice(), shape);
            w.zero();
        }
        for j in 0..4 {
            for i in 0..2 {
                for k in 0..8 {
                    let inside = (j == 1 || j == 3) && (3..5).contains(&k);
                    let expected = if inside { 0 } else { before.at(i, j)[k] };
                    assert_eq!(v.at(i, j)[k], expected, "col {i} limb {j} coeff {k}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "window_coeffs: offset + len overflows usize")]
    fn window_coeffs_rejects_wrapping_offset() {
        // offset + len wraps to 1 in release without checked arithmetic and would be accepted.
        let _ = VecZnxShape::new(8, 1, 2).window_coeffs(usize::MAX, 2);
    }

    #[test]
    #[should_panic(expected = "window_limbs: last limb overflows usize")]
    fn window_limbs_rejects_wrapping_offset() {
        // (count - 1) * step + offset wraps to 0 < size without checked arithmetic.
        let _ = VecZnxShape::new(8, 1, 2).window_limbs(usize::MAX, 1, 2);
    }

    #[test]
    fn test_try_check_host_column_alignment() {
        let bytes = crate::alloc_aligned::<u8>(128);
        let shape = VecZnxShape::new(8, 1, 1);
        assert_eq!(shape.try_check_host_column::<i64>(&bytes, 0), Ok(()));
        assert_eq!(
            shape.try_check_host_column::<i64>(&bytes[1..], 0),
            Err("misaligned coefficient storage")
        );
    }

    #[test]
    fn test_checked_scalar_offset_windows_and_overflow() {
        let shape = VecZnxShape::new(16, 3, 5).window_limbs(1, 2, 2).window_coeffs(3, 4);
        assert_eq!(shape.checked_scalar_offset(2, 1), Some((3 * 3 + 2) * 16 + 3));
        assert_eq!(VecZnxShape::new(8, usize::MAX, 3).checked_scalar_offset(0, 2), None);
        assert_eq!(VecZnxShape::new(usize::MAX, 2, 2).checked_scalar_offset(1, 1), None);
    }

    #[test]
    #[should_panic(expected = "VecZnxShape::scalar_offset: scalar offset overflows usize")]
    fn scalar_offset_rejects_overflow() {
        let _ = VecZnxShape::new(usize::MAX, 2, 2).scalar_offset(1, 1);
    }

    #[test]
    #[should_panic(expected = "ZnxView::raw")]
    fn raw_on_window_panics() {
        let v = ramp(8, 1, 1);
        let w = VecZnx::<&[u8], i64>::from_shape(v.data().as_slice(), v.shape().window_coeffs(1, 2));
        let _ = w.raw();
    }
}
