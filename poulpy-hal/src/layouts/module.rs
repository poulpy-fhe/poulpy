#[cfg(feature = "capture")]
use crate::layouts::VecZnxBackendMut;
use std::{marker::PhantomData, ptr::NonNull};

use crate::layouts::{
    Data, Location, MatZnx, PrepareHint, ScalarZnx, VecZnx, VecZnxInfos, VecZnxShape, checked_product, vec_znx_alloc_zeroed,
};
use crate::prng::{PRNG, PRNGId, SamplingPrngs};
use crate::source::{PublicSeed, Source};
use crate::{
    GALOIS_GENERATOR_ROTATION,
    api::{ModuleLogN, ModuleN, ModuleNew},
    oep::{HalSamplingImpl, HalSamplingPrngs},
};

mod sealed {
    pub trait Sealed {}
}

/// Sealed compile-time ring of an operand.
pub trait Ring: sealed::Sealed + Copy + Eq + Send + Sync + 'static {
    /// Ambient cyclotomic order divided by the coefficient dimension.
    const CYCLOTOMIC_ORDER_FACTOR: i64;

    /// Byte naming this ring in a serialized layout header, a stable part of the format: `0` for [`Standard`], `1` for
    /// [`ConjugateInvariant`].
    const WIRE_TAG: u8;

    /// Averages of the degree-`n` product map, see [`ProductMoments`].
    fn product_moments(n: usize) -> ProductMoments;
}

/// Averages `E_c` over the output coefficients `c` of ring products, written
/// with the basis elements `e_k` and the all-ones element `1`. They give the
/// second moment of a product of independent factors with iid coefficients.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProductMoments {
    /// `E_c Sum_{k,m} (e_k e_m)_c^2`, equal to `E_c Sum_k (1 e_k)_c^2`.
    pub weight: f64,
    /// `E_c Sum_{k,m,p} (e_k e_m e_p)_c^2`, equal to `E_c Sum_{k,m} (1 e_k e_m)_c^2`.
    pub triple_weight: f64,
    /// `E_c (1 1)_c`.
    pub sum: f64,
    /// `E_c (1 1)_c^2`.
    pub sum_square: f64,
    /// `E_c (1 1 1)_c`.
    pub triple_sum: f64,
    /// `E_c (1 1)_c (1 1 1)_c`.
    pub sum_triple_sum: f64,
    /// `E_c (1 1 1)_c^2`.
    pub triple_sum_square: f64,
    /// `E_c Sum_k (1 1 e_k)_c^2`.
    pub sum_weight: f64,
    /// `E_c Sum_k (1 e_k)_c (1 1 e_k)_c`.
    pub sum_cross_weight: f64,
}

/// The standard negacyclic ring `Z[X]/(X^N + 1)`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Standard;

/// The conjugate-invariant subring of a degree-doubled negacyclic ring.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConjugateInvariant;

impl sealed::Sealed for Standard {}
impl sealed::Sealed for ConjugateInvariant {}

impl Ring for Standard {
    const CYCLOTOMIC_ORDER_FACTOR: i64 = 2;
    const WIRE_TAG: u8 = 0;

    /// Each product of basis elements is a signed basis element: `(1 1)_c = 2c + 2 - n`.
    fn product_moments(n: usize) -> ProductMoments {
        let n = n as f64;
        ProductMoments {
            weight: n,
            triple_weight: n * n,
            sum: 1.0,
            sum_square: (n * n + 2.0) / 3.0,
            triple_sum: -(n * n - 4.0) / 3.0,
            sum_triple_sum: (n * n + 2.0) / 3.0,
            triple_sum_square: (2.0 * n.powi(4) + 5.0 * n * n + 8.0) / 15.0,
            sum_weight: n * (n * n + 2.0) / 3.0,
            sum_cross_weight: n,
        }
    }
}

impl Ring for ConjugateInvariant {
    const CYCLOTOMIC_ORDER_FACTOR: i64 = 4;
    const WIRE_TAG: u8 = 1;

    /// `(1 1)_0 = 2n - 1` and `(1 1)_c = 2(n - c)`; the other averages are exact
    /// fits to the products, checked against them.
    fn product_moments(n: usize) -> ProductMoments {
        let n = n as f64;
        ProductMoments {
            weight: 2.0 * n - 1.0 / n,
            triple_weight: 4.0 * n * n - 2.0 * n - 3.0 + 2.0 / n,
            sum: n + 1.0 - 1.0 / n,
            sum_square: (4.0 * n * n + 6.0 * n - 10.0 + 3.0 / n) / 3.0,
            triple_sum: (4.0 * n * n + 3.0 * n - 4.0) / 3.0,
            sum_triple_sum: (5.0 * n.powi(3) + 6.0 * n * n - 8.0 * n - 3.0 + 3.0 / n) / 3.0,
            triple_sum_square: (32.0 * n.powi(4) + 30.0 * n.powi(3) - 40.0 * n * n - 30.0 * n + 23.0) / 15.0,
            sum_weight: (8.0 * n.powi(3) + 4.0 * n * n - 14.0 * n + 5.0) / 3.0,
            sum_cross_weight: 2.0 * n * n + n - 2.0,
        }
    }
}

/// The binding of a column produced by a public encoder.
#[cfg(feature = "capture")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EncodedRole {
    /// Fixed by the evaluation program across inputs and keys.
    Constant,
    /// Supplied or recomputed for each input.
    Plaintext,
}

/// Core trait that every backend (CPU, GPU, FPGA, ...) must implement.
///
/// Defines the word types used for the coefficient domain (`ZnxWord`),
/// DFT-domain (`DftWord`) and extended-precision (`BigWord`)
/// representations, as well as the opaque `Handle` type that holds
/// backend-specific precomputed state (e.g. FFT twiddle factors).
///
/// # Safety
///
/// [`destroy`](Backend::destroy) is called during [`Module`] drop and must
/// correctly deallocate the handle without double-free.
#[allow(clippy::missing_safety_doc)]
pub trait Backend: Sized + Sync + Send + PartialEq + Eq {
    /// Smallest ring degree of this backend's layouts outside the coefficient
    /// domain and of the kernels over them.
    ///
    /// A module built at degree `N` serves every power-of-two degree `n` with
    /// `MIN_DEGREE <= n <= N` on those layouts, and every power-of-two `n <= N`
    /// on `VecZnx`, `ScalarZnx` and `MatZnx`. A backend whose kernels process a
    /// fixed number of coefficients per step raises it to the smallest degree
    /// they handle.
    const MIN_DEGREE: usize = 8;

    /// Whether a DFT vector stores each limb as one contiguous block containing
    /// every column, and a range of those blocks is itself a valid DFT vector.
    /// Within a limb, columns are contiguous blocks in column order, each of
    /// size `vec_znx_dft_bytes_of(n, 1, 1)`. This also permits indexed host
    /// zeroing through `VecZnxDft::zero_at`.
    ///
    /// Opting in requires `vec_znx_dft_bytes_of(n, cols, size)` to equal
    /// `size * vec_znx_dft_bytes_of(n, cols, 1)`, including zero at `size == 0`.
    /// Blocks have no size-dependent headers, strides or padding between them.
    /// This permits [`VecZnxDftBackendMut::with_limb_range_mut`](crate::layouts::VecZnxDftBackendMut::with_limb_range_mut)
    /// to reborrow a partial range without copying or changing its representation.
    ///
    /// The default makes no such promise. Other layouts support whole-buffer
    /// views and backend-defined operations, but cannot use partial-range views
    /// or generic indexed zeroing. Reference compositions that require partial
    /// views must opt into this capability explicitly; such backends must supply
    /// their own overrides instead of opting into those reference bodies.
    const DFT_LIMBS_CONTIGUOUS: bool = false;

    /// Task executor selected by this backend.
    type TaskExecutor: crate::execution::TaskExecutor;
    /// Word type for coefficient-domain (small) polynomial representations.
    type ZnxWord: crate::layouts::ZnxWord;
    /// Word type for extended-precision (big) polynomial representations.
    type BigWord: crate::layouts::BigWord;
    /// Word type for DFT-domain (prepared) polynomial representations.
    type DftWord: crate::layouts::DftWord;
    /// Owned backend storage for layouts and scratch.
    ///
    /// This buffer may be host-resident or device-resident. It is intentionally
    /// no longer required to expose direct host byte slices.
    /// Host-resident backends use [`AlignedBuf`](crate::AlignedBuf).
    type OwnedBuf: Data + Send + Sync;
    /// Shared borrowed view into backend-owned storage.
    type BufRef<'a>: Data + Sync
    where
        Self: 'a;
    /// Mutable borrowed view into backend-owned storage.
    type BufMut<'a>: Data + Send
    where
        Self: 'a;
    /// Opaque backend handle type (e.g. precomputed FFT twiddle factors).
    type Handle: 'static;
    /// Residency of this backend's buffers — [`Host`](crate::layouts::Host)
    /// or [`Device`](crate::layouts::Device).
    type Location: Location;

    /// Declares a public column once after successful encoding, before any
    /// operation reads or prepares it. A tracing backend can use the role
    /// to distinguish fixed setup from inputs supplied for this run.
    /// The default implementation does nothing.
    #[cfg(feature = "capture")]
    fn declare_encoded<Rg: Ring>(
        _module: &Module<Self>,
        _role: EncodedRole,
        _base2k: usize,
        _a: &mut VecZnxBackendMut<'_, Self, Rg>,
        _col: usize,
    ) {
    }

    /// A [`Source`] of stream zero of `seed` under `prng`, drawn by this backend's implementation of it, which need
    /// not be the PRNG of `module`. HAL implements no PRNG: a backend implements those it draws under, and refuses
    /// one it does not implement with [`refuse_prng`](crate::prng::refuse_prng).
    fn source(module: &Module<Self>, prng: PRNGId, seed: [u8; 32]) -> Source;

    /// Allocates a backend-owned byte buffer of `len` bytes.
    fn alloc_bytes(len: usize) -> Self::OwnedBuf;
    /// Allocates a zero-initialized backend-owned byte buffer of `len` bytes.
    ///
    /// Backends may override this with a device-native implementation
    /// (e.g. `cudaMemset`-backed allocation). The default implementation
    /// falls back to allocating first and then zero-filling through the
    /// existing host upload path.
    fn alloc_zeroed_bytes(len: usize) -> Self::OwnedBuf {
        let mut buf = Self::alloc_bytes(len);
        let zeros = vec![0u8; len];
        Self::copy_from_host(&mut buf, &zeros);
        buf
    }
    /// Uploads or copies host bytes into backend-owned storage.
    ///
    /// The buffer may be longer than `bytes`; the extra bytes are zero.
    fn from_host_bytes(bytes: &[u8]) -> Self::OwnedBuf;
    /// Copies a host-owned byte buffer into backend-owned storage.
    ///
    /// The buffer may be longer than `bytes`; the extra bytes are zero. The
    /// default body copies through [`Self::from_host_bytes`].
    fn from_bytes(bytes: Vec<u8>) -> Self::OwnedBuf {
        Self::from_host_bytes(&bytes)
    }
    /// Copies the contents of a backend-owned buffer into a fresh host `Vec<u8>`.
    ///
    /// For host backends this is typically a simple clone of the underlying
    /// storage; for device backends it performs a device-to-host download.
    fn to_host_bytes(buf: &Self::OwnedBuf) -> Vec<u8>;
    /// Copies the contents of a backend-owned buffer into a host byte slice.
    ///
    /// `dst.len()` is at most the byte length of `buf`; the first `dst.len()`
    /// bytes are copied.
    fn copy_to_host(buf: &Self::OwnedBuf, dst: &mut [u8]);
    /// Copies a host byte slice into a backend-owned buffer.
    ///
    /// `src.len()` is at most the byte length of `buf`; the bytes past
    /// `src.len()` are zeroed.
    fn copy_from_host(buf: &mut Self::OwnedBuf, src: &[u8]);
    /// Copies a backend-native borrowed view into a host byte slice.
    ///
    /// Unlike [`Self::copy_to_host`], this accepts a view carved from an
    /// arena. Device backends should implement it with a device-to-host copy
    /// from the view's native address.
    ///
    /// `dst.len()` is at most the byte length of `buf`; the first `dst.len()`
    /// bytes are copied.
    fn copy_view_to_host(buf: &Self::BufRef<'_>, dst: &mut [u8]);
    /// Copies a host byte slice into a backend-native mutable borrowed view.
    ///
    /// Unlike [`Self::copy_from_host`], this accepts a view carved from an
    /// arena. Device backends should implement it with a host-to-device copy
    /// to the view's native address.
    ///
    /// `src.len()` is at most the byte length of `buf`; the bytes past
    /// `src.len()` are zeroed.
    fn copy_host_to_view(buf: &mut Self::BufMut<'_>, src: &[u8]);
    /// Zeroes every byte of a mutable view, even when the view is released
    /// right after and never read again.
    ///
    /// A host backend calls [`wipe_bytes`](crate::wipe_bytes): a
    /// plain fill is a dead store the compiler may remove. A device backend
    /// orders the erasure before every later use or release of the storage.
    fn wipe_view(buf: &mut Self::BufMut<'_>);
    /// Returns the number of bytes stored in a backend-owned buffer.
    fn len_bytes(buf: &Self::OwnedBuf) -> usize;
    /// Returns the number of bytes spanned by a shared borrowed view.
    ///
    /// Views are the unit a transfer addresses, so their extent has to be
    /// legible without an owned buffer in hand.
    fn len_bytes_ref(buf: &Self::BufRef<'_>) -> usize;
    /// Returns the number of bytes spanned by a mutable borrowed view.
    fn len_bytes_mut(buf: &Self::BufMut<'_>) -> usize;
    /// Checks a coefficient or big-word column without reading it or issuing device work.
    /// `W` is the corresponding `ZnxWord` or `BigWord`. The caller checks the logical
    /// column index. Override this method for alignment, address limits or custom
    /// layouts so both fallible and panicking checks use the same storage rules.
    ///
    /// # Errors
    ///
    /// Returns the storage diagnostic for an inaccessible column, including overflow.
    fn try_check_znx_column<W>(view: &Self::BufRef<'_>, shape: VecZnxShape, col: usize) -> Result<(), &'static str> {
        shape.try_check_column_bytes::<W>(col, Self::len_bytes_ref(view))
    }

    /// Enforces [`Self::try_check_znx_column`] after the caller checked the logical shape. Put custom checks
    /// in the fallible method. A storage adapter may forward both methods to its base backend.
    ///
    /// # Panics
    ///
    /// If the column cannot be accessed through this view.
    fn check_znx_column<W>(view: &Self::BufRef<'_>, shape: VecZnxShape, col: usize) {
        Self::try_check_znx_column::<W>(view, shape, col).unwrap_or_else(|message| panic!("{message}"));
    }

    /// Borrows a shared backend-native view over an owned buffer.
    fn view(buf: &Self::OwnedBuf) -> Self::BufRef<'_>;
    /// Reborrows an existing shared backend-native view.
    fn view_ref<'a, 'b>(buf: &'a Self::BufRef<'b>) -> Self::BufRef<'a>
    where
        Self: 'b;
    /// Reborrows a mutable backend-native view as a shared backend-native view.
    fn view_ref_mut<'a, 'b>(buf: &'a Self::BufMut<'b>) -> Self::BufRef<'a>
    where
        Self: 'b;
    /// Reborrows an existing mutable backend-native view.
    fn view_mut_ref<'a, 'b>(buf: &'a mut Self::BufMut<'b>) -> Self::BufMut<'a>
    where
        Self: 'b;
    /// Borrows a mutable backend-native view over an owned buffer.
    fn view_mut(buf: &mut Self::OwnedBuf) -> Self::BufMut<'_>;
    /// Borrows a shared sub-region of an owned buffer.
    fn region(buf: &Self::OwnedBuf, offset: usize, len: usize) -> Self::BufRef<'_>;
    /// Borrows a mutable sub-region of an owned buffer.
    fn region_mut(buf: &mut Self::OwnedBuf, offset: usize, len: usize) -> Self::BufMut<'_>;
    /// Reborrows a shared sub-region of an existing shared backend-native view.
    fn region_ref<'a, 'b>(buf: &'a Self::BufRef<'b>, offset: usize, len: usize) -> Self::BufRef<'a>
    where
        Self: 'b;
    /// Reborrows a shared sub-region of an existing mutable backend-native view.
    fn region_ref_mut<'a, 'b>(buf: &'a Self::BufMut<'b>, offset: usize, len: usize) -> Self::BufRef<'a>
    where
        Self: 'b;
    /// Reborrows a mutable sub-region of an existing mutable backend-native view.
    fn region_mut_ref<'a, 'b>(buf: &'a mut Self::BufMut<'b>, offset: usize, len: usize) -> Self::BufMut<'a>
    where
        Self: 'b;
    /// Bytes size of `ZnxWord`.
    fn size_of_znx_word() -> usize {
        size_of::<Self::ZnxWord>()
    }
    /// Bytes size of `BigWord`.
    fn size_of_big_word() -> usize {
        size_of::<Self::BigWord>()
    }
    /// Bytes size of `DftWord`.
    fn size_of_dft_word() -> usize {
        size_of::<Self::DftWord>()
    }

    /// Required alignment (in bytes) for scratch-arena carved regions.
    ///
    /// Default to 64 (one CPU cache line). Device backends should override this
    /// to match their native memory alignment requirement (e.g. 128 for CUDA,
    /// 256 for ROCm). `ScratchArena::align_up` uses this constant so that
    /// carved regions satisfy both alignment and SIMD requirements.
    const SCRATCH_ALIGN: usize = 64;

    /// `len` rounded up to the next multiple of [`Self::SCRATCH_ALIGN`].
    ///
    /// Every region carved from a [`ScratchArena`](crate::layouts::ScratchArena)
    /// starts at an aligned offset, so a `_tmp_bytes` formula that adds the
    /// scratch of a nested call to a temporary of its own has to round the
    /// temporary with this first. Without it the sum is short by up to
    /// `SCRATCH_ALIGN - 1` bytes whenever the temporary is not itself a
    /// multiple of the alignment, and the nested take panics.
    fn scratch_aligned(len: usize) -> usize {
        let rem = len % Self::SCRATCH_ALIGN;
        if rem == 0 {
            len
        } else {
            len.checked_add(Self::SCRATCH_ALIGN - rem)
                .expect("scratch alignment overflows usize")
        }
    }

    /// Byte size of a [`crate::layouts::VecZnx`] buffer.
    /// For coefficient scratch, `n` can be the visible width of a window.
    fn vec_znx_bytes_of(n: usize, cols: usize, size: usize) -> usize {
        checked_product(&[n, cols, size, Self::size_of_znx_word()], "VecZnx byte size")
    }
    /// Byte size of a [`crate::layouts::ScalarZnx`] buffer.
    fn scalar_znx_bytes_of(n: usize, cols: usize) -> usize {
        checked_product(&[n, cols, Self::size_of_znx_word()], "ScalarZnx byte size")
    }
    /// Byte size of a [`crate::layouts::MatZnx`] buffer.
    fn mat_znx_bytes_of(n: usize, rows: usize, cols_in: usize, cols_out: usize, size: usize) -> usize {
        checked_product(
            &[rows, cols_in, Self::vec_znx_bytes_of(n, cols_out, size)],
            "MatZnx byte size",
        )
    }
    /// Byte size of a [`crate::layouts::VecZnxDft`] buffer.
    fn vec_znx_dft_bytes_of(n: usize, cols: usize, size: usize) -> usize {
        checked_product(&[n, cols, size, Self::size_of_dft_word()], "VecZnxDft byte size")
    }
    /// Byte size of a [`crate::layouts::VecZnxBig`] buffer.
    fn vec_znx_big_bytes_of(n: usize, cols: usize, size: usize) -> usize {
        checked_product(&[n, cols, size, Self::size_of_big_word()], "VecZnxBig byte size")
    }
    /// Byte size of a [`crate::layouts::SvpPPol`] buffer in the representation `hint` selects.
    fn svp_ppol_bytes_of(n: usize, cols: usize, _hint: PrepareHint) -> usize {
        checked_product(&[n, cols, Self::size_of_dft_word()], "SvpPPol byte size")
    }
    /// Byte size of a [`crate::layouts::VmpPMat`] buffer in the representation `hint` selects.
    fn vmp_pmat_bytes_of(n: usize, rows: usize, cols_in: usize, cols_out: usize, size: usize, _hint: PrepareHint) -> usize {
        checked_product(
            &[n, rows, cols_in, cols_out, size, Self::size_of_dft_word()],
            "VmpPMat byte size",
        )
    }
    /// Byte size of a [`crate::layouts::CnvPVecL`] buffer in the representation `hint` selects.
    fn cnv_pvec_left_bytes_of(n: usize, cols: usize, size: usize, _hint: PrepareHint) -> usize {
        checked_product(&[n, cols, size, Self::size_of_dft_word()], "CnvPVecL byte size")
    }
    /// Byte size of a [`crate::layouts::CnvPVecR`] buffer in the representation `hint` selects.
    fn cnv_pvec_right_bytes_of(n: usize, cols: usize, size: usize, _hint: PrepareHint) -> usize {
        checked_product(&[n, cols, size, Self::size_of_dft_word()], "CnvPVecR byte size")
    }
    /// Deallocates a backend handle.
    ///
    /// # Safety
    ///
    /// `handle` must be a valid, non-dangling pointer that was previously
    /// returned by the backend's allocation routine. Must not be called
    /// more than once on the same handle.
    unsafe fn destroy(handle: NonNull<Self::Handle>);
}

/// Largest ring degree a [`Module`] accepts, on the standard and the
/// conjugate-invariant ring alike.
pub const MAX_RING_DEGREE: u64 = 1 << 17;

/// A `Module` pairs a maximum ring degree `N` (always a power of two) with a
/// backend-specific handle that holds any required precomputed state. All
/// [`api`](crate::api) trait methods are dispatched through this type.
/// Every operation serves operands of either ring and of any power-of-two degree `n` with
/// `B::MIN_DEGREE <= n <= N`, read from the operands, coefficient-domain operands from degree 1;
/// the handle holds the transform tables of every degree from `B::MIN_DEGREE` on both rings, all
/// built at construction.
/// Allocation takes the degree explicitly.
///
/// The module **owns** its handle; dropping the `Module` calls
/// [`Backend::destroy`].
///
/// `N` is at most [`MAX_RING_DEGREE`] on every ring.
#[repr(C)]
pub struct Module<B: Backend> {
    ptr: NonNull<B::Handle>,
    n: u64,
    source_prng: PRNGId,
    sampling: SamplingPrngs,
    _marker: PhantomData<B>,
}

unsafe impl<B: Backend> Sync for Module<B> {}
unsafe impl<B: Backend> Send for Module<B> {}

impl<B: Backend> Module<B> {
    /// Selects a radix through [`MaxBase2k`](super::MaxBase2k),
    /// without constructing a module, for degree-`n` operands of ring `Rg`,
    /// whose product map the model counts. `products` counts accumulated polynomial
    /// products; `failure_bits` targets `2^(-failure_bits)` over one output.
    /// Set `squaring` if any term is a square; `products` still counts actual
    /// terms (one for a single square). Otherwise all operands are independent.
    ///
    /// Returns 0 if no positive radix fits.
    /// The cap is the coefficient word width minus two bits. Reserve
    /// coefficient-domain addition headroom separately. For `m` outputs, add
    /// `ceil(log2(m))` to the target to allocate a total failure budget.
    ///
    /// Current NTT and FFT64 models assume independent centered uniform
    /// coefficients within each input and independent inputs across terms.
    /// `squaring` allows equal operands within a term.
    /// Their Gaussian failure estimates are not guarantees; other correlations,
    /// including operand reuse across terms, require a separate model.
    ///
    /// # Panics
    /// Panics unless `n` is a power of two at least [`Backend::MIN_DEGREE`],
    /// and `products` and `failure_bits` are positive.
    #[inline]
    pub fn max_base2k<Rg: Ring>(n: usize, products: usize, failure_bits: usize, squaring: bool) -> usize
    where
        B: super::MaxBase2k,
    {
        assert!(n.is_power_of_two(), "n must be a power of two");
        assert!(n >= B::MIN_DEGREE, "n is below the backend's minimum degree");
        assert!(products > 0, "products must be positive");
        assert!(failure_bits > 0, "failure_bits must be positive");
        B::max_base2k::<Rg>(n, products, failure_bits, squaring)
    }

    /// Largest radix for exact CRT reconstruction of a sum of `products`
    /// degree-`n` products, allowing arbitrary reuse and fixed operands. Each
    /// coefficient has magnitude at most `2^(base2k-1)`. Returns zero if no
    /// radix fits and `None` if the representation has no known CRT modulus.
    ///
    /// # Panics
    /// Unless `n` is a supported power of two and `products` is positive.
    pub fn max_base2k_bounded<Rg: Ring>(n: usize, products: usize) -> Option<usize> {
        use super::{DftWord, ZnxWord};
        assert!(n.is_power_of_two() && n >= B::MIN_DEGREE && products > 0);
        let half = B::DftWord::crt_modulus()? / 2;
        let weight = if Rg::CYCLOTOMIC_ORDER_FACTOR == ConjugateInvariant::CYCLOTOMIC_ORDER_FACTOR {
            4 * n as u128 - 3
        } else {
            n as u128
        };
        let room = half / weight / products as u128;
        let bits = room.checked_ilog2().map_or(0, |log| 1 + log as usize / 2);
        Some(bits.min(B::ZnxWord::BITS.saturating_sub(2)))
    }

    /// As [`Self::max_base2k`], for `products` terms of which only `squares` are
    /// squares ([`MaxBase2k::max_base2k_squares`](super::MaxBase2k::max_base2k_squares)).
    ///
    /// # Panics
    /// As [`Self::max_base2k`], and unless `squares <= products`.
    #[inline]
    pub fn max_base2k_squares<Rg: Ring>(n: usize, products: usize, squares: usize, failure_bits: usize) -> usize
    where
        B: super::MaxBase2k,
    {
        assert!(n.is_power_of_two(), "n must be a power of two");
        assert!(n >= B::MIN_DEGREE, "n is below the backend's minimum degree");
        assert!(products > 0, "products must be positive");
        assert!(squares <= products, "squares are counted among the products");
        assert!(failure_bits > 0, "failure_bits must be positive");
        B::max_base2k_squares::<Rg>(n, products, squares, failure_bits)
    }

    /// Creates a backend module for ring degree `N`.
    #[inline]
    pub fn new(n: u64) -> Self
    where
        Self: crate::api::ModuleNew<B>,
    {
        crate::api::ModuleNew::new(n)
    }

    /// Uses `P` for the default source and all three sampling families.
    ///
    /// # Panics
    ///
    /// Before constructing the module if the backend cannot dispatch ordinary draws under `P::ID`,
    /// or if the degree is unsupported.
    pub fn with_prng<P: PRNG>(n: u64) -> Self
    where
        Self: ModuleNew<B>,
        B: HalSamplingImpl<P>,
    {
        B::prepare_module_prng();
        let mut module = <Self as ModuleNew<B>>::new(n);
        module.source_prng = P::ID;
        module.sampling = SamplingPrngs::all(P::ID);
        module
    }

    /// Uses the default ChaCha8 source and the given sampling generators.
    ///
    /// # Panics
    ///
    /// As in [`Self::with_prngs`].
    pub fn with_sampling_prngs(n: u64, sampling: SamplingPrngs) -> Self
    where
        Self: ModuleNew<B>,
        B: HalSamplingPrngs,
    {
        Self::with_prngs(n, PRNGId::ChaCha8, sampling)
    }

    /// Selects the default source independently of the three coefficient samplers.
    /// Validates and prepares each distinct PRNG before creating the backend handle.
    ///
    /// # Panics
    ///
    /// If any selected PRNG or the degree is unsupported.
    pub fn with_prngs(n: u64, source: PRNGId, sampling: SamplingPrngs) -> Self
    where
        Self: ModuleNew<B>,
        B: HalSamplingPrngs,
    {
        let ids = [source, sampling.uniform, sampling.noise, sampling.secret];
        for (i, &id) in ids.iter().enumerate() {
            if !ids[..i].contains(&id) {
                B::prepare_prng_id(id);
            }
        }
        let mut module = <Self as ModuleNew<B>>::new(n);
        module.source_prng = source;
        module.sampling = sampling;
        module
    }

    /// Creates a module from a [`NonNull`] backend handle.
    ///
    /// # Safety
    ///
    /// `ptr` must point to a valid, fully initialized backend handle whose
    /// lifetime is transferred to this `Module` (it will be destroyed on drop).
    #[allow(clippy::missing_safety_doc)]
    #[inline]
    pub unsafe fn from_nonnull(ptr: NonNull<B::Handle>, n: u64) -> Self {
        assert!(n.is_power_of_two(), "n must be a power of two, got {n}");
        assert!(
            n <= MAX_RING_DEGREE,
            "ring degree {n} exceeds the supported maximum {MAX_RING_DEGREE}"
        );
        Self {
            ptr,
            n,
            source_prng: PRNGId::ChaCha8,
            sampling: SamplingPrngs::default(),
            _marker: PhantomData,
        }
    }

    /// Construct from a raw pointer managed elsewhere.
    /// SAFETY: `ptr` must be non-null and remain valid for the lifetime of this Module.
    #[inline]
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn from_raw_parts(ptr: *mut B::Handle, n: u64) -> Self {
        assert!(n.is_power_of_two(), "n must be a power of two, got {n}");
        assert!(
            n <= MAX_RING_DEGREE,
            "ring degree {n} exceeds the supported maximum {MAX_RING_DEGREE}"
        );
        Self {
            ptr: NonNull::new(ptr).expect("null module ptr"),
            n,
            source_prng: PRNGId::ChaCha8,
            sampling: SamplingPrngs::default(),
            _marker: PhantomData,
        }
    }

    /// Returns the raw pointer to the backend handle.
    #[allow(clippy::missing_safety_doc)]
    #[inline]
    pub unsafe fn ptr(&self) -> *mut <B as Backend>::Handle {
        self.ptr.as_ptr()
    }

    /// Returns the largest ring degree `N` the module serves.
    #[inline]
    pub fn n(&self) -> usize {
        self.n as usize
    }

    /// Returns the default generator of [`Self::source`].
    #[inline]
    pub fn prng(&self) -> PRNGId {
        self.source_prng
    }

    /// Returns the generators that expand seeds into coefficients.
    #[inline]
    pub fn sampling_prngs(&self) -> SamplingPrngs {
        self.sampling
    }

    /// Opens stream zero of `seed` under the module's default source PRNG.
    ///
    /// # Panics
    ///
    /// If the backend cannot open sources, as on a storage-only backend.
    pub fn source(&self, seed: [u8; 32]) -> Source {
        self.source_under(self.source_prng, seed)
    }

    /// Opens stream zero under `prng`. This selects the stream of seeds only.
    /// The module's sampling families still determine how to expand those seeds.
    ///
    /// # Panics
    ///
    /// If the backend does not implement `prng`.
    pub fn source_under(&self, prng: PRNGId, seed: [u8; 32]) -> Source {
        B::source(self, prng, seed)
    }

    /// Opens a reproducible mask stream for a protocol storing only the public seed.
    /// Both the seed stream and every uniform column use ChaCha8 on every module.
    ///
    /// # Panics
    ///
    /// If the backend cannot open a ChaCha8 source.
    pub fn public_mask_source(&self, seed: PublicSeed) -> Source {
        let prng = PRNGId::ChaCha8;
        let mut source = self.source_under(prng, *seed.as_bytes());
        source.mask_prng = Some(prng);
        source
    }

    /// Generator a uniform fill must use for the column seed drawn from `source`.
    #[inline]
    pub fn uniform_prng(&self, source: &Source) -> PRNGId {
        source.mask_prng.unwrap_or(self.sampling.uniform)
    }

    /// Same as [`Self::n`].
    #[inline]
    pub fn max_n(&self) -> usize {
        self.n()
    }

    /// Allocates a zero-initialized backend-owned [`ScalarZnx`] of degree `n`.
    #[inline]
    pub fn scalar_znx_alloc<Rg: Ring>(&self, n: usize, cols: usize) -> ScalarZnx<B::OwnedBuf, B::ZnxWord, Rg> {
        let len = B::scalar_znx_bytes_of(n, cols);
        let bytes = B::alloc_zeroed_bytes(len);
        ScalarZnx::from_data(bytes, n, cols)
    }

    /// Allocates a zero-initialized backend-owned [`VecZnx`] of degree `n`.
    #[inline]
    pub fn vec_znx_alloc<Rg: Ring>(&self, n: usize, cols: usize, size: usize) -> VecZnx<B::OwnedBuf, B::ZnxWord, Rg> {
        vec_znx_alloc_zeroed::<B, Rg>(n, cols, size)
    }

    /// Returns the byte size of a [`VecZnx`] of degree `n`.
    #[inline]
    pub fn vec_znx_bytes_of(&self, n: usize, cols: usize, size: usize) -> usize {
        B::vec_znx_bytes_of(n, cols, size)
    }

    /// Allocates a zero-initialized backend-owned [`MatZnx`] of degree `n`.
    #[inline]
    pub fn mat_znx_alloc<Rg: Ring>(
        &self,
        n: usize,
        rows: usize,
        cols_in: usize,
        cols_out: usize,
        size: usize,
    ) -> MatZnx<B::OwnedBuf, B::ZnxWord, Rg> {
        let len = B::mat_znx_bytes_of(n, rows, cols_in, cols_out, size);
        let bytes = B::alloc_zeroed_bytes(len);
        MatZnx::from_data(bytes, n, rows, cols_in, cols_out, size)
    }

    /// Returns the raw pointer to the backend handle.
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut B::Handle {
        self.ptr.as_ptr()
    }

    /// Returns `log2(N)`.
    #[inline]
    pub fn log_n(&self) -> usize {
        (usize::BITS - (self.n() - 1).leading_zeros()) as _
    }

    /// Reinterprets this `Module<B>` as a `Module<Other>` sharing the same
    /// backend `Handle` type.
    ///
    /// This is a zero-cost view used to forward API calls to a compatible
    /// source backend without rebuilding the handle.
    #[inline]
    pub fn reinterpret<Other>(&self) -> &Module<Other>
    where
        Other: Backend<Handle = B::Handle>,
    {
        // Safety: Module is #[repr(C)] and only contains a NonNull<Handle>,
        // a u64, a PRNGId, SamplingPrngs and a ZST PhantomData. When `Handle` matches, the layout is identical.
        unsafe { &*(self as *const Self as *const Module<Other>) }
    }

    /// Mutable version of [`Module::reinterpret`].
    #[inline]
    pub fn reinterpret_mut<Other>(&mut self) -> &mut Module<Other>
    where
        Other: Backend<Handle = B::Handle>,
    {
        // Safety: see Module::reinterpret.
        unsafe { &mut *(self as *mut Self as *mut Module<Other>) }
    }
}

/// Returns the ambient cyclotomic order of ring `Rg` at the module's maximum degree `N`.
pub trait CyclotomicOrder
where
    Self: ModuleN,
{
    /// `2N` on [`Standard`], `4N` on [`ConjugateInvariant`].
    fn cyclotomic_order<Rg: Ring>(&self) -> i64 {
        Rg::CYCLOTOMIC_ORDER_FACTOR * self.n() as i64
    }
}

impl<BE: Backend> ModuleLogN for Module<BE> where Self: ModuleN {}

impl<BE: Backend> CyclotomicOrder for Module<BE> {}

/// Asserts that a module of degree `module_n` serves operands of degree `n`.
///
/// `n` must be a power of two with `BE::MIN_DEGREE <= n <= module_n`. A kernel
/// over a layout outside the coefficient domain calls this once at entry with
/// the degree it read from its operands.
#[inline]
pub fn check_degree<BE: Backend>(module_n: usize, n: usize) {
    assert!(
        n.is_power_of_two() && n >= BE::MIN_DEGREE && n <= module_n,
        "degree is not served by the module: it must be a power of two between the backend's minimum degree and the module's"
    );
}

/// Asserts that an operand of degree `n` in an embedding slot embeds into a result of degree `res_n`: `n` is a power
/// of two dividing `res_n`.
///
/// A kernel with an embedding slot calls this once at entry, so that the kernels calling it refuse with one message.
#[inline]
pub fn check_embedded_degree(res_n: usize, n: usize) {
    assert!(
        n.is_power_of_two() && n <= res_n && res_n.is_multiple_of(n),
        "operand degree does not embed into the result degree"
    );
}

/// As [`check_embedded_degree`], for an operand given by its view or its [`VecZnxShape`]: one of another degree than
/// `res_n` must also be dense, since a window of coefficients is not a polynomial of its own degree. At equal degrees
/// nothing embeds and every shape is accepted.
#[inline]
pub fn check_embedded_operand(res_n: usize, a: &(impl VecZnxInfos + ?Sized)) {
    if a.n() != res_n {
        assert!(a.is_dense(), "operand degree does not embed into the result degree");
        check_embedded_degree(res_n, a.n());
    }
}

/// Computes [`GALOIS_GENERATOR_ROTATION`]`^|generator| * sign(generator) mod cyclotomic_order`.
///
/// Returns `1` when `generator == 0`.
///
/// # Panics
///
/// Asserts that `cyclotomic_order` is a positive power of two.
#[inline(always)]
pub fn galois_element(generator: i64, cyclotomic_order: i64) -> i64 {
    assert!(
        cyclotomic_order > 0 && (cyclotomic_order as u64).is_power_of_two(),
        "cyclotomic_order must be a power of two, got {cyclotomic_order}"
    );

    if generator == 0 {
        return 1;
    }

    let g_exp: u64 = mod_exp_u64(GALOIS_GENERATOR_ROTATION, generator.unsigned_abs() as usize) & (cyclotomic_order - 1) as u64;
    g_exp as i64 * generator.signum()
}

/// Whether `p` is a Galois element modulo `cyclotomic_order`, as [`galois_element`] returns them: odd, with
/// `|p| < cyclotomic_order`.
#[inline]
pub fn is_galois_element(p: i64, cyclotomic_order: i64) -> bool {
    p & 1 == 1 && p.unsigned_abs() < cyclotomic_order.unsigned_abs()
}

/// Maps a set of slot rotations to the distinct Galois elements whose
/// automorphism keys realize them: drops the identity (`0`) rotation, applies
/// [`galois_element`], and returns the result sorted and de-duplicated.
///
/// Shared by the linear-transformation / DFT layers, which all need "the Galois
/// keys required by these rotations" and would otherwise each re-spell the
/// filter/map/sort/dedup.
pub fn galois_elements_from_rotations(rotations: impl IntoIterator<Item = i64>, cyclotomic_order: i64) -> Vec<i64> {
    let mut gal_els: Vec<i64> = rotations
        .into_iter()
        .filter(|&rot| rot != 0)
        .map(|rot| galois_element(rot, cyclotomic_order))
        .collect();
    gal_els.sort_unstable();
    gal_els.dedup();
    gal_els
}

/// Galois group operations using the module's ambient cyclotomic order.
///
/// The ambient Galois group acts on polynomials via the automorphisms
/// `X -> X^k` for odd `k`. This trait provides methods to compute
/// Galois elements and their inverses from a signed generator exponent.
pub trait GaloisElement
where
    Self: CyclotomicOrder,
{
    /// Returns [`GALOIS_GENERATOR_ROTATION`]`^|generator| * sign(generator) mod cyclotomic_order`.
    fn galois_element<Rg: Ring>(&self, generator: i64) -> i64 {
        galois_element(generator, self.cyclotomic_order::<Rg>())
    }

    /// Returns the inverse of `gal_el` modulo the ambient cyclotomic order.
    ///
    /// # Panics
    ///
    /// Panics if `gal_el == 0`.
    fn galois_element_inv<Rg: Ring>(&self, gal_el: i64) -> i64 {
        if gal_el == 0 {
            panic!("cannot invert 0")
        }

        let order: i64 = self.cyclotomic_order::<Rg>();
        let g_exp: u64 = mod_exp_u64(gal_el.unsigned_abs(), (order - 1) as usize) & (order - 1) as u64;
        g_exp as i64 * gal_el.signum()
    }
}

impl<BE: Backend> GaloisElement for Module<BE> where Self: CyclotomicOrder {}

impl<B: Backend> Drop for Module<B> {
    fn drop(&mut self) {
        unsafe { B::destroy(self.ptr) }
    }
}

/// Computes `x^e mod 2^64` using square-and-multiply with wrapping arithmetic.
pub fn mod_exp_u64(x: u64, e: usize) -> u64 {
    let mut y: u64 = 1;
    let mut x_pow: u64 = x;
    let mut exp = e;
    while exp > 0 {
        if exp & 1 == 1 {
            y = y.wrapping_mul(x_pow);
        }
        x_pow = x_pow.wrapping_mul(x_pow);
        exp >>= 1;
    }
    y
}

#[cfg(test)]
mod degree_tests {
    use super::{check_degree, check_embedded_degree, check_embedded_operand};

    use crate::{
        layouts::{HostBytesBackend, VecZnxShape},
        test_suite::assert_refused,
    };

    #[test]
    fn test_check_embedded_degree_accepts_power_of_two_divisors() {
        check_embedded_degree(256, 256);
        check_embedded_degree(256, 1);
        check_embedded_degree(256, 64);
    }

    #[test]
    #[should_panic(expected = "operand degree does not embed into the result degree")]
    fn test_check_embedded_degree_rejects_larger_operand() {
        check_embedded_degree(256, 512);
    }

    #[test]
    #[should_panic(expected = "operand degree does not embed into the result degree")]
    fn test_check_embedded_degree_rejects_non_power_of_two() {
        check_embedded_degree(256, 24);
    }

    #[test]
    #[should_panic(expected = "operand degree does not embed into the result degree")]
    fn test_check_embedded_degree_rejects_non_divisor() {
        check_embedded_degree(24, 16);
    }

    #[test]
    fn test_check_embedded_operand_refuses_windows_of_another_degree() {
        let dense = VecZnxShape::new(8, 2, 3);
        check_embedded_operand(16, &dense);
        check_embedded_operand(8, &dense);
        check_embedded_operand(3, &dense.window_coeffs(1, 3));
        for (res_n, a) in [(16, dense.window_coeffs(0, 4)), (4, dense), (12, dense)] {
            assert_refused("operand degree does not embed into the result degree", || {
                check_embedded_operand(res_n, &a);
            });
        }
    }

    #[test]
    fn check_degree_accepts_powers_of_two_between_floor_and_module() {
        check_degree::<HostBytesBackend>(256, 256);
        check_degree::<HostBytesBackend>(256, 8);
        check_degree::<HostBytesBackend>(256, 64);
    }

    #[test]
    #[should_panic(expected = "degree is not served by the module")]
    fn check_degree_rejects_above_module() {
        check_degree::<HostBytesBackend>(256, 512);
    }

    #[test]
    #[should_panic(expected = "degree is not served by the module")]
    fn check_degree_rejects_below_floor() {
        check_degree::<HostBytesBackend>(256, 4);
    }

    #[test]
    #[should_panic(expected = "degree is not served by the module")]
    fn check_degree_rejects_non_power_of_two() {
        check_degree::<HostBytesBackend>(256, 24);
    }
}

#[cfg(test)]
mod product_moments_tests {
    use super::{ConjugateInvariant, ProductMoments, Ring, Standard};

    /// The averages from dense products, `basis(k, m)` giving `e_k e_m`.
    fn brute_force(n: usize, basis: impl Fn(usize, usize) -> Vec<(usize, i64)>) -> ProductMoments {
        let mul = |a: &[i64], b: &[i64]| {
            let mut out = vec![0i64; n];
            for (k, x) in a.iter().enumerate().filter(|(_, x)| **x != 0) {
                for (m, y) in b.iter().enumerate().filter(|(_, y)| **y != 0) {
                    for (c, v) in basis(k, m) {
                        out[c] += x * y * v;
                    }
                }
            }
            out
        };
        let e = |k: usize| (0..n).map(|i| i64::from(i == k)).collect::<Vec<_>>();
        let square = |v: &[i64]| v.iter().map(|x| x * x).sum::<i64>();
        let one = vec![1i64; n];
        let t = mul(&one, &one);
        let t3 = mul(&one, &t);
        // Sums over c of: (1 e_k)^2, (1 1 e_k)^2, (1 e_k)(1 1 e_k), (e_k e_m)^2,
        // (e_k e_m e_p)^2 and (1 e_k e_m)^2.
        let mut acc = [0i64; 6];
        for k in 0..n {
            let (one_e, t_e) = (mul(&one, &e(k)), mul(&t, &e(k)));
            acc[0] += square(&one_e);
            acc[1] += square(&t_e);
            acc[2] += one_e.iter().zip(&t_e).map(|(a, b)| a * b).sum::<i64>();
            for m in 0..n {
                let pair = mul(&e(k), &e(m));
                acc[3] += square(&pair);
                acc[4] += (0..n).map(|p| square(&mul(&pair, &e(p)))).sum::<i64>();
                acc[5] += square(&mul(&one, &pair));
            }
        }
        assert_eq!(acc[0], acc[3], "Sum_k (1 e_k)^2 averages to the weight");
        assert_eq!(acc[4], acc[5], "Sum_km (1 e_k e_m)^2 averages to the triple weight");
        let mean = |x: i64| x as f64 / n as f64;
        ProductMoments {
            weight: mean(acc[3]),
            triple_weight: mean(acc[4]),
            sum: mean(t.iter().sum()),
            sum_square: mean(square(&t)),
            triple_sum: mean(t3.iter().sum()),
            sum_triple_sum: mean(t.iter().zip(&t3).map(|(a, b)| a * b).sum()),
            triple_sum_square: mean(square(&t3)),
            sum_weight: mean(acc[1]),
            sum_cross_weight: mean(acc[2]),
        }
    }

    fn assert_close(have: ProductMoments, want: ProductMoments, n: usize) {
        let fields = |m: ProductMoments| {
            [
                m.weight,
                m.triple_weight,
                m.sum,
                m.sum_square,
                m.triple_sum,
                m.sum_triple_sum,
                m.triple_sum_square,
                m.sum_weight,
                m.sum_cross_weight,
            ]
        };
        for (have, want) in fields(have).into_iter().zip(fields(want)) {
            assert!((have - want).abs() <= 1e-9 * want.abs().max(1.0), "n={n}: {have} vs {want}");
        }
    }

    #[test]
    fn product_moments_match_the_products() {
        for n in [8, 16] {
            let negacyclic = brute_force(n, |k, m| vec![if k + m < n { (k + m, 1) } else { (k + m - n, -1) }]);
            assert_close(negacyclic, Standard::product_moments(n), n);
            // `a_0 + Sum_k a_k (X^k + X^-k)` in `Z[X]/(X^2n + 1)`.
            let pair = |j: usize| match j {
                0 => vec![(0, 2)],
                j if j < n => vec![(j, 1)],
                j if j == n => vec![],
                j => vec![(2 * n - j, -1)],
            };
            let invariant = brute_force(n, |k, m| match (k, m) {
                (0, m) => vec![(m, 1)],
                (k, 0) => vec![(k, 1)],
                (k, m) => [pair(k + m), pair(k.abs_diff(m))].concat(),
            });
            assert_close(invariant, ConjugateInvariant::product_moments(n), n);
        }
    }
}
