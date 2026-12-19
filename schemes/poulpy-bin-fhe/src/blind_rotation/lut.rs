use poulpy_core::api::TransferInto;
use poulpy_core::layouts::{Base2K, Degree, GLWE, GLWEAlloc, GLWEInfos, LWEInfos, ModuleCoreAlloc, Rank, TorusPrecision};
#[cfg(feature = "capture")]
use poulpy_hal::layouts::{Backend, EncodedRole, Module, VecZnxToBackendMut};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Data, ZnxWord};

/// Specifies in which direction the LUT is rotated by the LWE constant term
/// during blind rotation.
///
/// By default (`Left`) the rotation is by `X^{-dec(lwe)}`, which is the
/// standard convention for blind rotation: decoding the result at the constant
/// coefficient yields `f(dec(lwe))`.  Setting `Right` reverses the sign of the
/// LWE constant-term contribution, which is useful when the encryption of the
/// exponent is desired instead of the function value (as in circuit
/// bootstrapping's `execute_to_exponent` mode).
#[derive(Debug, Clone, Copy)]
pub enum LookUpTableRotationDirection {
    /// Rotate by `X^{-dec(lwe)}` (standard).
    Left,
    /// Rotate by `X^{+dec(lwe)}` (reversed).
    Right,
}

/// Plain-old-data descriptor used to allocate a [`LookupTable<BE::OwnedBuf, BE::ZnxWord>`].
///
/// All fields are public and must be consistent:
/// - `n` is the GLWE polynomial degree.
/// - `extension_factor` must be a non-zero power of two; a value of 1
///   yields the classical single-polynomial LUT, larger values split the
///   table across `extension_factor` polynomials giving an effective domain
///   size of `n × extension_factor`.
/// - `k` is the torus precision (total number of message bits).
/// - `base2k` is the decomposition base (number of bits per limb).
pub struct LookUpTableLayout {
    pub n: Degree,
    pub extension_factor: usize,
    pub k: TorusPrecision,
    pub base2k: Base2K,
}

/// Accessor trait for the dimensional parameters of a lookup table or its
/// descriptor.
///
/// Implemented by both [`LookUpTableLayout`] and [`LookupTable<BE::OwnedBuf, BE::ZnxWord>`].
pub trait LookupTableInfos {
    /// GLWE polynomial degree `N`.
    fn n(&self) -> Degree;
    /// Number of polynomials the LUT is split across (must be a power of two).
    fn extension_factor(&self) -> usize;
    /// Total torus precision `k` (message bits).
    fn k(&self) -> TorusPrecision;
    /// Decomposition base (bits per limb).
    fn base2k(&self) -> Base2K;
    /// Number of limbs: `ceil(k / base2k)`.
    fn size(&self) -> usize;
}

impl LookupTableInfos for LookUpTableLayout {
    fn base2k(&self) -> Base2K {
        self.base2k
    }

    fn extension_factor(&self) -> usize {
        self.extension_factor
    }

    fn k(&self) -> TorusPrecision {
        self.k
    }

    fn size(&self) -> usize {
        self.k().as_usize().div_ceil(self.base2k().as_usize())
    }

    fn n(&self) -> Degree {
        self.n
    }
}

/// An encoded lookup table ready for use in blind rotation.
///
/// A `LookupTable<BE::OwnedBuf, BE::ZnxWord>` stores a function `f : Z_{domain_size} -> T_q` encoded as
/// one or more `VecZnx` polynomials in a representation compatible with the
/// blind-rotation accumulator update.  When `extension_factor > 1` the domain
/// is split across `extension_factor` polynomials of degree `n`, giving an
/// effective domain of size `n × extension_factor`.
///
/// ## Construction
///
/// Use [`LookupTable::alloc`] to allocate storage, then [`LookupTable::set`]
/// to encode the function values.  The `set` method handles scaling and
/// polynomial-domain encoding internally; callers supply integer-valued
/// function samples `f[i]`.
///
/// ## Rotation Direction
///
/// By default the table is configured for left rotation (standard decoding).
/// Call [`LookupTable::set_rotation_direction`] before evaluation to switch
/// to right rotation when the exponent encoding is needed.
///
/// ## Invariants
///
/// - `data` is non-empty; its length equals `extension_factor`.
/// - All polynomials have the same `n` and `base2k` and store exactly `ceil(k / base2k)` limbs.
/// - `drift` records the half-step pre-rotation applied during encoding.
pub struct LookupTable<D: Data, W: ZnxWord> {
    pub(crate) data: Vec<GLWE<D, W>>,
    pub(crate) rot_dir: LookUpTableRotationDirection,
    pub(crate) base2k: Base2K,
    pub(crate) k: TorusPrecision,
    pub(crate) drift: usize,
}

impl<D: Data, W: ZnxWord> LookupTableInfos for LookupTable<D, W> {
    fn base2k(&self) -> Base2K {
        self.base2k
    }

    fn extension_factor(&self) -> usize {
        self.data.len()
    }

    fn k(&self) -> TorusPrecision {
        self.k
    }

    fn n(&self) -> Degree {
        self.data[0].n()
    }

    fn size(&self) -> usize {
        self.data[0].size()
    }
}

pub use crate::api::LookupTableFactory;

impl<D: Data, W: ZnxWord> LookupTable<D, W> {
    /// Returns `log2(extension_factor)`.
    pub fn log_extension_factor(&self) -> usize {
        (usize::BITS - (self.extension_factor() - 1).leading_zeros()) as _
    }

    /// Returns the number of polynomials in the table (the extension factor).
    pub fn extension_factor(&self) -> usize {
        self.data.len()
    }

    /// Returns the total number of coefficients across all polynomials:
    /// `extension_factor × n`.
    pub fn domain_size(&self) -> usize {
        self.data.len() * self.data[0].n().as_usize()
    }

    /// Returns the currently configured rotation direction.
    pub fn rotation_direction(&self) -> LookUpTableRotationDirection {
        self.rot_dir
    }
}

impl<D: Data, W: ZnxWord> LookupTable<D, W> {
    /// Allocates a zero-initialised `LookupTable<BE::OwnedBuf, BE::ZnxWord>` with dimensions taken from
    /// `infos`.
    ///
    /// # Panics
    ///
    /// Panics if `infos.extension_factor()` is zero or not a power of two.
    pub fn alloc<M, A>(module: &M, infos: &A) -> Self
    where
        M: ModuleCoreAlloc<OwnedBuf = D, ZnxWord = W> + GLWEAlloc,
        A: LookupTableInfos,
    {
        assert!(
            infos.extension_factor() > 0 && infos.extension_factor().is_power_of_two(),
            "extension_factor must be a non-zero power of two, got: {}",
            infos.extension_factor()
        );
        LookupTable {
            data: (0..infos.extension_factor())
                .map(|_| module.glwe_alloc(infos.base2k(), infos.k(), Rank(0)))
                .collect(),
            base2k: infos.base2k(),
            k: infos.k(),
            drift: 0,
            rot_dir: LookUpTableRotationDirection::Left,
        }
    }

    /// Overrides the rotation direction used during blind rotation.
    ///
    /// By default (`Left`) the rotation is `X^{-dec(lwe)}`, which decodes the
    /// function value at coefficient 0 of the result.  Set `Right` to compute
    /// `X^{+dec(lwe)}` instead (used in circuit bootstrapping's exponent mode).
    pub fn set_rotation_direction(&mut self, rot_dir: LookUpTableRotationDirection) {
        self.rot_dir = rot_dir
    }

    /// Encodes the function `f` into this lookup table using the given module.
    ///
    /// Delegates to [`LookupTableFactory::lookup_table_set`], including its scaled sample bound.
    ///
    /// `k` is the number of message bits to encode (e.g., `1` for a binary
    /// outcome, `res.base2k * res.size()` for the full precision).
    ///
    /// # Panics
    ///
    /// Radix width must be in `1..=62` and `k` in `1..=self.base2k * self.size()`. The nonzero sample count
    /// must divide the domain size and cannot exceed the module degree. Every
    /// polynomial must match the layout and have no spare limbs.
    pub fn set<M>(&mut self, module: &M, k: usize, f: &[i64])
    where
        M: LookupTableFactory<D, W>,
    {
        module.lookup_table_set(k, self, f);
    }

    pub(crate) fn rotate<M>(&mut self, module: &M, k: i64)
    where
        M: LookupTableFactory<D, W>,
    {
        module.lookup_table_rotate_assign(k, self);
    }
}

/// Uploads a host-built table into an already-allocated destination.
///
/// The scalars travel with the limbs: `drift` and `rot_dir` are set by
/// [`LookupTable::set`], and a destination left at its `alloc` defaults would
/// blind-rotate by the wrong offset.
impl<D1, D2, W> TransferInto<LookupTable<D2, W>> for LookupTable<D1, W>
where
    D1: Data + CopyToHost,
    D2: Data + CopyFromHost,
    W: ZnxWord,
{
    fn transfer_into(&self, dst: &mut LookupTable<D2, W>) {
        assert_eq!(self.base2k, dst.base2k, "transfer_into: LookupTable base2k");
        assert_eq!(self.k, dst.k, "transfer_into: LookupTable k");
        assert_eq!(self.data.len(), dst.data.len(), "transfer_into: LookupTable extension_factor");
        for (src, dst) in self.data.iter().zip(dst.data.iter_mut()) {
            src.transfer_into(dst);
        }
        dst.rot_dir = self.rot_dir;
        dst.drift = self.drift;
    }
}

impl<D: Data, W: ZnxWord> LookupTable<D, W> {
    /// Coefficient-domain polynomials available to backend execution overrides.
    pub fn polynomials(&self) -> &[GLWE<D, W>] {
        &self.data
    }

    /// Mutable coefficient-domain polynomials for backend execution overrides.
    pub fn polynomials_mut(&mut self) -> &mut [GLWE<D, W>] {
        &mut self.data
    }

    /// Half-step pre-rotation applied while encoding the function samples.
    pub fn drift(&self) -> usize {
        self.drift
    }

    /// Records the half-step pre-rotation applied by a backend encoding override.
    pub fn set_drift(&mut self, drift: usize) {
        self.drift = drift;
    }
}

fn check_radix(base2k: usize) {
    assert!((1..=62).contains(&base2k), "lookup table radix must be in 1..=62");
}

// The generator and the encoder must allow the same magnitude after alignment to the final limb.
pub(crate) fn lookup_table_scale(base2k: usize, k: usize) -> (i64, u64) {
    check_radix(base2k);
    let shift = (base2k - k % base2k) % base2k;
    (1i64 << shift, 1u64 << (62 - shift))
}

impl<D: Data, W: ZnxWord> LookupTable<D, W> {
    // Backend overrides can replace individual polynomials through polynomials_mut.
    pub(crate) fn check_layout(&self, n: usize) {
        check_radix(self.base2k.as_usize());
        assert!(self.k.as_usize() > 0, "lookup table precision must be positive");
        assert!(
            self.data.iter().all(|poly| poly.n().as_usize() == n
                && poly.rank() == Rank(0)
                && poly.base2k() == self.base2k
                && poly.k() == self.k
                && poly.size() == poly.max_size()),
            "lookup table polynomial layout differs from the table or module"
        );
    }

    #[cfg(feature = "capture")]
    /// Import a table built before the run, in its final rotated order.
    /// The verifier rebuilds it with the agreed layout, samples, direction and drift
    /// before making the same declaration. Do not redeclare an in-run factory result.
    ///
    /// # Panics
    ///
    /// Refuses a radix width outside `1..=62`, zero precision, spare limbs or a mismatch
    /// in layout or module degree before declaring any column.
    pub fn declare<B: Backend<OwnedBuf = D, ZnxWord = W>>(&mut self, module: &Module<B>) {
        self.check_layout(module.n());
        for poly in &mut self.data {
            B::declare_encoded(
                module,
                EncodedRole::Constant,
                self.base2k.into(),
                &mut VecZnxToBackendMut::<B>::to_backend_mut(poly.data_mut()),
                0,
            );
        }
    }
}
