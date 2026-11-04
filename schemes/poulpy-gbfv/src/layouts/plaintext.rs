//! The GBFV plaintext: an integer polynomial in backend storage.

use std::{
    fmt,
    ops::{Deref, DerefMut},
};

use dashu_int::{IBig, UBig};
use poulpy_core::layouts::{
    Base2K, Degree, GLWE, GLWEInfos, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWEToBackendMut, GLWEToBackendRef,
    IntPolyInfos, LWEInfos, ModuleCoreAlloc, Rank, TorusPrecision,
};
use poulpy_hal::layouts::{Backend, Data, HostDataMut, HostDataRef, Module, VecZnx, ZnxView, ZnxViewMut, ZnxWord};

use super::reduce;

/// Writes `value` as coefficient `index` of column 0 of `res`, in the format of
/// [`GBFVPlaintext`]. Every limb of that coefficient is written.
pub fn write_plaintext_coeff<D: HostDataMut>(res: &mut VecZnx<D, i64>, base2k: usize, index: usize, value: IBig) {
    let size: usize = res.size();
    // Balanced digits are unique modulo `2^(base2k * size)`, the encoded width.
    let mut rest: UBig = reduce(&value, &(UBig::ONE << (base2k * size)));
    let mask: UBig = UBig::from((1u64 << base2k) - 1);
    let half: u64 = 1 << (base2k - 1);
    let mut carry: u64 = 0;
    for limb in (0..size).rev() {
        let low: u64 = u64::try_from(&rest & &mask).expect("a digit fits a word");
        rest >>= base2k;
        let sum: u64 = low + carry;
        carry = u64::from(sum >= half);
        res.at_mut(0, limb)[index] = (i128::from(sum) - (i128::from(carry) << base2k)) as i64;
    }
}

/// Reads coefficient `index` of column 0 of `a` as a signed integer. The digits need not
/// be canonical.
pub fn read_plaintext_coeff<D: HostDataRef>(a: &VecZnx<D, i64>, base2k: usize, index: usize) -> IBig {
    (0..a.size()).fold(IBig::ZERO, |value, limb| (value << base2k) + IBig::from(a.at(0, limb)[index]))
}

/// A GBFV plaintext: an integer polynomial, wrapping a [`GLWEPlaintext`].
///
/// Column 0 holds each coefficient `v` as an integer anchored at the last limb, in
/// balanced digits in `[-2^(base2k-1), 2^(base2k-1))` with limb 0 most significant. With
/// `E` the [encoded width](IntPolyInfos::encoded_k), values wrap modulo `2^E` into the
/// window those digits span, which holds every `|v| <= 2^(E-2)` for `base2k >= 2`.
///
/// The batch encoder writes coefficients modulo `p^e`, in `[0, p^e)`, not reduced modulo
/// the plaintext modulus.
pub struct GBFVPlaintext<D: Data, W: ZnxWord> {
    inner: GLWEPlaintext<D, W>,
}

/// Backend-owned GBFV plaintext: the backend's buffer type and its coefficient word.
pub type GBFVPlaintextOwned<BE> = GBFVPlaintext<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord>;

impl<D: Data, W: ZnxWord> Deref for GBFVPlaintext<D, W> {
    type Target = GLWEPlaintext<D, W>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<D: Data, W: ZnxWord> DerefMut for GBFVPlaintext<D, W> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<D: Data, W: ZnxWord> fmt::Debug for GBFVPlaintext<D, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVPlaintext")
            .field("n", &self.n().as_usize())
            .field("base2k", &self.base2k().as_usize())
            .field("k", &self.k().as_usize())
            .field("size", &self.max_size())
            .finish()
    }
}

impl<D: Data, W: ZnxWord> PartialEq for GBFVPlaintext<D, W>
where
    VecZnx<D, W>: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.base2k() == other.base2k() && self.k() == other.k() && self.inner.data() == other.inner.data()
    }
}

impl<D: Data, W: ZnxWord> Eq for GBFVPlaintext<D, W> where VecZnx<D, W>: Eq {}

impl<D: Data, W: ZnxWord> LWEInfos for GBFVPlaintext<D, W> {
    fn base2k(&self) -> Base2K {
        self.inner.base2k()
    }

    fn max_size(&self) -> usize {
        self.inner.max_size()
    }

    fn n(&self) -> Degree {
        self.inner.n()
    }

    fn k(&self) -> TorusPrecision {
        self.inner.k()
    }
}

impl<D: Data, W: ZnxWord> GLWEInfos for GBFVPlaintext<D, W> {
    fn rank(&self) -> Rank {
        self.inner.rank()
    }
}

impl<D: Data, W: ZnxWord> IntPolyInfos for GBFVPlaintext<D, W> {
    fn encoded_k(&self) -> TorusPrecision {
        self.inner.encoded_k()
    }
}

impl<BE: Backend, D: Data> GLWEToBackendRef<BE> for GBFVPlaintext<D, BE::ZnxWord>
where
    GLWEPlaintext<D, BE::ZnxWord>: GLWEToBackendRef<BE>,
{
    fn to_backend_ref(&self) -> GLWE<BE::BufRef<'_>, BE::ZnxWord> {
        GLWEToBackendRef::to_backend_ref(&self.inner)
    }
}

impl<BE: Backend, D: Data> GLWEToBackendMut<BE> for GBFVPlaintext<D, BE::ZnxWord>
where
    GLWEPlaintext<D, BE::ZnxWord>: GLWEToBackendMut<BE>,
{
    fn to_backend_mut(&mut self) -> GLWE<BE::BufMut<'_>, BE::ZnxWord> {
        GLWEToBackendMut::to_backend_mut(&mut self.inner)
    }

    fn set_canonical(&mut self, _canonical: bool) {}

    fn set_noise(&mut self, _metadata: Option<poulpy_core::ComponentNoise>) {}
}

/// Shared backend view of a [`GBFVPlaintext`]. Not implemented for a plain GLWE.
pub trait GBFVPlaintextToBackendRef<BE: Backend>: GLWEToBackendRef<BE> + GLWEInfos + IntPolyInfos {}

/// Mutable backend view of a [`GBFVPlaintext`]. Not implemented for a plain GLWE.
pub trait GBFVPlaintextToBackendMut<BE: Backend>: GBFVPlaintextToBackendRef<BE> + GLWEToBackendMut<BE> {}

impl<BE: Backend, D: Data> GBFVPlaintextToBackendRef<BE> for GBFVPlaintext<D, BE::ZnxWord> where
    GLWEPlaintext<D, BE::ZnxWord>: GLWEToBackendRef<BE>
{
}

impl<BE: Backend, D: Data> GBFVPlaintextToBackendMut<BE> for GBFVPlaintext<D, BE::ZnxWord> where
    GLWEPlaintext<D, BE::ZnxWord>: GLWEToBackendRef<BE> + GLWEToBackendMut<BE>
{
}

/// Allocates [`GBFVPlaintext`]s on a [`Module`].
pub trait GBFVPlaintextAlloc<BE: Backend>:
    ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWEPlaintextAlloc
{
    /// Allocates the zero polynomial of degree `n`, in `ceil(k / base2k)` limbs of
    /// `base2k` bits.
    fn gbfv_plaintext_alloc(&self, n: Degree, base2k: Base2K, k: TorusPrecision) -> GBFVPlaintextOwned<BE> {
        GBFVPlaintext {
            inner: self.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout { n, base2k, k }),
        }
    }
}

impl<BE: Backend> GBFVPlaintextAlloc<BE> for Module<BE> where
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
{
}

#[cfg(test)]
mod tests {
    use poulpy_hal::{AlignedBuf, alloc_aligned};

    use super::*;

    fn host_poly(n: usize, size: usize) -> VecZnx<AlignedBuf, i64> {
        VecZnx::from_data(
            alloc_aligned::<u8>(VecZnx::<AlignedBuf, i64>::bytes_of(n, 1, size)),
            n,
            1,
            size,
        )
    }

    const VALUES: [i128; 9] = [
        0,
        1,
        -1,
        (1 << 16) - 1,
        1 << 16,
        -(1 << 16),
        12_345_678_901_234_567_890_123,
        -98_765_432_109_876_543_210_987,
        (1 << 100) - 1,
    ];

    /// Each width holds every value of `VALUES`.
    const SHAPES: [(usize, usize); 3] = [(17, 8), (50, 3), (13, 10)];

    #[test]
    fn digits_match_the_hal_codec() {
        for (base2k, size) in SHAPES {
            let mut expected = host_poly(VALUES.len(), size);
            expected.encode_vec_i128(base2k, 0, base2k * size, &VALUES);
            let mut got = host_poly(VALUES.len(), size);
            for (index, &value) in VALUES.iter().enumerate() {
                write_plaintext_coeff(&mut got, base2k, index, IBig::from(value));
            }
            for limb in 0..size {
                assert_eq!(got.at(0, limb), expected.at(0, limb), "base2k={base2k}, limb={limb}");
            }
        }
    }

    #[test]
    fn values_match_the_hal_codec() {
        for (base2k, size) in SHAPES {
            let mut poly = host_poly(VALUES.len(), size);
            poly.encode_vec_i128(base2k, 0, base2k * size, &VALUES);
            let mut expected = vec![0i128; VALUES.len()];
            poly.decode_vec_i128(base2k, 0, base2k * size, &mut expected);
            for (index, value) in expected.iter().enumerate() {
                assert_eq!(
                    read_plaintext_coeff(&poly, base2k, index),
                    IBig::from(*value),
                    "base2k={base2k}"
                );
            }
        }
    }

    #[test]
    fn values_wider_than_i128_round_trip() {
        let wide: IBig = (IBig::ONE << 186) - IBig::ONE;
        for value in [wide.clone(), -wide] {
            let mut poly = host_poly(1, 4);
            write_plaintext_coeff(&mut poly, 50, 0, value.clone());
            assert_eq!(read_plaintext_coeff(&poly, 50, 0), value);
        }
    }

    #[test]
    fn the_digit_window_bounds_exact_values() {
        for (base2k, size) in [(2, 12), (17, 3)] {
            let width: usize = base2k * size;
            let round_trip = |value: IBig| {
                let mut poly = host_poly(1, size);
                write_plaintext_coeff(&mut poly, base2k, 0, value);
                read_plaintext_coeff(&poly, base2k, 0)
            };
            // The largest and smallest values of `size` balanced digits: every digit at
            // its bound.
            let repunit: IBig = ((IBig::ONE << width) - IBig::ONE) / ((IBig::ONE << base2k) - IBig::ONE);
            let max: IBig = ((IBig::ONE << (base2k - 1)) - IBig::ONE) * &repunit;
            let min: IBig = -(IBig::ONE << (base2k - 1)) * &repunit;
            assert_eq!(round_trip(max.clone()), max);
            assert_eq!(round_trip(min.clone()), min);
            assert_eq!(round_trip(&max + IBig::ONE), min);
            assert_eq!(round_trip(IBig::ONE << width), IBig::ZERO);
            // The bound the documentation and `plaintext_min_k` rely on.
            let quarter: IBig = IBig::ONE << (width - 2);
            assert_eq!(round_trip(quarter.clone()), quarter);
            assert_eq!(round_trip(-&quarter), -&quarter);
        }
    }

    #[test]
    fn residues_need_two_bits_above_the_modulus() {
        // The worst modulus of 186 bits: its largest residue sits at the top of the bit
        // length, past the window of 187 bits of balanced digits.
        let top: IBig = (IBig::ONE << 186) - IBig::from(2);
        let round_trip = |base2k: usize, size: usize| {
            let mut poly = host_poly(1, size);
            write_plaintext_coeff(&mut poly, base2k, 0, top.clone());
            read_plaintext_coeff(&poly, base2k, 0)
        };
        assert_ne!(round_trip(17, 11), top, "187 bits");
        assert_eq!(round_trip(47, 4), top, "188 bits");
        assert_eq!(round_trip(2, 94), top, "188 bits");
    }

    #[test]
    fn reading_accepts_non_canonical_digits() {
        let (base2k, size): (usize, usize) = (17, 2);
        let mut poly = host_poly(1, size);
        poly.at_mut(0, 0)[0] = 3;
        poly.at_mut(0, 1)[0] = 1 << 40;
        let expected: IBig = (IBig::from(3) << base2k) + (IBig::ONE << 40);
        assert_eq!(read_plaintext_coeff(&poly, base2k, 0), expected);
    }

    #[test]
    fn a_write_overwrites_every_limb_of_its_coefficient_only() {
        let (base2k, size): (usize, usize) = (17, 3);
        let mut poly = host_poly(2, size);
        for limb in 0..size {
            poly.at_mut(0, limb).fill(0x5A5A);
        }
        write_plaintext_coeff(&mut poly, base2k, 0, IBig::ONE);
        assert_eq!(read_plaintext_coeff(&poly, base2k, 0), IBig::ONE);
        assert!((0..size).all(|limb| poly.at(0, limb)[1] == 0x5A5A));
    }
}
