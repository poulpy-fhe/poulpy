//! Word widths, bit order and the packed plaintext encoding.

use poulpy_core::layouts::{Base2K, GLWEPlaintext, GLWEPlaintextAlloc, TorusPrecision};
#[cfg(feature = "capture")]
use poulpy_hal::layouts::EncodedRole;
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{
        Backend, HostBytesBackend, Module, Standard, VecZnx, VecZnxBackendMut, ZnxView, ZnxViewMut, vec_znx_alloc_zeroed,
        vec_znx_backend_mut,
    },
    wipe_bytes,
};

/// Marker trait for unsigned integer types whose bits can be encrypted by [`FheUint`](crate::layouts::FheUint).
///
/// Implemented for `u8`, `u16`, `u32`, `u64`, and `u128`.  The associated
/// constants encode the bit width and derived log values used to compute the
/// interleaved coefficient layout inside a packed GLWE polynomial.
pub trait UnsignedInteger: Copy + Sync + Send {
    /// Total number of bits in this integer type.
    const BITS: u32;
    /// `ceil(log2(BITS))`.
    const LOG_BITS: u32;
    /// `LOG_BITS - 3` (log₂ of the byte count).
    const LOG_BYTES: u32;
    /// `(1 << LOG_BYTES) - 1`; mask for the byte index within the interleaved layout.
    const LOG_BYTES_MASK: usize;

    /// Maps a logical bit index `i` to its coefficient index in the packed GLWE layout.
    ///
    /// The mapping interleaves bits from different bytes so that a byte can be
    /// isolated via a single GLWE trace operation.
    #[inline(always)]
    fn bit_index(i: usize) -> usize {
        ((i & 7) << Self::LOG_BYTES) | (i >> 3)
    }
}

impl UnsignedInteger for u8 {
    const BITS: u32 = u8::BITS;
    const LOG_BITS: u32 = (u32::BITS - (Self::BITS - 1).leading_zeros());
    const LOG_BYTES: u32 = Self::LOG_BITS - 3;
    const LOG_BYTES_MASK: usize = (1 << Self::LOG_BYTES) - 1;
}
impl UnsignedInteger for u16 {
    const BITS: u32 = u16::BITS;
    const LOG_BITS: u32 = (u32::BITS - (Self::BITS - 1).leading_zeros());
    const LOG_BYTES: u32 = Self::LOG_BITS - 3;
    const LOG_BYTES_MASK: usize = (1 << Self::LOG_BYTES) - 1;
}
impl UnsignedInteger for u32 {
    const BITS: u32 = u32::BITS;
    const LOG_BITS: u32 = (u32::BITS - (Self::BITS - 1).leading_zeros());
    const LOG_BYTES: u32 = Self::LOG_BITS - 3;
    const LOG_BYTES_MASK: usize = (1 << Self::LOG_BYTES) - 1;
}
impl UnsignedInteger for u64 {
    const BITS: u32 = u64::BITS;
    const LOG_BITS: u32 = (u32::BITS - (Self::BITS - 1).leading_zeros());
    const LOG_BYTES: u32 = Self::LOG_BITS - 3;
    const LOG_BYTES_MASK: usize = (1 << Self::LOG_BYTES) - 1;
}
impl UnsignedInteger for u128 {
    const BITS: u32 = u128::BITS;
    const LOG_BITS: u32 = (u32::BITS - (Self::BITS - 1).leading_zeros());
    const LOG_BYTES: u32 = Self::LOG_BITS - 3;
    const LOG_BYTES_MASK: usize = (1 << Self::LOG_BYTES) - 1;
}

/// Extracts individual bits from a plaintext unsigned integer.
///
/// Used during encryption ([`crate::layouts::FheUint::encrypt_sk`],
/// [`crate::layouts::FheUintPrepared::encrypt_sk`]) to encode each bit of a plaintext
/// value into its corresponding GLWE/GGSW ciphertext slot.
pub trait ToBits {
    /// Returns the `i`-th bit of `self` as `0` or `1`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= bit-width of the type`.
    fn bit(&self, i: usize) -> u8;
}

macro_rules! impl_tobits {
    ($($t:ty),*) => {
        $(
            impl ToBits for $t {
                fn bit(&self, i: usize) -> u8 {
                    if i >= (std::mem::size_of::<$t>() * 8) {
                        panic!("bit index {} out of range for {}", i, stringify!($t));
                    }
                    ((self >> i) & 1) as u8
                }
            }
        )*
    };
}

impl_tobits!(u8, u16, u32, u64, u128);

/// Reconstructs a plaintext unsigned integer from a slice of individual bits.
///
/// Used during decryption ([`crate::layouts::FheUint::decrypt`], [`crate::layouts::FheUintPrepared::decrypt`])
/// to reassemble the plaintext value from the per-bit decoded coefficients.
pub trait FromBits: Sized {
    /// Constructs `Self` from a slice of bit values (each `0` or `1`).
    ///
    /// Bits are consumed in LSB-first order.  If `bits.len()` is shorter than
    /// the type's bit-width the remaining high bits are treated as zero.
    fn from_bits(bits: &[u8]) -> Self;
}

macro_rules! impl_from_bits {
    ($($t:ty),*) => {
        $(
            impl FromBits for $t {
                fn from_bits(bits: &[u8]) -> Self {
                    let mut value: $t = 0;
                    let max_bits = std::mem::size_of::<$t>() * 8;
                    let n = bits.len().min(max_bits);

                    for (i, &bit) in bits.iter().take(n).enumerate() {
                        if bit != 0 {
                            value |= 1 << i;
                        }
                    }
                    value
                }
            }
        )*
    };
}

impl_from_bits!(u8, u16, u32, u64, u128);

pub(crate) fn packing_unit_host(base2k: Base2K) -> VecZnx<AlignedBuf, i64> {
    let limbs = 2usize.div_ceil(base2k.as_usize());
    let mut unit = vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(1, 1, limbs);
    unit.encode_coeff_i64(base2k.into(), 0, 2, 0, 1);
    unit
}

/// Encode the public word used by packed encryption, with two bits of precision.
/// Use this encoding to reconstruct the interleaved polynomial from a public input.
/// The module degree must be a multiple of the word width. The digits are computed on the host and uploaded once.
pub fn encode_word_host<BE, T>(module: &Module<BE>, base2k: Base2K, word: T) -> GLWEPlaintext<BE::OwnedBuf, i64>
where
    BE: Backend<ZnxWord = i64>,
    T: UnsignedInteger + ToBits,
{
    assert!(module.n().is_multiple_of(T::BITS as usize), "invalid packed word degree");
    let mut pt = module.glwe_plaintext_alloc(base2k, TorusPrecision(2));
    write_word_host(module, base2k, word, &mut vec_znx_backend_mut::<BE, _>(pt.data_mut()));
    pt
}

pub(crate) fn write_word_host<BE: Backend<ZnxWord = i64>, T: UnsignedInteger + ToBits>(
    module: &Module<BE>,
    base2k: Base2K,
    word: T,
    dst: &mut VecZnxBackendMut<'_, BE>,
) {
    let n = module.n();
    let unit = packing_unit_host(base2k);
    let bytes = VecZnx::<&[u8], i64>::bytes_of(n, 1, dst.size());
    let mut digits = WipeOnDrop(alloc_aligned::<u8>(bytes));
    let mut poly = VecZnx::<_, i64>::from_data(&mut digits.0[..bytes], n, 1, dst.size());
    let log_gap = module.log_n() - T::LOG_BITS as usize;
    for i in 0..T::BITS as usize {
        let bit = word.bit(i) as i64;
        for limb in 0..unit.size() {
            poly.at_mut(0, limb)[T::bit_index(i) << log_gap] = bit * unit.at(0, limb)[0];
        }
    }
    BE::copy_host_to_view(dst.data_mut(), &digits.0[..bytes]);
    #[cfg(feature = "capture")]
    BE::declare_encoded(module, EncodedRole::Plaintext, base2k.as_usize(), dst, 0);
}

/// Clears host staging on return and on unwind, including in a caller-provided bit decoder.
pub(crate) struct WipeOnDrop<B: AsMut<[u8]>>(pub(crate) B);

impl<B: AsMut<[u8]>> Drop for WipeOnDrop<B> {
    fn drop(&mut self) {
        wipe_bytes(self.0.as_mut());
    }
}
