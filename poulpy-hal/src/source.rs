use std::sync::atomic::{Ordering, compiler_fence};

use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};
use rand_core::{Infallible, Rng, TryRng};

use crate::wipe_bytes;

/// 2^53, the number of distinct values representable in the 53-bit significand
/// of an IEEE-754 `f64`. Used as the denominator when converting a random
/// `u64` to a uniformly distributed floating-point value in `[0, 1)`.
const MAXF64: f64 = 9007199254740992.0;

#[inline]
fn unit_f64(word: u64) -> f64 {
    ((word << 11 >> 11) as f64) / MAXF64
}

/// Reproducible, public dithering thresholds in `[0, 1)` for host rounding.
/// Row `r` uses ChaCha8 stream zero with `r` in the first eight bytes, little-endian, and the rest zero.
/// Each threshold takes the low 53 bits of the next little-endian 64-bit word divided by `2^53`.
///
/// These rows are fixed numerical constants generated on demand. They provide no entropy and must never
/// be used for keys, masks, noise or any other operation requiring a fresh sample.
pub fn rounding_thresholds_host(row: u64) -> impl FnMut() -> f64 {
    let mut bytes = [0; 32];
    bytes[..8].copy_from_slice(&row.to_le_bytes());
    let mut stream = ChaCha8Rng::from_seed(bytes);
    move || unit_f64(stream.next_u64())
}

/// Overwrites the key, the counters and the buffered output of `rng` with the state of the all-zero seed.
pub(crate) fn wipe_chacha8(rng: &mut ChaCha8Rng) {
    // SAFETY: `rng` is an exclusive reference to a live value, and a `ChaCha8Rng` owns no resource that
    // overwriting it without a drop would leak.
    unsafe { std::ptr::write_volatile(rng, ChaCha8Rng::from_seed([0u8; 32])) };
    compiler_fence(Ordering::SeqCst);
}

/// The 32-byte seed of a private value: a secret key, encryption randomness or noise.
///
/// Its bytes are erased with [`wipe_bytes`] when it is dropped. It is neither `Copy` nor `Clone`, and the
/// sampling operations borrow it: a value that moves leaves its bytes at the place it left, so a seed is
/// kept where it is created and passed by reference.
pub struct PrivateSeed([u8; 32]);

impl PrivateSeed {
    /// The 32 bytes of the seed.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl From<[u8; 32]> for PrivateSeed {
    /// Takes `bytes` as a private seed. The array the caller passed stays the caller's to erase.
    fn from(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

impl Drop for PrivateSeed {
    fn drop(&mut self) {
        wipe_bytes(&mut self.0);
    }
}

/// The 32-byte seed of a public value: the mask of a ciphertext or of a key.
///
/// It is stored and sent with the object it expands into, so it is `Copy`, comparable and printable, and it
/// is never erased. No conversion takes a [`PrivateSeed`] to a `PublicSeed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublicSeed([u8; 32]);

impl PublicSeed {
    /// The 32 bytes of the seed.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl From<[u8; 32]> for PublicSeed {
    fn from(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

/// Deterministic pseudorandom number generator based on ChaCha8.
///
/// Wraps [`ChaCha8Rng`] to provide reproducible random sampling for
/// lattice-based cryptographic operations. Given the same 32-byte seed,
/// the output sequence is identical across platforms.
///
/// The stream is as secret as its seed: a `Source` that draws secrets is seeded with 32 bytes the caller
/// keeps secret. Its key, counters and buffered output are erased when it is dropped.
pub struct Source {
    source: ChaCha8Rng,
}

impl Source {
    /// Creates a new `Source` from a 32-byte seed.
    ///
    /// The same seed always produces the same pseudorandom sequence.
    pub fn new(seed: [u8; 32]) -> Source {
        Source {
            source: ChaCha8Rng::from_seed(seed),
        }
    }

    /// Derives an independent child `Source` for sub-stream splitting.
    ///
    /// Draws a fresh public seed from `self` and returns both the seed and
    /// a new `Source` seeded with it. The parent and child streams are
    /// statistically independent.
    pub fn branch(&mut self) -> (PublicSeed, Self) {
        let seed: PublicSeed = self.new_public_seed();
        (seed, Source::new(seed.0))
    }

    /// Draws 32 bytes as the seed of a public value.
    pub fn new_public_seed(&mut self) -> PublicSeed {
        let mut seed = PublicSeed([0u8; 32]);
        self.fill_bytes(&mut seed.0);
        seed
    }

    /// Draws 32 bytes as the seed of a private value, erased when it is dropped.
    pub fn new_private_seed(&mut self) -> PrivateSeed {
        let mut seed = PrivateSeed([0u8; 32]);
        self.fill_bytes(&mut seed.0);
        seed
    }

    /// Returns a uniformly distributed `u64` in `[0, max)` using rejection
    /// sampling with bitmask `mask`.
    ///
    /// `mask` should be `max.next_power_of_two() - 1` (or wider). Each
    /// iteration draws one `u64` and masks it; values `>= max` are rejected.
    /// Expected iterations: at most 2 when `mask` is tight.
    #[inline(always)]
    pub fn next_u64n(&mut self, max: u64, mask: u64) -> u64 {
        let mut x: u64 = self.next_u64() & mask;
        while x >= max {
            x = self.next_u64() & mask;
        }
        x
    }

    /// Returns a uniformly distributed f64 in [min, max).
    ///
    /// # Panics
    /// Panics if `min > max`.
    #[inline(always)]
    pub fn next_f64(&mut self, min: f64, max: f64) -> f64 {
        assert!(min <= max, "next_f64: min ({min}) > max ({max})");
        min + unit_f64(self.next_u64()) * (max - min)
    }

    /// Returns a uniformly distributed `i32` (bit-reinterpretation of a random `u32`).
    #[inline(always)]
    pub fn next_i32(&mut self) -> i32 {
        self.next_u32() as i32
    }

    /// Returns a uniformly distributed `i64` (bit-reinterpretation of a random `u64`).
    #[inline(always)]
    pub fn next_i64(&mut self) -> i64 {
        self.next_u64() as i64
    }

    /// Returns a uniformly distributed `i128` (bit-reinterpretation of a random `u128`).
    #[inline(always)]
    pub fn next_i128(&mut self) -> i128 {
        self.next_u128() as i128
    }

    /// Returns a uniformly distributed `u128` by concatenating two `u64` draws.
    #[inline(always)]
    pub fn next_u128(&mut self) -> u128 {
        (self.next_u64() as u128) << 64 | (self.next_u64() as u128)
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        wipe_chacha8(&mut self.source);
    }
}

/// Implements [`TryRng`] by delegating to the inner [`ChaCha8Rng`].
/// The blanket `impl<R: TryRng<Error = Infallible>> Rng for R` in `rand_core`
/// then provides [`Rng`] automatically.
impl TryRng for Source {
    type Error = Infallible;

    #[inline(always)]
    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        self.source.try_next_u32()
    }

    #[inline(always)]
    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        self.source.try_next_u64()
    }

    #[inline(always)]
    fn try_fill_bytes(&mut self, bytes: &mut [u8]) -> Result<(), Self::Error> {
        self.source.try_fill_bytes(bytes)
    }
}

#[cfg(test)]
mod tests {
    use std::mem::ManuallyDrop;

    use super::*;

    #[test]
    fn public_rounding_thresholds_follow_the_specified_words() {
        for row in [1u64, 64, 1 << 40] {
            let mut seed = [0; 32];
            seed[..8].copy_from_slice(&row.to_le_bytes());
            let mut reference = Source::new(seed);
            let mut next = rounding_thresholds_host(row);
            for _ in 0..257 {
                let fraction = reference.next_u64() & ((1 << 53) - 1);
                assert_eq!(next(), fraction as f64 / (1u64 << 53) as f64);
            }
        }
    }

    #[test]
    fn a_dropped_private_seed_holds_zeroes() {
        let mut seed = ManuallyDrop::new(PrivateSeed::from([7u8; 32]));
        // SAFETY: the seed is dropped once, and its destructor leaves a valid value and frees nothing, so the read
        // below is defined.
        unsafe { ManuallyDrop::drop(&mut seed) };
        assert_eq!(seed.as_bytes(), &[0u8; 32]);
    }

    #[test]
    fn a_dropped_source_holds_the_state_of_the_zero_seed() {
        let mut source = ManuallyDrop::new(Source::new([7u8; 32]));
        source.next_u64();
        // SAFETY: the source is dropped once, and its destructor leaves a valid value and frees nothing, so the
        // draw below is defined.
        unsafe { ManuallyDrop::drop(&mut source) };
        assert_eq!(source.next_u64(), Source::new([0u8; 32]).next_u64());
    }
}
