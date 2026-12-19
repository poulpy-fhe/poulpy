use std::{
    panic::{RefUnwindSafe, UnwindSafe},
    sync::atomic::{Ordering, compiler_fence},
};

use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};
use rand_core::{Infallible, Rng, TryRng};

use crate::{prng::PRNG, wipe_bytes};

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

    /// Writes the bytes of `other` over those of `self`, in place: the copy leaves them nowhere else. It is how a
    /// seed is kept by something that outlives the call it was created in.
    pub fn copy_from(&mut self, other: &PrivateSeed) {
        self.0.copy_from_slice(&other.0);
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

/// Deterministic pseudorandom number generator: stream zero of a 32-byte seed under ChaCha8, or under the PRNG
/// [`Source::from_prng`] names.
///
/// Given the same seed and PRNG, the output sequence is identical across platforms. A word of 64 bits is two
/// words of 32 of the stream, the lower first, and bytes are those of its words, the lowest first: the bytes of a
/// word a draw of bytes does not take are not drawn again.
///
/// The stream is as secret as its seed: a `Source` that draws secrets is seeded with 32 bytes the caller
/// keeps secret. On drop, `Source` erases its built-in ChaCha8 state and relies on a
/// custom [`PRNG`] to erase its own key, counters and buffered output.
pub struct Source {
    source: Stream,
}

/// The stream a [`Source`] draws from.
#[allow(
    clippy::large_enum_variant,
    reason = "the ChaCha8 stream of every plain `Source` stays off the heap"
)]
enum Stream {
    ChaCha8(ChaCha8Rng),
    /// Stream zero of another PRNG, boxed so that every `Source` has one size. It erases its own state.
    Prng(Box<dyn Words>),
}

/// The words of a stream of a PRNG.
trait Words: Send + Sync + UnwindSafe + RefUnwindSafe {
    fn next_u32(&mut self) -> u32;
    fn next_u64(&mut self) -> u64;
}

impl<P: PRNG + Send + Sync + UnwindSafe + RefUnwindSafe> Words for P {
    fn next_u32(&mut self) -> u32 {
        PRNG::next_u32(self)
    }

    fn next_u64(&mut self) -> u64 {
        PRNG::next_u64(self)
    }
}

impl Source {
    /// Creates a new ChaCha8 `Source` from a 32-byte seed.
    ///
    /// The same seed always produces the same pseudorandom sequence.
    pub fn new(seed: [u8; 32]) -> Source {
        Source {
            source: Stream::ChaCha8(ChaCha8Rng::from_seed(seed)),
        }
    }

    /// Creates a `Source` that draws stream zero of `seed` under `P`. With [`ChaCha8`](crate::prng::ChaCha8)
    /// this gives the stream of [`Source::new`]. The generator `P` must erase its own state on drop.
    pub fn from_prng<P: PRNG + Send + Sync + UnwindSafe + RefUnwindSafe>(seed: [u8; 32]) -> Source {
        Source {
            source: Stream::Prng(Box::new(P::stream(&PrivateSeed(seed), 0))),
        }
    }

    /// Derives an independent child `Source` for sub-stream splitting.
    ///
    /// Draws exactly 32 bytes from `self` and returns the resulting public seed and
    /// its ChaCha8 stream from [`Source::new`], regardless of the parent's PRNG.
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
        if let Stream::ChaCha8(rng) = &mut self.source {
            wipe_chacha8(rng);
        }
    }
}

/// Implements [`TryRng`] by delegating to the stream. The blanket `impl<R: TryRng<Error = Infallible>> Rng for R`
/// in `rand_core` then provides [`Rng`] automatically.
impl TryRng for Source {
    type Error = Infallible;

    #[inline(always)]
    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        match &mut self.source {
            Stream::ChaCha8(rng) => rng.try_next_u32(),
            Stream::Prng(words) => Ok(words.next_u32()),
        }
    }

    #[inline(always)]
    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        match &mut self.source {
            Stream::ChaCha8(rng) => rng.try_next_u64(),
            Stream::Prng(words) => Ok(words.next_u64()),
        }
    }

    #[inline(always)]
    fn try_fill_bytes(&mut self, bytes: &mut [u8]) -> Result<(), Self::Error> {
        match &mut self.source {
            Stream::ChaCha8(rng) => rng.try_fill_bytes(bytes),
            Stream::Prng(words) => {
                for chunk in bytes.chunks_mut(4) {
                    chunk.copy_from_slice(&words.next_u32().to_le_bytes()[..chunk.len()]);
                }
                Ok(())
            }
        }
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
    fn test_source_from_prng_chacha8_is_the_plain_source() {
        fn require_traits<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}
        require_traits::<Source>();
        let (mut plain, mut from) = (Source::new([5u8; 32]), Source::from_prng::<crate::prng::ChaCha8>([5u8; 32]));
        for len in [3usize, 32, 5, 1, 64] {
            let (mut a, mut b) = (vec![0u8; len], vec![0u8; len]);
            plain.fill_bytes(&mut a);
            from.fill_bytes(&mut b);
            assert_eq!(a, b, "{len} bytes");
            assert_eq!(plain.next_u32(), from.next_u32());
            assert_eq!(plain.next_u64(), from.next_u64());
        }
    }

    #[test]
    fn test_private_seed_copy_from() {
        let (mut seed, other) = (PrivateSeed::from([7u8; 32]), PrivateSeed::from([9u8; 32]));
        seed.copy_from(&other);
        assert_eq!((seed.as_bytes(), other.as_bytes()), (&[9u8; 32], &[9u8; 32]));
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
