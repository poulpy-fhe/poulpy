use std::panic::{RefUnwindSafe, UnwindSafe};

use rand_core::{Infallible, Rng, TryRng};

use crate::{
    api::ModuleSource,
    prng::{PRNG, PRNGId},
    wipe_bytes,
};

/// 2^53, the number of distinct values representable in the 53-bit significand
/// of an IEEE-754 `f64`. Used as the denominator when converting a random
/// `u64` to a uniformly distributed floating-point value in `[0, 1)`.
const MAXF64: f64 = 9007199254740992.0;

#[inline]
fn unit_f64(word: u64) -> f64 {
    ((word << 11 >> 11) as f64) / MAXF64
}

/// Reproducible, public dithering thresholds in `[0, 1)` for host rounding.
/// Row `r` is ChaCha8 stream zero, whatever the PRNGs of `module`, of the seed holding `r` in its first eight bytes,
/// little-endian, and zeros in the rest.
/// Each threshold takes the low 53 bits of the next little-endian 64-bit word divided by `2^53`.
///
/// These rows are fixed numerical constants generated on demand. They provide no entropy and must never
/// be used for keys, masks, noise or any other operation requiring a fresh sample.
///
/// # Panics
///
/// If the backend of `module` cannot open a ChaCha8 source.
pub fn rounding_thresholds_host<M: ModuleSource + ?Sized>(module: &M, row: u64) -> impl FnMut() -> f64 + use<M> {
    let mut seed = [0; 32];
    seed[..8].copy_from_slice(&row.to_le_bytes());
    let mut stream = module.source_under(PRNGId::ChaCha8, seed);
    move || unit_f64(stream.next_u64())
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

/// Deterministic pseudorandom number generator: stream zero of a 32-byte seed under a PRNG.
///
/// HAL implements no PRNG: a `Source` draws from the implementation [`Source::from_prng`] names, or from the one the
/// backend implements for its default source, [`Module::source`](crate::layouts::Module::source). Given
/// the same seed and PRNG, the output sequence is identical across platforms and implementations. A word of 64 bits
/// is two words of 32 of the stream, the lower first, and bytes are those of its words, the lowest first: the bytes
/// of a word a draw of bytes does not take are not drawn again.
///
/// The stream is as secret as its seed: a `Source` that draws secrets is seeded with 32 bytes the caller
/// keeps secret. The implementation erases its state when the `Source` is dropped.
pub struct Source {
    /// The untagged public-mask protocol fixes the uniform child stream too.
    pub(crate) mask_prng: Option<PRNGId>,
    /// Stream zero of the seed, boxed so that every `Source` has one size.
    stream: Box<dyn Words + Send + Sync + UnwindSafe + RefUnwindSafe>,
    /// Opens stream zero of another seed under the same PRNG: the child of [`Source::branch`].
    open: fn([u8; 32]) -> Source,
}

/// The words of a stream of a PRNG.
trait Words {
    fn next_u32(&mut self) -> u32;
    fn next_u64(&mut self) -> u64;
}

impl<P: PRNG> Words for P {
    fn next_u32(&mut self) -> u32 {
        PRNG::next_u32(self)
    }

    fn next_u64(&mut self) -> u64 {
        PRNG::next_u64(self)
    }
}

impl Source {
    /// Creates a `Source` that draws stream zero of `seed` under `P`, the implementation of a PRNG that a backend
    /// provides. The implementation erases its state when it is dropped.
    pub fn from_prng<P: PRNG + Send + Sync + UnwindSafe + RefUnwindSafe>(seed: [u8; 32]) -> Source {
        Source {
            mask_prng: None,
            stream: Box::new(P::stream(&PrivateSeed(seed), 0)),
            open: Source::from_prng::<P>,
        }
    }

    /// Derives an independent child `Source` for sub-stream splitting.
    ///
    /// Draws a fresh public seed from `self` and returns both the seed and
    /// a new `Source` seeded with it, under the same PRNG. A public mask's
    /// fixed column generator also applies to the child.
    pub fn branch(&mut self) -> (PublicSeed, Self) {
        let seed: PublicSeed = self.new_public_seed();
        let mut child = (self.open)(seed.0);
        child.mask_prng = self.mask_prng;
        (seed, child)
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

/// Implements [`TryRng`] by delegating to the stream. The blanket `impl<R: TryRng<Error = Infallible>> Rng for R`
/// in `rand_core` then provides [`Rng`] automatically.
impl TryRng for Source {
    type Error = Infallible;

    #[inline(always)]
    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok(self.stream.next_u32())
    }

    #[inline(always)]
    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        Ok(self.stream.next_u64())
    }

    #[inline(always)]
    fn try_fill_bytes(&mut self, bytes: &mut [u8]) -> Result<(), Self::Error> {
        for chunk in bytes.chunks_mut(4) {
            chunk.copy_from_slice(&self.stream.next_u32().to_le_bytes()[..chunk.len()]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::mem::ManuallyDrop;

    use super::*;

    #[test]
    fn public_rounding_thresholds_follow_the_specified_words() {
        struct Sources;
        impl ModuleSource for Sources {
            fn source(&self, _: [u8; 32]) -> Source {
                panic!("the thresholds do not depend on the default PRNG")
            }
            fn source_under(&self, prng: PRNGId, seed: [u8; 32]) -> Source {
                assert_eq!(prng, PRNGId::ChaCha8);
                crate::prng::testing::source(seed)
            }
        }
        for row in [1u64, 64, 1 << 40] {
            let mut seed = [0; 32];
            seed[..8].copy_from_slice(&row.to_le_bytes());
            let mut reference = crate::prng::testing::source(seed);
            let mut next = rounding_thresholds_host(&Sources, row);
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
    fn test_source_draws_words_low_first_and_bytes_of_whole_words() {
        fn require_traits<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}
        require_traits::<Source>();
        let (mut words, mut bytes) = (
            crate::prng::testing::source([5u8; 32]),
            crate::prng::testing::source([5u8; 32]),
        );
        for len in [3usize, 32, 5, 1, 64] {
            let mut drawn = vec![0u8; len];
            bytes.fill_bytes(&mut drawn);
            let expected: Vec<u8> = (0..len.div_ceil(4))
                .flat_map(|_| words.next_u32().to_le_bytes())
                .take(len)
                .collect();
            assert_eq!(drawn, expected, "{len} bytes");
            let (low, high) = (words.next_u32() as u64, words.next_u32() as u64);
            assert_eq!(bytes.next_u64(), low | high << 32);
        }
    }

    #[test]
    fn test_branch_opens_its_child_under_the_parent_prng() {
        struct Counter(u64);
        impl PRNG for Counter {
            const ID: crate::prng::PRNGId = crate::prng::PRNGId::ChaCha8;
            fn stream(seed: &PrivateSeed, _: u64) -> Self {
                Self(u64::from(seed.as_bytes()[0]) << 32)
            }
            fn next_u32(&mut self) -> u32 {
                self.0 += 1;
                self.0 as u32
            }
            fn next_u64(&mut self) -> u64 {
                self.0 += 1;
                self.0
            }
        }
        let mut parent = Source::from_prng::<Counter>([0u8; 32]);
        let (seed, mut child) = parent.branch();
        // The child counts from the first byte of its seed, as `Counter` alone does.
        assert_eq!(child.next_u64(), (u64::from(seed.as_bytes()[0]) << 32) + 1);
    }

    #[test]
    fn test_private_seed_copy_from() {
        let (mut seed, other) = (PrivateSeed::from([7u8; 32]), PrivateSeed::from([9u8; 32]));
        seed.copy_from(&other);
        assert_eq!((seed.as_bytes(), other.as_bytes()), (&[9u8; 32], &[9u8; 32]));
    }
}
