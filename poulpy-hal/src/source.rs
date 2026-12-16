use std::sync::atomic::{Ordering, compiler_fence};

use rand_chacha::{ChaCha8Core, ChaCha8Rng, rand_core::SeedableRng};
use rand_core::{
    Infallible, Rng, TryRng,
    block::{BlockRng, Generator},
};

use crate::{
    prng::{BLOCK_WORDS, PRNGId, Poseidon2Blocks},
    wipe_bytes,
};

/// 2^53, the number of distinct values representable in the 53-bit significand
/// of an IEEE-754 `f64`. Used as the denominator when converting a random
/// `u64` to a uniformly distributed floating-point value in `[0, 1)`.
const MAXF64: f64 = 9007199254740992.0;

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

/// Words of 32 bits a [`Source`] buffers.
const BUFFER_WORDS: usize = 64;

/// The blocks a [`Source`] buffers, by PRNG: the PRNG is read when the buffer is spent, not at a draw.
enum Blocks {
    ChaCha8(ChaCha8Core),
    Poseidon2(Poseidon2Blocks),
}

impl Generator for Blocks {
    type Output = [u32; BUFFER_WORDS];

    #[inline]
    fn generate(&mut self, output: &mut Self::Output) {
        match self {
            Self::ChaCha8(core) => core.generate(output),
            Self::Poseidon2(blocks) => {
                for words in output.as_chunks_mut::<BLOCK_WORDS>().0 {
                    blocks.next(words);
                }
            }
        }
    }
}

/// Deterministic pseudorandom number generator: stream zero of a 32-byte seed under a PRNG, ChaCha8 unless
/// built with [`Source::with_prng`].
///
/// Given the same seed and the same PRNG, the output sequence is identical across platforms. A word of 64 bits
/// is two words of 32 of the stream, the lower first, and bytes are those of its words, the lowest first: the
/// bytes of a word a draw of bytes does not take are not drawn again.
///
/// The stream is as secret as its seed: a `Source` that draws secrets is seeded with 32 bytes the caller
/// keeps secret. Its key, counters and buffered output are erased when it is dropped.
pub struct Source {
    source: BlockRng<Blocks>,
}

impl Source {
    /// Creates a new `Source` from a 32-byte seed, under ChaCha8.
    ///
    /// The same seed always produces the same pseudorandom sequence.
    pub fn new(seed: [u8; 32]) -> Source {
        Source {
            source: BlockRng::new(Blocks::ChaCha8(ChaCha8Core::from_seed(seed))),
        }
    }

    /// Creates a new `Source` from a 32-byte seed, under the PRNG `prng`: stream zero of the seed.
    pub fn with_prng(prng: PRNGId, seed: [u8; 32]) -> Source {
        match prng {
            PRNGId::ChaCha8 => Source::new(seed),
            PRNGId::Poseidon2 => Source {
                source: BlockRng::new(Blocks::Poseidon2(Poseidon2Blocks::new(&seed, 0))),
            },
        }
    }

    /// Returns the PRNG this source draws under.
    pub fn prng(&self) -> PRNGId {
        match self.source.core {
            Blocks::ChaCha8(_) => PRNGId::ChaCha8,
            Blocks::Poseidon2(_) => PRNGId::Poseidon2,
        }
    }

    /// Derives an independent child `Source` for sub-stream splitting.
    ///
    /// Draws a fresh public seed from `self` and returns both the seed and
    /// a new `Source` seeded with it, under the PRNG of `self`. The parent and child streams are
    /// statistically independent.
    pub fn branch(&mut self) -> (PublicSeed, Self) {
        let seed: PublicSeed = self.new_public_seed();
        (seed, Source::with_prng(self.prng(), seed.0))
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
        min + ((self.next_u64() << 11 >> 11) as f64) / MAXF64 * (max - min)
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
        let zero: BlockRng<Blocks> = BlockRng::new(Blocks::ChaCha8(ChaCha8Core::from_seed([0u8; 32])));
        // SAFETY: `self.source` is an exclusive reference to a live value, which owns no resource that overwriting
        // it without a drop would leak.
        unsafe { std::ptr::write_volatile(&mut self.source, zero) };
        compiler_fence(Ordering::SeqCst);
    }
}

/// Implements [`TryRng`] by delegating to the buffer of the source, as [`ChaCha8Rng`] does to its own.
/// The blanket `impl<R: TryRng<Error = Infallible>> Rng for R` in `rand_core`
/// then provides [`Rng`] automatically.
impl TryRng for Source {
    type Error = Infallible;

    #[inline(always)]
    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok(self.source.next_word())
    }

    #[inline(always)]
    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        Ok(self.source.next_u64_from_u32())
    }

    #[inline(always)]
    fn try_fill_bytes(&mut self, bytes: &mut [u8]) -> Result<(), Self::Error> {
        self.source.fill_bytes(bytes);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::mem::ManuallyDrop;

    use super::*;

    #[test]
    fn a_dropped_private_seed_holds_zeroes() {
        let mut seed = ManuallyDrop::new(PrivateSeed::from([7u8; 32]));
        // SAFETY: the seed is dropped once, and its destructor leaves a valid value and frees nothing, so the read
        // below is defined.
        unsafe { ManuallyDrop::drop(&mut seed) };
        assert_eq!(seed.as_bytes(), &[0u8; 32]);
    }

    #[test]
    fn a_seed_copied_from_another_holds_its_bytes() {
        let (mut seed, other) = (PrivateSeed::from([7u8; 32]), PrivateSeed::from([9u8; 32]));
        seed.copy_from(&other);
        assert_eq!((seed.as_bytes(), other.as_bytes()), (&[9u8; 32], &[9u8; 32]));
    }

    #[test]
    fn a_dropped_source_holds_the_state_of_the_zero_seed() {
        for prng in [PRNGId::ChaCha8, PRNGId::Poseidon2] {
            let mut source = ManuallyDrop::new(Source::with_prng(prng, [7u8; 32]));
            source.next_u64();
            // SAFETY: the source is dropped once, and its destructor leaves a valid value and frees nothing, so the
            // draw below is defined.
            unsafe { ManuallyDrop::drop(&mut source) };
            assert_eq!(source.prng(), PRNGId::ChaCha8);
            assert_eq!(source.next_u64(), Source::new([0u8; 32]).next_u64());
        }
    }

    /// A source under ChaCha8 draws what `ChaCha8Rng` does, whatever the draws: words of 32 and of 64 bits and
    /// bytes, across the ends of its buffer.
    #[test]
    fn a_source_under_chacha8_draws_what_chacha8rng_draws() {
        let mut source = Source::new([5u8; 32]);
        let mut rng = ChaCha8Rng::from_seed([5u8; 32]);
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..4000 {
            state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            match (state >> 60) % 3 {
                0 => assert_eq!(source.next_u32(), rng.next_u32()),
                1 => assert_eq!(source.next_u64(), rng.next_u64()),
                _ => {
                    let len: usize = ((state >> 32) % 71) as usize;
                    let (mut got, mut want): ([u8; 71], [u8; 71]) = ([0; 71], [0; 71]);
                    source.fill_bytes(&mut got[..len]);
                    rng.fill_bytes(&mut want[..len]);
                    assert_eq!(got, want);
                }
            }
        }
    }

    /// A source tells its PRNG, a source it branches into is under the same one, and the two PRNGs draw other
    /// values from one seed.
    #[test]
    fn a_source_is_under_one_prng_and_so_are_those_it_branches_into() {
        assert_eq!(Source::new([3u8; 32]).prng(), PRNGId::ChaCha8);
        assert_eq!(
            Source::with_prng(PRNGId::ChaCha8, [3u8; 32]).next_u64(),
            Source::new([3u8; 32]).next_u64()
        );
        let mut firsts: Vec<u64> = Vec::new();
        for prng in [PRNGId::ChaCha8, PRNGId::Poseidon2] {
            let mut source = Source::with_prng(prng, [3u8; 32]);
            assert_eq!(source.prng(), prng);
            let (seed, mut child) = source.branch();
            assert_eq!(child.prng(), prng);
            assert_eq!(child.next_u64(), Source::with_prng(prng, *seed.as_bytes()).next_u64());
            firsts.push(Source::with_prng(prng, [3u8; 32]).next_u64());
        }
        assert_ne!(firsts[0], firsts[1]);
    }

    /// The bytes of a source under Poseidon2 are those of its words of 32 bits, the lowest first, and the bytes of
    /// a word that a draw does not take are not drawn again.
    #[test]
    fn the_bytes_of_a_source_under_poseidon2_are_those_of_its_words() {
        let mut words = Source::with_prng(PRNGId::Poseidon2, [4u8; 32]);
        let mut bytes = Source::with_prng(PRNGId::Poseidon2, [4u8; 32]);
        for len in [32usize, 3, 4, 70, 1, 257] {
            let mut got: Vec<u8> = vec![0; len];
            bytes.fill_bytes(&mut got);
            let want: Vec<u8> = (0..len.div_ceil(4)).flat_map(|_| words.next_u32().to_le_bytes()).collect();
            assert_eq!(got, want[..len]);
        }
    }
}
