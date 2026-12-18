use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};
use rand_core::Rng;

use crate::source::{PrivateSeed, wipe_chacha8};

/// Coefficients one stream of a seed serves in the sampling laws: coefficient `i` of a column reads stream
/// `i / STREAM_CHUNK`.
pub const STREAM_CHUNK: usize = 256;

/// Identity of a PRNG, as a module stores it.
///
/// HAL names the PRNGs a module may sample under. A backend that samples under one implements its streams, and
/// refuses a module under one it does not implement with [`refuse_prng`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PRNGId {
    /// [`ChaCha8`].
    ChaCha8 = 0,
    /// Streams of the Poseidon2 permutation over the Goldilocks field at width 12, the default instance of
    /// Plonky3, for a sampling a proof states. HAL implements no stream for it: the independent reference backend
    /// defines it, and a backend that samples under it reproduces that definition.
    Poseidon2 = 1,
}

/// Refuses a module or a draw under a PRNG the backend does not sample under: the one refusal every backend
/// makes for it.
///
/// # Panics
///
/// Always.
#[cold]
pub fn refuse_prng(id: PRNGId) -> ! {
    panic!("the backend does not sample under {id:?}")
}

/// A family of byte streams: `stream(seed, c)` of the sampling laws.
///
/// Implementations must erase each stream's key, counters and buffered output on drop,
/// including when the stream is owned by a [`Source`](crate::source::Source).
pub trait PRNG: Sized + 'static {
    /// The identity a module stores to select this PRNG.
    const ID: PRNGId;

    /// Opens stream `c` of `seed` at its first byte.
    fn stream(seed: &PrivateSeed, c: u64) -> Self;

    /// The next four bytes of the stream, little-endian.
    fn next_u32(&mut self) -> u32;

    /// The next eight bytes of the stream, little-endian.
    fn next_u64(&mut self) -> u64;
}

/// ChaCha with 8 rounds: the seed is the key, `c` the stream number, and the block counter starts at zero.
/// Its key, counters and buffered output are erased when it is dropped.
pub struct ChaCha8(ChaCha8Rng);

impl PRNG for ChaCha8 {
    const ID: PRNGId = PRNGId::ChaCha8;

    fn stream(seed: &PrivateSeed, c: u64) -> Self {
        let mut rng = ChaCha8Rng::from_seed(*seed.as_bytes());
        rng.set_stream(c);
        Self(rng)
    }

    #[inline(always)]
    fn next_u32(&mut self) -> u32 {
        self.0.next_u32()
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }
}

impl Drop for ChaCha8 {
    fn drop(&mut self) {
        wipe_chacha8(&mut self.0);
    }
}

#[cfg(test)]
mod tests {
    use std::mem::ManuallyDrop;

    use super::*;
    use crate::source::Source;

    #[test]
    fn streams_of_one_seed_differ() {
        let seed = PrivateSeed::from([9u8; 32]);
        let first: Vec<u64> = [0u64, 1, 2, 1 << 40]
            .iter()
            .map(|&stream| ChaCha8::stream(&seed, stream).next_u64())
            .collect();
        for i in 0..first.len() {
            for j in 0..i {
                assert_ne!(first[i], first[j], "streams {i} and {j}");
            }
        }
    }

    #[test]
    fn stream_zero_is_the_plain_source_and_a_64_bit_word_is_two_words_low_first() {
        let seed = PrivateSeed::from([9u8; 32]);
        let mut plain = Source::new(*seed.as_bytes());
        let mut zero = ChaCha8::stream(&seed, 0);
        let mut words = ChaCha8::stream(&seed, 0);
        for _ in 0..100 {
            let low = words.next_u32() as u64;
            let high = words.next_u32() as u64;
            let word = zero.next_u64();
            assert_eq!(word, low | high << 32);
            assert_eq!(plain.next_u64(), word);
        }
    }

    #[test]
    fn a_dropped_stream_holds_the_state_of_stream_zero_of_the_zero_seed() {
        let mut stream = ManuallyDrop::new(ChaCha8::stream(&PrivateSeed::from([7u8; 32]), 3));
        stream.next_u64();
        // SAFETY: the stream is dropped once, and its destructor leaves a valid value and frees nothing, so the
        // draw below is defined.
        unsafe { ManuallyDrop::drop(&mut stream) };
        assert_eq!(
            stream.next_u64(),
            ChaCha8::stream(&PrivateSeed::from([0u8; 32]), 0).next_u64()
        );
    }
}
