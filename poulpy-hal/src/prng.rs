use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};
use rand_core::Rng;

/// Coefficients one stream of a seed serves in the sampling laws: coefficient `i` of a column reads stream
/// `i / STREAM_CHUNK`.
pub const STREAM_CHUNK: usize = 256;

/// Identity of a PRNG, as a module stores it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PRNGId {
    ChaCha8 = 0,
}

/// A family of byte streams: `stream(seed, c)` of the sampling laws.
pub trait PRNG: Sized + 'static {
    /// The identity a module stores to select this PRNG.
    const ID: PRNGId;

    /// Opens stream `c` of `seed` at its first byte.
    fn stream(seed: [u8; 32], c: u64) -> Self;

    /// The next four bytes of the stream, little-endian.
    fn next_u32(&mut self) -> u32;

    /// The next eight bytes of the stream, little-endian.
    fn next_u64(&mut self) -> u64;
}

/// ChaCha with 8 rounds: the seed is the key, `c` the stream number, and the block counter starts at zero.
pub struct ChaCha8(ChaCha8Rng);

impl PRNG for ChaCha8 {
    const ID: PRNGId = PRNGId::ChaCha8;

    fn stream(seed: [u8; 32], c: u64) -> Self {
        let mut rng = ChaCha8Rng::from_seed(seed);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Source;

    #[test]
    fn streams_of_one_seed_differ() {
        let seed = [9u8; 32];
        let first: Vec<u64> = [0u64, 1, 2, 1 << 40]
            .iter()
            .map(|&stream| ChaCha8::stream(seed, stream).next_u64())
            .collect();
        for i in 0..first.len() {
            for j in 0..i {
                assert_ne!(first[i], first[j], "streams {i} and {j}");
            }
        }
    }

    #[test]
    fn stream_zero_is_the_plain_source_and_a_64_bit_word_is_two_words_low_first() {
        let seed = [9u8; 32];
        let mut plain = Source::new(seed);
        let mut zero = ChaCha8::stream(seed, 0);
        let mut words = ChaCha8::stream(seed, 0);
        for _ in 0..100 {
            let low = words.next_u32() as u64;
            let high = words.next_u32() as u64;
            let word = zero.next_u64();
            assert_eq!(word, low | high << 32);
            assert_eq!(plain.next_u64(), word);
        }
    }
}
