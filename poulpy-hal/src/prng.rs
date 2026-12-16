use std::{
    array,
    sync::atomic::{Ordering, compiler_fence},
};

use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};
use rand_core::Rng;

use crate::source::{PrivateSeed, wipe_chacha8};

pub mod poseidon2;

/// Coefficients one stream of a seed serves in the sampling laws: coefficient `i` of a column reads stream
/// `i / STREAM_CHUNK`.
pub const STREAM_CHUNK: usize = 256;

/// Identity of a PRNG, as a module stores it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PRNGId {
    ChaCha8 = 0,
    Poseidon2 = 1,
}

/// A family of byte streams: `stream(seed, c)` of the sampling laws.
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

/// Words of 32 bits a block of [`Poseidon2`] holds.
pub(crate) const BLOCK_WORDS: usize = poseidon2::RATE;

/// Overwrites `words` with zeros, by stores the compiler keeps.
fn wipe_words<W: Copy + Default>(words: &mut [W]) {
    for word in words.iter_mut() {
        // SAFETY: `word` is an exclusive reference to a live word.
        unsafe { std::ptr::write_volatile(word, W::default()) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// The blocks of a stream of [`Poseidon2`], in order. The key and the counters are erased when it is dropped.
pub(crate) struct Poseidon2Blocks {
    key: [u64; 4],
    stream: u64,
    counter: u64,
}

impl Poseidon2Blocks {
    /// The blocks of stream `stream` of `seed`, from the first.
    pub(crate) fn new(seed: &[u8; 32], stream: u64) -> Self {
        let (words, _) = seed.as_chunks::<8>();
        Self {
            key: array::from_fn(|word| poseidon2::reduce(u64::from_le_bytes(words[word]))),
            stream,
            counter: 0,
        }
    }

    /// Writes the words of the next block into `words`.
    pub(crate) fn next(&mut self, words: &mut [u32; BLOCK_WORDS]) {
        let mut state: [u64; poseidon2::WIDTH] = [0; poseidon2::WIDTH];
        poseidon2::stream_state(&mut state, &self.key, self.stream, self.counter);
        poseidon2::permute(&mut state);
        *words = array::from_fn(|word| state[word] as u32);
        wipe_words(&mut state);
        self.counter += 1;
    }
}

impl Drop for Poseidon2Blocks {
    fn drop(&mut self) {
        wipe_words(&mut self.key);
        (self.stream, self.counter) = (0, 0);
        compiler_fence(Ordering::SeqCst);
    }
}

/// Poseidon2 over the Goldilocks field ([`poseidon2`]): a stream is the low halves of the elements of its blocks.
///
/// The key is the seed read as four words of eight bytes, the lowest byte first, each modulo the field. Block `j`
/// of stream `c` is the first [`poseidon2::RATE`] elements of the permutation of the state
/// [`poseidon2::stream_state`] writes for the key, `c` and `j`, and word `w` of the block, of 32 bits, is the low
/// half of its element `w`: the high half of an element is not read, for it is not uniform. The block counter
/// starts at zero.
///
/// A word is within `2^-64` of uniform, its value zero being that much likelier than any other. Its key, counters
/// and buffered output are erased when it is dropped.
pub struct Poseidon2 {
    blocks: Poseidon2Blocks,
    /// The words of the last block drawn, from `next` those not read yet.
    words: [u32; BLOCK_WORDS],
    next: usize,
}

impl PRNG for Poseidon2 {
    const ID: PRNGId = PRNGId::Poseidon2;

    fn stream(seed: &PrivateSeed, c: u64) -> Self {
        Self {
            blocks: Poseidon2Blocks::new(seed.as_bytes(), c),
            words: [0; BLOCK_WORDS],
            next: BLOCK_WORDS,
        }
    }

    #[inline(always)]
    fn next_u32(&mut self) -> u32 {
        if self.next == BLOCK_WORDS {
            self.blocks.next(&mut self.words);
            self.next = 0;
        }
        let word: u32 = self.words[self.next];
        self.next += 1;
        word
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let low: u64 = self.next_u32() as u64;
        low | (self.next_u32() as u64) << 32
    }
}

impl Drop for Poseidon2 {
    fn drop(&mut self) {
        wipe_words(&mut self.words);
        self.next = BLOCK_WORDS;
    }
}

#[cfg(test)]
mod tests {
    use std::mem::ManuallyDrop;

    use super::*;
    use crate::source::Source;

    /// The first word of each of four streams of the PRNG `P` under one seed.
    fn first_words<P: PRNG>() -> Vec<u64> {
        let seed = PrivateSeed::from([9u8; 32]);
        [0u64, 1, 2, 1 << 40]
            .iter()
            .map(|&stream| P::stream(&seed, stream).next_u64())
            .collect()
    }

    #[test]
    fn streams_of_one_seed_differ() {
        for first in [first_words::<ChaCha8>(), first_words::<Poseidon2>()] {
            for i in 0..first.len() {
                for j in 0..i {
                    assert_ne!(first[i], first[j], "streams {i} and {j}");
                }
            }
        }
        assert_ne!(first_words::<ChaCha8>(), first_words::<Poseidon2>());
    }

    /// Stream zero of the PRNG `P` is the source under `P`, and a word of 64 bits is two words of 32, the lower
    /// first.
    fn stream_zero_is_the_source<P: PRNG>() {
        let seed = PrivateSeed::from([9u8; 32]);
        let mut plain = Source::with_prng(P::ID, *seed.as_bytes());
        let mut zero = P::stream(&seed, 0);
        let mut words = P::stream(&seed, 0);
        for _ in 0..100 {
            let low = words.next_u32() as u64;
            let high = words.next_u32() as u64;
            let word = zero.next_u64();
            assert_eq!(word, low | high << 32);
            assert_eq!(plain.next_u64(), word);
        }
    }

    #[test]
    fn stream_zero_is_the_plain_source_and_a_64_bit_word_is_two_words_low_first() {
        stream_zero_is_the_source::<ChaCha8>();
        stream_zero_is_the_source::<Poseidon2>();
        let mut plain = Source::new([9u8; 32]);
        let mut zero = ChaCha8::stream(&PrivateSeed::from([9u8; 32]), 0);
        assert_eq!(plain.next_u64(), zero.next_u64());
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

        let mut stream = ManuallyDrop::new(Poseidon2::stream(&PrivateSeed::from([7u8; 32]), 3));
        stream.next_u32();
        // SAFETY: as above.
        unsafe { ManuallyDrop::drop(&mut stream) };
        assert_eq!((stream.words, stream.next), ([0; BLOCK_WORDS], BLOCK_WORDS));
        assert_eq!(
            (stream.blocks.key, stream.blocks.stream, stream.blocks.counter),
            ([0; 4], 0, 0)
        );
        assert_eq!(
            stream.next_u64(),
            Poseidon2::stream(&PrivateSeed::from([0u8; 32]), 0).next_u64()
        );
    }

    /// Word `w` of block `j` of stream `c` is the low half of element `w` of the permutation of the state of the
    /// key, of `c` and of `j`, and the key is the words of the seed modulo the field.
    #[test]
    fn a_word_of_poseidon2_is_the_low_half_of_an_element_of_its_block() {
        // The second word of the seed is the modulus plus two, and its fourth is all ones.
        let mut seed: [u8; 32] = std::array::from_fn(|i| i as u8);
        seed[8..16].copy_from_slice(&(poseidon2::P + 2).to_le_bytes());
        seed[24..].fill(0xFF);
        let key: [u64; 4] = [0x0706_0504_0302_0100, 2, 0x1716_1514_1312_1110, u64::MAX - poseidon2::P];
        for stream in [0u64, 5, 1 << 33] {
            let mut drawn = Poseidon2::stream(&PrivateSeed::from(seed), stream);
            for counter in 0..3u64 {
                let mut state: [u64; poseidon2::WIDTH] = [0; poseidon2::WIDTH];
                poseidon2::stream_state(&mut state, &key, stream, counter);
                poseidon2::permute(&mut state);
                for element in &state[..poseidon2::RATE] {
                    assert_eq!(drawn.next_u32(), *element as u32, "stream {stream}, block {counter}");
                }
            }
        }
    }
}
