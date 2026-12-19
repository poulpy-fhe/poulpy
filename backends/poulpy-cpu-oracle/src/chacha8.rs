//! The oracle's instance of [`PRNGId::ChaCha8`], from the official `rand_chacha`: the reference the PRNG parity suite
//! checks every backend's draws against.

use std::sync::atomic::{Ordering, compiler_fence};

use poulpy_hal::{
    prng::{PRNG, PRNGId},
    source::PrivateSeed,
};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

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
        // SAFETY: `self.0` is a live value this drop holds exclusively, and a `ChaCha8Rng` owns no resource that
        // overwriting it without a drop would leak.
        unsafe { std::ptr::write_volatile(&mut self.0, ChaCha8Rng::from_seed([0u8; 32])) };
        compiler_fence(Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use std::mem::ManuallyDrop;

    use poulpy_hal::source::Source;

    use super::*;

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
    fn stream_zero_is_the_source_and_a_64_bit_word_is_two_words_low_first() {
        let seed = PrivateSeed::from([9u8; 32]);
        let mut source = Source::from_prng::<ChaCha8>(*seed.as_bytes());
        let mut zero = ChaCha8::stream(&seed, 0);
        let mut words = ChaCha8::stream(&seed, 0);
        for _ in 0..100 {
            let low = words.next_u32() as u64;
            let high = words.next_u32() as u64;
            let word = zero.next_u64();
            assert_eq!(word, low | high << 32);
            assert_eq!(source.next_u64(), word);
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
