//! ChaCha8 for the cleartext unit tests of this crate, which has no backend to take a PRNG from.

use poulpy_hal::{
    prng::{PRNG, PRNGId},
    source::{PrivateSeed, Source},
};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

struct TestChaCha8(ChaCha8Rng);

impl PRNG for TestChaCha8 {
    const ID: PRNGId = PRNGId::ChaCha8;

    fn stream(seed: &PrivateSeed, c: u64) -> Self {
        let mut rng = ChaCha8Rng::from_seed(*seed.as_bytes());
        rng.set_stream(c);
        Self(rng)
    }

    fn next_u32(&mut self) -> u32 {
        self.0.next_u32()
    }

    fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }
}

/// A source of stream zero of `seed` under ChaCha8.
pub(crate) fn source(seed: [u8; 32]) -> Source {
    Source::from_prng::<TestChaCha8>(seed)
}
