use crate::source::PrivateSeed;

/// Coefficients one stream of a seed serves in the sampling laws: coefficient `i` of a column reads stream
/// `i / STREAM_CHUNK`.
pub const STREAM_CHUNK: usize = 256;

/// Identity of a source or sampling PRNG.
///
/// HAL names the PRNGs a module may sample under and implements none of them. A backend implements the streams of
/// those it samples under, checked against the instances of the independent reference backend, and refuses a module
/// under one it does not implement with [`refuse_prng`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PRNGId {
    /// ChaCha with 8 rounds, as `rand_chacha` lays it out: the seed is the key, `c` the stream number, and the block
    /// counter starts at zero.
    ChaCha8 = 0,
    /// Streams built from Plonky3's default width-12 Poseidon2 permutation over the Goldilocks field.
    /// The oracle defines how seed, stream and block numbers map to words. A backend may use the same
    /// permutation implementation and must reproduce the stream exactly.
    Poseidon2 = 1,
}

/// Generators for expanding seeds into coefficients. These choices do not
/// change the caller's source of seeds. Both rings use the same choices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplingPrngs {
    /// Uniform coefficients, including fresh ciphertext masks.
    pub uniform: PRNGId,
    /// Narrow and wide noise draws, including flooding.
    pub noise: PRNGId,
    /// Secret distributions, including ephemeral secrets in public-key encryption.
    pub secret: PRNGId,
}

impl SamplingPrngs {
    /// Use one generator for all three sampling families.
    pub const fn all(prng: PRNGId) -> Self {
        Self {
            uniform: prng,
            noise: prng,
            secret: prng,
        }
    }
}

impl Default for SamplingPrngs {
    fn default() -> Self {
        Self::all(PRNGId::ChaCha8)
    }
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
/// including when the stream is owned by a [`Source`](crate::source::Source): a stream is as secret as its seed.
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

#[cfg(test)]
pub(crate) mod testing {
    use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};
    use rand_core::Rng;

    use super::{PRNG, PRNGId};
    use crate::source::{PrivateSeed, Source};

    /// ChaCha8 for the unit tests of this crate, which has no backend to take it from.
    pub(crate) struct TestChaCha8(ChaCha8Rng);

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
}
