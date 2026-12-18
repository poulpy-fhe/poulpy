//! The portable and oracle streams use the same Plonky3 permutation and constants. Parity checks the
//! stream construction and sampling laws. It cannot detect an error common to the underlying permutation.

use std::{
    hint::black_box,
    sync::{
        OnceLock,
        atomic::{Ordering, compiler_fence},
    },
};

use p3_field::PrimeField64;
use p3_goldilocks::{
    GOLDILOCKS_POSEIDON2_RC_12_EXTERNAL_FINAL, GOLDILOCKS_POSEIDON2_RC_12_EXTERNAL_INITIAL, GOLDILOCKS_POSEIDON2_RC_12_INTERNAL,
    Goldilocks, Poseidon2ExternalLayerGoldilocks, Poseidon2InternalLayerGoldilocks, poseidon1::GOLDILOCKS_S_BOX_DEGREE,
};
use p3_poseidon2::ExternalLayerConstants;
use p3_symmetric::Permutation as _;
use poulpy_hal::{
    prng::{PRNG, PRNGId},
    source::PrivateSeed,
};

/// Elements of a state; the first eight are read, the other four are its capacity.
const WIDTH: usize = 12;
const RATE: usize = 8;

/// The permutation on the scalar layers of Plonky3: this crate chooses no algorithm by target feature.
type Permutation = p3_poseidon2::Poseidon2<
    Goldilocks,
    Poseidon2ExternalLayerGoldilocks<WIDTH>,
    Poseidon2InternalLayerGoldilocks,
    WIDTH,
    GOLDILOCKS_S_BOX_DEGREE,
>;

/// The permutation, built once: a stream holds no heap memory of its own.
fn permutation() -> &'static Permutation {
    static PERMUTATION: OnceLock<Permutation> = OnceLock::new();
    PERMUTATION.get_or_init(|| {
        Permutation::new(
            ExternalLayerConstants::new(
                GOLDILOCKS_POSEIDON2_RC_12_EXTERNAL_INITIAL.to_vec(),
                GOLDILOCKS_POSEIDON2_RC_12_EXTERNAL_FINAL.to_vec(),
            ),
            GOLDILOCKS_POSEIDON2_RC_12_INTERNAL.to_vec(),
        )
    })
}

/// Overwrites `words` with zeros that the compiler keeps.
fn wipe<W: Copy + Default>(words: &mut [W]) {
    words.fill(W::default());
    black_box(&mut *words);
    compiler_fence(Ordering::SeqCst);
}

/// A stream of [`PRNGId::Poseidon2`]: block `j` of stream `c` under the key `k` permutes
/// `[k0, k1, k2, k3, j mod 2^32, j / 2^32, c mod 2^32, c / 2^32, 1, 0, 0, 0]` and yields the low 32 bits of the
/// first eight elements, the key being the seed as four little-endian words reduced modulo the Goldilocks prime.
/// The key, the counters and the buffered words are erased when the stream is dropped.
pub struct Poseidon2 {
    key: [u64; 4],
    stream: u64,
    counter: u64,
    words: [u32; RATE],
    next: usize,
}

impl Poseidon2 {
    /// Builds the shared permutation when a CPU module selects Poseidon2.
    #[doc(hidden)]
    pub fn prepare() {
        permutation();
    }

    fn refill(&mut self) {
        let mut state: [Goldilocks; WIDTH] = [
            self.key[0],
            self.key[1],
            self.key[2],
            self.key[3],
            self.counter & 0xFFFF_FFFF,
            self.counter >> 32,
            self.stream & 0xFFFF_FFFF,
            self.stream >> 32,
            1,
            0,
            0,
            0,
        ]
        .map(Goldilocks::new);
        permutation().permute_mut(&mut state);
        for (word, element) in self.words.iter_mut().zip(&state) {
            *word = element.as_canonical_u64() as u32;
        }
        wipe(&mut state);
        self.counter += 1;
        self.next = 0;
    }
}

impl PRNG for Poseidon2 {
    const ID: PRNGId = PRNGId::Poseidon2;

    fn stream(seed: &PrivateSeed, c: u64) -> Self {
        // A caller-supplied Source can draw its first seed inside a fill on another module.
        permutation();
        let (words, _) = seed.as_bytes().as_chunks::<8>();
        Self {
            key: std::array::from_fn(|i| Goldilocks::new(u64::from_le_bytes(words[i])).as_canonical_u64()),
            stream: c,
            counter: 0,
            words: [0; RATE],
            next: RATE,
        }
    }

    fn next_u32(&mut self) -> u32 {
        if self.next == RATE {
            self.refill();
        }
        self.next += 1;
        self.words[self.next - 1]
    }

    fn next_u64(&mut self) -> u64 {
        let low = self.next_u32() as u64;
        low | (self.next_u32() as u64) << 32
    }
}

impl Drop for Poseidon2 {
    fn drop(&mut self) {
        wipe(&mut self.key);
        wipe(&mut self.words);
        (self.stream, self.counter, self.next) = (0, 0, RATE);
        compiler_fence(Ordering::SeqCst);
    }
}
