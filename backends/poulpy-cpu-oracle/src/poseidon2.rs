//! The streams of [`PRNGId::Poseidon2`], which HAL names and this oracle defines.

use std::{
    array,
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

/// Elements of a state.
const WIDTH: usize = 12;

/// Elements of a state its block reads: the other four are its capacity.
const RATE: usize = 8;

/// The permutation on the portable layers of Plonky3, which every target builds alike: its default instance runs
/// SIMD layers on some.
type Permutation = p3_poseidon2::Poseidon2<
    Goldilocks,
    Poseidon2ExternalLayerGoldilocks<WIDTH>,
    Poseidon2InternalLayerGoldilocks,
    WIDTH,
    GOLDILOCKS_S_BOX_DEGREE,
>;

/// The permutation, built once: a stream holds no heap memory of its own.
pub(crate) fn permutation() -> &'static Permutation {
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

/// The first element of the capacity of the state of a block, which tells a stream block apart from the other uses
/// of the permutation: the others are zero.
const STREAM: u64 = 1;

/// Overwrites `words` with zeros. `black_box` keeps the stores, which a value about to be dropped would let the
/// compiler skip.
fn wipe<W: Copy + Default>(words: &mut [W]) {
    words.fill(W::default());
    black_box(&mut *words);
    compiler_fence(Ordering::SeqCst);
}

/// The streams of Poseidon2 over the Goldilocks field, the integers modulo `P = 2^64 - 2^32 + 1`: the definition of
/// [`PRNGId::Poseidon2`].
///
/// The permutation is the width-12 Poseidon2 of Plonky3 with its default round constants: the S-box `x^7`, 8 external
/// rounds and 22 internal ones, the round constants of the Grain LFSR for these parameters.
///
/// The key is the seed read as four words of eight bytes, the lowest byte first, each reduced modulo `P`. Block `j`
/// of stream `c` is the permutation of the state
///
/// ```text
/// [key[0], key[1], key[2], key[3], j mod 2^32, floor(j / 2^32), c mod 2^32, floor(c / 2^32), 1, 0, 0, 0]
/// ```
///
/// and its words of 32 bits are the low halves of the first eight elements of the permuted state, in order: the high
/// half of an element is not read, for it is not uniform. The block counter starts at zero, and a word of 64 bits is
/// two words of 32, the lower first.
///
/// A word is within `2^-64` of uniform, zero being that much likelier than any other value. The key, the counters and
/// the buffered words are erased when the stream is dropped.
pub struct Poseidon2 {
    key: [u64; 4],
    stream: u64,
    counter: u64,
    /// The words of the last block, from `next` those not read yet.
    words: [u32; RATE],
    next: usize,
}

impl Poseidon2 {
    /// Buffers the words of the next block.
    fn next_block(&mut self) {
        let mut state: [Goldilocks; WIDTH] = [
            self.key[0],
            self.key[1],
            self.key[2],
            self.key[3],
            self.counter & 0xFFFF_FFFF,
            self.counter >> 32,
            self.stream & 0xFFFF_FFFF,
            self.stream >> 32,
            STREAM,
            0,
            0,
            0,
        ]
        .map(Goldilocks::new);
        permutation().permute_mut(&mut state);
        self.words = array::from_fn(|word| state[word].as_canonical_u64() as u32);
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
            key: array::from_fn(|word| Goldilocks::new(u64::from_le_bytes(words[word])).as_canonical_u64()),
            stream: c,
            counter: 0,
            words: [0; RATE],
            next: RATE,
        }
    }

    fn next_u32(&mut self) -> u32 {
        if self.next == RATE {
            self.next_block();
        }
        let word: u32 = self.words[self.next];
        self.next += 1;
        word
    }

    fn next_u64(&mut self) -> u64 {
        let low: u64 = self.next_u32() as u64;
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

#[cfg(test)]
mod tests {
    use std::mem::ManuallyDrop;

    use poulpy_hal::{
        prng::{PRNG, STREAM_CHUNK},
        source::PrivateSeed,
    };

    use super::Poseidon2;

    /// The golden words of the definition: the first five words of 64 bits of streams 0 and `2^33` of two seeds,
    /// across the boundary of the first block. The second seed has a word at the modulus plus two, reduced to two,
    /// and a word of all ones.
    #[test]
    fn test_poseidon2_streams_match_their_definition() {
        let ascending: [u8; 32] = std::array::from_fn(|i| i as u8);
        let mut edge: [u8; 32] = ascending;
        edge[8..16].copy_from_slice(&0xFFFF_FFFF_0000_0003u64.to_le_bytes());
        edge[24..].fill(0xFF);
        let golden: [([u8; 32], u64, [u64; 5]); 4] = [
            (
                ascending,
                0,
                [
                    0x94FD_DBBA_E855_D3FA,
                    0x3746_38AF_CE29_6247,
                    0x08D0_15C8_85D5_CA69,
                    0x7C3A_FF96_C0B0_6DE7,
                    0xD0C9_250A_DBB8_BED4,
                ],
            ),
            (
                ascending,
                1 << 33,
                [
                    0xD5DD_C103_2890_B206,
                    0x75D0_2078_4371_4644,
                    0x9832_B501_5A96_2BF2,
                    0x07AA_2BEC_B535_283D,
                    0x5AE6_066D_F98C_9312,
                ],
            ),
            (
                edge,
                0,
                [
                    0xA8D2_8AB6_486B_79DB,
                    0xDC93_B2D3_AA56_EE8D,
                    0xFCB7_6839_A244_43A3,
                    0x7B1B_7276_E584_EE8C,
                    0xE83E_69FD_0C9F_CAC2,
                ],
            ),
            (
                edge,
                1 << 33,
                [
                    0x9B6F_CDB9_82E1_7327,
                    0xDEC2_EEC5_ADD7_EA13,
                    0x74CE_8972_244B_9356,
                    0x09CF_0C58_F1B1_A17E,
                    0x9685_3F71_C410_F810,
                ],
            ),
        ];
        for (seed, c, words) in golden {
            let mut stream = Poseidon2::stream(&PrivateSeed::from(seed), c);
            for (i, word) in words.into_iter().enumerate() {
                assert_eq!(stream.next_u64(), word, "word {i} of stream {c}");
            }
        }
    }

    /// A word of 64 bits is two words of 32, the lower first, and the streams of one seed differ.
    #[test]
    fn test_poseidon2_words_and_streams() {
        let seed = PrivateSeed::from([9u8; 32]);
        let (mut wide, mut narrow) = (Poseidon2::stream(&seed, 3), Poseidon2::stream(&seed, 3));
        for _ in 0..2 * STREAM_CHUNK {
            let low: u64 = narrow.next_u32() as u64;
            assert_eq!(wide.next_u64(), low | (narrow.next_u32() as u64) << 32);
        }
        let first: Vec<u64> = [0u64, 1, 2, 1 << 40].map(|c| Poseidon2::stream(&seed, c).next_u64()).to_vec();
        for i in 0..first.len() {
            assert!(!first[..i].contains(&first[i]), "stream {i} repeats an earlier one");
        }
    }

    #[test]
    fn test_poseidon2_dropped_stream_holds_the_state_of_stream_zero_of_the_zero_seed() {
        let mut stream = ManuallyDrop::new(Poseidon2::stream(&PrivateSeed::from([7u8; 32]), 3));
        stream.next_u64();
        // SAFETY: the stream is dropped once, and its destructor leaves a valid value and frees nothing, so the
        // draw below is defined.
        unsafe { ManuallyDrop::drop(&mut stream) };
        assert_eq!(
            stream.next_u64(),
            Poseidon2::stream(&PrivateSeed::from([0u8; 32]), 0).next_u64()
        );
    }
}
