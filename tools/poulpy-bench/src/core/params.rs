use std::fmt::Display;

use poulpy_core::layouts::{Base2K, Degree, Dnum, GGLWEInfos, GGLWELayout, LWEInfos, Rank, TorusPrecision};
use serde::{Deserialize, Serialize};

/// Core GLWE layout parameters used by all core-layer and scheme-layer benchmarks.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CoreParams {
    pub n: u32,
    pub base2k: u32,
    pub k: u32,
    pub rank: u32,
    pub dsize: u32,
}

impl Display for CoreParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "(n={},base2k={},k={},rank={},dsize={})",
            self.n, self.base2k, self.k, self.rank, self.dsize
        )
    }
}

impl Default for CoreParams {
    fn default() -> Self {
        Self {
            n: 1 << 12,
            base2k: 18,
            k: 54,
            rank: 1,
            dsize: 1,
        }
    }
}

/// Splits a total key width `k` into `(dnum, k_aux)` so that
/// `dnum * dsize * base2k + k_aux == k` exactly: the guard `k_aux` is one gadget
/// digit plus the remainder of `k` modulo the digit width, and `dnum` covers
/// the rest via [`GGLWELayout::dnum_for_input`].
pub fn key_dnum_k_aux(k: u32, base2k: u32, dsize: u32) -> (u32, u32) {
    let digit: u32 = dsize * base2k;
    assert!(
        k >= 2 * digit,
        "k ({k}) must hold at least one gadget digit plus one digit of guard ({digit} bits each)"
    );
    let k_aux: u32 = digit + k % digit;
    let dnum: u32 = GGLWELayout::dnum_for_input(TorusPrecision(k - k_aux), poulpy_core::layouts::k_digit_of(base2k, dsize)).0;
    (dnum, k_aux)
}

/// [`key_dnum_k_aux`] of the narrowest key that decomposes an input of
/// `input_k` bits exactly, with one gadget digit of guard.
pub fn switching_key_dnum_k_aux(input_k: u32, base2k: u32, dsize: u32) -> (u32, u32) {
    let digit: u32 = dsize * base2k;
    key_dnum_k_aux(input_k.next_multiple_of(digit) + digit, base2k, dsize)
}

/// A batch of independent switches with a common key layout.
pub struct KeyswitchDftSumParams {
    pub key: GGLWELayout,
}

pub(crate) const DFT_SUM_TERMS: usize = 16;

impl Display for KeyswitchDftSumParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let k = &self.key;
        write!(
            f,
            "(n={},base2k={},terms={DFT_SUM_TERMS},dnum={},dsize={},key_limbs={},k_offset={},\
             k_digit={},k_aux={},rank_in={},rank_out={},stride={})",
            k.n.0,
            k.base2k.0,
            k.dnum.0,
            k.dsize().0,
            k.size(),
            k.k_offset.0,
            k.k_digit.0,
            k.k_aux.0,
            k.rank_in.0,
            k.rank_out.0,
            k.stride,
        )
    }
}

/// One small point and a wide first-factor workload. Both keep sixteen
/// independent 31-limb keys, so this sweep has its own bench binary.
pub fn default_bench_params_keyswitch_dft_sum() -> [KeyswitchDftSumParams; 2] {
    // Lower the two input limbs to the bottom of 28 raised limbs.
    // The guard covers one digit and log2 of the larger degree.
    let base2k = 50;
    let k_digit = 2 * base2k;
    [1 << 10, 1 << 16].map(|n| KeyswitchDftSumParams {
        key: GGLWELayout {
            n: Degree(n),
            base2k: Base2K(base2k),
            rank_in: Rank(1),
            rank_out: Rank(1),
            dnum: Dnum(1),
            k_digit: TorusPrecision(k_digit),
            k_offset: TorusPrecision(28 * base2k - k_digit),
            k_aux: TorusPrecision(k_digit + 16),
            stride: 1,
        },
    })
}

pub fn default_bench_params_core() -> Vec<CoreParams> {
    vec![
        CoreParams {
            n: 1 << 12,
            base2k: 52,
            k: 54 * 2,
            rank: 1,
            dsize: 1,
        },
        CoreParams {
            n: 1 << 13,
            base2k: 52,
            k: 54 * 3,
            rank: 1,
            dsize: 1,
        },
        CoreParams {
            n: 1 << 14,
            base2k: 52,
            k: 54 * 6,
            rank: 1,
            dsize: 1,
        },
        CoreParams {
            n: 1 << 15,
            base2k: 52,
            k: 54 * 12,
            rank: 1,
            dsize: 3,
        },
        CoreParams {
            n: 1 << 16,
            base2k: 52,
            k: 54 * 24,
            rank: 1,
            dsize: 6,
        },
    ]
}

/// Public-key encryption at four 17-bit limbs, ranks {1, 2, 4}, ring degrees {2^11, 2^14}.
pub fn default_bench_params_encrypt_pk() -> Vec<CoreParams> {
    let mut result = Vec::new();
    for n in [1 << 11, 1 << 14] {
        for rank in [1, 2, 4] {
            result.push(CoreParams {
                n,
                base2k: 17,
                k: 4 * 17,
                rank,
                dsize: 1,
            });
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sum_ids_distinguish_equal_limb_counts() {
        let [aligned, _] = default_bench_params_keyswitch_dft_sum();
        let mut key = aligned.key;
        key.k_digit.0 -= 1;
        key.k_aux.0 += 1;
        assert_eq!(aligned.key.dsize(), key.dsize());
        assert_eq!(aligned.key.size(), key.size());
        assert_ne!(aligned.key.max_input_k(), key.max_input_k());
        assert_ne!(aligned.to_string(), KeyswitchDftSumParams { key }.to_string());
    }
}
