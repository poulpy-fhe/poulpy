//! The Poseidon2 permutation over the Goldilocks field at width 12.
//!
//! The field is the integers modulo `P = 2^64 - 2^32 + 1`, an element being the `u64` below `P` that represents it.
//! The permutation is the instance of Poseidon2 (<https://eprint.iacr.org/2023/323>) of the S-box `x^7`, of 8
//! external rounds and of 22 internal rounds: its round constants are those of the Grain LFSR for these parameters,
//! its external matrix is built from the circulant of `(2, 3, 1, 1)`, and its internal matrix is the all-ones
//! matrix plus [`DIAGONAL`]. It is the default width-12 Goldilocks instance of Plonky3.
//!
//! A state is absorbed into and read from its first [`RATE`] elements, and the last four, the capacity, tell the
//! uses of the permutation apart: [`STREAM`] is the capacity of a block of the [`Poseidon2`](super::Poseidon2) PRNG.
//!
//! The arithmetic takes no branch on a value: a state may hold a seed.

/// The modulus of the field.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;

/// `2^64` modulo [`P`].
const EPSILON: u64 = 0xFFFF_FFFF;

/// Elements of a state.
pub const WIDTH: usize = 12;

/// Elements of a state that are absorbed into and read: the others are its capacity.
pub const RATE: usize = 8;

/// External rounds before the internal ones, and after them.
pub const HALF_EXTERNAL_ROUNDS: usize = 4;

/// Internal rounds.
pub const INTERNAL_ROUNDS: usize = 22;

/// The first element of the capacity of the state a block of a stream is the permutation of: the others are zero.
pub const STREAM: u64 = 1;

/// The constants of the external rounds before the internal ones.
pub const EXTERNAL_INITIAL: [[u64; WIDTH]; HALF_EXTERNAL_ROUNDS] = [
    [
        0x13DC_F33A_BA21_4F46,
        0x30B3_B654_A1DA_6D83,
        0x1FC6_34AD_A615_9B56,
        0x9374_5996_4DC0_3466,
        0xEDD2_EF2C_A794_9924,
        0xEDE9_AFFD_E0E2_2F68,
        0x8515_B9D6_BAC9_282D,
        0x6B5C_07B4_E9E9_00D8,
        0x1EC6_6368_838C_8A08,
        0x9042_367D_80D1_FBAB,
        0x4002_8356_4A3C_3799,
        0x4A00_BE04_66BC_A75E,
    ],
    [
        0x7913_BEEE_58E3_817F,
        0xF545_E885_3223_7D90,
        0x22F8_CB87_3604_2005,
        0x6F04_990E_247A_2623,
        0xFE22_E87B_A37C_38CD,
        0xD20E_32C8_5FFE_2815,
        0x1172_2767_4048_FE73,
        0x4E9F_B7EA_98A6_B145,
        0xE086_6C23_2B8A_F08B,
        0x00BB_C779_1688_4964,
        0x7031_C0FB_990D_7116,
        0x240A_9E87_CF35_108F,
    ],
    [
        0x2E63_63A5_A122_44B3,
        0x5E1C_3787_D1B5_011C,
        0x4132_660E_2A19_6E8B,
        0x3A01_3B64_8D3D_4327,
        0xF798_39F4_9888_EA43,
        0xFE85_658E_BAFE_1439,
        0xB688_9825_A142_40BD,
        0x5784_5360_5541_382B,
        0x4508_CDA8_F6B6_3CE9,
        0x9C3E_F358_4868_4C91,
        0x0812_BDE2_3C87_178C,
        0xFE49_638F_7F72_2C14,
    ],
    [
        0x8E3F_688C_E885_CBF5,
        0xB8E1_10AC_F746_A87D,
        0xB4B2_E897_3A6D_ABEF,
        0x9E71_4C5D_A3D4_62EC,
        0x6438_F903_3D3D_0C15,
        0x2431_2F7C_F1A2_7199,
        0x23F8_43BB_47AC_BF71,
        0x9183_F11A_34BE_9F01,
        0x8390_62FB_B9D4_5DBF,
        0x24B5_6E7E_6C2E_43FA,
        0xE168_3DA6_1C96_2A72,
        0xA95C_6397_1A19_BFA7,
    ],
];

/// The constants of the external rounds after the internal ones.
pub const EXTERNAL_FINAL: [[u64; WIDTH]; HALF_EXTERNAL_ROUNDS] = [
    [
        0xC68B_E7C9_4882_A24D,
        0xAF99_6D5D_5CDA_EDD9,
        0x9717_F025_E7DA_F6A5,
        0x6436_679E_6E72_16F4,
        0x8A22_3D99_047A_F267,
        0xBB51_2E35_A133_BA9A,
        0xFBBF_4409_7671_AA03,
        0xF040_58EB_F681_1E61,
        0x5CCA_8470_3FAC_7FFB,
        0x9B55_C794_5DE6_469F,
        0x8E05_BF09_808E_934F,
        0x2EA9_00DE_8763_07D7,
    ],
    [
        0x7748_FFF2_B38D_FB89,
        0x6B99_A676_DD3B_5D81,
        0xAC4B_B7C6_27CF_7C13,
        0xADB6_EBE5_E9E2_F5BA,
        0x2D33_378C_AFA2_4AE3,
        0x1E5B_7380_7543_F8C2,
        0x0920_8814_BFEB_B10F,
        0x782E_64B6_BB5B_93DD,
        0xADD5_A48E_AC90_B50F,
        0xADD4_C54C_736E_A4B1,
        0xD58D_BB86_ED81_7FD8,
        0x6D5E_D1A5_33F3_4DDD,
    ],
    [
        0x2868_6AA3_E36B_7CB9,
        0x591A_BD34_7668_9F36,
        0x047D_7666_78F1_3875,
        0xA2A1_1112_625F_5B49,
        0x21FD_10A3_F830_4958,
        0xF9B4_0711_443B_0280,
        0xD269_7EB8_B2BD_E88E,
        0x3493_790B_5173_1B3F,
        0x11CA_F9DD_7376_4023,
        0x7ACF_B8F7_2878_164E,
        0x744E_C4DB_23CE_FC26,
        0x1E00_E58F_422C_6340,
    ],
    [
        0x21DD_28D9_06A6_2DDA,
        0xF32A_46AB_5F46_5B5F,
        0xBFCE_1320_1F3F_7E6B,
        0xF30D_2E7A_DB53_04E2,
        0xECDF_4EE4_ABAD_48E9,
        0xF94E_8218_2D39_5019,
        0x4EE5_2E37_44D8_87C5,
        0xA134_1C7C_AC00_83B2,
        0x2302_FB26_C30C_834A,
        0xAEA3_C587_273B_F7D3,
        0xF798_E249_6182_3EC7,
        0x962D_EBA3_E9A2_CD94,
    ],
];

/// The constants of the internal rounds, each added to the first element of the state.
pub const INTERNAL: [u64; INTERNAL_ROUNDS] = [
    0x4ADF_842A_A75D_4316,
    0xF8FB_B871_AA4A_B4EB,
    0x68E8_5B6E_B2DD_6AEB,
    0x07A0_B06B_2D27_0380,
    0xD94E_0228_BD28_2DE4,
    0x8BDD_91D3_250C_5278,
    0x209C_68B8_8BBA_778F,
    0xB5E1_8CDA_B77F_3877,
    0xB296_A3E8_08DA_93FA,
    0x8370_ECBD_A11A_327E,
    0x3F90_7528_3775_DAD8,
    0xB780_95BB_23C6_AA84,
    0x3F36_B9FE_72AD_4E5F,
    0x69BC_9678_0B10_B553,
    0x3F1D_341F_2EB7_B881,
    0x4E93_9E98_1583_8818,
    0xDA36_6B3A_E2A3_1604,
    0xBC89_DB1E_7287_D509,
    0x6102_F411_F9EF_5659,
    0x5872_5C5E_7AC1_F0AB,
    0x0DF5_856C_7988_83E7,
    0xF7BB_62A8_DA4C_961B,
];

/// The diagonal the internal matrix adds to the all-ones matrix: `-2, 1, 2, 1/2, 3, 4, -1/2, -3, -4, 1/4, -1/4`
/// and `1/8`.
pub const DIAGONAL: [u64; WIDTH] = [
    0xFFFF_FFFE_FFFF_FFFF,
    0x0000_0000_0000_0001,
    0x0000_0000_0000_0002,
    0x7FFF_FFFF_8000_0001,
    0x0000_0000_0000_0003,
    0x0000_0000_0000_0004,
    0x7FFF_FFFF_8000_0000,
    0xFFFF_FFFE_FFFF_FFFE,
    0xFFFF_FFFE_FFFF_FFFD,
    0xBFFF_FFFF_4000_0001,
    0x3FFF_FFFF_C000_0000,
    0xDFFF_FFFF_2000_0001,
];

const _: () = {
    let mut round: usize = 0;
    while round < HALF_EXTERNAL_ROUNDS {
        let mut i: usize = 0;
        while i < WIDTH {
            assert!(
                EXTERNAL_INITIAL[round][i] < P && EXTERNAL_FINAL[round][i] < P,
                "a round constant is an element"
            );
            i += 1;
        }
        round += 1;
    }
    let mut round: usize = 0;
    while round < INTERNAL_ROUNDS {
        assert!(INTERNAL[round] < P, "a round constant is an element");
        round += 1;
    }
    let mut i: usize = 0;
    while i < WIDTH {
        assert!(DIAGONAL[i] < P, "an entry of the diagonal is an element");
        i += 1;
    }
};

/// All ones when `bit` is set, and zero otherwise.
#[inline(always)]
const fn mask(bit: bool) -> u64 {
    (bit as u64).wrapping_neg()
}

/// The element `value` represents: `value` less [`P`] when it is not below it.
#[inline(always)]
pub const fn reduce(value: u64) -> u64 {
    let (reduced, borrow) = value.overflowing_sub(P);
    let keep: u64 = mask(borrow);
    (value & keep) | (reduced & !keep)
}

/// `a + b` for two elements.
#[inline(always)]
const fn add(a: u64, b: u64) -> u64 {
    let (sum, carry) = a.overflowing_add(b);
    let (reduced, borrow) = sum.overflowing_sub(P);
    // The sum is below the modulus when it neither carried nor reached it.
    let keep: u64 = mask(!carry & borrow);
    (sum & keep) | (reduced & !keep)
}

/// `a - b` for two elements.
#[cfg(test)]
const fn sub(a: u64, b: u64) -> u64 {
    let (difference, borrow) = a.overflowing_sub(b);
    difference.wrapping_add(P & mask(borrow))
}

/// `a b` for two elements.
#[inline(always)]
const fn mul(a: u64, b: u64) -> u64 {
    let product: u128 = a as u128 * b as u128;
    let (low, high): (u64, u64) = (product as u64, (product >> 64) as u64);
    // `2^64 = EPSILON` and `2^96 = -1` modulo `P`.
    let (t0, borrow) = low.overflowing_sub(high >> 32);
    let t0: u64 = t0.wrapping_sub(EPSILON & mask(borrow));
    let (t1, carry) = t0.overflowing_add((high & EPSILON) * EPSILON);
    reduce(t1.wrapping_add(EPSILON & mask(carry)))
}

/// `x^7`.
#[inline(always)]
const fn sbox(x: u64) -> u64 {
    let x2: u64 = mul(x, x);
    let x4: u64 = mul(x2, x2);
    mul(mul(x4, x2), x)
}

/// The external matrix on `state`: the circulant of `(2, 3, 1, 1)` on each four elements, then each element plus
/// the sum of those at its place modulo four.
#[inline(always)]
fn external(state: &mut [u64; WIDTH]) {
    for x in state.as_chunks_mut::<4>().0 {
        let (t01, t23): (u64, u64) = (add(x[0], x[1]), add(x[2], x[3]));
        let t0123: u64 = add(t01, t23);
        let (t01123, t01233): (u64, u64) = (add(t0123, x[1]), add(t0123, x[3]));
        *x = [
            add(t01123, t01),
            add(t01123, add(x[2], x[2])),
            add(t01233, t23),
            add(t01233, add(x[0], x[0])),
        ];
    }
    let mut sums: [u64; 4] = [0; 4];
    for x in state.as_chunks::<4>().0 {
        for (sum, &value) in sums.iter_mut().zip(x) {
            *sum = add(*sum, value);
        }
    }
    for (i, value) in state.iter_mut().enumerate() {
        *value = add(*value, sums[i % 4]);
    }
}

/// The internal matrix on `state`: each element times its entry of [`DIAGONAL`], plus the sum of them all.
#[inline(always)]
fn internal(state: &mut [u64; WIDTH]) {
    let sum: u64 = state.iter().fold(0, |sum, &value| add(sum, value));
    for (value, &entry) in state.iter_mut().zip(&DIAGONAL) {
        *value = add(sum, mul(*value, entry));
    }
}

/// Permutes `state`, of elements.
pub fn permute(state: &mut [u64; WIDTH]) {
    debug_assert!(state.iter().all(|&value| value < P), "a state holds elements");
    external(state);
    for constants in &EXTERNAL_INITIAL {
        for (value, &constant) in state.iter_mut().zip(constants) {
            *value = sbox(add(*value, constant));
        }
        external(state);
    }
    for &constant in &INTERNAL {
        state[0] = sbox(add(state[0], constant));
        internal(state);
    }
    for constants in &EXTERNAL_FINAL {
        for (value, &constant) in state.iter_mut().zip(constants) {
            *value = sbox(add(*value, constant));
        }
        external(state);
    }
}

/// Writes into `state` the state that block `counter` of stream `stream` under the key `key`, of elements, is the
/// permutation of: the key, the two halves of the counter, the lower first, those of the stream number, then
/// [`STREAM`] and zeros.
pub fn stream_state(state: &mut [u64; WIDTH], key: &[u64; 4], stream: u64, counter: u64) {
    state[..4].copy_from_slice(key);
    state[4..RATE].copy_from_slice(&[counter & EPSILON, counter >> 32, stream & EPSILON, stream >> 32]);
    state[RATE..].copy_from_slice(&[STREAM, 0, 0, 0]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The vector of Plonky3 for its default permutation of width 12.
    #[test]
    fn the_permutation_is_the_default_of_plonky3() {
        let mut state: [u64; WIDTH] = std::array::from_fn(|i| i as u64);
        permute(&mut state);
        assert_eq!(
            state,
            [
                0xF292_AB67_C0F1_4B03,
                0x0A32_F1B3_7656_544C,
                0x053C_61AB_8954_98DE,
                0x02FF_92E5_5B19_6FFB,
                0x5817_6E8F_6F58_CAB2,
                0xB0AA_1206_E7AE_C0F8,
                0xE90C_13F3_DCE8_3CA4,
                0xF4DA_1533_3EDF_39C2,
                0x23B7_01C0_53C2_CA6C,
                0xD233_D593_DCDF_BF58,
                0x4EFF_A5F9_516F_B52E,
                0x0AAF_4489_F1F4_0166,
            ]
        );
    }

    /// The arithmetic against the integers, at the values where a carry, a borrow or a reduction changes.
    #[test]
    fn the_arithmetic_is_that_of_the_field() {
        let edges: [u64; 9] = [0, 1, 2, EPSILON - 1, EPSILON, EPSILON + 1, 1 << 63, P - 2, P - 1];
        let mut values: Vec<u64> = edges.to_vec();
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..200 {
            state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            values.push(reduce(state));
        }
        let p: u128 = P as u128;
        for &a in &values {
            assert!(a < P);
            for &b in &values {
                assert_eq!(add(a, b) as u128, (a as u128 + b as u128) % p, "{a} + {b}");
                assert_eq!(sub(a, b) as u128, (a as u128 + p - b as u128) % p, "{a} - {b}");
                assert_eq!(mul(a, b) as u128, a as u128 * b as u128 % p, "{a} * {b}");
            }
            let seventh: u128 = (0..6).fold(a as u128, |power, _| power * a as u128 % p);
            assert_eq!(sbox(a) as u128, seventh, "{a}^7");
        }
        for value in [0, 1, P - 1, P, P + 1, u64::MAX] {
            assert_eq!(reduce(value) as u128, value as u128 % p);
        }
    }

    /// The state of a block holds its key, its counter and its stream number, each where no other reaches.
    #[test]
    fn the_state_of_a_block_tells_its_key_its_counter_and_its_stream_apart() {
        let mut state: [u64; WIDTH] = [9; WIDTH];
        stream_state(&mut state, &[1, 2, 3, 4], 0x5_0000_0006, 0x7_0000_0008);
        assert_eq!(state, [1, 2, 3, 4, 8, 7, 6, 5, STREAM, 0, 0, 0]);
    }
}
