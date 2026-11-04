//! Transform-generic conformance tests of the batch encoder.
//!
//! Every test is generic over the negacyclic transform `T: ZqNew<UBig>` the encoder runs.
//! A crate that provides such a transform registers the whole suite with
//! [`gbfv_batch_encoder_test_suite!`](crate::gbfv_batch_encoder_test_suite).

use dashu_int::{IBig, UBig, fast_div::ConstDivisor, ops::BitTest};
use poulpy_hal::api::ZqNew;

use crate::layouts::{GBFVBatchEncoder, GBFVPlaintextModulus, reduce};

/// `X^32 - 2` at degree 512, as in the Magma reference parameters, of characteristic `2^16 + 1`.
pub fn magma_modulus() -> GBFVPlaintextModulus {
    let mut coeffs: Vec<i64> = vec![0; 512];
    coeffs[0] = -2;
    coeffs[32] = 1;
    GBFVPlaintextModulus::new(&coeffs).expect("valid plaintext modulus")
}

/// `w^k mod m`.
pub fn pow_mod(w: &UBig, k: &UBig, m: &UBig) -> UBig {
    ConstDivisor::new(m.clone()).reduce(w.clone()).pow(k).residue()
}

/// The encoder of the Magma modulus with `e = 3` and `n = 512`.
fn magma_encoder<T: ZqNew<UBig>>() -> GBFVBatchEncoder<T> {
    GBFVBatchEncoder::new(&magma_modulus(), 3, 9).expect("valid encoder parameters")
}

/// The encoder of `t = 29 * 2^57 + 1` with `e = 3` and `n = 64`: `p^e` has 186 bits.
fn wide_encoder<T: ZqNew<UBig>>() -> GBFVBatchEncoder<T> {
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).expect("valid plaintext modulus");
    GBFVBatchEncoder::new(&t, 3, 6).expect("valid encoder parameters")
}

fn modulus<T>(encoder: &GBFVBatchEncoder<T>) -> UBig {
    encoder.characteristic().pow(encoder.max_hensel_exponent())
}

/// Deterministic signed values of up to `bits + 8` bits.
fn pseudo_random(len: usize, seed: u64, bits: usize) -> Vec<IBig> {
    let mut state: u64 = seed;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state >> 32
    };
    (0..len)
        .map(|_| {
            let magnitude: UBig = (0..bits.div_ceil(32) + 1).fold(UBig::ZERO, |acc, _| (acc << 32) + UBig::from(next()));
            let value: IBig = IBig::from(magnitude >> (32 - 8));
            if next() % 2 == 0 { value } else { -value }
        })
        .collect()
}

fn reduced(values: &[IBig], q: &UBig) -> Vec<UBig> {
    values.iter().map(|v| reduce(v, q)).collect()
}

fn signed(values: &[UBig]) -> Vec<IBig> {
    values.iter().map(|v| IBig::from(v.clone())).collect()
}

/// `a(X^k)` in `Z[X]/(X^n + 1)`, `k` odd.
fn automorphism(a: &[UBig], k: usize) -> Vec<IBig> {
    let n: usize = a.len();
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (i, c) in a.iter().enumerate() {
        let e: usize = i * k % (2 * n);
        if e < n {
            res[e] += IBig::from(c.clone());
        } else {
            res[e - n] -= IBig::from(c.clone());
        }
    }
    res
}

/// `k^(-1) mod m` for odd `k` and a power of two `m`.
fn inverse_mod(k: usize, m: usize) -> usize {
    (1..m).find(|x| x * k % m == 1).expect("odd k is invertible")
}

/// Encoding then decoding returns the slots modulo `p^e`, for every degree up to the
/// maximum and every sparsity, at 49 and 186 bits, as Magma's "SIMD batching" test.
pub fn test_gbfv_slots_round_trip<T: ZqNew<UBig>>() {
    for encoder in [magma_encoder::<T>(), wide_encoder::<T>()] {
        let q: UBig = modulus(&encoder);
        for log_n in 0..=encoder.log_n() {
            for log_sparsity in 0..=log_n {
                let slots: Vec<IBig> = pseudo_random(1 << (log_n - log_sparsity), log_n as u64, q.bit_len());
                let poly: Vec<UBig> = encoder.embed_in_slots(&slots, 1 << log_sparsity).unwrap();
                assert_eq!(poly.len(), 1 << log_n);
                assert!(poly.iter().all(|c| *c < q));
                let retrieved: Vec<UBig> = encoder.retrieve_slots(&signed(&poly), 1 << log_sparsity).unwrap();
                assert_eq!(retrieved, reduced(&slots, &q), "log_n={log_n}, log_sparsity={log_sparsity}");
            }
        }
    }
}

/// The encoding of degree 16 at sparsity 2 takes slot `k` at the root of position `2k`,
/// `w'^(5^k mod 32)`, and zero at the roots `w'^(-5^i)` of the odd positions.
pub fn test_gbfv_embedding_takes_slot_values<T: ZqNew<UBig>>() {
    let encoder: GBFVBatchEncoder<T> = magma_encoder();
    let q: UBig = modulus(&encoder);
    let slots: Vec<IBig> = pseudo_random(8, 3, q.bit_len());
    let poly: Vec<UBig> = encoder.embed_in_slots(&slots, 2).unwrap();
    let root: UBig = pow_mod(encoder.root_of_unity(), &UBig::from(512u32 / 16), &q);
    let evaluate = |e: usize| {
        let x: UBig = pow_mod(&root, &UBig::from(e), &q);
        poly.iter().rev().fold(UBig::ZERO, |acc, c| (acc * &x + c) % &q)
    };
    let mut power: usize = 1;
    for slot in &slots {
        assert_eq!(evaluate(power), reduce(slot, &q));
        assert_eq!(evaluate(32 - power), UBig::ZERO);
        power = power * 5 % 32;
    }
}

/// Magma's automorphism tests: at sparsity 1, `X -> X^(-1)` swaps the slot pairs and
/// `X -> X^(5^(-1))` rotates by one pair; at sparsity 4, `X -> X^(25^(-1))` rotates by one
/// slot.
pub fn test_gbfv_automorphisms_rotate_slots<T: ZqNew<UBig>>() {
    let encoder: GBFVBatchEncoder<T> = magma_encoder();
    let q: UBig = modulus(&encoder);
    for log_n in 2..=9 {
        let (n, conductor): (usize, usize) = (1 << log_n, 2 << log_n);

        let slots: Vec<UBig> = reduced(&pseudo_random(n, log_n as u64, q.bit_len()), &q);
        let poly: Vec<UBig> = encoder.embed_in_slots(&signed(&slots), 1).unwrap();
        let swapped: Vec<UBig> = slots.chunks(2).flat_map(|pair| [pair[1].clone(), pair[0].clone()]).collect();
        let retrieved: Vec<UBig> = encoder.retrieve_slots(&automorphism(&poly, conductor - 1), 1).unwrap();
        assert_eq!(retrieved, swapped, "log_n={log_n}: conjugation");
        let mut rotated: Vec<UBig> = slots.clone();
        rotated.rotate_right(2);
        let retrieved: Vec<UBig> = encoder
            .retrieve_slots(&automorphism(&poly, inverse_mod(5, conductor)), 1)
            .unwrap();
        assert_eq!(retrieved, rotated, "log_n={log_n}: rotation by 5");

        if log_n >= 3 {
            let slots: Vec<UBig> = reduced(&pseudo_random(n / 4, log_n as u64, q.bit_len()), &q);
            let poly: Vec<UBig> = encoder.embed_in_slots(&signed(&slots), 4).unwrap();
            let mut rotated: Vec<UBig> = slots.clone();
            rotated.rotate_right(1);
            let retrieved: Vec<UBig> = encoder
                .retrieve_slots(&automorphism(&poly, inverse_mod(25, conductor)), 4)
                .unwrap();
            assert_eq!(retrieved, rotated, "log_n={log_n}: rotation by 25 at sparsity 4");
        }
    }
}

/// The negacyclic product of two encodings has the pointwise product as its slots, at 186
/// bits.
pub fn test_gbfv_slots_multiply_pointwise<T: ZqNew<UBig>>() {
    let encoder: GBFVBatchEncoder<T> = wide_encoder();
    let q: UBig = modulus(&encoder);
    let (u, v): (Vec<IBig>, Vec<IBig>) = (pseudo_random(16, 1, q.bit_len()), pseudo_random(16, 2, q.bit_len()));
    let a: Vec<UBig> = encoder.embed_in_slots(&u, 2).unwrap();
    let b: Vec<UBig> = encoder.embed_in_slots(&v, 2).unwrap();
    let mut product: Vec<IBig> = vec![IBig::ZERO; 32];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            let term: IBig = IBig::from(x * y);
            if i + j < 32 {
                product[i + j] += term;
            } else {
                product[i + j - 32] -= term;
            }
        }
    }
    let expected: Vec<UBig> = u.iter().zip(&v).map(|(x, y)| reduce(&(x * y), &q)).collect();
    assert_eq!(encoder.retrieve_slots(&product, 2).unwrap(), expected);
}

/// Encoding and decoding refuse a zero sparsity, a sparsity that does not divide the
/// degree, and a degree that is not a power of two at most `n`.
pub fn test_gbfv_encoding_rejects_invalid_shapes<T: ZqNew<UBig>>() {
    let encoder: GBFVBatchEncoder<T> = magma_encoder();
    let one: Vec<IBig> = vec![IBig::ONE];
    assert!(encoder.embed_in_slots(&one, 0).is_err());
    assert!(encoder.embed_in_slots(&vec![IBig::ONE; 3], 1).is_err());
    assert!(encoder.embed_in_slots(&vec![IBig::ONE; 512], 2).is_err());
    assert!(encoder.retrieve_slots(&vec![IBig::ONE; 6], 1).is_err());
    assert!(encoder.retrieve_slots(&vec![IBig::ONE; 8], 16).is_err());
    assert!(encoder.retrieve_slots(&vec![IBig::ONE; 1024], 1).is_err());
}

/// Registers the batch encoder suite for the transform `$transform` in a module `$name`.
#[macro_export]
macro_rules! gbfv_batch_encoder_test_suite {
    (mod $name:ident, transform = $transform:ty $(,)?) => {
        mod $name {
            use $crate::test_suite::*;

            #[test]
            fn gbfv_slots_round_trip() {
                test_gbfv_slots_round_trip::<$transform>();
            }

            #[test]
            fn gbfv_embedding_takes_slot_values() {
                test_gbfv_embedding_takes_slot_values::<$transform>();
            }

            #[test]
            fn gbfv_automorphisms_rotate_slots() {
                test_gbfv_automorphisms_rotate_slots::<$transform>();
            }

            #[test]
            fn gbfv_slots_multiply_pointwise() {
                test_gbfv_slots_multiply_pointwise::<$transform>();
            }

            #[test]
            fn gbfv_encoding_rejects_invalid_shapes() {
                test_gbfv_encoding_rejects_invalid_shapes::<$transform>();
            }
        }
    };
}
