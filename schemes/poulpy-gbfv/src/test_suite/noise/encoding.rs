//! The batch encoder: slot round trips, the slot order, encoding and decoding on backend operands, their
//! scratch budgets and their refusals.

use dashu_int::{IBig, UBig, ops::BitTest};
use poulpy_core::{
    layouts::{Base2K, Degree, TorusPrecision},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::Module;

use crate::{
    api::{GBFVEncodingHostOps, GBFVEncodingOps},
    layouts::{GBFVBatchEncoder, GBFVPlaintextAlloc, GBFVPlaintextOwned, GBFVResidues},
    numerics::reduce,
    oep::GBFVEncodingImpl,
    test_suite::helpers::{
        BASE2K, Host, HostPlaintext, HostResidues,
        encoding::{EncodingTestOps, binomial_modulus},
    },
};

const POWER_OF_TWO: &str = "batch encoder: ring degree must be a power of two at most n";
const SAME_DEGREE: &str = "batch encoder: plaintext and residues must have the same degree";
const ABOVE_MODULE: &str = "batch encoder: ring degree exceeds the module degree";
const RESIDUE_WIDTH: &str = "batch encoder: residues must have the width of the encoder";
const NARROW: &str = "batch encoder: plaintext is narrower than the minimum width of the encoder";
const SCRATCH: &str = "batch encoder: scratch below its query";

/// A digit width and an encoded width one bit below the minimum of `encoder`.
fn narrow_layout<BE: GBFVEncodingImpl>(encoder: &GBFVBatchEncoder<BE>) -> (usize, u32) {
    let width: u32 = encoder.plaintext_min_k().0 - 1;
    let base2k: u32 = (2..=width)
        .find(|b| width.is_multiple_of(*b))
        .expect("a width above one has a divisor");
    (base2k as usize, width)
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

/// The exponent `e(pos)` of every slot position of degree `n`.
fn slot_exponents(n: usize) -> Vec<usize> {
    if n == 1 {
        return vec![1];
    }
    let mut exponents: Vec<usize> = Vec::with_capacity(n);
    let mut power: usize = 1;
    for _ in 0..n / 2 {
        exponents.push(power);
        exponents.push(2 * n - power);
        power = power * 5 % (2 * n);
    }
    exponents
}

/// The slot values of `poly`, in position order.
fn slots_of<BE: GBFVEncodingImpl>(encoder: &GBFVBatchEncoder<BE>, poly: &[UBig]) -> Vec<UBig> {
    slot_exponents(poly.len())
        .into_iter()
        .map(|e| Host::evaluate(encoder, poly, e))
        .collect()
}

/// The budgets a host adapter must refuse at degree `n`: one byte below its query, and one
/// byte below its own carve. On a backend with a nonzero hook query the transform's check
/// also refuses the first, so only the second pins the adapter's own check.
fn host_budgets_refused<BE: GBFVEncodingImpl>(module: &Module<BE>, encoder: &GBFVBatchEncoder<BE>, n: usize) -> [usize; 2] {
    let carve: usize = BE::scratch_aligned(GBFVResidues::<BE::OwnedBuf>::bytes_of(n, encoder.limbs()));
    [module.gbfv_encoding_host_tmp_bytes(n, encoder) - 1, carve - 1]
}

/// Encoding then decoding returns the slots modulo `p^e`, for every degree up to the
/// maximum and every sparsity, at 49 and 186 bits.
pub fn test_gbfv_encode_decode_slots_host_round_trip<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    for encoder in [module.binomial_encoder(), module.wide_encoder()] {
        let q: UBig = encoder.modulus().clone();
        for log_n in 0..=encoder.log_n() {
            for log_sparsity in 0..=log_n {
                for base2k in BASE2K {
                    let slots: Vec<IBig> = Host::pseudo_random(1 << (log_n - log_sparsity), log_n as u64, q.bit_len());
                    let poly: Vec<UBig> = module.embed(&encoder, &slots, 1 << log_sparsity, base2k).unwrap();
                    assert_eq!(poly.len(), 1 << log_n);
                    assert!(poly.iter().all(|c| *c < q));
                    let retrieved: Vec<UBig> = module.retrieve(&encoder, &signed(&poly), 1 << log_sparsity).unwrap();
                    assert_eq!(
                        retrieved,
                        Host::reduced(&slots, &q),
                        "log_n={log_n}, log_sparsity={log_sparsity}, base2k={base2k}"
                    );
                }
            }
        }
    }
}

/// The encoding of degree 16 at sparsity 2 takes slot `k` at the root of position `2k`,
/// `w'^(5^k mod 32)`, and zero at the roots `w'^(-5^i)` of the odd positions.
pub fn test_gbfv_encode_slots_host_takes_slot_values<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = module.binomial_encoder();
    let q: UBig = encoder.modulus().clone();
    let slots: Vec<IBig> = Host::pseudo_random(8, 3, q.bit_len());
    let poly: Vec<UBig> = module.embed(&encoder, &slots, 2, BASE2K[0]).unwrap();
    let mut power: usize = 1;
    for slot in &slots {
        assert_eq!(Host::evaluate(&encoder, &poly, power), reduce(slot, &q));
        assert_eq!(Host::evaluate(&encoder, &poly, 32 - power), UBig::ZERO);
        power = power * 5 % 32;
    }
}

/// The automorphisms act on the slots at every degree the encoder serves, from 1: at sparsity 1,
/// `X -> X^(-1)` swaps the slot pairs, and is the identity on the one slot of degree 1, and
/// `X -> X^(5^(-1))` rotates by one pair; at sparsity 4, from degree 4, `X -> X^(25^(-1))`
/// rotates by one slot.
pub fn test_gbfv_encode_decode_slots_host_automorphisms<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = module.binomial_encoder();
    let q: UBig = encoder.modulus().clone();
    for log_n in 0..=encoder.log_n() {
        let (n, conductor): (usize, usize) = (1 << log_n, 2 << log_n);

        let slots: Vec<UBig> = Host::reduced(&Host::pseudo_random(n, log_n as u64, q.bit_len()), &q);
        let poly: Vec<UBig> = module.embed(&encoder, &signed(&slots), 1, BASE2K[0]).unwrap();
        let swapped: Vec<UBig> = if n == 1 {
            slots.clone()
        } else {
            slots.chunks(2).flat_map(|pair| [pair[1].clone(), pair[0].clone()]).collect()
        };
        let retrieved: Vec<UBig> = module.retrieve(&encoder, &automorphism(&poly, conductor - 1), 1).unwrap();
        assert_eq!(retrieved, swapped, "log_n={log_n}: conjugation");
        let mut rotated: Vec<UBig> = slots.clone();
        rotated.rotate_right(2 % n);
        let retrieved: Vec<UBig> = module
            .retrieve(&encoder, &automorphism(&poly, inverse_mod(5, conductor)), 1)
            .unwrap();
        assert_eq!(retrieved, rotated, "log_n={log_n}: rotation by one pair");

        if n < 4 {
            continue;
        }
        let sparse: Vec<UBig> = Host::reduced(&Host::pseudo_random(n / 4, log_n as u64 + 16, q.bit_len()), &q);
        let poly: Vec<UBig> = module.embed(&encoder, &signed(&sparse), 4, BASE2K[0]).unwrap();
        let mut rotated: Vec<UBig> = sparse.clone();
        rotated.rotate_right(1);
        let retrieved: Vec<UBig> = module
            .retrieve(&encoder, &automorphism(&poly, inverse_mod(25, conductor)), 4)
            .unwrap();
        assert_eq!(retrieved, rotated, "log_n={log_n}: rotation at sparsity 4");
    }
}

/// The negacyclic product of two encodings has the pointwise product as its slots, at 186
/// bits.
pub fn test_gbfv_encode_decode_slots_host_pointwise_product<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = module.wide_encoder();
    let q: UBig = encoder.modulus().clone();
    let (u, v): (Vec<IBig>, Vec<IBig>) = (
        Host::pseudo_random(16, 1, q.bit_len()),
        Host::pseudo_random(16, 2, q.bit_len()),
    );
    let a: Vec<UBig> = module.embed(&encoder, &u, 2, BASE2K[0]).unwrap();
    let b: Vec<UBig> = module.embed(&encoder, &v, 2, BASE2K[0]).unwrap();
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
    assert_eq!(module.retrieve(&encoder, &product, 2).unwrap(), expected);
}

/// Encoding and decoding refuse a zero sparsity, a sparsity that does not divide the
/// degree, and a degree that is not a power of two at most `n`.
pub fn test_gbfv_encode_decode_slots_host_rejects_invalid_shapes<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = module.binomial_encoder();
    let one: Vec<IBig> = vec![IBig::ONE];
    let ones = |len: usize| vec![IBig::ONE; len];
    let (positive, power_of_two, divide): (&str, &str, &str) = (
        "batch encoder: sparsity must be positive",
        "batch encoder: ring degree must be a power of two at most n",
        "batch encoder: sparsity must divide the ring degree",
    );
    for (slots, sparsity, message) in [(1, 0, positive), (3, 1, power_of_two), (512, 2, power_of_two)] {
        let refused = module.embed(&encoder, &ones(slots), sparsity, BASE2K[0]);
        assert_eq!(
            refused.unwrap_err().to_string(),
            message,
            "embed {slots} slots, sparsity {sparsity}"
        );
    }
    for (len, sparsity, message) in [(1, 0, divide), (6, 1, power_of_two), (8, 16, divide), (1024, 1, power_of_two)] {
        let refused = module.retrieve(&encoder, &ones(len), sparsity);
        assert_eq!(
            refused.unwrap_err().to_string(),
            message,
            "retrieve {len} coefficients, sparsity {sparsity}"
        );
    }

    // A degree far above the encoder is refused, not sized: its query would overflow.
    let mut res: GBFVPlaintextOwned<BE> = module.plaintext(&encoder, 8, BASE2K[0]);
    with_scratch::<BE, _>(0, |scratch| {
        let refused = module.gbfv_encode_slots_host(&mut res, &one, 1usize << (usize::BITS - 3), &encoder, scratch);
        assert_eq!(
            refused.unwrap_err().to_string(),
            "batch encoder: ring degree must be a power of two at most n"
        );
        let two: Vec<IBig> = vec![IBig::ONE; 2];
        let refused = module.gbfv_encode_slots_host(&mut res, &two, 1 << (usize::BITS - 1), &encoder, scratch);
        assert_eq!(refused.unwrap_err().to_string(), "batch encoder: ring degree overflows usize");
    });

    // Retrieving refuses such a degree before its query too, at any budget.
    let a: GBFVPlaintextOwned<BE> = module.plaintext(&encoder, 1024, BASE2K[0]);
    let mut slots: Vec<UBig> = vec![UBig::ZERO; 1024];
    with_scratch::<BE, _>(0, |scratch| {
        let refused = module.gbfv_decode_slots_host(&mut slots, &a, 1, &encoder, scratch);
        assert_eq!(
            refused.unwrap_err().to_string(),
            "batch encoder: ring degree must be a power of two at most n"
        );
    });
}

/// An encoder of a degree above the module's is refused.
pub fn test_gbfv_batch_encoder_new_rejects_degree_above_module<BE: GBFVEncodingImpl>(module: &Module<BE>) {
    let log_n: usize = module.log_n() + 1;
    for log_n in [log_n, 1000] {
        let Err(err) = GBFVBatchEncoder::new(module, &binomial_modulus(), 1, log_n) else {
            panic!("log_n={log_n}: an encoder above the module degree was accepted");
        };
        assert_eq!(err.to_string(), ABOVE_MODULE, "log_n={log_n}");
    }
}

/// `gbfv_encode_slots` takes the slot values at the roots of `X^n + 1`, at both widths and
/// every degree, overwriting a receiver that held other content and preserving its input.
pub fn test_gbfv_encode_slots<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    for encoder in [module.binomial_encoder(), module.wide_encoder()] {
        let q: UBig = encoder.modulus().clone();
        assert_eq!(encoder.plaintext_min_k().as_usize(), q.bit_len() + 2);
        for log_n in 0..=encoder.log_n() {
            let n: usize = 1 << log_n;
            let values: Vec<UBig> = Host::reduced(&Host::pseudo_random(n, log_n as u64, q.bit_len()), &q);
            for base2k in BASE2K {
                let mut res: GBFVPlaintextOwned<BE> = module.plaintext(&encoder, n, base2k);
                HostPlaintext::upload::<BE>(&mut res, &Host::pseudo_random(n, 9, 8));
                HostResidues::with::<BE, _>(
                    encoder.limbs(),
                    &values,
                    module.gbfv_encoding_tmp_bytes(n, &encoder),
                    |a, rest| {
                        module.gbfv_encode_slots(&mut res, a, &encoder, rest).unwrap();
                        assert_eq!(HostResidues::download(a), values, "the input changed");
                    },
                );
                let half: i64 = 1 << (base2k - 1);
                assert!(
                    HostPlaintext::digits::<BE>(&res)
                        .iter()
                        .flatten()
                        .all(|d| (-half..half).contains(d)),
                    "digits not canonical: n={n}, base2k={base2k}"
                );
                let poly: Vec<UBig> = Host::reduced(&HostPlaintext::download::<BE>(&res), &q);
                for (pos, e) in slot_exponents(n).into_iter().enumerate() {
                    assert_eq!(
                        Host::evaluate(&encoder, &poly, e),
                        values[pos],
                        "n={n}, base2k={base2k}, pos={pos}"
                    );
                }
            }
        }
    }
}

/// `gbfv_encode_slots` keeps digits canonical on coefficients with a digit exactly at the
/// balance point, `2^(base2k - 1)` on some limb, which random values do not reach.
pub fn test_gbfv_encode_slots_balance_point<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    for encoder in [module.binomial_encoder(), module.wide_encoder()] {
        let q: UBig = encoder.modulus().clone();
        for base2k in BASE2K {
            let poly: Vec<UBig> = (0..4)
                .map(|limb| UBig::ONE << (limb * base2k + base2k - 1))
                .map(|c| if c < q { c } else { UBig::ZERO })
                .collect();
            let mut res: GBFVPlaintextOwned<BE> = module.plaintext(&encoder, poly.len(), base2k);
            HostResidues::with::<BE, _>(
                encoder.limbs(),
                &slots_of(&encoder, &poly),
                module.gbfv_encoding_tmp_bytes(poly.len(), &encoder),
                |a, rest| module.gbfv_encode_slots(&mut res, a, &encoder, rest).unwrap(),
            );
            assert_eq!(
                Host::reduced(&HostPlaintext::download::<BE>(&res), &q),
                poly,
                "base2k={base2k}"
            );
            let half: i64 = 1 << (base2k - 1);
            assert!(
                HostPlaintext::digits::<BE>(&res)
                    .iter()
                    .flatten()
                    .all(|d| (-half..half).contains(d)),
                "digits not canonical: base2k={base2k}"
            );
        }
    }
}

/// `gbfv_decode_slots` reads signed unreduced coefficients and returns the values at the
/// roots of `X^n + 1`, at both widths and every degree, overwriting a receiver that held
/// other content and preserving its input.
pub fn test_gbfv_decode_slots<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    for encoder in [module.binomial_encoder(), module.wide_encoder()] {
        let q: UBig = encoder.modulus().clone();
        for log_n in 0..=encoder.log_n() {
            let n: usize = 1 << log_n;
            let poly: Vec<IBig> = Host::pseudo_random(n, log_n as u64, q.bit_len() + 8);
            for base2k in BASE2K {
                let a: GBFVPlaintextOwned<BE> = module.plaintext_holding(&poly, base2k);
                let dirty: Vec<UBig> = vec![UBig::ONE; n];
                let got: Vec<UBig> = HostResidues::with::<BE, _>(
                    encoder.limbs(),
                    &dirty,
                    module.gbfv_encoding_tmp_bytes(n, &encoder),
                    |res, rest| {
                        module.gbfv_decode_slots(res, &a, &encoder, rest).unwrap();
                        HostResidues::download(res)
                    },
                );
                assert_eq!(HostPlaintext::download::<BE>(&a), poly, "the input changed");
                let canonical: Vec<UBig> = Host::reduced(&poly, &q);
                for (pos, e) in slot_exponents(n).into_iter().enumerate() {
                    assert_eq!(
                        got[pos],
                        Host::evaluate(&encoder, &canonical, e),
                        "n={n}, base2k={base2k}, pos={pos}"
                    );
                }
            }
        }
    }
}

/// Encoding refuses mismatched operands before writing `res`. `small` is a module below
/// half the encoder's degree, at the backend's minimum degree.
pub fn test_gbfv_encode_slots_rejects_invalid_operands<BE: GBFVEncodingImpl<ZnxWord = i64>>(
    module: &Module<BE>,
    small: &Module<BE>,
) {
    let encoder: GBFVBatchEncoder<BE> = module.wide_encoder();
    let above_small: usize = 2 * small.n();
    assert!(
        above_small <= encoder.n(),
        "the small module must lie below half the encoder degree"
    );
    let (base2k, limbs): (usize, usize) = (BASE2K[0], encoder.limbs());
    let refuses = |module: &Module<BE>, res_n: usize, a_n: usize, a_limbs: usize, k: Option<(usize, u32)>, message: &str| {
        let (res_base2k, width): (usize, u32) = k.unwrap_or((base2k, encoder.plaintext_min_k().0));
        let mut res: GBFVPlaintextOwned<BE> =
            module.gbfv_plaintext_alloc(Degree(res_n as u32), Base2K(res_base2k as u32), TorusPrecision(width));
        let before: Vec<IBig> = Host::pseudo_random(res_n, 5, 8);
        HostPlaintext::upload::<BE>(&mut res, &before);
        let values: Vec<UBig> = vec![UBig::ONE; a_n];
        let refused: String = HostResidues::with::<BE, _>(a_limbs, &values, 0, |a, rest| {
            module.gbfv_encode_slots(&mut res, a, &encoder, rest).unwrap_err().to_string()
        });
        assert_eq!(refused, message, "res_n={res_n}, a_n={a_n}, a_limbs={a_limbs}, k={k:?}");
        assert_eq!(HostPlaintext::download::<BE>(&res), before, "a refused call wrote res");
    };
    // Degrees that differ, that are not a power of two, above the encoder, above the module.
    refuses(module, 16, 8, limbs, None, SAME_DEGREE);
    refuses(module, 6, 6, limbs, None, POWER_OF_TWO);
    refuses(module, 128, 128, limbs, None, POWER_OF_TWO);
    refuses(small, above_small, above_small, limbs, None, ABOVE_MODULE);
    // Residues of another width.
    refuses(module, 8, 8, limbs + 1, None, RESIDUE_WIDTH);
    // A plaintext one bit narrower than the encoder's minimum.
    refuses(module, 8, 8, limbs, Some(narrow_layout(&encoder)), NARROW);
}

/// Decoding refuses mismatched operands before writing `res`. `small` is a module below half
/// the encoder's degree, at the backend's minimum degree.
pub fn test_gbfv_decode_slots_rejects_invalid_operands<BE: GBFVEncodingImpl<ZnxWord = i64>>(
    module: &Module<BE>,
    small: &Module<BE>,
) {
    let encoder: GBFVBatchEncoder<BE> = module.wide_encoder();
    let above_small: usize = 2 * small.n();
    assert!(
        above_small <= encoder.n(),
        "the small module must lie below half the encoder degree"
    );
    let limbs: usize = encoder.limbs();
    let refuses = |module: &Module<BE>, res_n: usize, a_n: usize, res_limbs: usize, message: &str| {
        let a: GBFVPlaintextOwned<BE> = module.plaintext(&encoder, a_n, BASE2K[0]);
        let before: Vec<UBig> = vec![UBig::from(7u8); res_n];
        HostResidues::with::<BE, _>(res_limbs, &before, 0, |res, rest| {
            assert_eq!(
                module.gbfv_decode_slots(res, &a, &encoder, rest).unwrap_err().to_string(),
                message,
                "res_n={res_n}, a_n={a_n}, res_limbs={res_limbs}"
            );
            assert_eq!(HostResidues::download(res), before, "a refused call wrote res");
        });
    };
    refuses(module, 16, 8, limbs, SAME_DEGREE);
    refuses(module, 6, 6, limbs, POWER_OF_TWO);
    refuses(module, 128, 128, limbs, POWER_OF_TWO);
    refuses(small, above_small, above_small, limbs, ABOVE_MODULE);
    refuses(module, 8, 8, limbs + 1, RESIDUE_WIDTH);
}

/// Embedding refuses before writing `res`: a sparsity that is zero or overflows the degree,
/// a degree the encoder does not serve, a plaintext of another degree or too narrow.
pub fn test_gbfv_encode_slots_host_rejects_invalid_operands<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = module.wide_encoder();
    // A refusal before the scratch check runs on an empty arena, one of the inner encoding on the query.
    let refuses = |slots: usize, sparsity: usize, res_n: usize, (base2k, width): (usize, u32), message: &str| {
        let mut res: GBFVPlaintextOwned<BE> =
            module.gbfv_plaintext_alloc(Degree(res_n as u32), Base2K(base2k as u32), TorusPrecision(width));
        let before: Vec<IBig> = Host::pseudo_random(res_n, 5, 8);
        HostPlaintext::upload::<BE>(&mut res, &before);
        let slots: Vec<IBig> = vec![IBig::ONE; slots];
        let bytes: usize = if message == SAME_DEGREE || message == NARROW {
            module.gbfv_encoding_host_tmp_bytes(res_n, &encoder)
        } else {
            0
        };
        let refused = with_scratch::<BE, _>(bytes, |scratch| {
            module.gbfv_encode_slots_host(&mut res, &slots, sparsity, &encoder, scratch)
        });
        assert_eq!(
            refused.unwrap_err().to_string(),
            message,
            "sparsity={sparsity}, res_n={res_n}, base2k={base2k}, width={width}"
        );
        assert_eq!(HostPlaintext::download::<BE>(&res), before, "a refused call wrote res");
    };
    let layout: (usize, u32) = (BASE2K[0], encoder.plaintext_min_k().0);
    // A zero sparsity, and one that overflows the degree.
    refuses(1, 0, 8, layout, "batch encoder: sparsity must be positive");
    refuses(
        2,
        1 << (usize::BITS - 1),
        8,
        layout,
        "batch encoder: ring degree overflows usize",
    );
    // Degrees that are not a power of two, or above the encoder.
    refuses(6, 1, 6, layout, POWER_OF_TWO);
    refuses(128, 1, 128, layout, POWER_OF_TWO);
    // A plaintext of another degree, and one bit narrower than the encoder's minimum.
    refuses(8, 1, 16, layout, SAME_DEGREE);
    refuses(8, 1, 8, narrow_layout(&encoder), NARROW);
}

/// Retrieving refuses before writing `res`: a degree the encoder does not serve, a sparsity
/// that is zero or does not divide the degree, a destination of the wrong length.
pub fn test_gbfv_decode_slots_host_rejects_invalid_operands<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = module.wide_encoder();
    let refuses = |a_n: usize, sparsity: usize, len: usize, message: &str| {
        let a: GBFVPlaintextOwned<BE> = module.plaintext(&encoder, a_n, BASE2K[0]);
        let before: Vec<UBig> = vec![UBig::from(7u8); len];
        let mut res: Vec<UBig> = before.clone();
        let refused = with_scratch::<BE, _>(0, |scratch| {
            module.gbfv_decode_slots_host(&mut res, &a, sparsity, &encoder, scratch)
        });
        assert_eq!(
            refused.unwrap_err().to_string(),
            message,
            "a_n={a_n}, sparsity={sparsity}, len={len}"
        );
        assert_eq!(res, before, "a refused call wrote res");
    };
    let (divide, one_per_slot): (&str, &str) = (
        "batch encoder: sparsity must divide the ring degree",
        "batch encoder: destination must hold one value per slot",
    );
    // Degrees that are not a power of two, or above the encoder.
    refuses(6, 1, 6, POWER_OF_TWO);
    refuses(128, 1, 128, POWER_OF_TWO);
    // A zero sparsity, and one that does not divide the degree.
    refuses(8, 0, 8, divide);
    refuses(8, 3, 2, divide);
    // Destinations of the wrong length.
    refuses(8, 2, 3, one_per_slot);
    refuses(8, 2, 5, one_per_slot);
}

/// `gbfv_encode_slots` runs on exactly its query's bytes, and refuses one byte less before
/// writing `res`.
pub fn test_gbfv_encode_slots_scratch_budget<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = module.wide_encoder();
    let q: &UBig = encoder.modulus();
    let n: usize = 64;
    let bytes: usize = module.gbfv_encoding_tmp_bytes(n, &encoder);
    let values: Vec<UBig> = Host::reduced(&Host::pseudo_random(n, 1, 186), q);
    let mut pt: GBFVPlaintextOwned<BE> = module.plaintext(&encoder, n, BASE2K[0]);
    HostResidues::with::<BE, _>(encoder.limbs(), &values, bytes, |a, rest| {
        module.gbfv_encode_slots(&mut pt, a, &encoder, rest).unwrap();
    });
    let before: Vec<IBig> = HostPlaintext::download::<BE>(&pt);
    assert_eq!(slots_of(&encoder, &Host::reduced(&before, q)), values);
    if bytes > 0 {
        let other: Vec<UBig> = Host::reduced(&Host::pseudo_random(n, 2, 186), q);
        HostResidues::with::<BE, _>(encoder.limbs(), &other, bytes - 1, |a, rest| {
            let refused = module.gbfv_encode_slots(&mut pt, a, &encoder, rest);
            assert_eq!(refused.unwrap_err().to_string(), SCRATCH);
        });
        assert_eq!(HostPlaintext::download::<BE>(&pt), before, "a refused call wrote res");
    }
}

/// `gbfv_decode_slots` runs on exactly its query's bytes, and refuses one byte less before
/// writing `res`.
pub fn test_gbfv_decode_slots_scratch_budget<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = module.wide_encoder();
    let n: usize = 64;
    let bytes: usize = module.gbfv_encoding_tmp_bytes(n, &encoder);
    let poly: Vec<UBig> = Host::reduced(&Host::pseudo_random(n, 1, 186), encoder.modulus());
    let a: GBFVPlaintextOwned<BE> = module.plaintext_holding(&signed(&poly), BASE2K[0]);
    let dirty: Vec<UBig> = vec![UBig::ONE; n];
    HostResidues::with::<BE, _>(encoder.limbs(), &dirty, bytes, |res, rest| {
        module.gbfv_decode_slots(res, &a, &encoder, rest).unwrap();
        assert_eq!(HostResidues::download(res), slots_of(&encoder, &poly));
    });
    if bytes > 0 {
        HostResidues::with::<BE, _>(encoder.limbs(), &dirty, bytes - 1, |res, rest| {
            let refused = module.gbfv_decode_slots(res, &a, &encoder, rest);
            assert_eq!(refused.unwrap_err().to_string(), SCRATCH);
            assert_eq!(HostResidues::download(res), dirty, "a refused call wrote res");
        });
    }
}

/// `gbfv_encode_slots_host` runs on exactly its query's bytes, and refuses one byte
/// below its query and one byte below its own carve, before writing `res`.
pub fn test_gbfv_encode_slots_host_scratch_budget<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = module.wide_encoder();
    let q: &UBig = encoder.modulus();
    let n: usize = 64;
    let slots: Vec<IBig> = Host::pseudo_random(n, 1, 186);
    let mut pt: GBFVPlaintextOwned<BE> = module.plaintext(&encoder, n, BASE2K[0]);
    with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(n, &encoder), |scratch| {
        module.gbfv_encode_slots_host(&mut pt, &slots, 1, &encoder, scratch).unwrap();
    });
    let before: Vec<IBig> = HostPlaintext::download::<BE>(&pt);
    assert_eq!(slots_of(&encoder, &Host::reduced(&before, q)), Host::reduced(&slots, q));

    let other: Vec<IBig> = Host::pseudo_random(n, 2, 186);
    for bytes in host_budgets_refused(module, &encoder, n) {
        let refused = with_scratch::<BE, _>(bytes, |scratch| {
            module.gbfv_encode_slots_host(&mut pt, &other, 1, &encoder, scratch)
        });
        assert_eq!(refused.unwrap_err().to_string(), SCRATCH, "{bytes} bytes");
        assert_eq!(HostPlaintext::download::<BE>(&pt), before, "a refused call wrote res");
    }
}

/// `gbfv_decode_slots_host` runs on exactly its query's bytes, and refuses one byte
/// below its query and one byte below its own carve, before writing `res`.
pub fn test_gbfv_decode_slots_host_scratch_budget<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = module.wide_encoder();
    let n: usize = 64;
    let poly: Vec<UBig> = Host::reduced(&Host::pseudo_random(n, 1, 186), encoder.modulus());
    let a: GBFVPlaintextOwned<BE> = module.plaintext_holding(&signed(&poly), BASE2K[0]);
    let mut res: Vec<UBig> = vec![UBig::ZERO; n];
    with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(n, &encoder), |scratch| {
        module.gbfv_decode_slots_host(&mut res, &a, 1, &encoder, scratch).unwrap();
    });
    assert_eq!(res, slots_of(&encoder, &poly));

    let before: Vec<UBig> = vec![UBig::from(7u8); n];
    res.clone_from(&before);
    for bytes in host_budgets_refused(module, &encoder, n) {
        let refused = with_scratch::<BE, _>(bytes, |scratch| {
            module.gbfv_decode_slots_host(&mut res, &a, 1, &encoder, scratch)
        });
        assert_eq!(refused.unwrap_err().to_string(), SCRATCH, "{bytes} bytes");
        assert_eq!(res, before, "a refused call wrote res");
    }
}
