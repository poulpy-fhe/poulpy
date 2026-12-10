use std::io::{Error, ErrorKind, Read, Result, Write};

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use dashu_int::{UBig, ops::BitTest};

use crate::layouts::VecZnxInfos;

/// Describes the probability distribution the *base* secret was sampled
/// from.
///
/// Each variant encodes either a fixed Hamming weight or a per-coefficient
/// probability. The wire format is a tag byte followed by a lossless
/// little-endian `u64` payload, which a caller may embed in its own formats.
///
/// # What this tag means
///
/// It records how the key material was originally sampled, which is what
/// the security estimate and the noise analysis are stated against. It is
/// *not* a claim that a given buffer's coefficients are, right now, an
/// i.i.d. sample from that distribution.
///
/// The tag is set only by the samplers (and by [`Distribution::ZERO`] for
/// the debug all-zero secret). Every other operation on a secret propagates
/// it verbatim.
///
/// # Transforms that preserve it
///
/// A secret keeps its tag under any transform that permutes and/or negates
/// coefficients, or that only changes the representation:
///
/// - any `X -> X^k` automorphism, including `X -> X^-1`: the multiset of
///   non-zero coefficients, and hence the Hamming weight and the
///   per-coefficient marginals, are unchanged (up to sign, which the ternary
///   and binary families are analysed against anyway);
/// - flattening a rank-`r` secret into a single-polynomial secret and back:
///   the tag describes each polynomial component of the source key and is
///   not rescaled by the rank;
/// - DFT preparation and transfers between backends: pure changes of
///   representation.
///
/// # Where it deliberately does not describe the coefficients
///
/// The products `s_i * s_j` of a base secret `(s_0, ..., s_{r-1})`, e.g.
/// `(1, s_0, s_1)^(x)2 = (s_0^2, s_0*s_1, s_1^2)`, have coefficients that are
/// *not* ternary or binary any more, and no variant of this enum describes
/// them. A value holding such products still carries the base secret's tag,
/// on purpose: it is the handle on the underlying secret's parameters, from
/// which the products' own statistics follow.
///
/// Concretely, if the base secret has zero-mean coefficients of variance
/// `s^2` in ring degree `N` (for instance `s^2 = h/N` for
/// [`TernaryFixed(h)`](Self::TernaryFixed)), then for independent
/// components `i != j` each coefficient of `s_i * s_j` mod `X^N + 1` is a
/// sum of `N` independent products and has variance `N * s^4`. The diagonal
/// blocks `s_i^2` carry twice that, `2 * N * s^4`, because each unordered
/// pair `s_a * s_b` contributes to the same coefficient from both orders.
/// The statistics of the products are therefore a closed-form function of the
/// base distribution recorded here.
#[derive(Clone, Copy, Debug)]
pub enum Distribution {
    /// Ternary in {-1, 0, 1} with exactly `h` non-zero coefficients, at uniform positions,
    /// each `-1` or `1` with probability 1/2, independently.
    TernaryFixed(usize),
    /// Ternary in {-1, 0, 1} where each coefficient is non-zero with probability `p`.
    TernaryProb(f64),
    /// Binary in {0, 1} with exactly `h` ones.
    BinaryFixed(usize),
    /// Binary in {0, 1} where each coefficient is 1 with probability `p`.
    BinaryProb(f64),
    /// Binary blocks of size `b`, with an all-zero block of probability `1/(b+1)`.
    /// Otherwise one uniformly selected position is 1. The degree is a multiple of `b`.
    BinaryBlock(usize),
    /// Encapsulated category, only valid within its ephemeral context: it has
    /// no wire form and no sampling law.
    ENCAPSULATED(&'static str),
    /// All-zero secret (debug / testing only).
    ZERO,
    /// Uninitialized, no distribution has been set yet.
    NONE,
}

const TAG_TERNARY_FIXED: u8 = 0;
const TAG_TERNARY_PROB: u8 = 1;
const TAG_BINARY_FIXED: u8 = 2;
const TAG_BINARY_PROB: u8 = 3;
const TAG_BINARY_BLOCK: u8 = 4;
const TAG_ZERO: u8 = 5;
const TAG_NONE: u8 = 6;

impl Distribution {
    /// Rejects values with no wire form: `ENCAPSULATED`, and probabilities that
    /// are not finite or not in `[0, 1]`.
    pub fn validate_wire(&self) -> Result<()> {
        match self {
            Self::ENCAPSULATED(_) => Err(Error::new(
                ErrorKind::InvalidData,
                "secret distribution has no wire representation",
            )),
            Self::TernaryProb(p) | Self::BinaryProb(p) if !p.is_finite() || !(0.0..=1.0).contains(p) => {
                Err(Error::new(ErrorKind::InvalidData, "invalid secret distribution"))
            }
            _ => Ok(()),
        }
    }

    /// Refuses, before any write, a draw into column `res_col` of `res` that the secret laws do not define, in this
    /// order: a column outside `res`, then a distribution without a law (`NONE`, `ENCAPSULATED`), a probability that
    /// is not in `[0, 1]`, a fixed weight above the degree of `res`, or a block size that is zero or does not divide
    /// that degree. Every implementation of `scalar_znx_fill_distribution` calls it first.
    pub fn check_fill(self, res: &impl VecZnxInfos, res_col: usize) {
        assert!(res_col < res.cols(), "scalar_znx_fill_distribution: column out of range");
        let n = res.n();
        match self {
            Self::TernaryFixed(hw) | Self::BinaryFixed(hw) => {
                assert!(hw <= n, "scalar_znx_fill_distribution: Hamming weight above the degree")
            }
            Self::TernaryProb(p) | Self::BinaryProb(p) => assert!(
                (0.0..=1.0).contains(&p),
                "scalar_znx_fill_distribution: probability outside [0, 1]"
            ),
            Self::BinaryBlock(b) => assert!(
                b != 0 && n.is_multiple_of(b),
                "scalar_znx_fill_distribution: block size does not divide the degree"
            ),
            Self::ZERO => {}
            Self::NONE | Self::ENCAPSULATED(_) => {
                panic!("scalar_znx_fill_distribution: not a sampleable distribution")
            }
        }
    }

    /// Writes a tag byte and a full little-endian `u64` payload.
    /// Probabilities preserve all binary64 bits and must be finite and in `[0, 1]`.
    /// `ENCAPSULATED` has no wire form. Invalid values fail before writing.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<()> {
        self.validate_wire()?;
        let (tag, payload) = match self {
            Self::TernaryFixed(v) => (TAG_TERNARY_FIXED, *v as u64),
            Self::TernaryProb(p) => (TAG_TERNARY_PROB, p.to_bits()),
            Self::BinaryFixed(v) => (TAG_BINARY_FIXED, *v as u64),
            Self::BinaryProb(p) => (TAG_BINARY_PROB, p.to_bits()),
            Self::BinaryBlock(v) => (TAG_BINARY_BLOCK, *v as u64),
            Self::ZERO => (TAG_ZERO, 0),
            Self::NONE => (TAG_NONE, 0),
            Self::ENCAPSULATED(_) => unreachable!(),
        };
        writer.write_u8(tag)?;
        writer.write_u64::<LittleEndian>(payload)
    }

    /// Reads the lossless nine-byte format, rejecting invalid tags or payloads.
    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self> {
        let tag = reader.read_u8()?;
        let payload = reader.read_u64::<LittleEndian>()?;
        let invalid = || Error::new(ErrorKind::InvalidData, "invalid secret distribution");
        let dist = match tag {
            TAG_TERNARY_FIXED => Self::TernaryFixed(usize::try_from(payload).map_err(|_| invalid())?),
            TAG_TERNARY_PROB => Self::TernaryProb(f64::from_bits(payload)),
            TAG_BINARY_FIXED => Self::BinaryFixed(usize::try_from(payload).map_err(|_| invalid())?),
            TAG_BINARY_PROB => Self::BinaryProb(f64::from_bits(payload)),
            TAG_BINARY_BLOCK => Self::BinaryBlock(usize::try_from(payload).map_err(|_| invalid())?),
            TAG_ZERO if payload == 0 => Self::ZERO,
            TAG_NONE if payload == 0 => Self::NONE,
            _ => return Err(invalid()),
        };
        dist.validate_wire()?;
        Ok(dist)
    }
}

impl PartialEq for Distribution {
    fn eq(&self, other: &Self) -> bool {
        use Distribution::*;
        match (self, other) {
            (TernaryFixed(a), TernaryFixed(b)) => a == b,
            (TernaryProb(a), TernaryProb(b)) => a.to_bits() == b.to_bits(),
            (BinaryFixed(a), BinaryFixed(b)) => a == b,
            (BinaryProb(a), BinaryProb(b)) => a.to_bits() == b.to_bits(),
            (BinaryBlock(a), BinaryBlock(b)) => a == b,
            (ENCAPSULATED(a), ENCAPSULATED(b)) => a == b,
            (ZERO, ZERO) => true,
            (NONE, NONE) => true,
            _ => false,
        }
    }
}

impl Eq for Distribution {}

/// How an integer error at the destination precision is made: drawn from a law and added, or left by a rounding.
///
/// Gaussian parameters are exact dyadic rationals encoded by `f64`. Every
/// Gaussian is discrete, conditioned on `|z| <= floor(6 sigma)`
/// ([`Noise::CUTOFF_FACTOR`]). Uniform noise covers
/// `[-2^(bits - 1), 2^(bits - 1) - 1]` exactly. A centered binomial covers
/// `[-eta, eta]` exactly. A rounding covers `[-2^(bits - 1), 2^(bits - 1)]` exactly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Noise {
    /// Discrete Gaussian conditioned on `|z| <= floor(6 sigma)`, with `sigma >= 1`.
    Gaussian {
        sigma: f64,
    },
    Uniform {
        bits: usize,
    },
    /// Centered binomial: the ones among `eta` uniform bits minus the ones among `eta` others, with
    /// `1 <= eta <= 32`. Its variance is `eta / 2`.
    CenteredBinomial {
        eta: usize,
    },
    /// No draw: the error is what rounding a value to the nearest multiple of `2^bits`, the even one of two, drops,
    /// with `bits >= 1`. The value fixes it, and no seed is read. It is not a law: the operations that draw refuse
    /// it ([`Noise::check_add`]), and an operation that takes it rounds its result at the precision `k - bits`
    /// instead, `k` the precision it would draw at.
    Rounding {
        bits: usize,
    },
}

impl Noise {
    /// Truncation of every Gaussian, in multiples of `sigma`.
    pub const CUTOFF_FACTOR: usize = 6;

    /// Largest `eta` of a centered binomial: its `2 eta` bits fit one 64-bit word.
    const MAX_ETA: usize = 32;

    /// The centered binomial a caller draws encryption noise from. With `eta = 21`, its deviation is
    /// `sqrt(10.5)`, about 3.24, and samples satisfy `|z| <= 21`.
    pub const ENCRYPTION: Self = Self::CenteredBinomial { eta: 21 };

    /// Centered variance on the integer sampling grid; the Gaussian's is an upper estimate after cutoff, and the
    /// rounding's, `(4^bits + 2) / 12`, is that of the residue it drops when that residue is uniform modulo `2^bits`.
    pub fn variance(self) -> f64 {
        // `4^bits / 16` from its biased exponent `2 bits - 4 + 1023`, exact where `exp2` and `powi`
        // promise no exactness (Miri perturbs them). Dividing by 16 before the last factor keeps
        // widths such as 512 bits finite whenever the final f64 fits.
        let pow4_over_16 = |bits: usize| match bits.checked_mul(2) {
            Some(twice) if twice < 1028 => f64::from_bits(((twice + 1019) as u64) << 52),
            _ => f64::INFINITY,
        };
        match self {
            Self::Gaussian { sigma } => sigma * sigma,
            Self::Uniform { bits } => pow4_over_16(bits) * (16.0 / 12.0) - 1.0 / 12.0,
            Self::CenteredBinomial { eta } => eta as f64 / 2.0,
            Self::Rounding { bits } => pow4_over_16(bits) * (16.0 / 12.0) + 1.0 / 6.0,
        }
    }

    /// Rejects invalid distribution parameters before drawing randomness.
    /// `sigma >= 1` keeps every Gaussian away from a degenerate zero draw.
    pub fn validate(self) {
        match self {
            Self::Gaussian { sigma } => assert!(
                sigma.is_finite() && sigma >= 1.0,
                "invalid noise: Gaussian sigma must be finite and at least 1"
            ),
            Self::Uniform { bits } => assert!(bits > 0, "invalid noise: uniform width must be positive"),
            Self::CenteredBinomial { eta } => assert!(
                (1..=Self::MAX_ETA).contains(&eta),
                "invalid noise: binomial eta must be in 1..=32"
            ),
            Self::Rounding { bits } => assert!(bits > 0, "invalid noise: rounding width must be positive"),
        }
    }

    /// Refuses a rounding where a law is drawn, after [`Self::validate`].
    fn assert_drawn(self) {
        self.validate();
        assert!(
            !matches!(self, Self::Rounding { .. }),
            "invalid noise: a rounding is not drawn"
        );
    }

    /// Refuses, before any write, an addition into column `res_col` of `res` that the noise laws do not define, in
    /// this order: a degree of `res` that is not a power of two at most `module_n`, the module's degree, an invalid
    /// law ([`Self::validate`]), a rounding, a radix `base2k` outside `1..=63`, a zero precision `k`, a precision
    /// past the limbs of `res`, and a column outside `res`. Every implementation of `vec_znx_add_noise` and
    /// `vec_znx_big_add_noise` calls it first.
    pub fn check_add(self, module_n: usize, base2k: usize, k: usize, res: &impl VecZnxInfos, res_col: usize) {
        let n = res.n();
        assert!(n.is_power_of_two() && n <= module_n, "noise degree outside module");
        self.assert_drawn();
        assert!((1..=63).contains(&base2k), "noise radix must be in 1..=63");
        assert!(k > 0, "noise precision must be positive");
        assert!(
            k.div_ceil(base2k) <= res.size(),
            "noise precision exceeds destination allocation"
        );
        assert!(res_col < res.cols(), "noise column exceeds destination allocation");
    }

    /// `sigma` as the exact fraction `numerator / denominator` in lowest terms,
    /// and the support bound `floor(6 sigma)`, as `(numerator, denominator, bound)`.
    /// `sigma` must be positive and finite.
    #[doc(hidden)]
    pub fn gaussian_parts(sigma: f64) -> (UBig, UBig, UBig) {
        let bits = sigma.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i32;
        let mantissa = bits & ((1u64 << 52) - 1);
        let (mantissa, exponent) = if exponent == 0 {
            (mantissa, -1074)
        } else {
            (mantissa | (1u64 << 52), exponent - 1075)
        };
        let trailing = mantissa.trailing_zeros() as i32;
        let numerator = UBig::from(mantissa >> trailing);
        let exponent = exponent + trailing;
        let (numerator, denominator) = if exponent >= 0 {
            (numerator << exponent as usize, UBig::ONE)
        } else {
            (numerator, UBig::ONE << (-exponent) as usize)
        };
        let bound = &numerator * Self::CUTOFF_FACTOR / &denominator;
        (numerator, denominator, bound)
    }

    /// Refuses, before any draw or write, a noise an encryption at precision `k` does not take: an invalid one
    /// ([`Self::validate`]), then a rounding that keeps no bit of the precision, `bits >= k`. A law is not checked
    /// against `k`.
    pub fn check_encryption(self, k: usize) {
        self.validate();
        if let Self::Rounding { bits } = self {
            assert!(bits < k, "invalid noise: rounding width outside the precision");
        }
    }

    /// Checks that a flood is drawn, and fits strictly inside the signed `k`-bit window.
    ///
    /// The check reads its arguments only, so it can run before any write. It
    /// leaves coefficient headroom for adding a balanced noise polynomial, but
    /// does not certify an application's statistical budget or decoding margin.
    /// The Gaussian bound is computed from the exact dyadic value of `sigma`.
    pub fn assert_valid_for(self, base2k: usize, k: usize) {
        self.assert_drawn();
        assert!(
            (1..=62).contains(&base2k),
            "invalid noise: radix outside the coefficient headroom"
        );
        match self {
            Self::Gaussian { sigma } => {
                let (_, _, bound) = Self::gaussian_parts(sigma);
                assert!(bound.bit_len() < k, "invalid noise: Gaussian bound outside the precision");
            }
            Self::Uniform { bits } => {
                assert!(bits < k, "invalid noise: uniform width outside the precision");
            }
            Self::CenteredBinomial { eta } => {
                assert!(
                    eta.ilog2() as usize + 1 < k,
                    "invalid noise: binomial bound outside the precision"
                );
            }
            Self::Rounding { .. } => unreachable!(),
        }
    }
}

/// Refuses, before any write and before `source` is read, a call `vec_znx_fill_uniform_source(base2k, k, res, res_col,
/// source)` outside its domain, in this order: a radix `base2k` outside `1..=62`, a zero precision `k`, a precision
/// past the limbs of `res`, and a column outside `res`. Every implementation of `vec_znx_fill_uniform_source` calls it
/// first.
pub fn check_fill_uniform(base2k: usize, k: usize, res: &impl VecZnxInfos, res_col: usize) {
    assert!((1..=62).contains(&base2k), "uniform fill radix must be in 1..=62");
    assert!(k > 0, "uniform fill precision must be positive");
    assert!(
        k.div_ceil(base2k) <= res.size(),
        "uniform fill precision exceeds destination allocation"
    );
    assert!(res_col < res.cols(), "uniform fill column exceeds destination allocation");
}

#[cfg(test)]
mod distribution_tests {
    use super::*;

    #[test]
    fn wire_probabilities_are_lossless_and_validated() {
        for p in [0.0, -0.0, 0.1, 0.3, 1.0 / 3.0, 2.0 / 3.0, 0.7, 0.9, 1.0] {
            for dist in [Distribution::TernaryProb(p), Distribution::BinaryProb(p)] {
                let mut bytes = Vec::new();
                dist.write_to(&mut bytes).unwrap();
                assert_eq!(bytes.len(), 9);
                assert_eq!(Distribution::read_from(&mut bytes.as_slice()).unwrap(), dist);
            }
        }
        for p in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            let mut bytes = vec![TAG_TERNARY_PROB];
            bytes.extend_from_slice(&p.to_bits().to_le_bytes());
            assert_eq!(
                Distribution::read_from(&mut bytes.as_slice()).unwrap_err().kind(),
                ErrorKind::InvalidData
            );
            let mut writer = Vec::new();
            assert!(Distribution::TernaryProb(p).write_to(&mut writer).is_err());
            assert!(writer.is_empty());
        }
    }
}

#[cfg(test)]
mod noise_tests {
    use super::*;

    #[test]
    fn flood_bounds_use_exact_dyadic_values() {
        assert_eq!(
            Noise::gaussian_parts(3.2),
            (UBig::from(3602879701896397u64), UBig::ONE << 50, UBig::from(19u8))
        );
        assert_eq!(
            Noise::gaussian_parts(f64::from_bits(1)),
            (UBig::ONE, UBig::ONE << 1074, UBig::ZERO)
        );
        Noise::Gaussian { sigma: 2f64.powi(130) }.assert_valid_for(17, 134);
        Noise::Gaussian { sigma: 1.0 }.assert_valid_for(17, 4);
        // 6 * (4/3 as f64) rounds to 8.0 in binary64, but its exact floor is 7.
        Noise::Gaussian { sigma: 4.0 / 3.0 }.assert_valid_for(17, 4);
        Noise::CenteredBinomial { eta: 21 }.assert_valid_for(17, 6);
        for (noise, base2k, k) in [
            (Noise::Gaussian { sigma: 1.5 }, 17, 4),
            (Noise::Gaussian { sigma: 2f64.powi(130) }, 17, 133),
            (Noise::Gaussian { sigma: 0.1 }, 17, 160),
            (
                Noise::Gaussian {
                    sigma: 1.0 - f64::EPSILON,
                },
                17,
                160,
            ),
            (Noise::Gaussian { sigma: f64::NAN }, 17, 160),
            (Noise::Gaussian { sigma: f64::INFINITY }, 17, 160),
            (Noise::Gaussian { sigma: f64::MAX }, 17, 160),
            (Noise::Uniform { bits: 0 }, 17, 160),
            (Noise::Uniform { bits: 160 }, 17, 160),
            (Noise::Uniform { bits: 80 }, 63, 160),
            (Noise::CenteredBinomial { eta: 0 }, 17, 160),
            (Noise::CenteredBinomial { eta: 33 }, 17, 160),
        ] {
            assert!(std::panic::catch_unwind(|| noise.assert_valid_for(base2k, k)).is_err());
        }
        let refusal = std::panic::catch_unwind(|| Noise::CenteredBinomial { eta: 21 }.assert_valid_for(17, 5)).unwrap_err();
        assert_eq!(
            refusal.downcast_ref::<&str>(),
            Some(&"invalid noise: binomial bound outside the precision")
        );
    }

    #[test]
    fn rounding_is_checked_as_an_encryption_noise_and_never_drawn() {
        // The second moment of what a rounding drops, over every residue modulo `2^bits`: the tie counts `2^(bits - 1)`.
        for bits in 1..=20usize {
            let (modulus, half) = (1u64 << bits, 1u64 << (bits - 1));
            let squares: u64 = (0..modulus)
                .map(|r| if r <= half { r * r } else { (modulus - r).pow(2) })
                .sum();
            let exact = squares as f64 / modulus as f64;
            let variance = Noise::Rounding { bits }.variance();
            assert!((variance - exact).abs() <= exact * f64::EPSILON, "bits = {bits}");
        }
        assert!(Noise::Rounding { bits: 513 }.variance().is_finite());
        assert_eq!(Noise::Rounding { bits: 514 }.variance(), f64::INFINITY);

        Noise::Rounding { bits: 1 }.validate();
        Noise::Rounding { bits: 16 }.check_encryption(17);
        Noise::ENCRYPTION.check_encryption(1);
        let positive = "invalid noise: rounding width must be positive";
        let drawn = "invalid noise: a rounding is not drawn";
        let refusals: [(fn(), &str); 7] = [
            (|| Noise::Rounding { bits: 0 }.validate(), positive),
            (|| Noise::Rounding { bits: 0 }.check_encryption(17), positive),
            (
                || Noise::Rounding { bits: 17 }.check_encryption(17),
                "invalid noise: rounding width outside the precision",
            ),
            (
                || Noise::CenteredBinomial { eta: 33 }.check_encryption(17),
                "invalid noise: binomial eta must be in 1..=32",
            ),
            (|| Noise::Rounding { bits: 0 }.assert_valid_for(17, 160), positive),
            (|| Noise::Rounding { bits: 4 }.assert_valid_for(17, 160), drawn),
            // The rounding is refused before the radix is read.
            (|| Noise::Rounding { bits: 4 }.assert_valid_for(63, 160), drawn),
        ];
        for (call, message) in refusals {
            let refusal = std::panic::catch_unwind(call).unwrap_err();
            assert_eq!(refusal.downcast_ref::<&str>(), Some(&message));
        }
    }
}
