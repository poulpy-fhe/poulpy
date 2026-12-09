//! Opt-in security validation against tables of secure moduli, by default those of
//! [rlwe-params](https://github.com/jdumezy/rlwe-params).
//!
//! Nothing in poulpy-core calls this module on its own: the distribution of a
//! secret, and the moduli of the objects under it, are the caller's to choose. A
//! caller that wants a level validates its layouts before generating keys from
//! them.
//!
//! # Validating
//!
//! A [`SecurityTable`] gives, for a target in bits and a [`SecretDescription`], the
//! largest `log2(q)` of any object under that secret. [`RlweParams`] is the
//! vendored rlwe-params table, and any other table implements the trait.
//!
//! A layout that defines moduli implements [`ValidateSecurity`]: it lists each
//! [`Modulus`] it holds with the secret its samples are encrypted under, given the
//! secrets it is used with, and [`validate`] checks every entry of the list against
//! the table. [`ValidateSecurity::validate_security_128`] validates at 128 bits against
//! [`RlweParams`] under a secret or its [`SecretDescription`], and
//! [`ValidateSecurity::validate_security_against`] at any target of any table.
//!
//! ```
//! use poulpy_core::{
//!     Distribution,
//!     layouts::{Base2K, Degree, GLWELayout, Rank, TorusPrecision},
//!     security::{SecretDescription, ValidateSecurity},
//! };
//!
//! let ct = GLWELayout {
//!     n: Degree(1 << 15),
//!     base2k: Base2K(52),
//!     k: TorusPrecision(832),
//!     rank: Rank(1),
//! };
//! let secret = SecretDescription::new(1 << 15, Distribution::TernaryFixed(1024));
//! assert!(ct.validate_security_128(secret).is_ok());
//! ```
//!
//! # What is checked
//!
//! An object encrypted under a secret holds RLWE samples modulo `2^k`, `k` its
//! [`LWEInfos::k`]: its masks are drawn and its errors made at that precision, and the
//! bits below stay zero. For a key, `k` is its whole modulus, the gadget, the
//! auxiliary guard `k_aux` and the row offset `k_offset` included (see
//! [`key_k`](crate::layouts::key_k) and
//! [`GGLWEInfos::k_offset`](crate::layouts::GGLWEInfos::k_offset)), so [`Modulus::of`]
//! takes that one number. A secret is as exposed as the widest object under it,
//! so every object under it is listed.
//!
//! The bound is the one of the ring the secret lives in, which is not always the
//! ring of the object: a secret of a subring, embedded in a larger ring, is
//! bounded at the subring's degree. [`SecretDescription::new`] takes that degree, and
//! [`SecretDescription::from`] reads it from a secret.
//! A secret of a larger ring than its object is [unsupported](CoreError::SecurityUnsupported).
//!
//! The error is an input of the secret-key encryptions, their `noise`, and is not read from an object: the bound is
//! stated for [`Noise::ENCRYPTION`](crate::Noise::ENCRYPTION), a centered binomial, which the public-key encryptions
//! always draw. An object encrypted under another law, or under a
//! [`Noise::Rounding`](crate::Noise::Rounding), is not covered, and validates as if it were. The table is computed
//! for a discrete Gaussian of deviation 3.2, and a test pins the deviation of [`Noise::ENCRYPTION`](crate::Noise::ENCRYPTION)
//! to at least that. The bound holds for the binomial on the assumption the estimators make,
//! that an attack sees the error through its deviation alone and costs no less as the deviation grows.
//! [`SecretDescription::from`] takes the distribution recorded on a secret as given.
//! The seeds of the random sources are the caller's.
//!
//! # The rlwe-params table
//!
//! [`RlweParams`] gives the largest `log2(q)` at which every attack of the
//! rlwe-params estimators costs at least the target. The table is vendored in
//! `third_party/rlwe-params` and committed as Rust in `rlwe_params_128.rs`, which a
//! test rebuilds from it, refusing a table of another error or sample count. It
//! covers:
//!
//! - a target of 128 bits only,
//! - a discrete Gaussian error of deviation 3.2, at most the deviation of
//!   [`Noise::ENCRYPTION`](crate::Noise::ENCRYPTION), and unlimited samples,
//! - ring-LWE at degrees `2^12` to `2^17`,
//! - the secrets of the table below, each component of a secret of rank `r > 1`
//!   bounded on its own at degree `N`, which is stricter than Module-LWE needs.
//!
//! It does not cover plain LWE secrets, rings below `2^12`, nor structured secrets
//! such as [`BinaryBlock`](Distribution::BinaryBlock), and the LWE layouts do not
//! implement [`ValidateSecurity`].
//!
//! | [`Distribution`] | Cell of the table |
//! | --- | --- |
//! | `TernaryFixed(h)` | sparse ternary, at the tabulated weight `h` |
//! | `BinaryFixed(h)` | sparse binary, at the tabulated weight `min(h, N - h)` |
//! | `TernaryProb(2/3)` | uniform ternary |
//! | `BinaryProb(1/2)` | uniform binary |
//!
//! An untabulated weight, any other distribution, a degree the table does not cover, and a cell the estimators failed on are [unsupported](CoreError::SecurityUnsupported).
//! Bounds are not interpolated or extrapolated to other weights or probabilities.
//! A binary secret of weight `h` is as weak as one of weight `N - h`: with `1` the all-ones polynomial, `a * s = a * 1 - a * (1 - s)` and `a * 1` is public, so a fixed-weight binary secret takes the smaller of the two.
//! The table's sparse ternary secrets draw each sign independently, as [`TernaryFixed`](Distribution::TernaryFixed) does.

use crate::{
    CoreError, Distribution, GetDistribution, Result,
    layouts::{
        GGLWELayout, GGSWLayout, GLWEAutomorphismKeyLayout, GLWELayout, GLWEPublicKeyLayout, GLWESwitchingKeyLayout,
        GLWETensorKeyLayout, LWEInfos, LWEToGLWEKeyLayout,
    },
};

/// A cell of a table: the largest `log2(q)` for a secret at degree `2^log_n`,
/// `None` where the table has no result.
#[derive(Clone, Copy, Debug)]
struct Cell {
    log_n: u32,
    secret: TableSecret,
    max_log_q: Option<usize>,
}

/// A secret of the tables, under their conventions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TableSecret {
    /// Uniform on `{-1, 0, 1}`.
    Ternary,
    /// Uniform on `{0, 1}`.
    Binary,
    /// `h` coefficients in `{-1, 1}`, the rest 0.
    SparseTernary(usize),
    /// `h` coefficients equal to 1, the rest 0.
    SparseBinary(usize),
}

#[cfg(test)]
mod generate;
mod rlwe_params_128;

use rlwe_params_128::{CELLS_128, TABLE_VERSION};

/// Bounds on the modulus of the objects under a secret.
pub trait SecurityTable {
    /// Largest modulus, in bits, of any object under `secret` for `target_bits`
    /// bits of security.
    ///
    /// # Errors
    ///
    /// [`CoreError::SecurityUnsupported`] when the table has no bound for the
    /// target or the secret.
    fn max_log_q(&self, target_bits: usize, secret: SecretDescription) -> Result<usize>;
}

/// The vendored rlwe-params table, see [the module](self#the-rlwe-params-table).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RlweParams;

impl RlweParams {
    /// The rlwe-params release the table was copied from.
    pub const VERSION: &'static str = TABLE_VERSION;
}

impl SecurityTable for RlweParams {
    fn max_log_q(&self, target_bits: usize, secret: SecretDescription) -> Result<usize> {
        let unsupported = |reason| CoreError::SecurityUnsupported {
            target_bits,
            secret,
            reason,
        };
        let cells = match target_bits {
            128 => CELLS_128,
            _ => return Err(unsupported("the table has no bounds for this target")),
        };
        if !secret.n.is_power_of_two() {
            return Err(unsupported("the degree is not a power of two"));
        }
        let n = secret.n;
        let log_n = n.trailing_zeros();
        let table_secret = match secret.dist {
            Distribution::TernaryFixed(h) | Distribution::BinaryFixed(h) if h > n => {
                return Err(unsupported("the weight exceeds the degree"));
            }
            Distribution::TernaryProb(p) | Distribution::BinaryProb(p) if !(0.0..=1.0).contains(&p) => {
                return Err(unsupported("the probability is not in [0, 1]"));
            }
            Distribution::TernaryFixed(h) => TableSecret::SparseTernary(h),
            Distribution::BinaryFixed(h) => TableSecret::SparseBinary(h.min(n - h)),
            Distribution::TernaryProb(p) if p == 2.0 / 3.0 => TableSecret::Ternary,
            Distribution::BinaryProb(0.5) => TableSecret::Binary,
            _ => return Err(unsupported("the table has no secret of this distribution")),
        };
        cells
            .iter()
            .find(|cell| cell.log_n == log_n && cell.secret == table_secret)
            .and_then(|cell| cell.max_log_q)
            .ok_or_else(|| unsupported("the table has no bound for this secret at this degree"))
    }
}

/// A secret as the tables see it: the degree of the ring it lives in and its
/// distribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SecretDescription {
    /// Degree of the ring of the secret, which for a secret embedded from a
    /// subring is the subring's.
    pub n: usize,
    /// Distribution of each coefficient, per component.
    pub dist: Distribution,
}

impl SecretDescription {
    /// A secret of `dist` in a ring of degree `n`.
    pub const fn new(n: usize, dist: Distribution) -> Self {
        Self { n, dist }
    }
}

/// The degree and distribution recorded on `sk`. An embedded secret records the
/// degree of the larger ring: build its description with [`SecretDescription::new`].
impl<S: LWEInfos + GetDistribution + ?Sized> From<&S> for SecretDescription {
    fn from(sk: &S) -> Self {
        Self::new(sk.n().as_usize(), *sk.dist())
    }
}

/// A modulus of `log_q` bits under `secret`, named by `what`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Modulus {
    /// The object, named in errors.
    pub what: &'static str,
    /// The secret its samples are encrypted under.
    pub secret: SecretDescription,
    /// Degree of its ring, at least that of its secret.
    pub n: usize,
    /// Its modulus in bits.
    pub log_q: usize,
}

impl Modulus {
    /// The modulus of `obj` under `secret`: its [`LWEInfos::k`], auxiliary guard
    /// and row offset included, at its degree [`LWEInfos::n`].
    pub fn of<I: LWEInfos + ?Sized>(what: &'static str, secret: SecretDescription, obj: &I) -> Self {
        Self {
            what,
            secret,
            n: obj.n().as_usize(),
            log_q: obj.k().as_usize(),
        }
    }
}

/// Checks every modulus of `moduli` against the bound `table` gives its secret
/// for `target_bits` bits of security, in order.
///
/// # Errors
///
/// [`CoreError::SecurityUnsupported`] for the first secret of a larger ring than
/// its object or the first the table has no bound for, or
/// [`CoreError::SecurityBoundExceeded`] for the first modulus above its bound.
pub fn validate<T: SecurityTable + ?Sized>(target_bits: usize, table: &T, moduli: &[Modulus]) -> Result<()> {
    for modulus in moduli {
        if modulus.secret.n > modulus.n {
            return Err(CoreError::SecurityUnsupported {
                target_bits,
                secret: modulus.secret,
                reason: "the secret's ring is larger than the object's",
            });
        }
        let max_log_q = table.max_log_q(target_bits, modulus.secret)?;
        if modulus.log_q > max_log_q {
            return Err(CoreError::SecurityBoundExceeded {
                target_bits,
                secret: modulus.secret,
                what: modulus.what.to_string(),
                log_q: modulus.log_q,
                max_log_q,
            });
        }
    }
    Ok(())
}

/// A layout whose moduli a [`SecurityTable`] validates.
pub trait ValidateSecurity {
    /// The secrets the layout is used with.
    type Secrets;

    /// Every modulus of the layout, under the secret of `secrets` its samples are
    /// encrypted with.
    fn moduli(&self, secrets: &Self::Secrets) -> Vec<Modulus>;

    /// Validates the layout at 128 bits against [`RlweParams`] under `secrets`, or
    /// under the secret its keys are generated with for a layout of one
    /// [`SecretDescription`].
    ///
    /// # Errors
    ///
    /// As [`validate`].
    fn validate_security_128(&self, secrets: impl Into<Self::Secrets>) -> Result<()> {
        self.validate_security_against(128, &secrets.into(), &RlweParams)
    }

    /// [`validate`] on [`Self::moduli`] for `target_bits` bits of security against `table`.
    ///
    /// # Errors
    ///
    /// As [`validate`].
    fn validate_security_against<T: SecurityTable + ?Sized>(
        &self,
        target_bits: usize,
        secrets: &Self::Secrets,
        table: &T,
    ) -> Result<()> {
        validate(target_bits, table, &self.moduli(secrets))
    }
}

macro_rules! impl_validate_security {
    ($($layout:ty => $what:literal),* $(,)?) => {
        $(
            impl ValidateSecurity for $layout {
                type Secrets = SecretDescription;

                fn moduli(&self, secret: &SecretDescription) -> Vec<Modulus> {
                    vec![Modulus::of($what, *secret, self)]
                }
            }
        )*
    };
}

impl_validate_security!(
    GLWELayout => "GLWE ciphertext",
    GLWEPublicKeyLayout => "public key",
    GGLWELayout => "GGLWE",
    GGSWLayout => "GGSW",
    GLWESwitchingKeyLayout => "switching key",
    GLWEAutomorphismKeyLayout => "automorphism key",
    GLWETensorKeyLayout => "tensor key",
    LWEToGLWEKeyLayout => "LWE-to-GLWE key",
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Noise,
        layouts::{Base2K, Degree, Dnum, Rank, TorusPrecision},
    };

    /// A weight the table holds at every degree.
    const WEIGHT: usize = 1024;

    fn bound(log_n: u32, dist: Distribution) -> Result<usize> {
        RlweParams.max_log_q(128, SecretDescription::new(1 << log_n, dist))
    }

    /// The reason of a [`CoreError::SecurityUnsupported`], panicking on anything else.
    fn reason(result: Result<usize>) -> &'static str {
        match result {
            Err(CoreError::SecurityUnsupported {
                target_bits: 128,
                reason,
                ..
            }) => reason,
            other => panic!("expected an unsupported secret, got {other:?}"),
        }
    }

    #[test]
    fn the_encryption_noise_is_at_least_the_error_of_the_tables() {
        assert!(Noise::ENCRYPTION.variance() >= 3.2 * 3.2);
    }

    #[test]
    fn bounds_grow_with_weight_and_degree() {
        for a in CELLS_128 {
            for b in CELLS_128 {
                let (Some(qa), Some(qb)) = (a.max_log_q, b.max_log_q) else {
                    continue;
                };
                let le = match (a.secret, b.secret) {
                    (TableSecret::SparseTernary(wa), TableSecret::SparseTernary(wb))
                    | (TableSecret::SparseBinary(wa), TableSecret::SparseBinary(wb)) => wa <= wb && a.log_n <= b.log_n,
                    (sa, sb) => sa == sb && a.log_n <= b.log_n,
                };
                assert!(!le || qa <= qb, "{a:?} has a larger bound than {b:?}");
            }
        }
    }

    #[test]
    fn every_cell_is_read_by_its_distribution() {
        for cell in CELLS_128 {
            let dist = match cell.secret {
                TableSecret::Ternary => Distribution::TernaryProb(2.0 / 3.0),
                TableSecret::Binary => Distribution::BinaryProb(0.5),
                TableSecret::SparseTernary(h) => Distribution::TernaryFixed(h),
                TableSecret::SparseBinary(h) => Distribution::BinaryFixed(h),
            };
            match cell.max_log_q {
                Some(max_log_q) => assert_eq!(bound(cell.log_n, dist), Ok(max_log_q), "{cell:?}"),
                None => assert_eq!(
                    reason(bound(cell.log_n, dist)),
                    "the table has no bound for this secret at this degree",
                    "{cell:?}"
                ),
            }
        }
    }

    #[test]
    fn untabulated_weights_are_unsupported() {
        for log_n in 12..=17 {
            for h in [0, 31, 33, 63, 1000, 2049, 1 << log_n] {
                for dist in [Distribution::TernaryFixed(h), Distribution::BinaryFixed(h)] {
                    assert_eq!(
                        reason(bound(log_n, dist)),
                        "the table has no bound for this secret at this degree"
                    );
                }
            }
        }
        assert_eq!(
            reason(bound(16, Distribution::TernaryFixed(40_000))),
            "the table has no bound for this secret at this degree"
        );
        // A weight above the degree is no secret of that ring.
        assert_eq!(
            reason(bound(12, Distribution::TernaryFixed(4097))),
            "the weight exceeds the degree"
        );
    }

    #[test]
    fn a_dense_binary_secret_takes_the_bound_of_its_complement() {
        // `N - h` ones are `h` zeros: the weight-`h` bound, not the weight-`N - h` one.
        for cell in CELLS_128 {
            if let TableSecret::SparseBinary(h) = cell.secret {
                let complement = Distribution::BinaryFixed((1 << cell.log_n) - h);
                assert_eq!(bound(cell.log_n, complement).ok(), cell.max_log_q, "{cell:?}");
            }
        }
        // The all-ones secret has no bound.
        assert_eq!(
            reason(bound(12, Distribution::BinaryFixed(4096))),
            "the table has no bound for this secret at this degree"
        );
        // The binary complement mapping does not apply to a ternary secret of the same weight.
        assert_eq!(
            reason(bound(12, Distribution::TernaryFixed(4096 - 64))),
            "the table has no bound for this secret at this degree"
        );
    }

    #[test]
    fn untabulated_probabilities_are_unsupported() {
        for log_n in 12..=17 {
            for p in [0.0, 0.01, 0.25, 0.75, 0.9, 0.99, 1.0] {
                for dist in [Distribution::TernaryProb(p), Distribution::BinaryProb(p)] {
                    assert_eq!(reason(bound(log_n, dist)), "the table has no secret of this distribution");
                }
            }
        }
        assert_eq!(
            reason(bound(12, Distribution::TernaryProb(0.5))),
            "the table has no secret of this distribution"
        );
        assert_eq!(
            reason(bound(12, Distribution::BinaryProb(2.0 / 3.0))),
            "the table has no secret of this distribution"
        );
        for p in [-0.1, 1.5, f64::NAN] {
            for dist in [Distribution::TernaryProb(p), Distribution::BinaryProb(p)] {
                assert_eq!(reason(bound(12, dist)), "the probability is not in [0, 1]");
            }
        }
    }

    #[test]
    fn other_secrets_degrees_and_targets_are_unsupported() {
        for dist in [
            Distribution::BinaryBlock(8),
            Distribution::ENCAPSULATED("test"),
            Distribution::ZERO,
            Distribution::NONE,
        ] {
            assert_eq!(reason(bound(16, dist)), "the table has no secret of this distribution");
        }
        assert_eq!(
            reason(bound(11, Distribution::TernaryFixed(WEIGHT))),
            "the table has no bound for this secret at this degree"
        );
        assert_eq!(
            reason(bound(18, Distribution::TernaryFixed(WEIGHT))),
            "the table has no bound for this secret at this degree"
        );
        assert_eq!(
            reason(RlweParams.max_log_q(128, SecretDescription::new(630, Distribution::BinaryProb(0.5)))),
            "the degree is not a power of two"
        );
        assert!(matches!(
            RlweParams.max_log_q(192, SecretDescription::new(1 << 16, Distribution::TernaryFixed(WEIGHT))),
            Err(CoreError::SecurityUnsupported {
                target_bits: 192,
                reason: "the table has no bounds for this target",
                ..
            })
        ));
    }

    fn key(k_aux: u32, k_offset: u32) -> GGLWELayout {
        GGLWELayout {
            n: Degree(1 << 12),
            base2k: Base2K(20),
            dnum: Dnum(4),
            k_aux: TorusPrecision(k_aux),
            rank_in: Rank(1),
            rank_out: Rank(1),
            k_digit: TorusPrecision(20),
            k_offset: TorusPrecision(k_offset),
            stride: 1,
        }
    }

    #[test]
    fn a_key_is_validated_on_its_whole_modulus() {
        // 4 digits of 20 bits and the guard reach the bound.
        let secret = SecretDescription::new(1 << 12, Distribution::TernaryFixed(WEIGHT));
        let max_log_q = RlweParams.max_log_q(128, secret).unwrap();
        let guard = max_log_q as u32 - 80;
        assert_eq!(key(guard, 0).validate_security_128(secret), Ok(()));
        for wider in [key(guard + 1, 0), key(guard, 1)] {
            assert_eq!(
                wider.validate_security_128(secret),
                Err(CoreError::SecurityBoundExceeded {
                    target_bits: 128,
                    secret,
                    what: "GGLWE".into(),
                    log_q: max_log_q + 1,
                    max_log_q,
                })
            );
        }
        let ct = GLWELayout {
            n: Degree(1 << 12),
            base2k: Base2K(20),
            k: TorusPrecision(max_log_q as u32 + 1),
            rank: Rank(1),
        };
        assert_eq!(
            ct.validate_security_128(secret),
            Err(CoreError::SecurityBoundExceeded {
                target_bits: 128,
                secret,
                what: "GLWE ciphertext".into(),
                log_q: max_log_q + 1,
                max_log_q,
            })
        );
    }

    /// A table bounding every secret at `bits - 20` bits, for any target.
    struct Linear;

    impl SecurityTable for Linear {
        fn max_log_q(&self, target_bits: usize, _: SecretDescription) -> Result<usize> {
            Ok(target_bits - 20)
        }
    }

    #[test]
    fn validate_takes_any_table_and_target_and_stops_at_the_first_failure() {
        let secret = SecretDescription::new(1 << 12, Distribution::NONE);
        assert_eq!(key(25, 0).validate_security_against(125, &secret, &Linear), Ok(()));
        let moduli = [
            Modulus::of("first", secret, &key(25, 0)),
            Modulus::of("second", secret, &key(26, 0)),
            Modulus::of("third", secret, &key(27, 0)),
        ];
        assert_eq!(
            validate(125, &Linear, &moduli),
            Err(CoreError::SecurityBoundExceeded {
                target_bits: 125,
                secret,
                what: "second".into(),
                log_q: 106,
                max_log_q: 105,
            })
        );
        assert_eq!(validate(127, &Linear, &moduli), Ok(()));
        // Through a trait object, as a caller choosing its table at run time would.
        let table: &dyn SecurityTable = &Linear;
        assert_eq!(validate(127, table, &moduli), Ok(()));
    }

    #[test]
    fn a_secret_of_a_larger_ring_than_its_object_is_unsupported() {
        // The bound at 2^13 is looser than that of the 2^12 key.
        let secret = SecretDescription::new(1 << 13, Distribution::TernaryFixed(WEIGHT));
        assert_eq!(
            key(25, 0).validate_security_128(secret),
            Err(CoreError::SecurityUnsupported {
                target_bits: 128,
                secret,
                reason: "the secret's ring is larger than the object's",
            })
        );
        // A secret of a subring is bounded at its own degree.
        let subring = SecretDescription::new(1 << 12, Distribution::TernaryFixed(WEIGHT));
        let guard = RlweParams.max_log_q(128, subring).unwrap() as u32 - 80;
        let larger = GGLWELayout {
            n: Degree(1 << 13),
            ..key(guard, 0)
        };
        assert_eq!(larger.validate_security_128(subring), Ok(()));
    }
}
