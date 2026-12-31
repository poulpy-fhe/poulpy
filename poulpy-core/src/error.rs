use std::{error::Error, fmt, result};

use crate::security::SecretDescription;

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoreError {
    PendingLinearTermsOverflow {
        op: &'static str,
        base2k: usize,
        pending_linear_terms: usize,
        max_pending_linear_terms: usize,
    },
    NonNormalizedCiphertextInput {
        op: &'static str,
        base2k: usize,
        pending_linear_terms: usize,
    },
    /// The source has no automorphism key for Galois element `p`.
    MissingAutomorphismKey { p: i64 },
    /// A rotation key lookup failed at precision `k`, on the direct request (`None`)
    /// or at a signed power-of-two step.
    RotationKeyLookup {
        step: Option<i64>,
        k: u32,
        source: Box<CoreError>,
    },
    /// A GGLWE key-use policy, resolver, or registry rejected a request.
    GGLWEKeyUse { op: &'static str, detail: String },
    /// A key source answered with a key whose layout does not decompose an input of `k` bits: its
    /// [`max_input_k`](crate::layouts::GGLWELayout::max_input_k) is below `k`.
    GGLWEKeyTooNarrow { op: &'static str, k: u32, max_input_k: u32 },
    /// A [`ReplicatedLayout`](crate::layouts::ReplicatedLayout) violates its invariants.
    InvalidReplicatedLayout { detail: &'static str },
    /// A [`SecurityTable`](crate::security::SecurityTable) has no bound for a
    /// secret at `target_bits` bits of security: the table lacks the target, the
    /// secret's distribution, its degree, or a result for its cell, or the secret
    /// lives in a larger ring than its object.
    SecurityUnsupported {
        target_bits: usize,
        secret: SecretDescription,
        reason: &'static str,
    },
    /// The modulus of an object, named by `what`, is above the bound of its secret
    /// at `target_bits` bits of security.
    SecurityBoundExceeded {
        target_bits: usize,
        secret: SecretDescription,
        what: String,
        log_q: usize,
        max_log_q: usize,
    },
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::PendingLinearTermsOverflow {
                op,
                base2k,
                pending_linear_terms,
                max_pending_linear_terms,
            } => write!(
                f,
                "{op}: pending_linear_terms={pending_linear_terms} exceeds safe bound {max_pending_linear_terms} for base2k={base2k}"
            ),
            CoreError::NonNormalizedCiphertextInput {
                op,
                base2k,
                pending_linear_terms,
            } => write!(
                f,
                "{op}: ciphertext is not normalized (base2k={base2k}, pending_linear_terms={pending_linear_terms})"
            ),
            CoreError::MissingAutomorphismKey { p } => write!(f, "get_automorphism_key: no automorphism key for p={p}"),
            CoreError::RotationKeyLookup { step, k, source } => {
                if let Some(step) = step {
                    write!(f, "rotation_keys: step {step} at {k} bits: {source}")
                } else {
                    write!(f, "rotation_keys: direct lookup at {k} bits: {source}")
                }
            }
            CoreError::GGLWEKeyUse { op, detail } => write!(f, "{op}: {detail}"),
            CoreError::GGLWEKeyTooNarrow { op, k, max_input_k } => write!(
                f,
                "{op}: the input is wider than the key's max_input_k ({k} > {max_input_k} bits)"
            ),
            CoreError::InvalidReplicatedLayout { detail } => write!(f, "invalid replicated layout: {detail}"),
            CoreError::SecurityUnsupported {
                target_bits,
                secret: SecretDescription { n, dist },
                reason,
            } => write!(
                f,
                "no {target_bits}-bit bound for a secret of {dist:?} at degree {n}: {reason}"
            ),
            CoreError::SecurityBoundExceeded {
                target_bits,
                secret: SecretDescription { n, dist },
                what,
                log_q,
                max_log_q,
            } => write!(
                f,
                "{what}: a modulus of {log_q} bits exceeds the {target_bits}-bit bound of {max_log_q} bits for a secret of {dist:?} at degree {n}"
            ),
        }
    }
}

impl Error for CoreError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::RotationKeyLookup { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}

pub type Result<T> = result::Result<T, CoreError>;
