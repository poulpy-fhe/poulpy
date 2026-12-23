use std::fmt;

/// An error binding, proving or verifying a chain.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VHEError {
    /// The proof or an anchor was written by another proof system than the verifier's.
    System,
    /// The proof's kind is not the kind of the chain.
    Kind,
    /// The proof names another chain or the replay setup does not match the chain.
    Circuit,
    /// The claims do not name the supplied anchors, in order, or an anchor is not of the law or of the layouts it
    /// is verified against.
    Anchor,
    /// The proof system cannot read the bytes it was given.
    Malformed,
    /// The bytes the proof system read do not prove the statement.
    Rejected,
    /// A block needs coins from an open session before its computation runs.
    SessionRequired,
    /// The prover could not finish the operation, for example because temporary storage failed.
    Proving,
}

impl fmt::Display for VHEError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::System => "the proof or an anchor is of another proof system",
            Self::Kind => "the proof's kind is not the chain's",
            Self::Circuit => "the proof or replay binding does not match the chain",
            Self::Anchor => "the anchor, law, layouts or claims do not match",
            Self::Malformed => "malformed proof or anchor",
            Self::Rejected => "the proof or anchor was rejected",
            Self::SessionRequired => "a chain with coins needs an incremental session",
            Self::Proving => "the prover could not complete the proof",
        })
    }
}

impl std::error::Error for VHEError {}

/// Result of binding, proving or verifying a chain.
pub type Result<T> = std::result::Result<T, VHEError>;
