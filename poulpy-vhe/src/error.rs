use std::fmt;

/// Why a verification refused what it was given.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VHEError {
    /// The proof or an anchor was written by another proof system than the verifier's.
    System,
    /// The proof's kind is not the kind of the circuit.
    Kind,
    /// The proof is about another circuit.
    Circuit,
    /// The claims do not name the supplied anchors, in order, or an anchor is not of the law or of the layouts it
    /// is verified against.
    Anchor,
    /// The proof system cannot read the bytes it was given.
    Malformed,
    /// The bytes the proof system read do not prove the statement.
    Rejected,
}

impl fmt::Display for VHEError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::System => "the proof or an anchor is of another proof system",
            Self::Kind => "the proof's kind is not the circuit's",
            Self::Circuit => "the proof is about another circuit",
            Self::Anchor => "the claims and the anchors do not match the circuit",
            Self::Malformed => "the proof system cannot read the bytes",
            Self::Rejected => "the proof does not verify",
        })
    }
}

impl std::error::Error for VHEError {}

pub type Result<T> = std::result::Result<T, VHEError>;
