use std::io::{Error, ErrorKind, Read, Result, Write};

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use poulpy_hal::{layouts::WriterTo, source::PublicSeed};

use crate::layouts::ProofKind;

/// 32 bytes a proof system derives from a circuit or an anchor, by which a proof names it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Digest([u8; 32]);

impl Digest {
    /// The digest in wire order.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl From<[u8; 32]> for Digest {
    fn from(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

/// The binding of the anchored values of one anchor of a chain to the anchor of that digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Claim {
    pub anchor: Digest,
}

/// The proof that some assignment satisfies a chain, as the bytes of one proof system, with one [`Claim`] per
/// anchor of the chain, in anchor order, and the tag of each block with coins, in block order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CircuitProof {
    system: u32,
    circuit: Digest,
    claims: Vec<Claim>,
    tags: Vec<PublicSeed>,
    payload: Vec<u8>,
}

impl CircuitProof {
    /// A proof of the system of wire tag `system` for the chain of digest `circuit`, relative to the anchors
    /// `claims` name, whose blocks with coins have the tags `tags`.
    pub fn new(system: u32, circuit: Digest, claims: Vec<Claim>, tags: Vec<PublicSeed>, payload: Vec<u8>) -> Self {
        Self {
            system,
            circuit,
            claims,
            tags,
            payload,
        }
    }

    /// Wire tag of the proof system that wrote the proof.
    pub fn system(&self) -> u32 {
        self.system
    }

    /// Digest of the chain the proof is about.
    pub fn circuit(&self) -> &Digest {
        &self.circuit
    }

    /// The anchors the proof is relative to, by digest, in the anchor order of its chain.
    pub fn claims(&self) -> &[Claim] {
        &self.claims
    }

    /// The tag of each block of its chain with coins, in block order: the public seed the randomness of the block
    /// is derived through ([`CircuitCoins`](crate::layouts::CircuitCoins)).
    pub fn tags(&self) -> &[PublicSeed] {
        &self.tags
    }

    /// The bytes only the proof system reads.
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }
}

/// A proof about a chain: of a computation on public and committed values, or of one under a secret key.
///
/// A stream holds a format marker, the kind (`0` for a circuit proof, `1` for an encryption proof), the system's
/// wire tag, the chain digest, the payload's byte count and bytes, the claim count and each claim's anchor digest,
/// then the tag count and each tag, integers little-endian. These are the bytes a ciphertext stores as its
/// statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Proof {
    /// The chain has no secret key.
    Circuit(CircuitProof),
    /// The chain has a secret key.
    Encryption(CircuitProof),
}

impl Default for Proof {
    fn default() -> Self {
        Self::Circuit(CircuitProof::default())
    }
}

impl Proof {
    /// Marker opening a serialized proof, which changes with the format.
    const FORMAT_MARKER: u32 = u32::from_le_bytes(*b"VHP2");

    /// The kind of statement the proof claims to establish.
    pub fn kind(&self) -> ProofKind {
        match self {
            Self::Circuit(_) => ProofKind::Circuit,
            Self::Encryption(_) => ProofKind::Encryption,
        }
    }

    /// The proof of the chain, of either kind.
    pub fn proof(&self) -> &CircuitProof {
        match self {
            Self::Circuit(proof) | Self::Encryption(proof) => proof,
        }
    }

    /// The anchors the proof is relative to, by digest: none for a chain without anchor.
    pub fn claims(&self) -> &[Claim] {
        self.proof().claims()
    }

    /// The tag of each block of its chain with coins, in block order: none for a chain without coins.
    pub fn tags(&self) -> &[PublicSeed] {
        self.proof().tags()
    }

    /// Reads a proof incrementally, without reserving from an untrusted count.
    /// Capacity can exceed the number of bytes read.
    ///
    /// # Errors
    ///
    /// `InvalidData` for an overflowing record count, another format marker or an unknown kind, `UnexpectedEof` for a
    /// truncated stream.
    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self> {
        if reader.read_u32::<LittleEndian>()? != Self::FORMAT_MARKER {
            return Err(Error::new(ErrorKind::InvalidData, "the stream is not a serialized proof"));
        }
        let kind: u8 = reader.read_u8()?;
        if kind > 1 {
            return Err(Error::new(ErrorKind::InvalidData, "the serialized proof has an unknown kind"));
        }
        let system: u32 = reader.read_u32::<LittleEndian>()?;
        let circuit: Digest = read_digest(reader)?;
        let payload = read_payload(reader, "the serialized proof is truncated")?;
        let claims = read_records(reader, |bytes| Ok(Claim { anchor: Digest(bytes) }))?;
        let tags = read_records(reader, |bytes: [u8; 32]| Ok(PublicSeed::from(bytes)))?;
        let proof = CircuitProof::new(system, circuit, claims, tags, payload);
        Ok(match kind {
            0 => Self::Circuit(proof),
            _ => Self::Encryption(proof),
        })
    }
}

impl WriterTo for Proof {
    fn write_to<W: Write>(&self, writer: &mut W) -> Result<()> {
        let proof: &CircuitProof = self.proof();
        writer.write_u32::<LittleEndian>(Self::FORMAT_MARKER)?;
        writer.write_u8(match self {
            Self::Circuit(_) => 0,
            Self::Encryption(_) => 1,
        })?;
        writer.write_u32::<LittleEndian>(proof.system)?;
        writer.write_all(proof.circuit.as_bytes())?;
        writer.write_u64::<LittleEndian>(proof.payload.len() as u64)?;
        writer.write_all(&proof.payload)?;
        writer.write_u64::<LittleEndian>(proof.claims.len() as u64)?;
        for claim in &proof.claims {
            writer.write_all(claim.anchor.as_bytes())?;
        }
        writer.write_u64::<LittleEndian>(proof.tags.len() as u64)?;
        for tag in &proof.tags {
            writer.write_all(tag.as_bytes())?;
        }
        Ok(())
    }
}

pub(crate) fn read_digest<R: Read>(reader: &mut R) -> Result<Digest> {
    let mut digest = [0u8; 32];
    reader.read_exact(&mut digest)?;
    Ok(Digest(digest))
}

/// Decode one complete record before growing the returned vector. A count alone never allocates.
pub(crate) fn read_records<const N: usize, T>(reader: &mut impl Read, decode: impl Fn([u8; N]) -> Result<T>) -> Result<Vec<T>> {
    let count = reader.read_u64::<LittleEndian>()?;
    count
        .checked_mul(N as u64)
        .ok_or_else(|| Error::new(ErrorKind::InvalidData, "a serialized count overflows"))?;
    let mut records = Vec::new();
    for _ in 0..count {
        let mut bytes = [0; N];
        reader.read_exact(&mut bytes)?;
        records.push(decode(bytes)?);
    }
    Ok(records)
}

pub(crate) fn read_payload(reader: &mut impl Read, truncated: &'static str) -> Result<Vec<u8>> {
    let len = reader.read_u64::<LittleEndian>()?;
    let mut bytes: Vec<u8> = Vec::new();
    reader.by_ref().take(len).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != len {
        return Err(Error::new(ErrorKind::UnexpectedEof, truncated));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    fn proofs() -> [Proof; 4] {
        let claims = vec![Claim { anchor: Digest([5; 32]) }, Claim { anchor: Digest([6; 32]) }];
        let proof = |claims: &[Claim], tags: &[[u8; 32]]| {
            let tags: Vec<PublicSeed> = tags.iter().copied().map(PublicSeed::from).collect();
            CircuitProof::new(7, Digest([3; 32]), claims.to_vec(), tags, b"payload".to_vec())
        };
        [
            Proof::Circuit(proof(&[], &[])),
            Proof::Circuit(proof(&claims[..1], &[])),
            Proof::Encryption(proof(&claims, &[])),
            Proof::Encryption(proof(&claims, &[[8; 32], [9; 32]])),
        ]
    }

    #[test]
    fn test_a_proof_round_trips() {
        for proof in proofs() {
            let mut stream = Vec::new();
            proof.write_to(&mut stream).unwrap();
            let mut reader = stream.as_slice();
            assert_eq!(Proof::read_from(&mut reader).unwrap(), proof);
            assert!(reader.is_empty());
        }
    }

    #[test]
    fn test_metadata_checks_the_count_and_decodes_only_complete_records() {
        let mut stream = u64::MAX.to_le_bytes().to_vec();
        stream.extend([5; 32]);
        let mut reader = stream.as_slice();
        assert_eq!(
            read_records(&mut reader, |item: [u8; 32]| Ok(item)).unwrap_err().kind(),
            ErrorKind::InvalidData
        );
        assert_eq!(reader.len(), 32);

        // A very large but representable count with only one full record.
        stream[..8].copy_from_slice(&(u64::MAX / 32).to_le_bytes());
        stream.extend([7; 31]);
        let decoded = Cell::new(0);
        let result = read_records(&mut stream.as_slice(), |item: [u8; 32]| {
            assert_eq!(item, [5; 32]);
            decoded.set(decoded.get() + 1);
            Ok(item)
        });
        assert_eq!(decoded.get(), 1);
        assert_eq!(result.unwrap_err().kind(), ErrorKind::UnexpectedEof);
    }

    #[test]
    fn test_a_reader_refuses_a_bad_stream_without_panicking() {
        for proof in proofs() {
            let mut stream = Vec::new();
            proof.write_to(&mut stream).unwrap();
            for len in 0..stream.len() {
                assert!(Proof::read_from(&mut &stream[..len]).is_err());
            }
            let mut other = stream.clone();
            other[0] ^= 1;
            assert_eq!(
                Proof::read_from(&mut other.as_slice()).unwrap_err().kind(),
                ErrorKind::InvalidData
            );
            let mut other = stream.clone();
            other[4] = 2;
            assert_eq!(
                Proof::read_from(&mut other.as_slice()).unwrap_err().kind(),
                ErrorKind::InvalidData
            );
            // A count past the stream fails on the bytes present.
            let mut other = stream[..41].to_vec();
            other.extend(u64::MAX.to_le_bytes());
            other.extend(b"short");
            assert_eq!(
                Proof::read_from(&mut other.as_slice()).unwrap_err().kind(),
                ErrorKind::UnexpectedEof
            );
        }
    }
}
