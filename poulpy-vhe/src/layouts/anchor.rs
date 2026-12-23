use std::{
    fmt,
    io::{Error, ErrorKind, Read, Result, Write},
};

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use poulpy_hal::{
    layouts::{ReaderFrom, TransferInto, WriterTo},
    sampling::Distribution,
};

use crate::{
    layouts::{
        CircuitValueLayout, Digest, ProverBackend, Wipe,
        proof::{read_digest, read_payload, read_records},
        validation::validate_anchor_law,
    },
    oep::VHEOpeningTransferImpl,
};

/// What an [`Anchor`] states of each column it commits to.
///
/// A secret key is of a [`Distribution`]:
///
/// - `TernaryFixed(h)`: coefficients in `{-1, 0, 1}`, exactly `h` of them non-zero;
/// - `TernaryProb(p)`: coefficients in `{-1, 0, 1}`;
/// - `BinaryFixed(h)`: coefficients in `{0, 1}`, exactly `h` of them one;
/// - `BinaryProb(p)`: coefficients in `{0, 1}`;
/// - `BinaryBlock(b)`: coefficients in `{0, 1}`, at most one of them one in each block of `b` consecutive
///   coefficients;
/// - `ZERO`: every coefficient zero.
///
/// A `Prob` law records the probability and proves support only. A verified anchor requires a valid law.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnchorLaw {
    /// A column of a secret key: one limb in the support of the distribution, at its Hamming weight when the
    /// distribution fixes one.
    Secret(Distribution),
    /// A column of an evaluation key or of a constant: canonical at its layout, every limb in
    /// `[-2^(base2k - 1), 2^(base2k - 1))`.
    Canonical,
}

impl AnchorLaw {
    /// Writes the law: a tag, zero for a secret and one for canonical columns, then the distribution of a secret in
    /// its nine-byte form.
    fn write_to<W: Write>(&self, writer: &mut W) -> Result<()> {
        match self {
            Self::Secret(dist) => {
                writer.write_u8(0)?;
                dist.write_to(writer)
            }
            Self::Canonical => writer.write_u8(1),
        }
    }

    fn read_from<R: Read>(reader: &mut R) -> Result<Self> {
        match reader.read_u8()? {
            0 => Ok(Self::Secret(Distribution::read_from(reader)?)),
            1 => Ok(Self::Canonical),
            _ => Err(Error::new(ErrorKind::InvalidData, "the serialized anchor has an unknown law")),
        }
    }
}

/// A public, binding commitment of one proof system to columns, with what it states of each: its [`AnchorLaw`].
///
/// An anchor is to a secret key, each column one limb of one [`Distribution`], or to an evaluation key or a
/// constant, each column canonical. Every statement about those columns names the anchor by its digest. A verifier
/// trusts an anchor it obtained and checked itself, never one a proof came with. The exception is a secret the
/// computation samples: its anchor comes with the proof, which is then about some secret of the law the verifier checks.
///
/// An anchor outlives a proof. A key is committed once, and every later proof about it names the
/// same anchor. A law states what the columns are. Their disclosure is given by
/// [`ProverBackend::ANCHOR_DISCLOSURE`]. A zero-knowledge proof can still name an anchor with
/// a deterministic public hash, which links fresh commitments and allows testing guesses.
///
/// An anchor to an evaluation key or to a constant stands for columns the verifier does not
/// hold, such as the weights of a model. Choose a system whose disclosure suits those columns.
///
/// The commitment itself is the proof system's, held in a payload only that system reads. The type fixes what does
/// not vary from one system to the next, the header and the stream, so that code above the proof layer is written
/// once for every [`ProverBackend`](crate::layouts::ProverBackend), as arithmetic is for every backend of a
/// `Module`.
///
/// A stream holds a format marker, the system's wire tag, the digest, the law, a tag then the distribution of a
/// secret in its nine-byte form, the column count and each column's `n`, `base2k` and `size`, then the payload's
/// byte count and bytes, integers little-endian. Its `Debug` prints the length of the payload, not its bytes.
#[derive(Clone, PartialEq, Eq)]
pub struct Anchor {
    /// Wire tag of the proof system that made the anchor, its `ProverBackend::WIRE_TAG`: a handle of another
    /// system refuses the anchor.
    system: u32,
    /// The name of the anchor ([`Anchor::digest`]).
    digest: Digest,
    /// What the anchor states of each committed column.
    law: AnchorLaw,
    /// Layouts of the committed columns, in column order: the layouts of the operand the anchor stands for.
    layouts: Vec<CircuitValueLayout>,
    /// The commitment itself, with what shows its columns are of `law`, in bytes only the proof system reads.
    payload: Vec<u8>,
}

impl Anchor {
    /// Marker opening a serialized anchor, which changes with the format.
    const FORMAT_MARKER: u32 = u32::from_le_bytes(*b"VHA1");

    /// An anchor of the system of wire tag `system` to columns of `layouts`, each of `law`.
    pub fn new(system: u32, digest: Digest, law: AnchorLaw, layouts: Vec<CircuitValueLayout>, payload: Vec<u8>) -> Self {
        Self {
            system,
            digest,
            law,
            layouts,
            payload,
        }
    }

    /// Wire tag of the proof system that made the anchor.
    pub fn system(&self) -> u32 {
        self.system
    }

    /// The name of the anchor, which its proof system computes from the other fields: the claims of a proof and the
    /// transcript of its system name the anchor by it. An anchor whose digest is not the one its system computes is
    /// refused by [`vhe_anchor_verify`](crate::api::VHEAnchorVerify::vhe_anchor_verify).
    pub fn digest(&self) -> &Digest {
        &self.digest
    }

    /// What the anchor states of each committed column.
    pub fn law(&self) -> AnchorLaw {
        self.law
    }

    /// Layouts of the committed columns, in column order.
    pub fn layouts(&self) -> &[CircuitValueLayout] {
        &self.layouts
    }

    /// The bytes only the proof system reads.
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }
}

impl fmt::Debug for Anchor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Anchor")
            .field("system", &self.system)
            .field("digest", &self.digest)
            .field("law", &self.law)
            .field("layouts", &self.layouts)
            .field("payload_len", &self.payload.len())
            .finish()
    }
}

impl ReaderFrom for Anchor {
    /// Reads an anchor incrementally, and overwrites `self` only once the whole anchor is read. Capacity can exceed
    /// the number of bytes read.
    ///
    /// # Errors
    ///
    /// `InvalidData` for another format marker, an invalid law or layout, an empty list of columns,
    /// a dimension past `usize` or an overflowing record count. The header is checked before reading
    /// the payload. A truncated stream returns `UnexpectedEof`. `self` is then unchanged.
    fn read_from<R: Read>(&mut self, reader: &mut R) -> Result<()> {
        if reader.read_u32::<LittleEndian>()? != Self::FORMAT_MARKER {
            return Err(Error::new(ErrorKind::InvalidData, "the stream is not a serialized anchor"));
        }
        let system: u32 = reader.read_u32::<LittleEndian>()?;
        let digest: Digest = read_digest(reader)?;
        let law: AnchorLaw = AnchorLaw::read_from(reader)?;
        let dimension = |bytes: &[u8]| -> Result<usize> {
            usize::try_from(u64::from_le_bytes(bytes.try_into().expect("chunks of 8 bytes")))
                .map_err(|_| Error::new(ErrorKind::InvalidData, "a serialized dimension exceeds usize"))
        };
        let layouts = read_records(reader, |layout: [u8; 24]| {
            Ok(CircuitValueLayout {
                n: dimension(&layout[..8])?,
                base2k: dimension(&layout[8..16])?,
                size: dimension(&layout[16..])?,
            })
        })?;
        validate_anchor_law(law, &layouts).map_err(|message| Error::new(ErrorKind::InvalidData, message))?;
        let payload = read_payload(reader, "the serialized anchor is truncated")?;
        *self = Self::new(system, digest, law, layouts, payload);
        Ok(())
    }
}

/// The anchor a commitment overwrites: to no column, of no distribution.
impl Default for Anchor {
    fn default() -> Self {
        Self::new(
            0,
            Digest::default(),
            AnchorLaw::Secret(Distribution::NONE),
            Vec::new(),
            Vec::new(),
        )
    }
}

impl WriterTo for Anchor {
    /// Returns `InvalidInput` before any write for an invalid law or layout, or an empty list of columns.
    fn write_to<W: Write>(&self, writer: &mut W) -> Result<()> {
        validate_anchor_law(self.law, &self.layouts).map_err(|message| Error::new(ErrorKind::InvalidInput, message))?;
        writer.write_u32::<LittleEndian>(Self::FORMAT_MARKER)?;
        writer.write_u32::<LittleEndian>(self.system)?;
        writer.write_all(self.digest.as_bytes())?;
        self.law.write_to(writer)?;
        writer.write_u64::<LittleEndian>(self.layouts.len() as u64)?;
        for layout in &self.layouts {
            for dimension in [layout.n, layout.base2k, layout.size] {
                writer.write_u64::<LittleEndian>(dimension as u64)?;
            }
        }
        writer.write_u64::<LittleEndian>(self.payload.len() as u64)?;
        writer.write_all(&self.payload)
    }
}

/// What the prover keeps of an [`Anchor`] to prove statements about the columns it commits to.
///
/// It is the private half of the commitment: the columns, in the form and on the device the proof system reads
/// them, any private randomness the proof system needs to open the anchor, and whatever else the
/// proof system would otherwise rebuild at every proof. A session is opened with it and is never fed the columns:
/// once committed to, a key or a secret is the opening's, and the caller keeps no copy of it for the proof system.
/// A proof system that commits and opens within one proof keeps this state inside its prover. Here an anchor
/// outlives a proof, so the state is a value the caller holds between `vhe_commit` and each session it opens.
///
/// It never leaves the prover, so its state is a type of the proof system, [`ProverBackend::Opening`], and an
/// opening of another system does not compile.
///
/// It moves to another implementation of its proof system with [`TransferInto`], where the backend holding it
/// implements [`VHEOpeningTransferImpl`].
///
/// It is secret: it has no `Debug`, does not serialize, and its state is erased with [`Wipe::wipe`] when it is
/// dropped or overwritten.
pub struct Opening<P: ProverBackend> {
    data: P::Opening,
}

impl<P: ProverBackend> Opening<P> {
    /// An opening owning the state `data`, which its backend built.
    pub fn from_data(data: P::Opening) -> Self {
        Self { data }
    }

    /// The backend's state.
    pub fn data(&self) -> &P::Opening {
        &self.data
    }

    /// Erases the previous opening and lends its storage for an in-place commitment or transfer.
    /// Borrow once per write. A subsequent call wipes the state again.
    pub fn data_mut(&mut self) -> &mut P::Opening {
        self.data.wipe();
        &mut self.data
    }
}

/// The opening a commitment overwrites.
impl<P: ProverBackend> Default for Opening<P> {
    fn default() -> Self {
        Self::from_data(P::Opening::default())
    }
}

/// Moves the opening to `Dst`, another implementation of the same proof system: what `dst` held is erased.
impl<P: VHEOpeningTransferImpl<Dst>, Dst: ProverBackend> TransferInto<Opening<Dst>> for Opening<P> {
    fn transfer_into(&self, dst: &mut Opening<Dst>) {
        const {
            assert!(P::WIRE_TAG == Dst::WIRE_TAG, "an opening moves within one proof system");
            assert!(
                P::ROUNDING as u8 == Dst::ROUNDING as u8,
                "opening transfer requires matching rounding"
            );
            assert!(
                P::ANCHOR_DISCLOSURE as u8 == Dst::ANCHOR_DISCLOSURE as u8,
                "opening transfer requires matching disclosure"
            );
            assert!(
                P::ZERO_KNOWLEDGE == Dst::ZERO_KNOWLEDGE,
                "opening transfer requires matching zero knowledge"
            );
        };
        P::vhe_opening_transfer(self, dst)
    }
}

impl<P: ProverBackend> Drop for Opening<P> {
    fn drop(&mut self) {
        self.data.wipe();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::layouts::Rounding;
    use poulpy_hal::layouts::MAX_RING_DEGREE;

    /// Number of states of [`Counting`] erased so far.
    static WIPED: AtomicUsize = AtomicUsize::new(0);

    /// A proof system whose opening counts its erasures.
    struct Counting;

    #[derive(Default)]
    struct CountingOpening;

    impl Wipe for CountingOpening {
        fn wipe(&mut self) {
            WIPED.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl ProverBackend for Counting {
        const WIRE_TAG: u32 = 0;
        const ROUNDING: Rounding = Rounding::Values;
        const ZERO_KNOWLEDGE: bool = false;
        type Params = ();
        type ProverHandle = ();
        type VerifierHandle = ();
        type ProverCircuit = ();
        type VerifierCircuit = ();
        type Opening = CountingOpening;
        type Arena = ();
        type Session = ();
    }

    /// Two implementations of one proof system, on a device or not, whose opening holds a salt.
    struct Salted<const DEVICE: bool>;

    #[derive(Default)]
    struct Salt(u64);

    impl Wipe for Salt {
        fn wipe(&mut self) {
            self.0 = 0;
        }
    }

    impl<const DEVICE: bool> ProverBackend for Salted<DEVICE> {
        const WIRE_TAG: u32 = 1;
        const ROUNDING: Rounding = Rounding::Values;
        const ZERO_KNOWLEDGE: bool = false;
        type Params = ();
        type ProverHandle = ();
        type VerifierHandle = ();
        type ProverCircuit = ();
        type VerifierCircuit = ();
        type Opening = Salt;
        type Arena = ();
        type Session = ();
    }

    unsafe impl VHEOpeningTransferImpl<Salted<false>> for Salted<true> {
        fn vhe_opening_transfer(src: &Opening<Self>, dst: &mut Opening<Salted<false>>) {
            dst.data_mut().0 = src.data().0;
        }
    }

    #[test]
    fn test_opening_transfer_into() {
        let opening: Opening<Salted<true>> = Opening::from_data(Salt(7));
        let mut res: Opening<Salted<false>> = Opening::from_data(Salt(42));
        assert_eq!(res.data_mut().0, 0);
        opening.transfer_into(&mut res);
        assert_eq!(res.data().0, 7);
    }

    #[test]
    fn test_opening_wipe_on_overwrite_and_drop() {
        // A commitment writes through its destination.
        let commit = |res: &mut Opening<Counting>| *res = Opening::from_data(CountingOpening);
        let mut opening: Opening<Counting> = Opening::default();
        assert_eq!(WIPED.load(Ordering::SeqCst), 0);
        commit(&mut opening);
        assert_eq!(WIPED.load(Ordering::SeqCst), 1);
        drop(opening);
        assert_eq!(WIPED.load(Ordering::SeqCst), 2);
    }

    /// The anchor `reader` holds, read into a receiver that holds another, which a refused read leaves as it was.
    fn read_into(reader: &mut &[u8]) -> Result<Anchor> {
        let before = Anchor::new(9, Digest::from([9; 32]), AnchorLaw::Canonical, vec![], b"before".to_vec());
        let mut anchor = before.clone();
        let read = anchor.read_from(reader);
        if read.is_err() {
            assert_eq!(anchor, before);
        }
        read.map(|()| anchor)
    }

    #[test]
    fn test_anchor_invalid_header_refusals() {
        let layout = CircuitValueLayout {
            n: 8,
            base2k: 12,
            size: 1,
        };
        let invalid = |law, layouts| Anchor::new(0, Digest::default(), law, layouts, Vec::new());
        let secret = AnchorLaw::Secret(Distribution::TernaryFixed(5));
        for anchor in [
            Anchor::default(),
            invalid(AnchorLaw::Canonical, vec![]),
            invalid(AnchorLaw::Canonical, vec![CircuitValueLayout { n: 3, ..layout }]),
            invalid(
                AnchorLaw::Canonical,
                vec![CircuitValueLayout {
                    n: 2 * MAX_RING_DEGREE as usize,
                    ..layout
                }],
            ),
            invalid(AnchorLaw::Canonical, vec![CircuitValueLayout { base2k: 0, ..layout }]),
            invalid(AnchorLaw::Canonical, vec![CircuitValueLayout { base2k: 63, ..layout }]),
            invalid(AnchorLaw::Canonical, vec![CircuitValueLayout { size: 0, ..layout }]),
            invalid(secret, vec![layout, CircuitValueLayout { size: 3, ..layout }]),
            invalid(secret, vec![layout, CircuitValueLayout { n: 4, ..layout }]),
            invalid(AnchorLaw::Secret(Distribution::BinaryBlock(0)), vec![layout]),
            invalid(AnchorLaw::Secret(Distribution::BinaryBlock(3)), vec![layout]),
            invalid(AnchorLaw::Secret(Distribution::NONE), vec![layout]),
        ] {
            let mut out = Vec::new();
            assert_eq!(anchor.write_to(&mut out).unwrap_err().kind(), ErrorKind::InvalidInput);
            assert!(out.is_empty());

            // Build the refused header independently. The reader must leave even the payload length unread.
            let mut stream = Anchor::FORMAT_MARKER.to_le_bytes().to_vec();
            stream.extend(anchor.system().to_le_bytes());
            stream.extend(anchor.digest().as_bytes());
            anchor.law().write_to(&mut stream).unwrap();
            stream.extend((anchor.layouts().len() as u64).to_le_bytes());
            for layout in anchor.layouts() {
                for dimension in [layout.n, layout.base2k, layout.size] {
                    stream.extend((dimension as u64).to_le_bytes());
                }
            }
            stream.extend(0u64.to_le_bytes());
            let mut reader = stream.as_slice();
            assert_eq!(read_into(&mut reader).unwrap_err().kind(), ErrorKind::InvalidData);
            assert_eq!(reader, 0u64.to_le_bytes());
        }
    }

    #[test]
    fn test_anchor_read_from_round_trip_and_refusals() {
        let mut layouts = vec![
            CircuitValueLayout {
                n: 8,
                base2k: 12,
                size: 1,
            },
            CircuitValueLayout {
                n: 16,
                base2k: 17,
                size: 1,
            },
        ];
        let secret = AnchorLaw::Secret(Distribution::TernaryFixed(5));
        let anchor = Anchor::new(7, Digest::from([3; 32]), secret, layouts.clone(), b"payload".to_vec());
        let mut stream = Vec::new();
        anchor.write_to(&mut stream).unwrap();
        let mut reader = stream.as_slice();
        assert_eq!(read_into(&mut reader).unwrap(), anchor);
        assert!(reader.is_empty());

        // An anchor to canonical columns is another anchor, and round-trips.
        layouts[1].size = 3;
        let canonical = Anchor::new(7, Digest::from([3; 32]), AnchorLaw::Canonical, layouts, b"payload".to_vec());
        assert_ne!(canonical, anchor);
        let mut other = Vec::new();
        canonical.write_to(&mut other).unwrap();
        assert_eq!(read_into(&mut other.as_slice()).unwrap(), canonical);
        // A secret of a distribution without a wire form does not write.
        for dist in [
            Distribution::ENCAPSULATED("key"),
            Distribution::TernaryProb(f64::NAN),
            Distribution::BinaryProb(1.5),
        ] {
            let lawless = Anchor::new(
                7,
                Digest::default(),
                AnchorLaw::Secret(dist),
                anchor.layouts().to_vec(),
                Vec::new(),
            );
            let mut out = Vec::new();
            assert_eq!(lawless.write_to(&mut out).unwrap_err().kind(), ErrorKind::InvalidInput);
            assert!(out.is_empty());
        }

        for len in 0..stream.len() {
            assert_eq!(read_into(&mut &stream[..len]).unwrap_err().kind(), ErrorKind::UnexpectedEof);
        }
        let mut other = stream.clone();
        other[0] ^= 1;
        assert_eq!(read_into(&mut other.as_slice()).unwrap_err().kind(), ErrorKind::InvalidData);
        // A law, then a distribution, that does not read.
        for at in [40, 41] {
            let mut other = stream.clone();
            other[at] = u8::MAX;
            assert_eq!(read_into(&mut other.as_slice()).unwrap_err().kind(), ErrorKind::InvalidData);
        }
        // A count past the stream fails on the bytes present.
        let mut other = stream[..50].to_vec();
        other.extend(u64::MAX.to_le_bytes());
        assert_eq!(read_into(&mut other.as_slice()).unwrap_err().kind(), ErrorKind::InvalidData);
        let mut other = stream[..50].to_vec();
        other.extend((u64::MAX / 24).to_le_bytes());
        other.extend(b"short");
        assert_eq!(read_into(&mut other.as_slice()).unwrap_err().kind(), ErrorKind::UnexpectedEof);
    }
}
