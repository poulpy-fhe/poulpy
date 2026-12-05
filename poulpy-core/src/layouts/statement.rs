use std::{
    io::{Error, ErrorKind, Read, Result, Write},
    sync::Arc,
};

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use poulpy_hal::layouts::{ReaderFrom, WriterTo};

/// The statement a ciphertext carries about itself, as opaque bytes.
///
/// Core stores it, serializes it with its ciphertext and never reads it: what the bytes state, and how they are
/// checked, belongs to whoever sets them. A ciphertext holds an `Option<Statement>`, `None` for no statement and
/// for an empty one, and clears it wherever it clears its noise estimate, so a statement never outlives a write to
/// the value it was set on.
///
/// A stream holds the byte count as a little-endian `u64`, zero for `None`, then the bytes. The count has no bound of
/// its own: a read holds as many bytes as the stream supplies, so the receiver's buffers do not bound the read of a
/// ciphertext, and a caller reading from an untrusted peer bounds the stream.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Statement(Arc<[u8]>);

impl Statement {
    /// The bytes of the statement.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Whether the statement holds no byte: a ciphertext stores such a statement as `None`.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// `statement` as a ciphertext stores it: `None` for an empty one.
    pub(crate) fn stored(statement: Option<Self>) -> Option<Self> {
        statement.filter(|statement| !statement.is_empty())
    }

    /// Writes the statement of a ciphertext stream, a zero count for `None`.
    pub(crate) fn write_optional<W: Write>(statement: Option<&Self>, writer: &mut W) -> Result<()> {
        match statement {
            Some(statement) => statement.write_to(writer),
            None => writer.write_u64::<LittleEndian>(0),
        }
    }

    /// Reads the statement of a ciphertext stream, `None` for a zero count.
    pub(crate) fn read_optional<R: Read>(reader: &mut R) -> Result<Option<Self>> {
        let mut statement = Self::default();
        statement.read_from(reader)?;
        Ok(Self::stored(Some(statement)))
    }
}

impl From<&[u8]> for Statement {
    fn from(bytes: &[u8]) -> Self {
        Self(bytes.into())
    }
}

impl From<Vec<u8>> for Statement {
    fn from(bytes: Vec<u8>) -> Self {
        Self(bytes.into())
    }
}

impl WriterTo for Statement {
    fn write_to<W: Write>(&self, writer: &mut W) -> Result<()> {
        writer.write_u64::<LittleEndian>(self.0.len() as u64)?;
        writer.write_all(&self.0)
    }
}

impl ReaderFrom for Statement {
    /// Reads a statement, which `self` holds only once every byte is read. The bytes are stored as they arrive, so a
    /// count past the end of the stream is [`ErrorKind::UnexpectedEof`] without an allocation of that count: a read
    /// never holds more than the stream supplies.
    fn read_from<R: Read>(&mut self, reader: &mut R) -> Result<()> {
        let len = reader.read_u64::<LittleEndian>()?;
        let mut bytes = Vec::new();
        reader.by_ref().take(len).read_to_end(&mut bytes)?;
        if bytes.len() as u64 != len {
            return Err(Error::new(ErrorKind::UnexpectedEof, "the serialized statement is truncated"));
        }
        self.0 = bytes.into();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_statement_round_trips_and_a_truncated_one_is_refused() {
        for bytes in [&b""[..], b"statement"] {
            let statement = Statement::from(bytes);
            assert_eq!(statement.as_bytes(), bytes);
            assert_eq!(statement.is_empty(), bytes.is_empty());
            let mut stream = Vec::new();
            statement.write_to(&mut stream).unwrap();
            assert_eq!(stream.len(), 8 + bytes.len());
            let mut back = Statement::from(&b"old"[..]);
            back.read_from(&mut stream.as_slice()).unwrap();
            assert_eq!(back, statement);
        }

        // A count past the stream fails on the bytes present, and leaves the receiver as it was.
        let mut stream = u64::MAX.to_le_bytes().to_vec();
        stream.extend(b"short");
        let mut back = Statement::from(&b"old"[..]);
        assert_eq!(
            back.read_from(&mut stream.as_slice()).unwrap_err().kind(),
            ErrorKind::UnexpectedEof
        );
        assert_eq!(back.as_bytes(), b"old");
    }

    #[test]
    fn an_empty_statement_is_stored_and_read_as_none() {
        assert_eq!(Statement::stored(Some(Statement::default())), None);
        let mut stream = Vec::new();
        Statement::write_optional(None, &mut stream).unwrap();
        assert_eq!(stream, 0u64.to_le_bytes());
        assert_eq!(Statement::read_optional(&mut stream.as_slice()).unwrap(), None);

        let statement = Statement::from(&b"statement"[..]);
        let mut stream = Vec::new();
        Statement::write_optional(Some(&statement), &mut stream).unwrap();
        assert_eq!(Statement::read_optional(&mut stream.as_slice()).unwrap(), Some(statement));
    }
}
