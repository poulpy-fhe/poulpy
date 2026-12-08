//! The wire format of a Galois map of keys, shared by the key composites of the scheme crates: a count (`u64`), then
//! the `(Galois element, key)` pairs (`i64`, key) in ascending order of the element. These functions are public for
//! those crates and carry no stability promise.

use std::{
    collections::HashMap,
    io::{self, Read, Write},
};

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use poulpy_hal::layouts::{Data, HostDataMut, ReaderFrom, Ring, WriterTo, ZnxWord};

use crate::layouts::GLWEAutomorphismKey;

/// Writes `keys` as a Galois map: its count, then its pairs in ascending order of the element.
#[doc(hidden)]
pub fn write_galois_map<K: WriterTo, Wr: Write>(keys: &HashMap<i64, K>, writer: &mut Wr) -> io::Result<()> {
    writer.write_u64::<LittleEndian>(keys.len() as u64)?;
    let mut elements: Vec<i64> = keys.keys().copied().collect();
    elements.sort_unstable();
    for element in elements {
        writer.write_i64::<LittleEndian>(element)?;
        keys[&element].write_to(writer)?;
    }
    Ok(())
}

/// Reads the format of [`write_galois_map`] into `keys`, walking its entries in ascending order of the element, each
/// read once. A stream of another count, or whose elements are not those of `keys`, is
/// [`std::io::ErrorKind::InvalidData`] before the key of the first that differs, the entries before it read.
#[doc(hidden)]
pub fn read_galois_map<K: ReaderFrom, R: Read>(keys: &mut HashMap<i64, K>, reader: &mut R) -> io::Result<()> {
    read_entries(keys, reader, |key, _, reader| key.read_from(reader))
}

/// Refuses with [`std::io::ErrorKind::InvalidInput`] an automorphism key whose Galois element differs from its
/// entry's: a composite calls it before its first byte, then writes the map with [`write_galois_map`].
#[doc(hidden)]
pub fn check_automorphism_key_map<D: Data, W: ZnxWord, Rg: Ring>(
    keys: &HashMap<i64, GLWEAutomorphismKey<D, W, Rg>>,
) -> io::Result<()> {
    if keys.iter().any(|(&element, key)| key.p() != element) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "an automorphism key's Galois element differs from its entry's",
        ));
    }
    Ok(())
}

/// [`read_galois_map`] for automorphism keys, which also refuses with [`std::io::ErrorKind::InvalidData`] a key whose
/// own Galois element differs from its entry's, before reading that key.
#[doc(hidden)]
pub fn read_automorphism_key_map<D: HostDataMut, W: ZnxWord, Rg: Ring, R: Read>(
    keys: &mut HashMap<i64, GLWEAutomorphismKey<D, W, Rg>>,
    reader: &mut R,
) -> io::Result<()> {
    read_entries(keys, reader, |key, element, reader| {
        let p = reader.read_i64::<LittleEndian>()?;
        if p != element {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "an automorphism key's Galois element differs from its entry's",
            ));
        }
        // The key's own stream opens with the element just read.
        key.read_from(&mut p.to_le_bytes().as_slice().chain(reader))
    })
}

fn read_entries<K, R: Read>(
    keys: &mut HashMap<i64, K>,
    reader: &mut R,
    read_key: impl Fn(&mut K, i64, &mut R) -> io::Result<()>,
) -> io::Result<()> {
    if reader.read_u64::<LittleEndian>()? != keys.len() as u64 {
        return Err(other_elements());
    }
    let mut entries: Vec<(i64, &mut K)> = keys.iter_mut().map(|(&element, key)| (element, key)).collect();
    entries.sort_unstable_by_key(|&(element, _)| element);
    for (element, key) in entries {
        if reader.read_i64::<LittleEndian>()? != element {
            return Err(other_elements());
        }
        read_key(key, element, reader)?;
    }
    Ok(())
}

fn other_elements() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "the serialized Galois map holds other elements than its receiver's",
    )
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        io::{self, ErrorKind, Read, Write},
    };

    use poulpy_hal::layouts::{Backend, HostBytesBackend, Module, ReaderFrom, Standard, WriterTo};

    use super::{check_automorphism_key_map, read_automorphism_key_map, read_galois_map, write_galois_map};
    use crate::layouts::{
        Base2K, Degree, Dnum, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, Rank, SetGaloisElement,
        TorusPrecision,
    };

    /// A key of one byte.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Key(u8);

    impl WriterTo for Key {
        fn write_to<Wr: Write>(&self, writer: &mut Wr) -> io::Result<()> {
            writer.write_all(&[self.0])
        }
    }

    impl ReaderFrom for Key {
        fn read_from<R: Read>(&mut self, reader: &mut R) -> io::Result<()> {
            reader.read_exact(std::slice::from_mut(&mut self.0))
        }
    }

    const ELEMENTS: [i64; 3] = [-3, 5, 9];

    fn keys(fill: impl Fn(usize) -> u8) -> HashMap<i64, Key> {
        ELEMENTS
            .iter()
            .enumerate()
            .map(|(i, &element)| (element, Key(fill(i))))
            .collect()
    }

    fn read(receiver: &mut HashMap<i64, Key>, mut stream: &[u8]) -> io::Result<usize> {
        read_galois_map(receiver, &mut stream)?;
        Ok(stream.len())
    }

    /// The stream of [`write_galois_map`] for the keys `1, 2, 3` under [`ELEMENTS`], with its element at `position`
    /// replaced by `element`.
    fn stream_with(position: usize, element: i64) -> Vec<u8> {
        let mut stream = Vec::new();
        write_galois_map(&keys(|i| i as u8 + 1), &mut stream).unwrap();
        stream[8 + 9 * position..][..8].copy_from_slice(&element.to_le_bytes());
        stream
    }

    #[test]
    fn galois_map_round_trips_in_ascending_order() {
        let written = keys(|i| i as u8 + 1);
        let mut stream = Vec::new();
        write_galois_map(&written, &mut stream).unwrap();
        let mut want = 3u64.to_le_bytes().to_vec();
        for (i, element) in ELEMENTS.iter().enumerate() {
            want.extend(element.to_le_bytes());
            want.push(i as u8 + 1);
        }
        assert!(stream == want, "a map is its count, then its pairs in ascending order");

        let mut receiver = keys(|_| 0);
        assert_eq!(read(&mut receiver, &stream).unwrap(), 0);
        assert_eq!(receiver, written);
    }

    #[test]
    fn galois_map_refuses_another_count() {
        let mut stream = stream_with(0, ELEMENTS[0]);
        stream[..8].copy_from_slice(&2u64.to_le_bytes());
        let mut receiver = keys(|_| 0);
        assert_eq!(read(&mut receiver, &stream).unwrap_err().kind(), ErrorKind::InvalidData);
        assert_eq!(receiver, keys(|_| 0));
    }

    /// At every position: an element the receiver lacks, and one it holds at another position, which read by lookup
    /// would fill one entry twice and leave another unread.
    #[test]
    fn galois_map_refuses_other_elements_before_their_key() {
        for position in 0..ELEMENTS.len() {
            for element in [7, ELEMENTS[(position + 1) % ELEMENTS.len()]] {
                let mut receiver = keys(|_| 0);
                let err = read(&mut receiver, &stream_with(position, element)).unwrap_err();
                assert_eq!(err.kind(), ErrorKind::InvalidData, "position {position}, element {element}");
                let read_before = keys(|i| if i < position { i as u8 + 1 } else { 0 });
                assert_eq!(receiver, read_before, "position {position}, element {element}");
            }
        }
    }

    type HostKey = GLWEAutomorphismKey<<HostBytesBackend as Backend>::OwnedBuf, <HostBytesBackend as Backend>::ZnxWord>;

    fn automorphism_keys() -> HashMap<i64, HostKey> {
        let module = Module::<HostBytesBackend>::new(8);
        let layout = GLWEAutomorphismKeyLayout {
            n: Degree(8),
            base2k: Base2K(12),
            dnum: Dnum(1),
            k_aux: TorusPrecision(12),
            rank: Rank(1),
            k_digit: TorusPrecision(12),
        };
        ELEMENTS
            .iter()
            .map(|&element| {
                let mut key = module.glwe_automorphism_key_alloc_from_infos::<_, Standard>(&layout);
                key.set_p(element);
                (element, key)
            })
            .collect()
    }

    /// At every position, a key under the Galois element of the next: the writer refuses it before its first byte,
    /// and the reader, the key's own element altered in the stream, before reading that key.
    #[test]
    fn automorphism_key_map_refuses_a_key_under_another_element() {
        let written = automorphism_keys();
        check_automorphism_key_map(&written).unwrap();
        let mut stream = Vec::new();
        write_galois_map(&written, &mut stream).unwrap();
        let mut receiver = automorphism_keys();
        receiver.values_mut().for_each(|key| key.set_p(1));
        read_automorphism_key_map(&mut receiver, &mut stream.as_slice()).unwrap();
        for &element in &ELEMENTS {
            assert_eq!(receiver[&element].p(), element);
        }

        // Each entry is its element, then the key's own stream, which opens with the key's element.
        let entry_bytes = (stream.len() - 8) / ELEMENTS.len();
        for position in 0..ELEMENTS.len() {
            let (element, other) = (ELEMENTS[position], ELEMENTS[(position + 1) % ELEMENTS.len()]);
            let mut misfiled = automorphism_keys();
            misfiled.get_mut(&element).unwrap().set_p(other);
            let err = check_automorphism_key_map(&misfiled).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidInput, "position {position}");

            let mut altered = stream.clone();
            altered[16 + entry_bytes * position..][..8].copy_from_slice(&other.to_le_bytes());
            let mut receiver = automorphism_keys();
            receiver.values_mut().for_each(|key| key.set_p(1));
            let err = read_automorphism_key_map(&mut receiver, &mut altered.as_slice()).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidData, "position {position}");
            for (i, &e) in ELEMENTS.iter().enumerate() {
                let want = if i < position { e } else { 1 };
                assert_eq!(receiver[&e].p(), want, "position {position}, entry {e}");
            }
        }
    }
}
