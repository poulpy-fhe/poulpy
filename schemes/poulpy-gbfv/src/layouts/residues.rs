//! Slot values in backend storage, in a fixed format.
//!
//! A residue modulo `q` is `limbs` little-endian 64-bit words,
//! `limbs = ceil(bits(q) / 64)`, so `q` may have any size. The layout carries only its
//! shape and opaque backend storage, so a device backend can keep the values in device
//! memory, and the format is what the transfer hooks move byte for byte.

use std::fmt;

use dashu_int::{IBig, UBig, ops::BitTest};
use poulpy_hal::layouts::{Backend, Data, HostDataRef, ScratchArena};

/// Bytes of one 64-bit word of a residue.
const WORD_BYTES: usize = 8;

/// Number of 64-bit words of a residue modulo `q`.
pub fn residue_limbs(q: &UBig) -> usize {
    q.bit_len().div_ceil(u64::BITS as usize)
}

/// Reads residue `index` of `bytes`, residues of `limbs` words each.
pub fn read_residue(bytes: &[u8], index: usize, limbs: usize) -> UBig {
    let width: usize = limbs * WORD_BYTES;
    UBig::from_le_bytes(&bytes[index * width..(index + 1) * width])
}

/// Writes `value`, of at most `limbs` words, as residue `index` of `bytes`.
pub fn write_residue(bytes: &mut [u8], index: usize, limbs: usize, value: &UBig) {
    let width: usize = limbs * WORD_BYTES;
    let residue: &mut [u8] = &mut bytes[index * width..(index + 1) * width];
    let le: Box<[u8]> = value.to_le_bytes();
    residue[..le.len()].copy_from_slice(&le);
    residue[le.len()..].fill(0);
}

/// `x mod m` in `[0, m)`.
pub fn reduce(x: &IBig, m: &UBig) -> UBig {
    let m: IBig = IBig::from(m.clone());
    UBig::try_from(((x % &m) + &m) % &m).expect("a reduced residue is non-negative")
}

/// Shape shared by owned and borrowed residues.
pub trait GBFVResiduesInfos {
    /// Number of residues.
    fn n(&self) -> usize;

    /// Number of 64-bit words per residue.
    fn limbs(&self) -> usize;
}

/// `n` slot values modulo `q` in backend storage, `limbs` little-endian 64-bit words each.
///
/// Carved from a [`ScratchArena`] with [`ScratchArenaTakeGBFVResidues`], and arbitrary
/// until written.
#[repr(C)]
pub struct GBFVResidues<D: Data> {
    /// Opaque host- or device-resident bytes.
    pub data: D,
    n: usize,
    limbs: usize,
}

impl<D: Data> GBFVResidues<D> {
    pub(crate) fn from_data(data: D, n: usize, limbs: usize) -> Self {
        Self { data, n, limbs }
    }

    /// Bytes of `n` residues of `limbs` words.
    pub fn bytes_of(n: usize, limbs: usize) -> usize {
        n.checked_mul(limbs)
            .and_then(|words| words.checked_mul(WORD_BYTES))
            .expect("gbfv residues: size overflows usize")
    }
}

impl<D: Data> GBFVResiduesInfos for GBFVResidues<D> {
    fn n(&self) -> usize {
        self.n
    }

    fn limbs(&self) -> usize {
        self.limbs
    }
}

impl<D: Data> fmt::Debug for GBFVResidues<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVResidues")
            .field("n", &self.n)
            .field("limbs", &self.limbs)
            .finish()
    }
}

impl<D: HostDataRef> PartialEq for GBFVResidues<D> {
    fn eq(&self, other: &Self) -> bool {
        self.n == other.n && self.limbs == other.limbs && self.data.as_ref() == other.data.as_ref()
    }
}

impl<D: HostDataRef> Eq for GBFVResidues<D> {}

pub type GBFVResiduesBackendRef<'a, BE> = GBFVResidues<<BE as Backend>::BufRef<'a>>;
pub type GBFVResiduesBackendMut<'a, BE> = GBFVResidues<<BE as Backend>::BufMut<'a>>;

/// Mutable residues carved from a backend scratch arena.
pub struct GBFVResiduesViewMut<'a, BE: Backend + 'a> {
    inner: GBFVResiduesBackendMut<'a, BE>,
}

impl<'a, BE: Backend + 'a> GBFVResiduesViewMut<'a, BE> {
    pub fn into_inner(self) -> GBFVResiduesBackendMut<'a, BE> {
        self.inner
    }
}

impl<BE: Backend> GBFVResiduesInfos for GBFVResiduesViewMut<'_, BE> {
    fn n(&self) -> usize {
        self.inner.n
    }

    fn limbs(&self) -> usize {
        self.inner.limbs
    }
}

/// Converts residues to a shared backend-native view.
pub trait GBFVResiduesToBackendRef<BE: Backend>: GBFVResiduesInfos {
    fn to_backend_ref(&self) -> GBFVResiduesBackendRef<'_, BE>;
}

/// Converts residues to a mutable backend-native view.
pub trait GBFVResiduesToBackendMut<BE: Backend>: GBFVResiduesToBackendRef<BE> {
    fn to_backend_mut(&mut self) -> GBFVResiduesBackendMut<'_, BE>;
}

impl<BE: Backend> GBFVResiduesToBackendRef<BE> for GBFVResiduesViewMut<'_, BE> {
    fn to_backend_ref(&self) -> GBFVResiduesBackendRef<'_, BE> {
        GBFVResidues::from_data(BE::view_ref_mut(&self.inner.data), self.inner.n, self.inner.limbs)
    }
}

impl<BE: Backend> GBFVResiduesToBackendMut<BE> for GBFVResiduesViewMut<'_, BE> {
    fn to_backend_mut(&mut self) -> GBFVResiduesBackendMut<'_, BE> {
        GBFVResidues::from_data(BE::view_mut_ref(&mut self.inner.data), self.inner.n, self.inner.limbs)
    }
}

/// Carves [`GBFVResidues`] workspaces from a [`ScratchArena`].
pub trait ScratchArenaTakeGBFVResidues<'a, BE: Backend>: Sized {
    /// Carves `n` residues of `limbs` words.
    fn take_gbfv_residues_scratch(self, n: usize, limbs: usize) -> (GBFVResiduesViewMut<'a, BE>, Self)
    where
        BE: 'a;
}

impl<'a, BE: Backend + 'a> ScratchArenaTakeGBFVResidues<'a, BE> for ScratchArena<'a, BE> {
    fn take_gbfv_residues_scratch(self, n: usize, limbs: usize) -> (GBFVResiduesViewMut<'a, BE>, Self) {
        let (data, scratch) = self.take_region(GBFVResidues::<BE::BufMut<'a>>::bytes_of(n, limbs));
        (
            GBFVResiduesViewMut {
                inner: GBFVResidues::from_data(data, n, limbs),
            },
            scratch,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limbs_cover_the_modulus() {
        assert_eq!(residue_limbs(&UBig::from(65537u32)), 1);
        assert_eq!(residue_limbs(&((UBig::ONE << 64) - UBig::ONE)), 1);
        assert_eq!(residue_limbs(&(UBig::ONE << 64)), 2);
        assert_eq!(residue_limbs(&(UBig::ONE << 186)), 3);
    }

    #[test]
    fn residues_round_trip_at_full_width() {
        let limbs: usize = 3;
        let top: UBig = (UBig::ONE << 192) - UBig::ONE;
        let mut bytes: Vec<u8> = vec![0xA5; GBFVResidues::<Vec<u8>>::bytes_of(3, limbs)];
        write_residue(&mut bytes, 0, limbs, &UBig::ONE);
        write_residue(&mut bytes, 1, limbs, &top);
        write_residue(&mut bytes, 2, limbs, &UBig::ZERO);
        assert_eq!(read_residue(&bytes, 0, limbs), UBig::ONE);
        assert_eq!(read_residue(&bytes, 1, limbs), top);
        assert_eq!(read_residue(&bytes, 2, limbs), UBig::ZERO);
    }

    #[test]
    fn residues_are_little_endian() {
        let mut bytes: Vec<u8> = vec![0; 16];
        write_residue(&mut bytes, 0, 2, &((UBig::ONE << 64) + UBig::from(2u8)));
        assert_eq!(bytes[..8], 2u64.to_le_bytes());
        assert_eq!(bytes[8..], 1u64.to_le_bytes());
    }

    #[test]
    fn a_write_leaves_its_neighbours_alone() {
        let mut bytes: Vec<u8> = vec![0xA5; 24];
        write_residue(&mut bytes, 1, 1, &UBig::from(7u8));
        assert!(bytes[..8].iter().chain(&bytes[16..]).all(|b| *b == 0xA5));
    }

    #[test]
    fn reduction_is_euclidean() {
        let m: UBig = UBig::from(7u8);
        assert_eq!(reduce(&IBig::from(10), &m), UBig::from(3u8));
        assert_eq!(reduce(&IBig::from(-1), &m), UBig::from(6u8));
        assert_eq!(reduce(&IBig::from(-7), &m), UBig::ZERO);
    }

    #[test]
    #[should_panic(expected = "gbfv residues: size overflows usize")]
    fn byte_count_rejects_overflow() {
        GBFVResidues::<Vec<u8>>::bytes_of(usize::MAX, 2);
    }
}
