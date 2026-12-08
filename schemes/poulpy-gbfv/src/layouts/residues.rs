//! Slot values in backend storage, in a fixed format.
//!
//! A residue modulo `q` is `limbs` little-endian 64-bit words,
//! `limbs = ceil(bits(q) / 64)`, so `q` may have any size. The layout carries only its
//! shape and opaque backend storage, so a device backend can keep the values in device
//! memory, and the format is what the transfer hooks move byte for byte.

use std::{fmt, ops::Range};

use dashu_int::{UBig, ops::BitTest};
use poulpy_hal::layouts::{Backend, Data, HostDataRef, Module, ScratchArena};

/// Bytes of one 64-bit word of a residue.
const WORD_BYTES: usize = 8;

/// Shape shared by owned and borrowed residues.
pub trait GBFVResiduesInfos {
    /// Number of residues.
    fn n(&self) -> usize;

    /// Number of 64-bit words per residue.
    fn limbs(&self) -> usize;
}

/// The shape of a [`GBFVResidues`]: `n` residues of `limbs` words.
#[derive(PartialEq, Eq, Copy, Clone, Debug)]
pub struct GBFVResiduesLayout {
    pub n: usize,
    pub limbs: usize,
}

impl GBFVResiduesInfos for GBFVResiduesLayout {
    fn n(&self) -> usize {
        self.n
    }

    fn limbs(&self) -> usize {
        self.limbs
    }
}

/// `n` slot values modulo `q` in backend storage, `limbs` little-endian 64-bit words each.
///
/// Allocated by [`GBFVResiduesAlloc`], zero, or carved from a [`ScratchArena`] with
/// [`ScratchArenaTakeGBFVResidues`], arbitrary until written. The associated functions
/// [`Self::read_residue`] and [`Self::write_residue`] read and write the format in host bytes.
#[repr(C)]
pub struct GBFVResidues<D: Data> {
    data: D,
    n: usize,
    limbs: usize,
}

impl<D: Data> GBFVResidues<D> {
    pub(crate) fn from_data(data: D, n: usize, limbs: usize) -> Self {
        Self { data, n, limbs }
    }

    /// The opaque host- or device-resident bytes.
    pub fn data(&self) -> &D {
        &self.data
    }

    /// The opaque host- or device-resident bytes, mutably.
    pub fn data_mut(&mut self) -> &mut D {
        &mut self.data
    }

    /// Bytes of `n` residues of `limbs` words: the size of the format, which
    /// [`GBFVResiduesBytesOf`] reports on a module.
    ///
    /// # Panics
    ///
    /// When the size overflows `usize`.
    pub fn bytes_of(n: usize, limbs: usize) -> usize {
        n.checked_mul(limbs)
            .and_then(|words| words.checked_mul(WORD_BYTES))
            .expect("gbfv residues: size overflows usize")
    }

    /// Number of 64-bit words of a residue modulo `q`.
    pub fn residue_limbs(q: &UBig) -> usize {
        q.bit_len().div_ceil(u64::BITS as usize)
    }

    /// Reads residue `index` of `bytes`, residues of `limbs` words each.
    ///
    /// # Panics
    ///
    /// When the residue lies past the end of `bytes` or its offset overflows `usize`.
    pub fn read_residue(bytes: &[u8], index: usize, limbs: usize) -> UBig {
        UBig::from_le_bytes(&bytes[Self::residue_bytes(index, limbs)])
    }

    /// Writes `value`, of at most `limbs` words, as residue `index` of `bytes`.
    ///
    /// # Panics
    ///
    /// When the residue lies past the end of `bytes`, its offset overflows `usize` or `value`
    /// is wider than `limbs` words.
    pub fn write_residue(bytes: &mut [u8], index: usize, limbs: usize, value: &UBig) {
        let residue: &mut [u8] = &mut bytes[Self::residue_bytes(index, limbs)];
        let le: Box<[u8]> = value.to_le_bytes();
        residue[..le.len()].copy_from_slice(&le);
        residue[le.len()..].fill(0);
    }

    /// The byte range of residue `index`, residues of `limbs` words each.
    fn residue_bytes(index: usize, limbs: usize) -> Range<usize> {
        let overflow = "gbfv residues: offset overflows usize";
        let width: usize = limbs.checked_mul(WORD_BYTES).expect(overflow);
        let start: usize = index.checked_mul(width).expect(overflow);
        start..start.checked_add(width).expect(overflow)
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

/// Backend-owned residues.
pub type GBFVResiduesOwned<BE> = GBFVResidues<<BE as Backend>::OwnedBuf>;
pub type GBFVResiduesBackendRef<'a, BE> = GBFVResidues<<BE as Backend>::BufRef<'a>>;
pub type GBFVResiduesBackendMut<'a, BE> = GBFVResidues<<BE as Backend>::BufMut<'a>>;

/// Allocates [`GBFVResidues`] on a [`Module`].
pub trait GBFVResiduesAlloc<BE: Backend> {
    /// Allocates `n` zero residues of `limbs` words.
    ///
    /// # Panics
    ///
    /// When the size overflows `usize`.
    fn gbfv_residues_alloc(&self, n: usize, limbs: usize) -> GBFVResiduesOwned<BE> {
        GBFVResidues::from_data(
            BE::alloc_zeroed_bytes(GBFVResidues::<BE::OwnedBuf>::bytes_of(n, limbs)),
            n,
            limbs,
        )
    }

    /// Allocates the zero residues of the shape of `infos`.
    ///
    /// # Panics
    ///
    /// When the size overflows `usize`.
    fn gbfv_residues_alloc_from_infos<A: GBFVResiduesInfos>(&self, infos: &A) -> GBFVResiduesOwned<BE> {
        self.gbfv_residues_alloc(infos.n(), infos.limbs())
    }
}

impl<BE: Backend> GBFVResiduesAlloc<BE> for Module<BE> {}

/// Sizes [`GBFVResidues`] on a [`Module`].
pub trait GBFVResiduesBytesOf<BE: Backend> {
    /// Bytes of `n` residues of `limbs` words.
    ///
    /// # Panics
    ///
    /// When the size overflows `usize`.
    fn gbfv_residues_bytes_of(&self, n: usize, limbs: usize) -> usize {
        GBFVResidues::<BE::OwnedBuf>::bytes_of(n, limbs)
    }

    /// Bytes of the residues of the shape of `infos`.
    ///
    /// # Panics
    ///
    /// When the size overflows `usize`.
    fn gbfv_residues_bytes_of_from_infos<A: GBFVResiduesInfos>(&self, infos: &A) -> usize {
        self.gbfv_residues_bytes_of(infos.n(), infos.limbs())
    }
}

impl<BE: Backend> GBFVResiduesBytesOf<BE> for Module<BE> {}

/// Mutable residues carved from a backend scratch arena.
pub struct GBFVResiduesViewMut<'a, BE: Backend + 'a> {
    inner: GBFVResiduesBackendMut<'a, BE>,
}

impl<BE: Backend> fmt::Debug for GBFVResiduesViewMut<'_, BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVResiduesViewMut")
            .field("n", &self.inner.n)
            .field("limbs", &self.inner.limbs)
            .finish()
    }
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

/// Converts owned or borrowed residues to a shared backend-native view.
pub trait GBFVResiduesToBackendRef<BE: Backend>: GBFVResiduesInfos {
    fn to_backend_ref(&self) -> GBFVResiduesBackendRef<'_, BE>;
}

/// Converts owned or scratch-borrowed residues to a mutable backend-native view.
pub trait GBFVResiduesToBackendMut<BE: Backend>: GBFVResiduesToBackendRef<BE> {
    fn to_backend_mut(&mut self) -> GBFVResiduesBackendMut<'_, BE>;
}

impl<BE: Backend> GBFVResiduesToBackendRef<BE> for GBFVResiduesOwned<BE> {
    fn to_backend_ref(&self) -> GBFVResiduesBackendRef<'_, BE> {
        GBFVResidues::from_data(BE::view(&self.data), self.n, self.limbs)
    }
}

impl<BE: Backend> GBFVResiduesToBackendMut<BE> for GBFVResiduesOwned<BE> {
    fn to_backend_mut(&mut self) -> GBFVResiduesBackendMut<'_, BE> {
        GBFVResidues::from_data(BE::view_mut(&mut self.data), self.n, self.limbs)
    }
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
    /// Carves `n` residues of `limbs` words, sized as
    /// [`gbfv_residues_bytes_of`](GBFVResiduesBytesOf::gbfv_residues_bytes_of).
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

    use poulpy_hal::layouts::HostBytesBackend;

    type Residues = GBFVResidues<Vec<u8>>;

    #[test]
    fn limbs_cover_the_modulus() {
        assert_eq!(Residues::residue_limbs(&UBig::from(65537u32)), 1);
        assert_eq!(Residues::residue_limbs(&((UBig::ONE << 64) - UBig::ONE)), 1);
        assert_eq!(Residues::residue_limbs(&(UBig::ONE << 64)), 2);
        assert_eq!(Residues::residue_limbs(&(UBig::ONE << 186)), 3);
    }

    #[test]
    fn residues_round_trip_at_full_width() {
        let limbs: usize = 3;
        let top: UBig = (UBig::ONE << 192) - UBig::ONE;
        let mut bytes: Vec<u8> = vec![0xA5; Residues::bytes_of(3, limbs)];
        Residues::write_residue(&mut bytes, 0, limbs, &UBig::ONE);
        Residues::write_residue(&mut bytes, 1, limbs, &top);
        Residues::write_residue(&mut bytes, 2, limbs, &UBig::ZERO);
        assert_eq!(Residues::read_residue(&bytes, 0, limbs), UBig::ONE);
        assert_eq!(Residues::read_residue(&bytes, 1, limbs), top);
        assert_eq!(Residues::read_residue(&bytes, 2, limbs), UBig::ZERO);
    }

    #[test]
    fn residues_are_little_endian() {
        let mut bytes: Vec<u8> = vec![0; 16];
        Residues::write_residue(&mut bytes, 0, 2, &((UBig::ONE << 64) + UBig::from(2u8)));
        assert_eq!(bytes[..8], 2u64.to_le_bytes());
        assert_eq!(bytes[8..], 1u64.to_le_bytes());
    }

    #[test]
    fn a_write_leaves_its_neighbours_alone() {
        let mut bytes: Vec<u8> = vec![0xA5; 24];
        Residues::write_residue(&mut bytes, 1, 1, &UBig::from(7u8));
        assert!(bytes[..8].iter().chain(&bytes[16..]).all(|b| *b == 0xA5));
    }

    #[test]
    #[should_panic(expected = "gbfv residues: size overflows usize")]
    fn byte_count_rejects_overflow() {
        Module::<HostBytesBackend>::new(8).gbfv_residues_bytes_of(usize::MAX, 2);
    }

    /// An allocation is zero and holds the bytes its query gives, padded by the allocator to its
    /// alignment, and its views carry its shape and bytes.
    #[test]
    fn allocation_is_zero_and_its_views_carry_it() {
        let module: Module<HostBytesBackend> = Module::new(8);
        let layout: GBFVResiduesLayout = GBFVResiduesLayout { n: 4, limbs: 3 };
        let mut residues: GBFVResiduesOwned<HostBytesBackend> = module.gbfv_residues_alloc_from_infos(&layout);
        assert_eq!((residues.n(), residues.limbs()), (4, 3));
        assert!(residues.data().len() >= module.gbfv_residues_bytes_of_from_infos(&layout));
        assert!(residues.data().iter().all(|&b| b == 0), "a fresh allocation is not zero");
        let top: UBig = (UBig::ONE << 192) - UBig::ONE;
        GBFVResidues::<&mut [u8]>::write_residue(
            GBFVResiduesToBackendMut::<HostBytesBackend>::to_backend_mut(&mut residues).data_mut(),
            2,
            3,
            &top,
        );
        let view = GBFVResiduesToBackendRef::<HostBytesBackend>::to_backend_ref(&residues);
        assert_eq!((view.n(), view.limbs()), (4, 3));
        assert_eq!(Residues::read_residue(view.data(), 2, 3), top);
    }

    #[test]
    #[should_panic(expected = "gbfv residues: offset overflows usize")]
    fn residue_offset_rejects_overflow() {
        Residues::read_residue(&[], usize::MAX, 1);
    }
}
