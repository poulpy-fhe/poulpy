//! The GBFV encoding extension point over [`ZqOracle`].
//!
//! The working format is a limb-plane workspace carved from the scratch arena: limb `l` of
//! residue `i` sits at byte `(l * n + i) * 8`. It differs from the fixed residue format on
//! purpose, so the hooks exercise a nonzero query and the arena path.

use dashu_int::{IBig, UBig};
use poulpy_core::layouts::{GLWEBackendMut, GLWEBackendRef, LWEInfos};
use poulpy_gbfv::{
    layouts::{
        GBFVResidues, GBFVResiduesBackendMut, GBFVResiduesBackendRef, GBFVResiduesToBackendMut, ScratchArenaTakeGBFVResidues,
        read_plaintext_coeff, read_residue, reduce, residue_limbs, slot_ntt_indices, write_plaintext_coeff, write_residue,
    },
    oep::GBFVEncodingImpl,
};
use poulpy_hal::{
    api::{ZqINTT, ZqNTT, ZqNew},
    layouts::{HostDataMut, HostDataRef, Module, ScratchArena, VecZnx},
};

use crate::{FFT64Oracle, NTT4x30Oracle, ZqOracle};

/// Bytes of one 64-bit word of a residue.
const WORD_BYTES: usize = 8;

/// The transform and the slot map of every degree up to an encoder's, by `log2(degree)`.
pub struct GBFVEncodingPlans {
    transforms: Vec<ZqOracle>,
    slot_indices: Vec<Vec<usize>>,
    limbs: usize,
    modulus: UBig,
}

impl GBFVEncodingPlans {
    fn new(q: &UBig, roots: &[UBig]) -> Self {
        Self {
            transforms: roots
                .iter()
                .enumerate()
                .map(|(log_degree, root)| ZqOracle::new(1 << log_degree, q, root))
                .collect(),
            slot_indices: (0..roots.len()).map(slot_ntt_indices).collect(),
            limbs: residue_limbs(q),
            modulus: q.clone(),
        }
    }

    /// Word `limb` of residue `index` in `planes`, for `n` residues.
    fn plane_word(n: usize, limb: usize, index: usize) -> std::ops::Range<usize> {
        let start: usize = (limb * n + index) * WORD_BYTES;
        start..start + WORD_BYTES
    }

    fn write_plane(&self, planes: &mut [u8], n: usize, index: usize, value: &UBig) {
        let mut word: Vec<u8> = vec![0; self.limbs * WORD_BYTES];
        write_residue(&mut word, 0, self.limbs, value);
        for (limb, bytes) in word.chunks_exact(WORD_BYTES).enumerate() {
            planes[Self::plane_word(n, limb, index)].copy_from_slice(bytes);
        }
    }

    fn read_plane(&self, planes: &[u8], n: usize, index: usize) -> UBig {
        let word: Vec<u8> = (0..self.limbs)
            .flat_map(|limb| planes[Self::plane_word(n, limb, index)].iter().copied())
            .collect();
        read_residue(&word, 0, self.limbs)
    }

    fn encode_slots<D: HostDataMut>(&self, res: &mut VecZnx<D, i64>, base2k: usize, a: &[u8], planes: &mut [u8]) {
        let n: usize = res.n();
        let log_n: usize = n.trailing_zeros() as usize;
        for pos in 0..n {
            self.write_plane(planes, n, pos, &read_residue(a, pos, self.limbs));
        }
        let mut work: Vec<UBig> = vec![UBig::ZERO; n];
        for (pos, &index) in self.slot_indices[log_n].iter().enumerate() {
            work[index] = self.read_plane(planes, n, pos);
        }
        self.transforms[log_n].zq_intt(&mut work);
        for (index, value) in work.into_iter().enumerate() {
            write_plaintext_coeff(res, base2k, index, IBig::from(value));
        }
    }

    fn decode_slots<D: HostDataRef>(&self, res: &mut [u8], a: &VecZnx<D, i64>, base2k: usize, planes: &mut [u8]) {
        let n: usize = a.n();
        let log_n: usize = n.trailing_zeros() as usize;
        let mut work: Vec<UBig> = (0..n)
            .map(|index| reduce(&read_plaintext_coeff(a, base2k, index), &self.modulus))
            .collect();
        self.transforms[log_n].zq_ntt(&mut work);
        for (pos, &index) in self.slot_indices[log_n].iter().enumerate() {
            self.write_plane(planes, n, pos, &work[index]);
        }
        for pos in 0..n {
            write_residue(res, pos, self.limbs, &self.read_plane(planes, n, pos));
        }
    }
}

macro_rules! impl_oracle_gbfv_encoding {
    ($be:ty) => {
        unsafe impl GBFVEncodingImpl for $be {
            type Plans = GBFVEncodingPlans;

            fn gbfv_encoding_plans_create(_module: &Module<$be>, q: &UBig, roots: &[UBig]) -> Self::Plans {
                GBFVEncodingPlans::new(q, roots)
            }

            fn gbfv_encoding_with_plan_tmp_bytes(_module: &Module<$be>, n: usize, plans: &Self::Plans) -> usize {
                GBFVResidues::<&[u8]>::bytes_of(n, plans.limbs)
            }

            fn gbfv_encode_slots_with_plan(
                _module: &Module<$be>,
                plans: &Self::Plans,
                res: &mut GLWEBackendMut<'_, $be>,
                a: &GBFVResiduesBackendRef<'_, $be>,
                scratch: &mut ScratchArena<'_, $be>,
            ) {
                let base2k: usize = res.base2k().as_usize();
                let n: usize = res.n().as_usize();
                let (mut planes, _) = scratch.borrow().take_gbfv_residues_scratch(n, plans.limbs);
                let planes = GBFVResiduesToBackendMut::<$be>::to_backend_mut(&mut planes);
                plans.encode_slots(res.data_mut(), base2k, a.data, planes.data);
            }

            fn gbfv_decode_slots_with_plan(
                _module: &Module<$be>,
                plans: &Self::Plans,
                res: &mut GBFVResiduesBackendMut<'_, $be>,
                a: &GLWEBackendRef<'_, $be>,
                scratch: &mut ScratchArena<'_, $be>,
            ) {
                let base2k: usize = a.base2k().as_usize();
                let n: usize = a.n().as_usize();
                let (mut planes, _) = scratch.borrow().take_gbfv_residues_scratch(n, plans.limbs);
                let planes = GBFVResiduesToBackendMut::<$be>::to_backend_mut(&mut planes);
                plans.decode_slots(&mut *res.data, a.data(), base2k, planes.data);
            }
        }
    };
}

impl_oracle_gbfv_encoding!(FFT64Oracle);
impl_oracle_gbfv_encoding!(NTT4x30Oracle);
