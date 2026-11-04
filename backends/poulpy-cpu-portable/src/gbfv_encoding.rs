//! CPU implementation of the GBFV encoding extension point.
//!
//! The working format is the fixed residue format, so the hooks run the host transform of
//! [`ZqPlan`] on `UBig` values and carve nothing from the arena. A backend instantiates the
//! encoder with [`impl_gbfv_encoding!`](crate::impl_gbfv_encoding).

use dashu_int::{IBig, UBig};
use poulpy_gbfv::layouts::{
    read_plaintext_coeff, read_residue, reduce, residue_limbs, slot_ntt_indices, write_plaintext_coeff, write_residue,
};
use poulpy_hal::{
    api::{ZqINTT, ZqNTT, ZqNew},
    layouts::{HostDataMut, HostDataRef, VecZnx},
};

use crate::kernels::zq::ZqPlan;

/// The transform and the slot map of every degree up to an encoder's, by `log2(degree)`.
pub struct GBFVEncodingPlans {
    transforms: Vec<ZqPlan<UBig>>,
    slot_indices: Vec<Vec<usize>>,
    limbs: usize,
    modulus: UBig,
}

impl GBFVEncodingPlans {
    /// Builds the plans for the modulus `q` and `roots[d]`, the root of degree `2^d`.
    pub fn new(q: &UBig, roots: &[UBig]) -> Self {
        Self {
            transforms: roots
                .iter()
                .enumerate()
                .map(|(log_degree, root)| ZqPlan::new(1 << log_degree, q, root))
                .collect(),
            slot_indices: (0..roots.len()).map(slot_ntt_indices).collect(),
            limbs: residue_limbs(q),
            modulus: q.clone(),
        }
    }

    /// Writes to `res` the coefficients of the polynomial taking the slot values `a`.
    pub fn encode_slots<D: HostDataMut>(&self, res: &mut VecZnx<D, i64>, base2k: usize, a: &[u8]) {
        let n: usize = res.n();
        let log_n: usize = n.trailing_zeros() as usize;
        let mut work: Vec<UBig> = vec![UBig::ZERO; n];
        for (pos, &index) in self.slot_indices[log_n].iter().enumerate() {
            work[index] = read_residue(a, pos, self.limbs);
        }
        self.transforms[log_n].zq_intt(&mut work);
        for (index, value) in work.into_iter().enumerate() {
            write_plaintext_coeff(res, base2k, index, IBig::from(value));
        }
    }

    /// Writes to `res` the slot values of the polynomial `a`.
    pub fn decode_slots<D: HostDataRef>(&self, res: &mut [u8], a: &VecZnx<D, i64>, base2k: usize) {
        let n: usize = a.n();
        let log_n: usize = n.trailing_zeros() as usize;
        let mut work: Vec<UBig> = (0..n)
            .map(|index| reduce(&read_plaintext_coeff(a, base2k, index), &self.modulus))
            .collect();
        self.transforms[log_n].zq_ntt(&mut work);
        for (pos, &index) in self.slot_indices[log_n].iter().enumerate() {
            write_residue(res, pos, self.limbs, &work[index]);
        }
    }
}

/// Instantiates the GBFV encoder for a backend, on the transform of
/// [`GBFVEncodingPlans`](crate::gbfv_encoding::GBFVEncodingPlans).
#[macro_export]
macro_rules! impl_gbfv_encoding {
    ($be:ty) => {
        unsafe impl ::poulpy_gbfv::oep::GBFVEncodingImpl for $be {
            type Plans = $crate::gbfv_encoding::GBFVEncodingPlans;

            fn gbfv_encoding_plans_create(
                _module: &::poulpy_hal::layouts::Module<$be>,
                q: &::dashu_int::UBig,
                roots: &[::dashu_int::UBig],
            ) -> Self::Plans {
                $crate::gbfv_encoding::GBFVEncodingPlans::new(q, roots)
            }

            fn gbfv_encoding_with_plan_tmp_bytes(
                _module: &::poulpy_hal::layouts::Module<$be>,
                _n: usize,
                _plans: &Self::Plans,
            ) -> usize {
                0
            }

            fn gbfv_encode_slots_with_plan(
                _module: &::poulpy_hal::layouts::Module<$be>,
                plans: &Self::Plans,
                res: &mut ::poulpy_core::layouts::GLWEBackendMut<'_, $be>,
                a: &::poulpy_gbfv::layouts::GBFVResiduesBackendRef<'_, $be>,
                _scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                let base2k: usize = ::poulpy_core::layouts::LWEInfos::base2k(res).as_usize();
                plans.encode_slots(res.data_mut(), base2k, a.data);
            }

            fn gbfv_decode_slots_with_plan(
                _module: &::poulpy_hal::layouts::Module<$be>,
                plans: &Self::Plans,
                res: &mut ::poulpy_gbfv::layouts::GBFVResiduesBackendMut<'_, $be>,
                a: &::poulpy_core::layouts::GLWEBackendRef<'_, $be>,
                _scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                let base2k: usize = ::poulpy_core::layouts::LWEInfos::base2k(a).as_usize();
                plans.decode_slots(&mut *res.data, a.data(), base2k);
            }
        }
    };
}
