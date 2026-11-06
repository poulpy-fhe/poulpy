//! The GBFV encoding extension point over [`ZqOracle`], and the encryption extension point
//! by direct evaluation of its contract blocks.
//!
//! The working format is a limb-plane workspace carved from the scratch arena: limb `l` of
//! residue `i` sits at byte `(l * n + i) * 8`. It differs from the fixed residue format on
//! purpose, so the hooks exercise a nonzero query and the arena path.

use dashu_int::{
    IBig, UBig,
    ops::{DivEuclid, RemEuclid},
};
use poulpy_core::layouts::{GLWEBackendMut, GLWEBackendRef, LWEInfos};
use poulpy_gbfv::{
    layouts::{
        GBFVPlaintextModulus, GBFVResidues, GBFVResiduesBackendMut, GBFVResiduesBackendRef, GBFVResiduesToBackendMut,
        ScratchArenaTakeGBFVResidues, read_residue, reduce, residue_limbs, write_residue,
    },
    oep::{GBFVEncodingImpl, GBFVEncryptionImpl},
};
use poulpy_hal::{
    api::{ZqINTT, ZqNTT, ZqNew},
    layouts::{HostDataMut, HostDataRef, Module, ScratchArena, VecZnx, ZnxView, ZnxViewMut},
};

use crate::{FFT64Oracle, NTT4x30Oracle, ZqOracle};

/// Bytes of one 64-bit word of a residue.
const WORD_BYTES: usize = 8;

/// Writes `value` modulo `2^(base2k * size)` as coefficient `index` of column 0 of `res`, in
/// balanced digits, dividing out one digit per limb from the least significant.
fn write_coeff<D: HostDataMut>(res: &mut VecZnx<D, i64>, base2k: usize, index: usize, value: &IBig) {
    let half: IBig = IBig::ONE << (base2k - 1);
    let base: UBig = UBig::ONE << base2k;
    let mut rest: IBig = value.clone();
    for limb in (0..res.size()).rev() {
        let digit: IBig = IBig::from(reduce(&(&rest + &half), &base)) - &half;
        rest = (rest - &digit) / IBig::from(base.clone());
        res.at_mut(0, limb)[index] = i64::try_from(digit).expect("a digit fits a word");
    }
}

/// The integer `sum_l a[l] 2^(base2k (size - 1 - l))` at coefficient `index` of column 0.
fn read_coeff<D: HostDataRef>(a: &VecZnx<D, i64>, base2k: usize, index: usize) -> IBig {
    let size: usize = a.size();
    (0..size).fold(IBig::ZERO, |sum, limb| {
        sum + (IBig::from(a.at(0, limb)[index]) << (base2k * (size - 1 - limb)))
    })
}

/// The exponent `e(pos) = (-1)^j 5^i mod 2n` of slot position `pos = 2 i + j`.
fn slot_exponent(n: usize, pos: usize) -> usize {
    let power: usize = (0..pos / 2).fold(1, |power, _| power * 5 % (2 * n));
    if pos.is_multiple_of(2) { power } else { 2 * n - power }
}

/// For every slot position, the output index `r` of the transform of [`ZqNTT`], which holds
/// the value at `psi^(2 rev_n(r) + 1)`, found by scanning for the exponent of that slot.
fn slot_indices(log_n: usize) -> Vec<usize> {
    let n: usize = 1 << log_n;
    let rev = |r: usize| (0..log_n).fold(0, |acc, bit| (acc << 1) | ((r >> bit) & 1));
    (0..n)
        .map(|pos| {
            let e: usize = slot_exponent(n, pos);
            (0..n)
                .find(|&r| 2 * rev(r) + 1 == e)
                .expect("an odd exponent below 2n is an output")
        })
        .collect()
}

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
            slot_indices: (0..roots.len()).map(slot_indices).collect(),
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
            write_coeff(res, base2k, index, &IBig::from(value));
        }
    }

    fn decode_slots<D: HostDataRef>(&self, res: &mut [u8], a: &VecZnx<D, i64>, base2k: usize, planes: &mut [u8]) {
        let n: usize = a.n();
        let log_n: usize = n.trailing_zeros() as usize;
        let mut work: Vec<UBig> = (0..n)
            .map(|index| reduce(&read_coeff(a, base2k, index), &self.modulus))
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

/// `t`, the numerator `v` and the characteristic `c` of `1/t = v / c`.
pub struct GBFVPtxtModPlans {
    t: Vec<IBig>,
    numerator: Vec<IBig>,
    characteristic: IBig,
}

impl GBFVPtxtModPlans {
    fn new(ptxt_mod: &GBFVPlaintextModulus) -> Self {
        Self {
            t: ptxt_mod.ptxt_mod().iter().map(|&c| IBig::from(c)).collect(),
            numerator: ptxt_mod.numerator().to_vec(),
            characteristic: IBig::from(ptxt_mod.characteristic().clone()),
        }
    }

    /// The coefficient of `X^e` of `a(X^(n / a.len())) * b(X^(n / b.len()))` in
    /// `Z[X]/(X^n + 1)`, summed term by term.
    fn product_coeff(a: &[IBig], b: &[IBig], n: usize, e: usize) -> IBig {
        let mut sum: IBig = IBig::ZERO;
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                let d: usize = i * (n / a.len()) + j * (n / b.len());
                if d == e {
                    sum += x * y;
                } else if d == e + n {
                    sum -= x * y;
                }
            }
        }
        sum
    }

    /// `round(x / d) = floor(x / d + 1/2)` for `d > 0`, from the Euclidean quotient and
    /// remainder.
    fn round_div(x: &IBig, d: &IBig) -> IBig {
        let (quotient, remainder) = (x.div_euclid(d), x.rem_euclid(d));
        if IBig::from(remainder) * 2 >= *d {
            quotient + 1
        } else {
            quotient
        }
    }

    fn scale_by_inverse<D: HostDataMut, E: HostDataRef>(
        &self,
        res: &mut VecZnx<D, i64>,
        base2k: usize,
        k: usize,
        a: &VecZnx<E, i64>,
        a_base2k: usize,
    ) {
        let n: usize = res.n();
        let m: Vec<IBig> = (0..a.n()).map(|index| read_coeff(a, a_base2k, index)).collect();
        for e in 0..n {
            let w: IBig = Self::product_coeff(&m, &self.numerator, n, e) * (IBig::ONE << k);
            let y: IBig = Self::round_div(&w, &self.characteristic);
            write_coeff(res, base2k, e, &(y * (IBig::ONE << (base2k * res.size() - k))));
        }
    }

    fn scale_and_flatten<D: HostDataMut, E: HostDataRef>(
        &self,
        res: &mut VecZnx<D, i64>,
        base2k: usize,
        a: &VecZnx<E, i64>,
        a_base2k: usize,
    ) {
        let n: usize = a.n();
        let scale: IBig = IBig::ONE << (a_base2k * a.size());
        let y: Vec<IBig> = (0..n).map(|index| read_coeff(a, a_base2k, index)).collect();
        let x: Vec<IBig> = (0..n)
            .map(|e| Self::round_div(&Self::product_coeff(&y, &self.t, n, e), &scale))
            .collect();
        // `x - t * round(x v / c)`: the representative whose quotient by `t` is centered.
        let quotient: Vec<IBig> = (0..n)
            .map(|e| Self::round_div(&Self::product_coeff(&x, &self.numerator, n, e), &self.characteristic))
            .collect();
        for (e, x_e) in x.iter().enumerate() {
            write_coeff(res, base2k, e, &(x_e - Self::product_coeff(&quotient, &self.t, n, e)));
        }
    }
}

macro_rules! impl_oracle_gbfv_encryption {
    ($be:ty) => {
        unsafe impl GBFVEncryptionImpl for $be {
            type PtxtModPlans = GBFVPtxtModPlans;

            fn gbfv_ptxt_mod_plans_create(_module: &Module<$be>, ptxt_mod: &GBFVPlaintextModulus) -> Self::PtxtModPlans {
                GBFVPtxtModPlans::new(ptxt_mod)
            }

            fn gbfv_ptxt_mod_with_plan_tmp_bytes(_module: &Module<$be>, _n: usize, _plans: &Self::PtxtModPlans) -> usize {
                0
            }

            fn gbfv_scale_by_ptxt_mod_inverse_with_plan(
                _module: &Module<$be>,
                plans: &Self::PtxtModPlans,
                res: &mut GLWEBackendMut<'_, $be>,
                a: &GLWEBackendRef<'_, $be>,
                _scratch: &mut ScratchArena<'_, $be>,
            ) {
                let (base2k, k): (usize, usize) = (res.base2k().as_usize(), res.k().as_usize());
                let a_base2k: usize = a.base2k().as_usize();
                plans.scale_by_inverse(res.data_mut(), base2k, k, a.data(), a_base2k);
            }

            fn gbfv_scale_by_ptxt_mod_and_flatten_with_plan(
                _module: &Module<$be>,
                plans: &Self::PtxtModPlans,
                res: &mut GLWEBackendMut<'_, $be>,
                a: &GLWEBackendRef<'_, $be>,
                _scratch: &mut ScratchArena<'_, $be>,
            ) {
                let base2k: usize = res.base2k().as_usize();
                let a_base2k: usize = a.base2k().as_usize();
                plans.scale_and_flatten(res.data_mut(), base2k, a.data(), a_base2k);
            }
        }
    };
}

impl_oracle_gbfv_encryption!(FFT64Oracle);
impl_oracle_gbfv_encryption!(NTT4x30Oracle);
// The reference of the encryption parity suite, which copies the tested backend's draws.
impl_oracle_gbfv_encryption!(crate::test_suite::ControlledSamplingFFT64Oracle);
