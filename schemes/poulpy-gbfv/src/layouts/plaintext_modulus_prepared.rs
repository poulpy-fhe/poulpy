//! The plaintext modulus prepared for the encryption and decryption of a ciphertext layout.

use std::{fmt, sync::Arc};

use poulpy_core::layouts::{
    Base2K, Degree, GLWEInfos, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, LWEInfos, ModuleCoreAlloc,
    TorusPrecision,
};
use poulpy_hal::{
    api::CnvPVecAlloc,
    layouts::{Backend, CnvPVecLOwned, CnvPVecROwned, PrepareHint},
};

use super::GBFVPlaintextModulus;

/// The most terms of a plaintext modulus multiplied in the coefficient domain: a sparser `t`
/// multiplies a ciphertext term by term, a denser one through the transform domain at the
/// ciphertext degree, even when `t` lies in a small subring.
pub(crate) const SPARSE_T_MAX_TERMS: usize = 3;

/// Guard bits of the inverse of `t` on the torus, beyond the ciphertext precision and the
/// growth of its product with a plaintext.
const GUARD_BITS: usize = 10;

/// The layout of a [`GBFVPlaintextModulusPrepared`]: the ciphertext layout `(n, base2k, k)` it
/// serves, the widest plaintext `pt_k` encryption takes, and the width `t_k` of `t` as an
/// integer polynomial. [`GBFVPlaintextModulus::prepared_layout`] derives it.
#[derive(PartialEq, Eq, Copy, Clone, Debug)]
pub struct GBFVPlaintextModulusPreparedLayout {
    pub n: Degree,
    pub base2k: Base2K,
    pub k: TorusPrecision,
    pub pt_k: TorusPrecision,
    pub t_k: TorusPrecision,
}

/// The parameters of a [`GBFVPlaintextModulusPrepared`] layout.
pub trait GBFVPlaintextModulusPreparedInfos {
    /// The ciphertext degree.
    fn n(&self) -> Degree;

    /// The ciphertext digit width.
    fn base2k(&self) -> Base2K;

    /// The ciphertext precision.
    fn k(&self) -> TorusPrecision;

    /// The widest plaintext encryption takes, in encoded bits.
    fn pt_k(&self) -> TorusPrecision;

    /// The width of `t` as an integer polynomial, a multiple of `base2k`.
    fn t_k(&self) -> TorusPrecision;

    /// The precision of the inverse of `t` on the torus: `k + pt_k + log2(n) + 10`.
    ///
    /// # Panics
    ///
    /// When it overflows `u32`.
    fn tau_k(&self) -> TorusPrecision {
        [self.pt_k().as_u32(), self.n().as_u32().trailing_zeros(), GUARD_BITS as u32]
            .into_iter()
            .try_fold(self.k().as_u32(), u32::checked_add)
            .map(TorusPrecision)
            .expect("gbfv plaintext modulus: precision overflows u32")
    }

    /// The torus plaintext holding the inverse of `t`.
    fn tau_layout(&self) -> GLWEPlaintextLayout {
        GLWEPlaintextLayout {
            n: self.n(),
            base2k: self.base2k(),
            k: self.tau_k(),
        }
    }

    /// The integer plaintext holding `t`.
    fn t_layout(&self) -> GLWEPlaintextLayout {
        GLWEPlaintextLayout {
            n: self.n(),
            base2k: self.base2k(),
            k: self.t_k(),
        }
    }

    /// The integer plaintext holding one coefficient of a sparse `t`: degree 1, on the limbs of
    /// [`Self::t_layout`].
    fn t_term_layout(&self) -> GLWEPlaintextLayout {
        GLWEPlaintextLayout {
            n: Degree(1),
            ..self.t_layout()
        }
    }

    /// The torus plaintext an encryption scales the message into: the ciphertext layout
    /// without its mask.
    fn scaled_layout(&self) -> GLWEPlaintextLayout {
        GLWEPlaintextLayout {
            n: self.n(),
            base2k: self.base2k(),
            k: self.k(),
        }
    }

    /// The layout of `t a 2^-t_k` for a ciphertext `a` of the layout of `ct_infos`: its
    /// precision widened by the width `t_k` of `t`, so the product by `t` loses no bit. A
    /// ciphertext prepared as a left operand holds it on `ceil((k + t_k) / base2k)` limbs.
    ///
    /// # Panics
    ///
    /// When the precision overflows `u32`.
    fn scaled_by_t_layout<A: GLWEInfos>(&self, ct_infos: &A) -> GLWELayout {
        GLWELayout {
            k: TorusPrecision(
                ct_infos
                    .k()
                    .as_u32()
                    .checked_add(self.t_k().as_u32())
                    .expect("gbfv plaintext modulus: precision overflows u32"),
            ),
            ..ct_infos.glwe_layout()
        }
    }
}

impl GBFVPlaintextModulusPreparedInfos for GBFVPlaintextModulusPreparedLayout {
    fn n(&self) -> Degree {
        self.n
    }

    fn base2k(&self) -> Base2K {
        self.base2k
    }

    fn k(&self) -> TorusPrecision {
        self.k
    }

    fn pt_k(&self) -> TorusPrecision {
        self.pt_k
    }

    fn t_k(&self) -> TorusPrecision {
        self.t_k
    }
}

impl GBFVPlaintextModulus {
    /// The layout preparing `t` for the ciphertexts of the layout of `ct_infos` and the
    /// plaintexts at most `pt_k` bits wide takes: `t_k` is [`Self::plaintext_min_k`] rounded
    /// up to whole digits.
    pub fn prepared_layout<A: GLWEInfos>(&self, ct_infos: &A, pt_k: TorusPrecision) -> GBFVPlaintextModulusPreparedLayout {
        let base2k: usize = ct_infos.base2k().as_usize();
        GBFVPlaintextModulusPreparedLayout {
            n: ct_infos.n(),
            base2k: ct_infos.base2k(),
            k: ct_infos.k(),
            pt_k,
            t_k: self.plaintext_min_k().as_usize().next_multiple_of(base2k).into(),
        }
    }
}

/// The plaintext modulus `t` prepared for the ciphertexts of one layout `(n, base2k, k)` and
/// the plaintexts at most `pt_k` bits wide: the context encryption and decryption read,
/// computed once on the host and stored on the backend.
///
/// With `1/t = v / c`, encryption reads the inverse `tau = frac(v / c)`, each coefficient
/// rounded to [`tau_k`](GBFVPlaintextModulusPreparedInfos::tau_k) `= k + pt_k + log2(n) + 10`
/// bits and embedded at degree `n`: a plaintext `m` encrypts as `m tau mod 1` rounded to `k`
/// bits. Dropping the integer parts of `v / c` changes `m v / c` by an integer polynomial,
/// nothing modulo 1, and so does adding a multiple of `t` to `m`, so `m` needs no reduction
/// modulo `t`. A plaintext `pt_k` bits wide has `|m_i| <= 2^(pt_k - 1)`, so the rounding of
/// `tau` moves each coefficient of `m tau` by less than `2^-(k + 10)`, far below the
/// encryption noise. The characteristic `c` enters only this precomputation, so it can have
/// any size.
///
/// Decryption reads `t` as an integer polynomial at the ciphertext degree and `base2k`, on
/// `t_k` bits.
///
/// Both are stored as prepared convolution operands under [`PrepareHint::Reuse`]: `tau` on
/// the left, against a plaintext of any degree dividing `n` on the right, and `t` on the
/// right, against the phase on the left, so no call transforms them again.
///
/// Allocated by
/// [`gbfv_plaintext_modulus_prepared_alloc_from_infos`](crate::api::GBFVPlaintextModulusPreparedFactory::gbfv_plaintext_modulus_prepared_alloc_from_infos)
/// without a plaintext modulus, and filled by
/// [`gbfv_plaintext_modulus_prepare_host`](crate::api::GBFVPlaintextModulusPreparedFactory::gbfv_plaintext_modulus_prepare_host).
pub struct GBFVPlaintextModulusPrepared<BE: Backend> {
    pub(crate) ptxt_mod: Option<Arc<GBFVPlaintextModulus>>,
    pub(crate) tau: CnvPVecLOwned<BE>,
    pub(crate) t: CnvPVecROwned<BE>,
    pub(crate) t_term_coeffs: Vec<GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>>,
    pub(crate) t_terms: Vec<usize>,
    pub(crate) layout: GBFVPlaintextModulusPreparedLayout,
}

impl<BE: Backend> fmt::Debug for GBFVPlaintextModulusPrepared<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVPlaintextModulusPrepared")
            .field("layout", &self.layout)
            .field("ptxt_mod", &self.ptxt_mod.as_deref())
            .field("t_terms", &self.t_terms.len())
            .finish_non_exhaustive()
    }
}

impl<BE: Backend> GBFVPlaintextModulusPreparedInfos for GBFVPlaintextModulusPrepared<BE> {
    fn n(&self) -> Degree {
        self.layout.n
    }

    fn base2k(&self) -> Base2K {
        self.layout.base2k
    }

    fn k(&self) -> TorusPrecision {
        self.layout.k
    }

    fn pt_k(&self) -> TorusPrecision {
        self.layout.pt_k
    }

    fn t_k(&self) -> TorusPrecision {
        self.layout.t_k
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVPlaintextModulusPrepared<BE> {
    /// The context of the layout of `infos`, without a plaintext modulus.
    pub(crate) fn alloc_from_infos<M, A>(module: &M, infos: &A) -> Self
    where
        M: CnvPVecAlloc<BE> + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWEPlaintextAlloc + ?Sized,
        A: GBFVPlaintextModulusPreparedInfos,
    {
        let n: usize = infos.n().as_usize();
        Self {
            ptxt_mod: None,
            tau: module.cnv_pvec_left_alloc(n, 1, infos.tau_layout().size(), PrepareHint::Reuse),
            t: module.cnv_pvec_right_alloc(n, 1, infos.t_layout().size(), PrepareHint::Reuse),
            t_term_coeffs: (0..SPARSE_T_MAX_TERMS)
                .map(|_| module.glwe_plaintext_alloc_from_infos(&infos.t_term_layout()))
                .collect(),
            t_terms: Vec::new(),
            layout: GBFVPlaintextModulusPreparedLayout {
                n: infos.n(),
                base2k: infos.base2k(),
                k: infos.k(),
                pt_k: infos.pt_k(),
                t_k: infos.t_k(),
            },
        }
    }
}

impl<BE: Backend> GBFVPlaintextModulusPrepared<BE> {
    /// The plaintext modulus, once prepared.
    pub fn ptxt_mod(&self) -> Option<&Arc<GBFVPlaintextModulus>> {
        self.ptxt_mod.as_ref()
    }

    /// The inverse of `t` on the torus, at the degree and `base2k` of the ciphertext layout,
    /// prepared as a left operand of one column on the limbs of
    /// [`tau_layout`](GBFVPlaintextModulusPreparedInfos::tau_layout).
    pub fn tau(&self) -> &CnvPVecLOwned<BE> {
        &self.tau
    }

    /// `t` as an integer polynomial, at the degree and `base2k` of the ciphertext layout,
    /// prepared as a right operand of one column on the limbs of
    /// [`t_layout`](GBFVPlaintextModulusPreparedInfos::t_layout).
    pub fn t(&self) -> &CnvPVecROwned<BE> {
        &self.t
    }

    /// The coefficients of the terms of a `t` of at most three terms, in the order of
    /// [`Self::t_terms`]: three constants, each a plaintext of the layout
    /// [`t_term_layout`](GBFVPlaintextModulusPreparedInfos::t_term_layout). Those past the terms of
    /// `t`, and all of them for a denser `t`, are zero.
    pub fn t_term_coeffs(&self) -> &[GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>] {
        &self.t_term_coeffs
    }

    /// The exponents of the non-zero coefficients of `t` at the ciphertext degree, increasing:
    /// its terms, once prepared.
    pub fn t_terms(&self) -> &[usize] {
        &self.t_terms
    }

    /// Whether the ciphertext layout of `ct_infos` is the one this modulus is prepared for.
    pub fn serves<A: GLWEInfos>(&self, ct_infos: &A) -> bool {
        ct_infos.lwe_layout() == self.scaled_layout().lwe_layout()
    }
}

#[cfg(test)]
mod tests {
    use dashu_int::IBig;
    use poulpy_core::layouts::{GLWEToBackendMut, GLWEToBackendRef, Rank};
    use poulpy_hal::layouts::{HostBytesBackend, Module};

    use super::*;
    use crate::layouts::coeffs::{download_coeffs_host, upload_coeffs_host};

    type BE = HostBytesBackend;

    /// `values` written to and read back from balanced digits of the plaintext layout `layout`.
    fn round_trip(module: &Module<BE>, layout: &GLWEPlaintextLayout, values: &[IBig]) -> Vec<IBig> {
        let mut pt = module.glwe_plaintext_alloc_from_infos(layout);
        upload_coeffs_host::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt), values);
        let (coeffs, _) = download_coeffs_host::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(&pt));
        coeffs[..values.len()].to_vec()
    }

    /// `t = 2^33 - 1` at `base2k = 17`: `bits(t) + 1` is two whole digits, whose balanced form
    /// tops out below `t`. The width `t_k` holds `t`, and the plaintext width, at every digit
    /// width, holds the decrypted coefficients, up to `|t|_1` in magnitude.
    #[test]
    fn widths_hold_t_and_its_decryptions_in_balanced_digits() {
        let module: Module<BE> = Module::new(8);
        let value: i64 = (1 << 33) - 1;
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[value]).unwrap();
        let extremes: Vec<IBig> = vec![IBig::from(value), IBig::from(-value)];
        for base2k in [17usize, 11, 2] {
            let ct: GLWELayout = GLWELayout {
                n: 8usize.into(),
                base2k: base2k.into(),
                k: (4 * base2k).into(),
                rank: Rank(1),
            };
            let layout: GBFVPlaintextModulusPreparedLayout = t.prepared_layout(&ct, TorusPrecision(64));
            assert_eq!(
                round_trip(&module, &layout.t_layout(), &extremes[..1]),
                extremes[..1],
                "base2k={base2k}: t wraps at t_k"
            );
            let pt: GLWEPlaintextLayout = GLWEPlaintextLayout {
                n: 8usize.into(),
                base2k: base2k.into(),
                k: t.plaintext_min_k().as_usize().next_multiple_of(base2k).into(),
            };
            assert_eq!(
                round_trip(&module, &pt, &extremes),
                extremes,
                "base2k={base2k}: a decrypted coefficient wraps at the plaintext width"
            );
        }
    }
}
