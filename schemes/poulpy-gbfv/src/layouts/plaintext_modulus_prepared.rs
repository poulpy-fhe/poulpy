//! The plaintext modulus prepared for the encryption and decryption of a ciphertext layout.

use std::sync::Arc;

use anyhow::{Result, ensure};
use dashu_int::{IBig, ops::RemEuclid};
use poulpy_core::{
    GLWENormalize, ScratchArenaTakeGLWEPlaintext, glwe_left_operand_prepare, glwe_right_operand_prepare,
    layouts::{
        Base2K, Degree, GLWEInfos, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWEToBackendMut, LWEInfos,
        ModuleCoreAlloc, TorusPrecision,
    },
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecAlloc},
    layouts::{Backend, CnvPVecLOwned, CnvPVecROwned, PrepareHint, ScratchArena},
};

use super::{GBFVPlaintextModulus, coeffs::upload_coeffs, validation::check_scratch};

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
    fn tau_k(&self) -> TorusPrecision {
        TorusPrecision(
            (self.k().as_usize() + self.pt_k().as_usize() + self.n().as_usize().trailing_zeros() as usize + GUARD_BITS) as u32,
        )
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
    ptxt_mod: Option<Arc<GBFVPlaintextModulus>>,
    tau: CnvPVecLOwned<BE>,
    t: CnvPVecROwned<BE>,
    t_coeffs: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>,
    t_terms: Vec<usize>,
    layout: GBFVPlaintextModulusPreparedLayout,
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
            t_coeffs: module.glwe_plaintext_alloc_from_infos(&infos.t_layout()),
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

    /// Prepares `tau` and `t` of `ptxt_mod` in place, each uploaded once into `scratch` and
    /// prepared from there, after refusing a `t` the layout does not hold or an arena below
    /// `tmp_bytes`.
    pub(crate) fn prepare_host<M>(
        &mut self,
        module: &M,
        ptxt_mod: &GBFVPlaintextModulus,
        tmp_bytes: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        M: CnvOps<BE> + GLWENormalize<BE>,
    {
        let (n, base2k): (usize, usize) = (self.layout.n.as_usize(), self.layout.base2k.as_usize());
        ensure!(
            ptxt_mod.n() <= n,
            "gbfv plaintext modulus preparation: t must live in the ciphertext ring"
        );
        ensure!(
            ptxt_mod.plaintext_min_k() <= self.layout.t_k,
            "gbfv plaintext modulus preparation: t is wider than the layout holds"
        );
        check_scratch("gbfv plaintext modulus preparation", tmp_bytes, scratch.available())?;
        let stride: usize = n / ptxt_mod.n();

        let tau_k: usize = self.layout.tau_k().as_usize();
        let pad: usize = tau_k.div_ceil(base2k) * base2k - tau_k;
        // `round(2^K' frac(v_i / c))`, from the residue of `v_i` modulo `c`, above the padding.
        let c: IBig = IBig::from(ptxt_mod.characteristic().clone());
        let twice_c: IBig = &c << 1;
        let mut tau_values: Vec<IBig> = vec![IBig::ZERO; n];
        for (index, v) in ptxt_mod.numerator().iter().enumerate() {
            let residue: IBig = IBig::from(v.rem_euclid(&c));
            let rounded: IBig = ((residue << (tau_k + 1)) + &c) / &twice_c;
            tau_values[index * stride] = rounded << pad;
        }
        {
            let (mut staged, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(&self.layout.tau_layout());
            upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut staged), &tau_values);
            glwe_left_operand_prepare(module, &mut self.tau, &staged, tau_k, &mut rest);
        }

        let mut t_values: Vec<IBig> = vec![IBig::ZERO; n];
        for (index, &coeff) in ptxt_mod.ptxt_mod().iter().enumerate() {
            t_values[index * stride] = IBig::from(coeff);
        }
        {
            let (mut staged, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(&self.layout.t_layout());
            upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut staged), &t_values);
            glwe_right_operand_prepare(module, &mut self.t, &staged, self.layout.t_k.as_usize(), &mut rest);
        }
        // `t` in the coefficient domain and the exponents of its terms, for the products by
        // `t` of a sparse `t`.
        upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut self.t_coeffs), &t_values);
        self.t_terms = (0..n).filter(|&index| t_values[index] != IBig::ZERO).collect();

        self.ptxt_mod = Some(Arc::new(ptxt_mod.clone()));
        Ok(())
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

    /// `t` as an integer polynomial in the coefficient domain, at the degree and `base2k` of
    /// the ciphertext layout, on the limbs of
    /// [`t_layout`](GBFVPlaintextModulusPreparedInfos::t_layout).
    pub fn t_coeffs(&self) -> &GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> {
        &self.t_coeffs
    }

    /// The exponents of the non-zero coefficients of `t` at the ciphertext degree, increasing:
    /// its terms, once prepared.
    pub fn t_terms(&self) -> &[usize] {
        &self.t_terms
    }

    /// The torus plaintext an encryption scales the message into: the ciphertext layout
    /// without its mask.
    pub fn scaled_layout(&self) -> GLWEPlaintextLayout {
        GLWEPlaintextLayout {
            n: self.layout.n,
            base2k: self.layout.base2k,
            k: self.layout.k,
        }
    }

    /// Whether the ciphertext layout of `ct_infos` is the one this modulus is prepared for.
    pub fn serves<A: GLWEInfos>(&self, ct_infos: &A) -> bool {
        ct_infos.n() == self.layout.n && ct_infos.base2k() == self.layout.base2k && ct_infos.k() == self.layout.k
    }
}
