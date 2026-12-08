//! Multiplications, squares and their preparations, each on exactly its query, and the negacyclic product
//! they are checked against.

use anyhow::Result;
use dashu_int::{IBig, ops::UnsignedAbs};
use poulpy_core::{
    layouts::{GLWEInfos, GLWELayout, GLWESecretPrepared, GLWETensorKeyPrepared, GLWEToBackendMut, GLWEToBackendRef, LWEInfos},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::{GBFVLeftOperandPreparedFactory, GBFVMulOps, GBFVRightOperandPreparedFactory},
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVLeftOperandPrepared, GBFVPlaintextModulus,
        GBFVPlaintextModulusPrepared, GBFVPlaintextOwned, GBFVRightOperandPrepared, SetGBFVInfos,
    },
    oep::{GBFVEncryptionImpl, GBFVMulImpl},
    test_suite::helpers::{
        Host, HostCiphertext,
        encryption::{CT_BASE2K, GBFVEncryptionTestModule, HAMMING_WEIGHT, noise_budget},
    },
};

/// Ciphertext precision of the multiplication tests: 10 limbs of 17 bits, so the 62-bit
/// integer modulus, whose reduced plaintexts are as wide, keeps a budget after a product.
pub(crate) const MUL_K: usize = 10 * CT_BASE2K;

impl Host {
    /// `a b` in `Z[X] / (X^n + 1)`, `n` the common length of `a` and `b`.
    pub(crate) fn negacyclic_product(a: &[IBig], b: &[IBig]) -> Vec<IBig> {
        let n: usize = a.len();
        let mut res: Vec<IBig> = vec![IBig::ZERO; n];
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                if i + j < n {
                    res[i + j] += x * y;
                } else {
                    res[i + j - n] -= x * y;
                }
            }
        }
        res
    }
}

impl HostCiphertext {
    /// The largest absolute value of a coefficient of a column of `ct` read as a real number,
    /// `sum_j d_j 2^-(base2k (j + 1))` over its digits `d_j`: `1/2` and a little more for canonical
    /// digits, up to twice that for a sum of two.
    pub(crate) fn lift<BE: Backend<ZnxWord = i64>>(ct: &GBFVCiphertextOwned<BE>) -> f64 {
        let base2k: i32 = ct.base2k().as_usize() as i32;
        let digits: Vec<Vec<i64>> = HostCiphertext::digits::<BE>(ct);
        digits
            .chunks(digits.len() / (ct.rank().as_usize() + 1))
            .flat_map(|column| {
                (0..column[0].len()).map(move |i| {
                    column
                        .iter()
                        .enumerate()
                        .map(|(limb, d)| d[i] as f64 * (-(base2k * (limb as i32 + 1)) as f64).exp2())
                        .sum::<f64>()
                        .abs()
                })
            })
            .fold(0.0, f64::max)
    }
}

/// The worst-case model of the noise of a product of two ciphertexts of rank 1 under `t`, at the
/// degree `n`, under a ternary secret of `h` non-zero coefficients, on `|t e|_inf`, `e` the noise.
///
/// A ciphertext of noise `e` and lift `phi = c_0 + c_1 s`, its columns read as real numbers of
/// absolute value at most `L`, holds `phi = r / t + e + I`, `r` the representative of its message
/// with `r / t` in `[-1/2, 1/2)`, so `|r|_1 <= n |t|_1 / 2`, and `I` an integer polynomial with
/// `|I|_inf <= (1 + h) L + 1/2`, the noise being far below `1/2`. The product is `t phi_a phi_b`
/// modulo 1, where `t r_a I_b / t`, `r_a r_b / t` up to its message and `t I_a I_b` vanish, so
///
/// ```text
/// t e = r_a (t e_b) + r_b (t e_a) + (t e_a)(t e_b) + (t I_b)(t e_a) + (t I_a)(t e_b) + t d,
/// ```
///
/// `d` the roundings of the product at the destination precision `k` against `1`, `s` and `s^2`,
/// at most `2^-(k + 1) (1 + h + h^2)`, and the relinearization's key error, under the same bound
/// for keys covering the product one limb at a time with `k_aux` bits of their own. Bounding
/// `|x y|_inf <= |x|_1 |y|_inf` term by term:
///
/// ```text
/// |t e|_inf <= eps_b (n |t|_1 / 2 + |t|_1 n |I_a|_inf) + eps_a (n |t|_1 / 2 + |t|_1 n |I_b|_inf)
///            + n eps_a eps_b + |t|_1 (1 + h + h^2) 2^-k,
/// ```
///
/// `eps` the bound on `|t e|_inf` of each operand. A canonical ciphertext of digits of `base2k` bits
/// has `L <= 1/2 + 2^-base2k`; the model takes the larger of that and the measured lift, as a
/// product may normalize its operands first.
pub(crate) struct ProductNoiseModel {
    pub(crate) n: f64,
    pub(crate) t_1: f64,
    pub(crate) h: f64,
    /// The lift bound of a canonical ciphertext, `1/2 + 2^-base2k`.
    pub(crate) canonical_lift: f64,
}

impl ProductNoiseModel {
    /// The model of the products under `ptxt_mod` of the ciphertexts of `layout`, under the secrets
    /// of [`EncryptionTestOps::secret`](super::encryption::EncryptionTestOps::secret).
    pub(crate) fn new(ptxt_mod: &GBFVPlaintextModulus, layout: &GLWELayout) -> Self {
        let n: usize = layout.n.as_usize();
        Self {
            n: n as f64,
            t_1: ptxt_mod.ptxt_mod().iter().map(|c| c.unsigned_abs().to_f64().value()).sum(),
            h: HAMMING_WEIGHT.min(n) as f64,
            canonical_lift: 0.5 + (-(layout.base2k.as_usize() as f64)).exp2(),
        }
    }

    /// The bound on `|t e|_inf` of the product, at the precision `k`, of operands of noise bounds
    /// and lifts `(eps_a, lift_a)` and `(eps_b, lift_b)`.
    pub(crate) fn product(&self, (eps_a, lift_a): (f64, f64), (eps_b, lift_b): (f64, f64), k: usize) -> f64 {
        let integer = |lift: f64| (1.0 + self.h) * lift.max(self.canonical_lift) + 0.5;
        let weight = |lift: f64| self.n * self.t_1 / 2.0 + self.t_1 * self.n * integer(lift);
        eps_b * weight(lift_a)
            + eps_a * weight(lift_b)
            + self.n * eps_a * eps_b
            + self.t_1 * (1.0 + self.h + self.h * self.h) * (-(k as f64)).exp2()
    }
}

/// Asserts that `res`, the product of `a` and `b` at its precision under the secret `sk` of
/// [`EncryptionTestOps::secret`](super::encryption::EncryptionTestOps::secret), keeps the noise
/// budget [`ProductNoiseModel`] guarantees from the measured budgets and lifts of its operands.
pub(crate) fn assert_product_within_model<BE>(
    module: &Module<BE>,
    res: &GBFVCiphertextOwned<BE>,
    (a, b): (&GBFVCiphertextOwned<BE>, &GBFVCiphertextOwned<BE>),
    sk: &GLWESecretPrepared<BE::OwnedBuf, BE>,
    context: &str,
) where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let ptxt_mod: &GBFVPlaintextModulus = res.ptxt_mod().expect("a product records t");
    let model: ProductNoiseModel = ProductNoiseModel::new(ptxt_mod, &res.glwe_layout());
    let operand = |ct: &GBFVCiphertextOwned<BE>| {
        (
            Host::noise_bound(noise_budget(module, ct, sk)),
            HostCiphertext::lift::<BE>(ct),
        )
    };
    let k: usize = res.k().as_usize();
    let want: f64 = Host::guaranteed_budget(model.product(operand(a), operand(b), k), ptxt_mod, k);
    let budget: f64 = noise_budget(module, res, sk);
    assert!(
        budget >= want - 1e-9,
        "{context}: the product keeps a budget of {budget} bits, below the {want} of its model"
    );
}

/// Multiplications, squares and their preparations of the tests, each on exactly its query, and
/// ciphertext copies.
pub(crate) trait MulTestOps<BE: Backend> {
    /// `pt` reduced modulo `t` and prepared through `ptxt_mod`, in an arena of exactly its query.
    fn prepare_plaintext(
        &self,
        pt: &GBFVPlaintextOwned<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    ) -> GBFVRightOperandPrepared<BE>
    where
        BE: GBFVMulImpl,
        Module<BE>: GBFVRightOperandPreparedFactory<BE>;

    /// Computes `dst = a pt`, in an arena of exactly its query.
    fn mul_pt_into(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        pt: &GBFVRightOperandPrepared<BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl;

    /// Computes `dst *= pt`, in an arena of exactly its query.
    fn mul_pt_assign(&self, dst: &mut GBFVCiphertextOwned<BE>, pt: &GBFVRightOperandPrepared<BE>) -> Result<()>
    where
        BE: GBFVMulImpl;

    /// Computes `dst = a b`, in an arena of exactly its query.
    fn mul_into(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        b: &GBFVCiphertextOwned<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl;

    /// Computes `dst *= a`, in an arena of exactly its query.
    fn mul_assign(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl;

    /// `a` prepared through `ptxt_mod` as a factor of ciphertext multiplications, in an arena of
    /// exactly its query.
    fn prepare_ciphertext(
        &self,
        a: &GBFVCiphertextOwned<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    ) -> GBFVLeftOperandPrepared<BE>
    where
        BE: GBFVMulImpl,
        Module<BE>: GBFVLeftOperandPreparedFactory<BE>;

    /// Computes `dst = a b`, `b` prepared through `ptxt_mod`, in an arena of exactly its query.
    fn mul_prepared_into(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        b: &GBFVLeftOperandPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl;

    /// Computes `dst *= b`, `b` prepared through `ptxt_mod`, in an arena of exactly its query.
    fn mul_prepared_assign(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        b: &GBFVLeftOperandPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl;

    /// Computes `dst = a^2`, in an arena of exactly its query.
    fn square_into(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl;

    /// Computes `dst = dst^2`, in an arena of exactly its query.
    fn square_assign(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl;

    /// A copy of `ct`: its digits, uploaded into a ciphertext of its layout, its canonical flag, its
    /// plaintext modulus and its noise estimate, which a copy shares.
    fn copy_ciphertext(&self, ct: &GBFVCiphertextOwned<BE>) -> GBFVCiphertextOwned<BE>
    where
        BE: Backend<ZnxWord = i64>,
        Module<BE>: GBFVCiphertextAlloc<BE>;
}

impl<BE: Backend> MulTestOps<BE> for Module<BE> {
    fn prepare_plaintext(
        &self,
        pt: &GBFVPlaintextOwned<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    ) -> GBFVRightOperandPrepared<BE>
    where
        BE: GBFVMulImpl,
        Module<BE>: GBFVRightOperandPreparedFactory<BE>,
    {
        let mut res: GBFVRightOperandPrepared<BE> = self.gbfv_right_operand_prepared_alloc_from_infos(ptxt_mod);
        with_scratch::<BE, _>(self.gbfv_right_operand_prepare_tmp_bytes(pt, ptxt_mod), |scratch| {
            self.gbfv_right_operand_prepare(&mut res, pt, ptxt_mod, scratch)
        })
        .unwrap();
        assert_eq!(res.ptxt_mod(), ptxt_mod.ptxt_mod(), "the prepared plaintext records t");
        res
    }

    fn mul_pt_into(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        pt: &GBFVRightOperandPrepared<BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl,
    {
        with_scratch::<BE, _>(self.gbfv_mul_pt_tmp_bytes(&*dst, a, pt), |scratch| {
            self.gbfv_mul_pt(dst, a, pt, scratch)
        })
    }

    fn mul_pt_assign(&self, dst: &mut GBFVCiphertextOwned<BE>, pt: &GBFVRightOperandPrepared<BE>) -> Result<()>
    where
        BE: GBFVMulImpl,
    {
        with_scratch::<BE, _>(self.gbfv_mul_pt_tmp_bytes(&*dst, &*dst, pt), |scratch| {
            self.gbfv_mul_pt_assign(dst, pt, scratch)
        })
    }

    fn mul_into(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        b: &GBFVCiphertextOwned<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl,
    {
        with_scratch::<BE, _>(self.gbfv_mul_tmp_bytes(&*dst, a, b, ptxt_mod, tsk), |scratch| {
            self.gbfv_mul(dst, a, b, ptxt_mod, tsk, scratch)
        })
    }

    fn mul_assign(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl,
    {
        with_scratch::<BE, _>(self.gbfv_mul_tmp_bytes(&*dst, &*dst, a, ptxt_mod, tsk), |scratch| {
            self.gbfv_mul_assign(dst, a, ptxt_mod, tsk, scratch)
        })
    }

    fn prepare_ciphertext(
        &self,
        a: &GBFVCiphertextOwned<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    ) -> GBFVLeftOperandPrepared<BE>
    where
        BE: GBFVMulImpl,
        Module<BE>: GBFVLeftOperandPreparedFactory<BE>,
    {
        let mut res: GBFVLeftOperandPrepared<BE> = self.gbfv_left_operand_prepared_alloc_from_infos(a, ptxt_mod);
        with_scratch::<BE, _>(self.gbfv_left_operand_prepare_tmp_bytes(a, ptxt_mod), |scratch| {
            self.gbfv_left_operand_prepare(&mut res, a, ptxt_mod, scratch)
        })
        .unwrap();
        assert_eq!(res.ptxt_mod(), a.ptxt_mod(), "the prepared ciphertext records t");
        res
    }

    fn mul_prepared_into(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        b: &GBFVLeftOperandPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl,
    {
        with_scratch::<BE, _>(self.gbfv_mul_prepared_tmp_bytes(&*dst, a, b, ptxt_mod, tsk), |scratch| {
            self.gbfv_mul_prepared(dst, a, b, tsk, scratch)
        })
    }

    fn mul_prepared_assign(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        b: &GBFVLeftOperandPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl,
    {
        with_scratch::<BE, _>(self.gbfv_mul_prepared_tmp_bytes(&*dst, &*dst, b, ptxt_mod, tsk), |scratch| {
            self.gbfv_mul_prepared_assign(dst, b, tsk, scratch)
        })
    }

    fn square_into(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl,
    {
        with_scratch::<BE, _>(self.gbfv_square_tmp_bytes(&*dst, a, ptxt_mod, tsk), |scratch| {
            self.gbfv_square(dst, a, ptxt_mod, tsk, scratch)
        })
    }

    fn square_assign(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl,
    {
        with_scratch::<BE, _>(self.gbfv_square_tmp_bytes(&*dst, &*dst, ptxt_mod, tsk), |scratch| {
            self.gbfv_square_assign(dst, ptxt_mod, tsk, scratch)
        })
    }

    fn copy_ciphertext(&self, ct: &GBFVCiphertextOwned<BE>) -> GBFVCiphertextOwned<BE>
    where
        BE: Backend<ZnxWord = i64>,
        Module<BE>: GBFVCiphertextAlloc<BE>,
    {
        let mut res: GBFVCiphertextOwned<BE> = self.gbfv_ciphertext_alloc_from_infos(&ct.glwe_layout());
        HostCiphertext::upload_digits::<BE>(&mut res, &HostCiphertext::digits::<BE>(ct));
        GLWEToBackendMut::<BE>::set_canonical(&mut res, GLWEToBackendRef::<BE>::is_canonical(ct));
        GLWEToBackendMut::<BE>::set_noise(&mut res, ct.noise());
        if let Some(t) = ct.ptxt_mod() {
            res.set_ptxt_mod(t.clone());
        }
        res
    }
}
