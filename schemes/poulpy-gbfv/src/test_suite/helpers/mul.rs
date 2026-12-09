//! Multiplications, squares and their preparations, each on exactly its query, and the negacyclic product
//! they are checked against.

use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::{
    layouts::{GLWEInfos, GLWESecretPrepared, GLWETensorKeyPrepared, GLWEToBackendMut, GLWEToBackendRef, LWEInfos},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::{GBFVLeftOperandPreparedFactory, GBFVMulOps, GBFVRightOperandPreparedFactory},
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVLeftOperandPrepared, GBFVPlaintextModulus,
        GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextOwned, GBFVRightOperandPrepared,
        SetGBFVInfos,
    },
    oep::{GBFVEncryptionImpl, GBFVMulImpl},
    test_suite::helpers::{
        Host, HostCiphertext,
        encryption::{CT_BASE2K, GBFVEncryptionTestModule, noise_budget},
        noise_model::{ModelNoise, NoiseModel, assert_within_model},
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

/// Asserts that `res`, under the secret `sk`, keeps the noise budget of `model` for the product
/// of the modeled operands `a` and `b`, the square of `a` for `b = None`, of precision
/// `operands_k`, by the tensor key `tsk` through `ptxt_mod`, within
/// [`NOISE_SLACK_BITS`](super::noise_model::NOISE_SLACK_BITS), and returns the margin.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assert_product_within_model<BE>(
    module: &Module<BE>,
    res: &GBFVCiphertextOwned<BE>,
    model: &NoiseModel,
    (a, b): (&ModelNoise, Option<&ModelNoise>),
    operands_k: usize,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    sk: &GLWESecretPrepared<BE::OwnedBuf, BE>,
    context: &str,
) -> f64
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let t_k: usize = ptxt_mod.t_k().as_usize();
    let k: usize = res.k().as_usize();
    let noise: ModelNoise = model.product(a, b, k, model.product_errors(tsk, t_k, operands_k));
    let t: &GBFVPlaintextModulus = ptxt_mod.ptxt_mod().expect("the plaintext modulus is prepared");
    assert_within_model(model, &noise, k, noise_budget(module, res, t, sk), context)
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
        assert_eq!(
            res.ptxt_mod_id(),
            ptxt_mod.ptxt_mod().map(|t| t.id()),
            "the prepared plaintext records t"
        );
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
        assert_eq!(res.ptxt_mod_id(), a.ptxt_mod_id(), "the prepared ciphertext records t");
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
        if let Some(id) = ct.ptxt_mod_id() {
            res.set_ptxt_mod_id(id);
        }
        res
    }
}
