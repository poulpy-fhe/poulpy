//! Reference GBFV encryption and decryption, composed of core operations.
//!
//! Encryption is the core secret-key encryption of the message scaled by the inverse of `t`
//! on the torus; decryption is the core decryption, a core product by `t` and a
//! normalization into the plaintext. Every step runs on the backend, from the context the
//! prepared plaintext modulus holds, whose operands no call transforms again.

#![allow(clippy::too_many_arguments)]

use anyhow::Result;
use poulpy_core::{
    GLWEDecrypt, GLWEEncryptSk, GLWEMulPreparedPlainSum, GLWENormalize, ScratchArenaTakeGLWEPlaintext,
    api::{GLWEBytesOf, GLWEPlaintextBytesOf},
    glwe_left_operand_prepare, glwe_left_operand_prepare_tmp_bytes, glwe_right_operand_prepare,
    glwe_right_operand_prepare_tmp_bytes,
    layouts::{
        GLWEInfos, GLWEPlaintextLayout, GLWESecretPreparedToBackendRef, GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos,
        LWEInfos,
    },
};
use poulpy_hal::{
    api::{
        CnvOps, CnvPVecBytesOf, ModuleN, ScratchArenaTakeCnvPVecL, ScratchArenaTakeCnvPVecR, VecZnxNormalize,
        VecZnxNormalizeTmpBytes,
    },
    layouts::{Backend, Module, PrepareHint, ScratchArena},
    source::Source,
};

use crate::layouts::{
    GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextToBackendMut,
    GBFVPlaintextToBackendRef, SetGBFVInfos,
    validation::{check_decryption_operands, check_encryption_operands, check_scratch},
};

/// Reference bodies of [`GBFVEncryptionImpl`](crate::oep::GBFVEncryptionImpl), which
/// [`impl_gbfv_encryption_reference_full!`](crate::impl_gbfv_encryption_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVEncryptionReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_encrypt_sk_reference`]: the scaled message beside the larger
    /// of its product and the core encryption.
    fn gbfv_encrypt_sk_tmp_bytes_reference<C, P>(
        &self,
        ct_infos: &C,
        pt_infos: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    ) -> usize
    where
        C: GLWEInfos,
        P: GLWEInfos,
        Self: GLWEEncryptSk<BE>
            + GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + GLWEPlaintextBytesOf<BE>
            + Sized,
    {
        BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&ptxt_mod.scaled_layout()))
            .checked_add(scale_tmp_bytes(self, pt_infos, ptxt_mod).max(self.glwe_encrypt_sk_tmp_bytes(ct_infos)))
            .expect("gbfv encryption: scratch size overflows usize")
    }

    /// Encrypts the plaintext `pt` under `ptxt_mod` and `sk`: the core secret-key encryption
    /// of `round_k(pt tau)`, the product of the plaintext, an integer polynomial, by the
    /// inverse of `t` on the torus, normalized at the precision `k` of `ct`, and `ct` records
    /// `t`. The product is `glwe_mul_prepared_plain_sum` of the prepared `tau` and of `pt`
    /// prepared as a right operand on its encoded limbs, which is `glwe_mul_plain` of `tau`
    /// and `pt`, bit for bit. The arena is wiped, as it held the scaled message. Refuses,
    /// before the first draw, the operands
    /// [`GBFVEncryptOps::gbfv_encrypt_sk`](crate::api::GBFVEncryptOps::gbfv_encrypt_sk)
    /// documents.
    fn gbfv_encrypt_sk_reference<C, P, S>(
        &self,
        ct: &mut C,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        C: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        P: GBFVPlaintextToBackendRef<BE>,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
        Self: ModuleN
            + GLWEEncryptSk<BE>
            + GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + GLWEPlaintextBytesOf<BE>
            + Sized,
    {
        let recorded = check_encryption_operands(self.n(), &*ct, sk, pt, ptxt_mod, BE::MIN_DEGREE)?.clone();
        let tmp_bytes: usize = self.gbfv_encrypt_sk_tmp_bytes_reference(&*ct, pt, ptxt_mod);
        check_scratch("gbfv encryption", tmp_bytes, scratch.available())?;
        {
            let (mut scaled, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(&ptxt_mod.scaled_layout());
            scale(self, &mut scaled, pt, ptxt_mod, &mut rest.borrow());
            self.glwe_encrypt_sk(ct, &scaled, sk, source_xe, source_xa, &mut rest);
        }
        scratch.wipe(tmp_bytes);
        ct.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Scratch of [`Self::gbfv_decrypt_reference`]: the phase beside the larger of the core
    /// decryption and the product by `t` with its output and normalization.
    fn gbfv_decrypt_tmp_bytes_reference<C>(&self, ct_infos: &C, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        C: GLWEInfos,
        Self: GLWEDecrypt<BE>
            + GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + GLWEPlaintextBytesOf<BE>
            + Sized
            + VecZnxNormalizeTmpBytes,
    {
        let phase: GLWEPlaintextLayout = phase_layout(ct_infos);
        let x: GLWEPlaintextLayout = ptxt_mod.t_layout();
        let phase_size: usize = phase.size();
        let phase_prepared: usize = self.cnv_pvec_left_bytes_of(phase.n().as_usize(), 1, phase_size, PrepareHint::OneShot);
        let steps: usize = glwe_left_operand_prepare_tmp_bytes(self, phase_size, &phase)
            .max(self.glwe_mul_prepared_plain_sum_tmp_bytes(&x, phase_size, x.size()))
            .max(self.vec_znx_normalize_tmp_bytes());
        let product: usize = [
            BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&x)),
            BE::scratch_aligned(phase_prepared),
            steps,
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .expect("gbfv decryption: scratch size overflows usize");
        BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&phase))
            .checked_add(self.glwe_decrypt_tmp_bytes(ct_infos).max(product))
            .expect("gbfv decryption: scratch size overflows usize")
    }

    /// Decrypts `ct` under `sk` into `pt`, on the backend: the core decryption into a torus
    /// plaintext, the phase `y` at the precision of `ct`; `x = round(t y)`, the core
    /// `glwe_mul_prepared_plain_sum` of `y`, prepared as a left operand, by the prepared
    /// integer polynomial `t` of `ptxt_mod`, at the width of that polynomial, which is
    /// `glwe_mul_plain` of `y` and `t`, bit for bit; `x` written into `pt` by an exact
    /// normalization at the encoded width of `pt`; then the arena is wiped. Refuses, before
    /// decrypting, the operands
    /// [`GBFVDecryptOps::gbfv_decrypt`](crate::api::GBFVDecryptOps::gbfv_decrypt) documents.
    fn gbfv_decrypt_reference<P, C, S>(
        &self,
        pt: &mut P,
        ct: &C,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        sk: &S,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendMut<BE>,
        C: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
        Self: ModuleN
            + GLWEDecrypt<BE>
            + GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + GLWEPlaintextBytesOf<BE>
            + Sized
            + VecZnxNormalize<BE>
            + VecZnxNormalizeTmpBytes,
    {
        check_decryption_operands(self.n(), &*pt, ct, ptxt_mod, sk)?;
        let tmp_bytes: usize = self.gbfv_decrypt_tmp_bytes_reference(ct, ptxt_mod);
        check_scratch("gbfv decryption", tmp_bytes, scratch.available())?;
        {
            let (mut phase, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(&phase_layout(ct));
            self.glwe_decrypt(ct, &mut phase, sk, &mut rest.borrow());
            let (mut x, mut rest) = rest.take_glwe_plaintext_scratch(&ptxt_mod.t_layout());
            times_t(self, &mut x, &phase, ptxt_mod, &mut rest.borrow());
            let (x_base2k, x_k): (usize, usize) = (x.base2k().as_usize(), x.max_k().as_usize());
            let (pt_base2k, pt_k): (usize, usize) = (pt.base2k().as_usize(), pt.encoded_k().as_usize());
            let x = GLWEToBackendRef::<BE>::to_backend_ref(&x);
            let mut pt = GLWEToBackendMut::<BE>::to_backend_mut(pt);
            self.vec_znx_normalize(
                pt.data_mut(),
                pt_base2k,
                pt_k,
                x_k as i64 - pt_k as i64,
                0,
                x.data(),
                x_base2k,
                0,
                &mut rest,
            );
        }
        scratch.wipe(tmp_bytes);
        Ok(())
    }
}

/// The torus plaintext the decryption of a ciphertext of `ct_infos` writes.
fn phase_layout<C: GLWEInfos>(ct_infos: &C) -> GLWEPlaintextLayout {
    GLWEPlaintextLayout {
        n: ct_infos.n(),
        base2k: ct_infos.base2k(),
        k: ct_infos.k(),
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVEncryptionReference<BE> for Module<BE> {}

/// Scratch of [`scale`] for a plaintext of the layout of `pt_infos`.
pub(crate) fn scale_tmp_bytes<BE, M, P>(module: &M, pt_infos: &P, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE>,
    P: GLWEInfos,
{
    let pt_size: usize = pt_infos.size();
    let pt_prepared: usize = module.cnv_pvec_right_bytes_of(pt_infos.n().as_usize(), 1, pt_size, PrepareHint::OneShot);
    let product: usize = glwe_right_operand_prepare_tmp_bytes(module, pt_size, pt_infos)
        .max(module.glwe_mul_prepared_plain_sum_tmp_bytes(&ptxt_mod.scaled_layout(), ptxt_mod.tau_layout().size(), pt_size));
    BE::scratch_aligned(pt_prepared)
        .checked_add(product)
        .expect("gbfv encryption: scratch size overflows usize")
}

/// Writes `round_k(pt tau)` into `res`, a torus plaintext of the ciphertext layout: `pt`
/// prepared as a right operand, then one prepared product by `tau`.
pub(crate) fn scale<BE, M, R, P>(
    module: &M,
    res: &mut R,
    pt: &P,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + GLWENormalize<BE>,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    P: GBFVPlaintextToBackendRef<BE>,
{
    let pt_k: usize = pt.encoded_k().as_usize();
    let pt_size: usize = pt_k.div_ceil(ptxt_mod.base2k().as_usize());
    let (mut pt_prepared, mut rest) =
        scratch
            .borrow()
            .take_cnv_pvec_right_scratch(pt.n().as_usize(), 1, pt_size, PrepareHint::OneShot);
    glwe_right_operand_prepare(module, &mut pt_prepared, pt, pt_k, &mut rest.borrow());
    // The offset of an integer operand is its encoded width: the product keeps the scale of
    // the torus operand.
    module.glwe_mul_prepared_plain_sum(
        pt_k,
        res,
        &[ptxt_mod.tau()],
        ptxt_mod.tau_layout().size(),
        &[&pt_prepared],
        pt_size,
        &[1],
        ptxt_mod.base2k(),
        &mut rest,
    );
}

/// Scratch of [`times_t`] for a torus plaintext of the layout of `y_infos`.
pub(crate) fn times_t_tmp_bytes<BE, M, Y>(module: &M, y_infos: &Y, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE>,
    Y: GLWEInfos,
{
    let y_size: usize = y_infos.size();
    let y_prepared: usize = module.cnv_pvec_left_bytes_of(y_infos.n().as_usize(), 1, y_size, PrepareHint::OneShot);
    let product: usize = glwe_left_operand_prepare_tmp_bytes(module, y_size, y_infos)
        .max(module.glwe_mul_prepared_plain_sum_tmp_bytes(&ptxt_mod.t_layout(), y_size, ptxt_mod.t_layout().size()));
    BE::scratch_aligned(y_prepared)
        .checked_add(product)
        .expect("gbfv: scratch size overflows usize")
}

/// Writes `round(t y)` into `x`, an integer plaintext of the layout
/// [`t_layout`](GBFVPlaintextModulusPreparedInfos::t_layout): `y`, a torus plaintext at the
/// ciphertext degree and `base2k`, prepared as a left operand at its precision, then one
/// prepared product by `t` at the width of `t`.
pub(crate) fn times_t<BE, M, X, Y>(
    module: &M,
    x: &mut X,
    y: &Y,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + GLWENormalize<BE>,
    X: GLWEToBackendMut<BE> + GLWEInfos,
    Y: GLWEToBackendRef<BE> + GLWEInfos,
{
    let (y_k, y_size): (usize, usize) = (y.k().as_usize(), y.size());
    let (mut y_prepared, mut rest) =
        scratch
            .borrow()
            .take_cnv_pvec_left_scratch(y.n().as_usize(), 1, y_size, PrepareHint::OneShot);
    glwe_left_operand_prepare(module, &mut y_prepared, y, y_k, &mut rest.borrow());
    module.glwe_mul_prepared_plain_sum(
        0,
        x,
        &[&y_prepared],
        y_size,
        &[ptxt_mod.t()],
        ptxt_mod.t_layout().size(),
        &[1],
        ptxt_mod.base2k(),
        &mut rest,
    );
}
