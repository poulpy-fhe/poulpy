//! Reference GBFV encryption and decryption, composed of core operations.
//!
//! Encryption is a zero encryption, [`GBFVEncryptionReference::gbfv_add_pt_reference`] and a
//! normalization; decryption is the core decryption, a core product by `t` and a
//! normalization into the plaintext. Every step runs on the backend, from the context the
//! prepared plaintext modulus holds.

#![allow(clippy::too_many_arguments)]

use anyhow::Result;
use poulpy_core::{
    ComponentNoise, GLWEDecrypt, GLWEEncryptSk, GLWEMulPlain, GLWENormalize, GetDistribution, ScratchArenaTakeGLWEPlaintext,
    api::GLWEPlaintextBytesOf,
    layouts::{
        GLWEInfos, GLWEPlaintextLayout, GLWESecretPreparedToBackendRef, GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos,
        LWEInfos,
    },
};
use poulpy_hal::{
    api::{ModuleN, VecZnxAddAssign, VecZnxNormalize, VecZnxNormalizeTmpBytes},
    layouts::{Backend, Module, ScratchArena},
    source::Source,
};

use crate::layouts::{
    GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef, SetGBFVInfos,
    validation::{check_decryption_operands, check_encryption_operands, check_encryption_scratch},
};

pub trait GBFVEncryptionReference<BE: Backend<ZnxWord = i64>> {
    fn gbfv_encrypt_sk_tmp_bytes_reference<C, P>(
        &self,
        ct_infos: &C,
        pt_infos: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    ) -> usize
    where
        C: GLWEInfos,
        P: GLWEInfos,
        Self: GLWEEncryptSk<BE> + GLWEMulPlain<BE> + GLWENormalize<BE> + GLWEPlaintextBytesOf<BE>,
    {
        self.glwe_encrypt_sk_tmp_bytes(ct_infos)
            .max(self.gbfv_add_pt_tmp_bytes_reference(pt_infos, ptxt_mod))
            .max(self.glwe_normalize_tmp_bytes())
    }

    /// Encrypts the plaintext `pt` under `ptxt_mod` and `sk`: a zero encryption of
    /// `ct`, [`Self::gbfv_add_pt_reference`] and a normalization, the noise metadata of the
    /// zero encryption, and `ct` records `t`. Refuses, before the first draw, the operands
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
        Self: ModuleN + GLWEEncryptSk<BE> + GLWEMulPlain<BE> + GLWENormalize<BE> + GLWEPlaintextBytesOf<BE> + VecZnxAddAssign<BE>,
    {
        let recorded = check_encryption_operands(self.n(), &*ct, sk, pt, ptxt_mod, BE::MIN_DEGREE)?.clone();
        check_encryption_scratch(
            self.gbfv_encrypt_sk_tmp_bytes_reference(&*ct, pt, ptxt_mod),
            scratch.available(),
        )?;
        self.glwe_encrypt_zero_sk(ct, sk, source_xe, source_xa, &mut scratch.borrow());
        self.gbfv_add_pt_reference(ct, pt, ptxt_mod, scratch);
        self.glwe_normalize_assign(ct, &mut scratch.borrow());
        let noise = ComponentNoise::from_secret_at(*sk.to_backend_ref().dist(), ct.k(), ct.rank().as_usize());
        ct.set_noise(Some(noise));
        ct.set_ptxt_mod(recorded);
        Ok(())
    }

    fn gbfv_add_pt_tmp_bytes_reference<P>(&self, pt_infos: &P, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        P: GLWEInfos,
        Self: GLWEMulPlain<BE> + GLWEPlaintextBytesOf<BE>,
    {
        let scaled = ptxt_mod.scaled_layout();
        BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&scaled))
            .checked_add(self.glwe_mul_plain_tmp_bytes(&scaled, ptxt_mod.tau(), pt_infos))
            .expect("gbfv encryption: scratch size overflows usize")
    }

    /// Adds `pt / t` to the body of `ct`, on operands [`Self::gbfv_encrypt_sk_reference`]
    /// validated: the product `pt tau mod 1` of the plaintext, an integer polynomial, by the
    /// inverse of `t` on the torus, normalized at the precision `k` of `ct`, which rounds it
    /// to `k` bits, then added limb by limb to column 0. Leaves `ct` flag-clear.
    fn gbfv_add_pt_reference<C, P>(
        &self,
        ct: &mut C,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        C: GLWEToBackendMut<BE>,
        P: GBFVPlaintextToBackendRef<BE>,
        Self: GLWEMulPlain<BE> + VecZnxAddAssign<BE>,
    {
        let (mut scaled, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(&ptxt_mod.scaled_layout());
        // The offset of an integer operand is its encoded width: the product keeps the scale
        // of the torus operand.
        self.glwe_mul_plain(pt.encoded_k().as_usize(), &mut scaled, ptxt_mod.tau(), pt, &mut rest);
        {
            let scaled = GLWEToBackendRef::<BE>::to_backend_ref(&scaled);
            let mut ct = GLWEToBackendMut::<BE>::to_backend_mut(ct);
            self.vec_znx_add_assign(ct.data_mut(), 0, scaled.data(), 0);
        }
        ct.set_canonical(false);
    }

    fn gbfv_decrypt_tmp_bytes_reference<C>(&self, ct_infos: &C, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        C: GLWEInfos,
        Self: GLWEDecrypt<BE> + GLWEMulPlain<BE> + GLWEPlaintextBytesOf<BE> + VecZnxNormalizeTmpBytes,
    {
        let phase: GLWEPlaintextLayout = phase_layout(ct_infos);
        let product: usize = BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(ptxt_mod.t()))
            .checked_add(
                self.glwe_mul_plain_tmp_bytes(ptxt_mod.t(), &phase, ptxt_mod.t())
                    .max(self.vec_znx_normalize_tmp_bytes()),
            )
            .expect("gbfv decryption: scratch size overflows usize");
        BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&phase))
            .checked_add(self.glwe_decrypt_tmp_bytes(ct_infos).max(product))
            .expect("gbfv decryption: scratch size overflows usize")
    }

    /// Decrypts `ct` under `sk` into `pt`, on the backend: the core decryption into a torus
    /// plaintext, the phase `y` at the precision of `ct`; `x = round(t y)`, the core
    /// `glwe_mul_plain` of `y` by the integer polynomial `t` of `ptxt_mod`, at the width of
    /// that polynomial; `x` written into `pt` by an exact normalization at the encoded width
    /// of `pt`; then the arena is wiped. Refuses, before decrypting, the operands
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
            + GLWEMulPlain<BE>
            + GLWEPlaintextBytesOf<BE>
            + VecZnxNormalize<BE>
            + VecZnxNormalizeTmpBytes,
    {
        check_decryption_operands(self.n(), &*pt, ct, ptxt_mod, sk)?;
        let tmp_bytes: usize = self.gbfv_decrypt_tmp_bytes_reference(ct, ptxt_mod);
        check_encryption_scratch(tmp_bytes, scratch.available())?;
        {
            let (mut phase, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(&phase_layout(ct));
            self.glwe_decrypt(ct, &mut phase, sk, &mut rest.borrow());
            let (mut x, mut rest) = rest.take_glwe_plaintext_scratch(ptxt_mod.t());
            self.glwe_mul_plain(0, &mut x, &phase, ptxt_mod.t(), &mut rest.borrow());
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
