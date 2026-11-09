//! Reference GBFV encryption and decryption, composed of core operations.
//!
//! Encryption is a zero encryption, [`GBFVEncryptionReference::gbfv_add_pt_reference`] and a
//! normalization; decryption is the core decryption and
//! [`GBFVEncryptionReference::gbfv_extract_pt_reference`]. The checks that a plaintext is
//! flattened and the flattening after decryption run on the host, on big integers: they are
//! the scheme-specific normalization of plaintexts.

#![allow(clippy::too_many_arguments)]

use anyhow::{Result, ensure};
use dashu_int::{IBig, ops::DivEuclid};
use poulpy_core::{
    ComponentNoise, GLWEDecrypt, GLWEEncryptSk, GLWEMulPlain, GLWENormalize, GetDistribution, ScratchArenaTakeGLWEPlaintext,
    api::GLWEPlaintextBytesOf,
    layouts::{GLWEInfos, GLWESecretPreparedToBackendRef, GLWEToBackendMut, GLWEToBackendRef},
};
use poulpy_hal::{
    api::{ModuleN, VecZnxAddAssign},
    layouts::{Backend, Module, ScratchArena},
    source::Source,
};

use crate::layouts::{
    GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef,
    SetGBFVInfos,
    coeffs::{download_coeffs, upload_coeffs},
    negacyclic_mul,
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

    /// Encrypts the flattened plaintext `pt` under `ptxt_mod` and `sk`: a zero encryption of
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
        check_encryption_operands(self.n(), &*ct, sk, pt, ptxt_mod, BE::MIN_DEGREE)?;
        check_flattened::<BE, P>(pt, ptxt_mod.ptxt_mod())?;
        check_encryption_scratch(
            self.gbfv_encrypt_sk_tmp_bytes_reference(&*ct, pt, ptxt_mod),
            scratch.available(),
        )?;
        self.glwe_encrypt_zero_sk(ct, sk, source_xe, source_xa, &mut scratch.borrow());
        self.gbfv_add_pt_reference(ct, pt, ptxt_mod, scratch);
        self.glwe_normalize_assign(ct, &mut scratch.borrow());
        let noise = ComponentNoise::from_secret_at(*sk.to_backend_ref().dist(), ct.k(), ct.rank().as_usize());
        ct.set_noise(Some(noise));
        ct.set_ptxt_mod(ptxt_mod.ptxt_mod().clone());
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

    fn gbfv_decrypt_tmp_bytes_reference<C>(&self, ct_infos: &C) -> usize
    where
        C: GLWEInfos,
        Self: GLWEDecrypt<BE> + GLWEPlaintextBytesOf<BE>,
    {
        BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(ct_infos))
            .checked_add(self.glwe_decrypt_tmp_bytes(ct_infos))
            .expect("gbfv decryption: scratch size overflows usize")
    }

    /// Decrypts `ct` under `sk` into `pt`: the core decryption into a torus plaintext and
    /// [`Self::gbfv_extract_pt_reference`] under the plaintext modulus `ct` records, then the
    /// arena is wiped. Refuses, before decrypting, the operands
    /// [`GBFVDecryptOps::gbfv_decrypt`](crate::api::GBFVDecryptOps::gbfv_decrypt) documents.
    fn gbfv_decrypt_reference<P, C, S>(&self, pt: &mut P, ct: &C, sk: &S, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        P: GBFVPlaintextToBackendMut<BE>,
        C: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
        Self: ModuleN + GLWEDecrypt<BE> + GLWEPlaintextBytesOf<BE>,
    {
        let ptxt_mod = check_decryption_operands(self.n(), &*pt, ct, sk)?;
        let tmp_bytes: usize = self.gbfv_decrypt_tmp_bytes_reference(ct);
        check_encryption_scratch(tmp_bytes, scratch.available())?;
        {
            let (mut phase, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(ct);
            self.glwe_decrypt(ct, &mut phase, sk, &mut rest);
            self.gbfv_extract_pt_reference(pt, &phase, ptxt_mod)?;
        }
        scratch.wipe(tmp_bytes);
        Ok(())
    }

    /// Writes into `pt` the flattened message of the decrypted `phase`: with `y` the
    /// coefficients of `phase` read as integers at its width `B`, `x = round(t y / 2^B)` and
    /// `pt = flatten(x)`, the representative of `x` modulo `t` that
    /// [`GBFVPlaintextModulus::flatten`] returns. Downloads the phase and uploads `pt` once
    /// each; the arithmetic runs on the host, on big integers.
    fn gbfv_extract_pt_reference<P, A>(&self, pt: &mut P, phase: &A, ptxt_mod: &GBFVPlaintextModulus) -> Result<()>
    where
        P: GBFVPlaintextToBackendMut<BE>,
        A: GLWEToBackendRef<BE>,
    {
        let (y, width): (Vec<IBig>, usize) = download_coeffs::<BE>(&phase.to_backend_ref());
        let t: Vec<IBig> = ptxt_mod.ptxt_mod().iter().map(|&c| IBig::from(c)).collect();
        let half: IBig = IBig::ONE << (width - 1);
        let scale: IBig = IBig::ONE << width;
        let x: Vec<IBig> = negacyclic_mul(&y, &t)
            .into_iter()
            .map(|u| (u + &half).div_euclid(&scale))
            .collect();
        upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(pt), &ptxt_mod.flatten(&x)?);
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVEncryptionReference<BE> for Module<BE> {}

/// Refuses a plaintext that is not flattened modulo `t`: downloads it once and compares it
/// with [`GBFVPlaintextModulus::flatten`] on the host.
fn check_flattened<BE, P>(pt: &P, ptxt_mod: &GBFVPlaintextModulus) -> Result<()>
where
    BE: Backend<ZnxWord = i64>,
    P: GBFVPlaintextToBackendRef<BE>,
{
    let (m, _): (Vec<IBig>, usize) = download_coeffs::<BE>(&pt.to_backend_ref());
    let flat: Vec<IBig> = ptxt_mod.flatten(&m)?;
    // `flatten` answers at `max(deg m, deg t)`; `m` stands for its embedding there.
    let stride: usize = flat.len() / m.len();
    let flattened: bool = flat.iter().enumerate().all(|(index, value)| {
        if index % stride == 0 {
            *value == m[index / stride]
        } else {
            *value == IBig::ZERO
        }
    });
    ensure!(flattened, "gbfv encryption: plaintext is not flattened modulo t");
    Ok(())
}
