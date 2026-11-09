//! Reference GBFV encryption and decryption, composed of core operations.
//!
//! Encryption is a zero encryption, [`GBFVEncryptionReference::gbfv_add_pt_reference`] and a
//! normalization; decryption is the core decryption and
//! [`GBFVEncryptionReference::gbfv_extract_pt_reference`], whose product by `t` and rounding
//! are a core product. The check that a plaintext is flattened and the flattening after
//! decryption run on the host, on big integers: they are the scheme-specific normalization
//! of plaintexts.

#![allow(clippy::too_many_arguments)]

use anyhow::{Result, ensure};
use dashu_int::IBig;
use poulpy_core::{
    ComponentNoise, GLWEDecrypt, GLWEEncryptSk, GLWEMulPlain, GLWENormalize, GetDistribution, ScratchArenaTakeGLWEPlaintext,
    api::GLWEPlaintextBytesOf,
    layouts::{
        GLWEInfos, GLWEPlaintextLayout, GLWESecretPreparedToBackendRef, GLWEToBackendMut, GLWEToBackendRef, LWEInfos,
        TorusPrecision,
    },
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

    fn gbfv_decrypt_tmp_bytes_reference<C, P>(&self, ct_infos: &C, pt_infos: &P) -> usize
    where
        C: GLWEInfos,
        P: GLWEInfos,
        Self: GLWEDecrypt<BE> + GLWEMulPlain<BE> + GLWEPlaintextBytesOf<BE>,
    {
        let phase: GLWEPlaintextLayout = phase_layout(ct_infos);
        BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&phase))
            .checked_add(
                self.glwe_decrypt_tmp_bytes(ct_infos)
                    .max(self.gbfv_extract_pt_tmp_bytes_reference(&phase, pt_infos)),
            )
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
        Self: ModuleN + GLWEDecrypt<BE> + GLWEMulPlain<BE> + GLWEPlaintextBytesOf<BE>,
    {
        let ptxt_mod = check_decryption_operands(self.n(), &*pt, ct, sk)?;
        let tmp_bytes: usize = self.gbfv_decrypt_tmp_bytes_reference(ct, &*pt);
        check_encryption_scratch(tmp_bytes, scratch.available())?;
        {
            let (mut phase, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(&phase_layout(ct));
            self.glwe_decrypt(ct, &mut phase, sk, &mut rest.borrow());
            self.gbfv_extract_pt_reference(pt, &phase, ptxt_mod, &mut rest)?;
        }
        scratch.wipe(tmp_bytes);
        Ok(())
    }

    fn gbfv_extract_pt_tmp_bytes_reference<A, P>(&self, phase_infos: &A, pt_infos: &P) -> usize
    where
        A: GLWEInfos,
        P: GLWEInfos,
        Self: GLWEMulPlain<BE> + GLWEPlaintextBytesOf<BE>,
    {
        let scaled: GLWEPlaintextLayout = scaled_layout(phase_infos, pt_infos);
        (2 * BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&scaled)))
            .checked_add(self.glwe_mul_plain_tmp_bytes(&scaled, phase_infos, &scaled))
            .expect("gbfv decryption: scratch size overflows usize")
    }

    /// Writes into `pt` the flattened message of the decrypted `phase`, on operands
    /// [`Self::gbfv_decrypt_reference`] validated: `x = round(t phase)`, then
    /// `pt = flatten(x)`, the representative of `x` modulo `t` that
    /// [`GBFVPlaintextModulus::flatten`] returns.
    ///
    /// The product and its rounding run on the backend, with the core `glwe_mul_plain`: with
    /// `E` the encoded width of `pt` rounded up to a multiple of the digit width of `phase`,
    /// `t` is uploaded as an integer polynomial of width `E`, and the product at offset 0,
    /// `t phase / 2^E`, normalized at precision `E`, holds `x / 2^E`. The phase in balanced
    /// digits is its centered lift, so `|x_i| <= |t|_1 / 2 < 2^(E - 1)` and `x` is exact.
    /// Only the flattening runs on the host, on big integers: `x` is downloaded and `pt`
    /// uploaded once each.
    fn gbfv_extract_pt_reference<P, A>(
        &self,
        pt: &mut P,
        phase: &A,
        ptxt_mod: &GBFVPlaintextModulus,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendMut<BE>,
        A: GLWEToBackendRef<BE> + GLWEInfos,
        Self: GLWEMulPlain<BE>,
    {
        let scaled: GLWEPlaintextLayout = scaled_layout(phase, &*pt);
        let n: usize = scaled.n.as_usize();
        let (mut t, rest) = scratch.borrow().take_glwe_plaintext_scratch(&scaled);
        let (mut x, mut rest) = rest.take_glwe_plaintext_scratch(&scaled);
        let mut t_embedded: Vec<IBig> = vec![IBig::ZERO; n];
        let stride: usize = n / ptxt_mod.n();
        for (index, &c) in ptxt_mod.ptxt_mod().iter().enumerate() {
            t_embedded[index * stride] = IBig::from(c);
        }
        upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut t), &t_embedded);
        self.glwe_mul_plain(0, &mut x, phase, &t, &mut rest);
        let (x, _): (Vec<IBig>, usize) = download_coeffs::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(&x));
        upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(pt), &ptxt_mod.flatten(&x)?);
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

/// The layout of `t` and of `t phase / 2^E` in the extraction: the degree and digit width of
/// the phase, and `E`, the width of `pt` rounded up to whole digits.
fn scaled_layout<A: GLWEInfos, P: GLWEInfos>(phase_infos: &A, pt_infos: &P) -> GLWEPlaintextLayout {
    let base2k: usize = phase_infos.base2k().as_usize();
    GLWEPlaintextLayout {
        n: phase_infos.n(),
        base2k: phase_infos.base2k(),
        k: TorusPrecision(pt_infos.max_k().as_usize().next_multiple_of(base2k) as u32),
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
