//! Reference GBFV encryption and decryption, composed of core operations.
//!
//! Encryption is the core secret-key encryption of the message scaled by the inverse of `t`
//! on the torus; decryption is the core decryption, a core product by `t` and a
//! normalization into the plaintext. Every step runs on the backend, from the context the
//! prepared plaintext modulus holds, whose operands no call transforms again.

#![allow(clippy::too_many_arguments)]

use anyhow::{Result, ensure};
use dashu_int::{IBig, ops::RemEuclid};
use poulpy_core::{
    GLWECopy, GLWEDecrypt, GLWEEncryptSk, GLWEMulPreparedPlainSum, GLWENormalize, ScratchArenaTakeGLWEPlaintext,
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

use crate::{
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared,
        GBFVPlaintextModulusPreparedInfos, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef, SPARSE_T_MAX_TERMS,
        validation::{check_decryption_operands, check_encryption_operands, check_scratch},
    },
    reference::host::{HostPlaintexts, staged_bytes},
};

/// Reference bodies of [`GBFVEncryptionImpl`](crate::oep::GBFVEncryptionImpl), which
/// [`impl_gbfv_encryption_reference_full!`](crate::impl_gbfv_encryption_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVEncryptionReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_encrypt_sk_reference`] for a ciphertext of the layout of
    /// `ct_infos`, a plaintext of the layout of `pt_infos` and a plaintext modulus prepared at
    /// the layout of `ptxt_mod_infos`: the scaled message beside the larger of its product and
    /// the core encryption.
    fn gbfv_encrypt_sk_tmp_bytes_reference<C, P, M>(&self, ct_infos: &C, pt_infos: &P, ptxt_mod_infos: &M) -> usize
    where
        C: GLWEInfos,
        P: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        Self: GLWEEncryptSk<BE>
            + GLWEMulPreparedPlainSum<BE>
            + CnvOps<BE>
            + CnvPVecBytesOf
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + GLWEPlaintextBytesOf<BE>
            + Sized,
    {
        BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&ptxt_mod_infos.scaled_layout()))
            .checked_add(scale_tmp_bytes(self, pt_infos, ptxt_mod_infos).max(self.glwe_encrypt_sk_tmp_bytes(ct_infos)))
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
        C: GBFVCiphertextToBackendMut<BE>,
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
        let recorded = check_encryption_operands(self.n(), &*ct, sk, pt, ptxt_mod)?.id();
        let tmp_bytes: usize = self.gbfv_encrypt_sk_tmp_bytes_reference(&*ct, pt, ptxt_mod);
        check_scratch("gbfv encryption", tmp_bytes, scratch.available())?;
        {
            let (mut scaled, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(&ptxt_mod.scaled_layout());
            scale(self, &mut scaled, pt, ptxt_mod, &mut rest.borrow());
            self.glwe_encrypt_sk(ct, &scaled, sk, source_xe, source_xa, &mut rest);
        }
        scratch.wipe(tmp_bytes);
        ct.set_ptxt_mod_id(recorded);
        Ok(())
    }

    /// Scratch of [`Self::gbfv_decrypt_reference`] for a ciphertext of the layout of `ct_infos`
    /// and a plaintext modulus prepared at the layout of `ptxt_mod_infos`: the phase beside the
    /// larger of the core decryption and the product by `t`'s output beside the larger of that
    /// product and the normalization.
    fn gbfv_decrypt_tmp_bytes_reference<C, M>(&self, ct_infos: &C, ptxt_mod_infos: &M) -> usize
    where
        C: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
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
        let phase: GLWEPlaintextLayout = ptxt_mod_infos.scaled_layout();
        let product: usize = BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&ptxt_mod_infos.t_layout()))
            .checked_add(times_t_tmp_bytes(self, &phase, ptxt_mod_infos).max(self.vec_znx_normalize_tmp_bytes()))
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
        C: GBFVCiphertextToBackendRef<BE>,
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
            let (mut phase, mut rest) = scratch.borrow().take_glwe_plaintext_scratch(&ptxt_mod.scaled_layout());
            self.glwe_decrypt(ct, &mut phase, sk, &mut rest.borrow());
            let (mut x, mut rest) = rest.take_glwe_plaintext_scratch(&ptxt_mod.t_layout());
            times_t(self, &mut x, &phase, ptxt_mod, &mut rest.borrow());
            let (x_base2k, x_k): (usize, usize) = (x.base2k().as_usize(), x.max_k().as_usize());
            let (pt_base2k, pt_k): (usize, usize) = (pt.base2k().as_usize(), pt.encoded_k().as_usize());
            let x = GLWEToBackendRef::<BE>::to_backend_ref(&x);
            let mut pt = GLWEToBackendMut::<BE>::to_backend_mut(pt);
            self.vec_znx_normalize(
                1,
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

    /// Scratch of [`Self::gbfv_plaintext_modulus_prepare_host_reference`] into a context of the
    /// layout of `infos`: the staged plaintexts of `tau`, `t` and the constants of its terms,
    /// beside the larger of the preparations of `tau` and `t` and the copy of a constant.
    fn gbfv_plaintext_modulus_prepare_host_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GBFVPlaintextModulusPreparedInfos,
        Self: CnvOps<BE> + GLWENormalize<BE> + GLWECopy<BE> + GLWEBytesOf<BE> + GLWEPlaintextBytesOf<BE> + Sized,
    {
        let (tau, t, term) = (infos.tau_layout(), infos.t_layout(), infos.t_term_layout());
        let preparation: usize = glwe_left_operand_prepare_tmp_bytes(self, tau.size(), &tau)
            .max(glwe_right_operand_prepare_tmp_bytes(self, t.size(), &t))
            .max(self.glwe_copy_tmp_bytes(&term, &term));
        staged_bytes::<BE>(staged_layouts(infos))
            .and_then(|staged| staged.checked_add(preparation))
            .expect("gbfv plaintext modulus preparation: scratch size overflows usize")
    }

    /// Prepares `tau` and `t` of `ptxt_mod` into `res`: `round(2^K' frac(v_i / c))`, the
    /// coefficients of `t` and, for a `t` of at most three terms, their coefficients as constants,
    /// the others zero, computed with big integers on the host and uploaded into `scratch` in one
    /// transfer; then `tau` and `t` prepared from there by the core `glwe_left_operand_prepare`
    /// and `glwe_right_operand_prepare`, the terms of `t` recorded and each constant copied into
    /// `res` by the core `glwe_copy`, so a refill equals a fresh preparation. Refuses, before
    /// changing `res`, a layout whose `t_k` is not a multiple of its `base2k` (its fields are
    /// public, so a hand-built one reaches here) and the operands
    /// [`gbfv_plaintext_modulus_prepare_host`](crate::api::GBFVPlaintextModulusPreparedFactory::gbfv_plaintext_modulus_prepare_host)
    /// documents.
    fn gbfv_plaintext_modulus_prepare_host_reference(
        &self,
        res: &mut GBFVPlaintextModulusPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Self: CnvOps<BE> + GLWENormalize<BE> + GLWECopy<BE> + GLWEBytesOf<BE> + GLWEPlaintextBytesOf<BE> + Sized,
    {
        let (n, base2k): (usize, usize) = (res.layout.n.as_usize(), res.layout.base2k.as_usize());
        // `t` is written in whole digits and read at `t_k`: a partial digit would scale it.
        ensure!(
            res.layout.t_k.as_usize().is_multiple_of(base2k),
            "gbfv plaintext modulus preparation: the width of t is not a multiple of base2k"
        );
        ensure!(
            ptxt_mod.n() <= n,
            "gbfv plaintext modulus preparation: t must live in the ciphertext ring"
        );
        ensure!(
            ptxt_mod.plaintext_min_k() <= res.layout.t_k,
            "gbfv plaintext modulus preparation: t is wider than the layout holds"
        );
        check_scratch(
            "gbfv plaintext modulus preparation",
            self.gbfv_plaintext_modulus_prepare_host_tmp_bytes_reference(&*res),
            scratch.available(),
        )?;
        let stride: usize = n / ptxt_mod.n();

        let tau_k: usize = res.layout.tau_k().as_usize();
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
        let mut t_values: Vec<IBig> = vec![IBig::ZERO; n];
        for (index, coeff) in ptxt_mod.ptxt_mod().iter().enumerate() {
            t_values[index * stride] = coeff.clone();
        }
        // The exponents of the terms of `t` and, for a sparse `t`, their coefficients as
        // constants, for the products by `t` in the coefficient domain.
        res.t_terms.clear();
        res.t_terms.extend((0..n).filter(|&index| t_values[index] != IBig::ZERO));
        let sparse: bool = res.t_terms.len() <= SPARSE_T_MAX_TERMS;

        // `tau`, `t` and the constants, staged in the order they are carved, in one transfer.
        let [tau_layout, t_layout, term_layout] = [res.layout.tau_layout(), res.layout.t_layout(), res.layout.t_term_layout()];
        let mut host: HostPlaintexts = HostPlaintexts::new(
            staged_bytes::<BE>(staged_layouts(&*res)).expect("gbfv plaintext modulus preparation: scratch size overflows usize"),
        );
        host.push::<BE>(&tau_layout, &tau_values);
        host.push::<BE>(&t_layout, &t_values);
        for index in 0..SPARSE_T_MAX_TERMS {
            match res.t_terms.get(index) {
                Some(&exponent) if sparse => host.push::<BE>(&term_layout, &t_values[exponent..=exponent]),
                _ => host.push::<BE>(&term_layout, &[]),
            }
        }
        host.upload(scratch);
        let (tau_staged, rest) = scratch.borrow().take_glwe_plaintext_scratch(&tau_layout);
        let (t_staged, rest) = rest.take_glwe_plaintext_scratch(&t_layout);
        let mut arena = Some(rest);
        let constants = [(); SPARSE_T_MAX_TERMS].map(|_| {
            let (staged, next) = arena
                .take()
                .expect("the arena is put back after each carve")
                .take_glwe_plaintext_scratch(&term_layout);
            arena = Some(next);
            staged
        });
        let mut rest = arena.expect("the arena is put back after each carve");
        glwe_left_operand_prepare(self, &mut res.tau, &tau_staged, tau_k, &mut rest.borrow());
        glwe_right_operand_prepare(self, &mut res.t, &t_staged, res.layout.t_k.as_usize(), &mut rest.borrow());
        for (constant, mut staged) in res.t_term_coeffs.iter_mut().zip(constants) {
            // The stage holds balanced digits.
            GLWEToBackendMut::<BE>::set_canonical(&mut staged, true);
            self.glwe_copy(constant, &staged, &mut rest.borrow());
        }

        res.ptxt_mod = Some(ptxt_mod.clone());
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVEncryptionReference<BE> for Module<BE> {}

/// The plaintexts the preparation of a plaintext modulus into a context of the layout of
/// `infos` stages, in their carving order: `tau`, `t` and the constants of the terms of `t`.
fn staged_layouts<A: GBFVPlaintextModulusPreparedInfos>(infos: &A) -> impl Iterator<Item = GLWEPlaintextLayout> {
    let term: GLWEPlaintextLayout = infos.t_term_layout();
    [infos.tau_layout(), infos.t_layout()]
        .into_iter()
        .chain(std::iter::repeat_n(term, SPARSE_T_MAX_TERMS))
}

/// Scratch of [`scale`] for a plaintext of the layout of `pt_infos` through a plaintext modulus
/// prepared at the layout of `ptxt_mod_infos`.
pub(crate) fn scale_tmp_bytes<BE, M, P, Q>(module: &M, pt_infos: &P, ptxt_mod_infos: &Q) -> usize
where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE>,
    P: GLWEInfos,
    Q: GBFVPlaintextModulusPreparedInfos,
{
    let pt_size: usize = pt_infos.size();
    let pt_prepared: usize =
        module.cnv_pvec_right_bytes_of(pt_infos.n().as_usize().max(BE::MIN_DEGREE), 1, pt_size, PrepareHint::OneShot);
    let product: usize =
        glwe_right_operand_prepare_tmp_bytes(module, pt_size, pt_infos).max(module.glwe_mul_prepared_plain_sum_tmp_bytes(
            &ptxt_mod_infos.scaled_layout(),
            ptxt_mod_infos.tau_layout().size(),
            pt_size,
        ));
    BE::scratch_aligned(pt_prepared)
        .checked_add(product)
        .expect("gbfv encryption: scratch size overflows usize")
}

/// Writes `round_k(pt tau)` into `res`, a torus plaintext of the ciphertext layout: `pt`
/// prepared as a right operand, at its degree or, below the backend's minimum degree, at that
/// degree, as core prepares a plaintext, then one prepared product by `tau`.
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
            .take_cnv_pvec_right_scratch(pt.n().as_usize().max(BE::MIN_DEGREE), 1, pt_size, PrepareHint::OneShot);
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

/// Scratch of [`times_t`] for a torus plaintext of the layout of `y_infos` through a plaintext
/// modulus prepared at the layout of `ptxt_mod_infos`.
pub(crate) fn times_t_tmp_bytes<BE, M, Y, Q>(module: &M, y_infos: &Y, ptxt_mod_infos: &Q) -> usize
where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPreparedPlainSum<BE> + CnvOps<BE> + CnvPVecBytesOf + GLWENormalize<BE> + GLWEBytesOf<BE>,
    Y: GLWEInfos,
    Q: GBFVPlaintextModulusPreparedInfos,
{
    let y_size: usize = y_infos.size();
    let y_prepared: usize = module.cnv_pvec_left_bytes_of(y_infos.n().as_usize(), 1, y_size, PrepareHint::OneShot);
    let product: usize = glwe_left_operand_prepare_tmp_bytes(module, y_size, y_infos)
        .max(module.glwe_mul_prepared_plain_sum_tmp_bytes(&ptxt_mod_infos.t_layout(), y_size, ptxt_mod_infos.t_layout().size()));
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
