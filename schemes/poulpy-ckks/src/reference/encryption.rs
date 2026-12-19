use crate::CKKSResult as Result;
use poulpy_core::layouts::IntPolyInfos;
use poulpy_core::layouts::{GLWEInfos, GLWELayout, GLWESecretPreparedToBackendRef, GLWEToBackendMut, LWEInfos, Rank};
use poulpy_core::{ComponentNoise, Distribution, FreshNoiseEstimate, GetDistribution};
use poulpy_core::{GLWECopy, GLWEDecrypt, GLWEEncryptSk, ScratchArenaTakeGLWEPlaintext};
use poulpy_hal::{
    api::{ModuleN, VecZnxLshAdd, VecZnxLshTmpBytes, VecZnxRshAdd, VecZnxRshTmpBytes, VecZnxSwitchRing, VecZnxZero},
    layouts::{Backend, Ring, ScratchArena, Standard},
    sampling::valid_uniform_precision,
    source::Source,
};

use crate::GLWEToBackendRef;
use crate::{
    CKKSCompositionError, CKKSInfos, CKKSLayout, GLWEPlaintextMeta, Scale, SetCKKSInfos, SlotLayout,
    api::CKKSRoundOps,
    checked_log_budget_sub, ckks_ensure, ckks_ensure_operand, ensure_base2k_match, ensure_plaintext_alignment,
    ensure_plaintext_operand,
    error::{SPARSE_DIVISOR, ensure_encryption_degrees},
    invalid_operand,
    layouts::{ScratchArenaTakeCKKSCiphertext, ScratchArenaTakeCKKSPlaintext, validation::validate_backend_storage_capacity},
    shaping::{MAX_PASS_BITS, ShapingProfile},
};

use super::CKKSPlaintextVecReference;
use poulpy_core::{GLWEBytesOf, GLWEPlaintextBytesOf};

pub trait CKKSEncryptionReference<BE: Backend, Rg: Ring = Standard> {
    fn ckks_encrypt_sk_tmp_bytes_reference<A>(&self, ct_infos: &A) -> usize
    where
        A: GLWEInfos + CKKSInfos,
        Self: GLWEEncryptSk<BE, Rg>
            + GLWEPlaintextBytesOf<BE>
            + GLWEBytesOf<BE>
            + VecZnxLshTmpBytes
            + VecZnxRshAdd<BE, Rg>
            + VecZnxRshTmpBytes
            + CKKSRoundOps<BE, Rg>,
    {
        let plain = |infos: &GLWELayout| {
            let nested = self
                .glwe_encrypt_sk_tmp_bytes(infos)
                .max(self.vec_znx_lsh_tmp_bytes(infos.size()))
                .max(self.vec_znx_rsh_tmp_bytes(infos.size()));
            BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(infos))
                .checked_add(nested)
                .expect("CKKS encryption scratch overflow")
        };
        let layout = CKKSLayout {
            glwe_layout: ct_infos.glwe_layout(),
            meta: ct_infos.meta(),
        };
        // A replicated plaintext encrypts at most `MAX_PASS_BITS` wider, then rounds.
        let mut wide = layout;
        wide.glwe_layout.k = (ct_infos.k().as_usize() + MAX_PASS_BITS).into();
        plain(&layout.glwe_layout).max(
            BE::scratch_aligned(self.glwe_bytes_of_from_infos(&wide.glwe_layout))
                .checked_add(plain(&wide.glwe_layout).max(self.ckks_round_tmp_bytes(&layout, &wide)))
                .expect("CKKS encryption scratch overflow"),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn ckks_encrypt_sk_reference<Dct, Dpt, S>(
        &self,
        ct: &mut Dct,
        pt: &Dpt,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
        Dct: GLWEToBackendMut<BE, Rg> + GLWEInfos + CKKSInfos + SetCKKSInfos,
        Dpt: GLWEToBackendRef<BE, Rg> + CKKSInfos + IntPolyInfos,
        Self: ModuleN
            + GLWEEncryptSk<BE, Rg>
            + GLWEPlaintextBytesOf<BE>
            + GLWEBytesOf<BE>
            + VecZnxZero<BE, Rg>
            + VecZnxLshAdd<BE, Rg>
            + VecZnxLshTmpBytes
            + VecZnxRshAdd<BE, Rg>
            + VecZnxRshTmpBytes
            + CKKSRoundOps<BE, Rg>,
    {
        ensure_encryption_degrees(
            "ckks_encrypt_sk",
            self.n(),
            ct.n().as_usize(),
            sk.to_backend_ref().n().as_usize(),
        )?;
        ckks_ensure_operand!(
            "ckks_encrypt_sk",
            valid_uniform_precision(ct.base2k().as_usize(), ct.k().as_usize()),
            "mask sampling requires base2k in 1..=62 and positive precision"
        );
        validate_backend_storage_capacity::<BE, _, Rg>("ciphertext", &*ct).map_err(|e| invalid_operand("ckks_encrypt_sk", e))?;
        let log_budget = checked_log_budget_sub("ckks_encrypt_sk", ct.k().as_usize(), pt.log_delta())?;
        // The plaintext addition's checks at the budget the encryption stamps, before the first draw.
        ensure_plaintext_operand("ckks_encrypt_sk", ct.base2k().as_usize(), ct.n().as_usize(), log_budget, pt)?;
        let profile = if let SlotLayout::Replicated(layout) = pt.slot_layout() {
            let profile = ShapingProfile::<Rg>::for_op("ckks_encrypt_sk", &layout)?;
            if profile.period() > ct.n().as_usize() {
                return Err(CKKSCompositionError::InvalidOperand {
                    op: "ckks_encrypt_sk",
                    reason: format!("period 2^{} exceeds the ring", profile.log_r()),
                }
                .into());
            }
            Some(profile)
        } else {
            None
        };
        let tmp_bytes = self.ckks_encrypt_sk_tmp_bytes_reference(&*ct);
        ckks_ensure!(scratch.available() >= tmp_bytes, "ckks_encrypt_sk: scratch below its query");
        // Alignment writes the plaintext into scratch before core sees the secret.
        let secret = sk.to_backend_ref();
        assert!(
            ct.rank() == secret.rank(),
            "the ciphertext rank differs from the secret's rank"
        );
        assert!(
            *secret.dist() != Distribution::NONE,
            "glwe secret distribution is NONE (have you prepared the key?)"
        );
        let Some(profile) = profile else {
            scratch.with_wipe(tmp_bytes, |work| {
                encrypt_aligned(self, ct, pt, pt.log_delta(), sk, source_xe, source_xa, work)
            })?;
            let noise =
                ComponentNoise::from_secret_at(*sk.to_backend_ref().dist(), ct.k(), ct.to_backend_ref().rank().as_usize());
            ct.set_noise(Some(noise));
            return Ok(());
        };
        // Encrypting `λ` bits wider puts the fresh error under the bits that
        // shaped rounding then drops.
        let lambda = profile.max_pass_bits();
        let mut wide = ct.glwe_layout();
        wide.k = (wide.k.as_usize() + lambda).into();
        scratch.with_wipe(tmp_bytes, |work| {
            let (mut tmp, mut scratch_1) = work.borrow().take_ckks_ciphertext_scratch(&wide, pt.meta());
            encrypt_aligned(
                self,
                &mut tmp,
                pt,
                pt.log_delta() + lambda,
                sk,
                source_xe,
                source_xa,
                &mut scratch_1,
            )?;
            self.ckks_round(ct, &tmp, &mut scratch_1)
        })?;
        // The fresh error at the wide width, plus the shaped rounding's on every
        // component: `-g·h/2^λ` with `h` centered, about `||U||_2^2/12` per coefficient.
        let k = ct.k();
        let rank = ct.to_backend_ref().rank().as_usize();
        let fresh = ComponentNoise::from_secret_at(*sk.to_backend_ref().dist(), wide.k, rank);
        let rounding = profile
            .coefficients()
            .iter()
            .map(|&c| f64::from(c) * f64::from(c))
            .sum::<f64>()
            / 12.0;
        let body = FreshNoiseEstimate::new(fresh.body().variance_at(k) + rounding, k);
        let masks = (0..rank).map(|_| FreshNoiseEstimate::new(rounding, k));
        ct.set_noise(Some(fresh.with_components(std::iter::once(body).chain(masks).collect())));
        Ok(())
    }

    fn ckks_decrypt_tmp_bytes_reference<Pt, Ct>(&self, pt_infos: &Pt, ct_infos: &Ct) -> usize
    where
        Self: GLWEBytesOf<BE> + GLWEPlaintextBytesOf<BE>,
        Pt: CKKSInfos,
        Ct: GLWEInfos + CKKSInfos,
        Self: GLWEDecrypt<BE, Rg> + GLWECopy<BE, Rg> + CKKSPlaintextVecReference<BE, Rg>,
    {
        let below = if pt_infos.n() < ct_infos.n() {
            BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&below_layout(pt_infos, ct_infos)))
        } else {
            0
        };
        self.glwe_plaintext_bytes_of_from_infos(ct_infos)
            + below
            + self
                .glwe_decrypt_tmp_bytes(ct_infos)
                // Extraction uses the destination's physical limb allocation,
                // which can exceed either object's effective precision.
                .max(self.ckks_extract_pt_tmp_bytes_reference(pt_infos.max_size()))
    }

    fn ckks_decrypt_reference<Dpt, Dct, S>(
        &self,
        pt: &mut Dpt,
        ct: &Dct,
        sk: &S,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        S: GLWESecretPreparedToBackendRef<BE, Rg> + GLWEInfos,
        Dpt: GLWEToBackendMut<BE, Rg> + CKKSInfos + IntPolyInfos + SetCKKSInfos,
        Dct: GLWEToBackendRef<BE, Rg> + GLWEInfos + CKKSInfos,
        Self: GLWEPlaintextBytesOf<BE>
            + ModuleN
            + GLWEDecrypt<BE, Rg>
            + GLWEBytesOf<BE>
            + CKKSPlaintextVecReference<BE, Rg>
            + GLWECopy<BE, Rg>
            + VecZnxSwitchRing<BE, Rg>,
    {
        ensure_encryption_degrees("ckks_decrypt", self.n(), ct.n().as_usize(), sk.n().as_usize())?;
        let (ct_n, pt_n) = (ct.n().as_usize(), pt.n().as_usize());
        // Every `ct_n / pt_n`-th coefficient holds the message only when the slots repeat that often.
        if pt_n != ct_n && !(pt_n < ct_n && ct_n.is_multiple_of(pt_n) && (ct_n / pt_n).ilog2() as usize <= ct.log_sparsity()) {
            return Err(CKKSCompositionError::PlaintextDegreeMismatch {
                op: "ckks_decrypt",
                ct_n,
                pt_n,
                rule: SPARSE_DIVISOR,
            }
            .into());
        }
        // The extraction's checks, before the first secret-derived write.
        ensure_base2k_match("ckks_decrypt", ct.base2k().as_usize(), pt.base2k().as_usize())?;
        ensure_plaintext_alignment(
            "ckks_decrypt",
            ct.log_budget(),
            pt.log_delta(),
            pt.log_delta() + pt.log_budget(),
        )?;
        let tmp_bytes = self.ckks_decrypt_tmp_bytes_reference(&*pt, ct);
        ckks_ensure!(scratch.available() >= tmp_bytes, "ckks_decrypt: scratch below its query");
        {
            let (mut full_pt, mut scratch_1) = scratch.borrow().take_glwe_plaintext_scratch(ct);
            self.glwe_decrypt(ct, &mut full_pt, sk, &mut scratch_1);
            if pt_n == ct_n {
                CKKSPlaintextVecReference::ckks_extract_pt_with_meta_reference(self, pt, &full_pt, ct.meta(), &mut scratch_1)?;
            } else {
                let (mut below, mut scratch_2) = scratch_1.take_glwe_plaintext_scratch(&below_layout(pt, ct));
                self.vec_znx_switch_ring(below.to_backend_mut().data_mut(), 0, full_pt.to_backend_ref().data(), 0);
                CKKSPlaintextVecReference::ckks_extract_pt_with_meta_reference(self, pt, &below, ct.meta(), &mut scratch_2)?;
            }
        }
        scratch.wipe(tmp_bytes);
        Ok(())
    }
}

impl<BE: Backend, Rg: Ring> CKKSEncryptionReference<BE, Rg> for poulpy_hal::layouts::Module<BE> {}

/// Align the plaintext before encryption so its contribution is part of the one body rounding.
#[allow(clippy::too_many_arguments)]
fn encrypt_aligned<BE, Rg, M, Dct, Dpt, S>(
    module: &M,
    ct: &mut Dct,
    pt: &Dpt,
    log_delta: usize,
    sk: &S,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Rg: Ring,
    M: GLWEEncryptSk<BE, Rg> + VecZnxZero<BE, Rg> + VecZnxLshAdd<BE, Rg> + VecZnxRshAdd<BE, Rg> + ?Sized,
    S: GLWESecretPreparedToBackendRef<BE, Rg>,
    Dct: GLWEToBackendMut<BE, Rg> + GLWEInfos + CKKSInfos + SetCKKSInfos,
    Dpt: GLWEToBackendRef<BE, Rg> + CKKSInfos + IntPolyInfos,
{
    let meta = GLWEPlaintextMeta {
        scale: Scale::Log(log_delta),
        log_sparsity: ct.log_n() - pt.log_n(),
        ..pt.meta()
    };
    let (mut message, mut work) = scratch.borrow().take_ckks_plaintext_scratch::<_, Rg>(ct, meta);
    module.vec_znx_zero(message.to_backend_mut().data_mut(), 0);
    crate::reference::plaintext::add_pt_raw(module, "ckks_encrypt_sk", &mut message, pt, &mut work)?;
    ct.set_meta(meta);
    module.glwe_encrypt_sk(ct, &message, sk, source_xe, source_xa, &mut work);
    Ok(())
}

/// The decrypted polynomial at the degree of `pt`.
fn below_layout<P: LWEInfos, C: LWEInfos>(pt: &P, ct: &C) -> GLWELayout {
    GLWELayout {
        n: pt.n(),
        base2k: ct.base2k(),
        k: ct.k(),
        rank: Rank(0),
    }
}
