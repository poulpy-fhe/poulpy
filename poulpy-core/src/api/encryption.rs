#![allow(clippy::too_many_arguments)]

use poulpy_hal::{
    layouts::{Backend, Ring, ScalarZnxToBackendRef, ScratchArena, Standard, ZnxInfos},
    source::{PublicSeed, Source},
};

use crate::{
    GetDistribution, GetDistributionMut,
    layouts::{
        GGLWEInfos, GGLWEToBackendMut, GGSWAtViewMut, GGSWCompressedSeedMut, GGSWCompressedToBackendMut, GGSWInfos,
        GGSWToBackendMut, GLWECompressedSeedMut, GLWECompressedToBackendMut, GLWEInfos, GLWEPublicKeyToBackendMut,
        GLWESecretToBackendRef, GLWESwitchingKeyDegreesMut, GLWEToBackendMut, GLWEToBackendRef, LWEInfos,
        LWEPlaintextToBackendRef, LWESecretToBackendRef, LWEToBackendMut, SetGaloisElement,
        compressed::{
            GGLWECompressedSeedMut, GGLWECompressedToBackendMut, GLWEPublicKeyCompressedSeedMut,
            GLWEPublicKeyCompressedToBackendMut,
        },
        prepared::{GLWEPublicKeyPreparedToBackendRef, GLWESecretPreparedToBackendRef},
    },
};

pub trait GLWEFill<BE: Backend, Rg: Ring = Standard> {
    /// Clears the previous noise metadata.
    /// Fills the mask columns `1..=rank` of `res`, uniform at its radix and `k`, from `source_xa`.
    fn glwe_fill_mask_from_source<R>(&self, res: &mut R, source_xa: &mut Source)
    where
        R: GLWEToBackendMut<BE, Rg>;

    /// Fills the mask of `res` as [`Self::glwe_fill_mask_from_source`] does with
    /// [`Module::public_mask_source`](poulpy_hal::layouts::Module::public_mask_source).
    /// The public seed and each column seed expand under ChaCha8 on every module.
    fn glwe_fill_mask_from_seed<R>(&self, res: &mut R, seed_xa: PublicSeed)
    where
        R: GLWEToBackendMut<BE, Rg>;

    /// Fills every column of `res`, body included, uniform at its radix and `k`, from `source`.
    fn glwe_fill_from_source<R>(&self, res: &mut R, source: &mut Source)
    where
        R: GLWEToBackendMut<BE, Rg>;
}

pub trait LWEFillMask<BE: Backend, Rg: Ring = Standard> {
    /// Clears the previous noise metadata.
    /// Fill the LWE mask from `source_xa`.
    fn lwe_fill_mask_from_source<R>(&self, base2k: usize, res: &mut R, source_xa: &mut Source)
    where
        R: LWEToBackendMut<BE, Rg>;

    /// Clears the previous noise metadata.
    /// Fills the LWE mask from `seed_xa` with the same fixed ChaCha8 expansion as
    /// [`GLWEFill::glwe_fill_mask_from_seed`].
    fn lwe_fill_mask_from_seed<R>(&self, base2k: usize, res: &mut R, seed_xa: PublicSeed)
    where
        R: LWEToBackendMut<BE, Rg>;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait LWEEncryptSk<BE: Backend, Rg: Ring = Standard> {
    fn lwe_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: LWEInfos;

    fn lwe_encrypt_sk<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: LWEToBackendMut<BE, Rg> + LWEInfos,
        P: LWEPlaintextToBackendRef<BE, Rg>,
        S: LWESecretToBackendRef<BE, Rg>;
}

/// Secret-key GLWE encryption computes `canon(-sum_i a[i] * s[i] + m + e)`.
/// The body is normalized once at the ciphertext precision, including for encryption of zero.
/// The error `e` is the raw draw of [`crate::Noise::ENCRYPTION`] at that precision.
///
/// The plaintext must use the ciphertext radix and degree. The module must
/// support transforms at that degree. Every active limb of column zero
/// contributes, including those below the output precision.
/// Mask columns are drawn from `source_xa` in increasing order, except that
/// [`Self::glwe_encrypt_sk_with_mask`] keeps the supplied masks. All variants
/// then draw one private seed from `source_xe` for the error, set the fresh
/// noise estimate and mark the result canonical.
///
/// # Panics
///
/// Refuses a missing secret distribution, incompatible operands, unsupported
/// mask radix or precision, and insufficient scratch before any draw or write.
pub trait GLWEEncryptSk<BE: Backend, Rg: Ring = Standard> {
    /// Scratch for [`Self::glwe_encrypt_zero_sk`] and for messages with at most
    /// as many active limbs as the destination.
    fn glwe_encrypt_sk_tmp_bytes<A: GLWEInfos>(&self, infos: &A) -> usize;

    /// Scratch for [`Self::glwe_encrypt_sk`] and [`Self::glwe_encrypt_sk_with_mask`],
    /// including when the plaintext has more limbs than the destination.
    fn glwe_encrypt_sk_with_plaintext_tmp_bytes<R: GLWEInfos, P: LWEInfos>(&self, res: &R, pt: &P) -> usize;

    fn glwe_encrypt_sk<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg>,
        P: GLWEToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;

    fn glwe_encrypt_zero_sk<R, S>(
        &self,
        res: &mut R,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;

    /// Encrypts `pt` under `sk` over the mask columns already in `res`, which
    /// are kept: the body becomes `pt - Sum_k mask_k s_k + e`. The masks must be
    /// uniform and canonical at `res.k()`, with zero spare limbs, as produced by
    /// [`GLWEFill::glwe_fill_mask_from_source`]. Two encryptions over the same masks under the same secret
    /// reveal the difference of their plaintexts. `pt` must be normalized.
    /// Scratch is [`Self::glwe_encrypt_sk_with_plaintext_tmp_bytes`].
    fn glwe_encrypt_sk_with_mask<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg>,
        P: GLWEToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;
}

/// Public-key encryption under a [`GLWEPublicKeyPrepared`](crate::layouts::GLWEPublicKeyPrepared)
/// of rank `r`: draws `u_1, .., u_r` in order from `source_xu` under the key's
/// distribution and outputs `Sum_l u_l pk_l + (e_0 + m, e_1, .., e_r)`, one
/// fresh error per column drawn in column order from `source_xe`, each column
/// normalized once at the output's `k`. The errors are drawn at
/// [`public_key_sample_precision`](crate::public_key_sample_precision) and the
/// product uses only the key limbs down to it.
///
/// A public key carrying noise metadata must keep its ephemeral distribution
/// equal to the metadata provenance base. Untagged keys skip this provenance check.
///
/// # Panics
///
/// On a provenance mismatch, before mutation.
pub trait GLWEEncryptPk<BE: Backend, Rg: Ring = Standard> {
    /// Scratch required to encrypt into `res_infos` under a public key of layout `pk_infos`.
    fn glwe_encrypt_pk_tmp_bytes<R, K>(&self, res_infos: &R, pk_infos: &K) -> usize
    where
        R: GLWEInfos,
        K: GLWEInfos;

    /// `pt` must be normalized.
    ///
    /// # Panics
    ///
    /// If `pk` is less precise than `res`.
    fn glwe_encrypt_pk<R, P, K>(
        &self,
        res: &mut R,
        pt: &P,
        pk: &K,
        source_xu: &mut Source,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        P: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos;

    /// Same precondition as [`Self::glwe_encrypt_pk`].
    fn glwe_encrypt_zero_pk<R, K>(
        &self,
        res: &mut R,
        pk: &K,
        source_xu: &mut Source,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos;

    /// [`Self::glwe_encrypt_pk`] with `pt` added to column `col` of the output
    /// (`0` is the body), under the same precondition and scratch.
    ///
    /// # Panics
    ///
    /// If `col` exceeds the rank.
    fn glwe_encrypt_pk_at_col<R, P, K>(
        &self,
        res: &mut R,
        pt: &P,
        col: usize,
        pk: &K,
        source_xu: &mut Source,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        P: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos;
}

pub trait GLWEPublicKeyGenerate<BE: Backend, Rg: Ring = Standard> {
    /// Scratch required to generate a public key with the given output layout.
    fn glwe_public_key_generate_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GLWEInfos;

    /// Generate a public key using caller-owned scratch. The arena may contain
    /// arbitrary bytes and must meet [`Self::glwe_public_key_generate_tmp_bytes`].
    /// The `rank` entries are generated in order, each a normalized encryption of
    /// zero under `sk` (mask from `source_xa`, error from `source_xe`), and the
    /// key takes the secret's distribution.
    ///
    /// # Panics
    ///
    /// Refuses a missing or encapsulated secret, incompatible rank, degree,
    /// radix or precision, and insufficient scratch before any draw or write.
    fn glwe_public_key_generate<R, S>(
        &self,
        res: &mut R,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEPublicKeyToBackendMut<BE, Rg> + GetDistributionMut + GLWEInfos,
        S: GLWESecretPreparedToBackendRef<BE, Rg> + GetDistribution;
}

pub trait GLWEPublicKeyCompressedGenerate<BE: Backend, Rg: Ring = Standard> {
    /// Scratch required to generate a compressed public key with the given layout.
    fn glwe_public_key_compressed_generate_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GLWEInfos;

    /// Generates the compressed form of [`GLWEPublicKeyGenerate::glwe_public_key_generate`]:
    /// entry `l` is the body of a normalized encryption of zero under `sk`
    /// whose mask is drawn from the `l`-th seed derived from `seed` under ChaCha8, and the key
    /// takes the secret's distribution.
    ///
    /// # Panics
    ///
    /// As for [`GLWEPublicKeyGenerate::glwe_public_key_generate`], with scratch
    /// sized by [`Self::glwe_public_key_compressed_generate_tmp_bytes`].
    fn glwe_public_key_compressed_generate<R, S>(
        &self,
        res: &mut R,
        sk: &S,
        seed: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEPublicKeyCompressedToBackendMut<BE, Rg> + GLWEPublicKeyCompressedSeedMut + GetDistributionMut + GLWEInfos,
        S: GLWESecretPreparedToBackendRef<BE, Rg> + GetDistribution;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait GGLWEEncryptSk<BE: Backend, Rg: Ring = Standard> {
    fn gglwe_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn gglwe_encrypt_sk<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWEToBackendMut<BE, Rg>,
        P: ScalarZnxToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait GGSWEncryptSk<BE: Backend, Rg: Ring = Standard> {
    fn ggsw_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGSWInfos;

    fn ggsw_encrypt_sk<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGSWToBackendMut<BE, Rg> + GGSWInfos + GGSWAtViewMut<BE, Rg>,
        P: ScalarZnxToBackendRef<BE, Rg> + ZnxInfos,
        S: GLWESecretPreparedToBackendRef<BE, Rg> + LWEInfos + GLWEInfos;
}

/// [`GLWEEncryptPk`] whose body error is a flood: outputs
/// `Sum_l u_l pk_l + (m + f, e_1, .., e_r)`, where `f` is drawn from `flood` at
/// the output's precision with `source_smudge` and replaces the body's encryption
/// error. `u` and `e_1, .., e_r` are drawn as [`GLWEEncryptPk`] draws them.
/// A public key carrying noise metadata must keep its ephemeral distribution
/// equal to the metadata provenance base. Untagged keys skip this provenance check.
///
/// # Panics
///
/// On a provenance mismatch, before mutation.
pub trait GLWEEncryptPkSmudged<BE: Backend, Rg: Ring = Standard> {
    fn glwe_encrypt_pk_smudged_tmp_bytes<R, K>(&self, res_infos: &R, pk_infos: &K) -> usize
    where
        R: GLWEInfos,
        K: GLWEInfos;

    /// `pt` must be normalized.
    ///
    /// # Panics
    ///
    /// If `pk` is less precise than `res` or if `flood` does not fit the precision of `res`.
    #[allow(clippy::too_many_arguments)]
    fn glwe_encrypt_pk_smudged<R, P, K>(
        &self,
        res: &mut R,
        pt: &P,
        pk: &K,
        flood: crate::Noise,
        source_xu: &mut Source,
        source_xe: &mut Source,
        source_smudge: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        P: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos;
}

/// Public-key GGSW encryption: entry `(row, col)` is
/// [`GLWEEncryptPk::glwe_encrypt_pk_at_col`] of `pt * 2^-((row + 1) * k_digit)`
/// into column `col`, entries in row then column order.
/// A public key carrying noise metadata must keep its ephemeral distribution
/// equal to the metadata provenance base. Untagged keys skip this provenance check.
///
/// # Panics
///
/// On a provenance mismatch, before mutation.
pub trait GGSWEncryptPk<BE: Backend, Rg: Ring = Standard> {
    /// Scratch required to encrypt into `res_infos` under a public key of layout `pk_infos`.
    fn ggsw_encrypt_pk_tmp_bytes<R, K>(&self, res_infos: &R, pk_infos: &K) -> usize
    where
        R: GGSWInfos,
        K: GLWEInfos;

    /// # Panics
    ///
    /// If `pk` is less precise than `res`.
    fn ggsw_encrypt_pk<R, P, K>(
        &self,
        res: &mut R,
        pt: &P,
        pk: &K,
        source_xu: &mut Source,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGSWToBackendMut<BE, Rg> + GGSWInfos + GGSWAtViewMut<BE, Rg>,
        P: ScalarZnxToBackendRef<BE, Rg> + ZnxInfos,
        K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait GLWESwitchingKeyEncryptSk<BE: Backend, Rg: Ring = Standard> {
    fn glwe_switching_key_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn glwe_switching_key_encrypt_sk<R, S1, S2>(
        &self,
        res: &mut R,
        sk_in: &S1,
        sk_out: &S2,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWEToBackendMut<BE, Rg> + GLWESwitchingKeyDegreesMut + GGLWEInfos,
        S1: GLWESecretToBackendRef<BE, Rg> + GLWEInfos,
        S2: GLWESecretToBackendRef<BE, Rg> + GetDistribution + GLWEInfos;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait GLWETensorKeyEncryptSk<BE: Backend, Rg: Ring = Standard> {
    fn glwe_tensor_key_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn glwe_tensor_key_encrypt_sk<R, S>(
        &self,
        res: &mut R,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWEToBackendMut<BE, Rg> + GGLWEInfos,
        S: GLWESecretToBackendRef<BE, Rg> + GetDistribution + GLWEInfos;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait GLWEToLWEKeyEncryptSk<BE: Backend> {
    fn glwe_to_lwe_key_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn glwe_to_lwe_key_encrypt_sk<R, S1, S2>(
        &self,
        res: &mut R,
        sk_lwe: &S1,
        sk_glwe: &S2,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S1: LWESecretToBackendRef<BE>,
        S2: GLWESecretToBackendRef<BE>,
        R: GGLWEToBackendMut<BE> + GGLWEInfos;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait LWESwitchingKeyEncryptSk<BE: Backend> {
    fn lwe_switching_key_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn lwe_switching_key_encrypt_sk<R, S1, S2>(
        &self,
        res: &mut R,
        sk_lwe_in: &S1,
        sk_lwe_out: &S2,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWEToBackendMut<BE> + GLWESwitchingKeyDegreesMut + GGLWEInfos,
        S1: LWESecretToBackendRef<BE>,
        S2: LWESecretToBackendRef<BE>;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait LWEToGLWEKeyEncryptSk<BE: Backend> {
    fn lwe_to_glwe_key_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn lwe_to_glwe_key_encrypt_sk<R, S1, S2>(
        &self,
        res: &mut R,
        sk_lwe: &S1,
        sk_glwe: &S2,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S1: LWESecretToBackendRef<BE>,
        S2: GLWESecretPreparedToBackendRef<BE>,
        R: GGLWEToBackendMut<BE> + GGLWEInfos;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait GLWEAutomorphismKeyEncryptSk<BE: Backend, Rg: Ring = Standard> {
    fn glwe_automorphism_key_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn glwe_automorphism_key_encrypt_sk<R, S>(
        &self,
        res: &mut R,
        p: i64,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWEToBackendMut<BE, Rg> + SetGaloisElement + GGLWEInfos,
        S: GLWESecretToBackendRef<BE, Rg> + GLWEInfos;
}

/// Compressed encryption follows [`GLWEEncryptSk`] with the module's public mask
/// source initialized from `seed_xa`. It stores the canonical body, the mask seed
/// and the same fresh noise estimate.
///
/// # Panics
///
/// Refuses a missing secret distribution, incompatible operands, unsupported
/// mask radix or precision, and insufficient scratch before any draw or write.
pub trait GLWECompressedEncryptSk<BE: Backend, Rg: Ring = Standard> {
    /// Scratch for [`Self::glwe_compressed_encrypt_zero_sk`] and for messages with at most
    /// as many active limbs as the destination.
    fn glwe_compressed_encrypt_sk_tmp_bytes<A: GLWEInfos>(&self, infos: &A) -> usize;

    /// Scratch for [`Self::glwe_compressed_encrypt_sk`],
    /// including when the plaintext has more limbs than the destination.
    fn glwe_compressed_encrypt_sk_with_plaintext_tmp_bytes<R: GLWEInfos, P: LWEInfos>(&self, res: &R, pt: &P) -> usize;

    fn glwe_compressed_encrypt_sk<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWECompressedToBackendMut<BE, Rg> + GLWECompressedSeedMut,
        P: GLWEToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;

    /// Encrypts zero: the draws and the output of [`Self::glwe_compressed_encrypt_sk`]
    /// with a zero plaintext, without one. Scratch is
    /// [`Self::glwe_compressed_encrypt_sk_tmp_bytes`].
    fn glwe_compressed_encrypt_zero_sk<R, S>(
        &self,
        res: &mut R,
        sk: &S,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWECompressedToBackendMut<BE, Rg> + GLWECompressedSeedMut,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait GGLWECompressedEncryptSk<BE: Backend, Rg: Ring = Standard> {
    fn gglwe_compressed_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn gglwe_compressed_encrypt_sk<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        seed: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWECompressedToBackendMut<BE, Rg> + GGLWECompressedSeedMut,
        P: ScalarZnxToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait GGSWCompressedEncryptSk<BE: Backend, Rg: Ring = Standard> {
    fn ggsw_compressed_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGSWInfos;

    fn ggsw_compressed_encrypt_sk<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGSWCompressedToBackendMut<BE, Rg> + GGSWCompressedSeedMut + GGSWInfos,
        P: ScalarZnxToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait GLWESwitchingKeyCompressedEncryptSk<BE: Backend, Rg: Ring = Standard> {
    fn glwe_switching_key_compressed_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn glwe_switching_key_compressed_encrypt_sk<R, S1, S2>(
        &self,
        res: &mut R,
        sk_in: &S1,
        sk_out: &S2,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWECompressedToBackendMut<BE, Rg> + GGLWECompressedSeedMut + GLWESwitchingKeyDegreesMut + GGLWEInfos,
        S1: GLWESecretToBackendRef<BE, Rg> + GLWEInfos,
        S2: GLWESecretToBackendRef<BE, Rg> + GetDistribution + GLWEInfos;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait GLWEAutomorphismKeyCompressedEncryptSk<BE: Backend, Rg: Ring = Standard> {
    fn glwe_automorphism_key_compressed_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn glwe_automorphism_key_compressed_encrypt_sk<R, S>(
        &self,
        res: &mut R,
        p: i64,
        sk: &S,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWECompressedToBackendMut<BE, Rg> + GGLWECompressedSeedMut + SetGaloisElement + GGLWEInfos,
        S: GLWESecretToBackendRef<BE, Rg> + GLWEInfos;
}

/// # Panics
///
/// When the encrypting secret has the `NONE` distribution, before any draw or write.
pub trait GLWETensorKeyCompressedEncryptSk<BE: Backend, Rg: Ring = Standard> {
    fn glwe_tensor_key_compressed_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn glwe_tensor_key_compressed_encrypt_sk<R, S>(
        &self,
        res: &mut R,
        sk: &S,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWECompressedToBackendMut<BE, Rg> + GGLWEInfos + GGLWECompressedSeedMut,
        S: GLWESecretToBackendRef<BE, Rg> + GetDistribution + GLWEInfos;
}
