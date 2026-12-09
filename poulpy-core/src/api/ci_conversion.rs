use std::marker::PhantomData;

use poulpy_hal::{
    layouts::{Backend, ConjugateInvariant, Data, ScratchArena},
    source::Source,
};

use crate::{
    GetDistribution, GetDistributionMut, Noise,
    api::GLWESwitchingKeyPreparedFactory,
    layouts::{
        GGLWEInfos, GGLWEPreparedToBackendMut, GGLWEToBackendMut, GGLWEToBackendRef, GLWECIEmbedKey, GLWECIEmbedKeyPrepared,
        GLWECIKeyPrepared, GLWECITraceKey, GLWECITraceKeyPrepared, GLWEInfos, GLWESecretToBackendMut, GLWESecretToBackendRef,
        GLWESwitchingKeyDegrees, GLWESwitchingKeyPrepared, GLWEToBackendMut, GLWEToBackendRef,
    },
};

/// Embedding of a conjugate-invariant GLWE of degree `N` into the standard ring of
/// degree `2N`, on a module of degree at least `2N`.
///
/// The result decrypts under the embedded conjugate-invariant secret
/// ([`GLWESecretCIEmbed`]).
pub trait GLWECIEmbed<BE: Backend> {
    /// Writes `a_0 + Σ a_i (X^i + X^-i)` of every column of `a` into `res`, at
    /// the radix of `a`. The digits are exact but not renormalized, so `res` is
    /// flagged non-canonical.
    fn glwe_ci_embed<R, A>(&self, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE> + GLWEInfos,
        A: GLWEToBackendRef<BE, ConjugateInvariant> + GLWEInfos;
}

/// Embedding of a conjugate-invariant secret of degree `N` into the standard secret of degree `2N`,
/// on a module of degree at least `2N`.
pub trait GLWESecretCIEmbed<BE: Backend> {
    /// Writes into `res` the embedding of the conjugate-invariant secret `src` of degree `N`:
    /// the standard secret of degree `2N` under which embedded ciphertexts decrypt; the module
    /// degree is at least `2N`.
    ///
    /// `res` is tagged [`Distribution::ENCAPSULATED`](crate::Distribution::ENCAPSULATED):
    /// its coefficients mirror the source, so it only backs the ring-switching keys.
    ///
    /// # Panics
    /// Before writing `res`, when its degree is not `2N` or exceeds the module degree, or its
    /// rank differs from that of `src`.
    fn glwe_secret_ci_embed<R, S>(&self, res: &mut R, src: &S)
    where
        R: GLWESecretToBackendMut<BE> + GetDistributionMut,
        S: GLWESecretToBackendRef<BE, ConjugateInvariant>;
}

/// Switch of a GLWE between ring degrees that divide one another, on a module of
/// degree at least the larger, as from `N` to the degree `2N` of the conjugate-invariant maps.
pub trait GLWESwitchDegree<BE: Backend> {
    /// Writes each column of `a` into `res` at the degree of `res`: `X -> X^(N_res / N_a)`
    /// when it is larger, the coefficients at multiples of the ratio when it is smaller.
    /// `res` keeps the canonical flag of `a`.
    fn glwe_switch_degree<R, A>(&self, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE> + GLWEInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos;
}

/// Relative trace of a standard GLWE of degree `2N` onto the conjugate-invariant ring of
/// degree `N`, on a module of degree at least `2N`.
///
/// `a` must decrypt under the embedded conjugate-invariant secret; the result
/// decrypts under the conjugate-invariant secret to `m(X) + m(X^-1)`.
pub trait GLWECITrace<BE: Backend> {
    fn glwe_ci_trace_tmp_bytes<R, A>(&self, res_infos: &R, a_infos: &A) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Writes the compressed `a(X) + a(X^-1)` of every column of `a` into `res`,
    /// normalized to the layout of `res`.
    fn glwe_ci_trace<R, A>(&self, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, ConjugateInvariant> + GLWEInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos;
}

/// Encryption of the switching keys between the embedding of a conjugate-invariant secret `sk_ci`
/// of degree `N` and a standard secret `sk` of degree `2N`, on a module of degree at least
/// `2N`; `sk_ci` is embedded into the scratch, which is wiped over
/// [`glwe_ci_key_encrypt_sk_tmp_bytes`](Self::glwe_ci_key_encrypt_sk_tmp_bytes) before returning.
/// `noise` makes the error of every row as [`GLWEEncryptSk`](crate::api::GLWEEncryptSk) states.
#[allow(clippy::too_many_arguments)]
pub trait GLWECIKeyEncryptSk<BE: Backend> {
    /// Scratch bytes of [`Self::glwe_ci_embed_key_encrypt_sk`] and
    /// [`Self::glwe_ci_trace_key_encrypt_sk`] for keys of layout `infos`.
    fn glwe_ci_key_encrypt_sk_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    /// Encrypts the switch from the embedded `sk_ci` to `sk`.
    ///
    /// # Panics
    /// Before writing `res` or embedding `sk_ci`, when twice the degree of `sk_ci` or the degree of `sk` exceeds the
    /// key's, the rank of `sk_ci` differs from the key's input rank, the rank of `sk` from its output rank, `sk` has
    /// the `NONE` distribution, [`Noise::check_encryption`] refuses `noise` at the key's `k`, or the scratch is below
    /// [`Self::glwe_ci_key_encrypt_sk_tmp_bytes`].
    fn glwe_ci_embed_key_encrypt_sk<D, S1, S2>(
        &self,
        res: &mut GLWECIEmbedKey<D, BE::ZnxWord>,
        sk_ci: &S1,
        sk: &S2,
        noise: Noise,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        D: Data,
        GLWECIEmbedKey<D, BE::ZnxWord>: GGLWEToBackendMut<BE>,
        S1: GLWESecretToBackendRef<BE, ConjugateInvariant>,
        S2: GLWESecretToBackendRef<BE> + GetDistribution + GLWEInfos;

    /// Encrypts the switch from `sk` to the embedded `sk_ci`.
    ///
    /// # Panics
    /// Before writing `res` or embedding `sk_ci`, when twice the degree of `sk_ci` or the degree of `sk` exceeds the
    /// key's, the rank of `sk_ci` differs from the key's output rank, the rank of `sk` from its input rank, `sk_ci` has
    /// the `NONE` distribution, [`Noise::check_encryption`] refuses `noise` at the key's `k`, or the scratch is below
    /// [`Self::glwe_ci_key_encrypt_sk_tmp_bytes`].
    fn glwe_ci_trace_key_encrypt_sk<D, S1, S2>(
        &self,
        res: &mut GLWECITraceKey<D, BE::ZnxWord>,
        sk_ci: &S1,
        sk: &S2,
        noise: Noise,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        D: Data,
        GLWECITraceKey<D, BE::ZnxWord>: GGLWEToBackendMut<BE>,
        S1: GLWESecretToBackendRef<BE, ConjugateInvariant> + GetDistribution,
        S2: GLWESecretToBackendRef<BE> + GetDistribution + GLWEInfos;
}

pub trait GLWECIKeyPreparedFactory<BE: Backend>
where
    Self: GLWESwitchingKeyPreparedFactory<BE>,
{
    fn glwe_ci_embed_key_prepared_alloc_from_infos<A>(&self, infos: &A) -> GLWECIEmbedKeyPrepared<BE::OwnedBuf, BE>
    where
        A: GGLWEInfos,
    {
        GLWECIKeyPrepared(self.glwe_switching_key_prepared_alloc_from_infos(infos), PhantomData)
    }

    fn glwe_ci_trace_key_prepared_alloc_from_infos<A>(&self, infos: &A) -> GLWECITraceKeyPrepared<BE::OwnedBuf, BE>
    where
        A: GGLWEInfos,
    {
        GLWECIKeyPrepared(self.glwe_switching_key_prepared_alloc_from_infos(infos), PhantomData)
    }

    fn glwe_ci_key_prepared_bytes_of_from_infos<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        self.glwe_switching_key_prepared_bytes_of_from_infos(infos)
    }

    fn glwe_ci_key_prepare_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    /// Prepares `other`, a key of the direction of `res`, into `res`: a [`GLWECIKey`](crate::layouts::GLWECIKey) or its matrix moved to
    /// any other holder, as [`GLWESwitchingKeyPreparedFactory::glwe_switching_key_prepare`] takes.
    fn glwe_ci_key_prepare<DR, O, M>(
        &self,
        res: &mut GLWECIKeyPrepared<DR, BE, M>,
        other: &O,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        DR: Data,
        GLWESwitchingKeyPrepared<DR, BE>: GGLWEPreparedToBackendMut<BE>,
        O: GGLWEToBackendRef<BE> + GLWESwitchingKeyDegrees;
}
