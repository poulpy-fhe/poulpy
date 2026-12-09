//! Degree switch expressed by composing HAL operations, and the conjugate-invariant key
//! encryptions composed from the secret embedding and the selected switching-key encryption.
use poulpy_hal::{
    layouts::{Backend, ConjugateInvariant, Data, Module, ScratchArena},
    source::Source,
};

use crate::{
    GetDistribution, Noise, ScratchArenaTakeGLWESecret,
    api::GLWESecretBytesOf,
    layouts::{
        Degree, GGLWEInfos, GGLWEPreparedToBackendMut, GGLWEToBackendMut, GGLWEToBackendRef, GLWECIEmbedKey, GLWECIKeyPrepared,
        GLWECITraceKey, GLWEInfos, GLWESecretToBackendRef, GLWESwitchingKeyDegrees, GLWESwitchingKeyPrepared, GLWEToBackendMut,
        GLWEToBackendRef, LWEInfos, Rank,
    },
    oep::GLWECIConversionImpl,
};

/// Writes each column of `a` into `res` at the degree of `res`: `X -> X^(N_res / N_a)`
/// when it is larger, the coefficients at multiples of the ratio when it is smaller.
/// `res` keeps the canonical flag of `a`.
pub(crate) fn glwe_switch_degree_derived<BE, R, A>(module: &Module<BE>, res: &mut R, a: &A)
where
    BE: GLWECIConversionImpl,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
{
    assert_eq!(res.rank(), a.rank());
    assert_eq!(res.base2k(), a.base2k());
    res.set_canonical(a.is_canonical());
    let mut res = res.to_backend_mut();
    let a = a.to_backend_ref();
    for col in 0..res.rank().as_usize() + 1 {
        BE::vec_znx_switch_ring(module, &mut res.data, col, &a.data, col);
    }
}

/// Refuses, before `sk_ci` is embedded into the scratch, what the nested embedding and switching-key encryption refuse.
fn assert_ci_key_secrets<BE, K, S1, S2>(key: &K, sk_ci: &S1, sk: &S2, ci_rank: Rank, sk_rank: Rank)
where
    BE: Backend,
    K: GGLWEInfos,
    S1: GLWESecretToBackendRef<BE, ConjugateInvariant>,
    S2: GLWEInfos,
{
    let sk_ci = sk_ci.to_backend_ref();
    assert!(
        2 * sk_ci.n().as_usize() <= key.n().as_usize(),
        "conjugate-invariant key encryption: embedded secret degree exceeds the key's"
    );
    assert!(
        sk_ci.rank() == ci_rank,
        "conjugate-invariant key encryption: conjugate-invariant secret rank differs from the key's"
    );
    assert!(
        sk.n().as_usize() <= key.n().as_usize(),
        "conjugate-invariant key encryption: secret degree exceeds the key's"
    );
    assert!(
        sk.rank() == sk_rank,
        "conjugate-invariant key encryption: secret rank differs from the key's"
    );
}

pub(crate) fn glwe_ci_key_encrypt_sk_tmp_bytes_derived<BE, A>(module: &Module<BE>, infos: &A) -> usize
where
    BE: GLWECIConversionImpl,
    A: GGLWEInfos,
{
    let sk_embedded: usize = module.glwe_secret_bytes_of(infos.n(), infos.rank_in().max(infos.rank_out()));
    BE::scratch_aligned(sk_embedded) + BE::glwe_switching_key_encrypt_sk_tmp_bytes(module, infos)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn glwe_ci_embed_key_encrypt_sk_derived<BE, D, S1, S2>(
    module: &Module<BE>,
    res: &mut GLWECIEmbedKey<D, BE::ZnxWord>,
    sk_ci: &S1,
    sk: &S2,
    noise: Noise,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: GLWECIConversionImpl,
    D: Data,
    GLWECIEmbedKey<D, BE::ZnxWord>: GGLWEToBackendMut<BE>,
    S1: GLWESecretToBackendRef<BE, ConjugateInvariant>,
    S2: GLWESecretToBackendRef<BE> + GetDistribution + GLWEInfos,
{
    assert_ci_key_secrets::<BE, _, _, _>(res, sk_ci, sk, res.rank_in(), res.rank_out());
    crate::layouts::assert_secret_set(sk.dist());
    let tmp_bytes: usize = glwe_ci_key_encrypt_sk_tmp_bytes_derived(module, res);
    noise.check_encryption(res.k().as_usize());
    assert!(
        scratch.available() >= tmp_bytes,
        "insufficient scratch for conjugate-invariant key encryption"
    );
    {
        let sk_ci_ref = sk_ci.to_backend_ref();
        let n: Degree = (2 * sk_ci_ref.n().as_usize()).into();
        let (mut sk_embedded, mut scratch_1) = scratch.borrow().take_glwe_secret_scratch(n, sk_ci_ref.rank());
        BE::glwe_secret_ci_embed(module, &mut sk_embedded, sk_ci);
        BE::glwe_switching_key_encrypt_sk(module, res, &sk_embedded, sk, noise, source_xe, source_xa, &mut scratch_1);
    }
    scratch.wipe(tmp_bytes);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn glwe_ci_trace_key_encrypt_sk_derived<BE, D, S1, S2>(
    module: &Module<BE>,
    res: &mut GLWECITraceKey<D, BE::ZnxWord>,
    sk_ci: &S1,
    sk: &S2,
    noise: Noise,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: GLWECIConversionImpl,
    D: Data,
    GLWECITraceKey<D, BE::ZnxWord>: GGLWEToBackendMut<BE>,
    S1: GLWESecretToBackendRef<BE, ConjugateInvariant> + GetDistribution,
    S2: GLWESecretToBackendRef<BE> + GetDistribution + GLWEInfos,
{
    assert_ci_key_secrets::<BE, _, _, _>(res, sk_ci, sk, res.rank_out(), res.rank_in());
    crate::layouts::assert_secret_set(sk_ci.dist());
    let tmp_bytes: usize = glwe_ci_key_encrypt_sk_tmp_bytes_derived(module, res);
    noise.check_encryption(res.k().as_usize());
    assert!(
        scratch.available() >= tmp_bytes,
        "insufficient scratch for conjugate-invariant key encryption"
    );
    {
        let sk_ci_ref = sk_ci.to_backend_ref();
        let n: Degree = (2 * sk_ci_ref.n().as_usize()).into();
        let (mut sk_embedded, mut scratch_1) = scratch.borrow().take_glwe_secret_scratch(n, sk_ci_ref.rank());
        BE::glwe_secret_ci_embed(module, &mut sk_embedded, sk_ci);
        BE::glwe_switching_key_encrypt_sk(module, res, sk, &sk_embedded, noise, source_xe, source_xa, &mut scratch_1);
    }
    scratch.wipe(tmp_bytes);
}

pub(crate) fn glwe_ci_key_prepare_tmp_bytes_derived<BE, A>(module: &Module<BE>, infos: &A) -> usize
where
    BE: GLWECIConversionImpl,
    A: GGLWEInfos,
{
    BE::glwe_switching_key_prepare_tmp_bytes(module, infos)
}

pub(crate) fn glwe_ci_key_prepare_derived<BE, DR, O, M>(
    module: &Module<BE>,
    res: &mut GLWECIKeyPrepared<DR, BE, M>,
    other: &O,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: GLWECIConversionImpl,
    DR: Data,
    GLWESwitchingKeyPrepared<DR, BE>: GGLWEPreparedToBackendMut<BE>,
    O: GGLWEToBackendRef<BE> + GLWESwitchingKeyDegrees,
{
    BE::glwe_switching_key_prepare(module, &mut res.0, other, scratch);
}
