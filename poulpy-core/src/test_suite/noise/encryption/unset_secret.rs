use poulpy_hal::{
    api::{ScalarZnxAlloc, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Module, Ring, ScratchArena, ScratchOwned, Standard},
    source::Source,
    test_suite::TestParams,
};

use crate::{
    GGLWECompressedEncryptSk, GGSWCompressedEncryptSk, GGSWEncryptSk, GLWEAutomorphismKeyCompressedEncryptSk,
    GLWEAutomorphismKeyEncryptSk, GLWECompressedEncryptSk, GLWEEncryptSk, GLWESwitchingKeyCompressedEncryptSk,
    GLWESwitchingKeyEncryptSk, GLWETensorKeyCompressedEncryptSk, GLWETensorKeyEncryptSk, GLWEToLWEKeyEncryptSk, LWEEncryptSk,
    LWESwitchingKeyEncryptSk, LWEToGLWEKeyEncryptSk, Noise,
    api::GLWESecretPreparedFactory,
    layouts::{
        Base2K, Degree, Dnum, GGLWECompressedAlloc, GGLWELayout, GGSWAlloc, GGSWCompressedAlloc, GGSWLayout, GLWEAlloc,
        GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyCompressedAlloc, GLWECompressedAlloc, GLWELayout, GLWEPlaintextAlloc,
        GLWESecret, GLWESecretAlloc, GLWESecretLayout, GLWESwitchingKeyAlloc, GLWESwitchingKeyCompressedAlloc,
        GLWETensorKeyAlloc, GLWETensorKeyCompressedAlloc, GLWEToLWEKeyAlloc, LWEAlloc, LWEPlaintextAlloc, LWESecret,
        LWESecretAlloc, LWESwitchingKeyAlloc, LWEToGLWEKeyAlloc, Rank, TorusPrecision, prepared::GLWESecretPrepared,
    },
    test_suite::refusal::assert_refused_untouched,
};

const GLWE_NONE: &str = "glwe secret distribution is NONE (have you prepared the key?)";

type Secret<BE, Rg> =
    GLWESecret<<BE as poulpy_hal::layouts::Backend>::OwnedBuf, <BE as poulpy_hal::layouts::Backend>::ZnxWord, Rg>;
type Prepared<BE, Rg> = GLWESecretPrepared<<BE as poulpy_hal::layouts::Backend>::OwnedBuf, BE, Rg>;

/// Runs `encrypt` on `res` on exactly `bytes`, its query, of poisoned scratch and asserts the full message, then `res`,
/// both sources and the scratch unchanged.
fn assert_unset_secret_refused<BE, T>(
    message: &str,
    bytes: usize,
    res: &mut T,
    encrypt: impl FnOnce(&mut T, &mut Source, &mut Source, &mut ScratchArena<'_, BE>),
) where
    BE: poulpy_hal::layouts::Backend,
    T: Clone + PartialEq,
{
    assert_refused_untouched(message, bytes, res, |res| res.clone(), encrypt);
}

fn glwe_layout<BE: poulpy_hal::layouts::Backend>(params: &TestParams, module: &Module<BE>, rank: usize) -> GLWELayout {
    GLWELayout {
        n: module.n().into(),
        base2k: params.base2k.into(),
        k: (2 * params.base2k).into(),
        rank: rank.into(),
    }
}

fn gglwe_layout<BE: poulpy_hal::layouts::Backend>(
    params: &TestParams,
    module: &Module<BE>,
    rank_in: usize,
    rank_out: usize,
) -> GGLWELayout {
    let base2k: Base2K = params.base2k.into();
    GGLWELayout {
        n: module.n().into(),
        base2k,
        dnum: Dnum(2),
        k_digit: TorusPrecision::from(base2k),
        k_aux: TorusPrecision::from(base2k),
        k_offset: TorusPrecision(0),
        rank_in: Rank(rank_in as u32),
        rank_out: Rank(rank_out as u32),
        stride: 1,
    }
}

fn ggsw_layout<BE: poulpy_hal::layouts::Backend>(params: &TestParams, module: &Module<BE>) -> GGSWLayout {
    let base2k: Base2K = params.base2k.into();
    GGSWLayout {
        n: module.n().into(),
        base2k,
        dnum: Dnum(2),
        k_digit: TorusPrecision::from(base2k),
        k_aux: TorusPrecision::from(base2k),
        rank: Rank(1),
    }
}

fn unset_secret<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, rank: usize) -> Secret<BE, Rg>
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
{
    module.glwe_secret_alloc_from_infos(&GLWESecretLayout {
        n: module.n().into(),
        rank: rank.into(),
    })
}

/// Encrypting an LWE under a secret that was never sampled is refused before any draw or carve.
pub fn test_lwe_encrypt_sk_rejects_unset_secret<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: LWEEncryptSk<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let (n, base2k, k) = (
        Degree(module.n() as u32),
        Base2K(params.base2k as u32),
        TorusPrecision(2 * params.base2k as u32),
    );
    let mut res = module.lwe_alloc(n, base2k, k);
    let pt = module.lwe_plaintext_alloc(base2k, k);
    let sk: LWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.lwe_secret_alloc(n);
    assert_unset_secret_refused(
        "lwe secret distribution is NONE (have you prepared the key?)",
        module.lwe_encrypt_sk_tmp_bytes(&res),
        &mut res,
        |res, xe, xa, scratch| module.lwe_encrypt_sk(res, &pt, &sk, Noise::ENCRYPTION, xe, xa, scratch),
    );
}

/// Encrypting a GLWE, a zero or a GLWE with a given mask under a secret that was never sampled is refused before any
/// draw or carve.
pub fn test_glwe_encrypt_sk_rejects_unset_secret<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptSk<BE, Rg> + GLWESecretPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(params, module, 1);
    let mut res = module.glwe_alloc_from_infos(&layout);
    let pt = module.glwe_plaintext_alloc_from_infos(&layout);
    let sk: Prepared<BE, Rg> = module.glwe_secret_prepared_alloc(Rank(1));
    let bytes: usize = module.glwe_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, xa, scratch| {
        module.glwe_encrypt_sk(res, &pt, &sk, Noise::ENCRYPTION, xe, xa, scratch)
    });
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, xa, scratch| {
        module.glwe_encrypt_zero_sk(res, &sk, Noise::ENCRYPTION, xe, xa, scratch)
    });
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, _, scratch| {
        module.glwe_encrypt_sk_with_mask(res, &pt, &sk, Noise::ENCRYPTION, xe, scratch)
    });
}

/// Encrypting a compressed GLWE or zero under a secret that was never sampled is refused before any draw or carve.
pub fn test_glwe_compressed_encrypt_sk_rejects_unset_secret<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWECompressedEncryptSk<BE, Rg> + GLWESecretPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(params, module, 1);
    let mut res = module.glwe_compressed_alloc_from_infos(&layout);
    let pt = module.glwe_plaintext_alloc_from_infos(&layout);
    let sk: Prepared<BE, Rg> = module.glwe_secret_prepared_alloc(Rank(1));
    let bytes: usize = module.glwe_compressed_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, _, scratch| {
        module.glwe_compressed_encrypt_sk(res, &pt, &sk, Noise::ENCRYPTION, [1u8; 32].into(), xe, scratch)
    });
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, _, scratch| {
        module.glwe_compressed_encrypt_zero_sk(res, &sk, Noise::ENCRYPTION, [1u8; 32].into(), xe, scratch)
    });
}

/// Encrypting a compressed GGLWE under a secret that was never sampled is refused before any draw or carve.
pub fn test_gglwe_compressed_encrypt_sk_rejects_unset_secret<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GGLWECompressedEncryptSk<BE, Rg> + GLWESecretPreparedFactory<BE, Rg> + ScalarZnxAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = gglwe_layout(params, module, 1, 1);
    let mut res = module.gglwe_compressed_alloc_from_infos(&layout);
    let pt = module.scalar_znx_alloc(module.n(), 1);
    let sk: Prepared<BE, Rg> = module.glwe_secret_prepared_alloc(Rank(1));
    let bytes: usize = module.gglwe_compressed_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, _, scratch| {
        module.gglwe_compressed_encrypt_sk(res, &pt, &sk, Noise::ENCRYPTION, [1u8; 32].into(), xe, scratch)
    });
}

/// Encrypting a GGSW, plain or compressed, under a secret that was never sampled is refused before any draw or carve.
pub fn test_ggsw_encrypt_sk_rejects_unset_secret<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GGSWEncryptSk<BE, Rg> + GGSWCompressedEncryptSk<BE, Rg> + GLWESecretPreparedFactory<BE, Rg> + ScalarZnxAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = ggsw_layout(params, module);
    let pt = module.scalar_znx_alloc(module.n(), 1);
    let sk: Prepared<BE, Rg> = module.glwe_secret_prepared_alloc(Rank(1));
    let mut res = module.ggsw_alloc_from_infos(&layout);
    let bytes: usize = module.ggsw_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, xa, scratch| {
        module.ggsw_encrypt_sk(res, &pt, &sk, Noise::ENCRYPTION, xe, xa, scratch)
    });
    let mut res = module.ggsw_compressed_alloc_from_infos(&layout);
    let bytes: usize = module.ggsw_compressed_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, _, scratch| {
        module.ggsw_compressed_encrypt_sk(res, &pt, &sk, Noise::ENCRYPTION, [1u8; 32].into(), xe, scratch)
    });
}

/// Encrypting a switching key, plain or compressed, to an output secret that was never sampled is refused before any
/// draw or carve.
pub fn test_glwe_switching_key_encrypt_sk_rejects_unset_secret<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWESwitchingKeyEncryptSk<BE, Rg> + GLWESwitchingKeyCompressedEncryptSk<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = gglwe_layout(params, module, 1, 1);
    let (sk_in, sk_out) = (unset_secret(module, 1), unset_secret(module, 1));
    let mut res = module.glwe_switching_key_alloc_from_infos(&layout);
    let bytes: usize = module.glwe_switching_key_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, xa, scratch| {
        module.glwe_switching_key_encrypt_sk(res, &sk_in, &sk_out, Noise::ENCRYPTION, xe, xa, scratch)
    });
    let mut res = module.glwe_switching_key_compressed_alloc_from_infos(&layout);
    let bytes: usize = module.glwe_switching_key_compressed_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, _, scratch| {
        module.glwe_switching_key_compressed_encrypt_sk(res, &sk_in, &sk_out, Noise::ENCRYPTION, [1u8; 32].into(), xe, scratch)
    });
}

/// Encrypting an automorphism key, plain or compressed, under a secret that was never sampled is refused before any
/// draw or carve.
pub fn test_glwe_automorphism_key_encrypt_sk_rejects_unset_secret<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEAutomorphismKeyEncryptSk<BE, Rg> + GLWEAutomorphismKeyCompressedEncryptSk<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = gglwe_layout(params, module, 1, 1);
    let sk = unset_secret(module, 1);
    let mut res = module.glwe_automorphism_key_alloc_from_infos(&layout);
    let bytes: usize = module.glwe_automorphism_key_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, xa, scratch| {
        module.glwe_automorphism_key_encrypt_sk(res, 5, &sk, Noise::ENCRYPTION, xe, xa, scratch)
    });
    let mut res = module.glwe_automorphism_key_compressed_alloc_from_infos(&layout);
    let bytes: usize = module.glwe_automorphism_key_compressed_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, _, scratch| {
        module.glwe_automorphism_key_compressed_encrypt_sk(res, 5, &sk, Noise::ENCRYPTION, [1u8; 32].into(), xe, scratch)
    });
}

/// Encrypting a tensor key, plain or compressed, under a secret that was never sampled is refused before any draw or
/// carve.
pub fn test_glwe_tensor_key_encrypt_sk_rejects_unset_secret<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWETensorKeyEncryptSk<BE, Rg> + GLWETensorKeyCompressedEncryptSk<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let sk = unset_secret(module, 1);
    let layout = gglwe_layout(params, module, 1, 1);
    let mut res = module.glwe_tensor_key_alloc_from_infos(&layout);
    let bytes: usize = module.glwe_tensor_key_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, xa, scratch| {
        module.glwe_tensor_key_encrypt_sk(res, &sk, Noise::ENCRYPTION, xe, xa, scratch)
    });
    let mut res = module.glwe_tensor_key_compressed_alloc_from_infos(&layout);
    let bytes: usize = module.glwe_tensor_key_compressed_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, _, scratch| {
        module.glwe_tensor_key_compressed_encrypt_sk(res, &sk, Noise::ENCRYPTION, [1u8; 32].into(), xe, scratch)
    });
}

/// Encrypting a GLWE-to-LWE, LWE switching or LWE-to-GLWE key to an output secret that was never sampled is refused
/// before any draw or carve.
pub fn test_lwe_switching_key_encrypt_sk_rejects_unset_secret<BE: crate::test_suite::noise::TestBackend>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>:
        GLWEToLWEKeyEncryptSk<BE> + LWESwitchingKeyEncryptSk<BE> + LWEToGLWEKeyEncryptSk<BE> + GLWESecretPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = gglwe_layout(params, module, 1, 1);
    let sk_glwe = unset_secret(module, 1);
    let sk_glwe_prepared: Prepared<BE, Standard> = module.glwe_secret_prepared_alloc(Rank(1));
    let n = Degree(module.n() as u32);
    let sk_lwe_in: LWESecret<BE::OwnedBuf, BE::ZnxWord> = module.lwe_secret_alloc(n);
    let sk_lwe_out: LWESecret<BE::OwnedBuf, BE::ZnxWord> = module.lwe_secret_alloc(n);
    let mut res = module.glwe_to_lwe_key_alloc_from_infos(&layout);
    let bytes: usize = module.glwe_to_lwe_key_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, xa, scratch| {
        module.glwe_to_lwe_key_encrypt_sk(res, &sk_lwe_out, &sk_glwe, Noise::ENCRYPTION, xe, xa, scratch)
    });
    let mut res = module.lwe_switching_key_alloc_from_infos(&layout);
    let bytes: usize = module.lwe_switching_key_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, xa, scratch| {
        module.lwe_switching_key_encrypt_sk(res, &sk_lwe_in, &sk_lwe_out, Noise::ENCRYPTION, xe, xa, scratch)
    });
    let mut res = module.lwe_to_glwe_key_alloc_from_infos(&layout);
    let bytes: usize = module.lwe_to_glwe_key_encrypt_sk_tmp_bytes(&layout);
    assert_unset_secret_refused(GLWE_NONE, bytes, &mut res, |res, xe, xa, scratch| {
        module.lwe_to_glwe_key_encrypt_sk(res, &sk_lwe_in, &sk_glwe_prepared, Noise::ENCRYPTION, xe, xa, scratch)
    });
}
