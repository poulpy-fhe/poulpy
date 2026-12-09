//! Encryption operations expressed entirely through other core operations.
//!
//! Defaults dispatch through the selected backend, so overriding a primitive
//! also changes every derived operation that uses it.

#![allow(clippy::too_many_arguments)]

use crate::layouts::{operand_degree, pairs};
use crate::{
    Distribution, GLWENormalize, GetDistribution, GetDistributionMut, Noise, ScratchArenaTakeGLWEPlaintext,
    ScratchArenaTakeGLWESecretPrepared, ScratchArenaTakeGLWESecretTensor,
    api::{GLWEPlaintextBytesOf, GLWESecretPreparedFactory, GLWESecretTensorBytesOf},
    fresh_noise_model::{PublicKeyBodyNoise, public_key_encryption_noise, public_key_sample_precision},
    layouts::{
        GGLWECompressedSeedMut, GGLWECompressedToBackendMut, GGLWEInfos, GGLWEToBackendMut, GGSWAtViewMut, GGSWInfos,
        GGSWToBackendMut, GLWEInfos, GLWEPlaintext, GLWEPublicKeyAtViewMut, GLWEPublicKeyToBackendMut, GLWESecretToBackendRef,
        GLWEToBackendMut, GLWEToBackendRef, LWEToBackendMut,
        compressed::{GLWEPublicKeyCompressedSeedMut, GLWEPublicKeyCompressedToBackendMut},
        prepared::{GLWEPublicKeyPreparedToBackendRef, GLWESecretPreparedToBackendRef},
    },
    oep::EncryptionImpl,
    reference::encryption::glwe_encrypt_pk_checks,
};
use poulpy_hal::{
    layouts::{Module, Ring, ScalarZnxToBackendRef, ScratchArena, ZnxInfos},
    source::{PublicSeed, Source},
};

/// Reconstruct a mask using the backend's source-driven mask sampler.
pub(crate) fn glwe_fill_mask_from_seed_derived<BE: EncryptionImpl<Rg>, R: GLWEToBackendMut<BE, Rg>, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    seed_xa: PublicSeed,
) {
    BE::glwe_fill_mask_from_source(module, res, &mut Source::new(*seed_xa.as_bytes()));
}

/// Reconstruct an LWE mask using the backend's source-driven mask sampler.
pub(crate) fn lwe_fill_mask_from_seed_derived<BE: EncryptionImpl<Rg>, R: LWEToBackendMut<BE, Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    res: &mut R,
    seed_xa: PublicSeed,
) {
    BE::lwe_fill_mask_from_source(module, base2k, res, &mut Source::new(*seed_xa.as_bytes()));
}

pub(crate) fn glwe_public_key_generate_tmp_bytes_derived<BE: EncryptionImpl<Rg>, A: GLWEInfos, Rg: Ring>(
    module: &Module<BE>,
    infos: &A,
) -> usize {
    operand_degree(module.n(), &[infos.n()]);
    BE::glwe_encrypt_sk_tmp_bytes(module, infos).max(module.glwe_normalize_tmp_bytes())
}

pub(crate) fn glwe_public_key_generate_derived<BE, R, S, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    sk: &S,
    noise: Noise,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: EncryptionImpl<Rg>,
    R: GLWEPublicKeyToBackendMut<BE, Rg> + GetDistributionMut + GLWEInfos,
    S: GLWESecretPreparedToBackendRef<BE, Rg> + GetDistribution,
{
    {
        let sk_ref = sk.to_backend_ref();

        operand_degree(module.n(), &[res.n(), sk_ref.n()]);

        match sk_ref.dist {
            Distribution::NONE => panic!("invalid sk: SecretDistribution::NONE"),
            Distribution::ENCAPSULATED(_) => {
                panic!("invalid sk: encapsulated secrets cannot back a public key")
            }
            _ => {}
        }

        let tmp_bytes: usize = glwe_public_key_generate_tmp_bytes_derived(module, res);
        noise.check_encryption(res.k().as_usize());
        assert!(
            scratch.available() >= tmp_bytes,
            "insufficient scratch for GLWE public key generation"
        );
        let mut pk = res.to_backend_mut();
        for l in 0..pk.rank().as_usize() {
            let mut entry = GLWEPublicKeyAtViewMut::<BE, Rg>::at_view_mut(&mut pk, l);
            BE::glwe_encrypt_zero_sk(module, &mut entry, sk, noise, source_xe, source_xa, scratch);
            module.glwe_normalize_assign(&mut entry, scratch);
        }
        scratch.wipe(tmp_bytes);
    }
    res.set_noise(crate::component_noise::fresh_sk_noise(*sk.dist(), res, noise));
    *res.dist_mut() = *sk.dist();
}

pub(crate) fn glwe_public_key_compressed_generate_tmp_bytes_derived<BE: EncryptionImpl<Rg>, A: GLWEInfos, Rg: Ring>(
    module: &Module<BE>,
    infos: &A,
) -> usize {
    operand_degree(module.n(), &[infos.n()]);
    BE::glwe_compressed_encrypt_sk_tmp_bytes(module, infos)
}

pub(crate) fn glwe_public_key_compressed_generate_derived<BE, R, S, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    sk: &S,
    noise: Noise,
    seed: PublicSeed,
    source_xe: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: EncryptionImpl<Rg>,
    R: GLWEPublicKeyCompressedToBackendMut<BE, Rg> + GLWEPublicKeyCompressedSeedMut + GetDistributionMut + GLWEInfos,
    S: GLWESecretPreparedToBackendRef<BE, Rg> + GetDistribution,
{
    {
        let sk_ref = sk.to_backend_ref();
        operand_degree(module.n(), &[res.n(), sk_ref.n()]);
        match sk_ref.dist {
            Distribution::NONE => panic!("invalid sk: SecretDistribution::NONE"),
            Distribution::ENCAPSULATED(_) => {
                panic!("invalid sk: encapsulated secrets cannot back a public key")
            }
            _ => {}
        }
    }
    noise.check_encryption(res.k().as_usize());
    assert!(
        scratch.available() >= glwe_public_key_compressed_generate_tmp_bytes_derived(module, res),
        "insufficient scratch for compressed GLWE public key generation"
    );
    let mut seeds = Source::new(*seed.as_bytes());
    let entry_seeds: Vec<PublicSeed> = (0..res.rank().as_usize()).map(|_| seeds.new_public_seed()).collect();
    {
        let mut pk = res.to_backend_mut();
        for (l, entry_seed) in entry_seeds.iter().enumerate() {
            BE::glwe_compressed_encrypt_zero_sk(module, &mut pk.at_view_mut(l), sk, noise, *entry_seed, source_xe, scratch);
        }
    }
    res.seed_mut().copy_from_slice(&entry_seeds);
    res.set_noise(crate::component_noise::fresh_sk_noise(*sk.dist(), res, noise));
    *res.dist_mut() = *sk.dist();
}

pub(crate) fn glwe_encrypt_pk_derived<BE, R, P, K, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    pt: &P,
    pk: &K,
    source_xu: &mut Source,
    source_xe: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: EncryptionImpl<Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
    P: GLWEToBackendRef<BE, Rg> + GLWEInfos,
    K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos,
{
    glwe_encrypt_pk_at_col_derived(module, res, Some((pt, 0)), pk, source_xu, source_xe, scratch);
}

/// Draws the fresh errors at the precision the noise model selects, then records its estimate.
pub(crate) fn glwe_encrypt_pk_at_col_derived<BE, R, P, K, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    pt: Option<(&P, usize)>,
    pk: &K,
    source_xu: &mut Source,
    source_xe: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: EncryptionImpl<Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
    P: GLWEToBackendRef<BE, Rg> + GLWEInfos,
    K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos,
{
    let noise = public_key_encryption_noise::<BE, _, _, Rg>(res, pk, PublicKeyBodyNoise::Sampled);
    let k_sample = public_key_sample_precision::<BE, _, _, Rg>(res, pk);
    BE::glwe_encrypt_pk_sampled_at(module, res, pt, true, pk, k_sample, source_xu, source_xe, scratch);
    res.set_noise(noise);
}

pub(crate) fn glwe_encrypt_pk_smudged_tmp_bytes_derived<BE: EncryptionImpl<Rg>, R: GLWEInfos, K: GLWEInfos, Rg: Ring>(
    module: &Module<BE>,
    res_infos: &R,
    pk_infos: &K,
) -> usize {
    BE::glwe_encrypt_pk_tmp_bytes(module, res_infos, pk_infos).max(BE::vec_znx_normalize_tmp_bytes(module))
}

/// Public-key encryption without a body error, then the flood on the canonical
/// body at the output's precision, normalized once more.
pub(crate) fn glwe_encrypt_pk_smudged_derived<BE, R, P, K, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    pt: &P,
    pk: &K,
    flood: Noise,
    source_xu: &mut Source,
    source_xe: &mut Source,
    source_smudge: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: EncryptionImpl<Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
    P: GLWEToBackendRef<BE, Rg> + GLWEInfos,
    K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos,
{
    let (base2k, k): (usize, usize) = (res.base2k().into(), res.k().as_usize());
    flood.assert_valid_for(base2k, k);
    let tmp_bytes: usize = glwe_encrypt_pk_smudged_tmp_bytes_derived(module, res, pk);
    assert!(
        scratch.available() >= tmp_bytes,
        "insufficient scratch for smudged GLWE public-key encryption"
    );
    let noise = public_key_encryption_noise::<BE, _, _, Rg>(res, pk, PublicKeyBodyNoise::Flood(flood));
    let k_sample = public_key_sample_precision::<BE, _, _, Rg>(res, pk);
    BE::glwe_encrypt_pk_sampled_at(module, res, Some((pt, 0)), false, pk, k_sample, source_xu, source_xe, scratch);
    {
        let mut res = res.to_backend_mut();
        BE::vec_znx_add_noise(module, base2k, k, &mut res.data, 0, flood, &source_smudge.new_private_seed());
        BE::vec_znx_normalize_assign(module, base2k, k, 0, &mut res.data, 0, scratch);
    }
    scratch.wipe(tmp_bytes);
    res.set_noise(noise);
}

pub(crate) fn glwe_encrypt_zero_pk_derived<BE, R, K, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    pk: &K,
    source_xu: &mut Source,
    source_xe: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: EncryptionImpl<Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
    K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos,
{
    glwe_encrypt_pk_at_col_derived::<BE, R, GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg>, K, Rg>(
        module, res, None, pk, source_xu, source_xe, scratch,
    );
}

pub(crate) fn ggsw_encrypt_pk_tmp_bytes_derived<BE: EncryptionImpl<Rg>, R: GGSWInfos, K: GLWEInfos, Rg: Ring>(
    module: &Module<BE>,
    res_infos: &R,
    pk_infos: &K,
) -> usize {
    operand_degree(module.n(), &[res_infos.n()]);
    BE::scratch_aligned(module.glwe_plaintext_bytes_of_from_infos(res_infos))
        + BE::glwe_encrypt_pk_tmp_bytes(module, res_infos, pk_infos).max(BE::vec_znx_normalize_tmp_bytes(module))
}

pub(crate) fn ggsw_encrypt_pk_derived<BE, R, P, K, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    pt: &P,
    pk: &K,
    source_xu: &mut Source,
    source_xe: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: EncryptionImpl<Rg>,
    R: GGSWToBackendMut<BE, Rg> + GGSWInfos + GGSWAtViewMut<BE, Rg>,
    P: ScalarZnxToBackendRef<BE, Rg> + ZnxInfos,
    K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos,
{
    let noise = public_key_encryption_noise::<BE, _, _, Rg>(res, pk, PublicKeyBodyNoise::Sampled);
    let k_sample = public_key_sample_precision::<BE, _, _, Rg>(res, pk);
    operand_degree(module.n(), &[res.n(), pt.n().into(), pk.n()]);
    glwe_encrypt_pk_checks::<BE, Rg, _, _>(module.n(), res, Some((res.base2k(), res.n())), pk, k_sample);
    assert!(
        scratch.available() >= ggsw_encrypt_pk_tmp_bytes_derived(module, res, pk),
        "insufficient scratch for GGSW public-key encryption"
    );
    let tmp_bytes: usize = ggsw_encrypt_pk_tmp_bytes_derived(module, res, pk);
    {
        let (base2k, k): (usize, usize) = (res.base2k().into(), res.k().as_usize());
        let k_digit: usize = res.k_digit().as_usize();
        let rank: usize = res.rank().into();
        let (mut tmp_pt, mut scratch_1) = scratch.borrow().take_glwe_plaintext_scratch(res);
        for row in 0..res.dnum().into() {
            // The encryption adds the plaintext's limbs to its accumulator as they are.
            crate::gadget::gglwe_gadget_row_plaintext(
                module,
                &mut tmp_pt.data,
                0,
                base2k,
                k,
                row,
                k_digit,
                0,
                &pt.to_backend_ref(),
                0,
                &mut scratch_1.borrow(),
            );
            for col in 0..rank + 1 {
                BE::glwe_encrypt_pk_sampled_at(
                    module,
                    &mut res.at_view_mut(row, col),
                    Some((&tmp_pt, col)),
                    true,
                    pk,
                    k_sample,
                    source_xu,
                    source_xe,
                    &mut scratch_1.borrow(),
                );
            }
        }
    }
    scratch.wipe(tmp_bytes);
    res.set_noise(noise);
}

pub(crate) fn glwe_tensor_key_encrypt_sk_tmp_bytes_derived<BE, A, Rg: Ring>(module: &Module<BE>, infos: &A) -> usize
where
    BE: EncryptionImpl<Rg>,
    A: GGLWEInfos,
{
    operand_degree(module.n(), &[infos.n()]);

    let sk_prepared: usize = module.glwe_secret_prepared_bytes_of(infos.rank_out());
    let sk_tensor: usize = module.glwe_secret_tensor_bytes_of_from_infos(infos);

    let lvl_0: usize = sk_prepared;
    let lvl_1: usize = sk_tensor;
    let lvl_2_prepare: usize = BE::glwe_secret_tensor_from_glwe_secret_tmp_bytes(module, infos.rank());
    let lvl_2_encrypt: usize = BE::gglwe_encrypt_sk_tmp_bytes(module, infos);

    BE::scratch_aligned(lvl_0) + BE::scratch_aligned(lvl_1) + lvl_2_prepare.max(lvl_2_encrypt)
}

pub(crate) fn glwe_tensor_key_encrypt_sk_derived<BE, R, S, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    sk: &S,
    noise: Noise,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: EncryptionImpl<Rg>,
    R: GGLWEToBackendMut<BE, Rg> + GGLWEInfos,
    S: GLWESecretToBackendRef<BE, Rg> + GetDistribution + GLWEInfos,
{
    assert!(
        res.rank_out() == sk.rank(),
        "the tensor key's output rank differs from the secret's rank"
    );
    // A tensor key's infos derive its input rank from its output rank; the nested encryption reads the stored one.
    assert!(
        res.to_backend_mut().rank_in().as_usize() == pairs(sk.rank().as_usize()),
        "the plaintext's column count differs from the key's input rank"
    );
    operand_degree(module.n(), &[res.n(), sk.n()]);
    crate::layouts::assert_no_row_offset("glwe_tensor_key_encrypt_sk", &*res);
    crate::layouts::assert_secret_set(sk.dist());
    noise.check_encryption(res.k().as_usize());
    assert!(
        scratch.available() >= glwe_tensor_key_encrypt_sk_tmp_bytes_derived(module, res),
        "insufficient scratch for GLWE tensor key encryption"
    );
    let tmp_bytes: usize = glwe_tensor_key_encrypt_sk_tmp_bytes_derived(module, res);
    {
        let scratch = scratch.borrow();
        let (mut sk_prepared, scratch_1) = scratch.take_glwe_secret_prepared_scratch(res.n(), res.rank());
        let (mut sk_tensor, mut scratch_2) = scratch_1.take_glwe_secret_tensor_scratch(res.n().as_usize().into(), res.rank());
        BE::glwe_secret_prepare(module, &mut sk_prepared, sk);
        BE::glwe_secret_tensor_from_glwe_secret(module, &mut sk_tensor, sk, &mut scratch_2.borrow());

        let sk_tensor_data = sk_tensor.data_mut();
        BE::gglwe_encrypt_sk(
            module,
            res,
            &sk_tensor_data,
            &sk_prepared,
            noise,
            source_xe,
            source_xa,
            &mut scratch_2,
        );
    }
    scratch.wipe(tmp_bytes);
}

pub(crate) fn glwe_tensor_key_compressed_encrypt_sk_tmp_bytes_derived<BE, A, Rg: Ring>(module: &Module<BE>, infos: &A) -> usize
where
    BE: EncryptionImpl<Rg>,
    A: GGLWEInfos,
{
    operand_degree(module.n(), &[infos.n()]);

    let sk_prepared: usize = module.glwe_secret_prepared_bytes_of(infos.rank_out());
    let sk_tensor: usize = module.glwe_secret_tensor_bytes_of_from_infos(infos);

    let lvl_0: usize = sk_prepared;
    let lvl_1: usize = sk_tensor;
    let lvl_2_prepare: usize = BE::glwe_secret_tensor_from_glwe_secret_tmp_bytes(module, infos.rank());
    let lvl_2_encrypt: usize = BE::gglwe_compressed_encrypt_sk_tmp_bytes(module, infos);

    BE::scratch_aligned(lvl_0) + BE::scratch_aligned(lvl_1) + lvl_2_prepare.max(lvl_2_encrypt)
}

pub(crate) fn glwe_tensor_key_compressed_encrypt_sk_derived<BE, R, S, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    sk: &S,
    noise: Noise,
    seed_xa: PublicSeed,
    source_xe: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: EncryptionImpl<Rg>,
    R: GGLWEInfos + GGLWECompressedToBackendMut<BE, Rg> + GGLWECompressedSeedMut,
    S: GLWESecretToBackendRef<BE, Rg> + GetDistribution + GLWEInfos,
{
    assert!(
        res.rank_out() == sk.rank(),
        "the tensor key's output rank differs from the secret's rank"
    );
    // A tensor key's infos derive its input rank from its output rank; the nested encryption reads the stored one.
    assert!(
        res.to_backend_mut().rank_in().as_usize() == pairs(sk.rank().as_usize()),
        "the plaintext's column count differs from the key's input rank"
    );
    operand_degree(module.n(), &[res.n(), sk.n()]);
    crate::layouts::assert_no_row_offset("glwe_tensor_key_compressed_encrypt_sk", &*res);
    crate::layouts::assert_secret_set(sk.dist());
    noise.check_encryption(res.k().as_usize());
    assert!(
        scratch.available() >= glwe_tensor_key_compressed_encrypt_sk_tmp_bytes_derived(module, res),
        "insufficient scratch for compressed GLWE tensor key encryption"
    );
    let tmp_bytes: usize = glwe_tensor_key_compressed_encrypt_sk_tmp_bytes_derived(module, res);
    {
        let scratch = scratch.borrow();
        let (mut sk_prepared, scratch_1) = scratch.take_glwe_secret_prepared_scratch(res.n(), res.rank());
        let (mut sk_tensor, mut scratch_2) = scratch_1.take_glwe_secret_tensor_scratch(res.n().as_usize().into(), res.rank());
        BE::glwe_secret_prepare(module, &mut sk_prepared, sk);
        BE::glwe_secret_tensor_from_glwe_secret(module, &mut sk_tensor, sk, &mut scratch_2.borrow());

        let sk_tensor_data = sk_tensor.data_mut();
        BE::gglwe_compressed_encrypt_sk(
            module,
            res,
            &sk_tensor_data,
            &sk_prepared,
            noise,
            seed_xa,
            source_xe,
            &mut scratch_2,
        );
    }
    scratch.wipe(tmp_bytes);
}
