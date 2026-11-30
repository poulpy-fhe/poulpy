//! Key fixtures: tensor, automorphism, switching and encapsulation keys, prepared or unprepared, and their
//! transfer to another backend.

use std::collections::HashMap;

use poulpy_core::{
    Distribution, GLWEAutomorphismKeyEncryptSk, GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk, GetDistributionMut,
    TransferInto,
    api::{
        GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling, GLWESwitchingKeyPreparedFactory,
        GLWETensorKeyPreparedFactory,
    },
    layouts::{
        Base2K, Dnum, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, GLWEAutomorphismKeyPrepared,
        GLWELayout, GLWESecret, GLWESecretAlloc, GLWESecretPrepared, GLWESwitchingKey, GLWESwitchingKeyAlloc,
        GLWESwitchingKeyLayout, GLWESwitchingKeyPrepared, GLWETensorKey, GLWETensorKeyAlloc, GLWETensorKeyLayout,
        GLWETensorKeyPrepared, TorusPrecision,
    },
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, CopyFromHost, CopyToHost, Module};

use crate::test_suite::helpers::encryption::{CT_BASE2K, GBFVEncryptionTestModule, HAMMING_WEIGHT, SeedRole};

/// A prepared tensor key of the secret [`secret`] samples from `seed` for `layout`, covering
/// products of width `k_in`, in digits of one limb: [`tensor_key_raw`] prepared.
pub(crate) fn tensor_key<BE>(
    module: &Module<BE>,
    layout: &GLWELayout,
    seed: u8,
    k_in: usize,
) -> GLWETensorKeyPrepared<BE::OwnedBuf, BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    prepare_tensor_key(module, &tensor_key_raw(module, layout, seed, k_in))
}

/// `key` prepared, in an arena of exactly its query.
pub(crate) fn prepare_tensor_key<BE>(
    module: &Module<BE>,
    key: &GLWETensorKey<BE::OwnedBuf, i64>,
) -> GLWETensorKeyPrepared<BE::OwnedBuf, BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut prepared = module.glwe_tensor_key_prepared_alloc_from_infos(key);
    with_scratch::<BE, _>(module.glwe_tensor_key_prepare_tmp_bytes(key), |scratch| {
        module.glwe_tensor_key_prepare(&mut prepared, key, scratch)
    });
    prepared
}

/// The tensor key of [`tensor_key`], unprepared: a fixture to move to another backend.
pub(crate) fn tensor_key_raw<BE>(
    module: &Module<BE>,
    layout: &GLWELayout,
    seed: u8,
    k_in: usize,
) -> GLWETensorKey<BE::OwnedBuf, i64>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut raw = module.glwe_secret_alloc_from_infos(layout);
    module.glwe_secret_fill_ternary_hw(
        &mut raw,
        HAMMING_WEIGHT.min(layout.n.as_usize()),
        &mut SeedRole::Secret.source(seed),
    );
    let tsk_layout = GLWETensorKeyLayout {
        n: layout.n,
        base2k: layout.base2k,
        dnum: Dnum(k_in.div_ceil(CT_BASE2K) as u32),
        k_aux: TorusPrecision((CT_BASE2K + layout.n.log2()) as u32),
        rank: layout.rank,
        k_digit: TorusPrecision(CT_BASE2K as u32),
    };
    let mut tsk = module.glwe_tensor_key_alloc_from_infos(&tsk_layout);
    with_scratch::<BE, _>(module.glwe_tensor_key_encrypt_sk_tmp_bytes(&tsk_layout), |scratch| {
        module.glwe_tensor_key_encrypt_sk(
            &mut tsk,
            &raw,
            &mut SeedRole::TensorKeyError.source(seed),
            &mut SeedRole::TensorKeyMask.source(seed),
            scratch,
        )
    });
    tsk
}

/// Prepared automorphism keys of the secret [`secret`] samples from `seed` for `layout`, one
/// per element of `galois`, covering inputs of the precision of `layout`, in digits of one limb:
/// [`automorphism_keys_raw`] prepared.
pub(crate) fn automorphism_keys<BE>(
    module: &Module<BE>,
    layout: &GLWELayout,
    seed: u8,
    galois: &[i64],
) -> HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    prepare_automorphism_keys(module, &automorphism_keys_raw(module, layout, seed, galois))
}

/// `keys` prepared, each in an arena of exactly its query.
pub(crate) fn prepare_automorphism_keys<BE>(
    module: &Module<BE>,
    keys: &HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>,
) -> HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    keys.iter()
        .map(|(&g, key)| {
            let mut prepared = module.glwe_automorphism_key_prepared_alloc_from_infos(key);
            with_scratch::<BE, _>(module.glwe_automorphism_key_prepare_tmp_bytes(key), |scratch| {
                module.glwe_automorphism_key_prepare(&mut prepared, key, scratch)
            });
            (g, prepared)
        })
        .collect()
}

/// The automorphism keys of [`automorphism_keys`], unprepared: fixtures to move to another
/// backend.
pub(crate) fn automorphism_keys_raw<BE>(
    module: &Module<BE>,
    layout: &GLWELayout,
    seed: u8,
    galois: &[i64],
) -> HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut raw = module.glwe_secret_alloc_from_infos(layout);
    module.glwe_secret_fill_ternary_hw(
        &mut raw,
        HAMMING_WEIGHT.min(layout.n.as_usize()),
        &mut SeedRole::Secret.source(seed),
    );
    let key_layout: GLWEAutomorphismKeyLayout = automorphism_key_layout(layout);
    let bytes: usize = module.glwe_automorphism_key_encrypt_sk_tmp_bytes(&key_layout);
    let (mut source_xe, mut source_xa) = (
        SeedRole::AutomorphismKeyError.source(seed),
        SeedRole::AutomorphismKeyMask.source(seed),
    );
    galois
        .iter()
        .map(|&g| {
            let mut key = module.glwe_automorphism_key_alloc_from_infos(&key_layout);
            with_scratch::<BE, _>(bytes, |scratch| {
                module.glwe_automorphism_key_encrypt_sk(&mut key, g, &raw, &mut source_xe, &mut source_xa, scratch)
            });
            (g, key)
        })
        .collect()
}

/// The layout of the automorphism keys of ciphertexts of `layout`: inputs of its precision,
/// in digits of one limb.
pub(crate) fn automorphism_key_layout(layout: &GLWELayout) -> GLWEAutomorphismKeyLayout {
    GLWEAutomorphismKeyLayout {
        n: layout.n,
        base2k: layout.base2k,
        dnum: Dnum(layout.k.as_usize().div_ceil(CT_BASE2K) as u32),
        k_aux: TorusPrecision((CT_BASE2K + layout.n.log2()) as u32),
        rank: layout.rank,
        k_digit: TorusPrecision(CT_BASE2K as u32),
    }
}

/// A backend's unprepared secret.
pub(crate) type RawSecret<BE> = GLWESecret<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord>;

/// A backend's prepared secret.
pub(crate) type PreparedSecret<BE> = GLWESecretPrepared<<BE as Backend>::OwnedBuf, BE>;

/// A backend's prepared switching key.
pub(crate) type PreparedSwitchingKey<BE> = GLWESwitchingKeyPrepared<<BE as Backend>::OwnedBuf, BE>;

/// An unprepared switching key on `BE`.
pub(crate) type RawSwitchingKey<BE> = GLWESwitchingKey<<BE as Backend>::OwnedBuf, i64>;

/// A ternary secret of the degree and rank of `layout`, sampled from `seed`, and its preparation.
pub(crate) fn secret_pair<BE>(module: &Module<BE>, layout: &GLWELayout, seed: u8) -> (RawSecret<BE>, PreparedSecret<BE>)
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut raw = module.glwe_secret_alloc_from_infos(layout);
    module.glwe_secret_fill_ternary_hw(
        &mut raw,
        HAMMING_WEIGHT.min(layout.n.as_usize()),
        &mut SeedRole::Secret.source(seed),
    );
    let mut sk = module.glwe_secret_prepared_alloc_from_infos(layout);
    module.glwe_secret_prepare(&mut sk, &raw);
    (raw, sk)
}

/// A switching key for the ciphertexts of `layout`, one digit per limb, covering their
/// precision, at the digit width `base2k`.
pub(crate) fn switching_key_layout(layout: &GLWELayout, base2k: usize) -> GLWESwitchingKeyLayout {
    GLWESwitchingKeyLayout {
        n: layout.n,
        base2k: Base2K(base2k as u32),
        dnum: Dnum(layout.k.as_usize().div_ceil(base2k) as u32),
        k_aux: TorusPrecision((base2k + layout.n.log2()) as u32),
        k_digit: TorusPrecision(base2k as u32),
        k_offset: TorusPrecision(0),
        rank_in: layout.rank,
        rank_out: layout.rank,
    }
}

/// `key` prepared, in an arena of exactly its query.
pub(crate) fn prepare_switching_key<BE>(
    module: &Module<BE>,
    key: &GLWESwitchingKey<BE::OwnedBuf, BE::ZnxWord>,
) -> PreparedSwitchingKey<BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut prepared = module.glwe_switching_key_prepared_alloc_from_infos(key);
    with_scratch::<BE, _>(module.glwe_switching_key_prepare_tmp_bytes(key), |scratch| {
        module.glwe_switching_key_prepare(&mut prepared, key, scratch)
    });
    prepared
}

/// The encapsulation keys of [`encapsulation_keys`], unprepared: fixtures to move to another
/// backend.
pub(crate) fn encapsulation_keys_raw<BE>(
    module: &Module<BE>,
    dense_to_sparse_layout: &GLWESwitchingKeyLayout,
    sparse_to_dense_layout: &GLWESwitchingKeyLayout,
    sk: &RawSecret<BE>,
    hamming_weight: usize,
    seed: u8,
) -> (RawSwitchingKey<BE>, RawSwitchingKey<BE>)
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sk_sparse: RawSecret<BE> = module.glwe_secret_alloc_from_infos(sk);
    module.glwe_secret_fill_ternary_hw(&mut sk_sparse, hamming_weight, &mut SeedRole::SparseSecret.source(seed));
    *sk_sparse.dist_mut() = Distribution::ENCAPSULATED("sparse-encapsulation");
    let (mut source_xe, mut source_xa) = (
        SeedRole::SwitchingKeyError.source(seed),
        SeedRole::SwitchingKeyMask.source(seed),
    );
    let mut encrypt = |layout: &GLWESwitchingKeyLayout, sk_in: &RawSecret<BE>, sk_out: &RawSecret<BE>| {
        let mut key = module.glwe_switching_key_alloc_from_infos(layout);
        with_scratch::<BE, _>(module.glwe_switching_key_encrypt_sk_tmp_bytes(layout), |scratch| {
            module.glwe_switching_key_encrypt_sk(&mut key, sk_in, sk_out, &mut source_xe, &mut source_xa, scratch)
        });
        key
    };
    let dense_to_sparse = encrypt(dense_to_sparse_layout, sk, &sk_sparse);
    let sparse_to_dense = encrypt(sparse_to_dense_layout, &sk_sparse, sk);
    (dense_to_sparse, sparse_to_dense)
}

/// The switching key `key` of another backend, moved to the backend of `module`.
pub(crate) fn transfer_switching_key<BC, BE>(module: &Module<BE>, key: &RawSwitchingKey<BC>) -> RawSwitchingKey<BE>
where
    BC: Backend<ZnxWord = i64>,
    BE: Backend<ZnxWord = i64>,
    BC::OwnedBuf: CopyToHost,
    BE::OwnedBuf: CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut moved = module.glwe_switching_key_alloc_from_infos(key);
    key.transfer_into(&mut moved);
    moved
}

/// The tensor key `key` of another backend, moved to the backend of `module`.
pub(crate) fn transfer_tensor_key<BC, BE>(
    module: &Module<BE>,
    key: &GLWETensorKey<BC::OwnedBuf, i64>,
) -> GLWETensorKey<BE::OwnedBuf, i64>
where
    BC: Backend<ZnxWord = i64>,
    BE: Backend<ZnxWord = i64>,
    BC::OwnedBuf: CopyToHost,
    BE::OwnedBuf: CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut moved = module.glwe_tensor_key_alloc_from_infos(key);
    key.transfer_into(&mut moved);
    moved
}

/// The automorphism keys `keys` of another backend, moved to the backend of `module`.
pub(crate) fn transfer_automorphism_keys<BC, BE>(
    module: &Module<BE>,
    keys: &HashMap<i64, GLWEAutomorphismKey<BC::OwnedBuf, i64>>,
) -> HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>
where
    BC: Backend<ZnxWord = i64>,
    BE: Backend<ZnxWord = i64>,
    BC::OwnedBuf: CopyToHost,
    BE::OwnedBuf: CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    keys.iter()
        .map(|(&g, key)| {
            let mut moved = module.glwe_automorphism_key_alloc_from_infos(key);
            key.transfer_into(&mut moved);
            (g, moved)
        })
        .collect()
}
