//! Refusals of the blind-rotation key encryptions, each before any scratch write or draw.
use poulpy_core::{
    api::{GLWESecretPreparedFactory, GLWESecretSampling, LWESecretSampling},
    layouts::{
        Degree, GLWESecret, GLWESecretAlloc, GLWESecretLayout, GLWESecretPrepared, LWESecret, LWESecretAlloc, ModuleCoreAlloc,
        Rank,
    },
    test_suite::assert_refuses_before_scratch,
};
use poulpy_hal::{
    AlignedBuf,
    api::ModuleNew,
    layouts::{Backend, Module},
    oep::HalModuleImpl,
    source::Source,
};

use crate::{
    api::{BlindRotationKeyCompressedEncryptSk, BlindRotationKeyCompressedFactory, BlindRotationKeyEncryptSk},
    blind_rotation::{BlindRotationKey, BlindRotationKeyLayout, CGGI},
};

fn layout<BE: Backend>(module: &Module<BE>) -> BlindRotationKeyLayout {
    BlindRotationKeyLayout {
        n_glwe: (module.n() as u32).into(),
        n_lwe: 8_usize.into(),
        base2k: 12_usize.into(),
        dnum: 2_usize.into(),
        k_aux: 30_usize.into(),
        rank: 1_usize.into(),
    }
}

/// A refused call: its secrets, its arena and the message of its refusal.
type RefusedCase<BE> = (
    LWESecret<AlignedBuf, i64>,
    GLWESecretPrepared<AlignedBuf, BE>,
    usize,
    &'static str,
);

/// Every refusal of a key encryption of `bytes` query, the last one a short arena refused with `short`: an LWE secret
/// of another dimension than the key count, a GLWE secret of another rank than the keys, an LWE secret of a
/// distribution other than binary, a GLWE secret wider than the module, one of another degree than the keys, an unset
/// GLWE secret.
fn refused_cases<BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalModuleImpl>(
    module: &Module<BE>,
    layout: &BlindRotationKeyLayout,
    bytes: usize,
    short: &'static str,
) -> Vec<RefusedCase<BE>>
where
    Module<BE>: ModuleNew<BE>
        + GLWESecretPreparedFactory<BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>
        + ModuleCoreAlloc<OwnedBuf = AlignedBuf, ZnxWord = i64>
        + GLWESecretAlloc
        + LWESecretAlloc,
{
    let (n_lwe, rank) = (layout.n_lwe.as_usize(), layout.rank);
    let sk_lwe = |n_lwe: usize| {
        let mut sk: LWESecret<AlignedBuf, i64> = module.lwe_secret_alloc(n_lwe.into());
        module.lwe_secret_fill_binary_block(&mut sk, 1, &mut module.source([1u8; 32]));
        sk
    };
    let unset = |n: usize, rank: Rank| -> GLWESecretPrepared<AlignedBuf, BE> {
        module.glwe_secret_prepared_alloc_from_infos(&GLWESecretLayout {
            n: Degree(n as u32),
            rank,
        })
    };
    let mut sk: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(rank);
    module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut module.source([4u8; 32]));
    let mut sk_glwe: GLWESecretPrepared<AlignedBuf, BE> = module.glwe_secret_prepared_alloc(rank);
    module.glwe_secret_prepare(&mut sk_glwe, &sk);
    let n = module.n();
    vec![
        (
            sk_lwe(n_lwe + 1),
            unset(n, rank),
            bytes,
            "the key count differs from the LWE secret dimension",
        ),
        (
            sk_lwe(n_lwe),
            unset(n, Rank(rank.as_u32() + 1)),
            bytes,
            "the GLWE secret rank differs from the key rank",
        ),
        (
            module.lwe_secret_alloc(n_lwe.into()),
            unset(n, rank),
            bytes,
            "invalid GLWESecret distribution: must be BinaryBlock, BinaryFixed or BinaryProb (or ZERO for debugging)",
        ),
        (
            sk_lwe(n_lwe),
            Module::<BE>::new(2 * n as u64).glwe_secret_prepared_alloc(rank),
            bytes,
            "operand degree exceeds the module degree",
        ),
        (sk_lwe(n_lwe), unset(n / 2, rank), bytes, "operand degrees differ"),
        (
            sk_lwe(n_lwe),
            unset(n, rank),
            bytes,
            "glwe secret distribution is NONE (have you prepared the key?)",
        ),
        (sk_lwe(n_lwe), sk_glwe, bytes - 1, short),
    ]
}

fn assert_sources_untouched<BE: Backend>(module: &Module<BE>, source_xe: &mut Source, source_xa: &mut Source) {
    assert!(
        source_xe.new_public_seed() == module.source([3u8; 32]).new_public_seed()
            && source_xa.new_public_seed() == module.source([2u8; 32]).new_public_seed(),
        "a refused key encryption drew from its sources"
    );
}

pub fn test_blind_rotation_key_encrypt_sk_rejects_secret_shape<
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalModuleImpl,
>(
    module: &Module<BE>,
) where
    Module<BE>: ModuleNew<BE>
        + BlindRotationKeyEncryptSk<CGGI, BE>
        + GLWESecretPreparedFactory<BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
{
    let layout = layout(module);
    let bytes = module.blind_rotation_key_encrypt_sk_tmp_bytes(&layout);
    let short = "scratch.available() < GGSWEncryptSk::ggsw_encrypt_sk_tmp_bytes";
    for (sk_lwe, sk_glwe, bytes, message) in refused_cases(module, &layout, bytes, short) {
        let mut res: BlindRotationKey<BE::OwnedBuf, CGGI, i64> = BlindRotationKey::alloc(module, &layout);
        let before = res.clone();
        let mut source_xe = module.source([3u8; 32]);
        let mut source_xa = module.source([2u8; 32]);
        assert_refuses_before_scratch::<BE>(bytes, message, |s| {
            module.blind_rotation_key_encrypt_sk(&mut res, &sk_lwe, &sk_glwe, &mut source_xe, &mut source_xa, s)
        });
        assert!(res == before, "a refused key encryption changed its destination");
        assert_sources_untouched(module, &mut source_xe, &mut source_xa);
    }
}

pub fn test_blind_rotation_key_compressed_encrypt_sk_rejects_secret_shape<
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalModuleImpl,
>(
    module: &Module<BE>,
) where
    Module<BE>: ModuleNew<BE>
        + BlindRotationKeyCompressedEncryptSk<CGGI, BE>
        + BlindRotationKeyCompressedFactory<CGGI, BE>
        + GLWESecretPreparedFactory<BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
{
    let layout = layout(module);
    let bytes = module.blind_rotation_key_compressed_encrypt_sk_tmp_bytes(&layout);
    let short = "scratch.available() < GGSWCompressedEncryptSk::ggsw_compressed_encrypt_sk_tmp_bytes";
    for (sk_lwe, sk_glwe, bytes, message) in refused_cases(module, &layout, bytes, short) {
        let mut res = module.blind_rotation_key_compressed_alloc_from_infos(&layout);
        let before = res.clone();
        let mut source_xe = module.source([3u8; 32]);
        let mut source_xa = module.source([2u8; 32]);
        assert_refuses_before_scratch::<BE>(bytes, message, |s| {
            module.blind_rotation_key_compressed_encrypt_sk(&mut res, &sk_lwe, &sk_glwe, [5u8; 32].into(), &mut source_xe, s)
        });
        assert!(res == before, "a refused key encryption changed its destination");
        assert_sources_untouched(module, &mut source_xe, &mut source_xa);
    }
}
