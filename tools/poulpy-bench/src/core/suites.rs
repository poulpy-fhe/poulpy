use poulpy_core::{
    GGSWEncryptSk, GLWEAdd, GLWEAutomorphism, GLWEAutomorphismKeyEncryptSk, GLWEDecrypt, GLWEEncryptPk, GLWEEncryptSk,
    GLWEExternalProduct, GLWEFill, GLWEKeyswitch, GLWEMulPlain, GLWENormalize, GLWEPublicKeyGenerate, GLWEShift, GLWESub,
    GLWESwitchingKeyEncryptSk, GLWETensoring,
    api::{
        GGLWEPreparedFactory, GGSWPreparedFactory, GLWEAutomorphismKeyPreparedFactory, GLWEPublicKeyPreparedFactory,
        GLWESecretPreparedFactory, GLWESecretSampling, GLWESwitchingKeyPreparedFactory, GLWETensorKeyPreparedFactory,
    },
    layouts::ModuleCoreAlloc,
};
use poulpy_hal::api::ModuleSynchronize;
use poulpy_hal::{
    api::{
        ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAlloc, VecZnxDftAlloc, VecZnxIdftNormalize,
        VecZnxIdftNormalizeTmpBytes,
    },
    layouts::{Backend, Module, ScratchOwned},
};

use std::marker::PhantomData;

use criterion::{Criterion, measurement::WallTime};

use crate::{
    BenchOp, bench_ops, bin_fhe_n,
    core::{
        automorphism, decryption, encryption, external_product, glwe_tensor, keyswitch, operations,
        params::{
            CoreParams, default_bench_params_core, default_bench_params_encrypt_pk, default_bench_params_keyswitch_dft_sum,
        },
    },
};

// Op tables for each core capability group. Each function returns the raw
// [`BenchOp`] table for that group only, scoped to the traits its own ops
// need — a backend implementing just a subset of `poulpy-core` can still
// build and run the tables for what it supports. Compose across groups and
// drive [`bench_ops`](crate::bench_ops) directly, or use [`all_ops`]
// to run every group at once.

// ── encryption ───────────────────────────────────────────────────────────────

pub fn encryption_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CoreParams>; 3]
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEEncryptSk<BE>
        + GLWESecretPreparedFactory<BE>
        + GGSWEncryptSk<BE>
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWESecretSampling<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    [
        BenchOp {
            layer: "core",
            name: "glwe_encrypt_sk",
            runner: encryption::runner_glwe_encrypt_sk::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "ggsw_encrypt_sk",
            runner: encryption::runner_ggsw_encrypt_sk::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_automorphism_key_encrypt_sk",
            runner: encryption::runner_glwe_automorphism_key_encrypt_sk::<BE, _>,
        },
    ]
}

/// Public-key encryption under a key with one extra precision limb, swept by [`default_bench_params_encrypt_pk`].
pub fn bench_glwe_encrypt_pk<BE>(c: &mut Criterion<WallTime>)
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEEncryptPk<BE>
        + GLWEPublicKeyGenerate<BE>
        + GLWEPublicKeyPreparedFactory<BE>
        + GLWESecretPreparedFactory<BE>
        + GLWESecretSampling<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let ops = [BenchOp {
        layer: "core",
        name: "glwe_encrypt_pk",
        runner: encryption::runner_glwe_encrypt_pk::<BE, WallTime>,
    }];
    bench_ops(PhantomData::<BE>, &ops, default_bench_params_encrypt_pk(), c);
}

// ── decryption ───────────────────────────────────────────────────────────────

pub fn decryption_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CoreParams>; 1]
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEDecrypt<BE>
        + GLWEEncryptSk<BE>
        + GLWESecretPreparedFactory<BE>
        + GLWESecretSampling<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    [BenchOp {
        layer: "core",
        name: "glwe_decrypt",
        runner: decryption::runner_glwe_decrypt::<BE, _>,
    }]
}

// ── automorphism ─────────────────────────────────────────────────────────────

pub fn automorphism_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CoreParams>; 3]
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEFill<BE>
        + GLWEAutomorphism<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    [
        BenchOp {
            layer: "core",
            name: "glwe_automorphism",
            runner: automorphism::runner_glwe_automorphism::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_automorphism_many",
            runner: automorphism::runner_glwe_automorphism_many::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_automorphism_many_composed",
            runner: automorphism::runner_glwe_automorphism_many_composed::<BE, _>,
        },
    ]
}

// ── external_product ─────────────────────────────────────────────────────────

pub fn external_product_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CoreParams>; 2]
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEFill<BE>
        + GLWEExternalProduct<BE>
        + GGSWPreparedFactory<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    [
        BenchOp {
            layer: "core",
            name: "glwe_external_product",
            runner: external_product::runner_glwe_external_product::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_external_product_assign",
            runner: external_product::runner_glwe_external_product_assign::<BE, _>,
        },
    ]
}

// ── keyswitch ────────────────────────────────────────────────────────────────

pub fn keyswitch_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CoreParams>; 2]
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEFill<BE>
        + GLWEKeyswitch<BE>
        + GGLWEPreparedFactory<BE>
        + VecZnxDftAlloc<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    [
        BenchOp {
            layer: "core",
            name: "glwe_keyswitch",
            runner: keyswitch::runner_glwe_keyswitch::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_keyswitch_dft_add",
            runner: keyswitch::runner_glwe_keyswitch_dft_add::<BE, _>,
        },
    ]
}

/// Sixteen independent switches into one accumulator, in one call or one by one.
pub fn bench_glwe_keyswitch_dft_sum<BE>(c: &mut Criterion<WallTime>)
where
    BE: Backend<ZnxWord = i64> + 'static,
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + GLWEKeyswitch<BE>
        + GGLWEPreparedFactory<BE>
        + GLWEFill<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxAlloc<BE>
        + VecZnxIdftNormalize<BE>
        + VecZnxIdftNormalizeTmpBytes,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let ops = [
        BenchOp {
            layer: "core",
            name: "glwe_keyswitch_dft_sum",
            runner: keyswitch::runner_glwe_keyswitch_dft_sum::<BE, WallTime, false>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_keyswitch_dft_sum_composed",
            runner: keyswitch::runner_glwe_keyswitch_dft_sum::<BE, WallTime, true>,
        },
    ];
    bench_ops(PhantomData::<BE>, &ops, default_bench_params_keyswitch_dft_sum(), c);
}

// ── glwe_tensor ──────────────────────────────────────────────────────────────

pub fn glwe_tensor_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CoreParams>; 3]
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEFill<BE>
        + GLWETensoring<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    [
        BenchOp {
            layer: "core",
            name: "glwe_tensor_relinearize",
            runner: glwe_tensor::runner_glwe_tensor_relinearize::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_tensor_apply",
            runner: glwe_tensor::runner_glwe_tensor_apply::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_tensor_square_apply",
            runner: glwe_tensor::runner_glwe_tensor_square_apply::<BE, _>,
        },
    ]
}

// ── operations ───────────────────────────────────────────────────────────────

pub fn operations_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CoreParams>; 13]
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEFill<BE>
        + GLWEAdd<BE>
        + GLWESub<BE>
        + GLWENormalize<BE>
        + GLWEShift<BE>
        + GLWEMulPlain<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    [
        BenchOp {
            layer: "core",
            name: "glwe_add_into",
            runner: operations::runner_glwe_add_into::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_add_assign",
            runner: operations::runner_glwe_add_assign::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_sub",
            runner: operations::runner_glwe_sub::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_sub_assign",
            runner: operations::runner_glwe_sub_assign::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_normalize",
            runner: operations::runner_glwe_normalize::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_normalize_assign",
            runner: operations::runner_glwe_normalize_assign::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_lsh",
            runner: operations::runner_glwe_lsh::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_lsh_add",
            runner: operations::runner_glwe_lsh_add::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_lsh_sub",
            runner: operations::runner_glwe_lsh_sub::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_lsh_assign",
            runner: operations::runner_glwe_lsh_assign::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_rsh_assign",
            runner: operations::runner_glwe_rsh_assign::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_mul_plain",
            runner: operations::runner_glwe_mul_plain::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_mul_plain_assign",
            runner: operations::runner_glwe_mul_plain_assign::<BE, _>,
        },
    ]
}

// ── all ──────────────────────────────────────────────────────────────────────

/// Concatenates every core-layer group into a single table. Requires a
/// backend that implements the full `poulpy-core` surface; a backend
/// supporting only part of it should instead compose the `*_ops` tables it
/// needs directly.
pub fn all_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> Vec<BenchOp<M, CoreParams>>
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEFill<BE>
        + GLWEEncryptSk<BE>
        + GLWESecretPreparedFactory<BE>
        + GGSWEncryptSk<BE>
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWEDecrypt<BE>
        + GLWEAutomorphism<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWEExternalProduct<BE>
        + GGSWPreparedFactory<BE>
        + GLWESwitchingKeyEncryptSk<BE>
        + GLWEKeyswitch<BE>
        + VecZnxDftAlloc<BE>
        + GLWESwitchingKeyPreparedFactory<BE>
        + GLWETensoring<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + GLWEAdd<BE>
        + GLWESub<BE>
        + GLWENormalize<BE>
        + GLWEShift<BE>
        + GLWEMulPlain<BE>
        + GLWESecretSampling<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + GGSWPreparedFactory<BE>
        + GGLWEPreparedFactory<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let mut ops: Vec<BenchOp<M, CoreParams>> = Vec::new();
    ops.extend(encryption_ops::<BE, _>());
    ops.extend(decryption_ops::<BE, _>());
    ops.extend(automorphism_ops::<BE, _>());
    ops.extend(external_product_ops::<BE, _>());
    ops.extend(keyswitch_ops::<BE, _>());
    ops.extend(glwe_tensor_ops::<BE, _>());
    ops.extend(operations_ops::<BE, _>());
    ops
}

// ── standard ─────────────────────────────────────────────────────────────────

/// A small, representative cross-section of core ops for library-wide
/// regression tracking.
pub fn standard_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> Vec<BenchOp<M, CoreParams>>
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEFill<BE>
        + GLWEEncryptSk<BE>
        + GLWESecretPreparedFactory<BE>
        + GLWESecretSampling<BE>
        + GGSWEncryptSk<BE>
        + GLWEExternalProduct<BE>
        + GGSWPreparedFactory<BE>
        + GLWEAutomorphism<BE>
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWESwitchingKeyEncryptSk<BE>
        + GLWEKeyswitch<BE>
        + VecZnxDftAlloc<BE>
        + GLWESwitchingKeyPreparedFactory<BE>
        + GLWEDecrypt<BE>
        + GGLWEPreparedFactory<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    vec![
        BenchOp {
            layer: "core",
            name: "glwe_encrypt_sk",
            runner: encryption::runner_glwe_encrypt_sk::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "ggsw_encrypt_sk",
            runner: encryption::runner_ggsw_encrypt_sk::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_external_product_assign",
            runner: external_product::runner_glwe_external_product_assign::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_automorphism",
            runner: automorphism::runner_glwe_automorphism::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_keyswitch",
            runner: keyswitch::runner_glwe_keyswitch::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_keyswitch_dft_add",
            runner: keyswitch::runner_glwe_keyswitch_dft_add::<BE, _>,
        },
        BenchOp {
            layer: "core",
            name: "glwe_decrypt",
            runner: decryption::runner_glwe_decrypt::<BE, _>,
        },
    ]
}

// ── bench_core (criterion_group targets) ────────────────────────────────────

/// Every core op family (encryption, decryption, keyswitch, automorphism,
/// external product, tensoring, add/sub/normalize/mul-plain), swept at
/// every size matching CKKS (`log_n` 12–16) — the full tier's
/// CKKS/NTT-role sweep. `where` clause matches [`all_ops`]'s own.
pub fn bench_core_ckks<BE>(c: &mut Criterion<WallTime>)
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEFill<BE>
        + GLWEEncryptSk<BE>
        + GLWESecretPreparedFactory<BE>
        + GGSWEncryptSk<BE>
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWEDecrypt<BE>
        + GLWEAutomorphism<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWEExternalProduct<BE>
        + GGSWPreparedFactory<BE>
        + GLWESwitchingKeyEncryptSk<BE>
        + GLWEKeyswitch<BE>
        + VecZnxDftAlloc<BE>
        + GLWESwitchingKeyPreparedFactory<BE>
        + GLWETensoring<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + GLWEAdd<BE>
        + GLWESub<BE>
        + GLWENormalize<BE>
        + GLWEShift<BE>
        + GLWEMulPlain<BE>
        + GLWESecretSampling<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + GGSWPreparedFactory<BE>
        + GGLWEPreparedFactory<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    bench_ops(PhantomData::<BE>, &all_ops::<BE, WallTime>(), default_bench_params_core(), c);
}

/// The GLWE operations of [`operations_ops`] over every set of core parameters.
pub fn bench_core_operations<BE>(c: &mut Criterion<WallTime>)
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEFill<BE>
        + GLWEAdd<BE>
        + GLWESub<BE>
        + GLWENormalize<BE>
        + GLWEShift<BE>
        + GLWEMulPlain<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    bench_ops(
        PhantomData::<BE>,
        &operations_ops::<BE, WallTime>(),
        default_bench_params_core(),
        c,
    );
}

/// Every core op family, pinned to the single ring degree bin-fhe's
/// representative params use — the full tier's bin-fhe/FFT-role sweep.
/// Same op table as [`bench_core_ckks`] (comprehensive family coverage),
/// but the FFT-friendly backend is only ever exercised at bin-fhe's one
/// size, so unlike `bench_core_ckks` this doesn't sweep the full `log_n`
/// grid.
pub fn bench_core_binfhe<BE>(c: &mut Criterion<WallTime>)
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEFill<BE>
        + GLWEEncryptSk<BE>
        + GLWESecretPreparedFactory<BE>
        + GGSWEncryptSk<BE>
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWEDecrypt<BE>
        + GLWEAutomorphism<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWEExternalProduct<BE>
        + GGSWPreparedFactory<BE>
        + GLWESwitchingKeyEncryptSk<BE>
        + GLWEKeyswitch<BE>
        + VecZnxDftAlloc<BE>
        + GLWESwitchingKeyPreparedFactory<BE>
        + GLWETensoring<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + GLWEAdd<BE>
        + GLWESub<BE>
        + GLWENormalize<BE>
        + GLWEShift<BE>
        + GLWEMulPlain<BE>
        + GLWESecretSampling<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + GGSWPreparedFactory<BE>
        + GGLWEPreparedFactory<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    bench_ops(
        PhantomData::<BE>,
        &all_ops::<BE, WallTime>(),
        default_bench_params_core().into_iter().filter(|p| p.n as u64 == bin_fhe_n()),
        c,
    );
}

/// `standard` tier: core ops swept at the sizes matching CKKS (`log_n`
/// 13/14/15), or pinned to bin-fhe's ring degree. `where` clause matches
/// [`standard_ops`]'s own.
pub mod standard {
    use std::marker::PhantomData;

    use criterion::{Criterion, measurement::WallTime};
    use poulpy_hal::layouts::{Backend, Module, ScratchOwned};

    use super::{
        GGLWEPreparedFactory, GGSWEncryptSk, GGSWPreparedFactory, GLWEAutomorphism, GLWEAutomorphismKeyEncryptSk,
        GLWEAutomorphismKeyPreparedFactory, GLWEDecrypt, GLWEEncryptSk, GLWEExternalProduct, GLWEFill, GLWEKeyswitch,
        GLWESecretPreparedFactory, GLWESecretSampling, GLWESwitchingKeyEncryptSk, GLWESwitchingKeyPreparedFactory,
        ModuleCoreAlloc, ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxDftAlloc, standard_ops,
    };
    use crate::{bench_ops, bin_fhe_n, core::params::default_bench_params_core, is_standard_n};

    /// Core ops swept at the sizes matching CKKS (`log_n` 13/14/15).
    pub fn bench_core_ckks<BE>(c: &mut Criterion<WallTime>)
    where
        BE: Backend<ZnxWord = i64>,
        Module<BE>: ModuleNew<BE>
            + poulpy_hal::api::ModuleSynchronize<BE>
            + GLWEFill<BE>
            + GLWEEncryptSk<BE>
            + GLWESecretPreparedFactory<BE>
            + GLWESecretSampling<BE>
            + GGSWEncryptSk<BE>
            + GLWEExternalProduct<BE>
            + GGSWPreparedFactory<BE>
            + GLWEAutomorphism<BE>
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWEAutomorphismKeyPreparedFactory<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWEKeyswitch<BE>
            + VecZnxDftAlloc<BE>
            + GLWESwitchingKeyPreparedFactory<BE>
            + GLWEDecrypt<BE>
            + GGLWEPreparedFactory<BE>
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
        ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    {
        bench_ops(
            PhantomData::<BE>,
            &standard_ops::<BE, WallTime>(),
            default_bench_params_core().into_iter().filter(|p| is_standard_n(p.n as u64)),
            c,
        );
    }

    /// Core ops pinned to the single ring degree bin-fhe's representative
    /// params use.
    pub fn bench_core_binfhe<BE>(c: &mut Criterion<WallTime>)
    where
        BE: Backend<ZnxWord = i64>,
        Module<BE>: ModuleNew<BE>
            + poulpy_hal::api::ModuleSynchronize<BE>
            + GLWEFill<BE>
            + GLWEEncryptSk<BE>
            + GLWESecretPreparedFactory<BE>
            + GLWESecretSampling<BE>
            + GGSWEncryptSk<BE>
            + GLWEExternalProduct<BE>
            + GGSWPreparedFactory<BE>
            + GLWEAutomorphism<BE>
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWEAutomorphismKeyPreparedFactory<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWEKeyswitch<BE>
            + VecZnxDftAlloc<BE>
            + GLWESwitchingKeyPreparedFactory<BE>
            + GLWEDecrypt<BE>
            + GGLWEPreparedFactory<BE>
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
        ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    {
        bench_ops(
            PhantomData::<BE>,
            &standard_ops::<BE, WallTime>(),
            default_bench_params_core().into_iter().filter(|p| p.n as u64 == bin_fhe_n()),
            c,
        );
    }
}

/// `light` tier: same cross-section as [`standard`], but the CKKS-matched
/// sweep is a single size (`log_n` = 14) instead of {13, 14, 15}.
pub mod light {
    use std::marker::PhantomData;

    use criterion::{Criterion, measurement::WallTime};
    use poulpy_hal::layouts::{Backend, Module, ScratchOwned};

    use super::{
        GGLWEPreparedFactory, GGSWEncryptSk, GGSWPreparedFactory, GLWEAutomorphism, GLWEAutomorphismKeyEncryptSk,
        GLWEAutomorphismKeyPreparedFactory, GLWEDecrypt, GLWEEncryptSk, GLWEExternalProduct, GLWEFill, GLWEKeyswitch,
        GLWESecretPreparedFactory, GLWESecretSampling, GLWESwitchingKeyEncryptSk, GLWESwitchingKeyPreparedFactory,
        ModuleCoreAlloc, ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxDftAlloc, standard_ops,
    };
    use crate::{bench_ops, bin_fhe_n, core::params::default_bench_params_core, is_light_n};

    /// Core ops swept at the single size matching CKKS (`log_n` = 14).
    pub fn bench_core_ckks<BE>(c: &mut Criterion<WallTime>)
    where
        BE: Backend<ZnxWord = i64>,
        Module<BE>: ModuleNew<BE>
            + poulpy_hal::api::ModuleSynchronize<BE>
            + GLWEFill<BE>
            + GLWEEncryptSk<BE>
            + GLWESecretPreparedFactory<BE>
            + GLWESecretSampling<BE>
            + GGSWEncryptSk<BE>
            + GLWEExternalProduct<BE>
            + GGSWPreparedFactory<BE>
            + GLWEAutomorphism<BE>
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWEAutomorphismKeyPreparedFactory<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWEKeyswitch<BE>
            + VecZnxDftAlloc<BE>
            + GLWESwitchingKeyPreparedFactory<BE>
            + GLWEDecrypt<BE>
            + GGLWEPreparedFactory<BE>
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
        ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    {
        bench_ops(
            PhantomData::<BE>,
            &standard_ops::<BE, WallTime>(),
            default_bench_params_core().into_iter().filter(|p| is_light_n(p.n as u64)),
            c,
        );
    }

    /// Core ops pinned to the single ring degree bin-fhe's representative
    /// params use.
    pub fn bench_core_binfhe<BE>(c: &mut Criterion<WallTime>)
    where
        BE: Backend<ZnxWord = i64>,
        Module<BE>: ModuleNew<BE>
            + poulpy_hal::api::ModuleSynchronize<BE>
            + GLWEFill<BE>
            + GLWEEncryptSk<BE>
            + GLWESecretPreparedFactory<BE>
            + GLWESecretSampling<BE>
            + GGSWEncryptSk<BE>
            + GLWEExternalProduct<BE>
            + GGSWPreparedFactory<BE>
            + GLWEAutomorphism<BE>
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWEAutomorphismKeyPreparedFactory<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWEKeyswitch<BE>
            + VecZnxDftAlloc<BE>
            + GLWESwitchingKeyPreparedFactory<BE>
            + GLWEDecrypt<BE>
            + GGLWEPreparedFactory<BE>
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
        ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    {
        bench_ops(
            PhantomData::<BE>,
            &standard_ops::<BE, WallTime>(),
            default_bench_params_core().into_iter().filter(|p| p.n as u64 == bin_fhe_n()),
            c,
        );
    }
}
