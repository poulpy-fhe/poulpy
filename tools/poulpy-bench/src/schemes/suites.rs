use std::marker::PhantomData;

use criterion::{Criterion, measurement::WallTime};
use poulpy_bin_fhe::{
    blind_rotation::{
        BlindRotationAlgo, BlindRotationExecute, BlindRotationKeyEncryptSk, BlindRotationKeyPreparedFactory, LookupTableFactory,
    },
    circuit_bootstrapping::{
        CircuitBootstrappingExecute, CircuitBootstrappingKeyEncryptSk, CircuitBootstrappingKeyPreparedFactory,
    },
};
use poulpy_ckks::api::{
    CKKSAddOps, CKKSConjugateOps, CKKSDotProductOps, CKKSEncodingOps, CKKSLeftOperandPreparedFactory,
    CKKSLinearTransformationOps, CKKSMulOps, CKKSNegOps, CKKSPow2Ops, CKKSRightOperandPreparedFactory, CKKSRotateOps,
    CKKSShipOps, CKKSSubOps,
};
use poulpy_core::{
    GGSWNoise, GLWEDecrypt, GLWEEncryptSk, GLWEExternalProduct, GLWEFill, GLWENormalize, LWEEncryptSk, LWEFillMask,
    api::{
        GGLWEToGGSWKeyPreparedFactory, GGSWPreparedFactory, GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory,
        GLWESecretSampling, GLWETensorKeyPreparedFactory, LWESecretSampling,
    },
    layouts::ModuleCoreAlloc,
};
use poulpy_hal::{
    AlignedBuf,
    api::{CnvPVecAlloc, ModuleN, ModuleNew, ModuleSynchronize, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxRotateAssign},
    layouts::{Backend, HostBackend, Module, ScratchOwned},
};

use crate::{
    BenchOp, bench_ops,
    schemes::{
        bin_fhe, ckks,
        params::{
            BlindRotateBenchParams, CircuitBootstrappingBenchParam, CkksBenchParams, ShipBenchParams,
            default_bench_params_blind_rotate, default_bench_params_circuit_bootstrapping, default_bench_params_ckks,
        },
    },
};

pub use super::{
    ckks_bootstrapping::{
        bench_ckks_bootstrapping, bench_ckks_bootstrapping_replayed_with_client, bench_ckks_bootstrapping_with_client,
    },
    gbfv_bootstrapping::{
        GBFVBenchSet, GBFVN14Base2K17Set, GBFVN14Base2K47Set, bench_gbfv_bootstrapping,
        bench_gbfv_bootstrapping_replayed_with_client, bench_gbfv_bootstrapping_with_client,
    },
};
/// The parameter sets of the GBFV bootstrapping benchmarks.
pub use poulpy_gbfv::presets::GBFVBootstrappingPreset;

// Op tables for each CKKS capability group, one per `poulpy-ckks` API trait.
// Each function returns the raw [`BenchOp`] table for that group only,
// scoped to the traits its own ops need — a backend implementing just a
// subset of the CKKS API can still build and run the tables for what it
// supports.

// ── add ──────────────────────────────────────────────────────────────────────

pub fn ckks_add_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CkksBenchParams>; 3]
where
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CKKSAddOps<BE> + GLWEFill<BE>,
{
    [
        BenchOp {
            layer: "ckks",
            name: "ckks_add_into",
            runner: ckks::runner_ckks_add_into::<BE, _, ckks::CiphertextOperand>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_add_into_pt",
            runner: ckks::runner_ckks_add_into::<BE, _, ckks::PlaintextOperand>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_add_into_const",
            runner: ckks::runner_ckks_add_into::<BE, _, ckks::ConstantOperand>,
        },
    ]
}

// ── sub ──────────────────────────────────────────────────────────────────────

pub fn ckks_sub_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CkksBenchParams>; 3]
where
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CKKSSubOps<BE> + GLWEFill<BE>,
{
    [
        BenchOp {
            layer: "ckks",
            name: "ckks_sub_into",
            runner: ckks::runner_ckks_sub_into::<BE, _, ckks::CiphertextOperand>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_sub_into_pt",
            runner: ckks::runner_ckks_sub_into::<BE, _, ckks::PlaintextOperand>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_sub_into_const",
            runner: ckks::runner_ckks_sub_into::<BE, _, ckks::ConstantOperand>,
        },
    ]
}

// ── neg ──────────────────────────────────────────────────────────────────────

pub fn ckks_neg_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CkksBenchParams>; 1]
where
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CKKSNegOps<BE>,
{
    [BenchOp {
        layer: "ckks",
        name: "ckks_neg_into",
        runner: ckks::runner_ckks_neg_into::<BE, _>,
    }]
}

// ── pow2 ─────────────────────────────────────────────────────────────────────

pub fn ckks_pow2_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CkksBenchParams>; 2]
where
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CKKSPow2Ops<BE>,
{
    [
        BenchOp {
            layer: "ckks",
            name: "ckks_mul_pow2_into",
            runner: ckks::runner_ckks_mul_pow2_into::<BE, _>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_div_pow2_into",
            runner: ckks::runner_ckks_div_pow2_into::<BE, _>,
        },
    ]
}

// ── mul ──────────────────────────────────────────────────────────────────────

pub fn ckks_mul_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CkksBenchParams>; 4]
where
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CKKSMulOps<BE> + GLWETensorKeyPreparedFactory<BE> + GLWEFill<BE>,
{
    [
        BenchOp {
            layer: "ckks",
            name: "ckks_mul_into",
            runner: ckks::runner_ckks_mul_into::<BE, _>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_square_into",
            runner: ckks::runner_ckks_square_into::<BE, _>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_mul_pt_into",
            runner: ckks::runner_ckks_mul_pt_into::<BE, _, ckks::PlaintextOperand>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_mul_pt_into_const",
            runner: ckks::runner_ckks_mul_pt_into::<BE, _, ckks::ConstantOperand>,
        },
    ]
}

// ── rotate ───────────────────────────────────────────────────────────────────

pub fn ckks_rotate_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CkksBenchParams>; 1]
where
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CKKSRotateOps<BE> + GLWEAutomorphismKeyPreparedFactory<BE>,
{
    [BenchOp {
        layer: "ckks",
        name: "ckks_rotate_into",
        runner: ckks::runner_ckks_rotate_into::<BE, _>,
    }]
}

// ── conjugate ────────────────────────────────────────────────────────────────

pub fn ckks_conjugate_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CkksBenchParams>; 1]
where
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CKKSConjugateOps<BE> + GLWEAutomorphismKeyPreparedFactory<BE>,
{
    [BenchOp {
        layer: "ckks",
        name: "ckks_conjugate_into",
        runner: ckks::runner_ckks_conjugate_into::<BE, _>,
    }]
}

// ── linear transformation ────────────────────────────────────────────────────

pub fn ckks_linear_transformation_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>()
-> [BenchOp<M, CkksBenchParams>; 2]
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + CKKSLinearTransformationOps<BE>
        + CKKSMulOps<BE>
        + CKKSLeftOperandPreparedFactory<BE>
        + CKKSRightOperandPreparedFactory<BE>
        + CKKSDotProductOps<BE>
        + CKKSRotateOps<BE>
        + CKKSAddOps<BE>
        + GLWENormalize<BE>
        + CnvPVecAlloc<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWETensorKeyPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    [
        BenchOp {
            layer: "ckks",
            name: "ckks_linear_transformation_eval_into_ct",
            runner: ckks::runner_ckks_linear_transformation_eval_into_ct::<BE, _>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_linear_transformation_eval_into_ct_composed",
            runner: ckks::runner_ckks_linear_transformation_eval_into_ct_composed::<BE, _>,
        },
    ]
}

// ── encoding ─────────────────────────────────────────────────────────────────

/// Complex SHIP coefficient encoding at one limb, with four support slots.
pub fn bench_ckks_ship<BE: Backend<ZnxWord = i64>>(c: &mut Criterion<WallTime>)
where
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + GLWEFill<BE> + CKKSShipOps<BE, f64>,
{
    let ops = [BenchOp {
        layer: "ckks",
        name: "ckks_ship_coeff_encodings",
        runner: ckks::runner_ckks_ship_coeff_encodings::<BE, _>,
    }];
    let points = [1024, 16384].map(|n| ShipBenchParams {
        n,
        base2k: 52,
        theta: 16,
    });
    bench_ops(PhantomData::<BE>, &ops, points, c);
}

pub fn ckks_encoding_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> [BenchOp<M, CkksBenchParams>; 4]
where
    Module<BE>: ModuleNew<BE> + ModuleSynchronize<BE> + CKKSEncodingOps<BE, f64>,
{
    [
        BenchOp {
            layer: "ckks",
            name: "ckks_encode_slots_into",
            runner: ckks::runner_ckks_encode_slots_into::<BE, _>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_decode_slots_into",
            runner: ckks::runner_ckks_decode_slots_into::<BE, _>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_encode_coeffs_into",
            runner: ckks::runner_ckks_encode_coeffs_into::<BE, _>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_decode_coeffs_into",
            runner: ckks::runner_ckks_decode_coeffs_into::<BE, _>,
        },
    ]
}

// ── all ──────────────────────────────────────────────────────────────────────

/// Concatenates every CKKS-layer group into a single table. Requires a
/// backend that implements the full CKKS API; a backend supporting only part
/// of it should instead compose the `ckks_*_ops` tables it needs directly.
pub fn all_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> Vec<BenchOp<M, CkksBenchParams>>
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + CKKSAddOps<BE>
        + CKKSSubOps<BE>
        + CKKSNegOps<BE>
        + CKKSPow2Ops<BE>
        + CKKSMulOps<BE>
        + CKKSLeftOperandPreparedFactory<BE>
        + CKKSRightOperandPreparedFactory<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + CKKSRotateOps<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + CKKSConjugateOps<BE>
        + CKKSEncodingOps<BE, f64>
        + CKKSLinearTransformationOps<BE>
        + CKKSDotProductOps<BE>
        + GLWENormalize<BE>
        + CnvPVecAlloc<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let mut ops: Vec<BenchOp<M, CkksBenchParams>> = Vec::new();
    ops.extend(ckks_add_ops::<BE, _>());
    ops.extend(ckks_sub_ops::<BE, _>());
    ops.extend(ckks_neg_ops::<BE, _>());
    ops.extend(ckks_pow2_ops::<BE, _>());
    ops.extend(ckks_mul_ops::<BE, _>());
    ops.extend(ckks_rotate_ops::<BE, _>());
    ops.extend(ckks_conjugate_ops::<BE, _>());
    ops.extend(ckks_encoding_ops::<BE, _>());
    ops.extend(ckks_linear_transformation_ops::<BE, _>());
    ops
}

// ── bin_fhe ──────────────────────────────────────────────────────────────────

pub fn blind_rotate_ops<
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    BRA: BlindRotationAlgo,
    M: criterion::measurement::Measurement,
>() -> [BenchOp<M, BlindRotateBenchParams>; 1]
where
    Module<BE>: ModuleN
        + ModuleNew<BE>
        + ModuleSynchronize<BE>
        + BlindRotationKeyEncryptSk<BRA, BE>
        + BlindRotationKeyPreparedFactory<BRA, BE>
        + GGSWPreparedFactory<BE>
        + BlindRotationExecute<BRA, BE>
        + LookupTableFactory<BE::OwnedBuf, BE::ZnxWord>
        + GLWESecretPreparedFactory<BE>
        + GLWEDecrypt<BE>
        + LWEEncryptSk<BE>
        + GLWEFill<BE>
        + LWEFillMask<BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    [BenchOp {
        layer: "bin_fhe",
        name: "blind_rotate",
        runner: bin_fhe::runner_blind_rotate::<BE, BRA, _>,
    }]
}

pub fn circuit_bootstrapping_ops<
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend,
    BRA: BlindRotationAlgo,
    M: criterion::measurement::Measurement,
>() -> [BenchOp<M, CircuitBootstrappingBenchParam>; 1]
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + ModuleN
        + GLWESecretPreparedFactory<BE>
        + GLWEExternalProduct<BE>
        + GLWEDecrypt<BE>
        + LWEEncryptSk<BE>
        + CircuitBootstrappingKeyEncryptSk<BRA, BE>
        + CircuitBootstrappingKeyPreparedFactory<BRA, BE>
        + BlindRotationKeyPreparedFactory<BRA, BE>
        + CircuitBootstrappingExecute<BRA, BE>
        + GGSWPreparedFactory<BE>
        + GGLWEToGGSWKeyPreparedFactory<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GGSWNoise<BE>
        + GLWEEncryptSk<BE>
        + VecZnxRotateAssign<BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    [BenchOp {
        layer: "bin_fhe",
        name: "circuit_bootstrapping",
        runner: bin_fhe::runner_circuit_bootstrapping::<BE, BRA, _>,
    }]
}

// ── standard ─────────────────────────────────────────────────────────────────

/// A small, representative cross-section of CKKS ops for library-wide
/// regression tracking. Kept independent of [`bin_fhe_standard_ops`] (rather
/// than one combined function) since the two schemes are typically
/// benchmarked against different backends (e.g. an NTT-friendly backend for
/// CKKS, an FFT-friendly one for bin-fhe).
pub fn ckks_standard_ops<BE: Backend<ZnxWord = i64>, M: criterion::measurement::Measurement>() -> Vec<BenchOp<M, CkksBenchParams>>
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + CKKSAddOps<BE>
        + CKKSMulOps<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + CKKSRotateOps<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + CKKSEncodingOps<BE, f64>
        + GLWEFill<BE>,
{
    vec![
        BenchOp {
            layer: "ckks",
            name: "ckks_add_into",
            runner: ckks::runner_ckks_add_into::<BE, _, ckks::CiphertextOperand>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_mul_into",
            runner: ckks::runner_ckks_mul_into::<BE, _>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_mul_pt_into",
            runner: ckks::runner_ckks_mul_pt_into::<BE, _, ckks::PlaintextOperand>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_rotate_into",
            runner: ckks::runner_ckks_rotate_into::<BE, _>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_encode_slots_into",
            runner: ckks::runner_ckks_encode_slots_into::<BE, _>,
        },
        BenchOp {
            layer: "ckks",
            name: "ckks_decode_slots_into",
            runner: ckks::runner_ckks_decode_slots_into::<BE, _>,
        },
    ]
}

/// A small, representative cross-section of bin-fhe ops for library-wide
/// regression tracking. Returns two tables since blind rotation and circuit
/// bootstrapping sweep different parameter types. See
/// [`ckks_standard_ops`] for why this is kept separate from the CKKS table.
#[allow(clippy::type_complexity)]
pub fn bin_fhe_standard_ops<
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend,
    BRA: BlindRotationAlgo,
    M: criterion::measurement::Measurement,
>() -> (
    [BenchOp<M, BlindRotateBenchParams>; 1],
    [BenchOp<M, CircuitBootstrappingBenchParam>; 1],
)
where
    Module<BE>: ModuleN
        + ModuleNew<BE>
        + ModuleSynchronize<BE>
        + BlindRotationKeyEncryptSk<BRA, BE>
        + BlindRotationKeyPreparedFactory<BRA, BE>
        + BlindRotationExecute<BRA, BE>
        + LookupTableFactory<BE::OwnedBuf, BE::ZnxWord>
        + GLWESecretPreparedFactory<BE>
        + GLWEDecrypt<BE>
        + LWEEncryptSk<BE>
        + GLWEFill<BE>
        + LWEFillMask<BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>
        + GLWEExternalProduct<BE>
        + CircuitBootstrappingKeyEncryptSk<BRA, BE>
        + CircuitBootstrappingKeyPreparedFactory<BRA, BE>
        + CircuitBootstrappingExecute<BRA, BE>
        + GGSWPreparedFactory<BE>
        + GGLWEToGGSWKeyPreparedFactory<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GGSWNoise<BE>
        + GLWEEncryptSk<BE>
        + VecZnxRotateAssign<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let blind_rotate = [BenchOp {
        layer: "bin_fhe",
        name: "blind_rotate",
        runner: bin_fhe::runner_blind_rotate::<BE, BRA, _>,
    }];
    let circuit_bootstrapping = [BenchOp {
        layer: "bin_fhe",
        name: "circuit_bootstrapping",
        runner: bin_fhe::runner_circuit_bootstrapping::<BE, BRA, _>,
    }];
    (blind_rotate, circuit_bootstrapping)
}

// ── bench_ckks / bench_binfhe (criterion_group targets) ─────────────────────

/// Every CKKS op family, unfiltered — the full tier. `where` clause matches
/// [`all_ops`]'s own. Takes exactly one backend type parameter, and
/// a `criterion_group!` registers it once per backend to cover.
pub fn bench_ckks<BE>(c: &mut Criterion<WallTime>)
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + CKKSAddOps<BE>
        + CKKSSubOps<BE>
        + CKKSNegOps<BE>
        + CKKSPow2Ops<BE>
        + CKKSMulOps<BE>
        + CKKSLeftOperandPreparedFactory<BE>
        + CKKSRightOperandPreparedFactory<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + CKKSRotateOps<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + CKKSConjugateOps<BE>
        + CKKSEncodingOps<BE, f64>
        + CKKSLinearTransformationOps<BE>
        + CKKSDotProductOps<BE>
        + GLWENormalize<BE>
        + CnvPVecAlloc<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    bench_ops(PhantomData::<BE>, &all_ops::<BE, WallTime>(), default_bench_params_ckks(), c);
}

/// Blind rotation and circuit bootstrapping, each at its single
/// representative parameter set — identical across all three tiers, since
/// bin-fhe has no full/standard/light distinction. `where` clause matches
/// [`bin_fhe_standard_ops`]'s own.
pub fn bench_binfhe<BE, BRA>(c: &mut Criterion<WallTime>)
where
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend,
    BRA: BlindRotationAlgo,
    Module<BE>: ModuleN
        + ModuleNew<BE>
        + ModuleSynchronize<BE>
        + BlindRotationKeyEncryptSk<BRA, BE>
        + BlindRotationKeyPreparedFactory<BRA, BE>
        + BlindRotationExecute<BRA, BE>
        + LookupTableFactory<BE::OwnedBuf, BE::ZnxWord>
        + GLWESecretPreparedFactory<BE>
        + GLWEDecrypt<BE>
        + LWEEncryptSk<BE>
        + GLWEFill<BE>
        + LWEFillMask<BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>
        + GLWEExternalProduct<BE>
        + CircuitBootstrappingKeyEncryptSk<BRA, BE>
        + CircuitBootstrappingKeyPreparedFactory<BRA, BE>
        + CircuitBootstrappingExecute<BRA, BE>
        + GGSWPreparedFactory<BE>
        + GGLWEToGGSWKeyPreparedFactory<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GGSWNoise<BE>
        + GLWEEncryptSk<BE>
        + VecZnxRotateAssign<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let (blind_rotate_ops, circuit_bootstrapping_ops) = bin_fhe_standard_ops::<BE, BRA, WallTime>();
    bench_ops(PhantomData::<BE>, &blind_rotate_ops, default_bench_params_blind_rotate(), c);
    bench_ops(
        PhantomData::<BE>,
        &circuit_bootstrapping_ops,
        default_bench_params_circuit_bootstrapping(),
        c,
    );
}

/// `standard` tier: a small, representative cross-section of CKKS ops.
pub mod standard {
    use std::marker::PhantomData;

    use criterion::{Criterion, measurement::WallTime};
    use poulpy_hal::layouts::Backend;

    use super::{
        CKKSAddOps, CKKSEncodingOps, CKKSMulOps, CKKSRotateOps, GLWEAutomorphismKeyPreparedFactory, GLWEFill,
        GLWETensorKeyPreparedFactory, Module, ModuleNew, ckks_standard_ops,
    };
    use crate::{bench_ops, is_standard_n, schemes::params::default_bench_params_ckks};

    /// A small, representative cross-section of CKKS ops, swept at `log_n`
    /// 13/14/15. `where` clause matches [`ckks_standard_ops`]'s own.
    pub fn bench_ckks<BE>(c: &mut Criterion<WallTime>)
    where
        BE: Backend<ZnxWord = i64>,
        Module<BE>: ModuleNew<BE>
            + poulpy_hal::api::ModuleSynchronize<BE>
            + CKKSAddOps<BE>
            + CKKSMulOps<BE>
            + GLWETensorKeyPreparedFactory<BE>
            + CKKSRotateOps<BE>
            + GLWEAutomorphismKeyPreparedFactory<BE>
            + CKKSEncodingOps<BE, f64>
            + GLWEFill<BE>,
    {
        bench_ops(
            PhantomData::<BE>,
            &ckks_standard_ops::<BE, WallTime>(),
            default_bench_params_ckks().into_iter().filter(|p| is_standard_n(p.n as u64)),
            c,
        );
    }
}

/// `light` tier: same cross-section as [`standard`], but at a single size.
pub mod light {
    use std::marker::PhantomData;

    use criterion::{Criterion, measurement::WallTime};
    use poulpy_hal::layouts::Backend;

    use super::{
        CKKSAddOps, CKKSEncodingOps, CKKSMulOps, CKKSRotateOps, GLWEAutomorphismKeyPreparedFactory, GLWEFill,
        GLWETensorKeyPreparedFactory, Module, ModuleNew, ckks_standard_ops,
    };
    use crate::{bench_ops, is_light_n, schemes::params::default_bench_params_ckks};

    /// A small, representative cross-section of CKKS ops, at the single
    /// `log_n` = 14 size. `where` clause matches [`ckks_standard_ops`]'s
    /// own.
    pub fn bench_ckks<BE>(c: &mut Criterion<WallTime>)
    where
        BE: Backend<ZnxWord = i64>,
        Module<BE>: ModuleNew<BE>
            + poulpy_hal::api::ModuleSynchronize<BE>
            + CKKSAddOps<BE>
            + CKKSMulOps<BE>
            + GLWETensorKeyPreparedFactory<BE>
            + CKKSRotateOps<BE>
            + GLWEAutomorphismKeyPreparedFactory<BE>
            + CKKSEncodingOps<BE, f64>
            + GLWEFill<BE>,
    {
        bench_ops(
            PhantomData::<BE>,
            &ckks_standard_ops::<BE, WallTime>(),
            default_bench_params_ckks().into_iter().filter(|p| is_light_n(p.n as u64)),
            c,
        );
    }
}
