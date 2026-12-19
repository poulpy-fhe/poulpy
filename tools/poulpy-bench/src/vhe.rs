//! The cost of a trace: the key switch of `poulpy-core` on a backend, and the same key switch on its capturing
//! backend under the tap of `poulpy-vhe`, into a trace that keeps values, carries or sums.
//!
//! The key switches are of rank 1 under digits of whole limbs with no row offset, on a canonical input: their
//! circuit has one rounding per column of the output and no internal value, so the schedule of a run is those
//! roundings in order.

use std::{hint::black_box, marker::PhantomData};

use criterion::{
    Bencher, Criterion,
    measurement::{Measurement, WallTime},
};
use poulpy_core::{
    GLWEFill, GLWEKeyswitch,
    api::GGLWEPreparedFactory,
    capture::{CaptureBase, Captured, captured_key},
    layouts::{GGLWEAlloc, GLWEAlloc, ModuleCoreAlloc, prepared::GGLWEPreparedToBackendRef},
    test_suite::keys::fill_by_digit,
    vhe::glwe_keyswitch_circuit,
};
use poulpy_hal::{
    api::{ModuleNew, ModuleSynchronize, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxBigAlloc},
    layouts::{Module, ScratchOwned, Standard},
    source::Source,
};
use poulpy_vhe::capture::Capturing;
use poulpy_vhe::{
    capture::trace_run,
    layouts::{Circuit, Rounding, Trace},
};

use crate::{
    BenchOp, bench_ops,
    core::{
        keyswitch::{layouts, runner_glwe_keyswitch},
        params::CoreParams,
    },
};

/// Key switches at a radix every backend has: six limbs of 17 bits, at degrees `2^12` and `2^14`.
pub fn default_bench_params_traced_narrow() -> Vec<CoreParams> {
    [1 << 12, 1 << 14]
        .map(|n| CoreParams {
            n,
            base2k: 17,
            k: 6 * 17,
            rank: 1,
            dsize: 1,
        })
        .to_vec()
}

/// Key switches at a wide radix, where a sum is a wide word on every limb its product reaches: limbs of 52 bits at
/// degrees `2^12`, `2^14` and `2^16`, the last on 1296 bits read in digits of six limbs.
pub fn default_bench_params_traced_wide() -> Vec<CoreParams> {
    vec![
        CoreParams {
            n: 1 << 12,
            base2k: 52,
            k: 54 * 2,
            rank: 1,
            dsize: 1,
        },
        CoreParams {
            n: 1 << 14,
            base2k: 52,
            k: 54 * 6,
            rank: 1,
            dsize: 1,
        },
        CoreParams {
            n: 1 << 16,
            base2k: 52,
            k: 54 * 24,
            rank: 1,
            dsize: 6,
        },
    ]
}

/// Times `glwe_keyswitch` on the capturing backend of `BE` into a trace that keeps `KEPT`: 0 for the values, 1
/// for the carries and 2 for the sums.
///
/// The operands are those of [`runner_glwe_keyswitch`], which times the key switch with no trace. The trace is
/// allocated once: a run fills it again.
pub fn runner_glwe_keyswitch_traced<BE, M: Measurement, const KEPT: u8>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    BE: CaptureBase<Standard>,
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + GGLWEPreparedFactory<BE>
        + GLWEFill<BE>
        + VecZnxBigAlloc<BE>,
    Module<Capturing<BE>>: GLWEKeyswitch<Capturing<BE>>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let kept: Rounding = match KEPT {
        0 => Rounding::Values,
        1 => Rounding::Carry,
        _ => Rounding::Sum,
    };
    let (glwe, key_infos) = layouts(cp);
    let module: Module<BE> = Module::<BE>::new(cp.n as u64);
    let captured: &Module<Capturing<BE>> = module.reinterpret::<Capturing<BE>>();
    let mut source: Source = captured.source([0u8; 32]);

    let mut ct_in = module.glwe_alloc_from_infos(&glwe);
    let mut ct_out = module.glwe_alloc_from_infos(&glwe);
    let mut key_coeffs = module.gglwe_alloc_from_infos(&key_infos);
    module.glwe_fill_from_source(&mut ct_in, &mut source);
    fill_by_digit(&module, &mut key_coeffs, 1, &mut source);

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .gglwe_prepare_tmp_bytes(&key_infos)
            .max(captured.glwe_keyswitch_tmp_bytes(&glwe, &glwe, &key_infos)),
    );
    let mut key = module.gglwe_prepared_alloc_from_infos(&key_infos);
    module.gglwe_prepare(&mut key, &key_coeffs, &mut scratch.borrow());

    // One rounding per column of the output, each of a product, in order.
    let circuit: Circuit<Standard> = glwe_keyswitch_circuit(&glwe, &glwe, &key_infos, key_infos.k_digit, false);
    let rounds: Vec<Option<usize>> = (0..=cp.rank as usize).map(Some).collect();
    let mut trace: Trace<BE, Standard> = Trace::alloc(&module, &circuit, kept);

    bencher.iter(|| {
        trace_run(&module, &mut trace, &rounds, |captured| {
            captured.glwe_keyswitch(
                &mut Captured::new(&mut ct_out),
                &Captured::new(&ct_in),
                &captured_key(&key.to_backend_ref()),
                &mut scratch.borrow().into_backend::<Capturing<BE>>(),
            )
        });
        module.synchronize();
        black_box(());
    });
}

/// The key switch with no trace, then into a trace of each kind, over `sweep`.
fn bench_glwe_keyswitch_traced<BE>(sweep: Vec<CoreParams>, c: &mut Criterion<WallTime>)
where
    BE: CaptureBase<Standard>,
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + GLWEKeyswitch<BE>
        + GGLWEPreparedFactory<BE>
        + GLWEFill<BE>
        + VecZnxBigAlloc<BE>,
    Module<Capturing<BE>>: GLWEKeyswitch<Capturing<BE>>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let ops: [BenchOp<WallTime, CoreParams>; 4] = [
        BenchOp {
            layer: "vhe",
            name: "glwe_keyswitch",
            runner: runner_glwe_keyswitch::<BE, WallTime>,
        },
        BenchOp {
            layer: "vhe",
            name: "glwe_keyswitch_traced_values",
            runner: runner_glwe_keyswitch_traced::<BE, WallTime, 0>,
        },
        BenchOp {
            layer: "vhe",
            name: "glwe_keyswitch_traced_carries",
            runner: runner_glwe_keyswitch_traced::<BE, WallTime, 1>,
        },
        BenchOp {
            layer: "vhe",
            name: "glwe_keyswitch_traced_sums",
            runner: runner_glwe_keyswitch_traced::<BE, WallTime, 2>,
        },
    ];
    bench_ops(PhantomData::<BE>, &ops, sweep, c);
}

/// The cost of a trace of a key switch at a radix every backend has, swept by
/// [`default_bench_params_traced_narrow`].
pub fn bench_glwe_keyswitch_traced_narrow<BE>(c: &mut Criterion<WallTime>)
where
    BE: CaptureBase<Standard>,
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + GLWEKeyswitch<BE>
        + GGLWEPreparedFactory<BE>
        + GLWEFill<BE>
        + VecZnxBigAlloc<BE>,
    Module<Capturing<BE>>: GLWEKeyswitch<Capturing<BE>>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    bench_glwe_keyswitch_traced::<BE>(default_bench_params_traced_narrow(), c);
}

/// The cost of a trace of a key switch at a wide radix, swept by [`default_bench_params_traced_wide`].
pub fn bench_glwe_keyswitch_traced_wide<BE>(c: &mut Criterion<WallTime>)
where
    BE: CaptureBase<Standard>,
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + GLWEKeyswitch<BE>
        + GGLWEPreparedFactory<BE>
        + GLWEFill<BE>
        + VecZnxBigAlloc<BE>,
    Module<Capturing<BE>>: GLWEKeyswitch<Capturing<BE>>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    bench_glwe_keyswitch_traced::<BE>(default_bench_params_traced_wide(), c);
}
