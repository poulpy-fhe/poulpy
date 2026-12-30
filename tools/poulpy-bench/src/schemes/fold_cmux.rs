use std::marker::PhantomData;

use criterion::{Bencher, Criterion, measurement::Measurement};
use poulpy_bin_fhe::api::GLWECmux;
use poulpy_ckks::{
    GLWEPlaintextMeta, Scale, SlotLayout, SlotsKind,
    api::{CKKSFoldLayoutOps, CKKSFoldOps},
    layouts::{CKKSCiphertextAlloc, CKKSCiphertextOwned, CKKSFoldKeysLayout, RingSwitchKeys},
};
use poulpy_core::{
    GLWEFill,
    api::{GGLWEPreparedFactory, GGSWPreparedFactory},
    layouts::{GGLWEAlloc, GGSWAlloc, GGSWAtViewMut, GGSWLayout, GLWEAlloc, ModuleCoreAlloc, prepared::GGSWPreparedToBackendRef},
    test_suite::keys::fill_by_digit,
};
use poulpy_hal::{
    api::{ModuleNew, ModuleSynchronize, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, Module, ScratchOwned, Standard},
};

use crate::{
    BenchOp, bench_ops,
    core::{keyswitch::layouts, params::CoreParams},
};

fn runner_ckks_fold_real_pair<BE: Backend<ZnxWord = i64>, M: Measurement>(b: &mut Bencher<'_, M>, p: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + CKKSCiphertextAlloc<BE>
        + GGLWEPreparedFactory<BE>
        + CKKSFoldLayoutOps<BE>
        + CKKSFoldOps<BE, Standard>,
{
    let module = Module::<BE>::new(p.n.into());
    let mut source = module.source([52; 32]);
    let (layout, key) = layouts(p);
    let meta = GLWEPlaintextMeta {
        scale: Scale::Log(p.base2k as usize),
        slots: SlotsKind::Real,
        log_sparsity: 0,
        slot_layout: SlotLayout::Full,
    };
    let inputs = [(); 2].map(|_| {
        let mut ct: CKKSCiphertextOwned<BE> = module.ckks_ciphertext_alloc_from_glwe_infos(&layout);
        module.glwe_fill_from_source(&mut ct, &mut source);
        ct.set_meta_checked(meta).unwrap();
        ct
    });
    let keys = CKKSFoldKeysLayout {
        ring_switch: Some(RingSwitchKeys {
            inbound: key,
            outbound: key,
        }),
        automorphism: None,
    };
    let output = module.ckks_fold_layout(layout.n, &inputs[0], &keys);
    let mut folded = [module.ckks_ciphertext_alloc_from_glwe_infos(&output)];
    let mut raw = module.gglwe_alloc_from_infos(&key);
    fill_by_digit(&module, &mut raw, 1, &mut source);
    let mut inbound = module.gglwe_prepared_alloc_from_infos(&key);
    let mut scratch = ScratchOwned::<BE>::alloc(module.gglwe_prepare_tmp_bytes(&key));
    module.gglwe_prepare(&mut inbound, &raw, &mut scratch.borrow());
    let mut scratch = ScratchOwned::<BE>::alloc(module.ckks_fold_tmp_bytes(layout.n, &inputs[0], &inputs[0], &keys));
    module.synchronize();
    b.iter(|| {
        module
            .ckks_fold(&mut folded, &inputs, Some(&inbound), &mut scratch.borrow())
            .unwrap();
        module.synchronize();
    });
}

fn runner_glwe_cmux<BE: Backend<ZnxWord = i64>, M: Measurement, const ASSIGN: bool>(b: &mut Bencher<'_, M>, p: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + GGSWPreparedFactory<BE>
        + GLWECmux<BE>,
{
    let module = Module::<BE>::new(p.n.into());
    let mut source = module.source([72; 32]);
    let (layout, key) = layouts(p);
    let selector = GGSWLayout {
        n: key.n,
        rank: key.rank_in,
        base2k: key.base2k,
        dnum: key.dnum,
        k_digit: key.k_digit,
        k_aux: key.k_aux,
    };
    let [mut res, a, other] = [(); 3].map(|_| {
        let mut ct = module.glwe_alloc_from_infos(&layout);
        module.glwe_fill_from_source(&mut ct, &mut source);
        ct
    });
    let mut raw = module.ggsw_alloc_from_infos(&selector);
    for row in 0..key.dnum.as_usize() {
        for col in 0..=layout.rank.as_usize() {
            module.glwe_fill_from_source(&mut GGSWAtViewMut::<BE>::at_view_mut(&mut raw, row, col), &mut source);
        }
    }
    let mut s = module.ggsw_prepared_alloc_from_infos(&selector);
    let mut scratch = ScratchOwned::<BE>::alloc(module.ggsw_prepare_tmp_bytes(&selector));
    module.ggsw_prepare(&mut s, &raw, &mut scratch.borrow());
    let mut scratch = ScratchOwned::<BE>::alloc(module.glwe_cmux_tmp_bytes(&res, &a, &selector));
    module.synchronize();
    b.iter(|| {
        if ASSIGN {
            module.glwe_cmux_assign(&mut res, &other, &s.to_backend_ref(), &mut scratch.borrow());
        } else {
            module.glwe_cmux(&mut res, &a, &other, &s.to_backend_ref(), &mut scratch.borrow());
        }
        module.synchronize();
    });
}

/// Times the inbound fold of two real ciphertexts and the two positive CMux forms.
pub fn bench_fold_cmux<BE: Backend<ZnxWord = i64>>(c: &mut Criterion)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GLWEFill<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + CKKSCiphertextAlloc<BE>
        + GGLWEPreparedFactory<BE>
        + CKKSFoldLayoutOps<BE>
        + CKKSFoldOps<BE, Standard>
        + GGSWPreparedFactory<BE>
        + GLWECmux<BE>,
{
    let ops = [
        BenchOp {
            layer: "ckks",
            name: "ckks_fold_real_pair",
            runner: runner_ckks_fold_real_pair::<BE, _>,
        },
        BenchOp {
            layer: "bin_fhe",
            name: "glwe_cmux",
            runner: runner_glwe_cmux::<BE, _, false>,
        },
        BenchOp {
            layer: "bin_fhe",
            name: "glwe_cmux_assign",
            runner: runner_glwe_cmux::<BE, _, true>,
        },
    ];
    let sweep = [256, 1024, 4096].map(|n| CoreParams {
        n,
        base2k: 13,
        k: 26,
        rank: 1,
        dsize: 1,
    });
    bench_ops(PhantomData::<BE>, &ops, sweep, c);
}
