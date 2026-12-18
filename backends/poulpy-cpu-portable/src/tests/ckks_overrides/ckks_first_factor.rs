//! The first factor of the CKKS raise uses the selected switch sum and its workspace.

use super::{
    OverrideBackend,
    carry::{assert_query_takes_extra, with_marked_bytes},
};
use poulpy_ckks::{
    api::CKKSBootstrappingOps,
    test_suite::{
        helpers::assert_ckks_internal,
        parity::{
            first_factor_case,
            helpers::{fixture_ciphertext, snapshot, with_scratch},
        },
    },
};
use poulpy_core::{
    GLWESecretSampling,
    layouts::{GGLWEInfos, GLWEInfos, GLWESecretAlloc, GLWEToBackendRef, prepared::GGLWEPreparedBackendRef},
    oep::GLWEKeyswitchImpl,
    reference::keyswitching::GLWEKeyswitchReference,
};
use poulpy_hal::{
    layouts::{Module, ScratchArena, Standard, VecZnxDftBackendMut},
    source::Source,
};
use std::cell::{Cell, RefCell};

thread_local! {
    static EXTRA: Cell<usize> = const { Cell::new(0) };
    static CALLS: RefCell<Vec<(usize, bool)>> = const { RefCell::new(Vec::new()) };
}

unsafe impl GLWEKeyswitchImpl<Standard> for OverrideBackend {
    poulpy_core::impl_glwe_keyswitch_reference_full!(Standard, without_sum);

    fn glwe_keyswitch_dft_sum_batch_size<K: GGLWEInfos>(_module: &Module<Self>, _key: &K) -> usize {
        2
    }

    fn glwe_keyswitch_dft_sum_tmp_bytes<A: GLWEInfos, K: GGLWEInfos>(
        module: &Module<Self>,
        size: usize,
        input: &A,
        key: &K,
    ) -> usize {
        EXTRA.get()
            + GLWEKeyswitchReference::<Self, Standard>::glwe_keyswitch_dft_sum_tmp_bytes_reference(module, size, input, key)
    }

    fn glwe_keyswitch_dft_sum<A>(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Standard>,
        inputs: &[&A],
        keys: &[&GGLWEPreparedBackendRef<'_, Self, Standard>],
        accumulate: bool,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        A: GLWEToBackendRef<Self, Standard> + GLWEInfos,
    {
        CALLS.with_borrow_mut(|calls| calls.push((inputs.len(), accumulate)));
        with_marked_bytes(EXTRA.get(), scratch, |rest| {
            module.glwe_keyswitch_dft_sum_reference(res, inputs, keys, accumulate, rest);
        });
    }
}

#[test]
fn first_factor_dispatches_switch_batches_on_the_selected_budget() {
    let module = &Module::<OverrideBackend>::new(64);
    let case = first_factor_case(module, 16, 5);
    let mut sk = module.glwe_secret_alloc_from_infos(&case.output.glwe_layout);
    module.glwe_secret_fill_ternary_hw(&mut sk, 48, &mut Source::new([42; 32]));
    let generated = with_scratch::<OverrideBackend, _>(case.keys.generate_tmp_bytes(module), |s| {
        case.ctx.generate_keys(
            module,
            &sk,
            &case.keys,
            &mut Source::new([11; 32]),
            &mut Source::new([21; 32]),
            &mut Source::new([31; 32]),
            s,
        )
    })
    .unwrap();
    let keys = with_scratch::<OverrideBackend, _>(case.keys.prepare_tmp_bytes(module), |s| generated.prepare(module, s)).unwrap();
    let query = || module.ckks_mod_raise_tmp_bytes(&case.output, &case.raise, &case.ctx, &case.keys);
    assert_query_takes_extra("ckks_mod_raise", |extra| EXTRA.set(extra), query);
    EXTRA.set(query());
    let bytes = query();
    let mut src = fixture_ciphertext(module, &case.raise, 107);
    let mut dst = fixture_ciphertext(module, &case.output, 109);
    let before = (
        snapshot::<OverrideBackend, _, Standard>(&src),
        snapshot::<OverrideBackend, _, Standard>(&dst),
    );
    CALLS.with_borrow_mut(Vec::clear);
    let err = with_scratch::<OverrideBackend, _>(bytes - 1, |s| module.ckks_mod_raise(&mut dst, &mut src, &case.ctx, &keys, s))
        .unwrap_err();
    assert_ckks_internal("ckks_mod_raise", &err, "needs a scratch arena");
    assert!(CALLS.with_borrow(Vec::is_empty));
    assert_eq!(
        (
            snapshot::<OverrideBackend, _, Standard>(&src),
            snapshot::<OverrideBackend, _, Standard>(&dst)
        ),
        before
    );
    with_scratch::<OverrideBackend, _>(bytes, |s| module.ckks_mod_raise(&mut dst, &mut src, &case.ctx, &keys, s)).unwrap();
    assert_eq!(CALLS.take(), [(2, false), (2, true), (1, true)]);
    EXTRA.set(0);
}
