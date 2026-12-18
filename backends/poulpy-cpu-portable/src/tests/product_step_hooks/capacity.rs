//! Exercise the derived sum with a single switch whose workspace depends on allocated limbs.
use super::{Probed, probed, sum_layouts};
use poulpy_core::{
    GGLWEPreparedFactory, GLWEKeyswitch,
    layouts::{
        GGLWEAlloc, GGLWEInfos, GGLWEPreparedToBackendRef, GLWEAlloc, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, LWEInfos,
        SetK, TorusPrecision, prepared::GGLWEPreparedBackendRef,
    },
    oep::GLWEKeyswitchImpl,
    reference::keyswitching::GLWEKeyswitchReference,
    test_suite::{assert_refuses_before_scratch, with_scratch},
};
use poulpy_hal::{
    api::VecZnxDftAlloc,
    layouts::{ConjugateInvariant, Module, ScratchArena, VecZnxDftBackendMut, VecZnxDftToBackendMut, ZnxView, ZnxViewMut},
};
use std::cell::Cell;

poulpy_core::impl_glwe_normalize_reference_full!(Probed, ConjugateInvariant);
poulpy_core::impl_preparation_reference_full!(Probed, ConjugateInvariant);
poulpy_core::impl_gglwe_product_digits_strided_reference_full!(Probed, ConjugateInvariant);

const BYTES_PER_LIMB: usize = 4096;
thread_local! {
    static ADD_CALLS: Cell<usize> = const { Cell::new(0) };
}

// Forward all required methods to the reference, reserving a marker before an add.
// Leaving the sum methods out selects the composition of these single switches.
unsafe impl GLWEKeyswitchImpl<ConjugateInvariant> for Probed {
    fn glwe_keyswitch_tmp_bytes<R: GLWEInfos, A: GLWEInfos, K: GGLWEInfos>(
        module: &Module<Self>,
        res: &R,
        a: &A,
        key: &K,
    ) -> usize {
        GLWEKeyswitchReference::<Self, ConjugateInvariant>::glwe_keyswitch_tmp_bytes_reference(module, res, a, key)
    }

    fn glwe_keyswitch<R, A>(
        module: &Module<Self>,
        res: &mut R,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, Self, ConjugateInvariant>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, ConjugateInvariant> + GLWEInfos,
        A: GLWEToBackendRef<Self, ConjugateInvariant> + GLWEInfos,
    {
        module.glwe_keyswitch_reference(res, a, key, scratch)
    }

    fn glwe_keyswitch_assign<R>(
        module: &Module<Self>,
        res: &mut R,
        key: &GGLWEPreparedBackendRef<'_, Self, ConjugateInvariant>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, ConjugateInvariant> + GLWEInfos,
    {
        module.glwe_keyswitch_assign_reference(res, key, scratch)
    }

    fn glwe_keyswitch_dft_tmp_bytes<A: GLWEInfos, K: GGLWEInfos>(module: &Module<Self>, size: usize, a: &A, key: &K) -> usize {
        GLWEKeyswitchReference::<Self, ConjugateInvariant>::glwe_keyswitch_dft_tmp_bytes_reference(module, size, a, key)
    }

    fn glwe_keyswitch_dft<A>(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, ConjugateInvariant>,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, Self, ConjugateInvariant>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        A: GLWEToBackendRef<Self, ConjugateInvariant> + GLWEInfos,
    {
        module.glwe_keyswitch_dft_reference(res, a, key, scratch)
    }

    fn glwe_keyswitch_dft_add_tmp_bytes<A: GLWEInfos, K: GGLWEInfos>(
        module: &Module<Self>,
        size: usize,
        a: &A,
        key: &K,
    ) -> usize {
        BYTES_PER_LIMB * a.max_size()
            + GLWEKeyswitchReference::<Self, ConjugateInvariant>::glwe_keyswitch_dft_add_tmp_bytes_reference(module, size, a, key)
    }

    fn glwe_keyswitch_dft_add<A>(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, ConjugateInvariant>,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, Self, ConjugateInvariant>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        A: GLWEToBackendRef<Self, ConjugateInvariant> + GLWEInfos,
    {
        let need = <Self as GLWEKeyswitchImpl<ConjugateInvariant>>::glwe_keyswitch_dft_add_tmp_bytes(module, res.size(), a, key);
        assert!(scratch.available() >= need, "single add is short of scratch");
        probed(&ADD_CALLS, BYTES_PER_LIMB * a.max_size(), scratch, |rest| {
            module.glwe_keyswitch_dft_add_reference(res, a, key, rest)
        });
    }
}

#[test]
fn derived_sum_checks_later_input_capacity_before_writing() {
    let module = Module::<Probed>::new(64);
    let (mut layout, key) = sum_layouts();
    let mut wide = module.glwe_alloc_from_infos::<_, ConjugateInvariant>(&layout);
    wide.data_mut().raw_mut().fill(7);
    layout.k = TorusPrecision(13);
    wide.set_k(layout.k);
    let narrow = module.glwe_alloc_from_infos(&layout);
    assert_eq!(wide.glwe_layout(), narrow.glwe_layout());
    assert_eq!((narrow.max_size(), wide.max_size()), (2, 4));
    let mut digits = module.gglwe_alloc_from_infos::<_, ConjugateInvariant>(&key);
    digits.data_mut().raw_mut().fill(1);
    let mut prepared = GGLWEPreparedFactory::<Probed, ConjugateInvariant>::gglwe_prepared_alloc_from_infos(&module, &key);
    let prep = GGLWEPreparedFactory::<Probed, ConjugateInvariant>::gglwe_prepare_tmp_bytes(&module, &key);
    with_scratch::<Probed, _>(prep, |scratch| module.gglwe_prepare(&mut prepared, &digits, scratch));
    let pk = prepared.to_backend_ref();
    let budget =
        |input| GLWEKeyswitch::<Probed, ConjugateInvariant>::glwe_keyswitch_dft_sum_tmp_bytes(&module, key.size(), input, &key);
    let (short, full) = (budget(&narrow), budget(&wide));
    assert_eq!(full - short, 2 * BYTES_PER_LIMB);

    for inputs in [[&narrow, &wide], [&wide, &narrow]] {
        for add in [false, true] {
            let mut res = module.vec_znx_dft_alloc(64, 2, key.size());
            res.raw_mut().fill(42.0);
            let sum = |out: &mut VecZnxDftBackendMut<'_, Probed, ConjugateInvariant>, scratch: &mut ScratchArena<'_, Probed>| {
                if add {
                    module.glwe_keyswitch_dft_sum_add(out, &inputs, &[&pk; 2], scratch);
                } else {
                    module.glwe_keyswitch_dft_sum(out, &inputs, &[&pk; 2], scratch);
                }
            };
            ADD_CALLS.set(0);
            assert_refuses_before_scratch::<Probed>(short, "glwe_keyswitch_dft_sum: scratch below its query", |scratch| {
                sum(&mut res.to_backend_mut(), scratch);
            });
            assert!(res.raw().iter().all(|&x| x == 42.0));
            assert_eq!(ADD_CALLS.get(), 0);
            with_scratch::<Probed, _>(full, |scratch| sum(&mut res.to_backend_mut(), scratch));
            assert_eq!(ADD_CALLS.get(), if add { 2 } else { 1 });
            assert!(res.raw().iter().any(|&x| x != 42.0));
        }
    }
}
