use poulpy_core::layouts::prepared::GGLWEPreparedToBackendRef;
use poulpy_core::{
    GLWEFill, GLWEKeyswitch,
    api::GGLWEPreparedFactory,
    gglwe_product_accumulation_output_size,
    layouts::{
        Base2K, Degree, Dnum, GGLWEAlloc, GGLWELayout, GLWEAlloc, GLWELayout, LWEInfos, ModuleCoreAlloc, Rank, TorusPrecision,
        k_digit_of,
    },
    test_suite::keys::fill_by_digit,
};
use poulpy_hal::api::ModuleSynchronize;
use poulpy_hal::{
    api::{
        ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAlloc, VecZnxDftAlloc, VecZnxIdftNormalize,
        VecZnxIdftNormalizeTmpBytes,
    },
    layouts::{Backend, Module, ScratchOwned, Standard, VecZnx, VecZnxDftOwned, VecZnxDftToBackendMut, VecZnxToBackendMut},
    source::Source,
};

use std::hint::black_box;

use criterion::{Bencher, measurement::Measurement};

use crate::core::params::{CoreParams, DFT_SUM_TERMS, KeyswitchDftSumParams, switching_key_dnum_k_aux};

/// The ciphertext and the switching key of the point `cp`.
pub(crate) fn layouts(cp: &CoreParams) -> (GLWELayout, GGLWELayout) {
    let glwe = GLWELayout {
        n: Degree(cp.n),
        base2k: Base2K(cp.base2k),
        k: TorusPrecision(cp.k),
        rank: Rank(cp.rank),
    };
    let (dnum, k_aux) = switching_key_dnum_k_aux(cp.k, cp.base2k, cp.dsize);
    let key_infos = GGLWELayout {
        n: Degree(cp.n),
        base2k: Base2K(cp.base2k),
        k_aux: TorusPrecision(k_aux),
        rank_in: Rank(cp.rank),
        rank_out: Rank(cp.rank),
        dnum: Dnum(dnum),
        k_digit: k_digit_of(cp.base2k, cp.dsize),
        k_offset: TorusPrecision(0),
        stride: 1,
    };
    (glwe, key_infos)
}

/// Times `glwe_keyswitch` alone.
///
/// The operands are uniform noise filled in through the backend rather than
/// genuine ciphertexts. Nothing is decrypted, and the arithmetic is
/// data-independent: an encryption of zero is uniform limbs too, so this is the
/// same input distribution reached without secrets, encryption or a transfer.
/// It is also what keeps the runner open to a device backend, which needs only
/// allocation, the prepared-key factory, the backend fill and the operation.
///
/// Setup is outside `bencher.iter`, so a device backend measures the kernel and
/// not the bus.
pub fn runner_glwe_keyswitch<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + GLWEKeyswitch<BE>
        + GGLWEPreparedFactory<BE>
        + GLWEFill<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let (glwe, key_infos) = layouts(cp);
    let glwe_in = &glwe;
    let glwe_out = &glwe;

    let module: Module<BE> = Module::<BE>::new(cp.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut ct_in = module.glwe_alloc_from_infos(glwe_in);
    let mut ct_out = module.glwe_alloc_from_infos(glwe_out);
    let mut key_coeffs = module.gglwe_alloc_from_infos(&key_infos);

    module.glwe_fill_from_source(&mut ct_in, &mut source);
    fill_by_digit(&module, &mut key_coeffs, 1, &mut source);

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .gglwe_prepare_tmp_bytes(&key_infos)
            .max(module.glwe_keyswitch_tmp_bytes(glwe_out, glwe_in, &key_infos)),
    );

    let mut key = module.gglwe_prepared_alloc_from_infos(&key_infos);
    module.gglwe_prepare(&mut key, &key_coeffs, &mut scratch.borrow());

    bencher.iter(|| {
        module.glwe_keyswitch(&mut ct_out, &ct_in, &key.to_backend_ref(), &mut scratch.borrow());
        module.synchronize();
        black_box(());
    });
}

/// Times `glwe_keyswitch_dft_add` alone, on an accumulator of the ciphertext's limbs that `glwe_keyswitch_dft` filled.
pub fn runner_glwe_keyswitch_dft_add<BE: Backend<ZnxWord = i64>, M: Measurement>(bencher: &mut Bencher<'_, M>, cp: &CoreParams)
where
    Module<BE>: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>
        + GLWEKeyswitch<BE>
        + GGLWEPreparedFactory<BE>
        + GLWEFill<BE>
        + VecZnxDftAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let (glwe, key_infos) = layouts(cp);
    let module: Module<BE> = Module::<BE>::new(cp.n as u64);
    let mut source: Source = module.source([0u8; 32]);

    let mut ct_in = module.glwe_alloc_from_infos(&glwe);
    let mut key_coeffs = module.gglwe_alloc_from_infos(&key_infos);
    module.glwe_fill_from_source(&mut ct_in, &mut source);
    fill_by_digit(&module, &mut key_coeffs, 1, &mut source);

    let res_size = glwe.size();
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .gglwe_prepare_tmp_bytes(&key_infos)
            .max(module.glwe_keyswitch_dft_tmp_bytes(res_size, &glwe, &key_infos))
            .max(module.glwe_keyswitch_dft_add_tmp_bytes(res_size, &glwe, &key_infos)),
    );

    let mut key = module.gglwe_prepared_alloc_from_infos(&key_infos);
    module.gglwe_prepare(&mut key, &key_coeffs, &mut scratch.borrow());

    let mut acc = module.vec_znx_dft_alloc(cp.n as usize, cp.rank as usize + 1, res_size);
    module.glwe_keyswitch_dft(
        &mut acc.to_backend_mut(),
        &ct_in,
        &key.to_backend_ref(),
        &mut scratch.borrow(),
    );

    bencher.iter(|| {
        module.glwe_keyswitch_dft_add(
            &mut acc.to_backend_mut(),
            &ct_in,
            &key.to_backend_ref(),
            &mut scratch.borrow(),
        );
        module.synchronize();
        black_box(());
    });
}

/// Times a single sum or its overwrite-and-add composition on the same
/// independent inputs and prepared keys. Both start with an overwrite.
pub fn runner_glwe_keyswitch_dft_sum<BE, M: Measurement, const COMPOSED: bool>(
    bencher: &mut Bencher<'_, M>,
    point: &KeyswitchDftSumParams,
) where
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
    let name = if COMPOSED {
        "glwe_keyswitch_dft_sum_composed"
    } else {
        "glwe_keyswitch_dft_sum"
    };
    crate::timed::<BE, _, _>(bencher, name, point, || {
        let key = &point.key;
        let (n, base2k) = (key.n.as_usize(), key.base2k.as_usize());
        let module = Module::<BE>::new(n as u64);
        let input = GLWELayout {
            n: key.n,
            base2k: key.base2k,
            rank: key.rank_in,
            k: key.max_input_k(),
        };
        let raised = GLWELayout {
            k: TorusPrecision(input.k.0 + key.k_offset.0),
            rank: key.rank_out,
            ..input
        };
        let size = gglwe_product_accumulation_output_size(&raised, &input, key, DFT_SUM_TERMS, 0);
        let cols = key.rank_out.as_usize() + 1;
        let mut source: Source = module.source([0u8; 32]);
        let inputs: [_; DFT_SUM_TERMS] = std::array::from_fn(|_| {
            let mut ct = module.glwe_alloc_from_infos(&input);
            module.glwe_fill_from_source(&mut ct, &mut source);
            ct
        });
        let keys: [_; DFT_SUM_TERMS] = {
            let mut coeffs = module.gglwe_alloc_from_infos(key);
            let mut prepare = ScratchOwned::<BE>::alloc(module.gglwe_prepare_tmp_bytes(key));
            std::array::from_fn(|_| {
                fill_by_digit(&module, &mut coeffs, 1, &mut source);
                let mut prepared = module.gglwe_prepared_alloc_from_infos(key);
                module.gglwe_prepare(&mut prepared, &coeffs, &mut prepare.borrow());
                prepared
            })
        };
        let mut acc = module.vec_znx_dft_alloc(n, cols, size);
        let mut scratch = ScratchOwned::<BE>::alloc(
            module
                .glwe_keyswitch_dft_sum_tmp_bytes(size, &input, key)
                .max(module.glwe_keyswitch_dft_tmp_bytes(size, &input, key))
                .max(module.glwe_keyswitch_dft_add_tmp_bytes(size, &input, key)),
        );
        let mut switch = move |composed: bool, module: &Module<BE>, acc: &mut VecZnxDftOwned<BE>| {
            let views = keys.each_ref().map(|k| k.to_backend_ref());
            let mut dst = acc.to_backend_mut();
            if composed {
                module.glwe_keyswitch_dft(&mut dst, &inputs[0], &views[0], &mut scratch.borrow());
                for (ct, key) in inputs.iter().zip(&views).skip(1) {
                    module.glwe_keyswitch_dft_add(&mut dst, ct, key, &mut scratch.borrow());
                }
            } else {
                module.glwe_keyswitch_dft_sum(&mut dst, &inputs.each_ref(), &views.each_ref(), &mut scratch.borrow());
            }
            module.synchronize();
        };

        // Verify all accumulated limbs in the coefficient domain before timing.
        let mut result = |composed| {
            switch(composed, &module, &mut acc);
            let mut out = module.vec_znx_alloc::<Standard>(n, cols, size);
            let mut scratch = ScratchOwned::<BE>::alloc(module.vec_znx_idft_normalize_tmp_bytes(size, size));
            for col in 0..cols {
                module.vec_znx_idft_normalize(
                    &mut <VecZnx<BE::OwnedBuf, i64> as VecZnxToBackendMut<BE, Standard>>::to_backend_mut(&mut out),
                    base2k,
                    size * base2k,
                    0,
                    col,
                    &mut acc.to_backend_mut(),
                    col,
                    base2k,
                    None,
                    None,
                    &mut scratch.borrow(),
                );
            }
            module.synchronize();
            BE::to_host_bytes(out.data())
        };
        assert!(
            result(false) == result(true),
            "DFT switch sum differs from composition at {point}"
        );
        Box::new(move || switch(COMPOSED, &module, &mut acc))
    });
}
