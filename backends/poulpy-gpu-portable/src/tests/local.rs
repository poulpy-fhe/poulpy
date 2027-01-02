//! Tests of what no upstream suite reaches: the crate-internal products
//! against their reference compositions, views the suites do not build, the
//! device keystream against `rand_chacha`, the device mask against the
//! portable backend, and the refusals of this crate's own checks.

use std::panic::{AssertUnwindSafe, catch_unwind};

use once_cell::sync::Lazy;
use poulpy_core::reference::{
    keyswitching::glwe::{gglwe_product_digits_strided_reference, gglwe_product_digits_strided_tmp_bytes_reference},
    operations::GLWETensoringReference,
};
#[cfg(feature = "enable-core")]
use poulpy_core::{
    GLWEAdd, GLWECIEmbed, GLWECITrace, GLWECopy, GLWEMulXpMinusOne, GLWENegate, GLWENormalize, GLWERotate, GLWEShift, GLWESub,
    GLWESwitchDegree, GLWEZero,
    layouts::{BackendGLWE, GLWEToBackendMut},
};
use poulpy_hal::{
    AlignedBuf,
    api::{
        CnvOps, CnvPVecAlloc, ScratchArenaTakeVecZnx, ScratchOwnedAlloc, VecZnxAdd, VecZnxAddNoise, VecZnxBigAdd,
        VecZnxBigAddSmallAssign, VecZnxBigAlloc, VecZnxBigFromSmall, VecZnxBigNegate, VecZnxBigNormalize,
        VecZnxBigNormalizeCarryTmpBytes, VecZnxBigNormalizeTmpBytes, VecZnxCIEmbed, VecZnxCITrace, VecZnxCopy, VecZnxDftAdd,
        VecZnxDftAddAssign, VecZnxDftAlloc, VecZnxDftApply, VecZnxDftAutomorphism, VecZnxDftAutomorphismPlan, VecZnxDftCopy,
        VecZnxFillUniformSource, VecZnxGadgetDecompose, VecZnxGadgetDecomposeTmpBytes, VecZnxIdftApply, VecZnxIdftApplyTmpBytes,
        VecZnxIdftNormalize, VecZnxIdftNormalizeCarryTmpBytes, VecZnxIdftNormalizeTmpBytes, VecZnxNegate, VmpPMatAlloc,
        VmpPMatPrepare, VmpPMatPrepareTmpBytes,
    },
    layouts::{
        Backend, ConjugateInvariant, DataView, MatZnx, Module, PrepareHint, Ring, RoundingCarry, RoundingWitness, ScratchOwned,
        Standard, VecZnx, VecZnxBigOwned, VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxDftOwned, VecZnxDftToBackendMut,
        VecZnxDftToBackendRef, VecZnxShape, VmpPMatToBackendMut, VmpPMatToBackendRef, ZnxView, rounding_remainder_size,
    },
    sampling::Noise,
    test_suite::{
        TestParams, convolution::test_convolution_embed_right_prepare, download_vec_znx, upload_vec_znx, vec_znx_backend_mut,
        vec_znx_backend_ref,
    },
};

type Gpu = crate::NTT4x30Gpu<super::Runtime>;

const N: usize = 64;
static MODULE: Lazy<Module<Gpu>> = Lazy::new(|| Module::<Gpu>::new(N as u64));

/// `count` signed 50-bit coefficients.
fn coefficients(count: usize, seed: &mut u64) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(count * 8);
    for _ in 0..count {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        bytes.extend_from_slice(&((*seed as i64) >> 14).to_le_bytes());
    }
    bytes
}

fn vector<R: Ring>(n: usize, cols: usize, size: usize, seed: &mut u64) -> VecZnx<<Gpu as Backend>::OwnedBuf, i64, R> {
    VecZnx::from_data(Gpu::from_host_bytes(&coefficients(n * cols * size, seed)), n, cols, size)
}

/// The transform of a random vector: unrelated content for a destination.
fn transformed<R: Ring>(module: &Module<Gpu>, n: usize, cols: usize, size: usize, seed: &mut u64) -> VecZnxDftOwned<Gpu, R> {
    let source = vector::<R>(n, cols, size, seed);
    let mut dft = module.vec_znx_dft_alloc(n, cols, size);
    for col in 0..cols {
        module.vec_znx_dft_apply(
            1,
            1,
            0,
            &mut dft.to_backend_mut(),
            col,
            &vec_znx_backend_ref::<Gpu, R>(&source),
            col,
        );
    }
    dft
}

#[allow(clippy::too_many_arguments)]
fn digits_case<R: Ring>(
    module: &Module<Gpu>,
    n: usize,
    a_size: usize,
    dsize: usize,
    rows: usize,
    cols_in: usize,
    cols_out: usize,
    key_size: usize,
    res_size: usize,
    product_limbs: usize,
    // Every coefficient of the operands is `-1`: every residue is the largest one.
    extreme: bool,
) {
    let mut seed = 0x1234_5678_9abc_def0u64 ^ ((a_size * 131 + dsize * 17 + rows * 7 + res_size) as u64);
    let mut scratch = ScratchOwned::<Gpu>::alloc(module.vmp_pmat_prepare_tmp_bytes(rows, cols_in, cols_out, key_size).max(
        gglwe_product_digits_strided_tmp_bytes_reference(
            module, res_size, cols_in, a_size, dsize, rows, cols_in, cols_out, key_size,
        ),
    ));
    let fill = |count: usize, seed: &mut u64| {
        if extreme {
            (-1i64).to_le_bytes().repeat(count)
        } else {
            coefficients(count, seed)
        }
    };
    let a = {
        let source = VecZnx::from_data(
            Gpu::from_host_bytes(&fill(n * cols_in * a_size, &mut seed)),
            n,
            cols_in,
            a_size,
        );
        let mut dft = module.vec_znx_dft_alloc(n, cols_in, a_size);
        for col in 0..cols_in {
            module.vec_znx_dft_apply(
                1,
                1,
                0,
                &mut dft.to_backend_mut(),
                col,
                &vec_znx_backend_ref::<Gpu, R>(&source),
                col,
            );
        }
        dft
    };
    let matrix = MatZnx::from_data(
        Gpu::from_host_bytes(&fill(n * rows * cols_in * cols_out * key_size, &mut seed)),
        n,
        rows,
        cols_in,
        cols_out,
        key_size,
    );
    let mut pmat = module.vmp_pmat_alloc(n, rows, cols_in, cols_out, key_size, PrepareHint::Reuse);
    module.vmp_pmat_prepare(
        &mut pmat.to_backend_mut(),
        &poulpy_hal::layouts::MatZnxToBackendRef::<Gpu, R>::to_backend_ref(&matrix),
        &mut scratch.arena(),
    );

    // Both destinations start from the same unrelated content.
    let mut destination_seed = seed;
    let mut want = transformed::<R>(module, n, cols_out, res_size, &mut destination_seed);
    let mut have = transformed::<R>(module, n, cols_out, res_size, &mut seed);
    gglwe_product_digits_strided_reference(
        module,
        &mut want.to_backend_mut(),
        &a.to_backend_ref(),
        dsize,
        product_limbs,
        &pmat.to_backend_ref(),
        &mut scratch.arena(),
    );
    crate::hal_impl::gglwe_product_digits_strided(
        &mut have.to_backend_mut(),
        &a.to_backend_ref(),
        dsize,
        product_limbs,
        &pmat.to_backend_ref(),
    );
    assert!(
        want == have,
        "digit product differs from its reference: a_size={a_size} dsize={dsize} rows={rows} cols_in={cols_in} \
         cols_out={cols_out} key_size={key_size} res_size={res_size} product_limbs={product_limbs}"
    );

    // The product against its composition: the product above over
    // `product_size` limbs, the body added to column 0, then the automorphism,
    // stored or accumulated, the identity with no plan.
    let narrow = res_size.saturating_sub(1).max(1);
    for (p, accumulate, body_size, product_size) in [5, 1].into_iter().flat_map(|p| {
        [
            (false, res_size, res_size),
            (true, res_size + 2, res_size),
            (true, res_size.div_ceil(2), res_size),
            (false, res_size, narrow),
            (true, res_size + 2, narrow),
        ]
        .map(|(accumulate, body_size, product_size)| (p, accumulate, body_size, product_size))
    }) {
        let body = transformed::<R>(module, n, cols_out, body_size, &mut seed);
        let plan = <Module<Gpu> as VecZnxDftAutomorphismPlan<Gpu, R>>::vec_znx_dft_automorphism_plan(module, n, p);
        let mut accumulator_seed = seed;
        let mut rotated_want = transformed::<R>(module, n, cols_out, res_size, &mut accumulator_seed);
        let mut rotated_have = transformed::<R>(module, n, cols_out, res_size, &mut seed);
        let mut sum = module.vec_znx_dft_alloc(n, cols_out, product_size);
        for col in 0..cols_out {
            module.vec_znx_dft_copy(1, 1, 0, &mut sum.to_backend_mut(), col, &want.to_backend_ref(), col);
        }
        module.vec_znx_dft_add_assign(1, &mut sum.to_backend_mut(), 0, &body.to_backend_ref(), 0);
        for col in 0..cols_out {
            if accumulate {
                module.vec_znx_dft_automorphism_add_with_plan(
                    1,
                    &plan,
                    &mut rotated_want.to_backend_mut(),
                    col,
                    &sum.to_backend_ref(),
                    col,
                    &mut scratch.arena(),
                );
            } else {
                module.vec_znx_dft_automorphism_with_plan(
                    1,
                    &plan,
                    &mut rotated_want.to_backend_mut(),
                    col,
                    &sum.to_backend_ref(),
                    col,
                );
            }
        }
        crate::hal_impl::gglwe_product_fused(
            &mut rotated_have.to_backend_mut(),
            product_size,
            &a.to_backend_ref(),
            dsize,
            product_limbs,
            &pmat.to_backend_ref(),
            [Some((&body.to_backend_ref(), 0)), None],
            (p != 1).then_some(plan.substitution()),
            accumulate,
        );
        assert!(
            rotated_want == rotated_have,
            "digit product differs from its composition: a_size={a_size} dsize={dsize} rows={rows} \
             cols_in={cols_in} cols_out={cols_out} key_size={key_size} res_size={res_size} \
             product_limbs={product_limbs} p={p} accumulate={accumulate} body_size={body_size} product_size={product_size}"
        );
    }
}

#[test]
fn gglwe_product_digits_strided_matches_reference() {
    // (a_size, dsize, rows, cols_in, cols_out, key_size, res_size, product_limbs)
    let cases = [
        // The bootstrapping benchmark's key switch.
        (27, 4, 7, 1, 2, 33, 30, 2),
        (27, 4, 7, 1, 2, 33, 30, 1),
        (27, 4, 7, 1, 2, 33, 33, 4),
        // One digit: the plain product.
        (5, 1, 5, 1, 2, 6, 6, 1),
        (9, 1, 4, 2, 3, 5, 7, 1),
        // Source shorter than the rows, and shorter than one digit.
        (5, 2, 4, 2, 2, 8, 8, 1),
        (2, 3, 4, 1, 2, 6, 5, 1),
        // Source longer than the rows consume; result wider and narrower than the matrix.
        (20, 3, 4, 2, 3, 6, 9, 2),
        (11, 3, 4, 3, 1, 9, 2, 0),
        // More than one fold per result limb.
        (40, 2, 20, 2, 2, 5, 4, 1),
        // Digits lost from the third result limb on: the walk's checked copy alone.
        (12, 6, 2, 1, 2, 6, 6, 1),
    ];
    for (a_size, dsize, rows, cols_in, cols_out, key_size, res_size, product_limbs) in cases {
        digits_case::<Standard>(
            &MODULE,
            16,
            a_size,
            dsize,
            rows,
            cols_in,
            cols_out,
            key_size,
            res_size,
            product_limbs,
            false,
        );
    }
    digits_case::<Standard>(&MODULE, N, 27, 4, 7, 1, 2, 33, 30, 2, false);
    digits_case::<ConjugateInvariant>(&MODULE, 16, 27, 4, 7, 1, 2, 33, 30, 2, false);
}

/// The product that runs the first inverse launch of its result itself,
/// completed by one launch over both columns and normalized column by column,
/// against the product followed by the whole inverse transform and the
/// normalization: the same coefficients, without and with addends and a body.
#[test]
fn product_with_fused_inverse_matches_product_then_inverse() {
    // (a_size, dsize, rows, key_size, res_size, product_limbs)
    let cases = [
        (27, 6, 5, 33, 30, 3),
        (27, 4, 7, 33, 33, 2),
        (14, 7, 2, 20, 16, 3),
        (5, 1, 5, 6, 6, 1),
        (2, 3, 4, 6, 5, 1),
        (11, 3, 4, 9, 2, 0),
        (40, 2, 20, 5, 9, 1),
        // Addends past the last limb of the key, in an inverse pass of their own.
        (8, 2, 4, 4, 9, 1),
        // A result as wide as the key: its last limbs lose digits one by one.
        (24, 8, 3, 26, 26, 3),
        // Digits lost from the third result limb on: the walk's checked copy alone.
        (12, 6, 2, 6, 6, 1),
    ];
    for log_n in [13usize, 16] {
        let n = 1usize << log_n;
        let module = Module::<Gpu>::new(n as u64);
        let mut scratch = ScratchOwned::<Gpu>::alloc(1 << 24);
        for (index, &(a_size, dsize, rows, key_size, res_size, product_limbs)) in cases.iter().enumerate() {
            // The full degree only on the two bootstrapping shapes.
            if log_n == 16 && index != 0 && index != 2 {
                continue;
            }
            let mut seed = 0x51ce_f00d_0bad_cafeu64 ^ ((a_size * 131 + dsize * 17 + rows * 7 + res_size + log_n * 1009) as u64);
            let a = transformed(&module, n, 1, a_size, &mut seed);
            let matrix = MatZnx::from_data(
                Gpu::from_host_bytes(&coefficients(n * rows * 2 * key_size, &mut seed)),
                n,
                rows,
                1,
                2,
                key_size,
            );
            let mut pmat = module.vmp_pmat_alloc(n, rows, 1, 2, key_size, PrepareHint::Reuse);
            module.vmp_pmat_prepare(
                &mut pmat.to_backend_mut(),
                &poulpy_hal::layouts::MatZnxToBackendRef::<Gpu>::to_backend_ref(&matrix),
                &mut scratch.arena(),
            );
            for extras in [false, true] {
                let addend_size = res_size.max(2) - 1;
                let addend = transformed(&module, n, 2, addend_size, &mut seed);
                let body = vector::<Standard>(n, 1, res_size, &mut seed);
                let addend_ref = addend.to_backend_ref();
                let body_ref = vec_znx_backend_ref::<Gpu, Standard>(&body);
                let addends = if extras {
                    [Some((&addend_ref, 1)), Some((&addend_ref, 0))]
                } else {
                    [None, None]
                };
                let mut want_dft = transformed(&module, n, 2, res_size, &mut seed);
                let mut have_dft = transformed(&module, n, 2, res_size, &mut seed);
                let mut want = vector::<Standard>(n, 2, res_size, &mut seed);
                let mut have = vector::<Standard>(n, 2, res_size, &mut seed);
                crate::hal_impl::gglwe_product_digits_strided(
                    &mut want_dft.to_backend_mut(),
                    &a.to_backend_ref(),
                    dsize,
                    product_limbs,
                    &pmat.to_backend_ref(),
                );
                for (col, addend) in addends.iter().enumerate() {
                    if let Some((addend, addend_col)) = addend {
                        module.vec_znx_dft_add_assign(1, &mut want_dft.to_backend_mut(), col, *addend, *addend_col);
                    }
                }
                assert!(crate::hal_impl::gglwe_product_digits_strided_inverse(
                    &module,
                    &mut have_dft.to_backend_mut(),
                    &a.to_backend_ref(),
                    dsize,
                    product_limbs,
                    &pmat.to_backend_ref(),
                    addends,
                ));
                crate::hal_impl::idft_tail(&module, &mut have_dft.to_backend_mut());
                for col in 0..2 {
                    let body = if extras && col == 0 { Some((&body_ref, 0..1)) } else { None };
                    module.vec_znx_idft_normalize(
                        1,
                        &mut vec_znx_backend_mut::<Gpu, Standard>(&mut want),
                        52,
                        res_size * 52,
                        0,
                        col,
                        &mut want_dft.to_backend_mut(),
                        col,
                        52,
                        body.clone(),
                        &mut [],
                        &mut scratch.arena(),
                    );
                    crate::hal_impl::idft_normalize_columns_after_tail(
                        &module,
                        col..col + 1,
                        &mut vec_znx_backend_mut::<Gpu, Standard>(&mut have),
                        52,
                        res_size * 52,
                        0,
                        &mut have_dft.to_backend_mut(),
                        52,
                        body,
                        &mut [],
                        &mut scratch.arena(),
                    );
                }
                assert!(
                    download_vec_znx::<Gpu, Standard>(&want) == download_vec_znx::<Gpu, Standard>(&have),
                    "fused inverse differs: log_n={log_n} a_size={a_size} dsize={dsize} rows={rows} key_size={key_size} \
                     res_size={res_size} product_limbs={product_limbs} extras={extras}"
                );
            }
        }
    }
}

/// The products of one to four sources with the first inverse launch fused in, each result
/// completed by one launch over both its columns, also when it is a limb range of a longer
/// slice, and normalized column by column, then both together, with a body on column 0: the product followed by the
/// whole inverse transform and the normalization.
#[test]
fn inverse_tails_of_many_source_products_match_the_whole_transform() {
    use poulpy_hal::{api::ScratchArenaTakeVecZnxDft, layouts::VecZnxDftBackendMut};

    use crate::runtime::{Label, Tracer};
    let n = 1 << 13;
    let module = Module::<Gpu>::new(n as u64);
    let (a_size, dsize, rows, key_size, res_size, product_limbs) = (14, 7, 2, 20, 16, 3);
    let mut seed = 0x7a11_5eed_u64;
    let matrix = MatZnx::from_data(
        Gpu::from_host_bytes(&coefficients(n * rows * 2 * key_size, &mut seed)),
        n,
        rows,
        1,
        2,
        key_size,
    );
    let mut pmat = module.vmp_pmat_alloc(n, rows, 1, 2, key_size, PrepareHint::Reuse);
    let mut scratch = ScratchOwned::<Gpu>::alloc(1 << 24);
    module.vmp_pmat_prepare(
        &mut pmat.to_backend_mut(),
        &poulpy_hal::layouts::MatZnxToBackendRef::<Gpu>::to_backend_ref(&matrix),
        &mut scratch.arena(),
    );
    let normalize_size = res_size - 1;
    for m in [1usize, 2, 4] {
        let sources: Vec<_> = (0..m)
            .map(|_| transformed::<Standard>(&module, n, 1, a_size, &mut seed))
            .collect();
        // The sources of one launch share an allocation.
        let mut sources_owned = ScratchOwned::<Gpu>::alloc(m * 16 * n * a_size + (1 << 20));
        let (mut sources_laid, _) = sources_owned.arena().take_vec_znx_dft_slice_scratch(n, m, 1, a_size);
        for (laid, source) in sources_laid.iter_mut().zip(&sources) {
            module.vec_znx_dft_copy(1, 1, 0, &mut laid.to_backend_mut(), 0, &source.to_backend_ref(), 0);
        }
        let bodies: Vec<_> = (0..m).map(|_| vector::<Standard>(n, 1, res_size, &mut seed)).collect();
        let wants: Vec<_> = (0..m)
            .map(|i| {
                let mut want_dft = transformed::<Standard>(&module, n, 2, res_size, &mut seed);
                let mut want = vector::<Standard>(n, 2, normalize_size, &mut seed);
                crate::hal_impl::gglwe_product_digits_strided(
                    &mut want_dft.to_backend_mut(),
                    &sources[i].to_backend_ref(),
                    dsize,
                    product_limbs,
                    &pmat.to_backend_ref(),
                );
                for col in 0..2 {
                    let body = vec_znx_backend_ref::<Gpu, Standard>(&bodies[i]);
                    module.vec_znx_idft_normalize(
                        1,
                        &mut vec_znx_backend_mut::<Gpu, Standard>(&mut want),
                        52,
                        normalize_size * 52,
                        0,
                        col,
                        &mut want_dft.to_backend_mut(),
                        col,
                        52,
                        (col == 0).then_some((&body, 0..1)),
                        &mut [],
                        &mut scratch.arena(),
                    );
                }
                download_vec_znx::<Gpu, Standard>(&want)
            })
            .collect();
        // Whole slices, then the leading limbs of slices one limb longer.
        for spare in [0usize, 1] {
            let mut arena_owned = ScratchOwned::<Gpu>::alloc(m * 32 * n * (res_size + spare) + (1 << 20));
            let (slices, _) = arena_owned.arena().take_vec_znx_dft_slice_scratch(n, m, 2, res_size + spare);
            let mut slices: Vec<VecZnxDftBackendMut<'_, Gpu>> = slices.into_iter().map(|slice| slice.into_inner()).collect();
            let mut res_dft: Vec<VecZnxDftBackendMut<'_, Gpu>> = slices
                .iter_mut()
                .map(|slice| slice.with_limb_range_mut(0, res_size))
                .collect();
            let a_refs: Vec<_> = sources_laid.iter().map(|source| source.to_backend_ref()).collect();
            assert!(crate::hal_impl::gglwe_products_digits_strided_inverse(
                &module,
                &mut res_dft,
                &a_refs,
                dsize,
                product_limbs,
                &pmat.to_backend_ref(),
            ));
            for (i, res_dft) in res_dft.iter_mut().enumerate() {
                let tracer = Tracer::start(false);
                crate::hal_impl::idft_tail(&module, res_dft);
                let (trace, _) = tracer.finish();
                assert!(
                    trace.launches.len() == 1 && trace.launches[0].0 == Label::NttInverseStrided,
                    "{} launches of the tail of result {i} of {m}",
                    trace.launches.len()
                );
                let mut have = vector::<Standard>(n, 2, normalize_size, &mut seed);
                for col in 0..2 {
                    let body = vec_znx_backend_ref::<Gpu, Standard>(&bodies[i]);
                    crate::hal_impl::idft_normalize_columns_after_tail(
                        &module,
                        col..col + 1,
                        &mut vec_znx_backend_mut::<Gpu, Standard>(&mut have),
                        52,
                        normalize_size * 52,
                        0,
                        res_dft,
                        52,
                        (col == 0).then_some((&body, 0..1)),
                        &mut [],
                        &mut scratch.arena(),
                    );
                }
                assert!(
                    download_vec_znx::<Gpu, Standard>(&have) == wants[i],
                    "tails differ: result {i} of {m}, slices {spare} limbs longer"
                );
                let body = vec_znx_backend_ref::<Gpu, Standard>(&bodies[i]);
                let mut have = vector::<Standard>(n, 2, normalize_size, &mut seed);
                let tracer = Tracer::start(false);
                crate::hal_impl::idft_normalize_columns_after_inverse(
                    &module,
                    &mut vec_znx_backend_mut::<Gpu, Standard>(&mut have),
                    52,
                    normalize_size * 52,
                    0,
                    res_dft,
                    52,
                    crate::hal_impl::column_ref(&body, 0).map(crate::znx::Addend::First),
                    None,
                );
                assert_eq!(tracer.finish().0.launches.len(), 1, "one normalization of both columns");
                assert!(
                    download_vec_znx::<Gpu, Standard>(&have) == wants[i],
                    "columns together: result {i} of {m}, slices {spare} limbs longer"
                );
            }
        }
    }
}

/// Accumulators at their largest: every product is `(q - 1)^2`. With seven
/// digits of nine rows and only some of them reaching a result limb, a limb
/// accumulates eighteen products across digits whose own folds are skipped.
#[test]
fn gglwe_product_digits_strided_folds_across_skipped_digits() {
    digits_case::<Standard>(&MODULE, 8, 63, 7, 9, 1, 2, 11, 11, 3, true);
    digits_case::<Standard>(&MODULE, 8, 27, 4, 7, 1, 2, 33, 30, 2, true);
    digits_case::<Standard>(&MODULE, 8, 27, 4, 7, 1, 2, 33, 30, 1, true);
    digits_case::<Standard>(&MODULE, 8, 30, 5, 6, 2, 2, 12, 9, 2, true);
}

// The reference is core's, registered on the device with `enable-core`.
#[cfg(feature = "enable-core")]
#[allow(clippy::too_many_arguments)]
fn mul_columns_case<R: Ring>(
    module: &Module<Gpu>,
    n: usize,
    b_n: usize,
    a_size: usize,
    b_size: usize,
    diag_size: usize,
    cross_size: usize,
    offset: usize,
) where
    Module<Gpu>: GLWETensoringReference<Gpu, R>,
{
    let mut seed = 0x0fed_cba9_8765_4321u64 ^ ((a_size * 31 + b_size * 7 + diag_size * 3 + cross_size + offset) as u64);
    let mut scratch = ScratchOwned::<Gpu>::alloc(
        [
            <Module<Gpu> as CnvOps<Gpu, R>>::cnv_pvec_left_prepare_tmp_bytes(module, a_size, a_size),
            <Module<Gpu> as CnvOps<Gpu, R>>::cnv_pvec_right_prepare_tmp_bytes(module, b_size, b_size),
            <Module<Gpu> as CnvOps<Gpu, R>>::cnv_apply_dft_tmp_bytes(module, offset, diag_size, a_size, b_size),
            <Module<Gpu> as CnvOps<Gpu, R>>::cnv_pairwise_apply_dft_tmp_bytes(module, offset, cross_size, a_size, b_size),
        ]
        .into_iter()
        .max()
        .unwrap_or(0),
    );
    let (a, b) = (vector::<R>(n, 2, a_size, &mut seed), vector::<R>(b_n, 2, b_size, &mut seed));
    let mut left = module.cnv_pvec_left_alloc(n, 2, a_size, PrepareHint::Reuse);
    let mut right = module.cnv_pvec_right_alloc(b_n, 2, b_size, PrepareHint::Reuse);
    module.cnv_pvec_left_prepare(
        &mut poulpy_hal::layouts::CnvPVecLToBackendMut::to_backend_mut(&mut left),
        &vec_znx_backend_ref::<Gpu, R>(&a),
        &mut scratch.arena(),
    );
    module.cnv_pvec_right_prepare(
        &mut poulpy_hal::layouts::CnvPVecRToBackendMut::to_backend_mut(&mut right),
        &vec_znx_backend_ref::<Gpu, R>(&b),
        &mut scratch.arena(),
    );
    let left = poulpy_hal::layouts::CnvPVecLToBackendRef::to_backend_ref(&left);
    let right = poulpy_hal::layouts::CnvPVecRToBackendRef::to_backend_ref(&right);

    let mut diag_seed = seed;
    let mut diag_want = transformed::<R>(module, n, 2, diag_size, &mut diag_seed);
    let mut diag_have = transformed::<R>(module, n, 2, diag_size, &mut seed);
    let mut cross_seed = seed;
    let mut cross_want = transformed::<R>(module, n, 1, cross_size, &mut cross_seed);
    let mut cross_have = transformed::<R>(module, n, 1, cross_size, &mut seed);

    module.glwe_mul_columns_reference(
        offset,
        &mut diag_want.to_backend_mut(),
        &mut cross_want.to_backend_mut(),
        &left,
        &right,
        &mut scratch.arena(),
    );
    crate::hal_impl::glwe_mul_columns(
        module,
        offset,
        &mut diag_have.to_backend_mut(),
        &mut cross_have.to_backend_mut(),
        &left,
        &right,
        false,
    );
    let shape = format!("n={n} b_n={b_n} a_size={a_size} b_size={b_size} diag={diag_size} cross={cross_size} offset={offset}");
    assert!(
        diag_want == diag_have,
        "diagonal products differ from their reference: {shape}"
    );
    assert!(cross_want == cross_have, "cross product differs from its reference: {shape}");

    // The square of `a`: the reference on both prepared forms of `a`, the
    // fused columns from the left form alone.
    let mut right = module.cnv_pvec_right_alloc(n, 2, a_size, PrepareHint::Reuse);
    module.cnv_pvec_right_prepare(
        &mut poulpy_hal::layouts::CnvPVecRToBackendMut::to_backend_mut(&mut right),
        &vec_znx_backend_ref::<Gpu, R>(&a),
        &mut scratch.arena(),
    );
    let right = poulpy_hal::layouts::CnvPVecRToBackendRef::to_backend_ref(&right);
    let mut diag_seed = seed;
    let mut diag_want = transformed::<R>(module, n, 2, diag_size, &mut diag_seed);
    let mut diag_have = transformed::<R>(module, n, 2, diag_size, &mut seed);
    let mut cross_seed = seed;
    let mut cross_want = transformed::<R>(module, n, 1, cross_size, &mut cross_seed);
    let mut cross_have = transformed::<R>(module, n, 1, cross_size, &mut seed);
    {
        use poulpy_hal::{api::VecZnxDftSubAssign, layouts::vec_znx_dft_backend_ref_from_mut};
        let mut diag = diag_want.to_backend_mut();
        let mut cross = cross_want.to_backend_mut();
        for i in 0..2 {
            module.cnv_apply_dft(1, offset, &mut diag, i, &left, i, &right, i, 0, 1, &mut scratch.arena());
        }
        module.cnv_pairwise_apply_dft(offset, &mut cross, 0, &left, &right, 0, 1, &mut scratch.arena());
        let diag_ref = vec_znx_dft_backend_ref_from_mut(&diag);
        module.vec_znx_dft_sub_assign(1, &mut cross, 0, &diag_ref, 0);
        module.vec_znx_dft_sub_assign(1, &mut cross, 0, &diag_ref, 1);
    }
    crate::hal_impl::glwe_mul_columns(
        module,
        offset,
        &mut diag_have.to_backend_mut(),
        &mut cross_have.to_backend_mut(),
        &left,
        &right,
        true,
    );
    assert!(diag_want == diag_have, "squares differ from their reference: {shape}");
    assert!(
        cross_want == cross_have,
        "cross column of a square differs from its reference: {shape}"
    );
}

#[cfg(feature = "enable-core")]
#[test]
fn glwe_mul_columns_matches_reference() {
    // (n, b_n, a_size, b_size, diag_size, cross_size, offset)
    let cases = [
        (16, 16, 23, 23, 24, 24, 23),
        (16, 16, 23, 23, 24, 24, 0),
        (16, 16, 5, 3, 7, 7, 1),
        // Columns of different widths, either way.
        (16, 16, 4, 6, 9, 5, 0),
        (16, 16, 4, 6, 3, 9, 2),
        // More terms than one fold block, and an offset past every term.
        (16, 16, 40, 37, 20, 20, 30),
        (16, 16, 3, 3, 4, 4, 9),
        // A right operand of smaller degree.
        (N, 16, 6, 5, 8, 8, 3),
    ];
    for (n, b_n, a_size, b_size, diag_size, cross_size, offset) in cases {
        mul_columns_case::<Standard>(&MODULE, n, b_n, a_size, b_size, diag_size, cross_size, offset);
    }
    mul_columns_case::<ConjugateInvariant>(&MODULE, N, 16, 6, 5, 8, 8, 3);
}

/// `pairs` products of one shape summed by `glwe_mul_columns_sum` against
/// `glwe_mul_columns` of each pair added in the transform domain.
#[cfg(feature = "enable-core")]
#[allow(clippy::too_many_arguments)]
fn mul_columns_sum_case<R: Ring>(
    module: &Module<Gpu>,
    pairs: usize,
    n: usize,
    b_n: usize,
    a_size: usize,
    b_size: usize,
    diag_size: usize,
    cross_size: usize,
    offset: usize,
) {
    use poulpy_hal::{api::VecZnxDftAddAssign, layouts::vec_znx_dft_backend_ref_from_mut};
    let mut seed = 0x5eed_0f5a_17a1_2b3cu64 ^ ((pairs * 131 + a_size * 31 + b_size * 7 + diag_size * 3 + offset) as u64);
    let mut scratch = ScratchOwned::<Gpu>::alloc(
        [
            <Module<Gpu> as CnvOps<Gpu, R>>::cnv_pvec_left_prepare_tmp_bytes(module, a_size, a_size),
            <Module<Gpu> as CnvOps<Gpu, R>>::cnv_pvec_right_prepare_tmp_bytes(module, b_size, b_size),
        ]
        .into_iter()
        .max()
        .unwrap_or(0),
    );
    let mut lefts = Vec::new();
    let mut rights = Vec::new();
    for _ in 0..pairs {
        let (a, b) = (vector::<R>(n, 2, a_size, &mut seed), vector::<R>(b_n, 2, b_size, &mut seed));
        let mut left = module.cnv_pvec_left_alloc(n, 2, a_size, PrepareHint::Reuse);
        let mut right = module.cnv_pvec_right_alloc(b_n, 2, b_size, PrepareHint::Reuse);
        module.cnv_pvec_left_prepare(
            &mut poulpy_hal::layouts::CnvPVecLToBackendMut::to_backend_mut(&mut left),
            &vec_znx_backend_ref::<Gpu, R>(&a),
            &mut scratch.arena(),
        );
        module.cnv_pvec_right_prepare(
            &mut poulpy_hal::layouts::CnvPVecRToBackendMut::to_backend_mut(&mut right),
            &vec_znx_backend_ref::<Gpu, R>(&b),
            &mut scratch.arena(),
        );
        lefts.push(left);
        rights.push(right);
    }
    let refs: Vec<_> = lefts
        .iter()
        .zip(&rights)
        .map(|(a, b)| {
            (
                poulpy_hal::layouts::CnvPVecLToBackendRef::to_backend_ref(a),
                poulpy_hal::layouts::CnvPVecRToBackendRef::to_backend_ref(b),
            )
        })
        .collect();

    let mut diag_want = transformed::<R>(module, n, 2, diag_size, &mut seed);
    let mut cross_want = transformed::<R>(module, n, 1, cross_size, &mut seed);
    let mut diag_pair = transformed::<R>(module, n, 2, diag_size, &mut seed);
    let mut cross_pair = transformed::<R>(module, n, 1, cross_size, &mut seed);
    for (i, (a, b)) in refs.iter().enumerate() {
        let (diag, cross) = if i == 0 {
            (&mut diag_want, &mut cross_want)
        } else {
            (&mut diag_pair, &mut cross_pair)
        };
        crate::hal_impl::glwe_mul_columns(
            module,
            offset,
            &mut diag.to_backend_mut(),
            &mut cross.to_backend_mut(),
            a,
            b,
            false,
        );
        if i > 0 {
            let mut diag = diag_want.to_backend_mut();
            let mut cross = cross_want.to_backend_mut();
            let pair_diag = diag_pair.to_backend_mut();
            let pair_cross = cross_pair.to_backend_mut();
            for col in 0..2 {
                module.vec_znx_dft_add_assign(1, &mut diag, col, &vec_znx_dft_backend_ref_from_mut(&pair_diag), col);
            }
            module.vec_znx_dft_add_assign(1, &mut cross, 0, &vec_znx_dft_backend_ref_from_mut(&pair_cross), 0);
        }
    }
    let mut diag_have = transformed::<R>(module, n, 2, diag_size, &mut seed);
    let mut cross_have = transformed::<R>(module, n, 1, cross_size, &mut seed);
    let mut refs = refs.into_iter();
    let first = refs.next().expect("at least one pair");
    assert!(crate::hal_impl::glwe_mul_columns_sum(
        module,
        offset,
        &mut diag_have.to_backend_mut(),
        &mut cross_have.to_backend_mut(),
        first,
        &mut refs,
    ));
    let shape = format!(
        "pairs={pairs} n={n} b_n={b_n} a_size={a_size} b_size={b_size} diag={diag_size} cross={cross_size} offset={offset}"
    );
    assert!(
        diag_want == diag_have,
        "summed diagonal products differ from the pairs': {shape}"
    );
    assert!(
        cross_want == cross_have,
        "summed cross products differ from the pairs': {shape}"
    );
}

#[cfg(feature = "enable-core")]
#[test]
fn glwe_mul_columns_sum_matches_the_pairs() {
    // (pairs, n, b_n, a_size, b_size, diag_size, cross_size, offset)
    let cases = [
        // One launch, partly filled, full, and launches that add to the columns.
        (1, 16, 16, 5, 3, 7, 7, 1),
        (3, 16, 16, 5, 3, 7, 7, 1),
        (4, 16, 16, 1, 1, 2, 2, 0),
        (9, 16, 16, 1, 1, 2, 2, 0),
        // Columns of different widths, either way.
        (6, 16, 16, 4, 6, 9, 5, 0),
        (5, 16, 16, 4, 6, 3, 9, 2),
        // More terms per launch than one fold block.
        (4, 16, 16, 12, 11, 8, 8, 6),
        // A right operand of smaller degree.
        (7, N, 16, 2, 2, 3, 3, 1),
    ];
    for (pairs, n, b_n, a_size, b_size, diag_size, cross_size, offset) in cases {
        mul_columns_sum_case::<Standard>(&MODULE, pairs, n, b_n, a_size, b_size, diag_size, cross_size, offset);
    }
    mul_columns_sum_case::<ConjugateInvariant>(&MODULE, 5, N, 16, 2, 2, 3, 3, 1);
}

/// The fused tensor product refuses what its reference composition refuses
/// before writing either destination: here a right operand below `MIN_DEGREE`.
#[test]
fn glwe_mul_columns_rejects_a_right_operand_below_the_minimum_degree() {
    let module = &*MODULE;
    let (n, size) = (N, 3);
    let mut seed = 0x0dd0_0dd0_0dd0_0dd0u64;
    let a = vector::<Standard>(n, 2, size, &mut seed);
    let mut left = module.cnv_pvec_left_alloc(n, 2, size, PrepareHint::Reuse);
    module.cnv_pvec_left_prepare(
        &mut poulpy_hal::layouts::CnvPVecLToBackendMut::to_backend_mut(&mut left),
        &vec_znx_backend_ref::<Gpu, Standard>(&a),
        &mut ScratchOwned::<Gpu>::alloc(<Module<Gpu> as CnvOps<Gpu>>::cnv_pvec_left_prepare_tmp_bytes(
            module, size, size,
        ))
        .arena(),
    );
    let narrow: poulpy_hal::layouts::CnvPVecROwned<Gpu> =
        poulpy_hal::layouts::CnvPVecR::alloc(Gpu::MIN_DEGREE / 2, 2, size, PrepareHint::Reuse);
    let mut diag = transformed(module, n, 2, size, &mut seed);
    let mut cross = transformed(module, n, 1, size, &mut seed);
    let before = (Gpu::to_host_bytes(diag.data()), Gpu::to_host_bytes(cross.data()));
    let refusal = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::hal_impl::glwe_mul_columns(
            module,
            0,
            &mut diag.to_backend_mut(),
            &mut cross.to_backend_mut(),
            &poulpy_hal::layouts::CnvPVecLToBackendRef::to_backend_ref(&left),
            &poulpy_hal::layouts::CnvPVecRToBackendRef::to_backend_ref(&narrow),
            false,
        )
    }))
    .expect_err("glwe_mul_columns accepted a right operand below MIN_DEGREE");
    assert_eq!(
        refusal_message(refusal),
        "convolution: right operand degree does not embed into the destination's"
    );
    assert!(
        before == (Gpu::to_host_bytes(diag.data()), Gpu::to_host_bytes(cross.data())),
        "glwe_mul_columns wrote a destination before refusing"
    );
}

/// The buffers one launch of each kernel that reads residues binds on ring `R`, `table` of them the table of
/// the basis change: the reconstruction of wide words, the one that clears its residues, and the normalization,
/// without an addend and with one.
fn residue_launches_bind<R: Ring>(module: &Module<Gpu>, table: u64) {
    let (n, size) = (N, 3);
    let residues = transformed::<R>(module, n, 1, size, &mut 13);
    let dft = crate::ntt4x30::DftColumn {
        binding: residues.data().view().binding().expect("vector holds storage"),
        base: 0,
        stride: (4 * n) as u32,
        n,
        size,
        cols: 1,
    };
    let wide = poulpy_hal::layouts::VecZnxBig::<<Gpu as Backend>::OwnedBuf, i128, Gpu, R>::from_data(
        Gpu::from_host_bytes(&coefficients(2 * n * size, &mut 17)),
        n,
        1,
        size,
    );
    let big = crate::znx::Column {
        binding: wide.data().view().binding().expect("vector holds storage"),
        base: 0,
        stride: (2 * n) as u32,
        words: 2,
        n,
        size,
    };
    let (narrow, added) = (vector::<R>(n, 1, size, &mut 19), vector::<R>(n, 1, size, &mut 23));
    let small = |vector: &VecZnx<<Gpu as Backend>::OwnedBuf, i64, R>| crate::znx::Column {
        binding: vector.data().view().binding().expect("vector holds storage"),
        base: 0,
        stride: n as u32,
        words: 1,
        n,
        size,
    };
    let (res, addend) = (small(&narrow), small(&added));
    let tables = crate::module::handle(module).tables::<R>();
    let bound = |label: &str, launch: &dyn Fn()| -> u64 {
        crate::reset_launch_counters();
        launch();
        let kernels = crate::launch_breakdown();
        let kernel = kernels
            .iter()
            .find(|kernel| kernel.label == label)
            .unwrap_or_else(|| panic!("no launch of {label}"));
        assert_eq!(kernel.launches, 1, "launches of {label}");
        kernel.buffers
    };
    type RT = super::Runtime;
    let normalize = |addend: Option<&crate::znx::Column>| {
        crate::znx::normalize_residues::<RT>(tables, &res, 50, size * 50, 0, &dft, addend, 50, None)
    };
    // The destination and the residues.
    assert_eq!(
        bound("crt.to_big", &|| crate::ntt4x30::to_big::<RT>(tables, &big, &dft)),
        2 + table
    );
    assert_eq!(bound("normalize.residues", &|| normalize(None)), 2 + table);
    assert_eq!(bound("normalize.residues", &|| normalize(Some(&addend))), 3 + table);
    // Last: it clears the residues.
    assert_eq!(
        bound("crt.to_big_clearing", &|| crate::ntt4x30::to_big_clearing::<RT>(
            tables, &big, &dft
        )),
        2 + table
    );
}

/// A launch that reads residues binds the table of the basis change over the conjugate-invariant ring alone,
/// the one ring whose kernels read it: over the standard ring it binds the buffers it reads and writes, and no
/// other. Each buffer a launch binds costs.
#[test]
fn residue_launches_bind_the_basis_change_where_it_is_read() {
    let module = &*MODULE;
    residue_launches_bind::<Standard>(module, 0);
    residue_launches_bind::<ConjugateInvariant>(module, 1);
}

/// The reconstruction that clears its temporary gives the values of the plain
/// one, limbs past the temporary's included, and leaves every residue it read
/// zero: over the conjugate-invariant ring, a unit clears the residues of a
/// coefficient and of its reflection only once it has read both.
fn clearing_reconstruction_case<R: Ring>(module: &Module<Gpu>) {
    let (n, size) = (N, 3);
    let (kept, cleared) = (
        transformed::<R>(module, n, 1, size, &mut 7),
        transformed::<R>(module, n, 1, size, &mut 7),
    );
    let dft = |dft: &VecZnxDftOwned<Gpu, R>| crate::ntt4x30::DftColumn {
        binding: dft.data().view().binding().expect("vector holds storage"),
        base: 0,
        stride: (4 * n) as u32,
        n,
        size,
        cols: 1,
    };
    let before = coefficients(2 * n * (size + 1), &mut 11);
    let big = || {
        poulpy_hal::layouts::VecZnxBig::<<Gpu as Backend>::OwnedBuf, i128, Gpu, R>::from_data(
            Gpu::from_host_bytes(&before),
            n,
            1,
            size + 1,
        )
    };
    let (want, have) = (big(), big());
    let column = |big: &poulpy_hal::layouts::VecZnxBig<<Gpu as Backend>::OwnedBuf, i128, Gpu, R>| crate::znx::Column {
        binding: big.data().view().binding().expect("vector holds storage"),
        base: 0,
        stride: (2 * n) as u32,
        words: 2,
        n,
        size: size + 1,
    };
    let tables = crate::module::handle(module).tables::<R>();
    crate::ntt4x30::to_big::<super::Runtime>(tables, &column(&want), &dft(&kept));
    crate::ntt4x30::to_big_clearing::<super::Runtime>(tables, &column(&have), &dft(&cleared));
    assert!(
        Gpu::to_host_bytes(want.data()) == Gpu::to_host_bytes(have.data()),
        "the clearing reconstruction differs from the plain one"
    );
    assert!(
        Gpu::to_host_bytes(cleared.data()).iter().all(|&byte| byte == 0),
        "the clearing reconstruction left a residue in its source"
    );
}

#[test]
fn clearing_reconstruction_matches_and_clears() {
    clearing_reconstruction_case::<Standard>(&MODULE);
    clearing_reconstruction_case::<ConjugateInvariant>(&MODULE);
}

/// The copy back of an in-place permutation moves the temporary into the
/// destination and leaves it zero, for `i64` and `i128` words.
#[test]
fn move_from_temp_copies_and_clears() {
    for words in [1u32, 2] {
        let (n, size) = (N, 3);
        let mut seed = 0x0a0b_0c0d_0e0f_1011u64 ^ words as u64;
        let (source, before) = (
            coefficients(n * size * words as usize, &mut seed),
            coefficients(n * size * words as usize, &mut seed),
        );
        let (temp, res) = (
            crate::runtime::GpuBuf::<super::Runtime>::from_host(&source),
            crate::runtime::GpuBuf::<super::Runtime>::from_host(&before),
        );
        let column = crate::znx::Column {
            binding: res.view().binding().expect("buffer holds storage"),
            base: 0,
            stride: n as u32 * words,
            words,
            n,
            size,
        };
        crate::znx::move_from_temp::<super::Runtime>(&column, &temp.view().binding().expect("buffer holds storage"), false);
        let bytes = source.len();
        assert!(
            res.to_host()[..bytes] == source[..],
            "the copy back differs from the temporary"
        );
        assert!(
            temp.to_host().iter().all(|&byte| byte == 0),
            "the copy back left a word in the temporary"
        );
    }
}

/// The streamed sum of right operands of one limb, each term read through
/// its own automorphism, against the same terms one product at a time: the
/// upstream suite reads through automorphisms on several limbs only.
fn one_limb_sum_case<R: Ring>(module: &Module<Gpu>, n: usize, b_n: usize, galois: &[i64]) {
    let (a_size, res_size, offset) = (5, 4, 1);
    let mut seed = 0x5eed_0f0e_e11bu64 ^ ((b_n * 31 + galois.len()) as u64);
    let mut scratch = ScratchOwned::<Gpu>::alloc(
        [
            <Module<Gpu> as CnvOps<Gpu, R>>::cnv_pvec_left_prepare_tmp_bytes(module, a_size, a_size),
            <Module<Gpu> as CnvOps<Gpu, R>>::cnv_pvec_right_prepare_tmp_bytes(module, 1, 1),
            <Module<Gpu> as CnvOps<Gpu, R>>::cnv_apply_dft_tmp_bytes(module, offset, res_size, a_size, 1),
            <Module<Gpu> as CnvOps<Gpu, R>>::cnv_apply_dft_add_tmp_bytes(module, offset, res_size, a_size, 1),
            <Module<Gpu> as CnvOps<Gpu, R>>::cnv_apply_dft_sum_tmp_bytes(module, offset, res_size, a_size, 1),
        ]
        .into_iter()
        .max()
        .unwrap_or(0),
    );
    let prepared: Vec<_> = galois
        .iter()
        .map(|_| {
            let (a, b) = (vector::<R>(n, 1, a_size, &mut seed), vector::<R>(b_n, 1, 1, &mut seed));
            let mut left = module.cnv_pvec_left_alloc(n, 1, a_size, PrepareHint::Reuse);
            let mut right = module.cnv_pvec_right_alloc(b_n, 1, 1, PrepareHint::Reuse);
            module.cnv_pvec_left_prepare(
                &mut poulpy_hal::layouts::CnvPVecLToBackendMut::to_backend_mut(&mut left),
                &vec_znx_backend_ref::<Gpu, R>(&a),
                &mut scratch.arena(),
            );
            module.cnv_pvec_right_prepare(
                &mut poulpy_hal::layouts::CnvPVecRToBackendMut::to_backend_mut(&mut right),
                &vec_znx_backend_ref::<Gpu, R>(&b),
                &mut scratch.arena(),
            );
            (left, right)
        })
        .collect();
    let mut terms: Vec<poulpy_hal::layouts::CnvDftAccTerm<'_, Gpu, R>> = prepared
        .iter()
        .zip(galois)
        .map(|((left, right), &b_galois)| poulpy_hal::layouts::CnvDftAccTerm {
            a: poulpy_hal::layouts::CnvPVecLToBackendRef::to_backend_ref(left),
            a_col: 0,
            b: poulpy_hal::layouts::CnvPVecRToBackendRef::to_backend_ref(right),
            b_col: 0,
            b_galois,
        })
        .collect();

    // Both destinations start from the same unrelated content.
    let mut destination_seed = seed;
    let mut want = transformed::<R>(module, n, 1, res_size, &mut destination_seed);
    let mut have = transformed::<R>(module, n, 1, res_size, &mut seed);
    for (index, term) in terms.iter().enumerate() {
        let mut res = want.to_backend_mut();
        if index == 0 {
            module.cnv_apply_dft(
                1,
                offset,
                &mut res,
                0,
                &term.a,
                0,
                &term.b,
                0,
                0,
                term.b_galois,
                &mut scratch.arena(),
            );
        } else {
            module.cnv_apply_dft_add(
                1,
                offset,
                &mut res,
                0,
                &term.a,
                0,
                &term.b,
                0,
                0,
                term.b_galois,
                &mut scratch.arena(),
            );
        }
    }
    module.cnv_apply_dft_sum(1, offset, &mut have.to_backend_mut(), 0, &mut terms, &mut scratch.arena());
    assert!(
        want == have,
        "one-limb convolution sum differs: n={n} b_n={b_n} galois={galois:?}"
    );
}

#[test]
fn one_limb_convolution_sum_reads_each_term_through_its_automorphism() {
    let galois = [5, -1, 3, 25];
    for b_n in [N, N / 4] {
        one_limb_sum_case::<Standard>(&MODULE, N, b_n, &galois);
        // A group of fewer terms than one launch takes, and a lone term.
        one_limb_sum_case::<Standard>(&MODULE, N, b_n, &galois[..3]);
        one_limb_sum_case::<Standard>(&MODULE, N, b_n, &galois[1..2]);
        one_limb_sum_case::<ConjugateInvariant>(&MODULE, N, b_n, &galois);
    }
}

/// The two products at the degree and limb counts of the bootstrapping presets.
#[test]
#[ignore = "full degree; run in release with --ignored"]
fn products_match_their_references_at_full_degree() {
    let n = 1 << 16;
    let module = Module::<Gpu>::new(n as u64);
    digits_case::<Standard>(&module, n, 27, 4, 7, 1, 2, 33, 30, 2, false);
    digits_case::<Standard>(&module, n, 27, 4, 7, 1, 2, 33, 33, 4, false);
    #[cfg(feature = "enable-core")]
    {
        mul_columns_case::<Standard>(&module, n, n, 30, 30, 31, 31, 30);
        mul_columns_case::<Standard>(&module, n, n, 23, 23, 24, 24, 0);
    }
}

/// The key switches, convolution sums and ciphertext products of one
/// full-size s2c bootstrap at radix 52, shape for shape, on the backend `$be`, each result brought back to normalized limbs on the host.
/// `$path` is `kernel` for the crate's fused products and `reference` for
/// their reference compositions.
macro_rules! bootstrap_shapes {
    // The fused kernels take no scratch, and each reference runs on its own query.
    (@digits kernel, $module:expr, $res:expr, $a:expr, $dsize:expr, $limbs:expr, $pmat:expr, $bytes:expr) => {{
        let _ = $bytes;
        crate::hal_impl::gglwe_product_digits_strided($res, $a, $dsize, $limbs, $pmat)
    }};
    (@digits reference, $module:expr, $res:expr, $a:expr, $dsize:expr, $limbs:expr, $pmat:expr, $bytes:expr) => {
        gglwe_product_digits_strided_reference(
            $module, $res, $a, $dsize, $limbs, $pmat, &mut ScratchOwned::alloc($bytes).arena(),
        )
    };
    (@tensor kernel, $module:expr, $offset:expr, $diag:expr, $cross:expr, $left:expr, $right:expr, $bytes:expr) => {{
        let _ = $bytes;
        crate::hal_impl::glwe_mul_columns(&$module, $offset, &mut $diag.to_backend_mut(), &mut $cross.to_backend_mut(), $left, $right, false)
    }};
    (@tensor reference, $module:expr, $offset:expr, $diag:expr, $cross:expr, $left:expr, $right:expr, $bytes:expr) => {
        $module.glwe_mul_columns_reference(
            $offset,
            &mut $diag.to_backend_mut(),
            &mut $cross.to_backend_mut(),
            $left,
            $right,
            &mut ScratchOwned::alloc($bytes).arena(),
        )
    };
    ($be:ty, $n:expr, $path:ident) => {{
        type B = $be;
        let n: usize = $n;
        let base2k = 52usize;
        let module = Module::<B>::new(n as u64);
        let arena = |bytes: usize| ScratchOwned::<B>::alloc(bytes);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let upload = |n: usize, cols: usize, size: usize, seed: &mut u64| -> VecZnx<<B as Backend>::OwnedBuf, i64> {
            VecZnx::from_data(B::from_host_bytes(&coefficients(n * cols * size, seed)), n, cols, size)
        };
        let normalized = |dft: &VecZnxDftOwned<B>| -> Vec<u8> {
            let (cols, size) = (dft.cols(), dft.size());
            let mut big = module.vec_znx_big_alloc(n, cols, size);
            let mut out = upload(n, cols, size, &mut 1);
            for col in 0..cols {
                module.vec_znx_idft_apply(1, &mut big.to_backend_mut(), col, &dft.to_backend_ref(), col, &mut arena(module.vec_znx_idft_apply_tmp_bytes()).arena());
                module.vec_znx_big_normalize(1, &mut vec_znx_backend_mut::<B, Standard>(&mut out), base2k, size * base2k, 0, col, &poulpy_hal::layouts::VecZnxBigToBackendRef::to_backend_ref(&big), base2k, col, &mut [], &mut arena(module.vec_znx_big_normalize_tmp_bytes()).arena());
            }
            B::to_host_bytes(out.data())
        };
        let mut results: Vec<(String, Vec<u8>)> = Vec::new();

        // Key switches: (dsize, rows, key_size, source sizes), the result two limbs longer than the source.
        for (dsize, rows, key_size, a_sizes) in [
            (4, 7, 33, vec![2, 3, 4, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]),
            (1, 1, 3, vec![1]),
        ] {
            let matrix = MatZnx::from_data(
                B::from_host_bytes(&coefficients(n * rows * 2 * key_size, &mut seed)),
                n,
                rows,
                1,
                2,
                key_size,
            );
            let mut pmat = module.vmp_pmat_alloc(n, rows, 1, 2, key_size, PrepareHint::Reuse);
            module.vmp_pmat_prepare(
                &mut pmat.to_backend_mut(),
                &poulpy_hal::layouts::MatZnxToBackendRef::<B>::to_backend_ref(&matrix),
                &mut arena(module.vmp_pmat_prepare_tmp_bytes(rows, 1, 2, key_size)).arena(),
            );
            for a_size in a_sizes {
                let a = upload(n, 1, a_size, &mut seed);
                let mut a_dft = module.vec_znx_dft_alloc(n, 1, a_size);
                module.vec_znx_dft_apply(1, 1, 0, &mut a_dft.to_backend_mut(), 0, &vec_znx_backend_ref::<B, Standard>(&a), 0);
                let mut switched = module.vec_znx_dft_alloc(n, 2, a_size + 2);
                let bytes = gglwe_product_digits_strided_tmp_bytes_reference(
                    &module, a_size + 2, 1, a_size, dsize, rows, 1, 2, key_size,
                );
                bootstrap_shapes!(@digits $path, &module, &mut switched.to_backend_mut(), &a_dft.to_backend_ref(), dsize, 3,
                    &pmat.to_backend_ref(), bytes);
                results.push((format!("key switch dsize={dsize} a_size={a_size}"), normalized(&switched)));
            }
        }

        // Sums of baby steps by one-limb diagonals of a smaller degree: (terms, baby-step size, degree ratio).
        for (terms, size, ratio) in [
            (3, 2, 16),
            (3, 24, 4096),
            (3, 25, 256),
            (3, 26, 16),
            (3, 3, 256),
            (3, 4, 4096),
            (4, 2, 1),
            (4, 2, 16),
            (4, 24, 4096),
            (4, 25, 256),
            (4, 26, 16),
            (4, 27, 1),
            (4, 3, 256),
            (4, 4, 4096),
        ] {
            let mut lefts = Vec::new();
            let mut rights = Vec::new();
            for _ in 0..terms {
                let (left_source, right_source) = (upload(n, 2, size, &mut seed), upload(n / ratio, 1, 1, &mut seed));
                let mut left = module.cnv_pvec_left_alloc(n, 2, size, PrepareHint::Reuse);
                let mut right = module.cnv_pvec_right_alloc(n / ratio, 1, 1, PrepareHint::Reuse);
                module.cnv_pvec_left_prepare(
                    &mut poulpy_hal::layouts::CnvPVecLToBackendMut::to_backend_mut(&mut left),
                    &vec_znx_backend_ref::<B, Standard>(&left_source),
                    &mut arena(<Module<B> as CnvOps<B>>::cnv_pvec_left_prepare_tmp_bytes(&module, size, size)).arena(),
                );
                module.cnv_pvec_right_prepare(
                    &mut poulpy_hal::layouts::CnvPVecRToBackendMut::to_backend_mut(&mut right),
                    &vec_znx_backend_ref::<B, Standard>(&right_source),
                    &mut arena(<Module<B> as CnvOps<B>>::cnv_pvec_right_prepare_tmp_bytes(&module, 1, 1)).arena(),
                );
                lefts.push(left);
                rights.push(right);
            }
            let mut summed = module.vec_znx_dft_alloc(n, 2, size);
            for col in 0..2 {
                let mut terms: Vec<poulpy_hal::layouts::CnvDftAccTerm<'_, B>> = lefts
                    .iter()
                    .zip(&rights)
                    .map(|(left, right)| poulpy_hal::layouts::CnvDftAccTerm {
                        a: poulpy_hal::layouts::CnvPVecLToBackendRef::to_backend_ref(left),
                        a_col: col,
                        b: poulpy_hal::layouts::CnvPVecRToBackendRef::to_backend_ref(right),
                        b_col: 0,
                        b_galois: 1,
                    })
                    .collect();
                let bytes = <Module<B> as CnvOps<B>>::cnv_apply_dft_sum_tmp_bytes(&module, 0, size, size, 1);
                module.cnv_apply_dft_sum(1, 0, &mut summed.to_backend_mut(), col, &mut terms, &mut arena(bytes).arena());
            }
            results.push((format!("convolution sum terms={terms} size={size} ratio={ratio}"), normalized(&summed)));
        }

        // Ciphertext products: (left size, right size, result size, offset).
        for (a_size, b_size, size, offset) in [
            (16, 16, 17, 14),
            (17, 17, 18, 15),
            (18, 18, 19, 16),
            (19, 19, 20, 17),
            (19, 20, 20, 18),
            (20, 20, 21, 18),
            (21, 21, 22, 19),
            (22, 21, 22, 20),
            (22, 22, 23, 20),
            (23, 23, 24, 21),
        ] {
            let (left_source, right_source) = (upload(n, 2, a_size, &mut seed), upload(n, 2, b_size, &mut seed));
            let mut left = module.cnv_pvec_left_alloc(n, 2, a_size, PrepareHint::Reuse);
            let mut right = module.cnv_pvec_right_alloc(n, 2, b_size, PrepareHint::Reuse);
            module.cnv_pvec_left_prepare(
                &mut poulpy_hal::layouts::CnvPVecLToBackendMut::to_backend_mut(&mut left),
                &vec_znx_backend_ref::<B, Standard>(&left_source),
                &mut arena(<Module<B> as CnvOps<B>>::cnv_pvec_left_prepare_tmp_bytes(&module, a_size, a_size)).arena(),
            );
            module.cnv_pvec_right_prepare(
                &mut poulpy_hal::layouts::CnvPVecRToBackendMut::to_backend_mut(&mut right),
                &vec_znx_backend_ref::<B, Standard>(&right_source),
                &mut arena(<Module<B> as CnvOps<B>>::cnv_pvec_right_prepare_tmp_bytes(&module, b_size, b_size)).arena(),
            );
            let (left, right) = (
                poulpy_hal::layouts::CnvPVecLToBackendRef::to_backend_ref(&left),
                poulpy_hal::layouts::CnvPVecRToBackendRef::to_backend_ref(&right),
            );
            let mut diag = module.vec_znx_dft_alloc(n, 2, size);
            let mut cross = module.vec_znx_dft_alloc(n, 1, size);
            let bytes = <Module<B> as CnvOps<B>>::cnv_apply_dft_tmp_bytes(&module, offset, size, a_size, b_size)
                .max(<Module<B> as CnvOps<B>>::cnv_pairwise_apply_dft_tmp_bytes(&module, offset, size, a_size, b_size));
            bootstrap_shapes!(@tensor $path, module, offset, diag, cross, &left, &right, bytes);
            let shape = format!("a_size={a_size} b_size={b_size} offset={offset}");
            results.push((format!("product diagonal {shape}"), normalized(&diag)));
            results.push((format!("product cross {shape}"), normalized(&cross)));
        }
        results
    }};
}

/// The device against the portable backend on [`bootstrap_shapes`]: every
/// result that differs is reported with its first differing coefficient.
#[test]
#[ignore = "full degree; run in release with --ignored"]
fn bootstrap_shapes_match_portable_at_full_degree() {
    let n = 1 << 16;
    let have = bootstrap_shapes!(Gpu, n, kernel);
    let want = bootstrap_shapes!(poulpy_cpu_portable::NTT4x30Portable, n, reference);
    assert_eq!(have.len(), want.len());
    let mut differences = Vec::new();
    for ((name, have), (_, want)) in have.iter().zip(&want) {
        let (have, want): (&[i64], &[i64]) = (bytemuck::cast_slice(have), bytemuck::cast_slice(want));
        assert_eq!(have.len(), want.len(), "{name}");
        let wrong = have.iter().zip(want).filter(|(have, want)| have != want).count();
        if let Some(first) = have.iter().zip(want).position(|(have, want)| have != want) {
            differences.push(format!(
                "{name}: {wrong} of {} coefficients differ, the first at block {} coefficient {}",
                have.len(),
                first / n,
                first % n
            ));
        }
    }
    assert!(differences.is_empty(), "\n{}", differences.join("\n"));
}

/// `vec_znx_big_normalize` on the backend `$be` at the radices `$a_base2k`
/// to `$res_base2k`, from the same `i128` limbs: the normalized limbs.
macro_rules! big_normalized {
    ($be:ty, $bytes:expr, $res_bytes:expr, $n:expr, $size:expr, $res_size:expr, $a_base2k:expr, $res_base2k:expr, $offset:expr) => {{
        type B = $be;
        let module = Module::<B>::new(64);
        let mut scratch = ScratchOwned::<B>::alloc(module.vec_znx_big_normalize_tmp_bytes());
        let big = poulpy_hal::layouts::VecZnxBig::<<B as Backend>::OwnedBuf, i128, B>::from_data(
            B::from_host_bytes($bytes),
            $n,
            1,
            $size,
        );
        let mut res: VecZnx<<B as Backend>::OwnedBuf, i64> =
            VecZnx::from_data(B::from_host_bytes($res_bytes), $n, 1, $res_size);
        module.vec_znx_big_normalize(1, &mut vec_znx_backend_mut::<B, Standard>(&mut res), $res_base2k, $res_size * $res_base2k, $offset, 0, &poulpy_hal::layouts::VecZnxBigToBackendRef::to_backend_ref(&big), $a_base2k, 0, &mut [], &mut scratch.arena());
        B::to_host_bytes(res.data())
    }};
}

/// The radices of an `i128` source beyond what the kernel handles are
/// served through the host, and agree with the portable backend.
#[test]
fn big_normalize_at_wide_radices_matches_portable() {
    let (n, size) = (16usize, 3usize);
    let mut seed = 0x0123_4567_89ab_cdefu64;
    // Values of up to 120 bits, both signs.
    let bytes: Vec<u8> = coefficients(2 * n * size, &mut seed)
        .chunks(16)
        .flat_map(|pair| {
            let (lo, hi) = (
                i64::from_le_bytes(pair[..8].try_into().unwrap()),
                i64::from_le_bytes(pair[8..].try_into().unwrap()),
            );
            (((hi as i128) << 70) ^ (lo as i128)).to_le_bytes()
        })
        .collect();
    for (a_base2k, res_base2k, res_size, offset) in [
        (100, 62, 5, 0),
        (127, 64, 6, 0),
        (70, 50, 5, 13),
        (60, 64, 4, -7),
        (100, 1, 40, 0),
    ] {
        // Both destinations start from the same unrelated content.
        let before = coefficients(n * res_size, &mut seed);
        let have = big_normalized!(Gpu, &bytes, &before, n, size, res_size, a_base2k, res_base2k, offset);
        let want = big_normalized!(
            poulpy_cpu_portable::NTT4x30Portable,
            &bytes,
            &before,
            n,
            size,
            res_size,
            a_base2k,
            res_base2k,
            offset
        );
        assert!(have == want, "radix {a_base2k} to {res_base2k}, offset {offset}");
    }
}

/// A rounding that hands over its carry: the radices of the source and of the destination, the limbs and the
/// precision of the destination, the offset, the limbs of the quotient, and those of the remainder when it is taken.
type Carried = (usize, usize, usize, usize, i64, usize, Option<usize>);

/// `vec_znx_big_normalize` on the backend `$be` for the rounding `$case` of the same `i128` limbs, into
/// columns that start from the same unrelated content: the output, the quotient and the remainder.
macro_rules! big_carried {
    ($be:ty, $ring:ty, $bytes:expr, $before:expr, $n:expr, $size:expr, $case:expr) => {{
        type B = $be;
        let (a_base2k, res_base2k, res_size, res_k, offset, quotient_size, remainder_size): Carried = $case;
        let module = Module::<B>::new(64);
        let dropped = rounding_remainder_size(res_k, offset, $size, a_base2k);
        let mut scratch = ScratchOwned::<B>::alloc(module.vec_znx_big_normalize_carry_tmp_bytes(
            res_size,
            quotient_size,
            if remainder_size.is_some() { dropped } else { 0 },
        ));
        let big = VecZnxBigOwned::<B, $ring>::from_data(B::from_host_bytes($bytes), $n, 1, $size);
        let column = |size: usize| -> VecZnx<<B as Backend>::OwnedBuf, i64, $ring> {
            VecZnx::from_data(B::from_host_bytes(&$before[..$n * size * 8]), $n, 1, size)
        };
        let (mut res, mut quotient, mut remainder) = (column(res_size), column(quotient_size), column(remainder_size.unwrap_or(1)));
        module.vec_znx_big_normalize(1, &mut vec_znx_backend_mut::<B, $ring>(&mut res), res_base2k, res_k, offset, 0, &VecZnxBigToBackendRef::to_backend_ref(&big), a_base2k, 0, &mut [poulpy_hal::layouts::RoundingWitness::Carry(RoundingCarry {
                quotient: (vec_znx_backend_mut::<B, $ring>(&mut quotient), 0),
                remainder: remainder_size.map(|_| (vec_znx_backend_mut::<B, $ring>(&mut remainder), 0)),
            })], &mut scratch.arena());
        (
            B::to_host_bytes(res.data()),
            B::to_host_bytes(quotient.data()),
            B::to_host_bytes(remainder.data()),
        )
    }};
}

/// One column of `size` limbs of `i128` words of degree `n`: values of up to 120 bits, both signs, and
/// coefficients that are zero and the two smallest values.
fn wide_limbs(n: usize, size: usize, seed: &mut u64) -> Vec<u8> {
    let mut bytes: Vec<u8> = coefficients(2 * n * size, seed)
        .chunks(16)
        .flat_map(|pair| {
            let (lo, hi) = (
                i64::from_le_bytes(pair[..8].try_into().unwrap()),
                i64::from_le_bytes(pair[8..].try_into().unwrap()),
            );
            (((hi as i128) << 70) ^ (lo as i128)).to_le_bytes()
        })
        .collect();
    for (i, value) in [0i128, -1, 1, 0].into_iter().enumerate() {
        for limb in 0..size {
            let at = (limb * n + i) * 16;
            bytes[at..at + 16].copy_from_slice(&(if limb == size - 1 { value } else { 0 }).to_le_bytes());
        }
    }
    bytes
}

/// The kernel that writes the carry as it normalizes agrees with the portable backend:
/// at the radices it handles and those that take the host stage, at a precision of zero and into a destination
/// without a limb, at offsets that leave the source far below the precision, where the limbs of the remainder
/// past the source are sign extension, or that lift every limb above one, and into remainders of fewer and of
/// more limbs than the rounding leaves.
#[test]
fn big_normalize_carry_matches_portable() {
    let (n, size) = (16usize, 3usize);
    let mut seed = 0x0f1e_2d3c_4b5a_6978u64;
    let bytes: Vec<u8> = wide_limbs(n, size, &mut seed);
    let mut cases = 0usize;
    for (a_base2k, res_base2k) in [
        (17usize, 17usize),
        (52, 52),
        (1, 1),
        (1, 7),
        (62, 62),
        (13, 50),
        (50, 13),
        (2, 3),
        (60, 64),
        (62, 63),
    ] {
        let source_bits = (size * a_base2k) as i64;
        let offsets = [
            0,
            5,
            -3,
            a_base2k as i64,
            -(a_base2k as i64) - 1,
            2 * a_base2k as i64 + 3,
            source_bits - 1,
            source_bits,
            source_bits + 7,
            // Past the source and the width of the carry between its limbs: limbs of sign extension alone.
            -(192 + 4 * a_base2k as i64),
            -(192 + 9 * a_base2k as i64) - 1,
            -(1000 + 40 * a_base2k as i64),
        ];
        for res_size in [0usize, 1, 2, 4] {
            let full = res_size * res_base2k;
            let mut precisions = vec![full, 0];
            if full > 1 {
                precisions.push(full - 1);
            }
            precisions.dedup();
            for res_k in precisions {
                for (rank, &offset) in offsets.iter().enumerate() {
                    let dropped = rounding_remainder_size(res_k, offset, size, a_base2k);
                    let (quotient_size, remainder_size) = [
                        (1, None),
                        (2, Some(dropped.max(1))),
                        (3, Some(dropped + 2)),
                        (1, Some(dropped.saturating_sub(1).max(1))),
                        (2, Some(1)),
                    ][(rank + res_size + res_k) % 5];
                    let case: Carried = (a_base2k, res_base2k, res_size, res_k, offset, quotient_size, remainder_size);
                    // Every column starts from the same unrelated content on both backends.
                    let before = coefficients(n * (dropped + 4).max(res_size), &mut seed);
                    let have = big_carried!(Gpu, Standard, &bytes, &before, n, size, case);
                    let want = big_carried!(poulpy_cpu_portable::NTT4x30Portable, Standard, &bytes, &before, n, size, case);
                    assert!(have.0 == want.0, "output of {case:?}");
                    assert!(have.1 == want.1, "quotient of {case:?}");
                    assert!(have.2 == want.2, "remainder of {case:?}");
                    cases += 1;
                }
            }
        }
    }
    assert!(cases > 1000);
    // At one source bit per limb, 62 bits per digit and 4096 source limbs, a launch ends partway
    // through the remainder. The next launch resumes with the previous carry and sticky bits.
    let (n, size) = (8usize, 4096usize);
    let bytes = wide_limbs(n, size, &mut seed);
    let before = coefficients(n * size, &mut seed);
    let case: Carried = (1, 62, 2, 101, -3, 1, Some(size));
    let have = big_carried!(Gpu, Standard, &bytes, &before, n, size, case);
    let want = big_carried!(poulpy_cpu_portable::NTT4x30Portable, Standard, &bytes, &before, n, size, case);
    assert!(have == want, "carry across launches");
}

/// `vec_znx_big_normalize` under a witness that takes the sum writes the output of the call without one, and the
/// whole source in the witness, with any extra limbs zeroed. Covers the kernel and host paths, source radices
/// past 62, offsets that leave limbs of the source unread above or below, and a destination without a limb.
#[test]
fn big_normalize_sum_is_the_source() {
    type BigColumn = poulpy_hal::layouts::VecZnxBig<<Gpu as Backend>::OwnedBuf, i128, Gpu>;
    let (n, size) = (16usize, 3usize);
    let mut seed = 0x1827_3645_5463_7281u64;
    let bytes: Vec<u8> = wide_limbs(n, size, &mut seed);
    let module = Module::<Gpu>::new(64);
    let mut scratch = ScratchOwned::<Gpu>::alloc(module.vec_znx_big_normalize_tmp_bytes());
    let big = BigColumn::from_data(Gpu::from_host_bytes(&bytes), n, 1, size);
    let mut cases = 0usize;
    for (a_base2k, res_base2k) in [
        (17usize, 17usize),
        (52, 52),
        (1, 1),
        (1, 7),
        (62, 62),
        (13, 50),
        (50, 13),
        (60, 64),
        (62, 63),
        (63, 17),
        (100, 52),
        (127, 64),
    ] {
        let source_bits = (size * a_base2k) as i64;
        let offsets = [
            0,
            5,
            -3,
            a_base2k as i64,
            -(a_base2k as i64) - 1,
            2 * a_base2k as i64 + 3,
            source_bits + 7,
            -(192 + 9 * a_base2k as i64) - 1,
        ];
        for res_size in [0usize, 1, 2, 4] {
            let full = res_size * res_base2k;
            let mut precisions = vec![full, 0];
            if full > 1 {
                precisions.push(full - 1);
            }
            precisions.dedup();
            for res_k in precisions {
                for (rank, &offset) in offsets.iter().enumerate() {
                    let sum_size = [size, size + 1, size + 3][(rank + res_size + res_k) % 3];
                    let case = (a_base2k, res_base2k, res_size, res_k, offset, sum_size);
                    // The destination and the sum start from unrelated content.
                    let before = coefficients(n * (2 * sum_size).max(res_size), &mut seed);
                    let mut round = |sum: Option<&mut BigColumn>| -> Vec<u8> {
                        let mut res: VecZnx<<Gpu as Backend>::OwnedBuf, i64> =
                            VecZnx::from_data(Gpu::from_host_bytes(&before[..n * res_size * 8]), n, 1, res_size);
                        module.vec_znx_big_normalize(
                            1,
                            &mut vec_znx_backend_mut::<Gpu, Standard>(&mut res),
                            res_base2k,
                            res_k,
                            offset,
                            0,
                            &VecZnxBigToBackendRef::to_backend_ref(&big),
                            a_base2k,
                            0,
                            sum.map(|sum| RoundingWitness::Sum(VecZnxBigToBackendMut::to_backend_mut(sum), 0))
                                .as_mut_slice(),
                            &mut scratch.arena(),
                        );
                        Gpu::to_host_bytes(res.data())
                    };
                    let mut sum = BigColumn::from_data(Gpu::from_host_bytes(&before[..n * sum_size * 16]), n, 1, sum_size);
                    let want = round(None);
                    let have = round(Some(&mut sum));
                    assert!(have == want, "output of {case:?}");
                    let taken = Gpu::to_host_bytes(sum.data());
                    assert!(taken.starts_with(&bytes), "sum of {case:?}");
                    assert!(
                        taken[bytes.len()..].iter().all(|byte| *byte == 0),
                        "sum past the source of {case:?}"
                    );
                    cases += 1;
                }
            }
        }
    }
    assert!(cases > 700);
}

/// The carry `vec_znx_idft_normalize` hands over on ring `R` is the one of the carrying normalization of its sum,
/// the inverse transform plus the addend, at offsets around the source and far below it.
fn idft_normalize_carry_on<R: Ring>() {
    let module = &*MODULE;
    let (n, size, a_base2k) = (N, 3usize, 50usize);
    let mut seed = 0x1357_9bdf_0246_8aceu64;
    // Every case: an output of at most four limbs, a quotient of two, a remainder of at most 64.
    let mut scratch = ScratchOwned::<Gpu>::alloc(
        module
            .vec_znx_idft_normalize_carry_tmp_bytes(4, size, 2, 64)
            .max(module.vec_znx_idft_apply_tmp_bytes())
            .max(module.vec_znx_big_normalize_carry_tmp_bytes(4, 2, 64)),
    );
    let source_bits = (size * a_base2k) as i64;
    for (res_base2k, res_size) in [(50usize, 3usize), (13, 4), (1, 4), (50, 0)] {
        for offset in [
            0,
            -7,
            3,
            50,
            source_bits - 1,
            source_bits,
            -(192 + 9 * a_base2k as i64) - 1,
            -2500,
        ] {
            for (res_k, with_addend, with_remainder) in [
                (res_size * res_base2k, true, true),
                ((res_size * res_base2k).saturating_sub(1), false, true),
                (0, true, false),
            ] {
                let source = vector::<R>(n, 1, size, &mut seed);
                let addend = vector::<R>(n, 1, size, &mut seed);
                let addend_ref = vec_znx_backend_ref::<Gpu, R>(&addend);
                let dropped = rounding_remainder_size(res_k, offset, size, a_base2k);
                let transform = || {
                    let mut dft = module.vec_znx_dft_alloc(n, 1, size);
                    module.vec_znx_dft_apply(
                        1,
                        1,
                        0,
                        &mut dft.to_backend_mut(),
                        0,
                        &vec_znx_backend_ref::<Gpu, R>(&source),
                        0,
                    );
                    dft
                };
                let mut carried = Vec::new();
                for fused in [true, false] {
                    let mut res = vector::<R>(n, 1, res_size, &mut seed.clone());
                    let mut quotient = vector::<R>(n, 1, 2, &mut seed.clone());
                    let mut remainder = vector::<R>(n, 1, dropped + 1, &mut seed.clone());
                    let carry = RoundingCarry {
                        quotient: (vec_znx_backend_mut::<Gpu, R>(&mut quotient), 0),
                        remainder: with_remainder.then(|| (vec_znx_backend_mut::<Gpu, R>(&mut remainder), 0)),
                    };
                    let mut dft = transform();
                    if fused {
                        module.vec_znx_idft_normalize(
                            1,
                            &mut vec_znx_backend_mut::<Gpu, R>(&mut res),
                            res_base2k,
                            res_k,
                            offset,
                            0,
                            &mut dft.to_backend_mut(),
                            0,
                            a_base2k,
                            with_addend.then_some((&addend_ref, 0..1)),
                            &mut [RoundingWitness::Carry(carry)],
                            &mut scratch.arena(),
                        );
                    } else {
                        let mut sum = module.vec_znx_big_alloc(n, 1, size);
                        module.vec_znx_idft_apply(
                            1,
                            &mut sum.to_backend_mut(),
                            0,
                            &dft.to_backend_ref(),
                            0,
                            &mut scratch.arena(),
                        );
                        if with_addend {
                            module.vec_znx_big_add_small_assign(1, &mut sum.to_backend_mut(), 0, &addend_ref, 0);
                        }
                        module.vec_znx_big_normalize(
                            1,
                            &mut vec_znx_backend_mut::<Gpu, R>(&mut res),
                            res_base2k,
                            res_k,
                            offset,
                            0,
                            &VecZnxBigToBackendRef::to_backend_ref(&sum),
                            a_base2k,
                            0,
                            &mut [poulpy_hal::layouts::RoundingWitness::Carry(carry)],
                            &mut scratch.arena(),
                        );
                    }
                    carried.push((
                        Gpu::to_host_bytes(res.data()),
                        Gpu::to_host_bytes(quotient.data()),
                        Gpu::to_host_bytes(remainder.data()),
                    ));
                }
                let case = format!(
                    "radix {a_base2k} to {res_base2k}, {res_size} limbs at precision {res_k}, offset {offset}, \
                     addend {with_addend}, remainder {with_remainder}"
                );
                assert!(carried[0].0 == carried[1].0, "output: {case}");
                assert!(carried[0].1 == carried[1].1, "quotient: {case}");
                assert!(carried[0].2 == carried[1].2, "remainder: {case}");
            }
        }
    }
}

#[test]
fn idft_normalize_carry_is_the_carry_of_its_sum() {
    idft_normalize_carry_on::<Standard>();
    idft_normalize_carry_on::<ConjugateInvariant>();

    // At 2,114 fields per launch, the two reflected coefficients must each resume their own
    // remainder and carry. Adding the source to its inverse transform gives twice each input limb.
    type R = ConjugateInvariant;
    let (n, size, offset, k) = (16, 5301, -3, 303);
    let dropped = rounding_remainder_size(k, offset, size, 1);
    let mut seed = 0x1357_9bdf_0246_8aceu64;
    let bytes = coefficients(n * size, &mut seed);
    let sum: Vec<u8> = bytes
        .chunks_exact(8)
        .flat_map(|x| (2 * i128::from(i64::from_le_bytes(x.try_into().unwrap()))).to_le_bytes())
        .collect();
    let case: Carried = (1, 62, 5, k, offset, 2300, Some(dropped + 1));
    let before = coefficients(n * (dropped + 1), &mut seed.clone());
    let want = big_carried!(poulpy_cpu_portable::NTT4x30Portable, R, &sum, &before, n, size, case);
    let module = Module::<Gpu>::new(n as u64);
    let source = VecZnx::from_data(Gpu::from_host_bytes(&bytes), n, 1, size);
    let addend = vec_znx_backend_ref::<Gpu, R>(&source);
    let mut dft = module.vec_znx_dft_alloc(n, 1, size);
    module.vec_znx_dft_apply(1, 1, 0, &mut dft.to_backend_mut(), 0, &addend, 0);
    let mut res = vector::<R>(n, 1, 5, &mut seed.clone());
    let mut quotient = vector::<R>(n, 1, 2300, &mut seed.clone());
    let mut remainder = vector::<R>(n, 1, dropped + 1, &mut seed);
    let carry = RoundingCarry {
        quotient: (vec_znx_backend_mut::<Gpu, R>(&mut quotient), 0),
        remainder: Some((vec_znx_backend_mut::<Gpu, R>(&mut remainder), 0)),
    };
    let mut scratch = ScratchOwned::<Gpu>::alloc(module.vec_znx_idft_normalize_carry_tmp_bytes(5, size, 2300, dropped));
    module.vec_znx_idft_normalize(
        1,
        &mut vec_znx_backend_mut::<Gpu, R>(&mut res),
        62,
        k,
        offset,
        0,
        &mut dft.to_backend_mut(),
        0,
        1,
        Some((&addend, 0..1)),
        &mut [RoundingWitness::Carry(carry)],
        &mut scratch.arena(),
    );
    assert!(Gpu::to_host_bytes(res.data()) == want.0, "output across launches");
    assert!(Gpu::to_host_bytes(quotient.data()) == want.1, "quotient across launches");
    assert!(Gpu::to_host_bytes(remainder.data()) == want.2, "remainder across launches");
}

/// `vec_znx_idft_normalize` on the backend `$be` at the radices `$a_base2k`
/// to `$res_base2k`, from the transform of the same limbs plus an addend.
macro_rules! idft_normalized {
    ($be:ty, $bytes:expr, $addend:expr, $res_bytes:expr, $n:expr, $size:expr, $res_size:expr, $a_base2k:expr, $res_base2k:expr) => {{
        type B = $be;
        let module = Module::<B>::new($n as u64);
        let mut scratch = ScratchOwned::<B>::alloc(module.vec_znx_idft_normalize_tmp_bytes($res_size, $size));
        let source = VecZnx::from_data(B::from_host_bytes($bytes), $n, 1, $size);
        let addend = VecZnx::from_data(B::from_host_bytes($addend), $n, 1, $size);
        let mut dft = module.vec_znx_dft_alloc($n, 1, $size);
        module.vec_znx_dft_apply(1, 1, 0, &mut dft.to_backend_mut(), 0, &vec_znx_backend_ref::<B, Standard>(&source), 0);
        let mut res: VecZnx<<B as Backend>::OwnedBuf, i64> = VecZnx::from_data(B::from_host_bytes($res_bytes), $n, 1, $res_size);
        module.vec_znx_idft_normalize(1, &mut vec_znx_backend_mut::<B, Standard>(&mut res), $res_base2k, $res_size * $res_base2k, 0, 0, &mut dft.to_backend_mut(), 0, $a_base2k, Some((&vec_znx_backend_ref::<B, Standard>(&addend), 0..1)), &mut [], &mut scratch.arena());
        B::to_host_bytes(res.data())
    }};
}

/// The radices of an inverse transform beyond what the kernel handles take
/// the host stage of the normalization, and agree with the portable backend.
#[test]
fn idft_normalize_at_wide_radices_matches_portable() {
    let (n, size) = (16usize, 3usize);
    let mut seed = 0x7654_3210_fedc_ba98u64;
    let (bytes, addend) = (coefficients(n * size, &mut seed), coefficients(n * size, &mut seed));
    for (a_base2k, res_base2k, res_size) in [(100, 62, 5), (127, 64, 6), (50, 64, 3)] {
        // Both destinations start from the same unrelated content.
        let before = coefficients(n * res_size, &mut seed);
        let have = idft_normalized!(Gpu, &bytes, &addend, &before, n, size, res_size, a_base2k, res_base2k);
        let want = idft_normalized!(
            poulpy_cpu_portable::NTT4x30Portable,
            &bytes,
            &addend,
            &before,
            n,
            size,
            res_size,
            a_base2k,
            res_base2k
        );
        assert!(have == want, "radix {a_base2k} to {res_base2k}");
    }
}

/// Several columns at radices beyond a kernel's, which take one normalization each, agree with the portable backend.
#[test]
fn columns_at_wide_radices_match_portable() {
    macro_rules! normalized {
        ($B:ty, $a:expr, $before:expr, $res_size:expr, $a_base2k:expr, $res_base2k:expr) => {{
            let module = Module::<$B>::new(N as u64);
            let of = |bytes: &[u8], cols: usize, size: usize| -> VecZnx<<$B as Backend>::OwnedBuf, i64> {
                VecZnx::from_data(<$B>::from_host_bytes(bytes), N, cols, size)
            };
            let (a, res_k) = (of($a, 3, 3), $res_size * $res_base2k);
            let mut scratch = ScratchOwned::<$B>::alloc(
                module
                    .vec_znx_idft_normalize_tmp_bytes($res_size, 3)
                    .max(module.vec_znx_big_normalize_tmp_bytes()),
            );
            let mut big = module.vec_znx_big_alloc(N, 3, 3);
            module.vec_znx_big_from_small(3, &mut big.to_backend_mut(), 0, &vec_znx_backend_ref::<$B, Standard>(&a), 0);
            let mut of_big = of($before, 4, $res_size);
            module.vec_znx_big_normalize(
                3,
                &mut vec_znx_backend_mut::<$B, Standard>(&mut of_big),
                $res_base2k,
                res_k,
                0,
                1,
                &big.to_backend_ref(),
                $a_base2k,
                0,
                &mut [],
                &mut scratch.arena(),
            );
            let mut dft = module.vec_znx_dft_alloc(N, 3, 3);
            module.vec_znx_dft_apply(
                3,
                1,
                0,
                &mut dft.to_backend_mut(),
                0,
                &vec_znx_backend_ref::<$B, Standard>(&a),
                0,
            );
            let mut of_dft = of($before, 4, $res_size);
            module.vec_znx_idft_normalize(
                3,
                &mut vec_znx_backend_mut::<$B, Standard>(&mut of_dft),
                $res_base2k,
                res_k,
                0,
                1,
                &mut dft.to_backend_mut(),
                0,
                $a_base2k,
                Some((&vec_znx_backend_ref::<$B, Standard>(&a), 1..3)),
                &mut [],
                &mut scratch.arena(),
            );
            (<$B>::to_host_bytes(of_big.data()), <$B>::to_host_bytes(of_dft.data()))
        }};
    }
    let mut seed = 0x0b57_ac1e_u64;
    for (a_base2k, res_base2k, res_size) in [(100, 62, 5), (127, 64, 6), (50, 64, 3), (50, 50, 3)] {
        let (a, before) = (coefficients(N * 9, &mut seed), coefficients(N * 4 * res_size, &mut seed));
        let have = normalized!(Gpu, &a, &before, res_size, a_base2k, res_base2k);
        let want = normalized!(
            poulpy_cpu_portable::NTT4x30Portable,
            &a,
            &before,
            res_size,
            a_base2k,
            res_base2k
        );
        assert!(have == want, "radix {a_base2k} to {res_base2k}");
    }
}

/// A limb range of a DFT-domain vector is a view with a non-zero base: what
/// is written through it lands in those limbs and nowhere else.
#[test]
fn dft_limb_range_view() {
    let module = &*MODULE;
    let (n, cols, size) = (N, 2, 5);
    let mut seed = 0x5eed_5eed_5eed_5eedu64;
    let outside = vector::<Standard>(n, cols, size, &mut seed);
    let inside = vector::<Standard>(n, cols, 3, &mut seed);
    let mut dft = module.vec_znx_dft_alloc(n, cols, size);
    for col in 0..cols {
        module.vec_znx_dft_apply(
            1,
            1,
            0,
            &mut dft.to_backend_mut(),
            col,
            &vec_znx_backend_ref::<Gpu, Standard>(&outside),
            col,
        );
    }
    {
        let mut full = dft.to_backend_mut();
        let mut middle = full.with_limb_range_mut(1, 4);
        for col in 0..cols {
            module.vec_znx_dft_apply(1, 1, 0, &mut middle, col, &vec_znx_backend_ref::<Gpu, Standard>(&inside), col);
        }
    }
    let mut scratch = ScratchOwned::<Gpu>::alloc(module.vec_znx_idft_apply_tmp_bytes());
    let mut big = module.vec_znx_big_alloc(n, cols, size);
    for col in 0..cols {
        module.vec_znx_idft_apply(
            1,
            &mut big.to_backend_mut(),
            col,
            &dft.to_backend_ref(),
            col,
            &mut scratch.arena(),
        );
    }
    let got: Vec<i128> = bytemuck::pod_collect_to_vec(&Gpu::to_host_bytes(big.data()));
    let (outside, inside) = (
        download_vec_znx::<Gpu, Standard>(&outside),
        download_vec_znx::<Gpu, Standard>(&inside),
    );
    for limb in 0..size {
        for col in 0..cols {
            let want = if (1..4).contains(&limb) {
                inside.at(col, limb - 1)
            } else {
                outside.at(col, limb)
            };
            let block = (limb * cols + col) * n;
            for (i, &want) in want.iter().enumerate() {
                assert_eq!(got[block + i], want as i128, "limb {limb} col {col} coefficient {i}");
            }
        }
    }
}

/// `vec_znx_idft_normalize` through windows of its destination and
/// of its addend equals the same call on dense copies of the windows, and
/// leaves the destination untouched outside the window.
#[test]
fn idft_normalize_windows() {
    let module = &*MODULE;
    let (n, base2k) = (N / 2, 50usize);
    let mut seed = 0x0bad_cafe_0bad_cafeu64;
    // (coeff_offset, limb_offset, limb_step, limbs) inside vectors of degree `N`.
    for (coeff_offset, limb_offset, limb_step, limbs) in [(N / 4, 1, 2, 2), (0, 0, 1, 3), (N / 2, 2, 3, 2), (0, 3, usize::MAX, 1)]
    {
        let mut scratch = ScratchOwned::<Gpu>::alloc(module.vec_znx_idft_normalize_tmp_bytes(limbs, 3));
        let shape = VecZnxShape::new(N, 1, 6)
            .window_coeffs(coeff_offset, n)
            .window_limbs(limb_offset, limb_step, limbs);
        let source = vector::<Standard>(n, 1, 3, &mut seed);
        let addend = vector::<Standard>(N, 1, 6, &mut seed);
        let mut res = vector::<Standard>(N, 1, 6, &mut seed);
        let (addend_host, res_before) = (
            download_vec_znx::<Gpu, Standard>(&addend),
            download_vec_znx::<Gpu, Standard>(&res),
        );
        let dense = |host: &VecZnx<poulpy_hal::AlignedBuf, i64>| -> Vec<i64> {
            let view = VecZnx::<&[u8], i64>::from_shape(host.data().as_ref(), shape);
            (0..limbs).flat_map(|limb| view.at(0, limb).to_vec()).collect()
        };
        let addend_dense = VecZnx::from_data(Gpu::from_host_bytes(bytemuck::cast_slice(&dense(&addend_host))), n, 1, limbs);
        let mut res_dense = VecZnx::from_data(Gpu::from_host_bytes(bytemuck::cast_slice(&dense(&res_before))), n, 1, limbs);

        for (offset, with_addend) in [(0i64, true), (-7, true), (3, false)] {
            let mut dft = module.vec_znx_dft_alloc(n, 1, 3);
            let mut dft_dense = module.vec_znx_dft_alloc(n, 1, 3);
            for dft in [&mut dft, &mut dft_dense] {
                module.vec_znx_dft_apply(
                    1,
                    1,
                    0,
                    &mut dft.to_backend_mut(),
                    0,
                    &vec_znx_backend_ref::<Gpu, Standard>(&source),
                    0,
                );
            }
            {
                let addend = vec_znx_backend_ref::<Gpu, Standard>(&addend).with_shape(shape);
                module.vec_znx_idft_normalize(
                    1,
                    &mut vec_znx_backend_mut::<Gpu, Standard>(&mut res).with_shape(shape),
                    base2k,
                    limbs * base2k,
                    offset,
                    0,
                    &mut dft.to_backend_mut(),
                    0,
                    base2k,
                    with_addend.then_some((&addend, 0..1)),
                    &mut [],
                    &mut scratch.arena(),
                );
            }
            {
                let addend = vec_znx_backend_ref::<Gpu, Standard>(&addend_dense);
                module.vec_znx_idft_normalize(
                    1,
                    &mut vec_znx_backend_mut::<Gpu, Standard>(&mut res_dense),
                    base2k,
                    limbs * base2k,
                    offset,
                    0,
                    &mut dft_dense.to_backend_mut(),
                    0,
                    base2k,
                    with_addend.then_some((&addend, 0..1)),
                    &mut [],
                    &mut scratch.arena(),
                );
            }
            let res_after = download_vec_znx::<Gpu, Standard>(&res);
            let want = download_vec_znx::<Gpu, Standard>(&res_dense);
            let want: Vec<i64> = (0..limbs).flat_map(|limb| want.at(0, limb).to_vec()).collect();
            assert_eq!(dense(&res_after), want, "windowed result differs from the dense one");
            let selected: Vec<usize> = (0..limbs).map(|limb| limb_offset + limb * limb_step).collect();
            for limb in 0..6 {
                for i in 0..N {
                    if !(selected.contains(&limb) && (coeff_offset..coeff_offset + n).contains(&i)) {
                        assert_eq!(
                            res_after.at(0, limb)[i],
                            res_before.at(0, limb)[i],
                            "limb {limb} coefficient {i} changed"
                        );
                    }
                }
            }
        }
    }
}

/// A zero-limb view has no address and a single limb has no stride.
/// A second limb beyond the device index range must fail before the inverse.
#[test]
fn test_idft_normalize_witness_stride() {
    fn check<R: Ring>() {
        const STEP: usize = 1 << 26; // STEP * N is one past the largest u32.
        let module = &*MODULE;
        let bytes = module.vec_znx_idft_normalize_carry_tmp_bytes(1, 2, 1, 2);
        let mut scratch = ScratchOwned::<Gpu>::alloc(bytes);
        let mut run = |step, limbs| {
            let mut dft = transformed::<R>(module, N, 1, 2, &mut 11);
            let mut seed = 42;
            let [mut res, mut q, mut r] = std::array::from_fn(|_| vector::<R>(N, 1, 2, &mut seed));
            let before = [res.data(), q.data(), r.data(), dft.data(), &scratch.data].map(Gpu::to_host_bytes);
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                let (empty, mut work) = scratch.arena().take_vec_znx_scratch::<R>(N, STEP, 0);
                let remainder = if limbs == 0 {
                    (empty.into_inner(), STEP - 1)
                } else {
                    let shape = VecZnxShape::new(N, 1, STEP + 1).window_limbs(0, step, limbs);
                    (vec_znx_backend_mut::<Gpu, R>(&mut r).with_shape(shape), 0)
                };
                let witness = RoundingWitness::Carry(RoundingCarry {
                    quotient: (vec_znx_backend_mut::<Gpu, R>(&mut q).window_limbs(0, step, 1), 0),
                    remainder: Some(remainder),
                });
                let mut dst = vec_znx_backend_mut::<Gpu, R>(&mut res).window_limbs(0, step, 1);
                let mut a = dft.to_backend_mut();
                module.vec_znx_idft_normalize(1, &mut dst, 50, 50, 0, 0, &mut a, 0, 50, None, &mut [witness], &mut work);
            }));
            let after = [res.data(), q.data(), r.data(), dft.data(), &scratch.data].map(Gpu::to_host_bytes);
            if limbs == 2 {
                assert_eq!(
                    refusal_message(outcome.unwrap_err()),
                    "device column ends beyond the 32-bit word range"
                );
                assert_eq!(before, after);
            } else {
                outcome.unwrap();
                for i in 0..3 {
                    assert_eq!(before[i][N * 8..], after[i][N * 8..]);
                }
                if limbs == 0 {
                    assert_eq!(before[2], after[2]);
                }
            }
            after
        };
        let dense = run(1, 1);
        assert_eq!(dense[..3], run(STEP, 1)[..3]);
        assert_eq!(dense[..2], run(STEP, 0)[..2]);
        run(STEP, 2);
    }
    check::<Standard>();
    check::<ConjugateInvariant>();
}

/// The device generator is ChaCha8: its keystream of each stream matches
/// `rand_chacha`'s, block boundaries included, from the stream's first word
/// and from a word inside a block, a block's last word or a block's first.
#[test]
fn device_keystream_is_chacha8() {
    use rand_chacha::{ChaCha8Rng, rand_core::SeedableRng};
    use rand_core::Rng;
    let seed: [u8; 32] = std::array::from_fn(|i| (i * 37 + 11) as u8);
    let starts = [0u32, 1, 4097].map(|stream| (stream, 0u32)).into_iter().chain(
        [0u32, 4097]
            .into_iter()
            .flat_map(|stream| [1u32, 15, 16, 17, 1000].map(|start| (stream, start))),
    );
    for (stream, start) in starts {
        let have = crate::znx::sample::keystream::<super::Runtime>(&seed, stream, start, 40);
        let mut reference = ChaCha8Rng::from_seed(seed);
        reference.set_stream(stream as u64);
        reference.set_word_pos(start as u128);
        let want: Vec<u32> = (0..40).map(|_| reference.next_u32()).collect();
        assert_eq!(have, want, "stream {stream} from word {start}");
    }
}

/// `vec_znx_fill_uniform_source` on `module` into column `col` of a copy of
/// `before`, from a caller stream seeded with `seed`: the copy after the call
/// and the caller stream's next seed.
fn uniform_filled<B: Backend<ZnxWord = i64>>(
    module: &Module<B>,
    before: &VecZnx<&[u8], i64>,
    base2k: usize,
    k: usize,
    col: usize,
    seed: [u8; 32],
) -> (VecZnx<AlignedBuf, i64>, [u8; 32])
where
    Module<B>: VecZnxFillUniformSource<B>,
{
    let mut res = upload_vec_znx::<B, Standard>(before);
    let mut source = module.source(seed);
    module.vec_znx_fill_uniform_source(
        1,
        base2k,
        k,
        &mut vec_znx_backend_mut::<B, Standard>(&mut res),
        col,
        &mut source,
    );
    (download_vec_znx::<B, Standard>(&res), *source.new_public_seed().as_bytes())
}

/// The device mask equals the portable backend's, destination and caller
/// stream alike, on destinations of other content, at the degrees below the
/// suites': at degree 2 a generator block spans four limbs, at degree 1 eight,
/// and a column's last block is partial; at the radix ends and one between,
/// at precisions of one bit, one limb, a partial last limb and every limb, in
/// either column.
#[test]
fn device_mask_matches_portable() {
    let (cols, size) = (2, 5);
    let portable = Module::<poulpy_cpu_portable::NTT4x30Portable>::new(N as u64);
    let seed: [u8; 32] = std::array::from_fn(|i| (i * 29 + 3) as u8);
    let mut fill = 0x6d61_736b_0000_0001u64;
    for n in [1, 2] {
        for base2k in [1, 17, 62] {
            for k in [1, base2k, 3 * base2k + 1, size * base2k] {
                for col in 0..cols {
                    let bytes = coefficients(n * cols * size, &mut fill);
                    let before = VecZnx::<&[u8], i64>::from_data(&bytes[..], n, cols, size);
                    let have = uniform_filled(&*MODULE, &before, base2k, k, col, seed);
                    let want = uniform_filled(&portable, &before, base2k, k, col, seed);
                    assert!(have == want, "n={n} base2k={base2k} k={k} col={col}");
                }
            }
        }
    }
}

/// The message a refused call panicked with.
fn refusal_message(refusal: Box<dyn std::any::Any + Send>) -> String {
    refusal
        .downcast_ref::<&str>()
        .map(|message| message.to_string())
        .or_else(|| refusal.downcast_ref::<String>().cloned())
        .unwrap_or_default()
}

#[test]
fn unsupported_prng_is_refused_for_each_role() {
    use poulpy_hal::prng::{
        PRNGId::{ChaCha8, Poseidon2},
        SamplingPrngs,
    };

    let message = "the backend does not sample under Poseidon2";
    for (source, uniform, noise, secret) in [
        (Poseidon2, ChaCha8, ChaCha8, ChaCha8),
        (ChaCha8, Poseidon2, ChaCha8, ChaCha8),
        (ChaCha8, ChaCha8, Poseidon2, ChaCha8),
        (ChaCha8, ChaCha8, ChaCha8, Poseidon2),
    ] {
        let refusal = catch_unwind(|| {
            Module::<Gpu>::with_prngs(N as u64, source, SamplingPrngs { uniform, noise, secret });
        });
        assert_eq!(refusal_message(refusal.expect_err("accepted unsupported PRNG")), message);
    }
    let refusal = catch_unwind(|| {
        MODULE.source_under(Poseidon2, [0; 32]);
    });
    assert_eq!(refusal_message(refusal.expect_err("accepted unsupported source")), message);
    assert_eq!(
        MODULE.source([0; 32]).next_i64(),
        MODULE.source_under(ChaCha8, [0; 32]).next_i64()
    );
}

/// Uniform noise whose words lie past the 32-bit word addressing of a chunk
/// stream, from the narrowest such width, is refused before any write.
#[test]
fn uniform_noise_beyond_the_keystream_word_range_is_refused() {
    for bits in [(1 << 29) - 63, 1 << 29] {
        let mut res = vector::<Standard>(N, 1, 1, &mut 1);
        let before = Gpu::to_host_bytes(res.data());
        let refusal = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            MODULE.vec_znx_add_noise(
                1,
                50,
                50,
                &mut vec_znx_backend_mut::<Gpu, Standard>(&mut res),
                0,
                Noise::Uniform { bits },
                &mut MODULE.source([0; 32]),
            )
        }))
        .expect_err("vec_znx_add_noise accepted uniform noise beyond the keystream word range");
        assert_eq!(
            refusal_message(refusal),
            "uniform noise beyond the 32-bit keystream word range",
            "bits={bits}"
        );
        assert!(
            Gpu::to_host_bytes(res.data()) == before,
            "a refused noise wrote its destination: bits={bits}"
        );
    }
}

/// The capacity step changes the compiled convolution, never its result.
#[test]
fn convolution_capacity_step_keeps_the_product() {
    let (n, a_size, b_size, res_size, offset) = (N, 11, 9, 12, 3);
    let product = |step: Option<usize>| -> Vec<u8> {
        let module = Module::<Gpu>::new(n as u64);
        if let Some(step) = step {
            crate::handle(&module).set_convolution_capacity_step(step);
        }
        let mut seed = 0x51e9_0000_0000_0001u64;
        let (a, b) = (
            vector::<Standard>(n, 1, a_size, &mut seed),
            vector::<Standard>(n, 1, b_size, &mut seed),
        );
        let mut left = module.cnv_pvec_left_alloc(n, 1, a_size, PrepareHint::Reuse);
        let mut right = module.cnv_pvec_right_alloc(n, 1, b_size, PrepareHint::Reuse);
        module.cnv_pvec_left_prepare(
            &mut poulpy_hal::layouts::CnvPVecLToBackendMut::to_backend_mut(&mut left),
            &vec_znx_backend_ref::<Gpu, Standard>(&a),
            &mut ScratchOwned::<Gpu>::alloc(<Module<Gpu> as CnvOps<Gpu>>::cnv_pvec_left_prepare_tmp_bytes(
                &module, a_size, a_size,
            ))
            .arena(),
        );
        module.cnv_pvec_right_prepare(
            &mut poulpy_hal::layouts::CnvPVecRToBackendMut::to_backend_mut(&mut right),
            &vec_znx_backend_ref::<Gpu, Standard>(&b),
            &mut ScratchOwned::<Gpu>::alloc(<Module<Gpu> as CnvOps<Gpu>>::cnv_pvec_right_prepare_tmp_bytes(
                &module, b_size, b_size,
            ))
            .arena(),
        );
        let mut res = transformed(&module, n, 1, res_size, &mut seed);
        module.cnv_apply_dft(
            1,
            offset,
            &mut res.to_backend_mut(),
            0,
            &poulpy_hal::layouts::CnvPVecLToBackendRef::to_backend_ref(&left),
            0,
            &poulpy_hal::layouts::CnvPVecRToBackendRef::to_backend_ref(&right),
            0,
            0,
            1,
            &mut ScratchOwned::<Gpu>::alloc(<Module<Gpu> as CnvOps<Gpu>>::cnv_apply_dft_tmp_bytes(
                &module, offset, res_size, a_size, b_size,
            ))
            .arena(),
        );
        Gpu::to_host_bytes(res.data())
    };
    let default = product(None);
    for step in [1, 3, 16] {
        assert!(product(Some(step)) == default, "the product at capacity step {step} differs");
    }
}

#[test]
#[should_panic(expected = "the capacity step is between one limb and MAX_CAPACITY_STEP")]
fn convolution_capacity_step_rejects_zero() {
    crate::handle(&*MODULE).set_convolution_capacity_step(0);
}

#[test]
#[should_panic(expected = "the capacity step is between one limb and MAX_CAPACITY_STEP")]
fn convolution_capacity_step_rejects_above_the_maximum() {
    crate::handle(&*MODULE).set_convolution_capacity_step(crate::MAX_CAPACITY_STEP + 1);
}

/// A fresh buffer reads as zeros, and a prepared operand written whole into
/// a fresh buffer, which skips the zero fill, equals one written into a
/// buffer that was filled first. A narrower source leaves a zero tail.
#[test]
fn fresh_buffers_are_zero_and_prepare_overwrites_them() {
    let module = &*MODULE;
    let mut seed = 0x05ee_d0ff_2e54_u64;
    let mut scratch = ScratchOwned::<Gpu>::alloc(1 << 22);
    assert!(Gpu::alloc_bytes(4096).to_host().iter().all(|&byte| byte == 0));
    for a_size in [5, 3] {
        let a = vector::<Standard>(N, 2, a_size, &mut seed);
        let mut fresh = module.cnv_pvec_left_alloc(N, 2, 5, PrepareHint::Reuse);
        let mut settled = module.cnv_pvec_left_alloc(N, 2, 5, PrepareHint::Reuse);
        assert!(settled.data().to_host().iter().all(|&byte| byte == 0));
        for prepared in [&mut fresh, &mut settled] {
            module.cnv_pvec_left_prepare(
                &mut poulpy_hal::layouts::CnvPVecLToBackendMut::to_backend_mut(prepared),
                &vec_znx_backend_ref::<Gpu, Standard>(&a),
                &mut scratch.arena(),
            );
        }
        assert!(
            fresh.data() == settled.data(),
            "prepared operands differ for a source of {a_size} limbs"
        );
    }
}

/// A refused preparation into a fresh buffer leaves it owing its zero fill:
/// the refusal comes before the view that would drop the fill.
#[test]
fn refused_prepare_keeps_the_zero_fill() {
    let module = &*MODULE;
    let mut scratch = ScratchOwned::<Gpu>::alloc(1 << 16);
    let mut res = module.cnv_pvec_left_alloc(N, 2, 5, PrepareHint::Reuse);
    let a = module.vec_znx_alloc(N / 2, 2, 5);
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module.cnv_pvec_left_prepare(
            &mut poulpy_hal::layouts::CnvPVecLToBackendMut::to_backend_mut(&mut res),
            &vec_znx_backend_ref::<Gpu, Standard>(&a),
            &mut scratch.arena(),
        );
    }))
    .expect_err("cnv_pvec_left_prepare accepted a source of another degree");
    assert!(res.data().owes_fill(), "a refused preparation dropped the zero fill");
    assert!(res.data().to_host().iter().all(|&byte| byte == 0));
}

/// The giant-step sums against their reference, bit for bit, on one to three columns: over few enough baby steps for
/// the batched launch, and over more, where each step sums its terms in launches over every
/// column. The launches do not depend on the columns.
#[cfg(feature = "enable-core")]
#[test]
fn giant_steps_over_every_column_match_reference() {
    use poulpy_core::{
        layouts::{
            BsgsRotations, GLWELayout, LinearTransformation, LinearTransformationBabySteps, LinearTransformationLayout,
            LinearTransformationPrepared, LinearTransformationStrategy, galois_of_rotation,
        },
        reference::linear_transformation::GLWELinearTransformationReference,
    };
    use poulpy_hal::layouts::{CnvPVecRToBackendMut, VecZnxDftBackendMut};

    use crate::runtime::Tracer;
    let (n, base2k, size) = (1 << 10, 50, 3);
    let module = Module::<Gpu>::new(n as u64);
    let mut seed = 0x61a7_u64;
    let mut scratch = ScratchOwned::<Gpu>::alloc(1 << 22);
    for giant_step in [8usize, 16] {
        let mut launches = Vec::new();
        for cols in 1..=3usize {
            let ct = GLWELayout {
                n: (n as u32).into(),
                base2k: (base2k as u32).into(),
                k: ((size * base2k) as u32).into(),
                rank: ((cols - 1) as u32).into(),
            };
            let pt = GLWELayout {
                k: (base2k as u32).into(),
                rank: 0u32.into(),
                ..ct
            };
            let plan = LinearTransformationLayout {
                galois: (0..3 * giant_step as i64).map(galois_of_rotation).collect(),
                slots: n / 2,
                strategy: LinearTransformationStrategy::Bsgs { giant_step },
            }
            .index();
            assert_eq!(plan.baby_galois.len(), giant_step);
            let mut lhs = LinearTransformationBabySteps::<Gpu, Standard>::alloc_with(
                &module,
                &plan.baby_galois,
                BsgsRotations::PerRotation,
                &ct,
            );
            for (_, mut baby) in lhs.babies_mut() {
                let a = vector::<Standard>(n, cols, size, &mut seed);
                module.cnv_pvec_left_prepare(&mut baby, &vec_znx_backend_ref::<Gpu, Standard>(&a), &mut scratch.arena());
            }
            let mut rhs: LinearTransformationPrepared<Gpu, Standard> =
                LinearTransformation::alloc_prepared_from_index(&module, &plan, &pt);
            for diagonal in rhs.giant_steps.iter_mut().flat_map(|step| &mut step.diagonals) {
                let b = vector::<Standard>(n, 1, 1, &mut seed);
                module.cnv_pvec_right_prepare(
                    &mut diagonal.plaintext.cnv_mut().to_backend_mut(),
                    &vec_znx_backend_ref::<Gpu, Standard>(&b),
                    &mut scratch.arena(),
                );
            }
            for offset in [0usize, 1] {
                let steps = &rhs.giant_steps;
                let res_size = poulpy_core::prod_dft_size(size, 1, offset);
                let mut products = |reference: bool| {
                    let mut owned: Vec<_> = steps
                        .iter()
                        .map(|_| transformed::<Standard>(&module, n, cols, res_size, &mut seed))
                        .collect();
                    let mut prods: Vec<VecZnxDftBackendMut<'_, Gpu>> =
                        owned.iter_mut().map(|prod| prod.to_backend_mut()).collect();
                    let tracer = Tracer::start(false);
                    if reference {
                        module.glwe_accumulate_giant_steps_reference(offset, &mut prods, &lhs, steps, &mut scratch.arena());
                    } else {
                        assert!(crate::core_linear_transformation::accumulate_giant_steps(
                            &module,
                            offset,
                            &mut prods,
                            &lhs,
                            steps,
                            &mut scratch.arena(),
                        ));
                    }
                    let count = tracer.finish().0.launches.len();
                    drop(prods);
                    let words: Vec<_> = owned.iter().map(|prod| Gpu::to_host_bytes(prod.data())).collect();
                    (words, count)
                };
                let (want, _) = products(true);
                let (have, count) = products(false);
                assert!(have == want, "{giant_step} baby steps, {cols} columns, offset {offset}");
                launches.push(count);
            }
        }
        assert!(
            launches.iter().all(|&count| count == launches[0]),
            "{giant_step} baby steps: {launches:?} launches"
        );
    }
}

/// The sum of ciphertexts by prepared plaintexts of one and two limbs against its reference, each on exactly its query,
/// poisoned: from one to three columns, terms past one launch, Galois elements and offsets on both sides of a limb. By
/// plaintexts of one limb it takes the launches of one column.
#[cfg(feature = "enable-core")]
#[test]
fn mul_prepared_plain_sum_matches_reference() {
    use poulpy_core::{
        GLWEMulPreparedPlainSum,
        layouts::{GLWE, GLWEAlloc, GLWELayout, LWEInfos},
        reference::operations::GLWEMulPreparedPlainSumReference,
    };

    use poulpy_hal::layouts::{CnvPVecLToBackendMut, CnvPVecRToBackendMut};

    use crate::runtime::Tracer;
    let (n, base2k, size) = (1 << 10, 50usize, 3);
    let module = Module::<Gpu>::new(n as u64);
    let mut seed = 0x5a3_u64;
    let mut scratch = ScratchOwned::<Gpu>::alloc(1 << 22);
    let poisoned = |bytes: usize| ScratchOwned::<Gpu> {
        data: Gpu::from_host_bytes(&vec![0xA5; bytes]),
        _phantom: std::marker::PhantomData,
    };
    let galois = [1i64, 5, -1, 25, 1];
    for b_size in [1usize, 2] {
        let mut launches = Vec::new();
        for cols in 1..=3usize {
            let mut lefts = Vec::new();
            let mut rights = Vec::new();
            for _ in galois {
                let a = vector::<Standard>(n, cols, size, &mut seed);
                let mut left = module.cnv_pvec_left_alloc(n, cols, size, PrepareHint::Reuse);
                module.cnv_pvec_left_prepare(
                    &mut left.to_backend_mut(),
                    &vec_znx_backend_ref::<Gpu, Standard>(&a),
                    &mut scratch.arena(),
                );
                lefts.push(left);
                let b = vector::<Standard>(n, 1, b_size, &mut seed);
                let mut right = module.cnv_pvec_right_alloc(n, 1, b_size, PrepareHint::Reuse);
                module.cnv_pvec_right_prepare(
                    &mut right.to_backend_mut(),
                    &vec_znx_backend_ref::<Gpu, Standard>(&b),
                    &mut scratch.arena(),
                );
                rights.push(right);
            }
            let (a, b): (Vec<&_>, Vec<&_>) = (lefts.iter().collect(), rights.iter().collect());
            for (res_k, offset) in [(150usize, 0usize), (150, 50), (131, 67), (90, 100)] {
                let layout = GLWELayout {
                    n: (n as u32).into(),
                    base2k: (base2k as u32).into(),
                    k: (res_k as u32).into(),
                    rank: ((cols - 1) as u32).into(),
                };
                let (mut want, mut have): (GLWE<_, _>, GLWE<_, _>) =
                    (module.glwe_alloc_from_infos(&layout), module.glwe_alloc_from_infos(&layout));
                let radix = want.base2k();
                let bytes = GLWEMulPreparedPlainSumReference::<Gpu, Standard>::glwe_mul_prepared_plain_sum_tmp_bytes_reference(
                    &module, &want, size, b_size,
                );
                module.glwe_mul_prepared_plain_sum_reference(
                    offset,
                    &mut want,
                    &a,
                    size,
                    &b,
                    b_size,
                    &galois,
                    radix,
                    &mut poisoned(bytes).arena(),
                );
                let bytes =
                    GLWEMulPreparedPlainSum::<Gpu, Standard>::glwe_mul_prepared_plain_sum_tmp_bytes(&module, &have, size, b_size);
                let mut exact = poisoned(bytes);
                let tracer = Tracer::start(false);
                module.glwe_mul_prepared_plain_sum(offset, &mut have, &a, size, &b, b_size, &galois, radix, &mut exact.arena());
                launches.push(tracer.finish().0.launches.len());
                assert!(
                    Gpu::to_host_bytes(have.data().data()) == Gpu::to_host_bytes(want.data().data()),
                    "{cols} columns, {b_size} limbs, k {res_k}, offset {offset}"
                );
                assert!(have.is_canonical());
            }
        }
        if b_size == 1 {
            assert!(launches.iter().all(|&count| count == launches[0]), "{launches:?} launches");
        }
    }
}

/// The gadget product normalized and mapped through `X -> X^p` against its default body, each on exactly its query,
/// poisoned: at a precision that ends inside a limb and at one that does not, with and without a body, over both rings,
/// at a degree whose inverse transform starts in the product and at one below it. Over the standard ring at the first,
/// the normalization writes the image itself.
#[cfg(feature = "enable-core")]
#[test]
fn product_automorphism_matches_the_default_body() {
    use poulpy_core::{
        GGLWEPreparedFactory,
        layouts::{GGLWEAlloc, GGLWELayout, prepared::GGLWEPreparedToBackendRef},
        oep::{GGLWEProductDigitsStridedImpl, gglwe_product_idft_normalize_automorphism_derived},
        reference::keyswitching::GGLWEProductDigitsStridedReference,
    };

    use crate::runtime::{Label, Tracer};
    fn case<R: Ring>(n: usize, fused: bool)
    where
        Module<Gpu>: GGLWEPreparedFactory<Gpu, R> + VecZnxDftApply<Gpu, R> + poulpy_hal::api::VecZnxAutomorphism<Gpu, R>,
    {
        let (base2k, size, limbs) = (50usize, 4usize, 3usize);
        let module = Module::<Gpu>::new(n as u64);
        let mut seed = 0x9a7_u64 + n as u64;
        let layout = GGLWELayout {
            n: (n as u32).into(),
            base2k: (base2k as u32).into(),
            dnum: 3u32.into(),
            k_aux: (base2k as u32).into(),
            rank_in: 1u32.into(),
            rank_out: 1u32.into(),
            k_digit: (base2k as u32).into(),
            k_offset: 0u32.into(),
            stride: 1,
        };
        let mut digits = module.gglwe_alloc_from_infos::<_, R>(&layout);
        assert_eq!(digits.data().size(), size);
        let shape = digits.data().shape();
        *digits.data_mut() = MatZnx::from_data(
            Gpu::from_host_bytes(&coefficients(n * 3 * 2 * size, &mut seed)),
            n,
            shape.rows(),
            1,
            2,
            size,
        );
        let mut key = GGLWEPreparedFactory::<Gpu, R>::gglwe_prepared_alloc_from_infos(&module, &layout);
        let bytes = GGLWEPreparedFactory::<Gpu, R>::gglwe_prepare_tmp_bytes(&module, &layout);
        module.gglwe_prepare(&mut key, &digits, &mut ScratchOwned::<Gpu>::alloc(bytes).arena());
        let a = transformed::<R>(&module, n, 1, 3, &mut seed);
        let body = vector::<R>(n, 2, limbs, &mut seed);
        let body = vec_znx_backend_ref::<Gpu, R>(&body);
        for (res_k, body) in [(150usize, Some((&body, 0))), (131, Some((&body, 1))), (131, None)] {
            // The third column of a wider destination keeps its content.
            for (cols, p) in [(2, 5i64), (2, -1), (2, 2 * n as i64 - 3), (3, 5)] {
                let old = Gpu::to_host_bytes(vector::<R>(n, cols, limbs, &mut seed).data());
                let run = |derived: bool| {
                    let mut res = VecZnx::<_, i64, R>::from_data(Gpu::from_host_bytes(&old), n, cols, limbs);
                    let mut res_dft = module.vec_znx_dft_alloc::<R>(n, 2, size);
                    let bytes = <Gpu as GGLWEProductDigitsStridedImpl<R>>::gglwe_product_idft_normalize_automorphism_tmp_bytes(
                        &module, limbs, size, 3, &layout,
                    );
                    let mut scratch = ScratchOwned::<Gpu> {
                        data: Gpu::from_host_bytes(&vec![0xA5; bytes]),
                        _phantom: std::marker::PhantomData,
                    };
                    let tracer = Tracer::start(false);
                    {
                        let mut res = vec_znx_backend_mut::<Gpu, R>(&mut res);
                        let (mut res_dft, a, key) = (res_dft.to_backend_mut(), a.to_backend_ref(), key.to_backend_ref());
                        let mut arena = scratch.arena();
                        if derived {
                            gglwe_product_idft_normalize_automorphism_derived(
                                &module,
                                p,
                                &mut res,
                                base2k,
                                res_k,
                                &mut res_dft,
                                &a,
                                &key,
                                body,
                                base2k,
                                &mut arena,
                            );
                        } else {
                            <Gpu as GGLWEProductDigitsStridedImpl<R>>::gglwe_product_idft_normalize_automorphism(
                                &module,
                                p,
                                &mut res,
                                base2k,
                                res_k,
                                &mut res_dft,
                                &a,
                                &key,
                                body,
                                base2k,
                                &mut arena,
                            );
                        }
                    }
                    let launches = tracer.finish().0.launches;
                    let permutes = launches.iter().filter(|&&(label, _)| label == Label::ZnxPermute).count();
                    (Gpu::to_host_bytes(res.data()), permutes)
                };
                let ((want, one), (have, permutes)) = (run(true), run(false));
                assert!(have == want, "n {n}, k {res_k}, p {p}, {cols} columns");
                // The columns lie next to each other within a limb.
                let third = |bytes: &[u8]| -> Vec<u8> {
                    let column = n * size_of::<i64>();
                    let limbs = bytes.chunks(cols * column);
                    limbs.flat_map(|limb| limb[2 * column..].to_vec()).collect()
                };
                assert!(
                    third(&have) == third(&old),
                    "n {n}, k {res_k}, p {p}: a column past the product changed"
                );
                assert_eq!((one, permutes), (1, if fused { 0 } else { 1 }), "n {n}, k {res_k}, p {p}");
            }
        }
        // The product, its inverse transform and its normalization alone, into a wider destination.
        let old = Gpu::to_host_bytes(vector::<R>(n, 3, limbs, &mut seed).data());
        let run = |reference: bool| {
            let mut res = VecZnx::<_, i64, R>::from_data(Gpu::from_host_bytes(&old), n, 3, limbs);
            let mut res_dft = module.vec_znx_dft_alloc::<R>(n, 2, size);
            let bytes = <Gpu as GGLWEProductDigitsStridedImpl<R>>::gglwe_product_idft_normalize_tmp_bytes(
                &module, limbs, size, 3, &layout,
            );
            let mut scratch = ScratchOwned::<Gpu>::alloc(bytes);
            {
                let mut res = vec_znx_backend_mut::<Gpu, R>(&mut res);
                let (mut res_dft, a, key) = (res_dft.to_backend_mut(), a.to_backend_ref(), key.to_backend_ref());
                let (res, res_dft, mut arena) = (&mut res, &mut res_dft, scratch.arena());
                if reference {
                    module.gglwe_product_idft_normalize_reference(
                        res,
                        base2k,
                        150,
                        0,
                        res_dft,
                        &a,
                        &key,
                        1,
                        &[],
                        None,
                        base2k,
                        &mut arena,
                    );
                } else {
                    <Gpu as GGLWEProductDigitsStridedImpl<R>>::gglwe_product_idft_normalize(
                        &module,
                        res,
                        base2k,
                        150,
                        0,
                        res_dft,
                        &a,
                        &key,
                        1,
                        &[],
                        None,
                        base2k,
                        None,
                        &mut arena,
                    );
                }
            }
            Gpu::to_host_bytes(res.data())
        };
        assert!(run(true) == run(false), "n {n}: the product into a wider destination");
    }
    case::<Standard>(1 << 13, true);
    case::<Standard>(1 << 9, false);
    case::<ConjugateInvariant>(1 << 13, false);
}

/// The gadget operands of several sources against those of one source at a time, on exactly the query, poisoned: over
/// both rings, at ranks 1 and 2, for as many digits as source limbs and fewer, for one source and many, for sources that
/// follow each other in one allocation, whose launches do not depend on their number, and for sources that do not, and
/// for digits of part of a limb.
#[cfg(feature = "enable-core")]
#[test]
fn gadget_operands_of_many_sources_match_one_at_a_time() {
    use poulpy_core::{
        gadget::gglwe_gadget_dft_operand_size,
        layouts::GGLWELayout,
        oep::{GGLWEProductDigitsStridedImpl, gglwe_gadget_operands_from_dft_derived},
    };
    use poulpy_hal::{api::ScratchArenaTakeVecZnxDft, layouts::VecZnxDftBackendMut};

    use crate::runtime::Tracer;
    fn case<R: Ring>(
        module: &Module<Gpu>,
        rank: usize,
        count: usize,
        a_size: usize,
        output_size: usize,
        k_digit: u32,
        chained: bool,
    ) where
        Module<Gpu>: VecZnxDftApply<Gpu, R> + poulpy_hal::api::VecZnxGadgetDecompose<Gpu, R>,
    {
        let (n, base2k) = (module.n(), 50usize);
        let layout = GGLWELayout {
            n: (n as u32).into(),
            base2k: (base2k as u32).into(),
            dnum: 3u32.into(),
            k_aux: (base2k as u32).into(),
            rank_in: (rank as u32).into(),
            rank_out: (rank as u32).into(),
            k_digit: k_digit.into(),
            k_offset: 0u32.into(),
            stride: 1,
        };
        let size = gglwe_gadget_dft_operand_size(&layout, a_size, output_size);
        let run = |derived: bool| {
            let mut seed = 0xd1617_u64 + (rank + 7 * count + 31 * a_size) as u64;
            // Unchained sources are a limb apart.
            let stored = if chained { a_size } else { a_size + 1 };
            let bytes = coefficients(count * n * (rank + 1) * stored, &mut seed);
            let coefficients: VecZnx<_, i64, R> = VecZnx::from_data(Gpu::from_host_bytes(&bytes), n, rank + 1, count * stored);
            let mut sources = ScratchOwned::<Gpu>::alloc(count * Gpu::vec_znx_dft_bytes_of(n, rank + 1, stored));
            let mut arena = sources.arena();
            let (mut a, _) = arena.borrow().take_vec_znx_dft_slice_scratch::<R>(n, count, rank + 1, stored);
            for (i, a) in a.iter_mut().enumerate() {
                for col in 0..=rank {
                    let coefficients = vec_znx_backend_ref::<Gpu, R>(&coefficients);
                    module.vec_znx_dft_apply(1, count, i, &mut a.to_backend_mut(), col, &coefficients, col);
                }
            }
            let mut a: Vec<VecZnxDftBackendMut<'_, Gpu, R>> = a.iter_mut().map(|a| a.with_limb_range_mut(0, a_size)).collect();
            let mut operands = ScratchOwned::<Gpu>::alloc(count * Gpu::vec_znx_dft_bytes_of(n, rank, size));
            let mut arena = operands.arena();
            let (mut res, _) = arena.borrow().take_vec_znx_dft_slice_scratch::<R>(n, count, rank, size);
            let mut res: Vec<VecZnxDftBackendMut<'_, Gpu, R>> = res.iter_mut().map(|res| res.to_backend_mut()).collect();
            let bytes = <Gpu as GGLWEProductDigitsStridedImpl<R>>::gglwe_gadget_operands_from_dft_tmp_bytes(
                module,
                count,
                a_size,
                output_size,
                &layout,
            );
            let mut scratch = ScratchOwned::<Gpu> {
                data: Gpu::from_host_bytes(&vec![0xA5; bytes]),
                _phantom: std::marker::PhantomData,
            };
            let tracer = Tracer::start(false);
            if derived {
                gglwe_gadget_operands_from_dft_derived(
                    module,
                    &mut res,
                    &mut a,
                    base2k,
                    &layout,
                    output_size,
                    &mut scratch.arena(),
                );
            } else {
                <Gpu as GGLWEProductDigitsStridedImpl<R>>::gglwe_gadget_operands_from_dft(
                    module,
                    &mut res,
                    &mut a,
                    base2k,
                    &layout,
                    output_size,
                    &mut scratch.arena(),
                );
            }
            let launches = tracer.finish().0.launches.len();
            drop(res);
            (Gpu::to_host_bytes(&operands.data), launches)
        };
        let ((want, each), (have, together)) = (run(true), run(false));
        let case =
            format!("n {n}, rank {rank}, {count} sources of {a_size} limbs over {output_size}, digits of {k_digit}, {chained}");
        assert!(have == want, "{case}");
        let shared = chained && (k_digit as usize).is_multiple_of(base2k);
        assert_eq!(together * if shared { count } else { 1 }, each, "{case}");
    }
    for log_n in [9u32, 13] {
        let module = Module::<Gpu>::new(1 << log_n);
        for (rank, count, a_size, output_size) in [(1, 7, 5, 5), (1, 2, 6, 4), (1, 1, 3, 3), (2, 3, 4, 3)] {
            for (k_digit, chained) in [(50, true), (50, false), (100, true), (30, true)] {
                case::<Standard>(&module, rank, count, a_size, output_size, k_digit, chained);
                case::<ConjugateInvariant>(&module, rank, count, a_size, output_size, k_digit, chained);
            }
        }
    }
}

/// The additions of an automorphism and the relinearization against their references, on both sides of every gate:
/// degrees whose product runs the first launch of its inverse transform and one whose does not, both rings, operands
/// that need a normalization first, rank 2 and an operand at another radix. One launch then normalizes both columns.
/// The plain automorphisms permute every column at once.
#[cfg(feature = "enable-core")]
#[test]
fn accumulating_key_switches_normalize_once() {
    use poulpy_core::{
        GLWEAutomorphism, GLWEAutomorphismKeyPreparedFactory, GLWEFill, GLWETensorKeyPreparedFactory, GLWETensoring,
        layouts::{
            GGLWEToBackendMut, GLWE, GLWEAlloc, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, GLWELayout, GLWETensorAlloc,
            GLWETensorKeyAlloc, GLWETensorKeyLayout, LWEInfos, SetGaloisElement,
            prepared::GLWEAutomorphismKeyPreparedToBackendRef,
        },
        reference::automorphism::GLWEAutomorphismReference,
    };

    use crate::runtime::{Label, Tracer};
    fn case<R: Ring>(n: usize, rank: usize, a_base2k: usize, k_digit: usize, canonical: bool)
    where
        Module<Gpu>: GLWEAutomorphism<Gpu, R>
            + GLWEAutomorphismReference<Gpu, R>
            + GLWEAutomorphismKeyPreparedFactory<Gpu, R>
            + GLWEFill<Gpu, R>
            + GLWETensoring<Gpu, R>
            + GLWETensoringReference<Gpu, R>
            + GLWETensorKeyPreparedFactory<Gpu, R>,
    {
        let module = Module::<Gpu>::new(n as u64);
        let mut source = module.source([9u8; 32]);
        let mut seed = 0x5eed_u64 + (n + 7 * rank + 31 * k_digit) as u64;
        let base2k = 50;
        let glwe = |base2k: usize, k: usize| GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };
        let (a_infos, res_infos) = (glwe(a_base2k, 149), glwe(base2k, 143));
        let poisoned = |bytes: usize| ScratchOwned::<Gpu> {
            data: Gpu::from_host_bytes(&vec![0xA5; bytes]),
            _phantom: std::marker::PhantomData,
        };
        let state = |res: &GLWE<_, i64, R>| {
            (
                Gpu::to_host_bytes(DataView::data(res.data())),
                res.is_canonical(),
                res.noise(),
            )
        };
        let what = format!("n {n}, rank {rank}, radix {a_base2k}, digits of {k_digit}, canonical {canonical}");
        let head = crate::hal_impl::product_runs_inverse_head::<super::Runtime>(n, rank + 1);
        let mapped = head && R::CYCLOTOMIC_ORDER_FACTOR == 2;
        // The launches of `body` under `labels`.
        let traced_as = |labels: &[Label], body: &mut dyn FnMut()| {
            let tracer = Tracer::start(false);
            body();
            let launches = tracer.finish().0.launches;
            launches.iter().filter(|(label, _)| labels.contains(label)).count()
        };
        // The launches of `body` that round the key switch, and whether one maps it on its own.
        let traced = |body: &mut dyn FnMut()| {
            let tracer = Tracer::start(false);
            body();
            let launches = tracer.finish().0.launches;
            let count = |labels: [Label; 2]| launches.iter().filter(|(label, _)| labels.contains(label)).count();
            (
                count([Label::NormalizeResidues, Label::NormalizeBig]),
                count([Label::ZnxPermute, Label::BigPermute]) > 0,
            )
        };
        let dnum = 150usize.div_ceil(k_digit);
        for p in [-1i64, 5, 2 * n as i64 - 3] {
            let layout = GLWEAutomorphismKeyLayout {
                n: n.into(),
                base2k: base2k.into(),
                dnum: dnum.into(),
                k_digit: k_digit.into(),
                k_aux: k_digit.into(),
                rank: rank.into(),
            };
            let mut key = module.glwe_automorphism_key_alloc_from_infos::<_, R>(&layout);
            key.set_p(p);
            fill_key::<R>(&mut GGLWEToBackendMut::<Gpu, R>::to_backend_mut(&mut key), &mut seed);
            let mut prepared = module.glwe_automorphism_key_prepared_alloc_from_infos(&layout);
            let mut scratch = poisoned(module.glwe_automorphism_key_prepare_tmp_bytes(&layout));
            module.glwe_automorphism_key_prepare(&mut prepared, &key, &mut scratch.arena());
            let prepared = prepared.to_backend_ref();

            let mut a = module.glwe_alloc_from_infos::<_, R>(&a_infos);
            module.glwe_fill_from_source(&mut a, &mut source);
            a.set_canonical(canonical);
            let mut res = [(); 2].map(|_| module.glwe_alloc_from_infos::<_, R>(&res_infos));
            let mut scratch = poisoned(module.glwe_automorphism_tmp_bytes(&res_infos, &a_infos, &layout));
            let [want, have] = &mut res;
            module.glwe_automorphism_add_reference(want, &a, &prepared, &mut scratch.arena());
            let mut scratch = poisoned(module.glwe_automorphism_tmp_bytes(&res_infos, &a_infos, &layout));
            let rounded = traced(&mut || module.glwe_automorphism_add(have, &a, &prepared, &mut scratch.arena()));
            assert!(state(want) == state(have), "add: {what}, p {p}");
            assert_eq!(rounded, (1, !mapped), "add: {what}, p {p}");

            let mut res = [(); 2].map(|_| {
                let mut res = module.glwe_alloc_from_infos::<_, R>(&a_infos);
                module.glwe_fill_from_source(&mut res, &mut module.source([3u8; 32]));
                res.set_canonical(canonical);
                res
            });
            let [want, have] = &mut res;
            let mut scratch = poisoned(module.glwe_automorphism_tmp_bytes(&a_infos, &a_infos, &layout));
            module.glwe_automorphism_add_assign_reference(want, &prepared, &mut scratch.arena());
            let mut scratch = poisoned(module.glwe_automorphism_tmp_bytes(&a_infos, &a_infos, &layout));
            let rounded = traced(&mut || module.glwe_automorphism_add_assign(have, &prepared, &mut scratch.arena()));
            assert!(state(want) == state(have), "add_assign: {what}, p {p}");
            assert_eq!(rounded, (1, !mapped), "add_assign: {what}, p {p}");

            // Out of place, then in place: one launch into a temporary and one back.
            let permutes = [Label::ZnxPermute, Label::ZnxMove];
            let mut res = [(); 2].map(|_| module.glwe_alloc_from_infos::<_, R>(&a_infos));
            let [want, have] = &mut res;
            let mut scratch = poisoned(module.glwe_automorphism_tmp_bytes(&a_infos, &a_infos, &layout));
            module.glwe_automorphism_reference(want, &a, &prepared, &mut scratch.arena());
            let mut scratch = poisoned(module.glwe_automorphism_tmp_bytes(&a_infos, &a_infos, &layout));
            let permuted = traced_as(&permutes, &mut || {
                module.glwe_automorphism(have, &a, &prepared, &mut scratch.arena())
            });
            assert!(state(want) == state(have), "automorphism: {what}, p {p}");
            assert_eq!(permuted, 2, "automorphism: {what}, p {p}");
            let mut scratch = poisoned(module.glwe_automorphism_tmp_bytes(&a_infos, &a_infos, &layout));
            module.glwe_automorphism_assign_reference(want, &prepared, &mut scratch.arena());
            let mut scratch = poisoned(module.glwe_automorphism_tmp_bytes(&a_infos, &a_infos, &layout));
            let permuted = traced_as(&permutes, &mut || {
                module.glwe_automorphism_assign(have, &prepared, &mut scratch.arena())
            });
            assert!(state(want) == state(have), "automorphism_assign: {what}, p {p}");
            assert_eq!(permuted, 2, "automorphism_assign: {what}, p {p}");
        }

        let layout = GLWETensorKeyLayout {
            n: n.into(),
            base2k: base2k.into(),
            dnum: dnum.into(),
            k_digit: k_digit.into(),
            k_aux: k_digit.into(),
            rank: rank.into(),
        };
        let mut key = module.glwe_tensor_key_alloc_from_infos::<_, R>(&layout);
        fill_key::<R>(&mut GGLWEToBackendMut::<Gpu, R>::to_backend_mut(&mut key), &mut seed);
        let mut prepared = module.glwe_tensor_key_prepared_alloc_from_infos(&layout);
        let mut scratch = poisoned(module.glwe_tensor_key_prepare_tmp_bytes(&layout));
        module.glwe_tensor_key_prepare(&mut prepared, &key, &mut scratch.arena());
        let mut a = module.glwe_tensor_alloc_from_infos::<_, R>(&a_infos);
        module.glwe_fill_from_source(&mut a, &mut source);
        let mut res = [(); 2].map(|_| module.glwe_alloc_from_infos::<_, R>(&res_infos));
        let [want, have] = &mut res;
        let mut scratch = poisoned(module.glwe_tensor_relinearize_tmp_bytes(&res_infos, &a_infos, &layout));
        module.glwe_tensor_relinearize_reference(want, &a, &prepared, &mut scratch.arena());
        let mut scratch = poisoned(module.glwe_tensor_relinearize_tmp_bytes(&res_infos, &a_infos, &layout));
        let rounded = traced(&mut || module.glwe_tensor_relinearize(have, &a, &prepared, &mut scratch.arena()));
        assert!(state(want) == state(have), "relinearize: {what}");
        assert_eq!(rounded, (1, false), "relinearize: {what}");
    }
    for k_digit in [50, 100, 30] {
        for canonical in [true, false] {
            case::<Standard>(1 << 13, 1, 50, k_digit, canonical);
            case::<ConjugateInvariant>(1 << 13, 1, 50, k_digit, canonical);
        }
        case::<Standard>(1 << 9, 1, 50, k_digit, true);
        case::<Standard>(1 << 13, 2, 50, k_digit, true);
        case::<Standard>(1 << 13, 1, 45, k_digit, true);
    }
}

/// An accumulating automorphism refuses an even power before it changes the ciphertext it adds to, where its launches
/// are fused and where the reference runs.
#[cfg(feature = "enable-core")]
#[test]
fn accumulating_automorphism_refuses_an_even_power() {
    use poulpy_core::{
        GLWEAutomorphism, GLWEAutomorphismKeyPreparedFactory, GLWEFill,
        layouts::{
            GLWEAlloc, GLWEAutomorphismKeyLayout, GLWELayout, SetGaloisElement, prepared::GLWEAutomorphismKeyPreparedToBackendRef,
        },
    };
    for n in [1usize << 9, 1 << 13] {
        let module = Module::<Gpu>::new(n as u64);
        let infos = GLWELayout {
            n: n.into(),
            base2k: 50usize.into(),
            k: 149usize.into(),
            rank: 1usize.into(),
        };
        let layout = GLWEAutomorphismKeyLayout {
            n: n.into(),
            base2k: 50usize.into(),
            dnum: 3usize.into(),
            k_digit: 50usize.into(),
            k_aux: 50usize.into(),
            rank: 1usize.into(),
        };
        let mut key = module.glwe_automorphism_key_prepared_alloc_from_infos::<_>(&layout);
        key.set_p(2);
        let key = key.to_backend_ref();
        let mut res = module.glwe_alloc_from_infos::<_, Standard>(&infos);
        module.glwe_fill_from_source(&mut res, &mut module.source([3u8; 32]));
        res.set_canonical(false);
        let before = Gpu::to_host_bytes(DataView::data(res.data()));
        let mut scratch = ScratchOwned::<Gpu>::alloc(GLWEAutomorphism::<Gpu, Standard>::glwe_automorphism_tmp_bytes(
            &module, &infos, &infos, &layout,
        ));
        let refusal = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            module.glwe_automorphism_add_assign(&mut res, &key, &mut scratch.arena())
        }))
        .expect_err("an even power is refused");
        assert_eq!(refusal.downcast_ref::<&str>().copied(), Some("p must be odd"), "n {n}");
        assert!(!res.is_canonical(), "n {n}: the flag changed");
        assert!(
            Gpu::to_host_bytes(DataView::data(res.data())) == before,
            "n {n}: the digits changed"
        );
    }
}

/// Random digits in every row of `key`.
#[cfg(feature = "enable-core")]
fn fill_key<R: Ring>(key: &mut poulpy_core::layouts::GGLWEBackendMut<'_, Gpu, R>, seed: &mut u64) {
    let shape = key.data().shape();
    let count = shape.n() * shape.rows() * shape.cols_in() * shape.cols_out() * shape.size();
    poulpy_hal::layouts::CopyFromHost::copy_from_host(
        poulpy_hal::layouts::DataViewMut::data_mut(key.data_mut()),
        &coefficients(count, seed),
    );
}

/// The batched giant steps of a linear transformation (`cnv.scale_many` on
/// the diagonals `dft.gather` lays side by side), which the parity suite's
/// powers-of-two transformations reach: the suite compares every result with
/// portable's, and the trace shows the batched launches ran.
#[cfg(feature = "enable-core")]
#[test]
fn linear_transformation_parity_takes_the_batched_giant_steps() {
    use poulpy_core::test_suite::parity::{ParityShapes, test_linear_transformation_powers_of_two_parity};
    use poulpy_hal::test_suite::TestParams;

    use crate::runtime::{Label, Tracer};
    let params = TestParams {
        size: 1 << 8,
        base2k: 52,
        n: 1 << 8,
    };
    let comparison = Module::<poulpy_cpu_portable::NTT4x30Portable>::new(params.n as u64);
    let tested = Module::<Gpu>::new(params.n as u64);
    let tracer = Tracer::start(false);
    test_linear_transformation_powers_of_two_parity::<_, _, Standard>(&params, &ParityShapes::default(), &comparison, &tested);
    let (trace, _) = tracer.finish();
    for label in [Label::DftGather, Label::CnvScaleMany] {
        assert!(
            trace.launches.iter().any(|&(launched, _)| launched == label),
            "the parity suite did not launch {}",
            label.name()
        );
    }
}

/// The sum by constants of degree 1 and of degree 2 against its reference, each on exactly its query, poisoned, into
/// flag-clear destinations holding other bits: one to four terms summed inside the launch that normalizes them, every
/// other constant shifted by a sub-limb amount first, a fifth term left to the reference; the override's result equals
/// the reference's in data, flag and noise, and one byte below its query is refused with the destination unchanged.
/// Constants of both degrees in one sum, and of degree 2 over the conjugate-invariant ring, are left to the reference.
#[cfg(feature = "enable-core")]
#[test]
fn const_mul_plain_sum_matches_reference() {
    use poulpy_core::{
        GLWEFill, GLWEMulPlain,
        layouts::{GLWE, GLWEAlloc, GLWELayout, GLWEPlaintextAlloc, GLWEPlaintextLayout, LWEInfos, glwe_mul_plain_sum_layouts},
        reference::operations::GLWEMulPlainReference,
    };
    let module = &*MODULE;
    let poisoned = |bytes: usize| ScratchOwned::<Gpu> {
        data: Gpu::from_host_bytes(&vec![0xA5; bytes]),
        _phantom: std::marker::PhantomData,
    };
    let mut source = module.source([7u8; 32]);
    let base2k = 50;
    let layout = |k: usize| GLWELayout {
        n: N.into(),
        base2k: base2k.into(),
        k: k.into(),
        rank: 1usize.into(),
    };
    let b_layout = |b_n: usize| GLWEPlaintextLayout {
        n: b_n.into(),
        base2k: base2k.into(),
        k: (3 * base2k).into(),
    };
    for (b_n, count) in [1, 2].into_iter().flat_map(|b_n| (1..=5usize).map(move |count| (b_n, count))) {
        let b_layout = b_layout(b_n);
        let mut operands = Vec::new();
        let mut constants = Vec::new();
        for _ in 0..count {
            let mut a = module.glwe_alloc_from_infos::<_, Standard>(&layout(6 * base2k));
            module.glwe_fill_from_source(&mut a, &mut source);
            operands.push(a);
            let mut b = module.glwe_plaintext_alloc_from_infos::<_, Standard>(&b_layout);
            module.glwe_fill_from_source(&mut b, &mut source);
            constants.push(b);
        }
        let (a, b): (Vec<_>, Vec<_>) = (operands.iter().collect(), constants.iter().collect());
        let offsets: Vec<usize> = (0..count).map(|t| (t % 3 + 1) * base2k - (t % 2) * 13).collect();
        for res_k in [5 * base2k, 5 * base2k - 7] {
            let fresh = |source: &mut poulpy_hal::source::Source| {
                let mut res = module.glwe_alloc_from_infos::<_, Standard>(&layout(res_k));
                module.glwe_fill_from_source(&mut res, source);
                res.set_canonical(false);
                res
            };
            let (mut want, mut have) = (fresh(&mut source), fresh(&mut source));
            let reference_bytes = GLWEMulPlainReference::<Gpu, Standard>::glwe_mul_plain_sum_tmp_bytes_reference(
                module,
                &want,
                &layout(6 * base2k),
                &b_layout,
            );
            let mut scratch = poisoned(reference_bytes);
            module.glwe_mul_plain_sum_reference(&mut want, &a, &b, &offsets, &mut scratch.arena().split_at(reference_bytes).0);
            let bytes =
                GLWEMulPlain::<Gpu, Standard>::glwe_mul_plain_sum_tmp_bytes(module, &have, &layout(6 * base2k), &b_layout);
            let state = |res: &GLWE<_, i64, Standard>| {
                (
                    Gpu::to_host_bytes(DataView::data(res.data())),
                    res.is_canonical(),
                    res.noise(),
                )
            };
            let before = state(&have);
            let refusal = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut scratch = poisoned(bytes - 1);
                module.glwe_mul_plain_sum(&mut have, &a, &b, &offsets, &mut scratch.arena().split_at(bytes - 1).0);
            }))
            .err()
            .unwrap_or_else(|| panic!("one byte below the query was accepted: degree={b_n} terms={count} res_k={res_k}"));
            assert_eq!(
                refusal.downcast_ref::<&str>().copied(),
                Some("glwe_mul_plain_sum: scratch below its query"),
                "degree={b_n} terms={count} res_k={res_k}"
            );
            assert!(
                state(&have) == before,
                "a refused sum wrote its destination: degree={b_n} terms={count} res_k={res_k}"
            );
            let mut scratch = poisoned(bytes);
            module.glwe_mul_plain_sum(&mut have, &a, &b, &offsets, &mut scratch.arena().split_at(bytes).0);
            assert!(
                state(&want) == state(&have),
                "sum by constants differs from its reference: degree={b_n} terms={count} res_k={res_k}"
            );
            // The fused path itself takes up to four terms, on the scratch of its constants.
            let (.., acc_size) = glwe_mul_plain_sum_layouts::<Gpu, _, _, _, Standard>(&have, &a, &b, &offsets);
            let fused_bytes = crate::core_impl::const_mul_plain_sum_tmp_bytes(module, b_n, b_layout.size());
            let mut scratch = poisoned(fused_bytes);
            let fused = crate::core_impl::const_mul_plain_sum(
                module,
                &mut have,
                &a,
                &vec![0; count],
                &b,
                &offsets,
                acc_size,
                &mut scratch.arena().split_at(fused_bytes).0,
            );
            assert_eq!(fused, count <= 4, "the kernel takes up to four terms");
        }
    }
    // Whether the kernel takes one term per constant, of these degrees, over a ring: metadata alone decides.
    macro_rules! fused {
        ($ring:ty, $degrees:expr) => {{
            let layout = layout(5 * base2k);
            let operands: Vec<_> = $degrees
                .iter()
                .map(|_| module.glwe_alloc_from_infos::<_, $ring>(&layout))
                .collect();
            let constants: Vec<_> = $degrees
                .iter()
                .map(|&b_n: &usize| module.glwe_plaintext_alloc_from_infos::<_, $ring>(&b_layout(b_n)))
                .collect();
            let (a, b): (Vec<_>, Vec<_>) = (operands.iter().collect(), constants.iter().collect());
            let offsets = vec![base2k; a.len()];
            let mut res = module.glwe_alloc_from_infos::<_, $ring>(&layout);
            let (.., acc_size) = glwe_mul_plain_sum_layouts::<Gpu, _, _, _, $ring>(&res, &a, &b, &offsets);
            let mut scratch = ScratchOwned::<Gpu>::alloc(1 << 16);
            crate::core_impl::const_mul_plain_sum(
                module,
                &mut res,
                &a,
                &vec![0; a.len()],
                &b,
                &offsets,
                acc_size,
                &mut scratch.arena(),
            )
        }};
    }
    assert!(fused!(Standard, [2, 2]) && fused!(ConjugateInvariant, [1, 1]));
    assert!(!fused!(Standard, [1, 2]), "the kernel takes constants of one degree");
    assert!(!fused!(Standard, [4]), "the kernel takes constants of degree 1 or 2");
    assert!(
        !fused!(ConjugateInvariant, [2]),
        "a constant of degree 2 rotates over the standard ring only"
    );
}

/// The product by a sparse polynomial takes one launch whatever its columns, terms, rotations and offset, on canonical
/// operands, after those that normalize a flag-clear ciphertext, and equals its derived body, at ranks 1 and 2 and at
/// offsets the normalization takes with either sign.
#[cfg(feature = "enable-core")]
#[test]
fn mul_monomial_sum_takes_one_launch() {
    use poulpy_core::{
        GLWEFill, GLWEMulMonomialSum,
        layouts::{GLWEAlloc, GLWELayout, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWEToBackendMut},
        oep::{glwe_mul_monomial_sum_derived, glwe_mul_monomial_sum_tmp_bytes_derived},
    };

    use crate::runtime::{Label, Tracer};
    let module = &*MODULE;
    let mut source = module.source([9u8; 32]);
    let base2k = 50;
    for rank in [1usize, 2] {
        let layout = |k: usize| GLWELayout {
            n: N.into(),
            base2k: base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };
        let b_layout = GLWEPlaintextLayout {
            n: 1usize.into(),
            base2k: base2k.into(),
            k: (2 * base2k).into(),
        };
        let mut a = module.glwe_alloc_from_infos::<_, Standard>(&layout(4 * base2k));
        module.glwe_fill_from_source(&mut a, &mut source);
        let constants: Vec<_> = (0..4)
            .map(|_| {
                let mut b = module.glwe_plaintext_alloc_from_infos::<_, Standard>(&b_layout);
                module.glwe_fill_from_source(&mut b, &mut source);
                b
            })
            .collect();
        let res_k = 5 * base2k - 7;
        for (count, cnv_offset, canonical, res_k) in [
            (1, base2k, true, res_k),
            (3, 0, true, res_k),
            (3, 0, false, res_k),
            (4, base2k - 13, true, res_k),
            (4, 2 * base2k + 1, false, res_k),
            (3, 0, true, 0),
        ] {
            let b: Vec<_> = constants[..count].iter().collect();
            let exponents = &[0, N - 1, N + 5, 2 * N - 1][..count];
            GLWEToBackendMut::<Gpu>::set_canonical(&mut a, canonical);
            let mut want = module.glwe_alloc_from_infos::<_, Standard>(&layout(res_k));
            let mut have = module.glwe_alloc_from_infos::<_, Standard>(&layout(res_k));
            let bytes = glwe_mul_monomial_sum_tmp_bytes_derived::<Gpu, _, _, _>(module, &want, &a, &b_layout, count);
            let mut scratch = ScratchOwned::<Gpu>::alloc(bytes);
            glwe_mul_monomial_sum_derived::<Gpu, _, _, _>(module, cnv_offset, &mut want, &a, exponents, &b, &mut scratch.arena());
            let bytes = module.glwe_mul_monomial_sum_tmp_bytes(&have, &a, &b_layout, count);
            let mut scratch = ScratchOwned::<Gpu>::alloc(bytes);
            let tracer = Tracer::start(false);
            module.glwe_mul_monomial_sum(cnv_offset, &mut have, &a, exponents, &b, &mut scratch.arena());
            let (trace, _) = tracer.finish();
            let context = format!("rank={rank} terms={count} cnv_offset={cnv_offset} canonical={canonical}");
            assert!(want == have, "{context}");
            // The derived body takes a result without limbs.
            if res_k == 0 {
                continue;
            }
            let of = |wanted: Label| trace.launches.iter().filter(|&&(label, _)| label == wanted).count();
            assert_eq!(of(Label::NormalizeProducts), 1, "{context}");
            // Nothing beside the normalization of a flag-clear ciphertext.
            assert_eq!(of(Label::NormalizeLimbs) != 0, !canonical, "{context}");
            assert_eq!(trace.launches.len(), 1 + of(Label::NormalizeLimbs), "{context}");
        }
    }
}

/// A GLWE of `limbs` allocated limbs, `k` bits of them live, holding random digits.
#[cfg(feature = "enable-core")]
fn random_glwe<R: Ring>(
    module: &Module<Gpu>,
    shape: (usize, usize),
    limbs: usize,
    k: usize,
    seed: &mut u64,
) -> BackendGLWE<Gpu, R> {
    use poulpy_core::layouts::{GLWEAlloc, GLWELayout, SetK};
    use poulpy_hal::layouts::CopyFromHost;

    let (n, rank) = shape;
    let mut glwe = module.glwe_alloc_from_infos::<_, R>(&GLWELayout {
        n: n.into(),
        base2k: GLWE_BASE2K.into(),
        k: (limbs * GLWE_BASE2K).into(),
        rank: rank.into(),
    });
    let bytes = coefficients(n * (rank + 1) * limbs, seed);
    glwe.data_mut().data_mut().copy_from_host(&bytes);
    glwe.set_k(k.into());
    GLWEToBackendMut::<Gpu, R>::set_canonical(&mut glwe, false);
    glwe
}

#[cfg(feature = "enable-core")]
const GLWE_BASE2K: usize = 50;

/// An operation on a destination with a scratch.
#[cfg(feature = "enable-core")]
type GlweOperation<'a, R> = &'a mut dyn FnMut(&mut BackendGLWE<Gpu, R>, &mut poulpy_hal::layouts::ScratchArena<'_, Gpu>);

/// The launches `body` takes.
fn launches_of(body: impl FnOnce()) -> usize {
    let tracer = crate::runtime::Tracer::start(false);
    body();
    tracer.finish().0.launches.len()
}

/// The draws of secrets, encryption, decryption, key switches, external products and products of ciphertexts take the same
/// launches at ranks 1, 2 and 3, on both rings. The tensor products start at rank 2: those of rank 1 are fused further.
#[cfg(feature = "enable-core")]
#[test]
fn keyed_operations_launch_once_for_every_column() {
    use poulpy_core::{
        GGSWPreparedFactory, GLWEAutomorphism, GLWEAutomorphismKeyPreparedFactory, GLWEDecrypt, GLWEEncryptPk, GLWEEncryptSk,
        GLWEExternalProduct, GLWEFill, GLWEKeyswitch, GLWEMulPlain, GLWEPublicKeyGenerate, GLWEPublicKeyPreparedFactory,
        GLWESecretPreparedFactory, GLWESecretSampling, GLWESecretTensorFromGLWESecret, GLWESecretTensorPreparedFactory,
        GLWESwitchingKeyPreparedFactory, GLWETensorDecrypt, GLWETensorKeyPreparedFactory, GLWETensoring,
        layouts::{
            GGLWEToBackendMut, GGSWAlloc, GGSWAtViewMut, GGSWLayout, GLWEAlloc, GLWEAutomorphismKeyAlloc,
            GLWEAutomorphismKeyLayout, GLWELayout, GLWEPlaintextAlloc, GLWEPublicKeyAlloc, GLWESecretAlloc,
            GLWESecretTensorAlloc, GLWESwitchingKeyAlloc, GLWESwitchingKeyLayout, GLWETensorAlloc, GLWETensorKeyAlloc,
            GLWETensorKeyLayout, SetGaloisElement,
            prepared::{GGLWEPreparedToBackendRef, GGSWPreparedToBackendRef, GLWEAutomorphismKeyPreparedToBackendRef},
        },
    };

    // A macro and not a generic function, which would have to name the bounds of every operation.
    macro_rules! case {
        ($ring:ty, $module:expr, $rank:expr, $seed:expr) => {{
            let (module, rank, seed): (&Module<Gpu>, usize, &mut u64) = ($module, $rank, $seed);
            let (n, base2k, k_digit, dnum) = (module.n(), 50usize, 50usize, 3usize);
            let layout = GLWELayout {
                n: n.into(),
                base2k: base2k.into(),
                k: 147usize.into(),
                rank: rank.into(),
            };
            let plain = GLWELayout {
                rank: 0usize.into(),
                ..layout
            };
            let mut source = module.source([21; 32]);
            let (mut xe, mut xa) = (module.source([22; 32]), module.source([23; 32]));
            // Larger than every query below, which the parity suites check.
            let mut scratch = ScratchOwned::<Gpu>::alloc(64 << 20);
            let mut counts: Vec<(&str, usize)> = Vec::new();
            let mut count = |what: &'static str, body: &mut dyn FnMut()| counts.push((what, launches_of(body)));

            let mut sk = module.glwe_secret_alloc::<$ring>(rank.into());
            count("fill a secret of fixed weight", &mut || {
                module.glwe_secret_fill_ternary_hw(&mut sk, n / 2, &mut source)
            });
            count("fill a secret of blocks", &mut || {
                module.glwe_secret_fill_binary_block(&mut sk, 8, &mut source)
            });
            count("fill a secret by probability", &mut || {
                module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source)
            });
            let mut sk_prepared = module.glwe_secret_prepared_alloc(rank.into());
            count("prepare a secret", &mut || module.glwe_secret_prepare(&mut sk_prepared, &sk));
            let mut sk_tensor = module.glwe_secret_tensor_alloc::<$ring>(rank.into());
            count("tensor a secret", &mut || {
                module.glwe_secret_tensor_from_glwe_secret(&mut sk_tensor, &sk, &mut scratch.arena())
            });
            let mut sk_tensor_prepared = module.glwe_secret_tensor_prepared_alloc(rank.into());
            count("prepare a tensored secret", &mut || {
                module.glwe_secret_tensor_prepare(&mut sk_tensor_prepared, &sk_tensor)
            });

            let mut pt = module.glwe_plaintext_alloc_from_infos::<_, $ring>(&plain);
            module.glwe_fill_from_source(&mut pt, &mut source);
            let mut a = module.glwe_alloc_from_infos::<_, $ring>(&layout);
            count("encrypt", &mut || {
                module.glwe_encrypt_sk(&mut a, &pt, &sk_prepared, &mut xe, &mut xa, &mut scratch.arena())
            });
            let mut decrypted = module.glwe_plaintext_alloc_from_infos::<_, $ring>(&plain);
            count("decrypt", &mut || {
                module.glwe_decrypt(&a, &mut decrypted, &sk_prepared, &mut scratch.arena())
            });
            let mut pk = module.glwe_public_key_alloc_from_infos::<_, $ring>(&layout);
            module.glwe_public_key_generate(&mut pk, &sk_prepared, &mut xe, &mut xa, &mut scratch.arena());
            let mut pk_prepared = module.glwe_public_key_prepared_alloc_from_infos(&layout);
            module.glwe_public_key_prepare(&mut pk_prepared, &pk, &mut scratch.arena());
            let mut res = module.glwe_alloc_from_infos::<_, $ring>(&layout);
            count("encrypt under a public key", &mut || {
                module.glwe_encrypt_pk(&mut res, &pt, &pk_prepared, &mut xa, &mut xe, &mut scratch.arena())
            });

            let key_layout = GLWESwitchingKeyLayout {
                n: n.into(),
                base2k: base2k.into(),
                dnum: dnum.into(),
                k_digit: k_digit.into(),
                k_aux: k_digit.into(),
                rank_in: rank.into(),
                rank_out: rank.into(),
                k_offset: 0usize.into(),
            };
            let mut key = module.glwe_switching_key_alloc_from_infos::<_, $ring>(&key_layout);
            fill_key::<$ring>(&mut GGLWEToBackendMut::<Gpu, $ring>::to_backend_mut(&mut key), seed);
            let mut prepared = module.glwe_switching_key_prepared_alloc_from_infos(&key_layout);
            module.glwe_switching_key_prepare(&mut prepared, &key, &mut scratch.arena());
            count("switch keys", &mut || {
                module.glwe_keyswitch(&mut res, &a, &prepared.to_backend_ref(), &mut scratch.arena())
            });

            let key_layout = GLWEAutomorphismKeyLayout {
                n: n.into(),
                base2k: base2k.into(),
                dnum: dnum.into(),
                k_digit: k_digit.into(),
                k_aux: k_digit.into(),
                rank: rank.into(),
            };
            let mut key = module.glwe_automorphism_key_alloc_from_infos::<_, $ring>(&key_layout);
            key.set_p(5);
            fill_key::<$ring>(&mut GGLWEToBackendMut::<Gpu, $ring>::to_backend_mut(&mut key), seed);
            let mut prepared = module.glwe_automorphism_key_prepared_alloc_from_infos(&key_layout);
            module.glwe_automorphism_key_prepare(&mut prepared, &key, &mut scratch.arena());
            count("automorphism", &mut || {
                module.glwe_automorphism(
                    &mut res,
                    &a,
                    &GLWEAutomorphismKeyPreparedToBackendRef::to_backend_ref(&prepared),
                    &mut scratch.arena(),
                )
            });
            count("automorphism_add", &mut || {
                module.glwe_automorphism_add(
                    &mut res,
                    &a,
                    &GLWEAutomorphismKeyPreparedToBackendRef::to_backend_ref(&prepared),
                    &mut scratch.arena(),
                )
            });

            let key_layout = GGSWLayout {
                n: n.into(),
                base2k: base2k.into(),
                dnum: dnum.into(),
                k_digit: k_digit.into(),
                k_aux: k_digit.into(),
                rank: rank.into(),
            };
            let mut key = module.ggsw_alloc_from_infos::<_, $ring>(&key_layout);
            for row in 0..dnum {
                for col in 0..rank + 1 {
                    module.glwe_fill_from_source(&mut key.at_view_mut(row, col), &mut source);
                }
            }
            let mut prepared = module.ggsw_prepared_alloc_from_infos(&key_layout);
            module.ggsw_prepare(&mut prepared, &key, &mut scratch.arena());
            count("external product", &mut || {
                module.glwe_external_product(&mut res, &a, &prepared.to_backend_ref(), &mut scratch.arena())
            });

            count("multiply by a plaintext", &mut || {
                module.glwe_mul_plain(0, &mut res, &a, &pt, &mut scratch.arena())
            });

            if rank > 1 {
                let mut tensor = module.glwe_tensor_alloc_from_infos::<_, $ring>(&layout);
                count("tensor product", &mut || {
                    module.glwe_tensor_apply(0, &mut tensor, &a, &a, &mut scratch.arena())
                });
                count("tensor square", &mut || {
                    module.glwe_tensor_square_apply(0, &mut tensor, &a, &mut scratch.arena())
                });
                count("decrypt a tensor", &mut || {
                    module.glwe_tensor_decrypt(
                        &tensor,
                        &mut decrypted,
                        &sk_prepared,
                        &sk_tensor_prepared,
                        &mut scratch.arena(),
                    )
                });
                let key_layout = GLWETensorKeyLayout {
                    n: n.into(),
                    base2k: base2k.into(),
                    dnum: dnum.into(),
                    k_digit: k_digit.into(),
                    k_aux: k_digit.into(),
                    rank: rank.into(),
                };
                let mut key = module.glwe_tensor_key_alloc_from_infos::<_, $ring>(&key_layout);
                fill_key::<$ring>(&mut GGLWEToBackendMut::<Gpu, $ring>::to_backend_mut(&mut key), seed);
                let mut prepared = module.glwe_tensor_key_prepared_alloc_from_infos(&key_layout);
                module.glwe_tensor_key_prepare(&mut prepared, &key, &mut scratch.arena());
                count("relinearize", &mut || {
                    module.glwe_tensor_relinearize(&mut res, &tensor, &prepared, &mut scratch.arena())
                });
            }
            counts
        }};
    }

    let mut seed = 0x0ddba11_u64;
    for log_n in [6, 13] {
        let module = Module::<Gpu>::new(1 << log_n);
        for conjugate_invariant in [false, true] {
            let counts = [1, 2, 3].map(|rank| {
                if conjugate_invariant {
                    case!(ConjugateInvariant, &module, rank, &mut seed)
                } else {
                    case!(Standard, &module, rank, &mut seed)
                }
            });
            let what = format!("degree 2^{log_n}, conjugate-invariant {conjugate_invariant}");
            let (one, two, three) = (&counts[0], &counts[1], &counts[2]);
            for (i, (name, launches)) in three.iter().enumerate() {
                assert!(
                    two[i].1 == *launches,
                    "{name}: {} launches at rank 2, {launches} at rank 3, {what}",
                    two[i].1
                );
                if let Some((_, first)) = one.get(i) {
                    // From some degree on, a product of two output columns also runs the head of its inverse transform.
                    assert!(
                        if log_n == 6 { first == launches } else { first <= launches },
                        "{name}: {first} launches at rank 1, {launches} at rank 3, {what}"
                    );
                }
            }
        }
    }
}

/// Takes the carry or the sum of every rounding of a product step into one buffer, asking for them in one call or one by one.
#[cfg(feature = "enable-core")]
struct Taker {
    buffer: ScratchOwned<Gpu>,
    /// Limbs of a sum, or of a quotient and of a remainder.
    sizes: (usize, Option<usize>),
    together: bool,
}

#[cfg(feature = "enable-core")]
impl Taker {
    fn new(n: usize, cols: usize, sizes: (usize, Option<usize>), together: bool) -> Self {
        let bytes = cols * (16 * n * (sizes.0 + sizes.1.unwrap_or(0)) + 2 * Gpu::SCRATCH_ALIGN);
        Self {
            buffer: ScratchOwned {
                data: Gpu::from_host_bytes(&vec![0xA5; bytes]),
                _phantom: std::marker::PhantomData,
            },
            sizes,
            together,
        }
    }
}

#[cfg(feature = "enable-core")]
impl<R: Ring> poulpy_core::oep::GGLWEProductRoundings<Gpu, R> for Taker {
    fn round(
        &mut self,
        res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Gpu, R>,
        cols: usize,
        round: &mut poulpy_core::oep::GGLWEProductRound<'_, Gpu, R>,
    ) {
        let n = res.n();
        let mut arena = self.buffer.arena();
        let mut witnesses = Vec::new();
        for _ in 0..cols {
            let (first, second) = self.sizes;
            let Some(second) = second else {
                let (region, rest) = arena.take_region(Gpu::vec_znx_big_bytes_of(n, 1, first));
                arena = rest;
                let sum = poulpy_hal::layouts::VecZnxBig::from_data(region, n, 1, first);
                witnesses.push(RoundingWitness::Sum(sum, 0));
                continue;
            };
            let (quotient, rest) = arena.take_region(Gpu::vec_znx_bytes_of(n, 1, first));
            let (remainder, rest) = rest.take_region(Gpu::vec_znx_bytes_of(n, 1, second));
            arena = rest;
            witnesses.push(RoundingWitness::Carry(RoundingCarry {
                quotient: (VecZnx::from_data(quotient, n, 1, first), 0),
                remainder: Some((VecZnx::from_data(remainder, n, 1, second), 0)),
            }));
        }
        if self.together {
            round(res, 0..cols, &mut witnesses, None);
        } else {
            for (col, witness) in witnesses.iter_mut().enumerate() {
                round(res, col..col + 1, std::slice::from_mut(witness), None);
            }
        }
    }
}

/// A product step takes the launches of the plain one when it hands over the carries or the sums of all its roundings, at
/// ranks 1, 2 and 3, below and above the degree where it runs the head of its inverse transform, and hands over what it does
/// for one column at a time.
#[cfg(feature = "enable-core")]
#[test]
fn product_witnesses_take_no_launch_of_their_own() {
    use poulpy_core::{
        GLWESwitchingKeyPreparedFactory,
        layouts::{GGLWEToBackendMut, GLWESwitchingKeyAlloc, GLWESwitchingKeyLayout, prepared::GGLWEPreparedToBackendRef},
        oep::{GGLWEProductDigitsStridedImpl, GGLWEProductRoundings},
    };

    macro_rules! case {
        ($ring:ty, $module:expr, $rank:expr, $seed:expr) => {{
            let (module, rank, seed): (&Module<Gpu>, usize, &mut u64) = ($module, $rank, $seed);
            let (n, base2k, size, k) = (module.n(), 50usize, 4usize, 147usize);
            let layout = GLWESwitchingKeyLayout {
                n: n.into(),
                base2k: base2k.into(),
                dnum: 3usize.into(),
                k_digit: base2k.into(),
                k_aux: base2k.into(),
                rank_in: rank.into(),
                rank_out: rank.into(),
                k_offset: 0usize.into(),
            };
            let mut scratch = ScratchOwned::<Gpu>::alloc(64 << 20);
            let mut key = module.glwe_switching_key_alloc_from_infos::<_, $ring>(&layout);
            fill_key::<$ring>(&mut GGLWEToBackendMut::<Gpu, $ring>::to_backend_mut(&mut key), seed);
            let mut prepared = module.glwe_switching_key_prepared_alloc_from_infos(&layout);
            module.glwe_switching_key_prepare(&mut prepared, &key, &mut scratch.arena());
            let a = transformed::<$ring>(module, n, rank, 3, seed);
            let body = vector::<$ring>(n, 1, 3, seed);
            let mut run = |witness: Option<&mut dyn GGLWEProductRoundings<Gpu, $ring>>| {
                let mut res = vector::<$ring>(n, rank + 1, 3, &mut 7);
                let mut res_dft = module.vec_znx_dft_alloc::<$ring>(n, rank + 1, size);
                let launches = launches_of(|| {
                    <Gpu as GGLWEProductDigitsStridedImpl<$ring>>::gglwe_product_idft_normalize(
                        module,
                        &mut vec_znx_backend_mut::<Gpu, $ring>(&mut res),
                        base2k,
                        k,
                        0,
                        &mut res_dft.to_backend_mut(),
                        &a.to_backend_ref(),
                        &prepared.to_backend_ref(),
                        1,
                        &[],
                        Some((&vec_znx_backend_ref::<Gpu, $ring>(&body), 0)),
                        base2k,
                        witness,
                        &mut scratch.arena(),
                    )
                });
                (Gpu::to_host_bytes(res.data()), launches)
            };
            let (want, launches) = run(None);
            for sizes in [(size, None), (1, Some(rounding_remainder_size(k, 0, size, base2k)))] {
                let [together, apart] = [true, false].map(|together| {
                    let mut taker = Taker::new(n, rank + 1, sizes, together);
                    let (have, launches) = run(Some(&mut taker));
                    (have, Gpu::to_host_bytes(&taker.buffer.data), launches)
                });
                let what = format!("degree {n}, rank {rank}, witnesses of {sizes:?} limbs");
                assert!(together.0 == want && apart.0 == want, "another result with a witness: {what}");
                assert!(
                    together.1 == apart.1,
                    "witnesses of all columns differ from those of each: {what}"
                );
                assert_eq!(together.2, launches, "launches with a witness, and without: {what}");
            }
        }};
    }

    let mut seed = 0x0ddba11_u64;
    for log_n in [6, 13, 14] {
        let module = Module::<Gpu>::new(1 << log_n);
        for rank in [1, 2, 3] {
            case!(Standard, &module, rank, &mut seed);
            case!(ConjugateInvariant, &module, rank, &mut seed);
        }
    }
}

/// The columns of a tensor product are normalized in the launches of one column, whatever they hand over.
#[test]
fn tensor_columns_launch_once() {
    use poulpy_hal::api::ScratchArenaTakeVecZnxDft;

    let (n, base2k, size) = (1usize << 13, 50usize, 4usize);
    let module = Module::<Gpu>::new(n as u64);
    let mut seed = 0x0ddba11_u64;
    let a = vector::<Standard>(n, 3, size, &mut seed);
    let a = vec_znx_backend_ref::<Gpu, Standard>(&a);
    let mut scratch = ScratchOwned::<Gpu>::alloc(64 << 20);
    let mut held = ScratchOwned::<Gpu>::alloc(64 << 20);
    let mut launches = |cols: usize, sizes: Option<(usize, bool)>| {
        let count = cols * (cols + 1) / 2;
        let mut res = vector::<Standard>(n, count, 3, &mut 7);
        let (mut diag, rest) = scratch.arena().take_vec_znx_dft_scratch::<Standard>(n, cols, size);
        let (mut cross, mut rest) = rest.take_vec_znx_dft_scratch::<Standard>(n, count - cols, size);
        module.vec_znx_dft_apply(cols, 1, 0, &mut diag, 0, &a, 0);
        module.vec_znx_dft_apply(count - cols, 1, 0, &mut cross, 0, &a, 0);
        let mut witnesses = Vec::new();
        let mut arena = held.arena();
        if let Some((limbs, sum)) = sizes {
            for _ in 0..count {
                let bytes = match sum {
                    true => Gpu::vec_znx_big_bytes_of(n, 1, limbs),
                    false => Gpu::vec_znx_bytes_of(n, 1, limbs),
                };
                let (region, tail) = arena.take_region(bytes);
                arena = tail;
                witnesses.push(match sum {
                    true => RoundingWitness::Sum(poulpy_hal::layouts::VecZnxBig::from_data(region, n, 1, limbs), 0),
                    false => RoundingWitness::Carry(RoundingCarry {
                        quotient: (VecZnx::from_data(region, n, 1, limbs), 0),
                        remainder: None,
                    }),
                });
            }
        }
        launches_of(|| {
            module.vec_znx_idft_normalize_pairs(
                cols,
                &mut vec_znx_backend_mut::<Gpu, Standard>(&mut res),
                base2k,
                3 * base2k,
                0,
                0,
                &mut diag,
                0,
                &mut cross,
                0,
                base2k,
                &mut witnesses,
                &mut rest,
            )
        })
    };
    let one = launches(1, None);
    for cols in 1..=3 {
        for handed in [None, Some((size, true)), Some((1, false))] {
            assert_eq!(launches(cols, handed), one, "{cols} columns handing over {handed:?}");
        }
    }
}

/// Columns read backwards, and columns copied to evenly spaced vectors of their own, take the launches of one column.
#[test]
fn reordered_and_separated_columns_launch_once() {
    let (n, size) = (1 << 13, 3);
    let module = Module::<Gpu>::new(n as u64);
    let mut seed = 0x0ddba11_u64;
    let a = vector::<Standard>(n, 3, size, &mut seed);
    let a = vec_znx_backend_ref::<Gpu, Standard>(&a);
    let traced = |body: &mut dyn FnMut()| {
        let tracer = crate::runtime::Tracer::start(false);
        body();
        tracer.finish().0.launches.len()
    };
    let mut dft = module.vec_znx_dft_alloc::<Standard>(n, 3, size);
    let mut ordered = |order: &[usize]| {
        traced(&mut || module.vec_znx_dft_apply_columns_ordered(1, 0, &mut dft.to_backend_mut(), 0, &a, 0, order))
    };
    let one = ordered(&[0]);
    assert_eq!(ordered(&[1, 0]), one);
    assert_eq!(ordered(&[2, 1, 0]), one);

    let bytes = Gpu::vec_znx_bytes_of(n, 1, size);
    let mut buffer = ScratchOwned::<Gpu>::alloc(3 * bytes);
    let mut rest = buffer.arena();
    let mut res = Vec::new();
    for _ in 0..3 {
        let (region, tail) = rest.take_region(bytes);
        rest = tail;
        res.push(VecZnx::from_data(region, n, 1, size));
    }
    assert_eq!(traced(&mut || module.vec_znx_copy_columns_to(&mut res, &a, 0)), 1);
}

/// Every operation on GLWE ciphertexts that reads no key takes the launches of one column at every rank, on operands of
/// different widths, wide allocations, plaintexts and ciphertexts without a limb. The `poulpy-core` parity suite
/// compares the results.
#[cfg(feature = "enable-core")]
#[test]
fn glwe_operations_launch_once_for_every_column() {
    fn both_rings<R: Ring>(rank: usize, res_k: usize, a: (usize, usize), seed: &mut u64)
    where
        Module<Gpu>: GLWEAdd<Gpu, R>
            + GLWESub<Gpu, R>
            + GLWENegate<Gpu, R>
            + GLWEZero<Gpu, R>
            + GLWECopy<Gpu, R>
            + GLWEShift<Gpu, R>
            + GLWENormalize<Gpu, R>,
    {
        let module = &*MODULE;
        let mut res = random_glwe::<R>(module, (N, rank), 5, res_k, seed);
        // Nothing is accumulated from an operand without a limb.
        let joins = (a.0 != 0) as usize;
        let a = random_glwe::<R>(module, (N, rank), a.0, a.1, seed);
        let b = random_glwe::<R>(module, (N, rank), 4, 200, seed);
        let plaintext = random_glwe::<R>(module, (N, 0), 2, 100, seed);
        let mut owned = ScratchOwned::<Gpu>::alloc(
            GLWEShift::<Gpu, R>::glwe_shift_tmp_bytes(module, 5).max(GLWENormalize::<Gpu, R>::glwe_normalize_tmp_bytes(module)),
        );
        // The columns both operands have, then the others.
        let mixed = if rank == 0 { 1 } else { 2 };
        let mut check = |what: &str, want: usize, op: GlweOperation<'_, R>| {
            let launches = launches_of(|| op(&mut res, &mut owned.arena()));
            assert_eq!(launches, want, "{what}: rank {rank}, res_k {res_k}");
        };
        check("add", 1, &mut |res, _| module.glwe_add_into(res, &a, &b));
        check("add a plaintext", mixed, &mut |res, _| {
            module.glwe_add_into(res, &a, &plaintext)
        });
        check("add to a plaintext", mixed, &mut |res, _| {
            module.glwe_add_into(res, &plaintext, &a)
        });
        check("add_assign", joins, &mut |res, _| module.glwe_add_assign(res, &a));
        check("add_assign a plaintext", 1, &mut |res, _| {
            module.glwe_add_assign(res, &plaintext)
        });
        check("sub", 1, &mut |res, _| module.glwe_sub(res, &a, &b));
        check("sub a plaintext", mixed, &mut |res, _| module.glwe_sub(res, &a, &plaintext));
        check("sub from a plaintext", mixed, &mut |res, _| {
            module.glwe_sub(res, &plaintext, &a)
        });
        check("sub_assign", joins, &mut |res, _| module.glwe_sub_assign(res, &a));
        // A negation, then an addition.
        check("sub_negate_assign", 1 + joins, &mut |res, _| {
            module.glwe_sub_negate_assign(res, &a)
        });
        check("negate", 1, &mut |res, _| module.glwe_negate(res, &a));
        check("negate_assign", 1, &mut |res, _| module.glwe_negate_assign(res));
        check("zero", 1, &mut |res, _| module.glwe_zero(res));
        check("copy", 1, &mut |res, s| module.glwe_copy(res, &a, s));
        check("copy a plaintext", mixed, &mut |res, s| module.glwe_copy(res, &plaintext, s));
        check("normalize", 1, &mut |res, s| module.glwe_normalize(res, &a, s));
        check("normalize_assign", 1, &mut |res, s| module.glwe_normalize_assign(res, s));
        for k in [0, 1, GLWE_BASE2K - 1, GLWE_BASE2K, 2 * GLWE_BASE2K + 3, 1000] {
            check("lsh", 1, &mut |res, s| module.glwe_lsh(res, &a, k, s));
            check("lsh_add", joins, &mut |res, s| module.glwe_lsh_add(res, &a, k, s));
            check("lsh_sub", joins, &mut |res, s| module.glwe_lsh_sub(res, &a, k, s));
            check("lsh_add a plaintext", 1, &mut |res, s| {
                module.glwe_lsh_add(res, &plaintext, k, s)
            });
            check("rsh_assign", 1, &mut |res, s| module.glwe_rsh_assign(k, res, s));
            // Whole digits move in a launch of their own, and a shift past every limb has nothing to normalize.
            let want = if (GLWE_BASE2K..5 * GLWE_BASE2K).contains(&k) { 2 } else { 1 };
            check("lsh_assign", want, &mut |res, s| module.glwe_lsh_assign(res, k, s));
        }
    }

    let module = &*MODULE;
    let mut seed = 0x11ea_u64;
    for rank in [0, 1, 2] {
        for (res_k, a) in [(250, (3, 150)), (243, (5, 247)), (150, (7, 301)), (143, (0, 0))] {
            both_rings::<Standard>(rank, res_k, a, &mut seed);
            both_rings::<ConjugateInvariant>(rank, res_k, a, &mut seed);
        }

        // The ring operations of the standard ring, and the maps to and from the other.
        let mut res = random_glwe::<Standard>(module, (N, rank), 5, 243, &mut seed);
        let a = random_glwe::<Standard>(module, (N, rank), 3, 150, &mut seed);
        let plaintext = random_glwe::<Standard>(module, (N, 0), 3, 150, &mut seed);
        let half = random_glwe::<Standard>(module, (N / 2, rank), 3, 150, &mut seed);
        let mut real = random_glwe::<ConjugateInvariant>(module, (N / 2, rank), 3, 150, &mut seed);
        let mut owned = ScratchOwned::<Gpu>::alloc(module.glwe_ci_trace_tmp_bytes(&real, &a));
        let mut check = |what: &str, want: usize, op: GlweOperation<'_, Standard>| {
            let launches = launches_of(|| op(&mut res, &mut owned.arena()));
            assert_eq!(launches, want, "{what}: rank {rank}");
        };
        check("rotate", 1, &mut |res, _| module.glwe_rotate(3, res, &a));
        check("rotate a plaintext", if rank == 0 { 1 } else { 2 }, &mut |res, _| {
            module.glwe_rotate(3, res, &plaintext)
        });
        // The rotated columns go through a temporary.
        check("rotate_assign", 2, &mut |res, s| module.glwe_rotate_assign(3, res, s));
        check("mul_xp_minus_one", 2, &mut |res, _| module.glwe_mul_xp_minus_one(3, res, &a));
        check("mul_xp_minus_one_assign", 2, &mut |res, s| {
            module.glwe_mul_xp_minus_one_assign(3, res, s)
        });
        check("ci_embed", 1, &mut |res, _| module.glwe_ci_embed(res, &real));
        check("switch_degree", 1, &mut |res, _| module.glwe_switch_degree(res, &half));
        // A trace, then its normalization.
        check("ci_trace", 2, &mut |_, s| module.glwe_ci_trace(&mut real, &a, s));
    }
}

/// An entry of a gadget ciphertext is copied in one launch, whatever its output rank.
#[cfg(feature = "enable-core")]
#[test]
fn gadget_copies_launch_once_per_entry() {
    use poulpy_core::{
        GGLWECopy, GGSWCopy,
        layouts::{GGLWEAlloc, GGLWELayout, GGSWAlloc, GGSWLayout},
    };
    let module = &*MODULE;
    for (rank, base2k) in [(1usize, 50usize), (2, 50), (2, 49)] {
        let ggsw = |base2k: usize, dnum: usize| GGSWLayout {
            n: N.into(),
            base2k: base2k.into(),
            dnum: dnum.into(),
            k_digit: 50usize.into(),
            k_aux: 51usize.into(),
            rank: rank.into(),
        };
        let gglwe = |base2k: usize, dnum: usize| GGLWELayout {
            n: N.into(),
            base2k: base2k.into(),
            dnum: dnum.into(),
            k_digit: 50usize.into(),
            k_offset: 0usize.into(),
            k_aux: 51usize.into(),
            rank_in: 1usize.into(),
            rank_out: rank.into(),
            stride: 1,
        };
        let mut owned = ScratchOwned::<Gpu>::alloc(0);
        let a = module.ggsw_alloc_from_infos::<_, Standard>(&ggsw(50, 3));
        let mut res = module.ggsw_alloc_from_infos::<_, Standard>(&ggsw(base2k, 2));
        let launches = launches_of(|| module.ggsw_copy(&mut res, &a, &mut owned.arena()));
        assert_eq!(launches, 2 * (rank + 1), "ggsw_copy: rank {rank}, radix {base2k}");
        let a = module.gglwe_alloc_from_infos::<_, Standard>(&gglwe(50, 3));
        let mut res = module.gglwe_alloc_from_infos::<_, Standard>(&gglwe(base2k, 2));
        let launches = launches_of(|| module.gglwe_copy(&mut res, &a, &mut owned.arena()));
        assert_eq!(launches, 2, "gglwe_copy: rank {rank}, radix {base2k}");
    }
}

/// The steps that walk or move limbs, on columns that take two launches, against portable: the walk resumes where it
/// stopped, in place too.
#[cfg(feature = "enable-core")]
#[test]
fn glwe_operations_resume_across_launches() {
    use poulpy_core::{api::TransferInto, layouts::GLWEAlloc};
    type Portable = poulpy_cpu_portable::NTT4x30Portable;

    let limbs = (1 << 17) + 5;
    let (portable, module) = (Module::<Portable>::new(8), Module::<Gpu>::new(8));
    let mut seed = 0x10_u64;
    let source = random_glwe::<Standard>(&module, (8, 1), limbs, limbs * GLWE_BASE2K - 7, &mut seed);
    let host = |glwe: &BackendGLWE<Gpu>| {
        let mut host = portable.glwe_alloc_from_infos::<_, Standard>(glwe);
        glwe.transfer_into(&mut host);
        host
    };
    let mut scratch = ScratchOwned::<Portable>::alloc(GLWEShift::<Portable>::glwe_shift_tmp_bytes(&portable, limbs));
    let scratch_bytes =
        GLWEShift::<Gpu>::glwe_shift_tmp_bytes(&module, limbs).max(GLWENormalize::<Gpu>::glwe_normalize_tmp_bytes(&module));
    macro_rules! check {
        ($launches:expr, |$m:ident, $res:ident, $a:ident, $s:ident| $op:expr) => {{
            let mut res = random_glwe::<Standard>(&module, (8, 1), limbs, limbs * GLWE_BASE2K - 7, &mut seed);
            let (mut want, source_host) = (host(&res), host(&source));
            {
                let ($m, $res, $a, $s) = (&portable, &mut want, &source_host, &mut scratch.arena());
                $op;
            }
            let mut owned = ScratchOwned::<Gpu>::alloc(scratch_bytes);
            let launches = launches_of(|| {
                let ($m, $res, $a, $s) = (&module, &mut res, &source, &mut owned.arena());
                $op;
            });
            assert!(want == host(&res), "{}", stringify!($op));
            assert_eq!(launches, $launches, "{}", stringify!($op));
        }};
    }
    check!(2, |m, res, a, s| m.glwe_lsh(res, a, 13, s));
    check!(2, |m, res, a, s| m.glwe_lsh_add(res, a, 13, s));
    check!(2, |m, res, a, s| m.glwe_lsh_sub(res, a, 13, s));
    check!(2, |m, res, _a, s| m.glwe_rsh_assign(13, res, s));
    check!(2, |m, res, _a, s| m.glwe_lsh_assign(res, 13, s));
    check!(4, |m, res, _a, s| m.glwe_lsh_assign(res, 3 * GLWE_BASE2K + 13, s));
    check!(2, |m, res, _a, s| m.glwe_normalize_assign(res, s));
}

/// The products of two to four sources against one key in one launch equal one launch per
/// source, bit for bit, at the full degree the fused inverse launch needs, at the widest
/// CoeffsToSlots shape and at shapes whose last limbs lose digits: the product with the first
/// inverse launch of the baby-step doubling, and the product added, rotated and stored or
/// accumulated of the giant-step tree.
#[test]
fn many_source_products_match_one_launch_each_at_full_degree() {
    use poulpy_hal::api::ScratchArenaTakeVecZnxDft;
    let n = 1 << 16;
    let module = Module::<Gpu>::new(n as u64);
    // (a_size, dsize, rows, key_size, res_size, product_limbs): the widest CoeffsToSlots shape, a
    // result as wide as the key, whose last limbs lose digits, and one that loses them from its third
    // limb on, which the walk takes in its checked copy alone.
    for (a_size, dsize, rows, key_size, res_size, product_limbs) in
        [(27, 4, 7, 33, 29, 3), (24, 8, 3, 26, 26, 3), (12, 6, 2, 6, 6, 0)]
    {
        let mut seed = 0x0dd5_0dd5_u64 ^ ((a_size * 131 + dsize * 17 + res_size) as u64);
        let matrix = MatZnx::from_data(
            Gpu::from_host_bytes(&coefficients(n * rows * 2 * key_size, &mut seed)),
            n,
            rows,
            1,
            2,
            key_size,
        );
        let mut pmat = module.vmp_pmat_alloc(n, rows, 1, 2, key_size, PrepareHint::Reuse);
        let mut scratch = ScratchOwned::<Gpu>::alloc(1 << 24);
        module.vmp_pmat_prepare(
            &mut pmat.to_backend_mut(),
            &poulpy_hal::layouts::MatZnxToBackendRef::<Gpu>::to_backend_ref(&matrix),
            &mut scratch.arena(),
        );
        // Both sides read through a copy, the scratch views as the owned vectors.
        let host = |module: &Module<Gpu>, view: &poulpy_hal::layouts::VecZnxDftBackendRef<'_, Gpu>, cols: usize| {
            let mut owned = module.vec_znx_dft_alloc(n, cols, view.size());
            for col in 0..cols {
                module.vec_znx_dft_copy(1, 1, 0, &mut owned.to_backend_mut(), col, view, col);
            }
            DataView::data(&owned).to_host()
        };
        let plan = crate::ntt4x30::Substitution::new(n, 5, false);
        for m in [2usize, 3, 4] {
            let sources: Vec<_> = (0..m).map(|_| transformed(&module, n, 1, a_size, &mut seed)).collect();
            let bodies: Vec<_> = (0..m).map(|_| transformed(&module, n, 2, res_size, &mut seed)).collect();
            let starts: Vec<_> = (0..m).map(|_| transformed(&module, n, 2, res_size, &mut seed)).collect();
            let mut arena_owned = ScratchOwned::<Gpu>::alloc(m * n * 16 * (a_size + 4 * res_size) + (1 << 20));
            let arena = arena_owned.arena();
            let (mut a, arena) = arena.take_vec_znx_dft_slice_scratch(n, m, 1, a_size);
            let (mut res, arena) = arena.take_vec_znx_dft_slice_scratch(n, m, 2, res_size);
            let (mut add, _) = arena.take_vec_znx_dft_slice_scratch(n, m, 2, res_size);
            for i in 0..m {
                module.vec_znx_dft_copy(1, 1, 0, &mut a[i].to_backend_mut(), 0, &sources[i].to_backend_ref(), 0);
                for col in 0..2 {
                    module.vec_znx_dft_copy(1, 1, 0, &mut add[i].to_backend_mut(), col, &bodies[i].to_backend_ref(), col);
                }
            }
            let a_refs: Vec<_> = a.iter().map(|a| a.to_backend_ref()).collect();

            // The product with the first inverse launch.
            {
                let mut res_mut: Vec<_> = res.iter_mut().map(|res| res.to_backend_mut()).collect();
                assert!(crate::hal_impl::gglwe_products_digits_strided_inverse(
                    &module,
                    &mut res_mut,
                    &a_refs,
                    dsize,
                    product_limbs,
                    &pmat.to_backend_ref(),
                ));
            }
            for i in 0..m {
                let mut want = module.vec_znx_dft_alloc(n, 2, res_size);
                assert!(crate::hal_impl::gglwe_product_digits_strided_inverse(
                    &module,
                    &mut want.to_backend_mut(),
                    &sources[i].to_backend_ref(),
                    dsize,
                    product_limbs,
                    &pmat.to_backend_ref(),
                    [None, None],
                ));
                assert!(
                    host(&module, &res[i].to_backend_ref(), 2) == host(&module, &want.to_backend_ref(), 2),
                    "product with the inverse launch, source {i} of {m}, dsize {dsize}, {res_size} limbs"
                );
            }

            // The product added, rotated and stored or accumulated.
            for accumulate in [true, false] {
                for i in 0..m {
                    for col in 0..2 {
                        module.vec_znx_dft_copy(1, 1, 0, &mut res[i].to_backend_mut(), col, &starts[i].to_backend_ref(), col);
                    }
                }
                {
                    let add_refs: Vec<_> = add.iter().map(|add| add.to_backend_ref()).collect();
                    let add_refs: Vec<_> = add_refs.iter().collect();
                    let mut res_mut: Vec<_> = res.iter_mut().map(|res| res.to_backend_mut()).collect();
                    assert!(crate::hal_impl::gglwe_products_fused(
                        &mut res_mut,
                        res_size,
                        &a_refs,
                        dsize,
                        product_limbs,
                        &pmat.to_backend_ref(),
                        Some(&add_refs),
                        Some(&plan),
                        accumulate,
                    ));
                }
                for i in 0..m {
                    let mut want = module.vec_znx_dft_alloc(n, 2, res_size);
                    for col in 0..2 {
                        module.vec_znx_dft_copy(1, 1, 0, &mut want.to_backend_mut(), col, &starts[i].to_backend_ref(), col);
                    }
                    crate::hal_impl::gglwe_product_fused(
                        &mut want.to_backend_mut(),
                        res_size,
                        &sources[i].to_backend_ref(),
                        dsize,
                        product_limbs,
                        &pmat.to_backend_ref(),
                        [Some((&bodies[i].to_backend_ref(), 0)), None],
                        Some(&plan),
                        accumulate,
                    );
                    assert!(
                        host(&module, &res[i].to_backend_ref(), 2) == host(&module, &want.to_backend_ref(), 2),
                        "product added, rotated, accumulate={accumulate}, source {i} of {m}, dsize {dsize}, {res_size} limbs"
                    );
                }
            }
        }
    }
}

/// The smallest transform done by two launches: the embedded load of a right prepare runs on strided columns.
#[test]
fn right_prepare_embeds_across_two_launches() {
    let n = 1 << 13;
    let module = Module::<Gpu>::new(n as u64);
    let params = TestParams { size: n, n, base2k: 12 };
    test_convolution_embed_right_prepare::<_, Standard>(&params, &module);
    test_convolution_embed_right_prepare::<_, ConjugateInvariant>(&params, &module);
}

/// The right prepare refuses an input degree that does not embed with the shared message of `poulpy-hal`, before
/// it writes its destination.
#[test]
fn test_cnv_pvec_right_prepare_refuses_non_embedding_degree() {
    let module = &*MODULE;
    let mut seed = 11;
    let mut res = module.cnv_pvec_right_alloc(N, 1, 2, PrepareHint::Reuse);
    module.cnv_pvec_right_prepare(
        &mut poulpy_hal::layouts::CnvPVecRToBackendMut::to_backend_mut(&mut res),
        &vec_znx_backend_ref::<Gpu, Standard>(&vector::<Standard>(N, 1, 2, &mut seed)),
        &mut ScratchOwned::<Gpu>::alloc(<Module<Gpu> as CnvOps<Gpu>>::cnv_pvec_right_prepare_tmp_bytes(module, 2, 2)).arena(),
    );
    let before = Gpu::to_host_bytes(res.data());
    for a_n in [2 * N, 3 * N / 4] {
        let a = vector::<Standard>(a_n, 1, 2, &mut seed);
        let refusal = catch_unwind(AssertUnwindSafe(|| {
            module.cnv_pvec_right_prepare(
                &mut poulpy_hal::layouts::CnvPVecRToBackendMut::to_backend_mut(&mut res),
                &vec_znx_backend_ref::<Gpu, Standard>(&a),
                &mut ScratchOwned::<Gpu>::alloc(<Module<Gpu> as CnvOps<Gpu>>::cnv_pvec_right_prepare_tmp_bytes(module, 2, 2))
                    .arena(),
            )
        }))
        .expect_err("cnv_pvec_right_prepare accepted a degree that does not embed");
        assert_eq!(
            (a_n, refusal_message(refusal).as_str()),
            (a_n, "operand degree does not embed into the result degree")
        );
        assert!(
            Gpu::to_host_bytes(res.data()) == before,
            "a refused right prepare wrote its destination"
        );
    }
}

/// An empty result still refuses an operand column out of range, with storage and no limbs or with no storage.
#[test]
fn empty_results_refuse_operand_columns_out_of_range() {
    let module = &*MODULE;
    let mut seed = 7;
    let a = vector::<Standard>(N, 2, 2, &mut seed);
    let a = vec_znx_backend_ref::<Gpu, Standard>(&a);
    let a_big = module.vec_znx_big_alloc(N, 2, 2);
    let a_dft = transformed::<Standard>(module, N, 2, 2, &mut seed);
    let empty = VecZnxShape::new(N, 2, 0);
    let refuses = |op: &str, run: &mut dyn FnMut()| {
        assert!(
            catch_unwind(AssertUnwindSafe(run)).is_err(),
            "{op} accepted column 2 of 2 into an empty result"
        );
    };
    for storage in [2, 0] {
        let mut res = vector::<Standard>(N, 2, storage, &mut seed).with_shape(empty);
        let mut res = vec_znx_backend_mut::<Gpu, Standard>(&mut res);
        refuses("vec_znx_add", &mut || module.vec_znx_add(1, &mut res, 0, &a, 2, &a, 0));
        refuses("vec_znx_copy", &mut || module.vec_znx_copy(1, &mut res, 0, &a, 2));

        let mut big = module.vec_znx_big_alloc(N, 2, storage).with_shape(empty);
        let a_big = a_big.to_backend_ref();
        refuses("vec_znx_big_add", &mut || {
            module.vec_znx_big_add(1, &mut big.to_backend_mut(), 0, &a_big, 2, &a_big, 0)
        });
        refuses("vec_znx_big_from_small", &mut || {
            module.vec_znx_big_from_small(1, &mut big.to_backend_mut(), 0, &a, 2)
        });

        let mut dft = module.vec_znx_dft_alloc(N, 2, storage).with_shape(empty);
        let a_dft = a_dft.to_backend_ref();
        refuses("vec_znx_dft_add", &mut || {
            module.vec_znx_dft_add(1, &mut dft.to_backend_mut(), 0, &a_dft, 2, &a_dft, 0)
        });
        // The last column is valid, even though its base would exceed u32 if there were a limb.
        let col = (u32::MAX as usize / (4 * N)) + 1;
        let source = VecZnxDftOwned::<Gpu>::from_data(Gpu::alloc_zeroed_bytes(storage * 4), N, col + 1, 0);
        module.vec_znx_dft_add(1, &mut dft.to_backend_mut(), 0, &source.to_backend_ref(), col, &a_dft, 0);
    }
}

/// An empty operand keeps the degree and limb count of its layout: a request they make invalid is refused and
/// leaves the destination as it was, whether the empty operand has storage or none.
#[test]
fn empty_operands_are_checked_on_their_layout() {
    let module = Module::<Gpu>::new(16);
    let mut scratch = ScratchOwned::<Gpu>::alloc(module.vec_znx_gadget_decompose_tmp_bytes());
    macro_rules! refuses {
        ($dst:ident, $op:expr, $name:literal) => {{
            let before = Gpu::to_host_bytes($dst.data());
            assert!(
                catch_unwind(AssertUnwindSafe(|| $op)).is_err(),
                "{} accepted an invalid request",
                $name
            );
            assert!(before == Gpu::to_host_bytes($dst.data()), "{} wrote before refusing", $name);
        }};
    }
    for bytes in [256, 0] {
        let a = VecZnx::<_, i64, Standard>::from_data(Gpu::alloc_zeroed_bytes(bytes), 8, 1, 0);
        let a_ci = VecZnx::<_, i64, ConjugateInvariant>::from_data(Gpu::alloc_zeroed_bytes(bytes), 8, 1, 0);
        let a_big = VecZnxBigOwned::<Gpu, Standard>::from_data(Gpu::alloc_zeroed_bytes(bytes), 8, 1, 0);

        // A decomposition writes a nonzero number of limbs.
        let mut empty = VecZnx::<_, i64, Standard>::from_data(Gpu::alloc_zeroed_bytes(bytes), 8, 1, 0);
        let source = module.vec_znx_alloc::<Standard>(8, 1, 1);
        refuses!(
            empty,
            module.vec_znx_gadget_decompose(
                1,
                &mut vec_znx_backend_mut::<Gpu, Standard>(&mut empty),
                0,
                &vec_znx_backend_ref::<Gpu, Standard>(&source),
                0,
                8,
                8,
                &mut scratch.arena()
            ),
            "vec_znx_gadget_decompose"
        );

        // A negation is between equal degrees.
        let mut res = VecZnx::<_, i64, Standard>::from_data(Gpu::from_host_bytes(&[0x5a; 128]), 16, 1, 1);
        refuses!(
            res,
            module.vec_znx_negate(
                1,
                &mut vec_znx_backend_mut::<Gpu, Standard>(&mut res),
                0,
                &vec_znx_backend_ref::<Gpu, Standard>(&a),
                0
            ),
            "vec_znx_negate"
        );
        let mut res_big = VecZnxBigOwned::<Gpu, Standard>::from_data(Gpu::from_host_bytes(&[0x5a; 256]), 16, 1, 1);
        refuses!(
            res_big,
            module.vec_znx_big_negate(1, &mut res_big.to_backend_mut(), 0, &a_big.to_backend_ref(), 0),
            "vec_znx_big_negate"
        );

        // The ring maps are between degrees `2n` and `n`.
        let mut res = VecZnx::<_, i64, Standard>::from_data(Gpu::from_host_bytes(&[0x5a; 64]), 8, 1, 1);
        refuses!(
            res,
            module.vec_znx_ci_embed(
                1,
                &mut vec_znx_backend_mut::<Gpu, Standard>(&mut res),
                0,
                &vec_znx_backend_ref::<Gpu, ConjugateInvariant>(&a_ci),
                0
            ),
            "vec_znx_ci_embed"
        );
        let mut res_ci = VecZnx::<_, i64, ConjugateInvariant>::from_data(Gpu::from_host_bytes(&[0x5a; 64]), 8, 1, 1);
        refuses!(
            res_ci,
            module.vec_znx_ci_trace(
                1,
                &mut vec_znx_backend_mut::<Gpu, ConjugateInvariant>(&mut res_ci),
                0,
                &vec_znx_backend_ref::<Gpu, Standard>(&a),
                0
            ),
            "vec_znx_ci_trace"
        );
    }
}

/// `limbs` wide limbs of degree one on the device, the first holding `first`, the others zero.
fn wide_source(limbs: usize, first: i128) -> VecZnxBigOwned<Gpu, Standard> {
    let mut data = Gpu::alloc_zeroed_bytes(limbs * 16);
    Gpu::copy_from_host(&mut data, &first.to_ne_bytes());
    VecZnxBigOwned::<Gpu, Standard>::from_data(data, 1, 1, limbs)
}

/// A sum spanning multiple launches includes every discarded limb. Just over one launch's worth of limbs
/// keeps both the source and its full witness small.
#[test]
fn big_normalize_sum_across_launches() {
    let module = Module::<Gpu>::new(16);
    let limbs = (1usize << 17) + 2;
    let digits: Vec<i128> = (1..=limbs as i128).collect();
    let bytes = bytemuck::cast_slice(&digits);
    let a = VecZnxBigOwned::<Gpu, Standard>::from_data(Gpu::from_host_bytes(bytes), 1, 1, limbs);
    let mut sum = module.vec_znx_big_alloc::<Standard>(1, 1, limbs);
    let mut out = module.vec_znx_alloc::<Standard>(1, 1, 1);
    module.vec_znx_big_normalize(
        1,
        &mut vec_znx_backend_mut::<Gpu, Standard>(&mut out),
        62,
        62,
        0,
        0,
        &a.to_backend_ref(),
        62,
        0,
        &mut [RoundingWitness::Sum(sum.to_backend_mut(), 0)],
        &mut ScratchOwned::<Gpu>::alloc(module.vec_znx_big_normalize_tmp_bytes()).arena(),
    );
    assert_eq!(download_vec_znx::<Gpu, Standard>(&out).at(0, 0)[0], 1);
    // The device allocation can include alignment padding after the logical column.
    assert!(Gpu::to_host_bytes(sum.data()).starts_with(bytes));
}

/// A normalization that drops `2^32` bits below its precision drops them all, with or without a carry.
#[test]
#[ignore = "full size: a source of 1 GiB"]
fn normalize_drops_more_than_32_bits_of_counts() {
    let module = Module::<Gpu>::new(16);
    let limbs = ((1usize << 32) + 8).div_ceil(62);
    let offset = 62 * limbs - (1usize << 32) - 8;
    let first = 1i128 << (62 - offset - 8);
    let a = wide_source(limbs, first);
    let mut scratch = ScratchOwned::<Gpu>::alloc(0);
    for with_carry in [false, true] {
        let mut out = module.vec_znx_alloc::<Standard>(1, 1, 1);
        let mut quotient = module.vec_znx_alloc::<Standard>(1, 1, 1);
        let mut witness = with_carry.then_some(RoundingWitness::Carry(RoundingCarry {
            quotient: (vec_znx_backend_mut::<Gpu, Standard>(&mut quotient), 0),
            remainder: None,
        }));
        module.vec_znx_big_normalize(
            1,
            &mut vec_znx_backend_mut::<Gpu, Standard>(&mut out),
            8,
            8,
            offset as i64,
            0,
            &a.to_backend_ref(),
            62,
            0,
            witness.as_mut_slice(),
            &mut scratch.arena(),
        );
        // `first` weighs `2^-8` once scaled: one digit at radix and precision 8.
        assert_eq!(
            download_vec_znx::<Gpu, Standard>(&out).at(0, 0)[0],
            1,
            "with_carry={with_carry}"
        );
    }
}

/// A normalization that inserts `2^32` zero bits below its source inserts them all.
#[test]
#[ignore = "full size: a destination of 529 MiB"]
fn normalize_inserts_more_than_32_bits_of_counts() {
    let module = Module::<Gpu>::new(16);
    let precision = (1usize << 32) + 62;
    let a = wide_source(1, 1);
    let mut out = module.vec_znx_alloc::<Standard>(1, 1, precision.div_ceil(62));
    let mut quotient = module.vec_znx_alloc::<Standard>(1, 1, 1);
    let mut scratch = ScratchOwned::<Gpu>::alloc(0);
    module.vec_znx_big_normalize(
        1,
        &mut vec_znx_backend_mut::<Gpu, Standard>(&mut out),
        62,
        precision,
        0,
        0,
        &a.to_backend_ref(),
        62,
        0,
        &mut [RoundingWitness::Carry(RoundingCarry {
            quotient: (vec_znx_backend_mut::<Gpu, Standard>(&mut quotient), 0),
            remainder: None,
        })],
        &mut scratch.arena(),
    );
    // The source weighs `2^-62`: the leading limb of the output is its digit.
    let mut leading = [0u8; 8];
    Gpu::copy_to_host(out.data(), &mut leading);
    assert_eq!(i64::from_ne_bytes(leading), 1);
}
