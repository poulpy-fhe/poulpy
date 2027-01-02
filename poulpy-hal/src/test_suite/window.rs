//! Window views: every coefficient-wise operation applied through a window
//! equals the same operation applied to a dense copy of the window, and
//! leaves everything outside the window untouched.

use crate::test_suite::{PoisonedArena, poisoned_arena, source_of_seed};
use crate::{
    AlignedBuf,
    api::{
        CnvOps, CnvPVecAlloc, VecZnxAdd, VecZnxAddNoise, VecZnxAutomorphism, VecZnxBigAdd, VecZnxBigAddNoise, VecZnxBigFromSmall,
        VecZnxBigNegate, VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes, VecZnxBigSub, VecZnxCopy, VecZnxDftAlloc,
        VecZnxDftApply, VecZnxFillUniformSource, VecZnxFillUniformSourceAll, VecZnxLsh, VecZnxLshAdd, VecZnxLshAssign,
        VecZnxLshSub, VecZnxLshTmpBytes, VecZnxNegate, VecZnxNormalize, VecZnxNormalizeAssign, VecZnxNormalizeTmpBytes,
        VecZnxRotate, VecZnxRsh, VecZnxRshAdd, VecZnxRshAssign, VecZnxRshSub, VecZnxRshTmpBytes, VecZnxSub, VecZnxZero,
    },
    layouts::{
        Backend, CnvPVecLToBackendMut, DataView, HostDataRef, Module, PrepareHint, Ring, RoundingWitness, Standard, VecZnx,
        VecZnxBig, VecZnxBigOwned, VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxDftToBackendMut, VecZnxOwned, VecZnxShape,
        ZnxView, ZnxViewMut, ZnxWord,
    },
    sampling::Noise,
    test_suite::{TestParams, download_vec_znx, upload_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref},
};

/// The windows exercised, as (coeff_offset, coeff_len, limb_offset, limb_step, limb_count).
fn windows(n: usize, size: usize) -> Vec<(usize, usize, usize, usize, usize)> {
    vec![
        (0, n, 0, 1, size),         // dense
        (3, 5, 0, 1, size),         // coefficient window only
        (0, n, 1, 2, size / 2),     // strided limb window only
        (n / 2, n / 4, 1, 2, 1),    // both
        (n - 1, 1, size - 1, 1, 1), // single coefficient, single limb
    ]
}

fn shape_of(base: VecZnxShape, w: (usize, usize, usize, usize, usize)) -> VecZnxShape {
    base.window_coeffs(w.0, w.1).window_limbs(w.2, w.3, w.4)
}

/// Dense copy of the elements a host container shows through `shape`.
fn materialize<W: ZnxWord, Rg: Ring>(host: &VecZnx<impl HostDataRef, W, Rg>, shape: VecZnxShape) -> VecZnxOwned<W, Rg> {
    let view = VecZnx::<&[u8], W, Rg>::from_shape(host.data().as_ref(), shape);
    let mut out = VecZnxOwned::<W, Rg>::alloc(shape.n(), shape.cols(), shape.size());
    for j in 0..shape.size() {
        for i in 0..shape.cols() {
            out.at_mut(i, j).copy_from_slice(view.at(i, j));
        }
    }
    out
}

/// Asserts `after == before` at every element outside `shape`.
fn assert_untouched_outside<T: ZnxView>(before: &T, after: &T, shape: VecZnxShape)
where
    T::Scalar: PartialEq,
{
    let sel_limbs: Vec<usize> = (0..shape.size())
        .map(|j| shape.limb_offset() + j * shape.limb_step())
        .collect();
    for j in 0..before.size() {
        for i in 0..before.cols() {
            for k in 0..before.n() {
                let inside = sel_limbs.contains(&j) && (shape.coeff_offset()..shape.coeff_offset() + shape.n()).contains(&k);
                if !inside {
                    assert_eq!(
                        before.at(i, j)[k],
                        after.at(i, j)[k],
                        "outside-window element changed at col {i} limb {j} coeff {k}"
                    );
                }
            }
        }
    }
}

pub fn test_vec_znx_window_ops<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: VecZnxZero<BE, Rg>
        + VecZnxCopy<BE, Rg>
        + VecZnxAdd<BE, Rg>
        + VecZnxSub<BE, Rg>
        + VecZnxNegate<BE, Rg>
        + VecZnxAddNoise<BE, Rg>,
{
    let n = params.size;
    let base2k = params.base2k;
    let (cols, size) = (2usize, 4usize);
    let mut source = module.source([7u8; 32]);
    let base = VecZnxShape::new(n, cols, size);

    for w in windows(n, size) {
        let shape = shape_of(base, w);
        for op in 0..7 {
            // A noise draw is defined at a power-of-two degree only.
            if op == 6 && !shape.n().is_power_of_two() {
                continue;
            }
            let mut a_be = module.vec_znx_alloc(n, cols, size);
            module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut a_be, &mut source);
            let mut b_be = module.vec_znx_alloc(n, cols, size);
            module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut b_be, &mut source);
            let mut res_be = module.vec_znx_alloc(n, cols, size);
            module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut res_be, &mut source);
            let a = download_vec_znx::<BE, Rg>(&a_be);
            let b = download_vec_znx::<BE, Rg>(&b_be);
            let res = download_vec_znx::<BE, Rg>(&res_be);
            let res_before = res.clone();

            // Dense oracle on materialized windows.
            let am = materialize(&a, shape);
            let bm = materialize(&b, shape);
            let rm = materialize(&res, shape);
            let am_be = upload_vec_znx::<BE, Rg>(&am);
            let bm_be = upload_vec_znx::<BE, Rg>(&bm);
            let mut rm_be = upload_vec_znx::<BE, Rg>(&rm);

            // Windowed run.

            for col in 0..cols {
                match op {
                    0 => {
                        module.vec_znx_zero(1, &mut vec_znx_backend_mut::<BE, Rg>(&mut res_be).with_shape(shape), col);
                        module.vec_znx_zero(1, &mut vec_znx_backend_mut::<BE, Rg>(&mut rm_be), col);
                    }
                    1 => {
                        module.vec_znx_copy(
                            1,
                            &mut vec_znx_backend_mut::<BE, Rg>(&mut res_be).with_shape(shape),
                            col,
                            &vec_znx_backend_ref::<BE, Rg>(&a_be).with_shape(shape),
                            col,
                        );
                        module.vec_znx_copy(
                            1,
                            &mut vec_znx_backend_mut::<BE, Rg>(&mut rm_be),
                            col,
                            &vec_znx_backend_ref::<BE, Rg>(&am_be),
                            col,
                        );
                    }
                    2 => {
                        module.vec_znx_add(
                            1,
                            &mut vec_znx_backend_mut::<BE, Rg>(&mut res_be).with_shape(shape),
                            col,
                            &vec_znx_backend_ref::<BE, Rg>(&a_be).with_shape(shape),
                            col,
                            &vec_znx_backend_ref::<BE, Rg>(&b_be).with_shape(shape),
                            col,
                        );
                        module.vec_znx_add(
                            1,
                            &mut vec_znx_backend_mut::<BE, Rg>(&mut rm_be),
                            col,
                            &vec_znx_backend_ref::<BE, Rg>(&am_be),
                            col,
                            &vec_znx_backend_ref::<BE, Rg>(&bm_be),
                            col,
                        );
                    }
                    3 => {
                        module.vec_znx_sub(
                            1,
                            &mut vec_znx_backend_mut::<BE, Rg>(&mut res_be).with_shape(shape),
                            col,
                            &vec_znx_backend_ref::<BE, Rg>(&a_be).with_shape(shape),
                            col,
                            &vec_znx_backend_ref::<BE, Rg>(&b_be).with_shape(shape),
                            col,
                        );
                        module.vec_znx_sub(
                            1,
                            &mut vec_znx_backend_mut::<BE, Rg>(&mut rm_be),
                            col,
                            &vec_znx_backend_ref::<BE, Rg>(&am_be),
                            col,
                            &vec_znx_backend_ref::<BE, Rg>(&bm_be),
                            col,
                        );
                    }
                    4 => {
                        module.vec_znx_negate(
                            1,
                            &mut vec_znx_backend_mut::<BE, Rg>(&mut res_be).with_shape(shape),
                            col,
                            &vec_znx_backend_ref::<BE, Rg>(&a_be).with_shape(shape),
                            col,
                        );
                        module.vec_znx_negate(
                            1,
                            &mut vec_znx_backend_mut::<BE, Rg>(&mut rm_be),
                            col,
                            &vec_znx_backend_ref::<BE, Rg>(&am_be),
                            col,
                        );
                    }
                    5 => {
                        let k = shape.size() * base2k - 1;
                        let seed = source.new_public_seed();
                        module.vec_znx_fill_uniform_source(
                            1,
                            base2k,
                            k,
                            &mut vec_znx_backend_mut::<BE, Rg>(&mut res_be).with_shape(shape),
                            col,
                            &mut module.source(*seed.as_bytes()),
                        );
                        module.vec_znx_fill_uniform_source(
                            1,
                            base2k,
                            k,
                            &mut vec_znx_backend_mut::<BE, Rg>(&mut rm_be),
                            col,
                            &mut module.source(*seed.as_bytes()),
                        );
                    }
                    _ => {
                        let k = shape.size() * base2k - 1;
                        for noise in [
                            Noise::ENCRYPTION,
                            Noise::Gaussian { sigma: 3.2 },
                            Noise::Uniform { bits: k - 1 },
                        ] {
                            let seed = source.new_private_seed();
                            module.vec_znx_add_noise(
                                1,
                                base2k,
                                k,
                                &mut vec_znx_backend_mut::<BE, Rg>(&mut res_be).with_shape(shape),
                                col,
                                noise,
                                &mut source_of_seed(&seed),
                            );
                            module.vec_znx_add_noise(
                                1,
                                base2k,
                                k,
                                &mut vec_znx_backend_mut::<BE, Rg>(&mut rm_be),
                                col,
                                noise,
                                &mut source_of_seed(&seed),
                            );
                        }
                    }
                }
            }

            let res_after = download_vec_znx::<BE, Rg>(&res_be);
            let rm_after = download_vec_znx::<BE, Rg>(&rm_be);
            assert_eq!(
                materialize(&res_after, shape),
                rm_after,
                "op {op} window {w:?}: windowed result differs from dense oracle"
            );
            assert_untouched_outside(&res_before, &res_after, shape);
        }
    }
}

/// Ring operations require `n == n_full == N` and must reject a coefficient
/// window rather than silently compute in `Z[X]/(X^n+1)` for the window's
/// `n`. Cases: `vec_znx_rotate`, `vec_znx_automorphism`,
/// `vec_znx_dft_apply` and `cnv_pvec_left_prepare` panic on a windowed input, while
/// a coefficient-wise op (`vec_znx_add`) keeps accepting it.
pub fn test_vec_znx_window_rejected_by_ring_ops<BE: crate::test_suite::TestBackend>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: VecZnxRotate<BE>
        + VecZnxAutomorphism<BE>
        + VecZnxAdd<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE>
        + CnvPVecAlloc<BE>
        + CnvOps<BE>,
{
    let n = params.size;
    let base2k = params.base2k;
    let (cols, size) = (2usize, 4usize);
    let mut source = module.source([11u8; 32]);
    let shape = VecZnxShape::new(n, cols, size).window_coeffs(0, 4);

    let mut a_be = module.vec_znx_alloc(n, cols, size);
    module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut a_be, &mut source);
    let mut b_be = module.vec_znx_alloc(n, cols, size);
    module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut b_be, &mut source);
    let mut res_be = module.vec_znx_alloc(n, cols, size);
    module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut res_be, &mut source);

    let rotate_panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module.vec_znx_rotate(
            1,
            1,
            &mut vec_znx_backend_mut::<BE, Standard>(&mut res_be).with_shape(shape),
            0,
            &vec_znx_backend_ref::<BE, Standard>(&a_be).with_shape(shape),
            0,
        );
    }))
    .is_err();
    assert!(
        rotate_panicked,
        "vec_znx_rotate accepted a windowed view instead of panicking"
    );

    let automorphism_panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module.vec_znx_automorphism(
            1,
            5,
            &mut vec_znx_backend_mut::<BE, Standard>(&mut res_be).with_shape(shape),
            0,
            &vec_znx_backend_ref::<BE, Standard>(&a_be).with_shape(shape),
            0,
        );
    }))
    .is_err();
    assert!(
        automorphism_panicked,
        "vec_znx_automorphism accepted a windowed view instead of panicking"
    );

    let mut dft = module.vec_znx_dft_alloc(params.n, cols, size);
    let dft_panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module.vec_znx_dft_apply(
            1,
            1,
            0,
            &mut dft.to_backend_mut(),
            0,
            &vec_znx_backend_ref::<BE, Standard>(&a_be).with_shape(shape),
            0,
        );
    }))
    .is_err();
    assert!(
        dft_panicked,
        "vec_znx_dft_apply accepted a windowed view instead of panicking"
    );

    let mut prep = module.cnv_pvec_left_alloc(params.n, cols, size, PrepareHint::Reuse);
    let mut scratch: PoisonedArena<BE> = poisoned_arena(module.cnv_pvec_left_prepare_tmp_bytes(size, size));
    let cnv_panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module.cnv_pvec_left_prepare(
            &mut prep.to_backend_mut(),
            &vec_znx_backend_ref::<BE, Standard>(&a_be).with_shape(shape),
            &mut scratch.arena(),
        );
    }))
    .is_err();
    assert!(
        cnv_panicked,
        "cnv_pvec_left_prepare accepted a windowed view instead of panicking"
    );

    let add_into_ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module.vec_znx_add(
            1,
            &mut vec_znx_backend_mut::<BE, Standard>(&mut res_be).with_shape(shape),
            0,
            &vec_znx_backend_ref::<BE, Standard>(&a_be).with_shape(shape),
            0,
            &vec_znx_backend_ref::<BE, Standard>(&b_be).with_shape(shape),
            0,
        );
    }))
    .is_ok();
    assert!(add_into_ok, "vec_znx_add rejected a windowed view unexpectedly");
}

pub(crate) fn download_big<BE: Backend, Rg: Ring>(v: &VecZnxBigOwned<BE, Rg>) -> VecZnxBig<AlignedBuf, BE::BigWord, BE, Rg> {
    VecZnxBig::from_shape(AlignedBuf::from(BE::to_host_bytes(v.data())), v.shape())
}

pub fn test_vec_znx_big_window_ops<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: VecZnxBigFromSmall<BE, Rg>
        + VecZnxBigAdd<BE, Rg>
        + VecZnxBigSub<BE, Rg>
        + VecZnxBigNegate<BE, Rg>
        + VecZnxBigAddNoise<BE, Rg>,
    BE::BigWord: PartialEq + std::fmt::Debug,
{
    let n = params.size;
    let base2k = params.base2k;
    let (cols, size) = (2usize, 4usize);
    let mut source = module.source([9u8; 32]);
    let base = VecZnxShape::new(n, cols, size);

    for w in windows(n, size) {
        let shape = shape_of(base, w);
        let mut a_be = module.vec_znx_alloc(n, cols, size);
        module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut a_be, &mut source);
        let mut b_be = module.vec_znx_alloc(n, cols, size);
        module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut b_be, &mut source);
        let a = download_vec_znx::<BE, Rg>(&a_be);
        let b = download_vec_znx::<BE, Rg>(&b_be);
        let (am, bm) = (materialize(&a, shape), materialize(&b, shape));

        // Windowed path: promote through windows, then add / sub / negate through windows.
        let mut big_a = VecZnxBigOwned::<BE, Rg>::alloc(n, cols, size);
        let mut big_b = VecZnxBigOwned::<BE, Rg>::alloc(n, cols, size);
        let mut big_r = VecZnxBigOwned::<BE, Rg>::alloc(n, cols, size);
        // Seed the whole dense buffers with unrelated content, so that a kernel
        // running past the window shows up as a changed outside-window element.
        for big in [&mut big_a, &mut big_b, &mut big_r] {
            let mut seed_be = module.vec_znx_alloc(n, cols, size);
            module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut seed_be, &mut source);
            for col in 0..cols {
                module.vec_znx_big_from_small(
                    1,
                    &mut big.to_backend_mut(),
                    col,
                    &vec_znx_backend_ref::<BE, Rg>(&seed_be),
                    col,
                );
            }
        }
        let (seed_a, seed_b, seed_r) = (
            download_big::<BE, Rg>(&big_a),
            download_big::<BE, Rg>(&big_b),
            download_big::<BE, Rg>(&big_r),
        );
        // Dense oracle on the materialized windows.
        let am_be = upload_vec_znx::<BE, Rg>(&am);
        let bm_be = upload_vec_znx::<BE, Rg>(&bm);
        let mut big_am = VecZnxBigOwned::<BE, Rg>::alloc(shape.n(), cols, shape.size());
        let mut big_bm = VecZnxBigOwned::<BE, Rg>::alloc(shape.n(), cols, shape.size());
        let mut big_rm = VecZnxBigOwned::<BE, Rg>::alloc(shape.n(), cols, shape.size());

        for col in 0..cols {
            module.vec_znx_big_from_small(
                1,
                &mut big_a.to_backend_mut().with_shape(shape),
                col,
                &vec_znx_backend_ref::<BE, Rg>(&a_be).with_shape(shape),
                col,
            );
            module.vec_znx_big_from_small(
                1,
                &mut big_b.to_backend_mut().with_shape(shape),
                col,
                &vec_znx_backend_ref::<BE, Rg>(&b_be).with_shape(shape),
                col,
            );
            module.vec_znx_big_add(
                1,
                &mut big_r.to_backend_mut().with_shape(shape),
                col,
                &big_a.to_backend_ref().with_shape(shape),
                col,
                &big_b.to_backend_ref().with_shape(shape),
                col,
            );
            module.vec_znx_big_sub(
                1,
                &mut big_a.to_backend_mut().with_shape(shape),
                col,
                &big_r.to_backend_ref().with_shape(shape),
                col,
                &big_b.to_backend_ref().with_shape(shape),
                col,
            );
            module.vec_znx_big_negate(
                1,
                &mut big_b.to_backend_mut().with_shape(shape),
                col,
                &big_a.to_backend_ref().with_shape(shape),
                col,
            );

            module.vec_znx_big_from_small(
                1,
                &mut big_am.to_backend_mut(),
                col,
                &vec_znx_backend_ref::<BE, Rg>(&am_be),
                col,
            );
            module.vec_znx_big_from_small(
                1,
                &mut big_bm.to_backend_mut(),
                col,
                &vec_znx_backend_ref::<BE, Rg>(&bm_be),
                col,
            );
            module.vec_znx_big_add(
                1,
                &mut big_rm.to_backend_mut(),
                col,
                &big_am.to_backend_ref(),
                col,
                &big_bm.to_backend_ref(),
                col,
            );
            module.vec_znx_big_sub(
                1,
                &mut big_am.to_backend_mut(),
                col,
                &big_rm.to_backend_ref(),
                col,
                &big_bm.to_backend_ref(),
                col,
            );
            module.vec_znx_big_negate(1, &mut big_bm.to_backend_mut(), col, &big_am.to_backend_ref(), col);
            // A noise draw is defined at a power-of-two degree only.
            if shape.n().is_power_of_two() {
                let k = shape.size() * base2k - 1;
                for noise in [
                    Noise::ENCRYPTION,
                    Noise::Gaussian { sigma: 3.2 },
                    Noise::Uniform { bits: k - 1 },
                ] {
                    let seed = source.new_private_seed();
                    module.vec_znx_big_add_noise(
                        1,
                        base2k,
                        k,
                        &mut big_r.to_backend_mut().with_shape(shape),
                        col,
                        noise,
                        &mut source_of_seed(&seed),
                    );
                    module.vec_znx_big_add_noise(
                        1,
                        base2k,
                        k,
                        &mut big_rm.to_backend_mut(),
                        col,
                        noise,
                        &mut source_of_seed(&seed),
                    );
                }
            }
        }

        let (after_a, after_b, after_r) = (
            download_big::<BE, Rg>(&big_a),
            download_big::<BE, Rg>(&big_b),
            download_big::<BE, Rg>(&big_r),
        );
        assert_untouched_outside(&seed_a, &after_a, shape);
        assert_untouched_outside(&seed_b, &after_b, shape);
        assert_untouched_outside(&seed_r, &after_r, shape);

        let hr = after_r.with_shape(shape);
        let hb = after_b.with_shape(shape);
        let hrm = download_big::<BE, Rg>(&big_rm);
        let hbm = download_big::<BE, Rg>(&big_bm);
        for j in 0..shape.size() {
            for col in 0..cols {
                assert_eq!(
                    hr.at(col, j),
                    hrm.at(col, j),
                    "big add and noise window {w:?} col {col} limb {j}"
                );
                assert_eq!(
                    hb.at(col, j),
                    hbm.at(col, j),
                    "big sub/negate window {w:?} col {col} limb {j}"
                );
            }
        }
    }
}

/// `normalize`, `normalize_assign` and the shift family applied through a
/// window equal the same operation on the materialized window and leave every
/// element outside the window untouched.
pub fn test_vec_znx_window_normalize_ops<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: VecZnxNormalize<BE, Rg>
        + VecZnxNormalizeAssign<BE, Rg>
        + VecZnxNormalizeTmpBytes
        + VecZnxLsh<BE, Rg>
        + VecZnxRsh<BE, Rg>
        + VecZnxLshAdd<BE, Rg>
        + VecZnxRshAdd<BE, Rg>
        + VecZnxLshSub<BE, Rg>
        + VecZnxRshSub<BE, Rg>
        + VecZnxLshAssign<BE, Rg>
        + VecZnxRshAssign<BE, Rg>
        + VecZnxLshTmpBytes
        + VecZnxRshTmpBytes,
{
    let n = params.size;
    let base2k = params.base2k;
    let (cols, size) = (2usize, 4usize);
    let mut source = module.source([11u8; 32]);
    let base = VecZnxShape::new(n, cols, size);

    for w in windows(n, size) {
        let shape = shape_of(base, w);
        let wsize = shape.size();
        let normalize_arena = || poisoned_arena::<BE>(module.vec_znx_normalize_tmp_bytes());
        let lsh_arena = || poisoned_arena::<BE>(module.vec_znx_lsh_tmp_bytes(wsize));
        let rsh_arena = || poisoned_arena::<BE>(module.vec_znx_rsh_tmp_bytes(wsize));
        for op in 0..11 {
            for k in [0usize, 3, base2k, base2k + 2] {
                let mut a_be = module.vec_znx_alloc(n, cols, size);
                module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut a_be, &mut source);
                let mut res_be = module.vec_znx_alloc(n, cols, size);
                module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut res_be, &mut source);
                let a = download_vec_znx::<BE, Rg>(&a_be);
                let res = download_vec_znx::<BE, Rg>(&res_be);
                let res_before = res.clone();

                let am = materialize(&a, shape);
                let rm = materialize(&res, shape);
                let am_be = upload_vec_znx::<BE, Rg>(&am);
                let mut rm_be = upload_vec_znx::<BE, Rg>(&rm);

                // normalize parameters derived from k: partial precision and a signed offset.
                let res_offset = k as i64 - base2k as i64;
                let cross_base2k = base2k - 1;
                let res_k_inter = wsize * base2k - (k % base2k);
                let res_k_cross = wsize * cross_base2k - (k % cross_base2k);

                for col in 0..cols {
                    // Windowed run on (res_be, a_be), dense run on (rm_be, am_be).
                    macro_rules! both {
                        (|$r:ident, $a:ident| $body:expr) => {{
                            {
                                let mut $r = vec_znx_backend_mut::<BE, Rg>(&mut res_be).with_shape(shape);
                                let $a = vec_znx_backend_ref::<BE, Rg>(&a_be).with_shape(shape);
                                $body;
                            }
                            {
                                let mut $r = vec_znx_backend_mut::<BE, Rg>(&mut rm_be);
                                let $a = vec_znx_backend_ref::<BE, Rg>(&am_be);
                                $body;
                            }
                        }};
                    }
                    match op {
                        0 => both!(|r, a| module.vec_znx_normalize(
                            1,
                            &mut r,
                            base2k,
                            res_k_inter,
                            res_offset,
                            col,
                            &a,
                            base2k,
                            col,
                            &mut normalize_arena().arena()
                        )),
                        1 => both!(|r, a| module.vec_znx_normalize(
                            1,
                            &mut r,
                            cross_base2k,
                            res_k_cross,
                            res_offset,
                            col,
                            &a,
                            base2k,
                            col,
                            &mut normalize_arena().arena()
                        )),
                        2 => {
                            both!(|r, _a| module.vec_znx_normalize_assign(
                                1,
                                base2k,
                                res_k_inter,
                                0,
                                &mut r,
                                col,
                                &mut normalize_arena().arena()
                            ))
                        }
                        3 => both!(|r, a| module.vec_znx_lsh(1, base2k, k, &mut r, col, &a, col, &mut lsh_arena().arena())),
                        4 => both!(|r, a| module.vec_znx_rsh(1, base2k, k, &mut r, col, &a, col, &mut rsh_arena().arena())),
                        5 => both!(|r, a| module.vec_znx_lsh_add(1, base2k, k, &mut r, col, &a, col, &mut lsh_arena().arena())),
                        6 => both!(|r, a| module.vec_znx_rsh_add(1, base2k, k, &mut r, col, &a, col, &mut rsh_arena().arena())),
                        7 => both!(|r, a| module.vec_znx_lsh_sub(1, base2k, k, &mut r, col, &a, col, &mut lsh_arena().arena())),
                        8 => both!(|r, a| module.vec_znx_rsh_sub(1, base2k, k, &mut r, col, &a, col, &mut rsh_arena().arena())),
                        9 => both!(|r, _a| module.vec_znx_lsh_assign(1, base2k, k, &mut r, col, &mut lsh_arena().arena())),
                        _ => both!(|r, _a| module.vec_znx_rsh_assign(1, base2k, k, &mut r, col, &mut rsh_arena().arena())),
                    }
                }

                let res_after = download_vec_znx::<BE, Rg>(&res_be);
                assert_eq!(
                    materialize(&res_after, shape),
                    download_vec_znx::<BE, Rg>(&rm_be),
                    "window {w:?} op {op} k {k}: windowed result differs from the dense oracle"
                );
                assert_untouched_outside(&res_before, &res_after, shape);
            }
        }
    }
}

/// `vec_znx_big_normalize` through windows on both operands.
pub fn test_vec_znx_big_window_normalize<BE: crate::test_suite::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: VecZnxBigFromSmall<BE, Rg> + VecZnxBigNormalize<BE, Rg> + VecZnxBigNormalizeTmpBytes,
{
    let n = params.size;
    let base2k = params.base2k;
    let (cols, size) = (2usize, 4usize);
    let mut source = module.source([17u8; 32]);
    let base = VecZnxShape::new(n, cols, size);
    let mut scratch: PoisonedArena<BE> = poisoned_arena(module.vec_znx_big_normalize_tmp_bytes());

    for w in windows(n, size) {
        let shape = shape_of(base, w);
        let wsize = shape.size();
        for (res_offset, res_k) in [(-3i64, wsize * base2k), (0, wsize * base2k - 2), (5, wsize * base2k)] {
            let mut a_be = module.vec_znx_alloc(n, cols, size);
            module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut a_be, &mut source);
            let mut res_be = module.vec_znx_alloc(n, cols, size);
            module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut res_be, &mut source);
            let a = download_vec_znx::<BE, Rg>(&a_be);
            let res = download_vec_znx::<BE, Rg>(&res_be);
            let res_before = res.clone();
            let am = materialize(&a, shape);
            let rm = materialize(&res, shape);

            // Dense big operands: big_a holds the whole box, big_am the materialized window.
            let am_be = upload_vec_znx::<BE, Rg>(&am);
            let mut big_a = VecZnxBigOwned::<BE, Rg>::alloc(n, cols, size);
            let mut big_am = VecZnxBigOwned::<BE, Rg>::alloc(shape.n(), cols, wsize);
            for col in 0..cols {
                module.vec_znx_big_from_small(
                    1,
                    &mut big_a.to_backend_mut(),
                    col,
                    &vec_znx_backend_ref::<BE, Rg>(&a_be),
                    col,
                );
                module.vec_znx_big_from_small(
                    1,
                    &mut big_am.to_backend_mut(),
                    col,
                    &vec_znx_backend_ref::<BE, Rg>(&am_be),
                    col,
                );
            }
            let mut rm_be = upload_vec_znx::<BE, Rg>(&rm);
            // Only column 1 receives the sum. Seed column 0 with unrelated data.
            let mut sum = VecZnxBigOwned::<BE, Rg>::alloc(shape.n(), cols, wsize);
            module.vec_znx_big_from_small(1, &mut sum.to_backend_mut(), 0, &vec_znx_backend_ref::<BE, Rg>(&rm_be), 0);
            for col in 0..cols {
                module.vec_znx_big_normalize(
                    1,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut res_be).with_shape(shape),
                    base2k,
                    res_k,
                    res_offset,
                    col,
                    &big_a.to_backend_ref().with_shape(shape),
                    base2k,
                    col,
                    (col == 1)
                        .then(|| RoundingWitness::Sum(sum.to_backend_mut(), 1))
                        .as_mut_slice(),
                    &mut scratch.arena(),
                );
                module.vec_znx_big_normalize(
                    1,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut rm_be),
                    base2k,
                    res_k,
                    res_offset,
                    col,
                    &big_am.to_backend_ref(),
                    base2k,
                    col,
                    &mut [],
                    &mut scratch.arena(),
                );
            }
            let marker = upload_vec_znx::<BE, Rg>(&rm);
            module.vec_znx_big_from_small(1, &mut big_am.to_backend_mut(), 0, &vec_znx_backend_ref::<BE, Rg>(&marker), 0);
            assert!(
                BE::to_host_bytes(sum.data()) == BE::to_host_bytes(big_am.data()),
                "wrong sum for {w:?}"
            );
            let res_after = download_vec_znx::<BE, Rg>(&res_be);
            assert_eq!(
                materialize(&res_after, shape),
                download_vec_znx::<BE, Rg>(&rm_be),
                "window {w:?} offset {res_offset} k {res_k}: windowed big normalize differs from the dense oracle"
            );
            assert_untouched_outside(&res_before, &res_after, shape);
        }
    }
}
