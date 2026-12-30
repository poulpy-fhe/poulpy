use poulpy_core::{layouts::*, *};
use poulpy_hal::{api::*, layouts::*};
#[allow(clippy::too_many_arguments)]
/// [`crate::api::GLWECswap::glwe_cswap_assign_tmp_bytes`] as selected by
/// [`impl_glwe_cswap_reference_full!`](crate::impl_glwe_cswap_reference_full).
pub fn glwe_cswap_assign_tmp_bytes_reference<BE: Backend<ZnxWord = i64>, R, A, S>(
    module: &Module<BE>,
    res_a_infos: &R,
    res_b_infos: &A,
    s_infos: &S,
) -> usize
where
    R: GLWEInfos,
    A: GLWEInfos,
    S: GGSWInfos,
    Module<BE>: GLWEBytesOf<BE>
        + Sized
        + ModuleN
        + GLWEExternalProductDft<BE>
        + GLWESub<BE>
        + GLWECopy<BE>
        + GLWENormalize<BE>
        + VecZnxBigAddSmall<BE>
        + VecZnxBigBytesOf
        + VecZnxBigNormalize<BE>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigSubSmallA<BE>
        + VecZnxDftAddAssign<BE>
        + VecZnxDftApply<BE>
        + VecZnxDftBytesOf
        + VecZnxDftZero<BE>
        + VecZnxIdftApply<BE>
        + VecZnxIdftApplyTmpBytes
        + VecZnxNormalizeTmpBytes
        + VmpApplyDftToDft<BE>
        + VmpApplyDftToDftTmpBytes,
{
    let tmp_c_infos = GLWELayout {
        n: s_infos.n(),
        base2k: s_infos.base2k(),
        k: res_a_infos.k().max(res_b_infos.k()),
        rank: s_infos.rank(),
    };
    let output_size = glwe_external_product_output_size::<BE, _, _, _>(res_a_infos, &tmp_c_infos, s_infos);
    let res_dft: usize = module.vec_znx_dft_bytes_of(module.n(), (s_infos.rank() + 1).into(), output_size);
    let mut tot = res_dft
        + (module.glwe_external_product_dft_tmp_bytes(res_a_infos, &tmp_c_infos, s_infos)
            + module.glwe_bytes_of_from_infos(&tmp_c_infos))
        .max(module.vec_znx_big_normalize_tmp_bytes());

    if res_a_infos.base2k() != s_infos.base2k() {
        tot += module.glwe_bytes_of_from_infos(&GLWELayout {
            n: res_a_infos.n(),
            base2k: s_infos.base2k(),
            k: res_a_infos.k(),
            rank: res_a_infos.rank(),
        });
        tot += module.glwe_bytes_of_from_infos(&GLWELayout {
            n: res_b_infos.n(),
            base2k: s_infos.base2k(),
            k: res_b_infos.k(),
            rank: res_b_infos.rank(),
        });
    } else {
        tot += module.glwe_bytes_of_from_infos(res_a_infos);
        tot += module.glwe_bytes_of_from_infos(res_b_infos);
    }

    // The full BIG output remains live during external product and IDFT.
    tot + module.vec_znx_big_bytes_of(module.n(), 1, output_size)
        + module.vec_znx_big_bytes_of(module.n(), (s_infos.rank() + 1).into(), output_size)
        + module.vec_znx_idft_apply_tmp_bytes()
        + module.glwe_normalize_tmp_bytes()
        + module
            .glwe_copy_tmp_bytes(res_a_infos, res_a_infos)
            .max(module.glwe_copy_tmp_bytes(res_b_infos, res_b_infos))
}
#[allow(clippy::too_many_arguments)]
/// [`crate::api::GLWECswap::glwe_cswap_assign`] as selected by
/// [`impl_glwe_cswap_reference_full!`](crate::impl_glwe_cswap_reference_full).
pub fn glwe_cswap_assign_reference<BE, A, B>(
    module: &Module<BE>,
    res_a: &mut A,
    res_b: &mut B,
    s: &GGSWPreparedBackendRef<'_, BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    A: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos,
    B: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos,
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GLWEBytesOf<BE>
        + Sized
        + ModuleN
        + GLWEExternalProductDft<BE>
        + GLWESub<BE>
        + GLWECopy<BE>
        + GLWENormalize<BE>
        + VecZnxBigAddSmall<BE>
        + VecZnxBigBytesOf
        + VecZnxBigNormalize<BE>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigSubSmallA<BE>
        + VecZnxDftAddAssign<BE>
        + VecZnxDftApply<BE>
        + VecZnxDftBytesOf
        + VecZnxDftZero<BE>
        + VecZnxIdftApply<BE>
        + VecZnxIdftApplyTmpBytes
        + VecZnxNormalizeTmpBytes
        + VmpApplyDftToDft<BE>
        + VmpApplyDftToDftTmpBytes,
{
    assert_eq!(res_a.base2k(), res_b.base2k());
    assert_eq!(res_a.n(), module.n() as u32);
    assert_eq!(res_b.n(), module.n() as u32);
    assert_eq!(res_a.rank(), s.rank());
    assert_eq!(res_b.rank(), s.rank());

    let scratch = scratch.borrow();
    assert!(
        scratch.available() >= glwe_cswap_assign_tmp_bytes_reference(module, res_a, res_b, s),
        "glwe_cswap_assign: insufficient scratch"
    );

    let res_base2k: usize = res_a.base2k().as_usize();
    let res_a_k = res_a.k().as_usize();
    let res_b_k = res_b.k().as_usize();
    let s_base2k: usize = s.base2k().as_usize();
    let cols: usize = (s.rank() + 1).into();
    let tmp_c_infos = GLWELayout {
        n: s.n(),
        base2k: s.base2k(),
        k: res_a.k().max(res_b.k()),
        rank: s.rank(),
    };
    let output_size = glwe_external_product_output_size::<BE, _, _, _>(res_a, &tmp_c_infos, s);

    if res_base2k == s_base2k {
        let (mut a_prev, scratch_1) = scratch.take_glwe_scratch(res_a);
        let (mut b_prev, scratch_2) = scratch_1.take_glwe_scratch(res_b);
        let (mut res_dft, scratch_3) = scratch_2.take_vec_znx_dft_scratch(module.n(), cols, output_size);
        let (res_big_tmp, mut scratch_4) = scratch_3.take_vec_znx_big_scratch(module.n(), 1, output_size);
        module.glwe_copy(&mut a_prev, res_a, &mut scratch_4);
        module.glwe_copy(&mut b_prev, res_b, &mut scratch_4);

        let (res_big, mut scratch_norm): (VecZnxBigViewMut<'_, BE>, _);
        {
            let (mut tmp_c, scratch_5) = scratch_4.take_glwe_scratch(&tmp_c_infos);
            module.glwe_sub(&mut tmp_c, res_b, res_a);
            // The difference feeds the external product unnormalized, as the FFT margin allows.
            tmp_c.set_canonical(true);
            let (tmp_res_big, mut scratch_6) = scratch_5.take_vec_znx_big_scratch(module.n(), cols, output_size);
            let mut tmp_res_big = tmp_res_big;
            module.glwe_external_product_dft(&mut res_dft, &tmp_c, s, &mut scratch_6.borrow());
            let res_dft_ref = vec_znx_dft_backend_ref_from_mut::<BE, Standard>(&res_dft);
            for col in 0..cols {
                module.vec_znx_idft_apply(&mut tmp_res_big, col, &res_dft_ref, col, &mut scratch_6.borrow());
            }
            (res_big, scratch_norm) = (tmp_res_big, scratch_6);
        }

        let mut res_big_tmp = res_big_tmp;
        let res_big_ref = vec_znx_big_backend_ref_from_mut::<BE, Standard>(&res_big);
        res_a.set_canonical(true);
        res_b.set_canonical(true);
        let mut res_a_backend = res_a.to_backend_mut();

        for j in 0..cols {
            module.vec_znx_big_add_small(
                &mut res_big_tmp,
                0,
                &res_big_ref,
                j,
                &vec_znx_backend_ref_from_mut::<BE, Standard>(a_prev.data()),
                j,
            );
            let res_big_tmp_ref = vec_znx_big_backend_ref_from_mut::<BE, Standard>(&res_big_tmp);
            module.vec_znx_big_normalize(
                res_a_backend.data_mut(),
                res_base2k,
                res_a_k,
                0,
                j,
                &res_big_tmp_ref,
                s_base2k,
                0,
                None,
                &mut scratch_norm.borrow(),
            );
        }

        let mut res_b_backend = res_b.to_backend_mut();
        for j in 0..cols {
            module.vec_znx_big_sub_small_a(
                &mut res_big_tmp,
                0,
                &vec_znx_backend_ref_from_mut::<BE, Standard>(b_prev.data()),
                j,
                &res_big_ref,
                j,
            );
            let res_big_tmp_ref = vec_znx_big_backend_ref_from_mut::<BE, Standard>(&res_big_tmp);
            module.vec_znx_big_normalize(
                res_b_backend.data_mut(),
                res_base2k,
                res_b_k,
                0,
                j,
                &res_big_tmp_ref,
                s_base2k,
                0,
                None,
                &mut scratch_norm.borrow(),
            );
        }
    } else {
        let (mut tmp_a, scratch_1) = scratch.take_glwe_scratch(&GLWELayout {
            n: res_a.n(),
            base2k: s.base2k(),
            k: res_a.k(),
            rank: res_a.rank(),
        });
        let (mut tmp_b, mut scratch_2) = scratch_1.take_glwe_scratch(&GLWELayout {
            n: res_b.n(),
            base2k: s.base2k(),
            k: res_b.k(),
            rank: res_b.rank(),
        });

        module.glwe_normalize(&mut tmp_a, res_a, &mut scratch_2);
        module.glwe_normalize(&mut tmp_b, res_b, &mut scratch_2);

        let (mut res_dft, scratch_3) = scratch_2.take_vec_znx_dft_scratch(module.n(), cols, output_size);
        let (res_big_tmp, scratch_4) = scratch_3.take_vec_znx_big_scratch(module.n(), 1, output_size);

        let (res_big, mut scratch_norm): (VecZnxBigViewMut<'_, BE>, _);
        {
            let (mut tmp_c, scratch_5) = scratch_4.take_glwe_scratch(&tmp_c_infos);
            module.glwe_sub(&mut tmp_c, &tmp_b, &tmp_a);
            // The difference feeds the external product unnormalized, as the FFT margin allows.
            tmp_c.set_canonical(true);
            let (tmp_res_big, mut scratch_6) = scratch_5.take_vec_znx_big_scratch(module.n(), cols, output_size);
            let mut tmp_res_big = tmp_res_big;
            module.glwe_external_product_dft(&mut res_dft, &tmp_c, s, &mut scratch_6.borrow());
            let res_dft_ref = vec_znx_dft_backend_ref_from_mut::<BE, Standard>(&res_dft);
            for col in 0..cols {
                module.vec_znx_idft_apply(&mut tmp_res_big, col, &res_dft_ref, col, &mut scratch_6.borrow());
            }
            (res_big, scratch_norm) = (tmp_res_big, scratch_6);
        }

        let mut res_big_tmp = res_big_tmp;
        let res_big_ref = vec_znx_big_backend_ref_from_mut::<BE, Standard>(&res_big);
        res_a.set_canonical(true);
        res_b.set_canonical(true);
        let mut res_a_backend = res_a.to_backend_mut();

        for j in 0..cols {
            module.vec_znx_big_add_small(
                &mut res_big_tmp,
                0,
                &res_big_ref,
                j,
                &vec_znx_backend_ref_from_mut::<BE, Standard>(tmp_a.data()),
                j,
            );
            let res_big_tmp_ref = vec_znx_big_backend_ref_from_mut::<BE, Standard>(&res_big_tmp);
            module.vec_znx_big_normalize(
                res_a_backend.data_mut(),
                res_base2k,
                res_a_k,
                0,
                j,
                &res_big_tmp_ref,
                s_base2k,
                0,
                None,
                &mut scratch_norm.borrow(),
            );
        }

        let mut res_b_backend = res_b.to_backend_mut();
        for j in 0..cols {
            module.vec_znx_big_sub_small_a(
                &mut res_big_tmp,
                0,
                &vec_znx_backend_ref_from_mut::<BE, Standard>(tmp_b.data()),
                j,
                &res_big_ref,
                j,
            );
            let res_big_tmp_ref = vec_znx_big_backend_ref_from_mut::<BE, Standard>(&res_big_tmp);
            module.vec_znx_big_normalize(
                res_b_backend.data_mut(),
                res_base2k,
                res_b_k,
                0,
                j,
                &res_big_tmp_ref,
                s_base2k,
                0,
                None,
                &mut scratch_norm.borrow(),
            );
        }
    }
}

/// Reference bodies of the [`GLWECswapImpl`](crate::oep::GLWECswapImpl) methods, which
/// [`impl_glwe_cswap_reference_full!`](crate::impl_glwe_cswap_reference_full) forwards to.
pub trait GLWECswapReference<BE: Backend> {
    fn glwe_cswap_assign_tmp_bytes_reference<R, A, S>(&self, res_a_infos: &R, res_b_infos: &A, s_infos: &S) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        S: GGSWInfos;

    fn glwe_cswap_assign_reference<A, B>(
        &self,
        res_a: &mut A,
        res_b: &mut B,
        s: &GGSWPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        A: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos,
        B: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos;
}

impl<BE: Backend<ZnxWord = i64>> GLWECswapReference<BE> for Module<BE>
where
    Module<BE>: GLWEBytesOf<BE>
        + ModuleN
        + GLWEExternalProductDft<BE>
        + GLWESub<BE>
        + GLWECopy<BE>
        + GLWENormalize<BE>
        + VecZnxBigAddSmall<BE>
        + VecZnxBigBytesOf
        + VecZnxBigNormalize<BE>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigSubSmallA<BE>
        + VecZnxDftAddAssign<BE>
        + VecZnxDftApply<BE>
        + VecZnxDftBytesOf
        + VecZnxDftZero<BE>
        + VecZnxIdftApply<BE>
        + VecZnxIdftApplyTmpBytes
        + VecZnxNormalizeTmpBytes
        + VmpApplyDftToDft<BE>
        + VmpApplyDftToDftTmpBytes,
{
    fn glwe_cswap_assign_tmp_bytes_reference<R, A, S>(&self, res_a_infos: &R, res_b_infos: &A, s_infos: &S) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        S: GGSWInfos,
    {
        glwe_cswap_assign_tmp_bytes_reference(self, res_a_infos, res_b_infos, s_infos)
    }

    fn glwe_cswap_assign_reference<A, B>(
        &self,
        res_a: &mut A,
        res_b: &mut B,
        s: &GGSWPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        A: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos,
        B: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos,
    {
        glwe_cswap_assign_reference(self, res_a, res_b, s, scratch)
    }
}
