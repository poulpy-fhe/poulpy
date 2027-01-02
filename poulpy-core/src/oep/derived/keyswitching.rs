//! Same-layer compositions that preserve core backend dispatch.

mod gglwe {
    use crate::api::GLWEKeyswitch;

    use poulpy_hal::layouts::{Backend, Ring, ScratchArena};

    use crate::layouts::{
        GGLWEInfos, GGLWEToBackendMut, GGLWEToBackendRef,
        prepared::{GGLWEPreparedBackendRef, GGLWEPreparedToBackendRef},
    };

    pub(crate) fn gglwe_keyswitch_tmp_bytes_derived<BE, M, R, A, K, Rg: Ring>(
        module: &M,
        res_infos: &R,
        a_infos: &A,
        key_infos: &K,
    ) -> usize
    where
        BE: Backend,
        M: GLWEKeyswitch<BE, Rg>,
        R: GGLWEInfos,
        A: GGLWEInfos,
        K: GGLWEInfos,
    {
        module.glwe_keyswitch_tmp_bytes(res_infos, a_infos, key_infos)
    }

    pub(crate) fn gglwe_keyswitch_derived<BE, M, R, A, Rg: Ring>(
        module: &M,
        res: &mut R,
        a: &A,
        b: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend,
        M: GLWEKeyswitch<BE, Rg>,
        R: GGLWEToBackendMut<BE, Rg> + GGLWEInfos,
        A: GGLWEToBackendRef<BE, Rg> + GGLWEInfos,
    {
        assert_eq!(
            res.rank_in(),
            a.rank_in(),
            "res input rank: {} != a input rank: {}",
            res.rank_in(),
            a.rank_in()
        );
        assert_eq!(
            a.rank_out(),
            b.rank_in(),
            "res output rank: {} != b input rank: {}",
            a.rank_out(),
            b.rank_in()
        );
        assert_eq!(
            res.rank_out(),
            b.rank_out(),
            "res output rank: {} != b output rank: {}",
            res.rank_out(),
            b.rank_out()
        );
        assert!(res.dnum() <= a.dnum(), "res.dnum()={} > a.dnum()={}", res.dnum(), a.dnum());
        assert_eq!(
            res.k_digit(),
            a.k_digit(),
            "res k_digit: {} != a k_digit: {}",
            res.k_digit(),
            a.k_digit()
        );
        assert_eq!(
            res.k_offset(),
            a.k_offset(),
            "res k_offset: {} != a k_offset: {}",
            res.k_offset(),
            a.k_offset()
        );
        assert_eq!(res.base2k(), a.base2k());
        crate::layouts::assert_no_row_offset("gglwe_keyswitch", &b);
        assert!(
            scratch.available() >= gglwe_keyswitch_tmp_bytes_derived::<BE, _, _, _, _, Rg>(module, res, a, b),
            "scratch.available(): {} < GGLWEKeyswitch::gglwe_keyswitch_tmp_bytes: {}",
            scratch.available(),
            gglwe_keyswitch_tmp_bytes_derived::<BE, _, _, _, _, Rg>(module, res, a, b)
        );

        let mut res = res.to_backend_mut();
        let a = a.to_backend_ref();

        for row in 0..res.dnum().into() {
            for col in 0..res.rank_in().into() {
                let mut res_at = res.at_view_mut(row, col);
                let a_at = a.at_view(row, col);
                module.glwe_keyswitch(&mut res_at, &a_at, &b.to_backend_ref(), &mut scratch.borrow());
            }
        }
    }

    pub(crate) fn gglwe_keyswitch_assign_derived<BE, M, R, Rg: Ring>(
        module: &M,
        res: &mut R,
        a: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend,
        M: GLWEKeyswitch<BE, Rg>,
        R: GGLWEToBackendMut<BE, Rg> + GGLWEInfos,
    {
        let mut res = res.to_backend_mut();

        assert_eq!(
            res.rank_out(),
            a.rank_out(),
            "res output rank: {} != a output rank: {}",
            res.rank_out(),
            a.rank_out()
        );
        assert!(
            scratch.available() >= gglwe_keyswitch_tmp_bytes_derived::<BE, _, _, _, _, Rg>(module, &res, &res, a),
            "scratch.available(): {} < GGLWEKeyswitch::gglwe_keyswitch_tmp_bytes: {}",
            scratch.available(),
            gglwe_keyswitch_tmp_bytes_derived::<BE, _, _, _, _, Rg>(module, &res, &res, a)
        );

        for row in 0..res.dnum().into() {
            for col in 0..res.rank_in().into() {
                let mut res_at = res.at_view_mut(row, col);
                module.glwe_keyswitch_assign(&mut res_at, &a.to_backend_ref(), &mut scratch.borrow());
            }
        }
    }
}
pub(crate) use gglwe::*;

mod ggsw {
    use crate::api::GLWEKeyswitch;
    use crate::layouts::operand_degree;

    use poulpy_hal::{
        api::ModuleN,
        layouts::{Backend, Ring, ScratchArena},
    };

    use crate::{
        api::GGSWExpandRows,
        layouts::{
            GGLWEInfos, GGSWInfos, GGSWToBackendMut, GGSWToBackendRef, LWEInfos,
            prepared::{GGLWEPreparedBackendRef, GGLWEPreparedToBackendRef, GGLWEToGGSWKeyPreparedBackendRef},
        },
    };

    pub(crate) fn ggsw_keyswitch_tmp_bytes_derived<BE, M, R, A, K, T, Rg: Ring>(
        module: &M,
        res_infos: &R,
        a_infos: &A,
        key_infos: &K,
        tsk_infos: &T,
    ) -> usize
    where
        BE: Backend,
        M: ModuleN + GLWEKeyswitch<BE, Rg> + GGSWExpandRows<BE, Rg>,
        R: GGSWInfos,
        A: GGSWInfos,
        K: GGLWEInfos,
        T: GGLWEInfos,
    {
        assert_eq!(key_infos.rank_in(), key_infos.rank_out());
        assert_eq!(
            key_infos.rank_in(),
            tsk_infos.rank_out(),
            "ggsw_keyswitch_tmp_bytes: the key rank differs from the tensor key rank"
        );
        operand_degree(module.n(), &[res_infos.n(), a_infos.n(), key_infos.n(), tsk_infos.n()]);

        module
            .glwe_keyswitch_tmp_bytes(res_infos, a_infos, key_infos)
            .max(module.ggsw_expand_rows_assign_tmp_bytes(res_infos, tsk_infos))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ggsw_keyswitch_derived<BE, M, R, A, Rg: Ring>(
        module: &M,
        res: &mut R,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        tsk: &GGLWEToGGSWKeyPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend,
        M: ModuleN + GLWEKeyswitch<BE, Rg> + GGSWExpandRows<BE, Rg>,
        R: GGSWToBackendMut<BE, Rg> + GGSWInfos,
        A: GGSWToBackendRef<BE, Rg> + GGSWInfos,
    {
        let mut res_backend = res.to_backend_mut();
        let a_backend = a.to_backend_ref();

        assert!(res_backend.dnum() <= a_backend.dnum());
        assert_eq!(res_backend.k_digit(), a_backend.k_digit());
        assert_eq!(res_backend.base2k(), a_backend.base2k());
        assert!(
            scratch.available()
                >= ggsw_keyswitch_tmp_bytes_derived::<BE, _, _, _, _, _, Rg>(module, &res_backend, &a_backend, key, tsk),
            "scratch.available(): {} < GGSWKeyswitch::ggsw_keyswitch_tmp_bytes: {}",
            scratch.available(),
            ggsw_keyswitch_tmp_bytes_derived::<BE, _, _, _, _, _, Rg>(module, &res_backend, &a_backend, key, tsk)
        );

        crate::layouts::assert_no_row_offset("ggsw_keyswitch", &key);
        for row in 0..res_backend.dnum().into() {
            let mut res_at = res_backend.at_view_mut(row, 0);
            let a_at = a_backend.at_view(row, 0);
            module.glwe_keyswitch(&mut res_at, &a_at, &key.to_backend_ref(), &mut scratch.borrow());
        }

        module.ggsw_expand_rows_assign(&mut res_backend, tsk, scratch)
    }

    pub(crate) fn ggsw_keyswitch_assign_derived<BE, M, R, Rg: Ring>(
        module: &M,
        res: &mut R,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        tsk: &GGLWEToGGSWKeyPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend,
        M: ModuleN + GLWEKeyswitch<BE, Rg> + GGSWExpandRows<BE, Rg>,
        R: GGSWToBackendMut<BE, Rg> + GGSWInfos,
    {
        let mut res_backend = res.to_backend_mut();

        assert!(
            scratch.available()
                >= ggsw_keyswitch_tmp_bytes_derived::<BE, _, _, _, _, _, Rg>(module, &res_backend, &res_backend, key, tsk),
            "scratch.available(): {} < GGSWKeyswitch::ggsw_keyswitch_tmp_bytes: {}",
            scratch.available(),
            ggsw_keyswitch_tmp_bytes_derived::<BE, _, _, _, _, _, Rg>(module, &res_backend, &res_backend, key, tsk)
        );

        for row in 0..res_backend.dnum().into() {
            let mut res_at = res_backend.at_view_mut(row, 0);
            module.glwe_keyswitch_assign(&mut res_at, &key.to_backend_ref(), &mut scratch.borrow());
        }

        module.ggsw_expand_rows_assign(&mut res_backend, tsk, scratch)
    }
}
pub(crate) use ggsw::*;

mod gglwe_product {
    use std::ops::Range;

    use poulpy_hal::{
        api::{
            ScratchArenaTakeVecZnx, VecZnxAutomorphism, VecZnxDftAddAssign, VecZnxDftApply, VecZnxDftAutomorphism,
            VecZnxDftAutomorphismAddWithPlanTmpBytes, VecZnxGadgetDecompose, VecZnxGadgetDecomposeTmpBytes, VecZnxIdftNormalize,
            VecZnxIdftNormalizeTmpBytes,
        },
        layouts::{
            Backend, Module, Ring, ScratchArena, VecZnxBackendMut, VecZnxBackendRef, VecZnxDftBackendMut, VecZnxDftBackendRef,
            vec_znx_backend_ref_from_mut,
        },
    };

    use crate::{
        layouts::{
            GGLWEInfos, GGLWELayout, assert_gglwe_gadget_operands_from_dft, assert_gglwe_product_idft_normalize,
            assert_gglwe_product_idft_normalize_automorphism, assert_gglwe_products_sum, prepared::GGLWEPreparedBackendRef,
        },
        oep::{GGLWEProductDigitsStridedImpl, GGLWEProductRoundings},
        reference::keyswitching::glwe::{GGLWEProductReference, gglwe_product_idft_normalize_tmp_bytes_reference},
    };

    /// [`GGLWEProductDigitsStridedImpl::gglwe_product_idft_normalize`] with a witness, from its reference: the
    /// product into `res_dft`, the addends there, then `vec_znx_idft_normalize_columns` on each range of columns `witness`
    /// asks for, with what it takes of their roundings.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn gglwe_product_idft_normalize_witnessed_derived<BE, M, Rg: Ring>(
        module: &M,
        res: &mut VecZnxBackendMut<'_, BE, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_dft: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        a: &VecZnxDftBackendRef<'_, BE, Rg>,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        term_count: usize,
        addends: &[Option<(&VecZnxDftBackendRef<'_, BE, Rg>, usize)>],
        body: Option<(&VecZnxBackendRef<'_, BE, Rg>, usize)>,
        a_base2k: usize,
        witness: &mut dyn GGLWEProductRoundings<BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend,
        M: GGLWEProductReference<BE, Rg>
            + VecZnxDftAddAssign<BE, Rg>
            + VecZnxDftAutomorphism<BE, Rg>
            + VecZnxDftAutomorphismAddWithPlanTmpBytes
            + VecZnxIdftNormalize<BE, Rg>
            + VecZnxIdftNormalizeTmpBytes
            + VecZnxDftApply<BE, Rg>
            + VecZnxGadgetDecompose<BE, Rg>
            + VecZnxGadgetDecomposeTmpBytes,
    {
        assert_gglwe_product_idft_normalize("gglwe_product_idft_normalize", res, res_dft, a, key, addends, body);
        poulpy_hal::oep::check_rounding_parameters::<BE>(res.size(), res_base2k, res_k, a_base2k, false);
        assert!(
            scratch.available()
                >= gglwe_product_idft_normalize_tmp_bytes_reference(module, res.size(), res_dft.size(), a.size(), key),
            "gglwe_product_idft_normalize: scratch below its query"
        );
        module.gglwe_product_dft_reference(res_dft, a, key, term_count, &mut scratch.borrow());
        for (col, addend) in addends.iter().enumerate() {
            if let Some((addend, addend_col)) = addend {
                module.vec_znx_dft_add_assign(res_dft, col, addend, *addend_col);
            }
        }
        witness.round(res, res_dft.cols(), &mut |res, cols, taken, arena| {
            let mut run = |scratch: &mut ScratchArena<'_, BE>| {
                module.vec_znx_idft_normalize_columns(
                    cols.len(),
                    res,
                    res_base2k,
                    res_k,
                    res_offset,
                    cols.start,
                    res_dft,
                    cols.start,
                    a_base2k,
                    body_of::<BE, Rg>(body, &cols),
                    taken,
                    scratch,
                )
            };
            match arena {
                Some(mut arena) => run(&mut arena),
                None => run(&mut scratch.borrow()),
            }
        });
    }

    /// The body of a product step, which joins its column 0, as the addend of the columns `cols`.
    #[doc(hidden)]
    pub fn body_of<'a, 'b, BE: Backend, Rg: Ring>(
        body: Option<(&'a VecZnxBackendRef<'b, BE, Rg>, usize)>,
        cols: &Range<usize>,
    ) -> Option<(&'a VecZnxBackendRef<'b, BE, Rg>, Range<usize>)> {
        body.filter(|_| cols.contains(&0)).map(|(body, col)| (body, col..col + 1))
    }

    /// [`GGLWEProductDigitsStridedImpl::gglwe_gadget_operands_from_dft`] one source at a time.
    #[doc(hidden)]
    pub fn gglwe_gadget_operands_from_dft_derived<BE: GGLWEProductDigitsStridedImpl<Rg>, K: GGLWEInfos, Rg: Ring>(
        module: &Module<BE>,
        res: &mut [VecZnxDftBackendMut<'_, BE, Rg>],
        a: &mut [VecZnxDftBackendMut<'_, BE, Rg>],
        a_base2k: usize,
        key_infos: &K,
        output_size: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        Module<BE>: VecZnxDftApply<BE, Rg>
            + VecZnxIdftNormalize<BE, Rg>
            + VecZnxGadgetDecompose<BE, Rg>
            + VecZnxGadgetDecomposeTmpBytes
            + VecZnxIdftNormalizeTmpBytes,
    {
        assert_gglwe_gadget_operands_from_dft(res, a, a_base2k, key_infos, output_size);
        let a_size = a.iter().map(|a| a.size()).max().unwrap_or(0);
        assert!(
            scratch.available()
                >= crate::gadget::gglwe_gadget_dft_apply_from_dft_tmp_bytes::<BE, _, _>(module, a_size, output_size, key_infos),
            "gglwe_gadget_operands_from_dft: scratch below its query"
        );
        for (res, a) in res.iter_mut().zip(a) {
            crate::gadget::gglwe_gadget_dft_apply_from_dft(module, res, a, a_base2k, key_infos, output_size, scratch);
        }
    }

    /// Scratch of [`gglwe_product_idft_normalize_automorphism_derived`]: the normalized product, then the product.
    #[doc(hidden)]
    pub fn gglwe_product_idft_normalize_automorphism_tmp_bytes_derived<
        BE: GGLWEProductDigitsStridedImpl<Rg>,
        K: GGLWEInfos,
        Rg: Ring,
    >(
        module: &Module<BE>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize {
        let cols = key_infos.rank_out().as_usize() + 1;
        BE::scratch_aligned(BE::vec_znx_bytes_of(key_infos.n().as_usize(), cols, res_size))
            + BE::gglwe_product_idft_normalize_tmp_bytes(module, res_size, product_size, a_size, key_infos)
    }

    /// [`GGLWEProductDigitsStridedImpl::gglwe_product_idft_normalize_automorphism`] as
    /// [`GGLWEProductDigitsStridedImpl::gglwe_product_idft_normalize`] beside the destination, then the automorphism.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn gglwe_product_idft_normalize_automorphism_derived<BE: GGLWEProductDigitsStridedImpl<Rg>, Rg: Ring>(
        module: &Module<BE>,
        p: i64,
        res: &mut VecZnxBackendMut<'_, BE, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_dft: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        a: &VecZnxDftBackendRef<'_, BE, Rg>,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        body: Option<(&VecZnxBackendRef<'_, BE, Rg>, usize)>,
        a_base2k: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        Module<BE>: VecZnxAutomorphism<BE, Rg>,
    {
        assert_gglwe_product_idft_normalize_automorphism(p, res, res_dft, a, key, body);
        poulpy_hal::oep::check_rounding_parameters::<BE>(res.size(), res_base2k, res_k, a_base2k, false);
        assert!(
            scratch.available()
                >= gglwe_product_idft_normalize_automorphism_tmp_bytes_derived::<BE, _, Rg>(
                    module,
                    res.size(),
                    res_dft.size(),
                    a.size(),
                    key
                ),
            "gglwe_product_idft_normalize_automorphism: scratch below its query"
        );
        let (mut normalized, mut rest) = scratch
            .borrow()
            .take_vec_znx_scratch::<Rg>(res.n(), res_dft.cols(), res.size());
        BE::gglwe_product_idft_normalize(
            module,
            &mut normalized,
            res_base2k,
            res_k,
            0,
            res_dft,
            a,
            key,
            1,
            &[],
            body,
            a_base2k,
            None,
            &mut rest,
        );
        let normalized = vec_znx_backend_ref_from_mut::<BE, Rg>(&normalized);
        module.vec_znx_automorphism_columns(normalized.cols(), p, res, 0, &normalized, 0);
    }

    /// [`GGLWEProductDigitsStridedImpl::gglwe_product_idft_normalize`] on the items in order,
    /// every item and the scratch checked before the first write.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn gglwe_products_idft_normalize_derived<BE: GGLWEProductDigitsStridedImpl<Rg>, Rg: Ring>(
        module: &Module<BE>,
        res: &mut [VecZnxBackendMut<'_, BE, Rg>],
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_dft: &mut [VecZnxDftBackendMut<'_, BE, Rg>],
        a: &[VecZnxDftBackendRef<'_, BE, Rg>],
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        term_count: usize,
        addends: &[&[Option<(&VecZnxDftBackendRef<'_, BE, Rg>, usize)>]],
        body: &[Option<(&VecZnxBackendRef<'_, BE, Rg>, usize)>],
        a_base2k: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        assert!(
            res_dft.len() == res.len()
                && a.len() == res.len()
                && (addends.is_empty() || addends.len() == res.len())
                && body.len() == res.len(),
            "gglwe_products_idft_normalize: items of different lengths"
        );
        let addend = |i: usize| addends.get(i).copied().unwrap_or(&[]);
        let mut need = 0;
        for i in 0..res.len() {
            assert_gglwe_product_idft_normalize(
                "gglwe_products_idft_normalize",
                &res[i],
                &res_dft[i],
                &a[i],
                key,
                addend(i),
                body[i],
            );
            poulpy_hal::oep::check_rounding_parameters::<BE>(res[i].size(), res_base2k, res_k, a_base2k, false);
            need = need.max(BE::gglwe_product_idft_normalize_tmp_bytes(
                module,
                res[i].size(),
                res_dft[i].size(),
                a[i].size(),
                key,
            ));
        }
        assert!(
            scratch.available() >= need,
            "gglwe_products_idft_normalize: scratch below its query"
        );
        for (i, (res, res_dft)) in res.iter_mut().zip(res_dft.iter_mut()).enumerate() {
            BE::gglwe_product_idft_normalize(
                module,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_dft,
                &a[i],
                key,
                term_count,
                addend(i),
                body[i],
                a_base2k,
                None,
                scratch,
            );
        }
    }

    /// Scratch of [`gglwe_products_sum_derived`]: that of one [`GGLWEProductDigitsStridedImpl::gglwe_product_fused`],
    /// whatever the count.
    #[doc(hidden)]
    pub fn gglwe_products_sum_tmp_bytes_derived<BE: GGLWEProductDigitsStridedImpl<Rg>, K: GGLWEInfos, Rg: Ring>(
        module: &Module<BE>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize {
        BE::gglwe_product_fused_tmp_bytes(module, res_size, product_size, a_size, key_infos)
    }

    /// [`GGLWEProductDigitsStridedImpl::gglwe_product_fused`] of each term in order, the first storing or adding as
    /// `accumulate` says and the others adding. A wrapping override checks its full query first, then
    /// provides [`gglwe_products_sum_tmp_bytes_derived`] here after carving its own workspace.
    #[allow(clippy::too_many_arguments)]
    pub fn gglwe_products_sum_derived<BE: GGLWEProductDigitsStridedImpl<Rg>, Rg: Ring>(
        module: &Module<BE>,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        product_size: usize,
        a: &[&VecZnxDftBackendRef<'_, BE, Rg>],
        keys: &[&GGLWEPreparedBackendRef<'_, BE, Rg>],
        term_count: usize,
        accumulate: bool,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        gglwe_products_sum_with_query(
            module,
            res,
            product_size,
            a,
            keys,
            term_count,
            accumulate,
            scratch,
            gglwe_products_sum_tmp_bytes_derived::<BE, _, Rg>,
        );
    }

    /// The trait default checks the selected query, even if a backend overrides only that query.
    /// The exported fallback checks its own budget on the scratch left by the override.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gglwe_products_sum_with_query<BE: GGLWEProductDigitsStridedImpl<Rg>, Rg: Ring>(
        module: &Module<BE>,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        product_size: usize,
        a: &[&VecZnxDftBackendRef<'_, BE, Rg>],
        keys: &[&GGLWEPreparedBackendRef<'_, BE, Rg>],
        term_count: usize,
        accumulate: bool,
        scratch: &mut ScratchArena<'_, BE>,
        query: impl FnOnce(&Module<BE>, usize, usize, usize, &GGLWELayout) -> usize,
    ) {
        assert_gglwe_products_sum(module, res, product_size, a, keys, scratch, query);
        for (t, (&a, &key)) in a.iter().zip(keys).enumerate() {
            BE::gglwe_product_fused(
                module,
                res,
                product_size,
                a,
                key,
                term_count,
                &[],
                None,
                accumulate || t > 0,
                scratch,
            );
        }
    }
}
pub use gglwe_product::*;

mod glwe_sum {
    use poulpy_hal::layouts::{Module, Ring, ScratchArena, VecZnxDftBackendMut};

    use crate::{
        layouts::assert_glwe_keyswitch_dft_sum,
        layouts::{GGLWEInfos, GLWEInfos, GLWEToBackendRef, prepared::GGLWEPreparedBackendRef},
        oep::GLWEKeyswitchImpl,
    };

    /// Scratch of [`glwe_keyswitch_dft_sum_derived`]: one switch's.
    pub(crate) fn glwe_keyswitch_dft_sum_tmp_bytes_derived<BE: GLWEKeyswitchImpl<Rg>, A: GLWEInfos, K: GGLWEInfos, Rg: Ring>(
        module: &Module<BE>,
        res_size: usize,
        a_infos: &A,
        key_infos: &K,
    ) -> usize {
        BE::glwe_keyswitch_dft_tmp_bytes(module, res_size, a_infos, key_infos)
            .max(BE::glwe_keyswitch_dft_add_tmp_bytes(module, res_size, a_infos, key_infos))
    }

    /// [`GLWEKeyswitchImpl::glwe_keyswitch_dft`] of the first input unless accumulating and
    /// [`GLWEKeyswitchImpl::glwe_keyswitch_dft_add`] of each other, every input and the scratch
    /// checked before the first write.
    pub(crate) fn glwe_keyswitch_dft_sum_derived<BE: GLWEKeyswitchImpl<Rg>, A, Rg: Ring>(
        module: &Module<BE>,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        a: &[&A],
        keys: &[&GGLWEPreparedBackendRef<'_, BE, Rg>],
        accumulate: bool,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
    {
        assert_glwe_keyswitch_dft_sum(module, res, a, keys, scratch, BE::glwe_keyswitch_dft_sum_tmp_bytes);
        for (t, (&a, &key)) in a.iter().zip(keys).enumerate() {
            if t == 0 && !accumulate {
                BE::glwe_keyswitch_dft(module, res, a, key, scratch);
            } else {
                BE::glwe_keyswitch_dft_add(module, res, a, key, scratch);
            }
        }
    }
}
pub(crate) use glwe_sum::*;
