//! Registration of the `poulpy-core` extension points.
//!
//! Every family forwards to its reference body, which composes HAL methods,
//! except the step hooks, the products that have a fused kernel, and the
//! shifts in place of `core_shift`.

use poulpy_core::{
    GLWELeftOperand, GLWELeftOperandRef, GLWENormalize, ScratchArenaTakeGLWE,
    api::GLWEBytesOf,
    gadget::{
        cnv_offset_to_limb_offset, cnv_offset_to_plaintext_shift, gglwe_gadget_dft_apply,
        gglwe_gadget_dft_apply_from_dft_tmp_bytes, gglwe_gadget_dft_operand_size, gglwe_gadget_input_size,
        gglwe_product_output_size,
    },
    layouts::{
        Base2K, GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos, LWEInfos,
        assert_gglwe_gadget_operands_from_dft, assert_gglwe_product, assert_gglwe_product_from_dft,
        assert_gglwe_product_idft_normalize, assert_gglwe_product_idft_normalize_automorphism, assert_no_row_offset,
        digits_aligned, glwe_mul_plain_sum_layouts,
        prepared::{GGLWEPreparedBackendRef, GGLWEPreparedToBackendRef, GLWETensorKeyPreparedBackendRef},
    },
    oep::{
        GGLWEProductDigitsStridedImpl, GGLWEProductRoundings, body_of, gglwe_gadget_operands_from_dft_derived,
        gglwe_product_idft_normalize_automorphism_derived, gglwe_product_idft_normalize_witnessed_derived,
    },
    reference::{
        keyswitching::{GGLWEProductDigitsStridedReference, glwe::gglwe_product_limbs},
        operations::GLWETensoringReference,
    },
};
use poulpy_hal::{
    api::{ScratchArenaTakeVecZnx, ScratchArenaTakeVecZnxDft, VecZnxRsh},
    layouts::{
        Backend, CnvDftAccTerm, CnvPVecLToBackendRef, CnvPVecRToBackendRef, Module, Ring, ScratchArena, Standard,
        VecZnxBackendMut, VecZnxBackendRef, VecZnxDftBackendMut, VecZnxDftBackendRef, VecZnxDftToBackendMut,
        VecZnxDftToBackendRef, VecZnxToBackendMut, VecZnxToBackendRef, VmpPMatBackendRef, vec_znx_backend_ref_from_ref,
        vec_znx_dft_backend_ref_from_mut,
    },
    oep::{HalVecZnxDftImpl, check_rounding_parameters},
};

use crate::{
    NTT4x30Gpu,
    hal_impl::{
        column_ref, columns_mut, columns_ref, gglwe_product_digits_strided, gglwe_product_fused, gglwe_products_fused,
        idft_normalize_dft_chained,
    },
    module::handle,
    ntt4x30::AutomorphismPlan,
    runtime::GpuRuntime,
    znx::{Addend, CONST_TERMS, Column, ConstTerm, KERNEL_RADIX, normalize_products},
};

/// The body a key switch adds to the first column it normalizes.
fn first_addend<RT: GpuRuntime, R: Ring>(body: Option<(&VecZnxBackendRef<'_, NTT4x30Gpu<RT>, R>, usize)>) -> Option<Addend> {
    body.and_then(|(body, col)| column_ref(body, col)).map(Addend::First)
}

/// Whether [`product_with_inverse_head`] takes the product of `key` by an operand of `a_size` limbs into `cols` columns of
/// `res_size` limbs at degree `n`.
pub(crate) fn runs_inverse_head<RT: GpuRuntime, K: GGLWEInfos>(
    n: usize,
    cols: usize,
    res_size: usize,
    a_size: usize,
    key: &K,
) -> bool {
    key.stride() == 1 && a_size != 0 && res_size != 0 && crate::hal_impl::product_runs_inverse_head::<RT>(n, cols)
}

/// The gadget product of a rank-1 `key`, plus `addends`, into `res_dft`, with the first launch of its inverse transform:
/// `false`, with nothing written, for the shapes and degrees the launch does not take.
#[allow(clippy::type_complexity)]
pub(crate) fn product_with_inverse_head<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res_dft: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, R>,
    a: &VecZnxDftBackendRef<'_, NTT4x30Gpu<RT>, R>,
    key: &GGLWEPreparedBackendRef<'_, NTT4x30Gpu<RT>, R>,
    term_count: usize,
    addends: &[Option<(&VecZnxDftBackendRef<'_, NTT4x30Gpu<RT>, R>, usize)>],
) -> bool {
    let dsize = key.dsize().as_usize();
    let product_limbs = if dsize == 1 { 1 } else { gglwe_product_limbs(key, term_count) };
    let addend = |column: usize| addends.get(column).copied().flatten();
    runs_inverse_head::<RT, _>(res_dft.n(), res_dft.cols(), res_dft.size(), a.size(), key)
        && addends.len() <= 2
        && crate::hal_impl::gglwe_product_digits_strided_inverse(
            module,
            res_dft,
            a,
            dsize,
            product_limbs,
            key.data(),
            [addend(0), addend(1)],
        )
}

unsafe impl<RT: GpuRuntime, R: Ring> GGLWEProductDigitsStridedImpl<R> for NTT4x30Gpu<RT> {
    fn gglwe_product_digits_strided_tmp_bytes(
        _module: &Module<Self>,
        _res_size: usize,
        _a_cols: usize,
        _a_size: usize,
        _dsize: usize,
        _pmat_rows: usize,
        _pmat_cols_in: usize,
        _pmat_cols_out: usize,
        _pmat_size: usize,
    ) -> usize {
        0
    }

    fn gglwe_product_digits_strided(
        _module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        dsize: usize,
        product_limbs: usize,
        pmat: &VmpPMatBackendRef<'_, Self, R>,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        gglwe_product_digits_strided(res, a, dsize, product_limbs, pmat);
    }

    fn gglwe_product_fused_tmp_bytes<K>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, R>>::gglwe_product_fused_tmp_bytes_reference(
            module,
            res_size,
            product_size,
            a_size,
            key_infos,
        )
    }

    // One launch: the product adds, rotates and accumulates as it stores.
    fn gglwe_product_fused(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, R>,
        product_size: usize,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        key: &GGLWEPreparedBackendRef<'_, Self, R>,
        term_count: usize,
        addends: &[Option<(&VecZnxDftBackendRef<'_, Self, R>, usize)>],
        automorphism: Option<&AutomorphismPlan<R>>,
        accumulate: bool,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert_gglwe_product("gglwe_product_fused", res, product_size, a, key, addends);
        assert!(
            scratch.available()
                >= <Self as GGLWEProductDigitsStridedImpl<R>>::gglwe_product_fused_tmp_bytes(
                    module,
                    res.size(),
                    product_size,
                    a.size(),
                    key
                ),
            "gglwe_product_fused: scratch below its query"
        );
        // The kernel takes a dense key, a nonempty source and product, and up to two addends.
        if key.stride() != 1 || a.size() == 0 || product_size == 0 || addends.len() > 2 {
            return module.gglwe_product_fused_reference(
                res,
                product_size,
                a,
                key,
                term_count,
                addends,
                automorphism,
                accumulate,
                scratch,
            );
        }
        let dsize = key.dsize().as_usize();
        // One limb per digit is a plain vector-matrix product.
        let product_limbs = if dsize == 1 { 1 } else { gglwe_product_limbs(key, term_count) };
        let addend = |column: usize| addends.get(column).copied().flatten();
        gglwe_product_fused(
            res,
            product_size,
            a,
            dsize,
            product_limbs,
            key.data(),
            [addend(0), addend(1)],
            automorphism.map(AutomorphismPlan::substitution),
            accumulate,
        );
    }

    fn gglwe_gadget_operands_from_dft_tmp_bytes<K>(
        module: &Module<Self>,
        count: usize,
        a_size: usize,
        output_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        let single = gglwe_gadget_dft_apply_from_dft_tmp_bytes::<Self, _, _>(module, a_size, output_size, key_infos);
        if count < 2 || !digits_aligned(key_infos.base2k(), key_infos.k_digit()) {
            return single;
        }
        // The normalized limbs of every source.
        let (cols, limbs) = (key_infos.rank_in().as_usize(), count * a_size.min(output_size));
        single.max(Self::scratch_aligned(Self::vec_znx_bytes_of(module.n(), cols, limbs)))
    }

    // Digits of whole limbs are the normalized limbs themselves: the sources are transformed and normalized together.
    fn gglwe_gadget_operands_from_dft<K>(
        module: &Module<Self>,
        res: &mut [VecZnxDftBackendMut<'_, Self, R>],
        a: &mut [VecZnxDftBackendMut<'_, Self, R>],
        a_base2k: usize,
        key_infos: &K,
        output_size: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        K: GGLWEInfos,
    {
        assert_gglwe_gadget_operands_from_dft(res, a, a_base2k, key_infos, output_size);
        let a_size = a.iter().map(|a| a.size()).max().unwrap_or(0);
        assert!(
            scratch.available()
                >= <Self as GGLWEProductDigitsStridedImpl<R>>::gglwe_gadget_operands_from_dft_tmp_bytes(
                    module,
                    res.len(),
                    a_size,
                    output_size,
                    key_infos,
                ),
            "gglwe_gadget_operands_from_dft: scratch below its query"
        );
        // An operand wider than its digits is zeroed past them, one source at a time.
        let whole = digits_aligned(key_infos.base2k(), key_infos.k_digit())
            && res
                .iter()
                .zip(a.iter())
                .all(|(res, a)| res.size() == a.size().min(output_size));
        if !(whole && idft_normalize_dft_chained(module, res, a, a_base2k, scratch)) {
            gglwe_gadget_operands_from_dft_derived(module, res, a, a_base2k, key_infos, output_size, scratch);
        }
    }

    fn gglwe_products_from_dft_tmp_bytes<K>(
        module: &Module<Self>,
        count: usize,
        rank: usize,
        source_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        // The operands of every source side by side, and the work of laying them out together.
        let operand_size = gglwe_gadget_dft_operand_size(key_infos, source_size, key_infos.size());
        let operand = Self::scratch_aligned(Self::vec_znx_dft_bytes_of(module.n(), rank, operand_size));
        let operands_bytes = |count| {
            <Self as GGLWEProductDigitsStridedImpl<R>>::gglwe_gadget_operands_from_dft_tmp_bytes(
                module,
                count,
                source_size,
                key_infos.size(),
                key_infos,
            )
        };
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, R>>::gglwe_products_from_dft_tmp_bytes_reference(
            module,
            count,
            rank,
            source_size,
            key_infos,
        ) + count.saturating_sub(1) * operand
            + operands_bytes(count)
            - operands_bytes(1)
    }

    // The operands of the sources laid out side by side, then their products in launches of up
    // to `MANY_SOURCES`, each reading the key once.
    fn gglwe_products_from_dft(
        module: &Module<Self>,
        p: i64,
        term_count: usize,
        res: &mut [VecZnxDftBackendMut<'_, Self, R>],
        output_size: usize,
        accumulate: &[bool],
        sources: &mut [VecZnxDftBackendMut<'_, Self, R>],
        source_sizes: &[usize],
        source_base2k: usize,
        key: &GGLWEPreparedBackendRef<'_, Self, R>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        use poulpy_hal::api::ScratchArenaTakeVecZnxDft;
        assert!(
            sources.len() == res.len() && source_sizes.len() == res.len() && accumulate.len() == res.len(),
            "gglwe_products_from_dft: items of different lengths"
        );
        for i in 0..res.len() {
            assert_gglwe_product_from_dft(
                "gglwe_products_from_dft",
                &res[i],
                &sources[i],
                source_sizes[i],
                source_base2k,
                key,
                output_size,
            );
        }
        let Some(first) = res.first() else { return };
        let (n, rank) = (first.n(), first.cols() - 1);
        let source_size = source_sizes[0];
        assert!(
            scratch.available()
                >= <Self as GGLWEProductDigitsStridedImpl<R>>::gglwe_products_from_dft_tmp_bytes(
                    module,
                    res.len(),
                    rank,
                    source_size,
                    key
                ),
            "gglwe_products_from_dft: scratch below its query"
        );
        // The kernel takes a dense key, sources of one size and one accumulation for all.
        let alike = source_sizes.iter().all(|&size| size == source_size) && accumulate.iter().all(|&acc| acc == accumulate[0]);
        if key.stride() != 1 || res.len() < 2 || !alike {
            return module.gglwe_products_from_dft_reference(
                p,
                term_count,
                res,
                output_size,
                accumulate,
                sources,
                source_sizes,
                source_base2k,
                key,
                scratch,
            );
        }
        let output_size = output_size.min(key.size());
        let operand_size = gglwe_gadget_dft_operand_size(key, source_size, output_size);
        let (mut operands, mut rest) = scratch
            .borrow()
            .take_vec_znx_dft_slice_scratch(n, res.len(), rank, operand_size);
        let mut sources: Vec<VecZnxDftBackendMut<'_, Self, R>> = sources
            .iter_mut()
            .map(|source| source.with_limb_range_mut(0, source_size))
            .collect();
        let mut operands: Vec<VecZnxDftBackendMut<'_, Self, R>> =
            operands.iter_mut().map(|operand| operand.to_backend_mut()).collect();
        <Self as GGLWEProductDigitsStridedImpl<R>>::gglwe_gadget_operands_from_dft(
            module,
            &mut operands,
            &mut sources,
            source_base2k,
            key,
            output_size,
            &mut rest,
        );
        let operands: Vec<VecZnxDftBackendRef<'_, Self, R>> = operands
            .iter()
            .map(|operand| vec_znx_dft_backend_ref_from_mut(operand))
            .collect();
        let bodies: Vec<VecZnxDftBackendRef<'_, Self, R>> = sources.iter().map(vec_znx_dft_backend_ref_from_mut).collect();
        let dsize = key.dsize().as_usize();
        let product_limbs = if dsize == 1 { 1 } else { gglwe_product_limbs(key, term_count) };
        // The identity stores without a rotation; one plan serves every source.
        let plan = (p != 1).then(|| <Self as HalVecZnxDftImpl<R>>::vec_znx_dft_automorphism_plan(module, n, p));
        let mut body_refs: Vec<&VecZnxDftBackendRef<'_, Self, R>> = Vec::with_capacity(crate::ntt4x30::MANY_SOURCES);
        let mut start = 0;
        while start < res.len() {
            let end = (start + crate::ntt4x30::MANY_SOURCES).min(res.len());
            body_refs.clear();
            body_refs.extend(&bodies[start..end]);
            let launched = end - start >= 2
                && gglwe_products_fused(
                    &mut res[start..end],
                    output_size,
                    &operands[start..end],
                    dsize,
                    product_limbs,
                    key.data(),
                    Some(&body_refs[..]),
                    plan.as_ref().map(AutomorphismPlan::substitution),
                    accumulate[0],
                );
            if !launched {
                for i in start..end {
                    Self::gglwe_product_fused(
                        module,
                        &mut res[i],
                        output_size,
                        &operands[i],
                        key,
                        term_count,
                        &[Some((&bodies[i], 0))],
                        plan.as_ref(),
                        accumulate[i],
                        &mut rest,
                    );
                }
            }
            start = end;
        }
    }

    fn gglwe_product_idft_normalize_tmp_bytes<K>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, R>>::gglwe_product_idft_normalize_tmp_bytes_reference(
            module,
            res_size,
            product_size,
            a_size,
            key_infos,
        )
    }

    // At rank 1 and the kernel's radices, the product runs the first inverse launch of its
    // result, one launch the remaining ones of both columns, and one their normalization, which also
    // hands over what a witness takes of their roundings.
    fn gglwe_product_idft_normalize(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_dft: &mut VecZnxDftBackendMut<'_, Self, R>,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        key: &GGLWEPreparedBackendRef<'_, Self, R>,
        term_count: usize,
        addends: &[Option<(&VecZnxDftBackendRef<'_, Self, R>, usize)>],
        body: Option<(&VecZnxBackendRef<'_, Self, R>, usize)>,
        a_base2k: usize,
        witness: Option<&mut dyn GGLWEProductRoundings<Self, R>>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert_gglwe_product_idft_normalize("gglwe_product_idft_normalize", res, res_dft, a, key, addends, body);
        check_rounding_parameters::<Self>(res.size(), res_base2k, res_k, a_base2k, false);
        assert!(
            scratch.available()
                >= <Self as GGLWEProductDigitsStridedImpl<R>>::gglwe_product_idft_normalize_tmp_bytes(
                    module,
                    res.size(),
                    res_dft.size(),
                    a.size(),
                    key
                ),
            "gglwe_product_idft_normalize: scratch below its query"
        );
        let fused = res_base2k <= KERNEL_RADIX
            && a_base2k <= KERNEL_RADIX
            && product_with_inverse_head(module, res_dft, a, key, term_count, addends);
        if !fused {
            // A dense key's product adds to each of its columns in the launch that forms them.
            let added = addends.iter().any(Option::is_some) && addends.len() <= 2;
            if added && witness.is_none() && key.stride() == 1 && a.size() != 0 && res_dft.size() != 0 {
                let dsize = key.dsize().as_usize();
                let addend = |column: usize| addends.get(column).copied().flatten();
                let size = res_dft.size();
                gglwe_product_fused(
                    res_dft,
                    size,
                    a,
                    dsize,
                    if dsize == 1 { 1 } else { gglwe_product_limbs(key, term_count) },
                    key.data(),
                    [addend(0), addend(1)],
                    None,
                    false,
                );
                let body = body.map(|(body, col)| (body, col..col + 1));
                let cols = res_dft.cols();
                <Self as HalVecZnxDftImpl<R>>::vec_znx_idft_normalize(
                    module,
                    cols,
                    res,
                    res_base2k,
                    res_k,
                    res_offset,
                    0,
                    res_dft,
                    0,
                    a_base2k,
                    body,
                    &mut [],
                    scratch,
                );
                return;
            }
            return match witness {
                None => module.gglwe_product_idft_normalize_reference(
                    res, res_base2k, res_k, res_offset, res_dft, a, key, term_count, addends, body, a_base2k, scratch,
                ),
                Some(witness) => gglwe_product_idft_normalize_witnessed_derived(
                    module, res, res_base2k, res_k, res_offset, res_dft, a, key, term_count, addends, body, a_base2k, witness,
                    scratch,
                ),
            };
        }
        // The remaining inverse launches of both columns are one.
        crate::hal_impl::idft_tail(module, res_dft);
        let Some(witness) = witness else {
            crate::hal_impl::idft_normalize_columns_after_inverse(
                module,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_dft,
                a_base2k,
                first_addend(body),
                None,
            );
            return;
        };
        witness.round(res, res_dft.cols(), &mut |res, cols, taken, arena| {
            let run = |scratch: &mut ScratchArena<'_, Self>| {
                let body = body_of::<Self, R>(body, &cols);
                crate::hal_impl::idft_normalize_columns_after_tail(
                    module, cols, res, res_base2k, res_k, res_offset, res_dft, a_base2k, body, taken, scratch,
                )
            };
            match arena {
                Some(mut arena) => run(&mut arena),
                None => run(&mut scratch.borrow()),
            }
        });
    }

    // Over the standard ring the launch that normalizes writes each digit where the automorphism takes it.
    fn gglwe_product_idft_normalize_automorphism(
        module: &Module<Self>,
        p: i64,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_base2k: usize,
        res_k: usize,
        res_dft: &mut VecZnxDftBackendMut<'_, Self, R>,
        a: &VecZnxDftBackendRef<'_, Self, R>,
        key: &GGLWEPreparedBackendRef<'_, Self, R>,
        body: Option<(&VecZnxBackendRef<'_, Self, R>, usize)>,
        a_base2k: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert_gglwe_product_idft_normalize_automorphism(p, res, res_dft, a, key, body);
        check_rounding_parameters::<Self>(res.size(), res_base2k, res_k, a_base2k, false);
        assert!(
            scratch.available()
                >= <Self as GGLWEProductDigitsStridedImpl<R>>::gglwe_product_idft_normalize_automorphism_tmp_bytes(
                    module,
                    res.size(),
                    res_dft.size(),
                    a.size(),
                    key
                ),
            "gglwe_product_idft_normalize_automorphism: scratch below its query"
        );
        let fused = R::CYCLOTOMIC_ORDER_FACTOR == 2
            && res_base2k <= KERNEL_RADIX
            && a_base2k <= KERNEL_RADIX
            && product_with_inverse_head(module, res_dft, a, key, 1, &[]);
        if !fused {
            return gglwe_product_idft_normalize_automorphism_derived(
                module, p, res, res_base2k, res_k, res_dft, a, key, body, a_base2k, scratch,
            );
        }
        crate::hal_impl::idft_tail(module, res_dft);
        crate::hal_impl::idft_normalize_columns_after_inverse(
            module,
            res,
            res_base2k,
            res_k,
            0,
            res_dft,
            a_base2k,
            first_addend(body),
            Some(p),
        );
    }

    // The sources of one key in launches of up to `MANY_SOURCES` that read the key once and run
    // the first inverse launch; each result then takes one launch for the remaining ones of both
    // its columns, and one for their normalization.
    fn gglwe_products_idft_normalize(
        module: &Module<Self>,
        res: &mut [VecZnxBackendMut<'_, Self, R>],
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_dft: &mut [VecZnxDftBackendMut<'_, Self, R>],
        a: &[VecZnxDftBackendRef<'_, Self, R>],
        key: &GGLWEPreparedBackendRef<'_, Self, R>,
        term_count: usize,
        addends: &[&[Option<(&VecZnxDftBackendRef<'_, Self, R>, usize)>]],
        body: &[Option<(&VecZnxBackendRef<'_, Self, R>, usize)>],
        a_base2k: usize,
        scratch: &mut ScratchArena<'_, Self>,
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
            check_rounding_parameters::<Self>(res[i].size(), res_base2k, res_k, a_base2k, false);
            need = need.max(
                <Self as GGLWEProductDigitsStridedImpl<R>>::gglwe_product_idft_normalize_tmp_bytes(
                    module,
                    res[i].size(),
                    res_dft[i].size(),
                    a[i].size(),
                    key,
                ),
            );
        }
        assert!(
            scratch.available() >= need,
            "gglwe_products_idft_normalize: scratch below its query"
        );
        let dsize = key.dsize().as_usize();
        let product_limbs = if dsize == 1 { 1 } else { gglwe_product_limbs(key, term_count) };
        let plain = key.stride() == 1
            && res_base2k <= KERNEL_RADIX
            && a_base2k <= KERNEL_RADIX
            && res_dft.iter().all(|res_dft| res_dft.cols() == 2)
            && addends.iter().all(|item| item.iter().all(Option::is_none));
        let mut start = 0;
        while start < res.len() {
            let end = (start + crate::ntt4x30::MANY_SOURCES).min(res.len());
            let launched = plain
                && end - start >= 2
                && crate::hal_impl::gglwe_products_digits_strided_inverse(
                    module,
                    &mut res_dft[start..end],
                    &a[start..end],
                    dsize,
                    product_limbs,
                    key.data(),
                );
            if launched {
                for i in start..end {
                    // One launch per result, not one for the group: the results of four sources outgrow the L2,
                    // and after one launch over them all their normalizations read them back from DRAM.
                    crate::hal_impl::idft_tail(module, &mut res_dft[i]);
                    crate::hal_impl::idft_normalize_columns_after_inverse(
                        module,
                        &mut res[i],
                        res_base2k,
                        res_k,
                        res_offset,
                        &mut res_dft[i],
                        a_base2k,
                        first_addend(body[i]),
                        None,
                    );
                }
            } else {
                for i in start..end {
                    Self::gglwe_product_idft_normalize(
                        module,
                        &mut res[i],
                        res_base2k,
                        res_k,
                        res_offset,
                        &mut res_dft[i],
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
            start = end;
        }
    }
}

/// Scratch of the constants of degree `b_n` [`const_mul_plain_sum`] shifts, all at once.
pub(crate) fn const_mul_plain_sum_tmp_bytes<RT: GpuRuntime>(module: &Module<NTT4x30Gpu<RT>>, b_n: usize, b_size: usize) -> usize {
    use poulpy_hal::{api::VecZnxRshTmpBytes, layouts::Backend};
    NTT4x30Gpu::<RT>::scratch_aligned(NTT4x30Gpu::<RT>::vec_znx_bytes_of(b_n, CONST_TERMS, b_size + 1))
        + module.vec_znx_rsh_tmp_bytes(b_size + 1)
}

/// The degrees of the constants [`const_mul_plain_sum`] takes: 1, and 2, the complex constants of the standard ring.
pub(crate) const CONST_DEGREES: std::ops::RangeInclusive<usize> = 1..=2;

/// `GLWEMulPlainImpl::glwe_mul_plain_sum` by constants all of degree 1, or all of degree 2 over the standard ring,
/// each left operand rotated by the entry of `rotations`, below twice the degree and zero over the
/// conjugate-invariant ring: one launch sums the terms of every column as it normalizes them, each operand at the
/// limbs the reference reads. A constant of degree 2 is `b0 + b1 * X^(n/2)`: the launch reads the ciphertext a second
/// time, rotated by half its degree.
///
/// A sub-limb shift all the terms share is taken by the normalization ([`folded_shift`]). Otherwise the constants are
/// first shifted by `vec_znx_rsh`, side by side in `scratch`, and summed into an accumulator of `acc_size` limbs.
/// Returns `false`, having written nothing but `scratch`, for constants of other or of several degrees, of degree 2
/// over the conjugate-invariant ring, more terms than one launch takes, a radix the kernel does not handle, a prepared
/// left operand, a ciphertext whose flag is clear, operands without storage or a destination that overlaps one of them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn const_mul_plain_sum<RT: GpuRuntime, R, A, B, Rg: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res: &mut R,
    a: &[&A],
    rotations: &[u32],
    b: &[&B],
    offsets: &[usize],
    acc_size: usize,
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) -> bool
where
    R: GLWEToBackendMut<NTT4x30Gpu<RT>, Rg> + GLWEInfos,
    A: GLWELeftOperandRef<NTT4x30Gpu<RT>, Rg>,
    B: GLWEToBackendRef<NTT4x30Gpu<RT>, Rg> + IntPolyInfos + GLWEInfos,
{
    let (base2k, res_k) = (res.base2k().as_usize(), res.k().as_usize());
    // A prepared operand is refused here, before a launch shifts the constants.
    let ciphertexts = a
        .iter()
        .all(|a| matches!(a.to_left_operand(), GLWELeftOperand::Ciphertext(a) if a.is_canonical()));
    let b_n = b.first().map_or(1, |b| b.n().as_usize());
    // `X^(n/2)` is a rotation by half the degree on the standard ring only.
    let rotates = b_n == 1 || (res.n().as_usize() >= 2 && !handle(module).tables::<Rg>().invariant());
    let one_degree = CONST_DEGREES.contains(&b_n) && b.iter().all(|b| b.n().as_usize() == b_n);
    if a.len() > CONST_TERMS || base2k > KERNEL_RADIX || !ciphertexts || !one_degree || !rotates {
        return false;
    }
    // The limbs the reference reads: a plaintext's encoded ones and a ciphertext's live ones.
    let encoded = |t: usize| b[t].encoded_k().as_usize().div_ceil(base2k);
    let left = |t: usize| match a[t].to_left_operand() {
        GLWELeftOperand::Ciphertext(a) => {
            poulpy_hal::layouts::assert_dense(a.data(), "cnv_by_const_apply");
            columns_ref(a.data()).map(|mut c| {
                c.first.size = a.size();
                c
            })
        }
        GLWELeftOperand::Prepared(_) => None,
    };
    let mut splits = [(0usize, 0usize); CONST_TERMS];
    for (split, &offset) in splits.iter_mut().zip(offsets) {
        *split = cnv_offset_to_plaintext_shift(offset, base2k);
    }
    let splits = &mut splits[..a.len()];
    // A constant whose flag is clear can weigh more than one, which the shift reduces and the sum does not.
    let folded = b
        .iter()
        .all(|b| b.to_backend_ref().is_canonical())
        .then(|| folded_shift(splits, base2k))
        .flatten();
    let offset = folded.unwrap_or(0);
    let b_size = (0..b.len()).map(encoded).max().unwrap_or(0);
    // No column when no constant is shifted.
    let (mut shifted, mut scratch) =
        scratch
            .borrow()
            .take_vec_znx_scratch(b_n, if folded.is_some() { 0 } else { a.len() }, b_size + 1);
    let shift = |t: usize| if folded.is_some() { 0 } else { splits[t].0 };
    for (t, b) in b.iter().enumerate() {
        if shift(t) != 0 {
            let b = b.to_backend_ref();
            module.vec_znx_rsh(
                1,
                base2k,
                shift(t),
                &mut shifted.to_backend_mut(),
                t,
                &vec_znx_backend_ref_from_ref::<NTT4x30Gpu<RT>, Rg>(b.data()).window_limbs(0, 1, encoded(t)),
                0,
                &mut scratch.borrow(),
            );
        }
    }
    let shifted = shifted.to_backend_ref();
    let constant = |t: usize| match shift(t) {
        0 => {
            let b = b[t].to_backend_ref();
            // A shifted term's constant is read through `vec_znx_rsh`, which takes windows, as the reference does.
            if splits[t].0 == 0 {
                poulpy_hal::layouts::assert_dense(b.data(), "cnv_by_const_apply");
            }
            column_ref(b.data(), 0).map(|c| Column { size: encoded(t), ..c })
        }
        _ => column_ref(&shifted, t).map(|c| Column {
            size: encoded(t) + 1,
            ..c
        }),
    };
    let mut terms: Vec<ConstTerm> = Vec::with_capacity(a.len());
    for (t, &rotation) in rotations.iter().enumerate() {
        if let (Some(a), Some(b)) = (left(t), constant(t)) {
            terms.push(ConstTerm {
                a,
                b,
                offset: splits[t].1,
                rotation,
            });
        }
    }
    let res_bk = res.to_backend_mut();
    let Some(columns) = columns_mut(res_bk.data()).filter(|_| terms.len() == a.len()) else {
        return false;
    };
    // The normalization reads the sum as it forms it: the destination is apart from the operands.
    let apart = terms
        .iter()
        .all(|term| !term.a.first.binding.overlaps(&columns.first.binding) && !term.b.binding.overlaps(&columns.first.binding));
    if !apart {
        return false;
    }
    let limbs = |term: &ConstTerm| (term.a.first.size + term.b.size).saturating_sub(1 + term.offset).max(1);
    let size = match folded {
        Some(_) => terms.iter().map(limbs).max().unwrap_or(1),
        None => acc_size,
    };
    normalize_products::<RT>(&columns, base2k, res_k, offset, &terms, size, base2k);
    res.set_canonical(true);
    true
}

/// The offset of the normalization that stands for the shift `splits` share, `None` when they share none, each limb
/// offset of `splits` being moved to the products it reads: the limbs a shift by less than a limb leaves out weigh an
/// integer only once they are shifted, so a product by an unshifted constant starts one limb sooner.
fn folded_shift(splits: &mut [(usize, usize)], base2k: usize) -> Option<i64> {
    let shift = splits.first()?.0;
    if splits.iter().any(|split| split.0 != shift) {
        return None;
    }
    if shift == 0 {
        return Some(0);
    }
    if splits.iter().all(|split| split.1 == 0) {
        return Some(-(shift as i64));
    }
    if splits.iter().any(|split| split.1 == 0) {
        return None;
    }
    for split in splits {
        split.1 -= 1;
    }
    Some((base2k - shift) as i64)
}

/// Scratch of [`const_mul_monomial_sum`]: the normalized ciphertext beside that of the sum.
pub(crate) fn const_mul_monomial_sum_tmp_bytes<RT: GpuRuntime, A: GLWEInfos>(
    module: &Module<NTT4x30Gpu<RT>>,
    a: &A,
    b_size: usize,
) -> usize
where
    Module<NTT4x30Gpu<RT>>: GLWENormalize<NTT4x30Gpu<RT>>,
{
    NTT4x30Gpu::<RT>::scratch_aligned(module.glwe_bytes_of_from_infos(a))
        + const_mul_plain_sum_tmp_bytes(module, 1, b_size).max(GLWENormalize::<_, Standard>::glwe_normalize_tmp_bytes(module))
}

/// Whether [`const_mul_monomial_sum`] takes `terms` coefficients into `res`, for its query and its body: no more terms
/// than one launch takes, a radix the kernel handles and a result with limbs.
pub(crate) fn monomial_sum_fused<R: GLWEInfos>(res: &R, terms: usize) -> bool {
    (1..=CONST_TERMS).contains(&terms) && res.base2k().as_usize() <= KERNEL_RADIX && res.size() > 0
}

/// `GLWEMulMonomialSumImpl::glwe_mul_monomial_sum`, on operands it accepts and [`monomial_sum_fused`] takes, by the launch of
/// [`const_mul_plain_sum`]: the terms read one ciphertext, each at its rotation, normalized into `scratch` first when
/// its flag is clear.
///
/// # Panics
///
/// For a ciphertext or a coefficient without limbs, as the derived body.
pub(crate) fn const_mul_monomial_sum<RT: GpuRuntime, R, A, B>(
    module: &Module<NTT4x30Gpu<RT>>,
    cnv_offset: usize,
    res: &mut R,
    a: &A,
    exponents: &[usize],
    b: &[&B],
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) where
    R: GLWEToBackendMut<NTT4x30Gpu<RT>> + GLWEInfos,
    A: GLWEToBackendRef<NTT4x30Gpu<RT>> + GLWEInfos,
    B: GLWEToBackendRef<NTT4x30Gpu<RT>> + IntPolyInfos + GLWEInfos,
    Module<NTT4x30Gpu<RT>>: GLWENormalize<NTT4x30Gpu<RT>>,
{
    let (mut normalized, mut scratch) = scratch.borrow().take_glwe_scratch(a);
    let a = if a.is_canonical() {
        a.to_backend_ref()
    } else {
        module.glwe_normalize(&mut normalized, a, &mut scratch.borrow());
        normalized.to_backend_ref()
    };
    let terms = b.len();
    let mut rotations = [0u32; CONST_TERMS];
    for (rotation, exponent) in rotations.iter_mut().zip(exponents) {
        *rotation = (exponent % (2 * a.n().as_usize())) as u32;
    }
    let a = &a;
    let (operands, offsets) = ([&a; CONST_TERMS], [cnv_offset; CONST_TERMS]);
    let (.., acc_size) =
        glwe_mul_plain_sum_layouts::<NTT4x30Gpu<RT>, _, _, _, Standard>(res, &operands[..terms], b, &offsets[..terms]);
    let launched = const_mul_plain_sum::<RT, _, _, _, Standard>(
        module,
        res,
        &operands[..terms],
        &rotations[..terms],
        b,
        &offsets[..terms],
        acc_size,
        &mut scratch,
    );
    assert!(launched, "glwe_mul_monomial_sum: an operand without limbs");
}

/// Scratch of [`mul_prepared_plain_sum`]: the sums of every column, then what the inverse transform with
/// normalization takes.
pub(crate) fn mul_prepared_plain_sum_tmp_bytes<RT: GpuRuntime, R: GLWEInfos, Rg: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res: &R,
    a_size: usize,
    b_size: usize,
) -> usize {
    type BE<RT> = NTT4x30Gpu<RT>;
    let (n, cols, size) = (res.n().as_usize(), res.rank().as_usize() + 1, a_size + b_size);
    BE::<RT>::scratch_aligned(BE::<RT>::vec_znx_dft_bytes_of(n, cols, size))
        + <BE<RT> as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_tmp_bytes(module, res.size(), size)
}

/// `glwe_mul_prepared_plain_sum` of operands it has checked, within [`mul_prepared_plain_sum_tmp_bytes`]: the sums of
/// every column, then their inverse transform and normalization over every column.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mul_prepared_plain_sum<RT: GpuRuntime, R, AP, BP, Rg: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    cnv_offset: usize,
    res: &mut R,
    a: &[&AP],
    a_size: usize,
    b: &[&BP],
    b_size: usize,
    galois: &[i64],
    base2k: Base2K,
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) where
    R: GLWEToBackendMut<NTT4x30Gpu<RT>, Rg> + GLWEInfos,
    AP: CnvPVecLToBackendRef<NTT4x30Gpu<RT>, Rg>,
    BP: CnvPVecRToBackendRef<NTT4x30Gpu<RT>, Rg>,
{
    let (n, cols) = (res.n().as_usize(), res.rank().as_usize() + 1);
    let (res_base2k, res_k, base2k) = (res.base2k().as_usize(), res.k().as_usize(), base2k.as_usize());
    let (cnv_offset_hi, cnv_offset_lo) = cnv_offset_to_limb_offset(cnv_offset, base2k);
    let (mut sums, mut rest) = scratch
        .borrow()
        .take_vec_znx_dft_scratch::<Rg>(n, cols, a_size + b_size - cnv_offset_hi);
    mul_prepared_plain_sum_dft(module, cnv_offset_hi, &mut sums, a, b, galois, false);
    res.set_canonical(true);
    <NTT4x30Gpu<RT> as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize(
        module,
        cols,
        res.to_backend_mut().data_mut(),
        res_base2k,
        res_k,
        cnv_offset_lo,
        0,
        &mut sums,
        0,
        base2k,
        None,
        &mut [],
        &mut rest,
    );
}

/// `glwe_tensor_relinearize_reference` of a rank-1 key at the radix of `a`, whose gadget product runs the first launch of
/// its inverse transform, by one launch that normalizes both columns with those of `a` added. Returns `false`, having done
/// nothing, for the other operands.
pub(crate) fn tensor_relinearize<RT: GpuRuntime, R, A, Rg: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    res: &mut R,
    a: &A,
    tsk: &GLWETensorKeyPreparedBackendRef<'_, NTT4x30Gpu<RT>, Rg>,
    scratch: &mut ScratchArena<'_, NTT4x30Gpu<RT>>,
) -> bool
where
    R: GLWEToBackendMut<NTT4x30Gpu<RT>, Rg> + GLWEInfos,
    A: GLWEToBackendRef<NTT4x30Gpu<RT>, Rg> + GLWEInfos,
    Module<NTT4x30Gpu<RT>>: GLWETensoringReference<NTT4x30Gpu<RT>, Rg>,
{
    let (n, cols) = (res.n().as_usize(), tsk.rank_out().as_usize() + 1);
    let (res_base2k, res_k, base2k) = (res.base2k().as_usize(), res.k().as_usize(), tsk.base2k());
    let output_size = gglwe_product_output_size(res, a, tsk);
    let a_size = a.k().div_ceil(base2k) as usize;
    let operand_size = gglwe_gadget_input_size(base2k, tsk.k_digit(), tsk.dnum(), a.k(), a_size);
    if a.base2k() != base2k
        || res_base2k > KERNEL_RADIX
        || base2k.as_usize() > KERNEL_RADIX
        || !runs_inverse_head::<RT, _>(n, cols, output_size, operand_size, tsk)
    {
        return false;
    }
    let bytes = module.glwe_tensor_relinearize_tmp_bytes_reference(res, a, tsk);
    assert!(
        scratch.available() >= bytes,
        "scratch.available(): {} < GLWETensoring::glwe_tensor_relinearize_tmp_bytes: {bytes}",
        scratch.available(),
    );
    assert_eq!(res.rank(), tsk.rank_out());
    assert_eq!(a.rank(), tsk.rank_out());
    assert_no_row_offset("glwe_tensor_relinearize", tsk);
    check_rounding_parameters::<NTT4x30Gpu<RT>>(res.size(), res_base2k, res_k, base2k.as_usize(), false);
    let (a, key) = (a.to_backend_ref(), tsk.to_backend_ref());
    let (mut a_dft, mut rest) = scratch.borrow().take_vec_znx_dft_scratch::<Rg>(n, 1, operand_size);
    gglwe_gadget_dft_apply(
        module,
        1,
        &mut a_dft,
        0,
        a.data(),
        cols,
        base2k,
        tsk.k_digit(),
        tsk.dnum(),
        a.k(),
        &mut rest.borrow(),
    );
    let (mut res_dft, _) = rest.take_vec_znx_dft_scratch::<Rg>(n, cols, output_size);
    let a_dft = a_dft.to_backend_ref();
    assert_gglwe_product("glwe_tensor_relinearize", &res_dft, output_size, &a_dft, &key, &[]);
    assert!(
        product_with_inverse_head(module, &mut res_dft, &a_dft, &key, 1, &[]),
        "the product runs the inverse head of the shapes it accepts"
    );
    crate::hal_impl::idft_tail(module, &mut res_dft);
    res.set_canonical(true);
    crate::hal_impl::idft_normalize_columns_after_inverse(
        module,
        res.to_backend_mut().data_mut(),
        res_base2k,
        res_k,
        0,
        &mut res_dft,
        base2k.as_usize(),
        columns_ref(a.data()).map(Addend::Every),
        None,
    );
    true
}

/// The sums of `glwe_mul_prepared_plain_sum_dft` over operands it has checked, `cnv_offset_hi` the limbs dropped, added to
/// `res` with `accumulate`.
pub(crate) fn mul_prepared_plain_sum_dft<RT: GpuRuntime, AP, BP, Rg: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    cnv_offset_hi: usize,
    res: &mut VecZnxDftBackendMut<'_, NTT4x30Gpu<RT>, Rg>,
    a: &[&AP],
    b: &[&BP],
    galois: &[i64],
    accumulate: bool,
) where
    AP: CnvPVecLToBackendRef<NTT4x30Gpu<RT>, Rg>,
    BP: CnvPVecRToBackendRef<NTT4x30Gpu<RT>, Rg>,
{
    let terms: Vec<_> = a
        .iter()
        .zip(b)
        .zip(galois)
        .map(|((a, b), &b_galois)| CnvDftAccTerm {
            a: a.to_backend_ref(),
            a_col: 0,
            b: b.to_backend_ref(),
            b_col: 0,
            b_galois,
        })
        .collect();
    crate::hal_impl::sum_columns(module, res.cols(), cnv_offset_hi, res, 0, &terms, accumulate);
}

/// `GLWEMulPlainImpl` as `poulpy_core::impl_glwe_mul_plain_reference_full!`
/// registers it, with products by constants of degree 1 or 2 summed as each column is normalized.
macro_rules! impl_mul_plain {
    ($be:ty) => {
        impl_mul_plain!($be, ::poulpy_hal::layouts::Standard);
        impl_mul_plain!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        unsafe impl ::poulpy_core::oep::GLWEMulPlainImpl<$ring> for $be {
            fn glwe_mul_plain_tmp_bytes<R, A, B>(module: &::poulpy_hal::layouts::Module<$be>, res: &R, a: &A, b: &B) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWEMulPlainReference<$be, $ring>>::glwe_mul_plain_tmp_bytes_reference::<R, A, B>(module, res, a, b)
            }

            fn glwe_mul_plain<R, A, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                a: &A,
                b: &B,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring>
                    + ::poulpy_core::layouts::IntPolyInfos
                    + ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWEMulPlainReference<$be, $ring>>::glwe_mul_plain_reference::<R, A, B>(module, cnv_offset, res, a, b, scratch)
            }

            fn glwe_mul_plain_assign<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                a: &A,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring>
                    + ::poulpy_core::layouts::IntPolyInfos
                    + ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWEMulPlainReference<$be, $ring>>::glwe_mul_plain_assign_reference::<R, A>(module, cnv_offset, res, a, scratch)
            }

            fn glwe_mul_plain_sum_tmp_bytes<R, A, B>(module: &::poulpy_hal::layouts::Module<$be>, res: &R, a: &A, b: &B) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::IntPolyInfos + ::poulpy_core::layouts::GLWEInfos,
            {
                let reference = <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWEMulPlainReference<$be, $ring>>::glwe_mul_plain_sum_tmp_bytes_reference::<R, A, B>(module, res, a, b);
                if $crate::core_impl::CONST_DEGREES.contains(&b.n().as_usize()) {
                    let encoded = ::poulpy_core::layouts::IntPolyInfos::encoded_k(b).as_usize().div_ceil(b.base2k().as_usize());
                    reference.max($crate::core_impl::const_mul_plain_sum_tmp_bytes(module, b.n().as_usize(), encoded))
                } else {
                    reference
                }
            }

            fn glwe_mul_plain_sum<R, A, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                a: &[&A],
                b: &[&B],
                offsets: &[usize],
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::GLWELeftOperandRef<$be, $ring>,
                B: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring>
                    + ::poulpy_core::layouts::IntPolyInfos
                    + ::poulpy_core::layouts::GLWEInfos,
            {
                ::poulpy_core::layouts::assert_glwe_mul_plain_sum(module, res, a, b, offsets);
                let (a_layout, b_layout, acc_size) = ::poulpy_core::layouts::glwe_mul_plain_sum_layouts(res, a, b, offsets);
                assert!(
                    scratch.available() >= <Self as ::poulpy_core::oep::GLWEMulPlainImpl<$ring>>::glwe_mul_plain_sum_tmp_bytes(module, res, &a_layout, &b_layout),
                    "glwe_mul_plain_sum: scratch below its query"
                );
                if !$crate::core_impl::const_mul_plain_sum(module, res, a, &vec![0; a.len()], b, offsets, acc_size, scratch) {
                    <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWEMulPlainReference<$be, $ring>>::glwe_mul_plain_sum_reference::<R, A, B>(module, res, a, b, offsets, scratch)
                }
            }
        }
    };
}

/// Fuse the rotations into the launch that normalizes the sum of products.
macro_rules! impl_mul_monomial_sum {
    ($be:ty) => {
        unsafe impl ::poulpy_core::oep::GLWEMulMonomialSumImpl for $be {
            fn glwe_mul_monomial_sum_tmp_bytes<R, A, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
                b: &B,
                terms: usize,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::IntPolyInfos + ::poulpy_core::layouts::GLWEInfos,
            {
                // The launch takes these shapes without the rotations the default body stores.
                if $crate::core_impl::monomial_sum_fused(res, terms) {
                    let encoded = ::poulpy_core::layouts::IntPolyInfos::encoded_k(b)
                        .as_usize()
                        .div_ceil(b.base2k().as_usize());
                    return $crate::core_impl::const_mul_monomial_sum_tmp_bytes(module, a, encoded);
                }
                ::poulpy_core::oep::glwe_mul_monomial_sum_tmp_bytes_derived::<$be, R, A, B>(module, res, a, b, terms)
            }

            fn glwe_mul_monomial_sum<R, A, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                a: &A,
                exponents: &[usize],
                b: &[&B],
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be> + ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEToBackendRef<$be>
                    + ::poulpy_core::layouts::IntPolyInfos
                    + ::poulpy_core::layouts::GLWEInfos,
            {
                ::poulpy_core::layouts::assert_glwe_mul_monomial_sum(module, res, a, exponents, b);
                let widest = b
                    .iter()
                    .max_by_key(|b| ::poulpy_core::layouts::IntPolyInfos::encoded_k(**b))
                    .expect("one term at least");
                assert!(
                    scratch.available()
                        >= <Self as ::poulpy_core::oep::GLWEMulMonomialSumImpl>::glwe_mul_monomial_sum_tmp_bytes(
                            module,
                            res,
                            a,
                            *widest,
                            b.len()
                        ),
                    "glwe_mul_monomial_sum: scratch below its query"
                );
                if $crate::core_impl::monomial_sum_fused(res, b.len()) {
                    $crate::core_impl::const_mul_monomial_sum(module, cnv_offset, res, a, exponents, b, scratch)
                } else {
                    ::poulpy_core::oep::glwe_mul_monomial_sum_derived::<$be, R, A, B>(
                        module, cnv_offset, res, a, exponents, b, scratch,
                    )
                }
            }
        }
    };
}

/// `GLWEMulPreparedPlainSumImpl` as `poulpy_core::impl_glwe_mul_prepared_plain_sum_reference_full!` registers it, with
/// the sums taken over every column at once, and normalized with their inverse transform.
macro_rules! impl_mul_prepared_plain_sum {
    ($be:ty) => {
        impl_mul_prepared_plain_sum!($be, ::poulpy_hal::layouts::Standard);
        impl_mul_prepared_plain_sum!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        unsafe impl ::poulpy_core::oep::GLWEMulPreparedPlainSumImpl<$ring> for $be {
            fn glwe_mul_prepared_plain_sum_tmp_bytes<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a_size: usize,
                b_size: usize,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::core_impl::mul_prepared_plain_sum_tmp_bytes::<_, R, $ring>(module, res, a_size, b_size)
            }

            fn glwe_mul_prepared_plain_sum<R, AP, BP>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                a: &[&AP],
                a_size: usize,
                b: &[&BP],
                b_size: usize,
                galois: &[i64],
                base2k: ::poulpy_core::layouts::Base2K,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                AP: ::poulpy_hal::layouts::CnvPVecLToBackendRef<$be, $ring>,
                BP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring>,
            {
                ::poulpy_core::layouts::assert_glwe_mul_prepared_plain_sum::<$be, AP, BP, $ring>(
                    "glwe_mul_prepared_plain_sum",
                    res.n().as_usize(),
                    res.rank().as_usize() + 1,
                    a,
                    a_size,
                    b,
                    b_size,
                    galois,
                );
                assert!(
                    scratch.available() >= <Self as ::poulpy_core::oep::GLWEMulPreparedPlainSumImpl<$ring>>::glwe_mul_prepared_plain_sum_tmp_bytes(module, res, a_size, b_size),
                    "glwe_mul_prepared_plain_sum: scratch below its query"
                );
                $crate::core_impl::mul_prepared_plain_sum(module, cnv_offset, res, a, a_size, b, b_size, galois, base2k, scratch)
            }

            fn glwe_mul_prepared_plain_sum_add_tmp_bytes<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a_size: usize,
                b_size: usize,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWEMulPreparedPlainSumReference<$be, $ring>>::glwe_mul_prepared_plain_sum_add_tmp_bytes_reference::<R>(module, res, a_size, b_size)
            }

            fn glwe_mul_prepared_plain_sum_add<R, AP, BP>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                a: &[&AP],
                a_size: usize,
                b: &[&BP],
                b_size: usize,
                galois: &[i64],
                base2k: ::poulpy_core::layouts::Base2K,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                AP: ::poulpy_hal::layouts::CnvPVecLToBackendRef<$be, $ring>,
                BP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWEMulPreparedPlainSumReference<$be, $ring>>::glwe_mul_prepared_plain_sum_add_reference::<R, AP, BP>(module, cnv_offset, res, a, a_size, b, b_size, galois, base2k, scratch)
            }

            fn glwe_mul_prepared_plain_sum_dft_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<$be>,
                res_size: usize,
                a_size: usize,
                b_size: usize,
            ) -> usize
            {
                let _ = (module, res_size, a_size, b_size);
                0
            }

            fn glwe_mul_prepared_plain_sum_dft<AP, BP>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                a: &[&AP],
                a_size: usize,
                b: &[&BP],
                b_size: usize,
                galois: &[i64],
                base2k: ::poulpy_core::layouts::Base2K,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                AP: ::poulpy_hal::layouts::CnvPVecLToBackendRef<$be, $ring>,
                BP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring>,
            {
                assert!(res.n() <= module.n(), "operand degree exceeds the module degree");
                ::poulpy_core::layouts::assert_glwe_mul_prepared_plain_sum::<$be, AP, BP, $ring>(
                    "glwe_mul_prepared_plain_sum_dft",
                    res.n(),
                    res.cols(),
                    a,
                    a_size,
                    b,
                    b_size,
                    galois,
                );
                let _ = &scratch;
                let (cnv_offset_hi, _) = ::poulpy_core::gadget::cnv_offset_to_limb_offset(cnv_offset, base2k.as_usize());
                $crate::core_impl::mul_prepared_plain_sum_dft(module, cnv_offset_hi, res, a, b, galois, false)
            }

            fn glwe_mul_prepared_plain_sum_dft_add_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<$be>,
                res_size: usize,
                a_size: usize,
                b_size: usize,
            ) -> usize
            {
                let _ = (module, res_size, a_size, b_size);
                0
            }

            fn glwe_mul_prepared_plain_sum_dft_add<AP, BP>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                a: &[&AP],
                a_size: usize,
                b: &[&BP],
                b_size: usize,
                galois: &[i64],
                base2k: ::poulpy_core::layouts::Base2K,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                AP: ::poulpy_hal::layouts::CnvPVecLToBackendRef<$be, $ring>,
                BP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring>,
            {
                assert!(res.n() <= module.n(), "operand degree exceeds the module degree");
                ::poulpy_core::layouts::assert_glwe_mul_prepared_plain_sum::<$be, AP, BP, $ring>(
                    "glwe_mul_prepared_plain_sum_dft_add",
                    res.n(),
                    res.cols(),
                    a,
                    a_size,
                    b,
                    b_size,
                    galois,
                );
                let _ = &scratch;
                let (cnv_offset_hi, _) = ::poulpy_core::gadget::cnv_offset_to_limb_offset(cnv_offset, base2k.as_usize());
                $crate::core_impl::mul_prepared_plain_sum_dft(module, cnv_offset_hi, res, a, b, galois, true)
            }
        }
    };
}

/// The families of both rings, registered through the upstream macros, which
/// take a concrete backend type and expand once per ring: one invocation per runtime.
/// `core_shift` registers the shifts for every runtime.
macro_rules! impl_core {
    ($be:ty) => {
        $crate::core_automorphism::impl_automorphism!($be);
        ::poulpy_core::impl_decompression_reference_full!($be);
        ::poulpy_core::impl_decryption_reference_full!($be);
        ::poulpy_core::impl_ggsw_conversion_reference_full!($be);
        ::poulpy_core::impl_glwe_keyswitch_reference_full!($be);
        ::poulpy_core::impl_gglwe_keyswitch_derived_full!($be);
        ::poulpy_core::impl_ggsw_keyswitch_derived_full!($be);
        ::poulpy_core::impl_encryption_reference_full!($be);
        ::poulpy_core::impl_glwe_external_product_reference_full!($be);
        ::poulpy_core::impl_gglwe_external_product_derived_full!($be);
        ::poulpy_core::impl_ggsw_external_product_derived_full!($be);
        $crate::core_linear_transformation::impl_linear_transformation!($be);
        impl_mul_plain!($be);
        impl_mul_prepared_plain_sum!($be);
        ::poulpy_core::impl_glwe_add_reference_full!($be);
        ::poulpy_core::impl_glwe_sub_reference_full!($be);
        ::poulpy_core::impl_glwe_negate_reference_full!($be);
        ::poulpy_core::impl_glwe_zero_reference_full!($be);
        ::poulpy_core::impl_glwe_copy_reference_full!($be);
        ::poulpy_core::impl_gglwe_copy_reference_full!($be);
        ::poulpy_core::impl_ggsw_copy_reference_full!($be);
        ::poulpy_core::impl_glwe_normalize_reference_full!($be);
        ::poulpy_core::impl_glwe_factored_evaluation_derived_full!($be);
        ::poulpy_core::impl_preparation_reference_full!($be);
        ::poulpy_core::impl_secret_reference_full!($be);
        ::poulpy_core::impl_glwe_trace_derived_full!($be);
    };
}

/// The standard-only and cross-ring families.
macro_rules! impl_core_standard {
    ($be:ty) => {
        $crate::core_conversion::impl_conversion!($be);
        ::poulpy_core::impl_lwe_keyswitch_reference_full!($be);
        ::poulpy_core::impl_lwe_key_encryption_reference_full!($be);
        ::poulpy_core::impl_lwe_key_preparation_derived_full!($be);
        ::poulpy_core::impl_lwe_key_decompression_derived_full!($be);
        ::poulpy_core::impl_glwe_pack_derived_full!($be);
        ::poulpy_core::impl_glwe_rotate_reference_full!($be);
        impl_mul_monomial_sum!($be);
        ::poulpy_core::impl_ggsw_rotate_derived_full!($be);
        ::poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!($be);
        ::poulpy_core::impl_glwe_ci_conversion_reference_full!($be);
    };
}

/// `GLWETensoringImpl` as `poulpy_core::impl_glwe_tensoring_reference_full!` registers
/// it, every method forwarding to its reference body, except
/// `glwe_mul_columns`, which is the fused three-column product, and
/// `glwe_tensor_relinearize`, which [`tensor_relinearize`] fuses where it can.
macro_rules! impl_tensoring {
    ($be:ty) => {
        impl_tensoring!($be, ::poulpy_hal::layouts::Standard);
        impl_tensoring!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        unsafe impl ::poulpy_core::oep::GLWETensoringImpl<$ring> for $be {
            fn glwe_tensor_apply_prepared_right_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>, res: &R, a: &A, a_size: usize, b_size: usize,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_prepared_right_tmp_bytes_reference(
                    module, res, a, a_size, b_size,
                )
            }

            fn glwe_tensor_apply_prepared_right<R, A, BP>(
                module: &::poulpy_hal::layouts::Module<$be>, cnv_offset: usize, res: &mut R, a: &A, b: &BP, b_size: usize,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                BP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_prepared_right_reference(
                    module, cnv_offset, res, a, b, b_size, scratch,
                )
            }

            fn glwe_tensor_apply_tmp_bytes<R, A, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
                b: &B,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_tmp_bytes_reference(
                    module, res, a, b,
                )
            }

            fn glwe_tensor_square_apply_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_square_apply_tmp_bytes_reference(
                    module, res, a,
                )
            }

            fn glwe_tensor_apply<R, A, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                a: &A,
                b: &B,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_reference(
                    module, cnv_offset, res, a, b, scratch,
                )
            }

            fn glwe_tensor_square_apply<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                a: &A,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_square_apply_reference(
                    module, cnv_offset, res, a, scratch,
                )
            }

            fn glwe_tensor_relinearize<R, A, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                a: &A,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                H: ::poulpy_core::layouts::GetTensorKey<$be, $ring>,
            {
                let key = tsk.get_tensor_key(a.k()).unwrap_or_else(|e| panic!("{e}"));
                if !$crate::core_impl::tensor_relinearize(module, res, a, &key, scratch) {
                    <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_relinearize_reference(
                        module, res, a, tsk, scratch,
                    )
                }
            }

            fn glwe_tensor_relinearize_tmp_bytes<R, A, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
                tsk: &B,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_relinearize_tmp_bytes_reference(
                    module, res, a, tsk,
                )
            }

            fn glwe_mul_relinearize_tmp_bytes<R, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a_size: usize,
                b_size: usize,
                tensor_k: ::poulpy_core::layouts::TorusPrecision,
                tsk: &B,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_relinearize_tmp_bytes_reference(
                    module, res, a_size, b_size, tensor_k, tsk,
                )
            }

            #[allow(clippy::too_many_arguments)]
            fn glwe_mul_relinearize<R, A, B, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: ::poulpy_core::layouts::TorusPrecision,
                a: &A,
                b: &B,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                H: ::poulpy_core::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_relinearize_reference(
                    module, cnv_offset, res, res_k, a, b, tsk, scratch,
                )
            }

            fn glwe_mul_relinearize_assign<R, A, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: ::poulpy_core::layouts::TorusPrecision,
                a: &A,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                H: ::poulpy_core::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_relinearize_assign_reference(
                    module, cnv_offset, res, res_k, a, tsk, scratch,
                )
            }

            fn glwe_square_relinearize<R, A, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: ::poulpy_core::layouts::TorusPrecision,
                a: &A,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                H: ::poulpy_core::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_square_relinearize_reference(
                    module, cnv_offset, res, res_k, a, tsk, scratch,
                )
            }

            fn glwe_square_relinearize_assign<R, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: ::poulpy_core::layouts::TorusPrecision,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                H: ::poulpy_core::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_square_relinearize_assign_reference(
                    module, cnv_offset, res, res_k, tsk, scratch,
                )
            }

            #[allow(clippy::too_many_arguments)]
            fn glwe_mul_prepared_relinearize<R, A, BP, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: ::poulpy_core::layouts::TorusPrecision,
                a: &A,
                b: &BP,
                b_size: usize,
                b_k: ::poulpy_core::layouts::TorusPrecision,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                BP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring>,
                H: ::poulpy_core::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_prepared_relinearize_reference(
                    module, cnv_offset, res, res_k, a, b, b_size, b_k, tsk, scratch,
                )
            }

            #[allow(clippy::too_many_arguments)]
            fn glwe_mul_prepared_relinearize_assign<R, AP, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: ::poulpy_core::layouts::TorusPrecision,
                a: &AP,
                a_size: usize,
                a_k: ::poulpy_core::layouts::TorusPrecision,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                AP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring>,
                H: ::poulpy_core::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_prepared_relinearize_assign_reference(
                    module, cnv_offset, res, res_k, a, a_size, a_k, tsk, scratch,
                )
            }

            // Both prepared forms are the transform: a square prepares the left
            // one alone and reads it on both sides.
            fn glwe_square_operand_prepare(
                module: &::poulpy_hal::layouts::Module<$be>,
                left: &mut ::poulpy_hal::layouts::CnvPVecLBackendMut<'_, $be, $ring>,
                right: &mut ::poulpy_hal::layouts::CnvPVecRBackendMut<'_, $be, $ring>,
                a: &::poulpy_hal::layouts::VecZnxBackendRef<'_, $be, $ring>,
                _scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                crate::hal_impl::cnv_pvec_self_prepare_left(module, left, right, a);
            }

            fn glwe_square_columns(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset_hi: usize,
                diag: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                cross: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                left: &::poulpy_hal::layouts::CnvPVecLBackendRef<'_, $be, $ring>,
                right: &::poulpy_hal::layouts::CnvPVecRBackendRef<'_, $be, $ring>,
                _scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                crate::hal_impl::glwe_mul_columns(module, cnv_offset_hi, diag, cross, left, right, true)
            }

            // The three products come from one fused launch instead of the reference's five.
            fn glwe_mul_columns(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset_hi: usize,
                diag: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                cross: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                a: &::poulpy_hal::layouts::CnvPVecLBackendRef<'_, $be, $ring>,
                b: &::poulpy_hal::layouts::CnvPVecRBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                let _ = scratch;
                crate::hal_impl::glwe_mul_columns(module, cnv_offset_hi, diag, cross, a, b, false)
            }

            // The pairs of a sum come in launches of several pairs, each adding to the columns.
            fn glwe_mul_columns_sum<'p>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset_hi: usize,
                diag: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                cross: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                first: (
                    ::poulpy_hal::layouts::CnvPVecLBackendRef<'p, $be, $ring>,
                    ::poulpy_hal::layouts::CnvPVecRBackendRef<'p, $be, $ring>,
                ),
                rest: &mut dyn Iterator<
                    Item = (
                        ::poulpy_hal::layouts::CnvPVecLBackendRef<'p, $be, $ring>,
                        ::poulpy_hal::layouts::CnvPVecRBackendRef<'p, $be, $ring>,
                    ),
                >,
                _scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) -> bool {
                crate::hal_impl::glwe_mul_columns_sum(module, cnv_offset_hi, diag, cross, first, rest)
            }

            fn glwe_mul_relinearize_sum_tmp_bytes<R, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a_size: usize,
                b_size: usize,
                tensor_k: ::poulpy_core::layouts::TorusPrecision,
                tsk: &B,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_relinearize_sum_tmp_bytes_reference(
                    module, res, a_size, b_size, tensor_k, tsk,
                )
            }

            fn glwe_mul_relinearize_sum<R, A, B, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: ::poulpy_core::layouts::TorusPrecision,
                a: &[&A],
                b: &[&B],
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GLWEToBackendRef<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                H: ::poulpy_core::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_relinearize_sum_reference(
                    module, cnv_offset, res, res_k, a, b, tsk, scratch,
                )
            }

            fn glwe_mul_prepared_relinearize_sum_tmp_bytes<R, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a_size: usize,
                b_size: usize,
                tensor_k: ::poulpy_core::layouts::TorusPrecision,
                tsk: &B,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                B: ::poulpy_core::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_prepared_relinearize_sum_tmp_bytes_reference(
                    module, res, a_size, b_size, tensor_k, tsk,
                )
            }

            #[allow(clippy::too_many_arguments)]
            fn glwe_mul_prepared_relinearize_sum<'a, R, AP, BP, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: ::poulpy_core::layouts::TorusPrecision,
                a: impl IntoIterator<Item = &'a AP, IntoIter: ExactSizeIterator + Clone>,
                a_size: usize,
                a_k: ::poulpy_core::layouts::TorusPrecision,
                b: impl IntoIterator<Item = &'a BP, IntoIter: ExactSizeIterator + Clone>,
                b_size: usize,
                b_k: ::poulpy_core::layouts::TorusPrecision,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                AP: ::poulpy_hal::layouts::CnvPVecLToBackendRef<$be, $ring> + 'a,
                BP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring> + 'a,
                H: ::poulpy_core::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_prepared_relinearize_sum_reference(
                    module, cnv_offset, res, res_k, a, a_size, a_k, b, b_size, b_k, tsk, scratch,
                )
            }

            fn glwe_tensor_apply_prepared_sum_dft_tmp_bytes<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a_size: usize,
                b_size: usize,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_prepared_sum_dft_tmp_bytes_reference(
                    module, res, a_size, b_size,
                )
            }

            #[allow(clippy::too_many_arguments)]
            fn glwe_tensor_apply_prepared_sum_dft<'a, AP>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset_hi: usize,
                diag: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                cross: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                pairs: impl IntoIterator<Item = (&'a AP, ::poulpy_core::layouts::DiagonalOperand<'a, $be, $ring>)>,
                b_size: usize,
                b_k: ::poulpy_core::layouts::TorusPrecision,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                $be: 'a,
                AP: ::poulpy_hal::layouts::CnvPVecLToBackendRef<$be, $ring> + 'a,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_prepared_sum_dft_reference(
                    module, cnv_offset_hi, diag, cross, pairs, b_size, b_k, scratch,
                )
            }

            fn glwe_tensor_apply_prepared_tmp_bytes<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a_size: usize,
                b_size: usize,
                base2k: ::poulpy_core::layouts::Base2K,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_prepared_tmp_bytes_reference(
                    module, res, a_size, b_size, base2k,
                )
            }

            #[allow(clippy::too_many_arguments)]
            fn glwe_tensor_apply_prepared<R, AP, BP>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                a: &AP,
                a_size: usize,
                b: &BP,
                b_size: usize,
                base2k: ::poulpy_core::layouts::Base2K,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: ::poulpy_core::layouts::GLWEToBackendMut<$be, $ring> + ::poulpy_core::layouts::GLWEInfos,
                AP: ::poulpy_hal::layouts::CnvPVecLToBackendRef<$be, $ring>,
                BP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as ::poulpy_core::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_prepared_reference(
                    module, cnv_offset, res, a, a_size, b, b_size, base2k, scratch,
                )
            }
        }
    };
}

#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
mod wgpu {
    impl_core!(crate::NTT4x30Wgpu);
    impl_tensoring!(crate::NTT4x30Wgpu);
    impl_core_standard!(crate::NTT4x30Wgpu);
}

#[cfg(feature = "enable-cuda")]
mod cuda {
    impl_core!(crate::NTT4x30Cuda);
    impl_tensoring!(crate::NTT4x30Cuda);
    impl_core_standard!(crate::NTT4x30Cuda);
}

#[cfg(feature = "enable-hip")]
mod hip {
    impl_core!(crate::NTT4x30Hip);
    impl_tensoring!(crate::NTT4x30Hip);
    impl_core_standard!(crate::NTT4x30Hip);
}
