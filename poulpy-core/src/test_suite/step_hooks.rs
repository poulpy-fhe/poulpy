//! Refusals of the step hooks of [`GGLWEProductDigitsStridedImpl`] and of the operand layout
//! their overrides share: each is made before the hook reads a key or writes a destination, the
//! shape checks on an arena of zero bytes.

use poulpy_hal::{
    api::{
        ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAutomorphism, VecZnxDftAlloc, VecZnxDftApply, VecZnxGadgetDecompose,
        VecZnxGadgetDecomposeTmpBytes, VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes,
    },
    layouts::{
        Backend, DataView, Module, Ring, ScratchOwned, VecZnx, VecZnxDft, VecZnxDftToBackendMut, VecZnxDftToBackendRef,
        VecZnxToBackendRef,
    },
    test_suite::{TestParams, vec_znx_backend_mut, vec_znx_backend_mut_sized},
};

use crate::{
    api::GGLWEPreparedFactory,
    gadget::gglwe_gadget_dft_apply_from_dft,
    layouts::{
        Base2K, Degree, Dnum, GLWESwitchingKeyLayout, LWEInfos, Rank, TorusPrecision,
        prepared::{GGLWEPrepared, GGLWEPreparedToBackendRef},
    },
    oep::GGLWEProductDigitsStridedImpl,
    test_suite::{poisoned_scratch, refusal::assert_refusal},
};

type Dft<BE, Rg> = VecZnxDft<<BE as Backend>::OwnedBuf, <BE as Backend>::DftWord, BE, Rg>;
type Coefficients<BE, Rg> = VecZnx<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord, Rg>;

/// A zero key of rank `rank`, two rows of one limb each at `base2k`, and a row offset of
/// `k_offset` bits.
fn key<BE: Backend, Rg: Ring>(module: &Module<BE>, base2k: usize, rank: u32, k_offset: u32) -> GGLWEPrepared<BE::OwnedBuf, BE, Rg>
where
    Module<BE>: GGLWEPreparedFactory<BE, Rg>,
{
    module.gglwe_prepared_alloc_from_infos(&GLWESwitchingKeyLayout {
        n: Degree(module.n() as u32),
        base2k: Base2K(base2k as u32),
        dnum: Dnum(2),
        k_aux: TorusPrecision(base2k as u32),
        rank_in: Rank(rank),
        rank_out: Rank(rank),
        k_digit: TorusPrecision(base2k as u32),
        k_offset: TorusPrecision(k_offset),
    })
}

fn dft_bytes<BE: Backend, Rg: Ring>(vectors: &[Dft<BE, Rg>]) -> Vec<Vec<u8>> {
    vectors.iter().map(|v| BE::to_host_bytes(v.data())).collect()
}

fn coefficient_bytes<BE: Backend, Rg: Ring>(vectors: &[Coefficients<BE, Rg>]) -> Vec<Vec<u8>> {
    vectors.iter().map(|v| BE::to_host_bytes(v.data())).collect()
}

/// `gglwe_product_fused` refuses too many addends, a product wider than its destination,
/// operands of another degree, operand columns other than the key's, an addend column out of
/// range and a scratch below its query, before writing `res`.
pub fn test_gglwe_product_fused_rejects_invalid_operands<BE, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE: Backend + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GGLWEPreparedFactory<BE, Rg> + VecZnxDftAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let (n, base2k) = (module.n(), params.base2k);
    let key = key(module, base2k, 1, 0);
    let size = key.size();
    let wide = BE::gglwe_product_fused_tmp_bytes(module, size, size, 2, &key);
    let a = module.vec_znx_dft_alloc(n, 1, 2);
    let half = module.vec_znx_dft_alloc(n / 2, 1, 2);
    let pair = module.vec_znx_dft_alloc(n, 2, 2);
    let addend = module.vec_znx_dft_alloc(n, 1, 2);
    let addend = addend.to_backend_ref();
    let cases = [
        (
            "gglwe_product_fused: more addends than output columns",
            &a,
            size,
            vec![None; 3],
            Some(0),
        ),
        (
            "gglwe_product_fused: product wider than its destination",
            &a,
            size + 1,
            vec![],
            Some(0),
        ),
        (
            "gglwe_product_fused: operands of different degrees",
            &half,
            size,
            vec![],
            Some(0),
        ),
        (
            "gglwe_product_fused: operand columns differ from the key's",
            &pair,
            size,
            vec![],
            Some(0),
        ),
        (
            "gglwe_product_fused: an addend of another degree or column",
            &a,
            size,
            vec![Some((&addend, 1))],
            Some(0),
        ),
        (
            "gglwe_product_fused: scratch below its query",
            &a,
            size,
            vec![],
            wide.checked_sub(1),
        ),
    ];
    for (message, a, product_size, addends, scratch) in cases {
        // A query of zero bytes has no scratch to refuse.
        let Some(scratch) = scratch else { continue };
        let mut res = vec![module.vec_znx_dft_alloc(n, 2, size)];
        assert_refusal(
            message,
            &mut res,
            |res| dft_bytes::<BE, Rg>(res),
            |res| {
                BE::gglwe_product_fused(
                    module,
                    &mut res[0].to_backend_mut(),
                    product_size,
                    &a.to_backend_ref(),
                    &key.to_backend_ref(),
                    1,
                    &addends,
                    None,
                    false,
                    &mut poisoned_scratch::<BE>(scratch).borrow(),
                )
            },
        );
    }
}

/// `gglwe_product_idft_normalize` refuses too few destination columns or limbs, a body column
/// out of range and a scratch below its query, before writing `res`.
pub fn test_gglwe_product_idft_normalize_rejects_invalid_operands<BE, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE: Backend + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GGLWEPreparedFactory<BE, Rg> + VecZnxDftAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let (n, base2k) = (module.n(), params.base2k);
    let key = key(module, base2k, 1, 0);
    let size = key.size();
    let wide = BE::gglwe_product_idft_normalize_tmp_bytes(module, 2, size, 2, &key);
    let a = module.vec_znx_dft_alloc(n, 1, 2);
    let body = module.vec_znx_alloc(n, 1, 2);
    let body = VecZnxToBackendRef::<BE, Rg>::to_backend_ref(&body);
    let empty = BE::gglwe_product_idft_normalize_tmp_bytes(module, 0, size, 2, &key);
    let cases = [
        (
            "gglwe_product_idft_normalize: the destination differs from the product in degree or columns",
            (1, 2),
            None,
            Some(0),
        ),
        ("normalize: precision exceeds the destination", (2, 0), None, Some(empty)),
        (
            "gglwe_product_idft_normalize: a body of another degree or column",
            (2, 2),
            Some(1),
            Some(0),
        ),
        (
            "gglwe_product_idft_normalize: scratch below its query",
            (2, 2),
            None,
            wide.checked_sub(1),
        ),
    ];
    for (message, (cols, limbs), body_col, scratch) in cases {
        // A query of zero bytes has no scratch to refuse.
        let Some(scratch) = scratch else { continue };
        let mut state = (
            vec![module.vec_znx_alloc(n, cols, 2)],
            vec![module.vec_znx_dft_alloc(n, 2, size)],
        );
        assert_refusal(
            message,
            &mut state,
            |(res, _)| coefficient_bytes::<BE, Rg>(res),
            |(res, res_dft)| {
                BE::gglwe_product_idft_normalize(
                    module,
                    &mut vec_znx_backend_mut_sized::<BE, Rg>(&mut res[0], limbs),
                    base2k,
                    2 * base2k,
                    0,
                    &mut res_dft[0].to_backend_mut(),
                    &a.to_backend_ref(),
                    &key.to_backend_ref(),
                    1,
                    &[],
                    body_col.map(|col| (&body, col)),
                    base2k,
                    None,
                    &mut poisoned_scratch::<BE>(scratch).borrow(),
                )
            },
        );
    }
}

/// `gglwe_product_idft_normalize_automorphism` refuses an even power, a destination of too few columns, a precision past
/// its limbs, a body out of range and a scratch below its query, before writing `res`.
pub fn test_gglwe_product_idft_normalize_automorphism_rejects_invalid_operands<BE, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE: Backend + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GGLWEPreparedFactory<BE, Rg> + VecZnxDftAlloc<BE> + VecZnxAutomorphism<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    const OP: &str = "gglwe_product_idft_normalize_automorphism";
    let (n, base2k) = (module.n(), params.base2k);
    let key = key(module, base2k, 1, 0);
    let size = key.size();
    let wide = BE::gglwe_product_idft_normalize_automorphism_tmp_bytes(module, 2, size, 2, &key);
    let a = module.vec_znx_dft_alloc(n, 1, 2);
    let body = module.vec_znx_alloc(n, 1, 2);
    let body = VecZnxToBackendRef::<BE, Rg>::to_backend_ref(&body);
    // (message, power, columns and precision in limbs of the destination, column of the body, scratch)
    let cases = [
        (format!("{OP}: p must be odd"), 4, (2, 2), None, Some(0)),
        (
            format!("{OP}: the destination differs from the product in degree or columns"),
            5,
            (1, 2),
            None,
            Some(0),
        ),
        (
            "normalize: precision exceeds the destination".to_string(),
            5,
            (2, 3),
            None,
            Some(wide),
        ),
        (
            format!("{OP}: a body of another degree or column"),
            5,
            (2, 2),
            Some(1),
            Some(0),
        ),
        (format!("{OP}: scratch below its query"), 5, (2, 2), None, wide.checked_sub(1)),
    ];
    for (message, p, (cols, limbs), body_col, scratch) in cases {
        // A query of zero bytes has no scratch to refuse.
        let Some(scratch) = scratch else { continue };
        let mut state = (
            vec![module.vec_znx_alloc(n, cols, 2)],
            vec![module.vec_znx_dft_alloc(n, 2, size)],
        );
        assert_refusal(
            &message,
            &mut state,
            |(res, _)| coefficient_bytes::<BE, Rg>(res),
            |(res, res_dft)| {
                BE::gglwe_product_idft_normalize_automorphism(
                    module,
                    p,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut res[0]),
                    base2k,
                    limbs * base2k,
                    &mut res_dft[0].to_backend_mut(),
                    &a.to_backend_ref(),
                    &key.to_backend_ref(),
                    body_col.map(|col| (&body, col)),
                    base2k,
                    &mut poisoned_scratch::<BE>(scratch).borrow(),
                )
            },
        );
    }
}

/// `gglwe_gadget_operands_from_dft` refuses items of different lengths, a source radix other than the key's, a later
/// operand of other columns than its source's mask or narrower than its digits, and a scratch below its query, before
/// writing an operand or a source.
pub fn test_gglwe_gadget_operands_from_dft_rejects_invalid_items<BE, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE: Backend + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GGLWEPreparedFactory<BE, Rg>
        + VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE, Rg>
        + VecZnxIdftNormalize<BE, Rg>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxGadgetDecompose<BE, Rg>
        + VecZnxGadgetDecomposeTmpBytes,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    const OP: &str = "gglwe_gadget_operands_from_dft";
    let (n, base2k) = (module.n(), params.base2k);
    let key = key(module, base2k, 1, 0);
    let wide = BE::gglwe_gadget_operands_from_dft_tmp_bytes(module, 2, 2, 2, &key);
    // (message, operands, columns and limbs of the last one, source radix, scratch)
    let cases = [
        (format!("{OP}: items of different lengths"), 1, (1, 2), base2k, Some(0)),
        (
            format!("{OP}: the sources' base2k differs from the key's"),
            2,
            (1, 2),
            base2k + 1,
            Some(0),
        ),
        (
            format!("{OP}: an operand differs from its source in degree or columns"),
            2,
            (2, 2),
            base2k,
            Some(0),
        ),
        (format!("{OP}: operand narrower than the digits"), 2, (1, 1), base2k, Some(0)),
        (
            format!("{OP}: scratch below its query"),
            2,
            (1, 2),
            base2k,
            wide.checked_sub(1),
        ),
    ];
    for (message, count, (cols, limbs), source_base2k, scratch) in cases {
        let Some(scratch) = scratch else { continue };
        let mut operands: Vec<Dft<BE, Rg>> = (1..count).map(|_| module.vec_znx_dft_alloc(n, 1, 2)).collect();
        operands.push(module.vec_znx_dft_alloc(n, cols, limbs));
        let sources: Vec<Dft<BE, Rg>> = (0..2).map(|_| module.vec_znx_dft_alloc(n, 2, 2)).collect();
        let mut state = (operands, sources);
        assert_refusal(
            &message,
            &mut state,
            |(res, sources)| (dft_bytes::<BE, Rg>(res), dft_bytes::<BE, Rg>(sources)),
            |(res, sources)| {
                let mut res: Vec<_> = res.iter_mut().map(|res| res.to_backend_mut()).collect();
                let mut sources: Vec<_> = sources.iter_mut().map(|source| source.to_backend_mut()).collect();
                BE::gglwe_gadget_operands_from_dft(
                    module,
                    &mut res,
                    &mut sources,
                    source_base2k,
                    &key,
                    2,
                    &mut poisoned_scratch::<BE>(scratch).borrow(),
                )
            },
        );
    }
}

/// `gglwe_products_idft_normalize` refuses items of different lengths, an invalid later item
/// and a scratch below its query, before writing the first destination.
pub fn test_gglwe_products_idft_normalize_rejects_invalid_items<BE, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE: Backend + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GGLWEPreparedFactory<BE, Rg> + VecZnxDftAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let (n, base2k) = (module.n(), params.base2k);
    let key = key(module, base2k, 1, 0);
    let size = key.size();
    let wide = BE::gglwe_product_idft_normalize_tmp_bytes(module, 2, size, 2, &key);
    let a = module.vec_znx_dft_alloc(n, 1, 2);
    let mixed = wide.max(BE::gglwe_product_idft_normalize_tmp_bytes(module, 0, size, 2, &key));
    // The second destination can be too narrow even when the first fits.
    let cases = [
        (
            "gglwe_products_idft_normalize: items of different lengths",
            (2, 2),
            1,
            Some(0),
        ),
        (
            "gglwe_products_idft_normalize: the destination differs from the product in degree or columns",
            (1, 2),
            2,
            Some(0),
        ),
        ("normalize: precision exceeds the destination", (2, 0), 2, Some(mixed)),
        (
            "gglwe_products_idft_normalize: scratch below its query",
            (2, 2),
            2,
            wide.checked_sub(1),
        ),
    ];
    for (message, (cols, limbs), products, scratch) in cases {
        // A query of zero bytes has no scratch to refuse.
        let Some(scratch) = scratch else { continue };
        let mut state = (
            [module.vec_znx_alloc(n, 2, 2), module.vec_znx_alloc(n, cols, 2)],
            (0..products)
                .map(|_| module.vec_znx_dft_alloc(n, 2, size))
                .collect::<Vec<_>>(),
        );
        // The zero key would overwrite the first destination with zeros.
        BE::copy_from_host(state.0[0].data_mut(), &vec![0xa5; module.vec_znx_bytes_of(n, 2, 2)]);
        assert_refusal(
            message,
            &mut state,
            |(res, _)| coefficient_bytes::<BE, Rg>(res),
            |([first, second], res_dft)| {
                let mut res = [
                    vec_znx_backend_mut::<BE, Rg>(first),
                    vec_znx_backend_mut_sized::<BE, Rg>(second, limbs),
                ];
                let mut res_dft: Vec<_> = res_dft.iter_mut().map(|v| v.to_backend_mut()).collect();
                BE::gglwe_products_idft_normalize(
                    module,
                    &mut res,
                    base2k,
                    2 * base2k,
                    0,
                    &mut res_dft,
                    &[a.to_backend_ref(), a.to_backend_ref()],
                    &key.to_backend_ref(),
                    1,
                    &[],
                    &[None, None],
                    base2k,
                    &mut poisoned_scratch::<BE>(scratch).borrow(),
                )
            },
        );
    }
}

/// `gglwe_products_from_dft` refuses items of different lengths, a source of other columns than
/// its destination, more source limbs than it holds, a source radix other than the key's, a
/// product wider than its destination, columns other than the key's, a key with a row offset
/// and a scratch below its query, before writing a destination or a source.
pub fn test_gglwe_products_from_dft_rejects_invalid_items<BE, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE: Backend + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GGLWEPreparedFactory<BE, Rg> + VecZnxDftAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let (n, base2k) = (module.n(), params.base2k);
    let (rank1, rank2, offset) = (
        key(module, base2k, 1, 0),
        key(module, base2k, 2, 0),
        key(module, base2k, 1, 1),
    );
    let size = rank1.size();
    let wide = BE::gglwe_products_from_dft_tmp_bytes(module, 2, 1, 2, &rank1);
    // (message, key, columns of the second item's destination and source, its destination
    // limbs, source limbs, source radix, number of source sizes, scratch)
    let cases = [
        (
            "gglwe_products_from_dft: items of different lengths",
            &rank1,
            [2, 2],
            size,
            2,
            base2k,
            1,
            Some(0),
        ),
        (
            "gglwe_products_from_dft: a source differs from its destination in degree or columns",
            &rank1,
            [2, 1],
            size,
            2,
            base2k,
            2,
            Some(0),
        ),
        (
            "gglwe_products_from_dft: more source limbs than it holds",
            &rank1,
            [2, 2],
            size,
            3,
            base2k,
            2,
            Some(0),
        ),
        (
            "gglwe_products_from_dft: the source's base2k differs from the key's",
            &rank1,
            [2, 2],
            size,
            2,
            base2k + 1,
            2,
            Some(0),
        ),
        (
            "gglwe_products_from_dft: product wider than its destination",
            &rank1,
            [2, 2],
            size - 1,
            2,
            base2k,
            2,
            Some(0),
        ),
        (
            "gglwe_products_from_dft: operand columns differ from the key's",
            &rank2,
            [2, 2],
            size,
            2,
            base2k,
            2,
            Some(0),
        ),
        (
            "assertion `left == right` failed: gglwe_products_from_dft: keys with a row offset are only taken by \
             glwe_keyswitch and glwe_keyswitch_dft\n  left: 1\n right: 0",
            &offset,
            [2, 2],
            size,
            2,
            base2k,
            2,
            Some(0),
        ),
        (
            "gglwe_products_from_dft: scratch below its query",
            &rank1,
            [2, 2],
            size,
            2,
            base2k,
            2,
            wide.checked_sub(1),
        ),
    ];
    for (message, key, [res_cols, source_cols], res_size, source_size, source_base2k, sizes, scratch) in cases {
        // A query of zero bytes has no scratch to refuse.
        let Some(scratch) = scratch else { continue };
        let mut state = (
            vec![
                module.vec_znx_dft_alloc(n, 2, size),
                module.vec_znx_dft_alloc(n, res_cols, res_size),
            ],
            vec![module.vec_znx_dft_alloc(n, 2, 2), module.vec_znx_dft_alloc(n, source_cols, 2)],
        );
        assert_refusal(
            message,
            &mut state,
            |(res, sources)| (dft_bytes::<BE, Rg>(res), dft_bytes::<BE, Rg>(sources)),
            |(res, sources)| {
                let mut res: Vec<_> = res.iter_mut().map(|v| v.to_backend_mut()).collect();
                let mut sources: Vec<_> = sources.iter_mut().map(|v| v.to_backend_mut()).collect();
                BE::gglwe_products_from_dft(
                    module,
                    1,
                    1,
                    &mut res,
                    size,
                    &[false, false],
                    &mut sources,
                    &[2, source_size][..sizes],
                    source_base2k,
                    &key.to_backend_ref(),
                    &mut poisoned_scratch::<BE>(scratch).borrow(),
                )
            },
        );
    }
}

/// `gglwe_gadget_dft_apply_from_dft` refuses a source radix other than the key's and a scratch below
/// its query, before writing `res` or the source.
pub fn test_gglwe_gadget_dft_apply_from_dft_rejects_invalid_operands<BE, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE: Backend + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GGLWEPreparedFactory<BE, Rg>
        + VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE, Rg>
        + VecZnxIdftNormalize<BE, Rg>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxGadgetDecompose<BE, Rg>
        + VecZnxGadgetDecomposeTmpBytes,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let (n, base2k) = (module.n(), params.base2k);
    let key = key(module, base2k, 1, 0);
    let cases = [
        (
            "gglwe_gadget_dft_apply_from_dft: the source's base2k differs from the key's",
            base2k + 1,
        ),
        ("gglwe_gadget_dft_apply_from_dft: scratch below its query", base2k),
    ];
    for (message, source_base2k) in cases {
        let mut state = (
            vec![module.vec_znx_dft_alloc(n, 1, 4)],
            vec![module.vec_znx_dft_alloc(n, 2, 2)],
        );
        assert_refusal(
            message,
            &mut state,
            |(res, source)| (dft_bytes::<BE, Rg>(res), dft_bytes::<BE, Rg>(source)),
            |(res, source)| {
                gglwe_gadget_dft_apply_from_dft(
                    module,
                    &mut res[0].to_backend_mut(),
                    &mut source[0].to_backend_mut(),
                    source_base2k,
                    &key.to_backend_ref(),
                    2,
                    &mut poisoned_scratch::<BE>(0).borrow(),
                )
            },
        );
    }
}
