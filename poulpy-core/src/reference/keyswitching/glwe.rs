use crate::api::GLWEBytesOf;
use crate::api::GLWENormalize;
use arrayvec::ArrayVec;
use poulpy_hal::{
    api::{
        ModuleN, ScratchArenaTakeVecZnx, ScratchArenaTakeVecZnxBig, ScratchArenaTakeVecZnxDft, ScratchArenaTakeVmpPMat,
        VecZnxDftAddAssign, VecZnxDftApply, VecZnxDftAutomorphism, VecZnxDftAutomorphismAddWithPlanTmpBytes,
        VecZnxDftAutomorphismPlan, VecZnxDftBytesOf, VecZnxDftCopy, VecZnxGadgetDecompose, VecZnxGadgetDecomposeTmpBytes,
        VmpApplyDftToDft, VmpApplyDftToDftAdd, VmpApplyDftToDftAddTmpBytes, VmpApplyDftToDftTmpBytes, VmpExtractSelectedRows,
        VmpPMatBytesOf,
    },
    layouts::{
        Backend, Module, PrepareHint, Ring, ScratchArena, Standard, VecZnxBackendRef, VecZnxDftBackendMut, VecZnxDftBackendRef,
        VecZnxDftToBackendRef, VmpPMatBackendRef, VmpPMatToBackendRef,
    },
};

use crate::{
    ScratchArenaTakeGLWE,
    gadget::{
        gglwe_gadget_dft_apply, gglwe_gadget_dft_apply_tmp_bytes, gglwe_gadget_input_size, gglwe_product_output_size,
        precision_limbs,
    },
    layouts::{
        GGLWEInfos, GGLWEPreparedBackendRef, GLWEInfos, GLWEToBackendRef, GLWEViewMut, LWEInfos, TorusPrecision,
        assert_gglwe_product_fused, assert_glwe_keyswitch_dft_sum, assert_key_covers, assert_no_row_offset,
        check_keyswitch_dft_operands, gadget_product_limbs,
    },
    oep::{GGLWEProductDigitsStridedImpl, MAX_KEYSWITCH_BATCH, gglwe_product_digit_output_size},
};

impl<BE: Backend, Rg: Ring> GLWEKeyswitchInternal<BE, Rg> for Module<BE> where
    Self: GGLWEProductReference<BE, Rg>
        + VecZnxDftApply<BE, Rg>
        + GLWENormalize<BE, Rg>
        + VecZnxGadgetDecompose<BE, Rg>
        + VecZnxGadgetDecomposeTmpBytes
{
}

/// DFT-domain plumbing shared by the key-switch reference bodies.
///
/// Public because it appears in the `where` clause of the public
/// `glwe_keyswitch*_reference` functions: a backend forwarding to them by hand,
/// rather than through [`crate::impl_glwe_keyswitch_reference_full`], has to be
/// able to name the bound. Blanket-implemented for every `Module<BE>` that has
/// the underlying HAL ops, so there is nothing to implement.
pub trait GLWEKeyswitchInternal<BE: Backend, Rg: Ring = Standard>
where
    Self: GGLWEProductReference<BE, Rg>
        + VecZnxDftApply<BE, Rg>
        + GLWENormalize<BE, Rg>
        + VecZnxGadgetDecompose<BE, Rg>
        + VecZnxGadgetDecomposeTmpBytes,
{
    fn glwe_keyswitch_internal_from_sizes_tmp_bytes<K>(
        &self,
        mask_cols: usize,
        res_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        let canonical: usize = BE::scratch_aligned(BE::vec_znx_bytes_of(key_infos.n().as_usize(), mask_cols + 1, a_size));
        let fill = glwe_keyswitch_dft_fill_tmp_bytes(self, mask_cols, res_size, a_size, key_infos);
        canonical
            .checked_add(fill.max(self.glwe_normalize_tmp_bytes()))
            .expect("glwe_keyswitch_dft: scratch size overflows usize")
    }

    fn glwe_keyswitch_internal_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        self.glwe_keyswitch_internal_from_sizes_tmp_bytes(a_infos.rank().as_usize(), res_infos.size(), a_infos.size(), key_infos)
    }

    fn glwe_keyswitch_internal<'r, A>(
        &self,
        res: &mut VecZnxDftBackendMut<'r, BE, Rg>,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        A: GLWEToBackendRef<BE, Rg>,
    {
        assert_no_row_offset("glwe_keyswitch_internal", key);
        glwe_keyswitch_dft_canonical(self, res, a, key, scratch);
    }
}

/// `a` canonical at radix `tmp.base2k()`: `a` itself when it already is, else `tmp`, which `a` is normalized into.
///
/// The digits of a flagged `a` may be `+2^(base2k - 1)`, as a negation leaves them, which a normalization rewrites
/// with a carry. The two agree modulo 1 only: a reader that lowers the result, or needs the bits a normalization
/// gives, normalizes `a` itself.
pub(crate) fn glwe_canonical_at_radix<'s, BE, M, A, Rg: Ring>(
    module: &M,
    tmp: &'s mut GLWEViewMut<'_, BE, Rg>,
    a: &'s A,
    scratch: &mut ScratchArena<'_, BE>,
) -> GLWEBackendRef<'s, BE, Rg>
where
    BE: Backend,
    M: GLWENormalize<BE, Rg>,
    A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    if a.is_canonical() && a.base2k() == tmp.base2k() {
        a.to_backend_ref()
    } else {
        module.glwe_normalize(tmp, a, scratch);
        tmp.to_backend_ref()
    }
}

/// The gadget product of a key switch, `a`'s mask columns decomposed and
/// multiplied by `key`, into `res`: the input once canonical.
fn glwe_keyswitch_dft_canonical<BE, M, A, Rg: Ring>(
    module: &M,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &A,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEKeyswitchInternal<BE, Rg>,
    A: GLWEToBackendRef<BE, Rg>,
{
    let (mut a_tmp, mut scratch) = scratch.borrow().take_glwe_scratch(&a.to_backend_ref());
    let a = if a.is_canonical() {
        a.to_backend_ref()
    } else {
        module.glwe_normalize(&mut a_tmp, a, &mut scratch.borrow());
        a_tmp.to_backend_ref()
    };
    glwe_keyswitch_dft_fill(module, res, &&a, key, &mut scratch);
}

/// Scratch of [`glwe_keyswitch_dft_reference`] for an accumulator of `res_size` limbs.
pub fn glwe_keyswitch_dft_tmp_bytes_reference<BE, M, A, K, Rg: Ring>(
    module: &M,
    res_size: usize,
    a_infos: &A,
    key_infos: &K,
) -> usize
where
    BE: Backend,
    M: GLWEKeyswitchInternal<BE, Rg>,
    A: GLWEInfos,
    K: GGLWEInfos,
{
    operand_degree(module.n(), &[a_infos.n(), key_infos.n()]);
    module.glwe_keyswitch_internal_from_sizes_tmp_bytes(a_infos.rank().as_usize(), res_size, a_infos.size(), key_infos)
}

/// The gadget product of a key switch of `a = (b, a_1, ..., a_rank)` over the
/// `res.size()` limbs of the DFT accumulator `res`: `Σ_i decomp(a_i) · key_i`, the
/// whole switch but for the body `b`.
///
/// The caller finishes the switch with one `vec_znx_idft_normalize` per column,
/// passing the body of `a`, lowered by `key.k_offset()` bits, as the addend of
/// column 0 (see [`glwe_keyswitch_reference`]). `a` is at the key radix.
pub fn glwe_keyswitch_dft_reference<BE, M, A, Rg: Ring>(
    module: &M,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &A,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEKeyswitchInternal<BE, Rg>,
    A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    check_keyswitch_dft_operands(module, res, a, key);
    let tmp_bytes = glwe_keyswitch_dft_tmp_bytes_reference(module, res.size(), a, key);
    assert!(
        scratch.available() >= tmp_bytes,
        "scratch.available(): {} < GLWEKeyswitch::glwe_keyswitch_dft_tmp_bytes: {}",
        scratch.available(),
        tmp_bytes
    );
    glwe_keyswitch_dft_canonical(module, res, a, key, scratch);
}

pub(super) fn glwe_keyswitch_dft_sum_batch_size_reference<BE: GGLWEProductDigitsStridedImpl<Rg>, K: GGLWEInfos, Rg: Ring>(
    key_infos: &K,
) -> usize {
    BE::gglwe_products_batch_size(key_infos).clamp(1, MAX_KEYSWITCH_BATCH)
}

/// Scratch of [`glwe_keyswitch_dft_sum_reference`]. One bounded batch of operands lives beside
/// the larger of a single input's canonicalization and transform workspace and the product workspace.
pub fn glwe_keyswitch_dft_sum_tmp_bytes_reference<BE, A, K, Rg: Ring>(
    module: &Module<BE>,
    res_size: usize,
    a_infos: &A,
    key_infos: &K,
) -> usize
where
    BE: GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GLWEKeyswitchInternal<BE, Rg>,
    A: GLWEInfos,
    K: GGLWEInfos,
{
    let n = operand_degree(module.n(), &[a_infos.n(), key_infos.n()]);
    let (mask_cols, a_size) = (a_infos.rank().as_usize(), a_infos.size());
    let (operand_size, operand, transform) =
        glwe_keyswitch_operand_tmp_bytes(module, n, mask_cols, a_infos.k(), a_size, key_infos);
    let canonical = BE::scratch_aligned(BE::vec_znx_bytes_of(n, mask_cols + 1, a_size))
        .checked_add(module.glwe_normalize_tmp_bytes().max(transform))
        .expect("glwe_keyswitch_dft_sum: scratch size overflows usize");
    let products = BE::gglwe_products_sum_tmp_bytes(module, res_size, res_size, operand_size, key_infos);
    glwe_keyswitch_dft_sum_batch_size_reference::<BE, _, Rg>(key_infos)
        .checked_mul(BE::scratch_aligned(operand))
        .and_then(|bytes| bytes.checked_add(canonical.max(products)))
        .expect("glwe_keyswitch_dft_sum: scratch size overflows usize")
}

/// Reference of [`GLWEKeyswitch::glwe_keyswitch_dft_sum`](crate::GLWEKeyswitch::glwe_keyswitch_dft_sum),
/// forwarded by [`impl_glwe_keyswitch_reference_full!`](crate::impl_glwe_keyswitch_reference_full).
/// Transform only the inputs for the next product call. Each subsequent batch adds to the
/// same accumulator, so the default product needs just one live operand.
pub fn glwe_keyswitch_dft_sum_reference<BE, A, Rg: Ring>(
    module: &Module<BE>,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &[&A],
    keys: &[&GGLWEPreparedBackendRef<'_, BE, Rg>],
    accumulate: bool,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GLWEKeyswitchInternal<BE, Rg>,
    A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    assert_glwe_keyswitch_dft_sum(
        module,
        res,
        a,
        keys,
        scratch,
        glwe_keyswitch_dft_sum_tmp_bytes_reference::<BE, A, _, Rg>,
    );
    let batch = glwe_keyswitch_dft_sum_batch_size_reference::<BE, _, Rg>(keys[0]);
    let size = glwe_keyswitch_operand_size(a[0], keys[0]);
    let rank = a[0].rank().as_usize();
    let mut operands = ArrayVec::<_, MAX_KEYSWITCH_BATCH>::new();
    let mut rest = scratch.borrow();
    for _ in 0..a.len().min(batch) {
        let (operand, others) = rest.take_vec_znx_dft_scratch(res.n(), rank, size);
        operands.push(operand);
        rest = others;
    }
    for (i, (inputs, keys)) in a.chunks(batch).zip(keys.chunks(batch)).enumerate() {
        let mut views = ArrayVec::<_, MAX_KEYSWITCH_BATCH>::new();
        for ((operand, &input), &key) in operands.iter_mut().zip(inputs).zip(keys) {
            let (mut tmp, mut workspace) = rest.borrow().take_glwe_scratch(&input.to_backend_ref());
            let input = if input.is_canonical() {
                input.to_backend_ref()
            } else {
                module.glwe_normalize(&mut tmp, input, &mut workspace.borrow());
                tmp.to_backend_ref()
            };
            glwe_keyswitch_operand(module, operand, &&input, key, &mut workspace);
            views.push(operand.to_backend_ref());
        }
        let refs: ArrayVec<_, MAX_KEYSWITCH_BATCH> = views.iter().collect();
        BE::gglwe_products_sum(module, res, res.size(), &refs, keys, 1, accumulate || i > 0, &mut rest);
    }
}

/// Scratch of [`glwe_keyswitch_dft_add_reference`] for an accumulator of `res_size` limbs: the canonical copy of the
/// input, then its operand beside the transform or the selected fused product.
pub fn glwe_keyswitch_dft_add_tmp_bytes_reference<BE, A, K, Rg: Ring>(
    module: &Module<BE>,
    res_size: usize,
    a_infos: &A,
    key_infos: &K,
) -> usize
where
    BE: Backend + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GLWEKeyswitchInternal<BE, Rg>,
    A: GLWEInfos,
    K: GGLWEInfos,
{
    let n = operand_degree(module.n(), &[a_infos.n(), key_infos.n()]);
    let (mask_cols, a_size) = (a_infos.rank().as_usize(), a_infos.size());
    let (operand_size, operand, transform) =
        glwe_keyswitch_operand_tmp_bytes(module, n, mask_cols, a_infos.k(), a_size, key_infos);
    let product = BE::gglwe_product_fused_tmp_bytes(module, res_size, res_size, operand_size, key_infos);
    let fill = BE::scratch_aligned(operand)
        .checked_add(transform.max(product))
        .expect("glwe_keyswitch_dft_add: scratch size overflows usize");
    BE::scratch_aligned(BE::vec_znx_bytes_of(n, mask_cols + 1, a_size))
        .checked_add(module.glwe_normalize_tmp_bytes().max(fill))
        .expect("glwe_keyswitch_dft_add: scratch size overflows usize")
}

/// Reference of [`GLWEKeyswitchImpl::glwe_keyswitch_dft_add`](crate::oep::GLWEKeyswitchImpl::glwe_keyswitch_dft_add),
/// forwarded by [`impl_glwe_keyswitch_reference_full`](crate::impl_glwe_keyswitch_reference_full):
/// [`glwe_keyswitch_dft_reference`] added to the accumulator `res` through the selected `gglwe_product_fused`.
pub fn glwe_keyswitch_dft_add_reference<BE, A, Rg: Ring>(
    module: &Module<BE>,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &A,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GLWEKeyswitchInternal<BE, Rg>,
    A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    check_keyswitch_dft_operands(module, res, a, key);
    assert!(
        scratch.available() >= glwe_keyswitch_dft_add_tmp_bytes_reference(module, res.size(), a, key),
        "glwe_keyswitch_dft_add: scratch below its query"
    );
    let (mut a_tmp, mut scratch) = scratch.borrow().take_glwe_scratch(&a.to_backend_ref());
    let a = if a.is_canonical() {
        a.to_backend_ref()
    } else {
        module.glwe_normalize(&mut a_tmp, a, &mut scratch.borrow());
        a_tmp.to_backend_ref()
    };
    let (mut a_dft, mut scratch) =
        scratch.take_vec_znx_dft_scratch(res.n(), a.rank().as_usize(), glwe_keyswitch_operand_size(&a, key));
    glwe_keyswitch_operand(module, &mut a_dft, &&a, key, &mut scratch);
    let product_size = res.size();
    BE::gglwe_product_fused(
        module,
        res,
        product_size,
        &a_dft.to_backend_ref(),
        key,
        1,
        &[],
        None,
        true,
        &mut scratch,
    );
}

fn glwe_keyswitch_dft_fill_tmp_bytes<BE, M, K, Rg: Ring>(
    module: &M,
    mask_cols: usize,
    res_size: usize,
    a_size: usize,
    key_infos: &K,
) -> usize
where
    BE: Backend,
    M: GLWEKeyswitchInternal<BE, Rg>,
    K: GGLWEInfos,
{
    // This size-only query assumes full input limbs.
    let a_k = a_size
        .checked_mul(key_infos.base2k().as_usize())
        .and_then(|bits| u32::try_from(bits).ok())
        .map(TorusPrecision)
        .expect("glwe_keyswitch_dft: input precision overflows u32");
    let (operand_size, operand, transform) =
        glwe_keyswitch_operand_tmp_bytes(module, key_infos.n().as_usize(), mask_cols, a_k, a_size, key_infos);
    let product = module.gglwe_product_dft_tmp_bytes_reference(res_size, operand_size, key_infos);
    operand
        .checked_add(product.max(transform))
        .expect("glwe_keyswitch_dft: scratch size overflows usize")
}

/// The operand of a key switch of `a_size` limbs at degree `n`: its limbs, its DFT carve and the scratch of its transform.
fn glwe_keyswitch_operand_tmp_bytes<BE, M, K, Rg: Ring>(
    module: &M,
    n: usize,
    mask_cols: usize,
    a_k: TorusPrecision,
    a_size: usize,
    key_infos: &K,
) -> (usize, usize, usize)
where
    BE: Backend,
    M: GLWEKeyswitchInternal<BE, Rg>,
    K: GGLWEInfos,
{
    let (base2k, k_digit, dnum) = (key_infos.base2k(), key_infos.k_digit(), key_infos.dnum());
    let operand_size: usize = gglwe_gadget_input_size(base2k, k_digit, dnum, a_k, a_size);
    (
        operand_size,
        module.vec_znx_dft_bytes_of(n, mask_cols, operand_size),
        gglwe_gadget_dft_apply_tmp_bytes::<BE, _>(module, base2k, k_digit, dnum, a_k, a_size),
    )
}

impl<BE: Backend, Rg: Ring> GGLWEProductReference<BE, Rg> for Module<BE>
where
    BE: GGLWEProductDigitsStridedImpl<Rg>,
    Self: Sized
        + ModuleN
        + VecZnxDftBytesOf
        + VmpApplyDftToDftTmpBytes
        + VmpApplyDftToDftAddTmpBytes
        + VmpApplyDftToDft<BE, Rg>
        + VmpApplyDftToDftAdd<BE, Rg>
        + VecZnxDftCopy<BE, Rg>
        + VmpExtractSelectedRows<BE, Rg>
        + VmpPMatBytesOf,
{
    fn gglwe_product_dft_tmp_bytes_reference<K>(&self, res_size: usize, a_size: usize, key_infos: &K) -> usize
    where
        K: GGLWEInfos,
    {
        let dsize: usize = key_infos.dsize().into();
        let dnum: usize = key_infos.dnum().into();
        let cols_in: usize = key_infos.rank_in().into();
        let cols_out: usize = (key_infos.rank_out() + 1).into();
        let key_size: usize = key_infos.size();
        let product: usize = if dsize == 1 {
            self.vmp_apply_dft_to_dft_tmp_bytes(res_size, a_size, dnum, cols_in, cols_out, key_size)
        } else {
            BE::gglwe_product_digits_strided_tmp_bytes(self, res_size, cols_in, a_size, dsize, dnum, cols_in, cols_out, key_size)
        };
        if key_infos.stride() == 1 {
            product
        } else {
            // The gathered matrix is allocated with the key's hint (see the take
            // below); the layout infos do not carry it, so size for either
            // representation.
            let dense = self
                .vmp_pmat_bytes_of(
                    key_infos.n().as_usize(),
                    dnum,
                    cols_in,
                    cols_out,
                    key_size,
                    PrepareHint::Reuse,
                )
                .max(self.vmp_pmat_bytes_of(
                    key_infos.n().as_usize(),
                    dnum,
                    cols_in,
                    cols_out,
                    key_size,
                    PrepareHint::OneShot,
                ));
            dense
                .checked_add(product)
                .expect("gglwe_product_dft: scratch size overflows usize")
        }
    }

    fn gglwe_product_dft_reference<'r, 'a>(
        &self,
        res: &mut VecZnxDftBackendMut<'r, BE, Rg>,
        a: &VecZnxDftBackendRef<'a, BE, Rg>,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        term_count: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        let a_size = a.size();
        assert!(
            scratch.available() >= self.gglwe_product_dft_tmp_bytes_reference(res.size(), a_size, key),
            "scratch.available(): {} < GGLWEProductReference::gglwe_product_dft_tmp_bytes: {}",
            scratch.available(),
            self.gglwe_product_dft_tmp_bytes_reference(res.size(), a_size, key)
        );
        // A view reading one row out of every `stride` is gathered into a dense
        // matrix first, so the kernels below never see the row map.
        let stride: usize = key.stride();
        if stride == 1 {
            gglwe_product_pmat(self, res, a, key, &key.data, term_count, scratch);
            return;
        }
        let (rows, cols_in, cols_out) = (
            key.dnum().as_usize(),
            key.rank_in().as_usize(),
            (key.rank_out() + 1).as_usize(),
        );
        let key_size: usize = key.size();
        scratch.scope(|scratch_phase| {
            let (mut dense, mut scratch_1) =
                scratch_phase.take_vmp_pmat_scratch(res.n(), rows, cols_in, cols_out, key_size, key.data.hint());
            self.vmp_extract_selected_rows(&mut dense, &key.data, stride - 1, stride);
            gglwe_product_pmat(
                self,
                res,
                a,
                key,
                &dense.to_backend_ref(),
                term_count,
                &mut scratch_1.borrow(),
            );
        });
    }
}

/// One GGLWE product against an already dense matrix, with the key's own
/// layout supplying the digit geometry.
fn gglwe_product_pmat<BE, Rg: Ring>(
    module: &Module<BE>,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    pmat: &VmpPMatBackendRef<'_, BE, Rg>,
    term_count: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: VmpApplyDftToDft<BE, Rg>,
{
    // One limb per digit is a plain VMP, not a strided gather; the hook below
    // is only ever entered with `dsize >= 2`.
    let dsize: usize = key.dsize().into();
    if dsize == 1 {
        module.vmp_apply_dft_to_dft(res, a, pmat, 0, scratch);
    } else {
        let product_limbs = gglwe_product_limbs(key, term_count);
        BE::gglwe_product_digits_strided(module, res, a, dsize, product_limbs, pmat, scratch);
    }
}

/// Spill width `product_limbs` of [`GGLWEProductDigitsStridedImpl::gglwe_product_digits_strided`] for products against
/// `key`, accumulated `term_count` times before normalization.
pub fn gglwe_product_limbs<K: GGLWEInfos>(key: &K, term_count: usize) -> usize {
    let product_terms = key
        .n()
        .as_usize()
        .saturating_mul(key.dnum().as_usize())
        .saturating_mul(key.dsize().as_usize())
        .saturating_mul(key.rank_in().as_usize().max(1))
        .saturating_mul(term_count.max(1));
    gadget_product_limbs(key.base2k(), product_terms)
}

/// Default DFT-domain gadget product used by key-switching and external products.
///
/// Public so backend forwarders can name the bound. It centralizes the
/// `dsize == 1` specialization before dispatching to the backend hook.
pub trait GGLWEProductReference<BE: Backend, Rg: Ring = Standard>
where
    Self: Sized
        + ModuleN
        + VecZnxDftBytesOf
        + VmpApplyDftToDftTmpBytes
        + VmpApplyDftToDftAddTmpBytes
        + VmpApplyDftToDft<BE, Rg>
        + VmpApplyDftToDftAdd<BE, Rg>
        + VecZnxDftCopy<BE, Rg>
        + VmpExtractSelectedRows<BE, Rg>
        + VmpPMatBytesOf,
{
    fn gglwe_product_dft_tmp_bytes_reference<K>(&self, res_size: usize, a_size: usize, key_infos: &K) -> usize
    where
        K: GGLWEInfos;

    /// Applies one GGLWE product into a DFT accumulator that will contain
    /// `term_count` such products before normalization.
    fn gglwe_product_dft_reference<'r, 'a>(
        &self,
        res: &mut VecZnxDftBackendMut<'r, BE, Rg>,
        a: &VecZnxDftBackendRef<'a, BE, Rg>,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        term_count: usize,
        scratch: &mut ScratchArena<'_, BE>,
    );
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn gglwe_product_idft_normalize_reference<BE, M, Rg: Ring>(
    module: &M,
    res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, BE, Rg>,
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
    crate::layouts::assert_gglwe_product_idft_normalize("gglwe_product_idft_normalize", res, res_dft, a, key, addends, body);
    poulpy_hal::oep::check_rounding_parameters::<BE>(res.size(), res_base2k, res_k, a_base2k, false);
    assert!(
        scratch.available()
            >= gglwe_product_idft_normalize_tmp_bytes_reference(module, res.size(), res_dft.size(), a.size(), key),
        "gglwe_product_idft_normalize: scratch below its query"
    );
    // The product into `res_dft`, then the addends over the limbs both have.
    module.gglwe_product_dft_reference(res_dft, a, key, term_count, &mut scratch.borrow());
    for (col, addend) in addends.iter().enumerate() {
        if let Some((addend, addend_col)) = addend {
            module.vec_znx_dft_add_assign(res_dft, col, addend, *addend_col);
        }
    }
    for col in 0..res_dft.cols() {
        module.vec_znx_idft_normalize(
            res,
            res_base2k,
            res_k,
            res_offset,
            col,
            res_dft,
            col,
            a_base2k,
            if col == 0 { body } else { None },
            None,
            &mut scratch.borrow(),
        );
    }
}

#[doc(hidden)]
pub fn gglwe_product_idft_normalize_tmp_bytes_reference<BE, M, K, Rg: Ring>(
    module: &M,
    res_size: usize,
    product_size: usize,
    a_size: usize,
    key_infos: &K,
) -> usize
where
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
    K: GGLWEInfos,
{
    module
        .gglwe_product_dft_tmp_bytes_reference(product_size, a_size, key_infos)
        .max(module.vec_znx_idft_normalize_tmp_bytes(res_size, product_size))
}

#[doc(hidden)]
pub fn gglwe_product_fused_tmp_bytes_reference<BE, M, K, Rg: Ring>(
    module: &M,
    res_size: usize,
    product_size: usize,
    a_size: usize,
    key_infos: &K,
) -> usize
where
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
    K: GGLWEInfos,
{
    // The product, then its automorphism added into `res`.
    let n = operand_degree(module.n(), &[key_infos.n()]);
    let cols: usize = (key_infos.rank_out() + 1).into();
    BE::scratch_aligned(module.vec_znx_dft_bytes_of(n, cols, product_size))
        .checked_add(
            module
                .gglwe_product_dft_tmp_bytes_reference(product_size, a_size, key_infos)
                .max(module.vec_znx_dft_automorphism_add_with_plan_tmp_bytes(res_size, product_size)),
        )
        .expect("gglwe_product_fused: scratch size overflows usize")
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn gglwe_product_fused_reference<BE, M, Rg: Ring>(
    module: &M,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    product_size: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    term_count: usize,
    addends: &[Option<(&VecZnxDftBackendRef<'_, BE, Rg>, usize)>],
    automorphism: Option<&<M as VecZnxDftAutomorphismPlan<BE, Rg>>::Plan>,
    accumulate: bool,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GGLWEProductReference<BE, Rg>
        + VecZnxDftAddAssign<BE, Rg>
        + VecZnxDftAutomorphism<BE, Rg>
        + VecZnxDftAutomorphismAddWithPlanTmpBytes
        + VecZnxDftCopy<BE, Rg>
        + VecZnxIdftNormalize<BE, Rg>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxDftApply<BE, Rg>
        + VecZnxGadgetDecompose<BE, Rg>
        + VecZnxGadgetDecomposeTmpBytes,
{
    use poulpy_hal::layouts::VecZnxDftToBackendRef;
    assert_gglwe_product_fused(res, product_size, a, key, addends, scratch, || {
        gglwe_product_fused_tmp_bytes_reference(module, res.size(), product_size, a.size(), key)
    });
    let cols = res.cols();
    let (mut product, mut scratch_1) = scratch.borrow().take_vec_znx_dft_scratch(res.n(), cols, product_size);
    module.gglwe_product_dft_reference(&mut product, a, key, term_count, &mut scratch_1.borrow());
    for (col, addend) in addends.iter().enumerate() {
        if let Some((addend, addend_col)) = addend {
            module.vec_znx_dft_add_assign(&mut product, col, addend, *addend_col);
        }
    }
    let product = product.to_backend_ref();
    for col in 0..cols {
        match (automorphism, accumulate) {
            (None, true) => module.vec_znx_dft_add_assign(res, col, &product, col),
            (None, false) => module.vec_znx_dft_copy(1, 0, res, col, &product, col),
            (Some(plan), true) => module.vec_znx_dft_automorphism_add_with_plan(plan, res, col, &product, col, &mut scratch_1),
            (Some(plan), false) => module.vec_znx_dft_automorphism_with_plan(plan, res, col, &product, col),
        }
    }
}

/// Scratch bound of [`gglwe_product_digits_strided_reference`].
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn gglwe_product_digits_strided_tmp_bytes_reference<BE: Backend>(
    module: &Module<BE>,
    res_size: usize,
    a_cols: usize,
    a_size: usize,
    dsize: usize,
    pmat_rows: usize,
    pmat_cols_in: usize,
    pmat_cols_out: usize,
    pmat_size: usize,
) -> usize
where
    Module<BE>: VecZnxDftBytesOf + VmpApplyDftToDftTmpBytes + VmpApplyDftToDftAddTmpBytes,
{
    assert_ne!(dsize, 0);
    let digit_size = a_size.div_ceil(dsize).min(pmat_rows);
    let apply = module.vmp_apply_dft_to_dft_tmp_bytes(res_size, digit_size, pmat_rows, pmat_cols_in, pmat_cols_out, pmat_size);
    let accumulate =
        module.vmp_apply_dft_to_dft_add_tmp_bytes(res_size, digit_size, pmat_rows, pmat_cols_in, pmat_cols_out, pmat_size);
    module
        .vec_znx_dft_bytes_of(module.n(), a_cols, digit_size)
        .checked_add(apply.max(accumulate))
        .expect("gglwe_product_digits_strided: scratch size overflows usize")
}

/// Canonical GGLWE product over interleaved gadget digits: digit `di` gathers
/// the source limbs congruent to `dsize - 1 - di` modulo `dsize`. Reference
/// semantics for every backend hook.
///
/// This reference body requires [`Backend::DFT_LIMBS_CONTIGUOUS`] because later
/// digits accumulate into partial DFT views. Instantiating it without that
/// capability fails at compile time. Other layouts must implement
/// [`GGLWEProductDigitsStridedImpl`] instead of forwarding to this body.
#[doc(hidden)]
pub fn gglwe_product_digits_strided_reference<BE: Backend, Rg: Ring>(
    module: &Module<BE>,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    dsize: usize,
    product_limbs: usize,
    pmat: &poulpy_hal::layouts::VmpPMatBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    Module<BE>: VecZnxDftBytesOf + VecZnxDftCopy<BE, Rg> + VmpApplyDftToDft<BE, Rg> + VmpApplyDftToDftAdd<BE, Rg>,
{
    const {
        assert!(
            BE::DFT_LIMBS_CONTIGUOUS,
            "the reference interleaved-digit product requires contiguous DFT limbs; implement GGLWEProductDigitsStridedImpl for other layouts"
        );
    }
    assert_ne!(dsize, 0);
    let cols = a.cols();
    let a_size = a.size();
    let dnum = pmat.rows();
    for di in 0..dsize {
        let digit_size = ((a_size + di) / dsize).min(dnum);
        let (mut digit, mut digit_scratch) = scratch.borrow().take_vec_znx_dft_scratch(res.n(), cols, digit_size);
        for col in 0..cols {
            module.vec_znx_dft_copy(dsize, dsize - di - 1, &mut digit, col, a, col);
        }
        // Digit-width contract on `GLWEKeyswitchReference`: `di == 0` overwrites at
        // full width, the accumulating digits above it are narrowed.
        if di == 0 {
            module.vmp_apply_dft_to_dft(res, &digit.to_backend_ref(), pmat, 0, &mut digit_scratch);
        } else {
            let compute_size = gglwe_product_digit_output_size(res.size(), pmat.size(), dsize, di, product_limbs);
            let mut res_view = res.with_size_mut(compute_size);
            module.vmp_apply_dft_to_dft_add(&mut res_view, &digit.to_backend_ref(), pmat, di, &mut digit_scratch);
        }
    }
}

// === Free-function defaults for GLWEKeyswitchReference ===

use poulpy_hal::{
    api::{
        VecZnxBigAddSmallAssign, VecZnxBigBytesOf, VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes, VecZnxIdftApply,
        VecZnxIdftApplyTmpBytes, VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes, VecZnxNormalize, VecZnxNormalizeAssign,
        VecZnxNormalizeTmpBytes,
    },
    layouts::{VecZnxBigToBackendRef, VecZnxToBackendRef, vec_znx_backend_ref_from_ref},
};

use crate::layouts::operand_degree;
use crate::{
    layouts::{GLWEBackendRef, GLWELayout, GLWEToBackendMut},
    reference::keyswitching::GLWEKeyswitchReference,
};

fn glwe_keyswitch_dft_fill<'r, BE, M, A, Rg: Ring>(
    module: &M,
    res: &mut VecZnxDftBackendMut<'r, BE, Rg>,
    a: &A,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    A: GLWEToBackendRef<BE, Rg>,
    M: GLWEKeyswitchInternal<BE, Rg>,
{
    let a = a.to_backend_ref();
    assert_eq!(a.base2k(), key.base2k());
    let tmp_bytes = glwe_keyswitch_dft_fill_tmp_bytes(module, a.rank().as_usize(), res.size(), a.size(), key);
    assert!(
        scratch.available() >= tmp_bytes,
        "scratch.available(): {} < GLWEKeyswitchInternal::glwe_keyswitch_internal_tmp_bytes: {}",
        scratch.available(),
        tmp_bytes
    );
    scratch.scope(|scratch_phase| {
        let (mut a_dft, mut scratch_1) =
            scratch_phase.take_vec_znx_dft_scratch(res.n(), a.rank().as_usize(), glwe_keyswitch_operand_size(&a, key));
        glwe_keyswitch_operand(module, &mut a_dft, &&a, key, &mut scratch_1);
        let a_dft_ref = a_dft.to_backend_ref();
        module.gglwe_product_dft_reference(res, &a_dft_ref, key, 1, &mut scratch_1.borrow());
    });
}

/// Limbs of the gadget operand [`glwe_keyswitch_operand`] lays the mask of `a` out on.
pub(crate) fn glwe_keyswitch_operand_size<A: GLWEInfos, K: GGLWEInfos>(a: &A, key: &K) -> usize {
    gglwe_gadget_input_size(key.base2k(), key.k_digit(), key.dnum(), a.k(), a.size())
}

/// The mask columns of `a`, laid out on the digit grid of `key` and transformed:
/// the operand of the gadget product of a key switch, into `a_dft` of
/// [`glwe_keyswitch_operand_size`] limbs.
pub(crate) fn glwe_keyswitch_operand<BE, M, A, Rg: Ring>(
    module: &M,
    a_dft: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &A,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    A: GLWEToBackendRef<BE, Rg>,
    M: GLWEKeyswitchInternal<BE, Rg>,
{
    let a = a.to_backend_ref();
    let (base2k, k_digit, dnum) = (key.base2k(), key.k_digit(), key.dnum());
    for col_i in 0..a.rank().as_usize() {
        let a_data: &VecZnxBackendRef<'_, BE, Rg> = &a.data;
        gglwe_gadget_dft_apply(
            module,
            a_dft,
            col_i,
            a_data,
            col_i + 1,
            base2k,
            k_digit,
            dnum,
            a.k(),
            &mut scratch.borrow(),
        );
    }
}

#[allow(private_bounds)]
pub fn glwe_keyswitch_tmp_bytes_reference<BE, R, A, K, Rg: Ring>(
    module: &Module<BE>,
    res_infos: &R,
    a_infos: &A,
    key_infos: &K,
) -> usize
where
    BE: Backend + crate::oep::GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GLWEBytesOf<BE>
        + ModuleN
        + GLWEKeyswitchInternal<BE, Rg>
        + GLWENormalize<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxBigBytesOf
        + VecZnxIdftApplyTmpBytes
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxBigNormalizeTmpBytes
        + VecZnxNormalizeTmpBytes,
    R: GLWEInfos,
    A: GLWEInfos,
    K: GGLWEInfos,
{
    let n = operand_degree(module.n(), &[res_infos.n(), a_infos.n(), key_infos.n()]);

    let output_cols = res_infos.rank().as_usize() + 1;
    let mask_cols = a_infos.rank().as_usize();
    let output_size = gglwe_product_output_size(res_infos, a_infos, key_infos);
    let a_dft_size = a_infos.k().div_ceil(key_infos.base2k()) as usize;
    let lvl_0: usize = module.vec_znx_dft_bytes_of(n, output_cols, output_size);
    let lvl_1_big: usize = module.vec_znx_big_bytes_of(n, output_cols, output_size);
    let consume_tmp: usize = module.vec_znx_idft_normalize_tmp_bytes(output_size, output_size);
    let lvl_1: usize = consume_tmp.max(
        lvl_1_big
            + module
                .vec_znx_idft_apply_tmp_bytes()
                .max(module.vec_znx_big_normalize_tmp_bytes()),
    );
    let lvl_2: usize = if a_infos.base2k() != key_infos.base2k() || key_infos.k_offset().0 > 0 {
        let small_term_tmp: usize = BE::vec_znx_bytes_of(n, 1, output_size);
        let a_conv_infos: GLWELayout = GLWELayout {
            n: a_infos.n(),
            base2k: key_infos.base2k(),
            k: a_infos.k(),
            rank: a_infos.rank(),
        };
        let lvl_2_0: usize = module.glwe_bytes_of_from_infos(&a_conv_infos);
        let lvl_2_1: usize = module
            .vec_znx_normalize_tmp_bytes()
            .max(module.glwe_keyswitch_internal_from_sizes_tmp_bytes(mask_cols, output_size, a_dft_size, key_infos));
        let lvl_2_2: usize = small_term_tmp
            + consume_tmp.max(
                lvl_1_big
                    + module
                        .vec_znx_idft_apply_tmp_bytes()
                        .max(module.vec_znx_big_normalize_tmp_bytes())
                        .max(module.vec_znx_normalize_tmp_bytes()),
            );
        lvl_2_0 + lvl_2_1.max(lvl_2_2)
    } else {
        // The gadget operand is held across the product and the normalization.
        let operand_size = gglwe_gadget_input_size(
            key_infos.base2k(),
            key_infos.k_digit(),
            key_infos.dnum(),
            a_infos.k(),
            a_dft_size,
        );
        lvl_1
            .max(module.glwe_keyswitch_internal_from_sizes_tmp_bytes(mask_cols, output_size, a_dft_size, key_infos))
            .max(
                BE::scratch_aligned(module.vec_znx_dft_bytes_of(n, mask_cols, operand_size))
                    + BE::gglwe_product_idft_normalize_tmp_bytes(module, res_infos.size(), output_size, operand_size, key_infos),
            )
    };

    BE::scratch_aligned(module.glwe_bytes_of_from_infos(a_infos)) + (lvl_0 + lvl_2).max(module.glwe_normalize_tmp_bytes())
}

pub fn glwe_keyswitch_reference<BE, R, A, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    a: &A,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend + crate::oep::GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GLWEBytesOf<BE>
        + GLWEKeyswitchReference<BE, Rg>
        + ModuleN
        + GLWEKeyswitchInternal<BE, Rg>
        + GLWENormalize<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxIdftNormalize<BE, Rg>
        + VecZnxNormalize<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
    A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    assert_eq!(
        a.rank(),
        key.rank_in(),
        "a.rank(): {} != b.rank_in(): {}",
        a.rank(),
        key.rank_in()
    );
    assert_eq!(
        res.rank(),
        key.rank_out(),
        "res.rank(): {} != b.rank_out(): {}",
        res.rank(),
        key.rank_out()
    );

    operand_degree(module.n(), &[res.n(), a.n(), key.n()]);
    assert_key_covers("glwe_keyswitch", a.k(), key);

    assert!(
        scratch.available() >= module.glwe_keyswitch_tmp_bytes_reference(res, a, key),
        "scratch.available(): {} < GLWEKeyswitch::glwe_keyswitch_tmp_bytes: {}",
        scratch.available(),
        module.glwe_keyswitch_tmp_bytes_reference(res, a, key)
    );

    let k_offset: usize = key.k_offset().as_usize();

    let output_size = gglwe_product_output_size(res, a, key);

    let a_base2k: usize = a.base2k().into();
    let key_base2k: usize = key.base2k().into();
    let res_base2k: usize = res.base2k().into();
    let res_k = res.k().as_usize();
    let cols: usize = (res.rank() + 1).into();

    let (mut res_dft, scratch_1) = scratch
        .borrow()
        .take_vec_znx_dft_scratch(res.n().as_usize(), cols, output_size);

    if a_base2k != key_base2k || k_offset > 0 {
        let canonical: bool = a.is_canonical();
        let a = a.to_backend_ref();
        let a_k: usize = a.k().into();
        let (mut a_tmp, mut scratch_2) = scratch_1.take_glwe_scratch(&GLWELayout {
            n: a.n(),
            base2k: key.base2k(),
            k: a.k(),
            rank: a.rank(),
        });
        // One normalization brings a mask column to the radix of the key, canonical.
        if canonical && a_base2k == key_base2k {
            glwe_keyswitch_dft_fill(module, &mut res_dft, &&a, key, &mut scratch_2.borrow());
        } else {
            for col in 1..a.rank().as_usize() + 1 {
                module.vec_znx_normalize(
                    &mut a_tmp.data,
                    key_base2k,
                    a_k,
                    0,
                    col,
                    &a.data,
                    a_base2k,
                    col,
                    &mut scratch_2.borrow(),
                );
            }
            glwe_keyswitch_dft_fill(module, &mut res_dft, &&a_tmp.to_backend_ref(), key, &mut scratch_2.borrow());
        }

        let (mut a_body, scratch_3) = scratch_2.take_vec_znx_scratch(a.n().as_usize(), 1, a.size());
        let (mut res_small, mut scratch_4) =
            scratch_3.take_vec_znx_scratch(a.n().as_usize(), 1, (a_k + k_offset).div_ceil(key_base2k));
        // An input of precision 0 has no limb.
        let mut body = (a_k > 0).then(|| vec_znx_backend_ref_from_ref::<BE, Rg>(&a.data));
        // Lowering keeps the integer part of the digits it reads, so a body that is not canonical is normalized first.
        if let Some(lazy) = body.as_ref().filter(|_| k_offset > 0 && !canonical) {
            module.vec_znx_normalize(&mut a_body, a_base2k, a_k, 0, 0, lazy, a_base2k, 0, &mut scratch_4.borrow());
            body = Some(a_body.to_backend_ref());
        }
        // One normalization brings the body to the radix of the key at its own place, `k_offset` bits below the input,
        // on limbs the product has, see `gglwe_product_output_size`.
        if let Some(source) = &body {
            module.vec_znx_normalize(
                &mut res_small,
                key_base2k,
                a_k + k_offset,
                -(k_offset as i64),
                0,
                source,
                a_base2k,
                0,
                &mut scratch_4.borrow(),
            );
            body = Some(res_small.to_backend_ref());
        }

        res.set_canonical(true);
        let mut res_ref = res.to_backend_mut();
        for i in 0..cols {
            let addend = body.as_ref().filter(|_| i == 0).map(|body| (body, 0));
            module.vec_znx_idft_normalize(
                &mut res_ref.data,
                res_base2k,
                res_k,
                0,
                i,
                &mut res_dft,
                i,
                key_base2k,
                addend,
                None,
                &mut scratch_4.borrow(),
            );
        }
    } else {
        let (mut a_tmp, mut scratch_2) = scratch_1.take_glwe_scratch(a);
        let a = if a.is_canonical() {
            a.to_backend_ref()
        } else {
            module.glwe_normalize(&mut a_tmp, a, &mut scratch_2.borrow());
            a_tmp.to_backend_ref()
        };
        // The gadget operand, then the product, its inverse and the normalization as one step.
        let (mut a_dft, mut scratch_3) =
            scratch_2.take_vec_znx_dft_scratch(a.n().as_usize(), a.rank().as_usize(), glwe_keyswitch_operand_size(&a, key));
        glwe_keyswitch_operand(module, &mut a_dft, &&a, key, &mut scratch_3);
        glwe_keyswitch_from_operand(module, res, &mut res_dft, &a, &a_dft.to_backend_ref(), key, &mut scratch_3);
    }
}

/// The key switch of `a`, canonical and at the radix of `key`, which has no row offset, from its gadget operand
/// `a_dft` ([`glwe_keyswitch_operand`]): the product, its inverse transform and the normalization into `res`, with the
/// body of `a` added back. `res_dft` holds the product, on [`gglwe_product_output_size`] limbs.
pub(crate) fn glwe_keyswitch_from_operand<BE, R, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    res_dft: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &GLWEBackendRef<'_, BE, Rg>,
    a_dft: &VecZnxDftBackendRef<'_, BE, Rg>,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend + crate::oep::GGLWEProductDigitsStridedImpl<Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
{
    let res_base2k: usize = res.base2k().into();
    let res_k = res.k().as_usize();
    res.set_canonical(true);
    let mut res_ref = res.to_backend_mut();
    // The body adds back only the limbs the input's precision covers.
    let a_body = precision_limbs::<BE, Rg>(&a.data, a.base2k(), a.k());
    BE::gglwe_product_idft_normalize(
        module,
        &mut res_ref.data,
        res_base2k,
        res_k,
        0,
        res_dft,
        a_dft,
        key,
        1,
        &[],
        a_body.as_ref().map(|body| (body, 0)),
        key.base2k().into(),
        None,
        &mut scratch.borrow(),
    );
}

pub fn glwe_keyswitch_assign_reference<BE, M, R, Rg: Ring>(
    module: &M,
    res: &mut R,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEBytesOf<BE>
        + GLWEKeyswitchReference<BE, Rg>
        + ModuleN
        + GLWEKeyswitchInternal<BE, Rg>
        + GLWENormalize<BE, Rg>
        + VecZnxBigAddSmallAssign<BE, Rg>
        + VecZnxBigBytesOf
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxIdftApply<BE, Rg>
        + VecZnxNormalizeAssign<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
{
    assert_eq!(
        res.rank(),
        key.rank_in(),
        "res.rank(): {} != a.rank_in(): {}",
        res.rank(),
        key.rank_in()
    );
    assert_eq!(
        res.rank(),
        key.rank_out(),
        "res.rank(): {} != b.rank_out(): {}",
        res.rank(),
        key.rank_out()
    );

    operand_degree(module.n(), &[res.n(), key.n()]);
    assert_key_covers("glwe_keyswitch_assign", res.k(), key);

    assert!(
        scratch.available() >= module.glwe_keyswitch_tmp_bytes_reference(res, res, key),
        "scratch.available(): {} < GLWEKeyswitch::glwe_keyswitch_tmp_bytes: {}",
        scratch.available(),
        module.glwe_keyswitch_tmp_bytes_reference(res, res, key)
    );

    let output_size = gglwe_product_output_size(res, res, key);

    let res_base2k: usize = res.base2k().as_usize();
    let res_k = res.k().as_usize();
    let key_base2k: usize = key.base2k().as_usize();
    if !res.is_canonical() && res_base2k == key_base2k {
        module.glwe_normalize_assign(res, scratch);
    }
    let cols: usize = (res.rank() + 1).into();
    let (mut res_dft, mut scratch_1) = scratch
        .borrow()
        .take_vec_znx_dft_scratch(res.n().as_usize(), cols, output_size);

    let (res_big, mut scratch) = if res_base2k != key_base2k {
        let (mut res_conv, mut scratch_3) = scratch_1.take_glwe_scratch(&GLWELayout {
            n: res.n(),
            base2k: key.base2k(),
            k: res.k(),
            rank: res.rank(),
        });
        module.glwe_normalize(&mut res_conv, res, &mut scratch_3.borrow());

        module.glwe_keyswitch_internal(&mut res_dft, &res_conv, key, &mut scratch_3);

        let (mut res_big, mut scratch) = scratch_3.take_vec_znx_big_scratch(res.n().as_usize(), cols, output_size);
        let res_dft_ref = res_dft.to_backend_ref();
        for i in 0..cols {
            module.vec_znx_idft_apply(&mut res_big, i, &res_dft_ref, i, &mut scratch);
        }
        module.vec_znx_big_add_small_assign(&mut res_big, 0, &res_conv.to_backend_ref().data, 0);
        (res_big, scratch)
    } else {
        {
            let mut ks_scratch = scratch_1.borrow();
            module.glwe_keyswitch_internal(&mut res_dft, res, key, &mut ks_scratch);
        }
        let res_ref = GLWEToBackendRef::<BE, Rg>::to_backend_ref(res);
        let (mut res_big, mut scratch) = scratch_1.take_vec_znx_big_scratch(res.n().as_usize(), cols, output_size);
        let res_dft_ref = res_dft.to_backend_ref();
        for i in 0..cols {
            module.vec_znx_idft_apply(&mut res_big, i, &res_dft_ref, i, &mut scratch);
        }
        module.vec_znx_big_add_small_assign(&mut res_big, 0, &res_ref.data, 0);
        (res_big, scratch)
    };
    let res_big_ref = res_big.to_backend_ref();
    res.set_canonical(true);
    let mut res_ref = res.to_backend_mut();
    for i in 0..cols {
        module.vec_znx_big_normalize(
            &mut res_ref.data,
            res_base2k,
            res_k,
            0,
            i,
            &res_big_ref,
            key_base2k,
            i,
            None,
            &mut scratch.borrow(),
        );
    }
}

/// Scratch of [`gglwe_product_from_dft`] for a source of rank `rank` and `source_size` limbs:
/// its operand beside the operand's own work, then the fused product.
pub(crate) fn gglwe_product_from_dft_tmp_bytes<BE, K, Rg: Ring>(
    module: &Module<BE>,
    rank: usize,
    source_size: usize,
    key_infos: &K,
) -> usize
where
    BE: GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: ModuleN + VecZnxDftBytesOf + poulpy_hal::api::VecZnxIdftNormalizeTmpBytes + VecZnxGadgetDecomposeTmpBytes,
    K: GGLWEInfos,
{
    let key_size = key_infos.size();
    let operand_size = crate::gadget::gglwe_gadget_dft_operand_size(key_infos, source_size, key_size);
    let operand = module.vec_znx_dft_bytes_of(key_infos.n().as_usize(), rank, operand_size);
    BE::scratch_aligned(operand)
        + crate::gadget::gglwe_gadget_dft_apply_from_dft_tmp_bytes::<BE, _, _>(module, source_size, key_size, key_infos)
        + BE::gglwe_product_fused_tmp_bytes(module, source_size.max(key_size), key_size, operand_size, key_infos)
}

/// One key switch of a source in the transform domain: its operand laid out
/// ([`gglwe_gadget_dft_apply_from_dft`](crate::gadget::gglwe_gadget_dft_apply_from_dft)), then its product by `key` over `output_size` limbs, at most
/// `key.size()`, with column 0 of `source` added and stored or accumulated through the
/// plan `automorphism`, or as it is without one ([`GGLWEProductDigitsStridedImpl::gglwe_product_fused`]). The mask
/// columns of `source` are unspecified afterwards.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gglwe_product_from_dft<BE, Rg: Ring>(
    module: &Module<BE>,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    source: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    source_base2k: usize,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    output_size: usize,
    term_count: usize,
    automorphism: Option<&<BE as poulpy_hal::oep::HalVecZnxDftImpl<Rg>>::AutomorphismPlan>,
    accumulate: bool,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GGLWEProductReference<BE, Rg>
        + VecZnxDftAddAssign<BE, Rg>
        + VecZnxDftAutomorphism<BE, Rg>
        + VecZnxDftAutomorphismAddWithPlanTmpBytes
        + VecZnxIdftNormalize<BE, Rg>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxDftApply<BE, Rg>
        + VecZnxGadgetDecompose<BE, Rg>
        + VecZnxGadgetDecomposeTmpBytes,
{
    let output_size = output_size.min(key.size());
    let operand_size = crate::gadget::gglwe_gadget_dft_operand_size(key, source.size(), output_size);
    let (mut operand, mut scratch_1) = scratch
        .borrow()
        .take_vec_znx_dft_scratch(res.n(), res.cols() - 1, operand_size);
    crate::gadget::gglwe_gadget_dft_apply_from_dft(module, &mut operand, source, source_base2k, key, output_size, &mut scratch_1);
    BE::gglwe_product_fused(
        module,
        res,
        output_size,
        &operand.to_backend_ref(),
        key,
        term_count,
        &[Some((&poulpy_hal::layouts::vec_znx_dft_backend_ref_from_mut(source), 0))],
        automorphism,
        accumulate,
        &mut scratch_1,
    );
}

/// Reference of [`GGLWEProductDigitsStridedImpl::gglwe_products_from_dft`](crate::oep::GGLWEProductDigitsStridedImpl::gglwe_products_from_dft),
/// which [`impl_gglwe_product_digits_strided_reference!`](crate::impl_gglwe_product_digits_strided_reference) forwards to:
/// every item checked, then one source at a time, its operand laid out and its product taken
/// ([`gglwe_gadget_dft_apply_from_dft`](crate::gadget::gglwe_gadget_dft_apply_from_dft), [`GGLWEProductDigitsStridedImpl::gglwe_product_fused`]).
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn gglwe_products_from_dft_reference<BE, Rg: Ring>(
    module: &Module<BE>,
    p: i64,
    term_count: usize,
    res: &mut [VecZnxDftBackendMut<'_, BE, Rg>],
    output_size: usize,
    accumulate: &[bool],
    sources: &mut [VecZnxDftBackendMut<'_, BE, Rg>],
    source_sizes: &[usize],
    source_base2k: usize,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GGLWEProductReference<BE, Rg>
        + VecZnxDftAddAssign<BE, Rg>
        + VecZnxDftAutomorphism<BE, Rg>
        + VecZnxDftAutomorphismAddWithPlanTmpBytes
        + VecZnxIdftNormalize<BE, Rg>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxDftApply<BE, Rg>
        + VecZnxGadgetDecompose<BE, Rg>
        + VecZnxGadgetDecomposeTmpBytes,
{
    assert!(
        sources.len() == res.len() && source_sizes.len() == res.len() && accumulate.len() == res.len(),
        "gglwe_products_from_dft: items of different lengths"
    );
    for i in 0..res.len() {
        crate::layouts::assert_gglwe_product_from_dft(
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
    let source_size = source_sizes.iter().copied().max().unwrap_or(0);
    assert!(
        scratch.available() >= gglwe_products_from_dft_tmp_bytes_reference(module, res.len(), first.cols() - 1, source_size, key),
        "gglwe_products_from_dft: scratch below its query"
    );
    // One plan serves every source.
    let plan = (p != 1).then(|| BE::vec_znx_dft_automorphism_plan(module, first.n(), p));
    for (i, res) in res.iter_mut().enumerate() {
        let mut source = sources[i].with_limb_range_mut(0, source_sizes[i]);
        gglwe_product_from_dft(
            module,
            res,
            &mut source,
            source_base2k,
            key,
            output_size,
            term_count,
            plan.as_ref(),
            accumulate[i],
            scratch,
        );
    }
}

/// Scratch of [`gglwe_products_from_dft_reference`], the reference of
/// [`GGLWEProductDigitsStridedImpl::gglwe_products_from_dft_tmp_bytes`](crate::oep::GGLWEProductDigitsStridedImpl::gglwe_products_from_dft_tmp_bytes):
/// one source at a time, whatever their `count`.
#[doc(hidden)]
pub fn gglwe_products_from_dft_tmp_bytes_reference<BE, K, Rg: Ring>(
    module: &Module<BE>,
    _count: usize,
    rank: usize,
    source_size: usize,
    key_infos: &K,
) -> usize
where
    BE: GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: ModuleN + VecZnxDftBytesOf + poulpy_hal::api::VecZnxIdftNormalizeTmpBytes + VecZnxGadgetDecomposeTmpBytes,
    K: GGLWEInfos,
{
    gglwe_product_from_dft_tmp_bytes(module, rank, source_size, key_infos)
}
