//! Gadget operands, product windows and limb placement shared by the reference
//! bodies, the derived defaults and backend overrides.

use poulpy_hal::{
    api::{
        ModuleN, ScratchArenaTakeVecZnx, VecZnxDftApply, VecZnxGadgetDecompose, VecZnxGadgetDecomposeTmpBytes,
        VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes,
    },
    layouts::{
        Backend, Ring, ScratchArena, VecZnxBackendRef, VecZnxDftBackendMut, VecZnxToBackendRef, vec_znx_backend_ref_from_ref,
    },
};

use crate::layouts::{
    Base2K, Dnum, GGLWEInfos, GadgetProductOutputSizeParams, LWEInfos, TorusPrecision, digits_aligned,
    gadget_product_guard_limbs, gadget_product_output_size,
};

/// Leading limbs of the gadget operand that are known to be zero for an input
/// of magnitude below `2^-(zero_bits + 1)`, so a product may skip them.
///
/// Whole-limb digits read the canonical input limbs, the top
/// `zero_bits / base2k` of which are zero. Other widths read the digits the
/// input decomposes into. The gadget rounding can carry one unit into the
/// digit that ends at bit `zero_bits`, so only the top digits ending at least
/// one bit above it are zero, `(zero_bits - 1) / k_digit` of them, each
/// spanning `ceil(k_digit / base2k)` limbs.
pub fn gglwe_gadget_known_zero_prefix(base2k: Base2K, k_digit: TorusPrecision, dnum: Dnum, zero_bits: usize) -> usize {
    if digits_aligned(base2k, k_digit) {
        zero_bits / base2k.as_usize()
    } else {
        let digits: usize = (zero_bits.saturating_sub(1) / k_digit.as_usize()).min(dnum.as_usize());
        digits * k_digit.as_usize().div_ceil(base2k.as_usize())
    }
}

/// Limbs of the DFT operand a gadget product with digits of `k_digit` bits
/// reads, for an input of precision `a_k` stored on `a_size` limbs.
///
/// Whole-limb digits read the input limbs. Other widths lay the input out as
/// `ceil(k_digit / base2k)` sub-limbs per digit, for the digits it reaches and
/// at most `dnum`.
pub fn gglwe_gadget_input_size(base2k: Base2K, k_digit: TorusPrecision, dnum: Dnum, a_k: TorusPrecision, a_size: usize) -> usize {
    if digits_aligned(base2k, k_digit) {
        a_size
    } else {
        let digits: usize = a_k.as_usize().div_ceil(k_digit.as_usize()).min(dnum.as_usize());
        digits * k_digit.as_usize().div_ceil(base2k.as_usize())
    }
}

/// `a` restricted to the limbs that precision `a_k` covers at radix `base2k`,
/// or `None` when it covers none, as for an input of precision 0.
///
/// A buffer may hold more limbs than its precision, and operations sized from
/// that precision read only these: the digit layout rounds at the gadget
/// precision, which can reach past `a_k`, and the body of a key switch adds
/// the input back.
pub fn precision_limbs<'a, BE: Backend, Rg: Ring>(
    a: &'a VecZnxBackendRef<'_, BE, Rg>,
    base2k: Base2K,
    a_k: TorusPrecision,
) -> Option<VecZnxBackendRef<'a, BE, Rg>> {
    let live: usize = a_k.as_usize().div_ceil(base2k.as_usize()).min(a.size());
    (live > 0).then(|| vec_znx_backend_ref_from_ref::<BE, Rg>(a).window_limbs(0, 1, live))
}

/// Scratch of [`gglwe_gadget_dft_apply`] on `cols` columns: none for whole-limb digits.
pub fn gglwe_gadget_dft_apply_tmp_bytes<BE, M>(
    module: &M,
    cols: usize,
    base2k: Base2K,
    k_digit: TorusPrecision,
    dnum: Dnum,
    a_k: TorusPrecision,
    a_size: usize,
) -> usize
where
    BE: Backend,
    M: ModuleN + VecZnxGadgetDecomposeTmpBytes,
{
    if digits_aligned(base2k, k_digit) {
        0
    } else {
        let size: usize = gglwe_gadget_input_size(base2k, k_digit, dnum, a_k, a_size);
        BE::scratch_aligned(BE::vec_znx_bytes_of(module.n(), cols, size)) + module.vec_znx_gadget_decompose_tmp_bytes()
    }
}

/// DFT of the `cols` columns of `a` from `a_col`, at radix `base2k` and precision `a_k`, into those of `res` from
/// `res_col`, as the operand of a gadget product with digits of `k_digit` bits; `res` holds at least
/// [`gglwe_gadget_input_size`] limbs.
///
/// Whole-limb digits transform the input as is, exactly as before. Other
/// widths first lay the limbs `a_k` covers ([`precision_limbs`]) out on
/// the digit grid with `vec_znx_gadget_decompose`, rounded at the gadget
/// precision.
#[allow(clippy::too_many_arguments)]
pub fn gglwe_gadget_dft_apply<BE, M, Rg: Ring>(
    module: &M,
    cols: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    base2k: Base2K,
    k_digit: TorusPrecision,
    dnum: Dnum,
    a_k: TorusPrecision,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: VecZnxDftApply<BE, Rg> + VecZnxGadgetDecompose<BE, Rg>,
{
    gadget_dft_apply_with(
        module,
        cols,
        res,
        a,
        a_col,
        base2k,
        k_digit,
        dnum,
        a_k,
        scratch,
        |res, a, a_col| module.vec_znx_dft_apply(cols, 1, 0, res, res_col, a, a_col),
    )
}

/// [`gglwe_gadget_dft_apply`] of the columns of `a` from `a_col` on taken in the order `order`, a permutation of their
/// ranks: column `a_col + order[c]` goes into column `res_col + c`.
///
/// # Panics
///
/// On a rank that is not below `order.len()`.
#[allow(clippy::too_many_arguments)]
pub fn gglwe_gadget_dft_apply_ordered<BE, M, Rg: Ring>(
    module: &M,
    order: &[usize],
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    base2k: Base2K,
    k_digit: TorusPrecision,
    dnum: Dnum,
    a_k: TorusPrecision,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: VecZnxDftApply<BE, Rg> + VecZnxGadgetDecompose<BE, Rg>,
{
    assert!(
        order.iter().all(|&rank| rank < order.len()),
        "gadget operand: the order names a column it does not read"
    );
    gadget_dft_apply_with(
        module,
        order.len(),
        res,
        a,
        a_col,
        base2k,
        k_digit,
        dnum,
        a_k,
        scratch,
        |res, a, a_col| module.vec_znx_dft_apply_columns_ordered(1, 0, res, res_col, a, a_col, order),
    )
}

/// Runs `transform` on the vector that holds the digits of the `cols` columns of `a` from `a_col` on, and the column it
/// holds the first of them in: `a` itself under whole-limb digits.
#[allow(clippy::too_many_arguments)]
fn gadget_dft_apply_with<BE, M, Rg: Ring>(
    module: &M,
    cols: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    base2k: Base2K,
    k_digit: TorusPrecision,
    dnum: Dnum,
    a_k: TorusPrecision,
    scratch: &mut ScratchArena<'_, BE>,
    transform: impl FnOnce(&mut VecZnxDftBackendMut<'_, BE, Rg>, &VecZnxBackendRef<'_, BE, Rg>, usize),
) where
    BE: Backend,
    M: VecZnxGadgetDecompose<BE, Rg>,
{
    if digits_aligned(base2k, k_digit) {
        transform(res, a, a_col);
        return;
    }
    let size: usize = gglwe_gadget_input_size(base2k, k_digit, dnum, a_k, a.size());
    assert!(
        res.size() >= size,
        "gadget operand needs {size} limbs, res has {}",
        res.size()
    );
    // An input of precision 0 has no digit, and its operand no limb.
    let Some(a_live) = precision_limbs::<BE, Rg>(a, base2k, a_k).filter(|_| size > 0) else {
        return;
    };
    let (mut digits, mut scratch_1) = scratch.borrow().take_vec_znx_scratch(a.n(), cols, size);
    module.vec_znx_gadget_decompose(
        cols,
        &mut digits,
        0,
        &a_live,
        a_col,
        base2k.as_usize(),
        k_digit.as_usize(),
        &mut scratch_1.borrow(),
    );
    transform(res, &digits.to_backend_ref(), 0);
}

/// Practical limb window used for an immediately normalized GGLWE/VMP product.
///
/// Any lower limb can affect rounding through a sufficiently long carry chain.
/// The retained window covers the live precision plus the worst-case norm
/// growth of the signed polynomial products and VMP accumulation, on every
/// backend; see `gadget_product_output_size`.
///
/// It holds every limb of an input the key covers ([`assert_key_covers`](crate::layouts::assert_key_covers)), so the
/// body of a key switch is added back without a rounding.
pub fn gglwe_product_output_size<R, A, K>(res_infos: &R, a_infos: &A, key_infos: &K) -> usize
where
    R: LWEInfos,
    A: LWEInfos,
    K: GGLWEInfos,
{
    gglwe_product_accumulation_output_size(res_infos, a_infos, key_infos, 1, 0)
}

/// Number of limbs required when `term_count` GGLWE/VMP products are summed
/// before a single normalization, keeping `extra_live_limbs` more live limbs under the output's precision, such as
/// the partial low limb of a product, without reading the key rows deeper.
///
/// Relative to one product, summing `term_count` values can amplify the tail
/// by that factor, which the product-norm window accounts for.
pub fn gglwe_product_accumulation_output_size<R, A, K>(
    res_infos: &R,
    a_infos: &A,
    key_infos: &K,
    term_count: usize,
    extra_live_limbs: usize,
) -> usize
where
    R: LWEInfos,
    A: LWEInfos,
    K: GGLWEInfos,
{
    let product_terms = key_infos
        .n()
        .as_usize()
        .saturating_mul(key_infos.dnum().as_usize())
        .saturating_mul(key_infos.dsize().as_usize())
        .saturating_mul(key_infos.rank_in().as_usize().max(1))
        .saturating_mul(term_count.max(1));
    gadget_product_output_size(GadgetProductOutputSizeParams {
        key_size: key_infos.size(),
        key_base2k: key_infos.base2k(),
        input_k: a_infos.k(),
        output_k: res_infos.k(),
        k_digit: key_infos.k_digit(),
        k_offset: key_infos.k_offset(),
        k_aux: key_infos.k_aux(),
        product_terms,
        extra_live_limbs,
    })
}

/// Limbs of the product of an `a_size`-limb operand by a `b_size`-limb operand, from limb `cnv_offset_hi` on.
///
/// Limb `k` of a product sums the pairs `i + j = k`, so it has `a_size + b_size - 1` limbs.
/// One limb more would be zero: it would be transformed and decomposed like the others, and counted as live.
pub fn prod_dft_size(a_size: usize, b_size: usize, cnv_offset_hi: usize) -> usize {
    (a_size + b_size - cnv_offset_hi).saturating_sub(1).max(1)
}

pub fn cnv_offset_to_limb_offset(cnv_offset: usize, base2k: usize) -> (usize, i64) {
    assert_ne!(base2k, 0);
    if cnv_offset < base2k {
        (0, -((base2k - (cnv_offset % base2k)) as i64))
    } else {
        ((cnv_offset / base2k).saturating_sub(1), (cnv_offset % base2k) as i64)
    }
}

/// Splits `cnv_offset` into the right shift of a plaintext, below `base2k` or one whole limb for a zero offset, and the
/// limb offset of its product, which together scale the product as [`cnv_offset_to_limb_offset`] does.
///
/// # Panics
///
/// For a `base2k` of zero.
pub fn cnv_offset_to_plaintext_shift(cnv_offset: usize, base2k: usize) -> (usize, usize) {
    assert!(base2k >= 1, "cnv_offset_to_plaintext_shift: base2k is at least 1");
    // The convolution skips no fewer than zero limbs: a zero offset shifts the plaintext by one whole limb.
    if cnv_offset == 0 {
        return (base2k, 0);
    }
    let shift = (base2k - cnv_offset % base2k) % base2k;
    (shift, (cnv_offset + shift) / base2k - 1)
}

#[inline]
pub(crate) fn normalize_input_limb_bound(
    full_size: usize,
    res_size: usize,
    res_base2k: usize,
    in_base2k: usize,
    offset_bits: usize,
) -> usize {
    full_size.min((res_size * res_base2k + offset_bits).div_ceil(in_base2k))
}

#[inline]
pub fn normalize_input_limb_bound_with_offset(
    full_size: usize,
    res_size: usize,
    res_base2k: usize,
    in_base2k: usize,
    res_offset: i64,
) -> usize {
    let mut offset_bits = res_offset % in_base2k as i64;
    if res_offset < 0 && offset_bits != 0 {
        offset_bits += in_base2k as i64;
    }
    normalize_input_limb_bound(full_size, res_size, res_base2k, in_base2k, offset_bits as usize)
}

/// Pairs of operands a sum of ciphertext products may accumulate in the transform domain within the failure target
/// of its guard limbs ([`cnv_product_terms`]). The guard is sized for this count whatever the number of pairs, so that
/// a sum's scratch does not depend on it and a sum of one pair equals the single product.
const CNV_GUARD_PAIRS: usize = 1 << 16;

/// Coefficient products a coefficient of one column of a sum of products of `a_size`-limb operands by `b_size`-limb
/// operands of degree `n` in the ring `Rg` sums in a limb: `min(a_size, b_size)` limb pairs per product, two of them for
/// a cross column `a[i] * b[j] + a[j] * b[i]`, each a ring product of weight `Rg::product_moments(n).weight`, over up
/// to `2^16` products. A single product counts as such a sum, and a longer sum exceeds the `2^-128` failure target of
/// its guard limbs, as a caller obligation.
pub fn cnv_product_terms<Rg: Ring>(n: usize, a_size: usize, b_size: usize) -> usize {
    let weight = Rg::product_moments(n).weight.ceil() as usize;
    weight
        .saturating_mul(2)
        .saturating_mul(a_size.min(b_size).max(1))
        .saturating_mul(CNV_GUARD_PAIRS)
}

/// Limbs of a product of `full_size` limbs a normalization into `res_size` limbs reads: those
/// [`normalize_input_limb_bound_with_offset`] covers and the guard limbs of `docs/guides/base2k-failure-probability.md`
/// for `product_terms` accumulated coefficient products ([`cnv_product_terms`]), at most `full_size`. The limbs below
/// are never computed: the guard keeps their carry `δ` under half a unit of the last covered limb with failure at most
/// `2^-128`. The normalization rounds the window, with ties to even: that is the correct rounding of the whole product
/// except within `|δ|` of a midpoint, and it lies within `1/2 + |δ|` units of the last covered limb of the whole
/// product. A product the covered limbs already hold whole reads the same limbs as without the guard, and is rounded
/// correctly.
pub fn normalize_input_limb_bound_guarded(
    full_size: usize,
    res_size: usize,
    res_base2k: usize,
    in_base2k: usize,
    res_offset: i64,
    product_terms: usize,
) -> usize {
    let covered = normalize_input_limb_bound_with_offset(full_size, res_size, res_base2k, in_base2k, res_offset);
    let guard = gadget_product_guard_limbs(Base2K(in_base2k as u32), product_terms);
    full_size.min(covered.saturating_add(guard))
}

/// Writes the plaintext of gadget row `row`, `pt[pt_col] * 2^-(k_offset + (row + 1) * k_digit)`,
/// into `res[res_col]`, canonical at radix `base2k` and precision `k`.
///
/// The scalar is read as a one-limb vector at radix 1, worth `pt / 2`, and
/// scaled by `2^(1 - k_offset - (row + 1) * k_digit)`, so the row lands on any
/// bit and not only on a limb boundary. Every limb of `res[res_col]` is written.
/// For `k_offset = 0` and `k_digit = dsize * base2k` this is the scalar added to
/// limb `(dsize - 1) + row * dsize` and normalized, bit for bit.
///
/// # Panics
///
/// Unless the row lies within the precision, `k_offset + (row + 1) * k_digit <= k`.
#[allow(clippy::too_many_arguments)]
pub fn gglwe_gadget_row_plaintext<BE, Rg: Ring>(
    module: &poulpy_hal::layouts::Module<BE>,
    res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    base2k: usize,
    k: usize,
    row: usize,
    k_digit: usize,
    k_offset: usize,
    pt: &poulpy_hal::layouts::ScalarZnxBackendRef<'_, BE, Rg>,
    pt_col: usize,
    scratch: &mut poulpy_hal::layouts::ScratchArena<'_, BE>,
) where
    BE: poulpy_hal::oep::HalVecZnxImpl<Rg>,
{
    let position: usize = gglwe_gadget_row_position(k, row, k_digit, k_offset);
    let src = poulpy_hal::layouts::scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Rg>(pt);
    BE::vec_znx_normalize(
        module,
        1,
        res,
        base2k,
        k,
        1 - position as i64,
        res_col,
        &src,
        1,
        pt_col,
        scratch,
    );
}

/// Bit position of gadget row `row`, refused unless it lies within the precision `k`.
pub fn gglwe_gadget_row_position(k: usize, row: usize, k_digit: usize, k_offset: usize) -> usize {
    let position: usize = k_offset + (row + 1) * k_digit;
    assert!(position <= k, "gadget row {row} at bit {position} is below the precision {k}");
    position
}

/// Limbs of the gadget operand [`gglwe_gadget_dft_apply_from_dft`] lays out for `key` from a source of
/// `a_size` limbs taken over `output_size`, at most `key.size()`.
pub fn gglwe_gadget_dft_operand_size<K: GGLWEInfos>(key: &K, a_size: usize, output_size: usize) -> usize {
    let mask_small_size = a_size.min(output_size);
    let mask_k = TorusPrecision((mask_small_size * key.base2k().as_usize()) as u32);
    gglwe_gadget_input_size(key.base2k(), key.k_digit(), key.dnum(), mask_k, mask_small_size)
}

/// The gadget operand of `key` for the mask columns of the DFT source `a`, into the
/// `a.cols() - 1` columns of `res`: each mask column normalized from its inverse transform over
/// `a.size().min(output_size)` limbs at radix `a_base2k`, then laid out in digits. The mask
/// columns of `a` are unspecified afterwards. The operand of each source of
/// [`GGLWEProductDigitsStridedImpl::gglwe_products_from_dft`](crate::oep::GGLWEProductDigitsStridedImpl::gglwe_products_from_dft)
/// and of [`GGLWEProductDigitsStridedImpl::gglwe_gadget_operands_from_dft`](crate::oep::GGLWEProductDigitsStridedImpl::gglwe_gadget_operands_from_dft).
pub fn gglwe_gadget_dft_apply_from_dft<BE, M, K, Rg: Ring>(
    module: &M,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a_base2k: usize,
    key: &K,
    output_size: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: ModuleN
        + VecZnxDftApply<BE, Rg>
        + VecZnxIdftNormalize<BE, Rg>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxGadgetDecompose<BE, Rg>
        + VecZnxGadgetDecomposeTmpBytes,
    K: GGLWEInfos,
{
    let rank = a.cols() - 1;
    let key_base2k = key.base2k().as_usize();
    assert!(
        a_base2k == key_base2k,
        "gglwe_gadget_dft_apply_from_dft: the source's base2k differs from the key's"
    );
    assert!(
        scratch.available() >= gglwe_gadget_dft_apply_from_dft_tmp_bytes::<BE, _, _>(module, a.size(), output_size, key),
        "gglwe_gadget_dft_apply_from_dft: scratch below its query"
    );
    let mask_small_size = a.size().min(output_size);
    let (k_digit, dnum) = (key.k_digit(), key.dnum());
    let mask_k = TorusPrecision((mask_small_size * key_base2k) as u32);
    let (mut mask_small, mut scratch_1) = scratch.borrow().take_vec_znx_scratch(a.n(), rank, mask_small_size);
    module.vec_znx_idft_normalize(
        rank,
        &mut mask_small,
        key_base2k,
        mask_small_size * key_base2k,
        0,
        0,
        a,
        1,
        a_base2k,
        None,
        &mut [],
        &mut scratch_1.borrow(),
    );
    gglwe_gadget_dft_apply(
        module,
        rank,
        res,
        0,
        &mask_small.to_backend_ref(),
        0,
        key.base2k(),
        k_digit,
        dnum,
        mask_k,
        &mut scratch_1.borrow(),
    );
}

/// Scratch of [`gglwe_gadget_dft_apply_from_dft`]: the normalized mask columns beside an inverse
/// transform and their gadget layouts.
pub fn gglwe_gadget_dft_apply_from_dft_tmp_bytes<BE, M, K>(module: &M, a_size: usize, output_size: usize, key_infos: &K) -> usize
where
    BE: Backend,
    M: ModuleN + VecZnxIdftNormalizeTmpBytes + VecZnxGadgetDecomposeTmpBytes,
    K: GGLWEInfos,
{
    let mask_small_size = a_size.min(output_size);
    let (base2k, k_digit, dnum) = (key_infos.base2k(), key_infos.k_digit(), key_infos.dnum());
    let mask_k = TorusPrecision((mask_small_size * base2k.as_usize()) as u32);
    let rank = key_infos.rank_in().as_usize();
    BE::scratch_aligned(BE::vec_znx_bytes_of(key_infos.n().as_usize(), rank, mask_small_size))
        + module
            .vec_znx_idft_normalize_tmp_bytes(mask_small_size, a_size)
            .max(gglwe_gadget_dft_apply_tmp_bytes::<BE, _>(
                module,
                rank,
                base2k,
                k_digit,
                dnum,
                mask_k,
                mask_small_size,
            ))
}

#[cfg(test)]
mod tests {
    use super::{cnv_offset_to_limb_offset, cnv_offset_to_plaintext_shift, gglwe_product_output_size};
    use crate::layouts::{GGLWELayout, GLWELayout};

    /// The product of a key switch has every limb of an input its key covers, lowered by the row offset of the key,
    /// however narrow the output is: the body is added back without a rounding.
    #[test]
    fn test_gglwe_product_output_size_holds_the_input() {
        let mut inputs: usize = 0;
        for base2k in [7usize, 12, 17, 52] {
            for k_digit in [base2k - 3, base2k, base2k + base2k / 2, 3 * base2k] {
                for (dnum, k_offset) in [(1usize, 0usize), (2, 0), (5, 0), (1, 5), (3, base2k + 3)] {
                    for k_aux in [k_digit, k_digit + 16] {
                        let key = GGLWELayout {
                            n: 256usize.into(),
                            base2k: base2k.into(),
                            k_aux: k_aux.into(),
                            rank_in: 1usize.into(),
                            rank_out: 1usize.into(),
                            dnum: dnum.into(),
                            k_digit: k_digit.into(),
                            k_offset: k_offset.into(),
                            stride: 1,
                        };
                        for k in 1..=key.max_input_k().as_usize() {
                            let glwe = |k: usize| GLWELayout {
                                n: 256usize.into(),
                                base2k: base2k.into(),
                                k: k.into(),
                                rank: 1usize.into(),
                            };
                            assert!(
                                gglwe_product_output_size(&glwe(1), &glwe(k), &key) >= (k_offset + k).div_ceil(base2k),
                                "k={k} {key:?}"
                            );
                            inputs += 1;
                        }
                    }
                }
            }
        }
        assert!(inputs > 1000);
    }

    #[test]
    fn plaintext_shift_scales_as_the_limb_offset() {
        for base2k in [1, 7, 17, 52] {
            for cnv_offset in 0..4 * base2k {
                let (shift, limb_offset) = cnv_offset_to_plaintext_shift(cnv_offset, base2k);
                let (hi, lo) = cnv_offset_to_limb_offset(cnv_offset, base2k);
                assert!(
                    shift < base2k || (cnv_offset, shift) == (0, base2k),
                    "base2k={base2k} cnv_offset={cnv_offset}"
                );
                assert_eq!((limb_offset + 1) * base2k - shift, cnv_offset);
                assert_eq!((hi + 1) as i64 * base2k as i64 + lo, cnv_offset as i64);
            }
        }
    }

    #[test]
    #[should_panic(expected = "base2k is at least 1")]
    fn plaintext_shift_refuses_a_zero_base2k() {
        cnv_offset_to_plaintext_shift(1, 0);
    }
}
