//! Shared default bodies for the derived HAL operations.
//!
//! Every function here is the canonical decomposition of one derived
//! operation in terms of *other* OEP methods of the same backend. The OEP
//! trait method's default body is a one-line call into the matching
//! `<op>_derived` function, and its `_tmp_bytes` default calls
//! `<op>_tmp_bytes_derived`.
//!
//! Free functions in this module are generic over the backend `BE` and the
//! operand ring `Rg` (no ring for a standard-only or cross-ring op), bounded
//! by the OEP trait of the op being decomposed at that ring (e.g.
//! `BE: HalVmpImpl<Rg>`); the supertrait chain supplies whichever other families
//! the decomposition needs (e.g. `HalVecZnxDftImpl<Rg>`), so every OEP call
//! inside is `BE::method(module, ...)`. A trait default body passes `Self` and
//! its ring, and a test that runs the decomposition directly on a concrete
//! backend passes that backend and ring.
//!
//! Rules every function in this module obeys:
//!
//! - only OEP methods of `BE`, backend-native views, [`ScratchArena`]
//!   carving and `Backend::*_bytes_of`;
//! - no `HostData*` bound, no family kernel trait, no knowledge of a prepared
//!   representation;
//! - `<op>_tmp_bytes_derived` reports exactly the scratch `<op>_derived` takes;
//!   when it adds a nested call's scratch to a temporary of its own, the
//!   temporary is rounded with `Backend::scratch_aligned` first, since every
//!   carve from the arena realigns its start.
//!
//! These functions are `pub` so that `poulpy_hal::test_suite` can call the
//! decomposition directly and pin it against a hand-built oracle, which is
//! how the per-op parity tests are written. They are not part of the public
//! HAL surface; call the api traits instead.

#![allow(clippy::too_many_arguments)]

mod columns;

pub use columns::*;

use std::ops::Range;

use crate::{
    api::{ScratchArenaTakeVecZnx, ScratchArenaTakeVecZnxBig, ScratchArenaTakeVecZnxDft},
    layouts::{
        Backend, CnvDftAccTerm, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecRBackendMut, CnvPVecRBackendRef,
        ConjugateInvariant, DataView, MatZnxBackendMut, MatZnxBackendRef, MatZnxInfos, Module, Ring, RoundingCarry,
        RoundingWitness, ScalarZnxBackendMut, ScalarZnxBackendRef, ScratchArena, Standard, SvpPPolBackendRef, VecZnxBackendMut,
        VecZnxBackendRef, VecZnxBigBackendMut, VecZnxBigBackendRef, VecZnxBigToBackendRef, VecZnxDftBackendMut,
        VecZnxDftBackendRef, VecZnxDftToBackendMut, VecZnxDftToBackendRef, VecZnxInfos, VecZnxToBackendMut, VecZnxToBackendRef,
        VmpPMatBackendRef, ZnxInfos, ZnxWord, assert_normalize_witness, assert_rounding_witness, check_cnv_dft_term,
        check_cnv_dft_terms, check_degree, check_embedded_operand, mat_znx_at_backend_mut_from_mut,
        mat_znx_at_backend_ref_from_ref, rounding_remainder_size, scalar_znx_as_vec_znx_backend_mut_from_mut,
        scalar_znx_as_vec_znx_backend_ref_from_ref, vec_znx_backend_ref_from_mut, vec_znx_big_backend_ref_from_mut,
        vec_znx_dft_backend_ref_from_mut, vec_znx_reborrow_backend_mut,
    },
    oep::{
        HalCnvImpl, HalScalarZnxCIImpl, HalSvpImpl, HalVecZnxBigImpl, HalVecZnxDftImpl, HalVecZnxImpl, HalVecZnxMonomialImpl,
        HalVmpImpl,
    },
    source::Source,
};

/// Scratch for [`vmp_apply_dft_derived`]: one `VecZnxDft` for the transformed
/// input plus whatever `vmp_apply_dft_to_dft` needs.
#[doc(hidden)]
pub fn vmp_apply_dft_tmp_bytes_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    res_size: usize,
    a_size: usize,
    b_rows: usize,
    b_cols_in: usize,
    b_cols_out: usize,
    b_size: usize,
) -> usize
where
    BE: HalVmpImpl<Rg>,
{
    let a_dft_size = a_size.min(b_rows);
    BE::scratch_aligned(BE::vec_znx_dft_bytes_of(module.n(), b_cols_in, a_dft_size))
        + BE::vmp_apply_dft_to_dft_tmp_bytes(module, res_size, a_dft_size, b_rows, b_cols_in, b_cols_out, b_size)
}

/// `res = dft(a) * pmat`: transform the `min(a.size(), pmat.rows())` limbs the
/// matrix consumes into scratch, aligning `a`'s trailing columns with
/// `pmat.cols_in()` and zeroing the leading ones, then apply in the DFT domain.
#[doc(hidden)]
pub fn vmp_apply_dft_derived<BE, R, Rg: Ring>(
    module: &Module<BE>,
    res: &mut R,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    b: &VmpPMatBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVmpImpl<Rg>,
    R: VecZnxDftToBackendMut<BE, Rg>,
{
    let a_cols: usize = VecZnxInfos::cols(a);
    let a_size: usize = ZnxInfos::size(a);
    let b_rows: usize = MatZnxInfos::rows(b);
    let cols_to_copy: usize = a_cols.min(MatZnxInfos::cols_in(b));
    let a_start_col: usize = a_cols - cols_to_copy;
    let a_dft_size: usize = a_size.min(b_rows);
    let offset: usize = MatZnxInfos::cols_in(b) - cols_to_copy;

    let (mut a_dft, mut scratch) = ScratchArenaTakeVecZnxDft::take_vec_znx_dft_scratch(
        scratch.borrow(),
        ZnxInfos::n(a),
        MatZnxInfos::cols_in(b),
        a_dft_size,
    );

    BE::vec_znx_dft_zero(module, offset, &mut a_dft, 0);
    BE::vec_znx_dft_apply(module, cols_to_copy, 1, 0, &mut a_dft, offset, a, a_start_col);

    let mut res_ref = res.to_backend_mut();
    BE::vmp_apply_dft_to_dft(module, &mut res_ref, &a_dft.to_backend_ref(), b, 0, &mut scratch);
}

/// Scratch for [`vmp_apply_dft_to_dft_add_derived`]: a full-width staging
/// accumulator plus the product's own scratch.
#[doc(hidden)]
pub fn vmp_apply_dft_to_dft_add_tmp_bytes_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    res_size: usize,
    a_size: usize,
    b_rows: usize,
    b_cols_in: usize,
    b_cols_out: usize,
    b_size: usize,
) -> usize
where
    BE: HalVmpImpl<Rg>,
{
    BE::scratch_aligned(BE::vec_znx_dft_bytes_of(module.n(), b_cols_out, res_size))
        + BE::vmp_apply_dft_to_dft_tmp_bytes(module, res_size, a_size, b_rows, b_cols_in, b_cols_out, b_size)
}

/// `res += a * pmat` in the DFT domain: apply the product into a full-width
/// staging accumulator sized to `res`, then fold it into `res` column by
/// column. The staging accumulator spans exactly `res.size()` limbs, so it
/// accumulates over the same `limb_offset..limb_offset + res.size()` window
/// of `b` that `vmp_apply_dft_to_dft` itself reads.
///
/// Zeroing the accumulator is defensive:
/// `vmp_apply_dft_to_dft` zeroes the limbs past its bound by contract, and
/// it keeps the sum correct on a kernel that only writes the limbs the
/// product reaches.
#[doc(hidden)]
pub fn vmp_apply_dft_to_dft_add_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    b: &VmpPMatBackendRef<'_, BE, Rg>,
    limb_offset: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVmpImpl<Rg>,
{
    let cols_out: usize = VecZnxInfos::cols(res);
    let res_size: usize = ZnxInfos::size(res);
    let (mut tmp, mut scratch) =
        ScratchArenaTakeVecZnxDft::take_vec_znx_dft_scratch(scratch.borrow(), ZnxInfos::n(res), cols_out, res_size);
    BE::vec_znx_dft_zero(module, cols_out, &mut tmp, 0);
    BE::vmp_apply_dft_to_dft(module, &mut tmp, a, b, limb_offset, &mut scratch);
    BE::vec_znx_dft_add_assign(module, cols_out, res, 0, &tmp.to_backend_ref(), 0);
}

/// The bits a shift writes into `res_size` limbs, which are also the precision of its normalization.
fn shift_res_k(base2k: usize, res_size: usize) -> usize {
    res_size.checked_mul(base2k).expect("shift precision overflows usize")
}

/// The normalization a left shift by `k` of `a_size` limbs into `res_size` limbs runs: its precision and its offset.
/// The shift is capped before converting to i64 so a very large shift cannot change direction: once the source width
/// is reached, every term is an integer. Public for a backend above HAL that reports the normalization a shift runs.
///
/// # Panics
///
/// If the width of the destination or of the source overflows, or if the capped offset does not fit in `i64`.
#[doc(hidden)]
#[inline]
pub fn lsh_normalization(base2k: usize, k: usize, res_size: usize, a_size: usize) -> (usize, i64) {
    let res_k = shift_res_k(base2k, res_size);
    let source_bits = a_size.checked_mul(base2k).expect("shift width overflows usize");
    let offset = i64::try_from(k.min(source_bits)).expect("left shift offset exceeds i64");
    (res_k, offset)
}

/// The normalization a right shift by `k` into `res_size` limbs runs: its precision and its offset. A digit fits in a
/// word of `BE::ZnxWord`, so shifting by its width beyond the destination width leaves less than half a unit of the
/// last limb. Public for a backend above HAL that reports the normalization a shift runs.
///
/// # Panics
///
/// If the width of the destination overflows, or if the signed offset after capping does not fit in `i64`.
#[doc(hidden)]
#[inline]
pub fn rsh_normalization<BE: Backend>(base2k: usize, k: usize, res_size: usize) -> (usize, i64) {
    let res_k = shift_res_k(base2k, res_size);
    let bits = k.min(res_k.saturating_add(<BE::ZnxWord as ZnxWord>::BITS));
    // Negate before narrowing to keep i64::MIN representable.
    let offset = i64::try_from(-(bits as i128)).expect("right shift offset exceeds i64");
    (res_k, offset)
}

/// Scratch for the whole left-shift family (ruling R1): `vec_znx_lsh`,
/// `vec_znx_lsh_add`, `vec_znx_lsh_sub` and `vec_znx_lsh_assign`. The largest
/// of the four default bodies takes one `res_size`-limb `VecZnx` plus the
/// normalization carry the shift itself is; the plain `vec_znx_lsh` default
/// needs only the carry, so this over-reports for it, never under-reports.
#[doc(hidden)]
pub fn vec_znx_lsh_tmp_bytes_derived<BE, Rg: Ring>(module: &Module<BE>, res_size: usize) -> usize
where
    BE: HalVecZnxImpl<Rg>,
{
    BE::scratch_aligned(BE::vec_znx_bytes_of(module.n(), 1, res_size)) + BE::vec_znx_normalize_tmp_bytes(module)
}

/// `res = a * 2^k` at the same radix: a normalization with `offset = +k`.
#[doc(hidden)]
pub fn vec_znx_lsh_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    base2k: usize,
    k: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    let (res_k, offset) = lsh_normalization(base2k, k, res.size(), a.size());
    BE::vec_znx_normalize(module, cols, res, base2k, res_k, offset, res_col, a, base2k, a_col, scratch);
}

/// Scratch for the whole right-shift family (ruling R1): `vec_znx_rsh`,
/// `vec_znx_rsh_add`, `vec_znx_rsh_sub` and `vec_znx_rsh_assign`.
#[doc(hidden)]
pub fn vec_znx_rsh_tmp_bytes_derived<BE, Rg: Ring>(module: &Module<BE>, res_size: usize) -> usize
where
    BE: HalVecZnxImpl<Rg>,
{
    BE::scratch_aligned(BE::vec_znx_bytes_of(module.n(), 1, res_size)) + BE::vec_znx_normalize_tmp_bytes(module)
}

/// `res = a / 2^k` at the same radix: a normalization with `offset = -k`.
#[doc(hidden)]
pub fn vec_znx_rsh_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    base2k: usize,
    k: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    let (res_k, offset) = rsh_normalization::<BE>(base2k, k, res.size());
    BE::vec_znx_normalize(module, cols, res, base2k, res_k, offset, res_col, a, base2k, a_col, scratch);
}

/// Shifts into a temporary of `size` limbs carved from `scratch`, then accumulates it. The shifted temporary has the
/// visible degree of the input, `n`; accumulation reads it through the embedding slot, including for a smaller dense
/// input. Public for a backend above HAL that reports the shifted column.
#[doc(hidden)]
pub fn vec_znx_shift_accumulate<BE: HalVecZnxImpl<Rg>, Rg: Ring>(
    n: usize,
    size: usize,
    scratch: &mut ScratchArena<'_, BE>,
    shift: impl FnOnce(&mut VecZnxBackendMut<'_, BE, Rg>, &mut ScratchArena<'_, BE>),
    accumulate: impl FnOnce(&VecZnxBackendRef<'_, BE, Rg>),
) {
    let (mut tmp, mut rest) = scratch.borrow().take_vec_znx_scratch::<Rg>(n, 1, size);
    shift(&mut tmp, &mut rest);
    accumulate(&tmp.to_backend_ref());
}

/// Checks the destination before the shift of `a` is reported or accumulated.
/// The original view determines whether embedding is allowed, as the temporary is always dense.
/// Equal-width coefficient windows need no embedding.
///
/// # Panics
///
/// If the shifted column cannot embed or the destination column is inaccessible.
#[doc(hidden)]
pub fn check_shift_accumulator<BE: Backend, Rg: Ring>(
    res: &VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
) {
    check_embedded_operand(res.n(), a);
    assert!(res_col < res.cols(), "column index out of bounds");
    BE::check_znx_column::<BE::ZnxWord>(&BE::view_ref_mut(res.data()), res.shape(), res_col);
}

/// `res += a * 2^k`. Sized by [`vec_znx_lsh_tmp_bytes_derived`].
#[doc(hidden)]
pub fn vec_znx_lsh_add_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    base2k: usize,
    k: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
        vec_znx_shift_accumulate::<BE, Rg>(
            a.n(),
            res.size(),
            scratch,
            |tmp, rest| BE::vec_znx_lsh(module, 1, base2k, k, tmp, 0, a, a_col, rest),
            |tmp| {
                check_shift_accumulator::<BE, Rg>(res, res_col, a);
                BE::vec_znx_add_assign(module, 1, res, res_col, tmp, 0);
            },
        );
    });
}

/// `res -= a * 2^k`. Sized by [`vec_znx_lsh_tmp_bytes_derived`].
#[doc(hidden)]
pub fn vec_znx_lsh_sub_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    base2k: usize,
    k: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
        vec_znx_shift_accumulate::<BE, Rg>(
            a.n(),
            res.size(),
            scratch,
            |tmp, rest| BE::vec_znx_lsh(module, 1, base2k, k, tmp, 0, a, a_col, rest),
            |tmp| {
                check_shift_accumulator::<BE, Rg>(res, res_col, a);
                BE::vec_znx_sub_assign(module, 1, res, res_col, tmp, 0);
            },
        );
    });
}

/// `res += a / 2^k`. Sized by [`vec_znx_rsh_tmp_bytes_derived`].
#[doc(hidden)]
pub fn vec_znx_rsh_add_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    base2k: usize,
    k: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
        vec_znx_shift_accumulate::<BE, Rg>(
            a.n(),
            res.size(),
            scratch,
            |tmp, rest| BE::vec_znx_rsh(module, 1, base2k, k, tmp, 0, a, a_col, rest),
            |tmp| {
                check_shift_accumulator::<BE, Rg>(res, res_col, a);
                BE::vec_znx_add_assign(module, 1, res, res_col, tmp, 0);
            },
        );
    });
}

/// `res -= a / 2^k`. Sized by [`vec_znx_rsh_tmp_bytes_derived`].
#[doc(hidden)]
pub fn vec_znx_rsh_sub_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    base2k: usize,
    k: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
        vec_znx_shift_accumulate::<BE, Rg>(
            a.n(),
            res.size(),
            scratch,
            |tmp, rest| BE::vec_znx_rsh(module, 1, base2k, k, tmp, 0, a, a_col, rest),
            |tmp| {
                check_shift_accumulator::<BE, Rg>(res, res_col, a);
                BE::vec_znx_sub_assign(module, 1, res, res_col, tmp, 0);
            },
        );
    });
}

/// `a *= 2^k`. Sized by [`vec_znx_lsh_tmp_bytes_derived`].
#[doc(hidden)]
pub fn vec_znx_lsh_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    base2k: usize,
    k: usize,
    a: &mut VecZnxBackendMut<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    for_each_column(cols, [(a_col, 1, a.cols())], |[a_col]| {
        let size: usize = ZnxInfos::size(a);
        let (mut tmp, mut scratch) = ScratchArenaTakeVecZnx::take_vec_znx_scratch(scratch.borrow(), ZnxInfos::n(a), 1, size);
        BE::vec_znx_lsh(
            module,
            1,
            base2k,
            k,
            &mut tmp,
            0,
            &vec_znx_backend_ref_from_mut::<BE, Rg>(a),
            a_col,
            &mut scratch,
        );
        BE::vec_znx_copy(module, 1, a, a_col, &tmp.to_backend_ref(), 0);
    });
}

/// `a /= 2^k`. Sized by [`vec_znx_rsh_tmp_bytes_derived`].
#[doc(hidden)]
pub fn vec_znx_rsh_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    base2k: usize,
    k: usize,
    a: &mut VecZnxBackendMut<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    let (res_k, offset) = rsh_normalization::<BE>(base2k, k, a.size());
    BE::vec_znx_normalize_assign(module, cols, base2k, res_k, offset, a, a_col, scratch);
}

/// `res = (X^p - 1) * a`: rotate, then subtract the unrotated value.
#[doc(hidden)]
pub fn vec_znx_mul_xp_minus_one_derived<BE>(
    module: &Module<BE>,
    cols: usize,
    p: i64,
    res: &mut VecZnxBackendMut<'_, BE>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE>,
    a_col: usize,
) where
    BE: HalVecZnxMonomialImpl,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    BE::vec_znx_rotate(module, cols, p, res, res_col, a, a_col);
    BE::vec_znx_sub_assign(module, cols, res, res_col, a, a_col);
}

/// Scratch for [`vec_znx_mul_xp_minus_one_assign_derived`]: one `size`-limb
/// `VecZnx` for the rotated copy.
#[doc(hidden)]
pub fn vec_znx_mul_xp_minus_one_assign_tmp_bytes_derived<BE>(module: &Module<BE>, size: usize) -> usize
where
    BE: HalVecZnxMonomialImpl,
{
    BE::vec_znx_bytes_of(module.n(), 1, size)
}

/// `res = (X^p - 1) * res`: rotate into a full-width temporary, then copy back.
///
/// The temporary is a whole `res.size()`-limb `VecZnx` rather than a single
/// limb: `vec_znx_rotate` is a ring operation and rejects windowed views by
/// design (`assert_dense`), so the per-limb form is not available.
#[doc(hidden)]
pub fn vec_znx_mul_xp_minus_one_assign_derived<BE>(
    module: &Module<BE>,
    cols: usize,
    p: i64,
    res: &mut VecZnxBackendMut<'_, BE>,
    res_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxMonomialImpl,
{
    for_each_column(cols, [(res_col, 1, res.cols())], |[res_col]| {
        let size: usize = ZnxInfos::size(res);
        let (mut tmp, _) = ScratchArenaTakeVecZnx::take_vec_znx_scratch(scratch.borrow(), ZnxInfos::n(res), 1, size);
        vec_znx_mul_xp_minus_one_derived::<BE>(
            module,
            1,
            p,
            &mut tmp,
            0,
            &vec_znx_backend_ref_from_mut::<BE, Standard>(res),
            res_col,
        );
        BE::vec_znx_copy(module, 1, res, res_col, &tmp.to_backend_ref(), 0);
    });
}

/// Every column of `res`, in increasing order, filled by `vec_znx_fill_uniform_source` on `source`.
#[doc(hidden)]
pub fn vec_znx_fill_uniform_source_all_derived<BE, R, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    k: usize,
    res: &mut R,
    source: &mut Source,
) where
    BE: HalVecZnxImpl<Rg>,
    R: VecZnxToBackendMut<BE, Rg>,
{
    let mut res = res.to_backend_mut();
    BE::vec_znx_fill_uniform_source(module, res.cols(), base2k, k, &mut res, 0, source);
}

/// `res[res_col][res_limb] += a[a_col]`: an `add_assign` on the one-limb
/// window of `res`, with the scalar seen as a one-limb `VecZnx`.
#[doc(hidden)]
pub fn vec_znx_add_scalar_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    res_limb: usize,
    a: &ScalarZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols())]);
    let mut window = vec_znx_reborrow_backend_mut::<BE, Rg>(res).window_limbs(res_limb, 1, 1);
    BE::vec_znx_add_assign(
        module,
        cols,
        &mut window,
        res_col,
        &scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Rg>(a),
        a_col,
    );
}

/// `res[res_col] = a[a_col](X^k)`: `vec_znx_automorphism` with `res` and `a` read
/// as one-limb `VecZnx`.
#[doc(hidden)]
pub fn scalar_znx_automorphism_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    k: i64,
    res: &mut ScalarZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &ScalarZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxImpl<Rg>,
{
    BE::vec_znx_automorphism(
        module,
        cols,
        k,
        &mut scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Rg>(res),
        res_col,
        &scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Rg>(a),
        a_col,
    );
}

/// `res[res_col]` = the conjugate-invariant `a[a_col]` embedded in the standard
/// ring of twice its degree: `vec_znx_ci_embed` with `res` and `a` read as
/// one-limb `VecZnx`.
#[doc(hidden)]
pub fn scalar_znx_ci_embed_derived<BE>(
    module: &Module<BE>,
    cols: usize,
    res: &mut ScalarZnxBackendMut<'_, BE>,
    res_col: usize,
    a: &ScalarZnxBackendRef<'_, BE, ConjugateInvariant>,
    a_col: usize,
) where
    BE: HalScalarZnxCIImpl,
{
    BE::vec_znx_ci_embed(
        module,
        cols,
        &mut scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(res),
        res_col,
        &scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, ConjugateInvariant>(a),
        a_col,
    );
}

/// `res += a` entry by entry: `vec_znx_add_assign` on every output column of every (row, input column) entry.
#[doc(hidden)]
pub fn mat_znx_add_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    res: &mut MatZnxBackendMut<'_, BE, Rg>,
    a: &MatZnxBackendRef<'_, BE, Rg>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    assert!(
        (res.n(), res.rows(), res.cols_in(), res.cols_out(), res.size())
            == (a.n(), a.rows(), a.cols_in(), a.cols_out(), a.size()),
        "mat_znx_add_assign: res and a differ in degree or dimensions"
    );
    for row in 0..res.rows() {
        for col_in in 0..res.cols_in() {
            let mut res_entry = mat_znx_at_backend_mut_from_mut::<BE, Rg>(res, row, col_in);
            let a_entry = mat_znx_at_backend_ref_from_ref::<BE, Rg>(a, row, col_in);
            BE::vec_znx_add_assign(module, a_entry.cols(), &mut res_entry, 0, &a_entry, 0);
        }
    }
}

/// `res[i,c][res_col] = a[i,c][a_col]`, `cols` columns at a time: `vec_znx_copy` on every (row, input column) entry the two share, `vec_znx_zero`
/// on the rows of `res` past `a`'s.
#[doc(hidden)]
pub fn mat_znx_copy_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut MatZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &MatZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxImpl<Rg>,
{
    assert!(
        (res.n(), res.cols_in()) == (a.n(), a.cols_in()),
        "mat_znx_copy: res and a differ in degree or input columns"
    );
    check_columns(cols, &[(res_col, 1, res.cols_out()), (a_col, 1, a.cols_out())]);
    for row in 0..res.rows() {
        for col_in in 0..res.cols_in() {
            let mut res_entry = mat_znx_at_backend_mut_from_mut::<BE, Rg>(res, row, col_in);
            if row < a.rows() {
                let a_entry = mat_znx_at_backend_ref_from_ref::<BE, Rg>(a, row, col_in);
                BE::vec_znx_copy(module, cols, &mut res_entry, res_col, &a_entry, a_col);
            } else {
                BE::vec_znx_zero(module, cols, &mut res_entry, res_col);
            }
        }
    }
}

/// The scratch of `mat_znx_normalize` and `mat_znx_normalize_assign`: one `vec_znx_normalize` at a time.
#[doc(hidden)]
pub fn mat_znx_normalize_tmp_bytes_derived<BE: HalVecZnxImpl<Rg>, Rg: Ring>(module: &Module<BE>) -> usize {
    BE::vec_znx_normalize_tmp_bytes(module)
}

/// `res[i,c][res_col] = normalize(a[i,c][a_col])`: `vec_znx_normalize` on every (row, input column) entry the two
/// share, `vec_znx_zero` on the rows of `res` past `a`'s.
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub fn mat_znx_normalize_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut MatZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &MatZnxBackendRef<'_, BE, Rg>,
    a_base2k: usize,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    assert!(
        (res.n(), res.cols_in()) == (a.n(), a.cols_in()),
        "mat_znx_normalize: res and a differ in degree or input columns"
    );
    check_columns(cols, &[(res_col, 1, res.cols_out()), (a_col, 1, a.cols_out())]);
    for row in 0..res.rows() {
        for col_in in 0..res.cols_in() {
            let mut res_entry = mat_znx_at_backend_mut_from_mut::<BE, Rg>(res, row, col_in);
            if row < a.rows() {
                let a_entry = mat_znx_at_backend_ref_from_ref::<BE, Rg>(a, row, col_in);
                BE::vec_znx_normalize(
                    module,
                    cols,
                    &mut res_entry,
                    res_base2k,
                    res_k,
                    res_offset,
                    res_col,
                    &a_entry,
                    a_base2k,
                    a_col,
                    scratch,
                );
            } else {
                BE::vec_znx_zero(module, cols, &mut res_entry, res_col);
            }
        }
    }
}

/// `a[i,c][a_col] = normalize(a[i,c][a_col])`: `vec_znx_normalize_assign` on every (row, input column) entry.
#[doc(hidden)]
pub fn mat_znx_normalize_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    base2k: usize,
    k: usize,
    a_offset: i64,
    a: &mut MatZnxBackendMut<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    check_columns(cols, &[(a_col, 1, a.cols_out())]);
    for row in 0..a.rows() {
        for col_in in 0..a.cols_in() {
            let mut a_entry = mat_znx_at_backend_mut_from_mut::<BE, Rg>(a, row, col_in);
            BE::vec_znx_normalize_assign(module, cols, base2k, k, a_offset, &mut a_entry, a_col, scratch);
        }
    }
}

/// `res = a + b` with `b` a coefficient-domain operand: promote `b` into the
/// destination, then fold `a` in place. Scratch-free.
///
/// Window contract, over the whole of `res`: limbs only `b` reaches keep `b`,
/// limbs only `a` reaches keep `a` (added to the zero `vec_znx_big_from_small`
/// left there), limbs neither reaches are zero.
///
/// Caller precondition: `res` must not alias `a` or `b`. The body writes `res`
/// before reading them, and nothing checks it: the backend view types do not
/// enforce it (`vec_znx_big_backend_ref_from_mut` hands out a shared view of a
/// mutable one). This is new relative to the fused kernels that preceded the derived bodies, which
/// read both operands per limb before writing and so tolerated aliasing.
#[doc(hidden)]
pub fn vec_znx_big_add_small_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &VecZnxBackendRef<'_, BE, Rg>,
    b_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())]);
    // The in-place call would refuse `a` only after the promotion wrote `res`.
    check_embedded_operand(res.n(), a);
    BE::vec_znx_big_from_small(cols, res, res_col, b, b_col);
    BE::vec_znx_big_add_assign(module, cols, res, res_col, a, a_col);
}

/// `res = a - b` with `a` the coefficient-domain operand: promote `a` into the
/// destination, then subtract `b` in place. Scratch-free.
///
/// Window contract, over the whole of `res`: limbs only `a` reaches keep `a`,
/// limbs only `b` reaches keep `-b` (subtracted from the zero
/// `vec_znx_big_from_small` left there), limbs neither reaches are zero.
///
/// Caller precondition: `res` must not alias `a` or `b`. The body writes `res`
/// before reading them, and nothing checks it: the backend view types do not
/// enforce it (`vec_znx_big_backend_ref_from_mut` hands out a shared view of a
/// mutable one). This is new relative to the fused kernels that preceded the derived bodies, which
/// read both operands per limb before writing and so tolerated aliasing.
#[doc(hidden)]
pub fn vec_znx_big_sub_small_a_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &VecZnxBigBackendRef<'_, BE, Rg>,
    b_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())]);
    // The in-place call would refuse `b` only after the promotion wrote `res`.
    check_embedded_operand(res.n(), b);
    BE::vec_znx_big_from_small(cols, res, res_col, a, a_col);
    BE::vec_znx_big_sub_assign(module, cols, res, res_col, b, b_col);
}

/// `res = a - b` with `b` the coefficient-domain operand: promote `b` into the
/// destination, then negate it against `a` in place. Scratch-free.
///
/// Window contract, over the whole of `res`: limbs only `a` reaches keep `a`,
/// limbs only `b` reaches keep `-b` (the negation applied to the `b` that
/// `vec_znx_big_from_small` left there), limbs neither reaches are zero.
///
/// Caller precondition: `res` must not alias `a` or `b`. The body writes `res`
/// before reading them, and nothing checks it: the backend view types do not
/// enforce it (`vec_znx_big_backend_ref_from_mut` hands out a shared view of a
/// mutable one). This is new relative to the fused kernels that preceded the derived bodies, which
/// read both operands per limb before writing and so tolerated aliasing.
#[doc(hidden)]
pub fn vec_znx_big_sub_small_b_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &VecZnxBackendRef<'_, BE, Rg>,
    b_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    check_columns(cols, &[(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())]);
    // The in-place call would refuse `a` only after the promotion wrote `res`.
    check_embedded_operand(res.n(), a);
    BE::vec_znx_big_from_small(cols, res, res_col, b, b_col);
    BE::vec_znx_big_sub_negate_assign(module, cols, res, res_col, a, a_col);
}

/// Scratch for [`vec_znx_idft_normalize_derived`]: the `VecZnxBig` the
/// inverse transform lands in, plus the larger of the inverse transform's and
/// the big normalization's own scratch.
#[doc(hidden)]
pub fn vec_znx_idft_normalize_tmp_bytes_derived<BE, Rg: Ring>(module: &Module<BE>, _res_size: usize, a_size: usize) -> usize
where
    BE: HalVecZnxDftImpl<Rg>,
{
    BE::scratch_aligned(BE::vec_znx_big_bytes_of(module.n(), 1, a_size))
        .checked_add(BE::vec_znx_idft_apply_tmp_bytes(module).max(BE::vec_znx_big_normalize_tmp_bytes(module)))
        .expect("IDFT normalization scratch size overflow")
}

/// Scratch for [`vec_znx_idft_normalize_derived`] with a carry: the `VecZnxBig` the inverse transform lands in,
/// plus the larger of the inverse transform's scratch and the carrying normalization's.
#[doc(hidden)]
pub fn vec_znx_idft_normalize_carry_tmp_bytes_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    res_size: usize,
    a_size: usize,
    quotient_size: usize,
    remainder_size: usize,
) -> usize
where
    BE: HalVecZnxDftImpl<Rg>,
{
    let carry = BE::vec_znx_big_normalize_carry_tmp_bytes(module, res_size, quotient_size, remainder_size);
    BE::scratch_aligned(BE::vec_znx_big_bytes_of(module.n(), 1, a_size))
        .checked_add(BE::vec_znx_idft_apply_tmp_bytes(module).max(carry))
        .expect("IDFT normalization scratch size overflow")
}

/// Check the operands of a wide normalization or an inverse transform.
#[allow(clippy::too_many_arguments)]
fn check_rounding<BE: HalVecZnxBigImpl<Rg>, Rg: Ring>(
    res: &VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_col: usize,
    a: &impl VecZnxInfos,
    a_col: usize,
    a_base2k: usize,
    carry: bool,
) {
    assert!(res.n() == a.n(), "normalize: operand degree differs from the result degree");
    assert!(res_col < res.cols() && a_col < a.cols(), "operand column out of range");
    check_rounding_parameters::<BE>(res.size(), res_base2k, res_k, a_base2k, carry);
}

/// Check normalization before an inverse or a fused product writes its first column.
/// A carry is decomposed into digits at the source radix by the narrow normalizer.
///
/// # Panics
///
/// On a radix outside the backend's bounds or a precision exceeding the destination.
#[doc(hidden)]
pub fn check_rounding_parameters<BE: Backend>(res_size: usize, res_base2k: usize, res_k: usize, a_base2k: usize, carry: bool) {
    let wide = BE::size_of_big_word() == size_of::<i128>();
    assert!(
        (1..=if wide { 64 } else { 62 }).contains(&res_base2k),
        "normalize: destination radix out of range"
    );
    assert!(
        (1..=if wide && !carry { 127 } else { 62 }).contains(&a_base2k),
        "normalize: source radix out of range"
    );
    assert!(
        res_k.div_ceil(res_base2k) <= res_size,
        "normalize: precision exceeds the destination"
    );
}

fn remainder_limbs<BE: HalVecZnxBigImpl<Rg>, Rg: Ring>(
    witness: &RoundingWitness<'_, BE, Rg>,
    res_k: usize,
    res_offset: i64,
    size: usize,
    a_base2k: usize,
) -> usize {
    match witness {
        RoundingWitness::Carry(RoundingCarry { remainder: Some(_), .. }) => {
            rounding_remainder_size(res_k, res_offset, size, a_base2k)
        }
        _ => 0,
    }
}

// Validate the selected physical spans only after the logical and scratch
// checks. The inverse may overwrite its input before the first result write.
fn check_rounding_columns<BE: HalVecZnxBigImpl<Rg>, Rg: Ring>(
    res: &VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    witness: &RoundingWitness<'_, BE, Rg>,
) {
    let check = |v: &VecZnxBackendMut<'_, BE, Rg>, col| {
        BE::check_znx_column::<BE::ZnxWord>(&BE::view_ref_mut(v.data()), v.shape(), col);
    };
    check(res, res_col);
    match witness {
        RoundingWitness::Sum(sum, col) => {
            BE::check_znx_column::<BE::BigWord>(&BE::view_ref_mut(sum.data()), sum.shape(), *col);
        }
        RoundingWitness::Carry(carry) => {
            check(&carry.quotient.0, carry.quotient.1);
            if let Some((r, col)) = &carry.remainder {
                check(r, *col);
            }
        }
    }
}

/// Checks the whole call before an inverse transform can overwrite a column, against `query` without a witness
/// or with a sum and `carry_query` with a carry. The queries belong to the selected body, including when a test
/// runs the default body directly.
///
/// # Panics
///
/// On an unsupported degree, invalid operand, rounding parameter or witness, or short witness scratch.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn check_idft_normalize<BE: HalVecZnxDftImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    res: &VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &VecZnxDftBackendMut<'_, BE, Rg>,
    a_col: usize,
    a_base2k: usize,
    addend: Option<(&VecZnxBackendRef<'_, BE, Rg>, usize)>,
    witness: Option<&RoundingWitness<'_, BE, Rg>>,
    query: fn(&Module<BE>, usize, usize) -> usize,
    carry_query: fn(&Module<BE>, usize, usize, usize, usize) -> usize,
    scratch: &ScratchArena<'_, BE>,
) {
    check_degree::<BE>(module.n(), a.n());
    check_rounding::<BE, Rg>(
        res,
        res_base2k,
        res_k,
        res_col,
        a,
        a_col,
        a_base2k,
        matches!(witness, Some(RoundingWitness::Carry(_))),
    );
    if let Some((add, col)) = addend {
        assert!(
            add.n() == a.n(),
            "vec_znx_idft_normalize: addend degree differs from the source"
        );
        assert!(col < add.cols(), "vec_znx_idft_normalize: addend column out of range");
    }
    // Plain kernels may scale the worker count down to the available arena.
    // A witness requires the published budget before any destructive step.
    let Some(witness) = witness else { return };
    assert_rounding_witness(witness, a.n(), a.size());
    let needed = match witness {
        RoundingWitness::Sum(..) => query(module, res.size(), a.size()),
        RoundingWitness::Carry(carry) => carry_query(
            module,
            res.size(),
            a.size(),
            carry.quotient.0.size(),
            remainder_limbs(witness, res_k, res_offset, a.size(), a_base2k),
        ),
    };
    assert!(scratch.available() >= needed, "vec_znx_idft_normalize: insufficient scratch");
    check_rounding_columns::<BE, Rg>(res, res_col, witness);
    if a.size() != 0 {
        assert!(
            BE::len_bytes_mut(a.data()) >= BE::vec_znx_dft_bytes_of(a.n(), a.cols(), a.size()),
            "vec_znx_idft_normalize: transform exceeds the backing buffer"
        );
    }
    if let Some((add, col)) = addend {
        BE::check_znx_column::<BE::ZnxWord>(add.data(), add.shape(), col);
    }
}

/// `res = normalize(idft(a) + addend)`, clobbering `a`. The inverse transform lands in the column of a witness
/// that takes the sum, which then holds it, and in scratch otherwise, where a witness that takes the carry has it
/// from the normalization.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn vec_znx_idft_normalize_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a_col: usize,
    a_base2k: usize,
    addend: Option<(&VecZnxBackendRef<'_, BE, Rg>, Range<usize>)>,
    witnesses: &mut [RoundingWitness<'_, BE, Rg>],
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    vec_znx_idft_normalize_each(
        module,
        cols,
        res,
        res_base2k,
        res_k,
        res_offset,
        res_col,
        a,
        a_col,
        a_base2k,
        addend,
        witnesses,
        scratch,
        |res, res_col, a, a_col, addend, witness, scratch| {
            let a_size: usize = ZnxInfos::size(a);
            check_idft_normalize::<BE, Rg>(
                module,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                a,
                a_col,
                a_base2k,
                addend,
                witness.as_ref(),
                vec_znx_idft_normalize_tmp_bytes_derived::<BE, Rg>,
                vec_znx_idft_normalize_carry_tmp_bytes_derived::<BE, Rg>,
                scratch,
            );
            let carry: Option<RoundingCarry<'_, BE, Rg>> = match witness {
                Some(RoundingWitness::Sum(mut sum, sum_col)) => {
                    BE::vec_znx_idft_apply(
                        module,
                        1,
                        &mut sum,
                        sum_col,
                        &vec_znx_dft_backend_ref_from_mut(a),
                        a_col,
                        &mut scratch.borrow(),
                    );
                    if let Some((add, add_col)) = addend {
                        BE::vec_znx_big_add_small_assign(module, 1, &mut sum, sum_col, add, add_col);
                    }
                    let sum_ref: VecZnxBigBackendRef<'_, BE, Rg> = vec_znx_big_backend_ref_from_mut(&sum);
                    BE::vec_znx_big_normalize(
                        module,
                        1,
                        res,
                        res_base2k,
                        res_k,
                        res_offset,
                        res_col,
                        &sum_ref,
                        a_base2k,
                        sum_col,
                        &mut [],
                        scratch,
                    );
                    return;
                }
                Some(RoundingWitness::Carry(carry)) => Some(carry),
                None => None,
            };
            let (mut big, mut scratch) =
                ScratchArenaTakeVecZnxBig::take_vec_znx_big_scratch(scratch.borrow(), ZnxInfos::n(a), 1, a_size);
            BE::vec_znx_idft_apply(
                module,
                1,
                &mut big,
                0,
                &vec_znx_dft_backend_ref_from_mut(a),
                a_col,
                &mut scratch,
            );
            if let Some((add, add_col)) = addend {
                BE::vec_znx_big_add_small_assign(module, 1, &mut big, 0, add, add_col);
            }
            BE::vec_znx_big_normalize(
                module,
                1,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                &big.to_backend_ref(),
                a_base2k,
                0,
                carry.map(RoundingWitness::Carry).as_mut_slice(),
                &mut scratch,
            );
        },
    );
}

/// Checks a wide normalization before any write, against the plain query with a sum and `carry_query`, the
/// selected body's, with a carry, and returns the limbs of the remainder the carry takes. Without a witness it
/// checks the degree, the operands and the rounding parameters only, and returns zero.
///
/// # Panics
///
/// On an unsupported degree, invalid operand, rounding parameter or witness, or short scratch.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn check_big_normalize<BE: HalVecZnxBigImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    res: &VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_base2k: usize,
    a_col: usize,
    witness: Option<&RoundingWitness<'_, BE, Rg>>,
    carry_query: fn(&Module<BE>, usize, usize, usize) -> usize,
    scratch: &ScratchArena<'_, BE>,
) -> usize {
    // A coefficient window may have fewer coefficients than the transform floor.
    assert!(a.n() <= module.n(), "vec_znx_big_normalize: degree exceeds the module");
    check_rounding::<BE, Rg>(
        res,
        res_base2k,
        res_k,
        res_col,
        a,
        a_col,
        a_base2k,
        matches!(witness, Some(RoundingWitness::Carry(_))),
    );
    // Plain kernels may scale the worker count down to the available arena, as in `check_idft_normalize`.
    let Some(witness) = witness else { return 0 };
    assert_normalize_witness(witness, a.n(), a.size());
    let dropped = remainder_limbs(witness, res_k, res_offset, a.size(), a_base2k);
    let needed = match witness {
        RoundingWitness::Carry(carry) => carry_query(module, res.size(), carry.quotient.0.size(), dropped),
        RoundingWitness::Sum(..) => BE::vec_znx_big_normalize_tmp_bytes(module),
    };
    assert!(scratch.available() >= needed, "vec_znx_big_normalize: insufficient scratch");
    check_rounding_columns::<BE, Rg>(res, res_col, witness);
    BE::check_znx_column::<BE::BigWord>(a.data(), a.shape(), a_col);
    dropped
}

/// `res = normalize(a)` with what `witness` takes of its rounding, for a backend whose kernel writes none: the
/// carry from normalizations, and the sum, which is the source, from a copy of it.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn vec_znx_big_normalize_witness_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_base2k: usize,
    a_col: usize,
    witness: RoundingWitness<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg>,
{
    let dropped = check_big_normalize::<BE, Rg>(
        module,
        res,
        res_base2k,
        res_k,
        res_offset,
        res_col,
        a,
        a_base2k,
        a_col,
        Some(&witness),
        vec_znx_big_normalize_carry_tmp_bytes_derived::<BE, Rg>,
        scratch,
    );
    match witness {
        RoundingWitness::Carry(carry) => vec_znx_big_normalize_carry_derived::<BE, Rg>(
            module, res, res_base2k, res_k, res_offset, res_col, carry, dropped, a, a_base2k, a_col, scratch,
        ),
        RoundingWitness::Sum(mut sum, sum_col) => {
            BE::vec_znx_big_normalize(
                module,
                1,
                res,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                a,
                a_base2k,
                a_col,
                &mut [],
                scratch,
            );
            vec_znx_big_sum_witness_derived::<BE, Rg>(module, &mut sum, sum_col, a, a_col);
        }
    }
}

/// Copies the full source into a sum witness validated by `check_big_normalize` and zeroes any extra limbs.
#[doc(hidden)]
pub fn vec_znx_big_sum_witness_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    sum: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    sum_col: usize,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    if a.is_dense() && a.n() >= BE::MIN_DEGREE && a.n().is_power_of_two() {
        BE::vec_znx_big_automorphism(module, 1, 1, sum, sum_col, a, a_col);
    } else {
        // Negation copies logical limbs with zero extension and accepts coefficient windows.
        BE::vec_znx_big_negate(module, 1, sum, sum_col, a, a_col);
        BE::vec_znx_big_negate_assign(module, 1, sum, sum_col);
    }
}

/// Scratch for the carry fallback: the sum made canonical with the quotient above its
/// output, the remainder on its limbs, a limb, and the wider of the normalizations.
#[doc(hidden)]
pub fn vec_znx_big_normalize_carry_tmp_bytes_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    res_size: usize,
    quotient_size: usize,
    remainder_size: usize,
) -> usize
where
    BE: HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg>,
{
    let column = |size: usize| BE::scratch_aligned(BE::vec_znx_bytes_of(module.n(), 1, size));
    let whole = quotient_size.checked_add(res_size).expect("carry limb count overflow");
    column(whole)
        .checked_add(column(remainder_size.max(1)))
        .and_then(|bytes| bytes.checked_add(column(1)))
        .and_then(|bytes| {
            bytes.checked_add(BE::vec_znx_normalize_tmp_bytes(module).max(BE::vec_znx_big_normalize_tmp_bytes(module)))
        })
        .expect("carry scratch size overflow")
}

/// `res = normalize(a)` and the carry of its rounding, from normalizations: the quotient is the first limbs of
/// the same rounding with room above its output, of the limbs of the sum that weigh less than one, and the
/// remainder the normalization of the sum from the limb that holds `res_k` down, less its rounding there.
#[allow(clippy::too_many_arguments)]
fn vec_znx_big_normalize_carry_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    carry: RoundingCarry<'_, BE, Rg>,
    dropped: usize,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_base2k: usize,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg>,
{
    let n: usize = ZnxInfos::n(a);
    let RoundingCarry {
        quotient: (mut quotient, quotient_col),
        remainder,
    } = carry;
    let limbs: usize = ZnxInfos::size(&quotient);

    let head = res_base2k.checked_mul(limbs).expect("carry head precision overflow");
    let precision = head.checked_add(res_k).expect("carry precision overflow");
    let integer = (res_offset as i128).div_euclid(a_base2k as i128).clamp(0, a.size() as i128) as usize;
    let offset = res_offset as i128 - integer as i128 * a_base2k as i128;
    let kept = res_k.div_ceil(a_base2k);
    let below_k = a_base2k.checked_mul(dropped).expect("remainder precision overflow");
    let lift = if dropped > 0 {
        i64::try_from(offset + (kept as i128 - 1) * a_base2k as i128).expect("remainder offset overflow")
    } else {
        0
    };
    BE::vec_znx_big_normalize(
        module,
        1,
        res,
        res_base2k,
        res_k,
        res_offset,
        res_col,
        a,
        a_base2k,
        a_col,
        &mut [],
        &mut scratch.borrow(),
    );

    // The same rounding with the limbs of the quotient above its output, of the limbs of the sum that weigh less
    // than one: a limb above them weighs an integer, which the output drops and the quotient leaves out.
    let (mut whole, mut scratch_1) = scratch
        .borrow()
        .take_vec_znx_scratch::<Rg>(n, 1, limbs + res_k.div_ceil(res_base2k));
    // If subtracting the quotient width moves the source below i64::MIN, every
    // representable source coefficient is already below the rounding threshold.
    let shifted = offset - head as i128;
    if integer == a.size() || shifted < i64::MIN as i128 {
        BE::vec_znx_zero(module, 1, &mut quotient, quotient_col);
    } else {
        BE::vec_znx_big_normalize(
            module,
            1,
            &mut whole.to_backend_mut(),
            res_base2k,
            precision,
            shifted as i64,
            0,
            &a.to_backend_ref().window_limbs(integer, 1, ZnxInfos::size(a) - integer),
            a_base2k,
            a_col,
            &mut [],
            &mut scratch_1.borrow(),
        );
        BE::vec_znx_copy(
            module,
            1,
            &mut quotient,
            quotient_col,
            &whole.to_backend_ref().window_limbs(0, 1, limbs),
            0,
        );
    }

    let Some((mut remainder, remainder_col)) = remainder else {
        return;
    };
    // A negative offset can leave room for a remainder even when the sum is empty.
    if dropped == 0 || integer == a.size() {
        BE::vec_znx_zero(module, 1, &mut remainder, remainder_col);
        return;
    }
    // The sum from the limb that holds `res_k` down, which its limbs hold exactly, less its rounding at `res_k`,
    // which that limb holds: what is left is the error, made canonical. The sum is the one the quotient is of,
    // the limbs that weigh less than one, which a rounding that drops a bit has.
    let below_one = a.to_backend_ref().window_limbs(integer, 1, ZnxInfos::size(a) - integer);
    let (mut below, mut scratch_2) = scratch_1.take_vec_znx_scratch::<Rg>(n, 1, dropped);
    BE::vec_znx_big_normalize(
        module,
        1,
        &mut below.to_backend_mut(),
        a_base2k,
        below_k,
        lift,
        0,
        &below_one,
        a_base2k,
        a_col,
        &mut [],
        &mut scratch_2.borrow(),
    );
    let (mut rounded, mut scratch_3) = scratch_2.take_vec_znx_scratch::<Rg>(n, 1, 1);
    BE::vec_znx_big_normalize(
        module,
        1,
        &mut rounded.to_backend_mut(),
        a_base2k,
        match res_k % a_base2k {
            0 => a_base2k,
            bits => bits,
        },
        lift,
        0,
        &below_one,
        a_base2k,
        a_col,
        &mut [],
        &mut scratch_3.borrow(),
    );
    BE::vec_znx_sub_assign(module, 1, &mut below.to_backend_mut(), 0, &rounded.to_backend_ref(), 0);
    BE::vec_znx_normalize_assign(
        module,
        1,
        a_base2k,
        below_k,
        0,
        &mut below.to_backend_mut(),
        0,
        &mut scratch_3.borrow(),
    );
    BE::vec_znx_copy(module, 1, &mut remainder, remainder_col, &below.to_backend_ref(), 0);
}

/// `res = tau_p(a)`: build the plan for `p`, apply it, drop it.
#[doc(hidden)]
pub fn vec_znx_dft_automorphism_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    p: i64,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    let plan = BE::vec_znx_dft_automorphism_plan(module, res.n(), p);
    BE::vec_znx_dft_automorphism_with_plan(module, cols, &plan, res, res_col, a, a_col);
}

/// Scratch for [`vec_znx_dft_automorphism_add_with_plan_derived`]: the limbs
/// the accumulation touches, as one `VecZnxDft`.
#[doc(hidden)]
pub fn vec_znx_dft_automorphism_add_with_plan_tmp_bytes_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    res_size: usize,
    a_size: usize,
) -> usize
where
    BE: HalVecZnxDftImpl<Rg>,
{
    BE::vec_znx_dft_bytes_of(module.n(), 1, res_size.min(a_size))
}

/// `res += automorphism(a)` over `min(res.size(), a.size())` limbs.
#[doc(hidden)]
pub fn vec_znx_dft_automorphism_add_with_plan_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    plan: &BE::AutomorphismPlan,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
        let size: usize = ZnxInfos::size(res).min(ZnxInfos::size(a));
        let (mut tmp, _) = ScratchArenaTakeVecZnxDft::take_vec_znx_dft_scratch(scratch.borrow(), ZnxInfos::n(res), 1, size);
        BE::vec_znx_dft_automorphism_with_plan(module, 1, plan, &mut tmp, 0, a, a_col);
        BE::vec_znx_dft_add_assign(module, 1, res, res_col, &tmp.to_backend_ref(), 0);
    });
}

/// Scratch for [`svp_apply_dft_derived`]: the transformed right operand.
#[doc(hidden)]
pub fn svp_apply_dft_tmp_bytes_derived<BE, Rg: Ring>(module: &Module<BE>, b_size: usize) -> usize
where
    BE: HalSvpImpl<Rg>,
{
    BE::vec_znx_dft_bytes_of(module.n(), 1, b_size)
}

/// `res = ppol * dft(b)`: transform `b`, then apply in the DFT domain.
#[doc(hidden)]
pub fn svp_apply_dft_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &SvpPPolBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &VecZnxBackendRef<'_, BE, Rg>,
    b_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalSvpImpl<Rg>,
{
    for_each_column(
        cols,
        [(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())],
        |[res_col, a_col, b_col]| {
            let b_size: usize = ZnxInfos::size(b);
            let (mut b_dft, _) =
                ScratchArenaTakeVecZnxDft::take_vec_znx_dft_scratch(scratch.borrow(), ZnxInfos::n(res), 1, b_size);
            BE::vec_znx_dft_apply(module, 1, 1, 0, &mut b_dft, 0, b, b_col);
            BE::svp_apply_dft_to_dft(module, 1, res, res_col, a, a_col, 0, &b_dft.to_backend_ref(), 0);
        },
    );
}

/// Scratch for [`cnv_pvec_self_prepare_derived`]: the larger of the two prepares.
#[doc(hidden)]
pub fn cnv_pvec_self_prepare_tmp_bytes_derived<BE, Rg: Ring>(module: &Module<BE>, res_size: usize, a_size: usize) -> usize
where
    BE: HalCnvImpl<Rg>,
{
    BE::cnv_pvec_left_prepare_tmp_bytes(module, res_size, a_size)
        .max(BE::cnv_pvec_right_prepare_tmp_bytes(module, res_size, a_size))
}

/// Prepares one operand as both a left and a right convolution factor.
#[doc(hidden)]
pub fn cnv_pvec_self_prepare_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    left: &mut CnvPVecLBackendMut<'_, BE, Rg>,
    right: &mut CnvPVecRBackendMut<'_, BE, Rg>,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalCnvImpl<Rg>,
{
    // The right prepare alone embeds a smaller `a`, so the shared degree is checked here.
    assert!(
        right.n() == left.n() && right.cols() == left.cols() && right.size() == left.size(),
        "cnv_pvec_self_prepare: right and left differ in degree, columns or size"
    );
    BE::cnv_pvec_left_prepare(module, left, a, scratch);
    BE::cnv_pvec_right_prepare(module, right, a, scratch);
}

/// Scratch for [`cnv_apply_dft_add_derived`]: one `res_size`-limb `VecZnxDft`
/// plus the convolution's own scratch.
#[doc(hidden)]
pub fn cnv_apply_dft_add_tmp_bytes_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cnv_offset: usize,
    res_size: usize,
    a_size: usize,
    b_size: usize,
) -> usize
where
    BE: HalCnvImpl<Rg>,
{
    BE::scratch_aligned(BE::vec_znx_dft_bytes_of(module.n(), 1, res_size))
        + BE::cnv_apply_dft_tmp_bytes(module, cnv_offset, res_size, a_size, b_size)
}

/// `res += a (x) b`. The staging temporary spans exactly `res.size()` limbs and
/// `cnv_apply_dft` zero-fills the limbs past the convolution bound, so those
/// limbs of `res` receive zero and keep their previous value, as the contract
/// requires.
#[doc(hidden)]
pub fn cnv_apply_dft_add_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &CnvPVecLBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &CnvPVecRBackendRef<'_, BE, Rg>,
    b_col: usize,
    b_step: usize,
    b_galois: i64,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalCnvImpl<Rg>,
{
    for_each_cnv_column(
        cols,
        (res_col, res.cols()),
        (a_col, a.cols()),
        (b_col, b_step, b.cols()),
        |[res_col, a_col, b_col]| {
            let res_size: usize = ZnxInfos::size(res);
            let (mut tmp, mut scratch) =
                ScratchArenaTakeVecZnxDft::take_vec_znx_dft_scratch(scratch.borrow(), ZnxInfos::n(res), 1, res_size);
            BE::cnv_apply_dft(
                module,
                1,
                cnv_offset,
                &mut tmp,
                0,
                a,
                a_col,
                b,
                b_col,
                0,
                b_galois,
                &mut scratch,
            );
            BE::vec_znx_dft_add_assign(module, 1, res, res_col, &tmp.to_backend_ref(), 0);
        },
    );
}

/// Scratch for [`cnv_apply_dft_sum_derived`]: the larger of the one
/// overwriting and the accumulating product the per-term fallback chains.
#[doc(hidden)]
pub fn cnv_apply_dft_sum_tmp_bytes_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cnv_offset: usize,
    res_size: usize,
    a_size: usize,
    b_size: usize,
) -> usize
where
    BE: HalCnvImpl<Rg>,
{
    BE::cnv_apply_dft_tmp_bytes(module, cnv_offset, res_size, a_size, b_size)
        .max(BE::cnv_apply_dft_add_tmp_bytes(module, cnv_offset, res_size, a_size, b_size))
}

/// `res[res_col] = Σ_t a_t (x) σ_{b_galois_t}(b_t)` (overwriting): the first term overwrites
/// with `cnv_apply_dft`, which also zeroes the limbs past the convolution
/// bound, and the remaining terms fold in with `cnv_apply_dft_add`. An empty
/// `terms` slice zeroes the destination column.
#[doc(hidden)]
pub fn cnv_apply_dft_sum_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    terms: &mut [CnvDftAccTerm<'_, BE, Rg>],
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalCnvImpl<Rg>,
{
    cnv_apply_dft_sum_each(cols, res, res_col, terms, scratch, |res, res_col, terms, scratch| {
        if terms.is_empty() {
            BE::vec_znx_dft_zero(module, 1, res, res_col);
            return;
        }
        check_cnv_dft_terms::<BE, Rg>(ZnxInfos::n(res), terms);
        for (idx, term) in terms.iter().enumerate() {
            if idx == 0 {
                BE::cnv_apply_dft(
                    module,
                    1,
                    cnv_offset,
                    res,
                    res_col,
                    &term.a,
                    term.a_col,
                    &term.b,
                    term.b_col,
                    0,
                    term.b_galois,
                    scratch,
                );
            } else {
                BE::cnv_apply_dft_add(
                    module,
                    1,
                    cnv_offset,
                    res,
                    res_col,
                    &term.a,
                    term.a_col,
                    &term.b,
                    term.b_col,
                    0,
                    term.b_galois,
                    scratch,
                );
            }
        }
    });
}

/// Scratch for [`cnv_by_const_apply_add_derived`]: one `res_size`-limb
/// `VecZnxBig` plus the product's own scratch.
#[doc(hidden)]
pub fn cnv_by_const_apply_add_tmp_bytes_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cnv_offset: usize,
    res_size: usize,
    a_size: usize,
    b_size: usize,
) -> usize
where
    BE: HalCnvImpl<Rg>,
{
    BE::scratch_aligned(BE::vec_znx_big_bytes_of(module.n(), 1, res_size))
        + BE::cnv_by_const_apply_tmp_bytes(module, cnv_offset, res_size, a_size, b_size)
}

/// `res += a (x) b`, with the same untouched-limb contract as
/// [`cnv_apply_dft_add_derived`].
#[doc(hidden)]
pub fn cnv_by_const_apply_add_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    cnv_offset: usize,
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &VecZnxBackendRef<'_, BE, Rg>,
    b_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalCnvImpl<Rg>,
{
    for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
        let res_size: usize = ZnxInfos::size(res);
        let (mut tmp, mut scratch) =
            ScratchArenaTakeVecZnxBig::take_vec_znx_big_scratch(scratch.borrow(), ZnxInfos::n(res), 1, res_size);
        BE::cnv_by_const_apply(module, 1, cnv_offset, &mut tmp, 0, a, a_col, b, b_col, &mut scratch);
        BE::vec_znx_big_add_assign(module, 1, res, res_col, &tmp.to_backend_ref(), 0);
    });
}

/// Scratch for [`cnv_pairwise_apply_dft_derived`]: the larger of the one
/// overwriting and the three accumulating products it chains.
#[doc(hidden)]
pub fn cnv_pairwise_apply_dft_tmp_bytes_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cnv_offset: usize,
    res_size: usize,
    a_size: usize,
    b_size: usize,
) -> usize
where
    BE: HalCnvImpl<Rg>,
{
    BE::cnv_apply_dft_tmp_bytes(module, cnv_offset, res_size, a_size, b_size)
        .max(BE::cnv_apply_dft_add_tmp_bytes(module, cnv_offset, res_size, a_size, b_size))
}

/// `res = (a[i] + a[j]) (x) (b[i] + b[j])`, expanded in the DFT domain where
/// the prepared operands are linear; `i == j` degenerates to one product.
#[doc(hidden)]
pub fn cnv_pairwise_apply_dft_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &CnvPVecLBackendRef<'_, BE, Rg>,
    b: &CnvPVecRBackendRef<'_, BE, Rg>,
    i: usize,
    j: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalCnvImpl<Rg>,
{
    let n: usize = ZnxInfos::n(res);
    check_cnv_dft_term::<BE, Rg>(n, a, i, b, i, 1);
    check_cnv_dft_term::<BE, Rg>(n, a, j, b, j, 1);
    BE::cnv_apply_dft(module, 1, cnv_offset, res, res_col, a, i, b, i, 0, 1, scratch);
    if i == j {
        return;
    }
    BE::cnv_apply_dft_add(module, 1, cnv_offset, res, res_col, a, i, b, j, 0, 1, scratch);
    BE::cnv_apply_dft_add(module, 1, cnv_offset, res, res_col, a, j, b, i, 0, 1, scratch);
    BE::cnv_apply_dft_add(module, 1, cnv_offset, res, res_col, a, j, b, j, 0, 1, scratch);
}

#[cfg(test)]
mod tests {
    use super::{check_shift_accumulator, lsh_normalization, rsh_normalization};
    use crate::{
        layouts::{HostBytesBackend, Standard, VecZnxShape, vec_znx_alloc_zeroed, vec_znx_backend_mut, vec_znx_backend_ref},
        test_suite::assert_refused,
    };

    #[test]
    fn test_check_shift_accumulator() {
        type H = HostBytesBackend;
        let check = check_shift_accumulator::<H, Standard>;
        let mut res = vec_znx_alloc_zeroed::<H, Standard>(16, 2, 1);
        let column = vec_znx_alloc_zeroed::<H, Standard>(16, 1, 1);
        let small = vec_znx_alloc_zeroed::<H, Standard>(4, 1, 1);
        let small = || vec_znx_backend_ref::<H, Standard>(&small);
        let window = || vec_znx_backend_ref::<H, Standard>(&column).window_coeffs(1, 8);
        check(&vec_znx_backend_mut::<H, Standard>(&mut res), 1, &small());
        check(
            &vec_znx_backend_mut::<H, Standard>(&mut res).window_coeffs(2, 8),
            1,
            &window(),
        );
        // In check order: the operand, the destination column, then its storage.
        assert_refused("operand degree does not embed into the result degree", || {
            check(&vec_znx_backend_mut::<H, Standard>(&mut res), 2, &window());
        });
        assert_refused("column index out of bounds", || {
            check(&vec_znx_backend_mut::<H, Standard>(&mut res), 2, &small());
        });
        let mut short = vec_znx_alloc_zeroed::<H, Standard>(16, 2, 1).with_shape(VecZnxShape::new(16, 2, 2));
        assert_refused("element view of block exceeds the backing buffer", || {
            check(&vec_znx_backend_mut::<H, Standard>(&mut short), 1, &small());
        });
    }

    #[test]
    fn test_shift_normalization_caps_offsets_and_refuses_overflow() {
        let rsh = rsh_normalization::<HostBytesBackend>;
        assert_eq!(lsh_normalization(12, 5, 3, 2), (36, 5));
        assert_eq!(lsh_normalization(12, usize::MAX, 3, 2), (36, 24));
        assert_eq!(rsh(12, 5, 3), (36, -5));
        assert_eq!(rsh(12, usize::MAX, 3), (36, -(36 + 64)));
        assert_refused("shift precision overflows usize", || {
            lsh_normalization(2, 1, usize::MAX, 1);
        });
        assert_refused("shift width overflows usize", || {
            lsh_normalization(2, 1, 1, usize::MAX);
        });
        assert_refused("shift precision overflows usize", || {
            rsh(2, 1, usize::MAX);
        });
        #[cfg(target_pointer_width = "64")]
        {
            assert_refused("left shift offset exceeds i64", || {
                lsh_normalization(1, usize::MAX, 1, usize::MAX);
            });
            assert_refused("right shift offset exceeds i64", || {
                rsh(1, usize::MAX, usize::MAX);
            });
        }
    }
}
