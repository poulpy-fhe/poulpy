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

use crate::{
    api::{ScratchArenaTakeVecZnx, ScratchArenaTakeVecZnxBig, ScratchArenaTakeVecZnxDft},
    layouts::{
        CnvDftAccTerm, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecRBackendMut, CnvPVecRBackendRef, ConjugateInvariant,
        MatZnxBackendMut, MatZnxBackendRef, MatZnxInfos, Module, Ring, RoundingCarry, RoundingWitness, ScalarZnxBackendMut,
        ScalarZnxBackendRef, ScratchArena, Standard, SvpPPolBackendRef, VecZnxBackendMut, VecZnxBackendRef, VecZnxBigBackendMut,
        VecZnxBigBackendRef, VecZnxBigToBackendRef, VecZnxDftBackendMut, VecZnxDftBackendRef, VecZnxDftToBackendMut,
        VecZnxDftToBackendRef, VecZnxInfos, VecZnxToBackendMut, VecZnxToBackendRef, VmpPMatBackendRef, ZnxInfos,
        assert_normalize_witness, assert_rounding_carry, assert_rounding_witness, check_cnv_dft_term, check_cnv_dft_terms,
        mat_znx_at_backend_mut_from_mut, mat_znx_at_backend_ref_from_ref, rounding_remainder_size,
        scalar_znx_as_vec_znx_backend_mut_from_mut, scalar_znx_as_vec_znx_backend_ref_from_ref, vec_znx_backend_ref_from_mut,
        vec_znx_big_backend_ref_from_mut, vec_znx_dft_backend_ref_from_mut, vec_znx_reborrow_backend_mut,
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

    for j in 0..offset {
        BE::vec_znx_dft_zero(module, &mut a_dft, j);
    }

    for j in 0..cols_to_copy {
        BE::vec_znx_dft_apply(module, 1, 0, &mut a_dft, offset + j, a, a_start_col + j);
    }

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
/// The `vec_znx_dft_zero` loop over the accumulator is defensive:
/// `vmp_apply_dft_to_dft` zeroes the limbs past its bound by contract, and
/// the loop keeps the sum correct on a kernel that only writes the limbs the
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
    for col in 0..cols_out {
        BE::vec_znx_dft_zero(module, &mut tmp, col);
    }
    BE::vmp_apply_dft_to_dft(module, &mut tmp, a, b, limb_offset, &mut scratch);
    let tmp_ref = tmp.to_backend_ref();
    for col in 0..cols_out {
        BE::vec_znx_dft_add_assign(module, res, col, &tmp_ref, col);
    }
}

/// The shift `k` as a normalization offset. `bound` is a width past which the
/// shift has moved every bit of any source the normalization accepts out of
/// the destination, so a `k` at or past it yields the same zero as `bound`
/// itself and the clamp changes no result; it keeps the cast from wrapping for
/// `k >= 2^63`, which would reverse the shift's direction. For a left shift
/// the bound is the source width: every term is then an integer. For a right
/// shift it is the destination width plus [`RSH_DIGIT_BITS`]: a digit is at
/// most 63 bits, so the whole source then sits below half a unit of the
/// destination's last limb.
#[inline]
fn shift_offset(k: usize, bound: usize) -> i64 {
    k.min(bound) as i64
}

/// Bits a right shift adds to the destination width before it is sure to have
/// zeroed any accepted source; see [`shift_offset`].
const RSH_DIGIT_BITS: usize = 64;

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
    let res_k: usize = ZnxInfos::size(res) * base2k;
    let offset: i64 = shift_offset(k, ZnxInfos::size(a) * base2k);
    BE::vec_znx_normalize(module, res, base2k, res_k, offset, res_col, a, base2k, a_col, scratch);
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
    let res_k: usize = ZnxInfos::size(res) * base2k;
    let offset: i64 = -shift_offset(k, res_k + RSH_DIGIT_BITS);
    BE::vec_znx_normalize(module, res, base2k, res_k, offset, res_col, a, base2k, a_col, scratch);
}

/// `res += a * 2^k`. Sized by [`vec_znx_lsh_tmp_bytes_derived`].
#[doc(hidden)]
pub fn vec_znx_lsh_add_derived<BE, Rg: Ring>(
    module: &Module<BE>,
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
    let res_size: usize = ZnxInfos::size(res);
    // The temporary takes a's degree: for a window it is the destination's
    // visible degree, for a dense degree-n operand it is n, and the add or sub
    // that follows reads it through its embedding slot.
    let (mut tmp, mut scratch) = ScratchArenaTakeVecZnx::take_vec_znx_scratch(scratch.borrow(), ZnxInfos::n(a), 1, res_size);
    BE::vec_znx_lsh(module, base2k, k, &mut tmp, 0, a, a_col, &mut scratch);
    BE::vec_znx_add_assign(module, res, res_col, &tmp.to_backend_ref(), 0);
}

/// `res -= a * 2^k`. Sized by [`vec_znx_lsh_tmp_bytes_derived`].
#[doc(hidden)]
pub fn vec_znx_lsh_sub_derived<BE, Rg: Ring>(
    module: &Module<BE>,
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
    let res_size: usize = ZnxInfos::size(res);
    // The temporary takes a's degree: for a window it is the destination's
    // visible degree, for a dense degree-n operand it is n, and the add or sub
    // that follows reads it through its embedding slot.
    let (mut tmp, mut scratch) = ScratchArenaTakeVecZnx::take_vec_znx_scratch(scratch.borrow(), ZnxInfos::n(a), 1, res_size);
    BE::vec_znx_lsh(module, base2k, k, &mut tmp, 0, a, a_col, &mut scratch);
    BE::vec_znx_sub_assign(module, res, res_col, &tmp.to_backend_ref(), 0);
}

/// `res += a / 2^k`. Sized by [`vec_znx_rsh_tmp_bytes_derived`].
#[doc(hidden)]
pub fn vec_znx_rsh_add_derived<BE, Rg: Ring>(
    module: &Module<BE>,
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
    let res_size: usize = ZnxInfos::size(res);
    // The temporary takes a's degree: for a window it is the destination's
    // visible degree, for a dense degree-n operand it is n, and the add or sub
    // that follows reads it through its embedding slot.
    let (mut tmp, mut scratch) = ScratchArenaTakeVecZnx::take_vec_znx_scratch(scratch.borrow(), ZnxInfos::n(a), 1, res_size);
    BE::vec_znx_rsh(module, base2k, k, &mut tmp, 0, a, a_col, &mut scratch);
    BE::vec_znx_add_assign(module, res, res_col, &tmp.to_backend_ref(), 0);
}

/// `res -= a / 2^k`. Sized by [`vec_znx_rsh_tmp_bytes_derived`].
#[doc(hidden)]
pub fn vec_znx_rsh_sub_derived<BE, Rg: Ring>(
    module: &Module<BE>,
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
    let res_size: usize = ZnxInfos::size(res);
    // The temporary takes a's degree: for a window it is the destination's
    // visible degree, for a dense degree-n operand it is n, and the add or sub
    // that follows reads it through its embedding slot.
    let (mut tmp, mut scratch) = ScratchArenaTakeVecZnx::take_vec_znx_scratch(scratch.borrow(), ZnxInfos::n(a), 1, res_size);
    BE::vec_znx_rsh(module, base2k, k, &mut tmp, 0, a, a_col, &mut scratch);
    BE::vec_znx_sub_assign(module, res, res_col, &tmp.to_backend_ref(), 0);
}

/// `a *= 2^k`. Sized by [`vec_znx_lsh_tmp_bytes_derived`].
#[doc(hidden)]
pub fn vec_znx_lsh_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    k: usize,
    a: &mut VecZnxBackendMut<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    let size: usize = ZnxInfos::size(a);
    let (mut tmp, mut scratch) = ScratchArenaTakeVecZnx::take_vec_znx_scratch(scratch.borrow(), ZnxInfos::n(a), 1, size);
    BE::vec_znx_lsh(
        module,
        base2k,
        k,
        &mut tmp,
        0,
        &vec_znx_backend_ref_from_mut::<BE, Rg>(a),
        a_col,
        &mut scratch,
    );
    BE::vec_znx_copy(module, a, a_col, &tmp.to_backend_ref(), 0);
}

/// `a /= 2^k`. Sized by [`vec_znx_rsh_tmp_bytes_derived`].
#[doc(hidden)]
pub fn vec_znx_rsh_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    k: usize,
    a: &mut VecZnxBackendMut<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    let res_k: usize = ZnxInfos::size(a) * base2k;
    let offset: i64 = -shift_offset(k, res_k + RSH_DIGIT_BITS);
    BE::vec_znx_normalize_assign(module, base2k, res_k, offset, a, a_col, scratch);
}

/// `res = (X^p - 1) * a`: rotate, then subtract the unrotated value.
#[doc(hidden)]
pub fn vec_znx_mul_xp_minus_one_derived<BE>(
    module: &Module<BE>,
    p: i64,
    res: &mut VecZnxBackendMut<'_, BE>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE>,
    a_col: usize,
) where
    BE: HalVecZnxMonomialImpl,
{
    BE::vec_znx_rotate(module, p, res, res_col, a, a_col);
    BE::vec_znx_sub_assign(module, res, res_col, a, a_col);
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
    p: i64,
    res: &mut VecZnxBackendMut<'_, BE>,
    res_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxMonomialImpl,
{
    let size: usize = ZnxInfos::size(res);
    let (mut tmp, _) = ScratchArenaTakeVecZnx::take_vec_znx_scratch(scratch.borrow(), ZnxInfos::n(res), 1, size);
    vec_znx_mul_xp_minus_one_derived::<BE>(
        module,
        p,
        &mut tmp,
        0,
        &vec_znx_backend_ref_from_mut::<BE, Standard>(res),
        res_col,
    );
    BE::vec_znx_copy(module, res, res_col, &tmp.to_backend_ref(), 0);
}

/// Every column of `res`, in increasing order, filled by `vec_znx_fill_uniform_source`
/// on `source`: the draws of the per-column api op, column
/// by column.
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
    for col in 0..res.cols() {
        BE::vec_znx_fill_uniform_source(module, base2k, k, &mut res, col, source);
    }
}

/// `res[res_col][res_limb] += a[a_col]`: an `add_assign` on the one-limb
/// window of `res`, with the scalar seen as a one-limb `VecZnx`.
#[doc(hidden)]
pub fn vec_znx_add_scalar_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_col: usize,
    res_limb: usize,
    a: &ScalarZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxImpl<Rg>,
{
    let mut window = vec_znx_reborrow_backend_mut::<BE, Rg>(res).window_limbs(res_limb, 1, 1);
    BE::vec_znx_add_assign(
        module,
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
    res: &mut ScalarZnxBackendMut<'_, BE>,
    res_col: usize,
    a: &ScalarZnxBackendRef<'_, BE, ConjugateInvariant>,
    a_col: usize,
) where
    BE: HalScalarZnxCIImpl,
{
    BE::vec_znx_ci_embed(
        module,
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
            for col_out in 0..a_entry.cols() {
                BE::vec_znx_add_assign(module, &mut res_entry, col_out, &a_entry, col_out);
            }
        }
    }
}

/// `res[i,c][res_col] = a[i,c][a_col]`: `vec_znx_copy` on every (row, input column) entry the two share, `vec_znx_zero`
/// on the rows of `res` past `a`'s.
#[doc(hidden)]
pub fn mat_znx_copy_derived<BE, Rg: Ring>(
    module: &Module<BE>,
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
    for row in 0..res.rows() {
        for col_in in 0..res.cols_in() {
            let mut res_entry = mat_znx_at_backend_mut_from_mut::<BE, Rg>(res, row, col_in);
            if row < a.rows() {
                let a_entry = mat_znx_at_backend_ref_from_ref::<BE, Rg>(a, row, col_in);
                BE::vec_znx_copy(module, &mut res_entry, res_col, &a_entry, a_col);
            } else {
                BE::vec_znx_zero(module, &mut res_entry, res_col);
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
    for row in 0..res.rows() {
        for col_in in 0..res.cols_in() {
            let mut res_entry = mat_znx_at_backend_mut_from_mut::<BE, Rg>(res, row, col_in);
            if row < a.rows() {
                let a_entry = mat_znx_at_backend_ref_from_ref::<BE, Rg>(a, row, col_in);
                BE::vec_znx_normalize(
                    module,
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
                BE::vec_znx_zero(module, &mut res_entry, res_col);
            }
        }
    }
}

/// `a[i,c][a_col] = normalize(a[i,c][a_col])`: `vec_znx_normalize_assign` on every (row, input column) entry.
#[doc(hidden)]
pub fn mat_znx_normalize_assign_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    k: usize,
    a_offset: i64,
    a: &mut MatZnxBackendMut<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg>,
{
    for row in 0..a.rows() {
        for col_in in 0..a.cols_in() {
            let mut a_entry = mat_znx_at_backend_mut_from_mut::<BE, Rg>(a, row, col_in);
            BE::vec_znx_normalize_assign(module, base2k, k, a_offset, &mut a_entry, a_col, scratch);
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
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &VecZnxBackendRef<'_, BE, Rg>,
    b_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    BE::vec_znx_big_from_small(res, res_col, b, b_col);
    BE::vec_znx_big_add_assign(module, res, res_col, a, a_col);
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
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &VecZnxBigBackendRef<'_, BE, Rg>,
    b_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    BE::vec_znx_big_from_small(res, res_col, a, a_col);
    BE::vec_znx_big_sub_assign(module, res, res_col, b, b_col);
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
    res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &VecZnxBackendRef<'_, BE, Rg>,
    b_col: usize,
) where
    BE: HalVecZnxBigImpl<Rg>,
{
    BE::vec_znx_big_from_small(res, res_col, b, b_col);
    BE::vec_znx_big_sub_negate_assign(module, res, res_col, a, a_col);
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
        + BE::vec_znx_idft_apply_tmp_bytes(module).max(BE::vec_znx_big_normalize_tmp_bytes(module))
}

/// `res = normalize(idft(a) + addend)`, clobbering `a`. The inverse transform lands in the column of a witness
/// that takes the sum, which then holds it, and in scratch otherwise, where a witness that takes the carry has it
/// from the normalization.
#[doc(hidden)]
pub fn vec_znx_idft_normalize_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a_col: usize,
    a_base2k: usize,
    addend: Option<(&VecZnxBackendRef<'_, BE, Rg>, usize)>,
    witness: Option<RoundingWitness<'_, BE, Rg>>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    let a_size: usize = ZnxInfos::size(a);
    if let Some(witness) = &witness {
        assert_rounding_witness(witness, ZnxInfos::n(a), a_size);
    }
    let carry: Option<RoundingCarry<'_, BE, Rg>> = match witness {
        Some(RoundingWitness::Sum(mut sum, sum_col)) => {
            BE::vec_znx_idft_apply(
                module,
                &mut sum,
                sum_col,
                &vec_znx_dft_backend_ref_from_mut(a),
                a_col,
                &mut scratch.borrow(),
            );
            if let Some((add, add_col)) = addend {
                BE::vec_znx_big_add_small_assign(module, &mut sum, sum_col, add, add_col);
            }
            let sum_ref: VecZnxBigBackendRef<'_, BE, Rg> = vec_znx_big_backend_ref_from_mut(&sum);
            BE::vec_znx_big_normalize(
                module, res, res_base2k, res_k, res_offset, res_col, &sum_ref, a_base2k, sum_col, None, scratch,
            );
            return;
        }
        Some(RoundingWitness::Carry(carry)) => Some(carry),
        None => None,
    };
    let (mut big, mut scratch) = ScratchArenaTakeVecZnxBig::take_vec_znx_big_scratch(scratch.borrow(), ZnxInfos::n(a), 1, a_size);
    BE::vec_znx_idft_apply(module, &mut big, 0, &vec_znx_dft_backend_ref_from_mut(a), a_col, &mut scratch);
    if let Some((add, add_col)) = addend {
        BE::vec_znx_big_add_small_assign(module, &mut big, 0, add, add_col);
    }
    BE::vec_znx_big_normalize(
        module,
        res,
        res_base2k,
        res_k,
        res_offset,
        res_col,
        &big.to_backend_ref(),
        a_base2k,
        0,
        carry.map(RoundingWitness::Carry),
        &mut scratch,
    );
}

/// `res = normalize(a)` with what `witness` takes of its rounding, for a backend whose kernel writes none: the
/// carry from normalizations ([`vec_znx_big_normalize_carry_derived`]), and the sum, which is the source, from a
/// copy of it.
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
    assert_normalize_witness(&witness, ZnxInfos::n(a));
    match witness {
        RoundingWitness::Carry(carry) => vec_znx_big_normalize_carry_derived::<BE, Rg>(
            module, res, res_base2k, res_k, res_offset, res_col, carry, a, a_base2k, a_col, scratch,
        ),
        RoundingWitness::Sum(mut sum, sum_col) => {
            BE::vec_znx_big_normalize(
                module, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, None, scratch,
            );
            vec_znx_big_sum_witness_derived::<BE, Rg>(module, &mut sum, sum_col, a, a_col);
        }
    }
}

/// The sum `vec_znx_big_normalize` hands over: its source, on the limbs of the witness, zero past those of the
/// source.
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
    // The identity automorphism writes a column from another whole, zero past its limbs.
    BE::vec_znx_big_automorphism(module, 1, sum, sum_col, a, a_col);
}

/// Scratch for [`vec_znx_big_normalize_carry_derived`]: the sum made canonical with the quotient above its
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
    column(quotient_size + res_size)
        + column(remainder_size.max(1))
        + column(1)
        + BE::vec_znx_normalize_tmp_bytes(module).max(BE::vec_znx_big_normalize_tmp_bytes(module))
}

/// `res = normalize(a)` and the carry of its rounding, from normalizations: the quotient is the first limbs of
/// the same rounding with room above its output, of the limbs of the sum that weigh less than one, and the
/// remainder the normalization of the sum from the limb that holds `res_k` down, less its rounding there.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn vec_znx_big_normalize_carry_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    carry: RoundingCarry<'_, BE, Rg>,
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_base2k: usize,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg>,
{
    let n: usize = ZnxInfos::n(a);
    assert_rounding_carry("vec_znx_big_normalize", &carry, n);
    let RoundingCarry {
        quotient: (mut quotient, quotient_col),
        remainder,
    } = carry;
    let limbs: usize = ZnxInfos::size(&quotient);
    let dropped: usize = rounding_remainder_size(res_k, res_offset, ZnxInfos::size(a), a_base2k);
    let needed: usize = vec_znx_big_normalize_carry_tmp_bytes_derived::<BE, Rg>(
        module,
        ZnxInfos::size(res),
        limbs,
        if remainder.is_some() { dropped } else { 0 },
    );
    assert!(
        scratch.available() >= needed,
        "scratch.available() < vec_znx_big_normalize_carry_tmp_bytes"
    );

    BE::vec_znx_big_normalize(
        module,
        res,
        res_base2k,
        res_k,
        res_offset,
        res_col,
        a,
        a_base2k,
        a_col,
        None,
        &mut scratch.borrow(),
    );

    // The same rounding with the limbs of the quotient above its output, of the limbs of the sum that weigh less
    // than one: a limb above them weighs an integer, which the output drops and the quotient leaves out.
    let head: usize = res_base2k * limbs;
    let integer: usize = res_offset.div_euclid(a_base2k as i64).clamp(0, ZnxInfos::size(a) as i64) as usize;
    let (mut whole, mut scratch_1) = scratch
        .borrow()
        .take_vec_znx_scratch::<Rg>(n, 1, limbs + res_k.div_ceil(res_base2k));
    if integer == ZnxInfos::size(a) {
        BE::vec_znx_zero(module, &mut quotient, quotient_col);
    } else {
        BE::vec_znx_big_normalize(
            module,
            &mut whole.to_backend_mut(),
            res_base2k,
            head + res_k,
            res_offset - (integer * a_base2k) as i64 - head as i64,
            0,
            &a.to_backend_ref().window_limbs(integer, 1, ZnxInfos::size(a) - integer),
            a_base2k,
            a_col,
            None,
            &mut scratch_1.borrow(),
        );
        BE::vec_znx_copy(
            module,
            &mut quotient,
            quotient_col,
            &whole.to_backend_ref().window_limbs(0, 1, limbs),
            0,
        );
    }

    let Some((mut remainder, remainder_col)) = remainder else {
        return;
    };
    if dropped == 0 {
        BE::vec_znx_zero(module, &mut remainder, remainder_col);
        return;
    }
    // The sum from the limb that holds `res_k` down, which its limbs hold exactly, less its rounding at `res_k`,
    // which that limb holds: what is left is the error, made canonical. The sum is the one the quotient is of,
    // the limbs that weigh less than one, which a rounding that drops a bit has.
    let below_one = a.to_backend_ref().window_limbs(integer, 1, ZnxInfos::size(a) - integer);
    let kept: usize = res_k.div_ceil(a_base2k);
    let lift: i64 = res_offset - (integer * a_base2k) as i64 + (a_base2k * kept) as i64 - a_base2k as i64;
    let (mut below, mut scratch_2) = scratch_1.take_vec_znx_scratch::<Rg>(n, 1, dropped);
    BE::vec_znx_big_normalize(
        module,
        &mut below.to_backend_mut(),
        a_base2k,
        a_base2k * dropped,
        lift,
        0,
        &below_one,
        a_base2k,
        a_col,
        None,
        &mut scratch_2.borrow(),
    );
    let (mut rounded, mut scratch_3) = scratch_2.take_vec_znx_scratch::<Rg>(n, 1, 1);
    BE::vec_znx_big_normalize(
        module,
        &mut rounded.to_backend_mut(),
        a_base2k,
        a_base2k - (kept * a_base2k - res_k),
        lift,
        0,
        &below_one,
        a_base2k,
        a_col,
        None,
        &mut scratch_3.borrow(),
    );
    BE::vec_znx_sub_assign(module, &mut below.to_backend_mut(), 0, &rounded.to_backend_ref(), 0);
    BE::vec_znx_normalize_assign(
        module,
        a_base2k,
        a_base2k * dropped,
        0,
        &mut below.to_backend_mut(),
        0,
        &mut scratch_3.borrow(),
    );
    BE::vec_znx_copy(module, &mut remainder, remainder_col, &below.to_backend_ref(), 0);
}

/// `res = tau_p(a)`: build the plan for `p`, apply it, drop it.
#[doc(hidden)]
pub fn vec_znx_dft_automorphism_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    p: i64,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    a_col: usize,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    let plan = BE::vec_znx_dft_automorphism_plan(module, res.n(), p);
    BE::vec_znx_dft_automorphism_with_plan(module, &plan, res, res_col, a, a_col);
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
    plan: &BE::AutomorphismPlan,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    a_col: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalVecZnxDftImpl<Rg>,
{
    let size: usize = ZnxInfos::size(res).min(ZnxInfos::size(a));
    let (mut tmp, _) = ScratchArenaTakeVecZnxDft::take_vec_znx_dft_scratch(scratch.borrow(), ZnxInfos::n(res), 1, size);
    BE::vec_znx_dft_automorphism_with_plan(module, plan, &mut tmp, 0, a, a_col);
    BE::vec_znx_dft_add_assign(module, res, res_col, &tmp.to_backend_ref(), 0);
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
    let b_size: usize = ZnxInfos::size(b);
    let (mut b_dft, _) = ScratchArenaTakeVecZnxDft::take_vec_znx_dft_scratch(scratch.borrow(), ZnxInfos::n(res), 1, b_size);
    BE::vec_znx_dft_apply(module, 1, 0, &mut b_dft, 0, b, b_col);
    BE::svp_apply_dft_to_dft(module, res, res_col, a, a_col, &b_dft.to_backend_ref(), 0);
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
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &CnvPVecLBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &CnvPVecRBackendRef<'_, BE, Rg>,
    b_col: usize,
    b_galois: i64,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalCnvImpl<Rg>,
{
    let res_size: usize = ZnxInfos::size(res);
    let (mut tmp, mut scratch) =
        ScratchArenaTakeVecZnxDft::take_vec_znx_dft_scratch(scratch.borrow(), ZnxInfos::n(res), 1, res_size);
    BE::cnv_apply_dft(module, cnv_offset, &mut tmp, 0, a, a_col, b, b_col, b_galois, &mut scratch);
    BE::vec_znx_dft_add_assign(module, res, res_col, &tmp.to_backend_ref(), 0);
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
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    terms: &[CnvDftAccTerm<'_, BE, Rg>],
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: HalCnvImpl<Rg>,
{
    if terms.is_empty() {
        BE::vec_znx_dft_zero(module, res, res_col);
        return;
    }
    check_cnv_dft_terms::<BE, Rg>(ZnxInfos::n(res), terms);
    for (idx, term) in terms.iter().enumerate() {
        if idx == 0 {
            BE::cnv_apply_dft(
                module,
                cnv_offset,
                res,
                res_col,
                &term.a,
                term.a_col,
                &term.b,
                term.b_col,
                term.b_galois,
                scratch,
            );
        } else {
            BE::cnv_apply_dft_add(
                module,
                cnv_offset,
                res,
                res_col,
                &term.a,
                term.a_col,
                &term.b,
                term.b_col,
                term.b_galois,
                scratch,
            );
        }
    }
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
    let res_size: usize = ZnxInfos::size(res);
    let (mut tmp, mut scratch) =
        ScratchArenaTakeVecZnxBig::take_vec_znx_big_scratch(scratch.borrow(), ZnxInfos::n(res), 1, res_size);
    BE::cnv_by_const_apply(module, cnv_offset, &mut tmp, 0, a, a_col, b, b_col, &mut scratch);
    BE::vec_znx_big_add_assign(module, res, res_col, &tmp.to_backend_ref(), 0);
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
    BE::cnv_apply_dft(module, cnv_offset, res, res_col, a, i, b, i, 1, scratch);
    if i == j {
        return;
    }
    BE::cnv_apply_dft_add(module, cnv_offset, res, res_col, a, i, b, j, 1, scratch);
    BE::cnv_apply_dft_add(module, cnv_offset, res, res_col, a, j, b, i, 1, scratch);
    BE::cnv_apply_dft_add(module, cnv_offset, res, res_col, a, j, b, j, 1, scratch);
}
