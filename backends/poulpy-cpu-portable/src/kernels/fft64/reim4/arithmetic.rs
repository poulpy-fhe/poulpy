// ----------------------------------------------------------------------
// DISCLAIMER
//
// This module contains code that has been directly ported from the
// spqlios-arithmetic library
// (https://github.com/tfhe/spqlios-arithmetic), which is licensed
// under the Apache License, Version 2.0.
//
// The porting process from C to Rust was done with minimal changes
// in order to preserve the semantics and performance characteristics
// of the original implementation.
//
// Both Poulpy and spqlios-arithmetic are distributed under the terms
// of the Apache License, Version 2.0. See the LICENSE file for details.
//
// ----------------------------------------------------------------------

use crate::kernels::galois::RightRead;

#[inline(always)]
pub fn reim4_extract_1blk_from_reim_contiguous_portable(m: usize, rows: usize, blk: usize, dst: &mut [f64], src: &[f64]) {
    assert!(blk < (m >> 2));
    assert!(dst.len() >= 2 * rows * 4);

    let offset: usize = blk << 2;

    // src = 4-values chunks spaced by m, dst = sequential 4-values chunks
    let src_rows = src.chunks_exact(m).take(2 * rows);
    let dst_chunks = dst.chunks_exact_mut(4).take(2 * rows);

    for (dst_chunk, src_row) in dst_chunks.zip(src_rows) {
        dst_chunk.copy_from_slice(&src_row[offset..offset + 4]);
    }
}

#[inline(always)]
pub fn reim4_save_1blk_to_reim_contiguous_portable(m: usize, rows: usize, blk: usize, dst: &mut [f64], src: &[f64]) {
    assert!(blk < (m >> 2));
    assert!(src.len() >= 2 * rows * 4);

    let offset: usize = blk << 2;

    // dst = 4-values chunks spaced by m, src = sequential 4-values chunks
    let dst_rows = dst.chunks_exact_mut(m).take(2 * rows);
    let src_chunks = src.chunks_exact(4).take(2 * rows);

    for (dst_row, src_chunk) in dst_rows.zip(src_chunks) {
        dst_row[offset..offset + 4].copy_from_slice(src_chunk);
    }
}

#[inline(always)]
pub fn reim4_save_1blk_to_reim_portable<const OVERWRITE: bool>(m: usize, blk: usize, dst: &mut [f64], src: &[f64]) {
    let mut offset: usize = blk << 2;

    assert!(blk < (m >> 2));
    assert!(dst.len() >= offset + m + 4);
    assert!(src.len() >= 8);

    let dst_off = &mut dst[offset..offset + 4];

    if OVERWRITE {
        dst_off.copy_from_slice(&src[0..4]);
    } else {
        dst_off[0] += src[0];
        dst_off[1] += src[1];
        dst_off[2] += src[2];
        dst_off[3] += src[3];
    }

    offset += m;

    let dst_off = &mut dst[offset..offset + 4];
    if OVERWRITE {
        dst_off.copy_from_slice(&src[4..8]);
    } else {
        dst_off[0] += src[4];
        dst_off[1] += src[5];
        dst_off[2] += src[6];
        dst_off[3] += src[7];
    }
}

#[inline(always)]
pub fn reim4_save_2blk_to_reim_portable<const OVERWRITE: bool>(m: usize, blk: usize, dst: &mut [f64], src: &[f64]) {
    let mut offset: usize = blk << 2;

    assert!(blk < (m >> 2));
    assert!(dst.len() >= offset + 3 * m + 4);
    assert!(src.len() >= 16);

    let dst_off: &mut [f64] = &mut dst[offset..offset + 4];
    if OVERWRITE {
        dst_off.copy_from_slice(&src[0..4]);
    } else {
        dst_off[0] += src[0];
        dst_off[1] += src[1];
        dst_off[2] += src[2];
        dst_off[3] += src[3];
    }

    offset += m;
    let dst_off: &mut [f64] = &mut dst[offset..offset + 4];
    if OVERWRITE {
        dst_off.copy_from_slice(&src[4..8]);
    } else {
        dst_off[0] += src[4];
        dst_off[1] += src[5];
        dst_off[2] += src[6];
        dst_off[3] += src[7];
    }

    offset += m;

    let dst_off: &mut [f64] = &mut dst[offset..offset + 4];
    if OVERWRITE {
        dst_off.copy_from_slice(&src[8..12]);
    } else {
        dst_off[0] += src[8];
        dst_off[1] += src[9];
        dst_off[2] += src[10];
        dst_off[3] += src[11];
    }

    offset += m;
    let dst_off: &mut [f64] = &mut dst[offset..offset + 4];
    if OVERWRITE {
        dst_off.copy_from_slice(&src[12..16]);
    } else {
        dst_off[0] += src[12];
        dst_off[1] += src[13];
        dst_off[2] += src[14];
        dst_off[3] += src[15];
    }
}

#[inline(always)]
pub fn reim4_vec_mat1col_product_portable(
    nrows: usize,
    dst: &mut [f64], // 8 doubles: [re1(4), im1(4)]
    u: &[f64],       // nrows * 8 doubles: [ur(4) | ui(4)] per row
    v: &[f64],       // nrows * 8 doubles: [ar(4) | ai(4)] per row
) {
    assert!(dst.len() >= 8, "dst must have at least 8 doubles");
    assert!(nrows <= u.len() / 8, "u must be at least nrows * 8 doubles");
    assert!(nrows <= v.len() / 8, "v must be at least nrows * 8 doubles");

    let u_rows = &u.as_chunks::<8>().0[..nrows];
    let v_rows = &v.as_chunks::<8>().0[..nrows];

    let mut acc: [f64; 8] = [0f64; 8];
    for (u_row, v_row) in u_rows.iter().zip(v_rows) {
        reim4_add_mul_portable(&mut acc, u_row, v_row);
    }
    dst[0..8].copy_from_slice(&acc);
}

#[inline(always)]
pub fn reim4_vec_mat2cols_product_portable(
    nrows: usize,
    dst: &mut [f64], // 16 doubles: [re1(4), im1(4), re2(4), im2(4)]
    u: &[f64],       // nrows * 8 doubles: [ur(4) | ui(4)] per row
    v: &[f64],       // nrows * 16 doubles: [ar(4) | ai(4) | br(4) | bi(4)] per row
) {
    assert_eq!(dst.len(), 16, "dst must have 16 doubles");
    assert!(nrows <= u.len() / 8, "u must be at least nrows * 8 doubles");
    assert!(nrows <= v.len() / 16, "v must be at least nrows * 16 doubles");

    let u_rows = &u.as_chunks::<8>().0[..nrows];
    let v_rows = &v.as_chunks::<8>().0.as_chunks::<2>().0[..nrows];

    // zero accumulators
    let mut acc_0: [f64; 8] = [0f64; 8];
    let mut acc_1: [f64; 8] = [0f64; 8];
    for (u_row, [v0, v1]) in u_rows.iter().zip(v_rows) {
        reim4_add_mul_portable(&mut acc_0, u_row, v0);
        reim4_add_mul_portable(&mut acc_1, u_row, v1);
    }
    dst[0..8].copy_from_slice(&acc_0);
    dst[8..16].copy_from_slice(&acc_1);
}

#[inline(always)]
pub fn reim4_vec_mat2cols_2ndcol_product_portable(
    nrows: usize,
    dst: &mut [f64], // 8 doubles: [re1(4), im1(4), re2(4), im2(4)]
    u: &[f64],       // nrows * 8 doubles: [ur(4) | ui(4)] per row
    v: &[f64],       // nrows * 16 doubles: [x | x | br(4) | bi(4)] per row
) {
    assert!(dst.len() >= 8, "dst must have at least 8 doubles but is {}", dst.len());
    assert!(
        nrows <= u.len() / 8,
        "u must be at least nrows={} * 8 doubles but is {}",
        nrows,
        u.len()
    );
    assert!(
        nrows <= v.len() / 16,
        "v must be at least nrows={} * 16 doubles but is {}",
        nrows,
        v.len()
    );

    let u_rows = &u.as_chunks::<8>().0[..nrows];
    let v_rows = &v.as_chunks::<8>().0.as_chunks::<2>().0[..nrows];

    // zero accumulators
    let mut acc: [f64; 8] = [0f64; 8];
    for (u_row, [_, v1]) in u_rows.iter().zip(v_rows) {
        reim4_add_mul_portable(&mut acc, u_row, v1);
    }
    dst[0..8].copy_from_slice(&acc);
}

#[inline(always)]
pub fn reim4_add_mul_portable(dst: &mut [f64; 8], a: &[f64; 8], b: &[f64; 8]) {
    for k in 0..4 {
        let ar: f64 = a[k];
        let br: f64 = b[k];
        let ai: f64 = a[k + 4];
        let bi: f64 = b[k + 4];
        dst[k] += ar * br - ai * bi;
        dst[k + 4] += ar * bi + ai * br;
    }
}

#[inline(always)]
pub fn reim4_real_add_mul_portable(dst: &mut [f64; 8], a: &[f64; 8], b: &[f64; 8]) {
    for k in 0..8 {
        dst[k] += a[k] * b[k];
    }
}

#[inline(always)]
pub fn reim4_real_vec_mat1col_product_portable(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
    let u_rows = &u.as_chunks::<8>().0[..nrows];
    let v_rows = &v.as_chunks::<8>().0[..nrows];
    let mut acc = [0.0; 8];
    for (u_row, v_row) in u_rows.iter().zip(v_rows) {
        reim4_real_add_mul_portable(&mut acc, u_row, v_row);
    }
    dst[..8].copy_from_slice(&acc);
}

#[inline(always)]
pub fn reim4_real_vec_mat2cols_product_portable(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
    let u_rows = &u.as_chunks::<8>().0[..nrows];
    let v_rows = &v.as_chunks::<8>().0.as_chunks::<2>().0[..nrows];
    let mut acc0 = [0.0; 8];
    let mut acc1 = [0.0; 8];
    for (u_row, [v0, v1]) in u_rows.iter().zip(v_rows) {
        reim4_real_add_mul_portable(&mut acc0, u_row, v0);
        reim4_real_add_mul_portable(&mut acc1, u_row, v1);
    }
    dst[..8].copy_from_slice(&acc0);
    dst[8..16].copy_from_slice(&acc1);
}

#[inline(always)]
pub fn reim4_real_vec_mat2cols_2ndcol_product_portable(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
    let u_rows = &u.as_chunks::<8>().0[..nrows];
    let v_rows = &v.as_chunks::<8>().0.as_chunks::<2>().0[..nrows];
    let mut acc = [0.0; 8];
    for (u_row, [_, v1]) in u_rows.iter().zip(v_rows) {
        reim4_real_add_mul_portable(&mut acc, u_row, v1);
    }
    dst[..8].copy_from_slice(&acc);
}

#[inline(always)]
fn reim4_convolution_1coeff_with<B>(
    k: usize,
    dst: &mut [f64; 8],
    a: &[[f64; 8]],
    b: &[B],
    mut mac: impl FnMut(&mut [f64; 8], &[f64; 8], &B),
) {
    let mut acc = [0.0; 8];
    if !a.is_empty() && !b.is_empty() && k < a.len() + b.len() - 1 {
        let j_min = (k + 1).saturating_sub(a.len());
        let j_max = (k + 1).min(b.len());
        for j in j_min..j_max {
            mac(&mut acc, &a[k - j], &b[j]);
        }
    }
    *dst = acc;
}

#[inline(always)]
fn reim4_convolution_2coeffs_with<B>(
    k: usize,
    dst: &mut [f64; 16],
    a: &[[f64; 8]],
    b: &[B],
    mut mac: impl FnMut(&mut [f64; 8], &[f64; 8], &B),
) {
    let mut acc0 = [0.0; 8];
    let mut acc1 = [0.0; 8];
    if !a.is_empty() && !b.is_empty() && k < a.len() + b.len() - 1 {
        let j0_min = (k + 1).saturating_sub(a.len());
        let j0_max = (k + 1).min(b.len());
        let j1_min = (k + 2).saturating_sub(a.len());
        let j1_max = (k + 2).min(b.len());
        if j0_min < j1_min {
            mac(&mut acc0, &a[a.len() - 1], &b[j0_min]);
        }
        for j in j1_min..j0_max {
            let bj = &b[j];
            mac(&mut acc0, &a[k - j], bj);
            mac(&mut acc1, &a[k + 1 - j], bj);
        }
        if j0_max < j1_max {
            mac(&mut acc1, &a[0], &b[j0_max]);
        }
    }
    dst[..8].copy_from_slice(&acc0);
    dst[8..16].copy_from_slice(&acc1);
}

#[inline(always)]
pub fn reim4_real_convolution_1coeff_portable(k: usize, dst: &mut [f64; 8], a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
    let a = &a.as_chunks::<8>().0[..a_size];
    let b = &b.as_chunks::<8>().0[..b_size];
    reim4_convolution_1coeff_with(k, dst, a, b, reim4_real_add_mul_portable);
}

#[inline(always)]
pub fn reim4_real_convolution_2coeffs_portable(
    k: usize,
    dst: &mut [f64; 16],
    a: &[f64],
    a_size: usize,
    b: &[f64],
    b_size: usize,
) {
    let a = &a.as_chunks::<8>().0[..a_size];
    let b = &b.as_chunks::<8>().0[..b_size];
    reim4_convolution_2coeffs_with(k, dst, a, b, reim4_real_add_mul_portable);
}

#[inline(always)]
pub fn reim4_convolution_1coeff_portable(k: usize, dst: &mut [f64; 8], a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
    let a = &a.as_chunks::<8>().0[..a_size];
    let b = &b.as_chunks::<8>().0[..b_size];
    reim4_convolution_1coeff_with(k, dst, a, b, reim4_add_mul_portable);
}

#[inline(always)]
pub fn reim4_convolution_2coeffs_portable(k: usize, dst: &mut [f64; 16], a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
    let a = &a.as_chunks::<8>().0[..a_size];
    let b = &b.as_chunks::<8>().0[..b_size];
    reim4_convolution_2coeffs_with(k, dst, a, b, reim4_add_mul_portable);
}

#[inline(always)]
pub fn reim4_add_mul_b_real_const_portable(dst: &mut [f64; 8], a: &[f64; 8], b: f64) {
    for k in 0..4 {
        let ar: f64 = a[k];
        let ai: f64 = a[k + 4];
        dst[k] += ar * b;
        dst[k + 4] += ai * b;
    }
}

#[inline(always)]
pub fn reim4_convolution_by_real_const_1coeff_portable(k: usize, dst: &mut [f64; 8], a: &[f64], a_size: usize, b: &[f64]) {
    let a = &a.as_chunks::<8>().0[..a_size];
    reim4_convolution_1coeff_with(k, dst, a, b, |acc, a_blk, &b_val| {
        reim4_add_mul_b_real_const_portable(acc, a_blk, b_val);
    });
}

#[inline(always)]
pub fn reim4_convolution_by_real_const_2coeffs_portable(k: usize, dst: &mut [f64; 16], a: &[f64], a_size: usize, b: &[f64]) {
    let a = &a.as_chunks::<8>().0[..a_size];
    reim4_convolution_2coeffs_with(k, dst, a, b, |acc, a_blk, &b_val| {
        reim4_add_mul_b_real_const_portable(acc, a_blk, b_val);
    });
}

/// Rows `0..size` of destination block `blk`, read from `src` through `read`: lane `l` holds slot `4 blk + l`,
/// re at `l` and im at `4 + l`, conjugated when `read` conjugates.
pub fn reim4_gather_block_portable(dst: &mut [f64], src: &[f64], size: usize, blk: usize, read: RightRead) {
    let sign = if read.conj() { -1.0 } else { 1.0 };
    for lane in 0..4 {
        let slot = read.source(4 * blk + lane);
        let base = (slot >> 2) * size * 8 + (slot & 3);
        for r in 0..size {
            dst[8 * r + lane] = src[base + 8 * r];
            dst[8 * r + 4 + lane] = sign * src[base + 8 * r + 4];
        }
    }
}

/// [`reim4_gather_block_portable`] of `src0` plus the same rows of `src1`: the pairwise operand sum of two
/// columns of one operand, read without a Galois element.
pub fn reim4_gather_block_sum_portable(dst: &mut [f64], src0: &[f64], src1: &[f64], size: usize, blk: usize, read: RightRead) {
    debug_assert!(!read.conj());
    for lane in 0..4 {
        let slot = read.source(4 * blk + lane);
        let base = (slot >> 2) * size * 8 + (slot & 3);
        for r in 0..size {
            dst[8 * r + lane] = src0[base + 8 * r] + src1[base + 8 * r];
            dst[8 * r + 4 + lane] = src0[base + 8 * r + 4] + src1[base + 8 * r + 4];
        }
    }
}

/// [`reim4_gather_block_portable`] on real slots: lane `l` holds slot `4 blk + l`, lane `4 + l` slot
/// `m + 4 blk + l`, each read from the half of `src` its source slot lies in.
pub fn reim4_real_gather_block_portable(dst: &mut [f64], src: &[f64], size: usize, blk: usize, m: usize, read: RightRead) {
    let m_b = m >> read.log_gap();
    let log_m_b = m_b.trailing_zeros();
    for half in 0..2 {
        for lane in 0..4 {
            let slot = read.source(half * m + 4 * blk + lane);
            let (h, q) = (slot >> log_m_b, slot & (m_b - 1));
            let base = (q >> 2) * size * 8 + 4 * h + (q & 3);
            for r in 0..size {
                dst[8 * r + 4 * half + lane] = src[base + 8 * r];
            }
        }
    }
}

/// [`reim4_real_gather_block_portable`] of `src0` plus the same rows of `src1`.
pub fn reim4_real_gather_block_sum_portable(
    dst: &mut [f64],
    src0: &[f64],
    src1: &[f64],
    size: usize,
    blk: usize,
    m: usize,
    read: RightRead,
) {
    debug_assert!(!read.conj());
    let m_b = m >> read.log_gap();
    let log_m_b = m_b.trailing_zeros();
    for half in 0..2 {
        for lane in 0..4 {
            let slot = read.source(half * m + 4 * blk + lane);
            let (h, q) = (slot >> log_m_b, slot & (m_b - 1));
            let base = (q >> 2) * size * 8 + 4 * h + (q & 3);
            for r in 0..size {
                dst[8 * r + 4 * half + lane] = src0[base + 8 * r] + src1[base + 8 * r];
            }
        }
    }
}
