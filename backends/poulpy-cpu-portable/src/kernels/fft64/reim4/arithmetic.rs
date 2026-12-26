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

use crate::kernels::fft64::reim::as_arr;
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
    assert!(u.len() >= nrows * 8, "u must be at least nrows * 8 doubles");
    assert!(v.len() >= nrows * 8, "v must be at least nrows * 8 doubles");

    let (u_rows, _) = u[..nrows * 8].as_chunks::<8>();
    let (v_rows, _) = v[..nrows * 8].as_chunks::<8>();

    let mut acc: [f64; 8] = [0f64; 8];
    for (u_row, v_row) in u_rows.iter().zip(v_rows.iter()) {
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
    assert!(u.len() >= nrows * 8, "u must be at least nrows * 8 doubles");
    assert!(v.len() >= nrows * 16, "v must be at least nrows * 16 doubles");

    let (u_rows, _) = u[..nrows * 8].as_chunks::<8>();
    let (v_rows, _) = v[..nrows * 16].as_chunks::<16>();

    // zero accumulators
    let mut acc_0: [f64; 8] = [0f64; 8];
    let mut acc_1: [f64; 8] = [0f64; 8];
    for (u_row, v_row) in u_rows.iter().zip(v_rows.iter()) {
        let (v0, v1) = v_row.split_at(8);
        reim4_add_mul_portable(&mut acc_0, u_row, as_arr(v0));
        reim4_add_mul_portable(&mut acc_1, u_row, as_arr(v1));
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
    assert!(dst.len() >= 8, "dst must be at least 8 doubles but is {}", dst.len());
    assert!(
        u.len() >= nrows * 8,
        "u must be at least nrows={} * 8 doubles but is {}",
        nrows,
        u.len()
    );
    assert!(
        v.len() >= nrows * 16,
        "v must be at least nrows={} * 16 doubles but is {}",
        nrows,
        v.len()
    );

    let (u_rows, _) = u[..nrows * 8].as_chunks::<8>();
    let (v_rows, _) = v[..nrows * 16].as_chunks::<16>();

    // zero accumulators
    let mut acc: [f64; 8] = [0f64; 8];
    for (u_row, v_row) in u_rows.iter().zip(v_rows.iter()) {
        reim4_add_mul_portable(&mut acc, u_row, as_arr(&v_row[8..]));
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
    let (u_rows, _) = u[..nrows * 8].as_chunks::<8>();
    let (v_rows, _) = v[..nrows * 8].as_chunks::<8>();
    let mut acc = [0.0; 8];
    for (u_row, v_row) in u_rows.iter().zip(v_rows.iter()) {
        reim4_real_add_mul_portable(&mut acc, u_row, v_row);
    }
    dst[..8].copy_from_slice(&acc);
}

#[inline(always)]
pub fn reim4_real_vec_mat2cols_product_portable(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
    let (u_rows, _) = u[..nrows * 8].as_chunks::<8>();
    let (v_rows, _) = v[..nrows * 16].as_chunks::<16>();
    let mut acc0 = [0.0; 8];
    let mut acc1 = [0.0; 8];
    for (u_row, v_row) in u_rows.iter().zip(v_rows.iter()) {
        let (v0, v1) = v_row.split_at(8);
        reim4_real_add_mul_portable(&mut acc0, u_row, as_arr(v0));
        reim4_real_add_mul_portable(&mut acc1, u_row, as_arr(v1));
    }
    dst[..8].copy_from_slice(&acc0);
    dst[8..16].copy_from_slice(&acc1);
}

#[inline(always)]
pub fn reim4_real_vec_mat2cols_2ndcol_product_portable(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
    let (u_rows, _) = u[..nrows * 8].as_chunks::<8>();
    let (v_rows, _) = v[..nrows * 16].as_chunks::<16>();
    let mut acc = [0.0; 8];
    for (u_row, v_row) in u_rows.iter().zip(v_rows.iter()) {
        reim4_real_add_mul_portable(&mut acc, u_row, as_arr(&v_row[8..]));
    }
    dst[..8].copy_from_slice(&acc);
}

#[inline(always)]
pub fn reim4_real_convolution_1coeff_portable(k: usize, dst: &mut [f64; 8], a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
    if a_size == 0 || b_size == 0 || k >= a_size + b_size {
        *dst = [0.0; 8];
        return;
    }
    let j_min = (k + 1).saturating_sub(a_size);
    let j_max = (k + 1).min(b_size);
    let mut acc = [0.0; 8];
    if j_min < j_max {
        let a_lo = (k + 1 - j_max) * 8;
        let a_hi = (k + 1 - j_min) * 8;
        let (a_chunks, _) = a[a_lo..a_hi].as_chunks::<8>();
        let (b_chunks, _) = b[j_min * 8..j_max * 8].as_chunks::<8>();
        for (a_blk, b_blk) in a_chunks.iter().rev().zip(b_chunks.iter()) {
            reim4_real_add_mul_portable(&mut acc, a_blk, b_blk);
        }
    }
    *dst = acc;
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
    let k0 = k;
    let k1 = k + 1;
    let bound = a_size + b_size;
    if a_size == 0 || b_size == 0 || k0 >= bound {
        *dst = [0.0; 16];
        return;
    }

    let j0_min = (k0 + 1).saturating_sub(a_size);
    let j0_max = (k0 + 1).min(b_size);
    let mut acc0 = [0.0; 8];
    let mut acc1 = [0.0; 8];

    if k1 >= bound {
        if j0_min < j0_max {
            let (a0, _) = a[(k0 + 1 - j0_max) * 8..(k0 + 1 - j0_min) * 8].as_chunks::<8>();
            let (bs, _) = b[j0_min * 8..j0_max * 8].as_chunks::<8>();
            for (a_blk, b_blk) in a0.iter().rev().zip(bs.iter()) {
                reim4_real_add_mul_portable(&mut acc0, a_blk, b_blk);
            }
        }
    } else {
        let j1_min = (k1 + 1).saturating_sub(a_size);
        let j1_max = (k1 + 1).min(b_size);

        if j1_min < j0_max {
            // Region 1: k0 only, j in [j0_min, j1_min)
            if j0_min < j1_min {
                let (a0, _) = a[(k0 + 1 - j1_min) * 8..(k0 + 1 - j0_min) * 8].as_chunks::<8>();
                let (bs, _) = b[j0_min * 8..j1_min * 8].as_chunks::<8>();
                for (a_blk, b_blk) in a0.iter().rev().zip(bs.iter()) {
                    reim4_real_add_mul_portable(&mut acc0, a_blk, b_blk);
                }
            }
            // Region 2: overlap, j in [j1_min, j0_max) — share b load across k0 and k1
            let (a0, _) = a[(k0 + 1 - j0_max) * 8..(k0 + 1 - j1_min) * 8].as_chunks::<8>();
            let (a1, _) = a[(k1 + 1 - j0_max) * 8..(k1 + 1 - j1_min) * 8].as_chunks::<8>();
            let (bs, _) = b[j1_min * 8..j0_max * 8].as_chunks::<8>();
            for ((a0_blk, a1_blk), b_blk) in a0.iter().rev().zip(a1.iter().rev()).zip(bs.iter()) {
                reim4_real_add_mul_portable(&mut acc0, a0_blk, b_blk);
                reim4_real_add_mul_portable(&mut acc1, a1_blk, b_blk);
            }
            // Region 3: k1 only, j in [j0_max, j1_max)
            if j0_max < j1_max {
                let (a1, _) = a[(k1 + 1 - j1_max) * 8..(k1 + 1 - j0_max) * 8].as_chunks::<8>();
                let (bs, _) = b[j0_max * 8..j1_max * 8].as_chunks::<8>();
                for (a_blk, b_blk) in a1.iter().rev().zip(bs.iter()) {
                    reim4_real_add_mul_portable(&mut acc1, a_blk, b_blk);
                }
            }
        } else {
            if j0_min < j0_max {
                let (a0, _) = a[(k0 + 1 - j0_max) * 8..(k0 + 1 - j0_min) * 8].as_chunks::<8>();
                let (bs, _) = b[j0_min * 8..j0_max * 8].as_chunks::<8>();
                for (a_blk, b_blk) in a0.iter().rev().zip(bs.iter()) {
                    reim4_real_add_mul_portable(&mut acc0, a_blk, b_blk);
                }
            }
            if j1_min < j1_max {
                let (a1, _) = a[(k1 + 1 - j1_max) * 8..(k1 + 1 - j1_min) * 8].as_chunks::<8>();
                let (bs, _) = b[j1_min * 8..j1_max * 8].as_chunks::<8>();
                for (a_blk, b_blk) in a1.iter().rev().zip(bs.iter()) {
                    reim4_real_add_mul_portable(&mut acc1, a_blk, b_blk);
                }
            }
        }
    }

    dst[..8].copy_from_slice(&acc0);
    dst[8..16].copy_from_slice(&acc1);
}

#[inline(always)]
pub fn reim4_convolution_1coeff_portable(k: usize, dst: &mut [f64; 8], a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
    if a_size == 0 || b_size == 0 || k >= a_size + b_size {
        *dst = [0.0; 8];
        return;
    }
    let j_min: usize = (k + 1).saturating_sub(a_size);
    let j_max: usize = (k + 1).min(b_size);

    let mut acc = [0.0; 8];
    if j_min < j_max {
        let (a_chunks, _) = a[(k + 1 - j_max) * 8..(k + 1 - j_min) * 8].as_chunks::<8>();
        let (b_chunks, _) = b[j_min * 8..j_max * 8].as_chunks::<8>();
        for (a_blk, b_blk) in a_chunks.iter().rev().zip(b_chunks.iter()) {
            reim4_add_mul_portable(&mut acc, a_blk, b_blk);
        }
    }
    *dst = acc;
}

#[inline(always)]
pub fn reim4_convolution_2coeffs_portable(k: usize, dst: &mut [f64; 16], a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
    let k0 = k;
    let k1 = k + 1;
    let bound = a_size + b_size;
    if a_size == 0 || b_size == 0 || k0 >= bound {
        *dst = [0.0; 16];
        return;
    }

    let j0_min: usize = (k0 + 1).saturating_sub(a_size);
    let j0_max: usize = (k0 + 1).min(b_size);
    let mut acc0 = [0.0; 8];
    let mut acc1 = [0.0; 8];

    if k1 >= bound {
        if j0_min < j0_max {
            let (a0, _) = a[(k0 + 1 - j0_max) * 8..(k0 + 1 - j0_min) * 8].as_chunks::<8>();
            let (bs, _) = b[j0_min * 8..j0_max * 8].as_chunks::<8>();
            for (a_blk, b_blk) in a0.iter().rev().zip(bs.iter()) {
                reim4_add_mul_portable(&mut acc0, a_blk, b_blk);
            }
        }
    } else {
        let j1_min: usize = (k1 + 1).saturating_sub(a_size);
        let j1_max: usize = (k1 + 1).min(b_size);

        if j1_min < j0_max {
            // Region 1: k0 only, j in [j0_min, j1_min)
            if j0_min < j1_min {
                let (a0, _) = a[(k0 + 1 - j1_min) * 8..(k0 + 1 - j0_min) * 8].as_chunks::<8>();
                let (bs, _) = b[j0_min * 8..j1_min * 8].as_chunks::<8>();
                for (a_blk, b_blk) in a0.iter().rev().zip(bs.iter()) {
                    reim4_add_mul_portable(&mut acc0, a_blk, b_blk);
                }
            }
            // Region 2: overlap, j in [j1_min, j0_max) — share b load across k0 and k1
            let (a0, _) = a[(k0 + 1 - j0_max) * 8..(k0 + 1 - j1_min) * 8].as_chunks::<8>();
            let (a1, _) = a[(k1 + 1 - j0_max) * 8..(k1 + 1 - j1_min) * 8].as_chunks::<8>();
            let (bs, _) = b[j1_min * 8..j0_max * 8].as_chunks::<8>();
            for ((a0_blk, a1_blk), b_blk) in a0.iter().rev().zip(a1.iter().rev()).zip(bs.iter()) {
                reim4_add_mul_portable(&mut acc0, a0_blk, b_blk);
                reim4_add_mul_portable(&mut acc1, a1_blk, b_blk);
            }
            // Region 3: k1 only, j in [j0_max, j1_max)
            if j0_max < j1_max {
                let (a1, _) = a[(k1 + 1 - j1_max) * 8..(k1 + 1 - j0_max) * 8].as_chunks::<8>();
                let (bs, _) = b[j0_max * 8..j1_max * 8].as_chunks::<8>();
                for (a_blk, b_blk) in a1.iter().rev().zip(bs.iter()) {
                    reim4_add_mul_portable(&mut acc1, a_blk, b_blk);
                }
            }
        } else {
            if j0_min < j0_max {
                let (a0, _) = a[(k0 + 1 - j0_max) * 8..(k0 + 1 - j0_min) * 8].as_chunks::<8>();
                let (bs, _) = b[j0_min * 8..j0_max * 8].as_chunks::<8>();
                for (a_blk, b_blk) in a0.iter().rev().zip(bs.iter()) {
                    reim4_add_mul_portable(&mut acc0, a_blk, b_blk);
                }
            }
            if j1_min < j1_max {
                let (a1, _) = a[(k1 + 1 - j1_max) * 8..(k1 + 1 - j1_min) * 8].as_chunks::<8>();
                let (bs, _) = b[j1_min * 8..j1_max * 8].as_chunks::<8>();
                for (a_blk, b_blk) in a1.iter().rev().zip(bs.iter()) {
                    reim4_add_mul_portable(&mut acc1, a_blk, b_blk);
                }
            }
        }
    }

    dst[..8].copy_from_slice(&acc0);
    dst[8..16].copy_from_slice(&acc1);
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
    let b_size: usize = b.len();
    if a_size == 0 || b_size == 0 || k >= a_size + b_size {
        *dst = [0.0; 8];
        return;
    }
    let j_min: usize = (k + 1).saturating_sub(a_size);
    let j_max: usize = (k + 1).min(b_size);

    let mut acc = [0.0; 8];
    if j_min < j_max {
        let (a_chunks, _) = a[(k + 1 - j_max) * 8..(k + 1 - j_min) * 8].as_chunks::<8>();
        for (a_blk, &b_val) in a_chunks.iter().rev().zip(&b[j_min..j_max]) {
            reim4_add_mul_b_real_const_portable(&mut acc, a_blk, b_val);
        }
    }
    *dst = acc;
}

#[inline(always)]
pub fn reim4_convolution_by_real_const_2coeffs_portable(k: usize, dst: &mut [f64; 16], a: &[f64], a_size: usize, b: &[f64]) {
    let b_size: usize = b.len();
    let k0 = k;
    let k1 = k + 1;
    let bound = a_size + b_size;
    if a_size == 0 || b_size == 0 || k0 >= bound {
        *dst = [0.0; 16];
        return;
    }

    let j0_min: usize = (k0 + 1).saturating_sub(a_size);
    let j0_max: usize = (k0 + 1).min(b_size);
    let mut acc0 = [0.0; 8];
    let mut acc1 = [0.0; 8];

    if k1 >= bound {
        if j0_min < j0_max {
            let (a0, _) = a[(k0 + 1 - j0_max) * 8..(k0 + 1 - j0_min) * 8].as_chunks::<8>();
            for (a_blk, &b_val) in a0.iter().rev().zip(&b[j0_min..j0_max]) {
                reim4_add_mul_b_real_const_portable(&mut acc0, a_blk, b_val);
            }
        }
    } else {
        let j1_min: usize = (k1 + 1).saturating_sub(a_size);
        let j1_max: usize = (k1 + 1).min(b_size);

        if j1_min < j0_max {
            if j0_min < j1_min {
                let (a0, _) = a[(k0 + 1 - j1_min) * 8..(k0 + 1 - j0_min) * 8].as_chunks::<8>();
                for (a_blk, &b_val) in a0.iter().rev().zip(&b[j0_min..j1_min]) {
                    reim4_add_mul_b_real_const_portable(&mut acc0, a_blk, b_val);
                }
            }
            let (a0, _) = a[(k0 + 1 - j0_max) * 8..(k0 + 1 - j1_min) * 8].as_chunks::<8>();
            let (a1, _) = a[(k1 + 1 - j0_max) * 8..(k1 + 1 - j1_min) * 8].as_chunks::<8>();
            for ((a0_blk, a1_blk), &b_val) in a0.iter().rev().zip(a1.iter().rev()).zip(&b[j1_min..j0_max]) {
                reim4_add_mul_b_real_const_portable(&mut acc0, a0_blk, b_val);
                reim4_add_mul_b_real_const_portable(&mut acc1, a1_blk, b_val);
            }
            if j0_max < j1_max {
                let (a1, _) = a[(k1 + 1 - j1_max) * 8..(k1 + 1 - j0_max) * 8].as_chunks::<8>();
                for (a_blk, &b_val) in a1.iter().rev().zip(&b[j0_max..j1_max]) {
                    reim4_add_mul_b_real_const_portable(&mut acc1, a_blk, b_val);
                }
            }
        } else {
            if j0_min < j0_max {
                let (a0, _) = a[(k0 + 1 - j0_max) * 8..(k0 + 1 - j0_min) * 8].as_chunks::<8>();
                for (a_blk, &b_val) in a0.iter().rev().zip(&b[j0_min..j0_max]) {
                    reim4_add_mul_b_real_const_portable(&mut acc0, a_blk, b_val);
                }
            }
            if j1_min < j1_max {
                let (a1, _) = a[(k1 + 1 - j1_max) * 8..(k1 + 1 - j1_min) * 8].as_chunks::<8>();
                for (a_blk, &b_val) in a1.iter().rev().zip(&b[j1_min..j1_max]) {
                    reim4_add_mul_b_real_const_portable(&mut acc1, a_blk, b_val);
                }
            }
        }
    }

    dst[..8].copy_from_slice(&acc0);
    dst[8..16].copy_from_slice(&acc1);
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
