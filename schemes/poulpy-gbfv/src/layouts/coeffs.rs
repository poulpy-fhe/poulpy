//! Host transfers of the integer coefficients of a plaintext, in balanced digits.
//!
//! Column 0 holds each coefficient as an integer anchored at the last limb, limb 0 most
//! significant, as in [`GBFVPlaintext`](super::GBFVPlaintext). Each transfer is one call of the
//! backend's transfer hooks, and each limb of column 0 is read or written as one slice.

use dashu_int::{IBig, UBig};
use poulpy_core::layouts::{GLWE, LWEInfos};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{Backend, VecZnx, ZnxView, ZnxViewMut},
};

use crate::numerics::reduce;

/// The coefficients of column 0 of `a`, read as signed integers, and their width
/// `base2k * size`: the value of a torus polynomial is the integer divided by `2^width`.
///
/// Limb `l` of column `c` is row `l * cols + c` of the buffer, so only the rows up to column 0 of
/// the last limb are staged: all of them for a plaintext, of one column.
pub(crate) fn download_coeffs<BE: Backend<ZnxWord = i64>>(a: &GLWE<BE::BufRef<'_>, i64>) -> (Vec<IBig>, usize) {
    let (n, base2k): (usize, usize) = (a.n().as_usize(), a.base2k().as_usize());
    let (cols, size): (usize, usize) = (a.data().cols(), a.data().size());
    let rows: usize = size.saturating_sub(1) * cols + usize::from(size > 0);
    let mut stage: AlignedBuf = alloc_aligned::<u8>(VecZnx::<&[u8], i64>::bytes_of(n, 1, rows));
    BE::copy_view_to_host(a.data().data(), &mut stage[..]);
    let host: VecZnx<&[u8], i64> = VecZnx::from_data(&stage[..], n, 1, rows);
    let mut coeffs: Vec<IBig> = vec![IBig::ZERO; n];
    for limb in 0..size {
        for (coeff, &digit) in coeffs.iter_mut().zip(host.at(0, limb * cols)) {
            *coeff = (std::mem::take(coeff) << base2k) + IBig::from(digit);
        }
    }
    (coeffs, base2k * size)
}

/// Writes `values`, each modulo `2^(base2k * size)`, as column 0 of `res` in balanced digits
/// on every limb, the other columns and the coefficients past `values` zero.
pub(crate) fn upload_coeffs<BE: Backend<ZnxWord = i64>>(res: &mut GLWE<BE::BufMut<'_>, i64>, values: &[IBig]) {
    let (n, base2k): (usize, usize) = (res.n().as_usize(), res.base2k().as_usize());
    let (cols, size): (usize, usize) = (res.data().cols(), res.data().size());
    debug_assert!(values.len() <= n, "more values than coefficients");
    let mut stage: AlignedBuf = alloc_aligned::<u8>(VecZnx::<&[u8], i64>::bytes_of(n, cols, size));
    {
        let mut host: VecZnx<&mut [u8], i64> = VecZnx::from_data(&mut stage[..], n, cols, size);
        let modulus: UBig = UBig::ONE << (base2k * size);
        let mask: UBig = UBig::from((1u64 << base2k) - 1);
        let half: u64 = 1 << (base2k - 1);
        // Balanced digits are unique modulo `2^(base2k * size)`: each value is consumed from its
        // last limb up, carrying into the next.
        let mut rests: Vec<UBig> = values.iter().map(|value| reduce(value, &modulus)).collect();
        let mut carries: Vec<u64> = vec![0; values.len()];
        for limb in (0..size).rev() {
            let digits: &mut [i64] = host.at_mut(0, limb);
            for ((digit, rest), carry) in digits.iter_mut().zip(rests.iter_mut()).zip(carries.iter_mut()) {
                let low: u64 = u64::try_from(&*rest & &mask).expect("a digit fits a word") + *carry;
                *rest >>= base2k;
                *carry = u64::from(low >= half);
                *digit = (i128::from(low) - (i128::from(*carry) << base2k)) as i64;
            }
        }
    }
    BE::copy_host_to_view(res.data_mut().data_mut(), &stage[..]);
}
