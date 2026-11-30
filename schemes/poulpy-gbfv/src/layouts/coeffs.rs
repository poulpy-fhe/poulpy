//! Host transfers of the integer coefficients of a plaintext, in balanced digits.
//!
//! Column 0 holds each coefficient as an integer anchored at the last limb, limb 0 most
//! significant, as in [`GBFVPlaintext`](super::GBFVPlaintext). Each transfer moves the
//! whole column in one call of the backend's transfer hooks.

use dashu_int::{IBig, UBig};
use poulpy_core::layouts::{GLWE, LWEInfos};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{Backend, VecZnx, ZnxView, ZnxViewMut},
};

use crate::numerics::reduce;

/// The coefficients of column 0 of `a`, read as signed integers, and their width
/// `base2k * size`: the value of a torus polynomial is the integer divided by `2^width`.
pub(crate) fn download_coeffs<BE: Backend<ZnxWord = i64>>(a: &GLWE<BE::BufRef<'_>, i64>) -> (Vec<IBig>, usize) {
    let (n, base2k): (usize, usize) = (a.n().as_usize(), a.base2k().as_usize());
    let (cols, size): (usize, usize) = (a.data().cols(), a.data().size());
    let mut stage: AlignedBuf = alloc_aligned::<u8>(VecZnx::<&[u8], i64>::bytes_of(n, cols, size));
    BE::copy_view_to_host(a.data().data(), &mut stage[..]);
    let host: VecZnx<&[u8], i64> = VecZnx::from_data(&stage[..], n, cols, size);
    let coeffs: Vec<IBig> = (0..n)
        .map(|index| (0..size).fold(IBig::ZERO, |acc, limb| (acc << base2k) + IBig::from(host.at(0, limb)[index])))
        .collect();
    (coeffs, base2k * size)
}

/// Writes `values`, each modulo `2^(base2k * size)`, as column 0 of `res` in balanced digits
/// on every limb, the other columns zero.
pub(crate) fn upload_coeffs<BE: Backend<ZnxWord = i64>>(res: &mut GLWE<BE::BufMut<'_>, i64>, values: &[IBig]) {
    let (n, base2k): (usize, usize) = (res.n().as_usize(), res.base2k().as_usize());
    let (cols, size): (usize, usize) = (res.data().cols(), res.data().size());
    let mut stage: AlignedBuf = alloc_aligned::<u8>(VecZnx::<&[u8], i64>::bytes_of(n, cols, size));
    {
        let mut host: VecZnx<&mut [u8], i64> = VecZnx::from_data(&mut stage[..], n, cols, size);
        let modulus: UBig = UBig::ONE << (base2k * size);
        let mask: UBig = UBig::from((1u64 << base2k) - 1);
        let half: u64 = 1 << (base2k - 1);
        for (index, value) in values.iter().enumerate() {
            // Balanced digits are unique modulo `2^(base2k * size)`.
            let mut rest: UBig = reduce(value, &modulus);
            let mut carry: u64 = 0;
            for limb in (0..size).rev() {
                let digit: u64 = u64::try_from(&rest & &mask).expect("a digit fits a word") + carry;
                rest >>= base2k;
                carry = u64::from(digit >= half);
                host.at_mut(0, limb)[index] = (i128::from(digit) - (i128::from(carry) << base2k)) as i64;
            }
        }
    }
    BE::copy_host_to_view(res.data_mut().data_mut(), &stage[..]);
}
