//! Host transfers of the integer coefficients of a plaintext, in balanced digits.
//!
//! Column 0 holds each coefficient as an integer anchored at the last limb, limb 0 most
//! significant, as in [`GBFVPlaintext`](super::GBFVPlaintext). Each transfer is one call of the
//! backend's transfer hooks, and each limb of column 0 is read or written as one slice.

use dashu_int::{
    IBig,
    ops::{BitTest, RemEuclid},
};
use poulpy_core::layouts::{GLWE, LWEInfos};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{Backend, HostDataMut, VecZnx, ZnxView, ZnxViewMut},
};

/// The encoded width that holds, in balanced digits of any `base2k >= 2`, every integer below
/// `2^bits` in absolute value: `bits + 2`. Balanced digits of a width `E` top out below
/// `2^(E-1)`, at `2^(E-1) - 2^(E-1) / (2^base2k - 1)` past one digit, but hold every value of
/// magnitude at most `2^(E-2)`.
pub(crate) fn balanced_width(bits: usize) -> usize {
    bits + 2
}

/// The coefficients of column 0 of `a`, read as signed integers, and their width
/// `base2k * size`: the value of a torus polynomial is the integer divided by `2^width`.
///
/// Limb `l` of column `c` is row `l * cols + c` of the buffer, so only the rows up to column 0 of
/// the last limb are staged: all of them for a plaintext, of one column.
pub(crate) fn download_coeffs_host<BE: Backend<ZnxWord = i64>>(a: &GLWE<BE::BufRef<'_>, i64>) -> (Vec<IBig>, usize) {
    let (n, base2k): (usize, usize) = (a.n().as_usize(), a.base2k().as_usize());
    let (cols, size): (usize, usize) = (a.data().cols(), a.data().size());
    let rows: usize = size.saturating_sub(1) * cols + usize::from(size > 0);
    let bytes: usize = VecZnx::<&[u8], i64>::bytes_of(n, 1, rows);
    let mut stage: AlignedBuf = alloc_aligned::<u8>(bytes);
    BE::copy_view_to_host(a.data().data(), &mut stage[..bytes]);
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
pub(crate) fn upload_coeffs_host<BE: Backend<ZnxWord = i64>>(res: &mut GLWE<BE::BufMut<'_>, i64>, values: &[IBig]) {
    let (n, base2k): (usize, usize) = (res.n().as_usize(), res.base2k().as_usize());
    let (cols, size): (usize, usize) = (res.data().cols(), res.data().size());
    debug_assert!(values.len() <= n, "more values than coefficients");
    let bytes: usize = VecZnx::<&[u8], i64>::bytes_of(n, cols, size);
    let mut stage: AlignedBuf = alloc_aligned::<u8>(bytes);
    write_coeffs_host(&mut VecZnx::from_data(&mut stage[..], n, cols, size), base2k, values);
    // The aligned stage may be longer than an exact view of `res` carved from an arena.
    BE::copy_host_to_view(res.data_mut().data_mut(), &stage[..bytes]);
}

/// Writes `values`, each modulo `2^(base2k * size)`, as column 0 of the host vector `res` in
/// balanced digits on every limb, leaving its other columns and the coefficients past `values`.
pub(crate) fn write_coeffs_host(res: &mut VecZnx<&mut [u8], i64>, base2k: usize, values: &[IBig]) {
    write_balanced_column_host(res, base2k, &mut values.to_vec());
}

/// Writes `values`, one per coefficient, into column 0 of `res` in balanced digits modulo
/// `2^(base2k * size)`, from the least significant limb, using `values` as workspace.
pub fn write_balanced_column_host<D: HostDataMut>(res: &mut VecZnx<D, i64>, base2k: usize, values: &mut [IBig]) {
    // A wider radix already holds each value in one digit. Bound the temporary
    // modulus by the inputs even for an arbitrarily large public radix.
    let base2k = if base2k > 64 {
        base2k.min(values.iter().map(BitTest::bit_len).max().unwrap_or(0) + 2)
    } else {
        base2k
    };
    let base: IBig = IBig::ONE << base2k;
    let half: IBig = IBig::ONE << (base2k - 1);
    for limb in (0..res.size()).rev() {
        let digits: &mut [i64] = res.at_mut(0, limb);
        for (digit, value) in digits.iter_mut().zip(values.iter_mut()) {
            let low: IBig = IBig::from((&*value + &half).rem_euclid(&base)) - &half;
            *value = (&*value - &low) >> base2k;
            *digit = i64::try_from(low).expect("a balanced digit fits a word");
        }
    }
}

#[cfg(test)]
mod tests {
    use poulpy_core::layouts::{GLWE, GLWEAlloc, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, Rank};
    use poulpy_hal::layouts::{HostBytesBackend, Module, ZnxView};

    use super::*;

    type BE = HostBytesBackend;

    /// A ciphertext of `rank`, `size` limbs of 13 bits at degree 8, every digit `fill`.
    fn filled(module: &Module<BE>, rank: u32, size: usize, fill: i64) -> GLWE<AlignedBuf, i64> {
        let mut ct = module.glwe_alloc_from_infos(&GLWELayout {
            n: 8usize.into(),
            base2k: 13usize.into(),
            k: (13 * size).into(),
            rank: Rank(rank),
        });
        ct.data_mut().raw_mut().fill(fill);
        ct
    }

    fn upload(ct: &mut GLWE<AlignedBuf, i64>, values: &[IBig]) {
        upload_coeffs_host::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(ct), values);
    }

    fn download(ct: &GLWE<AlignedBuf, i64>) -> (Vec<IBig>, usize) {
        download_coeffs_host::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(ct))
    }

    #[test]
    fn round_trip_in_balanced_digits_of_column_zero() {
        let module: Module<BE> = Module::new(8);
        // Width 39: values up to `2^37` in magnitude, both ends included.
        let values: Vec<IBig> = [0i64, 1, -1, 1 << 37, -(1 << 37), 123_456_789, -987_654_321, (1 << 36) + 5]
            .map(IBig::from)
            .to_vec();
        for rank in [0, 1] {
            let mut ct = filled(&module, rank, 3, 0x5A5A);
            upload(&mut ct, &values);
            assert_eq!(download(&ct), (values.clone(), 39), "rank={rank}");
            for col in 0..=rank as usize {
                for limb in 0..3 {
                    let digits: &[i64] = ct.data().at(col, limb);
                    assert!(digits.iter().all(|d| (-4096..4096).contains(d)), "rank={rank}: unbalanced");
                    assert!(
                        col == 0 || digits.iter().all(|&d| d == 0),
                        "rank={rank}: column {col} not zero"
                    );
                }
            }
        }
    }

    #[test]
    fn full_word_carry_crosses_an_all_ones_limb() {
        let module: Module<BE> = Module::new(8);
        let mut pt = module.glwe_alloc_from_infos(&GLWELayout {
            n: 8usize.into(),
            base2k: 64usize.into(),
            k: 192usize.into(),
            rank: Rank(0),
        });
        let value: IBig = (IBig::ONE << 128) - IBig::ONE;
        upload(&mut pt, std::slice::from_ref(&value));
        assert_eq!([0, 1, 2].map(|limb| pt.data().at(0, limb)[0]), [1, 0, -1]);
        assert_eq!(download(&pt).0[0], value);
    }

    #[test]
    fn values_wrap_and_missing_coefficients_are_zero() {
        let module: Module<BE> = Module::new(8);
        let mut ct = filled(&module, 1, 2, -1);
        upload(&mut ct, &[(IBig::ONE << 26) + IBig::from(5), IBig::from(-7)]);
        let (coeffs, width) = download(&ct);
        assert_eq!(width, 26);
        assert_eq!(coeffs, [5, -7, 0, 0, 0, 0, 0, 0].map(IBig::from).to_vec());
    }
}
