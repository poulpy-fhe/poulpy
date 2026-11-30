//! Grid rounding fixtures: digit fixtures, the test moduli and the rounding on exactly its query.

use std::sync::Arc;

use anyhow::Result;
use dashu_int::{IBig, ops::RemEuclid};
use poulpy_core::{
    layouts::{GLWEToBackendMut, LWEInfos},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, Module, VecZnx, ZnxViewMut};

use crate::{
    api::GBFVGridOps,
    layouts::{GBFVCiphertextOwned, GBFVGrid, GBFVPlaintextModulus},
    oep::GBFVGridImpl,
    test_suite::helpers::encoding::pseudo_random,
};

/// Overwrites the digits of `ct`, column by column and limb by limb as [`ciphertext_digits`]
/// lists them, and leaves its metadata.
pub(crate) fn upload_ciphertext_digits<BE: Backend<ZnxWord = i64>>(ct: &mut GBFVCiphertextOwned<BE>, digits: &[Vec<i64>]) {
    let mut view = GLWEToBackendMut::<BE>::to_backend_mut(ct);
    let (n, cols, size): (usize, usize, usize) = (view.n().as_usize(), view.data().cols(), view.data().size());
    let mut host: VecZnx<_, i64> = VecZnx::from_data(
        poulpy_hal::alloc_aligned::<u8>(VecZnx::<&[u8], i64>::bytes_of(n, cols, size)),
        n,
        cols,
        size,
    );
    for col in 0..cols {
        for limb in 0..size {
            host.at_mut(col, limb).copy_from_slice(&digits[col * size + limb]);
        }
    }
    BE::copy_host_to_view(view.data_mut().data_mut(), host.data().as_ref());
}

/// Digits of a ciphertext of `cols` columns and `size` limbs of `base2k` bits at degree `n`:
/// pseudo-random balanced digits from `seed`, with the extremal digits `-2^(base2k - 1)` and
/// `2^(base2k - 1) - 1` and zero on the first coefficients of every limb.
pub(crate) fn random_digits(n: usize, cols: usize, size: usize, base2k: usize, seed: u64) -> Vec<Vec<i64>> {
    let half: i64 = 1 << (base2k - 1);
    (0..cols * size)
        .map(|row| {
            let mut limb: Vec<i64> = pseudo_random(n, seed * 1000 + row as u64, base2k)
                .into_iter()
                .map(|x| i64::try_from(x.rem_euclid(&IBig::from(2 * half))).unwrap() - half)
                .collect();
            limb[0] = -half;
            limb[1] = half - 1;
            limb[2] = 0;
            limb
        })
        .collect()
}

/// The integer plaintext moduli `M` of the grid tests: `p` and `p^2` for `p = 2^16 + 1`, and
/// `p^2` and `p^3`, of 124 and 186 bits, for `p = 29 * 2^57 + 1`.
pub(crate) fn grid_moduli() -> Vec<Arc<GBFVPlaintextModulus>> {
    let small: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
    let wide: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
    let cube: GBFVPlaintextModulus = GBFVPlaintextModulus::from_coeffs(vec![IBig::from(wide.characteristic().pow(3))]).unwrap();
    vec![
        Arc::new(small.clone()),
        Arc::new(small.square().unwrap()),
        Arc::new(wide.square().unwrap()),
        Arc::new(cube),
    ]
}

/// Rounds `a` to the grid of `grid` into `dst`, in an arena of exactly its query.
pub(crate) fn round_to_grid<BE: GBFVGridImpl>(
    module: &Module<BE>,
    grid: &GBFVGrid<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
) -> Result<()> {
    let bytes: usize = module.gbfv_round_to_grid_tmp_bytes(dst.n().as_usize(), grid);
    with_scratch::<BE, _>(bytes, |scratch| module.gbfv_round_to_grid(dst, a, grid, scratch))
}
