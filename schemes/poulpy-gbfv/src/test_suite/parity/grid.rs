//! Parity of grid rounding between two backends.

use std::sync::Arc;

use poulpy_core::layouts::{GLWELayout, LWEInfos, Rank};
use poulpy_hal::layouts::Module;

use crate::{
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVGrid, GBFVPlaintextModulus, SetGBFVInfos},
    oep::GBFVGridImpl,
    test_suite::helpers::{
        BASE2K,
        encryption::ciphertext_state,
        grid::{grid_moduli, random_digits, round_to_grid, upload_ciphertext_digits},
    },
};

/// The rounding to a grid gives the same digits on both backends, from the same input digits,
/// for every grid modulus, both digit widths and a destination with a partial last limb.
pub fn test_gbfv_round_to_grid_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVGridImpl,
    BT: GBFVGridImpl,
{
    let n: usize = module_ref.n().min(module_test.n());
    let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[65_537]).unwrap());
    for (index, modulus) in grid_moduli().iter().enumerate() {
        let grid_ref: GBFVGrid<BR> = GBFVGrid::new(module_ref, modulus).unwrap();
        let grid_test: GBFVGrid<BT> = GBFVGrid::new(module_test, modulus).unwrap();
        for base2k in BASE2K {
            let a_layout: GLWELayout = GLWELayout {
                n: n.into(),
                base2k: base2k.into(),
                k: (2 * base2k).into(),
                rank: Rank(1),
            };
            let res_layout: GLWELayout = GLWELayout {
                k: (8 * base2k - 5).into(),
                ..a_layout
            };
            let mut a_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&a_layout);
            let mut a_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&a_layout);
            let digits: Vec<Vec<i64>> = random_digits(n, 2, a_ref.size(), base2k, 100 + index as u64);
            upload_ciphertext_digits::<BR>(&mut a_ref, &digits);
            upload_ciphertext_digits::<BT>(&mut a_test, &digits);
            a_ref.set_ptxt_mod(t.clone());
            a_test.set_ptxt_mod(t.clone());
            let mut res_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&res_layout);
            let mut res_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&res_layout);
            round_to_grid(module_ref, &grid_ref, &mut res_ref, &a_ref).unwrap();
            round_to_grid(module_test, &grid_test, &mut res_test, &a_test).unwrap();
            assert!(
                ciphertext_state::<BR>(&res_ref) == ciphertext_state::<BT>(&res_test),
                "M={}, base2k={base2k}: the backends differ",
                modulus.characteristic()
            );
        }
    }
}
