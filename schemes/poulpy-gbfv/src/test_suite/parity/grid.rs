//! Parity of grid rounding between two backends.

use std::sync::Arc;

use poulpy_core::layouts::{GLWELayout, LWEInfos, Rank};
use poulpy_hal::layouts::Module;

use crate::{
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVGrid, GBFVPlaintextModulus},
    oep::GBFVGridImpl,
    test_suite::helpers::{
        HostCiphertext, TestModuli,
        encryption::CiphertextState,
        grid::{GRID_BASE2K, GridTestOps},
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
    for (index, modulus) in TestModuli::grid().iter().enumerate() {
        for base2k in GRID_BASE2K {
            let (base2k_, k) = (base2k.into(), (8 * base2k).into());
            let grid_ref: GBFVGrid<BR> = GBFVGrid::new_host(module_ref, modulus, base2k_, k).unwrap();
            let grid_test: GBFVGrid<BT> = GBFVGrid::new_host(module_test, modulus, base2k_, k).unwrap();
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
            let digits: Vec<Vec<i64>> = HostCiphertext::random_digits(n, 2, a_layout.size(), base2k, 100 + index as u64);
            let a_ref: GBFVCiphertextOwned<BR> = module_ref.digits_ciphertext(&a_layout, &digits, &t);
            let a_test: GBFVCiphertextOwned<BT> = module_test.digits_ciphertext(&a_layout, &digits, &t);
            let mut res_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&res_layout);
            let mut res_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&res_layout);
            HostCiphertext::dirty::<BR>(&mut res_ref, 0x11);
            HostCiphertext::dirty::<BT>(&mut res_test, 0x77);
            module_ref.round_to_grid(&grid_ref, &mut res_ref, &a_ref).unwrap();
            module_test.round_to_grid(&grid_test, &mut res_test, &a_test).unwrap();
            assert!(res_ref.noise().is_none(), "the reference output carries a noise estimate");
            assert!(
                CiphertextState::of::<BR>(&res_ref) == CiphertextState::of::<BT>(&res_test),
                "M={}, base2k={base2k}: the backends differ",
                modulus.characteristic()
            );
        }
    }
}
