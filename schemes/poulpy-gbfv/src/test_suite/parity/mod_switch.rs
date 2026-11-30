//! Parity of the modulus switch between two backends.

use std::sync::Arc;

use poulpy_core::layouts::{GLWELayout, LWEInfos, Rank};
use poulpy_hal::layouts::Module;

use crate::{
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulus},
    oep::GBFVModSwitchImpl,
    test_suite::helpers::{
        BASE2K,
        encryption::{ciphertext_state, dirty},
        grid::{digits_ciphertext, random_digits},
        mod_switch::{live_state, mod_switch, mod_switch_assign},
    },
};

/// The modulus switch gives the same bits on two backends, from the same digits, to a lower
/// precision, a partial limb and a higher one, and in place to the first two.
pub fn test_gbfv_mod_switch_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVModSwitchImpl,
    BT: GBFVModSwitchImpl,
{
    let n: usize = module_ref.n().min(module_test.n());
    let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[65_537]).unwrap());
    for base2k in BASE2K {
        let a_layout: GLWELayout = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: (6 * base2k).into(),
            rank: Rank(1),
        };
        let digits: Vec<Vec<i64>> = random_digits(n, 2, a_layout.size(), base2k, 300 + base2k as u64);
        let a_ref: GBFVCiphertextOwned<BR> = digits_ciphertext(module_ref, &a_layout, &digits, &t);
        let a_test: GBFVCiphertextOwned<BT> = digits_ciphertext(module_test, &a_layout, &digits, &t);
        for k in [3 * base2k, 3 * base2k - 5, 8 * base2k] {
            let res_layout: GLWELayout = GLWELayout { k: k.into(), ..a_layout };
            let mut res_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&res_layout);
            let mut res_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&res_layout);
            dirty::<BR>(&mut res_ref, 0x11);
            dirty::<BT>(&mut res_test, 0x77);
            mod_switch(module_ref, &mut res_ref, &a_ref, None).unwrap();
            mod_switch(module_test, &mut res_test, &a_test, None).unwrap();
            assert!(
                res_ref.noise().is_none(),
                "base2k={base2k}, k={k}: the reference output carries a noise estimate"
            );
            assert!(
                ciphertext_state::<BR>(&res_ref) == ciphertext_state::<BT>(&res_test),
                "base2k={base2k}, k={k}: the backends differ"
            );
            if k <= 6 * base2k {
                let mut in_place_ref: GBFVCiphertextOwned<BR> = digits_ciphertext(module_ref, &a_layout, &digits, &t);
                let mut in_place_test: GBFVCiphertextOwned<BT> = digits_ciphertext(module_test, &a_layout, &digits, &t);
                mod_switch_assign(module_ref, &mut in_place_ref, k, None).unwrap();
                mod_switch_assign(module_test, &mut in_place_test, k, None).unwrap();
                assert!(
                    in_place_ref.noise().is_none(),
                    "base2k={base2k}, k={k}: the reference output in place carries a noise estimate"
                );
                assert!(
                    live_state::<BR>(&in_place_ref) == live_state::<BT>(&in_place_test),
                    "base2k={base2k}, k={k}: the backends differ in place"
                );
            }
        }
    }
}
