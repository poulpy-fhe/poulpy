//! Parity of the modulus switch between two backends.

use std::sync::Arc;

use poulpy_core::layouts::{GLWELayout, LWEInfos, Rank};
use poulpy_hal::layouts::Module;

use crate::{
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulus},
    oep::GBFVModSwitchImpl,
    test_suite::helpers::{
        BASE2K, HostCiphertext, encoding::binomial_modulus, encryption::CiphertextState, grid::GridTestOps,
        mod_switch::ModSwitchTestOps,
    },
};

/// The modulus switch gives the same bits on two backends, from the same digits, to a lower
/// precision, a partial limb and a higher one, and in place to the first two, under an integer
/// and a polynomial `t`.
pub fn test_gbfv_mod_switch_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVModSwitchImpl,
    BT: GBFVModSwitchImpl,
{
    let n: usize = module_ref.n().min(module_test.n());
    for (t, base2k) in [GBFVPlaintextModulus::new(&[65_537]).unwrap(), binomial_modulus()]
        .into_iter()
        .flat_map(|t| BASE2K.map(|base2k| (Arc::new(t.clone()), base2k)))
    {
        let a_layout: GLWELayout = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: (6 * base2k).into(),
            rank: Rank(1),
        };
        let digits: Vec<Vec<i64>> = HostCiphertext::random_digits(n, 2, a_layout.size(), base2k, 300 + base2k as u64);
        let a_ref: GBFVCiphertextOwned<BR> = module_ref.digits_ciphertext(&a_layout, &digits, &t);
        let a_test: GBFVCiphertextOwned<BT> = module_test.digits_ciphertext(&a_layout, &digits, &t);
        for k in [3 * base2k, 3 * base2k - 5, 8 * base2k] {
            let res_layout: GLWELayout = GLWELayout { k: k.into(), ..a_layout };
            let mut res_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&res_layout);
            let mut res_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&res_layout);
            HostCiphertext::dirty::<BR>(&mut res_ref, 0x11);
            HostCiphertext::dirty::<BT>(&mut res_test, 0x77);
            module_ref.mod_switch(&mut res_ref, &a_ref, None).unwrap();
            module_test.mod_switch(&mut res_test, &a_test, None).unwrap();
            assert!(
                res_ref.noise().is_none(),
                "t={:?}, base2k={base2k}, k={k}: the reference output carries a noise estimate",
                t.ptxt_mod()
            );
            assert!(
                CiphertextState::of::<BR>(&res_ref) == CiphertextState::of::<BT>(&res_test),
                "t={:?}, base2k={base2k}, k={k}: the backends differ",
                t.ptxt_mod()
            );
            if k <= 6 * base2k {
                let mut in_place_ref: GBFVCiphertextOwned<BR> = module_ref.digits_ciphertext(&a_layout, &digits, &t);
                let mut in_place_test: GBFVCiphertextOwned<BT> = module_test.digits_ciphertext(&a_layout, &digits, &t);
                module_ref.mod_switch_assign(&mut in_place_ref, k, None).unwrap();
                module_test.mod_switch_assign(&mut in_place_test, k, None).unwrap();
                assert!(
                    in_place_ref.noise().is_none(),
                    "t={:?}, base2k={base2k}, k={k}: the reference output in place carries a noise estimate",
                    t.ptxt_mod()
                );
                assert!(
                    CiphertextState::live::<BR>(&in_place_ref) == CiphertextState::live::<BT>(&in_place_test),
                    "t={:?}, base2k={base2k}, k={k}: the backends differ in place",
                    t.ptxt_mod()
                );
            }
        }
    }
}
