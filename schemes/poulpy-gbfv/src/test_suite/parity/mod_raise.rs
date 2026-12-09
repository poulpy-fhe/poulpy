//! Parity of the mod raise between two backends.

use poulpy_core::layouts::{GLWELayout, LWEInfos, Rank};
use poulpy_hal::layouts::Module;

use crate::{
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVModRaisePrepared, GBFVPlaintextModulus},
    oep::GBFVModRaiseImpl,
    test_suite::helpers::{
        HostCiphertext, TestModuli,
        encryption::CiphertextState,
        mod_raise::{MOD_RAISE_BASE2K, ModRaiseTestOps},
    },
};

/// The mod raise gives the same digits on both backends, from the same input digits,
/// for every modulus of the tests, both digit widths and a destination with a partial last limb.
pub fn test_gbfv_mod_raise_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVModRaiseImpl,
    BT: GBFVModRaiseImpl,
{
    let n: usize = module_ref.n().min(module_test.n());
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
    for (index, modulus) in TestModuli::mod_raise().iter().enumerate() {
        for base2k in MOD_RAISE_BASE2K {
            let (base2k_, k) = (base2k.into(), (8 * base2k).into());
            let mod_raise_ref: GBFVModRaisePrepared<BR> =
                GBFVModRaisePrepared::new_host(module_ref, modulus, base2k_, k).unwrap();
            let mod_raise_test: GBFVModRaisePrepared<BT> =
                GBFVModRaisePrepared::new_host(module_test, modulus, base2k_, k).unwrap();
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
            module_ref.mod_raise(&mod_raise_ref, &mut res_ref, &a_ref).unwrap();
            module_test.mod_raise(&mod_raise_test, &mut res_test, &a_test).unwrap();
            assert!(res_ref.noise().is_none(), "the reference output carries a noise estimate");
            assert!(
                CiphertextState::of::<BR>(&res_ref) == CiphertextState::of::<BT>(&res_test),
                "M={}, base2k={base2k}: the backends differ",
                modulus.characteristic()
            );
        }
    }
}
