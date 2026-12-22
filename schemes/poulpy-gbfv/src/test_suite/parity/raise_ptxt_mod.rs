//! Parity of the plaintext modulus raise between two backends.

use poulpy_core::layouts::{GLWELayout, LWEInfos, Rank};
use poulpy_hal::layouts::Module;

use crate::{
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVRaisePtxtModPrepared},
    oep::GBFVRaisePtxtModImpl,
    test_suite::helpers::{
        HostCiphertext, TestModuli,
        encryption::CiphertextState,
        mod_up::{MOD_UP_BASE2K, ModUpTestOps},
        raise_ptxt_mod::RaisePtxtModTestOps,
    },
};

/// The plaintext modulus raise gives the same digits on both backends, from the same input
/// digits, for every pair of moduli of the tests, both digit widths and a destination with a
/// partial last limb.
pub fn test_gbfv_raise_ptxt_mod_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVRaisePtxtModImpl,
    BT: GBFVRaisePtxtModImpl,
{
    let n: usize = module_ref.n().min(module_test.n());
    for (index, (t, t_square)) in TestModuli::raise_ptxt_mod().iter().enumerate() {
        for base2k in MOD_UP_BASE2K {
            let (base2k_, k) = (base2k.into(), (8 * base2k).into());
            let raise_ref: GBFVRaisePtxtModPrepared<BR> =
                GBFVRaisePtxtModPrepared::new_host(module_ref, t, t_square, base2k_, k).unwrap();
            let raise_test: GBFVRaisePtxtModPrepared<BT> =
                GBFVRaisePtxtModPrepared::new_host(module_test, t, t_square, base2k_, k).unwrap();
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
            let digits: Vec<Vec<i64>> = HostCiphertext::random_digits(n, 2, a_layout.size(), base2k, 200 + index as u64);
            let a_ref: GBFVCiphertextOwned<BR> = module_ref.digits_ciphertext(&a_layout, &digits, t);
            let a_test: GBFVCiphertextOwned<BT> = module_test.digits_ciphertext(&a_layout, &digits, t);
            let mut res_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&res_layout);
            let mut res_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&res_layout);
            HostCiphertext::dirty::<BR>(&mut res_ref, 0x11);
            HostCiphertext::dirty::<BT>(&mut res_test, 0x77);
            module_ref.raise_ptxt_mod(&raise_ref, &mut res_ref, &a_ref).unwrap();
            module_test.raise_ptxt_mod(&raise_test, &mut res_test, &a_test).unwrap();
            assert!(res_ref.noise().is_none(), "the reference output carries a noise estimate");
            assert!(
                CiphertextState::of::<BR>(&res_ref) == CiphertextState::of::<BT>(&res_test),
                "pair {index}, base2k={base2k}: the backends differ"
            );
        }
    }
}
