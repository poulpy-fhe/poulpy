//! Parity of secret-key encryption between two backends on the same seeds.

use dashu_int::IBig;
use poulpy_core::layouts::{GLWELayout, IntPolyInfos};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVEncryptOps,
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulusPrepared, GBFVPlaintextOwned},
    oep::GBFVEncryptionImpl,
    test_suite::helpers::{
        BASE2K, Host, HostCiphertext, TestLayouts, TestModuli,
        encoding::EncodingTestOps,
        encryption::{CT_K, CiphertextState, EncryptionTestOps, GBFVEncryptionTestModule, RANK_RADIX, decrypt},
    },
};

/// Encryption and decryption agree on two backends, digit for digit, from the same seeds: their
/// modules of the same PRNG draw the same values from a seed by the sampling laws of
/// [`poulpy_hal::api`], at rank 1 on 17-bit and 13-bit ciphertext digits and at rank 2 on 13-bit
/// digits.
pub fn test_gbfv_encrypt_sk_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64>,
    BT: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    let n: usize = module_ref.n();
    for (rank, ct_base2k) in RANK_RADIX {
        let layout: GLWELayout = TestLayouts::ct_in(n, ct_base2k, rank, CT_K);
        let (sk_ref, sk_test) = (module_ref.secret(&layout, 1), module_test.secret(&layout, 1));
        for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
            let message: Vec<IBig> = Host::pseudo_random(n / 2, index as u64, 52);
            let pt_ref: GBFVPlaintextOwned<BR> = module_ref.plaintext_holding(&message, ct_base2k);
            let pt_test: GBFVPlaintextOwned<BT> = module_test.plaintext_holding(&message, ct_base2k);
            let prepared_ref: GBFVPlaintextModulusPrepared<BR> =
                module_ref.prepare_ptxt_mod(ptxt_mod, &layout, pt_ref.encoded_k());
            let prepared_test: GBFVPlaintextModulusPrepared<BT> =
                module_test.prepare_ptxt_mod(ptxt_mod, &layout, pt_test.encoded_k());
            let mut ct_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&layout);
            let mut ct_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&layout);
            HostCiphertext::dirty::<BR>(&mut ct_ref, 0x11);
            HostCiphertext::dirty::<BT>(&mut ct_test, 0x77);
            let seeds: [u8; 2] = [0x20 + index as u8, 0x40 + index as u8];
            let (mut xe_ref, mut xa_ref) = (module_ref.source([seeds[0]; 32]), module_ref.source([seeds[1]; 32]));
            let (mut xe_test, mut xa_test) = (module_ref.source([seeds[0]; 32]), module_ref.source([seeds[1]; 32]));
            module_ref.encrypt_from(
                module_ref.gbfv_encrypt_sk_tmp_bytes(&ct_ref, &pt_ref, &prepared_ref),
                &mut ct_ref,
                &pt_ref,
                &prepared_ref,
                &sk_ref,
                &mut xe_ref,
                &mut xa_ref,
            );
            module_test.encrypt_from(
                module_test.gbfv_encrypt_sk_tmp_bytes(&ct_test, &pt_test, &prepared_test),
                &mut ct_test,
                &pt_test,
                &prepared_test,
                &sk_test,
                &mut xe_test,
                &mut xa_test,
            );
            let context: String = format!("encrypt: rank={rank}, ct_base2k={ct_base2k}, t={:?}", ptxt_mod.ptxt_mod());
            assert!(
                CiphertextState::of::<BR>(&ct_ref) == CiphertextState::of::<BT>(&ct_test),
                "{context}: the ciphertexts differ"
            );
            assert_eq!(
                (xe_ref.new_public_seed(), xa_ref.new_public_seed()),
                (xe_test.new_public_seed(), xa_test.new_public_seed()),
                "{context}: sources after the call"
            );
            for base2k in BASE2K {
                assert!(
                    decrypt(module_ref, &ct_ref, &prepared_ref, &sk_ref, base2k)
                        == decrypt(module_test, &ct_test, &prepared_test, &sk_test, base2k),
                    "decrypt: rank={rank}, ct_base2k={ct_base2k}, t={:?}, base2k={base2k}: the plaintexts differ",
                    ptxt_mod.ptxt_mod()
                );
            }
        }
    }
}
