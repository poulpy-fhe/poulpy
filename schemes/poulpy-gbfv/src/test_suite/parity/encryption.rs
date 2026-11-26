//! Parity of secret-key encryption under controlled sampling between two backends.

use dashu_int::IBig;
use poulpy_core::layouts::{GLWELayout, GLWEToBackendRef, IntPolyInfos, LWEInfos};
use poulpy_hal::{layouts::Module, source::Source};

use crate::{
    api::GBFVEncryptOps,
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextOwned},
    oep::GBFVEncryptionImpl,
    test_suite::helpers::{
        BASE2K,
        encoding::{plaintext_holding, pseudo_random},
        encryption::{
            CT_BASE2K, GBFVEncryptionTestModule, ciphertext_digits, ct_layout, decrypt, dirty, encrypt_from, encryption_moduli,
            prepare, secret,
        },
    },
};

/// Encryption and decryption agree on two backends, digit for digit, from the same seeds.
///
/// Backends map a seed to their own random stream, so the reference must sample through the
/// tested backend: run it under
/// [`gbfv_encryption_parity_test_suite!`](crate::gbfv_encryption_parity_test_suite).
pub fn test_gbfv_encrypt_sk_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64>,
    BT: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    let n: usize = module_ref.n();
    let layout: GLWELayout = ct_layout(n, 1);
    let (sk_ref, sk_test) = (secret(module_ref, &layout, 1), secret(module_test, &layout, 1));
    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let message: Vec<IBig> = pseudo_random(n / 2, index as u64, 52);
        let pt_ref: GBFVPlaintextOwned<BR> = plaintext_holding(module_ref, &message, CT_BASE2K);
        let pt_test: GBFVPlaintextOwned<BT> = plaintext_holding(module_test, &message, CT_BASE2K);
        let prepared_ref: GBFVPlaintextModulusPrepared<BR> = prepare(module_ref, ptxt_mod, &layout, pt_ref.encoded_k());
        let prepared_test: GBFVPlaintextModulusPrepared<BT> = prepare(module_test, ptxt_mod, &layout, pt_test.encoded_k());
        let mut ct_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&layout);
        let mut ct_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&layout);
        dirty::<BR>(&mut ct_ref, 0x11);
        dirty::<BT>(&mut ct_test, 0x77);
        let seeds: [u8; 2] = [0x20 + index as u8, 0x40 + index as u8];
        let (mut xe_ref, mut xa_ref) = (Source::new([seeds[0]; 32]), Source::new([seeds[1]; 32]));
        let (mut xe_test, mut xa_test) = (Source::new([seeds[0]; 32]), Source::new([seeds[1]; 32]));
        encrypt_from(
            module_ref,
            module_ref.gbfv_encrypt_sk_tmp_bytes(&ct_ref, &pt_ref, &prepared_ref),
            &mut ct_ref,
            &pt_ref,
            &prepared_ref,
            &sk_ref,
            &mut xe_ref,
            &mut xa_ref,
        )
        .unwrap();
        encrypt_from(
            module_test,
            module_test.gbfv_encrypt_sk_tmp_bytes(&ct_test, &pt_test, &prepared_test),
            &mut ct_test,
            &pt_test,
            &prepared_test,
            &sk_test,
            &mut xe_test,
            &mut xa_test,
        )
        .unwrap();
        let context: String = format!("encrypt: t={:?}", ptxt_mod.ptxt_mod());
        assert_eq!(
            ciphertext_digits::<BR>(&ct_ref),
            ciphertext_digits::<BT>(&ct_test),
            "{context}"
        );
        assert_eq!(ct_ref.noise(), ct_test.noise(), "{context}: noise estimate");
        assert_eq!(
            GLWEToBackendRef::<BR>::is_canonical(&ct_ref),
            GLWEToBackendRef::<BT>::is_canonical(&ct_test),
            "{context}: canonical flag"
        );
        assert_eq!(ct_ref.ptxt_mod(), ct_test.ptxt_mod(), "{context}: recorded t");
        assert_eq!(
            (xe_ref.new_seed(), xa_ref.new_seed()),
            (xe_test.new_seed(), xa_test.new_seed()),
            "{context}: sources after the call"
        );
        for base2k in BASE2K {
            assert_eq!(
                decrypt(module_ref, &ct_ref, &prepared_ref, &sk_ref, base2k).unwrap(),
                decrypt(module_test, &ct_test, &prepared_test, &sk_test, base2k).unwrap(),
                "decrypt: t={:?}, base2k={base2k}",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}
