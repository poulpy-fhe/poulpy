//! Parity of the inner product between two backends.

use poulpy_core::layouts::{GLWELayout, IntPolyInfos, LWEInfos};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVModRaisePrepared, GBFVPlaintextModulus},
    oep::{GBFVEncryptionImpl, GBFVInnerProductImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts,
        encryption::{
            CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, RawSwitchingKey,
        },
        inner_product::InnerProductTestOps,
    },
};

/// The inner product gives the same ciphertexts on both backends, with the mod raises to `p^2` and
/// `p`, for `p = 2^16 + 1` and `p = 29 * 2^57 + 1`. The ciphertext is encrypted and the
/// encapsulation keys generated once, on the reference, and transferred to the tested backend,
/// which prepares its own.
pub fn test_gbfv_inner_product_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVInnerProductImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVInnerProductImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    /// The ciphertext and the encapsulation keys, encrypted and generated on the reference.
    fn fixtures<BE>(module: &Module<BE>, p: i64) -> (GBFVCiphertextOwned<BE>, [RawSwitchingKey<BE>; 2])
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let layout: GLWELayout = TestLayouts::ct_at(n, 1, 14 * CT_BASE2K);
        let (raw, sk) = module.secret_pair(&layout, 1);
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[p]).unwrap();
        let sparse_k: usize = TestLayouts::inner_product_sparse_k(&t);
        let (dense_to_sparse, sparse_to_dense) = module.encapsulation_keys_raw(
            &TestLayouts::switching_key(&TestLayouts::ct_at(n, 1, sparse_k), CT_BASE2K),
            &TestLayouts::switching_key(&layout, CT_BASE2K),
            &raw,
            32.min(n / 4),
            5,
        );
        let mut sources: EncryptionSources = EncryptionSources::new(0xB0 + (p % 7) as u8);
        let (pt, _) = module.flattened_plaintext(&t, &Host::pseudo_random(n, p as u64 % 83, 52));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(
            &mut ct,
            &pt,
            &module.prepare_ptxt_mod(&t, &layout, pt.encoded_k()),
            &sk,
            &mut sources,
        );
        (ct, [dense_to_sparse, sparse_to_dense])
    }

    /// The inner products into destinations dirtied with `fill`.
    fn products<BE>(
        module: &Module<BE>,
        p: i64,
        ct: &GBFVCiphertextOwned<BE>,
        keys: &[RawSwitchingKey<BE>; 2],
        fill: u8,
    ) -> Vec<GBFVCiphertextOwned<BE>>
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVInnerProductImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let layout: GLWELayout = TestLayouts::ct_at(module.n(), 1, 14 * CT_BASE2K);
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[p]).unwrap();
        let sparse_k: usize = TestLayouts::inner_product_sparse_k(&t);
        let [dense_to_sparse, sparse_to_dense] = keys.each_ref().map(|key| module.prepare_switching_key(key));
        [t.square().unwrap(), t.clone()]
            .iter()
            .map(|modulus| {
                let mod_raise: GBFVModRaisePrepared<BE> =
                    GBFVModRaisePrepared::new_host(module, modulus, layout.base2k, layout.k).unwrap();
                let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                HostCiphertext::dirty::<BE>(&mut dst, fill);
                module
                    .inner_product(&mod_raise, &mut dst, ct, sparse_k, &dense_to_sparse, &sparse_to_dense, None)
                    .unwrap();
                dst
            })
            .collect()
    }

    for p in [65_537i64, 4_179_340_454_199_820_289] {
        let (ct_ref, keys_ref) = fixtures(module_ref, p);
        let ct_test: GBFVCiphertextOwned<BT> = module_test.transfer_ciphertext::<BR>(&ct_ref);
        let keys_test = keys_ref.each_ref().map(|key| module_test.transfer_switching_key::<BR>(key));
        let got_ref = products(module_ref, p, &ct_ref, &keys_ref, 0x11);
        let got_test = products(module_test, p, &ct_test, &keys_test, 0x77);
        for (i, (ct_ref, ct_test)) in got_ref.iter().zip(&got_test).enumerate() {
            assert!(
                ct_ref.noise().is_none(),
                "inner product: the reference output carries a noise estimate"
            );
            assert!(
                CiphertextState::of::<BR>(ct_ref) == CiphertextState::of::<BT>(ct_test),
                "inner product: p={p}, mod raise {i}"
            );
        }
    }
}
