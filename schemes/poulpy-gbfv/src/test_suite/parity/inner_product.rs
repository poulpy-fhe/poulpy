//! Parity of the inner product between two backends.

use std::sync::Arc;

use poulpy_core::layouts::{GLWELayout, IntPolyInfos, LWEInfos};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVGrid, GBFVPlaintextModulus},
    oep::{GBFVEncryptionImpl, GBFVInnerProductImpl},
    test_suite::helpers::{
        encoding::pseudo_random,
        encryption::{
            CT_BASE2K, EncryptionSources, GBFVEncryptionTestModule, ciphertext_state, ct_layout_at, dirty, encrypt,
            flattened_plaintext, prepare, transfer_ciphertext,
        },
        inner_product::{inner_product, inner_product_sparse_k},
        keys::{
            RawSwitchingKey, encapsulation_keys_raw, prepare_switching_key, secret_pair, switching_key_layout,
            transfer_switching_key,
        },
    },
};

/// The inner product gives the same ciphertexts on both backends, on the grids of `p^2` and `p`,
/// for `p = 2^16 + 1` and `p = 29 * 2^57 + 1`. The ciphertext is encrypted and the encapsulation
/// keys generated once, on the reference, and moved to the tested backend, which prepares its
/// own.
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
        let layout: GLWELayout = ct_layout_at(n, 1, 14 * CT_BASE2K);
        let (raw, sk) = secret_pair(module, &layout, 1);
        let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[p]).unwrap());
        let sparse_k: usize = inner_product_sparse_k(&t);
        let (dense_to_sparse, sparse_to_dense) = encapsulation_keys_raw(
            module,
            &switching_key_layout(&ct_layout_at(n, 1, sparse_k), CT_BASE2K),
            &switching_key_layout(&layout, CT_BASE2K),
            &raw,
            32.min(n / 4),
            5,
        );
        let mut sources: EncryptionSources = EncryptionSources::new(0xB0 + (p % 7) as u8);
        let (pt, _) = flattened_plaintext(module, &t, &pseudo_random(n, p as u64 % 83, 52));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(
            module,
            &mut ct,
            &pt,
            &prepare(module, &t, &layout, pt.encoded_k()),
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
        let layout: GLWELayout = ct_layout_at(module.n(), 1, 14 * CT_BASE2K);
        let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[p]).unwrap());
        let sparse_k: usize = inner_product_sparse_k(&t);
        let [dense_to_sparse, sparse_to_dense] = keys.each_ref().map(|key| prepare_switching_key(module, key));
        [Arc::new(t.square().unwrap()), t.clone()]
            .iter()
            .map(|modulus| {
                let grid: GBFVGrid<BE> = GBFVGrid::new(module, modulus).unwrap();
                let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                dirty::<BE>(&mut dst, fill);
                inner_product(
                    module,
                    &grid,
                    &mut dst,
                    ct,
                    sparse_k,
                    &dense_to_sparse,
                    &sparse_to_dense,
                    None,
                )
                .unwrap();
                dst
            })
            .collect()
    }

    for p in [65_537i64, 4_179_340_454_199_820_289] {
        let (ct_ref, keys_ref) = fixtures(module_ref, p);
        let ct_test: GBFVCiphertextOwned<BT> = transfer_ciphertext::<BR, BT>(module_test, &ct_ref);
        let keys_test = keys_ref
            .each_ref()
            .map(|key| transfer_switching_key::<BR, BT>(module_test, key));
        let got_ref = products(module_ref, p, &ct_ref, &keys_ref, 0x11);
        let got_test = products(module_test, p, &ct_test, &keys_test, 0x77);
        for (i, (ct_ref, ct_test)) in got_ref.iter().zip(&got_test).enumerate() {
            assert!(
                ct_ref.noise().is_none(),
                "inner product: the reference output carries a noise estimate"
            );
            assert!(
                ciphertext_state::<BR>(ct_ref) == ciphertext_state::<BT>(ct_test),
                "inner product: p={p}, grid {i}"
            );
        }
    }
}
