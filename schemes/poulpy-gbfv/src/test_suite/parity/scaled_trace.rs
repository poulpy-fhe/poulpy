//! Parity of the scaled trace between two backends.

use std::collections::HashMap;

use poulpy_core::layouts::{Degree, GLWEAutomorphismKey, GLWELayout, IntPolyInfos, LWEInfos};
use poulpy_hal::layouts::{Backend, CopyFromHost, CopyToHost, Module};

use crate::{
    api::GBFVScaledTraceOps,
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulus, GBFVPlaintextOwned},
    oep::{GBFVEncryptionImpl, GBFVScaledTraceImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts,
        encoding::{EncodingTestOps, binomial_modulus},
        encryption::{
            CT_BASE2K, CT_K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, RANK_RADIX,
        },
        mul::MulTestOps,
        scaled_trace::ScaledTraceTestOps,
    },
};

/// The scaled trace gives the same ciphertexts on both backends, onto every test subring, into a
/// destination of the same and of a lower precision and in place. The ciphertext is encrypted and
/// the keys generated once, on the reference, and transferred to the tested backend, which prepares
/// its own. Every case runs at rank 1 on 17-bit and 13-bit digits and at rank 2 on 13-bit digits.
pub fn test_gbfv_scaled_trace_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVScaledTraceImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVScaledTraceImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    type Keys<BE> = Vec<(usize, HashMap<i64, GLWEAutomorphismKey<<BE as Backend>::OwnedBuf, i64>>)>;

    /// The ciphertext and, per subring, its automorphism keys, encrypted and generated on the
    /// reference.
    fn fixtures<BE>(
        module: &Module<BE>,
        layout: &GLWELayout,
        t: &GBFVPlaintextModulus,
        index: usize,
    ) -> (GBFVCiphertextOwned<BE>, Keys<BE>)
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVScaledTraceImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let sk = module.secret(layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(module, 0xC8 + index as u8);
        let pt: GBFVPlaintextOwned<BE> =
            module.plaintext_holding(&Host::pseudo_random(n, 950 + index as u64, 52), layout.base2k.as_usize());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(layout);
        module.encrypt(
            &mut ct,
            &pt,
            &module.prepare_ptxt_mod(t, layout, pt.encoded_k()),
            &sk,
            &mut sources,
        );
        let keys: Keys<BE> = Host::scaled_trace_subrings(t, n)
            .into_iter()
            .map(|subring_n| {
                let galois: Vec<i64> = module.gbfv_scaled_trace_galois_elements(Degree(n as u32), Degree(subring_n as u32));
                (subring_n, module.automorphism_keys_raw(layout, 1, &galois))
            })
            .collect();
        (ct, keys)
    }

    /// The traces into destinations dirtied with `fill`, and in place on a copy of `ct`.
    fn traces<BE>(
        module: &Module<BE>,
        layout: &GLWELayout,
        ct: &GBFVCiphertextOwned<BE>,
        keys: &Keys<BE>,
        fill: u8,
    ) -> Vec<GBFVCiphertextOwned<BE>>
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVScaledTraceImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let (layout, narrow): (GLWELayout, GLWELayout) = (
            *layout,
            GLWELayout {
                k: (5 * CT_BASE2K).into(),
                ..*layout
            },
        );
        let mut res: Vec<GBFVCiphertextOwned<BE>> = Vec::new();
        for (subring_n, keys) in keys {
            let (subring_n, keys) = (*subring_n, module.prepare_automorphism_keys(keys));
            let mut into: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            HostCiphertext::dirty::<BE>(&mut into, fill);
            module.scaled_trace(subring_n, &mut into, ct, &keys, None).unwrap();
            let mut low: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
            HostCiphertext::dirty::<BE>(&mut low, fill);
            module.scaled_trace(subring_n, &mut low, ct, &keys, None).unwrap();
            let mut in_place: GBFVCiphertextOwned<BE> = module.copy_ciphertext(ct);
            module.scaled_trace_assign(subring_n, &mut in_place, &keys).unwrap();
            res.extend([into, low, in_place]);
        }
        res
    }

    let moduli: [GBFVPlaintextModulus; 2] = [GBFVPlaintextModulus::new(&[65_537]).unwrap(), binomial_modulus()];
    for (rank, base2k) in RANK_RADIX {
        let layout: GLWELayout = TestLayouts::ct_in(module_ref.n(), base2k, rank, CT_K);
        for (index, t) in moduli.iter().enumerate() {
            let (ct_ref, keys_ref) = fixtures(module_ref, &layout, t, index);
            let ct_test: GBFVCiphertextOwned<BT> = module_test.transfer_ciphertext::<BR>(&ct_ref);
            let keys_test: Vec<_> = keys_ref
                .iter()
                .map(|(subring_n, keys)| (*subring_n, module_test.transfer_automorphism_keys::<BR>(keys)))
                .collect();
            let got_ref = traces(module_ref, &layout, &ct_ref, &keys_ref, 0x11);
            let got_test = traces(module_test, &layout, &ct_test, &keys_test, 0x77);
            assert_eq!(got_ref.len(), got_test.len());
            for (i, (ct_ref, ct_test)) in got_ref.iter().zip(&got_test).enumerate() {
                assert!(
                    ct_ref.noise().is_none(),
                    "scaled trace: the reference output carries a noise estimate"
                );
                assert!(
                    CiphertextState::of::<BR>(ct_ref) == CiphertextState::of::<BT>(ct_test),
                    "scaled trace: rank={rank}, base2k={base2k}, t={:?}, output {i}",
                    t.ptxt_mod()
                );
            }
        }
    }
}
