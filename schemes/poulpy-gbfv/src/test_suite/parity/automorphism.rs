//! Parity of automorphisms between two backends.

use std::collections::HashMap;

use poulpy_core::layouts::{GLWEAutomorphismKey, GLWELayout, IntPolyInfos, LWEInfos};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextOwned},
    oep::{GBFVAddImpl, GBFVAutomorphismImpl, GBFVEncryptionImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts, TestModuli,
        add::AddTestOps,
        automorphism::AutomorphismTestOps,
        encoding::EncodingTestOps,
        encryption::{
            CT_BASE2K, CT_K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, RANK_RADIX,
        },
        mul::MulTestOps,
    },
};

/// Automorphisms agree on two backends, digit for digit and in their metadata: into a destination
/// of the ciphertext's precision, in place, and into a narrower one from an unnormalized
/// ciphertext. The ciphertext is encrypted and the keys generated once, on the reference, and
/// transferred to the tested backend, which prepares its own: the test is independent of
/// encryption, so it runs under [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite). A
/// plaintext modulus that needs the whole ring is skipped, as only the identity fixes it. Every
/// case runs at rank 1 on 17-bit and 13-bit digits and at rank 2 on 13-bit digits.
pub fn test_gbfv_automorphism_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVAutomorphismImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVAutomorphismImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    /// The ciphertext and its automorphism keys, encrypted and generated on the reference.
    #[allow(clippy::type_complexity)]
    fn fixtures<BE>(
        module: &Module<BE>,
        layout: &GLWELayout,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
    ) -> (GBFVCiphertextOwned<BE>, HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>)
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let sk = module.secret(layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(module, 0x60 + index as u8);
        let pt: GBFVPlaintextOwned<BE> =
            module.plaintext_holding(&Host::pseudo_random(n, 800 + index as u64, 52), layout.base2k.as_usize());
        let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, layout, pt.encoded_k());
        let keys = module.automorphism_keys_raw(layout, 1, &Host::allowed_galois(n, 2 * ptxt_mod.n()));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(layout);
        module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
        (ct, keys)
    }

    /// The images into destinations dirtied with `fill`, and in place on a copy of `ct`.
    fn images<BE>(
        module: &Module<BE>,
        layout: &GLWELayout,
        ptxt_mod: &GBFVPlaintextModulus,
        ct: &GBFVCiphertextOwned<BE>,
        keys: &HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>,
        fill: u8,
    ) -> Vec<GBFVCiphertextOwned<BE>>
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVAutomorphismImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let (layout, narrow): (GLWELayout, GLWELayout) = (
            *layout,
            GLWELayout {
                k: (5 * CT_BASE2K).into(),
                ..*layout
            },
        );
        let galois: Vec<i64> = Host::allowed_galois(n, 2 * ptxt_mod.n());
        let keys = module.prepare_automorphism_keys(keys);
        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.add_into(&mut twice, ct, ct).unwrap();
        let mut res: Vec<GBFVCiphertextOwned<BE>> = Vec::new();
        for g in galois {
            let mut into: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            HostCiphertext::dirty::<BE>(&mut into, fill);
            module.automorphism_into(g, &mut into, ct, &keys).unwrap();
            let mut narrow_into: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
            HostCiphertext::dirty::<BE>(&mut narrow_into, fill);
            module.automorphism_into(g, &mut narrow_into, &twice, &keys).unwrap();
            let mut assign: GBFVCiphertextOwned<BE> = module.copy_ciphertext(ct);
            module.automorphism_assign(g, &mut assign, &keys).unwrap();
            res.extend([into, narrow_into, assign]);
        }
        res
    }

    for (rank, base2k) in RANK_RADIX {
        let layout: GLWELayout = TestLayouts::ct_in(module_ref.n(), base2k, rank, CT_K);
        for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
            // Only the identity, which takes no key, fixes a `t` that needs the whole ring.
            if ptxt_mod.n() == module_ref.n() {
                continue;
            }
            assert!(
                !Host::allowed_galois(module_ref.n(), 2 * ptxt_mod.n()).is_empty(),
                "t={:?}: no Galois element to compare",
                ptxt_mod.ptxt_mod()
            );
            let (ct_ref, keys_ref) = fixtures(module_ref, &layout, ptxt_mod, index);
            let ct_test: GBFVCiphertextOwned<BT> = module_test.transfer_ciphertext::<BR>(&ct_ref);
            let keys_test = module_test.transfer_automorphism_keys::<BR>(&keys_ref);
            let got_ref = images(module_ref, &layout, ptxt_mod, &ct_ref, &keys_ref, 0x11);
            let got_test = images(module_test, &layout, ptxt_mod, &ct_test, &keys_test, 0x77);
            assert_eq!(got_ref.len(), got_test.len());
            for (i, (ct_ref, ct_test)) in got_ref.iter().zip(&got_test).enumerate() {
                assert!(
                    ct_ref.noise().is_none(),
                    "automorphism, image {i}: the reference output carries a noise estimate"
                );
                assert!(
                    CiphertextState::of::<BR>(ct_ref) == CiphertextState::of::<BT>(ct_test),
                    "automorphism: rank={rank}, base2k={base2k}, t={:?}, image {i}",
                    ptxt_mod.ptxt_mod()
                );
            }
        }
    }
}
