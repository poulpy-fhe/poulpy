//! Parity of automorphisms between two backends.

use std::collections::HashMap;

use poulpy_core::layouts::{GLWEAutomorphismKey, GLWELayout, IntPolyInfos, LWEInfos};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextOwned},
    oep::{GBFVAddImpl, GBFVAutomorphismImpl, GBFVEncryptionImpl},
    test_suite::helpers::{
        add::add_into,
        automorphism::{allowed_galois, automorphism_assign, automorphism_into},
        encoding::{plaintext_holding, pseudo_random},
        encryption::{
            CT_BASE2K, EncryptionSources, GBFVEncryptionTestModule, automorphism_keys_raw, ciphertext_state, ct_layout,
            ct_layout_at, dirty, encrypt, encryption_moduli, prepare, prepare_automorphism_keys, secret,
            transfer_automorphism_keys, transfer_ciphertext,
        },
        mul::copy_ciphertext,
    },
};

/// Automorphisms agree on two backends, digit for digit and in their metadata: into a
/// destination of the ciphertext's precision, in place, and into a narrower one from an
/// unnormalized ciphertext. The ciphertext is encrypted and the keys generated once, on the
/// reference, and transferred to the tested backend, which prepares its own: the test is independent
/// of encryption, so it runs under [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite).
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
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
    ) -> (GBFVCiphertextOwned<BE>, HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>)
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let layout: GLWELayout = ct_layout(n, 1);
        let sk = secret(module, &layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(0x60 + index as u8);
        let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 800 + index as u64, 52), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt.encoded_k());
        let keys = automorphism_keys_raw(module, &layout, 1, &allowed_galois(n, 2 * ptxt_mod.n()));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources);
        (ct, keys)
    }

    /// The images into destinations dirtied with `fill`, and in place on a copy of `ct`.
    fn images<BE>(
        module: &Module<BE>,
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
        let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout(n, 1), ct_layout_at(n, 1, 5 * CT_BASE2K));
        let galois: Vec<i64> = allowed_galois(n, 2 * ptxt_mod.n());
        let keys = prepare_automorphism_keys(module, keys);
        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        add_into(module, &mut twice, ct, ct).unwrap();
        let mut res: Vec<GBFVCiphertextOwned<BE>> = Vec::new();
        for g in galois {
            let mut into: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            dirty::<BE>(&mut into, fill);
            automorphism_into(module, g, &mut into, ct, &keys).unwrap();
            let mut narrow_into: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
            dirty::<BE>(&mut narrow_into, fill);
            automorphism_into(module, g, &mut narrow_into, &twice, &keys).unwrap();
            let mut assign: GBFVCiphertextOwned<BE> = copy_ciphertext(module, ct);
            automorphism_assign(module, g, &mut assign, &keys).unwrap();
            res.extend([into, narrow_into, assign]);
        }
        res
    }

    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let (ct_ref, keys_ref) = fixtures(module_ref, ptxt_mod, index);
        let ct_test: GBFVCiphertextOwned<BT> = transfer_ciphertext::<BR, BT>(module_test, &ct_ref);
        let keys_test = transfer_automorphism_keys::<BR, BT>(module_test, &keys_ref);
        let got_ref = images(module_ref, ptxt_mod, &ct_ref, &keys_ref, 0x11);
        let got_test = images(module_test, ptxt_mod, &ct_test, &keys_test, 0x77);
        assert_eq!(got_ref.len(), got_test.len());
        for (i, (ct_ref, ct_test)) in got_ref.iter().zip(&got_test).enumerate() {
            assert!(
                ct_ref.noise().is_none(),
                "automorphism, image {i}: the reference output carries a noise estimate"
            );
            assert!(
                ciphertext_state::<BR>(ct_ref) == ciphertext_state::<BT>(ct_test),
                "automorphism: t={:?}, image {i}",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}
