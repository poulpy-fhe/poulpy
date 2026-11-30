//! Parity of additions between two backends.

use poulpy_core::layouts::{GLWELayout, IntPolyInfos, LWEInfos};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextOwned},
    oep::{GBFVAddImpl, GBFVEncryptionImpl},
    test_suite::helpers::{
        add::{add_into, add_pt_into, scale_plaintext},
        encoding::{plaintext_holding, pseudo_random},
        encryption::{
            CT_BASE2K, EncryptionSources, GBFVEncryptionTestModule, ciphertext_state, ct_layout, ct_layout_at, dirty, encrypt,
            encryption_moduli, prepare, secret, transfer_ciphertext,
        },
    },
};

/// Ciphertext and plaintext addition agree on two backends, digit for digit and in their
/// metadata, into a destination of the operands' precision and into a narrower one from an
/// unnormalized operand. The ciphertexts are encrypted once, on the reference, and transferred to the
/// tested backend: the test is independent of encryption, so it runs under
/// [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite).
pub fn test_gbfv_add_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    /// The two operands, encrypted on the reference.
    fn operands<BE>(module: &Module<BE>, ptxt_mod: &GBFVPlaintextModulus, index: usize) -> [GBFVCiphertextOwned<BE>; 2]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let layout: GLWELayout = ct_layout(n, 1);
        let sk = secret(module, &layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(0x30 + index as u8);
        [0u64, 100].map(|seed| {
            let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, seed + index as u64, 52), CT_BASE2K);
            let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt.encoded_k());
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources);
            ct
        })
    }

    /// The sums into destinations dirtied with `fill`.
    fn sums<BE>(
        module: &Module<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
        [ct_a, ct_b]: &[GBFVCiphertextOwned<BE>; 2],
        fill: u8,
    ) -> [GBFVCiphertextOwned<BE>; 4]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout(n, 1), ct_layout_at(n, 1, 5 * CT_BASE2K));
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        dirty::<BE>(&mut res, fill);
        add_into(module, &mut res, ct_a, ct_b).unwrap();
        let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        dirty::<BE>(&mut res_narrow, fill);
        add_into(module, &mut res_narrow, &res, ct_a).unwrap();
        let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n / 4, 200 + index as u64, 52), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt.encoded_k());
        let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &narrow, pt.encoded_k());
        let mut res_pt: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        dirty::<BE>(&mut res_pt, fill);
        add_pt_into(module, &mut res_pt, ct_a, &scale_plaintext(module, &pt, &prepared)).unwrap();
        let mut res_pt_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        dirty::<BE>(&mut res_pt_narrow, fill);
        add_pt_into(
            module,
            &mut res_pt_narrow,
            &res,
            &scale_plaintext(module, &pt, &prepared_narrow),
        )
        .unwrap();
        [res, res_narrow, res_pt, res_pt_narrow]
    }

    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let operands_ref = operands(module_ref, ptxt_mod, index);
        let operands_test = operands_ref
            .each_ref()
            .map(|ct| transfer_ciphertext::<BR, BT>(module_test, ct));
        let got_ref = sums(module_ref, ptxt_mod, index, &operands_ref, 0x11);
        let got_test = sums(module_test, ptxt_mod, index, &operands_test, 0x77);
        for ((ct_ref, ct_test), form) in got_ref.iter().zip(&got_test).zip([
            "into",
            "into a narrower destination",
            "plaintext into",
            "plaintext into a narrower destination",
        ]) {
            assert!(
                ct_ref.noise().is_none(),
                "add, {form}: the reference output carries a noise estimate"
            );
            assert!(
                ciphertext_state::<BR>(ct_ref) == ciphertext_state::<BT>(ct_test),
                "add: t={:?}, {form}",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}
