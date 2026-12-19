//! Parity of additions between two backends.

use poulpy_core::layouts::{GLWELayout, IntPolyInfos, LWEInfos};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextOwned},
    oep::{GBFVAddImpl, GBFVEncryptionImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts, TestModuli,
        add::AddTestOps,
        encoding::EncodingTestOps,
        encryption::{
            CT_BASE2K, CT_K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, RANK_RADIX,
        },
        mul::MulTestOps,
    },
};

/// Ciphertext and plaintext addition agree on two backends, digit for digit and in their metadata,
/// into a destination of the operands' precision, into a narrower one from an unnormalized operand
/// and in place. The ciphertexts are encrypted once, on the reference, and transferred to the
/// tested backend: the test is independent of encryption, so it runs under
/// [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite). Every case runs at rank 1 on 17-bit
/// and 13-bit digits and at rank 2 on 13-bit digits.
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
    fn operands<BE>(
        module: &Module<BE>,
        layout: &GLWELayout,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
    ) -> [GBFVCiphertextOwned<BE>; 2]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let sk = module.secret(layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(module, 0x30 + index as u8);
        [0u64, 100].map(|seed| {
            let pt: GBFVPlaintextOwned<BE> =
                module.plaintext_holding(&Host::pseudo_random(n, seed + index as u64, 52), layout.base2k.as_usize());
            let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, layout, pt.encoded_k());
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(layout);
            module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
            ct
        })
    }

    /// The sums into destinations dirtied with `fill`.
    fn sums<BE>(
        module: &Module<BE>,
        layout: &GLWELayout,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
        [ct_a, ct_b]: &[GBFVCiphertextOwned<BE>; 2],
        fill: u8,
    ) -> [GBFVCiphertextOwned<BE>; 6]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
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
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        HostCiphertext::dirty::<BE>(&mut res, fill);
        module.add_into(&mut res, ct_a, ct_b).unwrap();
        let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        HostCiphertext::dirty::<BE>(&mut res_narrow, fill);
        module.add_into(&mut res_narrow, &res, ct_a).unwrap();
        let pt: GBFVPlaintextOwned<BE> =
            module.plaintext_holding(&Host::pseudo_random(n / 4, 200 + index as u64, 52), layout.base2k.as_usize());
        let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &layout, pt.encoded_k());
        let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &narrow, pt.encoded_k());
        let scaled = module.scale_plaintext(&pt, &prepared);
        let mut res_pt: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        HostCiphertext::dirty::<BE>(&mut res_pt, fill);
        module.add_pt_into(&mut res_pt, ct_a, &scaled).unwrap();
        let mut acc: GBFVCiphertextOwned<BE> = module.copy_ciphertext(ct_a);
        module.add_assign(&mut acc, ct_b).unwrap();
        let mut acc_pt: GBFVCiphertextOwned<BE> = module.copy_ciphertext(ct_a);
        module.add_pt_assign(&mut acc_pt, &scaled).unwrap();
        let mut res_pt_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        HostCiphertext::dirty::<BE>(&mut res_pt_narrow, fill);
        module
            .add_pt_into(&mut res_pt_narrow, &res, &module.scale_plaintext(&pt, &prepared_narrow))
            .unwrap();
        [res, res_narrow, res_pt, res_pt_narrow, acc, acc_pt]
    }

    for (rank, base2k) in RANK_RADIX {
        let layout: GLWELayout = TestLayouts::ct_in(module_ref.n(), base2k, rank, CT_K);
        for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
            let operands_ref = operands(module_ref, &layout, ptxt_mod, index);
            let operands_test = operands_ref.each_ref().map(|ct| module_test.transfer_ciphertext::<BR>(ct));
            let got_ref = sums(module_ref, &layout, ptxt_mod, index, &operands_ref, 0x11);
            let got_test = sums(module_test, &layout, ptxt_mod, index, &operands_test, 0x77);
            for ((ct_ref, ct_test), form) in got_ref.iter().zip(&got_test).zip([
                "into",
                "into a narrower destination",
                "plaintext into",
                "plaintext into a narrower destination",
                "in place",
                "plaintext in place",
            ]) {
                assert!(
                    ct_ref.noise().is_none(),
                    "add, {form}: the reference output carries a noise estimate"
                );
                assert!(
                    CiphertextState::of::<BR>(ct_ref) == CiphertextState::of::<BT>(ct_test),
                    "add: rank={rank}, base2k={base2k}, t={:?}, {form}",
                    ptxt_mod.ptxt_mod()
                );
            }
        }
    }
}
