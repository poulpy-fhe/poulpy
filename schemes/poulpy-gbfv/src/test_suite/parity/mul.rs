//! Parity of multiplications between two backends.

use poulpy_core::layouts::{GLWELayout, GLWETensorKey, IntPolyInfos, LWEInfos};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVLeftOperandPrepared, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared,
        GBFVPlaintextModulusPreparedInfos, GBFVPlaintextOwned, GBFVRightOperandPrepared,
    },
    oep::{GBFVAddImpl, GBFVEncryptionImpl, GBFVMulImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts, TestModuli,
        add::AddTestOps,
        encoding::EncodingTestOps,
        encryption::{CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, RANK_RADIX},
        mul::{MUL_K, MulTestOps},
    },
};

/// Plaintext multiplication agrees on two backends, digit for digit and in its metadata: into a
/// destination of the ciphertext's precision, in place, and into a narrower one from an
/// unnormalized operand. The ciphertext is encrypted once, on the reference, and transferred to the
/// tested backend: the test is independent of encryption, so it runs under
/// [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite). Every case runs at rank 1 on 17-bit
/// and 13-bit digits and at rank 2 on 13-bit digits.
pub fn test_gbfv_mul_pt_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    /// The ciphertext operand, encrypted on the reference.
    fn operand<BE>(
        module: &Module<BE>,
        layout: &GLWELayout,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
    ) -> GBFVCiphertextOwned<BE>
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let layout: GLWELayout = *layout;
        let sk = module.secret(&layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(module, 0x40 + index as u8);
        let pt_a: GBFVPlaintextOwned<BE> =
            module.plaintext_holding(&Host::pseudo_random(n, index as u64, 52), layout.base2k.as_usize());
        let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &layout, pt_a.encoded_k());
        let mut ct_a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(&mut ct_a, &pt_a, &prepared, &sk, &mut sources);
        ct_a
    }

    /// The products into destinations dirtied with `fill`, and in place on a copy of `ct_a`.
    fn products<BE>(
        module: &Module<BE>,
        layout: &GLWELayout,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
        ct_a: &GBFVCiphertextOwned<BE>,
        fill: u8,
    ) -> [GBFVCiphertextOwned<BE>; 3]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let (layout, narrow): (GLWELayout, GLWELayout) = (
            *layout,
            GLWELayout {
                k: (7 * CT_BASE2K).into(),
                ..*layout
            },
        );
        // The operand's plaintext, rebuilt on this backend for the width `t` is prepared at.
        let pt_a: GBFVPlaintextOwned<BE> =
            module.plaintext_holding(&Host::pseudo_random(n, index as u64, 52), layout.base2k.as_usize());
        let pt_b: GBFVPlaintextOwned<BE> =
            module.plaintext_holding(&Host::pseudo_random(n / 4, 300 + index as u64, 52), layout.base2k.as_usize());
        let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &layout, pt_a.encoded_k());
        let pt_b_prepared: GBFVRightOperandPrepared<BE> = module.prepare_plaintext(&pt_b, &prepared);
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        HostCiphertext::dirty::<BE>(&mut res, fill);
        module.mul_pt_into(&mut res, ct_a, &pt_b_prepared).unwrap();
        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.add_into(&mut twice, ct_a, ct_a).unwrap();
        let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        HostCiphertext::dirty::<BE>(&mut res_narrow, fill);
        module.mul_pt_into(&mut res_narrow, &twice, &pt_b_prepared).unwrap();
        let mut acc: GBFVCiphertextOwned<BE> = module.copy_ciphertext(ct_a);
        module.mul_pt_assign(&mut acc, &pt_b_prepared).unwrap();
        [res, acc, res_narrow]
    }

    for (rank, base2k) in RANK_RADIX {
        let layout: GLWELayout = TestLayouts::ct_in(module_ref.n(), base2k, rank, MUL_K);
        for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
            let operand_ref: GBFVCiphertextOwned<BR> = operand(module_ref, &layout, ptxt_mod, index);
            let operand_test: GBFVCiphertextOwned<BT> = module_test.transfer_ciphertext::<BR>(&operand_ref);
            let got_ref = products(module_ref, &layout, ptxt_mod, index, &operand_ref, 0x11);
            let got_test = products(module_test, &layout, ptxt_mod, index, &operand_test, 0x77);
            for ((ct_ref, ct_test), form) in got_ref
                .iter()
                .zip(&got_test)
                .zip(["into", "assign", "into a narrower destination"])
            {
                assert!(
                    ct_ref.noise().is_none(),
                    "mul_pt, {form}: the reference output carries a noise estimate"
                );
                assert!(
                    CiphertextState::of::<BR>(ct_ref) == CiphertextState::of::<BT>(ct_test),
                    "mul_pt: rank={rank}, base2k={base2k}, t={:?}, {form}",
                    ptxt_mod.ptxt_mod()
                );
            }
        }
    }
}

/// Ciphertext multiplication agrees on two backends, digit for digit and in its metadata: into a
/// destination of the operands' precision, in place, into a narrower one from an unnormalized
/// operand, by a prepared ciphertext into and in place, and squaring into and in place. The
/// ciphertexts are encrypted and the tensor key generated once, on the reference, and transferred
/// to the tested backend, which prepares its own: the test is independent of encryption, so it runs
/// under [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite). Every case runs at rank 1 on
/// 17-bit and 13-bit digits, the only rank the product supports.
pub fn test_gbfv_mul_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    /// The plaintexts of the two operands, and `t` prepared for them.
    fn plaintexts<BE>(
        module: &Module<BE>,
        layout: &GLWELayout,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
    ) -> ([GBFVPlaintextOwned<BE>; 2], GBFVPlaintextModulusPrepared<BE>)
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let pt_a: GBFVPlaintextOwned<BE> =
            module.plaintext_holding(&Host::pseudo_random(n, index as u64, 52), layout.base2k.as_usize());
        let pt_b: GBFVPlaintextOwned<BE> =
            module.plaintext_holding(&Host::pseudo_random(n, 400 + index as u64, 52), layout.base2k.as_usize());
        let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, layout, pt_a.encoded_k());
        ([pt_a, pt_b], prepared)
    }

    /// The two operands and the tensor key, encrypted and generated on the reference.
    #[allow(clippy::type_complexity)]
    fn fixtures<BE>(
        module: &Module<BE>,
        layout: &GLWELayout,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
    ) -> ([GBFVCiphertextOwned<BE>; 2], GLWETensorKey<BE::OwnedBuf, i64>)
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let sk = module.secret(layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(module, 0x50 + index as u8);
        let (pts, prepared) = plaintexts(module, layout, ptxt_mod, index);
        let tsk = module.tensor_key_raw(layout, 1, MUL_K + prepared.t_k().as_usize());
        let cts = pts.each_ref().map(|pt| {
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(layout);
            module.encrypt(&mut ct, pt, &prepared, &sk, &mut sources);
            ct
        });
        (cts, tsk)
    }

    /// The products into destinations dirtied with `fill`, and in place on copies of the
    /// operands.
    fn products<BE>(
        module: &Module<BE>,
        layout: &GLWELayout,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
        [ct_a, ct_b]: &[GBFVCiphertextOwned<BE>; 2],
        tsk: &GLWETensorKey<BE::OwnedBuf, i64>,
        fill: u8,
    ) -> [GBFVCiphertextOwned<BE>; 7]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let (layout, narrow): (GLWELayout, GLWELayout) = (
            *layout,
            GLWELayout {
                k: (7 * CT_BASE2K).into(),
                ..*layout
            },
        );
        let (_, prepared) = plaintexts(module, &layout, ptxt_mod, index);
        let tsk = module.prepare_tensor_key(tsk);
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        HostCiphertext::dirty::<BE>(&mut res, fill);
        module.mul_into(&mut res, ct_a, ct_b, &prepared, &tsk).unwrap();
        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.add_into(&mut twice, ct_a, ct_a).unwrap();
        let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        HostCiphertext::dirty::<BE>(&mut res_narrow, fill);
        module.mul_into(&mut res_narrow, ct_b, &twice, &prepared, &tsk).unwrap();
        let mut acc: GBFVCiphertextOwned<BE> = module.copy_ciphertext(ct_a);
        module.mul_assign(&mut acc, ct_b, &prepared, &tsk).unwrap();
        let b: GBFVLeftOperandPrepared<BE> = module.prepare_ciphertext(ct_b, &prepared);
        let mut res_prepared: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        HostCiphertext::dirty::<BE>(&mut res_prepared, fill);
        module
            .mul_prepared_into(&mut res_prepared, ct_a, &b, &prepared, &tsk)
            .unwrap();
        let mut acc_prepared: GBFVCiphertextOwned<BE> = module.copy_ciphertext(ct_a);
        module.mul_prepared_assign(&mut acc_prepared, &b, &prepared, &tsk).unwrap();
        let mut res_square: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        HostCiphertext::dirty::<BE>(&mut res_square, fill);
        module.square_into(&mut res_square, ct_a, &prepared, &tsk).unwrap();
        let mut acc_square: GBFVCiphertextOwned<BE> = module.copy_ciphertext(ct_b);
        module.square_assign(&mut acc_square, &prepared, &tsk).unwrap();
        [res, acc, res_narrow, res_prepared, acc_prepared, res_square, acc_square]
    }

    for (rank, base2k) in RANK_RADIX.into_iter().filter(|(rank, _)| *rank == 1) {
        let layout: GLWELayout = TestLayouts::ct_in(module_ref.n(), base2k, rank, MUL_K);
        for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
            let (cts_ref, tsk_ref) = fixtures(module_ref, &layout, ptxt_mod, index);
            let cts_test = cts_ref.each_ref().map(|ct| module_test.transfer_ciphertext::<BR>(ct));
            let tsk_test = module_test.transfer_tensor_key::<BR>(&tsk_ref);
            let got_ref = products(module_ref, &layout, ptxt_mod, index, &cts_ref, &tsk_ref, 0x11);
            let got_test = products(module_test, &layout, ptxt_mod, index, &cts_test, &tsk_test, 0x77);
            for ((ct_ref, ct_test), form) in got_ref.iter().zip(&got_test).zip([
                "into",
                "assign",
                "into a narrower destination",
                "prepared into",
                "prepared assign",
                "square into",
                "square assign",
            ]) {
                assert!(
                    ct_ref.noise().is_none(),
                    "mul, {form}: the reference output carries a noise estimate"
                );
                assert!(
                    CiphertextState::of::<BR>(ct_ref) == CiphertextState::of::<BT>(ct_test),
                    "mul: rank={rank}, base2k={base2k}, t={:?}, {form}",
                    ptxt_mod.ptxt_mod()
                );
            }
        }
    }
}
