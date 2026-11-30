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
        add::add_into,
        encoding::{plaintext_holding, pseudo_random},
        encryption::{
            CT_BASE2K, EncryptionSources, GBFVEncryptionTestModule, ciphertext_state, ct_layout_at, dirty, encrypt,
            encryption_moduli, prepare, secret, transfer_ciphertext,
        },
        keys::{prepare_tensor_key, tensor_key_raw, transfer_tensor_key},
        mul::{
            MUL_K, copy_ciphertext, mul_assign, mul_into, mul_prepared_assign, mul_prepared_into, mul_pt_assign, mul_pt_into,
            prepare_ciphertext, prepare_plaintext, square_assign, square_into,
        },
    },
};

/// Plaintext multiplication agrees on two backends, digit for digit and in its metadata: into a
/// destination of the ciphertext's precision, in place, and into a narrower one from an
/// unnormalized operand. The ciphertext is encrypted once, on the reference, and moved to the
/// tested backend: the test is independent of encryption, so it runs under
/// [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite).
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
    fn operand<BE>(module: &Module<BE>, ptxt_mod: &GBFVPlaintextModulus, index: usize) -> GBFVCiphertextOwned<BE>
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let layout: GLWELayout = ct_layout_at(n, 1, MUL_K);
        let sk = secret(module, &layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(0x40 + index as u8);
        let pt_a: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, index as u64, 52), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt_a.encoded_k());
        let mut ct_a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct_a, &pt_a, &prepared, &sk, &mut sources);
        ct_a
    }

    /// The products into destinations dirtied with `fill`, and in place on a copy of `ct_a`.
    fn products<BE>(
        module: &Module<BE>,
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
        let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout_at(n, 1, MUL_K), ct_layout_at(n, 1, 7 * CT_BASE2K));
        // The operand's plaintext, rebuilt on this backend for the width `t` is prepared at.
        let pt_a: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, index as u64, 52), CT_BASE2K);
        let pt_b: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n / 4, 300 + index as u64, 52), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt_a.encoded_k());
        let pt_b_prepared: GBFVRightOperandPrepared<BE> = prepare_plaintext(module, &pt_b, &prepared);
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        dirty::<BE>(&mut res, fill);
        mul_pt_into(module, &mut res, ct_a, &pt_b_prepared).unwrap();
        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        add_into(module, &mut twice, ct_a, ct_a).unwrap();
        let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        dirty::<BE>(&mut res_narrow, fill);
        mul_pt_into(module, &mut res_narrow, &twice, &pt_b_prepared).unwrap();
        let mut acc: GBFVCiphertextOwned<BE> = copy_ciphertext(module, ct_a);
        mul_pt_assign(module, &mut acc, &pt_b_prepared).unwrap();
        [res, acc, res_narrow]
    }

    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let operand_ref: GBFVCiphertextOwned<BR> = operand(module_ref, ptxt_mod, index);
        let operand_test: GBFVCiphertextOwned<BT> = transfer_ciphertext::<BR, BT>(module_test, &operand_ref);
        let got_ref = products(module_ref, ptxt_mod, index, &operand_ref, 0x11);
        let got_test = products(module_test, ptxt_mod, index, &operand_test, 0x77);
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
                ciphertext_state::<BR>(ct_ref) == ciphertext_state::<BT>(ct_test),
                "mul_pt: t={:?}, {form}",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}

/// Ciphertext multiplication agrees on two backends, digit for digit and in its metadata: into a
/// destination of the operands' precision, in place, into a narrower one from an unnormalized
/// operand, by a prepared ciphertext into and in place, and squaring into and in place. The
/// ciphertexts are encrypted and the tensor key generated once, on the reference, and moved to
/// the tested backend, which prepares its own: the test is independent of encryption, so it runs
/// under [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite).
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
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
    ) -> ([GBFVPlaintextOwned<BE>; 2], GBFVPlaintextModulusPrepared<BE>)
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let pt_a: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, index as u64, 52), CT_BASE2K);
        let pt_b: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 400 + index as u64, 52), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &ct_layout_at(n, 1, MUL_K), pt_a.encoded_k());
        ([pt_a, pt_b], prepared)
    }

    /// The two operands and the tensor key, encrypted and generated on the reference.
    #[allow(clippy::type_complexity)]
    fn fixtures<BE>(
        module: &Module<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
    ) -> ([GBFVCiphertextOwned<BE>; 2], GLWETensorKey<BE::OwnedBuf, i64>)
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let layout: GLWELayout = ct_layout_at(module.n(), 1, MUL_K);
        let sk = secret(module, &layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(0x50 + index as u8);
        let (pts, prepared) = plaintexts(module, ptxt_mod, index);
        let tsk = tensor_key_raw(module, &layout, 1, MUL_K + prepared.t_k().as_usize());
        let cts = pts.each_ref().map(|pt| {
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            encrypt(module, &mut ct, pt, &prepared, &sk, &mut sources);
            ct
        });
        (cts, tsk)
    }

    /// The products into destinations dirtied with `fill`, and in place on copies of the
    /// operands.
    fn products<BE>(
        module: &Module<BE>,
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
        let n: usize = module.n();
        let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout_at(n, 1, MUL_K), ct_layout_at(n, 1, 7 * CT_BASE2K));
        let (_, prepared) = plaintexts(module, ptxt_mod, index);
        let tsk = prepare_tensor_key(module, tsk);
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        dirty::<BE>(&mut res, fill);
        mul_into(module, &mut res, ct_a, ct_b, &prepared, &tsk).unwrap();
        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        add_into(module, &mut twice, ct_a, ct_a).unwrap();
        let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        dirty::<BE>(&mut res_narrow, fill);
        mul_into(module, &mut res_narrow, ct_b, &twice, &prepared, &tsk).unwrap();
        let mut acc: GBFVCiphertextOwned<BE> = copy_ciphertext(module, ct_a);
        mul_assign(module, &mut acc, ct_b, &prepared, &tsk).unwrap();
        let b: GBFVLeftOperandPrepared<BE> = prepare_ciphertext(module, ct_b, &prepared);
        let mut res_prepared: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        dirty::<BE>(&mut res_prepared, fill);
        mul_prepared_into(module, &mut res_prepared, ct_a, &b, &prepared, &tsk).unwrap();
        let mut acc_prepared: GBFVCiphertextOwned<BE> = copy_ciphertext(module, ct_a);
        mul_prepared_assign(module, &mut acc_prepared, &b, &prepared, &tsk).unwrap();
        let mut res_square: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        dirty::<BE>(&mut res_square, fill);
        square_into(module, &mut res_square, ct_a, &prepared, &tsk).unwrap();
        let mut acc_square: GBFVCiphertextOwned<BE> = copy_ciphertext(module, ct_b);
        square_assign(module, &mut acc_square, &prepared, &tsk).unwrap();
        [res, acc, res_narrow, res_prepared, acc_prepared, res_square, acc_square]
    }

    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let (cts_ref, tsk_ref) = fixtures(module_ref, ptxt_mod, index);
        let cts_test = cts_ref.each_ref().map(|ct| transfer_ciphertext::<BR, BT>(module_test, ct));
        let tsk_test = transfer_tensor_key::<BR, BT>(module_test, &tsk_ref);
        let got_ref = products(module_ref, ptxt_mod, index, &cts_ref, &tsk_ref, 0x11);
        let got_test = products(module_test, ptxt_mod, index, &cts_test, &tsk_test, 0x77);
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
                ciphertext_state::<BR>(ct_ref) == ciphertext_state::<BT>(ct_test),
                "mul: t={:?}, {form}",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}
