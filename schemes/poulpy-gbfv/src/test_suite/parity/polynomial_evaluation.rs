//! Parity of polynomial evaluation between two backends.

use poulpy_core::layouts::{GLWETensorKey, LWEInfos, Parity};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    api::{GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory},
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulusPreparedInfos, GBFVPolynomialPrepared},
    oep::{GBFVAddImpl, GBFVEncodingImpl, GBFVEncryptionImpl, GBFVMulImpl, GBFVPolynomialEvaluationImpl},
    test_suite::helpers::{
        encryption::{
            EncryptionSources, GBFVEncryptionTestModule, ciphertext_state, ct_layout_at, dirty, prepare_tensor_key,
            tensor_key_raw, transfer_ciphertext, transfer_tensor_key,
        },
        polynomial_evaluation::{
            DigitRemovalCase, POLY_K, digit_removal_case, digit_removal_moduli, digit_removal_plain, evaluate_polynomial,
            prepare_polynomial,
        },
    },
};

/// Polynomial evaluation agrees on two backends, digit for digit and in its metadata: the
/// digit removal polynomial, composed with a ring element, evaluated at a GBFV ciphertext under
/// `t = (X^32 - 2)^2`. The ciphertext is encrypted and the tensor key generated once, on the
/// reference, and transferred to the tested backend, which prepares its own: the test is independent
/// of encryption, so it runs under [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite).
pub fn test_gbfv_polynomial_eval_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    BT: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    BR: GBFVPolynomialEvaluationImpl,
    Module<BR>: GBFVEncryptionTestModule<BR> + GBFVPolynomialEvaluationOps<BR> + GBFVPolynomialPreparedFactory<BR>,
    BT: GBFVPolynomialEvaluationImpl,
    Module<BT>: GBFVEncryptionTestModule<BT> + GBFVPolynomialEvaluationOps<BT> + GBFVPolynomialPreparedFactory<BT>,
{
    /// The evaluation at `ct` into a destination dirtied with `fill`.
    fn evaluated<BE>(
        module: &Module<BE>,
        ct: &GBFVCiphertextOwned<BE>,
        tsk: &GLWETensorKey<BE::OwnedBuf, i64>,
        fill: u8,
    ) -> GBFVCiphertextOwned<BE>
    where
        BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
        BE: GBFVPolynomialEvaluationImpl,
        Module<BE>: GBFVEncryptionTestModule<BE> + GBFVPolynomialEvaluationOps<BE> + GBFVPolynomialPreparedFactory<BE>,
    {
        let [_, (_, t0, t)] = digit_removal_moduli();
        let (plain, _) = digit_removal_plain(module, &t0, &t, 970);
        let tsk = prepare_tensor_key(module, tsk);
        let poly: GBFVPolynomialPrepared<BE> =
            prepare_polynomial(module, &plain.f, Some(&plain.el), Parity::Odd, &plain.prepared).unwrap();
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(ct);
        dirty::<BE>(&mut res, fill);
        evaluate_polynomial(module, &mut res, ct, &poly, &plain.prepared, &tsk).unwrap();
        res
    }

    // The ciphertext and the tensor key, encrypted and generated on the reference.
    let [_, (_, t0, t)] = digit_removal_moduli();
    let mut sources: EncryptionSources = EncryptionSources::new(0x70);
    let case: DigitRemovalCase<BR> = digit_removal_case(module_ref, &t0, &t, 970, &mut sources);
    // The tensor key of the case, unprepared: the same seed and layout.
    let tsk_ref = tensor_key_raw(
        module_ref,
        &ct_layout_at(512, 1, POLY_K),
        1,
        POLY_K + case.prepared.t_k().as_usize(),
    );
    let ct_test: GBFVCiphertextOwned<BT> = transfer_ciphertext::<BR, BT>(module_test, &case.ct);
    let tsk_test = transfer_tensor_key::<BR, BT>(module_test, &tsk_ref);
    let got_ref: GBFVCiphertextOwned<BR> = evaluated(module_ref, &case.ct, &tsk_ref, 0x11);
    assert!(
        got_ref.noise().is_none(),
        "polynomial evaluation: the reference output carries a noise estimate"
    );
    assert!(
        ciphertext_state::<BR>(&got_ref) == ciphertext_state::<BT>(&evaluated(module_test, &ct_test, &tsk_test, 0x77)),
        "polynomial evaluation differs between the backends"
    );
}
