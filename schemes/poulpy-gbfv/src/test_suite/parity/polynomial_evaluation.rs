//! Parity of polynomial evaluation between two backends.

use dashu_int::IBig;
use poulpy_core::layouts::{GLWELayout, GLWETensorKey, LWEInfos, Parity, TorusPrecision};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    api::{GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory},
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulus, GBFVPlaintextModulusPreparedInfos, GBFVPolynomialPrepared,
    },
    oep::{GBFVAddImpl, GBFVEncodingImpl, GBFVEncryptionImpl, GBFVMulImpl, GBFVPolynomialEvaluationImpl},
    test_suite::helpers::{
        HostCiphertext, TestLayouts, TestModuli,
        encryption::{CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule},
        polynomial_evaluation::{DigitRemovalPlain, POLY_K, PolynomialEvaluationTestOps},
    },
};

/// A polynomial of the parity tests: the constant added to the digit removal polynomial, whether
/// it is composed with the ring element of the fixtures, its parity and its precision drop.
#[derive(Clone, Copy)]
struct PolynomialCase {
    constant: i64,
    el: bool,
    parity: Parity,
    drop: u32,
}

/// Polynomial evaluation agrees on two backends, digit for digit and in its metadata, over the
/// cases of the noise suite: the digit removal polynomial, odd, and it plus 7, of full parity,
/// each alone and composed with a ring element, under the BFV modulus `t = p^2` and the GBFV
/// modulus `t = (X^32 - 2)^2`, and the odd one composed with a ring element with a precision drop
/// of 4 bits, whose digits differ from those of the same evaluation without a drop. Each backend builds the plaintext fixtures and precomputes the polynomial from the
/// same host values; the ciphertext is encrypted and the tensor key generated once per modulus,
/// on the reference, and transferred to the tested backend, which prepares its own: the test is
/// independent of encryption, so it runs under
/// [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite).
pub fn test_gbfv_eval_poly_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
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
    /// The evaluation of `case` of the fixtures of `t0`, `t` and `seed`, built here, at `ct` with
    /// `tsk`, prepared here, into a destination dirtied with `fill`.
    fn evaluated<BE>(
        module: &Module<BE>,
        (t0, t, seed): (&GBFVPlaintextModulus, &GBFVPlaintextModulus, u64),
        case: PolynomialCase,
        ct: &GBFVCiphertextOwned<BE>,
        tsk: &GLWETensorKey<BE::OwnedBuf, i64>,
        fill: u8,
    ) -> GBFVCiphertextOwned<BE>
    where
        BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
        BE: GBFVPolynomialEvaluationImpl,
        Module<BE>: GBFVEncryptionTestModule<BE> + GBFVPolynomialEvaluationOps<BE> + GBFVPolynomialPreparedFactory<BE>,
    {
        let (plain, _) = DigitRemovalPlain::new(module, t0, t, seed);
        let tsk = module.prepare_tensor_key(tsk);
        let mut coeffs: Vec<IBig> = plain.f.clone();
        coeffs[0] += case.constant;
        let mut poly: GBFVPolynomialPrepared<BE> = module
            .prepare_polynomial(&coeffs, case.el.then_some(&plain.el), case.parity, &plain.prepared)
            .unwrap();
        poly.set_level_drop(TorusPrecision(case.drop));
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(ct);
        HostCiphertext::dirty::<BE>(&mut res, fill);
        module
            .evaluate_polynomial(&mut res, ct, &poly, &plain.prepared, &tsk)
            .unwrap();
        res
    }

    let layout: GLWELayout = TestLayouts::ct_at(512, 1, POLY_K);
    let mut sources: EncryptionSources = EncryptionSources::new(module_ref, 0x70);
    let sk = module_ref.secret(&layout, 1);
    for (index, (label, t0, t)) in TestModuli::digit_removal().iter().enumerate() {
        let seed: u64 = 970 + 10 * index as u64;
        // The ciphertext and the tensor key, encrypted and generated on the reference.
        let (plain, pt) = DigitRemovalPlain::new(module_ref, t0, t, seed);
        let mut ct_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&layout);
        module_ref.encrypt(&mut ct_ref, &pt, &plain.prepared, &sk, &mut sources);
        let tsk_ref = module_ref.tensor_key_raw(&layout, 1, POLY_K + plain.prepared.t_k().as_usize());
        let ct_test: GBFVCiphertextOwned<BT> = module_test.transfer_ciphertext::<BR>(&ct_ref);
        let tsk_test = module_test.transfer_tensor_key::<BR>(&tsk_ref);
        // The reference's output of each case without a drop, which the same case with one must differ from.
        let mut undropped: Vec<(PolynomialCase, CiphertextState)> = Vec::new();
        for (case, form) in [
            ((0, false, Parity::Odd, 0), "digit removal, odd"),
            ((7, false, Parity::Full, 0), "digit removal plus 7, full parity"),
            ((0, true, Parity::Odd, 0), "el times digit removal, odd"),
            ((7, true, Parity::Full, 0), "el times digit removal plus 7, full parity"),
            ((0, true, Parity::Odd, 4), "el times digit removal, odd, a drop of 4 bits"),
        ] {
            let (constant, el, parity, drop) = case;
            let case: PolynomialCase = PolynomialCase {
                constant,
                el,
                parity,
                drop,
            };
            let got_ref: GBFVCiphertextOwned<BR> = evaluated(module_ref, (t0, t, seed), case, &ct_ref, &tsk_ref, 0x11);
            assert!(
                got_ref.noise().is_none(),
                "{label}, {form}: the reference output carries a noise estimate"
            );
            let state_ref: CiphertextState = CiphertextState::of::<BR>(&got_ref);
            assert!(
                state_ref == CiphertextState::of::<BT>(&evaluated(module_test, (t0, t, seed), case, &ct_test, &tsk_test, 0x77)),
                "{label}, {form}: polynomial evaluation differs between the backends"
            );
            if case.drop == 0 {
                undropped.push((case, state_ref));
            } else {
                let (_, without) = undropped
                    .iter()
                    .find(|(other, _)| other.constant == case.constant && other.el == case.el && other.parity == case.parity)
                    .expect("each case with a drop follows the same case without one");
                assert!(
                    state_ref != *without,
                    "{label}, {form}: the reference ignores the drop, its digits are those without one"
                );
            }
        }
    }
}
