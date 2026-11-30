//! Parity of bootstrapping between two backends.

use dashu_int::UBig;
use poulpy_core::{layouts::TorusPrecision, test_suite::with_scratch};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    api::{
        GBFVBootstrappingOps, GBFVLinearTransformationHostOps, GBFVLinearTransformationOps, GBFVMulOps,
        GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory,
    },
    bootstrapping::polynomial::LutSymmetry,
    layouts::{GBFVBootstrappingLevels, GBFVBootstrappingVariant, GBFVCiphertextOwned},
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl, GBFVPolynomialEvaluationImpl},
    test_suite::helpers::{
        bootstrapping::{
            TestBootstrapping, bootstrapped_slots, bootstrapping_input, magma_field_variant, small_bootstrapping_and_keys,
            small_bootstrapping_with_keys, small_levels, transfer_key_set,
        },
        encryption::{GBFVEncryptionTestModule, ciphertext_state, transfer_ciphertext},
    },
};

/// Ring and field bootstrapping give the same bits on two backends, at small parameters (4
/// slots in the subring of degree 64, ring bootstrapping with deferred SlotToCoeff stages),
/// without a precision schedule and on the schedule of the small-parameter tests (the polynomial
/// with its precision drop included), and the reference's decrypt to the expected slots. The
/// keys are generated and the input encrypted once, on the reference, and moved to the tested
/// backend, which prepares its own keys and setup and never holds the secret.
pub fn test_gbfv_bootstrap_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>
        + GBFVLinearTransformationHostOps<BR>
        + GBFVLinearTransformationOps<BR>
        + GBFVPolynomialEvaluationOps<BR>
        + GBFVPolynomialPreparedFactory<BR>
        + GBFVMulOps<BR>
        + GBFVBootstrappingOps<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>
        + GBFVLinearTransformationHostOps<BT>
        + GBFVLinearTransformationOps<BT>
        + GBFVPolynomialEvaluationOps<BT>
        + GBFVPolynomialPreparedFactory<BT>
        + GBFVMulOps<BT>
        + GBFVBootstrappingOps<BT>,
{
    /// The bootstrappings of `ct` without and on the schedule; `expected` checks their slots on
    /// the side that holds the secret.
    fn run<BE>(
        module: &Module<BE>,
        mut boot: TestBootstrapping<BE>,
        variant: &GBFVBootstrappingVariant,
        ct: &GBFVCiphertextOwned<BE>,
        expected: Option<&[UBig]>,
    ) -> [GBFVCiphertextOwned<BE>; 2]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>
            + GBFVLinearTransformationHostOps<BE>
            + GBFVLinearTransformationOps<BE>
            + GBFVPolynomialEvaluationOps<BE>
            + GBFVPolynomialPreparedFactory<BE>
            + GBFVMulOps<BE>
            + GBFVBootstrappingOps<BE>,
    {
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, ct);
        let nb: usize = boot.setup.nb_slots();
        if let Some(expected) = expected {
            assert_eq!(boot.slots(module, &out, nb), expected, "{variant:?}: the bootstrapped slots");
        }

        let levels: GBFVBootstrappingLevels =
            small_levels(matches!(variant, GBFVBootstrappingVariant::Ring { .. }), false, boot.sparse_k);
        boot.prepared = with_scratch::<BE, _>(
            boot.setup.prepare_with_levels_tmp_bytes(module, &boot.layout, &levels),
            |scratch| boot.setup.prepare_with_levels(module, &boot.layout, &levels, scratch),
        )
        .unwrap();
        let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
        let leveled: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, ct, out_k);
        if let Some(expected) = expected {
            assert_eq!(
                boot.slots(module, &leveled, nb),
                expected,
                "{variant:?}: the slots bootstrapped on the schedule"
            );
        }
        [out, leveled]
    }

    let p: UBig = UBig::from(65_537u32);
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
    ] {
        let vector: Vec<UBig> = bootstrapping_input(&variant, 4, &p, 0x92);
        let (boot_ref, set_ref) = small_bootstrapping_and_keys(module_ref, 64, &[1, 1, 2], &[2, 1, 1], variant.clone());
        let ct_ref: GBFVCiphertextOwned<BR> = boot_ref.encrypt(module_ref, &vector, 0x93);
        let expected: Vec<UBig> = bootstrapped_slots(&variant, &vector, boot_ref.moduli.encoder().characteristic());
        let set_test = transfer_key_set::<BR, BT>(module_test, &set_ref);
        let boot_test: TestBootstrapping<BT> =
            small_bootstrapping_with_keys(module_test, 64, &[1, 1, 2], &[2, 1, 1], variant.clone(), &set_test);
        let ct_test: GBFVCiphertextOwned<BT> = transfer_ciphertext::<BR, BT>(module_test, &ct_ref);
        let got_ref = run(module_ref, boot_ref, &variant, &ct_ref, Some(&expected));
        let got_test = run(module_test, boot_test, &variant, &ct_test, None);
        for (form, (ref_ct, test_ct)) in ["without a schedule", "on the schedule"]
            .iter()
            .zip(got_ref.iter().zip(&got_test))
        {
            assert!(
                ciphertext_state::<BR>(ref_ct) == ciphertext_state::<BT>(test_ct),
                "{variant:?}, {form}: the backends differ"
            );
        }
    }
}
