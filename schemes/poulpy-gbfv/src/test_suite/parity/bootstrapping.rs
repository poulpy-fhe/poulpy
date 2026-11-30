//! Parity of bootstrapping between two backends.

use dashu_int::UBig;
use poulpy_core::{layouts::TorusPrecision, test_suite::with_scratch};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    bootstrapping::polynomial::LutSymmetry,
    layouts::{GBFVBootstrappingLevels, GBFVBootstrappingVariant, GBFVCiphertextOwned},
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        bootstrapping::{
            GBFVBootstrappingTestModule, TestBootstrapping, bootstrapped_slots, bootstrapping_input, magma_field_variant,
            small_bootstrapping_and_keys, small_bootstrapping_with_keys, transfer_key_set,
        },
        encryption::{CiphertextState, EncryptionTestOps},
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
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVBootstrappingTestModule<BR>,
    Module<BT>: GBFVBootstrappingTestModule<BT>,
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
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
        Module<BE>: GBFVBootstrappingTestModule<BE>,
    {
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, ct);
        let nb: usize = boot.setup.nb_slots();
        if let Some(expected) = expected {
            assert_eq!(boot.slots(module, &out, nb), expected, "{variant:?}: the bootstrapped slots");
        }

        let levels: GBFVBootstrappingLevels =
            GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS.levels(matches!(variant, GBFVBootstrappingVariant::Ring { .. }));
        boot.prepared = with_scratch::<BE, _>(boot.setup.prepare_tmp_bytes(module, &boot.layout, &levels), |scratch| {
            boot.setup.prepare(module, &boot.layout, &levels, scratch)
        })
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
        let (boot_ref, set_ref) =
            small_bootstrapping_and_keys(module_ref, &GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS, variant.clone());
        let ct_ref: GBFVCiphertextOwned<BR> = boot_ref.encrypt(module_ref, &vector, 0x93);
        let expected: Vec<UBig> = bootstrapped_slots(&variant, &vector, boot_ref.moduli.encoder().characteristic());
        let set_test = transfer_key_set::<BR, BT>(module_test, &set_ref);
        let boot_test: TestBootstrapping<BT> = small_bootstrapping_with_keys(
            module_test,
            &GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS,
            variant.clone(),
            &set_test,
        );
        let ct_test: GBFVCiphertextOwned<BT> = module_test.transfer_ciphertext::<BR>(&ct_ref);
        let got_ref = run(module_ref, boot_ref, &variant, &ct_ref, Some(&expected));
        let got_test = run(module_test, boot_test, &variant, &ct_test, None);
        for (form, (ref_ct, test_ct)) in ["without a schedule", "on the schedule"]
            .iter()
            .zip(got_ref.iter().zip(&got_test))
        {
            assert!(
                CiphertextState::of::<BR>(ref_ct) == CiphertextState::of::<BT>(test_ct),
                "{variant:?}, {form}: the backends differ"
            );
        }
    }
}
