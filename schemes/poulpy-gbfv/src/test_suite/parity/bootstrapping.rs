//! Parity of bootstrapping between two backends.

use dashu_int::UBig;
use poulpy_core::layouts::{LWEInfos, TorusPrecision};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    bootstrapping::polynomial::LutSymmetry,
    layouts::{GBFVBootstrappingLevels, GBFVBootstrappingVariant, GBFVCiphertextOwned},
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        Host,
        bootstrapping::{BootstrappingTestOps, FIELD_LUT, GBFVBootstrappingTestModule, TestBootstrapping},
        encryption::{CiphertextState, EncryptionTestOps},
    },
};

/// Ring and field bootstrapping, field bootstrapping also lifted, give the same bits on two
/// backends, at small parameters (4
/// slots in the subring of degree 64, ring bootstrapping with deferred SlotToCoeff stages and
/// with every stage first), without a precision schedule and on the schedule of the
/// small-parameter tests (the polynomial with its precision drop included), and the reference's
/// results, untagged, decrypt to the expected slots. The keys are generated and the input
/// encrypted once, on the reference, the client, and moved to the tested backend, which prepares
/// its own keys and context and never holds the secret; its results, moved back, decrypt on the
/// client to the expected slots: the transfers both ways between two backends.
pub fn test_gbfv_bootstrap_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    BR::OwnedBuf: CopyToHost + CopyFromHost,
    BT::OwnedBuf: CopyToHost + CopyFromHost,
    Module<BR>: GBFVBootstrappingTestModule<BR>,
    Module<BT>: GBFVBootstrappingTestModule<BT>,
{
    /// The bootstrappings of `ct` without and on the schedule `levels`, into destinations dirtied
    /// with `fill`.
    fn run<BE>(
        module: &Module<BE>,
        boot: &mut TestBootstrapping<BE>,
        levels: &GBFVBootstrappingLevels,
        ct: &GBFVCiphertextOwned<BE>,
        fill: u8,
    ) -> [GBFVCiphertextOwned<BE>; 2]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
        Module<BE>: GBFVBootstrappingTestModule<BE>,
    {
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, ct, boot.layout.k, fill);
        boot.schedule(module, Some(levels.clone()));
        let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
        let leveled: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, ct, out_k, fill);
        [out, leveled]
    }

    let preset: &GBFVBootstrappingPreset = &GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS;
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        GBFVBootstrappingVariant::Ring { stc_first: true },
        Host::field_variant(LutSymmetry::None, &FIELD_LUT),
        Host::lifted_field_variant(LutSymmetry::None, &FIELD_LUT),
    ] {
        let mut boot_ref: TestBootstrapping<BR> = TestBootstrapping::without_keys(module_ref, preset, variant.clone());
        let set_ref = boot_ref.key_set(module_ref, 0x2B);
        boot_ref.receive(module_ref, &set_ref);
        let vector: Vec<UBig> = boot_ref.input(0x92);
        let ct_ref: GBFVCiphertextOwned<BR> = boot_ref.encrypt(module_ref, &vector, 0x93);
        let expected: Vec<UBig> = boot_ref.expected(&vector);
        let mut boot_test: TestBootstrapping<BT> = TestBootstrapping::without_keys(module_test, preset, variant.clone());
        boot_test.receive(module_test, &module_test.transfer_bootstrapping_keys::<BR>(&set_ref));
        let ct_test: GBFVCiphertextOwned<BT> = module_test.transfer_ciphertext::<BR>(&ct_ref);
        let levels: GBFVBootstrappingLevels = boot_ref.levels(preset);
        let got_ref = run(module_ref, &mut boot_ref, &levels, &ct_ref, 0x11);
        let got_test = run(module_test, &mut boot_test, &levels, &ct_test, 0x77);
        for (form, (ref_ct, test_ct)) in ["without a schedule", "on the schedule"]
            .iter()
            .zip(got_ref.iter().zip(&got_test))
        {
            assert!(
                ref_ct.noise().is_none(),
                "{variant:?}, {form}: the reference's result is tagged"
            );
            assert_eq!(boot_ref.slots(module_ref, ref_ct), expected, "{variant:?}, {form}: the slots");
            assert!(
                CiphertextState::of::<BR>(ref_ct) == CiphertextState::of::<BT>(test_ct),
                "{variant:?}, {form}: the backends differ"
            );
            let back: GBFVCiphertextOwned<BR> = module_ref.transfer_ciphertext::<BT>(test_ct);
            assert_eq!(
                boot_ref.slots(module_ref, &back),
                expected,
                "{variant:?}, {form}: the slots bootstrapped on the tested backend, decrypted on the client"
            );
        }
    }
}
