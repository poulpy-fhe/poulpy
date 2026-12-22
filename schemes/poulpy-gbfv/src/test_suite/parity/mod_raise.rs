//! Parity of the mod raise between two backends.

use dashu_int::IBig;
use poulpy_core::layouts::{GLWELayout, IntPolyInfos, LWEInfos};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    bootstrapping::polynomial::LutSymmetry,
    layouts::{GBFVBootstrappingVariant, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulus, layout_at},
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        Host, HostCiphertext,
        bootstrapping::{BootstrappingTestOps, FIELD_LUT, GBFVBootstrappingTestModule, TestBootstrapping},
        encryption::{CiphertextState, EncryptionSources, EncryptionTestOps},
    },
};

/// The mod raise gives the same ciphertexts on both backends, to `p^2` on a ring context and to `p`
/// on a field context of one slot, `p = 2^16 + 1`, for an input at the context's precision and one
/// at the sparse precision. The keys are generated and the inputs encrypted once, on the reference,
/// and transferred to the tested backend, which prepares its own context and keys.
pub fn test_gbfv_mod_raise_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVBootstrappingTestModule<BR>,
    Module<BT>: GBFVBootstrappingTestModule<BT>,
{
    /// The mod raise of `ct` into a destination of the context's layout dirtied with `fill`.
    fn raised<BE>(
        module: &Module<BE>,
        boot: &TestBootstrapping<BE>,
        ct: &GBFVCiphertextOwned<BE>,
        fill: u8,
    ) -> GBFVCiphertextOwned<BE>
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
        Module<BE>: GBFVBootstrappingTestModule<BE>,
    {
        let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&boot.layout);
        HostCiphertext::dirty::<BE>(&mut dst, fill);
        boot.mod_raise(module, &mut dst, ct, None).unwrap();
        dst
    }

    let preset: &GBFVBootstrappingPreset = &GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT;
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        Host::field_variant(LutSymmetry::None, &FIELD_LUT),
    ] {
        let mut boot_ref: TestBootstrapping<BR> = TestBootstrapping::without_keys(module_ref, preset, variant.clone());
        let set_ref = boot_ref.key_set(module_ref, 0x2C);
        boot_ref.receive(module_ref, &set_ref);
        let mut boot_test: TestBootstrapping<BT> = TestBootstrapping::without_keys(module_test, preset, variant.clone());
        boot_test.receive(module_test, &module_test.transfer_bootstrapping_keys::<BR>(&set_ref));
        let layout: GLWELayout = boot_ref.layout;
        let p: &GBFVPlaintextModulus = boot_ref.moduli().p();
        let message: Vec<IBig> = Host::pseudo_random(module_ref.n(), 83, 52);
        let (pt, _) = module_ref.flattened_plaintext_at(p, &message, layout.base2k.as_usize());
        for a_layout in [layout, layout_at(&layout, boot_ref.context.plan().sparse_k)] {
            let case: String = format!("{variant:?}, k={}", a_layout.k.as_usize());
            let mut ct_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&a_layout);
            module_ref.encrypt(
                &mut ct_ref,
                &pt,
                &module_ref.prepare_ptxt_mod(p, &a_layout, pt.encoded_k()),
                boot_ref.sk(),
                &mut EncryptionSources::new(module_ref, 0xB0),
            );
            let ct_test: GBFVCiphertextOwned<BT> = module_test.transfer_ciphertext::<BR>(&ct_ref);
            let got_ref: GBFVCiphertextOwned<BR> = raised(module_ref, &boot_ref, &ct_ref, 0x11);
            let got_test: GBFVCiphertextOwned<BT> = raised(module_test, &boot_test, &ct_test, 0x77);
            assert!(
                got_ref.noise().is_none(),
                "{case}: the reference output carries a noise estimate"
            );
            assert!(
                CiphertextState::of::<BR>(&got_ref) == CiphertextState::of::<BT>(&got_test),
                "{case}: the backends differ"
            );
        }
    }
}
