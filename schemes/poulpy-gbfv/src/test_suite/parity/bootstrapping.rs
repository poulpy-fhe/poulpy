//! Parity of bootstrapping between two backends.

use dashu_int::UBig;
use poulpy_core::layouts::{LWEInfos, TorusPrecision};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use poulpy_core::{api::GLWESecretSampling, layouts::GLWESecretAlloc, test_suite::with_scratch};

use crate::{
    bootstrapping::polynomial::LutSymmetry,
    layouts::{GBFVBootstrappingKeys, GBFVBootstrappingLevels, GBFVBootstrappingVariant, GBFVCiphertextOwned},
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        Host,
        bootstrapping::{BootstrappingTestOps, GBFVBootstrappingTestModule, MAGMA_LUT, TestBootstrapping},
        encryption::{CiphertextState, EncryptionTestOps, RawSecret, SeedRole},
    },
};

/// Ring and field bootstrapping give the same bits on two backends, at small parameters (4
/// slots in the subring of degree 64, ring bootstrapping with deferred SlotToCoeff stages and
/// with every stage first), without a precision schedule and on the schedule of the
/// small-parameter tests (the polynomial with its precision drop included), and the reference's
/// results, untagged, decrypt to the expected slots. The keys are generated and the input
/// encrypted once, on the reference, the client, and moved to the tested backend, which prepares
/// its own keys and setup and never holds the secret; its results, moved back, decrypt on the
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
    /// The bootstrappings of `ct` without and on the schedule `levels`.
    fn run<BE>(
        module: &Module<BE>,
        boot: &mut TestBootstrapping<BE>,
        levels: &GBFVBootstrappingLevels,
        ct: &GBFVCiphertextOwned<BE>,
    ) -> [GBFVCiphertextOwned<BE>; 2]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
        Module<BE>: GBFVBootstrappingTestModule<BE>,
    {
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, ct);
        boot.schedule(module, levels);
        let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
        let leveled: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, ct, out_k);
        [out, leveled]
    }

    let preset: &GBFVBootstrappingPreset = &GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS;
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        GBFVBootstrappingVariant::Ring { stc_first: true },
        Host::field_variant(LutSymmetry::None, &MAGMA_LUT),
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
        let got_ref = run(module_ref, &mut boot_ref, &levels, &ct_ref);
        let got_test = run(module_test, &mut boot_test, &levels, &ct_test);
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

/// The bootstrapping keys agree on two backends, key for key and digit for digit, from the same
/// secret and sources, which they leave in the same state: the draw order of
/// [`GBFVBootstrappingSetup::generate_keys`]. Their modules of the same PRNG draw the same
/// values from a seed by the sampling laws of [`poulpy_hal::api`].
///
/// [`GBFVBootstrappingSetup::generate_keys`]: crate::layouts::GBFVBootstrappingSetup::generate_keys
pub fn test_gbfv_bootstrapping_setup_generate_keys_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    BR::OwnedBuf: CopyFromHost,
    BT::OwnedBuf: CopyToHost,
    Module<BR>: GBFVBootstrappingTestModule<BR>,
    Module<BT>: GBFVBootstrappingTestModule<BT>,
{
    /// The keys of `boot` under a secret of the sources of `tag`, and the state of its sources
    /// after the generation.
    fn generate<BE>(
        module: &Module<BE>,
        boot: &TestBootstrapping<BE>,
        tag: u8,
    ) -> (GBFVBootstrappingKeys<BE::OwnedBuf, i64>, [[u8; 32]; 3])
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
        Module<BE>: GBFVBootstrappingTestModule<BE>,
    {
        let mut raw: RawSecret<BE> = module.glwe_secret_alloc_from_infos(&boot.layout);
        module.glwe_secret_fill_ternary_hw(&mut raw, boot.dense_h, &mut SeedRole::Secret.source(tag));
        let [mut xs, mut xe, mut xa] = [
            SeedRole::SparseSecret,
            SeedRole::AutomorphismKeyError,
            SeedRole::AutomorphismKeyMask,
        ]
        .map(|role| role.source(tag));
        let set = with_scratch::<BE, _>(boot.setup.generate_keys_tmp_bytes(module, &boot.keys_layout), |scratch| {
            boot.setup
                .generate_keys(module, &raw, &boot.keys_layout, &mut xs, &mut xe, &mut xa, scratch)
        })
        .unwrap();
        (
            set,
            [
                *xs.new_public_seed().as_bytes(),
                *xe.new_public_seed().as_bytes(),
                *xa.new_public_seed().as_bytes(),
            ],
        )
    }

    let preset: &GBFVBootstrappingPreset = &GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT;
    let variant = GBFVBootstrappingVariant::Ring { stc_first: false };
    let boot_ref: TestBootstrapping<BR> = TestBootstrapping::without_keys(module_ref, preset, variant.clone());
    let boot_test: TestBootstrapping<BT> = TestBootstrapping::without_keys(module_test, preset, variant);
    let (set_ref, sources_ref) = generate(module_ref, &boot_ref, 0x6B);
    let (set_test, sources_test) = generate(module_test, &boot_test, 0x6B);
    let moved = module_ref.transfer_bootstrapping_keys::<BT>(&set_test);
    assert!(
        set_ref.automorphism_keys() == moved.automorphism_keys(),
        "the automorphism keys differ"
    );
    assert!(set_ref.tensor_key() == moved.tensor_key(), "the tensor keys differ");
    assert!(
        set_ref.dense_to_sparse() == moved.dense_to_sparse() && set_ref.sparse_to_dense() == moved.sparse_to_dense(),
        "the encapsulation keys differ"
    );
    assert_eq!(sources_ref, sources_test, "the sources after the generation");
}
