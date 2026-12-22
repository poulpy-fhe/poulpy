//! Parity of the bootstrapping context between two backends.

use poulpy_core::{api::GLWESecretSampling, layouts::GLWESecretAlloc, test_suite::with_scratch};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    layouts::{GBFVBootstrappingKeys, GBFVBootstrappingVariant},
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        bootstrapping::{BootstrappingTestOps, GBFVBootstrappingTestModule, TestBootstrapping},
        encryption::{RawSecret, SeedRole},
    },
};

/// The bootstrapping keys agree on two backends, key for key and digit for digit, from the same
/// secret and sources, which they leave in the same state: the draw order of
/// [`GBFVBootstrappingContext::generate_keys`]. Their modules of the same PRNG draw the same
/// values from a seed by the sampling laws of [`poulpy_hal::api`].
///
/// [`GBFVBootstrappingContext::generate_keys`]: crate::layouts::GBFVBootstrappingContext::generate_keys
pub fn test_gbfv_bootstrapping_context_generate_keys_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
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
        module.glwe_secret_fill_ternary_hw(&mut raw, boot.dense_h, &mut SeedRole::Secret.source(module, tag));
        let [mut xs, mut xe, mut xa] = [
            SeedRole::SparseSecret,
            SeedRole::AutomorphismKeyError,
            SeedRole::AutomorphismKeyMask,
        ]
        .map(|role| role.source(module, tag));
        let set = with_scratch::<BE, _>(boot.context.generate_keys_tmp_bytes(module, &boot.keys_layout), |scratch| {
            boot.context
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
