//! Bootstrapping fixtures at the `N = 2^14` parameter sets of [`crate::presets`]: their setups, and a
//! prepared run for timing.

use std::sync::Arc;

use dashu_int::UBig;
use poulpy_core::layouts::{GLWELayout, TorusPrecision};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    api::{
        GBFVLinearTransformationHostOps, GBFVLinearTransformationOps, GBFVMulOps, GBFVPolynomialEvaluationOps,
        GBFVPolynomialPreparedFactory,
    },
    bootstrapping::polynomial::LutSymmetry,
    layouts::{
        GBFVBootstrappingKeysLayout, GBFVBootstrappingKeysPrepared, GBFVBootstrappingLevels, GBFVBootstrappingModuli,
        GBFVBootstrappingSetup, GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVCiphertextOwned,
    },
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl, GBFVPolynomialEvaluationImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        bootstrapping::{
            GBFVBootstrappingStep, TestBootstrapping, bootstrapped_slots, bootstrapping_input, bootstrapping_setup,
            bootstrapping_steps, prepare_setup_at, seeded_key_set, seeded_keys, transfer_key_set,
        },
        encryption::{GBFVEncryptionTestModule, noise_budget, transfer_ciphertext},
        with_scratch,
    },
};

pub(crate) use crate::presets::bootstrapping::{BOOT_BASE2K, BOOT_K};

/// The ring degree, the noise bound of the digit extraction and the Hamming weights of the dense
/// and sparse secrets of the `N = 2^14` parameter sets.
pub(crate) const MAGMA_LOG_N: usize = GBFVBootstrappingPreset::N14_MAGMA.log_n;

pub(crate) const MAGMA_K: usize = GBFVBootstrappingPreset::N14_MAGMA.noise_bound;

pub(crate) const MAGMA_DENSE_H: usize = GBFVBootstrappingPreset::N14_MAGMA.dense_hamming_weight;

pub(crate) const MAGMA_SPARSE_H: usize = GBFVBootstrappingPreset::N14_MAGMA.sparse_hamming_weight;

/// Magma's field bootstrapping test (`Field_bootstrapping_test.m`): the auxiliary modulus 4, so
/// slots in `[0, 4)`, and the lookup table `[3, 0, 1, 2]`.
pub(crate) const MAGMA_LUT: [u8; 4] = [3, 0, 1, 2];

/// The moduli, setup, ciphertext layout, setup prepared without a schedule and keys layout of the
/// `N = 2^14` tests for `variant`: the whole ring of degree `2^14`, `t = X^2048 - 4`, the
/// decompositions `[5, 5, 4]` and `[4, 5, 5]`, `K = 15`, the sparse weight 32, ciphertexts of 323
/// bits and the keys of [`n14_keys_layout`].
#[allow(clippy::type_complexity)]
pub(crate) fn n14_setup<BE>(
    module: &Module<BE>,
    variant: GBFVBootstrappingVariant,
    p: &GBFVBootstrappingPreset,
) -> (
    Arc<GBFVBootstrappingModuli<BE>>,
    GBFVBootstrappingSetup<BE>,
    GLWELayout,
    GBFVBootstrappingSetupPrepared<BE>,
    GBFVBootstrappingKeysLayout,
)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>,
{
    let n: usize = 1 << p.log_n;
    assert_eq!(module.n(), n, "the N = 2^14 parameters take a module of degree 2^14");
    let moduli: Arc<GBFVBootstrappingModuli<BE>> =
        Arc::new(GBFVBootstrappingModuli::new(module, &p.ptxt_mod(), 2, p.log_n).unwrap());
    let setup: GBFVBootstrappingSetup<BE> = bootstrapping_setup(module, &moduli, p.params(variant)).unwrap();
    let layout: GLWELayout = p.layout();
    let prepared: GBFVBootstrappingSetupPrepared<BE> = prepare_setup_at(module, &setup, &layout, p.sparse_k).unwrap();
    // 128 bits of security against core's table: the ciphertexts and every key under the dense
    // secret, the dense-to-sparse key under the sparse one.
    let keys_layout: GBFVBootstrappingKeysLayout = p
        .keys_layout(module, &setup, &prepared)
        .unwrap_or_else(|e| panic!("{}: {e}", p.name));
    (moduli, setup, layout, prepared, keys_layout)
}

/// A [`TestBootstrapping`] at the parameters of the `N = 2^14` tests
/// ([`test_gbfv_bootstrap_ring`], [`test_gbfv_bootstrap_field`]): the whole ring of degree `2^14`,
/// `t = X^2048 - 4`, the decompositions `[5, 5, 4]` and `[4, 5, 5]`, `K = 15`, secrets of Hamming
/// weight 1024 and 32,
/// the digits and precisions of `p` ([`n14_keys_layout`]); the secret and keys of `seed`
/// ([`TestBootstrapping::seeded_keys`]).
///
/// [`test_gbfv_bootstrap_ring`]: crate::test_suite::noise::bootstrapping::test_gbfv_bootstrap_ring
/// [`test_gbfv_bootstrap_field`]: crate::test_suite::noise::bootstrapping::test_gbfv_bootstrap_field
pub(crate) fn n14_bootstrapping<BE>(
    module: &Module<BE>,
    variant: GBFVBootstrappingVariant,
    seed: u8,
    p: &GBFVBootstrappingPreset,
) -> TestBootstrapping<BE>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>,
{
    let (moduli, setup, layout, prepared, keys_layout) = n14_setup(module, variant, p);
    let (sk, keys) = seeded_keys(module, &setup, &keys_layout, &layout, MAGMA_DENSE_H, seed);
    TestBootstrapping {
        moduli,
        setup,
        prepared,
        keys: Some(keys),
        keys_layout,
        layout,
        sk: Some(sk),
        sparse_k: p.sparse_k,
        dense_h: MAGMA_DENSE_H,
    }
}

/// The steps of [`GBFVBootstrappingRun::n14`] for `ring`, without building it: the SlotToCoeff
/// stage after the two deferred ones, the inner product, the trace, the three CoeffToSlot stages,
/// the polynomial and the two deferred stages for ring bootstrapping, the three SlotToCoeff stages
/// first for field bootstrapping.
pub fn gbfv_bootstrapping_n14_steps(ring: bool) -> Vec<GBFVBootstrappingStep> {
    use GBFVBootstrappingStep::*;
    let middle = [
        InnerProduct,
        ScaledTrace,
        CoeffToSlot(0),
        CoeffToSlot(1),
        CoeffToSlot(2),
        Polynomial,
    ];
    if ring {
        [&[SlotToCoeff(2)][..], &middle, &[SlotToCoeff(0), SlotToCoeff(1)]].concat()
    } else {
        [&[SlotToCoeff(0), SlotToCoeff(1), SlotToCoeff(2)][..], &middle].concat()
    }
}

/// The input slots of the `N = 2^14` runs and the slots their bootstrapping returns.
fn n14_slots<BE>(boot: &TestBootstrapping<BE>, variant: &GBFVBootstrappingVariant) -> (Vec<UBig>, Vec<UBig>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
{
    let p: UBig = boot.moduli.encoder().characteristic().clone();
    let vector: Vec<UBig> = bootstrapping_input(variant, boot.setup.nb_slots(), &p, 0xB1);
    let expected: Vec<UBig> = bootstrapped_slots(variant, &vector, &p);
    (vector, expected)
}

/// The ring or field bootstrapping of the `N = 2^14` tests ([`test_gbfv_bootstrap_ring`],
/// [`test_gbfv_bootstrap_field`]), built once for a benchmark: the setup, prepared on the schedule
/// preset of the tests or without a schedule, the keys of a seeded secret, an encryption of random
/// slots and the slots its bootstrapping returns. [`Self::check`] verifies a bootstrapping's result, and
/// [`Self::step_input`] gives the input of each step, as the bootstrapping computes it.
///
/// [`Self::n14_with_client`] splits the run as an application does: a client backend holds the
/// secret, generates the keys and encrypts, and the evaluated backend holds only the setup, the
/// prepared keys and the ciphertexts.
///
/// [`test_gbfv_bootstrap_ring`]: crate::test_suite::noise::bootstrapping::test_gbfv_bootstrap_ring
/// [`test_gbfv_bootstrap_field`]: crate::test_suite::noise::bootstrapping::test_gbfv_bootstrap_field
pub struct GBFVBootstrappingRun<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl> {
    boot: TestBootstrapping<BE>,
    input: GBFVCiphertextOwned<BE>,
    expected: Vec<UBig>,
    /// With a client: a result moved to the client and decrypted there, as its slots and noise
    /// budget. `None` when the evaluated backend holds the secret.
    on_client: Option<ClientCheck<BE>>,
}

/// The slots and noise budget of a result, decrypted on the client of a
/// [`GBFVBootstrappingRun::n14_with_client`].
type ClientCheck<BE> = Box<dyn Fn(&GBFVCiphertextOwned<BE>) -> (Vec<UBig>, f64)>;

/// The variant of the `N = 2^14` runs: ring bootstrapping, or field bootstrapping with the lookup
/// table of the tests.
fn n14_variant(ring: bool) -> GBFVBootstrappingVariant {
    if ring {
        GBFVBootstrappingVariant::Ring { stc_first: false }
    } else {
        GBFVBootstrappingVariant::Field {
            lut: MAGMA_LUT.iter().map(|&v| UBig::from(v)).collect(),
            symmetry: LutSymmetry::None,
        }
    }
}

impl<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl> GBFVBootstrappingRun<BE>
where
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>,
{
    /// Ring bootstrapping (`ring`) or field bootstrapping with the lookup table of the tests, at
    /// the parameters of the `N = 2^14` tests, on their schedule preset when `scheduled`, for a
    /// module of degree `2^14`.
    pub fn n14(module: &Module<BE>, ring: bool, scheduled: bool) -> Self {
        Self::n14_with_params(module, ring, scheduled, &GBFVBootstrappingPreset::N14_MAGMA)
    }

    /// [`Self::n14`] on the parameter set `params`, on its schedule preset when `scheduled`;
    /// panics unless `params` keeps 128 bits of security. A set of [`GBFVBootstrappingPreset::N14_NTT`]'s digits
    /// takes an NTT backend.
    pub fn n14_with_params(module: &Module<BE>, ring: bool, scheduled: bool, params: &GBFVBootstrappingPreset) -> Self {
        let variant: GBFVBootstrappingVariant = n14_variant(ring);
        let mut boot: TestBootstrapping<BE> = n14_bootstrapping(module, variant.clone(), 0xBE, params);
        boot.n14_schedule(module, ring, scheduled, params);
        let (vector, expected) = n14_slots(&boot, &variant);
        let input: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0xB2);
        Self {
            boot,
            input,
            expected,
            on_client: None,
        }
    }

    /// [`Self::n14_with_params`] with the client `client`: it samples the secret, generates the keys and
    /// encrypts the input, of the same seeds as [`Self::n14`], and decrypts the results
    /// [`Self::check`] reads; `module` receives the keys and the input, and prepares the keys and
    /// the setup itself. The secret never reaches `module`.
    pub fn n14_with_client<BC>(
        module: &Module<BE>,
        client: Module<BC>,
        ring: bool,
        scheduled: bool,
        params: &GBFVBootstrappingPreset,
    ) -> Self
    where
        BE: 'static,
        BC: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl + 'static,
        Module<BC>: GBFVEncryptionTestModule<BC>
            + GBFVLinearTransformationHostOps<BC>
            + GBFVLinearTransformationOps<BC>
            + GBFVPolynomialEvaluationOps<BC>
            + GBFVPolynomialPreparedFactory<BC>
            + GBFVMulOps<BC>,
        BE::OwnedBuf: CopyToHost + CopyFromHost,
        BC::OwnedBuf: CopyToHost + CopyFromHost,
    {
        let variant: GBFVBootstrappingVariant = n14_variant(ring);
        // The client's side: the setup its encoder and layouts come from, the secret and the keys.
        let (moduli, setup, layout, prepared, keys_layout) = n14_setup(&client, variant.clone(), params);
        let (sk, set) = seeded_key_set(&client, &setup, &keys_layout, &layout, MAGMA_DENSE_H, 0xBE);
        let client_boot: TestBootstrapping<BC> = TestBootstrapping {
            moduli,
            setup,
            prepared,
            keys: None,
            keys_layout,
            layout,
            sk: Some(sk),
            sparse_k: params.sparse_k,
            dense_h: MAGMA_DENSE_H,
        };
        // The evaluated backend's side: its own setup, and the keys it receives, prepared.
        let (moduli, setup, layout, prepared, keys_layout) = n14_setup(module, variant.clone(), params);
        let moved = transfer_key_set::<BC, BE>(module, &set);
        drop(set);
        let keys: GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> =
            with_scratch::<BE, _>(moved.prepare_tmp_bytes(module), |scratch| moved.prepare(module, scratch)).unwrap();
        let mut boot: TestBootstrapping<BE> = TestBootstrapping {
            moduli,
            setup,
            prepared,
            keys: Some(keys),
            keys_layout,
            layout,
            sk: None,
            sparse_k: params.sparse_k,
            dense_h: MAGMA_DENSE_H,
        };
        boot.n14_schedule(module, ring, scheduled, params);
        let (vector, expected) = n14_slots(&boot, &variant);
        let input: GBFVCiphertextOwned<BE> = transfer_ciphertext::<BC, BE>(module, &client_boot.encrypt(&client, &vector, 0xB2));
        let nb_slots: usize = boot.setup.nb_slots();
        let on_client: ClientCheck<BE> = Box::new(move |out: &GBFVCiphertextOwned<BE>| {
            let out: GBFVCiphertextOwned<BC> = transfer_ciphertext::<BE, BC>(&client, out);
            let slots: Vec<UBig> = client_boot.slots(&client, &out, nb_slots);
            (slots, noise_budget(&client, &out, client_boot.sk()).unwrap())
        });
        Self {
            boot,
            input,
            expected,
            on_client: Some(on_client),
        }
    }

    /// The prepared setup.
    pub fn setup(&self) -> &GBFVBootstrappingSetupPrepared<BE> {
        &self.boot.prepared
    }

    /// The prepared keys.
    pub fn keys(&self) -> &GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> {
        self.boot.keys()
    }

    /// The layouts of the keys.
    pub fn keys_layout(&self) -> &GBFVBootstrappingKeysLayout {
        &self.boot.keys_layout
    }

    /// The precision of the sparse ciphertext of the inner product.
    pub fn sparse_k(&self) -> TorusPrecision {
        self.boot.sparse_k.into()
    }

    /// The encryption the bootstrapping reads.
    pub fn input(&self) -> &GBFVCiphertextOwned<BE> {
        &self.input
    }

    /// The layout of the bootstrapping's result: the setup's, at the precision of the last step.
    pub fn output_layout(&self) -> GLWELayout {
        let levels: &GBFVBootstrappingLevels = self.boot.prepared.levels();
        GLWELayout {
            k: levels.deferred_k.last().copied().unwrap_or(levels.poly_k),
            ..self.boot.layout
        }
    }

    /// The steps of the bootstrapping, in the order it runs them.
    pub fn steps(&self) -> Vec<GBFVBootstrappingStep> {
        bootstrapping_steps(&self.boot.prepared)
    }

    /// The input of `step`, as the bootstrapping of [`Self::input`] computes it, and the layout of
    /// the step's output.
    pub fn step_input(&self, module: &Module<BE>, step: GBFVBootstrappingStep) -> (GBFVCiphertextOwned<BE>, GLWELayout) {
        let (input, k) = self.boot.replay(module, &self.input, Some(step));
        (input, GLWELayout { k, ..self.boot.layout })
    }

    /// The noise budget of `out`, a bootstrapping of [`Self::input`], in bits; panics unless it
    /// decrypts to the slots the bootstrapping returns.
    pub fn check(&self, module: &Module<BE>, out: &GBFVCiphertextOwned<BE>) -> f64 {
        let (slots, budget): (Vec<UBig>, f64) = match &self.on_client {
            Some(on_client) => on_client(out),
            None => (
                self.boot.slots(module, out, self.boot.setup.nb_slots()),
                noise_budget(module, out, self.boot.sk()).unwrap(),
            ),
        };
        assert_eq!(slots, self.expected, "the bootstrapping decrypts to the expected slots");
        budget
    }
}
