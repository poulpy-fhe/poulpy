//! Bootstrapping fixtures at Magma's `N = 2^14` parameters: the parameter sets, their key layouts and
//! schedule presets, and a prepared run for timing.

use std::sync::Arc;

use dashu_int::UBig;
use poulpy_core::{
    Distribution,
    layouts::{Dnum, GLWEAutomorphismKeyLayout, GLWELayout, GLWESwitchingKeyLayout, GLWETensorKeyLayout, Rank, TorusPrecision},
    security::{RlweParams, SecretSpec, ValidateSecurity},
};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    api::{
        GBFVLinearTransformationHostOps, GBFVLinearTransformationOps, GBFVMulOps, GBFVPolynomialEvaluationOps,
        GBFVPolynomialPreparedFactory,
    },
    bootstrapping::polynomial::LutSymmetry,
    layouts::{
        GBFVBootstrappingKeysLayout, GBFVBootstrappingKeysPrepared, GBFVBootstrappingLevels, GBFVBootstrappingModuli,
        GBFVBootstrappingParams, GBFVBootstrappingSecrets, GBFVBootstrappingSetup, GBFVBootstrappingSetupPrepared,
        GBFVBootstrappingVariant, GBFVCiphertextOwned, GBFVPlaintextModulus, GBFVPlaintextModulusPreparedInfos,
    },
    oep::{
        GBFVBootstrappingImpl, GBFVEncodingImpl, GBFVEncryptionImpl, GBFVGridImpl, GBFVLinearTransformationImpl,
        GBFVPolynomialEvaluationImpl, GBFVScaledTraceImpl,
    },
    test_suite::helpers::{
        bootstrapping::{
            GBFVBootstrappingStep, TestBootstrapping, bootstrapped_slots, bootstrapping_input, bootstrapping_setup,
            bootstrapping_steps, levels_in_limbs_of, levels_in_limbs_of_width, prepare_setup_at, seeded_key_set, seeded_keys,
            transfer_key_set,
        },
        encryption::{GBFVEncryptionTestModule, noise_budget, transfer_ciphertext},
        with_scratch,
    },
};

/// Magma's parameters (`Crypto/Params.m`, `Bootstrapping/Ring_bootstrapping_test.m`): the ring
/// degree `n = m / 2`, the characteristic `p`, the noise bound `K` of the digit extraction and the
/// Hamming weights of the dense and sparse secrets.
pub(crate) const MAGMA_LOG_N: usize = 14;

pub(crate) const MAGMA_K: usize = 15;

pub(crate) const MAGMA_DENSE_H: usize = 1024;

pub(crate) const MAGMA_SPARSE_H: usize = 32;

/// Magma's `t = x^(2^11) - 2^(2^1)` in the subring of conductor `2^15`, the whole ring.
fn magma_ring_bootstrapping_modulus() -> GBFVPlaintextModulus {
    let mut coeffs: Vec<i64> = vec![0; 1 << MAGMA_LOG_N];
    coeffs[0] = -4;
    coeffs[1 << 11] = 1;
    GBFVPlaintextModulus::new(&coeffs).expect("valid plaintext modulus")
}

/// The digit width of the ciphertexts and keys of the Magma bootstrapping tests.
pub(crate) const BOOT_BASE2K: usize = 17;

/// The precision of the ciphertexts of the Magma bootstrapping tests, in place of Magma's
/// ciphertext modulus `q = 2^420`: 19 digits, so that every key under the dense secret, its
/// gadget of 5 digits of 68 bits (Magma's `dnum = 5`) and its guard of one such digit, is
/// `6 * 68 = 408` bits wide, within the 128-bit bound of the dense secret (424 bits in core's
/// `RlweParams` table), as is the tensor key, which covers
/// the `k + t_k <= 340` bits of the products.
pub(crate) const BOOT_K: usize = 19 * BOOT_BASE2K;

/// The gadget digit width and number of digits of the keys under the dense secret.
const BOOT_KEY_DIGIT: usize = 4 * BOOT_BASE2K;

const BOOT_DNUM: usize = 5;

/// The precision of the sparse ciphertext of the inner product, Magma's `sparse_q = 2^60`: the
/// rounding to the grid of `p^2` multiplies its error, about `2^-42`, by `p^2 ~ 2^32`. Its key,
/// 3 digits of 17 bits and a guard digit, is `68` bits wide under the sparse secret, within its
/// 128-bit bound (77 bits in core's `RlweParams` table).
pub(crate) const BOOT_SPARSE_K: usize = 3 * BOOT_BASE2K;

/// A parameter set of the `N = 2^14` bootstrapping runs: the digit width, the precision of the
/// ciphertexts and the gadgets of the keys, each key with a guard of one of its digits, and the
/// schedule presets ([`Self::levels`]). A run validates it against the 128-bit bounds of the
/// secrets: every key under the dense secret within 424 bits, the dense-to-sparse key within
/// 77.
///
/// [`Self::MAGMA`] serves every backend; [`Self::NTT`], of digits too wide for the FFT64
/// backends, only the NTT backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GBFVN14Params {
    /// The name of the set, in benchmark ids.
    pub name: &'static str,
    /// The digit width of the ciphertexts and keys.
    pub base2k: usize,
    /// The precision of the ciphertexts.
    pub k: usize,
    /// The digit width of the automorphism and sparse-to-dense keys.
    pub key_digit: usize,
    /// The number of digits of the automorphism and sparse-to-dense keys.
    pub dnum: usize,
    /// The digit width of the tensor key, whose digits cover `k + t_k`.
    pub tensor_digit: usize,
    /// The precision of the sparse ciphertext of the inner product.
    pub sparse_k: usize,
    /// The digit width of the dense-to-sparse key, whose digits cover `sparse_k`.
    pub sparse_digit: usize,
}

impl GBFVN14Params {
    /// The parameters of the tests, mirroring Magma's: 17-bit digits, which the FFT64 backends
    /// take at this degree (at most 19 at a failure probability of `2^-128`), ciphertexts of 323
    /// bits, keys of 5 digits of 68 bits, a sparse ciphertext of 51 bits and its key of digits of
    /// 17 bits.
    pub const MAGMA: Self = Self {
        name: "magma",
        base2k: BOOT_BASE2K,
        k: BOOT_K,
        key_digit: BOOT_KEY_DIGIT,
        dnum: BOOT_DNUM,
        tensor_digit: BOOT_KEY_DIGIT,
        sparse_k: BOOT_SPARSE_K,
        sparse_digit: BOOT_BASE2K,
    };

    /// The parameters of the NTT backends: 47-bit digits (four 30-bit primes take up to 54 at
    /// this degree and a failure probability of `2^-128`), ciphertexts of 329 bits in 7 limbs
    /// instead of 19, keys of 7 digits of 47 bits and a tensor key of digits of 47 bits; the
    /// sparse ciphertext and its key as [`Self::MAGMA`]'s, the widest its 77-bit bound allows. A
    /// bootstrapping leaves about the noise budget of [`Self::MAGMA`], which tracks the precision
    /// `k` (the worst cases of the presets: 1 bit more for ring, 3 for field).
    pub const NTT: Self = Self {
        name: "ntt",
        base2k: 47,
        k: 329,
        key_digit: 47,
        dnum: 7,
        tensor_digit: 47,
        sparse_k: BOOT_SPARSE_K,
        sparse_digit: BOOT_BASE2K,
    };

    /// The layout of the ciphertexts at degree `n`.
    pub(crate) fn layout(&self, n: usize) -> GLWELayout {
        GLWELayout {
            n: n.into(),
            base2k: self.base2k.into(),
            k: self.k.into(),
            rank: Rank(1),
        }
    }

    /// The schedule preset of ring (`ring`) or field bootstrapping on this set, with the worst
    /// case its calibration measured: that of the preset whose digits and precisions this set
    /// has, whatever its name.
    ///
    /// # Panics
    ///
    /// Panics for a set with the digits and precisions of neither [`Self::MAGMA`] nor
    /// [`Self::NTT`]: there is no schedule preset to return.
    pub fn levels(&self, ring: bool) -> (GBFVBootstrappingLevels, f64) {
        let is = |preset: &Self| {
            Self {
                name: preset.name,
                ..*self
            } == *preset
        };
        if is(&Self::NTT) {
            (n14_ntt_levels(ring), n14_ntt_worst_case(ring))
        } else if is(&Self::MAGMA) {
            (n14_levels(ring), n14_worst_case(ring))
        } else {
            panic!("{}: no schedule preset for these digits and precisions", self.name)
        }
    }
}

/// Magma's field bootstrapping test (`Field_bootstrapping_test.m`): the auxiliary modulus 4, so
/// slots in `[0, 4)`, and the lookup table `[3, 0, 1, 2]`.
pub(crate) const MAGMA_LUT: [u8; 4] = [3, 0, 1, 2];

/// The keys of the bootstrapping tests at `N = 2^14`, for the setup and the ciphertexts of
/// `layout`: the automorphism keys of the setup's Galois elements and the sparse-to-dense key of
/// 5 digits of 68 bits and a guard digit under the dense secret, the tensor key of as many such
/// digits as the products need, and the dense-to-sparse key of 3 digits of 17 bits and a guard
/// digit.
fn n14_keys_layout<BE>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetup<BE>,
    prepared: &GBFVBootstrappingSetupPrepared<BE>,
    layout: &GLWELayout,
    p: &GBFVN14Params,
) -> GBFVBootstrappingKeysLayout
where
    BE: GBFVEncodingImpl + GBFVGridImpl + GBFVLinearTransformationImpl + GBFVScaledTraceImpl,
{
    let galois: Vec<i64> = setup.galois_elements(module, layout.n);
    let dense_key = |dnum: usize| GLWESwitchingKeyLayout {
        n: layout.n,
        base2k: layout.base2k,
        dnum: Dnum(dnum as u32),
        k_aux: TorusPrecision(p.key_digit as u32),
        k_digit: TorusPrecision(p.key_digit as u32),
        k_offset: TorusPrecision(0),
        rank_in: layout.rank,
        rank_out: layout.rank,
    };
    let tensor_k: usize = p.k + prepared.polynomial_ptxt_mod().t_k().as_usize();
    GBFVBootstrappingKeysLayout {
        automorphism_keys: galois
            .iter()
            .map(|&g| {
                (
                    g,
                    GLWEAutomorphismKeyLayout {
                        n: layout.n,
                        base2k: layout.base2k,
                        dnum: Dnum(p.dnum as u32),
                        k_aux: TorusPrecision(p.key_digit as u32),
                        rank: layout.rank,
                        k_digit: TorusPrecision(p.key_digit as u32),
                    },
                )
            })
            .collect(),
        tensor_key: GLWETensorKeyLayout {
            n: layout.n,
            base2k: layout.base2k,
            dnum: Dnum(tensor_k.div_ceil(p.tensor_digit) as u32),
            k_aux: TorusPrecision(p.tensor_digit as u32),
            rank: layout.rank,
            k_digit: TorusPrecision(p.tensor_digit as u32),
        },
        dense_to_sparse: GLWESwitchingKeyLayout {
            dnum: Dnum(p.sparse_k.div_ceil(p.sparse_digit) as u32),
            k_aux: TorusPrecision(p.sparse_digit as u32),
            k_digit: TorusPrecision(p.sparse_digit as u32),
            ..dense_key(1)
        },
        sparse_to_dense: dense_key(p.dnum),
    }
}

/// The moduli, setup, ciphertext layout, setup prepared without a schedule and keys layout of the
/// `N = 2^14` tests for `variant`: the whole ring of degree `2^14`, `t = X^2048 - 4`, the
/// decompositions `[5, 5, 4]` and `[4, 5, 5]`, `K = 15`, the sparse weight 32, ciphertexts of 323
/// bits and the keys of [`n14_keys_layout`].
#[allow(clippy::type_complexity)]
pub(crate) fn n14_setup<BE>(
    module: &Module<BE>,
    variant: GBFVBootstrappingVariant,
    p: &GBFVN14Params,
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
    let n: usize = 1 << MAGMA_LOG_N;
    assert_eq!(module.n(), n, "the N = 2^14 parameters take a module of degree 2^14");
    let t: GBFVPlaintextModulus = magma_ring_bootstrapping_modulus();
    let moduli: Arc<GBFVBootstrappingModuli<BE>> = Arc::new(GBFVBootstrappingModuli::new(module, &t, 2, MAGMA_LOG_N).unwrap());
    let params = GBFVBootstrappingParams {
        dim: n,
        stc_decomposition: vec![5, 5, 4],
        cts_decomposition: vec![4, 5, 5],
        noise_bound: MAGMA_K,
        sparse_hamming_weight: MAGMA_SPARSE_H,
        variant,
    };
    let setup: GBFVBootstrappingSetup<BE> = bootstrapping_setup(module, &moduli, params).unwrap();
    let layout: GLWELayout = p.layout(n);
    let prepared: GBFVBootstrappingSetupPrepared<BE> = prepare_setup_at(module, &setup, &layout, p.sparse_k).unwrap();
    let keys_layout: GBFVBootstrappingKeysLayout = n14_keys_layout(module, &setup, &prepared, &layout, p);
    // 128 bits of security against core's table: the ciphertexts and every key under the dense
    // secret, the dense-to-sparse key under the sparse one.
    let dense = SecretSpec::new(n, Distribution::TernaryFixed(MAGMA_DENSE_H));
    let secrets = GBFVBootstrappingSecrets {
        dense,
        sparse: SecretSpec::new(n, Distribution::TernaryFixed(MAGMA_SPARSE_H)),
    };
    layout
        .validate_security_128(&dense, &RlweParams)
        .unwrap_or_else(|e| panic!("{}: ciphertexts below 128 bits of security: {e}", p.name));
    keys_layout
        .validate_security_128(&secrets, &RlweParams)
        .unwrap_or_else(|e| panic!("{}: keys below 128 bits of security: {e}", p.name));
    (moduli, setup, layout, prepared, keys_layout)
}

/// A [`TestBootstrapping`] at the parameters of the `N = 2^14` tests
/// ([`test_magma_bootstrapping`]): the whole ring of degree `2^14`, `t = X^2048 - 4`, the
/// decompositions `[5, 5, 4]` and `[4, 5, 5]`, `K = 15`, secrets of Hamming weight 1024 and 32,
/// the digits and precisions of `p` ([`n14_keys_layout`]); the secret and keys of `seed`
/// ([`TestBootstrapping::seeded_keys`]).
///
/// [`test_magma_bootstrapping`]: crate::test_suite::noise::bootstrapping::test_magma_bootstrapping
pub(crate) fn n14_bootstrapping<BE>(
    module: &Module<BE>,
    variant: GBFVBootstrappingVariant,
    seed: u8,
    p: &GBFVN14Params,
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

/// The ring or field bootstrapping of the `N = 2^14` tests ([`test_magma_bootstrapping`]), built
/// once for a benchmark: the setup, prepared on the schedule preset of the tests or without a
/// schedule, the keys of a seeded secret, an encryption of random slots and the slots its
/// bootstrapping returns. [`Self::check`] verifies a bootstrapping's result, and
/// [`Self::step_input`] gives the input of each step, as the bootstrapping computes it.
///
/// [`Self::n14_with_client`] splits the run as an application does: a client backend holds the
/// secret, generates the keys and encrypts, and the evaluated backend holds only the setup, the
/// prepared keys and the ciphertexts.
///
/// [`test_magma_bootstrapping`]: crate::test_suite::noise::bootstrapping::test_magma_bootstrapping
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
        Self::n14_with_params(module, ring, scheduled, &GBFVN14Params::MAGMA)
    }

    /// [`Self::n14`] on the parameter set `params`, on its schedule preset when `scheduled`;
    /// panics unless `params` keeps 128 bits of security. A set of [`GBFVN14Params::NTT`]'s digits
    /// takes an NTT backend.
    pub fn n14_with_params(module: &Module<BE>, ring: bool, scheduled: bool, params: &GBFVN14Params) -> Self {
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
        params: &GBFVN14Params,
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

/// The precision schedule preset of the `N = 2^14` tests ([`n14_bootstrapping`]), for ring or
/// field bootstrapping: calibrated by the library ([`GBFVBootstrappingSetup::calibrate_levels`],
/// five seeds, 1 bit per point) in [`test_gbfv_bootstrapping_calibration_n14`] (2026-11-24), with
/// the lowest budget of its seeds without a schedule ([`n14_worst_case`]). In limbs of 17 bits out
/// of 19, the drop in bits:
///
/// | Bootstrapping | Leading | CoeffToSlot | Polynomial (drop) | Deferred | Worst case |
/// |---|---|---|---|---|---|
/// | ring | 3 | 17, 16, 16 | 16 (16) | 9, 8 | 127.5 |
/// | field | 3 | 18, 17, 17 | 17 (12) | | 168.9 |
///
/// The leading precision is the floor of the calibration, the 51 bits the inner product reads.
pub(crate) fn n14_levels(ring: bool) -> GBFVBootstrappingLevels {
    if ring {
        levels_in_limbs_of(BOOT_SPARSE_K, 3, &[17, 16, 16], 16, 16, &[9, 8])
    } else {
        levels_in_limbs_of(BOOT_SPARSE_K, 3, &[18, 17, 17], 17, 12, &[])
    }
}

/// The worst-case noise budget, in bits, the calibration of [`n14_levels`] measured without a
/// schedule: the lowest of its five seeds.
pub(crate) fn n14_worst_case(ring: bool) -> f64 {
    if ring { 127.5 } else { 168.9 }
}

/// The precision schedule preset of [`GBFVN14Params::NTT`], for ring or field bootstrapping:
/// calibrated by the library ([`GBFVBootstrappingSetup::calibrate_levels`], five seeds, 1 bit per
/// point) in [`test_gbfv_bootstrapping_calibration_n14_with`] on an NTT backend, with
/// the lowest budget of its seeds without a schedule ([`n14_ntt_worst_case`]). In limbs of 47 bits
/// out of 7, the drop in bits:
///
/// | Bootstrapping | Leading | CoeffToSlot | Polynomial (drop) | Deferred | Worst case |
/// |---|---|---|---|---|---|
/// | ring | 2 | 7, 6, 6 | 6 (16) | 4, 4 | 128.5 |
/// | field | 2 | 7, 7, 7 | 6 (12) | | 171.8 |
///
/// The leading precision is the floor of the calibration in whole limbs, the 94 bits covering
/// the 51 the inner product reads.
fn n14_ntt_levels(ring: bool) -> GBFVBootstrappingLevels {
    if ring {
        levels_in_limbs_of_width(47, BOOT_SPARSE_K, 2, &[7, 6, 6], 6, 16, &[4, 4])
    } else {
        levels_in_limbs_of_width(47, BOOT_SPARSE_K, 2, &[7, 7, 7], 6, 12, &[])
    }
}

/// The worst-case noise budget, in bits, the calibration of [`n14_ntt_levels`] measured without a
/// schedule: the lowest of its five seeds.
fn n14_ntt_worst_case(ring: bool) -> f64 {
    if ring { 128.5 } else { 171.8 }
}
