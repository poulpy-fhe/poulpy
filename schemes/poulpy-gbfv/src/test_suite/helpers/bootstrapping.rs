//! Bootstrapping fixtures: the bootstrapping setups and keys of the test module, a bootstrapping
//! bound to its secret and keys at a parameter set of [`crate::presets`], its steps replayed one by
//! one through the API, and a prepared run for timing.

use std::sync::Arc;

use anyhow::Result;
use dashu_int::{IBig, UBig, ops::RemEuclid};
use poulpy_core::{
    Distribution,
    api::{GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{Degree, GLWELayout, GLWESecretAlloc, IntPolyInfos, LWEInfos, TorusPrecision},
    test_suite::{assert_wipes_scratch, with_scratch},
};
use poulpy_hal::layouts::{Backend, CopyFromHost, CopyToHost, Module};

use crate::{
    api::{
        GBFVBootstrappingOps, GBFVLinearTransformationHostOps, GBFVLinearTransformationOps,
        GBFVLinearTransformationPreparedFactory, GBFVModSwitchOps, GBFVMulOps, GBFVPolynomialEvaluationOps,
        GBFVPolynomialPreparedFactory, GBFVScaledTraceOps,
    },
    bootstrapping::{GBFVBootstrappingCalibration, polynomial::LutSymmetry},
    layouts::{
        GBFVBootstrappingKeys, GBFVBootstrappingKeysLayout, GBFVBootstrappingKeysPrepared, GBFVBootstrappingLevels,
        GBFVBootstrappingModuli, GBFVBootstrappingModulus, GBFVBootstrappingParams, GBFVBootstrappingSetup,
        GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextAlloc,
        GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, SetGBFVInfos,
    },
    numerics::negacyclic_mul,
    oep::{GBFVBootstrappingImpl, GBFVEncodingImpl, GBFVEncryptionImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        Host, HostCiphertext,
        encoding::EncodingTestOps,
        encryption::{
            CT_BASE2K, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, PreparedSecret, RawSecret, SeedRole,
            decrypt, noise_budget,
        },
        mul::MulTestOps,
        noise_model::NOISE_SLACK_BITS,
    },
};

/// Operations the bootstrapping tests run: those of [`GBFVEncryptionTestModule`], the host
/// encoding of linear transformations, their preparation and evaluation, the polynomial
/// evaluation and its preparation, the products, the scaled trace, the modulus switch and
/// bootstrapping, its mod raise included. A bound of the bootstrapping suite functions,
/// blanket-implemented for every module implementing those operations.
pub trait GBFVBootstrappingTestModule<BE: GBFVEncodingImpl<ZnxWord = i64>>:
    GBFVEncryptionTestModule<BE>
    + GBFVLinearTransformationHostOps<BE>
    + GBFVLinearTransformationOps<BE>
    + GBFVLinearTransformationPreparedFactory<BE>
    + GBFVPolynomialEvaluationOps<BE>
    + GBFVPolynomialPreparedFactory<BE>
    + GBFVMulOps<BE>
    + GBFVScaledTraceOps<BE>
    + GBFVModSwitchOps<BE>
    + GBFVBootstrappingOps<BE>
    + GBFVPlaintextAlloc<BE>
{
}

impl<BE: GBFVEncodingImpl<ZnxWord = i64>, M> GBFVBootstrappingTestModule<BE> for M where
    M: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVLinearTransformationPreparedFactory<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVScaledTraceOps<BE>
        + GBFVModSwitchOps<BE>
        + GBFVBootstrappingOps<BE>
        + GBFVPlaintextAlloc<BE>
{
}

/// Bootstrapping moduli, setups and keys of the tests on the module of their backend, each run on
/// exactly its query.
pub(crate) trait BootstrappingTestOps<BE: GBFVEncodingImpl<ZnxWord = i64>> {
    /// The bootstrapping moduli of the `t` of `preset`, the encoder at the degree of the set.
    fn bootstrapping_moduli(&self, preset: &GBFVBootstrappingPreset) -> Arc<GBFVBootstrappingModuli<BE>>;

    /// The bootstrapping setup of `params`.
    fn bootstrapping_setup(
        &self,
        moduli: &Arc<GBFVBootstrappingModuli<BE>>,
        params: GBFVBootstrappingParams,
    ) -> Result<GBFVBootstrappingSetup<BE>>;

    /// `setup` prepared for the ciphertexts of `layout` on the schedule `levels`.
    fn prepare_bootstrapping_setup(
        &self,
        setup: &GBFVBootstrappingSetup<BE>,
        layout: &GLWELayout,
        levels: &GBFVBootstrappingLevels,
    ) -> Result<GBFVBootstrappingSetupPrepared<BE>>;

    /// The keys of `setup` under `sk` at the layouts `layout`, drawn from the sources of `tag`, in an
    /// arena of `bytes` the generation must wipe.
    fn bootstrapping_keys(
        &self,
        setup: &GBFVBootstrappingSetup<BE>,
        sk: &RawSecret<BE>,
        layout: &GBFVBootstrappingKeysLayout,
        bytes: usize,
        tag: u8,
    ) -> GBFVBootstrappingKeys<BE::OwnedBuf, BE::ZnxWord>;

    /// The keys `set` prepared.
    fn prepare_bootstrapping_keys(
        &self,
        set: &GBFVBootstrappingKeys<BE::OwnedBuf, BE::ZnxWord>,
    ) -> GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>;

    /// The keys `set` of another backend, moved to this one, key by key.
    fn transfer_bootstrapping_keys<BC>(
        &self,
        set: &GBFVBootstrappingKeys<BC::OwnedBuf, i64>,
    ) -> GBFVBootstrappingKeys<BE::OwnedBuf, i64>
    where
        BC: Backend<ZnxWord = i64>,
        BC::OwnedBuf: CopyToHost,
        BE::OwnedBuf: CopyFromHost;
}

impl<BE: GBFVEncodingImpl<ZnxWord = i64>> BootstrappingTestOps<BE> for Module<BE>
where
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    fn bootstrapping_moduli(&self, preset: &GBFVBootstrappingPreset) -> Arc<GBFVBootstrappingModuli<BE>> {
        Arc::new(GBFVBootstrappingModuli::new(self, &preset.ptxt_mod(), 2, preset.log_n()).unwrap())
    }

    fn bootstrapping_setup(
        &self,
        moduli: &Arc<GBFVBootstrappingModuli<BE>>,
        params: GBFVBootstrappingParams,
    ) -> Result<GBFVBootstrappingSetup<BE>> {
        with_scratch::<BE, _>(GBFVBootstrappingSetup::new_tmp_bytes(self, moduli, &params), |scratch| {
            GBFVBootstrappingSetup::new(self, moduli.clone(), params, scratch)
        })
    }

    fn prepare_bootstrapping_setup(
        &self,
        setup: &GBFVBootstrappingSetup<BE>,
        layout: &GLWELayout,
        levels: &GBFVBootstrappingLevels,
    ) -> Result<GBFVBootstrappingSetupPrepared<BE>> {
        with_scratch::<BE, _>(setup.prepare_tmp_bytes(self, layout, levels), |scratch| {
            setup.prepare(self, layout, levels, scratch)
        })
    }

    fn bootstrapping_keys(
        &self,
        setup: &GBFVBootstrappingSetup<BE>,
        sk: &RawSecret<BE>,
        layout: &GBFVBootstrappingKeysLayout,
        bytes: usize,
        tag: u8,
    ) -> GBFVBootstrappingKeys<BE::OwnedBuf, BE::ZnxWord> {
        let mut set = None;
        assert_wipes_scratch::<BE>(bytes, |scratch| {
            set = Some(
                setup
                    .generate_keys(
                        self,
                        sk,
                        layout,
                        &mut SeedRole::SparseSecret.source(self, tag),
                        &mut SeedRole::AutomorphismKeyError.source(self, tag),
                        &mut SeedRole::AutomorphismKeyMask.source(self, tag),
                        scratch,
                    )
                    .unwrap(),
            )
        });
        set.unwrap()
    }

    fn prepare_bootstrapping_keys(
        &self,
        set: &GBFVBootstrappingKeys<BE::OwnedBuf, BE::ZnxWord>,
    ) -> GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> {
        with_scratch::<BE, _>(set.prepare_tmp_bytes(self), |scratch| set.prepare(self, scratch)).unwrap()
    }

    fn transfer_bootstrapping_keys<BC>(
        &self,
        set: &GBFVBootstrappingKeys<BC::OwnedBuf, i64>,
    ) -> GBFVBootstrappingKeys<BE::OwnedBuf, i64>
    where
        BC: Backend<ZnxWord = i64>,
        BC::OwnedBuf: CopyToHost,
        BE::OwnedBuf: CopyFromHost,
    {
        GBFVBootstrappingKeys::new(
            self.transfer_automorphism_keys::<BC>(set.automorphism_keys()),
            self.transfer_tensor_key::<BC>(set.tensor_key()),
            self.transfer_switching_key::<BC>(set.dense_to_sparse()),
            self.transfer_switching_key::<BC>(set.sparse_to_dense()),
        )
        .unwrap()
    }
}

impl Host {
    /// The coefficient position `j(k)` SlotToCoeff moves the used slot `k < nb_slots` of `dim`
    /// slots to, in units of `dim / nb_slots`: the bit reversal of `k` on `log2(nb_slots)` bits,
    /// followed, when `nb_slots^2 > dim`, by a right circular shift by `log2(dim / nb_slots)` bits.
    /// CoeffToSlot moves it back.
    ///
    /// # Panics
    ///
    /// When `dim` and `nb_slots` are not powers of two with `nb_slots <= dim`, or `k >= nb_slots`.
    pub(crate) fn slot_to_coeff_position(k: usize, dim: usize, nb_slots: usize) -> usize {
        assert!(
            dim.is_power_of_two() && nb_slots.is_power_of_two() && nb_slots <= dim && k < nb_slots,
            "slot position out of range"
        );
        let bits: usize = nb_slots.trailing_zeros() as usize;
        if bits == 0 {
            return 0;
        }
        let reversed: usize = k.reverse_bits() >> (usize::BITS as usize - bits);
        let shift: usize = if nb_slots * nb_slots > dim {
            (dim / nb_slots).trailing_zeros() as usize % bits
        } else {
            0
        };
        if shift == 0 {
            reversed
        } else {
            ((reversed >> shift) | (reversed << (bits - shift))) & (nb_slots - 1)
        }
    }

    /// The lookup table `lut` of a field bootstrapping, `m -> lut[m]` on the slots in
    /// `[0, lut.len())`, as a field bootstrapping variant with the symmetry `symmetry`.
    pub(crate) fn field_variant(symmetry: LutSymmetry, lut: &[u64]) -> GBFVBootstrappingVariant {
        GBFVBootstrappingVariant::Field {
            lut: lut.iter().map(|&v| UBig::from(v)).collect(),
            symmetry,
            lifting: false,
        }
    }

    /// [`Self::field_variant`] with `lifting`: SlotToCoeff modulo `p^2`, on inputs under `t_sq`.
    pub(crate) fn lifted_field_variant(symmetry: LutSymmetry, lut: &[u64]) -> GBFVBootstrappingVariant {
        GBFVBootstrappingVariant::Field {
            lut: lut.iter().map(|&v| UBig::from(v)).collect(),
            symmetry,
            lifting: true,
        }
    }

    /// Whether a ciphertext bootstrapped to `scheduled` bits on a schedule, and to `plain` bits
    /// without one, keeps its budget: within the tolerance of the calibration
    /// ([`GBFVBootstrappingCalibration::new`]), which bounds the loss of the average-case noise,
    /// and the [`NOISE_SLACK_BITS`] of a measured budget, the largest coefficient of one draw, of
    /// its own without a schedule (a ciphertext of high noise, which the schedule barely touches),
    /// or of the worst case `worst_case` the calibration measured without one (a ciphertext of low
    /// noise, which loses more of its own budget but stays near the worst case).
    pub(crate) fn fresh_passes(scheduled: f64, plain: f64, worst_case: f64) -> bool {
        let tolerance: f64 =
            GBFVBootstrappingCalibration::new(Distribution::ZERO, TorusPrecision(0)).tolerance_bits + NOISE_SLACK_BITS;
        scheduled >= plain - tolerance || scheduled >= worst_case - tolerance
    }
}

/// How far below its pinned worst case ([`GBFVBootstrappingPreset::worst_case_budget`]) a
/// bootstrapping's budget without a schedule may fall, in bits: the worst case is the lower budget
/// of the calibration's two secrets, and the budget moves by up to about 2 bits from one secret to
/// another (1.9 bits between the two of the calibration of ring bootstrapping on
/// [`GBFVBootstrappingPreset::N14_BASE2K_47`]). A budget above the pinned one always passes: the
/// pin is a floor.
pub(crate) const WORST_CASE_FLOOR_BITS: f64 = 2.0;

/// `t^2 (1 + X + X^2)` at degree `n`, `n >= 4` a power of two at least the degree of `t`: the
/// square times the cyclotomic unit `(1 - X^3) / (1 - X)`, a generator of `(t^2)` other than
/// `t^2`, in the subring of degree `n`.
pub(crate) fn square_times_unit(t: &GBFVPlaintextModulus, n: usize) -> GBFVPlaintextModulus {
    let mut unit: Vec<IBig> = vec![IBig::ZERO; n];
    unit[..3].fill(IBig::ONE);
    GBFVPlaintextModulus::from_coeffs(negacyclic_mul(&unit, t.square().expect("t^2").ptxt_mod()))
        .expect("valid plaintext modulus")
}

/// A bootstrapping of the tests at a parameter set of [`crate::presets`]: its moduli, setup prepared
/// for the ciphertexts of the set, keys and secret.
pub(crate) struct TestBootstrapping<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl> {
    pub(crate) moduli: Arc<GBFVBootstrappingModuli<BE>>,
    pub(crate) setup: GBFVBootstrappingSetup<BE>,
    pub(crate) prepared: GBFVBootstrappingSetupPrepared<BE>,
    /// The prepared keys, on the side that evaluates: `None` on a client.
    pub(crate) keys: Option<GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>>,
    pub(crate) keys_layout: GBFVBootstrappingKeysLayout,
    pub(crate) layout: GLWELayout,
    /// The prepared dense secret, on the side that encrypts and decrypts: `None` on the
    /// evaluated backend of a run with a client.
    pub(crate) sk: Option<PreparedSecret<BE>>,
    /// The Hamming weight of the dense secret.
    pub(crate) dense_h: usize,
}

impl<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl> TestBootstrapping<BE>
where
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    /// The moduli, setup, layouts and setup prepared on the full schedule of `variant` on the
    /// parameter set `preset`, with neither keys nor secret.
    pub(crate) fn without_keys(module: &Module<BE>, preset: &GBFVBootstrappingPreset, variant: GBFVBootstrappingVariant) -> Self {
        Self::without_keys_with_moduli(module, preset, variant, module.bootstrapping_moduli(preset))
    }

    /// [`Self::without_keys`] on the moduli `moduli` of the set's `t`, for instance with another
    /// generator of `(t^2)`.
    pub(crate) fn without_keys_with_moduli(
        module: &Module<BE>,
        preset: &GBFVBootstrappingPreset,
        variant: GBFVBootstrappingVariant,
        moduli: Arc<GBFVBootstrappingModuli<BE>>,
    ) -> Self {
        assert_eq!(
            module.n(),
            1 << preset.log_n(),
            "{}: the module degree of the set",
            preset.name()
        );
        assert_eq!(*moduli.t(), preset.ptxt_mod(), "{}: the moduli of the set's t", preset.name());
        let setup: GBFVBootstrappingSetup<BE> = module.bootstrapping_setup(&moduli, preset.params(variant)).unwrap();
        let layout: GLWELayout = preset.layout();
        let levels: GBFVBootstrappingLevels = setup.full_levels(layout.k, preset.sparse_k());
        let prepared: GBFVBootstrappingSetupPrepared<BE> = module.prepare_bootstrapping_setup(&setup, &layout, &levels).unwrap();
        let keys_layout: GBFVBootstrappingKeysLayout = preset
            .keys_layout(module, &setup, &prepared)
            .unwrap_or_else(|e| panic!("{}: {e}", preset.name()));
        Self {
            moduli,
            setup,
            prepared,
            keys: None,
            keys_layout,
            layout,
            sk: None,
            dense_h: preset.dense_hamming_weight(),
        }
    }

    /// [`Self::without_keys`] with a secret and its prepared keys, drawn from the sources of `seed`.
    pub(crate) fn new(
        module: &Module<BE>,
        preset: &GBFVBootstrappingPreset,
        variant: GBFVBootstrappingVariant,
        seed: u8,
    ) -> Self {
        let mut boot: Self = Self::without_keys(module, preset, variant);
        let set = boot.key_set(module, seed);
        boot.receive(module, &set);
        boot
    }

    /// Samples the dense secret from the sources of `seed`, which this side keeps, and generates
    /// the keys under it, returned unprepared: the set a client sends to the backend that evaluates.
    pub(crate) fn key_set(&mut self, module: &Module<BE>, seed: u8) -> GBFVBootstrappingKeys<BE::OwnedBuf, BE::ZnxWord> {
        let mut raw: RawSecret<BE> = module.glwe_secret_alloc_from_infos(&self.layout);
        module.glwe_secret_fill_ternary_hw(&mut raw, self.dense_h, &mut SeedRole::Secret.source(module, seed));
        let mut sk: PreparedSecret<BE> = module.glwe_secret_prepared_alloc_from_infos(&self.layout);
        module.glwe_secret_prepare(&mut sk, &raw);
        self.sk = Some(sk);
        let bytes: usize = self.setup.generate_keys_tmp_bytes(module, &self.keys_layout);
        module.bootstrapping_keys(&self.setup, &raw, &self.keys_layout, bytes, seed)
    }

    /// Prepares the keys `set` this side receives.
    pub(crate) fn receive(&mut self, module: &Module<BE>, set: &GBFVBootstrappingKeys<BE::OwnedBuf, BE::ZnxWord>) {
        self.keys = Some(module.prepare_bootstrapping_keys(set));
    }

    /// Prepares the setup again on the schedule `levels`.
    pub(crate) fn schedule(&mut self, module: &Module<BE>, levels: &GBFVBootstrappingLevels) {
        self.prepared = module.prepare_bootstrapping_setup(&self.setup, &self.layout, levels).unwrap();
    }

    /// The schedule of `preset` for the variant of the setup. A ring setup running every
    /// SlotToCoeff stage first has no deferred stage: they run at the ciphertexts' precision.
    pub(crate) fn levels(&self, preset: &GBFVBootstrappingPreset) -> GBFVBootstrappingLevels {
        let mut levels: GBFVBootstrappingLevels = preset.levels(&self.setup.params().variant);
        if levels.deferred_k.len() != self.setup.stc_deferred() {
            levels.deferred_k.clear();
            levels.leading_k = self.layout.k;
        }
        levels
    }

    /// Whether the setup is a ring bootstrapping.
    pub(crate) fn ring(&self) -> bool {
        matches!(self.setup.params().variant, GBFVBootstrappingVariant::Ring { .. })
    }

    /// The prepared dense secret; panics on the evaluated backend of a run with a client.
    pub(crate) fn sk(&self) -> &PreparedSecret<BE> {
        self.sk.as_ref().expect("the secret lives on the client")
    }

    /// The prepared keys; panics on a client.
    pub(crate) fn keys(&self) -> &GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> {
        self.keys.as_ref().expect("the keys live on the evaluated backend")
    }

    /// The characteristic `p` of `t`.
    pub(crate) fn p(&self) -> UBig {
        self.moduli.encoder().characteristic().clone()
    }

    /// Random slots the bootstrapping takes, from `seed`: in `[0, p)` for ring bootstrapping, in
    /// `[0, aux)` for field bootstrapping, and `m + aux v` modulo `p^2` for lifted field
    /// bootstrapping, `m` in `[0, aux)` and the overflow `v` in `[-LIFTED_OVERFLOW,
    /// LIFTED_OVERFLOW]`.
    pub(crate) fn input(&self, seed: u64) -> Vec<UBig> {
        let nb_slots: usize = self.setup.nb_slots();
        match &self.setup.params().variant {
            GBFVBootstrappingVariant::Ring { .. } => Host::reduced(&Host::pseudo_random(nb_slots, seed, 20), &self.p()),
            GBFVBootstrappingVariant::Field { lut, lifting, .. } => {
                let aux: UBig = UBig::from(lut.len());
                let messages: Vec<UBig> = Host::reduced(&Host::pseudo_random(nb_slots, seed, 20), &aux);
                if !lifting {
                    return messages;
                }
                let span: UBig = UBig::from(2 * LIFTED_OVERFLOW + 1);
                let overflows: Vec<UBig> = Host::reduced(&Host::pseudo_random(nb_slots, seed ^ 0x0F10, 20), &span);
                let p: UBig = self.p();
                let p_square: IBig = IBig::from(&p * &p);
                messages
                    .into_iter()
                    .zip(overflows)
                    .map(|(m, v)| {
                        let v: IBig = IBig::from(v) - IBig::from(LIFTED_OVERFLOW);
                        (IBig::from(m) + IBig::from(aux.clone()) * v).rem_euclid(&p_square)
                    })
                    .collect()
            }
        }
    }

    /// The message `m` in `[0, aux)` of a slot of [`Self::input`] of field bootstrapping, without
    /// its overflow: lifted, the slot centered modulo `p^2`, taken modulo `aux`; else the slot.
    pub(crate) fn message_of(&self, slot: &UBig) -> usize {
        let GBFVBootstrappingVariant::Field { lut, lifting, .. } = &self.setup.params().variant else {
            panic!("a message of field bootstrapping");
        };
        if !lifting {
            return usize::try_from(slot).unwrap();
        }
        let p: UBig = self.p();
        let p_square: UBig = &p * &p;
        let centered: IBig = if slot > &(&p_square >> 1) {
            IBig::from(slot.clone()) - IBig::from(p_square)
        } else {
            IBig::from(slot.clone())
        };
        usize::try_from(&centered.rem_euclid(IBig::from(lut.len()))).unwrap()
    }

    /// The slots the bootstrapping of the slots `vector` decrypts to: `lut[m]` for field
    /// bootstrapping, `m` the message of a slot without its overflow, `vector` for ring
    /// bootstrapping.
    pub(crate) fn expected(&self, vector: &[UBig]) -> Vec<UBig> {
        match &self.setup.params().variant {
            GBFVBootstrappingVariant::Ring { .. } => vector.to_vec(),
            GBFVBootstrappingVariant::Field { lut, .. } => {
                let p: UBig = self.p();
                vector.iter().map(|slot| lut[self.message_of(slot)].clone() % &p).collect()
            }
        }
    }

    /// The ring element of the subring of degree `dim` whose slots of `t` hold `vector`, embedded
    /// at the module degree.
    pub(crate) fn message(&self, module: &Module<BE>, vector: &[UBig]) -> Vec<IBig> {
        let dim: usize = self.setup.params().dim;
        let slots: Vec<IBig> = vector.iter().cloned().map(IBig::from).collect();
        let poly: Vec<IBig> = module
            .embed(self.moduli.encoder(), &slots, dim / vector.len(), CT_BASE2K)
            .unwrap()
            .into_iter()
            .map(IBig::from)
            .collect();
        Host::embedded(&poly, module.n())
    }

    /// The plaintext modulus the bootstrapping takes: `t`, or `t_sq` for lifted field
    /// bootstrapping.
    pub(crate) fn input_modulus(&self) -> &GBFVPlaintextModulus {
        self.moduli.get(self.setup.params().variant.input_modulus())
    }

    /// The input modulus prepared for the ciphertexts of the setup's layout and plaintexts of
    /// `pt_k` bits.
    pub(crate) fn input_prepared(&self, module: &Module<BE>, pt_k: TorusPrecision) -> GBFVPlaintextModulusPrepared<BE> {
        module.prepare_ptxt_mod(self.input_modulus(), &self.layout, pt_k)
    }

    /// A fresh encryption under the input modulus (`t`, or `t_sq` for lifted field
    /// bootstrapping) of the slots `vector`, from the sources of `seed`.
    pub(crate) fn encrypt(&self, module: &Module<BE>, vector: &[UBig], seed: u8) -> GBFVCiphertextOwned<BE> {
        let (pt, _) = module.flattened_plaintext_at(
            self.input_modulus(),
            &self.message(module, vector),
            self.layout.base2k.as_usize(),
        );
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&self.layout);
        module.encrypt(
            &mut ct,
            &pt,
            &self.input_prepared(module, pt.encoded_k()),
            self.sk(),
            &mut EncryptionSources::new(module, seed),
        );
        ct.set_ptxt_mod_id(self.input_modulus().id());
        ct
    }

    /// `ct` bootstrapped with the operation of the setup's variant, in an arena of its query.
    pub(crate) fn bootstrap(&self, module: &Module<BE>, ct: &GBFVCiphertextOwned<BE>) -> GBFVCiphertextOwned<BE> {
        self.bootstrap_at(module, ct, self.layout.k, 0xB5)
    }

    /// [`Self::bootstrap`] into a destination of the precision `k` dirtied with `fill`.
    pub(crate) fn bootstrap_at(
        &self,
        module: &Module<BE>,
        ct: &GBFVCiphertextOwned<BE>,
        k: TorusPrecision,
        fill: u8,
    ) -> GBFVCiphertextOwned<BE> {
        let layout: &GLWELayout = &self.layout;
        let dst_layout: GLWELayout = GLWELayout { k, ..*layout };
        let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&dst_layout);
        HostCiphertext::dirty::<BE>(&mut dst, fill);
        let bytes: usize = module.gbfv_bootstrap_tmp_bytes(&dst_layout, ct, &self.prepared, &self.keys_layout);
        with_scratch::<BE, _>(bytes, |s| module.gbfv_bootstrap(&mut dst, ct, &self.prepared, self.keys(), s)).unwrap();
        dst
    }

    /// The slots of `t` that `ct` decrypts to, modulo `p`: the coefficients of the subring of
    /// degree `dim`, through the batch encoder.
    pub(crate) fn slots(&self, module: &Module<BE>, ct: &GBFVCiphertextOwned<BE>) -> Vec<UBig> {
        let dim: usize = self.setup.params().dim;
        let t_prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(
            self.moduli.t(),
            &GLWELayout {
                k: ct.k(),
                ..self.layout
            },
            TorusPrecision(64),
        );
        let decrypted: Vec<IBig> = decrypt(module, ct, &t_prepared, self.sk(), self.layout.base2k.as_usize());
        let stride: usize = module.n() / dim;
        for (index, c) in decrypted.iter().enumerate() {
            assert!(
                index % stride == 0 || *c == IBig::ZERO,
                "the result lives in the subring of degree {dim}"
            );
        }
        let subring: Vec<IBig> = decrypted.into_iter().step_by(stride).collect();
        let p: UBig = self.p();
        module
            .retrieve(self.moduli.encoder(), &subring, dim / self.setup.nb_slots())
            .unwrap()
            .into_iter()
            .map(|slot| slot % &p)
            .collect()
    }

    /// The steps of the bootstrapping, in the order it runs them.
    pub(crate) fn steps(&self) -> Vec<GBFVBootstrappingStep> {
        GBFVBootstrappingStep::of(&self.prepared)
    }

    /// The bootstrapping of `a` replayed step by step through the API, each operation on a dirty
    /// destination in an arena of its own query, as the bootstrapping runs it: at each step's
    /// precision, with the precision and plaintext-modulus switches between them. Returns each
    /// step with its input and the precision of its output, and the result.
    pub(crate) fn replay(
        &self,
        module: &Module<BE>,
        a: &GBFVCiphertextOwned<BE>,
    ) -> (Vec<ReplayedStep<BE>>, GBFVCiphertextOwned<BE>) {
        let levels: &GBFVBootstrappingLevels = self.prepared.levels();
        let mut cur: GBFVCiphertextOwned<BE> = self.switch(module, a, levels.leading_k);
        self.moduli
            .switch_ptxt_mod(&mut cur, self.setup.params().variant.slot_to_coeff_modulus())
            .unwrap();
        let mut replayed: Vec<ReplayedStep<BE>> = Vec::new();
        let mut previous: Option<GBFVBootstrappingStep> = None;
        for step in self.steps() {
            cur = self.before(module, previous, step, cur);
            let out_k: TorusPrecision = self.out_k(step, &cur);
            let out: GBFVCiphertextOwned<BE> = self.apply(module, step, &cur, out_k);
            replayed.push(ReplayedStep { step, input: cur, out_k });
            cur = out;
            previous = Some(step);
        }
        self.moduli.switch_ptxt_mod(&mut cur, GBFVBootstrappingModulus::T).unwrap();
        (replayed, cur)
    }

    /// The precision and plaintext-modulus switches the bootstrapping runs on the output `cur` of
    /// the step `previous` before the step `step`: to `t^2` or `t` and to the polynomial's
    /// precision before the polynomial, to `p` before the first deferred SlotToCoeff stage.
    pub(crate) fn before(
        &self,
        module: &Module<BE>,
        previous: Option<GBFVBootstrappingStep>,
        step: GBFVBootstrappingStep,
        mut cur: GBFVCiphertextOwned<BE>,
    ) -> GBFVCiphertextOwned<BE> {
        use GBFVBootstrappingStep::*;
        let levels: &GBFVBootstrappingLevels = self.prepared.levels();
        if step == Polynomial {
            let modulus = if self.ring() {
                GBFVBootstrappingModulus::TSquare
            } else {
                GBFVBootstrappingModulus::T
            };
            self.moduli.switch_ptxt_mod(&mut cur, modulus).unwrap();
            if cur.k() != levels.poly_k {
                cur = self.switch(module, &cur, levels.poly_k);
            }
        }
        if previous == Some(Polynomial) && matches!(step, SlotToCoeff(_)) {
            self.moduli.switch_ptxt_mod(&mut cur, GBFVBootstrappingModulus::P).unwrap();
        }
        cur
    }

    /// The precision of the output of `step` on the input `cur` on the setup's schedule.
    fn out_k(&self, step: GBFVBootstrappingStep, cur: &GBFVCiphertextOwned<BE>) -> TorusPrecision {
        use GBFVBootstrappingStep::*;
        let levels: &GBFVBootstrappingLevels = self.prepared.levels();
        match step {
            SlotToCoeff(i) if i < self.prepared.stc_deferred() => levels.deferred_k[i],
            SlotToCoeff(_) => levels.leading_k,
            ModRaise => self.layout.k,
            CoeffToSlot(i) => levels.cts_k[i],
            Polynomial => levels.poly_k,
            StcMultiplier | ScaledTrace | CtsMultiplier => cur.k(),
        }
    }

    /// `cur` switched to the precision `k`.
    fn switch(&self, module: &Module<BE>, cur: &GBFVCiphertextOwned<BE>, k: TorusPrecision) -> GBFVCiphertextOwned<BE> {
        let layout: GLWELayout = GLWELayout { k, ..self.layout };
        let mut out: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        with_scratch::<BE, _>(module.gbfv_mod_switch_tmp_bytes(&layout, cur), |s| {
            module.gbfv_mod_switch(&mut out, cur, s)
        })
        .unwrap();
        out
    }

    /// `step` on `input` through the API, into a dirty destination of the precision `out_k`, or
    /// in place on a copy, in an arena of exactly its query.
    pub(crate) fn apply(
        &self,
        module: &Module<BE>,
        step: GBFVBootstrappingStep,
        input: &GBFVCiphertextOwned<BE>,
        out_k: TorusPrecision,
    ) -> GBFVCiphertextOwned<BE> {
        use GBFVBootstrappingStep::*;
        let setup: &GBFVBootstrappingSetupPrepared<BE> = &self.prepared;
        let keys = self.keys();
        // The query of an operation looking up automorphism keys is the largest over their layouts.
        let keys_layout: &GBFVBootstrappingKeysLayout = &self.keys_layout;
        let mut out: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&GLWELayout { k: out_k, ..self.layout });
        HostCiphertext::dirty::<BE>(&mut out, 0xA7);
        match step {
            SlotToCoeff(i) | CoeffToSlot(i) => {
                let map = match step {
                    SlotToCoeff(_) => &setup.stc_maps()[i],
                    _ => &setup.cts_maps()[i],
                };
                let bytes: usize = keys_layout
                    .automorphism_key_layouts()
                    .map(|key| module.gbfv_linear_transformation_eval_tmp_bytes(&out, input, map, key))
                    .max()
                    .unwrap_or(0);
                with_scratch::<BE, _>(bytes, |s| {
                    module.gbfv_linear_transformation_eval(&mut out, input, map, keys, s)
                })
                .unwrap();
            }
            StcMultiplier | CtsMultiplier => {
                let multiplier = match step {
                    StcMultiplier => setup.stc_multiplier(),
                    _ => setup.cts_multiplier(),
                }
                .expect("a setup without stages has its multiplier");
                out = module.copy_ciphertext(input);
                with_scratch::<BE, _>(module.gbfv_mul_pt_tmp_bytes(&out, &out, multiplier), |s| {
                    module.gbfv_mul_pt_assign(&mut out, multiplier, s)
                })
                .unwrap();
            }
            ModRaise => {
                let bytes: usize = module.gbfv_mod_raise_tmp_bytes(&out, input, setup, keys_layout);
                with_scratch::<BE, _>(bytes, |s| module.gbfv_mod_raise(&mut out, input, setup, keys, s)).unwrap();
            }
            ScaledTrace => {
                out = module.copy_ciphertext(input);
                let bytes: usize = keys_layout
                    .automorphism_key_layouts()
                    .map(|key| module.gbfv_scaled_trace_tmp_bytes(&out, &out, key))
                    .max()
                    .unwrap_or(0);
                with_scratch::<BE, _>(bytes, |s| {
                    module.gbfv_scaled_trace_assign(Degree(setup.nb_slots() as u32), &mut out, keys, s)
                })
                .unwrap();
            }
            Polynomial => {
                let tsk = keys.tensor_key();
                let bytes: usize =
                    module.gbfv_eval_poly_tmp_bytes(&out, input, setup.polynomial(), setup.polynomial_ptxt_mod(), tsk);
                with_scratch::<BE, _>(bytes, |s| {
                    module.gbfv_eval_poly(&mut out, input, setup.polynomial(), setup.polynomial_ptxt_mod(), tsk, s)
                })
                .unwrap();
            }
        }
        out
    }
}

/// One step of a replayed bootstrapping ([`TestBootstrapping::replay`]): the step, its input and
/// the precision of its output.
pub(crate) struct ReplayedStep<BE: Backend> {
    pub(crate) step: GBFVBootstrappingStep,
    pub(crate) input: GBFVCiphertextOwned<BE>,
    pub(crate) out_k: TorusPrecision,
}

/// One step of the bootstrapping, as [`GBFVBootstrappingRun::steps`] lists them in the order
/// the bootstrapping runs them: the operations it is built from, without the precision and
/// plaintext-modulus switches between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GBFVBootstrappingStep {
    /// The SlotToCoeff stage of the setup's map `i`
    /// ([`GBFVBootstrappingSetupPrepared::stc_maps`]): before the mod raise from the number
    /// of deferred stages on, after the polynomial below it.
    SlotToCoeff(usize),
    /// The field multiplier of a field setup without SlotToCoeff stages.
    StcMultiplier,
    /// The mod raise with the sparse secret, its mod up included.
    ModRaise,
    /// The scaled trace to the slots' subring.
    ScaledTrace,
    /// The CoeffToSlot stage of the setup's map `i`
    /// ([`GBFVBootstrappingSetupPrepared::cts_maps`]).
    CoeffToSlot(usize),
    /// The folded constant of a setup without CoeffToSlot stages.
    CtsMultiplier,
    /// The digit-extraction polynomial.
    Polynomial,
}

impl std::fmt::Display for GBFVBootstrappingStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SlotToCoeff(i) => write!(f, "stc{i}"),
            Self::StcMultiplier => write!(f, "stc_multiplier"),
            Self::ModRaise => write!(f, "mod_raise"),
            Self::ScaledTrace => write!(f, "scaled_trace"),
            Self::CoeffToSlot(i) => write!(f, "cts{i}"),
            Self::CtsMultiplier => write!(f, "cts_multiplier"),
            Self::Polynomial => write!(f, "polynomial"),
        }
    }
}

impl GBFVBootstrappingStep {
    /// The steps of the bootstrapping of `setup`, in the order it runs them.
    pub(crate) fn of<BE: GBFVBootstrappingImpl>(setup: &GBFVBootstrappingSetupPrepared<BE>) -> Vec<Self> {
        use GBFVBootstrappingStep::*;
        let ring: bool = matches!(setup.params().variant, GBFVBootstrappingVariant::Ring { .. });
        let deferred: usize = setup.stc_deferred();
        let mut steps: Vec<Self> = (deferred..setup.stc_maps().len()).map(SlotToCoeff).collect();
        if !ring && setup.stc_maps().is_empty() {
            steps.push(StcMultiplier);
        }
        steps.extend([ModRaise, ScaledTrace]);
        steps.extend((0..setup.cts_maps().len()).map(CoeffToSlot));
        if setup.cts_maps().is_empty() {
            steps.push(CtsMultiplier);
        }
        steps.push(Polynomial);
        steps.extend((0..deferred).map(SlotToCoeff));
        steps
    }

    /// The steps of [`GBFVBootstrappingRun::n14`] for `ring`, without building it: the SlotToCoeff
    /// stage after the two deferred ones, the mod raise, the trace, the three CoeffToSlot
    /// stages, the polynomial and the two deferred stages for ring bootstrapping, the three
    /// SlotToCoeff stages first for field bootstrapping.
    pub fn n14(ring: bool) -> Vec<Self> {
        use GBFVBootstrappingStep::*;
        let middle = [
            ModRaise,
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
}

/// The lookup table of the field bootstrapping tests: the auxiliary modulus 4, so slots in
/// `[0, 4)`, mapped by the cyclic shift `m -> m - 1 mod 4`.
pub(crate) const FIELD_LUT: [u64; 4] = [3, 0, 1, 2];

/// The largest overflow `|v|` of the slots `m + aux v` of the inputs of lifted field
/// bootstrapping, as the Magma reference tests it.
pub(crate) const LIFTED_OVERFLOW: u64 = 3;

/// The ring or field bootstrapping of the `N = 2^14` tests
/// ([`test_gbfv_bootstrap_ring`], [`test_gbfv_bootstrap_field`]), built once for a benchmark: the
/// setup, prepared on the schedule preset of the tests or without a schedule, the keys of a seeded
/// secret, an encryption of random slots and the slots its bootstrapping returns. [`Self::check`]
/// verifies a bootstrapping's result, and [`Self::step_input`] gives the input of each step, as the
/// bootstrapping computes it.
///
/// [`Self::n14_with_client`] splits the run as an application does: a client backend holds the
/// secret, generates the keys and encrypts, and the evaluated backend holds only the setup, the
/// prepared keys and the ciphertexts.
///
/// [`test_gbfv_bootstrap_ring`]: crate::test_suite::noise::bootstrapping::test_gbfv_bootstrap_ring
/// [`test_gbfv_bootstrap_field`]: crate::test_suite::noise::bootstrapping::test_gbfv_bootstrap_field
pub struct GBFVBootstrappingRun<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl> {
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

impl<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl> GBFVBootstrappingRun<BE>
where
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    /// The variant of the `N = 2^14` runs: ring bootstrapping, or field bootstrapping with the
    /// lookup table of the tests.
    fn variant(ring: bool) -> GBFVBootstrappingVariant {
        if ring {
            GBFVBootstrappingVariant::Ring { stc_first: false }
        } else {
            Host::field_variant(LutSymmetry::None, &FIELD_LUT)
        }
    }

    /// Ring bootstrapping (`ring`) or field bootstrapping with the lookup table of the tests, at
    /// the parameters of the `N = 2^14` tests, on their schedule preset when `scheduled`, for a
    /// module of degree `2^14`.
    pub fn n14(module: &Module<BE>, ring: bool, scheduled: bool) -> Self {
        Self::n14_with_params(module, ring, scheduled, &GBFVBootstrappingPreset::N14_BASE2K_17)
    }

    /// [`Self::n14`] on the parameter set `params`, on its schedule preset when `scheduled`;
    /// panics unless `params` keeps 128 bits of security. The 47-bit digits of
    /// [`GBFVBootstrappingPreset::N14_BASE2K_47`] take a backend serving them at degree `2^14`.
    pub fn n14_with_params(module: &Module<BE>, ring: bool, scheduled: bool, params: &GBFVBootstrappingPreset) -> Self {
        let mut boot: TestBootstrapping<BE> = TestBootstrapping::new(module, params, Self::variant(ring), 0xBE);
        if scheduled {
            boot.schedule(module, &params.levels(&boot.setup.params().variant));
        }
        let vector: Vec<UBig> = boot.input(0xB1);
        let expected: Vec<UBig> = boot.expected(&vector);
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
        BC: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + 'static,
        Module<BC>: GBFVBootstrappingTestModule<BC>,
        BE::OwnedBuf: CopyToHost + CopyFromHost,
        BC::OwnedBuf: CopyToHost + CopyFromHost,
    {
        let variant: GBFVBootstrappingVariant = Self::variant(ring);
        // The client's side: the setup its encoder and layouts come from, the secret and the keys.
        let mut client_boot: TestBootstrapping<BC> = TestBootstrapping::without_keys(&client, params, variant.clone());
        let set = client_boot.key_set(&client, 0xBE);
        // The evaluated backend's side: its own setup, and the keys it receives, prepared.
        let mut boot: TestBootstrapping<BE> = TestBootstrapping::without_keys(module, params, variant);
        boot.receive(module, &module.transfer_bootstrapping_keys::<BC>(&set));
        drop(set);
        if scheduled {
            boot.schedule(module, &params.levels(&boot.setup.params().variant));
        }
        let vector: Vec<UBig> = boot.input(0xB1);
        let expected: Vec<UBig> = boot.expected(&vector);
        let input: GBFVCiphertextOwned<BE> = module.transfer_ciphertext::<BC>(&client_boot.encrypt(&client, &vector, 0xB2));
        let on_client: ClientCheck<BE> = Box::new(move |out: &GBFVCiphertextOwned<BE>| {
            let out: GBFVCiphertextOwned<BC> = client.transfer_ciphertext::<BE>(out);
            (
                client_boot.slots(&client, &out),
                noise_budget(&client, &out, client_boot.moduli.t(), client_boot.sk()),
            )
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
        self.boot.steps()
    }

    /// The input of `step`, as the bootstrapping of [`Self::input`] computes it, and the layout of
    /// the step's output.
    pub fn step_input(&self, module: &Module<BE>, step: GBFVBootstrappingStep) -> (GBFVCiphertextOwned<BE>, GLWELayout) {
        let (replayed, _) = self.boot.replay(module, &self.input);
        let replayed: ReplayedStep<BE> = replayed
            .into_iter()
            .find(|replayed| replayed.step == step)
            .unwrap_or_else(|| panic!("{step} is not a step of the setup"));
        (
            replayed.input,
            GLWELayout {
                k: replayed.out_k,
                ..self.boot.layout
            },
        )
    }

    /// The noise budget of `out`, a bootstrapping of [`Self::input`], in bits; panics unless it
    /// decrypts to the slots the bootstrapping returns.
    pub fn check(&self, module: &Module<BE>, out: &GBFVCiphertextOwned<BE>) -> f64 {
        let (slots, budget): (Vec<UBig>, f64) = match &self.on_client {
            Some(on_client) => on_client(out),
            None => (
                self.boot.slots(module, out),
                noise_budget(module, out, self.boot.moduli.t(), self.boot.sk()),
            ),
        };
        assert_eq!(slots, self.expected, "the bootstrapping decrypts to the expected slots");
        budget
    }
}
