//! Bootstrapping fixtures at small parameters: setups, keys, a bootstrapping bound to its secret and keys,
//! its steps, and its precision schedules.

use std::sync::Arc;

use anyhow::Result;
use dashu_int::{IBig, UBig};
use poulpy_core::{
    Distribution,
    api::{GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{
        Degree, Dnum, GGLWEPreparedToBackendRef, GLWELayout, GLWESecretAlloc, GLWETensorKeyLayout, IntPolyInfos, LWEInfos,
        TorusPrecision,
    },
    test_suite::{assert_wipes_scratch, with_scratch},
};
use poulpy_hal::{
    layouts::{Backend, CopyFromHost, CopyToHost, Module},
    source::Source,
};

use crate::{
    api::{
        GBFVBootstrappingOps, GBFVInnerProductOps, GBFVLinearTransformationHostOps, GBFVLinearTransformationOps,
        GBFVLinearTransformationPreparedFactory, GBFVModSwitchOps, GBFVMulOps, GBFVPolynomialEvaluationOps,
        GBFVPolynomialPreparedFactory, GBFVScaledTraceOps,
    },
    bootstrapping::{GBFVBootstrappingCalibration, polynomial::LutSymmetry},
    layouts::{
        GBFVBootstrappingKeys, GBFVBootstrappingKeysLayout, GBFVBootstrappingKeysPrepared, GBFVBootstrappingLevels,
        GBFVBootstrappingModuli, GBFVBootstrappingModulus, GBFVBootstrappingParams, GBFVBootstrappingSetup,
        GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextAlloc,
        GBFVPlaintextModulusPrepared, SetGBFVInfos,
    },
    oep::{GBFVBootstrappingImpl, GBFVEncodingImpl, GBFVEncryptionImpl, GBFVGridImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        Host, TestLayouts,
        encoding::{EncodingTestOps, magma_modulus},
        encryption::{
            CT_BASE2K, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, PreparedSecret, RawSecret, decrypt,
        },
    },
};

/// Operations the bootstrapping tests run: those of [`GBFVEncryptionTestModule`], the host
/// encoding of linear transformations, their preparation and evaluation, the polynomial
/// evaluation and its preparation, the products, the scaled trace, the inner product, the
/// modulus switch and bootstrapping. A bound of the bootstrapping suite functions,
/// blanket-implemented for every module implementing those operations.
pub trait GBFVBootstrappingTestModule<BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVGridImpl>:
    GBFVEncryptionTestModule<BE>
    + GBFVLinearTransformationHostOps<BE>
    + GBFVLinearTransformationOps<BE>
    + GBFVLinearTransformationPreparedFactory<BE>
    + GBFVPolynomialEvaluationOps<BE>
    + GBFVPolynomialPreparedFactory<BE>
    + GBFVMulOps<BE>
    + GBFVScaledTraceOps<BE>
    + GBFVInnerProductOps<BE>
    + GBFVModSwitchOps<BE>
    + GBFVBootstrappingOps<BE>
    + GBFVPlaintextAlloc<BE>
{
}

impl<BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVGridImpl, M> GBFVBootstrappingTestModule<BE> for M where
    M: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVLinearTransformationPreparedFactory<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVScaledTraceOps<BE>
        + GBFVInnerProductOps<BE>
        + GBFVModSwitchOps<BE>
        + GBFVBootstrappingOps<BE>
        + GBFVPlaintextAlloc<BE>
{
}

/// The bootstrapping moduli of the Magma modulus `X^32 - 2`: `t` of degree 16 and `p = 65537`,
/// with the encoder at degree 512.
pub(crate) fn setup_moduli<BE: GBFVEncodingImpl>(module: &Module<BE>) -> Arc<GBFVBootstrappingModuli<BE>> {
    Arc::new(GBFVBootstrappingModuli::new(module, &magma_modulus(), 2, 9).unwrap())
}

/// The bootstrapping setup of `params`, in an arena of exactly its query.
pub(crate) fn bootstrapping_setup<BE>(
    module: &Module<BE>,
    moduli: &Arc<GBFVBootstrappingModuli<BE>>,
    params: GBFVBootstrappingParams,
) -> Result<GBFVBootstrappingSetup<BE>>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearTransformationHostOps<BE>,
{
    with_scratch::<BE, _>(GBFVBootstrappingSetup::new_tmp_bytes(module, moduli, &params), |scratch| {
        GBFVBootstrappingSetup::new(module, moduli.clone(), params, scratch)
    })
}

/// `setup` prepared for the ciphertexts of `layout`, in an arena of exactly its query.
pub(crate) fn prepare_setup<BE>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetup<BE>,
    layout: &GLWELayout,
) -> Result<GBFVBootstrappingSetupPrepared<BE>>
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVGridImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let levels: GBFVBootstrappingLevels = setup.full_levels(layout.k, layout.k);
    with_scratch::<BE, _>(setup.prepare_tmp_bytes(module, layout, &levels), |scratch| {
        setup.prepare(module, layout, &levels, scratch)
    })
}

/// [`prepare_setup`] with the sparse ciphertext of the inner product at the precision `sparse_k`,
/// every other step at the precision of `layout`.
pub(crate) fn prepare_setup_at<BE>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetup<BE>,
    layout: &GLWELayout,
    sparse_k: usize,
) -> Result<GBFVBootstrappingSetupPrepared<BE>>
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVGridImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let levels: GBFVBootstrappingLevels = setup.full_levels(layout.k, sparse_k.into());
    with_scratch::<BE, _>(setup.prepare_tmp_bytes(module, layout, &levels), |scratch| {
        setup.prepare(module, layout, &levels, scratch)
    })
}

/// The key layouts of a bootstrapping of the ciphertexts of `layout`: one automorphism key per
/// element of `galois` covering them, a tensor key covering products of width `k_in`, both
/// in digits of one limb, and both encapsulation keys at the digit width of `layout`.
pub(crate) fn bootstrapping_keys_layout(galois: &[i64], layout: &GLWELayout, k_in: usize) -> GBFVBootstrappingKeysLayout {
    GBFVBootstrappingKeysLayout {
        automorphism_keys: galois.iter().map(|&g| (g, TestLayouts::automorphism_key(layout))).collect(),
        tensor_key: GLWETensorKeyLayout {
            n: layout.n,
            base2k: layout.base2k,
            dnum: Dnum(k_in.div_ceil(CT_BASE2K) as u32),
            k_aux: TorusPrecision((CT_BASE2K + layout.n.log2()) as u32),
            rank: layout.rank,
            k_digit: TorusPrecision(CT_BASE2K as u32),
        },
        dense_to_sparse: TestLayouts::switching_key(layout, CT_BASE2K),
        sparse_to_dense: TestLayouts::switching_key(layout, CT_BASE2K),
    }
}

/// The bootstrapping keys of `sk` at `layout`, in an arena of exactly their query, which the
/// generation wipes.
pub(crate) fn generate_bootstrapping_keys<BE>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetup<BE>,
    sk: &RawSecret<BE>,
    layout: &GBFVBootstrappingKeysLayout,
    bytes: usize,
) -> GBFVBootstrappingKeys<BE::OwnedBuf, BE::ZnxWord>
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVGridImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let mut set = None;
    assert_wipes_scratch::<BE>(bytes, |scratch| {
        set = Some(
            setup
                .generate_keys(
                    module,
                    sk,
                    layout,
                    &mut Source::new([0x71; 32]),
                    &mut Source::new([0x72; 32]),
                    &mut Source::new([0x73; 32]),
                    scratch,
                )
                .unwrap(),
        )
    });
    set.unwrap()
}

/// A bootstrapping of the tests: its moduli, setup prepared for one ciphertext layout, keys and
/// secret. [`small_bootstrapping`] builds it at an insecure parameter set of the default suites
/// ([`GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS`], at the module degree 512), and
/// [`n14_bootstrapping`] at those of the `N = 2^14` tests.
pub(crate) struct TestBootstrapping<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl> {
    pub(crate) moduli: Arc<GBFVBootstrappingModuli<BE>>,
    pub(crate) setup: GBFVBootstrappingSetup<BE>,
    pub(crate) prepared: GBFVBootstrappingSetupPrepared<BE>,
    /// The prepared keys, on the side that evaluates: `None` on a client
    /// ([`GBFVBootstrappingRun::n14_with_client`]).
    pub(crate) keys: Option<GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>>,
    pub(crate) keys_layout: GBFVBootstrappingKeysLayout,
    pub(crate) layout: GLWELayout,
    /// The prepared dense secret, on the side that encrypts and decrypts: `None` on the
    /// evaluated backend of [`GBFVBootstrappingRun::n14_with_client`].
    pub(crate) sk: Option<PreparedSecret<BE>>,
    pub(crate) sparse_k: usize,
    /// The Hamming weight of the dense secret.
    pub(crate) dense_h: usize,
}

/// The setup, prepared setup and keys of a [`TestBootstrapping`] of `variant` on the parameter set
/// `preset`.
pub(crate) fn small_bootstrapping<BE>(
    module: &Module<BE>,
    preset: &GBFVBootstrappingPreset,
    variant: GBFVBootstrappingVariant,
) -> TestBootstrapping<BE>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    small_bootstrapping_and_keys(module, preset, variant).0
}

/// [`small_bootstrapping`] and its key set, unprepared: the keys a client sends to the backend
/// that evaluates ([`small_bootstrapping_with_keys`]).
pub(crate) fn small_bootstrapping_and_keys<BE>(
    module: &Module<BE>,
    preset: &GBFVBootstrappingPreset,
    variant: GBFVBootstrappingVariant,
) -> (TestBootstrapping<BE>, GBFVBootstrappingKeys<BE::OwnedBuf, i64>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let mut boot: TestBootstrapping<BE> = small_setup(module, preset, variant);
    let (raw, sk) = module.secret_pair(&boot.layout, 0x2B);
    let set = generate_bootstrapping_keys(
        module,
        &boot.setup,
        &raw,
        &boot.keys_layout,
        boot.setup.generate_keys_tmp_bytes(module, &boot.keys_layout),
    );
    boot.keys = Some(with_scratch::<BE, _>(set.prepare_tmp_bytes(module), |scratch| set.prepare(module, scratch)).unwrap());
    boot.sk = Some(sk);
    (boot, set)
}

/// The setup of [`small_bootstrapping`] with the keys `set` it receives, prepared, and no secret:
/// the side that evaluates.
pub(crate) fn small_bootstrapping_with_keys<BE>(
    module: &Module<BE>,
    preset: &GBFVBootstrappingPreset,
    variant: GBFVBootstrappingVariant,
    set: &GBFVBootstrappingKeys<BE::OwnedBuf, i64>,
) -> TestBootstrapping<BE>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let mut boot: TestBootstrapping<BE> = small_setup(module, preset, variant);
    boot.keys = Some(with_scratch::<BE, _>(set.prepare_tmp_bytes(module), |scratch| set.prepare(module, scratch)).unwrap());
    boot
}

/// The moduli, setup, layouts and setup prepared without a schedule of [`small_bootstrapping`],
/// with neither keys nor secret.
fn small_setup<BE>(
    module: &Module<BE>,
    preset: &GBFVBootstrappingPreset,
    variant: GBFVBootstrappingVariant,
) -> TestBootstrapping<BE>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let moduli: Arc<GBFVBootstrappingModuli<BE>> =
        Arc::new(GBFVBootstrappingModuli::new(module, &preset.ptxt_mod(), 2, preset.log_n()).unwrap());
    let setup: GBFVBootstrappingSetup<BE> = bootstrapping_setup(module, &moduli, preset.params(variant)).unwrap();
    let layout: GLWELayout = preset.layout();
    let sparse_k: usize = preset.sparse_k().as_usize();
    let prepared: GBFVBootstrappingSetupPrepared<BE> = prepare_setup_at(module, &setup, &layout, sparse_k).unwrap();
    let keys_layout: GBFVBootstrappingKeysLayout = preset.keys_layout(module, &setup, &prepared).unwrap();
    TestBootstrapping {
        moduli,
        setup,
        prepared,
        keys: None,
        keys_layout,
        layout,
        sk: None,
        sparse_k,
        dense_h: preset.dense_hamming_weight(),
    }
}

/// A dense secret of Hamming weight `dense_h` at the layout `layout` and the bootstrapping keys of
/// `setup` under it, of the layouts `keys_layout`, all drawn from sources of `seed`.
pub(crate) fn seeded_keys<BE>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetup<BE>,
    keys_layout: &GBFVBootstrappingKeysLayout,
    layout: &GLWELayout,
    dense_h: usize,
    seed: u8,
) -> (PreparedSecret<BE>, GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let (sk, set) = seeded_key_set(module, setup, keys_layout, layout, dense_h, seed);
    let keys: GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> =
        with_scratch::<BE, _>(set.prepare_tmp_bytes(module), |scratch| set.prepare(module, scratch)).unwrap();
    (sk, keys)
}

/// [`seeded_keys`] with the keys unprepared: the set a client generates and sends to the backend
/// that evaluates.
pub(crate) fn seeded_key_set<BE>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetup<BE>,
    keys_layout: &GBFVBootstrappingKeysLayout,
    layout: &GLWELayout,
    dense_h: usize,
    seed: u8,
) -> (PreparedSecret<BE>, GBFVBootstrappingKeys<BE::OwnedBuf, BE::ZnxWord>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let mut raw: RawSecret<BE> = module.glwe_secret_alloc_from_infos(layout);
    module.glwe_secret_fill_ternary_hw(&mut raw, dense_h, &mut Source::new([seed; 32]));
    let mut sk: PreparedSecret<BE> = module.glwe_secret_prepared_alloc_from_infos(layout);
    module.glwe_secret_prepare(&mut sk, &raw);
    let mut set = None;
    assert_wipes_scratch::<BE>(setup.generate_keys_tmp_bytes(module, keys_layout), |scratch| {
        set = Some(
            setup
                .generate_keys(
                    module,
                    &raw,
                    keys_layout,
                    &mut Source::new([seed ^ 0x11; 32]),
                    &mut Source::new([seed ^ 0x22; 32]),
                    &mut Source::new([seed ^ 0x33; 32]),
                    scratch,
                )
                .unwrap(),
        )
    });
    let set = set.unwrap();
    (sk, set)
}

/// The key set `set` of another backend, moved to the backend of `module`, key by key.
pub(crate) fn transfer_key_set<BC, BE>(
    module: &Module<BE>,
    set: &GBFVBootstrappingKeys<BC::OwnedBuf, i64>,
) -> GBFVBootstrappingKeys<BE::OwnedBuf, i64>
where
    BC: Backend<ZnxWord = i64>,
    BE: Backend<ZnxWord = i64>,
    BC::OwnedBuf: CopyToHost,
    BE::OwnedBuf: CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    GBFVBootstrappingKeys::new(
        module.transfer_automorphism_keys::<BC>(set.automorphism_keys()),
        module.transfer_tensor_key::<BC>(set.tensor_key()),
        module.transfer_switching_key::<BC>(set.dense_to_sparse()),
        module.transfer_switching_key::<BC>(set.sparse_to_dense()),
    )
    .unwrap()
}

impl<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl> TestBootstrapping<BE> {
    /// The prepared dense secret; panics on the evaluated backend of a run with a client.
    pub(crate) fn sk(&self) -> &PreparedSecret<BE> {
        self.sk.as_ref().expect("the secret lives on the client")
    }

    /// The prepared keys; panics on a client.
    pub(crate) fn keys(&self) -> &GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> {
        self.keys.as_ref().expect("the keys live on the evaluated backend")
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

    /// `t` prepared for the ciphertexts of the setup's layout and plaintexts of `pt_k` bits.
    pub(crate) fn t_prepared(&self, module: &Module<BE>, pt_k: TorusPrecision) -> GBFVPlaintextModulusPrepared<BE>
    where
        Module<BE>: GBFVBootstrappingTestModule<BE>,
    {
        module.prepare_ptxt_mod(self.moduli.t(), &self.layout, pt_k)
    }

    /// A fresh encryption under `t` of the slots `vector`, from the sources of `seed`.
    pub(crate) fn encrypt(&self, module: &Module<BE>, vector: &[UBig], seed: u8) -> GBFVCiphertextOwned<BE>
    where
        Module<BE>: GBFVBootstrappingTestModule<BE>,
    {
        let (pt, _) =
            module.flattened_plaintext_at(self.moduli.t(), &self.message(module, vector), self.layout.base2k.as_usize());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&self.layout);
        module.encrypt(
            &mut ct,
            &pt,
            &self.t_prepared(module, pt.encoded_k()),
            self.sk(),
            &mut EncryptionSources::new(seed),
        );
        ct.set_ptxt_mod(self.moduli.t().clone());
        ct
    }

    /// `ct` bootstrapped with the operation of the setup's variant, in an arena of its query.
    pub(crate) fn bootstrap(&self, module: &Module<BE>, ct: &GBFVCiphertextOwned<BE>) -> GBFVCiphertextOwned<BE>
    where
        Module<BE>: GBFVBootstrappingOps<BE>,
    {
        self.bootstrap_at(module, ct, self.layout.k)
    }

    /// [`Self::bootstrap`] into a destination of the precision `k`.
    pub(crate) fn bootstrap_at(
        &self,
        module: &Module<BE>,
        ct: &GBFVCiphertextOwned<BE>,
        k: TorusPrecision,
    ) -> GBFVCiphertextOwned<BE>
    where
        Module<BE>: GBFVBootstrappingOps<BE>,
    {
        let layout: &GLWELayout = &self.layout;
        let dst_layout: GLWELayout = GLWELayout { k, ..*layout };
        let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&dst_layout);
        let bytes: usize = module.gbfv_bootstrap_tmp_bytes(&dst_layout, layout, &self.prepared, &self.keys_layout);
        with_scratch::<BE, _>(bytes, |s| module.gbfv_bootstrap(&mut dst, ct, &self.prepared, self.keys(), s)).unwrap();
        dst
    }

    /// The slots of `t` that `ct` decrypts to, modulo `p`: the coefficients of the subring of
    /// degree `dim`, through the batch encoder.
    pub(crate) fn slots(&self, module: &Module<BE>, ct: &GBFVCiphertextOwned<BE>, nb_slots: usize) -> Vec<UBig>
    where
        Module<BE>: GBFVBootstrappingTestModule<BE>,
    {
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
        let p: &UBig = self.moduli.encoder().characteristic();
        module
            .retrieve(self.moduli.encoder(), &subring, dim / nb_slots)
            .unwrap()
            .into_iter()
            .map(|slot| slot % p)
            .collect()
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
}

/// One step of the bootstrapping, as [`GBFVBootstrappingRun::steps`] lists them in the order
/// the bootstrapping runs them: the operations it is built from, without the precision and
/// plaintext-modulus switches between them.
///
/// [`GBFVBootstrappingRun::steps`]: crate::test_suite::GBFVBootstrappingRun::steps
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GBFVBootstrappingStep {
    /// The SlotToCoeff stage of the setup's map `i`
    /// ([`GBFVBootstrappingSetupPrepared::stc_maps`]): before the inner product from the number
    /// of deferred stages on, after the polynomial below it.
    SlotToCoeff(usize),
    /// The field multiplier of a field setup without SlotToCoeff stages.
    StcMultiplier,
    /// The inner product with the sparse secret, its grid rounding included.
    InnerProduct,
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
            Self::InnerProduct => write!(f, "inner_product"),
            Self::ScaledTrace => write!(f, "scaled_trace"),
            Self::CoeffToSlot(i) => write!(f, "cts{i}"),
            Self::CtsMultiplier => write!(f, "cts_multiplier"),
            Self::Polynomial => write!(f, "polynomial"),
        }
    }
}

/// The steps of the bootstrapping of `setup`, in the order it runs them.
pub(crate) fn bootstrapping_steps<BE: GBFVBootstrappingImpl>(
    setup: &GBFVBootstrappingSetupPrepared<BE>,
) -> Vec<GBFVBootstrappingStep> {
    use GBFVBootstrappingStep::*;
    let ring: bool = matches!(setup.params().variant, GBFVBootstrappingVariant::Ring { .. });
    let deferred: usize = setup.stc_deferred();
    let mut steps: Vec<GBFVBootstrappingStep> = (deferred..setup.stc_maps().len()).map(SlotToCoeff).collect();
    if !ring && setup.stc_maps().is_empty() {
        steps.push(StcMultiplier);
    }
    steps.extend([InnerProduct, ScaledTrace]);
    steps.extend((0..setup.cts_maps().len()).map(CoeffToSlot));
    if setup.cts_maps().is_empty() {
        steps.push(CtsMultiplier);
    }
    steps.push(Polynomial);
    steps.extend((0..deferred).map(SlotToCoeff));
    steps
}

impl<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl> TestBootstrapping<BE> {
    /// The bootstrapping of `a` replayed step by step through the API, each operation in an arena
    /// of its own query, as the bootstrapping runs it: at each step's precision, with the
    /// precision and plaintext-modulus switches between them. It stops before `stop`, returning
    /// that step's input and the precision of its output, or runs to the end, returning the
    /// result and its precision.
    pub(crate) fn replay(
        &self,
        module: &Module<BE>,
        a: &GBFVCiphertextOwned<BE>,
        stop: Option<GBFVBootstrappingStep>,
    ) -> (GBFVCiphertextOwned<BE>, TorusPrecision)
    where
        Module<BE>: GBFVBootstrappingTestModule<BE>,
    {
        use GBFVBootstrappingStep::*;
        let setup: &GBFVBootstrappingSetupPrepared<BE> = &self.prepared;
        let moduli: &GBFVBootstrappingModuli<BE> = &self.moduli;
        let levels: &GBFVBootstrappingLevels = setup.levels();
        let layout: GLWELayout = self.layout;
        let sparse_k: TorusPrecision = self.sparse_k.into();
        let keys = self.keys();
        // The query of an operation looking up automorphism keys is the largest over their layouts.
        let keys_layout: &GBFVBootstrappingKeysLayout = &self.keys_layout;
        let ring: bool = matches!(setup.params().variant, GBFVBootstrappingVariant::Ring { .. });
        let at = |k: TorusPrecision| GLWELayout { k, ..layout };
        let switch = |cur: &GBFVCiphertextOwned<BE>, k: TorusPrecision| {
            let mut out: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&at(k));
            with_scratch::<BE, _>(module.gbfv_mod_switch_tmp_bytes(&at(k), cur), |s| {
                module.gbfv_mod_switch(&mut out, cur, s)
            })
            .unwrap();
            out
        };
        let (dense_to_sparse, sparse_to_dense) = (keys.dense_to_sparse(), keys.sparse_to_dense());
        let (dense_to_sparse, sparse_to_dense) = (dense_to_sparse.to_backend_ref(), sparse_to_dense.to_backend_ref());

        let mut cur: GBFVCiphertextOwned<BE> = switch(a, levels.leading_k);
        moduli.switch_ptxt_mod(&mut cur, GBFVBootstrappingModulus::P).unwrap();
        let mut deferred_started: bool = false;
        for step in bootstrapping_steps(setup) {
            let deferred: bool = matches!(step, SlotToCoeff(i) if i < setup.stc_deferred());
            if step == Polynomial {
                let modulus = if ring {
                    GBFVBootstrappingModulus::TSquare
                } else {
                    GBFVBootstrappingModulus::T
                };
                moduli.switch_ptxt_mod(&mut cur, modulus).unwrap();
                if cur.k() != levels.poly_k {
                    cur = switch(&cur, levels.poly_k);
                }
            }
            if deferred && !deferred_started {
                moduli.switch_ptxt_mod(&mut cur, GBFVBootstrappingModulus::P).unwrap();
                deferred_started = true;
            }
            let out_k: TorusPrecision = match step {
                SlotToCoeff(i) if i < setup.stc_deferred() => levels.deferred_k[i],
                SlotToCoeff(_) => levels.leading_k,
                InnerProduct => layout.k,
                CoeffToSlot(i) => levels.cts_k[i],
                Polynomial => levels.poly_k,
                StcMultiplier | ScaledTrace | CtsMultiplier => cur.k(),
            };
            if stop == Some(step) {
                return (cur, out_k);
            }
            let mut out: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&at(out_k));
            match step {
                SlotToCoeff(i) | CoeffToSlot(i) => {
                    let map = match step {
                        SlotToCoeff(_) => &setup.stc_maps()[i],
                        _ => &setup.cts_maps()[i],
                    };
                    let bytes: usize = keys_layout
                        .automorphism_key_layouts()
                        .map(|key| module.gbfv_linear_transformation_eval_tmp_bytes(&out, &cur, map, key))
                        .max()
                        .unwrap_or(0);
                    with_scratch::<BE, _>(bytes, |s| {
                        module.gbfv_linear_transformation_eval(&mut out, &cur, map, keys, s)
                    })
                    .unwrap();
                }
                StcMultiplier | CtsMultiplier => {
                    let multiplier = match step {
                        StcMultiplier => setup.stc_multiplier(),
                        _ => setup.cts_multiplier(),
                    }
                    .expect("a setup without stages has its multiplier");
                    with_scratch::<BE, _>(module.gbfv_mul_pt_tmp_bytes(&cur, &cur, multiplier), |s| {
                        module.gbfv_mul_pt_assign(&mut cur, multiplier, s)
                    })
                    .unwrap();
                    continue;
                }
                InnerProduct => {
                    let bytes: usize = module.gbfv_inner_product_tmp_bytes(
                        sparse_k,
                        &out,
                        &cur,
                        setup.grid(),
                        &dense_to_sparse,
                        &sparse_to_dense,
                    );
                    with_scratch::<BE, _>(bytes, |s| {
                        module.gbfv_inner_product(sparse_k, &mut out, &cur, setup.grid(), &dense_to_sparse, &sparse_to_dense, s)
                    })
                    .unwrap();
                }
                ScaledTrace => {
                    let bytes: usize = keys_layout
                        .automorphism_key_layouts()
                        .map(|key| module.gbfv_scaled_trace_tmp_bytes(&cur, &cur, key))
                        .max()
                        .unwrap_or(0);
                    with_scratch::<BE, _>(bytes, |s| {
                        module.gbfv_scaled_trace_assign(Degree(setup.nb_slots() as u32), &mut cur, keys, s)
                    })
                    .unwrap();
                    continue;
                }
                Polynomial => {
                    let tsk = keys.tensor_key();
                    let bytes: usize =
                        module.gbfv_polynomial_eval_tmp_bytes(&out, &cur, setup.polynomial(), setup.polynomial_ptxt_mod(), tsk);
                    with_scratch::<BE, _>(bytes, |s| {
                        module.gbfv_polynomial_eval(&mut out, &cur, setup.polynomial(), setup.polynomial_ptxt_mod(), tsk, s)
                    })
                    .unwrap();
                }
            }
            cur = out;
        }
        assert!(stop.is_none(), "{stop:?} is not a step of the setup");
        moduli.switch_ptxt_mod(&mut cur, GBFVBootstrappingModulus::T).unwrap();
        let k: TorusPrecision = cur.k();
        (cur, k)
    }
}

impl<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl> TestBootstrapping<BE>
where
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    /// Prepares the setup on the schedule preset of `params` when `scheduled`.
    pub(crate) fn n14_schedule(&mut self, module: &Module<BE>, ring: bool, scheduled: bool, params: &GBFVBootstrappingPreset) {
        if scheduled {
            let levels: GBFVBootstrappingLevels = params.levels(ring);
            self.prepared = with_scratch::<BE, _>(self.setup.prepare_tmp_bytes(module, &self.layout, &levels), |scratch| {
                self.setup.prepare(module, &self.layout, &levels, scratch)
            })
            .unwrap();
        }
    }
}

/// Whether a ciphertext bootstrapped to `scheduled` bits on a schedule, and to `plain` bits without
/// one, keeps its budget: within the combined tolerance of the calibration
/// ([`GBFVBootstrappingCalibration::new`]) of its own without a schedule (a ciphertext of high
/// noise, which the schedule barely touches), or of the worst case `worst_case` the calibration
/// measured without one (a ciphertext of low noise, which loses more of its own budget but stays
/// near the worst case).
pub(crate) fn fresh_passes(scheduled: f64, plain: f64, worst_case: f64) -> bool {
    let tolerance: f64 = GBFVBootstrappingCalibration::new(Distribution::ZERO, TorusPrecision(0)).combined_tolerance_bits;
    scheduled >= plain - tolerance || scheduled >= worst_case - tolerance
}

/// How far below its pinned worst case ([`GBFVBootstrappingPreset::worst_case_budget`]) a
/// bootstrapping's budget without a schedule may fall, in bits: the worst case is the lowest budget
/// of five seeds, which moves with the draws of the backend's sampler (by up to 1.2 bits between two
/// backends' samplers at the small parameters). A budget above the pinned one always passes: the pin
/// is a floor.
pub(crate) const WORST_CASE_FLOOR_BITS: f64 = 2.0;

/// The slots `lut[m]` a field bootstrapping of the slots `vector` decrypts to, or `vector`
/// for ring bootstrapping.
pub(crate) fn bootstrapped_slots(variant: &GBFVBootstrappingVariant, vector: &[UBig], p: &UBig) -> Vec<UBig> {
    match variant {
        GBFVBootstrappingVariant::Ring { .. } => vector.to_vec(),
        GBFVBootstrappingVariant::Field { lut, .. } => {
            vector.iter().map(|m| lut[usize::try_from(m).unwrap()].clone() % p).collect()
        }
    }
}

/// Random slots a bootstrapping of `variant` takes: in `[0, p)` for ring bootstrapping, in
/// `[0, aux)` for field bootstrapping.
pub(crate) fn bootstrapping_input(variant: &GBFVBootstrappingVariant, nb_slots: usize, p: &UBig, seed: u64) -> Vec<UBig> {
    let modulus: UBig = match variant {
        GBFVBootstrappingVariant::Ring { .. } => p.clone(),
        GBFVBootstrappingVariant::Field { lut, .. } => UBig::from(lut.len()),
    };
    Host::reduced(&Host::pseudo_random(nb_slots, seed, 20), &modulus)
}

/// Magma's lookup table of `Field_bootstrapping_test.m`, as a field bootstrapping variant.
pub(crate) fn magma_field_variant(symmetry: LutSymmetry, lut: &[u64]) -> GBFVBootstrappingVariant {
    GBFVBootstrappingVariant::Field {
        lut: lut.iter().map(|&v| UBig::from(v)).collect(),
        symmetry,
    }
}
