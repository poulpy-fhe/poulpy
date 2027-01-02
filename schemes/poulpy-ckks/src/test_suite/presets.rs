//! End-to-end driver for the bootstrapping presets.
//!
//! [`BootstrappingPresetRun`] sets a preset up exactly as an application would
//! (compiled context, generated keys, an encrypted reference vector), runs the
//! bootstrap, and measures the output precision. The benchmarks and the
//! precision pin test ([`bootstrapping_presets_meet_precision`]) both drive it,
//! so there is a single description of how a preset is exercised.

use crate::Scale;
use poulpy_core::layouts::prepared::GGLWEPreparedToBackendRef;
use poulpy_core::{
    GLWEAutomorphismKeyEncryptSk, GLWECIKeyEncryptSk, GLWEDiagonalProd, GLWELinearTransformationBabyStepsBytesOf, GLWERotate,
    GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk, ScratchArenaTakeGLWELinearTransformationBabySteps,
    api::{
        GLWEAutomorphismKeyPreparedFactory, GLWECIKeyPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling,
        GLWESwitchingKeyPreparedFactory, GLWETensorKeyPreparedFactory, TransferInto,
    },
    layouts::{
        BackendGLWESecret, BackendGLWESecretPrepared, Base2K, GGLWEInfos, GGLWELayout, GLWEAutomorphismKeyAlloc,
        GLWECIEmbedKeyAlloc, GLWECITraceKeyAlloc, GLWESecretAlloc, GLWESecretLayout, GLWESecretPrepared, GLWESwitchingKeyAlloc,
        GLWETensorKeyAlloc, GLWETensorKeyPrepared, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, ModuleCoreAlloc, SetK,
        prepared::GLWETensorKeyPreparedToBackendRef,
    },
    test_suite::assert_refuses_before_scratch,
};
use poulpy_hal::layouts::{ConjugateInvariant, Data, Ring, Standard, ZnxWord};
use poulpy_hal::{
    api::{ModuleNew, ModuleSynchronize, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAutomorphism, VecZnxSwitchRing},
    layouts::{
        Backend, CopyFromHost, CopyToHost, CyclotomicOrder, DataView, HostBytesBackend, HostDataMut, HostDataRef, HostStaged,
        MaxBase2k, Module, ReaderFrom, ScratchArena, ScratchOwned, WriterTo,
    },
    source::Source,
};

use crate::{
    CKKSCompositionError, CKKSCtBounds, CKKSError, CKKSInfos, CKKSLayout, CKKSResult, CoeffsMeta, GLWEPlaintextMeta,
    ReplicatedLayout, SetCKKSInfos, SlotLayout, SlotsKind,
    api::{
        CKKSAddOps, CKKSAllOpsTmpBytes, CKKSBootstrappingOps, CKKSCopyOps, CKKSDFTMatrixOps, CKKSDFTMatrixPreparedFactory,
        CKKSDFTOps, CKKSDecryptOps, CKKSEncodingHostOps, CKKSEncodingOps, CKKSEncodingScalar, CKKSEncryptOps, CKKSEvalModOps,
        CKKSLinearTransformationOps, CKKSPow2Ops,
    },
    layouts::{
        BootstrappingContextPrepared, BootstrappingKeySet, BootstrappingKeysLayout, BootstrappingKeysPrepared,
        BootstrappingLinearKeys, BootstrappingPipeline, BootstrappingPlan, CIConversion, CKKSCiphertextAlloc,
        CKKSCiphertextOwned, CKKSDFTFactors, CKKSModRaiseInfos, CKKSPlaintextAlloc, CKKSPlaintextOwned, CKKSRightOperandPrepared,
        CoeffsMaskPrepared, DFTOutputFormat, DFTPlan, DFTType, Decode, EncapsulationKeysLayout, Encode, EncodedLut, EvalModPlan,
        EvalModRing, ModRaisePlan, ModRaisePrepared, Split, ciphertext::CKKSWorkLayout,
    },
    oep::CKKSModUpFirstFactorImpl,
    polynomial::SplitStrategy,
    presets::bootstrapping::{
        PresetScales, PresetSpec, all, build, insecure_n11_d35_k180_p20_s2c, n14_d20_k109_p22_s2c, n15_d20_k389_p21_s2c,
        n16_d20_k763_p22_s2c_ffr_factored_subring, n16_d35_k685_p19_s2c_ffr_ci_subring, paper_eval_mod_spec, paper_spec,
    },
    shaping::ShapingUnit,
    test_suite::bootstrapping::{assert_eval_mod_refuses, assert_mod_raise_refuses},
    test_suite::helpers::{
        LoggedBootstrappingKeys, PrecisionStats, TestContextBackend, TestContextModule, TestContextSharedModule,
        assert_canonical_at_k, assert_ckks_error, assert_invalid_operand, ckks_spec, precision_stats, refused_before_scratch,
        test_vector_1,
    },
    test_suite::parity::{
        first_factor_case,
        helpers::{fixture_ciphertext, poisoned_scratch, snapshot, with_scratch},
    },
};

/// Plaintext budget bits (above `log_delta`) used to measure the output precision.
pub const PRECISION_LOG_BUDGET: usize = 8;

/// Failure probability, `2^-BOOTSTRAP_FAILURE_BITS` per bootstrap, the test and
/// benchmark radix is selected for (see [`preset_for_backend`]).
pub const BOOTSTRAP_FAILURE_BITS: usize = 128;

use crate::presets::bootstrapping::BootstrappingPreset;

/// The preset at the largest radix backend `BE` takes for a bootstrap failure
/// probability of `2^-BOOTSTRAP_FAILURE_BITS` ([`BootstrappingPreset::max_backend_base2k`]):
/// above the nominal radix the keys are re-derived as the preset derives them,
/// below it as [`preset_with_max_base2k`] adapts them.
pub fn preset_for_backend<BE: MaxBase2k>(preset: &BootstrappingPreset) -> anyhow::Result<BootstrappingPreset> {
    let max = preset.max_backend_base2k::<BE>(BOOTSTRAP_FAILURE_BITS);
    if max > preset.base2k() {
        preset.with_backend_base2k::<BE>(BOOTSTRAP_FAILURE_BITS)
    } else {
        preset_with_max_base2k(preset, max)
    }
}

/// Caps the nominal preset at the caller's explicit test or benchmark radix.
///
/// This fixture choice carries no failure-probability guarantee. A smaller
/// radix caps the high-modulus digits at 7 limbs, each key taking the digit of
/// fewest rows its use admits under the cap, and gives the dense-to-sparse key
/// 1 limb. The circuit and bit widths stay unchanged.
pub fn preset_with_max_base2k(preset: &BootstrappingPreset, fixture_base2k: usize) -> anyhow::Result<BootstrappingPreset> {
    if preset.base2k() <= fixture_base2k {
        Ok(preset.clone())
    } else {
        preset.with_base2k(fixture_base2k)?.with_dsizes(7, 1)
    }
}

/// `Module<BE>` capabilities of the backend a [`BootstrappingPresetRun`] evaluates on.
pub trait PresetRunModule<BE: Backend>:
    ModuleNew<BE>
    + ModuleSynchronize<BE>
    + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
    + CKKSAllOpsTmpBytes<BE>
    + CKKSEncodingOps<BE, f64>
    + CKKSBootstrappingOps<BE>
    + CKKSDFTOps<BE>
    + CKKSEvalModOps<BE>
    + CKKSDFTMatrixOps<BE, f64>
    + GLWEAutomorphismKeyPreparedFactory<BE>
    + GLWETensorKeyPreparedFactory<BE>
    + GLWESwitchingKeyPreparedFactory<BE>
    + crate::api::CKKSRightOperandPreparedFactory<BE>
{
}

impl<BE: Backend, M> PresetRunModule<BE> for M where
    M: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + CKKSAllOpsTmpBytes<BE>
        + CKKSEncodingOps<BE, f64>
        + CKKSBootstrappingOps<BE>
        + CKKSDFTOps<BE>
        + CKKSEvalModOps<BE>
        + CKKSDFTMatrixOps<BE, f64>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + GLWESwitchingKeyPreparedFactory<BE>
        + crate::api::CKKSRightOperandPreparedFactory<BE>
{
}

/// The bootstrap of a preset run: its context and keys, and those of the CI ring. It returns how many times its
/// stages looked the tensor key up.
type Bootstrap<BE> = Box<
    dyn FnMut(
        &Module<BE>,
        &mut CKKSCiphertextOwned<BE>,
        &CKKSCiphertextOwned<BE>,
        &mut ScratchArena<'_, BE>,
    ) -> CKKSResult<usize>,
>;

/// A preset set up end to end and ready to bootstrap repeatedly.
///
/// `BE` evaluates: it compiles the context, prepares the keys and bootstraps.
/// `BC` is the client: it samples the secret, generates the keys from the plan,
/// encrypts the reference vector and decrypts the result. The client needs host
/// storage; the evaluated backend only exchanges coefficient data with the host.
/// A host backend plays both roles, which is the default.
pub struct BootstrappingPresetRun<BE: Backend, BC: Backend = BE> {
    preset: BootstrappingPreset,
    module: Module<BE>,
    client: Module<BC>,
    bootstrap: Bootstrap<BE>,
    scratch: ScratchOwned<BE>,
    client_scratch: ScratchOwned<BC>,
    input: CKKSCiphertextOwned<BE>,
    output: CKKSCiphertextOwned<BE>,
    sk: GLWESecretPrepared<BC::OwnedBuf, BC>,
    want_re: Vec<f64>,
    want_im: Vec<f64>,
    /// The tensor-key lookups of the stages of the last bootstrap.
    tensor_lookups: usize,
}

impl<BE, BC> BootstrappingPresetRun<BE, BC>
where
    BE: Backend<ZnxWord = i64> + HostStaged + 'static,
    BC: TestContextBackend,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE> + PresetRunModule<BE>,
    Module<BC>: TestContextModule<BC> + CKKSEncodingOps<BC, f64>,
    for<'a> <BC as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BC as Backend>::BufMut<'a>: HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    CKKSCiphertextOwned<BC>: GLWEToBackendMut<BC> + GLWEToBackendRef<BC> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BC>: GLWEToBackendRef<BC> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    /// Compiles the context, generates the keys on the client and moves them to
    /// the evaluated backend, encrypts the reference vector at the preset's input
    /// layout, and runs one bootstrap to check the output width. Every layout
    /// comes from `preset`. With EvalMod on the conjugate-invariant ring, the
    /// modules of the run are of twice the preset's degree.
    pub fn setup(preset: BootstrappingPreset) -> Self
    where
        Module<BE>: GLWECIKeyPreparedFactory<BE>
            + CKKSEncodingOps<BE, f64, ConjugateInvariant>
            + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
        Module<BC>: GLWECIKeyEncryptSk<BC> + TestContextSharedModule<BC, ConjugateInvariant>,
    {
        Self::setup_with_roundtrip(preset, false)
    }

    /// [`Self::setup`], with every key round-tripped through its serialization when
    /// `roundtrip_keys`.
    fn setup_with_roundtrip(preset: BootstrappingPreset, roundtrip_keys: bool) -> Self
    where
        Module<BE>: GLWECIKeyPreparedFactory<BE>
            + CKKSEncodingOps<BE, f64, ConjugateInvariant>
            + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
        Module<BC>: GLWECIKeyEncryptSk<BC> + TestContextSharedModule<BC, ConjugateInvariant>,
    {
        // On the CI ring, one module of degree 2N serves the conversions and the stages of degree N.
        let n = preset.n() as u64;
        let on_ci = matches!(preset.plan().eval_mod_ring(), EvalModRing::ConjugateInvariant { .. });
        let degree = if on_ci { 2 * n } else { n };
        let (module, client) = (Module::<BE>::new(degree), Module::<BC>::new(degree));
        let (sk_raw, sk) = dense_secret(&client, &preset);
        let (context, keys) = Self::compile_with_keys(&module, &client, &preset, &sk_raw, roundtrip_keys);

        let (plan, keys_layout) = (preset.plan(), preset.keys_layout());
        let (layout, input_layout) = (preset.bootstrap_layout(), preset.input_layout());
        let client_scratch = ScratchOwned::<BC>::alloc(bootstrap_setup_tmp_bytes(&client, &layout, plan, keys_layout));
        let (log_n, max_k) = (preset.log_n(), preset.bootstrap_k());
        let widths = plan.key_widths(log_n, max_k, preset.input_k(), preset.log_delta());
        let label = preset_label(&preset);
        let bytes = Self::output_widths(&preset)
            .into_iter()
            .map(|k| {
                let active = preset.bootstrap_layout_for_output_k(k).unwrap();
                let dst = CKKSWorkLayout::at(&layout, active.k().as_usize());
                module.ckks_bootstrap_tmp_bytes(&dst, &input_layout, &context, keys_layout)
            })
            .max()
            .unwrap();
        let bootstrap: Bootstrap<BE> = Box::new(move |module, output, input, scratch| {
            let logged = LoggedBootstrappingKeys::new::<BE>(&keys);
            let working_k = output.k().as_usize();
            module.ckks_bootstrap(output, input, &context, &logged, scratch)?;
            let selected = (working_k != max_k).then(|| {
                context
                    .plan
                    .key_widths(log_n, working_k, input.k().as_usize(), input.log_delta())
            });
            Ok(logged.assert_lookups_at(selected.as_ref().unwrap_or(&widths), &label))
        });
        Self::with_bootstrap(
            preset,
            module,
            poisoned_scratch::<BE>(bytes),
            client,
            client_scratch,
            sk,
            bootstrap,
        )
    }

    /// The context of `preset` compiled on `module`, and its keys generated on `client` under `sk_raw`, round-tripped
    /// through their serialization when `roundtrip_keys`, and prepared on `module`, each step on an arena of exactly its
    /// own query.
    fn compile_with_keys(
        module: &Module<BE>,
        client: &Module<BC>,
        preset: &BootstrappingPreset,
        sk_raw: &BackendGLWESecret<BC>,
        roundtrip_keys: bool,
    ) -> (
        BootstrappingContextPrepared<BE, f64>,
        BootstrappingKeysPrepared<BE::OwnedBuf, BE>,
    )
    where
        Module<BE>: GLWECIKeyPreparedFactory<BE>
            + CKKSEncodingOps<BE, f64, ConjugateInvariant>
            + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
        Module<BC>: GLWECIKeyEncryptSk<BC> + TestContextSharedModule<BC, ConjugateInvariant>,
    {
        let (plan, keys_layout) = (preset.plan(), preset.keys_layout());
        let bytes = keys_layout.generate_tmp_bytes(client);
        let (mut source_xs, mut source_xa, mut source_xe) =
            (module.source([7; 32]), module.source([1; 32]), module.source([2; 32]));
        let keys = plan
            .generate_keys(
                client,
                sk_raw,
                keys_layout,
                &mut source_xs,
                &mut source_xe,
                &mut source_xa,
                &mut ScratchOwned::<BC>::alloc(bytes).borrow(),
            )
            .unwrap();
        assert_eq!(keys.log_secret_gap(), plan.log_secret_gap());
        if roundtrip_keys {
            Self::roundtrip_keys(client, &keys);
        }
        let context = compile_preset_context(module, preset);
        if plan.log_secret_gap() > plan.log_gap() {
            let expected = compiled_key_rotations(&context, 2 * preset.n() as i64).1;
            assert_eq!(key_set_shape(&keys).1, expected);
        }
        let bytes = keys_layout.prepare_tmp_bytes(module);
        let keys = keys
            .transfer_and_prepare(module, &mut ScratchOwned::<BE>::alloc(bytes).borrow())
            .unwrap();
        (context, keys)
    }

    /// Writes every key of `keys` and reads it back into a fresh key of its layout, which must
    /// equal it.
    fn roundtrip_keys(module: &Module<BC>, keys: &crate::layouts::BootstrappingKeySet<BC::OwnedBuf, BC::ZnxWord>) {
        fn roundtrip<T: ReaderFrom + WriterTo + PartialEq>(key: &T, mut restored: T) {
            let mut bytes = Vec::new();
            key.write_to(&mut bytes).unwrap();
            restored.read_from(&mut bytes.as_slice()).unwrap();
            assert!(restored == *key);
        }
        for key in keys.rotation_keys.values() {
            roundtrip(key, module.glwe_automorphism_key_alloc_from_infos(key));
        }
        if let Some(key) = &keys.tensor_key {
            roundtrip(key, module.glwe_tensor_key_alloc_from_infos(key));
        }
        if let Some(key) = &keys.ci_tensor_key {
            roundtrip(key, module.glwe_tensor_key_alloc_from_infos(key));
        }
        let encapsulation = keys.encapsulation_keys.as_ref().expect("preset needs encapsulation keys");
        let dense_to_sparse = &encapsulation.dense_to_sparse;
        roundtrip(dense_to_sparse, module.glwe_switching_key_alloc_from_infos(dense_to_sparse));
        if let Some(sparse_to_dense) = &encapsulation.sparse_to_dense {
            roundtrip(sparse_to_dense, module.glwe_switching_key_alloc_from_infos(sparse_to_dense));
        }
        for key in keys.first_factor_keys.values() {
            roundtrip(key, module.glwe_switching_key_alloc_from_infos(key));
        }
        if let Some((trace, embed)) = &keys.conversion_keys {
            roundtrip(trace, module.glwe_ci_trace_key_alloc_from_infos(trace));
            roundtrip(embed, module.glwe_ci_embed_key_alloc_from_infos(embed));
        }
    }

    /// Encrypts the reference vector at the preset's input layout on the client,
    /// moves it to the evaluated backend, and runs one bootstrap to check the
    /// output width.
    fn with_bootstrap(
        preset: BootstrappingPreset,
        module: Module<BE>,
        scratch: ScratchOwned<BE>,
        client: Module<BC>,
        client_scratch: ScratchOwned<BC>,
        sk: GLWESecretPrepared<BC::OwnedBuf, BC>,
        bootstrap: Bootstrap<BE>,
    ) -> Self {
        let (input_layout, bootstrap_layout) = (preset.input_layout(), preset.bootstrap_layout());
        let values = match preset.input_layout().meta.slot_layout {
            SlotLayout::Full => preset.n() / 2,
            SlotLayout::Replicated(layout) => 1 << layout.log_k(),
        };
        let (want_re, want_im) = test_vector_1::<f64>(values);
        let input = module.ckks_ciphertext_alloc_from_glwe_infos(&input_layout);
        let output = module.ckks_ciphertext_alloc_from_glwe_infos(&bootstrap_layout);

        let mut run = Self {
            preset,
            module,
            client,
            bootstrap,
            scratch,
            client_scratch,
            input,
            output,
            sk,
            want_re,
            want_im,
            tensor_lookups: 0,
        };
        run.encrypt_input(SlotsKind::Complex);
        run.bootstrap();
        assert_eq!(run.output.k().as_usize(), run.preset.output_k());
        assert_eq!(run.output.meta(), run.preset.output_layout().meta());
        assert_eq!(run.output.log_delta(), run.input.log_delta());
        assert_eq!(
            run.output.k().as_usize() - run.input.k().as_usize(),
            run.preset.output_k() - run.preset.input_k()
        );
        run
    }

    /// Encrypts the reference vector into the input, at the preset's input layout
    /// with slots of kind `slots`, on the client, and moves it to the evaluated backend.
    fn encrypt_input(&mut self, slots: SlotsKind) {
        let (n, base2k, input_layout) = (self.preset.n(), self.preset.base2k(), self.preset.input_layout());
        // A replicated plaintext rounds with shaping within `i128`: it takes the precision budget, not the input's `k`.
        let k = match input_layout.meta.slot_layout {
            SlotLayout::Full => input_layout.k(),
            SlotLayout::Replicated(_) => (self.preset.log_delta() + PRECISION_LOG_BUDGET).into(),
        };
        let client = &self.client;
        let mut input_pt = client.ckks_plaintext_alloc_from_slots(n >> (1 + input_layout.meta.log_sparsity), base2k.into(), k);
        input_pt.set_meta(GLWEPlaintextMeta {
            slots,
            ..input_layout.meta()
        });
        client
            .ckks_encode_slots_host_into(&mut input_pt, &self.want_re, &self.want_im, &mut self.client_scratch.borrow())
            .unwrap();

        let mut client_input = client.ckks_ciphertext_alloc_from_glwe_infos(&input_layout);
        let (mut input_xa, mut input_xe) = (client.source([3; 32]), client.source([4; 32]));
        client
            .ckks_encrypt_sk(
                &mut client_input,
                &input_pt,
                &self.sk,
                &mut input_xe,
                &mut input_xa,
                &mut self.client_scratch.borrow(),
            )
            .unwrap();
        client_input.inner.transfer_into(&mut self.input.inner);
        self.input.set_meta(client_input.meta());
    }

    /// The run on real slots: the real part of the reference vector, an imaginary
    /// part of zero, in an input of [`SlotsKind::Real`] slots, which the S2C-first
    /// bootstrap evaluates with one EvalMod, where complex slots take two. Bootstraps it
    /// once to check the output and the path.
    pub fn with_real_slots(mut self) -> Self {
        let complex = self.tensor_lookups;
        self.want_im.fill(0.0);
        self.encrypt_input(SlotsKind::Real);
        self.bootstrap();
        assert!(complex > 0, "the complex run relinearized nothing");
        // The step resolves its tensor key once on either route, before EvalMod's own lookups.
        assert_eq!(
            2 * (self.tensor_lookups - 1),
            complex - 1,
            "real slots did not take the one-EvalMod path"
        );
        assert_eq!(self.output.k().as_usize(), self.preset.output_k());
        assert_eq!(self.output.meta().slots, SlotsKind::Real);
        self
    }

    /// The preset being exercised.
    pub fn preset(&self) -> &BootstrappingPreset {
        &self.preset
    }

    /// Bootstraps the reference input into the output ciphertext and returns
    /// once the evaluated backend has completed it.
    pub fn bootstrap(&mut self) {
        self.bootstrap_queued();
        self.synchronize();
    }

    /// [`Self::bootstrap`] without waiting for the evaluated backend: on a
    /// backend that queues its work, the bootstrap may still be running when
    /// this returns. [`Self::synchronize`] waits for it.
    pub fn bootstrap_queued(&mut self) {
        self.bootstrap_at(self.preset.max_output_k());
    }

    fn bootstrap_at(&mut self, output_k: usize) {
        self.output
            .set_k(self.preset.bootstrap_layout_for_output_k(output_k).unwrap().k());
        self.tensor_lookups = (self.bootstrap)(&self.module, &mut self.output, &self.input, &mut self.scratch.borrow()).unwrap();
    }

    /// Returns once the evaluated backend has completed the work queued so far.
    pub fn synchronize(&self) {
        self.module.synchronize();
    }

    /// Moves the last bootstrap output to the client, decrypts it and measures
    /// its precision against the reference vector, as `(real, imaginary)`
    /// statistics.
    pub fn precision(&mut self) -> (PrecisionStats, PrecisionStats) {
        // On the full layout the allocation keeps the bootstrap width; the bootstrap narrowed `k`.
        let mut output = self
            .client
            .ckks_ciphertext_alloc_from_glwe_infos(&self.preset.bootstrap_layout());
        output.set_k(self.output.k());
        self.output.inner.transfer_into(&mut output.inner);
        output.set_meta(self.output.meta());
        assert_canonical_at_k::<BC, Standard>("bootstrap preset", &output);
        let log_budget = output
            .log_budget()
            .min(PRECISION_LOG_BUDGET)
            .min(127usize.saturating_sub(output.log_delta()));
        let mut output_pt = self.client.ckks_plaintext_alloc_from_slots(
            self.preset.n() / 2,
            output.base2k(),
            (output.log_delta() + log_budget).into(),
        );
        output_pt.set_meta(GLWEPlaintextMeta {
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            ..output.meta()
        });
        self.client
            .ckks_decrypt(&mut output_pt, &output, &self.sk, &mut self.client_scratch.borrow())
            .unwrap();
        let (mut got_re, mut got_im) = (vec![0.0; self.want_re.len()], vec![0.0; self.want_im.len()]);
        self.client
            .ckks_decode_slots_host_into(&output_pt, &mut got_re, &mut got_im, &mut self.client_scratch.borrow())
            .unwrap();
        let log_delta = self.preset.log_delta();
        (
            precision_stats(&got_re, &self.want_re, log_delta),
            precision_stats(&got_im, &self.want_im, log_delta),
        )
    }

    fn check_functional_widths(preset: BootstrappingPreset)
    where
        Module<BE>: GLWECIKeyPreparedFactory<BE>
            + CKKSEncodingOps<BE, f64, ConjugateInvariant>
            + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
        Module<BC>: GLWECIKeyEncryptSk<BC> + TestContextSharedModule<BC, ConjugateInvariant>,
    {
        let n = preset.n() as u64;
        let (module, client) = (Module::<BE>::new(n), Module::<BC>::new(n));
        let (sk, _) = dense_secret(&client, &preset);
        let (ctx, keys) = Self::compile_with_keys(&module, &client, &preset, &sk, false);
        let lut = EncodedLut::binary(
            &Module::<HostBytesBackend>::new(n),
            3.0f64,
            1.0,
            8,
            4,
            1,
            preset.base2k().into(),
            CoeffsMeta::from_delta_budget(16, preset.base2k()),
            SplitStrategy::MinDepth,
        )
        .unwrap();
        let luts = [lut.transfer_to(&module), lut.transfer_to(&module)];
        let mut layout = preset.input_layout();
        layout.glwe_layout.k = preset.plan().input_k(preset.log_delta() + lut.log_msg_ratio()).into();
        let fixture = |layout: &CKKSLayout, seed| {
            let ct = fixture_ciphertext::<BC, Standard>(&client, layout, seed);
            let mut out = module.ckks_ciphertext_alloc_from_infos::<_, Standard>(layout);
            ct.inner.transfer_into(&mut out.inner);
            out
        };
        let input = fixture(&layout, 89);
        let min = preset.bootstrap_layout_for_output_k(preset.input_k()).unwrap();
        let mut outs = [fixture(&preset.bootstrap_layout(), 91), fixture(&min, 93)];
        let wide = outs[0].k();
        outs[1].set_k(wide);
        let before = snapshot::<BE, _, Standard>(&outs[1]);
        let err = with_scratch::<BE, _>(0, |s| module.ckks_bootstrap(&mut outs[1], &input, &ctx, &keys, s)).unwrap_err();
        assert_invalid_operand("short output", &err, "ckks_bootstrap", "destination allocation");
        assert_eq!(snapshot::<BE, _, Standard>(&outs[1]), before);

        let refuse = |outs: &mut [CKKSCiphertextOwned<BE>; 2], input: &CKKSCiphertextOwned<BE>, k, reason| {
            for out in &mut *outs {
                out.set_k(k);
            }
            let before = outs.each_ref().map(snapshot::<BE, _, Standard>);
            let err =
                with_scratch::<BE, _>(0, |s| module.ckks_functional_bootstrap(outs, input, &ctx, &luts, &keys, s)).unwrap_err();
            assert_invalid_operand(reason, &err, "ckks_functional_bootstrap", reason);
            assert_eq!(outs.each_ref().map(snapshot::<BE, _, Standard>), before);
        };
        refuse(&mut outs, &input, wide, "destination allocation");
        refuse(&mut outs, &input, (min.k().as_usize() - 1).into(), "outside the preset range");
        layout.glwe_layout.k = (input.k().as_usize() + 1).into();
        layout.meta.scale = Scale::Log(preset.log_delta() + 1);
        let finer = fixture(&layout, 95);
        refuse(&mut outs, &finer, min.k(), "input scale");

        let before = snapshot::<BE, _, Standard>(&input);
        for k in [preset.input_k(), preset.input_k() + 10] {
            let dst = preset.bootstrap_layout_for_output_k(k).unwrap();
            let mut out = fixture(&dst, 97);
            let bytes = module.ckks_functional_bootstrap_tmp_bytes(&out, &input, &ctx, &luts[..1], preset.keys_layout());
            let run = |out: &mut CKKSCiphertextOwned<BE>, available| {
                with_scratch::<BE, _>(bytes, |s| {
                    let (mut scratch, _) = s.borrow().split_at(available);
                    module.ckks_functional_bootstrap(std::slice::from_mut(out), &input, &ctx, &luts[..1], &keys, &mut scratch)
                })
            };
            let initial = snapshot::<BE, _, Standard>(&out);
            let err = run(&mut out, bytes - 1).unwrap_err();
            assert!(matches!(err, CKKSError::Internal(_)), "{err}");
            assert_eq!(snapshot::<BE, _, Standard>(&out), initial);
            run(&mut out, bytes).unwrap();
            let working = preset
                .plan()
                .functional_bootstrap_k(out.k().as_usize(), input.log_delta(), &luts[0])
                .unwrap();
            assert_eq!(working, dst.k().as_usize());
            assert_eq!(out.log_delta(), input.log_delta() + lut.log_msg_ratio());
        }
        assert_eq!(snapshot::<BE, _, Standard>(&input), before);
    }

    fn output_widths(preset: &BootstrappingPreset) -> [usize; 3] {
        let (min, max) = (preset.input_k(), preset.max_output_k());
        [min, (max - 1).max(min), max]
    }

    fn check_output_widths(&mut self, backend: &str) {
        self.check(backend);
        let mut finer = self.preset.input_layout();
        finer.glwe_layout.k = (self.preset.input_k() + 1).into();
        finer.meta.scale = Scale::Log(self.preset.log_delta() + 1);
        let mut input = self.module.ckks_ciphertext_alloc_from_glwe_infos(&finer);
        input.set_meta(finer.meta);
        self.output.set_k(self.preset.bootstrap_layout().k());
        let before = snapshot::<BE, _, Standard>(&self.output);
        let err =
            with_scratch::<BE, _>(0, |scratch| (self.bootstrap)(&self.module, &mut self.output, &input, scratch)).unwrap_err();
        assert!(
            matches!(
                err.composition(),
                Some(CKKSCompositionError::InvalidOperand { op: "ckks_bootstrap", reason })
                    if reason.contains("input scale")
            ),
            "{err}"
        );
        assert_eq!(snapshot::<BE, _, Standard>(&self.output), before);
        for k in Self::output_widths(&self.preset) {
            self.bootstrap_at(k);
            self.synchronize();
            assert_eq!(self.output.k().as_usize(), k);
            assert_eq!(self.output.meta(), self.input.meta());
            self.check_precision(backend);
        }
    }

    /// The first unsupported width fails at entry. The default width meets the advertised precision.
    fn check(&mut self, backend: &str) {
        let k = self.preset.bootstrap_k() + 1;
        let mut layout = self.preset.bootstrap_layout();
        layout.glwe_layout.k = k.into();
        let mut output = self.module.ckks_ciphertext_alloc_from_glwe_infos(&layout);
        let before = snapshot::<BE, _, Standard>(&output);
        let err = (self.bootstrap)(&self.module, &mut output, &self.input, &mut self.scratch.borrow()).unwrap_err();
        assert!(
            matches!(
                err.composition(),
                Some(CKKSCompositionError::InvalidOperand { op: "ckks_bootstrap", reason })
                    if reason.contains("outside the preset range")
            ),
            "{err}"
        );
        assert_eq!(snapshot::<BE, _, Standard>(&output), before);
        self.check_precision(backend);
    }

    fn check_precision(&mut self, backend: &str) {
        let (re, im) = self.precision();
        let preset = &self.preset;
        println!(
            "PRECISION backend={backend} preset={} output_k={} base2k={} re_min={:.2}b re_avg={:.2}b im_min={:.2}b im_avg={:.2}b (advertised {:?}b)",
            preset_label(preset),
            self.output.k(),
            preset.base2k(),
            re.min_log2_prec,
            re.avg_log2_prec,
            im.min_log2_prec,
            im.avg_log2_prec,
            preset.log2_precision(),
        );
        let Some(advertised) = preset.log2_precision().map(|bits| bits as f64) else {
            return;
        };
        assert!(
            re.min_log2_prec >= advertised && im.min_log2_prec >= advertised,
            "preset {} advertises {advertised} bits but measured re_min={:.2} im_min={:.2}",
            preset_label(preset),
            re.min_log2_prec,
            im.min_log2_prec
        );
    }
}

/// Runs every preset once on `BE`, and once more with the keys of power-of-two
/// rotations only ([`BootstrappingPreset::with_power_of_two_keys`]), and
/// checks the measured output precision
/// against the precision the preset advertises, and that its keys are refused
/// at entry past their width. The presets that put EvalMod on the conjugate-invariant ring run it on
/// the same module. The first preset also round-trips every
/// generated key, both encapsulation directions included.
///
/// Each preset runs at the radix [`preset_for_backend`] selects for `BE`. Every
/// backend uses `f64` DFT matrices and must reach the advertised precision.
/// Full-size bootstraps are slow, so backends register this as an ignored test.
pub fn bootstrapping_presets_meet_precision<BE>()
where
    BE: TestContextBackend + HostStaged + MaxBase2k,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE>
        + TestContextModule<BE>
        + PresetRunModule<BE>
        + CKKSDFTOps<BE>
        + GLWECIKeyEncryptSk<BE>
        + GLWECIKeyPreparedFactory<BE>,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant>
        + CKKSEncodingOps<BE, f64, ConjugateInvariant>
        + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    bootstrapping_presets_meet_precision_with_client::<BE, BE>()
}

/// [`bootstrapping_presets_meet_precision`] for an evaluated backend `BE` whose
/// keys and ciphertexts come from the client backend `BC`.
pub fn bootstrapping_presets_meet_precision_with_client<BE, BC>()
where
    BE: Backend<ZnxWord = i64> + HostStaged + MaxBase2k + 'static,
    BC: TestContextBackend,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE> + PresetRunModule<BE> + CKKSDFTOps<BE> + GLWECIKeyPreparedFactory<BE>,
    Module<BE>: CKKSEncodingOps<BE, f64, ConjugateInvariant> + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    Module<BC>: TestContextModule<BC> + CKKSEncodingOps<BC, f64> + GLWECIKeyEncryptSk<BC>,
    Module<BC>: TestContextSharedModule<BC, ConjugateInvariant>,
    for<'a> <BC as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BC as Backend>::BufMut<'a>: HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos + CKKSCtBounds + GLWEDiagonalProd<BE>,
    CKKSCiphertextOwned<BC>: GLWEToBackendMut<BC> + GLWEToBackendRef<BC> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BC>: GLWEToBackendRef<BC> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    let backend = std::any::type_name::<BE>().rsplit("::").next().unwrap();
    // The keys of the first preset of each ring go through their serialization.
    let mut first_ci = true;
    for (index, nominal) in all().unwrap().into_iter().enumerate() {
        let ring = nominal.plan().eval_mod_ring();
        // Each preset, then its variant with the keys of power-of-two rotations only.
        for preset in [nominal.clone(), nominal.with_power_of_two_keys().unwrap()] {
            let roundtrip = index == 0 && !preset.plan().coeffs_to_slots().power_of_two_keys();
            let preset = preset_for_backend::<BE>(&preset).unwrap();
            let mut run = match ring {
                EvalModRing::Standard => BootstrappingPresetRun::<BE, BC>::setup_with_roundtrip(preset, roundtrip),
                _ => BootstrappingPresetRun::<BE, BC>::setup_with_roundtrip(preset, std::mem::take(&mut first_ci)),
            };
            run.check(backend);
        }
    }
}

/// The preset's name, marked with the variants that keep it: `+erp` with
/// EvalRound+ ([`BootstrappingPreset::with_eval_round_plus`]), `+fold_u` with
/// `u` folded into CoeffsToSlots ([`CIConversion::Folded`]), `+pow2` with the
/// keys of power-of-two rotations only ([`BootstrappingPreset::with_power_of_two_keys`]), and on a replicated layout
/// its maps, batch size, period and output `k`.
pub fn preset_label(preset: &BootstrappingPreset) -> String {
    let mut label = preset.name().unwrap_or("derived").to_string();
    if preset.plan().coeffs_to_slots_bypass().is_some() {
        label.push_str("+erp");
    }
    if let EvalModRing::ConjugateInvariant {
        pre: CIConversion::Folded,
        ..
    } = preset.plan().eval_mod_ring()
    {
        label.push_str("+fold_u");
    }
    if preset.plan().coeffs_to_slots().power_of_two_keys() {
        label.push_str("+pow2");
    }
    let s2c = preset.plan().slots_to_coeffs();
    if let SlotLayout::Replicated(layout) = s2c.slot_layout() {
        let maps = if s2c.placement_factors == 0 { "dense" } else { "factored" };
        let (k, r) = (1usize << layout.log_k(), 1usize << layout.log_r());
        label.push_str(&format!("[{maps},k={k},R={r},output_k={}]", preset.output_k()));
    }
    label
}

/// Every replicated preset, in a stable order.
const REPLICATED: [fn(ReplicatedLayout) -> anyhow::Result<BootstrappingPreset>; 3] = [
    n14_d20_k109_p22_s2c,
    n15_d20_k389_p21_s2c,
    n16_d20_k763_p22_s2c_ffr_factored_subring,
];

/// Every replicated preset, for `layout`, in a stable order.
fn all_replicated(layout: ReplicatedLayout) -> anyhow::Result<Vec<BootstrappingPreset>> {
    REPLICATED.iter().map(|build| build(layout)).collect()
}

/// `preset`, a replicated preset, re-derived with dense maps at the same levels, each transform one factor merged with
/// the placement, CoeffsToSlots at the scale of its last factor and none of its factors on the raise, which a dense map
/// does not take: the output `k` moves with the bits SlotsToCoeffs consumes, without a name or an advertised precision.
/// Fails on a preset of the full layout.
fn with_dense_maps(preset: &BootstrappingPreset) -> anyhow::Result<BootstrappingPreset> {
    anyhow::ensure!(
        preset.spec.slot_layout != SlotLayout::Full,
        "only a replicated preset selects its maps"
    );
    let spec = PresetSpec {
        derived: true,
        transform_factors: 1,
        placement_factors: 0,
        c2s_log_delta: preset.spec.c2s_last_log_delta.unwrap_or(preset.spec.c2s_log_delta),
        c2s_last_log_delta: None,
        c2s_first_factor_on_raise: false,
        log_secret_gap: 0,
        ..preset.spec
    };
    let s2c_bits = build("with_dense_maps", spec)?.plan().slots_to_coeffs().consumed_bits();
    build(
        "with_dense_maps",
        PresetSpec {
            output_k: spec.output_k + s2c_bits - preset.plan().slots_to_coeffs().consumed_bits(),
            ..spec
        },
    )
}

/// The levels of `n16_d20_k763_p22_s2c_ffr_factored_subring` with dense maps ([`with_dense_maps`]): outputs of 673 bits, at least 22
/// bits of precision. It measures 22.98 bits at least, on `2^10` values of `U32_45`.
fn n16_d20_k673_p22_s2c(layout: ReplicatedLayout) -> anyhow::Result<BootstrappingPreset> {
    let dense = with_dense_maps(&n16_d20_k763_p22_s2c_ffr_factored_subring(layout)?)?;
    build(
        "n16_d20_k673_p22_s2c",
        PresetSpec {
            name: "n16_d20_k673_p22_s2c",
            derived: false,
            log2_precision: 22,
            ..dense.spec
        },
    )
}

/// The EvalMod plan of the replicated presets for `layout` at degree `2^log_n`, at their message ratio `2^13`.
pub(crate) fn paper_eval_mod(layout: &ReplicatedLayout, log_n: usize) -> EvalModPlan {
    paper_eval_mod_spec(layout, log_n).plan(13)
}

/// Insecure replicated preset at `N = 2^11`: the circuit of `n14_d20_k109_p22_s2c` on a ring small enough for a default
/// test run, under the placeholder secret bounds of `insecure_n11_d35_k180_p20_s2c`. It measures 23.28 bits on 8 values
/// of `U16_40` at radix 52, 0.28 bit above the 23 it advertises.
fn insecure_n11_d20_k109_p23_s2c(layout: ReplicatedLayout) -> anyhow::Result<BootstrappingPreset> {
    let s2c = insecure_n11_d35_k180_p20_s2c()?.spec;
    build(
        "insecure_n11_d20_k109_p23_s2c",
        PresetSpec {
            dense_hamming_weight: s2c.dense_hamming_weight,
            sparse_hamming_weight: s2c.sparse_hamming_weight,
            bounds: s2c.bounds,
            ..paper_spec("insecure_n11_d20_k109_p23_s2c", 11, 109, 23, layout)
        },
    )
}

/// The replicated presets the precision test and the benchmark run, at most at the radix `fixture_base2k`
/// ([`preset_with_max_base2k`]), for batches of `U32_45`: every preset on 16 and 64 values, then the logN16 preset on 256
/// and 1024 values, with its factored maps and with dense ones at the same levels (`n16_d20_k673_p22_s2c`).
pub fn replicated_presets(fixture_base2k: usize) -> Vec<BootstrappingPreset> {
    let layout = |log_k| ShapingUnit::U32_45.layout(log_k).unwrap();
    let mut presets = [4, 6].map(|log_k| all_replicated(layout(log_k)).unwrap()).concat();
    for log_k in [8, 10] {
        let factored = n16_d20_k763_p22_s2c_ffr_factored_subring(layout(log_k)).unwrap();
        presets.extend([factored, n16_d20_k673_p22_s2c(layout(log_k)).unwrap()]);
    }
    let capped = presets.iter().map(|p| preset_with_max_base2k(p, fixture_base2k).unwrap());
    capped.collect()
}

/// Runs every preset of [`replicated_presets`] on `BE`, with the keys generated, the batch encrypted and the output
/// decrypted on the client `BC`, which a host backend plays for itself, and checks the precision of the data values
/// against the one the preset advertises, with the preset's keys and with a full-width key back from the ephemeral
/// secret; then every preset on 64 values of `U8_40`, whose guards widen the EvalMod scale. Full-size bootstraps are
/// slow, so backends register this as an ignored test, on the NTT types whose radix takes the presets' 52 bits.
pub fn test_ckks_bootstrap_replicated_presets_with_client<BE, BC>(fixture_base2k: usize)
where
    BE: Backend<ZnxWord = i64> + HostStaged + 'static,
    BC: TestContextBackend,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE> + PresetRunModule<BE> + CKKSDFTOps<BE> + GLWECIKeyPreparedFactory<BE>,
    Module<BE>: CKKSEncodingOps<BE, f64, ConjugateInvariant> + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    Module<BC>: TestContextModule<BC> + CKKSEncodingOps<BC, f64> + GLWECIKeyEncryptSk<BC>,
    Module<BC>: TestContextSharedModule<BC, ConjugateInvariant>,
    for<'a> <BC as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BC as Backend>::BufMut<'a>: HostDataMut,
{
    let backend = std::any::type_name::<BE>().rsplit("::").next().unwrap();
    for preset in replicated_presets(fixture_base2k) {
        BootstrappingPresetRun::<BE, BC>::setup(preset.clone()).check(backend);
        let mut full = preset.clone();
        let wide = full.keys_layout.tensor_key;
        let encapsulation = full.keys_layout.encapsulation.as_mut().unwrap();
        // A first factor on the raise switches with keys of its own, in place of a return key.
        let Some(return_key) = encapsulation.sparse_to_dense.as_mut() else {
            continue;
        };
        (return_key.k_offset, return_key.k_digit, return_key.k_aux) = (0usize.into(), wide.k_digit, wide.k_aux);
        return_key.dnum = preset.bootstrap_k().div_ceil(wide.k_digit.as_usize()).into();
        BootstrappingPresetRun::<BE, BC>::setup(full).check(&format!("{backend} full-width"));
    }
    // The logN14 preset refuses `U8_40`, whose EvalMod scale takes its keys over the modulus bound.
    for preset in REPLICATED
        .iter()
        .filter_map(|build| build(ShapingUnit::U8_40.layout(6).unwrap()).ok())
    {
        BootstrappingPresetRun::<BE, BC>::setup(preset_with_max_base2k(&preset, fixture_base2k).unwrap()).check(backend);
    }
}

/// Runs the insecure `N = 2^11` S2C-first preset on `BE` and checks its key
/// shapes and output precision, on complex and on real slots, then the same
/// preset with EvalRound+, with EvalMod on the conjugate-invariant ring, and with
/// the keys of power-of-two rotations, and the insecure replicated preset on 8 values of `U16_40`. Unlike
/// [`bootstrapping_presets_meet_precision`], it is small enough for a default
/// test run, so the narrow conjugation and SlotsToCoeffs keys the presets derive
/// run end to end. Backends register it when their radix takes the preset's 52 bits.
pub fn small_s2c_preset_meets_precision<BE>()
where
    BE: TestContextBackend + HostStaged + MaxBase2k,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE>
        + TestContextModule<BE>
        + PresetRunModule<BE>
        + CKKSDFTOps<BE>
        + GLWECIKeyEncryptSk<BE>
        + GLWECIKeyPreparedFactory<BE>,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant>
        + CKKSEncodingOps<BE, f64, ConjugateInvariant>
        + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    let preset = crate::presets::bootstrapping::insecure_n11_d35_k180_p20_s2c().unwrap();
    let keys = preset.keys_layout();
    let rows = |key: &dyn GGLWEInfos| key.dnum().as_usize();
    let wide_rows = keys.rotation_keys.values().map(|key| rows(key)).max().unwrap();
    // SlotsToCoeffs runs on the narrow input: its keys take fewer rows than those of the raised width.
    let cyclotomic_order = 2 * preset.n() as i64;
    let (log_n, plan) = (preset.log_n(), preset.plan());
    let c2s = plan.coeffs_to_slots().galois_elements(log_n, cyclotomic_order);
    let s2c_only: Vec<i64> = plan
        .slots_to_coeffs()
        .galois_elements(log_n, cyclotomic_order)
        .into_iter()
        .filter(|p| !c2s.contains(p))
        .collect();
    assert!(!s2c_only.is_empty());
    assert!(s2c_only.iter().all(|&p| rows(&keys.rotation_keys[&p]) < wide_rows));

    let backend = std::any::type_name::<BE>().rsplit("::").next().unwrap();
    BootstrappingPresetRun::<BE>::setup(preset.clone()).check_output_widths(backend);
    BootstrappingPresetRun::<BE>::check_functional_widths(preset.with_output_k(399).unwrap());
    // Narrower CoeffsToSlots factors, a re-derivation without a name or an advertised precision.
    let scales = PresetScales {
        c2s_log_delta: preset.scales().c2s_log_delta - 2,
        ..preset.scales()
    };
    BootstrappingPresetRun::<BE>::setup(preset.with_scales(scales).unwrap()).check(backend);
    // Real slots take the S2C-first path of one EvalMod.
    BootstrappingPresetRun::<BE>::setup(preset.clone())
        .with_real_slots()
        .check(backend);
    // EvalMod on the CI ring, with `u` as a product and folded, then all of it with
    // EvalRound+: CoeffsToSlots at 30 bits feeds EvalMod, the bypass at 50 sets the precision.
    // The keys of the first run, conversion keys included, go through their serialization.
    let eval_round_plus = preset.with_eval_round_plus(30, 50).unwrap();
    BootstrappingPresetRun::<BE>::setup(eval_round_plus.clone()).check(backend);
    let mut roundtrip = true;
    for preset in [&preset, &eval_round_plus] {
        for pre in [CIConversion::Product { log_delta: 46 }, CIConversion::Folded] {
            // With EvalRound+, `v` rounds `EvalMod(x) − K·x`, which holds the integer part.
            let post = if preset.plan().coeffs_to_slots_bypass().is_some() {
                48
            } else {
                38
            };
            let ci = EvalModRing::ConjugateInvariant {
                pre,
                post: CIConversion::Product { log_delta: post },
            };
            let preset = preset.with_eval_mod_ring(ci).unwrap();
            BootstrappingPresetRun::<BE>::setup_with_roundtrip(preset, std::mem::take(&mut roundtrip)).check(backend);
        }
    }
    // The transforms with the keys of power-of-two rotations, `u` folded on the CI ring.
    let powers_of_two = preset.with_power_of_two_keys().unwrap();
    BootstrappingPresetRun::<BE>::setup(powers_of_two.clone()).check(backend);
    let ci = EvalModRing::ConjugateInvariant {
        pre: CIConversion::Folded,
        post: CIConversion::Product { log_delta: 38 },
    };
    let preset = powers_of_two.with_eval_mod_ring(ci).unwrap();
    let grouped = preset
        .with_first_factor_on_raise(&[(5, 1), (3, 4), (2, 2)])
        .unwrap()
        .with_log_subring_gap(2)
        .unwrap();
    for split in [false, true] {
        let p = grouped.with_split_first_factor(split).unwrap();
        let mut run = BootstrappingPresetRun::<BE>::setup(p);
        let maximum = run.precision();
        run.bootstrap_at(run.preset.input_k());
        run.synchronize();
        assert_eq!(run.output.k(), run.input.k());
        for (re, im) in [maximum, run.precision()] {
            let precision = re.min_log2_prec.min(im.min_log2_prec);
            assert!(precision >= 19.0, "CI raise split={split} measured {precision} bits");
        }
    }
    // The circuit of `n16_d35_k685_p19_s2c_ffr_ci_subring`: the compact cosine behind the split raise.
    let spec = PresetSpec {
        eval_mod: n16_d35_k685_p19_s2c_ffr_ci_subring().unwrap().spec.eval_mod,
        ..grouped.with_split_first_factor(true).unwrap().spec
    };
    let compact = build("small_s2c_preset_meets_precision", spec).unwrap();
    assert!(compact.plan().splits_first_factor());
    let (re, im) = BootstrappingPresetRun::<BE>::setup(compact).precision();
    let precision = re.min_log2_prec.min(im.min_log2_prec);
    assert!(
        precision >= 19.0,
        "a compact cosine behind the split raise measured {precision} bits"
    );
    BootstrappingPresetRun::<BE>::setup(preset).check(backend);
    // The radix model does not cover the maps of a replicated layout.
    let layout = ShapingUnit::U16_40.layout(3).unwrap();
    let replicated = insecure_n11_d20_k109_p23_s2c(layout).unwrap();
    assert_eq!(replicated.max_backend_base2k::<BE>(BOOTSTRAP_FAILURE_BITS), 0);
    let err = replicated.with_backend_base2k::<BE>(BOOTSTRAP_FAILURE_BITS).unwrap_err();
    assert!(
        err.to_string()
            .ends_with(": a replicated preset has no backend radix model, take its radix with with_base2k"),
        "{err}"
    );
    BootstrappingPresetRun::<BE>::setup(replicated).check_output_widths(backend);
}

/// Runs the insecure `N = 2^11` C2S-first preset on `BE` and checks its key shapes
/// and output precision, then the same preset with EvalRound+. Small enough for a
/// default test run, so the keys a C2S-first plan derives, SlotsToCoeffs keys used
/// below EvalMod among them, run end to end. Backends register it when their radix
/// takes the preset's 52 bits.
pub fn small_c2s_preset_meets_precision<BE>()
where
    BE: TestContextBackend + HostStaged + MaxBase2k,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE>
        + TestContextModule<BE>
        + PresetRunModule<BE>
        + CKKSDFTOps<BE>
        + GLWECIKeyEncryptSk<BE>
        + GLWECIKeyPreparedFactory<BE>,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant>
        + CKKSEncodingOps<BE, f64, ConjugateInvariant>
        + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    let preset = crate::presets::bootstrapping::insecure_n11_d35_k100_p17_c2s().unwrap();
    let keys = preset.keys_layout();
    let rows = |key: &dyn GGLWEInfos| key.dnum().as_usize();
    let wide_rows = keys.rotation_keys.values().map(|key| rows(key)).max().unwrap();
    // SlotsToCoeffs runs on what EvalMod leaves: its own keys get fewer rows than
    // those of the raised width.
    let cyclotomic_order = 2 * preset.n() as i64;
    let (log_n, plan) = (preset.log_n(), preset.plan());
    let c2s = plan.coeffs_to_slots().galois_elements(log_n, cyclotomic_order);
    let s2c_only: Vec<i64> = plan
        .slots_to_coeffs()
        .galois_elements(log_n, cyclotomic_order)
        .into_iter()
        .filter(|p| !c2s.contains(p))
        .collect();
    assert!(!s2c_only.is_empty());
    assert!(s2c_only.iter().all(|&p| rows(&keys.rotation_keys[&p]) < wide_rows));

    let backend = std::any::type_name::<BE>().rsplit("::").next().unwrap();
    BootstrappingPresetRun::<BE>::setup(preset.clone()).check_output_widths(backend);
    BootstrappingPresetRun::<BE>::setup(preset.with_eval_round_plus(30, 51).unwrap()).check(backend);
}

/// The run of the insecure `N = 2^11` S2C-first preset on the standard ring for a full `slot_layout`, or of the insecure
/// replicated preset on a replicated one, for a backend that records its bootstrap.
pub fn small_preset_run_with_client<BE, BC>(slot_layout: SlotLayout) -> BootstrappingPresetRun<BE, BC>
where
    BE: Backend<ZnxWord = i64> + HostStaged + MaxBase2k + 'static,
    BC: TestContextBackend,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE> + PresetRunModule<BE> + CKKSDFTOps<BE> + GLWECIKeyPreparedFactory<BE>,
    Module<BE>: CKKSEncodingOps<BE, f64, ConjugateInvariant> + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    Module<BC>: TestContextModule<BC> + CKKSEncodingOps<BC, f64> + GLWECIKeyEncryptSk<BC>,
    Module<BC>: TestContextSharedModule<BC, ConjugateInvariant>,
    for<'a> <BC as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BC as Backend>::BufMut<'a>: HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos + CKKSCtBounds + GLWEDiagonalProd<BE>,
    CKKSCiphertextOwned<BC>: GLWEToBackendMut<BC> + GLWEToBackendRef<BC> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BC>: GLWEToBackendRef<BC> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    let preset = match slot_layout {
        SlotLayout::Full => crate::presets::bootstrapping::insecure_n11_d35_k180_p20_s2c(),
        SlotLayout::Replicated(layout) => insecure_n11_d20_k109_p23_s2c(layout),
    };
    BootstrappingPresetRun::<BE, BC>::setup(preset.unwrap())
}

/// The insecure `N = 2^11` S2C-first preset of [`small_s2c_preset_meets_precision`] on an
/// evaluated backend `BE` whose keys and ciphertexts come from the client backend `BC`: once on
/// the standard ring, and once with EvalMod on the conjugate-invariant ring, `u` folded and the
/// keys of power-of-two rotations. Small enough for a default test run, it moves every kind of
/// key and the ciphertexts both ways between two backends.
pub fn small_s2c_preset_meets_precision_with_client<BE, BC>()
where
    BE: Backend<ZnxWord = i64> + HostStaged + MaxBase2k + 'static,
    BC: TestContextBackend,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE> + PresetRunModule<BE> + CKKSDFTOps<BE> + GLWECIKeyPreparedFactory<BE>,
    Module<BE>: CKKSEncodingOps<BE, f64, ConjugateInvariant> + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    Module<BC>: TestContextModule<BC> + CKKSEncodingOps<BC, f64> + GLWECIKeyEncryptSk<BC>,
    Module<BC>: TestContextSharedModule<BC, ConjugateInvariant>,
    for<'a> <BC as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BC as Backend>::BufMut<'a>: HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos + CKKSCtBounds + GLWEDiagonalProd<BE>,
    CKKSCiphertextOwned<BC>: GLWEToBackendMut<BC> + GLWEToBackendRef<BC> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BC>: GLWEToBackendRef<BC> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    let backend = std::any::type_name::<BE>().rsplit("::").next().unwrap();
    let preset = crate::presets::bootstrapping::insecure_n11_d35_k180_p20_s2c().unwrap();
    BootstrappingPresetRun::<BE, BC>::setup(preset.clone()).check_output_widths(backend);
    BootstrappingPresetRun::<BE, BC>::check_functional_widths(preset.with_output_k(399).unwrap());
    let ci = EvalModRing::ConjugateInvariant {
        pre: CIConversion::Folded,
        post: CIConversion::Product { log_delta: 38 },
    };
    let folded = preset.with_power_of_two_keys().unwrap().with_eval_mod_ring(ci).unwrap();
    BootstrappingPresetRun::<BE, BC>::setup(folded).check_output_widths(backend);
}

/// Key generation from the plan alone ([`BootstrappingPlan::generate_keys`]) takes the keys the
/// matrices of the compiled context rotate with, Galois elements and first-factor rotations, and
/// the context's own key generation, from the same plan, the same keys, encapsulation and
/// conversion keys alike, leaving its arena of [`BootstrappingKeysLayout::generate_tmp_bytes`]
/// wiped, on the
/// insecure `N = 2^11` S2C-first preset, with the keys of power-of-two rotations, and with EvalMod
/// on the conjugate-invariant ring, `u` folded into CoeffsToSlots.
pub fn bootstrapping_plan_keys_match_context<BE>()
where
    BE: TestContextBackend + HostStaged + MaxBase2k,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE>
        + TestContextModule<BE>
        + PresetRunModule<BE>
        + CKKSDFTOps<BE>
        + GLWECIKeyEncryptSk<BE>
        + GLWECIKeyPreparedFactory<BE>,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant>
        + CKKSEncodingOps<BE, f64, ConjugateInvariant>
        + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    let standard = crate::presets::bootstrapping::insecure_n11_d35_k180_p20_s2c().unwrap();
    let powers_of_two = standard.with_power_of_two_keys().unwrap();
    let folded = EvalModRing::ConjugateInvariant {
        pre: CIConversion::Folded,
        post: CIConversion::Product { log_delta: 38 },
    };
    let sources = |module: &Module<BE>| (module.source([7; 32]), module.source([1; 32]), module.source([2; 32]));
    for preset in [standard.clone(), powers_of_two.clone()] {
        let module = Module::<BE>::new(preset.n() as u64);
        let (sk_raw, _) = dense_secret(&module, &preset);
        let (plan, layout) = (preset.plan(), preset.keys_layout());
        let mut scratch = ScratchOwned::<BE>::alloc(bootstrap_setup_tmp_bytes(&module, &preset.bootstrap_layout(), plan, layout));
        let context = BootstrappingContextPrepared::<BE, f64>::compile_preset(&module, &preset, &mut scratch.borrow()).unwrap();
        let (mut xs, mut xa, mut xe) = sources(&module);
        let from_context = context
            .generate_keys(&module, &sk_raw, layout, &mut xs, &mut xe, &mut xa, &mut scratch.borrow())
            .unwrap();
        // Key generation leaves nothing of its secrets, nor of the encryptions, in its arena.
        let mut from_plan = None;
        poulpy_core::test_suite::assert_wipes_scratch::<BE>(layout.generate_tmp_bytes(&module), |scratch| {
            let (mut xs, mut xa, mut xe) = sources(&module);
            from_plan = Some(
                plan.generate_keys(&module, &sk_raw, layout, &mut xs, &mut xe, &mut xa, scratch)
                    .unwrap(),
            );
        });
        let from_plan = from_plan.unwrap();
        assert_eq!(
            key_set_shape(&from_plan),
            key_set_shape(&from_context),
            "{}",
            preset_label(&preset)
        );
        // The plan's recipe against the rotations the compiled matrices evaluate.
        let shape = key_set_shape(&from_plan);
        assert_eq!(
            (shape.0, shape.1),
            compiled_key_rotations(&context, 2 * preset.n() as i64),
            "{}",
            preset_label(&preset)
        );
        // A layout without one of the rotation keys, or with the keyless identity, is refused.
        for bad in other_rotation_keys(layout) {
            let (mut xs, mut xa, mut xe) = sources(&module);
            let err = refused_before_scratch::<BE, _, _>(bad.generate_tmp_bytes(&module), |s| {
                context.generate_keys(&module, &sk_raw, &bad, &mut xs, &mut xe, &mut xa, s)
            });
            assert_refused_rotation_keys(&err, [xs, xa, xe], sources(&module));
        }
    }
    for preset in [
        standard.with_eval_mod_ring(folded).unwrap(),
        powers_of_two.with_eval_mod_ring(folded).unwrap(),
    ] {
        let n = preset.n() as u64;
        let module = Module::<BE>::new(2 * n);
        let (sk_raw, _) = dense_secret(&module, &preset);
        let (plan, layout) = (preset.plan(), preset.keys_layout());
        let context = compile_context::<BE, f64>(&module, preset.base2k().into(), plan);
        let mut scratch = ScratchOwned::<BE>::alloc(layout.generate_tmp_bytes(&module));
        let (mut xs, mut xa, mut xe) = sources(&module);
        let from_context = context
            .generate_keys(&module, &sk_raw, layout, &mut xs, &mut xe, &mut xa, &mut scratch.borrow())
            .unwrap();
        let (mut xs, mut xa, mut xe) = sources(&module);
        let from_plan = plan
            .generate_keys(&module, &sk_raw, layout, &mut xs, &mut xe, &mut xa, &mut scratch.borrow())
            .unwrap();
        assert_eq!(
            key_set_shape(&from_plan),
            key_set_shape(&from_context),
            "{}",
            preset_label(&preset)
        );
        // The plan's recipe against the rotations the compiled matrices evaluate.
        let shape = key_set_shape(&from_plan);
        assert_eq!(
            (shape.0, shape.1),
            compiled_key_rotations(&context, 2 * preset.n() as i64),
            "{}",
            preset_label(&preset)
        );
        // A layout without one of the rotation keys, or with the keyless identity, is refused.
        for bad in other_rotation_keys(layout) {
            let (mut xs, mut xa, mut xe) = sources(&module);
            let err = refused_before_scratch::<BE, _, _>(bad.generate_tmp_bytes(&module), |s| {
                context.generate_keys(&module, &sk_raw, &bad, &mut xs, &mut xe, &mut xa, s)
            });
            assert_refused_rotation_keys(&err, [xs, xa, xe], sources(&module));
        }
    }
}

/// The insecure `N = 2^11` S2C-first preset with the degree of its keys, in the forms that change which keys a set
/// holds: with the encapsulation keys, with the first factor on the raise, with EvalMod on the conjugate-invariant
/// ring, and with a grouped first factor, whose sparse secret is drawn in a subring.
fn key_set_presets() -> [(BootstrappingPreset, u64); 4] {
    let standard = insecure_n11_d35_k180_p20_s2c().unwrap();
    let on_raise = standard.with_first_factor_on_raise(&[(4, 4), (3, 4), (3, 4)]).unwrap();
    let folded = EvalModRing::ConjugateInvariant {
        pre: CIConversion::Folded,
        post: CIConversion::Product { log_delta: 38 },
    };
    let ci = standard.with_eval_mod_ring(folded).unwrap();
    let grouped = on_raise.with_log_subring_gap(2).unwrap();
    let n = standard.n() as u64;
    [(standard, n), (on_raise, n), (ci, 2 * n), (grouped, n)]
}

/// `Module<BE>` capabilities of a backend that generates and prepares its own bootstrapping keys.
pub trait KeyOwnerModule<BE: Backend>:
    ModuleNew<BE>
    + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
    + CyclotomicOrder
    + CKKSAllOpsTmpBytes<BE>
    + GLWESecretSampling<BE>
    + GLWESecretSampling<BE, ConjugateInvariant>
    + GLWEAutomorphismKeyEncryptSk<BE>
    + GLWETensorKeyEncryptSk<BE>
    + GLWETensorKeyEncryptSk<BE, ConjugateInvariant>
    + GLWESwitchingKeyEncryptSk<BE>
    + GLWECIKeyEncryptSk<BE>
    + VecZnxAutomorphism<BE>
    + VecZnxSwitchRing<BE>
    + GLWEAutomorphismKeyPreparedFactory<BE>
    + GLWETensorKeyPreparedFactory<BE>
    + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>
    + GLWESwitchingKeyPreparedFactory<BE>
    + GLWECIKeyPreparedFactory<BE>
{
}

impl<BE: Backend, M> KeyOwnerModule<BE> for M where
    M: ModuleNew<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + CyclotomicOrder
        + CKKSAllOpsTmpBytes<BE>
        + GLWESecretSampling<BE>
        + GLWESecretSampling<BE, ConjugateInvariant>
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWETensorKeyEncryptSk<BE>
        + GLWETensorKeyEncryptSk<BE, ConjugateInvariant>
        + GLWESwitchingKeyEncryptSk<BE>
        + GLWECIKeyEncryptSk<BE>
        + VecZnxAutomorphism<BE>
        + VecZnxSwitchRing<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>
        + GLWESwitchingKeyPreparedFactory<BE>
        + GLWECIKeyPreparedFactory<BE>
{
}

/// Key generation and [`BootstrappingKeySet::prepare`] on `BT`, whose storage the host need not reach, for the insecure
/// `N = 2^11` S2C-first preset, also with its first factor on the raise, with EvalMod on the conjugate-invariant ring
/// and with a grouped first factor: from the same seeds the keys are those of the host backend `BR`, and prepared in place they
/// are those of `BR` moved and prepared by [`BootstrappingKeySet::transfer_and_prepare`]. Each step runs on an arena of
/// exactly its query, and `BT`'s, the draw of the dense secret included, run under `observe`, which can check that they
/// keep to its storage.
pub fn test_bootstrapping_keys_parity<BR, BT>(mut observe: impl FnMut(&str, &mut dyn FnMut()))
where
    BR: HostStaged + Backend<OwnedBuf: HostDataRef + HostDataMut>,
    BT: HostStaged,
    Module<BR>: KeyOwnerModule<BR>,
    Module<BT>: KeyOwnerModule<BT>,
{
    fn generate<BE: Backend<ZnxWord = i64>>(
        module: &Module<BE>,
        preset: &BootstrappingPreset,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> BootstrappingKeySet<BE::OwnedBuf, i64>
    where
        Module<BE>: KeyOwnerModule<BE>,
    {
        let mut sk = module.glwe_secret_alloc_from_infos(&preset.bootstrap_layout().glwe_layout);
        module.glwe_secret_fill_ternary_hw(&mut sk, preset.dense_secret_hamming_weight(), &mut module.source([0; 32]));
        let (mut xs, mut xa, mut xe) = (module.source([7; 32]), module.source([1; 32]), module.source([2; 32]));
        let layout = preset.keys_layout();
        preset
            .plan()
            .generate_keys(module, &sk, layout, &mut xs, &mut xe, &mut xa, scratch)
            .unwrap()
    }

    for (preset, degree) in key_set_presets() {
        let label = preset_label(&preset);
        let (plan, layout) = (preset.plan(), preset.keys_layout());
        let (host, module) = (Module::<BR>::new(degree), Module::<BT>::new(degree));
        let want = with_scratch::<BR, _>(layout.generate_tmp_bytes(&host), |s| generate(&host, &preset, s));

        let mut keygen = poisoned_scratch::<BT>(layout.generate_tmp_bytes(&module));
        let mut preparation = poisoned_scratch::<BT>(layout.prepare_tmp_bytes(&module));
        let mut made = None;
        observe(&label, &mut || {
            let keys = generate(&module, &preset, &mut keygen.arena());
            let prepared = keys.prepare(&module, &mut preparation.arena()).unwrap();
            made = Some((keys, prepared));
        });
        let (keys, prepared) = made.expect("observe runs its closure");

        let mut got = plan.alloc_keys(&host, layout).unwrap();
        transfer_key_set(&keys, &mut got);
        assert_same_keys(&label, &got, &want);

        let moved = with_scratch::<BT, _>(layout.prepare_tmp_bytes(&module), |s| want.transfer_and_prepare(&module, s)).unwrap();
        assert!(
            prepared_key_bytes(&prepared) == prepared_key_bytes(&moved),
            "{label}: prepared keys"
        );
    }
}

/// Moves every key of `from` into its place in `to`, a set of the same shape on another backend.
fn transfer_key_set<D1, D2>(from: &BootstrappingKeySet<D1, i64>, to: &mut BootstrappingKeySet<D2, i64>)
where
    D1: Data + CopyToHost,
    D2: Data + CopyFromHost,
{
    fn optional<K: TransferInto<L>, L>(from: Option<&K>, to: Option<&mut L>) {
        match (from, to) {
            (Some(from), Some(to)) => from.transfer_into(to),
            (None, None) => {}
            _ => panic!("the sets hold different keys"),
        }
    }
    assert_eq!(key_set_shape(from), key_set_shape(to));
    for (p, key) in &from.rotation_keys {
        key.transfer_into(to.rotation_keys.get_mut(p).unwrap());
    }
    for (rotation, key) in &from.first_factor_keys {
        key.transfer_into(to.first_factor_keys.get_mut(rotation).unwrap());
    }
    optional(from.tensor_key.as_ref(), to.tensor_key.as_mut());
    optional(from.ci_tensor_key.as_ref(), to.ci_tensor_key.as_mut());
    if let (Some(from), Some(to)) = (&from.encapsulation_keys, &mut to.encapsulation_keys) {
        from.dense_to_sparse.transfer_into(&mut to.dense_to_sparse);
        optional(from.sparse_to_dense.as_ref(), to.sparse_to_dense.as_mut());
    }
    if let (Some(from), Some(to)) = (&from.conversion_keys, &mut to.conversion_keys) {
        from.0.transfer_into(&mut to.0);
        from.1.transfer_into(&mut to.1);
    }
}

/// The layout and storage of every prepared key of a set, the maps in ascending order of the Galois element.
fn prepared_key_bytes<BE: Backend>(keys: &BootstrappingKeysPrepared<BE::OwnedBuf, BE>) -> Vec<(GGLWELayout, Vec<u8>)> {
    fn bytes<BE: Backend, Rg: Ring>(key: &(impl GGLWEPreparedToBackendRef<BE, Rg> + GGLWEInfos)) -> (GGLWELayout, Vec<u8>) {
        let view = key.to_backend_ref();
        let matrix = view.data();
        let len = BE::vmp_pmat_bytes_of(
            matrix.n(),
            matrix.rows(),
            matrix.cols_in(),
            matrix.cols_out(),
            matrix.size(),
            matrix.hint(),
        );
        let mut bytes = vec![0; len];
        BE::copy_view_to_host(matrix.data(), &mut bytes);
        (key.gglwe_layout(), bytes)
    }
    let rotation: std::collections::BTreeMap<_, _> = keys.rotation_keys.iter().collect();
    let first_factor: std::collections::BTreeMap<_, _> = keys.first_factor_keys.iter().collect();
    let mut all: Vec<_> = rotation.values().map(|key| bytes::<BE, Standard>(*key)).collect();
    all.extend(first_factor.values().map(|key| bytes::<BE, Standard>(*key)));
    all.extend(keys.tensor_key.iter().map(bytes::<BE, Standard>));
    all.extend(keys.ci_tensor_key.iter().map(bytes::<BE, ConjugateInvariant>));
    if let Some(keys) = &keys.encapsulation_keys {
        all.push(bytes::<BE, Standard>(&keys.dense_to_sparse));
        all.extend(keys.sparse_to_dense.iter().map(bytes::<BE, Standard>));
    }
    if let Some((trace, embed)) = &keys.conversion_keys {
        all.push(bytes::<BE, Standard>(trace));
        all.push(bytes::<BE, Standard>(embed));
    }
    all
}

/// [`WriterTo`] and [`ReaderFrom`] of a bootstrapping key set: the set [`BootstrappingPlan::alloc_keys`] allocates
/// holds the keys written, the stream read to its end and opening with the count of rotation keys and the least Galois
/// element: with the encapsulation keys and without, with the first factor on the raise and with EvalMod on the
/// conjugate-invariant ring, on the insecure `N = 2^11` S2C-first preset. The allocation refuses a layout of other
/// rotation keys, conversion key layouts on the standard ring, none on the conjugate-invariant ring and a module below
/// the degree of the keys. The reader refuses with [`std::io::ErrorKind::InvalidData`] the stream of another plan's
/// keys, that of a set with other optional keys than the receiver's and, at every rotation key, a key under another
/// Galois element than its entry's, before reading it. The writer refuses with
/// [`std::io::ErrorKind::InvalidInput`], writing nothing, a set holding such a key, at every entry.
pub fn test_bootstrapping_key_set_serialization<BE>()
where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + GLWECIKeyEncryptSk<BE>,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant>,
{
    let presets = key_set_presets();
    let [(standard, n), (on_raise, _), (ci, _), _] = &presets;
    let n = *n;
    let mut sets = Vec::new();
    for (preset, degree) in &presets {
        let label = preset_label(preset);
        let module = Module::<BE>::new(*degree);
        let (sk_raw, _) = dense_secret(&module, preset);
        let (plan, layout) = (preset.plan(), preset.keys_layout());
        let (mut xs, mut xa, mut xe) = (module.source([7; 32]), module.source([1; 32]), module.source([2; 32]));
        let keys = with_scratch::<BE, _>(layout.generate_tmp_bytes(&module), |s| {
            plan.generate_keys(&module, &sk_raw, layout, &mut xs, &mut xe, &mut xa, s)
        })
        .unwrap();
        let mut bytes = Vec::new();
        keys.write_to(&mut bytes).unwrap();
        let least = *layout.rotation_keys.keys().next().unwrap();
        assert!(
            bytes[..8] == (layout.rotation_keys.len() as u64).to_le_bytes(),
            "{label}: the stream opens with the count of rotation keys"
        );
        assert!(
            bytes[8..16] == least.to_le_bytes(),
            "{label}: the least Galois element comes first"
        );

        let mut read = plan.alloc_keys(&module, layout).unwrap();
        let mut stream = bytes.as_slice();
        read.read_from(&mut stream).unwrap();
        assert!(stream.is_empty(), "{label}: bytes left in the stream");
        assert_same_keys(&label, &read, &keys);
        if plan.log_secret_gap() != 0 {
            let mut other = on_raise.plan().alloc_keys(&module, layout).unwrap();
            let mut stream = bytes.as_slice();
            assert_eq!(
                other.read_from(&mut stream).unwrap_err().kind(),
                std::io::ErrorKind::InvalidData
            );
            let encapsulation = read.encapsulation_keys.take();
            assert_eq!(read.log_secret_gap(), 0);
            read.encapsulation_keys = encapsulation;
            assert_eq!(read.log_secret_gap(), plan.log_secret_gap());
            // The tag precedes the inbound key. Legacy streams marked only its presence.
            let tag = bytes.len() - stream.len() - 1;
            assert_eq!(bytes[tag], 4);
            bytes[tag] = 1;
            assert_eq!(
                read.read_from(&mut bytes.as_slice()).unwrap_err().kind(),
                std::io::ErrorKind::InvalidData
            );
            continue;
        }
        sets.push((keys, bytes));
    }
    let Ok([(mut keys, stream), (_, on_raise_stream), _]) = <[_; 3]>::try_from(sets) else {
        unreachable!("one set per preset")
    };

    let module = Module::<BE>::new(n);
    let (plan, layout) = (standard.plan(), standard.keys_layout());
    for bad in other_rotation_keys(layout) {
        let err = plan.alloc_keys(&module, &bad).err().unwrap();
        assert!(
            err.to_string()
                .starts_with("bootstrapping key layout has rotation keys of Galois elements"),
            "{err}"
        );
    }
    let (ci_plan, ci_layout) = (ci.plan(), ci.keys_layout());
    assert_refused(
        "standard",
        plan.alloc_keys(&module, ci_layout),
        "alloc_keys",
        "conversion key layouts serve EvalMod on the conjugate-invariant ring only",
    );
    assert_refused(
        "ci",
        ci_plan.alloc_keys(&module, layout),
        "alloc_keys",
        "EvalMod on the conjugate-invariant ring takes conversion key layouts",
    );
    let err = ci_plan.alloc_keys(&module, ci_layout).err().unwrap();
    assert_eq!(
        err.downcast_ref::<crate::CKKSError>().and_then(crate::CKKSError::composition),
        Some(&CKKSCompositionError::InvalidOperand {
            op: "alloc_keys",
            reason: "operand degree exceeds the module degree".into(),
        })
    );
    let invalid_data = |keys: &mut BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>, stream: &[u8]| {
        assert_eq!(
            keys.read_from(&mut &*stream).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
    };
    invalid_data(&mut plan.alloc_keys(&module, layout).unwrap(), &on_raise_stream);

    // Each rotation key under the Galois element of the next: its own stream opens with it, past its entry's.
    let elements: Vec<i64> = layout.rotation_keys.keys().copied().collect();
    let other = |i: usize| elements[(i + 1) % elements.len()];
    let unread = plan.alloc_keys(&module, layout).unwrap();
    let mut read = plan.alloc_keys(&module, layout).unwrap();
    let mut key_start = 16;
    for (i, element) in elements.iter().enumerate() {
        let mut misfiled = stream.clone();
        misfiled[key_start..][..8].copy_from_slice(&other(i).to_le_bytes());
        invalid_data(&mut read, &misfiled);
        assert!(
            read.rotation_keys[element] == unread.rotation_keys[element],
            "a refused key was read"
        );
        let mut key = Vec::new();
        keys.rotation_keys[element].write_to(&mut key).unwrap();
        key_start += 8 + key.len();
    }

    for (i, &element) in elements.iter().enumerate() {
        let misfiled = keys.rotation_keys[&other(i)].clone();
        let own = keys.rotation_keys.insert(element, misfiled).unwrap();
        let mut written = Vec::new();
        assert_eq!(
            keys.write_to(&mut written).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert!(written.is_empty(), "a refused set was written");
        keys.rotation_keys.insert(element, own);
    }

    // A set without its optional keys: no preset is without the encapsulation.
    keys.encapsulation_keys = None;
    let mut bare_stream = Vec::new();
    keys.write_to(&mut bare_stream).unwrap();
    let mut bare = plan.alloc_keys(&module, layout).unwrap();
    invalid_data(&mut bare, &bare_stream);
    bare.encapsulation_keys = None;
    invalid_data(&mut bare, &stream);
    let mut left = bare_stream.as_slice();
    bare.read_from(&mut left).unwrap();
    assert!(left.is_empty(), "bytes left in the stream");
    assert_same_keys("without the encapsulation", &bare, &keys);
}

/// Asserts that `read` holds the keys of `written`.
fn assert_same_keys<D: HostDataRef, W: ZnxWord>(
    label: &str,
    read: &BootstrappingKeySet<D, W>,
    written: &BootstrappingKeySet<D, W>,
) {
    assert_eq!(read.log_secret_gap(), written.log_secret_gap());
    assert!(read.rotation_keys == written.rotation_keys, "{label}: rotation keys");
    assert!(read.tensor_key == written.tensor_key, "{label}: tensor key");
    assert!(read.ci_tensor_key == written.ci_tensor_key, "{label}: CI tensor key");
    assert!(
        read.encapsulation_keys == written.encapsulation_keys,
        "{label}: encapsulation keys"
    );
    assert!(
        read.first_factor_keys == written.first_factor_keys,
        "{label}: first-factor keys"
    );
    assert!(read.conversion_keys == written.conversion_keys, "{label}: conversion keys");
}

/// `layout` without its last rotation key, and with the keyless identity added.
fn other_rotation_keys(layout: &BootstrappingKeysLayout) -> [BootstrappingKeysLayout; 2] {
    let mut missing = layout.clone();
    missing.rotation_keys.pop_last();
    let mut identity = layout.clone();
    identity
        .rotation_keys
        .insert(1, *layout.rotation_keys.values().next().unwrap());
    [missing, identity]
}

/// Asserts that key generation refused a layout of other rotation keys before drawing from its sources, given
/// as left by the refused call and freshly made.
fn assert_refused_rotation_keys(err: &anyhow::Error, [xs, xa, xe]: [Source; 3], fresh: (Source, Source, Source)) {
    assert!(
        err.to_string()
            .starts_with("bootstrapping key layout has rotation keys of Galois elements"),
        "{err}"
    );
    let (mut fresh_xs, mut fresh_xa, mut fresh_xe) = fresh;
    let (mut xs, mut xa, mut xe) = (xs, xa, xe);
    assert_eq!(
        [xs.new_public_seed(), xa.new_public_seed(), xe.new_public_seed()],
        [
            fresh_xs.new_public_seed(),
            fresh_xa.new_public_seed(),
            fresh_xe.new_public_seed()
        ],
        "a refused generation drew from its sources"
    );
}

/// The Galois elements and first-factor diagonal Galois elements the matrices of a compiled context switch
/// with: the homomorphic DFTs, the bypass, the folded factors, and conjugation with EvalMod on
/// the standard ring.
fn compiled_key_rotations<BE: Backend, F>(
    context: &BootstrappingContextPrepared<BE, F>,
    cyclotomic_order: i64,
) -> (Vec<i64>, Vec<i64>) {
    let mut elements: std::collections::BTreeSet<i64> = context
        .coeffs_to_slots()
        .galois_elements(cyclotomic_order)
        .into_iter()
        .collect();
    if let Some(bypass) = context.coeffs_to_slots_bypass() {
        elements.extend(bypass.galois_elements(cyclotomic_order));
    }
    elements.extend(context.slots_to_coeffs().galois_elements(cyclotomic_order));
    if let Some([even, odd]) = context.eval_mod_ci().and_then(|ci| ci.pre().folded()) {
        elements.extend(even.galois_elements(cyclotomic_order));
        elements.extend(odd.galois_elements(cyclotomic_order));
    }
    if context.eval_mod_ring() == EvalModRing::Standard {
        elements.insert(-1);
    }
    let mut first_factor: Vec<i64> = context
        .coeffs_to_slots_first_factor()
        .map(|factor| factor.groups().map(|group| group[0].galois).collect())
        .unwrap_or_default();
    first_factor.sort_unstable();
    (elements.into_iter().collect(), first_factor)
}

/// The Galois elements of the rotation keys, the rotations of the first-factor keys,
/// and which encapsulation and conversion keys a key set holds.
fn key_set_shape<D: Data, W: ZnxWord>(
    keys: &crate::layouts::BootstrappingKeySet<D, W>,
) -> (Vec<i64>, Vec<i64>, Option<bool>, bool) {
    let sorted = |mut v: Vec<i64>| {
        v.sort_unstable();
        v
    };
    (
        sorted(keys.rotation_keys.keys().copied().collect()),
        sorted(keys.first_factor_keys.keys().copied().collect()),
        keys.encapsulation_keys.as_ref().map(|keys| keys.sparse_to_dense.is_some()),
        keys.conversion_keys.is_some(),
    )
}

/// The bootstrap with EvalMod on the conjugate-invariant ring refuses, before any
/// work: conversion keys narrower than its widths, a context compiled without
/// conversions, a module of another degree than `2N`, and keys without the
/// dense-to-sparse key of an encapsulated recipe; its key generation leaves its arena
/// wiped and refuses a module of another degree than twice the secret's before any draw. On the
/// insecure `N = 2^11` preset with EvalMod on the CI ring. Key generation on either ring refuses
/// every input it rejects on its full query, which it leaves untouched.
pub fn ci_bootstrap_refuses_invalid_inputs<BE>()
where
    BE: TestContextBackend,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE>
        + TestContextModule<BE>
        + CKKSEncodingOps<BE, f64>
        + CKKSBootstrappingOps<BE>
        + CKKSDFTOps<BE>
        + CKKSEvalModOps<BE>
        + CKKSDFTMatrixOps<BE, f64>
        + GLWECIKeyEncryptSk<BE>
        + GLWECIKeyPreparedFactory<BE>,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingOps<BE, f64, ConjugateInvariant>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    let standard = crate::presets::bootstrapping::insecure_n11_d35_k180_p20_s2c().unwrap();
    let ring = EvalModRing::ConjugateInvariant {
        pre: CIConversion::Product { log_delta: 46 },
        post: CIConversion::Product { log_delta: 38 },
    };
    let preset = standard.with_eval_mod_ring(ring).unwrap();
    let n = preset.n() as u64;
    let module = Module::<BE>::new(2 * n);
    let sk_layout = preset.bootstrap_layout().glwe_layout;
    let mut sk_raw = module.glwe_secret_alloc_from_infos(&sk_layout);
    module.glwe_secret_fill_ternary_hw(&mut sk_raw, preset.dense_secret_hamming_weight(), &mut module.source([0; 32]));
    let context = compile_preset_context(&module, &preset);
    let compiled = {
        let bytes = bootstrap_setup_tmp_bytes(&module, &standard.bootstrap_layout(), standard.plan(), standard.keys_layout());
        with_scratch::<BE, _>(bytes, |s| {
            BootstrappingContextPrepared::<BE, f64>::compile(&module, preset.base2k().into(), standard.plan(), s)
        })
        .unwrap()
    };
    // Key generation leaves nothing of its secrets, nor of the encryptions, in its arena.
    poulpy_core::test_suite::assert_wipes_scratch::<BE>(preset.keys_layout().generate_tmp_bytes(&module), |scratch| {
        let (mut source_xs, mut source_xa, mut source_xe) =
            (module.source([7; 32]), module.source([1; 32]), module.source([2; 32]));
        context
            .generate_keys(
                &module,
                &sk_raw,
                preset.keys_layout(),
                &mut source_xs,
                &mut source_xe,
                &mut source_xa,
                scratch,
            )
            .unwrap();
    });
    // Key generation refuses on its full query, which it leaves untouched, before any draw.
    let keygen_bytes = preset.keys_layout().generate_tmp_bytes(&module);
    let refuse = |plan: &BootstrappingPlan,
                  module: &Module<BE>,
                  sk: &BackendGLWESecret<BE>,
                  layout: &BootstrappingKeysLayout,
                  bytes: usize|
     -> anyhow::Error {
        let (mut source_xs, mut source_xa, mut source_xe) =
            (module.source([7; 32]), module.source([1; 32]), module.source([2; 32]));
        let err = refused_before_scratch::<BE, _, _>(bytes, |s| {
            plan.generate_keys(module, sk, layout, &mut source_xs, &mut source_xe, &mut source_xa, s)
        });
        assert_eq!(
            [
                source_xs.new_public_seed(),
                source_xa.new_public_seed(),
                source_xe.new_public_seed()
            ],
            [
                module.source([7; 32]).new_public_seed(),
                module.source([1; 32]).new_public_seed(),
                module.source([2; 32]).new_public_seed()
            ],
            "a refused generation drew from its sources"
        );
        err
    };
    let assert_operand = |err: &anyhow::Error, want: &str| {
        assert!(
            matches!(
                err.downcast_ref::<CKKSCompositionError>(),
                Some(CKKSCompositionError::InvalidOperand { op: "generate_keys", reason }) if reason == want
            ),
            "{err}"
        );
    };
    for module_degree in [n, 4 * n] {
        let err = refuse(
            preset.plan(),
            &Module::<BE>::new(module_degree),
            &sk_raw,
            preset.keys_layout(),
            keygen_bytes,
        );
        assert_operand(
            &err,
            "EvalMod on the CI ring takes a module of twice the degree of the dense secret",
        );
    }
    let mut no_conversion = preset.keys_layout().clone();
    no_conversion.conversion_keys = None;
    let err = refuse(preset.plan(), &module, &sk_raw, &no_conversion, keygen_bytes);
    assert_operand(
        &err,
        "EvalMod on the CI ring takes conversion key layouts and a fixed-weight ternary dense secret",
    );
    let err = refuse(preset.plan(), &module, &sk_raw, preset.keys_layout(), keygen_bytes - 1);
    assert_eq!(err.to_string(), "generate_keys: scratch below its query");

    // A standard plan refuses a layout with conversion keys, keys other than its recipe's, a secret above the module's
    // degree or of a degree its transforms do not fill, and a short arena, before any draw, and an unset secret
    // before the first key's write.
    let standard_module = Module::<BE>::new(n);
    let standard_layout = standard.keys_layout();
    let standard_bytes = standard_layout.generate_tmp_bytes(&standard_module);
    let mut with_conversion = standard_layout.clone();
    with_conversion.conversion_keys = preset.keys_layout().conversion_keys;
    let err = refuse(standard.plan(), &standard_module, &sk_raw, &with_conversion, standard_bytes);
    assert_operand(
        &err,
        "conversion key layouts serve EvalMod on the conjugate-invariant ring only",
    );
    let encapsulation = standard_layout.encapsulation.expect("an encapsulated recipe");
    let mut no_encapsulation = standard_layout.clone();
    no_encapsulation.encapsulation = None;
    let mut first_factor = standard_layout.clone();
    first_factor.first_factor_key = Some(encapsulation.dense_to_sparse);
    let mut no_return = standard_layout.clone();
    no_return.encapsulation = Some(EncapsulationKeysLayout {
        sparse_to_dense: None,
        ..encapsulation
    });
    for (layout, want) in [
        (
            &no_encapsulation,
            "bootstrapping key layout encapsulation does not match the compiled recipe (expected true, got false)",
        ),
        (
            &first_factor,
            "bootstrapping key layout has a first-factor key layout, the compiled recipe has 0 first-factor keys",
        ),
        (
            &no_return,
            "bootstrapping key layout lacks a sparse-to-dense key, which the recipe uses only without the first factor on the raise",
        ),
    ] {
        let err = refuse(standard.plan(), &standard_module, &sk_raw, layout, standard_bytes);
        assert_eq!(err.to_string(), want);
    }
    let err = refuse(
        standard.plan(),
        &standard_module,
        &sk_raw,
        standard_layout,
        standard_bytes - 1,
    );
    assert_eq!(err.to_string(), "generate_keys: scratch below its query");
    let secret = |n: u64| {
        module.glwe_secret_alloc_from_infos(&GLWESecretLayout {
            n: (n as usize).into(),
            rank: sk_layout.rank,
        })
    };
    let err = refuse(
        standard.plan(),
        &standard_module,
        &secret(2 * n),
        standard_layout,
        standard_bytes,
    );
    assert_eq!(
        err.downcast_ref::<crate::CKKSError>().and_then(crate::CKKSError::composition),
        Some(&CKKSCompositionError::InvalidOperand {
            op: "generate_keys",
            reason: "operand degree exceeds the module degree".into(),
        })
    );
    let err = refuse(
        standard.plan(),
        &standard_module,
        &secret(n / 2),
        standard_layout,
        standard_bytes,
    );
    assert_eq!(
        err.downcast_ref::<CKKSCompositionError>(),
        Some(&CKKSCompositionError::InvalidPlan {
            plan: "BootstrappingPlan",
            reason: "the transforms must fill the slots of the subring of the gap".into(),
        })
    );
    let unset = secret(n);
    let (mut source_xs, mut source_xa, mut source_xe) = (
        standard_module.source([7; 32]),
        standard_module.source([1; 32]),
        standard_module.source([2; 32]),
    );
    assert_refuses_before_scratch::<BE>(
        standard_bytes,
        "glwe secret distribution is NONE (have you prepared the key?)",
        |s| {
            let _ = standard.plan().generate_keys(
                &standard_module,
                &unset,
                standard_layout,
                &mut source_xs,
                &mut source_xe,
                &mut source_xa,
                s,
            );
        },
    );
    let keys_for = |layout: &BootstrappingKeysLayout| {
        prepare_keys_ci(&module, &generate_ci_keys(&module, &context, &sk_raw, layout), layout)
    };
    let keys = keys_for(preset.keys_layout());
    // A trace key, then an embed key, one digit narrower than the bootstrap needs.
    let narrow_keys: Vec<_> = (0..2)
        .map(|which| {
            let mut narrow = preset.keys_layout().clone();
            let (trace, embed) = narrow.conversion_keys.as_mut().unwrap();
            let key = if which == 0 { trace } else { embed };
            key.dnum = (key.dnum.as_usize() - 1).into();
            keys_for(&narrow)
        })
        .collect();
    let mut no_dense_to_sparse = keys_for(preset.keys_layout());
    no_dense_to_sparse.encapsulation_keys = None;
    let mut no_tensor_key = keys_for(preset.keys_layout());
    no_tensor_key.ci_tensor_key = None;

    let mut input = module.ckks_ciphertext_alloc_from_glwe_infos(&preset.input_layout());
    input.set_meta(preset.input_layout().meta());
    let mut output = module.ckks_ciphertext_alloc_from_glwe_infos(&preset.bootstrap_layout());
    // The bootstrap runs on exactly its query, and refuses an arena one byte short.
    let bytes = module.ckks_bootstrap_tmp_bytes(
        &preset.bootstrap_layout(),
        &preset.input_layout(),
        &context,
        preset.keys_layout(),
    );
    let mut bootstrap_on = |module: &Module<BE>,
                            context: &BootstrappingContextPrepared<BE, f64>,
                            keys: &crate::layouts::BootstrappingKeysPrepared<BE::OwnedBuf, BE>,
                            bytes: usize| {
        output.set_k(preset.bootstrap_k().into());
        let before = output.to_host_owned::<BE>();
        let result = with_scratch::<BE, _>(bytes, |s| module.ckks_bootstrap(&mut output, &input, context, keys, s));
        // A refusal leaves the output as it was.
        if result.is_err() {
            let after = output.to_host_owned::<BE>();
            assert!(
                (after.meta(), after.k(), after.data()) == (before.meta(), before.k(), before.data()),
                "a refusal wrote the output"
            );
        }
        result
    };
    let err = bootstrap_on(&module, &context, &keys, bytes - 1).unwrap_err();
    assert!(matches!(err, crate::CKKSError::Internal(_)), "short arena: {err}");
    let mut bootstrap = |module: &Module<BE>,
                         context: &BootstrappingContextPrepared<BE, f64>,
                         keys: &crate::layouts::BootstrappingKeysPrepared<BE::OwnedBuf, BE>| {
        bootstrap_on(module, context, keys, bytes)
    };
    bootstrap(&module, &context, &keys).unwrap();
    for (err, cause) in [
        (bootstrap(&module, &context, &narrow_keys[0]), "narrow trace key"),
        (bootstrap(&module, &context, &narrow_keys[1]), "narrow embed key"),
        (bootstrap(&module, &compiled, &keys), "context of compile"),
        (bootstrap(&module, &context, &no_dense_to_sparse), "encapsulation"),
        (
            bootstrap(&module, &context, &no_tensor_key),
            "no tensor key of the plan's ring",
        ),
    ] {
        let err = err.unwrap_err();
        assert!(
            matches!(
                err.composition(),
                Some(CKKSCompositionError::InvalidOperand {
                    op: "ckks_bootstrap",
                    ..
                })
            ),
            "{cause}: {err}"
        );
    }
    for module_degree in [n, 4 * n] {
        let err = bootstrap(&Module::<BE>::new(module_degree), &context, &keys).unwrap_err();
        assert_ckks_error(
            &format!("module of degree {module_degree}"),
            &err,
            CKKSCompositionError::InvalidOperand {
                op: "ckks_bootstrap",
                reason: "takes a module of degree 2N".into(),
            },
        );
    }
    let min = preset.bootstrap_layout_for_output_k(preset.input_k()).unwrap();
    let mut selected = fixture_ciphertext(&module, &min, 31);
    let selected_bytes = module.ckks_bootstrap_tmp_bytes(&min, &input, &context, preset.keys_layout());
    let before = snapshot::<BE, _, Standard>(&selected);
    let err = with_scratch::<BE, _>(selected_bytes - 1, |s| {
        module.ckks_bootstrap(&mut selected, &input, &context, &keys, s)
    })
    .unwrap_err();
    assert!(matches!(err, CKKSError::Internal(_)));
    assert_eq!(snapshot::<BE, _, Standard>(&selected), before);
    with_scratch::<BE, _>(selected_bytes, |s| {
        module.ckks_bootstrap(&mut selected, &input, &context, &keys, s)
    })
    .unwrap();
    assert_eq!(selected.k(), input.k());
    assert_eq!(selected.meta(), input.meta());

    // A caller can still size independent keys at the working width of the same plan.
    let custom = compile_context::<BE, f64>(&module, preset.base2k().into(), preset.plan());
    let narrow = preset.with_output_k(preset.input_k()).unwrap();
    let custom_keys = keys_for(narrow.keys_layout());
    let custom_bytes = module.ckks_bootstrap_tmp_bytes(&min, &input, &custom, narrow.keys_layout());
    selected.set_k(min.k());
    with_scratch::<BE, _>(custom_bytes, |s| {
        module.ckks_bootstrap(&mut selected, &input, &custom, &custom_keys, s)
    })
    .unwrap();
    assert_eq!(selected.k(), input.k());

    for (ctx, k, cause) in [
        (&custom, preset.base2k(), "is narrower than the bits its stages consume"),
        (&context, min.k().as_usize() - 1, "outside the preset range"),
    ] {
        output.set_k(k.into());
        let before = snapshot::<BE, _, Standard>(&output);
        let err = with_scratch::<BE, _>(0, |s| module.ckks_bootstrap(&mut output, &input, ctx, &keys, s)).unwrap_err();
        assert!(
            matches!(
                err.composition(),
                Some(CKKSCompositionError::InvalidOperand { op: "ckks_bootstrap", reason }) if reason.contains(cause)
            ),
            "narrow working width: {err}"
        );
        assert_eq!(snapshot::<BE, _, Standard>(&output), before, "a refusal wrote the output");
    }

    // The step alone refuses before its query, which reads these operands.
    output.set_k(preset.bootstrap_k().into());
    let boot = preset.bootstrap_layout();
    let run = context.run(preset.input_layout().meta());
    let wide = fixture_ciphertext(&module, &boot, 13);
    let (module_n, module_4n) = (Module::<BE>::new(n), Module::<BE>::new(4 * n));
    for wrong in [&module_n, &module_4n] {
        assert_eval_mod_refuses(&mut output, &wide, "takes a module of degree 2N", |res, a, s| {
            wrong.ckks_bootstrap_eval_mod(res, a, &run, &keys, s)
        });
    }
    let mut half = boot;
    half.glwe_layout.n = (n as usize / 2).into();
    let (a_half, mut res_half) = (fixture_ciphertext(&module, &half, 17), fixture_ciphertext(&module, &half, 19));
    let key_degree = {
        let (trace, _) = keys.conversion_keys.as_ref().unwrap();
        let view = GGLWEPreparedToBackendRef::to_backend_ref(trace);
        crate::layouts::validation::validate_gadget_backend_view(
            "trace key",
            &trace.gglwe_layout(),
            &view,
            n as usize,
            a_half.base2k(),
            0,
        )
        .unwrap_err()
        .to_string()
    };
    assert_eval_mod_refuses(&mut res_half, &a_half, &key_degree, |res, a, s| {
        module_n.ckks_bootstrap_eval_mod(res, a, &run, &keys, s)
    });
    assert_eval_mod_refuses(
        &mut output,
        &wide,
        "the keys hold no tensor key of the plan's ring",
        |res, a, s| module.ckks_bootstrap_eval_mod(res, a, &run, &no_tensor_key, s),
    );
    let mut no_conversion_keys = keys_for(preset.keys_layout());
    no_conversion_keys.conversion_keys = None;
    assert_eval_mod_refuses(
        &mut output,
        &wide,
        "the keys hold no conversion keys of the plan's ring",
        |res, a, s| module.ckks_bootstrap_eval_mod(res, a, &run, &no_conversion_keys, s),
    );
    output.set_k((preset.bootstrap_k() - 1).into());
    assert_eval_mod_refuses(&mut output, &wide, "takes an input no wider than its output", |res, a, s| {
        module.ckks_bootstrap_eval_mod(res, a, &run, &keys, s)
    });

    // The step on one arena of its query, in a composition that stamps nothing, gives the whole bootstrap, and refuses
    // conversion keys narrower than the widths it reaches.
    let fixture = fixture_ciphertext(&module, &preset.input_layout(), 5);
    let mut whole = module.ckks_ciphertext_alloc_from_glwe_infos(&boot);
    with_scratch::<BE, _>(bytes, |s| module.ckks_bootstrap(&mut whole, &fixture, &context, &keys, s)).unwrap();
    let mut coeffs = module.ckks_ciphertext_alloc_from_infos(&fixture);
    let mut raised = module.ckks_ciphertext_alloc_from_glwe_infos(&boot);
    let mut stepped = fixture_ciphertext(&module, &boot, 23);
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_double_into(&mut coeffs, &fixture, s)?;
        module.ckks_slots_to_coeffs_assign(&mut coeffs, &run, &keys, s)?;
        module.ckks_mod_raise(&mut raised, &mut coeffs, &run, &keys, s)?;
        module.ckks_coeffs_to_slots_assign(&mut raised, &run, &keys, s)
    })
    .unwrap();
    // The embed key has one digit, so one limb of it goes rather than the digit.
    let narrow_embed_key = {
        let mut narrow = preset.keys_layout().clone();
        let (_, embed) = narrow.conversion_keys.as_mut().unwrap();
        embed.k_digit = (embed.k_digit.as_usize() - preset.base2k()).into();
        keys_for(&narrow)
    };
    for (narrow, cause) in [(&narrow_keys[0], "narrow trace key"), (&narrow_embed_key, "narrow embed key")] {
        let layout = narrow.keys_layout().unwrap();
        let bytes = module.ckks_bootstrap_eval_mod_tmp_bytes(&stepped, &raised, &run, layout);
        let before = snapshot::<BE, _, Standard>(&stepped);
        // The whole bootstrap refuses them before its first step, on an empty arena.
        let err = with_scratch::<BE, _>(0, |s| module.ckks_bootstrap(&mut stepped, &fixture, &context, narrow, s)).unwrap_err();
        assert!(
            matches!(
                err.composition(),
                Some(CKKSCompositionError::InvalidOperand { op: "ckks_bootstrap", reason })
                    if reason.contains("a conversion key covers inputs of")
            ),
            "{cause}: {err}"
        );
        assert_eq!(snapshot::<BE, _, Standard>(&stepped), before, "a refused bootstrap wrote res");
        let err = with_scratch::<BE, _>(bytes, |s| {
            module.ckks_bootstrap_eval_mod(&mut stepped, &raised, &run, narrow, s)
        })
        .unwrap_err();
        assert!(
            matches!(
                err.composition(),
                Some(CKKSCompositionError::InvalidOperand { op: "ckks_bootstrap_eval_mod", reason })
                    if reason.contains("a conversion key covers inputs of")
            ),
            "{cause}: {err}"
        );
        assert_eq!(snapshot::<BE, _, Standard>(&stepped), before, "a refused step wrote res");
    }
    let bytes = module.ckks_bootstrap_eval_mod_tmp_bytes(&stepped, &raised, &run, preset.keys_layout());
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_bootstrap_eval_mod(&mut stepped, &raised, &run, &keys, s)
    })
    .unwrap();
    assert_eq!(snapshot::<BE, _, Standard>(&stepped), snapshot::<BE, _, Standard>(&whole));
}

/// `Module<BE>` capabilities of the hand compositions of the bootstrap steps.
pub trait StepsRunModule<BE: TestContextBackend>:
    PresetRunModule<BE>
    + CKKSDFTMatrixPreparedFactory<BE>
    + GLWECIKeyEncryptSk<BE>
    + GLWECIKeyPreparedFactory<BE>
    + TestContextModule<BE>
    + CKKSEncodingOps<BE, f64>
    + CKKSBootstrappingOps<BE>
    + CKKSDFTOps<BE>
    + CKKSEvalModOps<BE>
    + CKKSDFTMatrixOps<BE, f64>
    + CKKSLinearTransformationOps<BE>
    + CKKSCopyOps<BE>
    + CKKSAddOps<BE>
    + GLWERotate<BE>
{
}

impl<BE: TestContextBackend, M> StepsRunModule<BE> for M where
    M: PresetRunModule<BE>
        + CKKSDFTMatrixPreparedFactory<BE>
        + GLWECIKeyEncryptSk<BE>
        + GLWECIKeyPreparedFactory<BE>
        + TestContextModule<BE>
        + CKKSEncodingOps<BE, f64>
        + CKKSBootstrappingOps<BE>
        + CKKSDFTOps<BE>
        + CKKSEvalModOps<BE>
        + CKKSDFTMatrixOps<BE, f64>
        + CKKSLinearTransformationOps<BE>
        + CKKSCopyOps<BE>
        + CKKSAddOps<BE>
        + GLWERotate<BE>
{
}

/// The schedules `dft` keeps are those of its factors, in order.
fn assert_factor_plans<BE: Backend, Dir, Fmt, D: CKKSDFTFactors<BE, Dir, Fmt>>(dft: &D) {
    let plans: Vec<_> = dft.factors().map(|factor| factor.index()).collect();
    assert_eq!(dft.factor_plans(), plans);
}

/// A preset set up for hand compositions of the steps, each stage on an arena of exactly its query.
struct StepsRun<BE: Backend> {
    preset: BootstrappingPreset,
    module: Module<BE>,
    sk_raw: BackendGLWESecret<BE>,
    sk: BackendGLWESecretPrepared<BE>,
    context: BootstrappingContextPrepared<BE, f64>,
    keys: BootstrappingKeysPrepared<BE::OwnedBuf, BE>,
    client_bytes: usize,
}

impl<BE> StepsRun<BE>
where
    BE: TestContextBackend,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingOps<BE, f64, ConjugateInvariant>,
    Module<BE>: StepsRunModule<BE>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    fn new(preset: BootstrappingPreset) -> Self {
        let module = Module::<BE>::new(preset.n() as u64);
        let (sk_raw, sk) = dense_secret(&module, &preset);
        let (context, keys) = BootstrappingPresetRun::<BE>::compile_with_keys(&module, &module, &preset, &sk_raw, false);
        let client_bytes = bootstrap_setup_tmp_bytes(&module, &preset.bootstrap_layout(), preset.plan(), preset.keys_layout());
        Self {
            preset,
            module,
            sk_raw,
            sk,
            context,
            keys,
            client_bytes,
        }
    }

    /// An encryption at the input layout of the preset of the slots `re + i·im`, labelled `slots`, from a plaintext of
    /// the subring of the gap: the slots repeat every `N/(2g)`.
    fn encrypt(&self, re: &[f64], im: &[f64], slots: SlotsKind) -> CKKSCiphertextOwned<BE> {
        let (module, input) = (&self.module, self.preset.input_layout());
        let distinct = (self.preset.n() / 2) >> self.preset.plan().log_gap();
        let mut pt = module.ckks_plaintext_alloc_from_slots(distinct, input.base2k(), input.k());
        pt.set_meta(GLWEPlaintextMeta { slots, ..input.meta() });
        let mut message = fixture_ciphertext(module, &input, 5);
        with_scratch::<BE, _>(self.client_bytes, |s| {
            module.ckks_encode_slots_host_into(&mut pt, &re[..distinct], &im[..distinct], s)?;
            let (mut xa, mut xe) = (module.source([3; 32]), module.source([4; 32]));
            module.ckks_encrypt_sk(&mut message, &pt, &self.sk, &mut xe, &mut xa, s)
        })
        .unwrap();
        message
    }

    /// The largest query of `dft` over the rotation keys, on ciphertexts of the layout of `ct`.
    fn dft_bytes<Dir, Fmt, D>(&self, ct: &CKKSCiphertextOwned<BE>, dft: &D) -> usize
    where
        D: CKKSDFTFactors<BE, Dir, Fmt>,
    {
        self.preset
            .keys_layout()
            .rotation_key_layouts()
            .map(|atk| self.module.ckks_dft_tmp_bytes(ct, ct, dft, atk))
            .max()
            .unwrap_or(0)
    }

    /// `message` doubled and through SlotsToCoeffs: `2·x` through the split decoding matrix.
    fn to_coeffs(&self, message: &CKKSCiphertextOwned<BE>) -> CKKSCiphertextOwned<BE> {
        let module = &self.module;
        let run = self.context.run(message.meta());
        let mut coeffs = module.ckks_ciphertext_alloc_from_infos(message);
        let bytes = self
            .dft_bytes::<Decode, _, _>(message, &run)
            .max(<Module<BE> as CKKSPow2Ops<BE>>::ckks_double_tmp_bytes(module, message.size()));
        with_scratch::<BE, _>(bytes, |s| {
            module.ckks_double_into(&mut coeffs, message, s)?;
            module.ckks_slots_to_coeffs_assign(&mut coeffs, &run, &self.keys.rotation_keys, s)
        })
        .unwrap();
        coeffs
    }

    /// The real-slot stages above SlotsToCoeffs by hand, on a run of the message of metadata `meta`: the raise of `coeffs`,
    /// CoeffsToSlots, with `mask` in place of its last factor when there is one, and the EvalMod of a bootstrap.
    fn raise_to_eval_mod(
        &self,
        coeffs: &CKKSCiphertextOwned<BE>,
        mask: Option<&CoeffsMaskPrepared<BE>>,
        meta: GLWEPlaintextMeta,
    ) -> CKKSCiphertextOwned<BE> {
        let (module, context, keys) = (&self.module, &self.context, &self.keys);
        let (boot, keys_layout) = (self.preset.bootstrap_layout(), self.preset.keys_layout());
        let run = context.run(meta);
        let mut a = module.ckks_ciphertext_alloc_from_infos(coeffs);
        with_scratch::<BE, _>(
            <Module<BE> as CKKSCopyOps<BE>>::ckks_copy_tmp_bytes(module, &a, coeffs),
            |s| module.ckks_copy(&mut a, coeffs, s),
        )
        .unwrap();
        let mut z = module.ckks_ciphertext_alloc_from_glwe_infos(&boot);
        let mut res = module.ckks_ciphertext_alloc_from_glwe_infos(&boot);
        with_scratch::<BE, _>(module.ckks_mod_raise_tmp_bytes(&z, &a, &run, keys_layout), |s| {
            module.ckks_mod_raise(&mut z, &mut a, &run, keys, s)
        })
        .unwrap();
        match mask {
            Some(mask) => {
                let masked = context.masked(mask).unwrap();
                let bytes = self.dft_bytes(&z, &masked);
                with_scratch::<BE, _>(bytes, |s| {
                    module.ckks_coeffs_to_slots_assign(&mut z, &masked, &keys.rotation_keys, s)
                })
            }
            None => {
                let bytes = self.dft_bytes::<Encode, _, _>(&z, &run);
                with_scratch::<BE, _>(bytes, |s| {
                    module.ckks_coeffs_to_slots_assign(&mut z, &run, &keys.rotation_keys, s)
                })
            }
        }
        .unwrap();
        let bytes = module.ckks_bootstrap_eval_mod_tmp_bytes(&res, &z, &run, keys_layout);
        with_scratch::<BE, _>(bytes, |s| module.ckks_bootstrap_eval_mod(&mut res, &z, &run, keys, s)).unwrap();
        res
    }

    /// `ct` decrypts to the slots `re + i·im` within 14 bits, at the scale of the input.
    fn assert_decrypts(&self, label: &str, ct: &CKKSCiphertextOwned<BE>, re: &[f64], im: &[f64]) {
        let (module, half) = (&self.module, self.preset.n() / 2);
        let (base2k, log_delta) = (
            self.preset.bootstrap_layout().base2k(),
            self.preset.input_layout().log_delta(),
        );
        let mut got = module.ckks_plaintext_alloc_from_slots(half, base2k, (log_delta + 60).into());
        got.set_meta(GLWEPlaintextMeta {
            scale: Scale::Log(ct.log_delta()),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        });
        let (mut got_re, mut got_im) = (vec![0.0; half], vec![0.0; half]);
        assert_canonical_at_k::<BE, Standard>(label, ct);
        with_scratch::<BE, _>(self.client_bytes, |s| {
            module.ckks_decrypt(&mut got, ct, &self.sk, s)?;
            module.ckks_decode_slots_host_into(&got, &mut got_re, &mut got_im, s)
        })
        .unwrap();
        let (got_re, got_im) = (
            precision_stats(&got_re, re, log_delta),
            precision_stats(&got_im, im, log_delta),
        );
        // Measured at 22.8 bits at worst on the toy presets: a margin of about 8 bits.
        assert!(
            got_re.min_log2_prec.min(got_im.min_log2_prec) >= 14.0,
            "{label}: {:.2} and {:.2} bits",
            got_re.min_log2_prec,
            got_im.min_log2_prec
        );
    }
}

/// The steps by hand, on real slots, give the digits, layout and metadata of [`CKKSBootstrappingOps::ckks_bootstrap`],
/// each on an arena of exactly its query, and [`BootstrappingContextPrepared::masked`] zeroes the coefficients a mask
/// leaves out, read from either half of the raise's input.
pub fn test_ckks_coeffs_mask<BE>()
where
    BE: TestContextBackend,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingOps<BE, f64, ConjugateInvariant>,
    Module<BE>: StepsRunModule<BE>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    let run = StepsRun::<BE>::new(crate::presets::bootstrapping::insecure_n11_d35_k180_p20_s2c().unwrap());
    let (module, context, keys) = (&run.module, &run.context, &run.keys);
    let n = run.preset.n();
    let half = n / 2;
    let boot = run.preset.bootstrap_layout();
    let keys_layout = run.preset.keys_layout();

    let (want, zeros) = (test_vector_1::<f64>(half).0, vec![0.0; half]);
    let message = run.encrypt(&want, &zeros, SlotsKind::Real);
    let mut whole = module.ckks_ciphertext_alloc_from_glwe_infos(&boot);
    let bytes = module.ckks_bootstrap_tmp_bytes(&boot, &message, context, keys_layout);
    with_scratch::<BE, _>(bytes, |s| module.ckks_bootstrap(&mut whole, &message, context, keys, s)).unwrap();

    let coeffs = run.to_coeffs(&message);
    let staged = run.raise_to_eval_mod(&coeffs, None, message.meta());
    assert_eq!(snapshot::<BE, _, Standard>(&staged), snapshot::<BE, _, Standard>(&whole));

    // Slot `j` holds coefficient `bitrev(j)` of SlotsToCoeffs.
    let keep: Vec<bool> = (0..n).map(|j| j < half && j % 5 != 2).collect();
    let bytes = context.coeffs_mask_tmp_bytes(module).unwrap();
    let mask = with_scratch::<BE, _>(bytes, |s| context.coeffs_mask(module, &keep, s)).unwrap();
    assert_factor_plans::<BE, Encode, _, _>(&context.masked(&mask).unwrap());
    let bitrev = |j: usize| j.reverse_bits() >> (usize::BITS - half.trailing_zeros());
    let masked: Vec<f64> = (0..half).map(|j| if keep[bitrev(j)] { want[j] } else { 0.0 }).collect();
    let got = run.raise_to_eval_mod(&coeffs, Some(&mask), message.meta());
    run.assert_decrypts("masked", &got, &masked, &zeros);

    // The same coefficients one half up, read through the mask.
    let up: Vec<bool> = (0..n).map(|j| keep[(j + half) % n]).collect();
    let mask = with_scratch::<BE, _>(bytes, |s| context.coeffs_mask(module, &up, s)).unwrap();
    let mut rotated = module.ckks_ciphertext_alloc_from_infos(&coeffs);
    let rotate_bytes =
        <Module<BE> as CKKSCopyOps<BE>>::ckks_copy_tmp_bytes(module, &coeffs, &coeffs).max(module.glwe_rotate_tmp_bytes());
    with_scratch::<BE, _>(rotate_bytes, |s| {
        module.ckks_copy(&mut rotated, &coeffs, s)?;
        module.glwe_rotate_assign(half as i64, &mut rotated, s);
        Ok::<_, anyhow::Error>(())
    })
    .unwrap();
    let got = run.raise_to_eval_mod(&rotated, Some(&mask), message.meta());
    run.assert_decrypts("masked, one half up", &got, &masked, &zeros);
}

/// [`CKKSBootstrappingOps::ckks_bootstrap_eval_mod`] on a context whose EvalMod is the complex exponential, at a
/// message ratio of 1 bit, leaves `exp(iπ·m)` of a real message in complex slots, and
/// [`CKKSBootstrappingOps::ckks_bootstrap`] refuses that context before any write.
pub fn test_ckks_bootstrap_eval_mod_exponential<BE>()
where
    BE: TestContextBackend,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingOps<BE, f64, ConjugateInvariant>,
    Module<BE>: StepsRunModule<BE>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    let toy = crate::presets::bootstrapping::insecure_n11_d35_k180_p20_s2c().unwrap();
    let interval = toy.plan().eval_mod().f_mod_interval;
    let scales = PresetScales {
        log_msg_ratio: 1,
        ..toy.scales()
    };
    let unit_circle = toy
        .with_scales(scales)
        .unwrap()
        .with_eval_mod_exponential(interval, 31, 3)
        .unwrap();
    let run = StepsRun::<BE>::new(unit_circle);
    let (module, boot) = (&run.module, run.preset.bootstrap_layout());
    let half = run.preset.n() / 2;
    let (want, zeros) = (test_vector_1::<f64>(half).0, vec![0.0; half]);
    let message = run.encrypt(&want, &zeros, SlotsKind::Real);

    let mut whole = fixture_ciphertext::<BE, Standard>(module, &boot, 67);
    let before = snapshot::<BE, _, Standard>(&whole);
    let err = with_scratch::<BE, _>(0, |s| module.ckks_bootstrap(&mut whole, &message, &run.context, &run.keys, s)).unwrap_err();
    assert_ckks_error(
        "an exponential context does not refresh a message",
        &err,
        CKKSCompositionError::InvalidOperand {
            op: "ckks_bootstrap",
            reason: "requires an identity bootstrapping context".into(),
        },
    );
    assert_eq!(snapshot::<BE, _, Standard>(&whole), before, "a refused bootstrap wrote res");

    let got = run.raise_to_eval_mod(&run.to_coeffs(&message), None, message.meta());
    assert_eq!(got.k(), run.preset.output_layout().k());
    assert_eq!(
        got.meta().slots,
        SlotsKind::Complex,
        "a real message leaves the unit circle complex"
    );
    let cos: Vec<f64> = want.iter().map(|m| (std::f64::consts::PI * m).cos()).collect();
    let sin: Vec<f64> = want.iter().map(|m| (std::f64::consts::PI * m).sin()).collect();
    run.assert_decrypts("on the unit circle", &got, &cos, &sin);
}

/// The toy preset of [`insecure_n11_d35_k180_p20_s2c`](crate::presets::bootstrapping::insecure_n11_d35_k180_p20_s2c) on
/// plaintexts of gap 2.
fn toy_subring_preset() -> BootstrappingPreset {
    crate::presets::bootstrapping::insecure_n11_d35_k180_p20_s2c()
        .unwrap()
        .with_log_gap(1, &[(3, 1), (3, 32), (3, 4)], &[(2, 2), (3, 16), (4, 128)])
        .unwrap()
}

/// The last SlotsToCoeffs factor with one kernel per coset finishes SlotsToCoeffs and multiplies each coset of the
/// coefficients by its kernel, in the level of that factor, on the full ring and in a subring.
pub fn test_merged_s2c_factor<BE>()
where
    BE: TestContextBackend,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingOps<BE, f64, ConjugateInvariant>,
    Module<BE>: StepsRunModule<BE>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    merged_factor_on::<BE>(crate::presets::bootstrapping::insecure_n11_d35_k180_p20_s2c().unwrap());
    merged_factor_on::<BE>(toy_subring_preset());
}

fn merged_factor_on<BE>(preset: BootstrappingPreset)
where
    BE: TestContextBackend,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingOps<BE, f64, ConjugateInvariant>,
    Module<BE>: StepsRunModule<BE>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    let run = StepsRun::<BE>::new(preset);
    let (module, context, keys) = (&run.module, &run.context, &run.keys);
    let n = run.preset.n();
    let half = n / 2;
    let gap = 1usize << run.preset.plan().log_gap();
    let slots = half / gap;

    let values = test_vector_1::<f64>(slots).0;
    let (want, zeros): (Vec<f64>, _) = ((0..half).map(|j| values[j % slots]).collect(), vec![0.0; half]);
    let x = run.encrypt(&want, &zeros, SlotsKind::Real);

    // Coefficient `bitrev(j)` is slot `j`, and the coset of a coefficient picks its kernel.
    let cosets = context.merged_s2c_cosets();
    let mut source = module.source([11; 32]);
    let kernels: Vec<Vec<f64>> = (0..cosets)
        .map(|_| {
            let mut kernel = vec![0.0; n];
            for _ in 0..4 {
                let e = source.next_u64n((n / gap) as u64, (n / gap) as u64 - 1) as usize;
                kernel[gap * e] = source.next_f64(-0.25, 0.25);
            }
            kernel
        })
        .collect();
    let bitrev = |j: usize| j.reverse_bits() >> (usize::BITS - slots.trailing_zeros());
    let mut product = vec![0.0; n];
    for (j, &value) in values.iter().enumerate() {
        let (k, idx) = (bitrev(j), gap * bitrev(j));
        for (e, &w) in kernels[k % cosets].iter().enumerate().filter(|&(_, &w)| w != 0.0) {
            let (d, sign) = if idx + e < n { (idx + e, 1.0) } else { (idx + e - n, -1.0) };
            product[d] += sign * w * value;
        }
    }

    let log_delta_w = run.preset.plan().slots_to_coeffs.coeffs_meta.log_delta();
    let bytes = context.merged_s2c_factor_tmp_bytes(module, log_delta_w).unwrap();
    let merged = with_scratch::<BE, _>(bytes, |s| context.merged_s2c_factor(module, &kernels, log_delta_w, s)).unwrap();

    // SlotsToCoeffs up to its last factor, `2·x` through the split decoding matrix, then the merged factor.
    let plan = merged.factor().index();
    let head = context.slots_to_coeffs().head();
    assert_factor_plans::<BE, Decode, _, _>(&head);
    let bytes = run
        .dft_bytes::<Decode, Split, _>(&x, context.slots_to_coeffs())
        .max(<Module<BE> as CKKSPow2Ops<BE>>::ckks_double_tmp_bytes(module, x.size()))
        + module.glwe_linear_transformation_baby_steps_bytes_of(&plan, &x);
    let mut running = module.ckks_ciphertext_alloc_from_infos(&x);
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_double_into(&mut running, &x, s)?;
        module.ckks_slots_to_coeffs_assign(&mut running, &head, &keys.rotation_keys, s)?;
        let (mut babies, mut s) = s
            .borrow()
            .take_glwe_linear_transformation_baby_steps_scratch(module, &plan, &running);
        module.ckks_linear_transformation_baby_steps_prepare(&mut babies, &running, &keys.rotation_keys, &mut s)?;
        module.ckks_linear_transformation_eval_assign(&mut running, &babies, merged.factor(), &keys.rotation_keys, &mut s)
    })
    .unwrap();

    let mut got = module.ckks_plaintext_alloc_from_infos(&running);
    got.set_meta(running.meta());
    let mut coeffs = vec![0.0; n];
    assert_canonical_at_k::<BE, Standard>("merged factor", &running);
    with_scratch::<BE, _>(run.client_bytes, |s| {
        module.ckks_decrypt(&mut got, &running, &run.sk, s)?;
        module.ckks_decode_coeffs_host_into(&got, &mut coeffs, s)
    })
    .unwrap();
    let err = coeffs.iter().zip(&product).fold(0.0f64, |e, (g, w)| e.max((g - w).abs()));
    assert!(err < (-10.0f64).exp2(), "merged factor against the coset product: {err:e}");
}

/// The steps of a context of gap 2: slots that repeat every `N/4`, through SlotsToCoeffs and the raise, come back through
/// a mask, and what a layer leaves off the subring goes with the raise; the whole bootstrap of the context on real and
/// on complex slots. Keys of a subring need a bound at its degree.
pub fn test_ckks_coeffs_mask_subring<BE>()
where
    BE: TestContextBackend,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingOps<BE, f64, ConjugateInvariant>,
    Module<BE>: StepsRunModule<BE>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    let run = StepsRun::<BE>::new(toy_subring_preset());
    let (module, context, keys) = (&run.module, &run.context, &run.keys);
    let n = run.preset.n();
    let (half, slots) = (n / 2, n / 4);
    let boot = run.preset.bootstrap_layout();
    let keys_layout = run.preset.keys_layout();

    let values = test_vector_1::<f64>(slots).0;
    let (want, zeros): (Vec<f64>, _) = ((0..half).map(|j| values[j % slots]).collect(), vec![0.0; half]);
    let message = run.encrypt(&want, &zeros, SlotsKind::Real);

    // The same coefficients one up land on the odd indexes.
    let mut coeffs = run.to_coeffs(&message);
    let mut off_subring = module.ckks_ciphertext_alloc_from_infos(&coeffs);
    let garbage_bytes = <Module<BE> as CKKSCopyOps<BE>>::ckks_copy_tmp_bytes(module, &coeffs, &coeffs)
        .max(module.glwe_rotate_tmp_bytes())
        .max(<Module<BE> as CKKSAddOps<BE>>::ckks_add_tmp_bytes(module, coeffs.size()));
    with_scratch::<BE, _>(garbage_bytes, |s| {
        module.ckks_copy(&mut off_subring, &coeffs, s)?;
        module.glwe_rotate_assign(1, &mut off_subring, s);
        module.ckks_add_assign(&mut coeffs, &off_subring, s)
    })
    .unwrap();

    // Slot `s` holds coefficient `2·bitrev(s)` of SlotsToCoeffs, and the slots repeat every `N/4`.
    let keep: Vec<bool> = (0..n).map(|j| j < half && j.is_multiple_of(2) && j % 10 != 4).collect();
    let bytes = context.coeffs_mask_tmp_bytes(module).unwrap();
    let mask = with_scratch::<BE, _>(bytes, |s| context.coeffs_mask(module, &keep, s)).unwrap();
    let bitrev = |s: usize| s.reverse_bits() >> (usize::BITS - slots.trailing_zeros());
    let masked: Vec<f64> = (0..half)
        .map(|j| if keep[2 * bitrev(j % slots)] { want[j] } else { 0.0 })
        .collect();
    assert!(masked.iter().zip(&want).any(|(m, w)| m != w), "the mask drops a coefficient");
    let got = run.raise_to_eval_mod(&coeffs, Some(&mask), message.meta());
    run.assert_decrypts("masked in a subring", &got, &masked, &zeros);

    // The same coefficients one half up, read through the mask.
    let up: Vec<bool> = (0..n).map(|j| keep[(j + half) % n]).collect();
    let mask = with_scratch::<BE, _>(bytes, |s| context.coeffs_mask(module, &up, s)).unwrap();
    let mut rotated = module.ckks_ciphertext_alloc_from_infos(&coeffs);
    with_scratch::<BE, _>(garbage_bytes, |s| {
        module.ckks_copy(&mut rotated, &coeffs, s)?;
        module.glwe_rotate_assign(half as i64, &mut rotated, s);
        Ok::<_, anyhow::Error>(())
    })
    .unwrap();
    let got = run.raise_to_eval_mod(&rotated, Some(&mask), message.meta());
    run.assert_decrypts("masked in a subring, one half up", &got, &masked, &zeros);

    // Key generation leaves nothing of the secret of the subring in its arena: every byte is wiped or was never carved.
    let mut scratch = poisoned_scratch::<BE>(keys_layout.generate_tmp_bytes(module));
    let (mut xs, mut xe, mut xa) = (module.source([7; 32]), module.source([1; 32]), module.source([2; 32]));
    run.preset
        .plan()
        .generate_keys(
            module,
            &run.sk_raw,
            keys_layout,
            &mut xs,
            &mut xe,
            &mut xa,
            &mut scratch.arena(),
        )
        .unwrap();
    assert!(
        BE::to_host_bytes(&scratch.data).iter().all(|&byte| byte == 0 || byte == 0xA5),
        "key generation left data in its scratch"
    );

    let imag = test_vector_1::<f64>(slots).1;
    let imag: Vec<f64> = (0..half).map(|j| imag[j % slots]).collect();
    for (kind, want_im) in [(SlotsKind::Real, &zeros), (SlotsKind::Complex, &imag)] {
        let message = run.encrypt(&want, want_im, kind);
        let mut whole = module.ckks_ciphertext_alloc_from_glwe_infos(&boot);
        let bytes = module.ckks_bootstrap_tmp_bytes(&boot, &message, context, keys_layout);
        let label = format!("bootstrap in a subring, {kind:?} slots");
        let widths = run.preset.plan().key_widths(
            run.preset.log_n(),
            whole.k().as_usize(),
            message.k().as_usize(),
            message.log_delta(),
        );
        let logged = LoggedBootstrappingKeys::new::<BE>(keys);
        with_scratch::<BE, _>(bytes, |s| module.ckks_bootstrap(&mut whole, &message, context, &logged, s)).unwrap();
        logged.assert_lookups_at(&widths, &label);
        run.assert_decrypts(&label, &whole, &want, want_im);
    }
}

/// Pins a setup refusal: [`CKKSCompositionError::InvalidOperand`] of `op` for `reason`.
pub(crate) fn assert_refused<T>(label: &str, result: anyhow::Result<T>, op: &str, reason: &str) {
    let err = result.err().unwrap_or_else(|| panic!("{label}: not refused"));
    assert!(
        matches!(err.downcast_ref::<CKKSCompositionError>(),
            Some(CKKSCompositionError::InvalidOperand { op: got, reason: why }) if *got == op && why.contains(reason)),
        "{label}: unexpected error: {err}"
    );
}

/// Pins a refusal of a gap the plan does not fit: [`CKKSCompositionError::InvalidPlan`] for `reason`.
fn assert_refused_gap<T>(label: &str, result: anyhow::Result<T>, reason: &str) {
    let err = result.err().unwrap_or_else(|| panic!("{label}: not refused"));
    assert!(
        matches!(err.downcast_ref::<CKKSCompositionError>(),
            Some(CKKSCompositionError::InvalidPlan { plan: "BootstrappingPlan", reason: why }) if why.contains(reason)),
        "{label}: unexpected error: {err}"
    );
}

/// A raise of the plan `plan` carrying the first factor of `prepared`, whatever `plan` says of it.
struct RaiseWithFactor<'a, BE: Backend> {
    plan: ModRaisePlan,
    prepared: &'a ModRaisePrepared<BE>,
}

impl<BE: Backend> CKKSModRaiseInfos<BE> for RaiseWithFactor<'_, BE> {
    fn mod_raise_plan(&self) -> &ModRaisePlan {
        &self.plan
    }

    fn first_factor(&self) -> Option<&crate::layouts::ModRaiseFirstFactor<CKKSRightOperandPrepared<BE>>> {
        self.prepared.first_factor()
    }
}

/// The raise and the bootstrap refuse replaced first-factor keys on the arena sized by the original layout.
/// On an empty arena the mask, its view, the merged factor and the gap refuse a context of another pipeline or ring,
/// under EvalRound+ or a LUT, or that evaluates no factor, a mask or kernels of another shape, or off the subring,
/// a mask of another factor or plan, a gap off the slots of the transforms, a sparse plan without its gap, and
/// a raise of a gap without what it reads. The typed refusal comes before the arena check.
pub fn test_ckks_coeffs_mask_rejects_invalid_inputs<BE>()
where
    BE: TestContextBackend + CKKSModUpFirstFactorImpl + HostStaged,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingOps<BE, f64, ConjugateInvariant>,
    Module<BE>: StepsRunModule<BE>,
    for<'a> <BE as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BE as Backend>::BufMut<'a>: HostDataMut,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    // Both bundles use the same dense and ephemeral secrets, and the same total gadget
    // precision. Replacing the return keys still invalidates the cached scratch layout.
    {
        let module = &Module::<BE>::new(64);
        let case = first_factor_case(module, 52, 2);
        let mut sk = module.glwe_secret_alloc_from_infos(&case.output.glwe_layout);
        module.glwe_secret_fill_ternary_hw(&mut sk, 48, &mut module.source([42; 32]));
        let prepare = |layout: &BootstrappingKeysLayout| {
            let generated = generate_ci_keys(module, &case.ctx, &sk, layout);
            prepare_keys_ci(module, &generated, layout)
        };
        let mut old = case.keys.clone();
        let key = old.first_factor_key.as_mut().unwrap();
        key.k_digit.0 /= 2;
        key.dnum.0 *= 2;
        assert_eq!(key.k(), case.keys.first_factor_key.unwrap().k());
        let mut keys = prepare(&old);
        keys.first_factor_keys = prepare(&case.keys).first_factor_keys;
        let cached = keys.keys_layout().unwrap();
        assert_eq!(cached.first_factor_key, old.first_factor_key);
        let mut src = fixture_ciphertext(module, &case.raise, 107);
        let mut dst = fixture_ciphertext(module, &case.output, 109);
        let input = fixture_ciphertext(module, &case.input, 113);
        let snapshot = |ct: &CKKSCiphertextOwned<BE>| snapshot::<BE, _, Standard>(ct);
        let before = (snapshot(&src), snapshot(&dst), snapshot(&input));
        let reason = "first-factor keys differ from their reported layout";
        let bytes = module.ckks_mod_raise_tmp_bytes(&dst, &src, &case.ctx, cached);
        let err = with_scratch::<BE, _>(bytes, |s| module.ckks_mod_raise(&mut dst, &mut src, &case.ctx, &keys, s)).unwrap_err();
        assert_invalid_operand("replaced return keys", &err, "ckks_mod_raise", reason);
        assert_eq!((snapshot(&src), snapshot(&dst), snapshot(&input)), before);
        let bytes = module.ckks_bootstrap_tmp_bytes(&dst, &input, &case.ctx, cached);
        let err = with_scratch::<BE, _>(bytes, |s| module.ckks_bootstrap(&mut dst, &input, &case.ctx, &keys, s)).unwrap_err();
        assert_invalid_operand("replaced return keys", &err, "ckks_bootstrap", reason);
        assert_eq!((snapshot(&src), snapshot(&dst), snapshot(&input)), before);
    }

    let run = StepsRun::<BE>::new(crate::presets::bootstrapping::insecure_n11_d35_k180_p20_s2c().unwrap());
    let (module, preset, context) = (&run.module, &run.preset, &run.context);
    let n = preset.n();
    let half = n / 2;
    let base2k = Base2K::from(preset.base2k());
    let compile = |plan: &BootstrappingPlan| compile_context::<BE, f64>(module, base2k, plan);

    let c2s_first = crate::presets::bootstrapping::insecure_n11_d35_k100_p17_c2s().unwrap();
    let c2s_context = compile(c2s_first.plan());
    let subring_run = StepsRun::<BE>::new(toy_subring_preset());
    let subring_context = &subring_run.context;
    // A CoeffsToSlots of one factor, left to the raise.
    let plan = preset.plan();
    let raised_only = BootstrappingPlan::new(
        BootstrappingPipeline::S2CFirst,
        plan.techniques().clone(),
        DFTPlan::new(
            DFTType::Encode,
            vec![(preset.log_n() - 1, 1)],
            DFTOutputFormat::SplitRealAndImag,
            plan.coeffs_to_slots().coeffs_meta(),
        )
        .unwrap()
        .with_first_factor_on_raise(),
        *plan.eval_mod(),
        plan.slots_to_coeffs().clone(),
    )
    .unwrap();
    let raised_only = compile(&raised_only);
    let ci_ring = EvalModRing::ConjugateInvariant {
        pre: CIConversion::Product { log_delta: 46 },
        post: CIConversion::Product { log_delta: 38 },
    };
    let ci_preset = preset.with_eval_mod_ring(ci_ring).unwrap();
    let module_2n = Module::<BE>::new(2 * n as u64);
    let ci_context = compile_context::<BE, f64>(&module_2n, base2k, ci_preset.plan());
    let round_context = compile(preset.with_eval_round_plus(30, 50).unwrap().plan());
    let host = Module::<HostBytesBackend>::new(n as u64);
    let lut = EncodedLut::binary(
        &host,
        3.0f64,
        1.0,
        8,
        4,
        1,
        base2k,
        CoeffsMeta::from_delta_budget(16, preset.base2k()),
        SplitStrategy::MinDepth,
    )
    .unwrap();
    let functional_context = compile(&plan.clone().with_functional_bootstrap(&lut).unwrap());

    const MASK: &str = "coeffs_mask";
    let keep: Vec<bool> = (0..n).map(|j| j < half && j.is_multiple_of(2)).collect();
    let mask_of = |context: &BootstrappingContextPrepared<BE, f64>, module: &Module<BE>, keep: &[bool]| {
        with_scratch::<BE, _>(0, |s| context.coeffs_mask(module, keep, s))
    };
    let identity = "takes an identity S2C-first context";
    assert_refused("another pipeline", mask_of(&c2s_context, module, &keep), MASK, identity);
    assert_refused("the CI ring", mask_of(&ci_context, &module_2n, &keep), MASK, identity);
    assert_refused("EvalRound+", mask_of(&round_context, module, &keep), MASK, identity);
    assert_refused("a LUT", mask_of(&functional_context, module, &keep), MASK, identity);
    assert_refused("no factor", mask_of(&raised_only, module, &keep), MASK, "evaluates no factor");
    assert_refused(
        "another length",
        mask_of(context, module, &keep[1..]),
        MASK,
        "one entry per coefficient",
    );
    assert_refused(
        "both halves",
        mask_of(context, module, &vec![true; n]),
        MASK,
        "one of the two coefficients",
    );
    let odd: Vec<bool> = (0..n).map(|j| j < half && !j.is_multiple_of(2)).collect();
    assert_refused("off the subring", mask_of(subring_context, module, &odd), MASK, "subring");
    let bytes = context.coeffs_mask_tmp_bytes(module).unwrap();
    let err = with_scratch::<BE, _>(bytes - 1, |s| context.coeffs_mask(module, &keep, s))
        .err()
        .unwrap();
    assert!(err.to_string().contains("needs a scratch arena"), "{err}");
    let err = raised_only.coeffs_mask_tmp_bytes(module).err().unwrap();
    assert!(err.to_string().contains("evaluates no factor"), "{err}");

    const MERGED: &str = "merged_s2c_factor";
    let factor_of = |context: &BootstrappingContextPrepared<BE, f64>, kernels: &[Vec<f64>]| {
        with_scratch::<BE, _>(0, |s| context.merged_s2c_factor(module, kernels, 20, s))
    };
    let cosets = context.merged_s2c_cosets();
    assert_refused(
        "another pipeline",
        factor_of(&c2s_context, &[]),
        MERGED,
        "takes an S2C-first context",
    );
    assert_refused("no kernel", factor_of(context, &[]), MERGED, "kernel count");
    assert_refused(
        "a count off the cosets",
        factor_of(context, &vec![vec![0.0; n]; cosets + 1]),
        MERGED,
        "kernel count",
    );
    assert_refused(
        "another degree",
        factor_of(context, &vec![vec![0.0; half]; cosets]),
        MERGED,
        "degree of the bootstrap",
    );
    let mut off_subring = vec![0.0; n];
    off_subring[1] = 1.0;
    assert_refused(
        "off the subring",
        factor_of(subring_context, &[off_subring]),
        MERGED,
        "subring",
    );
    let bytes = context.merged_s2c_factor_tmp_bytes(module, 20).unwrap();
    let kernels = vec![vec![0.0; n]; cosets];
    let err = with_scratch::<BE, _>(bytes - 1, |s| context.merged_s2c_factor(module, &kernels, 20, s))
        .err()
        .unwrap();
    assert!(err.to_string().contains("needs a scratch arena"), "{err}");

    // A kernel per coset, on the degree of the bootstrap of a module of `2N`, keeps the rotations of the factor.
    let bytes = ci_context.merged_s2c_factor_tmp_bytes(&module_2n, 20).unwrap();
    let merged = with_scratch::<BE, _>(bytes, |s| ci_context.merged_s2c_factor(&module_2n, &kernels, 20, s)).unwrap();
    let last = ci_context.slots_to_coeffs().factor_operands().last().unwrap();
    assert!(merged.factor().index() == last.index(), "a merged factor keeps its schedule");

    let bytes = subring_context.coeffs_mask_tmp_bytes(module).unwrap();
    let mask = with_scratch::<BE, _>(bytes, |s| subring_context.coeffs_mask(module, &keep, s)).unwrap();
    assert_invalid_operand(
        "a mask of another factor",
        context.masked(&mask).err().as_ref().unwrap(),
        "masked",
        "not of the last CoeffsToSlots factor",
    );
    assert_invalid_operand(
        "a context with no factor",
        raised_only.masked(&mask).err().as_ref().unwrap(),
        "masked",
        "evaluates no factor",
    );
    let own_mask = {
        let bytes = context.coeffs_mask_tmp_bytes(module).unwrap();
        with_scratch::<BE, _>(bytes, |s| context.coeffs_mask(module, &keep, s)).unwrap()
    };
    assert!(context.masked(&own_mask).is_ok());
    for (label, other) in [("EvalRound+", &round_context), ("a LUT", &functional_context)] {
        assert_invalid_operand(label, other.masked(&own_mask).err().as_ref().unwrap(), "masked", identity);
    }
    // One schedule, but the scaling of another interval, or another scale: the view reads the mask's plan.
    let scales = PresetScales {
        c2s_log_delta: preset.scales().c2s_log_delta - 2,
        ..preset.scales()
    };
    for other in [
        preset.with_eval_mod_polynomial(8, 30, 3).unwrap(),
        preset.with_scales(scales).unwrap(),
    ] {
        let other_context = compile(other.plan());
        let bytes = other_context.coeffs_mask_tmp_bytes(module).unwrap();
        let other_mask = with_scratch::<BE, _>(bytes, |s| other_context.coeffs_mask(module, &keep, s)).unwrap();
        let (last, other_last) = (
            context.coeffs_to_slots().factor_operands().last().unwrap(),
            other_context.coeffs_to_slots().factor_operands().last().unwrap(),
        );
        assert!(last.index() == other_last.index(), "the case needs one schedule");
        assert_invalid_operand(
            "a mask of another plan",
            context.masked(&other_mask).err().as_ref().unwrap(),
            "masked",
            "not of the last CoeffsToSlots factor",
        );
    }

    assert_refused_gap(
        "a plan without the first factor on the raise",
        preset.plan().clone().with_log_gap(1),
        "a gap takes an S2C-first plan",
    );
    let wider_gap = subring_run.preset.plan().clone().with_log_gap(2).unwrap();
    assert_refused_gap(
        "a compile past the slots",
        with_scratch::<BE, _>(0, |s| {
            BootstrappingContextPrepared::<BE, f64>::compile_unprepared(module, base2k, &wider_gap, s)
        }),
        "do not fit the module",
    );
    // A module may exceed the degree of the bootstrap, with a gap as without one.
    compile_context::<BE, f64>(&module_2n, base2k, subring_run.preset.plan());
    let (mut xs, mut xe, mut xa) = (
        module_2n.source([7; 32]),
        module_2n.source([1; 32]),
        module_2n.source([2; 32]),
    );
    assert_refused_gap(
        "keys off the slots",
        with_scratch::<BE, _>(0, |s| {
            wider_gap.generate_keys(module, &run.sk_raw, preset.keys_layout(), &mut xs, &mut xe, &mut xa, s)
        }),
        "must fill the slots of the subring",
    );

    // A plan on fewer slots than the ring, without its gap: keys and bootstraps refuse what the compile lets through.
    let sparse = subring_run.preset.plan().clone().with_log_gap(0).unwrap();
    assert_refused_gap(
        "keys of a sparse plan",
        with_scratch::<BE, _>(0, |s| {
            sparse.generate_keys(module, &run.sk_raw, preset.keys_layout(), &mut xs, &mut xe, &mut xa, s)
        }),
        "must fill the slots of the subring",
    );
    let sparse_context = compile(&sparse);
    let (mut out, input) = (
        fixture_ciphertext(module, &subring_run.preset.bootstrap_layout(), 8),
        fixture_ciphertext(module, &subring_run.preset.input_layout(), 9),
    );
    let before = snapshot::<BE, _, Standard>(&out);
    let degree = "must fill the slots of the input's degree";
    let err = with_scratch::<BE, _>(0, |s| {
        module.ckks_bootstrap(&mut out, &input, &sparse_context, &subring_run.keys, s)
    })
    .unwrap_err();
    assert_invalid_operand("a bootstrap of a sparse plan", &err, "ckks_bootstrap", degree);
    let functional_sparse = compile(&sparse.clone().with_functional_bootstrap(&lut).unwrap());
    let luts = [lut.transfer_to(module)];
    let mut outs = vec![out];
    let err = with_scratch::<BE, _>(0, |s| {
        module.ckks_functional_bootstrap(&mut outs, &input, &functional_sparse, &luts, &subring_run.keys, s)
    })
    .unwrap_err();
    assert_invalid_operand(
        "a functional bootstrap of a sparse plan",
        &err,
        "ckks_functional_bootstrap",
        degree,
    );
    assert_eq!(
        snapshot::<BE, _, Standard>(&outs[0]),
        before,
        "a refused bootstrap wrote its output"
    );

    // Filtering the full-degree keys down to the requested rotations leaves the wrong secret.
    let mut independent = StepsRun::<BE>::new(preset.with_first_factor_on_raise(&[(4, 1), (3, 4), (3, 4)]).unwrap());
    let grouped = independent.preset.with_log_subring_gap(2).unwrap();
    let grouped_context = compile(grouped.plan());
    let mut techniques = grouped.plan().techniques().clone();
    techniques.sparse_secret_encapsulation.as_mut().unwrap().hamming_weight = n / 4 + 1;
    let overweight = BootstrappingPlan::new(
        grouped.plan().pipeline(),
        techniques,
        grouped.plan().coeffs_to_slots().clone(),
        *grouped.plan().eval_mod(),
        grouped.plan().slots_to_coeffs().clone(),
    )
    .unwrap()
    .with_log_subring_gap(2)
    .unwrap();
    assert_refused(
        "a weight above the subring degree",
        with_scratch::<BE, _>(0, |s| {
            overweight.generate_keys(module, &run.sk_raw, grouped.keys_layout(), &mut xs, &mut xe, &mut xa, s)
        }),
        "generate_keys",
        "weight exceeds its subring degree",
    );
    let representatives = grouped.plan().first_factor_galois(grouped.log_n());
    let extra = independent
        .keys
        .first_factor_keys
        .extract_if(|g, _| !representatives.contains(g))
        .collect::<Vec<_>>();
    assert_eq!(independent.keys.first_factor_keys.len(), representatives.len());
    let mut res = fixture_ciphertext(module, &grouped.bootstrap_layout(), 6);
    let mut a = fixture_ciphertext(module, &grouped.input_layout(), 7);
    a.set_k(grouped.log_modulus().into());
    assert_mod_raise_refuses(&mut res, &mut a, "do not match the secret gap", |res, a, s| {
        module.ckks_mod_raise(res, a, grouped_context.mod_raise(), &independent.keys, s)
    });
    // The gap must follow the encapsulation even when the other keys still match the plan.
    let mut matching = StepsRun::<BE>::new(grouped);
    std::mem::swap(
        &mut matching.keys.encapsulation_keys,
        &mut independent.keys.encapsulation_keys,
    );
    assert_eq!(independent.keys.log_secret_gap(), 2);
    assert_mod_raise_refuses(&mut res, &mut a, "do not match the secret gap", |res, a, s| {
        module.ckks_mod_raise(res, a, grouped_context.mod_raise(), &matching.keys, s)
    });
    std::mem::swap(
        &mut matching.keys.encapsulation_keys,
        &mut independent.keys.encapsulation_keys,
    );

    // A source can also supply extra rotations. None may change the result.
    let bytes = module.ckks_mod_raise_tmp_bytes(&res, &a, grouped_context.mod_raise(), matching.preset.keys_layout());
    let mut copy = fixture_ciphertext(module, &matching.preset.input_layout(), 7);
    copy.set_k(matching.preset.log_modulus().into());
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_mod_raise(&mut res, &mut copy, grouped_context.mod_raise(), &matching.keys, s)
    })
    .unwrap();
    let expected = snapshot::<BE, _, Standard>(&res);
    matching.keys.first_factor_keys.extend(extra);
    let mut other = fixture_ciphertext(module, &matching.preset.bootstrap_layout(), 9);
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_mod_raise(&mut other, &mut a, grouped_context.mod_raise(), &matching.keys, s)
    })
    .unwrap();
    assert_eq!(snapshot::<BE, _, Standard>(&other), expected);

    // A replicated trace projection has the same first-factor representatives as the full trace.
    let paper = insecure_n11_d20_k109_p23_s2c(ShapingUnit::U16_40.layout(4).unwrap()).unwrap();
    let full = StepsRun::<BE>::new(
        build(
            "test",
            PresetSpec {
                transform_factors: 2,
                placement_factors: 2,
                c2s_first_factor_on_raise: true,
                c2s_log_delta: 54,
                c2s_last_log_delta: Some(paper.spec.c2s_log_delta),
                s2c_log_delta: 30,
                output_k: 180,
                ..paper.spec
            },
        )
        .unwrap(),
    );
    let projected = full.preset.with_log_subring_gap(2).unwrap();
    let ctx = compile(projected.plan());
    let input = fixture_ciphertext(module, &projected.input_layout(), 9);
    let mut output = fixture_ciphertext(module, &projected.bootstrap_layout(), 11);
    let before = snapshot::<BE, _, Standard>(&output);
    let err = with_scratch::<BE, _>(0, |s| module.ckks_bootstrap(&mut output, &input, &ctx, &full.keys, s)).unwrap_err();
    assert_invalid_operand(
        "full-degree keys on a projected trace",
        &err,
        "ckks_bootstrap",
        "do not match the secret gap",
    );
    assert_eq!(snapshot::<BE, _, Standard>(&output), before);

    // A raise whose plan claims a gap without the rest of what a gap reads.
    let (mut res, mut a) = (
        fixture_ciphertext(module, &subring_run.preset.bootstrap_layout(), 6),
        fixture_ciphertext(module, &subring_run.preset.input_layout(), 7),
    );
    let (keys, raise) = (&subring_run.keys, subring_context.mod_raise());
    let reason = "a gap takes an S2C-first raise";
    let no_factor = ModRaisePlan {
        first_factor_on_raise: false,
        ..raise.mod_raise_plan().clone()
    };
    assert_mod_raise_refuses(&mut res, &mut a, reason, |res, a, s| {
        module.ckks_mod_raise(res, a, &no_factor, keys, s)
    });
    let lifted = RaiseWithFactor {
        plan: ModRaisePlan {
            lift: Some(*preset.plan().eval_mod()),
            ..raise.mod_raise_plan().clone()
        },
        prepared: raise,
    };
    assert_mod_raise_refuses(&mut res, &mut a, reason, |res, a, s| {
        module.ckks_mod_raise(res, a, &lifted, keys, s)
    });
    let mut subring_run = subring_run;
    let raise_plan = ModRaisePlan {
        sparse_secret_hamming_weight: None,
        ..subring_run.context.mod_raise().mod_raise_plan().clone()
    };
    subring_run.keys.encapsulation_keys = None;
    assert_eq!(subring_run.keys.log_secret_gap(), 0);
    let (keys, context) = (&subring_run.keys, &subring_run.context);
    let plain = RaiseWithFactor {
        plan: raise_plan,
        prepared: context.mod_raise(),
    };
    assert_mod_raise_refuses(&mut res, &mut a, reason, |res, a, s| {
        module.ckks_mod_raise(res, a, &plain, keys, s)
    });
    let factor = context.coeffs_to_slots_first_factor().unwrap();
    assert_mod_raise_refuses(&mut res, &mut a, "a gap needs the sparse secret", |res, a, s| {
        BE::ckks_mod_up_first_factor(module, 0, context.mod_raise().mod_raise_plan(), res, a, factor, keys, s)
    });
}

fn compile_preset_context<BE: Backend>(module: &Module<BE>, preset: &BootstrappingPreset) -> BootstrappingContextPrepared<BE, f64>
where
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE>
        + CKKSDFTOps<BE>
        + CKKSDFTMatrixOps<BE, f64>
        + CKKSEncodingOps<BE, f64>
        + CKKSEncodingOps<BE, f64, ConjugateInvariant>
        + crate::api::CKKSRightOperandPreparedFactory<BE>,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + CKKSCtBounds + GLWEDiagonalProd<BE>,
{
    let bytes = BootstrappingContextPrepared::<BE, f64>::compile_unprepared_tmp_bytes(module, preset.plan()).unwrap();
    let context = with_scratch::<BE, _>(bytes, |s| {
        BootstrappingContextPrepared::<BE, f64>::compile_preset_unprepared(module, preset, s)
    })
    .unwrap();
    with_scratch::<BE, _>(context.prepare_tmp_bytes(module), |s| context.prepare(module, s)).unwrap()
}

/// [`BootstrappingContextPrepared::compile`] of `plan`, each stage on an arena of exactly its query.
pub(crate) fn compile_context<BE, F>(
    module: &Module<BE>,
    base2k: Base2K,
    plan: &BootstrappingPlan,
) -> BootstrappingContextPrepared<BE, F>
where
    BE: Backend,
    F: CKKSEncodingScalar,
    Module<BE>: CKKSDFTMatrixPreparedFactory<BE>
        + CKKSDFTOps<BE>
        + CKKSDFTMatrixOps<BE, F>
        + CKKSEncodingOps<BE, F>
        + crate::api::CKKSRightOperandPreparedFactory<BE>,
    Module<BE>: CKKSEncodingOps<BE, F, ConjugateInvariant>,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + CKKSCtBounds + GLWEDiagonalProd<BE> + LWEInfos,
{
    let bytes = BootstrappingContextPrepared::<BE, F>::compile_unprepared_tmp_bytes(module, plan).unwrap();
    let unprepared = with_scratch::<BE, _>(bytes, |s| {
        BootstrappingContextPrepared::<BE, F>::compile_unprepared(module, base2k, plan, s)
    })
    .unwrap();
    let bytes = unprepared.prepare_tmp_bytes(module);
    with_scratch::<BE, _>(bytes, |s| unprepared.prepare(module, s)).unwrap()
}

/// [`BootstrappingContextPrepared::generate_keys`] of `layout` with EvalMod on the CI ring, on an
/// arena of exactly its query.
fn generate_ci_keys<BE>(
    module: &Module<BE>,
    context: &BootstrappingContextPrepared<BE, f64>,
    sk_raw: &BackendGLWESecret<BE>,
    layout: &BootstrappingKeysLayout,
) -> crate::layouts::BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>
where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + GLWECIKeyEncryptSk<BE>,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant>,
{
    let bytes = layout.generate_tmp_bytes(module);
    let (mut source_xs, mut source_xa, mut source_xe) = (module.source([7; 32]), module.source([1; 32]), module.source([2; 32]));
    with_scratch::<BE, _>(bytes, |s| {
        context.generate_keys(module, sk_raw, layout, &mut source_xs, &mut source_xe, &mut source_xa, s)
    })
    .unwrap()
}

/// [`BootstrappingKeySet::prepare`](crate::layouts::BootstrappingKeySet::prepare) of `keys`, generated for
/// `layout`, on an arena of exactly its query.
fn prepare_keys_ci<BE>(
    module: &Module<BE>,
    keys: &crate::layouts::BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>,
    layout: &BootstrappingKeysLayout,
) -> crate::layouts::BootstrappingKeysPrepared<BE::OwnedBuf, BE>
where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + GLWECIKeyPreparedFactory<BE>,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant>,
{
    with_scratch::<BE, _>(layout.prepare_tmp_bytes(module), |s| keys.prepare(module, s)).unwrap()
}

/// The dense application secret at the preset's Hamming weight, raw and prepared.
fn dense_secret<BC: Backend, Rg: Ring>(
    client: &Module<BC>,
    preset: &BootstrappingPreset,
) -> (BackendGLWESecret<BC, Rg>, BackendGLWESecretPrepared<BC, Rg>)
where
    Module<BC>: ModuleCoreAlloc<OwnedBuf = BC::OwnedBuf, ZnxWord = BC::ZnxWord>
        + GLWESecretSampling<BC, Rg>
        + GLWESecretPreparedFactory<BC, Rg>,
{
    let sk_layout = preset.bootstrap_layout().glwe_layout;
    let mut sk_raw = client.glwe_secret_alloc_from_infos(&sk_layout);
    client.glwe_secret_fill_ternary_hw(&mut sk_raw, preset.dense_secret_hamming_weight(), &mut client.source([0; 32]));
    let mut sk = client.glwe_secret_prepared_alloc_from_infos(&sk_layout);
    client.glwe_secret_prepare(&mut sk, &sk_raw);
    (sk_raw, sk)
}

/// Scratch for unprepared context generation and key preparation.
/// Query DFT preparation on the unprepared context, then bootstrap execution on the prepared context.
pub(crate) fn bootstrap_setup_tmp_bytes<BE: Backend>(
    module: &Module<BE>,
    layout: &CKKSLayout,
    plan: &BootstrappingPlan,
    keys: &BootstrappingKeysLayout,
) -> usize
where
    Module<BE>: CKKSAllOpsTmpBytes<BE>,
{
    let coeffs = plan.eval_mod().coeffs_meta;
    let coeffs = ckks_spec(
        layout.n().as_usize(),
        layout.base2k().as_usize(),
        coeffs.log_delta(),
        coeffs.log_budget(),
    );
    let mut bytes = 0;
    for atk in keys.rotation_key_layouts() {
        bytes = bytes.max(module.ckks_all_ops_with_atk_tmp_bytes(layout, &coeffs, &keys.tensor_key, atk));
    }
    bytes
}

#[cfg(test)]
mod tests {
    use poulpy_core::layouts::GGLWEInfos;

    use super::*;
    use crate::{
        CKKSCompositionError::InvalidOperand, layouts::validation::check_offset_raise,
        presets::bootstrapping::n15_d35_k180_p18_c2s,
    };

    #[test]
    fn paper_eval_mod_scale_covers_the_guards() {
        for (unit, log_deltas) in [
            (ShapingUnit::U4_10, [29, 29, 30]),
            (ShapingUnit::U4_15, [34, 34, 35]),
            (ShapingUnit::U8_30, [30, 30, 31]),
            (ShapingUnit::U8_40, [33, 34, 34]),
            (ShapingUnit::U16_60, [29, 29, 30]),
            (ShapingUnit::U16_40, [28, 28, 28]),
            (ShapingUnit::U32_45, [28, 28, 28]),
        ] {
            for (log_n, log_delta) in (14..=16).zip(log_deltas) {
                let eval_mod = paper_eval_mod(&unit.layout(4).unwrap(), log_n);
                assert_eq!(eval_mod.f_mod_log_delta, log_delta, "{unit:?} at 2^{log_n}");
            }
        }
    }

    /// The replicated presets that take a batch of 64 values of `unit`.
    fn replicated(unit: ShapingUnit) -> Vec<BootstrappingPreset> {
        REPLICATED
            .iter()
            .filter_map(|build| build(unit.layout(6).unwrap()).ok())
            .collect()
    }

    /// The widths of the replicated presets (the input at the leveled scale, the input of the raise, the output, the
    /// raised width), the gadgets `(dnum, k_digit, k_aux)` of the widest rotation key, of the tensor key,
    /// of the key to the ephemeral secret and of the key back, and the bits SlotsToCoeffs, EvalMod and CoeffsToSlots
    /// consume, for a unit at the EvalMod scale floor and for `U8_40`, whose EvalMod runs at `2^34` and which the logN14
    /// preset refuses, its keys over the modulus bound: the digits of fewest rows under the modulus bounds, off a limb
    /// boundary where no whole limb fits.
    #[test]
    fn replicated_presets_pin_their_widths_and_key_gadgets() {
        let gadget = |key: &dyn GGLWEInfos| {
            let layout = key.gglwe_layout();
            (layout.dnum.0, layout.k_digit.0, layout.k_aux.0)
        };
        let widths = [[59, 51, 109], [59, 51, 389], [153, 51, 763]];
        for (unit, pins) in [
            (
                ShapingUnit::U32_45,
                [
                    Some((386, [(13, 30, 33), (7, 52, 59), (9, 6, 8), (2, 29, 37)], [26, 219, 34])),
                    Some((666, [(7, 104, 119), (7, 104, 119), (1, 52, 67), (1, 104, 119)], [26, 219, 34])),
                    Some((
                        1148,
                        [(3, 416, 432), (2, 520, 536), (9, 6, 8), (1, 208, 224)],
                        [120, 219, 142],
                    )),
                ],
            ),
            (
                ShapingUnit::U8_40,
                [
                    None,
                    Some((714, [(7, 104, 119), (7, 104, 119), (1, 52, 67), (1, 104, 119)], [26, 267, 34])),
                    Some((
                        1196,
                        [(3, 416, 432), (3, 364, 380), (9, 6, 8), (1, 208, 224)],
                        [120, 267, 142],
                    )),
                ],
            ),
        ] {
            for ((build, pin), widths) in REPLICATED.iter().zip(pins).zip(widths) {
                let built = build(unit.layout(6).unwrap());
                let Some((raised, gadgets, consumed)) = pin else {
                    let err = built.unwrap_err().to_string();
                    assert!(err.contains("sparse-to-dense key"), "{unit:?}: {err}");
                    continue;
                };
                let preset = &built.unwrap();
                let (keys, at_raise) = (preset.keys_layout(), preset.log_modulus());
                let encapsulation = keys.encapsulation.unwrap();
                let got = [
                    gadget(preset.widest_rotation_key()),
                    gadget(&keys.tensor_key),
                    gadget(&encapsulation.dense_to_sparse),
                    // The return key, or the first factor's keys that replace it on the raise.
                    match (&encapsulation.sparse_to_dense, &keys.first_factor_key) {
                        (Some(key), _) => gadget(key),
                        (None, Some(key)) => gadget(key),
                        (None, None) => panic!("{:?}: no key returns from the raise", preset.name()),
                    },
                ];
                let plan = preset.plan();
                let stages = [
                    plan.slots_to_coeffs().consumed_bits(),
                    plan.eval_mod().consumed_bits(),
                    plan.coeffs_to_slots().consumed_bits(),
                ];
                let w = ([preset.input_k(), at_raise, preset.output_k()], preset.bootstrap_k());
                assert_eq!(
                    (w, got, stages),
                    ((widths, raised), gadgets, consumed),
                    "{:?} {unit:?}",
                    preset.name()
                );
            }
        }
    }

    /// Every replicated preset takes the units of at least 30 bits of suppression and refuses those of `R = 2` and those
    /// targeting 20 bits, stating the suppression it needs, but the logN14 preset `U8_40`, whose EvalMod scale takes its
    /// keys over the modulus bound. A setting it does not re-derive is refused, and so are maps for a preset of the full
    /// layout.
    #[test]
    fn replicated_presets_refuse_weak_units_and_other_settings() {
        for unit in ShapingUnit::ALL {
            let strong = unit.log_r > 1 && unit.target_bits >= 30;
            for (i, build) in REPLICATED.iter().enumerate() {
                let over_bound = i == 0 && unit == ShapingUnit::U8_40;
                match build(unit.layout(6).unwrap()) {
                    Ok(_) => assert!(strong && !over_bound, "{unit:?} accepted"),
                    Err(err) if over_bound => assert!(err.to_string().contains("sparse-to-dense key"), "{err}"),
                    Err(err) => assert!(!strong && err.to_string().contains("which needs a unit suppressing"), "{err}"),
                }
            }
        }
        let preset = &replicated(ShapingUnit::U32_45)[1];
        assert!(preset.with_dsizes(7, 1).is_ok() && preset.with_output_k(preset.output_k() - 20).is_ok());
        for err in [preset.with_power_of_two_keys(), preset.with_eval_round_plus(30, 50)].map(Result::unwrap_err) {
            let reason = "a replicated preset re-derives only its radix, key digits, output width and factored trace projection";
            assert_eq!(err.to_string(), reason);
        }
        let err = with_dense_maps(&n15_d35_k180_p18_c2s().unwrap());
        assert_eq!(err.unwrap_err().to_string(), "only a replicated preset selects its maps");
    }

    /// With dense maps, the logN16 replicated preset on `2^10` values keeps its levels on a narrower input: 69 rotation
    /// keys and a raised width of 950 bits, against 80 and 1148 factored, without a name or an advertised precision
    /// unless named as `n16_d20_k673_p22_s2c`.
    #[test]
    fn dense_maps_keep_the_levels_of_n16_d20_k763_p22_s2c_ffr_factored_subring() {
        let layout = ShapingUnit::U32_45.layout(10).unwrap();
        let factored = n16_d20_k763_p22_s2c_ffr_factored_subring(layout).unwrap();
        let derived = with_dense_maps(&factored).unwrap();
        let named = n16_d20_k673_p22_s2c(layout).unwrap();
        for (preset, rotation_keys, raised, precision) in [
            (&factored, 80, 1148, Some(22)),
            (&derived, 69, 950, None),
            (&named, 69, 950, Some(22)),
        ] {
            assert_eq!(preset.keys_layout().rotation_keys.len(), rotation_keys);
            assert_eq!((preset.bootstrap_k(), preset.log2_precision()), (raised, precision));
            assert_eq!(preset.output_k() - preset.input_k(), 610);
        }
    }

    /// At every radix, the key back to the dense secret of a replicated preset has a row offset and ends its rows at the
    /// raised width: the raise of the preset takes it, and a raise one bit wider does not.
    #[test]
    fn replicated_offset_keys_cover_the_raise() {
        // The presets that return from the raise with a key, not with the first factor's.
        let returning = |preset: &BootstrappingPreset| !preset.plan().coeffs_to_slots().first_factor_on_raise();
        for preset in [ShapingUnit::U32_45, ShapingUnit::U8_40]
            .into_iter()
            .flat_map(replicated)
            .filter(returning)
        {
            for base2k in [18, 19, 28, 52, 54] {
                let preset = preset.with_base2k(base2k).unwrap();
                let return_key = preset.keys_layout().encapsulation.unwrap().sparse_to_dense.unwrap();
                let (raised, lift) = (preset.bootstrap_k(), preset.plan().mod_raise().c2s_guard_bits());
                assert!(return_key.k_offset.0 > 0);
                assert_eq!(
                    return_key.k_offset.as_usize() + return_key.gglwe_layout().gadget_k().as_usize(),
                    raised
                );
                let raise = |k| check_offset_raise("preset", k, preset.log_modulus(), lift, &return_key);
                raise(raised).unwrap();
                let err = raise(raised + 1).unwrap_err();
                assert!(matches!(err.composition(), Some(InvalidOperand { op: "preset", .. })));
            }
        }
    }
}
