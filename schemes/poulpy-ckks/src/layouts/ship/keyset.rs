//! SHIP evaluation-key storage, generation, and backend preparation.
//!
//! [`ShipKeySet`] is the unprepared form: per support slot the base-B mux
//! blind-rotation keys and the `4*theta` encrypted selector masks, plus the
//! dense -> sparse encapsulation key, the tensor key of the product tree, and
//! the conjugation key. [`ShipKeySet::generate`] derives the whole bundle from
//! the dense secret and a [`ShipSecretSpec`]; [`ShipKeySet::prepare`] returns
//! the backend-ready [`ShipKeysPrepared`] with the masks prepared as the left
//! operands of [`ckks_dot_product_prepared_pt`](crate::api::CKKSDotProductOps::ckks_dot_product_prepared_pt).

use anyhow::{Context, Result, ensure};
use poulpy_core::{Distribution, GetDistribution, GetDistributionMut};
use poulpy_core::{
    GLWEAutomorphismKeyEncryptSk, GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk, ScratchArenaTakeGLWESecret,
    ScratchArenaTakeGLWESecretPrepared,
    api::{
        GLWEAutomorphismKeyPreparedFactory, GLWEPlaintextBytesOf, GLWESecretBytesOf, GLWESecretPreparedFactory,
        GLWESwitchingKeyPreparedFactory, GLWETensorKeyPreparedFactory,
    },
    layouts::{
        BackendGLWESecret, Base2K, Degree, GGLWEInfos, GGLWEToBackendRef, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc,
        GLWEAutomorphismKeyLayout, GLWEAutomorphismKeyPrepared, GLWEInfos, GLWELayout, GLWESecretAlloc, GLWESecretLayout,
        GLWESecretToBackendMut, GLWESecretToBackendRef, GLWESecretViewMut, GLWESwitchingKey, GLWESwitchingKeyAlloc,
        GLWESwitchingKeyLayout, GLWESwitchingKeyPrepared, GLWETensorKey, GLWETensorKeyAlloc, GLWETensorKeyLayout,
        GLWETensorKeyPrepared, GLWEToBackendRef, GetGaloisElement, LWEInfos, ModuleCoreAlloc, Rank, TorusPrecision,
    },
};
use poulpy_hal::layouts::{HostStaged, Standard};
use poulpy_hal::{
    api::ScalarZnxAutomorphism,
    layouts::{
        Backend, Data, DataViewMut, HostBytesBackend, Module, PrepareHint, ScratchArena, ZnxViewMut, ZnxWord, galois_element,
    },
    source::Source,
};

use crate::{
    CKKSCtBounds, CKKSInfos, CKKSLayout, GLWEPlaintextMeta, Scale, SlotLayout,
    api::{CKKSEncryptOps, CKKSLeftOperandPreparedFactory, CKKSShipScalar},
    encoding::ship::masks::ship_mask_slot_vectors,
    layouts::{
        CKKSCiphertext, CKKSCiphertextAlloc, CKKSCiphertextOwned, CKKSLeftOperandPrepared, ScratchArenaTakeCKKSEncodingBuffer,
        ScratchArenaTakeCKKSPlaintext, plaintext::quantize_coefficient, upload_into_encoding_buffer,
    },
    oep::CKKSEncodingImpl,
};

use super::{plan::ShipPlan, secret::ShipSecretSpec};
use crate::SlotsKind;

/// Plan dimensions and radix that determine the SHIP key material's meaning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShipKeyParameters {
    plan: ShipPlan,
    base2k: usize,
    complex: bool,
}

impl ShipKeyParameters {
    /// Derives the key fingerprint from a validated plan, the generation
    /// radix, and whether the `omega_2` mask set is present.
    pub fn from_plan(plan: &ShipPlan, base2k: Base2K, complex: bool) -> Self {
        Self {
            plan: *plan,
            base2k: base2k.as_usize(),
            complex,
        }
    }

    /// The plan the keys were generated for.
    pub fn plan(&self) -> &ShipPlan {
        &self.plan
    }

    /// Limb radix of the key material.
    pub fn base2k(&self) -> usize {
        self.base2k
    }

    /// Whether the keys carry the `omega_2` masks of the complex bootstrap.
    pub fn complex(&self) -> bool {
        self.complex
    }
}

/// Half-mux-rotate key (SHIP Definition 1, hoisted gadget form of §5.1): a
/// rank-2 -> rank-1 switching key whose input secret is `(beta * s, beta)`
/// and whose output secret is `s(X^{g^-1})` with `g = 5^(-rot)`, so that
/// applying `X -> X^g` to the keyswitch output realizes `beta * Rot_rot`
/// under `s`.
pub struct HMuxRotKey<D: Data, W: ZnxWord> {
    pub(crate) key: GLWESwitchingKey<D, W>,
    pub(crate) gal_el: i64,
}

impl<D: Data, W: ZnxWord> HMuxRotKey<D, W> {
    /// The underlying rank-2 -> 1 switching key.
    pub fn key(&self) -> &GLWESwitchingKey<D, W> {
        &self.key
    }

    /// The output automorphism `X -> X^gal_el` applied after the keyswitch.
    pub fn gal_el(&self) -> i64 {
        self.gal_el
    }
}

/// Prepared form of [`HMuxRotKey`].
pub struct HMuxRotKeyPrepared<D: Data, BE: Backend> {
    pub(crate) key: GLWESwitchingKeyPrepared<D, BE>,
    pub(crate) gal_el: i64,
}

/// Unprepared mux-method key material for one support slot: per digit
/// position the `b` hoisted mux keys, plus the `4*theta` encrypted selector
/// masks in candidate-major order (`masks2` carries the `omega_2` set of the
/// complex bootstrap; the mux keys are shared between both halves).
pub struct ShipIndexKeys<D: Data, W: ZnxWord> {
    pub(crate) mux_keys: Vec<Vec<HMuxRotKey<D, W>>>,
    pub(crate) masks: Vec<CKKSCiphertext<D, W, Standard>>,
    pub(crate) masks2: Vec<CKKSCiphertext<D, W, Standard>>,
}

/// Prepared form of [`ShipIndexKeys`]: the masks become prepared left
/// operands.
pub struct ShipIndexKeysPrepared<D: Data, BE: Backend> {
    pub(crate) mux_keys: Vec<Vec<HMuxRotKeyPrepared<D, BE>>>,
    pub(crate) masks: Vec<CKKSLeftOperandPrepared<BE>>,
    pub(crate) masks2: Vec<CKKSLeftOperandPrepared<BE>>,
}

impl<D: Data, BE: Backend> ShipIndexKeysPrepared<D, BE> {
    /// Mux key groups, one per digit position, low digit first.
    pub fn mux_keys(&self) -> &[Vec<HMuxRotKeyPrepared<D, BE>>] {
        &self.mux_keys
    }

    /// The `4*theta` prepared selector masks (first coefficient half).
    pub fn masks(&self) -> &[CKKSLeftOperandPrepared<BE>] {
        &self.masks
    }

    /// The `omega_2` mask set (second coefficient half), empty unless the
    /// keys were generated with `complex`.
    pub fn masks2(&self) -> &[CKKSLeftOperandPrepared<BE>] {
        &self.masks2
    }
}

/// Validated, unprepared SHIP key material.
pub struct ShipKeySet<D: Data, W: ZnxWord> {
    parameters: ShipKeyParameters,
    pub(crate) index_keys: Vec<ShipIndexKeys<D, W>>,
    pub(crate) dense_to_sparse: GLWESwitchingKey<D, W>,
    pub(crate) tensor_key: GLWETensorKey<D, W>,
    pub(crate) conjugation_key: GLWEAutomorphismKey<D, W>,
}

/// Eagerly prepared SHIP key material ready for a backend pipeline.
pub struct ShipKeysPrepared<D: Data, BE: Backend> {
    parameters: ShipKeyParameters,
    index_keys: Vec<ShipIndexKeysPrepared<D, BE>>,
    dense_to_sparse: GLWESwitchingKeyPrepared<D, BE>,
    tensor_key: GLWETensorKeyPrepared<D, BE>,
    conjugation_key: GLWEAutomorphismKeyPrepared<D, BE>,
}

/// Gadget layouts of the keys produced by [`ShipKeySet::generate`].
///
/// The mux switching keys and the dense -> sparse encapsulation key are fully
/// determined by the plan and radix, so only the gadget digit size of the mux
/// keys is selectable here.
#[derive(Clone, Copy, Debug)]
pub struct ShipKeysLayout {
    /// Gadget digit size of the hoisted mux switching keys.
    pub mux_dsize: usize,
    /// Layout of the product-tree relinearization (tensor) key.
    pub tensor_key: GLWETensorKeyLayout,
    /// Layout of the conjugation (Galois element `-1`) automorphism key.
    pub conjugation_key: GLWEAutomorphismKeyLayout,
    /// Also generate the `omega_2` masks required by the complex bootstrap.
    pub complex: bool,
}

impl<D: Data, W: ZnxWord> ShipKeySet<D, W> {
    /// Builds and validates an unprepared SHIP key set.
    pub fn new(
        plan: &ShipPlan,
        base2k: Base2K,
        complex: bool,
        index_keys: Vec<ShipIndexKeys<D, W>>,
        dense_to_sparse: GLWESwitchingKey<D, W>,
        tensor_key: GLWETensorKey<D, W>,
        conjugation_key: GLWEAutomorphismKey<D, W>,
    ) -> Result<Self> {
        let parameters = ShipKeyParameters::from_plan(plan, base2k, complex);
        validate_material(&parameters, &index_keys, &dense_to_sparse, &tensor_key, &conjugation_key)?;
        Ok(Self {
            parameters,
            index_keys,
            dense_to_sparse,
            tensor_key,
            conjugation_key,
        })
    }

    /// Dimensions that give the key material its SHIP meaning.
    pub fn parameters(&self) -> ShipKeyParameters {
        self.parameters
    }

    /// Prepares every key for `module`: gadget keys are preprocessed and the
    /// selector masks become prepared left operands. `scratch` must hold
    /// the per-key prepare scratch, which is validated up front.
    pub fn prepare<BE: Backend<OwnedBuf = D, ZnxWord = W>>(
        &self,
        module: &Module<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<ShipKeysPrepared<D, BE>>
    where
        CKKSCiphertext<D, W, Standard>: GLWEToBackendRef<BE> + CKKSCtBounds,
        GLWESwitchingKey<D, W>: GGLWEToBackendRef<BE> + GGLWEInfos,
        GLWETensorKey<D, W>: GGLWEToBackendRef<BE> + GGLWEInfos,
        GLWEAutomorphismKey<D, W>: GGLWEToBackendRef<BE> + GetGaloisElement + GGLWEInfos,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = D, ZnxWord = W>
            + GLWESwitchingKeyPreparedFactory<BE>
            + GLWEAutomorphismKeyPreparedFactory<BE>
            + GLWETensorKeyPreparedFactory<BE>
            + CKKSLeftOperandPreparedFactory<BE>,
    {
        let mut required = module
            .glwe_switching_key_prepare_tmp_bytes(&self.dense_to_sparse)
            .max(module.glwe_tensor_key_prepare_tmp_bytes(&self.tensor_key))
            .max(module.glwe_automorphism_key_prepare_tmp_bytes(&self.conjugation_key));
        for ik in &self.index_keys {
            for mask in ik.masks.iter().chain(&ik.masks2) {
                required = required.max(module.ckks_left_operand_prepare_tmp_bytes(mask));
            }
            for group in &ik.mux_keys {
                for mux in group {
                    required = required.max(module.glwe_switching_key_prepare_tmp_bytes(&mux.key));
                }
            }
        }
        ensure!(
            scratch.available() >= required,
            "SHIP key preparation needs {required} scratch bytes, but only {} are available",
            scratch.available()
        );

        let prepare_masks = |masks: &[CKKSCiphertext<D, W, Standard>],
                             scratch: &mut ScratchArena<'_, BE>|
         -> Result<Vec<CKKSLeftOperandPrepared<BE>>> {
            masks
                .iter()
                .map(|ct| Ok(module.ckks_left_operand_prepare_alloc(ct, PrepareHint::Reuse, scratch)?))
                .collect()
        };

        let mut index_keys = Vec::with_capacity(self.index_keys.len());
        for ik in &self.index_keys {
            let masks = prepare_masks(&ik.masks, scratch)?;
            let masks2 = prepare_masks(&ik.masks2, scratch)?;
            let mux_keys = ik
                .mux_keys
                .iter()
                .map(|group| {
                    group
                        .iter()
                        .map(|mux| {
                            let mut key = module.glwe_switching_key_prepared_alloc_from_infos(&mux.key);
                            module.glwe_switching_key_prepare(&mut key, &mux.key, scratch);
                            HMuxRotKeyPrepared { key, gal_el: mux.gal_el }
                        })
                        .collect()
                })
                .collect();
            index_keys.push(ShipIndexKeysPrepared { mux_keys, masks, masks2 });
        }

        let mut dense_to_sparse = module.glwe_switching_key_prepared_alloc_from_infos(&self.dense_to_sparse);
        module.glwe_switching_key_prepare(&mut dense_to_sparse, &self.dense_to_sparse, scratch);
        let mut tensor_key = module.glwe_tensor_key_prepared_alloc_from_infos(&self.tensor_key);
        module.glwe_tensor_key_prepare(&mut tensor_key, &self.tensor_key, scratch);
        let mut conjugation_key = module.glwe_automorphism_key_prepared_alloc_from_infos(&self.conjugation_key);
        module.glwe_automorphism_key_prepare(&mut conjugation_key, &self.conjugation_key, scratch);

        Ok(ShipKeysPrepared {
            parameters: self.parameters,
            index_keys,
            dense_to_sparse,
            tensor_key,
            conjugation_key,
        })
    }
}

impl<D: Data, BE: Backend> ShipKeysPrepared<D, BE> {
    /// Dimensions that give the key material its SHIP meaning.
    pub fn parameters(&self) -> ShipKeyParameters {
        self.parameters
    }

    /// Per-support-slot key material, in support order.
    pub fn index_keys(&self) -> &[ShipIndexKeysPrepared<D, BE>] {
        &self.index_keys
    }

    /// Dense -> sparse encapsulation key (bottom modulus).
    pub fn dense_to_sparse(&self) -> &GLWESwitchingKeyPrepared<D, BE> {
        &self.dense_to_sparse
    }

    /// Relinearization key of the product tree.
    pub fn tensor_key(&self) -> &GLWETensorKeyPrepared<D, BE> {
        &self.tensor_key
    }

    /// Conjugation (Galois element `-1`) automorphism key.
    pub fn conjugation_key(&self) -> &GLWEAutomorphismKeyPrepared<D, BE> {
        &self.conjugation_key
    }
}

/// The two mux inputs and rotated output in the key generator's wipe-on-unwind scratch.
pub(crate) struct MuxSecrets<'a, BE: Backend> {
    inputs: [GLWESecretViewMut<'a, BE>; 2],
    output: GLWESecretViewMut<'a, BE>,
}

impl<'a, BE: Backend> MuxSecrets<'a, BE> {
    pub(crate) fn bytes(module: &Module<BE>, n: Degree) -> Result<usize> {
        BE::scratch_aligned(module.glwe_secret_bytes_of(n, Rank(2)))
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_add(BE::scratch_aligned(module.glwe_secret_bytes_of(n, Rank(1)))))
            .context("SHIP mux secret workspace size overflow")
    }

    /// Carves from a region the caller wipes, before any secret is copied into it.
    pub(crate) fn take(
        module: &Module<BE>,
        host_module: &Module<HostBytesBackend>,
        sk_dense: &BackendGLWESecret<BE>,
        scratch: ScratchArena<'a, BE>,
    ) -> (Self, ScratchArena<'a, BE>)
    where
        BE: HostStaged,
        Module<BE>: ScalarZnxAutomorphism<BE>,
    {
        let n = sk_dense.n();
        let (zero, scratch) = scratch.take_glwe_secret_scratch(n, Rank(2));
        let (one, scratch) = scratch.take_glwe_secret_scratch(n, Rank(2));
        let (mut output, scratch) = scratch.take_glwe_secret_scratch(n, Rank(1));
        let mut inputs = [zero, one];
        // The second column is the constant beta. The first is zero or the dense secret.
        let mut host = host_module.glwe_secret_alloc_from_infos::<_, Standard>(&GLWESecretLayout { n, rank: Rank(2) });
        for (beta, input) in inputs.iter_mut().enumerate() {
            host.data_mut().at_mut(1, 0)[0] = beta as i64;
            BE::copy_host_to_view(
                input.data_mut().data_mut(),
                &host.data().data[..BE::scalar_znx_bytes_of(n.into(), 2)],
            );
            *input.dist_mut() = if beta == 0 {
                Distribution::ZERO
            } else {
                Distribution::ENCAPSULATED("ship")
            };
        }
        secret_automorphism(module, 1, &mut inputs[1], sk_dense);
        *output.dist_mut() = *sk_dense.dist();
        (Self { inputs, output }, scratch)
    }
}

/// Encrypts one [`HMuxRotKey`] for test bit `beta` and rotation amount `rot`
/// at ciphertext precision `k_ct`, with gadget digits of `k_digit` bits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hmux_rot_key_encrypt_sk<BE>(
    module: &Module<BE>,
    sk_dense: &BackendGLWESecret<BE>,
    secrets: &mut MuxSecrets<'_, BE>,
    beta: bool,
    rot: usize,
    k_ct: usize,
    base2k: Base2K,
    k_digit: usize,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) -> HMuxRotKey<BE::OwnedBuf, BE::ZnxWord>
where
    BE: Backend,
    Module<BE>: GLWESwitchingKeyEncryptSk<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + ScalarZnxAutomorphism<BE>,
{
    let n = sk_dense.n();
    let m = n.as_usize() / 2;
    let order = 2 * n.as_usize() as i64;
    let gal_el = galois_element(((m - (rot % m)) % m) as i64, order);

    let MuxSecrets { inputs, output } = secrets;
    secret_automorphism(module, galois_element((rot % m) as i64, order), output, sk_dense);
    let ksk_infos = switching_layout(n, base2k, Rank(2), k_ct, k_digit);
    let mut key = module.glwe_switching_key_alloc_from_infos(&ksk_infos);
    module.glwe_switching_key_encrypt_sk(&mut key, &inputs[usize::from(beta)], output, source_xe, source_xa, scratch);
    HMuxRotKey { key, gal_el }
}

fn switching_layout(n: Degree, base2k: Base2K, rank_in: Rank, k_ct: usize, k_digit: usize) -> GLWESwitchingKeyLayout {
    GLWESwitchingKeyLayout {
        n,
        base2k,
        dnum: k_ct.div_ceil(k_digit).into(),
        k_aux: k_digit.into(),
        rank_in,
        rank_out: Rank(1),
        k_digit: k_digit.into(),
        k_offset: TorusPrecision(0),
    }
}

fn mask_layout(plan: &ShipPlan, base2k: Base2K) -> Result<GLWELayout> {
    // At radix two the centered digits cannot encode a positive selector.
    ensure!((2..=62).contains(&base2k.as_usize()), "SHIP base2k must be in [2, 62]");
    let k = plan
        .checked_raised_k(base2k.as_usize())
        .and_then(|k| u32::try_from(k).ok())
        .context("SHIP raised precision exceeds the layout width")?;
    Ok(GLWELayout {
        n: plan.n().into(),
        base2k,
        k: k.into(),
        rank: Rank(1),
    })
}

/// Check the rank before deriving the tensor key's input pair count and the
/// digit sizes before computing the key's total precision.
fn key_coverage(mask: &GLWELayout, key: &impl GGLWEInfos) -> Result<TorusPrecision> {
    ensure!(
        key.n() == mask.n
            && key.base2k() == mask.base2k
            && key.rank_out() == Rank(1)
            && key.rank_in() == Rank(1)
            && key.k_offset() == TorusPrecision(0),
        "SHIP key layout does not match the plan"
    );
    let key = key.gglwe_layout();
    ensure!(
        key.k_digit.0 > 0
            && key.k_aux >= key.k_digit
            && key
                .dnum
                .0
                .checked_mul(key.k_digit.0)
                .and_then(|k| k.checked_add(key.k_aux.0))
                .is_some(),
        "invalid SHIP key digit size or precision"
    );
    Ok(key.max_input_k())
}

/// The first tensor product consumes the unmasked leaf at the raised precision.
/// The deepest masked leaf loses one scale to masking and one per tree level.
fn validate_evaluation_keys(
    plan: &ShipPlan,
    mask: &GLWELayout,
    tensor: &impl GGLWEInfos,
    conjugation: &impl GGLWEInfos,
) -> Result<()> {
    ensure!(
        key_coverage(mask, tensor)? >= mask.k,
        "SHIP tensor key does not cover the raised precision"
    );
    let root_k = mask.k.as_usize() - (plan.tree_depth() + 1) * plan.log_delta_work();
    ensure!(
        key_coverage(mask, conjugation)?.as_usize() >= root_k,
        "SHIP conjugation key does not cover the product tree root"
    );
    Ok(())
}

/// Writes the image of the first column of `src` under `X -> X^p` into the first column of `dst`.
fn secret_automorphism<BE>(module: &Module<BE>, p: i64, dst: &mut GLWESecretViewMut<'_, BE>, src: &BackendGLWESecret<BE>)
where
    BE: Backend,
    Module<BE>: ScalarZnxAutomorphism<BE>,
{
    let mut dst = GLWESecretToBackendMut::<BE>::to_backend_mut(dst);
    let src = GLWESecretToBackendRef::<BE>::to_backend_ref(src);
    module.scalar_znx_automorphism(1, p, dst.data_mut(), 0, src.data(), 0);
}

/// The host transfer buffer for the sparse support, including on an aborted upload.
struct SparseHostSecret(BackendGLWESecret<HostBytesBackend>);

impl Drop for SparseHostSecret {
    fn drop(&mut self) {
        HostBytesBackend::wipe_view(
            GLWESecretToBackendMut::<HostBytesBackend>::to_backend_mut(&mut self.0)
                .data_mut()
                .data_mut(),
        );
    }
}

// Generation is word-pinned, not by choice: `generate` stages its key material
// through `Module<HostBytesBackend>`, so the material it uploads carries that backend's word. Because it
// returns `Self`, the word cannot be constrained per-method and lands here.
impl<D: Data> ShipKeySet<D, i64> {
    /// Scratch for [`Self::generate`], including the selected mask and key encryptions.
    ///
    /// # Errors
    ///
    /// Refuses an unsupported degree or radix, an unrepresentable selector scale,
    /// a mismatched key layout, insufficient key coverage or an unusable mux digit size.
    pub fn generate_tmp_bytes<BE, F>(
        module: &Module<BE>,
        plan: &ShipPlan,
        base2k: Base2K,
        layout: &ShipKeysLayout,
    ) -> Result<usize>
    where
        BE: Backend<OwnedBuf = D> + CKKSEncodingImpl<F>,
        F: CKKSShipScalar,
        Module<BE>:
            GLWESwitchingKeyEncryptSk<BE> + GLWEAutomorphismKeyEncryptSk<BE> + GLWETensorKeyEncryptSk<BE> + CKKSEncryptOps<BE>,
    {
        let b2k = base2k.as_usize();
        ensure!(
            (BE::MIN_DEGREE..=module.n()).contains(&plan.n()),
            "SHIP plan degree is not served by the module"
        );
        let mask = mask_layout(plan, base2k)?;
        let n = mask.n;
        // The inverse transform of a zero-one selector has magnitude at most one.
        ensure!(
            quantize_coefficient(F::one(), plan.log_delta_work(), mask.k.as_usize()).is_some(),
            "SHIP selector scale cannot represent one"
        );
        validate_evaluation_keys(plan, &mask, &layout.tensor_key, &layout.conjugation_key)?;
        let d2s = switching_layout(n, base2k, Rank(1), b2k, b2k);
        let encryption = module.ckks_encrypt_sk_tmp_bytes(&CKKSLayout {
            glwe_layout: mask,
            meta: GLWEPlaintextMeta::default(),
        });
        let selector = BE::scratch_aligned(module.glwe_plaintext_bytes_of_from_infos(&mask))
            .checked_add(BE::ckks_encoding_buffer_tmp_bytes(plan.n()).max(encryption))
            .context("SHIP selector scratch size overflows usize")?;
        let mut bytes = selector
            .max(module.glwe_switching_key_encrypt_sk_tmp_bytes(&d2s))
            .max(module.glwe_tensor_key_encrypt_sk_tmp_bytes(&layout.tensor_key))
            .max(module.glwe_automorphism_key_encrypt_sk_tmp_bytes(&layout.conjugation_key));
        if plan.mux_candidates() > 1 {
            let digit = layout.mux_dsize.checked_mul(b2k).unwrap_or(0);
            ensure!(
                digit > 0 && mask.k.as_usize().div_ceil(digit) < u32::MAX as usize / digit,
                "invalid SHIP mux digit size"
            );
            let mux = switching_layout(n, base2k, Rank(2), mask.k.as_usize(), digit);
            bytes = bytes.max(module.glwe_switching_key_encrypt_sk_tmp_bytes(&mux));
        }
        let prepared = BE::svp_ppol_bytes_of(n.into(), 1, PrepareHint::Reuse);
        MuxSecrets::<BE>::bytes(module, n)?
            .checked_add(BE::scratch_aligned(prepared))
            .and_then(|total| total.checked_add(bytes))
            .context("SHIP key generation scratch size overflow")
    }

    /// Generates the full SHIP key set for `sk_dense` and the sparse
    /// support of `spec`.
    ///
    /// The dense secret, its rotations and the keys stay in the storage of `BE`.
    /// The host uploads what it derives from `spec`: the sparse secret and the
    /// slots of the selector masks, which `BE` encodes and encrypts at working
    /// scalar precision `F`.
    /// The caller provides one source for errors and one for masks. The operation
    /// encrypts selectors in support order, followed by their mux groups, then
    /// the dense-to-sparse, tensor and conjugation keys. It wipes its scratch budget.
    ///
    /// # Errors
    ///
    /// The refusals of [`Self::generate_tmp_bytes`], a mismatched secret or
    /// support, and a short arena precede any scratch write or source draw.
    #[allow(clippy::too_many_arguments)]
    pub fn generate<BE, F>(
        module: &Module<BE>,
        host_module: &Module<HostBytesBackend>,
        plan: &ShipPlan,
        base2k: Base2K,
        spec: &ShipSecretSpec,
        sk_dense: &BackendGLWESecret<BE>,
        layout: &ShipKeysLayout,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<Self>
    where
        BE: HostStaged + Backend<OwnedBuf = D> + CKKSEncodingImpl<F>,
        F: CKKSShipScalar,
        Module<BE>: GLWESwitchingKeyEncryptSk<BE>
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWETensorKeyEncryptSk<BE>
            + GLWESecretPreparedFactory<BE>
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + ScalarZnxAutomorphism<BE>
            + CKKSCiphertextAlloc<BE>
            + CKKSEncryptOps<BE>,
        CKKSCiphertextOwned<BE>: GLWEToBackendRef<BE>,
    {
        let n = sk_dense.n();
        ensure!(
            n.as_usize() == plan.n(),
            "SHIP dense secret degree {} does not match plan degree {}",
            n,
            plan.n()
        );
        ensure!(
            sk_dense.rank().as_usize() == 1,
            "SHIP dense secret must have rank 1, got {}",
            sk_dense.rank()
        );
        ensure!(*sk_dense.dist() != Distribution::NONE, "SHIP dense secret is unset");
        ensure!(
            spec.support().len() == plan.sparse_hamming_weight()
                && spec
                    .support()
                    .iter()
                    .enumerate()
                    .all(|(slot, &(j, _))| j < plan.n() && spec.offset(plan, slot) <= 2 * plan.window()),
            "SHIP sparse support does not match the plan"
        );
        let bytes = Self::generate_tmp_bytes::<BE, F>(module, plan, base2k, layout)?;
        ensure!(scratch.available() >= bytes, "insufficient SHIP key generation scratch");

        let b2k = base2k.as_usize();
        let m = plan.half_n();
        let h = plan.sparse_hamming_weight();
        let theta = plan.theta();
        let bases = plan.mux_bases();
        let mask_infos = mask_layout(plan, base2k)?;
        let kk = mask_infos.k.as_usize();
        let ld = plan.log_delta_work();
        let mask_meta = GLWEPlaintextMeta {
            scale: Scale::Log(ld),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        };

        scratch.with_wipe(bytes, |scratch| -> Result<Self> {
            let (mut sk_dense_prepared, work) = scratch.borrow().take_glwe_secret_prepared_scratch(n, Rank(1));
            module.glwe_secret_prepare(&mut sk_dense_prepared, sk_dense);
            let (mut mux_secrets, mut work) = MuxSecrets::take(module, host_module, sk_dense, work);
            let scratch = &mut work;
            let mut index_keys = Vec::with_capacity(h);
            for (slot, &(j, s_j)) in spec.support().iter().enumerate() {
                let u = spec.offset(plan, slot);

                let mut encrypt_masks = |omega2: bool| -> Result<Vec<CKKSCiphertextOwned<BE>>> {
                    let (mut pt, mut work) = scratch
                        .borrow()
                        .take_ckks_plaintext_scratch::<_, Standard>(&mask_infos, mask_meta);
                    ship_mask_slot_vectors::<F>(plan, slot, j, s_j, u, omega2)
                        .map(|mask| {
                            // Selectors depend on the sparse secret. Use the backend materializer
                            // directly so they never enter the public declaration stream.
                            work.scope(|arena| {
                                let (mut slots, _) = arena.take_ckks_encoding_buffer_with_workspace::<F>(
                                    plan.n(),
                                    BE::ckks_encoding_buffer_tmp_bytes(plan.n()),
                                );
                                slots.disposable();
                                upload_into_encoding_buffer::<BE, F, _>(&mut slots, mask);
                                BE::ckks_materialize_slots_into(module, &mut pt, &mut slots)
                            })?;
                            let mut ct = module.ckks_ciphertext_alloc_from_glwe_infos(&mask_infos);
                            module.ckks_encrypt_sk(&mut ct, &pt, &sk_dense_prepared, source_xe, source_xa, &mut work)?;
                            Ok(ct)
                        })
                        .collect()
                };
                let masks = encrypt_masks(false)?;
                let masks2 = if layout.complex { encrypt_masks(true)? } else { Vec::new() };

                let mut mux_keys = Vec::with_capacity(bases.len());
                let mut weight = theta;
                for &b in &bases {
                    let digit = (u / weight) % b;
                    let mut group = Vec::with_capacity(b);
                    for d in 0..b {
                        group.push(hmux_rot_key_encrypt_sk(
                            module,
                            sk_dense,
                            &mut mux_secrets,
                            d == digit,
                            (d * weight) % m,
                            kk,
                            base2k,
                            layout.mux_dsize * base2k.as_usize(),
                            source_xe,
                            source_xa,
                            scratch,
                        ));
                    }
                    mux_keys.push(group);
                    weight *= b;
                }
                index_keys.push(ShipIndexKeys { mux_keys, masks, masks2 });
            }

            // Dense -> sparse encapsulation key at the bottom modulus: the only
            // object encrypted under the sparse secret.
            let sk_sparse = &mut mux_secrets.output;
            {
                let mut host = SparseHostSecret(host_module.glwe_secret_alloc_from_infos(&GLWESecretLayout { n, rank: Rank(1) }));
                spec.fill_glwe_secret(plan, &mut host.0)?;
                BE::copy_host_to_view(
                    sk_sparse.data_mut().data_mut(),
                    &host.0.data().data[..BE::scalar_znx_bytes_of(n.into(), 1)],
                );
                *sk_sparse.dist_mut() = *host.0.dist();
            }
            let d2s_infos = switching_layout(n, base2k, Rank(1), b2k, b2k);
            let mut dense_to_sparse = module.glwe_switching_key_alloc_from_infos(&d2s_infos);
            module.glwe_switching_key_encrypt_sk(&mut dense_to_sparse, sk_dense, sk_sparse, source_xe, source_xa, scratch);

            let tsk_infos = layout.tensor_key;
            let mut tensor_key = module.glwe_tensor_key_alloc_from_infos(&tsk_infos);
            module.glwe_tensor_key_encrypt_sk(&mut tensor_key, sk_dense, source_xe, source_xa, scratch);

            let atk_infos = layout.conjugation_key;
            let mut conjugation_key = module.glwe_automorphism_key_alloc_from_infos(&atk_infos);
            module.glwe_automorphism_key_encrypt_sk(&mut conjugation_key, -1, sk_dense, source_xe, source_xa, scratch);

            Self::new(
                plan,
                base2k,
                layout.complex,
                index_keys,
                dense_to_sparse,
                tensor_key,
                conjugation_key,
            )
        })
    }
}

/// Validates the unprepared SHIP key representation against its parameters.
fn validate_material<D: Data, W: ZnxWord>(
    parameters: &ShipKeyParameters,
    index_keys: &[ShipIndexKeys<D, W>],
    dense_to_sparse: &GLWESwitchingKey<D, W>,
    tensor_key: &GLWETensorKey<D, W>,
    conjugation_key: &GLWEAutomorphismKey<D, W>,
) -> Result<()> {
    let plan = &parameters.plan;
    let n = plan.n();
    let base2k = parameters.base2k;
    let mask = mask_layout(plan, base2k.into())?;
    let kk = mask.k.as_usize();
    validate_evaluation_keys(plan, &mask, tensor_key, conjugation_key)?;
    let bases = plan.mux_bases();
    let mask_count = 4 * plan.theta();

    ensure!(
        index_keys.len() == plan.sparse_hamming_weight(),
        "SHIP key set has {} index keys, expected the sparse Hamming weight {}",
        index_keys.len(),
        plan.sparse_hamming_weight()
    );
    for (slot, ik) in index_keys.iter().enumerate() {
        ensure!(
            ik.masks.len() == mask_count,
            "SHIP index {slot} has {} masks, expected {mask_count}",
            ik.masks.len()
        );
        let expected2 = if parameters.complex { mask_count } else { 0 };
        ensure!(
            ik.masks2.len() == expected2,
            "SHIP index {slot} has {} omega_2 masks, expected {expected2}",
            ik.masks2.len()
        );
        for ct in ik.masks.iter().chain(&ik.masks2) {
            ensure!(
                ct.n().as_usize() == n
                    && ct.rank().as_usize() == 1
                    && ct.base2k().as_usize() == base2k
                    && ct.k().as_usize() == kk
                    && ct.log_delta() == plan.log_delta_work(),
                "SHIP index {slot} mask layout does not match the plan (degree {}, rank {}, base2k {}, width {}, scale {})",
                ct.n(),
                ct.rank(),
                ct.base2k(),
                ct.k(),
                ct.log_delta()
            );
        }
        ensure!(
            ik.mux_keys.len() == bases.len(),
            "SHIP index {slot} has {} mux digit positions, expected {}",
            ik.mux_keys.len(),
            bases.len()
        );
        for (position, (group, &b)) in ik.mux_keys.iter().zip(&bases).enumerate() {
            ensure!(
                group.len() == b,
                "SHIP index {slot} digit {position} has {} keys, expected base {b}",
                group.len()
            );
            for mux in group {
                ensure!(
                    mux.key.n().as_usize() == n
                        && mux.key.base2k().as_usize() == base2k
                        && mux.key.rank_in().as_usize() == 2
                        && mux.key.rank_out().as_usize() == 1
                        && mux.key.k().as_usize() >= kk,
                    "SHIP index {slot} digit {position} mux key layout does not match the plan"
                );
            }
        }
    }

    ensure!(
        dense_to_sparse.n().as_usize() == n
            && dense_to_sparse.base2k().as_usize() == base2k
            && dense_to_sparse.rank_in().as_usize() == 1
            && dense_to_sparse.rank_out().as_usize() == 1
            && dense_to_sparse.k().as_usize() >= 2 * base2k,
        "SHIP dense -> sparse key layout does not match the plan"
    );
    ensure!(
        conjugation_key.p() == -1,
        "SHIP conjugation key must use Galois element -1, got {}",
        conjugation_key.p()
    );
    Ok(())
}
