//! Evaluation keys for GBFV bootstrapping, split as CKKS splits its bootstrapping keys.
//!
//! A bootstrapping consumes three kinds of key material, all of the dense secret:
//!
//! - **automorphism keys**, one per Galois element of
//!   [`GBFVBootstrappingSetup::galois_elements`]: those of the SlotToCoeff and CoeffToSlot
//!   stages and those of the scaled trace;
//! - a **tensor (relinearization) key** for the products of the polynomial evaluation;
//! - the **sparse-secret encapsulation** key-switching keys `(denseToSparse, sparseToDense)` of
//!   the inner product (<https://eprint.iacr.org/2022/024>), whose sparse ephemeral secret is
//!   sampled inside [`GBFVBootstrappingSetup::generate_keys`] and never leaves it.
//!
//! ## Layout, unprepared and prepared
//!
//! [`GBFVBootstrappingKeysLayout`] gives the physical layout of every key.
//! [`GBFVBootstrappingSetup::generate_keys`] returns the **unprepared**
//! [`GBFVBootstrappingKeys`], the encrypted keys before preprocessing, the form to serialize or
//! keep in device memory. [`GBFVBootstrappingKeys::prepare`] preprocesses all of them into a
//! [`GBFVBootstrappingKeysPrepared`], which implements [`GBFVBootstrappingKeySource`], the key
//! source the bootstrapping reads its keys through; a key manager that prepares keys lazily can
//! implement that trait itself.
//!
//! ## Security
//!
//! [`GBFVBootstrappingKeysLayout`] implements core's
//! [`ValidateSecurity`](poulpy_core::security::ValidateSecurity), as the CKKS bootstrapping keys
//! do: it lists every key under the secret its samples are encrypted with
//! ([`GBFVBootstrappingSecrets`]), which
//! `keys_layout.validate_security_128(&secrets, &RlweParams)` checks against core's 128-bit
//! table. The validation is opt-in: key generation checks nothing.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt,
};

use anyhow::{Result, ensure};
use poulpy_core::{
    Distribution, GLWEAutomorphismKeyEncryptSk, GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk, GetDistribution,
    GetDistributionMut, ScratchArenaTakeGLWESecret,
    api::{
        GLWEAutomorphismKeyPreparedFactory, GLWESecretSampling, GLWESwitchingKeyPreparedFactory, GLWETensorKeyPreparedFactory,
    },
    layouts::{
        BackendGLWESecret, GGLWEInfos, GGLWEPreparedToBackendRef, GGLWEToBackendRef, GLWEAutomorphismKey,
        GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, GLWEAutomorphismKeyPrepared, GLWEInfos, GLWESwitchingKey,
        GLWESwitchingKeyAlloc, GLWESwitchingKeyDegrees, GLWESwitchingKeyLayout, GLWESwitchingKeyPrepared, GLWETensorKey,
        GLWETensorKeyAlloc, GLWETensorKeyLayout, GLWETensorKeyPrepared, GetAutomorphismKey, GetGaloisElement, GetTensorKey,
        LWEInfos, ModuleCoreAlloc, TorusPrecision, ensure_key_covers,
        prepared::{
            GLWEAutomorphismKeyPreparedBackendRef, GLWEAutomorphismKeyPreparedToBackendRef, GLWETensorKeyPreparedBackendRef,
            GLWETensorKeyPreparedToBackendRef,
        },
    },
    security::{Modulus, SecretSpec, ValidateSecurity},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Data, Module, ScratchArena, ZnxWord},
    source::Source,
};

use crate::{api::GBFVScaledTraceOps, layouts::GBFVBootstrappingSetup, oep::GBFVEncodingImpl};

/// The key source of a GBFV bootstrapping: pipeline-facing access to its **prepared** keys.
///
/// As a [`GetAutomorphismKey`] it answers with the automorphism keys of the stages and of the
/// scaled trace, and as a [`GetTensorKey`] with the tensor key of the polynomial evaluation, so
/// the linear transformations, the scaled trace and the polynomial evaluation take these keys
/// directly; the encapsulation keys of the inner product come from its own lookups, a required
/// `lookup_*` and a provided `get_*` that checks the answer covers the input, as core's key
/// sources split them. The switching key type is associated, so an implementation may back it
/// with any representation and prepare it on the fly. [`GBFVBootstrappingKeysPrepared`] is the
/// eager in-memory source.
pub trait GBFVBootstrappingKeySource<BE: Backend>: GetAutomorphismKey<BE> + GetTensorKey<BE> {
    /// The prepared key-switching key type of the sparse-secret encapsulation.
    type SwitchingKey: GGLWEPreparedToBackendRef<BE> + GGLWEInfos;

    /// Answers with the encapsulation key from the dense secret to the sparse one, for an input of
    /// `k` bits. Which key and which decomposition is the implementor's business.
    fn lookup_dense_to_sparse_key(&self, k: TorusPrecision) -> poulpy_core::Result<&Self::SwitchingKey>;

    /// Answers with the encapsulation key from the sparse secret back to the dense one, for an
    /// input of `k` bits.
    fn lookup_sparse_to_dense_key(&self, k: TorusPrecision) -> poulpy_core::Result<&Self::SwitchingKey>;

    /// The answer to [`Self::lookup_dense_to_sparse_key`], checked to cover an input of `k` bits.
    fn get_dense_to_sparse_key(&self, k: TorusPrecision) -> poulpy_core::Result<&Self::SwitchingKey> {
        let key = self.lookup_dense_to_sparse_key(k)?;
        ensure_key_covers("get_dense_to_sparse_key", key, k)?;
        Ok(key)
    }

    /// The answer to [`Self::lookup_sparse_to_dense_key`], checked to cover an input of `k` bits.
    fn get_sparse_to_dense_key(&self, k: TorusPrecision) -> poulpy_core::Result<&Self::SwitchingKey> {
        let key = self.lookup_sparse_to_dense_key(k)?;
        ensure_key_covers("get_sparse_to_dense_key", key, k)?;
        Ok(key)
    }

    /// The layouts of the keys, which size the scratch of the bootstrapping.
    fn keys_layout(&self) -> &GBFVBootstrappingKeysLayout;
}

/// The layouts of the keys [`GBFVBootstrappingSetup::generate_keys`] generates.
///
/// Key generation uses [`poulpy_core::Noise::ENCRYPTION`] at each key's precision.
#[derive(Clone, PartialEq, Eq)]
pub struct GBFVBootstrappingKeysLayout {
    /// The layouts of the automorphism keys, by Galois element: exactly the elements of
    /// [`GBFVBootstrappingSetup::galois_elements`] at the degree of the secret. Each must cover
    /// the widest ciphertext its key switches.
    pub automorphism_keys: BTreeMap<i64, GLWEAutomorphismKeyLayout>,
    /// The layout of the tensor key of the polynomial evaluation, which must cover the widest
    /// product it relinearizes.
    pub tensor_key: GLWETensorKeyLayout,
    /// The layout of the encapsulation key of the inner product from the dense secret to the
    /// sparse one, sized at the precision the inner product switches at.
    pub dense_to_sparse: GLWESwitchingKeyLayout,
    /// The layout of the encapsulation key from the sparse secret back to the dense one, which
    /// must cover the output of the inner product.
    pub sparse_to_dense: GLWESwitchingKeyLayout,
}

/// The secrets the bootstrapping keys are encrypted under, as [`GBFVBootstrappingKeysLayout`]
/// validates them: the dense application secret and the ephemeral sparse secret of the
/// encapsulation, of Hamming weight
/// [`sparse_hamming_weight`](crate::layouts::GBFVBootstrappingParams::sparse_hamming_weight).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GBFVBootstrappingSecrets {
    /// The secret of the ciphertexts and of every key but the dense-to-sparse one.
    pub dense: SecretSpec,
    /// The secret of the dense-to-sparse key.
    pub sparse: SecretSpec,
}

/// Every key, under the secret its samples are encrypted with, as for the CKKS bootstrapping
/// keys: a switching key's samples are under its output secret, so the automorphism keys, the
/// tensor key and the sparse-to-dense key are under the dense secret, and the dense-to-sparse
/// key under the sparse one.
impl ValidateSecurity for GBFVBootstrappingKeysLayout {
    type Secrets = GBFVBootstrappingSecrets;

    fn moduli(&self, secrets: &GBFVBootstrappingSecrets) -> Vec<Modulus> {
        let dense = secrets.dense;
        let mut moduli: Vec<Modulus> = self
            .automorphism_key_layouts()
            .map(|key| Modulus::of("automorphism key", dense, key))
            .collect();
        moduli.push(Modulus::of("tensor key", dense, &self.tensor_key));
        moduli.push(Modulus::of("dense-to-sparse key", secrets.sparse, &self.dense_to_sparse));
        moduli.push(Modulus::of("sparse-to-dense key", dense, &self.sparse_to_dense));
        moduli
    }
}

impl fmt::Debug for GBFVBootstrappingKeysLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVBootstrappingKeysLayout")
            .field("automorphism_keys", &self.automorphism_keys.len())
            .field(
                "automorphism_key_layouts",
                &self.automorphism_key_layouts().collect::<Vec<_>>(),
            )
            .field("tensor_key", &self.tensor_key)
            .field("dense_to_sparse", &self.dense_to_sparse)
            .field("sparse_to_dense", &self.sparse_to_dense)
            .finish()
    }
}

impl GBFVBootstrappingKeysLayout {
    /// The distinct automorphism key layouts, in the order of their first Galois element.
    pub fn automorphism_key_layouts(&self) -> impl Iterator<Item = &GLWEAutomorphismKeyLayout> {
        let layouts = &self.automorphism_keys;
        layouts
            .values()
            .enumerate()
            .filter(move |&(index, layout)| !layouts.values().take(index).any(|seen| seen == layout))
            .map(|(_, layout)| layout)
    }

    /// The encapsulation key layouts, `denseToSparse` then `sparseToDense`.
    fn switching_key_layouts(&self) -> impl Iterator<Item = &GLWESwitchingKeyLayout> {
        [&self.dense_to_sparse, &self.sparse_to_dense].into_iter()
    }

    /// Scratch of [`GBFVBootstrappingKeys::prepare`] for these layouts: the largest
    /// preparation of a key.
    pub fn prepare_tmp_bytes<BE>(&self, module: &Module<BE>) -> usize
    where
        BE: Backend,
        Module<BE>:
            GLWEAutomorphismKeyPreparedFactory<BE> + GLWETensorKeyPreparedFactory<BE> + GLWESwitchingKeyPreparedFactory<BE>,
    {
        self.automorphism_key_layouts()
            .map(|layout| module.glwe_automorphism_key_prepare_tmp_bytes(layout))
            .chain(
                self.switching_key_layouts()
                    .map(|layout| module.glwe_switching_key_prepare_tmp_bytes(layout)),
            )
            .fold(module.glwe_tensor_key_prepare_tmp_bytes(&self.tensor_key), usize::max)
    }
}

/// The **unprepared** keys of a GBFV bootstrapping: encrypted, not yet preprocessed.
///
/// The form [`GBFVBootstrappingSetup::generate_keys`] produces and the form to serialize or
/// store. [`Self::prepare`] gives the prepared [`GBFVBootstrappingKeysPrepared`], or a caller
/// prepares individual keys on the fly from the parts. Every automorphism key is stored under
/// its Galois element, and every key has the degree and output rank of the others, which
/// [`Self::new`] checks.
pub struct GBFVBootstrappingKeys<D: Data, W: ZnxWord> {
    pub(crate) automorphism_keys: HashMap<i64, GLWEAutomorphismKey<D, W>>,
    pub(crate) tensor_key: GLWETensorKey<D, W>,
    pub(crate) dense_to_sparse: GLWESwitchingKey<D, W>,
    pub(crate) sparse_to_dense: GLWESwitchingKey<D, W>,
}

/// The **prepared** keys of a GBFV bootstrapping, ready for the pipeline: built eagerly by
/// [`GBFVBootstrappingKeys::prepare`], and a [`GBFVBootstrappingKeySource`] on every backend.
pub struct GBFVBootstrappingKeysPrepared<D: Data, BE: Backend> {
    pub(crate) automorphism_keys: HashMap<i64, GLWEAutomorphismKeyPrepared<D, BE>>,
    pub(crate) tensor_key: GLWETensorKeyPrepared<D, BE>,
    pub(crate) dense_to_sparse: GLWESwitchingKeyPrepared<D, BE>,
    pub(crate) sparse_to_dense: GLWESwitchingKeyPrepared<D, BE>,
    keys_layout: GBFVBootstrappingKeysLayout,
}

impl<D: Data, BE: Backend> GBFVBootstrappingKeysPrepared<D, BE> {
    /// The prepared automorphism keys, by Galois element.
    pub fn automorphism_keys(&self) -> &HashMap<i64, GLWEAutomorphismKeyPrepared<D, BE>> {
        &self.automorphism_keys
    }

    /// The prepared tensor key of the polynomial evaluation.
    pub fn tensor_key(&self) -> &GLWETensorKeyPrepared<D, BE> {
        &self.tensor_key
    }

    /// The prepared encapsulation key from the dense secret to the sparse one.
    pub fn dense_to_sparse(&self) -> &GLWESwitchingKeyPrepared<D, BE> {
        &self.dense_to_sparse
    }

    /// The prepared encapsulation key from the sparse secret back to the dense one.
    pub fn sparse_to_dense(&self) -> &GLWESwitchingKeyPrepared<D, BE> {
        &self.sparse_to_dense
    }
}

impl<D: Data, BE: Backend> GetAutomorphismKey<BE> for GBFVBootstrappingKeysPrepared<D, BE>
where
    GLWEAutomorphismKeyPrepared<D, BE>: GLWEAutomorphismKeyPreparedToBackendRef<BE>,
{
    fn lookup_automorphism_key(
        &self,
        p: i64,
        k: TorusPrecision,
    ) -> poulpy_core::Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE>> {
        self.automorphism_keys.lookup_automorphism_key(p, k)
    }
}

impl<D: Data, BE: Backend> GetTensorKey<BE> for GBFVBootstrappingKeysPrepared<D, BE>
where
    GLWETensorKeyPrepared<D, BE>: GLWETensorKeyPreparedToBackendRef<BE>,
{
    fn lookup_tensor_key(&self, k: TorusPrecision) -> poulpy_core::Result<GLWETensorKeyPreparedBackendRef<'_, BE>> {
        self.tensor_key.lookup_tensor_key(k)
    }
}

impl<D: Data, BE: Backend> GBFVBootstrappingKeySource<BE> for GBFVBootstrappingKeysPrepared<D, BE>
where
    GLWEAutomorphismKeyPrepared<D, BE>: GLWEAutomorphismKeyPreparedToBackendRef<BE> + GGLWEInfos,
    GLWETensorKeyPrepared<D, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
    GLWESwitchingKeyPrepared<D, BE>: GGLWEPreparedToBackendRef<BE> + GGLWEInfos,
{
    type SwitchingKey = GLWESwitchingKeyPrepared<D, BE>;

    fn lookup_dense_to_sparse_key(&self, _k: TorusPrecision) -> poulpy_core::Result<&Self::SwitchingKey> {
        Ok(&self.dense_to_sparse)
    }

    fn lookup_sparse_to_dense_key(&self, _k: TorusPrecision) -> poulpy_core::Result<&Self::SwitchingKey> {
        Ok(&self.sparse_to_dense)
    }

    fn keys_layout(&self) -> &GBFVBootstrappingKeysLayout {
        &self.keys_layout
    }
}

impl<D: Data, W: ZnxWord> GBFVBootstrappingKeys<D, W> {
    /// The keys of a bootstrapping from their parts: the automorphism keys by Galois element, the
    /// tensor key of the polynomial evaluation and the encapsulation keys from the dense secret
    /// to the sparse one and back.
    ///
    /// # Errors
    ///
    /// When an automorphism key is stored under another Galois element than its own, or a key
    /// has another degree or output rank than the tensor key.
    pub fn new(
        automorphism_keys: HashMap<i64, GLWEAutomorphismKey<D, W>>,
        tensor_key: GLWETensorKey<D, W>,
        dense_to_sparse: GLWESwitchingKey<D, W>,
        sparse_to_dense: GLWESwitchingKey<D, W>,
    ) -> Result<Self>
    where
        GLWEAutomorphismKey<D, W>: GetGaloisElement + GGLWEInfos,
        GLWETensorKey<D, W>: GGLWEInfos,
        GLWESwitchingKey<D, W>: GGLWEInfos,
    {
        const OP: &str = "gbfv bootstrapping keys";
        ensure!(
            automorphism_keys.iter().all(|(&p, key)| key.p() == p),
            "{OP}: an automorphism key is stored under another Galois element than its own"
        );
        let (n, rank) = (tensor_key.n(), tensor_key.rank_out());
        let matches = |key: &dyn GGLWEInfos| key.n() == n && key.rank_out() == rank;
        ensure!(
            automorphism_keys.values().all(|key| matches(key)) && matches(&dense_to_sparse) && matches(&sparse_to_dense),
            "{OP}: a key has another degree or output rank than the tensor key"
        );
        Ok(Self {
            automorphism_keys,
            tensor_key,
            dense_to_sparse,
            sparse_to_dense,
        })
    }

    /// The automorphism keys, by Galois element.
    pub fn automorphism_keys(&self) -> &HashMap<i64, GLWEAutomorphismKey<D, W>> {
        &self.automorphism_keys
    }

    /// The tensor (relinearization) key of the polynomial evaluation.
    pub fn tensor_key(&self) -> &GLWETensorKey<D, W> {
        &self.tensor_key
    }

    /// The encapsulation key from the dense secret to the sparse one.
    pub fn dense_to_sparse(&self) -> &GLWESwitchingKey<D, W> {
        &self.dense_to_sparse
    }

    /// The encapsulation key from the sparse secret back to the dense one.
    pub fn sparse_to_dense(&self) -> &GLWESwitchingKey<D, W> {
        &self.sparse_to_dense
    }

    /// The layouts of the keys, which the prepared keys keep.
    fn keys_layout(&self) -> GBFVBootstrappingKeysLayout
    where
        GLWEAutomorphismKey<D, W>: GGLWEInfos,
        GLWETensorKey<D, W>: GGLWEInfos,
        GLWESwitchingKey<D, W>: GGLWEInfos,
    {
        GBFVBootstrappingKeysLayout {
            automorphism_keys: self
                .automorphism_keys
                .iter()
                .map(|(&galois, key)| (galois, key.gglwe_layout().into()))
                .collect(),
            tensor_key: self.tensor_key.gglwe_layout().into(),
            dense_to_sparse: self.dense_to_sparse.gglwe_layout().into(),
            sparse_to_dense: self.sparse_to_dense.gglwe_layout().into(),
        }
    }

    /// The scratch [`Self::prepare`] takes: the largest preparation of a key of the set.
    pub fn prepare_tmp_bytes<BE>(&self, module: &Module<BE>) -> usize
    where
        BE: Backend<ZnxWord = W>,
        GLWEAutomorphismKey<D, W>: GGLWEInfos,
        GLWETensorKey<D, W>: GGLWEInfos,
        GLWESwitchingKey<D, W>: GGLWEInfos,
        Module<BE>:
            GLWEAutomorphismKeyPreparedFactory<BE> + GLWETensorKeyPreparedFactory<BE> + GLWESwitchingKeyPreparedFactory<BE>,
    {
        self.automorphism_keys
            .values()
            .map(|key| module.glwe_automorphism_key_prepare_tmp_bytes(key))
            .chain(
                [&self.dense_to_sparse, &self.sparse_to_dense]
                    .into_iter()
                    .map(|key| module.glwe_switching_key_prepare_tmp_bytes(key)),
            )
            .fold(module.glwe_tensor_key_prepare_tmp_bytes(&self.tensor_key), usize::max)
    }

    /// Preprocesses every key into a [`GBFVBootstrappingKeysPrepared`]. `scratch` holds
    /// [`Self::prepare_tmp_bytes`], at most [`GBFVBootstrappingKeysLayout::prepare_tmp_bytes`]
    /// of the layouts the keys were generated at.
    ///
    /// # Errors
    ///
    /// Before preparing any key, when `scratch` is below [`Self::prepare_tmp_bytes`].
    pub fn prepare<BE>(
        &self,
        module: &Module<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>>
    where
        BE: Backend<ZnxWord = W>,
        GLWEAutomorphismKey<D, W>: GGLWEToBackendRef<BE> + GetGaloisElement + GGLWEInfos,
        GLWETensorKey<D, W>: GGLWEToBackendRef<BE> + GGLWEInfos,
        GLWESwitchingKey<D, W>: GGLWEToBackendRef<BE> + GLWESwitchingKeyDegrees + GGLWEInfos,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + GLWEAutomorphismKeyPreparedFactory<BE>
            + GLWETensorKeyPreparedFactory<BE>
            + GLWESwitchingKeyPreparedFactory<BE>,
    {
        ensure!(
            scratch.available() >= self.prepare_tmp_bytes(module),
            "gbfv bootstrapping keys preparation: scratch below its query"
        );
        let mut automorphism_keys = HashMap::with_capacity(self.automorphism_keys.len());
        for (&p, key) in &self.automorphism_keys {
            let mut prepared = module.glwe_automorphism_key_prepared_alloc_from_infos(key);
            module.glwe_automorphism_key_prepare(&mut prepared, key, scratch);
            automorphism_keys.insert(p, prepared);
        }
        let mut tensor_key = module.glwe_tensor_key_prepared_alloc_from_infos(&self.tensor_key);
        module.glwe_tensor_key_prepare(&mut tensor_key, &self.tensor_key, scratch);
        let mut prepare_switching = |key: &GLWESwitchingKey<D, W>| {
            let mut prepared = module.glwe_switching_key_prepared_alloc_from_infos(key);
            module.glwe_switching_key_prepare(&mut prepared, key, scratch);
            prepared
        };
        let dense_to_sparse = prepare_switching(&self.dense_to_sparse);
        let sparse_to_dense = prepare_switching(&self.sparse_to_dense);
        Ok(GBFVBootstrappingKeysPrepared {
            automorphism_keys,
            tensor_key,
            dense_to_sparse,
            sparse_to_dense,
            keys_layout: self.keys_layout(),
        })
    }
}

impl<BE: GBFVEncodingImpl> GBFVBootstrappingSetup<BE> {
    /// Scratch of [`Self::generate_keys`] for the layouts `layout`: the largest of the encryption
    /// of each automorphism key, of the tensor key, and of each encapsulation key beside their
    /// sparse secret.
    pub fn generate_keys_tmp_bytes(&self, module: &Module<BE>, layout: &GBFVBootstrappingKeysLayout) -> usize
    where
        Module<BE>: GLWEAutomorphismKeyEncryptSk<BE> + GLWETensorKeyEncryptSk<BE> + GLWESwitchingKeyEncryptSk<BE>,
    {
        let (n, rank) = (
            layout.dense_to_sparse.n.as_usize(),
            layout.dense_to_sparse.rank_out.as_usize(),
        );
        let sparse_secret: usize = BE::scratch_aligned(BE::scalar_znx_bytes_of(n, rank));
        let encapsulation: usize = module
            .glwe_switching_key_encrypt_sk_tmp_bytes(&layout.dense_to_sparse)
            .max(module.glwe_switching_key_encrypt_sk_tmp_bytes(&layout.sparse_to_dense))
            .checked_add(sparse_secret)
            .expect("gbfv bootstrapping keys: scratch size overflows usize");
        layout
            .automorphism_key_layouts()
            .map(|key_layout| module.glwe_automorphism_key_encrypt_sk_tmp_bytes(key_layout))
            .fold(module.glwe_tensor_key_encrypt_sk_tmp_bytes(&layout.tensor_key), usize::max)
            .max(encapsulation)
    }

    /// Generates the **unprepared** [`GBFVBootstrappingKeys`] of the dense secret `sk` at the
    /// layouts `layout`.
    ///
    /// The keys are encrypted but not preprocessed: call [`GBFVBootstrappingKeys::prepare`],
    /// or prepare them on the fly, before bootstrapping. In order, from `source_xe` and
    /// `source_xa`:
    /// - the automorphism keys, by increasing Galois element, those of
    ///   [`Self::galois_elements`] at the degree of `sk`;
    /// - the tensor key;
    /// - the encapsulation keys, `denseToSparse` then `sparseToDense`, after a fresh sparse
    ///   ternary secret of the Hamming weight `params.sparse_hamming_weight` over the whole ring
    ///   is sampled from `source_xs`, Magma's `SKGen(: h := sparse_h)`: each is one core
    ///   `glwe_switching_key_encrypt_sk`.
    ///
    /// The sparse secret lives only in `scratch`, never leaves this call and is tagged
    /// [`Distribution::ENCAPSULATED`]. `scratch` holds
    /// [`Self::generate_keys_tmp_bytes`] and is wiped before returning.
    ///
    /// # Errors
    ///
    /// Before any draw, when `sk` is not set or its degree is not a power of two between `dim`
    /// and the module degree; when the automorphism key layouts are not exactly those of the
    /// Galois elements of [`Self::galois_elements`] at that degree; when a key layout has
    /// another degree or rank than `sk`; when the
    /// sparse Hamming weight is zero or above the degree of `sk`; and when `scratch` is below
    /// [`Self::generate_keys_tmp_bytes`].
    #[expect(
        clippy::too_many_arguments,
        reason = "key generation takes the module, the secret, the layout, three sources and a scratch arena"
    )]
    pub fn generate_keys(
        &self,
        module: &Module<BE>,
        sk: &BackendGLWESecret<BE>,
        layout: &GBFVBootstrappingKeysLayout,
        source_xs: &mut Source,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVBootstrappingKeys<BE::OwnedBuf, BE::ZnxWord>>
    where
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + ModuleN
            + GBFVScaledTraceOps<BE>
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWETensorKeyEncryptSk<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWESecretSampling<BE>,
    {
        const OP: &str = "gbfv bootstrapping keys";
        ensure!(*sk.dist() != Distribution::NONE, "{OP}: the secret is not set");
        let n: usize = sk.n().as_usize();
        ensure!(
            n.is_power_of_two() && self.params().dim <= n && n <= module.n(),
            "{OP}: the secret's degree must be a power of two between the dimension and the module degree"
        );
        let galois: BTreeSet<i64> = self.galois_elements(module, sk.n()).into_iter().collect();
        ensure!(
            layout.automorphism_keys.keys().eq(&galois),
            "{OP}: the automorphism key layouts must be exactly those of the Galois elements of the setup"
        );
        let matches_secret = |key: &dyn GGLWEInfos| key.n() == sk.n() && key.rank_out() == sk.rank();
        ensure!(
            layout.automorphism_keys.values().all(|key| matches_secret(key))
                && matches_secret(&layout.tensor_key)
                && layout
                    .switching_key_layouts()
                    .all(|key| matches_secret(key) && key.rank_in() == sk.rank()),
            "{OP}: a key layout's degree or ranks differ from the secret's"
        );
        let hamming_weight: usize = self.params().sparse_hamming_weight;
        ensure!(
            (1..=n).contains(&hamming_weight),
            "{OP}: the sparse secret's Hamming weight must be in 1..=n"
        );
        let bytes: usize = self.generate_keys_tmp_bytes(module, layout);
        ensure!(scratch.available() >= bytes, "{OP}: scratch below its query");

        let mut automorphism_keys = HashMap::with_capacity(layout.automorphism_keys.len());
        for (&p, key_layout) in &layout.automorphism_keys {
            let mut key = module.glwe_automorphism_key_alloc_from_infos(key_layout);
            module.glwe_automorphism_key_encrypt_sk(&mut key, p, sk, source_xe, source_xa, scratch);
            automorphism_keys.insert(p, key);
        }
        let mut tensor_key = module.glwe_tensor_key_alloc_from_infos(&layout.tensor_key);
        module.glwe_tensor_key_encrypt_sk(&mut tensor_key, sk, source_xe, source_xa, scratch);
        // The encapsulation keys, under a sparse secret that lives only in the arena.
        let (dense_to_sparse, sparse_to_dense) = {
            let (mut sk_sparse, mut rest) = scratch.borrow().take_glwe_secret_scratch(sk.n(), sk.rank());
            module.glwe_secret_fill_ternary_hw(&mut sk_sparse, hamming_weight, source_xs);
            *sk_sparse.dist_mut() = Distribution::ENCAPSULATED("sparse-encapsulation");
            let mut dense_to_sparse = module.glwe_switching_key_alloc_from_infos(&layout.dense_to_sparse);
            module.glwe_switching_key_encrypt_sk(&mut dense_to_sparse, sk, &sk_sparse, source_xe, source_xa, &mut rest);
            let mut sparse_to_dense = module.glwe_switching_key_alloc_from_infos(&layout.sparse_to_dense);
            module.glwe_switching_key_encrypt_sk(&mut sparse_to_dense, &sk_sparse, sk, source_xe, source_xa, &mut rest);
            (dense_to_sparse, sparse_to_dense)
        };
        scratch.wipe(bytes);
        Ok(GBFVBootstrappingKeys {
            automorphism_keys,
            tensor_key,
            dense_to_sparse,
            sparse_to_dense,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use poulpy_core::{
        CoreError, Distribution,
        layouts::{
            Base2K, Degree, Dnum, GLWEAutomorphismKeyLayout, GLWESwitchingKeyLayout, GLWETensorKeyLayout, Rank, TorusPrecision,
        },
        security::{RlweParams, SecretSpec, ValidateSecurity},
    };

    use super::{GBFVBootstrappingKeysLayout, GBFVBootstrappingSecrets};

    /// Keys of the Magma-parameter shape at `N = 2^14`: dense keys of 5 digits of 68 bits and a
    /// guard digit (408 bits), the dense-to-sparse key of 3 digits of 17 bits and a guard digit
    /// (68 bits), the dense keys of `dense_digits` digits and the dense-to-sparse key of
    /// `sparse_digits`.
    fn keys(dense_digits: u32, sparse_digits: u32) -> GBFVBootstrappingKeysLayout {
        let (n, base2k, rank) = (Degree(1 << 14), Base2K(17), Rank(1));
        let digit = TorusPrecision(68);
        let automorphism = GLWEAutomorphismKeyLayout {
            n,
            base2k,
            dnum: Dnum(dense_digits),
            k_aux: digit,
            rank,
            k_digit: digit,
        };
        let switching = |dnum: u32, k_digit: TorusPrecision| GLWESwitchingKeyLayout {
            n,
            base2k,
            dnum: Dnum(dnum),
            k_aux: k_digit,
            rank_in: rank,
            rank_out: rank,
            k_digit,
            k_offset: TorusPrecision(0),
        };
        GBFVBootstrappingKeysLayout {
            automorphism_keys: BTreeMap::from([(5, automorphism), (25, automorphism)]),
            tensor_key: GLWETensorKeyLayout {
                n,
                base2k,
                dnum: Dnum(dense_digits),
                k_aux: digit,
                rank,
                k_digit: digit,
            },
            dense_to_sparse: switching(sparse_digits, TorusPrecision(17)),
            sparse_to_dense: switching(dense_digits, digit),
        }
    }

    /// The Magma-parameter keys validate at 128 bits under ternary secrets of weight 1024 and 32
    /// (bounds of 424 and 77 bits), each key under its own secret; a dense key or a
    /// dense-to-sparse key one digit wider is refused, naming it.
    #[test]
    fn keys_validate_under_their_secrets() {
        let secrets = GBFVBootstrappingSecrets {
            dense: SecretSpec::new(1 << 14, Distribution::TernaryFixed(1024)),
            sparse: SecretSpec::new(1 << 14, Distribution::TernaryFixed(32)),
        };
        let moduli = keys(5, 3).moduli(&secrets);
        let listed: Vec<(&str, usize)> = moduli.iter().map(|m| (m.what, m.log_q)).collect();
        assert_eq!(
            listed,
            [
                ("automorphism key", 408),
                ("tensor key", 408),
                ("dense-to-sparse key", 68),
                ("sparse-to-dense key", 408)
            ]
        );
        assert_eq!(keys(5, 3).validate_security_128(&secrets, &RlweParams), Ok(()));
        let exceeded = |layout: GBFVBootstrappingKeysLayout| match layout.validate_security_128(&secrets, &RlweParams) {
            Err(CoreError::SecurityBoundExceeded { what, .. }) => what,
            other => panic!("accepted or refused otherwise: {other:?}"),
        };
        assert_eq!(exceeded(keys(6, 3)), "automorphism key");
        assert_eq!(exceeded(keys(5, 4)), "dense-to-sparse key");
    }

    /// The layouts compare by value, and their `Debug` counts the automorphism keys and prints
    /// each distinct layout once.
    #[test]
    fn layouts_compare_and_print_bounded() {
        assert_eq!(keys(5, 3), keys(5, 3));
        assert_ne!(keys(5, 3), keys(6, 3));
        let printed: String = format!("{:?}", keys(5, 3));
        assert!(printed.contains("automorphism_keys: 2"), "{printed}");
        assert_eq!(printed.matches("GLWEAutomorphismKeyLayout").count(), 1, "{printed}");
    }
}
