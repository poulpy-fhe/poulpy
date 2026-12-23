//! Evaluation keys for CKKS bootstrapping.
//!
//! The bootstrapping pipelines consume four kinds of key material:
//!
//! - **rotation (automorphism) keys** for the two homomorphic DFTs — the union
//!   of the Galois elements of `CoeffsToSlots` (incl. the optional high-precision
//!   bypass) and `SlotsToCoeffs`;
//! - a **conjugation key** (Galois element `−1`) for the split `CoeffsToSlots`;
//! - a **tensor (relinearization) key** for EvalMod's `ct×ct` squaring, on the ring
//!   the plan runs EvalMod on;
//! - optionally, one **first-factor key** per distinct rotation of the raise secret in the first
//!   `CoeffsToSlots` factor, when the plan leaves that factor to the modulus
//!   raise ([`DFTPlan::with_first_factor_on_raise`](crate::layouts::DFTPlan::with_first_factor_on_raise));
//! - optionally, the **sparse-secret encapsulation** key-switching keys
//!   (`denseToSparse`, `sparseToDense`; <https://eprint.iacr.org/2022/024>),
//!   whose sparse ephemeral secret is sampled by
//!   [`BootstrappingContextPrepared::generate_keys`] and may be retained by capture.
//! - with EvalMod on the conjugate-invariant ring, the **trace** and **embedding**
//!   keys there and back.
//!
//! ## Unprepared vs prepared
//!
//! [`BootstrappingContextPrepared::generate_keys`] returns an **unprepared**
//! [`BootstrappingKeySet`] — the encrypted, *not yet preprocessed* keys. Keys are
//! kept unprepared on purpose: the unprepared form is what one serializes to send
//! online, and on accelerators (GPU) it is what lives in device memory, prepared
//! on the fly right before use.
//! It implements [`WriterTo`], and [`ReaderFrom`] into the set
//! [`BootstrappingPlan::alloc_keys`] allocates.
//!
//! [`BootstrappingKeySet::prepare`] produces a **prepared**
//! [`BootstrappingKeysPrepared`] bundle (everything preprocessed up front) for the
//! straightforward CPU path. [`BootstrappingKeysPrepared`] implements
//! [`BootstrappingKeys`], the pipeline-facing access trait; a custom key manager
//! (lazy / streaming / on-the-fly-prepared) can implement [`BootstrappingKeys`]
//! directly instead of materializing the whole bundle.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    io::{self, Read, Write},
};

use anyhow::Result;
use poulpy_core::{
    GGLWEBytesOf, GLWEAutomorphismKeyEncryptSk, GLWEBytesOf, GLWECIKeyEncryptSk, GLWESwitchingKeyEncryptSk,
    GLWETensorKeyEncryptSk, ScratchArenaTakeGGLWE, ScratchArenaTakeGLWESecret,
    api::{
        GLWEAutomorphismKeyPreparedFactory, GLWECIKeyPreparedFactory, GLWESwitchingKeyPreparedFactory,
        GLWETensorKeyPreparedFactory,
    },
    layouts::{
        BackendGLWESecret, Degree, GGLWEBackendRef, GGLWEInfos, GGLWELayout, GGLWEPreparedToBackendMut,
        GGLWEPreparedToBackendRef, GGLWEToBackendRef, GGLWEViewMut, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc,
        GLWEAutomorphismKeyLayout, GLWEAutomorphismKeyPrepared, GLWECIEmbedKey, GLWECIEmbedKeyAlloc, GLWECIEmbedKeyPrepared,
        GLWECIKeyPrepared, GLWECITraceKey, GLWECITraceKeyAlloc, GLWECITraceKeyPrepared, GLWEInfos, GLWESecretBackendRef,
        GLWESecretToBackendRef, GLWESwitchingKey, GLWESwitchingKeyAlloc, GLWESwitchingKeyDegrees, GLWESwitchingKeyDegreesMut,
        GLWESwitchingKeyLayout, GLWESwitchingKeyPrepared, GLWETensorKey, GLWETensorKeyAlloc, GLWETensorKeyLayout,
        GLWETensorKeyPrepared, GetAutomorphismKey, GetGaloisElement, GetTensorKey, LWEInfos, ModuleCoreAlloc, TorusPrecision,
        check_automorphism_key_map, galois_at,
        prepared::{
            GLWEAutomorphismKeyPreparedBackendRef, GLWEAutomorphismKeyPreparedToBackendRef, GLWETensorKeyPreparedToBackendRef,
        },
        read_automorphism_key_map, read_galois_map, write_galois_map,
    },
    security::{Modulus, SecretDescription, ValidateSecurity},
};
use poulpy_hal::{
    api::{VecZnxAutomorphism, VecZnxSwitchRing},
    layouts::{
        Backend, ConjugateInvariant, CopyToHost, CyclotomicOrder, Data, HostDataMut, HostDataRef, Module, ReaderFrom,
        ScratchArena, Standard, WriterTo, ZnxWord, scalar_znx_as_vec_znx_backend_mut_from_mut,
        scalar_znx_as_vec_znx_backend_ref_from_ref,
    },
    source::Source,
};

use crate::{
    CKKSCompositionError,
    layouts::{BootstrappingContextPrepared, BootstrappingPlan, EvalModRing},
};
use poulpy_core::api::{GLWESecretSampling, TransferInto};
use poulpy_core::{Distribution, GetDistribution, GetDistributionMut};

/// Pipeline-facing access to the **prepared** keys of the linear stages of a CKKS
/// bootstrap: the raise and the homomorphic transforms, which every bootstrap runs
/// beside EvalMod.
///
/// The key types are associated (not fixed to a backend buffer), so an implementation
/// is free to back them with any data representation and to prepare them lazily / on
/// the fly. [`BootstrappingKeysPrepared`] is the eager in-memory implementation.
///
/// As a [`GetAutomorphismKey`] it answers with the rotation keys of the homomorphic DFT
/// stages, Galois element `−1` among them, so a DFT operation takes these keys directly.
pub trait BootstrappingLinearKeys<BE: Backend>: GetAutomorphismKey<BE> {
    /// The prepared key-switching key type for sparse-secret encapsulation.
    type SwitchingKey: GGLWEPreparedToBackendRef<BE> + GGLWEInfos;

    /// Logarithmic gap of the secret used to generate the encapsulation and return keys.
    /// Report zero for a full-degree secret or no encapsulation. Extra return keys are allowed.
    fn log_secret_gap(&self) -> usize;

    /// Sparse-secret encapsulation keys `(denseToSparse, sparseToDense)`, or
    /// `None` when the trick is disabled. There is no `sparseToDense` key when
    /// the first `CoeffsToSlots` factor is applied on the raise, whose keys
    /// switch to the dense secret instead.
    fn encapsulation_keys(&self) -> Option<(&Self::SwitchingKey, Option<&Self::SwitchingKey>)>;

    /// Key of the diagonal of Galois element `galois` (see [`poulpy_core::layouts::galois_parts`]) of a
    /// first `CoeffsToSlots` factor left to the modulus raise: a switching key with a
    /// row offset from the rotated raise secret to the dense one (see
    /// [`BootstrappingKeysLayout::first_factor_key`]). A grouped raise requests only the representatives
    /// in [`BootstrappingPlan::first_factor_galois`]. None by default.
    fn first_factor_key(&self, _galois: i64) -> Option<&Self::SwitchingKey> {
        None
    }

    /// Layouts of these keys, against whose scratch query the bootstrap checks its
    /// arena at entry, or `None`, the default, to leave the arena unchecked. When
    /// supplied, the first-factor layout must match every requested representative.
    fn keys_layout(&self) -> Option<&BootstrappingKeysLayout> {
        None
    }
}

/// The prepared keys of a CKKS bootstrap: the [linear keys](BootstrappingLinearKeys) and
/// EvalMod's relinearization key, on the ring the plan runs EvalMod on, with the conversion
/// keys on the conjugate-invariant ring. A key of the other ring is `None`, and a bootstrap
/// refuses the absence of one it reads.
pub trait BootstrappingKeys<BE: Backend>: BootstrappingLinearKeys<BE> {
    /// The prepared tensor (relinearization) key type for EvalMod on the standard ring.
    type TensorKey: GetTensorKey<BE>;

    /// The prepared tensor (relinearization) key type for EvalMod on the conjugate-invariant ring.
    type CITensorKey: GetTensorKey<BE, ConjugateInvariant>;

    /// The prepared trace key type, from `s(X²)` to the embedded CI secret.
    type TraceKey: GGLWEPreparedToBackendRef<BE> + GGLWEInfos;

    /// The prepared embedding key type, from the embedded CI secret to `s(X²)`.
    type EmbedKey: GGLWEPreparedToBackendRef<BE> + GGLWEInfos;

    /// Relinearization (tensor) key for EvalMod's `ct×ct` squaring on the standard ring,
    /// covering the widest ciphertext EvalMod relinearizes.
    fn tensor_key(&self) -> Option<&Self::TensorKey>;

    /// Relinearization (tensor) key for EvalMod on the conjugate-invariant ring, covering
    /// the widest ciphertext EvalMod relinearizes.
    fn ci_tensor_key(&self) -> Option<&Self::CITensorKey>;

    /// Trace and embedding keys of degree `2N`, with EvalMod on the conjugate-invariant ring.
    fn conversion_keys(&self) -> Option<(&Self::TraceKey, &Self::EmbedKey)>;
}

/// Switching keys for the same ephemeral secret and the gap used to sample it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncapsulationKeys<K> {
    /// Switches from the dense secret to the sparse secret.
    pub dense_to_sparse: K,
    /// Switches back unless the first factor on the raise supplies the return keys.
    pub sparse_to_dense: Option<K>,
    log_secret_gap: usize,
}

impl<K> EncapsulationKeys<K> {
    /// The [secret gap](BootstrappingPlan::log_secret_gap) used for these keys.
    pub fn log_secret_gap(&self) -> usize {
        self.log_secret_gap
    }

    fn map<T>(&self, mut prepare: impl FnMut(&K) -> T) -> EncapsulationKeys<T> {
        EncapsulationKeys {
            dense_to_sparse: prepare(&self.dense_to_sparse),
            sparse_to_dense: self.sparse_to_dense.as_ref().map(prepare),
            log_secret_gap: self.log_secret_gap,
        }
    }
}

/// The **unprepared** bootstrapping keys: encrypted but not yet preprocessed.
///
/// This is the form produced by [`BootstrappingContextPrepared::generate_keys`] and the
/// form to serialize / store (incl. GPU device memory). Generic over the key data
/// buffer `D` (backend agnostic). Call [`Self::prepare`] to obtain the prepared
/// [`BootstrappingKeysPrepared`] the pipeline consumes, or prepare individual keys
/// on the fly.
pub struct BootstrappingKeySet<D: Data, W: ZnxWord> {
    /// Rotation keys indexed by Galois element (the engine-wide convention),
    /// conjugation (`−1`) among them.
    pub rotation_keys: HashMap<i64, GLWEAutomorphismKey<D, W>>,
    /// Relinearization (tensor) key for EvalMod on the standard ring, covering its widest ciphertext.
    pub tensor_key: Option<GLWETensorKey<D, W>>,
    /// Relinearization (tensor) key for EvalMod on the conjugate-invariant ring, covering its
    /// widest ciphertext.
    pub ci_tensor_key: Option<GLWETensorKey<D, W, ConjugateInvariant>>,
    /// Switching keys and secret gap for sparse-secret encapsulation, when enabled.
    pub encapsulation_keys: Option<EncapsulationKeys<GLWESwitchingKey<D, W>>>,
    /// First-factor keys by the Galois element of their diagonal, possibly none: switching keys from
    /// the rotated raise secret (the sparse one under encapsulation) to the
    /// dense one, see [`BootstrappingKeysLayout::first_factor_key`].
    pub first_factor_keys: HashMap<i64, GLWESwitchingKey<D, W>>,
    /// Trace and embedding keys of degree `2N` with EvalMod on the conjugate-invariant ring.
    pub conversion_keys: Option<(GLWECITraceKey<D, W>, GLWECIEmbedKey<D, W>)>,
}

/// The **prepared** (preprocessed) bootstrapping keys, ready for the pipeline.
///
/// Generic over the key data buffer `D`; implements [`BootstrappingKeys`]. Built
/// eagerly by [`BootstrappingKeySet::prepare`]. The plan's ring says which tensor key a
/// run reads: a single generic impl cannot serve both rings otherwise.
pub struct BootstrappingKeysPrepared<D: Data, BE: Backend> {
    /// Prepared rotation keys indexed by Galois element, conjugation among them.
    pub rotation_keys: HashMap<i64, GLWEAutomorphismKeyPrepared<D, BE>>,
    /// Prepared relinearization (tensor) key for EvalMod on the standard ring, covering its
    /// widest ciphertext.
    pub tensor_key: Option<GLWETensorKeyPrepared<D, BE>>,
    /// Prepared relinearization (tensor) key for EvalMod on the conjugate-invariant ring,
    /// covering its widest ciphertext.
    pub ci_tensor_key: Option<GLWETensorKeyPrepared<D, BE, ConjugateInvariant>>,
    /// Prepared switching keys and secret gap for sparse-secret encapsulation, when enabled.
    pub encapsulation_keys: Option<EncapsulationKeys<GLWESwitchingKeyPrepared<D, BE>>>,
    /// Prepared first-factor keys by the Galois element of their diagonal, possibly none.
    /// Replacements must preserve the layout recorded at preparation.
    pub first_factor_keys: HashMap<i64, GLWESwitchingKeyPrepared<D, BE>>,
    /// Prepared trace and embedding keys, with EvalMod on the conjugate-invariant ring.
    pub conversion_keys: Option<(GLWECITraceKeyPrepared<D, BE>, GLWECIEmbedKeyPrepared<D, BE>)>,
    /// The layouts of these keys, read once at preparation: every step checks its arena against them, and a key
    /// replaced later does not update them.
    pub(crate) keys_layout: Option<BootstrappingKeysLayout>,
}

impl<D: Data, BE: Backend> BootstrappingKeysPrepared<D, BE>
where
    GLWEAutomorphismKeyPrepared<D, BE>: GLWEAutomorphismKeyPreparedToBackendRef<BE>,
    GLWESwitchingKeyPrepared<D, BE>: GGLWEPreparedToBackendRef<BE> + GGLWEInfos,
{
    /// The layouts of the keys of this bundle, `None` without a tensor key.
    fn read_keys_layout(&self) -> Option<BootstrappingKeysLayout> {
        let tensor_key = match (&self.tensor_key, &self.ci_tensor_key) {
            (Some(key), _) => key.gglwe_layout(),
            (None, Some(key)) => key.gglwe_layout(),
            (None, None) => return None,
        };
        let rotation_keys = self
            .rotation_keys
            .iter()
            .map(|(&p, key)| (p, key.gglwe_layout().into()))
            .collect();
        let switching = |key: &GLWESwitchingKeyPrepared<D, BE>| GLWESwitchingKeyLayout::from(key.gglwe_layout());
        Some(BootstrappingKeysLayout {
            rotation_keys,
            tensor_key: tensor_key.into(),
            encapsulation: self.encapsulation_keys.as_ref().map(|keys| EncapsulationKeysLayout {
                dense_to_sparse: switching(&keys.dense_to_sparse),
                sparse_to_dense: keys.sparse_to_dense.as_ref().map(switching),
            }),
            first_factor_key: self.first_factor_keys.values().next().map(switching),
            conversion_keys: self
                .conversion_keys
                .as_ref()
                .map(|(trace, embed)| (trace.gglwe_layout().into(), embed.gglwe_layout().into())),
        })
    }
}

impl<D: Data, BE: Backend> GetAutomorphismKey<BE> for BootstrappingKeysPrepared<D, BE>
where
    GLWEAutomorphismKeyPrepared<D, BE>: GLWEAutomorphismKeyPreparedToBackendRef<BE>,
{
    fn lookup_automorphism_key(
        &self,
        p: i64,
        k: TorusPrecision,
    ) -> poulpy_core::Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE>> {
        self.rotation_keys.lookup_automorphism_key(p, k)
    }
}

impl<D: Data, BE: Backend> BootstrappingLinearKeys<BE> for BootstrappingKeysPrepared<D, BE>
where
    GLWEAutomorphismKeyPrepared<D, BE>: GLWEAutomorphismKeyPreparedToBackendRef<BE>,
    GLWESwitchingKeyPrepared<D, BE>: GGLWEPreparedToBackendRef<BE> + GGLWEInfos,
{
    type SwitchingKey = GLWESwitchingKeyPrepared<D, BE>;

    fn log_secret_gap(&self) -> usize {
        self.encapsulation_keys.as_ref().map_or(0, EncapsulationKeys::log_secret_gap)
    }

    fn encapsulation_keys(&self) -> Option<(&Self::SwitchingKey, Option<&Self::SwitchingKey>)> {
        self.encapsulation_keys
            .as_ref()
            .map(|keys| (&keys.dense_to_sparse, keys.sparse_to_dense.as_ref()))
    }

    fn first_factor_key(&self, galois: i64) -> Option<&Self::SwitchingKey> {
        self.first_factor_keys.get(&galois)
    }

    fn keys_layout(&self) -> Option<&BootstrappingKeysLayout> {
        self.keys_layout.as_ref()
    }
}

impl<D: Data, BE: Backend> BootstrappingKeys<BE> for BootstrappingKeysPrepared<D, BE>
where
    GLWEAutomorphismKeyPrepared<D, BE>: GLWEAutomorphismKeyPreparedToBackendRef<BE>,
    GLWETensorKeyPrepared<D, BE>: GLWETensorKeyPreparedToBackendRef<BE>,
    GLWETensorKeyPrepared<D, BE, ConjugateInvariant>: GLWETensorKeyPreparedToBackendRef<BE, ConjugateInvariant>,
    GLWESwitchingKeyPrepared<D, BE>: GGLWEPreparedToBackendRef<BE> + GGLWEInfos,
    GLWECITraceKeyPrepared<D, BE>: GGLWEPreparedToBackendRef<BE> + GGLWEInfos,
    GLWECIEmbedKeyPrepared<D, BE>: GGLWEPreparedToBackendRef<BE> + GGLWEInfos,
{
    type TensorKey = GLWETensorKeyPrepared<D, BE>;
    type CITensorKey = GLWETensorKeyPrepared<D, BE, ConjugateInvariant>;
    type TraceKey = GLWECITraceKeyPrepared<D, BE>;
    type EmbedKey = GLWECIEmbedKeyPrepared<D, BE>;

    fn tensor_key(&self) -> Option<&Self::TensorKey> {
        self.tensor_key.as_ref()
    }

    fn ci_tensor_key(&self) -> Option<&Self::CITensorKey> {
        self.ci_tensor_key.as_ref()
    }

    fn conversion_keys(&self) -> Option<(&Self::TraceKey, &Self::EmbedKey)> {
        self.conversion_keys.as_ref().map(|(trace, embed)| (trace, embed))
    }
}

impl<D: Data, W: ZnxWord> BootstrappingKeySet<D, W> {
    /// The [secret gap](BootstrappingPlan::log_secret_gap) of the encapsulation keys, or zero without encapsulation.
    pub fn log_secret_gap(&self) -> usize {
        self.encapsulation_keys.as_ref().map_or(0, EncapsulationKeys::log_secret_gap)
    }

    /// Preprocesses every key into a [`BootstrappingKeysPrepared`] bundle: the conversion
    /// keys at degree `2N` and the tensor key of the set's ring.
    ///
    /// Convenience for the CPU path that prepares the whole set up front; streaming
    /// callers (e.g. GPU) can instead prepare individual keys on the fly from the
    /// public fields. `scratch` holds [`BootstrappingKeysLayout::prepare_tmp_bytes`].
    ///
    /// # Errors
    ///
    /// None: it always returns `Ok`.
    pub fn prepare<BE>(
        &self,
        module: &Module<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<BootstrappingKeysPrepared<BE::OwnedBuf, BE>>
    where
        D: HostDataRef,
        BE: Backend<ZnxWord = W>,
        GLWEAutomorphismKey<D, W>: GGLWEToBackendRef<BE> + GetGaloisElement + GGLWEInfos,
        GLWETensorKey<D, W>: GGLWEToBackendRef<BE> + GGLWEInfos,
        GLWETensorKey<D, W, ConjugateInvariant>: GGLWEToBackendRef<BE, ConjugateInvariant> + GGLWEInfos,
        GLWESwitchingKey<D, W>: GGLWEToBackendRef<BE> + GLWESwitchingKeyDegrees + GGLWEInfos,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + GLWEAutomorphismKeyPreparedFactory<BE>
            + GLWETensorKeyPreparedFactory<BE>
            + GLWESwitchingKeyPreparedFactory<BE>
            + GLWECIKeyPreparedFactory<BE>,
        Module<BE>: GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    {
        let mut rotation_keys = HashMap::with_capacity(self.rotation_keys.len());
        for (&p, atk) in &self.rotation_keys {
            let mut prepared = module.glwe_automorphism_key_prepared_alloc_from_infos(atk);
            module.glwe_automorphism_key_prepare(&mut prepared, atk, scratch);
            rotation_keys.insert(p, prepared);
        }

        let tensor_key = self.tensor_key.as_ref().map(|key| {
            let mut prepared = module.glwe_tensor_key_prepared_alloc_from_infos(key);
            module.glwe_tensor_key_prepare(&mut prepared, key, scratch);
            prepared
        });
        let ci_tensor_key = self.ci_tensor_key.as_ref().map(|key| {
            let mut prepared =
                <Module<BE> as GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>>::glwe_tensor_key_prepared_alloc_from_infos(
                    module, key,
                );
            module.glwe_tensor_key_prepare(&mut prepared, key, scratch);
            prepared
        });

        let mut switching = |key: &GLWESwitchingKey<D, W>| {
            let mut prepared = module.glwe_switching_key_prepared_alloc_from_infos(key);
            module.glwe_switching_key_prepare(&mut prepared, key, scratch);
            prepared
        };
        let encapsulation_keys = self.encapsulation_keys.as_ref().map(|keys| keys.map(&mut switching));

        let first_factor_keys = self
            .first_factor_keys
            .iter()
            .map(|(&rotation, key)| (rotation, switching(key)))
            .collect();

        let conversion_keys = self.conversion_keys.as_ref().map(|(trace, embed)| {
            let mut trace_key = module.glwe_ci_trace_key_prepared_alloc_from_infos(trace);
            module.glwe_ci_key_prepare(&mut trace_key, trace, scratch);
            let mut embed_key = module.glwe_ci_embed_key_prepared_alloc_from_infos(embed);
            module.glwe_ci_key_prepare(&mut embed_key, embed, scratch);
            (trace_key, embed_key)
        });

        let mut keys = BootstrappingKeysPrepared {
            rotation_keys,
            tensor_key,
            ci_tensor_key,
            encapsulation_keys,
            first_factor_keys,
            conversion_keys,
            keys_layout: None,
        };
        keys.keys_layout = keys.read_keys_layout();
        Ok(keys)
    }
}

/// Writes whether an optional key follows, a `u8` tag of 0 or 1.
fn write_presence<Wr: Write>(present: bool, writer: &mut Wr) -> io::Result<()> {
    writer.write_all(&[u8::from(present)])
}

/// Reads the tag of [`write_presence`], refusing another than the receiver's `present`.
fn read_presence<R: Read>(present: bool, reader: &mut R) -> io::Result<()> {
    read_tag(u8::from(present), reader)
}

fn read_tag<R: Read>(expected: u8, reader: &mut R) -> io::Result<()> {
    let mut tag = 0u8;
    reader.read_exact(std::slice::from_mut(&mut tag))?;
    if tag != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the serialized bootstrapping keys are not the receiver's",
        ));
    }
    Ok(())
}

impl<D: Data, W: ZnxWord> BootstrappingKeySet<D, W> {
    // A legacy tag of 1 cannot distinguish a plaintext gap from a full-degree secret.
    fn encapsulation_tag(&self) -> io::Result<u8> {
        match &self.encapsulation_keys {
            None => Ok(0),
            Some(keys) if keys.sparse_to_dense.is_some() && keys.log_secret_gap == 0 => Ok(1),
            Some(keys) if keys.sparse_to_dense.is_none() && keys.log_secret_gap < usize::BITS as usize => {
                Ok(2 + keys.log_secret_gap as u8)
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "inconsistent encapsulation secret gap",
            )),
        }
    }
}

impl<D: HostDataRef, W: ZnxWord> WriterTo for BootstrappingKeySet<D, W> {
    /// Serialises the keys in little-endian binary format, each in its own: the rotation keys, the tensor key, that of
    /// the conjugate-invariant ring, the encapsulation keys, the first-factor keys, then the conversion keys. A map of
    /// keys is its count (`u64`), then its `(Galois element, key)` pairs (`i64`, key) in ascending order of the
    /// element, and an optional key a `u8` tag, 0 or 1, then the key: the encapsulation tag is 0 for none, 1 with a
    /// sparse-to-dense key or `2 + log_secret_gap` with first-factor keys. It precedes the
    /// dense-to-sparse key, then the optional sparse-to-dense key, and the conversion keys a tag, the trace key, then
    /// the embedding key.
    ///
    /// A rotation key whose Galois element differs from its entry's is [`std::io::ErrorKind::InvalidInput`], writing
    /// nothing. A key its own writer refuses is refused as the stream reaches it, after the keys before it.
    fn write_to<Wr: Write>(&self, writer: &mut Wr) -> io::Result<()> {
        let encapsulation_tag = self.encapsulation_tag()?;
        check_automorphism_key_map(&self.rotation_keys)?;
        write_galois_map(&self.rotation_keys, writer)?;
        write_presence(self.tensor_key.is_some(), writer)?;
        if let Some(key) = &self.tensor_key {
            key.write_to(writer)?;
        }
        write_presence(self.ci_tensor_key.is_some(), writer)?;
        if let Some(key) = &self.ci_tensor_key {
            key.write_to(writer)?;
        }
        writer.write_all(&[encapsulation_tag])?;
        if let Some(keys) = &self.encapsulation_keys {
            keys.dense_to_sparse.write_to(writer)?;
            write_presence(keys.sparse_to_dense.is_some(), writer)?;
            if let Some(key) = &keys.sparse_to_dense {
                key.write_to(writer)?;
            }
        }
        write_galois_map(&self.first_factor_keys, writer)?;
        write_presence(self.conversion_keys.is_some(), writer)?;
        if let Some((trace, embed)) = &self.conversion_keys {
            trace.write_to(writer)?;
            embed.write_to(writer)?;
        }
        Ok(())
    }
}

impl<D: HostDataMut, W: ZnxWord> ReaderFrom for BootstrappingKeySet<D, W> {
    /// Reads the format of [`WriterTo::write_to`] into a set of the same keys, which [`BootstrappingPlan::alloc_keys`]
    /// allocates. A stream of other keys than the receiver's, by presence, secret gap or the Galois elements of a map, which
    /// are the receiver's in ascending order, is [`std::io::ErrorKind::InvalidData`], as is a rotation key whose Galois
    /// element differs from its entry's, before that key is read. A refusal leaves the keys read before it in place.
    fn read_from<R: Read>(&mut self, reader: &mut R) -> io::Result<()> {
        read_automorphism_key_map(&mut self.rotation_keys, reader)?;
        read_presence(self.tensor_key.is_some(), reader)?;
        if let Some(key) = &mut self.tensor_key {
            key.read_from(reader)?;
        }
        read_presence(self.ci_tensor_key.is_some(), reader)?;
        if let Some(key) = &mut self.ci_tensor_key {
            key.read_from(reader)?;
        }
        read_tag(self.encapsulation_tag()?, reader)?;
        if let Some(keys) = &mut self.encapsulation_keys {
            keys.dense_to_sparse.read_from(reader)?;
            read_presence(keys.sparse_to_dense.is_some(), reader)?;
            if let Some(key) = &mut keys.sparse_to_dense {
                key.read_from(reader)?;
            }
        }
        read_galois_map(&mut self.first_factor_keys, reader)?;
        read_presence(self.conversion_keys.is_some(), reader)?;
        if let Some((trace, embed)) = &mut self.conversion_keys {
            trace.read_from(reader)?;
            embed.read_from(reader)?;
        }
        Ok(())
    }
}

/// The secrets the bootstrapping keys are encrypted under, as
/// [`BootstrappingKeysLayout`] validates them (see [`BootstrappingPlan::secrets`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootstrappingSecrets {
    /// The application secret, which the secret of EvalMod on the conjugate-invariant
    /// ring shares, drawn at its degree and weight.
    pub dense: SecretDescription,
    /// The ephemeral sparse secret of the encapsulation, on the subring of the plan's gap.
    pub sparse: SecretDescription,
}

/// Every key, under the secret its samples are encrypted with. A switching key's samples are
/// under its output secret: the rotation, first-factor, sparse-to-dense and embedding keys under
/// the dense secret, the dense-to-sparse key under the sparse one, and the trace key under the
/// conjugate-invariant secret, bounded as the dense one. The tensor key is under the secret of
/// the ring EvalMod runs on. The trace and embedding keys of degree `2N` take the bound of
/// their secrets at degree `N`, the ring those live in.
impl ValidateSecurity for BootstrappingKeysLayout {
    type Secrets = BootstrappingSecrets;

    fn moduli(&self, secrets: &BootstrappingSecrets) -> Vec<Modulus> {
        let dense = secrets.dense;
        let mut moduli: Vec<_> = self
            .rotation_key_layouts()
            .map(|key| Modulus::of("rotation key", dense, key))
            .collect();
        moduli.push(Modulus::of("tensor key", dense, &self.tensor_key));
        if let Some(key) = &self.first_factor_key {
            moduli.push(Modulus::of("first-factor key", dense, key));
        }
        if let Some((trace, embed)) = &self.conversion_keys {
            moduli.push(Modulus::of("trace key", dense, trace));
            moduli.push(Modulus::of("embed key", dense, embed));
        }
        if let Some(encapsulation) = &self.encapsulation {
            moduli.push(Modulus::of(
                "dense-to-sparse key",
                secrets.sparse,
                &encapsulation.dense_to_sparse,
            ));
            if let Some(key) = &encapsulation.sparse_to_dense {
                moduli.push(Modulus::of("sparse-to-dense key", dense, key));
            }
        }
        moduli
    }
}

/// Layout parameters for the evaluation keys produced by
/// [`BootstrappingContextPrepared::generate_keys`].
///
/// Key generation uses [`poulpy_core::Noise::ENCRYPTION`] at each
/// destination key's precision.
#[derive(Clone, Debug)]
pub struct BootstrappingKeysLayout {
    /// Layouts of the rotation keys, by Galois element: exactly the elements of
    /// [`BootstrappingPlan::key_widths`], those of [`BootstrappingPlan::galois_elements`]
    /// and, with EvalMod on the standard ring, the conjugation `-1`. Each must cover the
    /// widest ciphertext its key switches, which a key used on narrow ciphertexts only
    /// can do with a wider digit, hence fewer rows, under the same modulus bound.
    pub rotation_keys: BTreeMap<i64, GLWEAutomorphismKeyLayout>,
    /// Layout of the EvalMod relinearization (tensor) key, on the ring EvalMod
    /// runs on. It must cover the widest ciphertext EvalMod relinearizes.
    pub tensor_key: GLWETensorKeyLayout,
    /// Physical layouts for the sparse-secret encapsulation keys required by
    /// the recipe, or `None` when the recipe disables the technique.
    pub encapsulation: Option<EncapsulationKeysLayout>,
    /// Layout of the keys of a first `CoeffsToSlots` factor left to the
    /// modulus raise ([`DFTPlan::with_first_factor_on_raise`](crate::layouts::DFTPlan::with_first_factor_on_raise)),
    /// or `None` when the recipe evaluates it with the others. Each switches a
    /// diagonal's term or a group sum, a few limbs at the bottom of the raised width, from the
    /// rotated raise secret to the dense one: its rows sit under the term, `k_offset`
    /// bits lower, and reach the width the raise sums its terms at.
    pub first_factor_key: Option<GLWESwitchingKeyLayout>,
    /// Layouts of the trace and embedding keys of degree `2N`, with EvalMod on
    /// the conjugate-invariant ring: they cover what CoeffsToSlots and EvalMod leave.
    pub conversion_keys: Option<(GLWESwitchingKeyLayout, GLWESwitchingKeyLayout)>,
}

impl BootstrappingKeysLayout {
    /// The distinct rotation key layouts, in the order of their first Galois element.
    pub fn rotation_key_layouts(&self) -> impl Iterator<Item = &GLWEAutomorphismKeyLayout> {
        let layouts = &self.rotation_keys;
        layouts
            .values()
            .enumerate()
            .filter(move |&(index, layout)| !layouts.values().take(index).any(|seen| seen == layout))
            .map(|(_, layout)| layout)
    }

    /// The switching keys of the raise: the encapsulation keys and the first-factor key.
    fn raise_key_layouts(&self) -> Vec<GLWESwitchingKeyLayout> {
        let encapsulation = self
            .encapsulation
            .iter()
            .flat_map(|e| [Some(e.dense_to_sparse), e.sparse_to_dense]);
        encapsulation.chain([self.first_factor_key]).flatten().collect()
    }

    /// One secret of the keys' degree and rank, as key generation carves it.
    fn secret_bytes<BE: Backend>(&self) -> usize {
        let (n, rank) = (self.tensor_key.n().as_usize(), self.tensor_key.rank_out().as_usize());
        BE::scratch_aligned(BE::scalar_znx_bytes_of(n, rank))
    }

    /// The encryption of the rotation and raise keys: the encapsulation keys beside the sparse
    /// secret, a first-factor key beside the rotated secret it is carved with, and beside the
    /// sparse secret too under encapsulation.
    fn linear_keys_tmp_bytes<BE>(&self, module: &Module<BE>) -> usize
    where
        BE: Backend,
        Module<BE>: GLWEAutomorphismKeyEncryptSk<BE> + GLWESwitchingKeyEncryptSk<BE>,
    {
        let secret = self.secret_bytes::<BE>();
        let sparse = usize::from(self.encapsulation.is_some()) * secret;
        let mut bytes = 0;
        for layout in self.rotation_key_layouts() {
            bytes = bytes.max(module.glwe_automorphism_key_encrypt_sk_tmp_bytes(&layout));
        }
        for layout in self.raise_key_layouts() {
            bytes = bytes.max(sparse + module.glwe_switching_key_encrypt_sk_tmp_bytes(&layout));
        }
        if let Some(layout) = &self.first_factor_key {
            bytes = bytes.max(sparse + secret + module.glwe_switching_key_encrypt_sk_tmp_bytes(layout));
        }
        bytes
    }

    /// Scratch of [`BootstrappingPlan::generate_keys`] for these layouts: the encryption of
    /// each key, beside the secrets carved for the raise keys. With EvalMod on the
    /// conjugate-invariant ring, the tensor and conversion keys sit beside the
    /// conjugate-invariant secret.
    pub fn generate_tmp_bytes<BE>(&self, module: &Module<BE>) -> usize
    where
        BE: Backend,
        Module<BE>: GLWEAutomorphismKeyEncryptSk<BE>
            + GLWETensorKeyEncryptSk<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWECIKeyEncryptSk<BE>,
        Module<BE>: GLWETensorKeyEncryptSk<BE, ConjugateInvariant>,
    {
        let linear = self.linear_keys_tmp_bytes(module);
        match &self.conversion_keys {
            Some((trace, embed)) => {
                let ci_keys =
                    <Module<BE> as GLWETensorKeyEncryptSk<BE, ConjugateInvariant>>::glwe_tensor_key_encrypt_sk_tmp_bytes(
                        module,
                        &self.tensor_key,
                    )
                    .max(module.glwe_ci_key_encrypt_sk_tmp_bytes(trace))
                    .max(module.glwe_ci_key_encrypt_sk_tmp_bytes(embed));
                linear.max(self.secret_bytes::<BE>() + ci_keys)
            }
            None => linear
                .max(<Module<BE> as GLWETensorKeyEncryptSk<BE>>::glwe_tensor_key_encrypt_sk_tmp_bytes(module, &self.tensor_key)),
        }
    }

    /// Scratch of [`BootstrappingKeySet::prepare`] and [`BootstrappingKeySet::transfer_and_prepare`]
    /// for these layouts: the preparation of each key, beside the copy of it the latter carves,
    /// which the former leaves unused.
    pub fn prepare_tmp_bytes<BE>(&self, module: &Module<BE>) -> usize
    where
        BE: Backend,
        Module<BE>: GLWEAutomorphismKeyPreparedFactory<BE>
            + GLWESwitchingKeyPreparedFactory<BE>
            + GLWETensorKeyPreparedFactory<BE>
            + GLWECIKeyPreparedFactory<BE>
            + GLWEBytesOf<BE>
            + GGLWEBytesOf<BE>,
        Module<BE>: GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    {
        // Each key's preparation, beside the copy [`BootstrappingKeySet::transfer_and_prepare`]
        // moves it into.
        let moved = |layout: &dyn GGLWEInfos| BE::scratch_aligned(module.gglwe_bytes_of_from_infos(&layout));
        let mut bytes = 0;
        for layout in self.rotation_key_layouts() {
            bytes = bytes.max(moved(&layout) + module.glwe_automorphism_key_prepare_tmp_bytes(&layout));
        }
        for layout in self.raise_key_layouts() {
            bytes = bytes.max(moved(&layout) + module.glwe_switching_key_prepare_tmp_bytes(&layout));
        }
        match &self.conversion_keys {
            Some((trace, embed)) => bytes
                .max(moved(trace) + module.glwe_ci_key_prepare_tmp_bytes(trace))
                .max(moved(embed) + module.glwe_ci_key_prepare_tmp_bytes(embed))
                .max(
                    moved(&self.tensor_key)
                        + <Module<BE> as GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>>::glwe_tensor_key_prepare_tmp_bytes(
                            module,
                            &self.tensor_key,
                        ),
                ),
            None => bytes.max(
                moved(&self.tensor_key)
                    + <Module<BE> as GLWETensorKeyPreparedFactory<BE>>::glwe_tensor_key_prepare_tmp_bytes(
                        module,
                        &self.tensor_key,
                    ),
            ),
        }
    }
}

/// Layout of the sparse-secret encapsulation key-switching keys
/// (<https://eprint.iacr.org/2022/024>).
///
/// The compiled recipe is the source of truth for whether encapsulation is
/// enabled and for the ephemeral secret's Hamming weight. This type describes
/// only the physical key-switch layouts. Key generation rejects a layout whose
/// optional presence disagrees with the recipe, here or for `sparseToDense`.
#[derive(Clone, Copy, Debug)]
pub struct EncapsulationKeysLayout {
    /// `denseToSparse` key layout (sized at the input modulus).
    pub dense_to_sparse: GLWESwitchingKeyLayout,
    /// `sparseToDense` key layout, or `None` when the first `CoeffsToSlots`
    /// factor is applied on the raise. Its keys switch each rotation group to
    /// the dense secret, and this key is unused. With a row offset, its switch
    /// is the raise itself: its rows sit under the raised ciphertext and end at
    /// the bootstrap modulus, so it covers only the raised ciphertext's
    /// [`BootstrappingPlan::raised_window`](crate::layouts::BootstrappingPlan::raised_window)
    /// bits. Without one, it switches the raised ciphertext at the whole bootstrap modulus.
    pub sparse_to_dense: Option<GLWESwitchingKeyLayout>,
}

impl<BE: Backend, F> BootstrappingContextPrepared<BE, F> {
    /// Generates the **unprepared** [`BootstrappingKeySet`] for `sk_dense`.
    ///
    /// The keys are encrypted but **not preprocessed** (see the [module
    /// docs](self#unprepared-vs-prepared)): call [`BootstrappingKeySet::prepare`]
    /// (or prepare on the fly) before running the pipeline.
    ///
    /// The rotation keys cover the union of the Galois elements of the compiled
    /// `CoeffsToSlots` (and its high-precision bypass, if any) and `SlotsToCoeffs`
    /// matrices; the conjugation key is the Galois-element-`−1` automorphism; the
    /// tensor key relinearizes EvalMod; and, when the compiled recipe enables
    /// sparse-secret encapsulation, a fresh sparse ephemeral secret is sampled
    /// from `source_xs` at the recipe's Hamming weight and the two encapsulation
    /// key-switching keys are derived from `sk_dense`. On a replicated layout the rotation keys are those of its
    /// traces, maps and packed rotation ([`BootstrappingPlan::galois_elements`]).
    ///
    /// With EvalMod on the conjugate-invariant ring, a conjugate-invariant secret of the
    /// dense secret's Hamming weight and degree `N`, sampled after the raise keys, has the
    /// tensor key; the trace and embedding keys switch between it and the dense secret
    /// lifted to `s(X²)`, of degree `2N`, the degree of `module`, which also serves the
    /// bootstrap's degree `N`.
    ///
    /// [`BootstrappingKeysLayout::generate_tmp_bytes`] sizes `scratch`, which holds the
    /// ephemeral sparse secret with encapsulation, the rotated raise secret with
    /// first-factor keys and the conjugate-invariant secret, and which is wiped before
    /// returning. The sparse and conjugate-invariant secrets stay out of the returned
    /// key set. Their [`Distribution::ENCAPSULATED`] tag precludes use for a public
    /// key or serialization.
    ///
    /// Capture can retain the sampled columns for commitment before the working
    /// copies receive that tag. Protect the trace and its checkpoints as secrets.
    /// The last owner of a retained column erases it on drop.
    ///
    /// # Errors
    ///
    /// [`InvalidOperand`](crate::CKKSCompositionError::InvalidOperand) before any draw: with
    /// EvalMod on the standard ring, for conversion key layouts, and on the conjugate-invariant
    /// ring, for missing conversion key layouts, a dense secret not of fixed-weight ternary
    /// law, or a module of another degree than twice the secret's. Either ring refuses a sparse
    /// secret whose weight exceeds its degree. [`InvalidPlan`](crate::CKKSCompositionError::InvalidPlan)
    /// before any draw for a secret of another degree than the one the plan's transforms fill or its replicated layout
    /// states. An error, before any draw or scratch write, for a layout of other keys than the recipe's or an arena
    /// below [`BootstrappingKeysLayout::generate_tmp_bytes`].
    #[expect(
        clippy::too_many_arguments,
        reason = "key generation takes the module, the secret, the layout, three sources and a scratch arena"
    )]
    pub fn generate_keys(
        &self,
        module: &Module<BE>,
        sk_dense: &BackendGLWESecret<BE>,
        layout: &BootstrappingKeysLayout,
        source_xs: &mut Source,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>>
    where
        BE::OwnedBuf: HostDataMut,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + CyclotomicOrder
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWETensorKeyEncryptSk<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWESecretSampling<BE>
            + VecZnxAutomorphism<BE>
            + VecZnxSwitchRing<BE>
            + GLWECIKeyEncryptSk<BE>,
        Module<BE>: GLWETensorKeyEncryptSk<BE, ConjugateInvariant> + GLWESecretSampling<BE, ConjugateInvariant>,
    {
        self.plan
            .generate_keys(module, sk_dense, layout, source_xs, source_xe, source_xa, scratch)
    }
}

impl BootstrappingPlan {
    /// [`BootstrappingContextPrepared::generate_keys`] from the plan alone, for a key
    /// owner that does not compile the context: the client of an evaluation on
    /// another backend. The keys are those the compiled context generates.
    /// Security validation is separate. Use `layout.validate_security_128(plan.secrets(dense))`
    /// to check the keys at the degrees of both secrets before generation.
    #[expect(
        clippy::too_many_arguments,
        reason = "key generation takes the module, the secret, the layout, three sources and a scratch arena"
    )]
    pub fn generate_keys<BE>(
        &self,
        module: &Module<BE>,
        sk_dense: &BackendGLWESecret<BE>,
        layout: &BootstrappingKeysLayout,
        source_xs: &mut Source,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>>
    where
        BE: Backend,
        BE::OwnedBuf: HostDataMut,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + CyclotomicOrder
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWETensorKeyEncryptSk<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWESecretSampling<BE>
            + VecZnxAutomorphism<BE>
            + VecZnxSwitchRing<BE>
            + GLWECIKeyEncryptSk<BE>,
        Module<BE>: GLWETensorKeyEncryptSk<BE, ConjugateInvariant> + GLWESecretSampling<BE, ConjugateInvariant>,
    {
        // The cyclotomic order of the secret's degree, which the module may exceed.
        let order = crate::operand_cyclotomic_order::<_, Standard>("generate_keys", module, sk_dense.n().as_usize())?;
        let n = sk_dense.n().as_usize();
        let recipe = self.key_recipe(n, order)?;
        recipe.generate_keys(module, sk_dense, layout, source_xs, source_xe, source_xa, scratch)
    }

    /// The keys [`Self::generate_keys`] returns for `layout`, allocated and unfilled: what a holder of keys generated
    /// elsewhere reads them into ([`ReaderFrom`]). `module` serves the degree of the keys, twice the secret's with
    /// EvalMod on the conjugate-invariant ring.
    ///
    /// # Errors
    ///
    /// [`InvalidOperand`](crate::CKKSCompositionError::InvalidOperand) for conversion key layouts with EvalMod on the
    /// standard ring, for none on the conjugate-invariant ring, and for a module below the degree of the keys. As
    /// [`Self::generate_keys`] for a plan that does not fit the degree and for a layout of other keys than the
    /// recipe's.
    pub fn alloc_keys<BE>(
        &self,
        module: &Module<BE>,
        layout: &BootstrappingKeysLayout,
    ) -> Result<BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>>
    where
        BE: Backend,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + CyclotomicOrder,
    {
        let n = layout.tensor_key.n().as_usize();
        let order = crate::operand_cyclotomic_order::<_, Standard>("alloc_keys", module, n)?;
        let recipe = self.key_recipe(n, order)?;
        recipe.check_layout("alloc_keys", module, layout)?;
        Ok(recipe.alloc_keys(module, layout))
    }

    /// The keys' recipe, on a ring of degree `n`, whose slots, or those of the subring of the gap, both transforms must
    /// fill, as compiling the context checks.
    pub(crate) fn key_recipe(&self, n: usize, cyclotomic_order: i64) -> Result<KeyRecipe> {
        let log_n = n.ilog2() as usize;
        // The plan's own degree check first: on a replicated layout it names the degree the plan states.
        self.check_log_gap(log_n)?;
        for dft in [self.coeffs_to_slots(), self.slots_to_coeffs()] {
            crate::layouts::dft::check_dft_fits(dft, log_n)?;
        }
        Ok(KeyRecipe::new(
            self.galois_elements(log_n, cyclotomic_order).into_iter().collect(),
            self.first_factor_galois(log_n),
            self.sparse_secret_hamming_weight(),
            self.eval_mod_ring(),
            cyclotomic_order,
            self.log_secret_gap(),
        ))
    }
}

/// What the keys of a bootstrap depend on, read from its plan, by the client and the compiled
/// context alike.
pub(crate) struct KeyRecipe {
    /// Galois elements of the homomorphic DFTs and of the bypass, and
    /// conjugation with EvalMod on the standard ring.
    galois_elements: BTreeSet<i64>,
    /// Galois elements of the diagonals of a first CoeffsToSlots factor left to the raise.
    first_factor_galois: Vec<i64>,
    sparse_secret_hamming_weight: Option<usize>,
    eval_mod_ring: EvalModRing,
    cyclotomic_order: i64,
    log_secret_gap: usize,
}

impl KeyRecipe {
    fn new(
        mut galois_elements: BTreeSet<i64>,
        first_factor_galois: Vec<i64>,
        sparse_secret_hamming_weight: Option<usize>,
        eval_mod_ring: EvalModRing,
        cyclotomic_order: i64,
        log_secret_gap: usize,
    ) -> Self {
        // Conjugation, for the split forward transform.
        if eval_mod_ring == EvalModRing::Standard {
            galois_elements.insert(-1);
        }
        Self {
            galois_elements,
            first_factor_galois,
            sparse_secret_hamming_weight,
            eval_mod_ring,
            cyclotomic_order,
            log_secret_gap,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "key generation takes the module, the secret, the layout, three sources and a scratch arena"
    )]
    fn generate_keys<BE>(
        &self,
        module: &Module<BE>,
        sk_dense: &BackendGLWESecret<BE>,
        layout: &BootstrappingKeysLayout,
        source_xs: &mut Source,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>>
    where
        BE: Backend,
        BE::OwnedBuf: HostDataMut,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWETensorKeyEncryptSk<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWESecretSampling<BE>
            + VecZnxAutomorphism<BE>
            + VecZnxSwitchRing<BE>
            + GLWECIKeyEncryptSk<BE>,
        Module<BE>: GLWETensorKeyEncryptSk<BE, ConjugateInvariant> + GLWESecretSampling<BE, ConjugateInvariant>,
    {
        let refuse = |reason: &str| -> anyhow::Error {
            CKKSCompositionError::InvalidOperand {
                op: "generate_keys",
                reason: reason.into(),
            }
            .into()
        };
        if let Some(weight) = self.sparse_secret_hamming_weight
            && weight > (sk_dense.n().as_usize() >> self.log_secret_gap)
        {
            return Err(refuse("the sparse secret weight exceeds its subring degree"));
        }
        let ci_hamming_weight = if self.eval_mod_ring == EvalModRing::Standard {
            None
        } else {
            let (true, Distribution::TernaryFixed(hamming_weight)) = (layout.conversion_keys.is_some(), *sk_dense.dist()) else {
                return Err(refuse(
                    "EvalMod on the CI ring takes conversion key layouts and a fixed-weight ternary dense secret",
                ));
            };
            if 2 * sk_dense.n().as_usize() != module.n() {
                return Err(refuse(
                    "EvalMod on the CI ring takes a module of twice the degree of the dense secret",
                ));
            }
            Some(hamming_weight)
        };
        self.check_layout("generate_keys", module, layout)?;
        anyhow::ensure!(
            scratch.available() >= layout.generate_tmp_bytes(module),
            "generate_keys: scratch below its query"
        );

        let mut keys = self.alloc_keys(module, layout);
        self.encrypt_linear_keys(&mut keys, module, sk_dense, source_xs, source_xe, source_xa, scratch);
        if let (Some(hamming_weight), Some(ci_tensor_key), Some((trace_key, embed_key))) =
            (ci_hamming_weight, &mut keys.ci_tensor_key, &mut keys.conversion_keys)
        {
            let (mut sk_ci, mut scratch) = scratch
                .borrow()
                .take_glwe_secret_scratch::<ConjugateInvariant>(sk_dense.n(), sk_dense.rank());
            module.glwe_secret_fill_ternary_hw(&mut sk_ci, hamming_weight, source_xs);
            // Created here and wiped before returning: it backs no public key and is not serialized.
            *sk_ci.dist_mut() = Distribution::ENCAPSULATED("ci-eval-mod");
            module.glwe_tensor_key_encrypt_sk(ci_tensor_key, &sk_ci, source_xe, source_xa, &mut scratch);
            module.glwe_ci_trace_key_encrypt_sk(trace_key, &sk_ci, sk_dense, source_xe, source_xa, &mut scratch);
            module.glwe_ci_embed_key_encrypt_sk(embed_key, &sk_ci, sk_dense, source_xe, source_xa, &mut scratch);
        }
        scratch.wipe(layout.generate_tmp_bytes(module));
        Ok(keys)
    }

    /// Refuses a `layout` of other keys than the recipe's, or of conversion keys of a degree `module` does not serve,
    /// as `op`.
    fn check_layout<BE: Backend>(&self, op: &'static str, module: &Module<BE>, layout: &BootstrappingKeysLayout) -> Result<()> {
        let standard = self.eval_mod_ring == EvalModRing::Standard;
        if standard == layout.conversion_keys.is_some() {
            let reason = if standard {
                "conversion key layouts serve EvalMod on the conjugate-invariant ring only"
            } else {
                "EvalMod on the conjugate-invariant ring takes conversion key layouts"
            };
            return Err(CKKSCompositionError::InvalidOperand {
                op,
                reason: reason.into(),
            }
            .into());
        }
        if let Some((trace, _)) = &layout.conversion_keys {
            crate::ensure_operand_degrees(op, module, [trace.n()])?;
        }

        let encapsulated = self.sparse_secret_hamming_weight.is_some();
        anyhow::ensure!(
            encapsulated == layout.encapsulation.is_some(),
            "bootstrapping key layout encapsulation does not match the compiled recipe (expected {}, got {})",
            encapsulated,
            layout.encapsulation.is_some()
        );

        let first_factor_galois = &self.first_factor_galois;
        anyhow::ensure!(
            first_factor_galois.is_empty() == layout.first_factor_key.is_none(),
            "bootstrapping key layout has {} first-factor key layout, the compiled recipe has {} first-factor keys",
            if layout.first_factor_key.is_some() { "a" } else { "no" },
            first_factor_galois.len()
        );
        if let Some(encaps) = &layout.encapsulation {
            anyhow::ensure!(
                encaps.sparse_to_dense.is_some() == first_factor_galois.is_empty(),
                "bootstrapping key layout {} a sparse-to-dense key, which the recipe uses only without the first factor on the raise",
                if encaps.sparse_to_dense.is_some() { "has" } else { "lacks" }
            );
        }

        anyhow::ensure!(
            layout.rotation_keys.keys().eq(&self.galois_elements),
            "bootstrapping key layout has rotation keys of Galois elements {:?}, the compiled recipe uses {:?}",
            layout.rotation_keys.keys().collect::<Vec<_>>(),
            self.galois_elements
        );
        Ok(())
    }

    /// The keys [`Self::generate_keys`] returns for a `layout` [`Self::check_layout`] accepts, allocated and unfilled.
    fn alloc_keys<BE>(
        &self,
        module: &Module<BE>,
        layout: &BootstrappingKeysLayout,
    ) -> BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>
    where
        BE: Backend,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>,
    {
        let standard = self.eval_mod_ring == EvalModRing::Standard;
        let switching_key = |key: &GLWESwitchingKeyLayout| module.glwe_switching_key_alloc_from_infos(key);
        BootstrappingKeySet {
            rotation_keys: layout
                .rotation_keys
                .iter()
                .map(|(&p, key)| (p, module.glwe_automorphism_key_alloc_from_infos(key)))
                .collect(),
            tensor_key: standard.then(|| module.glwe_tensor_key_alloc_from_infos(&layout.tensor_key)),
            ci_tensor_key: (!standard)
                .then(|| module.glwe_tensor_key_alloc_from_infos::<_, ConjugateInvariant>(&layout.tensor_key)),
            encapsulation_keys: layout.encapsulation.as_ref().map(|keys| EncapsulationKeys {
                dense_to_sparse: switching_key(&keys.dense_to_sparse),
                sparse_to_dense: keys.sparse_to_dense.as_ref().map(switching_key),
                log_secret_gap: self.log_secret_gap,
            }),
            first_factor_keys: layout
                .first_factor_key
                .iter()
                .flat_map(|key| self.first_factor_galois.iter().map(|&galois| (galois, switching_key(key))))
                .collect(),
            conversion_keys: layout.conversion_keys.as_ref().map(|(trace, embed)| {
                (
                    module.glwe_ci_trace_key_alloc_from_infos(trace),
                    module.glwe_ci_embed_key_alloc_from_infos(embed),
                )
            }),
        }
    }

    /// Encrypts in `keys` those of [`Self::generate_keys`] common to both rings, and the tensor key of the standard
    /// ring.
    #[expect(
        clippy::too_many_arguments,
        reason = "key generation takes the keys, the secret, three sources and a scratch arena"
    )]
    fn encrypt_linear_keys<BE>(
        &self,
        keys: &mut BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>,
        module: &Module<BE>,
        sk_dense: &BackendGLWESecret<BE>,
        source_xs: &mut Source,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend,
        BE::OwnedBuf: HostDataMut,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + GLWEAutomorphismKeyEncryptSk<BE>
            + GLWETensorKeyEncryptSk<BE>
            + GLWESwitchingKeyEncryptSk<BE>
            + GLWESecretSampling<BE>
            + VecZnxAutomorphism<BE>
            + VecZnxSwitchRing<BE>,
    {
        let (order, first_factor_galois) = (self.cyclotomic_order, &self.first_factor_galois);
        let BootstrappingKeySet {
            rotation_keys,
            tensor_key,
            encapsulation_keys,
            first_factor_keys,
            ..
        } = keys;

        let mut rotation_keys: Vec<_> = rotation_keys.iter_mut().collect();
        rotation_keys.sort_unstable_by_key(|&(&p, _)| p);
        for (&p, atk) in rotation_keys {
            module.glwe_automorphism_key_encrypt_sk(atk, p, sk_dense, source_xe, source_xa, scratch);
        }

        // Tensor (relinearization) key for EvalMod's ct×ct squaring.
        if let Some(key) = tensor_key {
            module.glwe_tensor_key_encrypt_sk(key, sk_dense, source_xe, source_xa, scratch);
        }

        // First-factor keys: each diagonal's term is rotated with no key, which leaves
        // it under the rotated raise secret, then switched to the dense secret.
        let mut first_factor = |sk_raise: &GLWESecretBackendRef<'_, BE>,
                                source_xe: &mut Source,
                                source_xa: &mut Source,
                                scratch: &mut ScratchArena<'_, BE>| {
            if first_factor_galois.is_empty() {
                return;
            }
            let rank = sk_raise.rank();
            let (mut sk_rotated, mut scratch) = scratch.borrow().take_glwe_secret_scratch(sk_raise.n(), rank);
            *sk_rotated.dist_mut() = *sk_raise.dist();
            for &galois in first_factor_galois {
                {
                    let sk = scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Standard>(sk_raise.data());
                    let mut res = scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(sk_rotated.data_mut());
                    for col in 0..rank.as_usize() {
                        module.vec_znx_automorphism(galois_at(galois, order), &mut res, col, &sk, col);
                    }
                }
                let key = first_factor_keys
                    .get_mut(&galois)
                    .expect("the set holds a key per first-factor rotation group");
                module.glwe_switching_key_encrypt_sk(key, &sk_rotated, sk_dense, source_xe, source_xa, &mut scratch);
            }
        };

        // Sparse-secret encapsulation key-switching keys.
        match (self.sparse_secret_hamming_weight, encapsulation_keys) {
            (Some(hamming_weight), Some(keys)) => {
                let (mut sk_sparse, mut scratch) = scratch.borrow().take_glwe_secret_scratch(sk_dense.n(), sk_dense.rank());
                if keys.log_secret_gap == 0 {
                    module.glwe_secret_fill_ternary_hw(&mut sk_sparse, hamming_weight, source_xs);
                } else {
                    let rank = sk_dense.rank();
                    // The secret of the subring, `s(X^g)`: its weight is spent on the subring's coefficients.
                    let subring = (sk_dense.n().as_usize() >> keys.log_secret_gap).into();
                    {
                        let scratch = scratch.borrow();
                        let (mut sk_subring, _) = scratch.take_glwe_secret_scratch(subring, rank);
                        module.glwe_secret_fill_ternary_hw(&mut sk_subring, hamming_weight, source_xs);
                        let sk_subring = GLWESecretToBackendRef::<BE>::to_backend_ref(&sk_subring);
                        let sk = scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Standard>(sk_subring.data());
                        let mut res = scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, Standard>(sk_sparse.data_mut());
                        for col in 0..rank.as_usize() {
                            module.vec_znx_switch_ring(&mut res, col, &sk, col);
                        }
                    }
                }
                *sk_sparse.dist_mut() = Distribution::ENCAPSULATED("sparse-encapsulation");

                module.glwe_switching_key_encrypt_sk(
                    &mut keys.dense_to_sparse,
                    sk_dense,
                    &sk_sparse,
                    source_xe,
                    source_xa,
                    &mut scratch,
                );
                if let Some(key) = &mut keys.sparse_to_dense {
                    module.glwe_switching_key_encrypt_sk(key, &sk_sparse, sk_dense, source_xe, source_xa, &mut scratch);
                }
                // The raise runs under the sparse secret: so do the first factor's products.
                first_factor(
                    &GLWESecretToBackendRef::<BE>::to_backend_ref(&sk_sparse),
                    source_xe,
                    source_xa,
                    &mut scratch,
                );
            }
            (None, None) => first_factor(
                &GLWESecretToBackendRef::<BE>::to_backend_ref(sk_dense),
                source_xe,
                source_xa,
                scratch,
            ),
            _ => unreachable!("recipe/layout encapsulation mismatch validated above"),
        }
    }
}

impl<D: Data, W: ZnxWord> BootstrappingKeySet<D, W> {
    /// [`Self::prepare`] for keys held by another backend: each key is moved
    /// into `module`'s storage, prepared there, and its moved copy dropped
    /// before the next one, so that one unprepared key at most is resident.
    /// `scratch` holds [`BootstrappingKeysLayout::prepare_tmp_bytes`].
    ///
    /// # Errors
    ///
    /// None: it always returns `Ok`.
    pub fn transfer_and_prepare<BE>(
        &self,
        module: &Module<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<BootstrappingKeysPrepared<BE::OwnedBuf, BE>>
    where
        D: CopyToHost,
        BE: Backend<ZnxWord = W>,
        Module<BE>: GLWEAutomorphismKeyPreparedFactory<BE>
            + GLWETensorKeyPreparedFactory<BE>
            + GLWESwitchingKeyPreparedFactory<BE>
            + GLWECIKeyPreparedFactory<BE>,
        Module<BE>: GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    {
        let mut rotation_keys = HashMap::with_capacity(self.rotation_keys.len());
        for (&p, atk) in &self.rotation_keys {
            let (matrix, mut rest) = scratch.borrow().take_gglwe_scratch(atk);
            let moved = MovedKey::of(atk, matrix, atk.p(), (atk.n(), atk.n()));
            let mut prepared = module.glwe_automorphism_key_prepared_alloc_from_infos(atk);
            module.glwe_automorphism_key_prepare(&mut prepared, &moved, &mut rest);
            rotation_keys.insert(p, prepared);
        }

        let tensor_key = self.tensor_key.as_ref().map(|key| {
            let (mut moved, mut scratch) = scratch.borrow().take_gglwe_scratch(key);
            key.transfer_into(&mut moved);
            let mut prepared = module.glwe_tensor_key_prepared_alloc_from_infos(key);
            module.glwe_tensor_key_prepare(&mut prepared, &moved, &mut scratch);
            prepared
        });
        let ci_tensor_key = self.ci_tensor_key.as_ref().map(|key| {
            let (mut moved, mut scratch) = scratch.borrow().take_gglwe_scratch::<_, ConjugateInvariant>(key);
            key.transfer_into(&mut moved);
            let mut prepared =
                <Module<BE> as GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>>::glwe_tensor_key_prepared_alloc_from_infos(
                    module, key,
                );
            module.glwe_tensor_key_prepare(&mut prepared, &moved, &mut scratch);
            prepared
        });

        let mut switching = |key: &GLWESwitchingKey<D, W>| {
            let mut prepared = module.glwe_switching_key_prepared_alloc_from_infos(key);
            prepare_moved_switching_key(module, &mut prepared, key, scratch);
            prepared
        };
        let encapsulation_keys = self.encapsulation_keys.as_ref().map(|keys| keys.map(&mut switching));
        let first_factor_keys = self
            .first_factor_keys
            .iter()
            .map(|(&rotation, key)| (rotation, switching(key)))
            .collect();

        let conversion_keys = self.conversion_keys.as_ref().map(|(trace, embed)| {
            let mut trace_key = module.glwe_ci_trace_key_prepared_alloc_from_infos(trace);
            prepare_moved_ci_key(module, &mut trace_key, trace, scratch);
            let mut embed_key = module.glwe_ci_embed_key_prepared_alloc_from_infos(embed);
            prepare_moved_ci_key(module, &mut embed_key, embed, scratch);
            (trace_key, embed_key)
        });

        let mut keys = BootstrappingKeysPrepared {
            rotation_keys,
            tensor_key,
            ci_tensor_key,
            encapsulation_keys,
            first_factor_keys,
            conversion_keys,
            keys_layout: None,
        };
        keys.keys_layout = keys.read_keys_layout();
        Ok(keys)
    }
}

/// A key's matrix moved into the scratch, with what its preparation reads besides: its Galois
/// element and its degrees.
struct MovedKey<'a, BE: Backend> {
    matrix: GGLWEViewMut<'a, BE>,
    p: i64,
    degrees: (Degree, Degree),
}

impl<'a, BE: Backend> MovedKey<'a, BE> {
    /// `key`'s matrix moved into `matrix`, carved for its layout.
    fn of<K: TransferInto<GGLWEViewMut<'a, BE>>>(
        key: &K,
        mut matrix: GGLWEViewMut<'a, BE>,
        p: i64,
        degrees: (Degree, Degree),
    ) -> Self {
        key.transfer_into(&mut matrix);
        Self { matrix, p, degrees }
    }
}

impl<BE: Backend> GGLWEToBackendRef<BE> for MovedKey<'_, BE> {
    fn to_backend_ref(&self) -> GGLWEBackendRef<'_, BE> {
        self.matrix.to_backend_ref()
    }
}

impl<BE: Backend> GetGaloisElement for MovedKey<'_, BE> {
    fn p(&self) -> i64 {
        self.p
    }
}

impl<BE: Backend> GLWESwitchingKeyDegrees for MovedKey<'_, BE> {
    fn input_degree(&self) -> &Degree {
        &self.degrees.0
    }

    fn output_degree(&self) -> &Degree {
        &self.degrees.1
    }
}

/// Prepares the switching key `key`, held by another backend, into `prepared` through a copy
/// carved from `scratch`.
fn prepare_moved_switching_key<BE, K, R>(module: &Module<BE>, prepared: &mut R, key: &K, scratch: &mut ScratchArena<'_, BE>)
where
    BE: Backend,
    K: GGLWEInfos + GLWESwitchingKeyDegrees + for<'a> TransferInto<GGLWEViewMut<'a, BE>>,
    R: GGLWEPreparedToBackendMut<BE> + GLWESwitchingKeyDegreesMut,
    Module<BE>: GLWESwitchingKeyPreparedFactory<BE>,
{
    let (matrix, mut rest) = scratch.borrow().take_gglwe_scratch(key);
    let moved = MovedKey::of(key, matrix, 0, (*key.input_degree(), *key.output_degree()));
    module.glwe_switching_key_prepare(prepared, &moved, &mut rest);
}

/// [`GLWECIKeyPreparedFactory::glwe_ci_key_prepare`] of `key`, moved into a copy carved from `scratch`.
fn prepare_moved_ci_key<BE, K, M>(
    module: &Module<BE>,
    prepared: &mut GLWECIKeyPrepared<BE::OwnedBuf, BE, M>,
    key: &K,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    K: GGLWEInfos + GLWESwitchingKeyDegrees + for<'a> TransferInto<GGLWEViewMut<'a, BE>>,
    Module<BE>: GLWECIKeyPreparedFactory<BE>,
{
    let (matrix, mut rest) = scratch.borrow().take_gglwe_scratch(key);
    let moved = MovedKey::of(key, matrix, 0, (*key.input_degree(), *key.output_degree()));
    module.glwe_ci_key_prepare(prepared, &moved, &mut rest);
}

/// Switching keys between an input secret of degree `n`, lifted to the bootstrap
/// degree `N` through `X -> X^(N/n)`, and the bootstrap secret. A conjugate-invariant
/// input secret enters embedded, as `a_0 + Σ a_k(X^k - X^(2n-k))` of degree `2n`.
#[derive(Clone, Copy, Debug)]
pub struct RingSwitchKeys<S> {
    /// From the input secret to the bootstrap secret.
    pub inbound: S,
    /// From the bootstrap secret to the input secret.
    pub outbound: S,
}

impl<S: GGLWEInfos> RingSwitchKeys<S> {
    /// Layouts of both keys.
    pub fn gglwe_layout(&self) -> RingSwitchKeys<GGLWELayout> {
        RingSwitchKeys {
            inbound: self.inbound.gglwe_layout(),
            outbound: self.outbound.gglwe_layout(),
        }
    }
}

/// Unprepared ring-switch keys.
pub type RingSwitchKeySet<D, W> = RingSwitchKeys<GLWESwitchingKey<D, W>>;

/// Prepared ring-switch keys.
pub type RingSwitchKeysPrepared<D, BE> = RingSwitchKeys<GLWESwitchingKeyPrepared<D, BE>>;

/// Ring-switch key layouts, at the bootstrap degree.
pub type RingSwitchKeysLayout = RingSwitchKeys<GLWESwitchingKeyLayout>;

impl<D: Data, W: ZnxWord> RingSwitchKeySet<D, W> {
    /// Prepares both keys under the bootstrap module.
    pub fn prepare<BE: Backend>(
        &self,
        module: &Module<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<RingSwitchKeysPrepared<BE::OwnedBuf, BE>>
    where
        GLWESwitchingKey<D, W>: GGLWEToBackendRef<BE> + GLWESwitchingKeyDegrees + GGLWEInfos,
        Module<BE>: GLWESwitchingKeyPreparedFactory<BE>,
    {
        anyhow::ensure!(
            self.inbound.n().as_usize() == module.n() && self.outbound.n().as_usize() == module.n(),
            "invalid ring-switch key degree"
        );
        let mut prepare = |key: &GLWESwitchingKey<D, W>| {
            let mut prepared = module.glwe_switching_key_prepared_alloc_from_infos(key);
            module.glwe_switching_key_prepare(&mut prepared, key, scratch);
            prepared
        };
        Ok(RingSwitchKeys {
            inbound: prepare(&self.inbound),
            outbound: prepare(&self.outbound),
        })
    }
}

impl RingSwitchKeysLayout {
    /// Generates both keys between `sk_in`, whose degree divides that of `module`,
    /// and the bootstrap secret `sk`.
    pub fn generate<BE: Backend>(
        &self,
        module: &Module<BE>,
        sk_in: &BackendGLWESecret<BE>,
        sk: &BackendGLWESecret<BE>,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<RingSwitchKeySet<BE::OwnedBuf, BE::ZnxWord>>
    where
        BE::OwnedBuf: HostDataMut,
        Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWESwitchingKeyEncryptSk<BE>,
    {
        anyhow::ensure!(sk.n().as_usize() == module.n(), "invalid bootstrap secret degree");
        anyhow::ensure!(
            module.n().is_multiple_of(sk_in.n().as_usize()),
            "the input secret degree must divide the bootstrap degree"
        );
        anyhow::ensure!(
            sk_in.rank().as_usize() == 1 && sk.rank().as_usize() == 1,
            "ring switching requires rank-1 secrets"
        );
        for key in [&self.inbound, &self.outbound] {
            anyhow::ensure!(
                key.n.as_usize() == module.n() && key.rank_in.as_usize() == 1 && key.rank_out.as_usize() == 1,
                "invalid ring-switch key layout"
            );
        }
        let mut encrypt = |layout: GLWESwitchingKeyLayout, sk_in: &BackendGLWESecret<BE>, sk_out: &BackendGLWESecret<BE>| {
            let mut key = module.glwe_switching_key_alloc_from_infos(&layout);
            module.glwe_switching_key_encrypt_sk(&mut key, sk_in, sk_out, source_xe, source_xa, scratch);
            key
        };
        Ok(RingSwitchKeys {
            inbound: encrypt(self.inbound, sk_in, sk),
            outbound: encrypt(self.outbound, sk, sk_in),
        })
    }
}

/// Layouts of the keys a fold takes, which size it before or without them.
#[derive(Clone, Copy, Debug)]
pub struct CKKSFoldKeysLayout {
    /// Ring-switch key layouts, or `None` when the inputs are under the bootstrap
    /// secret at its degree.
    pub ring_switch: Option<RingSwitchKeys<GGLWELayout>>,
    /// Layout of the automorphism keys of the input secret, which split real pairs
    /// and sparse inputs.
    pub automorphism: Option<GGLWELayout>,
}

/// The secrets the keys of a fold are encrypted under, as [`CKKSFoldKeysLayout`] validates
/// them, each at the degree of the ring it lives in: the inputs' degree, or the
/// conjugate-invariant degree for embedded conjugate-invariant inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoldSecrets {
    /// The secret of the inputs.
    pub input: SecretDescription,
    /// The secret of the bootstrapping.
    pub bootstrap: SecretDescription,
}

/// The inbound ring-switch key under the bootstrapping secret, the outbound one and the
/// automorphism keys under the input secret. These keys belong to no preset or plan.
impl ValidateSecurity for CKKSFoldKeysLayout {
    type Secrets = FoldSecrets;

    fn moduli(&self, secrets: &FoldSecrets) -> Vec<Modulus> {
        let mut moduli = Vec::new();
        if let Some(ring_switch) = &self.ring_switch {
            moduli.push(Modulus::of(
                "inbound ring-switch key",
                secrets.bootstrap,
                &ring_switch.inbound,
            ));
            moduli.push(Modulus::of("outbound ring-switch key", secrets.input, &ring_switch.outbound));
        }
        if let Some(automorphism) = &self.automorphism {
            moduli.push(Modulus::of("automorphism key", secrets.input, automorphism));
        }
        moduli
    }
}

#[cfg(test)]
mod tests {
    use std::io::ErrorKind;

    use super::{read_presence, write_presence};

    #[test]
    fn presence_refuses_another_tag_than_the_receivers() {
        for present in [false, true] {
            let mut tag = Vec::new();
            write_presence(present, &mut tag).unwrap();
            assert_eq!(tag, [u8::from(present)]);
            read_presence(present, &mut tag.as_slice()).unwrap();
            for other in [u8::from(!present), 2] {
                let err = read_presence(present, &mut [other].as_slice()).unwrap_err();
                assert_eq!(err.kind(), ErrorKind::InvalidData, "receiver {present}, tag {other}");
            }
        }
    }
}
