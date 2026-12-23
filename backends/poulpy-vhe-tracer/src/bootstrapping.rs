//! The ciphertexts of CKKS and the keys of its bootstrap as operands of a traced run.

use poulpy_ckks::{
    CKKSInfos, CKKSLayout, CKKSResult,
    layouts::{
        BootstrappingKeySet, BootstrappingKeysLayout, BootstrappingPlan, CKKSCiphertext, CKKSCiphertextAlloc, EncapsulationKeys,
    },
};
use poulpy_core::layouts::{GLWEInfos, SetGaloisElement};
use poulpy_hal::{
    AlignedBuf,
    layouts::{Backend, ConjugateInvariant, Module, Ring, Standard},
    oep::HalVecZnxImpl,
};
use poulpy_vhe::{
    ChainBindings,
    error::{Result, VHEError},
    layouts::CircuitOperandRole,
};

use crate::{
    CoreTracing, Holder, Output, TracedChain, Tracer,
    core_impl::{ciphertext_placeholder, set_degrees},
};

/// Runs `$visit` on each key of a set in the order the run declares them: the rotation keys by Galois element, the
/// tensor key, the encapsulation keys, the first-factor keys by Galois element and the conversion keys.
macro_rules! for_each_key {
    ($keys:expr, |$key:ident| $visit:expr) => {{
        let BootstrappingKeySet {
            rotation_keys,
            tensor_key,
            ci_tensor_key,
            encapsulation_keys,
            first_factor_keys,
            conversion_keys,
        } = $keys;
        let mut rotations: Vec<_> = rotation_keys.into_iter().collect();
        rotations.sort_unstable_by_key(|(p, _)| **p);
        for (_, $key) in rotations {
            $visit;
        }
        if let Some($key) = tensor_key {
            $visit;
        }
        if let Some($key) = ci_tensor_key {
            $visit;
        }
        if let Some(EncapsulationKeys {
            dense_to_sparse: $key,
            sparse_to_dense,
            ..
        }) = encapsulation_keys
        {
            $visit;
            if let Some($key) = sparse_to_dense {
                $visit;
            }
        }
        let mut factors: Vec<_> = first_factor_keys.into_iter().collect();
        factors.sort_unstable_by_key(|(p, _)| **p);
        for (_, $key) in factors {
            $visit;
        }
        if let Some(($key, embed)) = conversion_keys {
            $visit;
            let $key = embed;
            $visit;
        }
    }};
}

/// Declares the operands of CKKS as operands of a traced run. [`CoreTracing`] declares single keys, and
/// [`CoreTracing::declare_glwe`] a ciphertext or a plaintext the caller allocated.
pub trait CKKSTracing {
    /// A ciphertext of the layout and the CKKS metadata of `infos`, declared as [`CoreTracing::declare_ciphertext`] does.
    /// `infos` is a [`CKKSLayout`](poulpy_ckks::CKKSLayout) or a numeric ciphertext.
    ///
    /// # Panics
    ///
    /// For rank 0, before the declaration.
    fn declare_ckks_ciphertext<Rg: Ring, A: GLWEInfos + CKKSInfos>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        infos: &A,
    ) -> CKKSCiphertext<AlignedBuf, i64, Rg>;

    /// The symbolic keys of a bootstrap along `plan`, of layout `layout`, each declared an operand of role
    /// [`Key`](CircuitOperandRole::Key) that `holder` holds. The run prepares and reads them as it does generated keys.
    /// [`TracedChain::bind_bootstrapping_keys`] binds the generated ones.
    ///
    /// # Errors
    ///
    /// As [`BootstrappingPlan::alloc_keys`], before any declaration.
    fn declare_bootstrapping_keys(
        &self,
        holder: Holder,
        plan: &BootstrappingPlan,
        layout: &BootstrappingKeysLayout,
    ) -> CKKSResult<BootstrappingKeySet<AlignedBuf, i64>>;
}

impl CKKSTracing for Module<Tracer> {
    fn declare_ckks_ciphertext<Rg: Ring, A: GLWEInfos + CKKSInfos>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        infos: &A,
    ) -> CKKSCiphertext<AlignedBuf, i64, Rg> {
        let mut a = ciphertext_placeholder(infos, |glwe_layout| {
            self.ckks_ciphertext_alloc_from_infos(&CKKSLayout {
                glwe_layout,
                meta: infos.meta(),
            })
        });
        self.declare_glwe(role, holder, &mut a);
        a
    }

    fn declare_bootstrapping_keys(
        &self,
        holder: Holder,
        plan: &BootstrappingPlan,
        layout: &BootstrappingKeysLayout,
    ) -> CKKSResult<BootstrappingKeySet<AlignedBuf, i64>> {
        let mut keys = plan.alloc_keys(self, layout)?;
        // What key generation records beside the rows, which the operations check.
        for (p, key) in &mut keys.rotation_keys {
            key.set_p(*p);
        }
        if let Some(encapsulation) = &mut keys.encapsulation_keys {
            set_degrees(&mut encapsulation.dense_to_sparse);
            encapsulation.sparse_to_dense.as_mut().map(set_degrees);
        }
        keys.first_factor_keys.values_mut().for_each(set_degrees);
        if let Some((trace, embed)) = &mut keys.conversion_keys {
            set_degrees(trace);
            set_degrees(embed);
        }
        for_each_key!(&mut keys, |key| self.declare_gglwe(CircuitOperandRole::Key, holder, key));
        Ok(keys)
    }
}

impl TracedChain {
    /// Writes into `bindings` the keys of a bootstrap that
    /// [`declare_bootstrapping_keys`](CKKSTracing::declare_bootstrapping_keys) declared, of role
    /// [`Key`](CircuitOperandRole::Key), or that the run generated, the outputs of [`Output::bootstrapping_keys`]. `index` is the
    /// number of operands of `role` before them.
    ///
    /// The bindings cover the ordered GGLWE columns. The caller checks that the key set and its metadata,
    /// including the Galois elements, agree with the plan and layout.
    ///
    /// # Errors
    ///
    /// As [`Self::bind_gglwe`], for each key.
    pub fn bind_bootstrapping_keys<BE>(
        &self,
        module: &Module<BE>,
        bindings: &mut ChainBindings<'_, BE>,
        role: CircuitOperandRole,
        index: usize,
        keys: &BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>,
    ) -> Result<()>
    where
        BE: Backend + HalVecZnxImpl<Standard> + HalVecZnxImpl<ConjugateInvariant>,
    {
        let mut indices = index..;
        for_each_key!(keys, |key| {
            let index = indices.next().ok_or(VHEError::Circuit)?;
            self.bind_gglwe(module, bindings, role, index, key)?
        });
        Ok(())
    }
}

impl Output {
    /// The keys of a bootstrap the run generated, an output operand each. [`TracedChain::bind_bootstrapping_keys`] binds the
    /// numeric ones.
    pub fn bootstrapping_keys(keys: &BootstrappingKeySet<AlignedBuf, i64>) -> Vec<Self> {
        let mut outputs = Vec::new();
        for_each_key!(keys, |key| outputs.push(Self::gglwe(key)));
        outputs
    }
}
