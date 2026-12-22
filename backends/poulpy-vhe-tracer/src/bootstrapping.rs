//! The keys of a CKKS bootstrap as operands of a traced run.

use poulpy_ckks::{
    CKKSResult,
    layouts::{BootstrappingKeySet, BootstrappingKeysLayout, BootstrappingPlan, EncapsulationKeys},
};
use poulpy_core::layouts::{GLWESwitchingKeyDegreesMut, LWEInfos, SetGaloisElement};
use poulpy_hal::{
    AlignedBuf,
    layouts::{Backend, ConjugateInvariant, Module, Standard},
    oep::HalVecZnxImpl,
};
use poulpy_vhe::{
    ChainBindings,
    error::{Result, VHEError},
    layouts::CircuitOperandRole,
};

use crate::{CoreTracing, Holder, TracedChain, Tracer};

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

/// Declares the operands of CKKS as operands of a traced run. [`CoreTracing::declare_glwe`] takes its ciphertexts.
pub trait CKKSTracing {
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
        fn set_degrees<K: GLWESwitchingKeyDegreesMut + LWEInfos>(key: &mut K) {
            let n = key.n();
            *key.input_degree() = n;
            *key.output_degree() = n;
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
    /// [`declare_bootstrapping_keys`](CKKSTracing::declare_bootstrapping_keys) declared. `index` is the number of
    /// operands of role [`Key`](CircuitOperandRole::Key) declared before them.
    ///
    /// The keys are those of the declared plan and layout. Others are bound in the same order when their layouts agree,
    /// and the verifier then rejects the proof.
    ///
    /// # Errors
    ///
    /// As [`Self::bind_gglwe`], for each key.
    pub fn bind_bootstrapping_keys<BE>(
        &self,
        module: &Module<BE>,
        bindings: &mut ChainBindings<'_, BE>,
        index: usize,
        keys: &BootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>,
    ) -> Result<()>
    where
        BE: Backend + HalVecZnxImpl<Standard> + HalVecZnxImpl<ConjugateInvariant>,
    {
        let mut indices = index..;
        for_each_key!(keys, |key| {
            let index = indices.next().ok_or(VHEError::Circuit)?;
            self.bind_gglwe(module, bindings, CircuitOperandRole::Key, index, key)?
        });
        Ok(())
    }
}
