//! The tracer uses both rings of the supplied core operations and declares their containers.

use poulpy_core::layouts::{
    GGLWE, GGLWEAlloc, GGLWEInfos, GGLWEToBackendMut, GGLWEToBackendRef, GLWE, GLWEAlloc, GLWEAutomorphismKey,
    GLWEAutomorphismKeyAlloc, GLWECIEmbedKey, GLWECIEmbedKeyAlloc, GLWECITraceKey, GLWECITraceKeyAlloc, GLWEInfos,
    GLWESwitchingKey, GLWESwitchingKeyAlloc, GLWESwitchingKeyDegreesMut, GLWETensorKey, GLWETensorKeyAlloc, GLWEToBackendMut,
    GLWEToBackendRef, GLWEToLWEKey, GLWEToLWEKeyAlloc, LWEInfos, LWESwitchingKey, LWESwitchingKeyAlloc, LWEToGLWEKey,
    LWEToGLWEKeyAlloc, SetGaloisElement,
};
use poulpy_hal::{
    AlignedBuf,
    layouts::{Backend, Module, Ring, Standard, VecZnxBackendRef, mat_znx_at_backend_ref_from_ref, vec_znx_backend_ref_from_ref},
    oep::HalVecZnxImpl,
};
use poulpy_vhe::{
    ChainBindings,
    error::{Result, VHEError},
    layouts::{CircuitOperand, CircuitOperandRole},
};

use crate::{Holder, Output, TracedChain, Tracer, Tracing};

poulpy_core::impl_core_reference_full!(Tracer);
poulpy_core::impl_conversion_reference_full!(Tracer);
poulpy_core::impl_lwe_keyswitch_reference_full!(Tracer);
poulpy_core::impl_lwe_key_encryption_reference_full!(Tracer);
poulpy_core::impl_lwe_key_preparation_derived_full!(Tracer);
poulpy_core::impl_lwe_key_decompression_derived_full!(Tracer);
poulpy_core::impl_glwe_pack_derived_full!(Tracer);
poulpy_core::impl_glwe_rotate_reference_full!(Tracer);
poulpy_core::impl_ggsw_rotate_derived_full!(Tracer);
poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(Tracer);
poulpy_core::impl_glwe_ci_conversion_reference_full!(Tracer);

/// Declares the containers of `poulpy-core` as operands of a traced run. Each knows its radix width and its columns.
///
/// The methods that take a layout allocate the container and return it: a placeholder that holds symbols, which the
/// computation reads as it does a ciphertext or a key. Those of a key declare it an operand of role
/// [`Key`](CircuitOperandRole::Key).
/// [`declare_glwe`](Self::declare_glwe) and [`declare_gglwe`](Self::declare_gglwe) take any other container.
pub trait CoreTracing {
    /// A ciphertext of layout `infos`, declared as [`Self::declare_glwe`] does, its canonical flag set.
    /// [`TracedChain::bind_glwe`] binds the numeric one.
    fn declare_ciphertext<Rg: Ring, A: GLWEInfos>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        infos: &A,
    ) -> GLWE<AlignedBuf, i64, Rg>;

    /// An evaluation key of layout `infos`, of the type `K` the computation reads. [`TracedChain::bind_gglwe`] binds the
    /// numeric one.
    fn declare_evaluation_key<Rg: Ring, K: EvaluationKey<Rg>>(&self, holder: Holder, infos: &impl GGLWEInfos) -> K;

    /// An automorphism key of layout `infos` for the Galois element `p`, which no layout holds.
    /// [`TracedChain::bind_gglwe`] binds the numeric one.
    fn declare_automorphism_key<Rg: Ring, A: GGLWEInfos>(
        &self,
        holder: Holder,
        p: i64,
        infos: &A,
    ) -> GLWEAutomorphismKey<AlignedBuf, i64, Rg>;

    /// Declares the body and the masks of `a`, in this order, one operand of the run, as
    /// [`Tracing::declare_vec_znx`] does. A plaintext has its body only.
    fn declare_glwe<Rg: Ring, A: GLWEToBackendMut<Tracer, Rg>>(&self, role: CircuitOperandRole, holder: Holder, a: &mut A);

    /// Declares the rows of `a` one operand of the run, as [`Tracing::declare_mat_znx`] does. It takes every evaluation
    /// key as well.
    fn declare_gglwe<Rg: Ring, A: GGLWEToBackendMut<Tracer, Rg>>(&self, role: CircuitOperandRole, holder: Holder, a: &mut A);
}

/// An evaluation key that [`CoreTracing::declare_evaluation_key`] declares from its layout alone. Every one is a GGLWE,
/// and its type tells what it serves.
///
/// A key that records the degrees of its two secrets has them at its own degree. For a secret of a smaller degree, set
/// [`input_degree`](GLWESwitchingKeyDegreesMut::input_degree) or
/// [`output_degree`](GLWESwitchingKeyDegreesMut::output_degree) on the declared key.
pub trait EvaluationKey<Rg: Ring = Standard>: GGLWEToBackendMut<Tracer, Rg> + Sized {
    /// The container of layout `infos`, with what key generation records in it beside the rows.
    fn alloc(module: &Module<Tracer>, infos: &impl GGLWEInfos) -> Self;
}

macro_rules! impl_evaluation_key {
    ($([$($generics:tt)*] $key:ty, $ring:ty, $alloc:ident, $record:expr;)*) => {$(
        impl<$($generics)*> EvaluationKey<$ring> for $key {
            fn alloc(module: &Module<Tracer>, infos: &impl GGLWEInfos) -> Self {
                let mut key: Self = module.$alloc(infos);
                $record(&mut key);
                key
            }
        }
    )*};
}

impl_evaluation_key! {
    [Rg: Ring] GGLWE<AlignedBuf, i64, Rg>, Rg, gglwe_alloc_from_infos, |_| ();
    [Rg: Ring] GLWETensorKey<AlignedBuf, i64, Rg>, Rg, glwe_tensor_key_alloc_from_infos, |_| ();
    [Rg: Ring] GLWESwitchingKey<AlignedBuf, i64, Rg>, Rg, glwe_switching_key_alloc_from_infos, set_degrees;
    [] GLWECIEmbedKey<AlignedBuf, i64>, Standard, glwe_ci_embed_key_alloc_from_infos, set_degrees;
    [] GLWECITraceKey<AlignedBuf, i64>, Standard, glwe_ci_trace_key_alloc_from_infos, set_degrees;
    [] LWESwitchingKey<AlignedBuf, i64>, Standard, lwe_switching_key_alloc_from_infos, set_degrees;
    [] LWEToGLWEKey<AlignedBuf, i64>, Standard, lwe_to_glwe_key_alloc_from_infos, set_degrees;
    [] GLWEToLWEKey<AlignedBuf, i64>, Standard, glwe_to_lwe_key_alloc_from_infos, set_degrees;
}

/// Records in `key` what key generation does for secrets of its degree.
pub(crate) fn set_degrees<K: GLWESwitchingKeyDegreesMut + LWEInfos>(key: &mut K) {
    let n = key.n();
    *key.input_degree() = n;
    *key.output_degree() = n;
}

impl CoreTracing for Module<Tracer> {
    fn declare_ciphertext<Rg: Ring, A: GLWEInfos>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        infos: &A,
    ) -> GLWE<AlignedBuf, i64, Rg> {
        let mut a = self.glwe_alloc_from_infos(infos);
        self.declare_glwe(role, holder, &mut a);
        a
    }

    fn declare_evaluation_key<Rg: Ring, K: EvaluationKey<Rg>>(&self, holder: Holder, infos: &impl GGLWEInfos) -> K {
        let mut key = K::alloc(self, infos);
        self.declare_gglwe(CircuitOperandRole::Key, holder, &mut key);
        key
    }

    fn declare_automorphism_key<Rg: Ring, A: GGLWEInfos>(
        &self,
        holder: Holder,
        p: i64,
        infos: &A,
    ) -> GLWEAutomorphismKey<AlignedBuf, i64, Rg> {
        let mut key = self.glwe_automorphism_key_alloc_from_infos(infos);
        key.set_p(p);
        self.declare_gglwe(CircuitOperandRole::Key, holder, &mut key);
        key
    }

    fn declare_glwe<Rg: Ring, A: GLWEToBackendMut<Tracer, Rg>>(&self, role: CircuitOperandRole, holder: Holder, a: &mut A) {
        let mut a = a.to_backend_mut();
        let (base2k, cols) = (a.base2k().as_usize(), a.data().cols());
        self.declare_vec_znx(role, holder, base2k, a.data_mut(), 0..cols);
    }

    fn declare_gglwe<Rg: Ring, A: GGLWEToBackendMut<Tracer, Rg>>(&self, role: CircuitOperandRole, holder: Holder, a: &mut A) {
        let mut a = a.to_backend_mut();
        let base2k = a.base2k().as_usize();
        self.declare_mat_znx(role, holder, base2k, a.data_mut());
    }
}

impl TracedChain {
    /// Writes into `bindings` the `cols` columns `column` gives of operand `index` among those of role `role`.
    fn bind<'a, BE, Rg: Ring>(
        &self,
        module: &Module<BE>,
        bindings: &mut ChainBindings<'_, BE>,
        (role, index): (CircuitOperandRole, usize),
        (base2k, cols): (usize, usize),
        column: impl Fn(usize) -> (VecZnxBackendRef<'a, BE, Rg>, usize),
    ) -> Result<()>
    where
        BE: Backend + HalVecZnxImpl<Rg> + 'a,
    {
        self.check(bindings)?;
        // A column a map writes is an operand no caller declared.
        let declared = |operand: &&CircuitOperand| {
            let (block, value) = self.locations[operand.start];
            let mut wires = self.chain.blocks()[block].incoming();
            operand.role == role && !wires.any(|(wire, _)| wire.to == value)
        };
        let operand = self.operands.iter().filter(declared).nth(index).ok_or(VHEError::Circuit)?;
        if operand.cols != cols {
            return Err(VHEError::Circuit);
        }
        for col in 0..cols {
            let (block, value) = self.locations[operand.start + col];
            let (a, a_col) = column(col);
            bindings.write(module, block, value, base2k, &a, a_col)?;
        }
        Ok(())
    }

    /// Writes into `bindings` the body and the masks of `a`, operand `index` among those of role `role` in the order
    /// they were declared. A verifier binds its inputs and its outputs with it.
    ///
    /// # Errors
    ///
    /// [`VHEError::Circuit`] for bindings of another chain, an operand the run did not declare, of another layout than
    /// `a` or that the verifier does not hold, or an input or a plaintext that is not canonical. Discard the bindings on
    /// error.
    pub fn bind_glwe<BE, Rg, A>(
        &self,
        module: &Module<BE>,
        bindings: &mut ChainBindings<'_, BE>,
        role: CircuitOperandRole,
        index: usize,
        a: &A,
    ) -> Result<()>
    where
        BE: Backend + HalVecZnxImpl<Rg>,
        Rg: Ring,
        A: GLWEToBackendRef<BE, Rg>,
    {
        let a = a.to_backend_ref();
        // Nodes write the outputs, and no node those two.
        if !a.is_canonical() && matches!(role, CircuitOperandRole::Input | CircuitOperandRole::Plaintext) {
            return Err(VHEError::Circuit);
        }
        let layout = (a.base2k().as_usize(), a.data().cols());
        self.bind(module, bindings, (role, index), layout, |col| {
            (vec_znx_backend_ref_from_ref::<BE, Rg>(a.data()), col)
        })
    }

    /// Writes into `bindings` the rows of `a`, as [`Self::bind_glwe`] does a ciphertext. It takes every evaluation key.
    ///
    /// # Errors
    ///
    /// As [`Self::bind_glwe`].
    pub fn bind_gglwe<BE, Rg, A>(
        &self,
        module: &Module<BE>,
        bindings: &mut ChainBindings<'_, BE>,
        role: CircuitOperandRole,
        index: usize,
        a: &A,
    ) -> Result<()>
    where
        BE: Backend + HalVecZnxImpl<Rg>,
        Rg: Ring,
        A: GGLWEToBackendRef<BE, Rg>,
    {
        let a = a.to_backend_ref();
        let (data, cols_in, cols_out) = (a.data(), a.data().cols_in(), a.data().cols_out());
        let layout = (a.base2k().as_usize(), data.rows() * cols_in * cols_out);
        self.bind(module, bindings, (role, index), layout, |col| {
            let cell = col / cols_out;
            let row = mat_znx_at_backend_ref_from_ref::<BE, Rg>(data, cell / cols_in, cell % cols_in);
            (row, col % cols_out)
        })
    }
}

impl Output {
    /// The body and the masks of `a` as an output operand of a traced run, as [`Self::vec_znx`] reads them.
    pub fn glwe<Rg: Ring, A: GLWEToBackendRef<Tracer, Rg>>(a: &A) -> Self {
        let a = a.to_backend_ref();
        Self::vec_znx(a.data(), a.base2k().as_usize(), 0..a.data().cols())
    }

    /// The rows of `a` as an output operand of a traced run, as [`Self::mat_znx`] reads them.
    pub fn gglwe<Rg: Ring, A: GGLWEToBackendRef<Tracer, Rg>>(a: &A) -> Self {
        let a = a.to_backend_ref();
        Self::mat_znx(a.data(), a.base2k().as_usize())
    }
}
