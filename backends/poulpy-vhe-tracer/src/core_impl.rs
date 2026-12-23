//! The tracer uses both rings of the supplied core operations and declares their containers.

use poulpy_core::{
    GetDistributionMut,
    api::{
        GGLWEPreparedFactory, GLWEAutomorphismKeyPreparedFactory, GLWECIKeyPreparedFactory, GLWESwitchingKeyPreparedFactory,
        GLWETensorKeyPreparedFactory, GLWEToLWEKeyPreparedFactory, LWESwitchingKeyPreparedFactory, LWEToGLWEKeyPreparedFactory,
    },
    layouts::{
        Base2K, GGLWE, GGLWEAlloc, GGLWEInfos, GGLWEToBackendMut, GGLWEToBackendRef, GLWE, GLWEAlloc, GLWEAutomorphismKey,
        GLWEAutomorphismKeyAlloc, GLWECIEmbedKey, GLWECIEmbedKeyAlloc, GLWECITraceKey, GLWECITraceKeyAlloc, GLWEInfos,
        GLWELayout, GLWESecret, GLWESecretAlloc, GLWESwitchingKey, GLWESwitchingKeyAlloc, GLWESwitchingKeyDegreesMut,
        GLWETensorKey, GLWETensorKeyAlloc, GLWEToBackendMut, GLWEToBackendRef, GLWEToLWEKey, GLWEToLWEKeyAlloc, LWEInfos,
        LWESwitchingKey, LWESwitchingKeyAlloc, LWEToGLWEKey, LWEToGLWEKeyAlloc, SetGaloisElement, SetK,
        prepared::{
            GGLWEPrepared, GLWEAutomorphismKeyPrepared, GLWECIEmbedKeyPrepared, GLWECITraceKeyPrepared, GLWESwitchingKeyPrepared,
            GLWETensorKeyPrepared, GLWEToLWEKeyPrepared, LWESwitchingKeyPrepared, LWEToGLWEKeyPrepared,
        },
    },
};
use poulpy_hal::{
    AlignedBuf,
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{
        Backend, Module, Ring, ScalarZnxToBackendMut, ScratchOwned, Standard, VecZnxBackendRef, mat_znx_at_backend_ref_from_ref,
        vec_znx_backend_ref_from_ref,
    },
    oep::HalVecZnxImpl,
    sampling::Distribution,
};
use poulpy_vhe::{
    ChainBindings,
    error::{Result, VHEError},
    layouts::{AnchorLaw, CircuitOperand, CircuitOperandRole, CircuitValueLayout},
    oep::assert_anchor_law,
};

use crate::{Holder, Output, TracedChain, Tracer, Tracing, backend::state};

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
/// computation reads as it does a ciphertext or a key. Evaluation keys take role [`Key`](CircuitOperandRole::Key)
/// and secret keys take role [`Secret`](CircuitOperandRole::Secret).
/// [`declare_glwe`](Self::declare_glwe) and [`declare_gglwe`](Self::declare_gglwe) take any other container.
pub trait CoreTracing {
    /// A ciphertext with the precision and allocated limb count of `infos`, declared as [`Self::declare_glwe`]
    /// does, its canonical flag set.
    /// [`TracedChain::bind_glwe`] binds the numeric one.
    fn declare_ciphertext<Rg: Ring, A: GLWEInfos>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        infos: &A,
    ) -> GLWE<AlignedBuf, i64, Rg>;

    /// A secret of the degree and the rank of `infos`, drawn from `dist` and committed to at the radix width `base2k`: an
    /// anchored operand of role [`Secret`](CircuitOperandRole::Secret), whose law [`TracedChain::anchor_law`] gives. Do not
    /// declare a secret the run samples itself.
    ///
    /// # Panics
    ///
    /// Before declaring any column if the rank is zero or [`assert_anchor_law`] refuses the layout or distribution.
    fn declare_secret<Rg: Ring, A: GLWEInfos>(
        &self,
        dist: Distribution,
        base2k: Base2K,
        infos: &A,
    ) -> GLWESecret<AlignedBuf, i64, Rg>;

    /// An evaluation key of stored layout `infos`, of the type `K` the computation reads, prepared or not.
    /// [`TracedChain::bind_gglwe`] binds the key before preparation. Apply a coarser digit width to the prepared
    /// key with [`GGLWEPrepared::with_k_digit`].
    ///
    /// # Panics
    ///
    /// Before declaration if the layout has a stride other than one.
    fn declare_evaluation_key<Rg: Ring, K: EvaluationKey<Rg>>(&self, holder: Holder, infos: &impl GGLWEInfos) -> K;

    /// As [`Self::declare_evaluation_key`], an automorphism key for the Galois element `p`, which no layout holds.
    ///
    /// # Panics
    ///
    /// As [`Self::declare_evaluation_key`].
    fn declare_automorphism_key<Rg: Ring, K: AutomorphismKey<Rg>>(&self, holder: Holder, p: i64, infos: &impl GGLWEInfos) -> K;

    /// Declares the body and the masks of `a`, in this order, one operand of the run, as
    /// [`Tracing::declare_vec_znx`] does. A plaintext has its body only.
    fn declare_glwe<Rg: Ring, A: GLWEToBackendMut<Tracer, Rg>>(&self, role: CircuitOperandRole, holder: Holder, a: &mut A);

    /// Declares the rows of `a` one operand of the run, as [`Tracing::declare_mat_znx`] does. It takes every evaluation
    /// key as well.
    fn declare_gglwe<Rg: Ring, A: GGLWEToBackendMut<Tracer, Rg>>(&self, role: CircuitOperandRole, holder: Holder, a: &mut A);
}

/// An evaluation key that [`CoreTracing::declare_evaluation_key`] declares from its layout alone. Every one is a GGLWE,
/// or a prepared one, and its type tells what it serves.
///
/// A key that records the degrees of its two secrets has them at its own degree. For a secret of a smaller degree, set
/// [`input_degree`](GLWESwitchingKeyDegreesMut::input_degree) or
/// [`output_degree`](GLWESwitchingKeyDegreesMut::output_degree) on the declared key.
pub trait EvaluationKey<Rg: Ring = Standard>: Sized {
    /// The key of stored layout `infos`, declared, with what key generation records in it beside the rows.
    ///
    /// # Panics
    ///
    /// As [`CoreTracing::declare_evaluation_key`].
    fn declare(module: &Module<Tracer>, holder: Holder, infos: &impl GGLWEInfos) -> Self;
}

/// An automorphism key, prepared or not, that [`CoreTracing::declare_automorphism_key`] declares.
pub trait AutomorphismKey<Rg: Ring = Standard>: Sized {
    /// The key of stored layout `infos` for the Galois element `p`, declared.
    ///
    /// # Panics
    ///
    /// As [`CoreTracing::declare_automorphism_key`].
    fn declare(module: &Module<Tracer>, holder: Holder, p: i64, infos: &impl GGLWEInfos) -> Self;
}

fn assert_stored_key(infos: &impl GGLWEInfos) {
    assert!(infos.stride() == 1, "the layout of the key is not the one it is stored at");
}

macro_rules! impl_evaluation_key {
    ($([$($generics:tt)*] $key:ty, $ring:ty, $alloc:ident, $record:expr;)*) => {$(
        impl<$($generics)*> EvaluationKey<$ring> for $key {
            fn declare(module: &Module<Tracer>, holder: Holder, infos: &impl GGLWEInfos) -> Self {
                assert_stored_key(infos);
                let mut key: Self = module.$alloc(infos);
                $record(&mut key);
                module.declare_gglwe::<$ring, _>(CircuitOperandRole::Key, holder, &mut key);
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

impl<Rg: Ring> AutomorphismKey<Rg> for GLWEAutomorphismKey<AlignedBuf, i64, Rg> {
    fn declare(module: &Module<Tracer>, holder: Holder, p: i64, infos: &impl GGLWEInfos) -> Self {
        assert_stored_key(infos);
        let mut key: Self = module.glwe_automorphism_key_alloc_from_infos(infos);
        key.set_p(p);
        module.declare_gglwe::<Rg, _>(CircuitOperandRole::Key, holder, &mut key);
        key
    }
}

/// Per prepared key: its key, its ring, then how `poulpy-core` allocates and prepares it. A key of either ring bounds its
/// ring by the preparation, which each ring implements on its own.
macro_rules! impl_prepared_evaluation_key {
    ($([$($generics:tt)*] $prepared:ty, $key:ty, $ring:ty, $factory:path,
        $alloc:ident, $tmp_bytes:ident, $prepare:ident $(, where $module:ty: $bound:path)?;)*) => {$(
        impl<$($generics)*> EvaluationKey<$ring> for $prepared
        $(where $module: $bound)?
        {
            fn declare(module: &Module<Tracer>, holder: Holder, infos: &impl GGLWEInfos) -> Self {
                let key = <$key as EvaluationKey<$ring>>::declare(module, holder, infos);
                let mut prepared: Self = <Module<Tracer> as $factory>::$alloc(module, &key);
                let mut scratch = ScratchOwned::<Tracer>::alloc(<Module<Tracer> as $factory>::$tmp_bytes(module, &key));
                <Module<Tracer> as $factory>::$prepare(module, &mut prepared, &key, &mut scratch.borrow());
                prepared
            }
        }
    )*};
}

impl_prepared_evaluation_key! {
    [Rg: Ring] GGLWEPrepared<AlignedBuf, Tracer, Rg>, GGLWE<AlignedBuf, i64, Rg>, Rg, GGLWEPreparedFactory<Tracer, Rg>,
        gglwe_prepared_alloc_from_infos, gglwe_prepare_tmp_bytes, gglwe_prepare,
        where Module<Tracer>: GGLWEPreparedFactory<Tracer, Rg>;
    [Rg: Ring] GLWETensorKeyPrepared<AlignedBuf, Tracer, Rg>, GLWETensorKey<AlignedBuf, i64, Rg>, Rg,
        GLWETensorKeyPreparedFactory<Tracer, Rg>,
        glwe_tensor_key_prepared_alloc_from_infos, glwe_tensor_key_prepare_tmp_bytes, glwe_tensor_key_prepare,
        where Module<Tracer>: GLWETensorKeyPreparedFactory<Tracer, Rg>;
    [Rg: Ring] GLWESwitchingKeyPrepared<AlignedBuf, Tracer, Rg>, GLWESwitchingKey<AlignedBuf, i64, Rg>, Rg,
        GLWESwitchingKeyPreparedFactory<Tracer, Rg>,
        glwe_switching_key_prepared_alloc_from_infos, glwe_switching_key_prepare_tmp_bytes, glwe_switching_key_prepare,
        where Module<Tracer>: GLWESwitchingKeyPreparedFactory<Tracer, Rg>;
    [] GLWECIEmbedKeyPrepared<AlignedBuf, Tracer>, GLWECIEmbedKey<AlignedBuf, i64>, Standard, GLWECIKeyPreparedFactory<Tracer>,
        glwe_ci_embed_key_prepared_alloc_from_infos, glwe_ci_key_prepare_tmp_bytes, glwe_ci_key_prepare;
    [] GLWECITraceKeyPrepared<AlignedBuf, Tracer>, GLWECITraceKey<AlignedBuf, i64>, Standard, GLWECIKeyPreparedFactory<Tracer>,
        glwe_ci_trace_key_prepared_alloc_from_infos, glwe_ci_key_prepare_tmp_bytes, glwe_ci_key_prepare;
    [] LWESwitchingKeyPrepared<AlignedBuf, Tracer>, LWESwitchingKey<AlignedBuf, i64>, Standard,
        LWESwitchingKeyPreparedFactory<Tracer>,
        lwe_switching_key_prepared_alloc_from_infos, lwe_switching_key_prepare_tmp_bytes, lwe_switching_key_prepare;
    [] LWEToGLWEKeyPrepared<AlignedBuf, Tracer>, LWEToGLWEKey<AlignedBuf, i64>, Standard, LWEToGLWEKeyPreparedFactory<Tracer>,
        lwe_to_glwe_key_prepared_alloc_from_infos, lwe_to_glwe_key_prepare_tmp_bytes, lwe_to_glwe_key_prepare;
    [] GLWEToLWEKeyPrepared<AlignedBuf, Tracer>, GLWEToLWEKey<AlignedBuf, i64>, Standard, GLWEToLWEKeyPreparedFactory<Tracer>,
        glwe_to_lwe_key_prepared_alloc_from_infos, glwe_to_lwe_key_prepare_tmp_bytes, glwe_to_lwe_key_prepare;
}

impl<Rg: Ring> AutomorphismKey<Rg> for GLWEAutomorphismKeyPrepared<AlignedBuf, Tracer, Rg>
where
    Module<Tracer>: GLWEAutomorphismKeyPreparedFactory<Tracer, Rg>,
{
    fn declare(module: &Module<Tracer>, holder: Holder, p: i64, infos: &impl GGLWEInfos) -> Self {
        type Key<Rg> = GLWEAutomorphismKey<AlignedBuf, i64, Rg>;
        let key = <Key<Rg> as AutomorphismKey<Rg>>::declare(module, holder, p, infos);
        let mut prepared: Self = module.glwe_automorphism_key_prepared_alloc_from_infos(&key);
        let bytes = GLWEAutomorphismKeyPreparedFactory::<Tracer, Rg>::glwe_automorphism_key_prepare_tmp_bytes(module, &key);
        let mut scratch = ScratchOwned::<Tracer>::alloc(bytes);
        module.glwe_automorphism_key_prepare(&mut prepared, &key, &mut scratch.borrow());
        prepared
    }
}

/// Records in `key` what key generation does for secrets of its degree.
pub(crate) fn set_degrees<K: GLWESwitchingKeyDegreesMut + LWEInfos>(key: &mut K) {
    let n = key.n();
    *key.input_degree() = n;
    *key.output_degree() = n;
}

/// Binding checks the whole allocation, even when the computation reads a narrowed ciphertext.
pub(crate) fn ciphertext_placeholder<Rg: Ring, C: GLWEToBackendMut<Tracer, Rg> + SetK>(
    infos: &impl GLWEInfos,
    allocate: impl FnOnce(GLWELayout) -> C,
) -> C {
    let mut a = allocate(GLWELayout {
        k: infos.max_k(),
        ..infos.glwe_layout()
    });
    a.set_k(infos.k());
    a.set_canonical(true);
    a
}

impl CoreTracing for Module<Tracer> {
    fn declare_ciphertext<Rg: Ring, A: GLWEInfos>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        infos: &A,
    ) -> GLWE<AlignedBuf, i64, Rg> {
        let mut a = ciphertext_placeholder(infos, |layout| self.glwe_alloc_from_infos(&layout));
        self.declare_glwe(role, holder, &mut a);
        a
    }

    fn declare_secret<Rg: Ring, A: GLWEInfos>(
        &self,
        dist: Distribution,
        base2k: Base2K,
        infos: &A,
    ) -> GLWESecret<AlignedBuf, i64, Rg> {
        let rank = infos.rank().as_usize();
        assert!(rank != 0, "a declared secret requires a positive rank");
        let column = CircuitValueLayout {
            n: infos.n().as_usize(),
            base2k: base2k.as_usize(),
            size: 1,
        };
        assert_anchor_law(AnchorLaw::Secret(dist), &[column]);
        let mut secret = self.glwe_secret_alloc_from_infos(infos);
        let data = &mut ScalarZnxToBackendMut::<Tracer, Rg>::to_backend_mut(secret.data_mut());
        let mut state = state(self);
        state.declare_scalar(CircuitOperandRole::Secret, Holder::Anchored, column.base2k, data, 0..rank);
        state.operands.last_mut().unwrap().dist = Some(dist);
        *secret.dist_mut() = dist;
        secret
    }

    fn declare_evaluation_key<Rg: Ring, K: EvaluationKey<Rg>>(&self, holder: Holder, infos: &impl GGLWEInfos) -> K {
        K::declare(self, holder, infos)
    }

    fn declare_automorphism_key<Rg: Ring, K: AutomorphismKey<Rg>>(&self, holder: Holder, p: i64, infos: &impl GGLWEInfos) -> K {
        K::declare(self, holder, p, infos)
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
