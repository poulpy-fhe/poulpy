//! The standard ring of [`CKKSOverrideFFT64`]: the core families, its in-place trace counting its calls
//! and adding an extra its query reports, and its factored evaluation counting its calls, which the CKKS probes read.
use super::carry::with_marked_bytes;
use crate::hal_impl::delegating_backend::CKKSOverrideFFT64;
use poulpy_core::layouts::prepared::GGLWEPreparedBackendRef;
use poulpy_core::layouts::{
    EncodedFactoredPolynomial, GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey,
    LWEInfos,
};
use poulpy_core::reference::keyswitching::GGLWEProductDigitsStridedReference;
use poulpy_core::{GLWEAutomorphism, GLWEFactoredOps, GLWEFactoredPrepare, GLWEShift, GLWETrace};
use poulpy_hal::layouts::{
    Module, ScratchArena, Standard, VecZnxBackendMut, VecZnxBackendRef, VecZnxDftBackendMut, VecZnxDftBackendRef,
    VmpPMatBackendRef,
};
use std::cell::Cell;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

thread_local! {
    pub(super) static TRACE_ASSIGN_CALLS: Cell<usize> = const { Cell::new(0) };
    pub(super) static TRACE_EXTRA: Cell<usize> = const { Cell::new(0) };
    pub(super) static CORE_FACTORED_CALLS: Cell<usize> = const { Cell::new(0) };
}

poulpy_core::impl_ggsw_conversion_reference_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_decompression_reference_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_decryption_reference_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_encryption_reference_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_operations_reference_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_preparation_reference_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_secret_reference_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_gglwe_external_product_derived_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_gglwe_keyswitch_derived_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_ggsw_external_product_derived_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_ggsw_keyswitch_derived_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_automorphism_reference_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_glwe_external_product_reference_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_glwe_keyswitch_reference_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_glwe_linear_transformation_reference_full!(CKKSOverrideFFT64, Standard);
poulpy_core::impl_glwe_tensoring_reference_full!(CKKSOverrideFFT64, Standard);

thread_local! {
    /// Set while the SHIP mux hook runs, so that the fused products it makes are told from the others.
    pub(super) static IN_SHIP_MUX: Cell<bool> = const { Cell::new(false) };
}
pub(super) static SHIP_MUX_FUSED_CALLS: AtomicUsize = AtomicUsize::new(0);

// The reference family, the fused product counting the calls the SHIP mux makes.
unsafe impl poulpy_core::oep::GGLWEProductDigitsStridedImpl<Standard> for CKKSOverrideFFT64 {
    fn gglwe_product_digits_strided_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_cols: usize,
        a_size: usize,
        dsize: usize,
        pmat_rows: usize,
        pmat_cols_in: usize,
        pmat_cols_out: usize,
        pmat_size: usize,
    ) -> usize {
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, Standard>>::gglwe_product_digits_strided_tmp_bytes_reference(
            module,
            res_size,
            a_cols,
            a_size,
            dsize,
            pmat_rows,
            pmat_cols_in,
            pmat_cols_out,
            pmat_size,
        )
    }

    fn gglwe_product_digits_strided(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Standard>,
        a: &VecZnxDftBackendRef<'_, Self, Standard>,
        dsize: usize,
        product_limbs: usize,
        pmat: &VmpPMatBackendRef<'_, Self, Standard>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, Standard>>::gglwe_product_digits_strided_reference(
            module,
            res,
            a,
            dsize,
            product_limbs,
            pmat,
            scratch,
        )
    }

    fn gglwe_product_fused_tmp_bytes<K: GGLWEInfos>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize {
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, Standard>>::gglwe_product_fused_tmp_bytes_reference(
            module,
            res_size,
            product_size,
            a_size,
            key_infos,
        )
    }

    fn gglwe_product_fused(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Standard>,
        product_size: usize,
        a: &VecZnxDftBackendRef<'_, Self, Standard>,
        key: &GGLWEPreparedBackendRef<'_, Self, Standard>,
        term_count: usize,
        addends: &[Option<(&VecZnxDftBackendRef<'_, Self, Standard>, usize)>],
        automorphism: Option<&<Self as poulpy_hal::oep::HalVecZnxDftImpl>::AutomorphismPlan>,
        accumulate: bool,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        if IN_SHIP_MUX.get() {
            SHIP_MUX_FUSED_CALLS.fetch_add(1, Relaxed);
        }
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, Standard>>::gglwe_product_fused_reference(
            module,
            res,
            product_size,
            a,
            key,
            term_count,
            addends,
            automorphism,
            accumulate,
            scratch,
        )
    }

    fn gglwe_product_idft_normalize_tmp_bytes<K: GGLWEInfos>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize {
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, Standard>>::gglwe_product_idft_normalize_tmp_bytes_reference(
            module,
            res_size,
            product_size,
            a_size,
            key_infos,
        )
    }

    fn gglwe_product_idft_normalize(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Standard>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_dft: &mut VecZnxDftBackendMut<'_, Self, Standard>,
        a: &VecZnxDftBackendRef<'_, Self, Standard>,
        key: &GGLWEPreparedBackendRef<'_, Self, Standard>,
        term_count: usize,
        addends: &[Option<(&VecZnxDftBackendRef<'_, Self, Standard>, usize)>],
        body: Option<(&VecZnxBackendRef<'_, Self, Standard>, usize)>,
        a_base2k: usize,
        witness: Option<&mut dyn poulpy_core::oep::GGLWEProductRoundings<Self, Standard>>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        match witness {
            None => <Module<Self> as GGLWEProductDigitsStridedReference<Self, Standard>>::gglwe_product_idft_normalize_reference(
                module, res, res_base2k, res_k, res_offset, res_dft, a, key, term_count, addends, body, a_base2k, scratch,
            ),
            Some(witness) => poulpy_core::oep::gglwe_product_idft_normalize_witnessed_derived(
                module, res, res_base2k, res_k, res_offset, res_dft, a, key, term_count, addends, body, a_base2k, witness,
                scratch,
            ),
        }
    }

    fn gglwe_products_from_dft_tmp_bytes<K: GGLWEInfos>(
        module: &Module<Self>,
        count: usize,
        rank: usize,
        source_size: usize,
        key_infos: &K,
    ) -> usize {
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, Standard>>::gglwe_products_from_dft_tmp_bytes_reference(
            module,
            count,
            rank,
            source_size,
            key_infos,
        )
    }

    fn gglwe_products_from_dft(
        module: &Module<Self>,
        p: i64,
        term_count: usize,
        res: &mut [VecZnxDftBackendMut<'_, Self, Standard>],
        output_size: usize,
        accumulate: &[bool],
        sources: &mut [VecZnxDftBackendMut<'_, Self, Standard>],
        source_sizes: &[usize],
        source_base2k: usize,
        key: &GGLWEPreparedBackendRef<'_, Self, Standard>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, Standard>>::gglwe_products_from_dft_reference(
            module,
            p,
            term_count,
            res,
            output_size,
            accumulate,
            sources,
            source_sizes,
            source_base2k,
            key,
            scratch,
        )
    }
}

// The derived body is crate-private to core, so the override runs its same-radix steps, the only ones the probes take.
unsafe impl poulpy_core::oep::GLWETraceImpl<Standard> for CKKSOverrideFFT64 {
    fn glwe_trace_assign_tmp_bytes<A, K>(module: &Module<Self>, a_infos: &A, key_infos: &K) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        TRACE_EXTRA.get()
            + GLWEShift::<Self, Standard>::glwe_shift_tmp_bytes(module, a_infos.size()).max(
                GLWEAutomorphism::<Self, Standard>::glwe_automorphism_tmp_bytes(module, a_infos, a_infos, key_infos),
            )
    }

    fn glwe_trace_assign<R, H>(
        module: &Module<Self>,
        res: &mut R,
        levels: Range<usize>,
        reverse: bool,
        normalize: bool,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Standard> + GLWEInfos,
        H: GetAutomorphismKey<Self, Standard>,
    {
        TRACE_ASSIGN_CALLS.set(TRACE_ASSIGN_CALLS.get() + 1);
        with_marked_bytes(TRACE_EXTRA.get(), scratch, |scratch| {
            for p in GLWETrace::<Self, Standard>::glwe_trace_galois_elements(module, res.n(), levels, reverse) {
                let key = keys.get_automorphism_key(p, res.k()).unwrap();
                assert_eq!(res.base2k(), key.base2k(), "the counted trace runs at the keys' radix only");
                if normalize {
                    module.glwe_rsh_assign(1, res, scratch);
                }
                module.glwe_automorphism_add_assign(res, &key, scratch);
            }
        });
        res.set_noise(None);
    }
}

unsafe impl poulpy_core::oep::GLWEFactoredEvaluationImpl<Standard> for CKKSOverrideFFT64 {
    fn glwe_eval_factored<Ops, R, A, V, P, H>(
        module: &Module<Self>,
        res: &mut R,
        inputs: &[&A],
        temporaries: &mut [V],
        prepared: &mut [<Ops as GLWEFactoredPrepare<Self, Standard>>::Prepared],
        encoded: &EncodedFactoredPolynomial<'_, P>,
        ops: &Ops,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> anyhow::Result<()>
    where
        Ops: GLWEFactoredOps<Self, V, P, Standard> + GLWEFactoredOps<Self, R, P, Standard>,
        A: GLWEToBackendRef<Self, Standard>,
        V: GLWEToBackendRef<Self, Standard>,
        H: GetTensorKey<Self, Standard>,
    {
        CORE_FACTORED_CALLS.set(CORE_FACTORED_CALLS.get() + 1);
        poulpy_core::oep::glwe_eval_factored_derived(module, res, inputs, temporaries, prepared, encoded, ops, tsk, scratch)
    }
}
