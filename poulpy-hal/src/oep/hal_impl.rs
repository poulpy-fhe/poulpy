#![allow(clippy::too_many_arguments)]

use std::ops::Range;

use crate::layouts::{
    Backend, ConjugateInvariant, MatZnxBackendMut, MatZnxBackendRef, Module, Ring, RoundingWitness, ScalarZnxBackendMut,
    ScalarZnxBackendRef, ScratchArena, Standard, VecZnxBackendMut, VecZnxBackendRef, VecZnxBigBackendMut, VecZnxToBackendMut,
};
use crate::prng::{PRNG, PRNGId, refuse_prng};
use crate::sampling::{Distribution, Noise};
use crate::source::{PrivateSeed, Source};

/// Module construction extension point.
///
/// # Safety
/// Implementations must return a module handle that is valid for the backend,
/// the ring degree and both rings, with the transform tables of every degree
/// from `MIN_DEGREE` to `n` on both rings built before it returns, and uphold the
/// [backend safety contract](crate::doc::backend_safety).
pub unsafe trait HalModuleImpl: Backend {
    #[allow(clippy::new_ret_no_self)]
    fn new(n: u64) -> Module<Self>;

    /// Waits until every operation previously submitted through `module` has completed.
    ///
    /// A backend that completes each call before returning keeps this default.
    /// A backend that defers execution must override it, see the
    /// synchronization section of the backend safety contract.
    fn synchronize(module: &Module<Self>) {
        let _ = module;
    }
}

/// Coefficient-domain `VecZnx` extension point.
///
/// # Safety
/// Implementations must uphold the [backend safety contract](crate::doc::backend_safety)
/// for layout access, aliasing, scratch usage, arithmetic correctness, and rings.
pub unsafe trait HalVecZnxImpl<Rg: Ring = Standard>: Backend {
    fn vec_znx_zero(module: &Module<Self>, res: &mut VecZnxBackendMut<'_, Self, Rg>, res_col: usize);

    /// [`Self::vec_znx_zero`] on `cols` consecutive columns. Default body: `vec_znx_zero_columns_derived`, one call per column.
    fn vec_znx_zero_columns(module: &Module<Self>, cols: usize, res: &mut VecZnxBackendMut<'_, Self, Rg>, res_col: usize) {
        crate::oep::vec_znx_zero_columns_derived::<Self, Rg>(module, cols, res, res_col)
    }

    fn vec_znx_normalize_tmp_bytes(module: &Module<Self>) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn vec_znx_normalize(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// [`Self::vec_znx_normalize`] on `cols` consecutive columns. Default body: `vec_znx_normalize_columns_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_normalize_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_normalize_columns_derived::<Self, Rg>(
            module, cols, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, scratch,
        )
    }

    fn vec_znx_normalize_assign(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        a_offset: i64,
        a: &mut VecZnxBackendMut<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// [`Self::vec_znx_normalize_assign`] on `cols` consecutive columns. Default body: `vec_znx_normalize_columns_assign_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_normalize_columns_assign(
        module: &Module<Self>,
        cols: usize,
        base2k: usize,
        k: usize,
        a_offset: i64,
        a: &mut VecZnxBackendMut<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_normalize_columns_assign_derived::<Self, Rg>(module, cols, base2k, k, a_offset, a, a_col, scratch)
    }

    /// See [`crate::api::VecZnxGadgetDecomposeTmpBytes`].
    fn vec_znx_gadget_decompose_tmp_bytes(module: &Module<Self>) -> usize;

    /// See [`crate::api::VecZnxGadgetDecompose`].
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_gadget_decompose(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        base2k: usize,
        k_digit: usize,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// [`Self::vec_znx_gadget_decompose`] on `cols` consecutive columns. Default body: `vec_znx_gadget_decompose_columns_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_gadget_decompose_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        base2k: usize,
        k_digit: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_gadget_decompose_columns_derived::<Self, Rg>(
            module, cols, res, res_col, a, a_col, base2k, k_digit, scratch,
        )
    }

    fn vec_znx_add(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    );

    fn vec_znx_add_assign(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_add_assign`] on `cols` consecutive columns. Default body: `vec_znx_add_columns_assign_derived`, one call per column.
    fn vec_znx_add_columns_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_add_columns_assign_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    /// `res[res_col][res_limb] += a[a_col]`, the scalar seen as a one-limb
    /// `VecZnx`. Default body: `vec_znx_add_scalar_assign_derived`, an
    /// `add_assign` on the one-limb window of `res`.
    fn vec_znx_add_scalar_assign(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        res_limb: usize,
        a: &ScalarZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_add_scalar_assign_derived::<Self, Rg>(module, res, res_col, res_limb, a, a_col)
    }

    fn vec_znx_sub(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    );

    fn vec_znx_sub_assign(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    fn vec_znx_sub_negate_assign(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    fn vec_znx_negate(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    fn vec_znx_negate_assign(module: &Module<Self>, a: &mut VecZnxBackendMut<'_, Self, Rg>, a_col: usize);

    /// Returns scratch bytes for the whole right-shift family, [`Self::vec_znx_rsh`],
    /// [`Self::vec_znx_rsh_add`], [`Self::vec_znx_rsh_sub`] and
    /// [`Self::vec_znx_rsh_assign`], on a destination of `res_size` limbs.
    /// Default body: `vec_znx_rsh_tmp_bytes_derived`.
    ///
    /// Family rule: the value must cover the `res_size`-limb temporary the `_add`
    /// / `_sub` / `_assign` default bodies carve, not only the carry
    /// `vec_znx_rsh` itself needs. A backend that overrides some but not all
    /// bodies of the family must therefore either leave this on the default or
    /// return a value large enough for the ones it did not override.
    /// A backend that fuses both `_add` and `_sub` still covers the aligned
    /// temporary plus the scratch of its own [`Self::vec_znx_rsh`]: a backend
    /// wrapping it to report the shifted column, which a fused body never
    /// writes, runs that composition on this many bytes.
    fn vec_znx_rsh_tmp_bytes(module: &Module<Self>, res_size: usize) -> usize {
        crate::oep::vec_znx_rsh_tmp_bytes_derived::<Self, Rg>(module, res_size)
    }

    /// `res[res_col] = a[a_col] / 2^k` at the same radix. Default body:
    /// `vec_znx_rsh_derived`, a `vec_znx_normalize` with `offset = -k`; it uses
    /// only the normalization carry out of [`Self::vec_znx_rsh_tmp_bytes`].
    fn vec_znx_rsh(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_rsh_derived::<Self, Rg>(module, base2k, k, res, res_col, a, a_col, scratch)
    }

    /// [`Self::vec_znx_rsh`] on `cols` consecutive columns. Default body: `vec_znx_rsh_columns_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_rsh_columns(
        module: &Module<Self>,
        cols: usize,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_rsh_columns_derived::<Self, Rg>(module, cols, base2k, k, res, res_col, a, a_col, scratch)
    }

    /// `res[res_col] += a[a_col] / 2^k`. Default body: `vec_znx_rsh_add_derived`,
    /// a `vec_znx_rsh` into a `res.size()`-limb temporary carved out of
    /// [`Self::vec_znx_rsh_tmp_bytes`], then `vec_znx_add_assign`.
    fn vec_znx_rsh_add(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_rsh_add_derived::<Self, Rg>(module, base2k, k, res, res_col, a, a_col, scratch)
    }

    /// Returns scratch bytes for the whole left-shift family, [`Self::vec_znx_lsh`],
    /// [`Self::vec_znx_lsh_add`], [`Self::vec_znx_lsh_sub`] and
    /// [`Self::vec_znx_lsh_assign`], on a destination of `res_size` limbs.
    /// Default body: `vec_znx_lsh_tmp_bytes_derived`.
    ///
    /// Family rule: the value must cover the `res_size`-limb temporary the `_add`
    /// / `_sub` / `_assign` default bodies carve, not only the carry
    /// `vec_znx_lsh` itself needs. A backend that overrides some but not all
    /// bodies of the family must therefore either leave this on the default or
    /// return a value large enough for the ones it did not override.
    /// For example, a backend can override `vec_znx_lsh_assign` and leave
    /// this `_tmp_bytes` on the default.
    /// A backend that fuses both `_add` and `_sub` still covers the aligned
    /// temporary plus the scratch of its own [`Self::vec_znx_lsh`]: a backend
    /// wrapping it to report the shifted column, which a fused body never
    /// writes, runs that composition on this many bytes.
    fn vec_znx_lsh_tmp_bytes(module: &Module<Self>, res_size: usize) -> usize {
        crate::oep::vec_znx_lsh_tmp_bytes_derived::<Self, Rg>(module, res_size)
    }

    /// `res[res_col] = a[a_col] * 2^k` at the same radix. Default body:
    /// `vec_znx_lsh_derived`, a `vec_znx_normalize` with `offset = +k`; it uses
    /// only the normalization carry out of [`Self::vec_znx_lsh_tmp_bytes`].
    fn vec_znx_lsh(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_lsh_derived::<Self, Rg>(module, base2k, k, res, res_col, a, a_col, scratch)
    }

    /// `res[res_col] += a[a_col] * 2^k`. Default body: `vec_znx_lsh_add_derived`,
    /// a `vec_znx_lsh` into a `res.size()`-limb temporary carved out of
    /// [`Self::vec_znx_lsh_tmp_bytes`], then `vec_znx_add_assign`.
    fn vec_znx_lsh_add(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_lsh_add_derived::<Self, Rg>(module, base2k, k, res, res_col, a, a_col, scratch)
    }

    /// `res[res_col] -= a[a_col] * 2^k`. Default body: `vec_znx_lsh_sub_derived`,
    /// a `vec_znx_lsh` into a `res.size()`-limb temporary carved out of
    /// [`Self::vec_znx_lsh_tmp_bytes`], then `vec_znx_sub_assign`.
    fn vec_znx_lsh_sub(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_lsh_sub_derived::<Self, Rg>(module, base2k, k, res, res_col, a, a_col, scratch)
    }

    /// `res[res_col] -= a[a_col] / 2^k`. Default body: `vec_znx_rsh_sub_derived`,
    /// a `vec_znx_rsh` into a `res.size()`-limb temporary carved out of
    /// [`Self::vec_znx_rsh_tmp_bytes`], then `vec_znx_sub_assign`.
    fn vec_znx_rsh_sub(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_rsh_sub_derived::<Self, Rg>(module, base2k, k, res, res_col, a, a_col, scratch)
    }

    /// `a[a_col] /= 2^k`, in place on the one selected column. Default body:
    /// `vec_znx_rsh_assign_derived`, a `vec_znx_rsh` into an `a.size()`-limb
    /// temporary carved out of [`Self::vec_znx_rsh_tmp_bytes`], then a copy back.
    fn vec_znx_rsh_assign(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        a: &mut VecZnxBackendMut<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_rsh_assign_derived::<Self, Rg>(module, base2k, k, a, a_col, scratch)
    }

    /// `a[a_col] *= 2^k`, in place on the one selected column. Default body:
    /// `vec_znx_lsh_assign_derived`, a `vec_znx_lsh` into an `a.size()`-limb
    /// temporary carved out of [`Self::vec_znx_lsh_tmp_bytes`], then a copy back.
    fn vec_znx_lsh_assign(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        a: &mut VecZnxBackendMut<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_lsh_assign_derived::<Self, Rg>(module, base2k, k, a, a_col, scratch)
    }

    fn vec_znx_automorphism(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_automorphism`] on `cols` consecutive columns. Default body: `vec_znx_automorphism_columns_derived`, one call per column.
    fn vec_znx_automorphism_columns(
        module: &Module<Self>,
        cols: usize,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_automorphism_columns_derived::<Self, Rg>(module, cols, k, res, res_col, a, a_col)
    }

    fn vec_znx_automorphism_assign_tmp_bytes(module: &Module<Self>) -> usize;

    fn vec_znx_automorphism_assign(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// [`Self::vec_znx_automorphism_assign`] on `cols` consecutive columns. Default body: `vec_znx_automorphism_columns_assign_derived`, one call per column.
    fn vec_znx_automorphism_columns_assign(
        module: &Module<Self>,
        cols: usize,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_automorphism_columns_assign_derived::<Self, Rg>(module, cols, k, res, res_col, scratch)
    }

    fn vec_znx_switch_ring(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_switch_ring`] on `cols` consecutive columns. Default body: `vec_znx_switch_ring_columns_derived`, one call per column.
    fn vec_znx_switch_ring_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_switch_ring_columns_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    fn vec_znx_copy(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_copy`] on `cols` consecutive columns. Default body: `vec_znx_copy_columns_derived`, one call per column.
    fn vec_znx_copy_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_copy_columns_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    /// [`Self::vec_znx_copy`] of consecutive columns, each into column 0 of a vector of its own. Default body:
    /// `vec_znx_copy_columns_to_derived`, one call per column.
    fn vec_znx_copy_columns_to(
        module: &Module<Self>,
        res: &mut [VecZnxBackendMut<'_, Self, Rg>],
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_copy_columns_to_derived::<Self, Rg>(module, res, a, a_col)
    }

    /// Fills `res[res_col]` with stream zero under [`Module::uniform_prng`],
    /// drawing exactly 32 seed bytes from `source` after validation.
    fn vec_znx_fill_uniform_source(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        source: &mut Source,
    );

    /// [`Self::vec_znx_fill_uniform_source`] on `cols` consecutive columns, each with the next seed of `source`. Default
    /// body: `vec_znx_fill_uniform_source_columns_derived`, one call per column.
    fn vec_znx_fill_uniform_source_columns(
        module: &Module<Self>,
        cols: usize,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        source: &mut Source,
    ) {
        crate::oep::vec_znx_fill_uniform_source_columns_derived::<Self, Rg>(module, cols, base2k, k, res, res_col, source)
    }

    /// Every column of `res` filled in increasing order, each with the next
    /// seed of `source`. Default body: `vec_znx_fill_uniform_source_all_derived`.
    fn vec_znx_fill_uniform_source_all<R>(module: &Module<Self>, base2k: usize, k: usize, res: &mut R, source: &mut Source)
    where
        R: VecZnxToBackendMut<Self, Rg>,
    {
        crate::oep::vec_znx_fill_uniform_source_all_derived::<Self, R, Rg>(module, base2k, k, res, source)
    }

    /// Dispatch to [`HalSamplingImpl`] under `module.sampling_prngs().noise`.
    fn vec_znx_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    );
}

/// Runtime selection of the generators available to [`Module::with_prngs`].
pub trait HalSamplingPrngs: Backend {
    /// Dispatch to [`HalSamplingImpl::prepare_module_prng`] for the backend's
    /// implementation of `id`. Called once per distinct ID before constructing a module.
    ///
    /// # Panics
    ///
    /// Refuse unsupported IDs with [`refuse_prng`].
    fn prepare_prng_id(id: PRNGId);
}

/// Sampling under the PRNG `P`. A backend implements it once per PRNG it supports.
///
/// # Safety
/// Implementations draw exactly the values the sampling laws of [`crate::api`] fix for `P`, write only the selected
/// column and the limbs its definition names, and uphold the [backend safety contract](crate::doc::backend_safety)
/// for layout access and aliasing.
pub unsafe trait HalSamplingImpl<P: PRNG, Rg: Ring = Standard>: Backend {
    /// Whether ordinary draws on this backend dispatch to the streams identified by `P::ID`.
    /// Blanket implementations supporting additional typed draws must restrict this to the IDs
    /// accepted by the module's sampling dispatch on both rings.
    const MODULE_SUPPORTED: bool = true;

    /// Builds the tables for the backend's implementation of `P::ID` on both rings.
    /// [`Module::with_prng`] calls this once through the standard ring during construction.
    /// The default needs no tables.
    fn prepare_prng() {}

    /// Checks the ID and initializes its tables for typed and runtime selection.
    ///
    /// # Panics
    ///
    /// If this implementation does not support module dispatch.
    fn prepare_module_prng() {
        if !Self::MODULE_SUPPORTED {
            refuse_prng(P::ID);
        }
        Self::prepare_prng();
    }

    /// `scalar_znx_fill_distribution` under `P`.
    fn scalar_znx_fill_distribution(
        module: &Module<Self>,
        res: &mut ScalarZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        dist: Distribution,
        seed: &PrivateSeed,
    );

    /// `vec_znx_add_noise` under `P`.
    fn vec_znx_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    );

    /// `vec_znx_big_add_noise` under `P`.
    fn vec_znx_big_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    );
}

/// Coefficient-domain `ScalarZnx` extension point.
///
/// # Safety
/// Same contract as [`HalVecZnxImpl`].
pub unsafe trait HalScalarZnxImpl<Rg: Ring = Standard>: HalVecZnxImpl<Rg> {
    /// Dispatch to [`HalSamplingImpl`] under `module.sampling_prngs().secret`.
    fn scalar_znx_fill_distribution(
        module: &Module<Self>,
        res: &mut ScalarZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        dist: Distribution,
        seed: &PrivateSeed,
    );

    /// [`Self::scalar_znx_fill_distribution`] on `cols` consecutive columns, each with the next seed of `source`. Default
    /// body: `scalar_znx_fill_distribution_columns_derived`, one call per column.
    fn scalar_znx_fill_distribution_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut ScalarZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        dist: Distribution,
        source: &mut Source,
    ) {
        crate::oep::scalar_znx_fill_distribution_columns_derived::<Self, Rg>(module, cols, res, res_col, dist, source)
    }

    /// `res[res_col] = a[a_col](X^k)`. Default body: `scalar_znx_automorphism_derived`,
    /// a `vec_znx_automorphism` on `res` and `a` read as one-limb `VecZnx`. Takes no scratch.
    fn scalar_znx_automorphism(
        module: &Module<Self>,
        k: i64,
        res: &mut ScalarZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::scalar_znx_automorphism_derived::<Self, Rg>(module, k, res, res_col, a, a_col)
    }

    /// [`Self::scalar_znx_automorphism`] on `cols` consecutive columns. Default body: `scalar_znx_automorphism_columns_derived`, `vec_znx_automorphism_columns` on one-limb views.
    #[allow(clippy::too_many_arguments)]
    fn scalar_znx_automorphism_columns(
        module: &Module<Self>,
        cols: usize,
        k: i64,
        res: &mut ScalarZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::scalar_znx_automorphism_columns_derived::<Self, Rg>(module, cols, k, res, res_col, a, a_col)
    }
}

/// Coefficient-domain `MatZnx` extension point.
///
/// # Safety
/// Same contract as [`HalVecZnxImpl`].
pub unsafe trait HalMatZnxImpl<Rg: Ring = Standard>: HalVecZnxImpl<Rg> {
    /// `res += a` entry by entry. Default body: `mat_znx_add_assign_derived`, a `vec_znx_add_assign` on every
    /// output column of every entry.
    fn mat_znx_add_assign(module: &Module<Self>, res: &mut MatZnxBackendMut<'_, Self, Rg>, a: &MatZnxBackendRef<'_, Self, Rg>) {
        crate::oep::mat_znx_add_assign_derived::<Self, Rg>(module, res, a)
    }

    /// Default body: `mat_znx_copy_derived`, a `vec_znx_copy` on every entry.
    fn mat_znx_copy(
        module: &Module<Self>,
        res: &mut MatZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &MatZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::mat_znx_copy_derived::<Self, Rg>(module, res, res_col, a, a_col)
    }

    /// Default body: `mat_znx_normalize_tmp_bytes_derived`, the scratch of `vec_znx_normalize`.
    fn mat_znx_normalize_tmp_bytes(module: &Module<Self>) -> usize {
        crate::oep::mat_znx_normalize_tmp_bytes_derived::<Self, Rg>(module)
    }

    /// Default body: `mat_znx_normalize_derived`, a `vec_znx_normalize` on every entry.
    fn mat_znx_normalize(
        module: &Module<Self>,
        res: &mut MatZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &MatZnxBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::mat_znx_normalize_derived::<Self, Rg>(
            module, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, scratch,
        )
    }

    /// Default body: `mat_znx_normalize_assign_derived`, a `vec_znx_normalize_assign` on every entry.
    fn mat_znx_normalize_assign(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        a_offset: i64,
        a: &mut MatZnxBackendMut<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::mat_znx_normalize_assign_derived::<Self, Rg>(module, base2k, k, a_offset, a, a_col, scratch)
    }
}

/// Monomial multiplication (`X^k`), on the standard ring only.
///
/// # Safety
/// Same contract as [`HalVecZnxImpl`].
pub unsafe trait HalVecZnxMonomialImpl: HalVecZnxImpl {
    fn vec_znx_rotate(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self>,
        a_col: usize,
    );

    fn vec_znx_rotate_assign_tmp_bytes(module: &Module<Self>) -> usize;

    fn vec_znx_rotate_assign(
        module: &Module<Self>,
        k: i64,
        a: &mut VecZnxBackendMut<'_, Self>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// `res[res_col] = (X^k - 1) * a[a_col]`. Default body:
    /// `vec_znx_mul_xp_minus_one_derived`, a `vec_znx_rotate` then a
    /// `vec_znx_sub_assign` of the unrotated value. Takes no scratch.
    fn vec_znx_mul_xp_minus_one(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_mul_xp_minus_one_derived::<Self>(module, k, res, res_col, a, a_col)
    }

    /// Returns scratch bytes required for
    /// [`Self::vec_znx_mul_xp_minus_one_assign`] on a `size`-limb operand.
    /// Default body: `vec_znx_mul_xp_minus_one_assign_tmp_bytes_derived`, one
    /// `size`-limb `VecZnx` for the rotated copy.
    fn vec_znx_mul_xp_minus_one_assign_tmp_bytes(module: &Module<Self>, size: usize) -> usize {
        crate::oep::vec_znx_mul_xp_minus_one_assign_tmp_bytes_derived::<Self>(module, size)
    }

    /// `res[res_col] = (X^k - 1) * res[res_col]`. Default body:
    /// `vec_znx_mul_xp_minus_one_assign_derived`, which carves the full-width
    /// rotated copy out of [`Self::vec_znx_mul_xp_minus_one_assign_tmp_bytes`]
    /// and copies it back.
    fn vec_znx_mul_xp_minus_one_assign(
        module: &Module<Self>,
        k: i64,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_mul_xp_minus_one_assign_derived::<Self>(module, k, res, res_col, scratch)
    }
}

/// `VecZnx` maps between the conjugate-invariant ring of degree `N` and the
/// standard ring of degree `2N`, executed by a module of degree at least `2N`.
///
/// # Safety
/// Same contract as [`HalVecZnxImpl`].
pub unsafe trait HalVecZnxCIImpl: Backend {
    fn vec_znx_ci_embed(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, ConjugateInvariant>,
        a_col: usize,
    );

    /// [`Self::vec_znx_ci_embed`] on `cols` consecutive columns. Default body: `vec_znx_ci_embed_columns_derived`, one call per column.
    fn vec_znx_ci_embed_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, ConjugateInvariant>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_ci_embed_columns_derived::<Self>(module, cols, res, res_col, a, a_col)
    }

    fn vec_znx_ci_trace(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, ConjugateInvariant>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self>,
        a_col: usize,
    );
}

/// `ScalarZnx` map from the conjugate-invariant ring of degree `N` to the
/// standard ring of degree `2N`, executed by a module of degree at least `2N`.
///
/// # Safety
/// Same contract as [`HalVecZnxImpl`].
pub unsafe trait HalScalarZnxCIImpl: HalVecZnxCIImpl {
    /// `res[res_col]` = the conjugate-invariant `a[a_col]` embedded in the standard ring of twice its degree.
    /// Default body: `scalar_znx_ci_embed_derived`, a `vec_znx_ci_embed` on `res` and `a` read as one-limb
    /// `VecZnx`. Takes no scratch.
    fn scalar_znx_ci_embed(
        module: &Module<Self>,
        res: &mut ScalarZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, ConjugateInvariant>,
        a_col: usize,
    ) {
        crate::oep::scalar_znx_ci_embed_derived::<Self>(module, res, res_col, a, a_col)
    }

    /// [`Self::scalar_znx_ci_embed`] on `cols` consecutive columns. Default body: `scalar_znx_ci_embed_columns_derived`, `vec_znx_ci_embed_columns` on one-limb views.
    #[allow(clippy::too_many_arguments)]
    fn scalar_znx_ci_embed_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut ScalarZnxBackendMut<'_, Self>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, ConjugateInvariant>,
        a_col: usize,
    ) {
        crate::oep::scalar_znx_ci_embed_columns_derived::<Self>(module, cols, res, res_col, a, a_col)
    }
}

/// Big-coefficient `VecZnxBig` extension point.
///
/// # Safety
/// Implementations must uphold the [backend safety contract](crate::doc::backend_safety)
/// for backend-native accumulator layouts, arithmetic correctness, and rings.
pub unsafe trait HalVecZnxBigImpl<Rg: Ring = Standard>: Backend {
    fn vec_znx_big_from_small(
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    fn vec_znx_big_add(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        b_col: usize,
    );

    fn vec_znx_big_add_assign(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_big_add_assign`] on `cols` consecutive columns. Default body: `vec_znx_big_add_columns_assign_derived`, one call per column.
    fn vec_znx_big_add_columns_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_big_add_columns_assign_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    /// `res[res_col]` += the sum of `cols` consecutive columns of `a`. Default body: `vec_znx_big_sum_columns_add_assign_derived`,
    /// one [`Self::vec_znx_big_add_assign`] per column.
    fn vec_znx_big_sum_columns_add_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_big_sum_columns_add_assign_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    /// Default body: [`crate::oep::vec_znx_big_add_small_derived`]. Over the
    /// whole of `res`, limbs only `b` reaches keep `b`, limbs only `a` reaches
    /// keep `a`, limbs beyond both operands are zero.
    fn vec_znx_big_add_small(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        crate::oep::vec_znx_big_add_small_derived::<Self, Rg>(module, res, res_col, a, a_col, b, b_col)
    }

    /// [`Self::vec_znx_big_add_small`] on `cols` consecutive columns. Default body: `vec_znx_big_add_small_columns_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_big_add_small_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        crate::oep::vec_znx_big_add_small_columns_derived::<Self, Rg>(module, cols, res, res_col, a, a_col, b, b_col)
    }

    /// Required, not derived: the composition would need a `VecZnxBig`
    /// temporary and this form takes no scratch, so the derived body cannot be used.
    fn vec_znx_big_add_small_assign(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_big_add_small_assign`] on `cols` consecutive columns. Default body: `vec_znx_big_add_small_columns_assign_derived`, one call per column.
    fn vec_znx_big_add_small_columns_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_big_add_small_columns_assign_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    fn vec_znx_big_sub(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        b_col: usize,
    );

    fn vec_znx_big_sub_assign(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    fn vec_znx_big_sub_negate_assign(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// Default body: [`crate::oep::vec_znx_big_sub_small_a_derived`]. Over the
    /// whole of `res`, limbs only `a` reaches keep `a`, limbs beyond
    /// `a.size()` that `b` reaches keep `-b`, limbs beyond both operands are
    /// zero.
    fn vec_znx_big_sub_small_a(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        crate::oep::vec_znx_big_sub_small_a_derived::<Self, Rg>(module, res, res_col, a, a_col, b, b_col)
    }

    /// [`Self::vec_znx_big_sub_small_a`] on `cols` consecutive columns. Default body: `vec_znx_big_sub_small_a_columns_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_big_sub_small_a_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        crate::oep::vec_znx_big_sub_small_a_columns_derived::<Self, Rg>(module, cols, res, res_col, a, a_col, b, b_col)
    }

    /// Required, not derived: the composition would need a `VecZnxBig`
    /// temporary and this form takes no scratch, so the derived body cannot be used.
    fn vec_znx_big_sub_small_assign(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_big_sub_small_assign`] on `cols` consecutive columns. Default body: `vec_znx_big_sub_small_columns_assign_derived`, one call per column.
    fn vec_znx_big_sub_small_columns_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_big_sub_small_columns_assign_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    /// Default body: [`crate::oep::vec_znx_big_sub_small_b_derived`]. Over the
    /// whole of `res`, limbs only `a` reaches keep `a`, limbs beyond
    /// `a.size()` that `b` reaches keep `-b`, limbs beyond both operands are
    /// zero.
    fn vec_znx_big_sub_small_b(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        crate::oep::vec_znx_big_sub_small_b_derived::<Self, Rg>(module, res, res_col, a, a_col, b, b_col)
    }

    /// Required, not derived: the composition would need a `VecZnxBig`
    /// temporary and this form takes no scratch, so the derived body cannot be used.
    fn vec_znx_big_sub_small_negate_assign(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_big_sub_small_negate_assign`] on `cols` consecutive columns. Default body: `vec_znx_big_sub_small_negate_columns_assign_derived`, one call per column.
    fn vec_znx_big_sub_small_negate_columns_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_big_sub_small_negate_columns_assign_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    fn vec_znx_big_inner_sum(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        res_coeff: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    fn vec_znx_big_col_weighted_sum(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        weights: &ScalarZnxBackendRef<'_, Self, Rg>,
        weights_col: usize,
        cols: usize,
        coeffs: usize,
    );

    fn vec_znx_big_scalar_product(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &ScalarZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    );

    fn vec_znx_big_negate(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    fn vec_znx_big_negate_assign(module: &Module<Self>, a: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>, a_col: usize);

    fn vec_znx_big_normalize_tmp_bytes(module: &Module<Self>) -> usize;

    /// The normalization, which hands over what `witness` takes of its rounding: the sum it rounds, a copy of
    /// the source, or the carry of the rounding. A backend without a kernel for a witness runs
    /// `vec_znx_big_normalize_witness_derived`, which composes the carry from normalizations. An implementation
    /// starts with `crate::oep::check_big_normalize`, with its witness or none, so that every backend refuses an
    /// invalid call with one message before any write.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_big_normalize(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        a_col: usize,
        witness: Option<RoundingWitness<'_, Self, Rg>>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// [`Self::vec_znx_big_normalize`] on `cols` consecutive columns, each with the witness of its rank in `witnesses`, which
    /// is empty for none. Default body: `vec_znx_big_normalize_columns_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_big_normalize_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        a_col: usize,
        witnesses: &mut [RoundingWitness<'_, Self, Rg>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_big_normalize_columns_derived::<Self, Rg>(
            module, cols, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, witnesses, scratch,
        )
    }

    /// Returns scratch bytes required for [`Self::vec_znx_big_normalize`] with a witness that takes the carry,
    /// with a destination of `res_size` limbs, a quotient of `quotient_size` limbs and a remainder of
    /// `remainder_size` limbs, zero when it is left out. A backend without a kernel for it returns
    /// `vec_znx_big_normalize_carry_tmp_bytes_derived`.
    fn vec_znx_big_normalize_carry_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        quotient_size: usize,
        remainder_size: usize,
    ) -> usize;

    fn vec_znx_big_automorphism(
        module: &Module<Self>,
        k: i64,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    fn vec_znx_big_automorphism_assign_tmp_bytes(module: &Module<Self>) -> usize;

    fn vec_znx_big_automorphism_assign(
        module: &Module<Self>,
        k: i64,
        a: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// [`Self::vec_znx_big_automorphism_assign`] on `cols` consecutive columns. Default body: `vec_znx_big_automorphism_columns_assign_derived`, one call per column.
    fn vec_znx_big_automorphism_columns_assign(
        module: &Module<Self>,
        cols: usize,
        k: i64,
        a: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_big_automorphism_columns_assign_derived::<Self, Rg>(module, cols, k, a, a_col, scratch)
    }

    /// Dispatch to [`HalSamplingImpl`] under `module.sampling_prngs().noise`.
    fn vec_znx_big_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    );

    /// [`Self::vec_znx_big_add_noise`] on `cols` consecutive columns, each with the next seed of `source`. Default body:
    /// `vec_znx_big_add_noise_columns_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_big_add_noise_columns(
        module: &Module<Self>,
        cols: usize,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        noise: Noise,
        source: &mut Source,
    ) {
        crate::oep::vec_znx_big_add_noise_columns_derived::<Self, Rg>(module, cols, base2k, k, res, res_col, noise, source)
    }
}

/// Prepared / DFT-domain `VecZnxDft` extension point.
///
/// # Safety
/// Implementations must uphold the [backend safety contract](crate::doc::backend_safety)
/// for prepared-domain layouts, transforms, arithmetic correctness, and rings.
/// If `Backend::DFT_LIMBS_CONTIGUOUS` is set, every limb window must have
/// the same representation as a separately allocated transform of that size.
pub unsafe trait HalVecZnxDftImpl<Rg: Ring = Standard>: Backend + HalVecZnxBigImpl<Rg> {
    fn vec_znx_dft_apply(
        module: &Module<Self>,
        step: usize,
        offset: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_dft_apply`] on `cols` consecutive columns. Default body: `vec_znx_dft_apply_columns_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_dft_apply_columns(
        module: &Module<Self>,
        cols: usize,
        step: usize,
        offset: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_dft_apply_columns_derived::<Self, Rg>(module, cols, step, offset, res, res_col, a, a_col)
    }

    /// [`Self::vec_znx_dft_apply`] of the columns from `a_col` on, taken in the order `order`, into consecutive ones. Default
    /// body: `vec_znx_dft_apply_columns_ordered_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_dft_apply_columns_ordered(
        module: &Module<Self>,
        step: usize,
        offset: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        order: &[usize],
    ) {
        crate::oep::vec_znx_dft_apply_columns_ordered_derived::<Self, Rg>(module, step, offset, res, res_col, a, a_col, order)
    }

    fn vec_znx_idft_apply_tmp_bytes(module: &Module<Self>) -> usize;

    fn vec_znx_idft_apply(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// [`Self::vec_znx_idft_apply`] on `cols` consecutive columns. Default body: `vec_znx_idft_apply_columns_derived`, one call per column.
    fn vec_znx_idft_apply_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_idft_apply_columns_derived::<Self, Rg>(module, cols, res, res_col, a, a_col, scratch)
    }

    /// Scratch for IDFT normalization without a witness or with a sum. The default body needs a `VecZnxBig` column
    /// of `a_size` limbs plus the larger of the inverse transform's and the plain normalization's scratch.
    fn vec_znx_idft_normalize_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
        crate::oep::vec_znx_idft_normalize_tmp_bytes_derived::<Self, Rg>(module, res_size, a_size)
    }

    /// Scratch for IDFT normalization with a carry. The default body needs a `VecZnxBig` column of `a_size` limbs
    /// plus the larger of the inverse transform's scratch and
    /// [`HalVecZnxBigImpl::vec_znx_big_normalize_carry_tmp_bytes`]. An override that inverts in place, then runs
    /// [`HalVecZnxBigImpl::vec_znx_big_normalize`] with the carry, needs the larger of its transform's scratch and
    /// that query.
    fn vec_znx_idft_normalize_carry_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_size: usize,
        quotient_size: usize,
        remainder_size: usize,
    ) -> usize {
        crate::oep::vec_znx_idft_normalize_carry_tmp_bytes_derived::<Self, Rg>(
            module,
            res_size,
            a_size,
            quotient_size,
            remainder_size,
        )
    }

    /// `res[res_col] = normalize(idft(a[a_col]) + addend)`, clobbering `a[a_col]`.
    ///
    /// With the witness [`Sum`](crate::layouts::RoundingWitness::Sum), a column of `a.size()` limbs, that column
    /// holds afterwards the sum `idft(a[a_col]) + addend`, limb for limb, as `vec_znx_idft_apply` then
    /// `vec_znx_big_add_small_assign` leave it. With the witness [`Carry`](crate::layouts::RoundingWitness::Carry),
    /// its columns hold the carry of the rounding of that sum, as [`HalVecZnxBigImpl::vec_znx_big_normalize`]
    /// writes it. An override writes a sum within [`Self::vec_znx_idft_normalize_tmp_bytes`], and a carry within
    /// [`Self::vec_znx_idft_normalize_carry_tmp_bytes`], leaves `res` the same with and without a witness, and
    /// refuses one [`crate::layouts::assert_rounding_witness`] refuses before any write.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_idft_normalize(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        a_col: usize,
        a_base2k: usize,
        addend: Option<(&crate::layouts::VecZnxBackendRef<'_, Self, Rg>, usize)>,
        witness: Option<RoundingWitness<'_, Self, Rg>>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_idft_normalize_derived::<Self, Rg>(
            module, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, addend, witness, scratch,
        )
    }

    /// [`Self::vec_znx_idft_normalize`] on `cols` consecutive columns, the first ones plus the columns `addend` names, each
    /// with the witness of its rank in `witnesses`, which is empty for none. Default body:
    /// `vec_znx_idft_normalize_columns_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_idft_normalize_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        a_col: usize,
        a_base2k: usize,
        addend: Option<(&crate::layouts::VecZnxBackendRef<'_, Self, Rg>, Range<usize>)>,
        witnesses: &mut [RoundingWitness<'_, Self, Rg>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_idft_normalize_columns_derived::<Self, Rg>(
            module, cols, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, addend, witnesses, scratch,
        )
    }

    /// [`Self::vec_znx_idft_normalize`] on the products of every pair `i <= j` of `cols` columns, in row order: the squares
    /// from `diag`, the others from `cross`, each with the witness of its rank in `witnesses`, which is empty for none.
    /// Default body: `vec_znx_idft_normalize_pairs_derived`, one call per pair.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_idft_normalize_pairs(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        diag: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        diag_col: usize,
        cross: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        cross_col: usize,
        a_base2k: usize,
        witnesses: &mut [RoundingWitness<'_, Self, Rg>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_idft_normalize_pairs_derived::<Self, Rg>(
            module, cols, res, res_base2k, res_k, res_offset, res_col, diag, diag_col, cross, cross_col, a_base2k, witnesses,
            scratch,
        )
    }

    fn vec_znx_dft_add(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    );

    fn vec_znx_dft_add_assign(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_dft_add_assign`] on `cols` consecutive columns. Default body: `vec_znx_dft_add_columns_assign_derived`, one call per column.
    fn vec_znx_dft_add_columns_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_dft_add_columns_assign_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    fn vec_znx_dft_sub(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    );

    fn vec_znx_dft_sub_assign(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_dft_sub_assign`] on `cols` consecutive columns. Default body: `vec_znx_dft_sub_columns_assign_derived`, one call per column.
    fn vec_znx_dft_sub_columns_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_dft_sub_columns_assign_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    /// `res[res_col]` -= the sum of `cols` consecutive columns of `a`. Default body: `vec_znx_dft_sum_columns_sub_assign_derived`,
    /// one [`Self::vec_znx_dft_sub_assign`] per column.
    fn vec_znx_dft_sum_columns_sub_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_dft_sum_columns_sub_assign_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    /// Subtracts both columns of every pair of `cols` consecutive columns of `a` from the columns of `res` from
    /// `res_col` on, pairs in row order. Default body: `vec_znx_dft_sub_pairs_assign_derived`, two
    /// [`Self::vec_znx_dft_sub_assign`] per pair.
    fn vec_znx_dft_sub_pairs_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_dft_sub_pairs_assign_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    fn vec_znx_dft_sub_negate_assign(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_dft_sub_negate_assign`] on `cols` consecutive columns. Default body: `vec_znx_dft_sub_negate_columns_assign_derived`, one call per column.
    fn vec_znx_dft_sub_negate_columns_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_dft_sub_negate_columns_assign_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    fn vec_znx_dft_copy(
        module: &Module<Self>,
        step: usize,
        offset: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_dft_copy`] on `cols` consecutive columns. Default body: `vec_znx_dft_copy_columns_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_dft_copy_columns(
        module: &Module<Self>,
        cols: usize,
        step: usize,
        offset: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_dft_copy_columns_derived::<Self, Rg>(module, cols, step, offset, res, res_col, a, a_col)
    }

    fn vec_znx_dft_zero(module: &Module<Self>, res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>, res_col: usize);

    /// [`Self::vec_znx_dft_zero`] on `cols` consecutive columns. Default body: `vec_znx_dft_zero_columns_derived`, one call per column.
    fn vec_znx_dft_zero_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
    ) {
        crate::oep::vec_znx_dft_zero_columns_derived::<Self, Rg>(module, cols, res, res_col)
    }

    /// Backend-specific automorphism plan of ring `Rg` (e.g. a precomputed plan for a
    /// floating-point FFT backend, a pure-permutation plan for an NTT backend), a
    /// distinct type per ring so a plan built on one ring never reaches the other's methods.
    type AutomorphismPlan: Send + Sync;

    fn vec_znx_dft_automorphism_plan(module: &Module<Self>, n: usize, p: i64) -> Self::AutomorphismPlan;

    fn vec_znx_dft_automorphism_with_plan(
        module: &Module<Self>,
        plan: &Self::AutomorphismPlan,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::vec_znx_dft_automorphism_with_plan`] on `cols` consecutive columns. Default body: `vec_znx_dft_automorphism_columns_with_plan_derived`, one call per column.
    fn vec_znx_dft_automorphism_columns_with_plan(
        module: &Module<Self>,
        cols: usize,
        plan: &Self::AutomorphismPlan,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_dft_automorphism_columns_with_plan_derived::<Self, Rg>(module, cols, plan, res, res_col, a, a_col)
    }
    /// `res[res_col] = automorphism(a[a_col])` for one `p`. Default body:
    /// `vec_znx_dft_automorphism_derived`, the plan built and dropped inside
    /// the call.
    fn vec_znx_dft_automorphism(
        module: &Module<Self>,
        p: i64,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::vec_znx_dft_automorphism_derived::<Self, Rg>(module, p, res, res_col, a, a_col)
    }

    /// Returns scratch bytes required for
    /// [`Self::vec_znx_dft_automorphism_add_with_plan`]. Default body:
    /// `vec_znx_dft_automorphism_add_with_plan_tmp_bytes_derived`, one
    /// `min(res_size, a_size)`-limb `VecZnxDft` for the rotated operand.
    fn vec_znx_dft_automorphism_add_with_plan_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
        crate::oep::vec_znx_dft_automorphism_add_with_plan_tmp_bytes_derived::<Self, Rg>(module, res_size, a_size)
    }

    /// `res[res_col] += automorphism(a[a_col])` over `min(res.size(), a.size())` limbs;
    /// res limbs beyond that are left untouched.
    ///
    /// `scratch` must hold at least
    /// [`Self::vec_znx_dft_automorphism_add_with_plan_tmp_bytes`] on the same
    /// sizes: the default body carves one `min(res.size(), a.size())`-limb,
    /// one-column `VecZnxDft` for the rotated operand.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_dft_automorphism_add_with_plan(
        module: &Module<Self>,
        plan: &Self::AutomorphismPlan,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_dft_automorphism_add_with_plan_derived::<Self, Rg>(module, plan, res, res_col, a, a_col, scratch)
    }

    /// [`Self::vec_znx_dft_automorphism_add_with_plan`] on `cols` consecutive columns. Default body: `vec_znx_dft_automorphism_columns_add_with_plan_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_dft_automorphism_columns_add_with_plan(
        module: &Module<Self>,
        cols: usize,
        plan: &Self::AutomorphismPlan,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vec_znx_dft_automorphism_columns_add_with_plan_derived::<Self, Rg>(
            module, cols, plan, res, res_col, a, a_col, scratch,
        )
    }
}

/// Scalar-vector product family extension point.
///
/// # Safety
/// Implementations must uphold the [backend safety contract](crate::doc::backend_safety)
/// for prepared polynomial layouts, arithmetic correctness, and rings.
pub unsafe trait HalSvpImpl<Rg: Ring = Standard>: Backend + HalVecZnxDftImpl<Rg> {
    fn svp_ppol_prepare(
        module: &Module<Self>,
        res: &mut crate::layouts::SvpPPolBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::svp_ppol_prepare`] on `cols` consecutive columns. Default body: `svp_ppol_prepare_columns_derived`, one call per column.
    fn svp_ppol_prepare_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::SvpPPolBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::svp_ppol_prepare_columns_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    fn svp_ppol_copy(
        module: &Module<Self>,
        res: &mut crate::layouts::SvpPPolBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::svp_ppol_copy`] on `cols` consecutive columns. Default body: `svp_ppol_copy_columns_derived`, one call per column.
    fn svp_ppol_copy_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::SvpPPolBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        crate::oep::svp_ppol_copy_columns_derived::<Self, Rg>(module, cols, res, res_col, a, a_col)
    }

    /// Returns scratch bytes required for [`Self::svp_apply_dft`]. Default body:
    /// `svp_apply_dft_tmp_bytes_derived`, one `b_size`-limb `VecZnxDft` for the
    /// transformed right operand.
    fn svp_apply_dft_tmp_bytes(module: &Module<Self>, b_size: usize) -> usize {
        crate::oep::svp_apply_dft_tmp_bytes_derived::<Self, Rg>(module, b_size)
    }

    /// `res[res_col] = a[a_col] * dft(b[b_col])`. Limbs of `res` beyond
    /// `min(res.size(), b.size())` are zeroed.
    ///
    /// `scratch` must hold at least [`Self::svp_apply_dft_tmp_bytes`] on
    /// `b.size()`: the default body carves one `b.size()`-limb, one-column
    /// `VecZnxDft` for the transformed right operand.
    #[allow(clippy::too_many_arguments)]
    fn svp_apply_dft(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::svp_apply_dft_derived::<Self, Rg>(module, res, res_col, a, a_col, b, b_col, scratch)
    }

    fn svp_apply_dft_to_dft(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    );

    /// [`Self::svp_apply_dft_to_dft`] on `cols` consecutive columns. Default body: `svp_apply_dft_to_dft_columns_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn svp_apply_dft_to_dft_columns(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        a_step: usize,
        b: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        crate::oep::svp_apply_dft_to_dft_columns_derived::<Self, Rg>(module, cols, res, res_col, a, a_col, a_step, b, b_col)
    }

    /// [`Self::svp_apply_dft_to_dft`] of every pair `i <= j` of `cols` consecutive columns of `a` and `b`, in row order.
    /// Default body: `svp_apply_dft_to_dft_pairs_derived`, one call per pair.
    #[allow(clippy::too_many_arguments)]
    fn svp_apply_dft_to_dft_pairs(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        crate::oep::svp_apply_dft_to_dft_pairs_derived::<Self, Rg>(module, cols, res, res_col, a, a_col, b, b_col)
    }

    /// Required, not derived: a default body would need a `VecZnxDft` temporary
    /// the scratch-free signature does not carry, so the derived body cannot be used.
    fn svp_apply_dft_to_dft_assign(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
    );

    /// [`Self::svp_apply_dft_to_dft_assign`] on `cols` consecutive columns. Default body: `svp_apply_dft_to_dft_columns_assign_derived`, one call per column.
    fn svp_apply_dft_to_dft_columns_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        a_step: usize,
    ) {
        crate::oep::svp_apply_dft_to_dft_columns_assign_derived::<Self, Rg>(module, cols, res, res_col, a, a_col, a_step)
    }
}

/// Vector-matrix product family extension point.
///
/// # Safety
/// Implementations must uphold the [backend safety contract](crate::doc::backend_safety)
/// for prepared matrix layouts, scratch usage, arithmetic correctness, and rings.
pub unsafe trait HalVmpImpl<Rg: Ring = Standard>: Backend + HalVecZnxDftImpl<Rg> {
    fn vmp_pmat_prepare_tmp_bytes(module: &Module<Self>, rows: usize, cols_in: usize, cols_out: usize, size: usize) -> usize;

    fn vmp_pmat_prepare(
        module: &Module<Self>,
        res: &mut crate::layouts::VmpPMatBackendMut<'_, Self, Rg>,
        a: &crate::layouts::MatZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// Returns scratch bytes required for [`Self::vmp_apply_dft`]. Default body:
    /// `vmp_apply_dft_tmp_bytes_derived`, one `min(a_size, b_rows)`-limb
    /// `VecZnxDft` for the transformed input plus whatever
    /// [`Self::vmp_apply_dft_to_dft`] needs.
    #[allow(clippy::too_many_arguments)]
    fn vmp_apply_dft_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_size: usize,
        b_rows: usize,
        b_cols_in: usize,
        b_cols_out: usize,
        b_size: usize,
    ) -> usize {
        crate::oep::vmp_apply_dft_tmp_bytes_derived::<Self, Rg>(module, res_size, a_size, b_rows, b_cols_in, b_cols_out, b_size)
    }

    /// `res = dft(a) * pmat`. Default body: `vmp_apply_dft_derived`, which carves
    /// the transformed input out of [`Self::vmp_apply_dft_tmp_bytes`], aligns
    /// `a`'s columns with `pmat.cols_in()`, then applies in the DFT domain.
    fn vmp_apply_dft<R>(
        module: &Module<Self>,
        res: &mut R,
        a: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        b: &crate::layouts::VmpPMatBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: crate::layouts::VecZnxDftToBackendMut<Self, Rg>,
    {
        crate::oep::vmp_apply_dft_derived::<Self, R, Rg>(module, res, a, b, scratch)
    }

    #[allow(clippy::too_many_arguments)]
    fn vmp_apply_dft_to_dft_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_size: usize,
        b_rows: usize,
        b_cols_in: usize,
        b_cols_out: usize,
        b_size: usize,
    ) -> usize;

    fn vmp_apply_dft_to_dft(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        b: &crate::layouts::VmpPMatBackendRef<'_, Self, Rg>,
        limb_offset: usize,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// Returns scratch bytes required for [`Self::vmp_apply_dft_to_dft_add`].
    /// Default body: `vmp_apply_dft_to_dft_add_tmp_bytes_derived`, a full-width
    /// `res_size`-limb staging accumulator plus the product's own scratch.
    #[allow(clippy::too_many_arguments)]
    fn vmp_apply_dft_to_dft_add_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_size: usize,
        b_rows: usize,
        b_cols_in: usize,
        b_cols_out: usize,
        b_size: usize,
    ) -> usize {
        crate::oep::vmp_apply_dft_to_dft_add_tmp_bytes_derived::<Self, Rg>(
            module, res_size, a_size, b_rows, b_cols_in, b_cols_out, b_size,
        )
    }

    /// `res += a * pmat` in the DFT domain. Default body:
    /// `vmp_apply_dft_to_dft_add_derived`, which carves the zeroed staging
    /// accumulator out of [`Self::vmp_apply_dft_to_dft_add_tmp_bytes`] and folds
    /// it into `res` column by column.
    fn vmp_apply_dft_to_dft_add(
        module: &Module<Self>,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        a: &crate::layouts::VecZnxDftBackendRef<'_, Self, Rg>,
        b: &crate::layouts::VmpPMatBackendRef<'_, Self, Rg>,
        limb_offset: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::vmp_apply_dft_to_dft_add_derived::<Self, Rg>(module, res, a, b, limb_offset, scratch)
    }

    fn vmp_extract_selected_rows(
        module: &Module<Self>,
        res: &mut crate::layouts::VmpPMatBackendMut<'_, Self, Rg>,
        a: &crate::layouts::VmpPMatBackendRef<'_, Self, Rg>,
        first_row: usize,
        row_step: usize,
    );

    fn vmp_zero(module: &Module<Self>, res: &mut crate::layouts::VmpPMatBackendMut<'_, Self, Rg>);
}

/// Convolution family extension point.
///
/// # Safety
/// Implementations must uphold the [backend safety contract](crate::doc::backend_safety)
/// for prepared matrix layouts, scratch usage, arithmetic correctness, and rings.
pub unsafe trait HalCnvImpl<Rg: Ring = Standard>: Backend + HalVecZnxDftImpl<Rg> + HalVecZnxBigImpl<Rg> {
    fn cnv_pvec_left_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize;

    fn cnv_pvec_left_prepare(
        module: &Module<Self>,
        res: &mut crate::layouts::CnvPVecLBackendMut<'_, Self, Rg>,
        a: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    fn cnv_pvec_right_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize;

    fn cnv_pvec_right_prepare(
        module: &Module<Self>,
        res: &mut crate::layouts::CnvPVecRBackendMut<'_, Self, Rg>,
        a: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    fn cnv_apply_dft_tmp_bytes(module: &Module<Self>, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize;

    fn cnv_by_const_apply_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn cnv_by_const_apply(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// [`Self::cnv_by_const_apply`] on `cols` consecutive columns. Default body: `cnv_by_const_apply_columns_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn cnv_by_const_apply_columns(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::cnv_by_const_apply_columns_derived::<Self, Rg>(
            module, cols, cnv_offset, res, res_col, a, a_col, b, b_col, scratch,
        )
    }

    /// Returns scratch bytes required for [`HalCnvImpl::cnv_by_const_apply_add`].
    fn cnv_by_const_apply_add_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        crate::oep::cnv_by_const_apply_add_tmp_bytes_derived::<Self, Rg>(module, cnv_offset, res_size, a_size, b_size)
    }

    /// `res[res_col] +=` the [`Self::cnv_by_const_apply`] result; limbs the
    /// convolution would zero-fill are left untouched.
    #[allow(clippy::too_many_arguments)]
    fn cnv_by_const_apply_add(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::cnv_by_const_apply_add_derived::<Self, Rg>(module, cnv_offset, res, res_col, a, a_col, b, b_col, scratch)
    }

    /// [`Self::cnv_by_const_apply_add`] on `cols` consecutive columns. Default body: `cnv_by_const_apply_columns_add_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn cnv_by_const_apply_columns_add(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut crate::layouts::VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::cnv_by_const_apply_columns_add_derived::<Self, Rg>(
            module, cols, cnv_offset, res, res_col, a, a_col, b, b_col, scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn cnv_apply_dft(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::CnvPVecLBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::CnvPVecRBackendRef<'_, Self, Rg>,
        b_col: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// [`Self::cnv_apply_dft`] on `cols` consecutive columns. Default body: `cnv_apply_dft_columns_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn cnv_apply_dft_columns(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::CnvPVecLBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::CnvPVecRBackendRef<'_, Self, Rg>,
        b_col: usize,
        b_step: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::cnv_apply_dft_columns_derived::<Self, Rg>(
            module, cols, cnv_offset, res, res_col, a, a_col, b, b_col, b_step, b_galois, scratch,
        )
    }

    /// Returns scratch bytes required for [`HalCnvImpl::cnv_apply_dft_add`].
    fn cnv_apply_dft_add_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        crate::oep::cnv_apply_dft_add_tmp_bytes_derived::<Self, Rg>(module, cnv_offset, res_size, a_size, b_size)
    }

    /// `res[res_col] += a (x) sigma_{b_galois}(b)`. Default body: `cnv_apply_dft_add_derived`,
    /// which carves a `res.size()`-limb staging `VecZnxDft` out of
    /// [`Self::cnv_apply_dft_add_tmp_bytes`] and adds it into `res`.
    #[allow(clippy::too_many_arguments)]
    fn cnv_apply_dft_add(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::CnvPVecLBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::CnvPVecRBackendRef<'_, Self, Rg>,
        b_col: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::cnv_apply_dft_add_derived::<Self, Rg>(module, cnv_offset, res, res_col, a, a_col, b, b_col, b_galois, scratch)
    }

    /// [`Self::cnv_apply_dft_add`] on `cols` consecutive columns. Default body: `cnv_apply_dft_columns_add_derived`, one call per column.
    #[allow(clippy::too_many_arguments)]
    fn cnv_apply_dft_columns_add(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::CnvPVecLBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &crate::layouts::CnvPVecRBackendRef<'_, Self, Rg>,
        b_col: usize,
        b_step: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::cnv_apply_dft_columns_add_derived::<Self, Rg>(
            module, cols, cnv_offset, res, res_col, a, a_col, b, b_col, b_step, b_galois, scratch,
        )
    }

    /// Returns scratch bytes required for [`HalCnvImpl::cnv_apply_dft_sum`].
    ///
    /// The default sizes the per-term fallback (one `cnv_apply_dft` /
    /// `cnv_apply_dft_add` scratch). Backends with a fused kernel should
    /// override both methods together.
    fn cnv_apply_dft_sum_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        crate::oep::cnv_apply_dft_sum_tmp_bytes_derived::<Self, Rg>(module, cnv_offset, res_size, a_size, b_size)
    }

    /// Computes `res[res_col] = Σ_t a_t ⊛ sigma_{b_galois_t}(b_t)` (overwriting).
    ///
    /// The default implementation overwrites with the first term
    /// (`cnv_apply_dft`, which also zeroes the limbs past the convolution
    /// bound) and folds the remaining terms with `cnv_apply_dft_add`.
    /// Backends should override it with a fused kernel that keeps the lazy
    /// accumulators live across terms.
    fn cnv_apply_dft_sum(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        terms: &[crate::layouts::CnvDftAccTerm<'_, Self, Rg>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::cnv_apply_dft_sum_derived::<Self, Rg>(module, cnv_offset, res, res_col, terms, scratch)
    }

    /// [`Self::cnv_apply_dft_sum`] on `cols` consecutive columns, each term reading the next column of its left operand
    /// for each column. Default body: `cnv_apply_dft_sum_columns_derived`, one call per column.
    fn cnv_apply_dft_sum_columns(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        terms: &mut [crate::layouts::CnvDftAccTerm<'_, Self, Rg>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::cnv_apply_dft_sum_columns_derived::<Self, Rg>(module, cols, cnv_offset, res, res_col, terms, scratch)
    }

    /// Returns scratch bytes required for [`Self::cnv_pairwise_apply_dft`].
    /// Default body: `cnv_pairwise_apply_dft_tmp_bytes_derived`, the larger of
    /// the one overwriting and the three accumulating products it chains.
    fn cnv_pairwise_apply_dft_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        crate::oep::cnv_pairwise_apply_dft_tmp_bytes_derived::<Self, Rg>(module, cnv_offset, res_size, a_size, b_size)
    }

    /// `res[res_col] = (a[i] + a[j]) (x) (b[i] + b[j])`, expanded in the DFT
    /// domain where the prepared operands are linear. Default body:
    /// `cnv_pairwise_apply_dft_derived`; scratch is
    /// [`Self::cnv_pairwise_apply_dft_tmp_bytes`].
    #[allow(clippy::too_many_arguments)]
    fn cnv_pairwise_apply_dft(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::CnvPVecLBackendRef<'_, Self, Rg>,
        b: &crate::layouts::CnvPVecRBackendRef<'_, Self, Rg>,
        i: usize,
        j: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::cnv_pairwise_apply_dft_derived::<Self, Rg>(module, cnv_offset, res, res_col, a, b, i, j, scratch)
    }

    /// [`Self::cnv_pairwise_apply_dft`] of every pair of `cols` consecutive columns of `a` and `b`, in row order.
    /// Default body: `cnv_pairwise_apply_dft_pairs_derived`, one call per pair.
    #[allow(clippy::too_many_arguments)]
    fn cnv_pairwise_apply_dft_pairs(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut crate::layouts::VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &crate::layouts::CnvPVecLBackendRef<'_, Self, Rg>,
        b: &crate::layouts::CnvPVecRBackendRef<'_, Self, Rg>,
        col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::cnv_pairwise_apply_dft_pairs_derived::<Self, Rg>(module, cols, cnv_offset, res, res_col, a, b, col, scratch)
    }

    /// Returns scratch bytes required for [`Self::cnv_pvec_self_prepare`]. Default
    /// body: `cnv_pvec_self_prepare_tmp_bytes_derived`, the larger of the two
    /// prepares.
    fn cnv_pvec_self_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
        crate::oep::cnv_pvec_self_prepare_tmp_bytes_derived::<Self, Rg>(module, res_size, a_size)
    }

    /// Prepares `a` as both a left and a right convolution factor. Default body:
    /// `cnv_pvec_self_prepare_derived`, one [`Self::cnv_pvec_left_prepare`] then one
    /// [`Self::cnv_pvec_right_prepare`].
    fn cnv_pvec_self_prepare(
        module: &Module<Self>,
        left: &mut crate::layouts::CnvPVecLBackendMut<'_, Self, Rg>,
        right: &mut crate::layouts::CnvPVecRBackendMut<'_, Self, Rg>,
        a: &crate::layouts::VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::cnv_pvec_self_prepare_derived::<Self, Rg>(module, left, right, a, scratch)
    }
}
