#![allow(clippy::too_many_arguments)]

use std::ops::Range;

use poulpy_hal::{
    layouts::{
        Backend, Module, Ring, RoundingWitness, ScratchArena, Standard, VecZnxBackendMut, VecZnxDftBackendMut,
        VecZnxDftBackendRef, VmpPMatBackendRef,
    },
    oep::HalVecZnxDftImpl,
};

use crate::layouts::{
    GGLWEInfos, GGLWEToBackendMut, GGLWEToBackendRef, GGSWInfos, GGSWToBackendMut, GGSWToBackendRef, GLWEInfos, GLWEToBackendMut,
    GLWEToBackendRef, LWEInfos, LWEToBackendMut, LWEToBackendRef,
    prepared::{GGLWEPreparedBackendRef, GGLWEToGGSWKeyPreparedBackendRef},
};

/// Output limbs computed by gadget digit `di`.
///
/// The first digit overwrites the full result. Later digits can omit limbs
/// below the supplied product spill window.
#[inline]
pub fn gglwe_product_digit_output_size(res_size: usize, key_size: usize, dsize: usize, di: usize, product_limbs: usize) -> usize {
    assert!(di < dsize);
    if di == 0 {
        res_size
    } else {
        let omitted_limbs = dsize.saturating_sub(di.saturating_add(product_limbs));
        res_size.min(key_size.saturating_sub(omitted_limbs))
    }
}

/// Upper bound for the transformed operands held at once by a key-switch sum.
/// Sixteen keeps the descriptor arrays on the stack and covers a full 16-way sum.
pub const MAX_KEYSWITCH_BATCH: usize = 16;

/// The rounding of consecutive columns of a product step: it rounds those columns of the destination it is handed, each
/// with the witness of its rank among those it is handed, or all without one when there is none, on the arena handed with
/// carries or else on the scratch of the step.
pub type GGLWEProductRound<'a, B, Rg = Standard> = dyn FnMut(&mut VecZnxBackendMut<'_, B, Rg>, Range<usize>, &mut [RoundingWitness<'_, B, Rg>], Option<ScratchArena<'_, B>>)
    + 'a;

/// The witness of a product step, which takes what each of its roundings hands over:
/// [`GGLWEProductDigitsStridedImpl::gglwe_product_idft_normalize`] runs all of them through it.
pub trait GGLWEProductRoundings<B: Backend, Rg: Ring = Standard> {
    /// Runs `round` on the columns `0..cols` of `res`, in increasing order, in one call or in several on consecutive ranges
    /// that cover them. Each call hands over what is taken of the roundings of its range: no witness, or one per column, as
    /// `vec_znx_idft_normalize_columns` takes them, and with carries the arena of the largest of their carry queries.
    /// One call lets a backend round every column at once.
    fn round(&mut self, res: &mut VecZnxBackendMut<'_, B, Rg>, cols: usize, round: &mut GGLWEProductRound<'_, B, Rg>);
}

/// Backend implementation of the interleaved-digit GGLWE product.
///
/// An `impl` written by hand forwards the step hooks it does not override to their references,
/// all at once with [`impl_gglwe_product_digits_strided_reference!`](crate::impl_gglwe_product_digits_strided_reference).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GGLWEProductDigitsStridedImpl<Rg: Ring = Standard>: Backend + HalVecZnxDftImpl<Rg> {
    /// Scratch bound of [`Self::gglwe_product_digits_strided`]; may report less than the reference, never less than
    /// the body takes.
    #[allow(clippy::too_many_arguments)]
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
    ) -> usize;

    /// Reproduces
    /// [`gglwe_product_digits_strided_reference`](crate::reference::keyswitching::GGLWEProductDigitsStridedReference::gglwe_product_digits_strided_reference)
    /// bit for bit for `dsize >= 2`, within [`Self::gglwe_product_digits_strided_tmp_bytes`]; free in kernels and
    /// scratch use.
    ///
    /// `product_limbs` is the caller-derived spill width of the full coefficient-product accumulation, and digit `di`
    /// computes the limbs of [`gglwe_product_digit_output_size`](crate::oep::gglwe_product_digit_output_size). The
    /// caller records no metadata.
    fn gglwe_product_digits_strided(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        dsize: usize,
        product_limbs: usize,
        pmat: &VmpPMatBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// Scratch bytes of [`Self::gglwe_product_fused`] for a destination of `res_size` limbs, a
    /// product of `product_size` limbs and an operand of `a_size` limbs.
    fn gglwe_product_fused_tmp_bytes<K>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos;

    /// The gadget product of `a` by `key` with what follows it in a composite operation:
    ///
    /// `res = sigma_p(a x key + addends)`, or `res += ...` with `accumulate`.
    ///
    /// - The product is the one of `GGLWEProductReference::gglwe_product_dft_reference` over
    ///   `product_size` limbs, at most `res.size()`, for `term_count` accumulated products.
    /// - `addends[d]`, when present, is a column `(vector, column)` added to output column `d` over the
    ///   limbs both have. At most `res.cols()` entries.
    /// - The sum is stored through `automorphism`, the plan of `X -> X^p` that
    ///   `vec_znx_dft_automorphism_plan` builds for the degree of `res`, as
    ///   `vec_znx_dft_automorphism_with_plan` does, or as it is when `None`. A caller that twists
    ///   by the same `p` several times builds the plan once.
    /// - The first `product_size` limbs of every column of `res` are written, the others zeroed;
    ///   with `accumulate`, the first `product_size` limbs are added to and the others unchanged.
    ///
    /// The reference, [`gglwe_product_fused_reference`](crate::reference::keyswitching::GGLWEProductDigitsStridedReference::gglwe_product_fused_reference),
    /// composes the product, `vec_znx_dft_add_assign` and the automorphism, or a copy without one. Overrides must
    /// reproduce it bit for bit within [`Self::gglwe_product_fused_tmp_bytes`].
    #[allow(clippy::too_many_arguments)]
    fn gglwe_product_fused(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        product_size: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        term_count: usize,
        addends: &[Option<(&VecZnxDftBackendRef<'_, Self, Rg>, usize)>],
        automorphism: Option<&<Self as HalVecZnxDftImpl<Rg>>::AutomorphismPlan>,
        accumulate: bool,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// Preferred operand count for a key-switch producer. The default streams one at a time.
    /// The reference caps larger values at [`MAX_KEYSWITCH_BATCH`].
    fn gglwe_products_batch_size<K: GGLWEInfos>(_key_infos: &K) -> usize {
        1
    }

    /// Scratch bytes of [`Self::gglwe_products_sum`] for a destination of `res_size` limbs, a product of
    /// `product_size` limbs and inputs of `a_size` limbs against keys of the layout of `key_infos`.
    /// Default body: that of one [`Self::gglwe_product_fused`].
    fn gglwe_products_sum_tmp_bytes<K>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        crate::oep::derived::keyswitching::gglwe_products_sum_tmp_bytes_derived::<Self, _, Rg>(
            module,
            res_size,
            product_size,
            a_size,
            key_infos,
        )
    }

    /// The sum of the gadget products of several operands, each against its own key:
    ///
    /// `res = Σ_t a_t x key_t`, or `res += ...` with `accumulate`,
    ///
    /// over `product_size` limbs, at most `res.size()`, as [`Self::gglwe_product_fused`] stores a
    /// product without addends or automorphism, each for `term_count` accumulated products. Takes
    /// equal, nonempty lists. Inputs share one size and keys share one layout.
    ///
    /// The default checks every term and the selected scratch budget before the first write,
    /// then applies [`Self::gglwe_product_fused`] to each term in order. The first stores or adds
    /// as `accumulate` says and the others add. Overrides must reproduce it bit for bit within
    /// [`Self::gglwe_products_sum_tmp_bytes`]. An override that calls `gglwe_products_sum_derived`
    /// reserves `gglwe_products_sum_tmp_bytes_derived` beside its own workspace.
    fn gglwe_products_sum(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        product_size: usize,
        a: &[&VecZnxDftBackendRef<'_, Self, Rg>],
        keys: &[&GGLWEPreparedBackendRef<'_, Self, Rg>],
        term_count: usize,
        accumulate: bool,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::derived::keyswitching::gglwe_products_sum_with_query(
            module,
            res,
            product_size,
            a,
            keys,
            term_count,
            accumulate,
            scratch,
            Self::gglwe_products_sum_tmp_bytes,
        )
    }

    /// Scratch bytes of [`Self::gglwe_gadget_operands_from_dft`] for `count` sources of at most `a_size` limbs.
    fn gglwe_gadget_operands_from_dft_tmp_bytes<K>(
        module: &Module<Self>,
        _count: usize,
        a_size: usize,
        output_size: usize,
        key_infos: &K,
    ) -> usize
    where
        Module<Self>: poulpy_hal::api::VecZnxIdftNormalizeTmpBytes + poulpy_hal::api::VecZnxGadgetDecomposeTmpBytes,
        K: GGLWEInfos,
    {
        crate::gadget::gglwe_gadget_dft_apply_from_dft_tmp_bytes::<Self, _, _>(module, a_size, output_size, key_infos)
    }

    /// The gadget operands, for keys of the layout `key_infos`, of the mask columns of several sources in the transform
    /// domain: `res[i]` is what [`gglwe_gadget_dft_apply_from_dft`](crate::gadget::gglwe_gadget_dft_apply_from_dft)
    /// lays out from `a[i]`, whose mask columns are unspecified afterwards.
    ///
    /// Defaults to one source at a time. Overrides must reproduce it bit for bit within
    /// [`Self::gglwe_gadget_operands_from_dft_tmp_bytes`].
    fn gglwe_gadget_operands_from_dft<K>(
        module: &Module<Self>,
        res: &mut [VecZnxDftBackendMut<'_, Self, Rg>],
        a: &mut [VecZnxDftBackendMut<'_, Self, Rg>],
        a_base2k: usize,
        key_infos: &K,
        output_size: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        Module<Self>: poulpy_hal::api::VecZnxDftApply<Self, Rg>
            + poulpy_hal::api::VecZnxIdftNormalize<Self, Rg>
            + poulpy_hal::api::VecZnxGadgetDecompose<Self, Rg>
            + poulpy_hal::api::VecZnxIdftNormalizeTmpBytes
            + poulpy_hal::api::VecZnxGadgetDecomposeTmpBytes,
        K: GGLWEInfos,
    {
        crate::oep::derived::keyswitching::gglwe_gadget_operands_from_dft_derived(
            module,
            res,
            a,
            a_base2k,
            key_infos,
            output_size,
            scratch,
        )
    }

    /// Scratch bytes of [`Self::gglwe_products_from_dft`] for `count` sources of rank `rank` and
    /// at most `source_size` limbs.
    fn gglwe_products_from_dft_tmp_bytes<K>(
        module: &Module<Self>,
        count: usize,
        rank: usize,
        source_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos;

    /// The key switches of several sources in the transform domain against one key, each stored
    /// through the automorphism `X -> X^p`: item `i` takes `res[i]`, `sources[i]` over its first
    /// `source_sizes[i]` limbs and `accumulate[i]`, every other argument is shared, and no item
    /// reads the `res` of another.
    ///
    /// For a source `s`, `res = sigma_p(op(s) x key + s_0)`, or `res += ...` with `accumulate`,
    /// over `output_size` limbs, at most `key.size()`, as [`Self::gglwe_product_fused`] stores:
    /// `op(s)` is the gadget operand of the mask columns of `s`, each normalized from its inverse
    /// transform at radix `source_base2k` over `source_sizes[i].min(output_size)` limbs, and `s_0`
    /// is column 0 of `s`, added over the limbs both have. The mask columns of the sources are
    /// unspecified afterwards.
    ///
    /// The reference, [`gglwe_products_from_dft_reference`](crate::reference::keyswitching::GGLWEProductDigitsStridedReference::gglwe_products_from_dft_reference),
    /// lays out one operand at a time ([`gglwe_gadget_dft_apply_from_dft`](crate::gadget::gglwe_gadget_dft_apply_from_dft))
    /// and takes its product with [`Self::gglwe_product_fused`]. Overrides must reproduce it bit
    /// for bit within [`Self::gglwe_products_from_dft_tmp_bytes`].
    #[allow(clippy::too_many_arguments)]
    fn gglwe_products_from_dft(
        module: &Module<Self>,
        p: i64,
        term_count: usize,
        res: &mut [VecZnxDftBackendMut<'_, Self, Rg>],
        output_size: usize,
        accumulate: &[bool],
        sources: &mut [VecZnxDftBackendMut<'_, Self, Rg>],
        source_sizes: &[usize],
        source_base2k: usize,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// Scratch bytes of [`Self::gglwe_product_idft_normalize`] for a coefficient output of
    /// `res_size` limbs, a product of `product_size` limbs and an operand of `a_size` limbs,
    /// `res_dft` aside.
    fn gglwe_product_idft_normalize_tmp_bytes<K>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos;

    /// The gadget product of `a` by `key` followed at once by its inverse transform and
    /// normalization:
    ///
    /// `res[col] = normalize(idft(a x key + addends)[col] + body)`, `body` on column 0 only.
    ///
    /// - `res_dft` is the caller's scratch for the product, of the width the product is taken at;
    ///   its content is unspecified afterwards.
    /// - `addends` are those of [`Self::gglwe_product_fused`]; `body` is the coefficient-domain
    ///   addend of `vec_znx_idft_normalize` on column 0.
    /// - `res_base2k`, `res_k`, `res_offset` and `a_base2k` are the arguments of
    ///   `vec_znx_idft_normalize`, the same for every column.
    ///
    /// - `witness` takes what each rounding hands over beside its output: with one, the roundings
    ///   run inside `witness.round(res, cols, ..)`, on the ranges of columns it asks for, in
    ///   order, with the witnesses it hands over there, as `vec_znx_idft_normalize_columns` takes
    ///   them, the sum on its column or the carry on its columns.
    ///
    /// The reference, [`gglwe_product_idft_normalize_reference`](crate::reference::keyswitching::GGLWEProductDigitsStridedReference::gglwe_product_idft_normalize_reference),
    /// takes the product into `res_dft`, adds the addends there and calls `vec_znx_idft_normalize`
    /// column by column, and [`gglwe_product_idft_normalize_witnessed_derived`](crate::oep::gglwe_product_idft_normalize_witnessed_derived)
    /// is that composition with each of those calls run through a witness. Overrides must reproduce
    /// them bit for bit, what each witness holds included, within
    /// [`Self::gglwe_product_idft_normalize_tmp_bytes`] and, with a witness, what
    /// `vec_znx_idft_normalize` asks for the carry of one rounding; the caller records the metadata
    /// of `res`.
    #[allow(clippy::too_many_arguments)]
    fn gglwe_product_idft_normalize(
        module: &Module<Self>,
        res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_dft: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        term_count: usize,
        addends: &[Option<(&VecZnxDftBackendRef<'_, Self, Rg>, usize)>],
        body: Option<(&poulpy_hal::layouts::VecZnxBackendRef<'_, Self, Rg>, usize)>,
        a_base2k: usize,
        witness: Option<&mut dyn GGLWEProductRoundings<Self, Rg>>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// Scratch bytes of [`Self::gglwe_product_idft_normalize_automorphism`], over the parameters of
    /// [`Self::gglwe_product_idft_normalize_tmp_bytes`].
    fn gglwe_product_idft_normalize_automorphism_tmp_bytes<K>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        crate::oep::derived::keyswitching::gglwe_product_idft_normalize_automorphism_tmp_bytes_derived::<Self, K, Rg>(
            module,
            res_size,
            product_size,
            a_size,
            key_infos,
        )
    }

    /// [`Self::gglwe_product_idft_normalize`] at offset 0, one term, without addend or witness, then `X -> X^p` of every
    /// column of its output, for an odd `p`: `res` receives the image of the normalized product.
    ///
    /// Defaults to that composition, the normalized product held in the scratch. Overrides must reproduce it bit for bit
    /// within [`Self::gglwe_product_idft_normalize_automorphism_tmp_bytes`].
    #[allow(clippy::too_many_arguments)]
    fn gglwe_product_idft_normalize_automorphism(
        module: &Module<Self>,
        p: i64,
        res: &mut poulpy_hal::layouts::VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_dft: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        body: Option<(&poulpy_hal::layouts::VecZnxBackendRef<'_, Self, Rg>, usize)>,
        a_base2k: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        Module<Self>: poulpy_hal::api::VecZnxAutomorphism<Self, Rg>,
    {
        crate::oep::derived::keyswitching::gglwe_product_idft_normalize_automorphism_derived(
            module, p, res, res_base2k, res_k, res_dft, a, key, body, a_base2k, scratch,
        )
    }

    /// [`Self::gglwe_product_idft_normalize`] of several sources against one key: item `i` takes
    /// `res[i]`, `res_dft[i]`, `a[i]`, `addends[i]` (none when `addends` is empty) and `body[i]`,
    /// every other argument is shared.
    ///
    /// Defaults to [`Self::gglwe_product_idft_normalize`] on the items in order, every item and
    /// the scratch checked before the first write. Overrides must reproduce it bit for bit within
    /// [`Self::gglwe_product_idft_normalize_tmp_bytes`].
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn gglwe_products_idft_normalize(
        module: &Module<Self>,
        res: &mut [poulpy_hal::layouts::VecZnxBackendMut<'_, Self, Rg>],
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_dft: &mut [VecZnxDftBackendMut<'_, Self, Rg>],
        a: &[VecZnxDftBackendRef<'_, Self, Rg>],
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        term_count: usize,
        addends: &[&[Option<(&VecZnxDftBackendRef<'_, Self, Rg>, usize)>]],
        body: &[Option<(&poulpy_hal::layouts::VecZnxBackendRef<'_, Self, Rg>, usize)>],
        a_base2k: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::derived::keyswitching::gglwe_products_idft_normalize_derived(
            module, res, res_base2k, res_k, res_offset, res_dft, a, key, term_count, addends, body, a_base2k, scratch,
        )
    }
}

/// The step hooks of [`GGLWEProductDigitsStridedImpl`] (`gglwe_product_fused`,
/// `gglwe_product_idft_normalize`, `gglwe_products_from_dft` and their queries) forwarding to
/// their reference bodies,
/// for an `impl` block that writes the rest of the family by hand; `($ring, without_fused)` leaves
/// out `gglwe_product_fused` and its query too.
///
/// `$ring` is the ring of the enclosing `GGLWEProductDigitsStridedImpl<$ring>` impl: `Rg` in a
/// ring-generic `unsafe impl<Rg: Ring> GGLWEProductDigitsStridedImpl<Rg> for MyBackend`.
#[macro_export]
macro_rules! impl_gglwe_product_digits_strided_reference {
    (@fused $ring:ty) => {
        fn gglwe_product_fused_tmp_bytes<K>(
            module: &::poulpy_hal::layouts::Module<Self>,
            res_size: usize,
            product_size: usize,
            a_size: usize,
            key_infos: &K,
        ) -> usize
        where
            K: $crate::layouts::GGLWEInfos,
        {
            <::poulpy_hal::layouts::Module<Self> as $crate::reference::keyswitching::GGLWEProductDigitsStridedReference<
                Self,
                $ring,
            >>::gglwe_product_fused_tmp_bytes_reference(module, res_size, product_size, a_size, key_infos)
        }

        fn gglwe_product_fused(
            module: &::poulpy_hal::layouts::Module<Self>,
            res: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, Self, $ring>,
            product_size: usize,
            a: &::poulpy_hal::layouts::VecZnxDftBackendRef<'_, Self, $ring>,
            key: &$crate::layouts::prepared::GGLWEPreparedBackendRef<'_, Self, $ring>,
            term_count: usize,
            addends: &[Option<(&::poulpy_hal::layouts::VecZnxDftBackendRef<'_, Self, $ring>, usize)>],
            automorphism: Option<&<Self as ::poulpy_hal::oep::HalVecZnxDftImpl<$ring>>::AutomorphismPlan>,
            accumulate: bool,
            scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            <::poulpy_hal::layouts::Module<Self> as $crate::reference::keyswitching::GGLWEProductDigitsStridedReference<
                Self,
                $ring,
            >>::gglwe_product_fused_reference(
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
    };
    ($ring:ty) => {
        $crate::impl_gglwe_product_digits_strided_reference!(@fused $ring);
        $crate::impl_gglwe_product_digits_strided_reference!($ring, without_fused);
    };
    ($ring:ty, without_fused) => {
        fn gglwe_product_idft_normalize_tmp_bytes<K>(
            module: &::poulpy_hal::layouts::Module<Self>,
            res_size: usize,
            product_size: usize,
            a_size: usize,
            key_infos: &K,
        ) -> usize
        where
            K: $crate::layouts::GGLWEInfos,
        {
            <::poulpy_hal::layouts::Module<Self> as $crate::reference::keyswitching::GGLWEProductDigitsStridedReference<
                Self,
                $ring,
            >>::gglwe_product_idft_normalize_tmp_bytes_reference(module, res_size, product_size, a_size, key_infos)
        }

        fn gglwe_product_idft_normalize(
            module: &::poulpy_hal::layouts::Module<Self>,
            res: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self, $ring>,
            res_base2k: usize,
            res_k: usize,
            res_offset: i64,
            res_dft: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, Self, $ring>,
            a: &::poulpy_hal::layouts::VecZnxDftBackendRef<'_, Self, $ring>,
            key: &$crate::layouts::prepared::GGLWEPreparedBackendRef<'_, Self, $ring>,
            term_count: usize,
            addends: &[Option<(&::poulpy_hal::layouts::VecZnxDftBackendRef<'_, Self, $ring>, usize)>],
            body: Option<(&::poulpy_hal::layouts::VecZnxBackendRef<'_, Self, $ring>, usize)>,
            a_base2k: usize,
            witness: Option<&mut dyn $crate::oep::GGLWEProductRoundings<Self, $ring>>,
            scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            match witness {
                None => {
                    <::poulpy_hal::layouts::Module<Self> as $crate::reference::keyswitching::GGLWEProductDigitsStridedReference<
                        Self,
                        $ring,
                    >>::gglwe_product_idft_normalize_reference(
                        module, res, res_base2k, res_k, res_offset, res_dft, a, key, term_count, addends, body, a_base2k, scratch,
                    )
                }
                Some(witness) => $crate::oep::gglwe_product_idft_normalize_witnessed_derived(
                    module, res, res_base2k, res_k, res_offset, res_dft, a, key, term_count, addends, body, a_base2k, witness,
                    scratch,
                ),
            }
        }

        fn gglwe_products_from_dft_tmp_bytes<K>(
            module: &::poulpy_hal::layouts::Module<Self>,
            count: usize,
            rank: usize,
            source_size: usize,
            key_infos: &K,
        ) -> usize
        where
            K: $crate::layouts::GGLWEInfos,
        {
            <::poulpy_hal::layouts::Module<Self> as $crate::reference::keyswitching::GGLWEProductDigitsStridedReference<
                Self,
                $ring,
            >>::gglwe_products_from_dft_tmp_bytes_reference(module, count, rank, source_size, key_infos)
        }

        fn gglwe_products_from_dft(
            module: &::poulpy_hal::layouts::Module<Self>,
            p: i64,
            term_count: usize,
            res: &mut [::poulpy_hal::layouts::VecZnxDftBackendMut<'_, Self, $ring>],
            output_size: usize,
            accumulate: &[bool],
            sources: &mut [::poulpy_hal::layouts::VecZnxDftBackendMut<'_, Self, $ring>],
            source_sizes: &[usize],
            source_base2k: usize,
            key: &$crate::layouts::prepared::GGLWEPreparedBackendRef<'_, Self, $ring>,
            scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
        ) {
            <::poulpy_hal::layouts::Module<Self> as $crate::reference::keyswitching::GGLWEProductDigitsStridedReference<
                Self,
                $ring,
            >>::gglwe_products_from_dft_reference(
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
    };
}

/// Selects the reference implementation of `GGLWEProductDigitsStridedImpl` for `$be`.
///
/// `($be)` implements both rings and `($be, $ring)` one ring, as `docs/guides/layering-contract.md` describes.
#[macro_export]
macro_rules! impl_gglwe_product_digits_strided_reference_full {
    ($be:ty) => {
        $crate::impl_gglwe_product_digits_strided_reference_full!($be, ::poulpy_hal::layouts::Standard);
        $crate::impl_gglwe_product_digits_strided_reference_full!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        unsafe impl $crate::oep::GGLWEProductDigitsStridedImpl<$ring> for $be {
            fn gglwe_product_digits_strided_tmp_bytes(
                module: &::poulpy_hal::layouts::Module<$be>,
                res_size: usize,
                a_cols: usize,
                a_size: usize,
                dsize: usize,
                pmat_rows: usize,
                pmat_cols_in: usize,
                pmat_cols_out: usize,
                pmat_size: usize,
            ) -> usize {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::keyswitching::GGLWEProductDigitsStridedReference<
                    $be,
                    $ring,
                >>::gglwe_product_digits_strided_tmp_bytes_reference(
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
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                a: &::poulpy_hal::layouts::VecZnxDftBackendRef<'_, $be, $ring>,
                dsize: usize,
                product_limbs: usize,
                pmat: &::poulpy_hal::layouts::VmpPMatBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::keyswitching::GGLWEProductDigitsStridedReference<
                    $be,
                    $ring,
                >>::gglwe_product_digits_strided_reference(module, res, a, dsize, product_limbs, pmat, scratch)
            }

            $crate::impl_gglwe_product_digits_strided_reference!($ring);
        }
    };
}

/// Backend-provided GLWE key-switching operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWEKeyswitchImpl<Rg: Ring = Standard>: Backend {
    /// Scratch bound of [`Self::glwe_keyswitch`] and [`Self::glwe_keyswitch_assign`]; may report less than the
    /// reference, never less than the body takes.
    fn glwe_keyswitch_tmp_bytes<R, A, B>(module: &Module<Self>, res_infos: &R, a_infos: &A, key_infos: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GGLWEInfos;

    /// Reproduces [`glwe_keyswitch_reference`](crate::reference::keyswitching::glwe::glwe_keyswitch_reference) bit
    /// for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_keyswitch_tmp_bytes`]; free in kernels and scratch use, but a fused digit loop keeps the output
    /// widths of [`Self::glwe_keyswitch_dft`].
    fn glwe_keyswitch<R, A>(
        module: &Module<Self>,
        res: &mut R,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos;

    /// Reproduces
    /// [`glwe_keyswitch_assign_reference`](crate::reference::keyswitching::glwe::glwe_keyswitch_assign_reference) bit
    /// for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_keyswitch_tmp_bytes`]; free in kernels and scratch use, but a fused digit loop keeps the output
    /// widths of [`Self::glwe_keyswitch_dft`].
    fn glwe_keyswitch_assign<R>(
        module: &Module<Self>,
        res: &mut R,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos;

    /// Scratch bound of [`Self::glwe_keyswitch_dft`]; may report less than the reference, never less than the body
    /// takes.
    fn glwe_keyswitch_dft_tmp_bytes<A, K>(module: &Module<Self>, res_size: usize, a_infos: &A, key_infos: &K) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Reproduces
    /// [`glwe_keyswitch_dft_reference`](crate::reference::keyswitching::GLWEKeyswitchReference::glwe_keyswitch_dft_reference) bit for
    /// bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_keyswitch_dft_tmp_bytes`]; free in kernels and scratch use.
    ///
    /// An override that fuses the digit loop, rather than forwarding to the reference body, reproduces its output
    /// widths exactly, because the choice is not noise-visible: an accumulator one limb too narrow still passes the
    /// keyswitch noise sweep. With `key_size = key.size()` and `res_size = res.size()`, digit `di` of `0..dsize`
    /// contributes to output limb `c` iff
    ///
    /// ```text
    /// c < min(key_size - di, compute_size(di))
    /// compute_size(0)  = res_size
    /// compute_size(di) = min(res_size,
    ///                        key_size - max(dsize - di - product_limbs, 0))
    ///                    for di > 0
    /// ```
    ///
    /// Two properties are load-bearing:
    ///
    /// - `di == 0` runs at **full** width and is the overwriting pass. The reference initializes the output before
    ///   later digits accumulate into it, so reversing the digit order needs another initialization step. An
    ///   implementation that writes each output limb exactly once needs no zeroing but must still match the
    ///   arithmetic.
    /// - `product_limbs` is the two-limb elementary product plus the coefficient accumulation growth. Pass `di`
    ///   consumes `a`'s limbs at offset `dsize - di - 1`; the product spill reaches further down according to the
    ///   ring and matrix shape. Treating it as a constant is silent at small shapes but truncates live limbs once the
    ///   accumulation needs a third or fourth limb.
    ///
    /// Validate with parity against a caller-selected comparison backend as well as the noise bound.
    fn glwe_keyswitch_dft<A>(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos;

    /// Scratch bound of [`Self::glwe_keyswitch_dft_add`]; may report less than the reference, never less than the
    /// body takes.
    fn glwe_keyswitch_dft_add_tmp_bytes<A, K>(module: &Module<Self>, res_size: usize, a_infos: &A, key_infos: &K) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos;

    /// `res += Σ_i decomp(a_i) · key_i`: [`Self::glwe_keyswitch_dft`] added to `res`. Reproduces
    /// [`glwe_keyswitch_dft_add_reference`](crate::reference::keyswitching::GLWEKeyswitchReference::glwe_keyswitch_dft_add_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_keyswitch_dft_add_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_keyswitch_dft_add<A>(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos;

    /// Preferred producer batch size in `1..=MAX_KEYSWITCH_BATCH`. The derived sum streams inputs.
    fn glwe_keyswitch_dft_sum_batch_size<K: GGLWEInfos>(_module: &Module<Self>, _key_infos: &K) -> usize {
        1
    }

    /// Scratch bound of [`Self::glwe_keyswitch_dft_sum`] in both modes for any positive input count.
    /// For mixed backing capacities take the largest query over the inputs. The default uses the
    /// larger of [`Self::glwe_keyswitch_dft_tmp_bytes`] and [`Self::glwe_keyswitch_dft_add_tmp_bytes`].
    fn glwe_keyswitch_dft_sum_tmp_bytes<A, K>(module: &Module<Self>, res_size: usize, a_infos: &A, key_infos: &K) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        crate::oep::derived::keyswitching::glwe_keyswitch_dft_sum_tmp_bytes_derived::<Self, _, _, Rg>(
            module, res_size, a_infos, key_infos,
        )
    }

    /// Reproduces [`glwe_keyswitch_dft_sum_reference`](crate::reference::keyswitching::GLWEKeyswitchReference::glwe_keyswitch_dft_sum_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_keyswitch_dft_sum_tmp_bytes`], checking all inputs and scratch before any write.
    /// The derived default uses [`Self::glwe_keyswitch_dft`] for the first pair unless `accumulate`,
    /// then [`Self::glwe_keyswitch_dft_add`]. [`impl_glwe_keyswitch_reference_full!`](crate::impl_glwe_keyswitch_reference_full)
    /// forwards bounded batches to [`GGLWEProductDigitsStridedImpl::gglwe_products_sum`].
    fn glwe_keyswitch_dft_sum<A>(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &[&A],
        keys: &[&GGLWEPreparedBackendRef<'_, Self, Rg>],
        accumulate: bool,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos,
    {
        crate::oep::derived::keyswitching::glwe_keyswitch_dft_sum_derived::<Self, _, Rg>(
            module, res, a, keys, accumulate, scratch,
        )
    }
}

/// Backend-provided GGLWE key-switching operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GGLWEKeyswitchImpl<Rg: Ring = Standard>: Backend + GLWEKeyswitchImpl<Rg> {
    /// Default body: `gglwe_keyswitch_tmp_bytes_derived`,
    /// [`GLWEKeyswitchImpl::glwe_keyswitch_tmp_bytes`](crate::oep::GLWEKeyswitchImpl::glwe_keyswitch_tmp_bytes).
    fn gglwe_keyswitch_tmp_bytes<R, A, K>(module: &Module<Self>, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GGLWEInfos,
        A: GGLWEInfos,
        K: GGLWEInfos,
    {
        crate::oep::derived::keyswitching::gglwe_keyswitch_tmp_bytes_derived::<Self, _, _, _, _, Rg>(
            module, res_infos, a_infos, key_infos,
        )
    }

    /// Default body: `gglwe_keyswitch_derived`,
    /// [`GLWEKeyswitchImpl::glwe_keyswitch`](crate::oep::GLWEKeyswitchImpl::glwe_keyswitch) on each entry of `a`,
    /// within [`Self::gglwe_keyswitch_tmp_bytes`], under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint) of its
    /// prepared operands.
    fn gglwe_keyswitch<R, A>(
        module: &Module<Self>,
        res: &mut R,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GGLWEToBackendMut<Self, Rg> + GGLWEInfos,
        A: GGLWEToBackendRef<Self, Rg> + GGLWEInfos,
    {
        crate::oep::derived::keyswitching::gglwe_keyswitch_derived::<Self, _, _, _, Rg>(module, res, a, key, scratch)
    }

    /// Default body: `gglwe_keyswitch_assign_derived`,
    /// [`GLWEKeyswitchImpl::glwe_keyswitch_assign`](crate::oep::GLWEKeyswitchImpl::glwe_keyswitch_assign) on each
    /// entry of `res`, within [`Self::gglwe_keyswitch_tmp_bytes`], under any
    /// [`PrepareHint`](poulpy_hal::layouts::PrepareHint) of its prepared operands.
    fn gglwe_keyswitch_assign<R>(
        module: &Module<Self>,
        res: &mut R,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GGLWEToBackendMut<Self, Rg> + GGLWEInfos,
    {
        crate::oep::derived::keyswitching::gglwe_keyswitch_assign_derived::<Self, _, _, Rg>(module, res, key, scratch)
    }
}

/// Backend-provided GGSW key-switching operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GGSWKeyswitchImpl<Rg: Ring = Standard>:
    Backend + GLWEKeyswitchImpl<Rg> + crate::oep::GGSWConversionImpl<Rg>
{
    /// Default body: `ggsw_keyswitch_tmp_bytes_derived`, the larger of
    /// [`GLWEKeyswitchImpl::glwe_keyswitch_tmp_bytes`](crate::oep::GLWEKeyswitchImpl::glwe_keyswitch_tmp_bytes) and
    /// [`GGSWConversionImpl::ggsw_expand_rows_assign_tmp_bytes`](crate::oep::GGSWConversionImpl::ggsw_expand_rows_assign_tmp_bytes).
    fn ggsw_keyswitch_tmp_bytes<R, A, K, T>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        key_infos: &K,
        tsk_infos: &T,
    ) -> usize
    where
        R: GGSWInfos,
        A: GGSWInfos,
        K: GGLWEInfos,
        T: GGLWEInfos,
    {
        crate::oep::derived::keyswitching::ggsw_keyswitch_tmp_bytes_derived::<Self, _, _, _, _, _, Rg>(
            module, res_infos, a_infos, key_infos, tsk_infos,
        )
    }

    /// Default body: `ggsw_keyswitch_derived`,
    /// [`GLWEKeyswitchImpl::glwe_keyswitch`](crate::oep::GLWEKeyswitchImpl::glwe_keyswitch) on the first column of
    /// each row, then [`GGSWConversionImpl::ggsw_expand_rows_assign`](crate::oep::GGSWConversionImpl::ggsw_expand_rows_assign),
    /// within [`Self::ggsw_keyswitch_tmp_bytes`], under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint) of its
    /// prepared operands.
    fn ggsw_keyswitch<R, A>(
        module: &Module<Self>,
        res: &mut R,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        tsk: &GGLWEToGGSWKeyPreparedBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GGSWToBackendMut<Self, Rg> + GGSWInfos,
        A: GGSWToBackendRef<Self, Rg> + GGSWInfos,
    {
        crate::oep::derived::keyswitching::ggsw_keyswitch_derived::<Self, _, _, _, Rg>(module, res, a, key, tsk, scratch)
    }

    /// Default body: `ggsw_keyswitch_assign_derived`,
    /// [`GLWEKeyswitchImpl::glwe_keyswitch_assign`](crate::oep::GLWEKeyswitchImpl::glwe_keyswitch_assign) on the
    /// first column of each row, then
    /// [`GGSWConversionImpl::ggsw_expand_rows_assign`](crate::oep::GGSWConversionImpl::ggsw_expand_rows_assign), within
    /// [`Self::ggsw_keyswitch_tmp_bytes`], under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint) of its
    /// prepared operands.
    fn ggsw_keyswitch_assign<R>(
        module: &Module<Self>,
        res: &mut R,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        tsk: &GGLWEToGGSWKeyPreparedBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GGSWToBackendMut<Self, Rg> + GGSWInfos,
    {
        crate::oep::derived::keyswitching::ggsw_keyswitch_assign_derived::<Self, _, _, Rg>(module, res, key, tsk, scratch)
    }
}

/// Backend-provided LWE key-switching operations, on the standard ring only.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait LWEKeyswitchImpl: Backend {
    /// Scratch bound of [`Self::lwe_keyswitch`]; may report less than the reference, never less than the body takes.
    fn lwe_keyswitch_tmp_bytes<R, A, K>(module: &Module<Self>, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: LWEInfos,
        A: LWEInfos,
        K: GGLWEInfos;

    /// Reproduces [`lwe_keyswitch_reference`](crate::reference::keyswitching::lwe::lwe_keyswitch_reference) bit for
    /// bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within [`Self::lwe_keyswitch_tmp_bytes`];
    /// free in kernels and scratch use.
    fn lwe_keyswitch<R, A>(
        module: &Module<Self>,
        res: &mut R,
        a: &A,
        ksk: &GGLWEPreparedBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: LWEToBackendMut<Self> + LWEInfos,
        A: LWEToBackendRef<Self> + LWEInfos;
}

// === Convenience macros for full-reference opt-in ===

crate::reference_family! {
    /// Selects the portable HAL algorithms for this backend operation family.
    ///
    /// `($be)` implements both rings and `($be, $ring)` one ring, as `docs/guides/layering-contract.md` describes.
    /// Inside a manual [`GLWEKeyswitchImpl`] implementation, `($ring, without_sum)` supplies
    /// the single-switch methods and their queries, leaving the sum methods to the backend.
    crate::impl_glwe_keyswitch_reference_full<Rg>
    [+ crate::oep::GGLWEProductDigitsStridedImpl<Rg> + crate::oep::ReferenceProducts<Rg>]
    ($ring:ty, without_sum) => {
        fn glwe_keyswitch_tmp_bytes<R, A, B>(
            module: &::poulpy_hal::layouts::Module<Self>,
            res_infos: &R,
            a_infos: &A,
            key_infos: &B,
        ) -> usize
        where
            R: $crate::layouts::GLWEInfos,
            A: $crate::layouts::GLWEInfos,
            B: $crate::layouts::GGLWEInfos,
        {
            $crate::reference::keyswitching::GLWEKeyswitchReference::<Self, $ring>::glwe_keyswitch_tmp_bytes_reference(
                module, res_infos, a_infos, key_infos,
            )
        }

        fn glwe_keyswitch<R, A>(
            module: &::poulpy_hal::layouts::Module<Self>,
            res: &mut R,
            a: &A,
            key: &$crate::layouts::prepared::GGLWEPreparedBackendRef<'_, Self, $ring>,
            scratch: &mut ::poulpy_hal::layouts::ScratchArena<Self>,
        ) where
            R: $crate::layouts::GLWEToBackendMut<Self, $ring> + $crate::layouts::GLWEInfos,
            A: $crate::layouts::GLWEToBackendRef<Self, $ring> + $crate::layouts::GLWEInfos,
        {
            $crate::reference::keyswitching::GLWEKeyswitchReference::<Self, $ring>::glwe_keyswitch_reference(
                module, res, a, key, scratch,
            )
        }

        fn glwe_keyswitch_assign<R>(
            module: &::poulpy_hal::layouts::Module<Self>,
            res: &mut R,
            key: &$crate::layouts::prepared::GGLWEPreparedBackendRef<'_, Self, $ring>,
            scratch: &mut ::poulpy_hal::layouts::ScratchArena<Self>,
        ) where
            R: $crate::layouts::GLWEToBackendMut<Self, $ring> + $crate::layouts::GLWEInfos,
        {
            $crate::reference::keyswitching::GLWEKeyswitchReference::<Self, $ring>::glwe_keyswitch_assign_reference(
                module, res, key, scratch,
            )
        }

        fn glwe_keyswitch_dft_tmp_bytes<A, K>(
            module: &::poulpy_hal::layouts::Module<Self>,
            res_size: usize,
            a_infos: &A,
            key_infos: &K,
        ) -> usize
        where
            A: $crate::layouts::GLWEInfos,
            K: $crate::layouts::GGLWEInfos,
        {
            $crate::reference::keyswitching::GLWEKeyswitchReference::<Self, $ring>::glwe_keyswitch_dft_tmp_bytes_reference(
                module, res_size, a_infos, key_infos,
            )
        }

        fn glwe_keyswitch_dft<A>(
            module: &::poulpy_hal::layouts::Module<Self>,
            res: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, Self, $ring>,
            a: &A,
            key: &$crate::layouts::prepared::GGLWEPreparedBackendRef<'_, Self, $ring>,
            scratch: &mut ::poulpy_hal::layouts::ScratchArena<Self>,
        ) where
            A: $crate::layouts::GLWEToBackendRef<Self, $ring> + $crate::layouts::GLWEInfos,
        {
            $crate::reference::keyswitching::GLWEKeyswitchReference::<Self, $ring>::glwe_keyswitch_dft_reference(
                module, res, a, key, scratch,
            )
        }

        fn glwe_keyswitch_dft_add_tmp_bytes<A, K>(
            module: &::poulpy_hal::layouts::Module<Self>,
            res_size: usize,
            a_infos: &A,
            key_infos: &K,
        ) -> usize
        where
            A: $crate::layouts::GLWEInfos,
            K: $crate::layouts::GGLWEInfos,
        {
            $crate::reference::keyswitching::GLWEKeyswitchReference::<Self, $ring>::glwe_keyswitch_dft_add_tmp_bytes_reference(
                module, res_size, a_infos, key_infos,
            )
        }

        fn glwe_keyswitch_dft_add<A>(
            module: &::poulpy_hal::layouts::Module<Self>,
            res: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, Self, $ring>,
            a: &A,
            key: &$crate::layouts::prepared::GGLWEPreparedBackendRef<'_, Self, $ring>,
            scratch: &mut ::poulpy_hal::layouts::ScratchArena<Self>,
        ) where
            A: $crate::layouts::GLWEToBackendRef<Self, $ring> + $crate::layouts::GLWEInfos,
        {
            $crate::reference::keyswitching::GLWEKeyswitchReference::<Self, $ring>::glwe_keyswitch_dft_add_reference(
                module, res, a, key, scratch,
            )
        }
    };
    ($be:ty, $ring:ty $(, [$($generics:tt)+])?) => {
        unsafe impl $(<$($generics)+>)? $crate::oep::GLWEKeyswitchImpl<$ring> for $be {
            $crate::oep::impl_glwe_keyswitch_reference_full!($ring, without_sum);

            fn glwe_keyswitch_dft_sum_batch_size<K: $crate::layouts::GGLWEInfos>(
                module: &::poulpy_hal::layouts::Module<$be>,
                key_infos: &K,
            ) -> usize {
                $crate::reference::keyswitching::GLWEKeyswitchReference::<$be, $ring>::glwe_keyswitch_dft_sum_batch_size_reference(
                    module, key_infos,
                )
            }

            fn glwe_keyswitch_dft_sum_tmp_bytes<A, K>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res_size: usize,
                a_infos: &A,
                key_infos: &K,
            ) -> usize
            where
                A: $crate::layouts::GLWEInfos,
                K: $crate::layouts::GGLWEInfos,
            {
                $crate::reference::keyswitching::GLWEKeyswitchReference::<$be, $ring>::glwe_keyswitch_dft_sum_tmp_bytes_reference(
                    module, res_size, a_infos, key_infos,
                )
            }

            fn glwe_keyswitch_dft_sum<A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                a: &[&A],
                keys: &[&$crate::layouts::prepared::GGLWEPreparedBackendRef<'_, $be, $ring>],
                accumulate: bool,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                A: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
            {
                $crate::reference::keyswitching::GLWEKeyswitchReference::<$be, $ring>::glwe_keyswitch_dft_sum_reference(
                    module, res, a, keys, accumulate, scratch,
                )
            }
        }
    };
}

crate::reference_family! {
    /// Selects the portable HAL algorithms for this standard-only backend operation family.
    impl_lwe_keyswitch_reference_full
    [
        <ZnxWord = i64> + crate::oep::GGLWEProductDigitsStridedImpl + poulpy_hal::oep::HalVmpImpl
        + poulpy_hal::oep::HalVecZnxImpl
    ]
    ($be:ty $(, [$($generics:tt)+])?) => {
        unsafe impl $(<$($generics)+>)? $crate::oep::LWEKeyswitchImpl for $be {
            fn lwe_keyswitch_tmp_bytes<R, A, K>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res_infos: &R,
                a_infos: &A,
                key_infos: &K,
            ) -> usize
            where
                R: $crate::layouts::LWEInfos,
                A: $crate::layouts::LWEInfos,
                K: $crate::layouts::GGLWEInfos,
            {
                $crate::reference::keyswitching::LWEKeyswitchReference::<$be>::lwe_keyswitch_tmp_bytes_reference(
                    module, res_infos, a_infos, key_infos,
                )
            }

            fn lwe_keyswitch<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                a: &A,
                ksk: &$crate::layouts::prepared::GGLWEPreparedBackendRef<'_, $be>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<$be>,
            ) where
                R: $crate::layouts::LWEToBackendMut<$be> + $crate::layouts::LWEInfos,
                A: $crate::layouts::LWEToBackendRef<$be> + $crate::layouts::LWEInfos,
            {
                $crate::reference::keyswitching::LWEKeyswitchReference::<$be>::lwe_keyswitch_reference(
                    module, res, a, ksk, scratch,
                )
            }
        }
    };
}

crate::reference_family! {
    /// Selects the same-layer row composition for this backend.
    crate::impl_gglwe_keyswitch_derived_full<Rg> [+ crate::oep::GLWEKeyswitchImpl<Rg>]
    ($be:ty, $ring:ty $(, [$($generics:tt)+])?) => {
        unsafe impl $(<$($generics)+>)? $crate::oep::GGLWEKeyswitchImpl<$ring> for $be {}
    };
}

crate::reference_family! {
    /// Selects the same-layer row composition for this backend.
    crate::impl_ggsw_keyswitch_derived_full<Rg> [+ crate::oep::GLWEKeyswitchImpl<Rg> + crate::oep::GGSWConversionImpl<Rg>]
    ($be:ty, $ring:ty $(, [$($generics:tt)+])?) => {
        unsafe impl $(<$($generics)+>)? $crate::oep::GGSWKeyswitchImpl<$ring> for $be {}
    };
}

#[cfg(test)]
mod digit_output_size_tests {
    use super::gglwe_product_digit_output_size;

    #[test]
    fn product_spill_controls_later_digit_widths() {
        assert_eq!(gglwe_product_digit_output_size(12, 12, 7, 0, 2), 12);
        assert_eq!(gglwe_product_digit_output_size(12, 12, 7, 1, 2), 8);
        assert_eq!(gglwe_product_digit_output_size(12, 12, 7, 1, 4), 10);
        assert_eq!(gglwe_product_digit_output_size(9, 12, 7, 1, 4), 9);
    }
}
