//! The capturing backend of `poulpy-vhe` in this crate: the families a captured operation dispatches through, and
//! the operands of a backend as its capturing backend takes them.
//!
//! An operation of this crate runs on [`Capturing<BE>`] as it runs on `BE`, and a tap installed for the run
//! ([`poulpy_vhe::capture`]) is told of each of its normalizations and of its samplings, and takes of each
//! rounding what it asks for. On that backend:
//!
//! - ordinary compositions are selected through [`crate::oep::ReferenceCompositions`], so each step of an operation is a kernel call that a tap sees;
//! - the gadget product is its reference too, but for two steps, which are those of `BE`: the interleaved-digit
//!   product, which stays in the transform domain and reports nothing, and the product fused with its inverse
//!   transform and normalization, `gglwe_product_idft_normalize` without addends in the transform domain, which
//!   is reported as the normalizations it replaces. When the tap takes a witness of them, the step of `BE` is
//!   handed a witness that asks the tap for each of its roundings. A fused kernel of `BE` for that step, on a
//!   device or not, is the one a captured run takes.
//!
//! The run writes the bits `BE` writes, since every family of `BE` reproduces its reference bit for bit.

use std::{
    marker::PhantomData,
    ops::{Deref, DerefMut},
};

use poulpy_hal::{
    layouts::{
        Backend, Module, Ring, RoundingWitness, ScratchArena, VecZnxBackendMut, VecZnxBackendRef, VecZnxDftBackendMut,
        VecZnxDftBackendRef, VmpPMatBackendRef, vec_znx_backend_ref_from_mut,
    },
    oep::{HalCnvImpl, HalMatZnxImpl, HalScalarZnxCIImpl, HalScalarZnxImpl, HalSvpImpl, HalVecZnxCIImpl, HalVecZnxMonomialImpl},
};
use poulpy_vhe::capture::{Capturing, ColumnEvent, RoundingShape, TapWitness, report, retag};

use crate::{
    ComponentNoise,
    layouts::{
        Base2K, Degree, GGLWEInfos, GLWEBackendMut, GLWEBackendRef, GLWEInfos, GLWELayout, GLWEPlaintextInfos, GLWEPlaintextMeta,
        GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos, LWEInfos, Rank, SetGLWEPlaintextInfos, SetK, Statement, TorusPrecision,
        assert_gglwe_product_idft_normalize,
        prepared::{
            GGLWEPrepared, GGLWEPreparedBackendRef, GLWESecretPrepared, GLWESecretPreparedBackendRef,
            GLWESecretPreparedToBackendRef,
        },
    },
    oep::{
        GGLWEProductDigitsStridedImpl, GGLWEProductRound, GGLWEProductRoundings, gglwe_product_idft_normalize_witnessed_derived,
    },
    reference::keyswitching::GGLWEProductDigitsStridedReference,
};

/// The roundings of a fused product step of `B` under the tap of the capture in progress: each is asked of the
/// tap, run with the witness it takes, and reported, as the kernel of [`Capturing<B>`] it replaces would.
struct TappedRoundings<'a, B: Backend> {
    module: &'a Module<B>,
    rounding: RoundingShape,
}

impl<B: Backend + 'static, Rg: Ring> GGLWEProductRoundings<B, Rg> for TappedRoundings<'_, B> {
    fn round(&mut self, res: &mut VecZnxBackendMut<'_, B, Rg>, col: usize, round: &mut GGLWEProductRound<'_, B, Rg>) {
        let reported: Option<()> = report::<B, Rg, _>(|tap| {
            match tap.witness(self.module, &self.rounding) {
                Some(TapWitness::Sum(sum, sum_col)) => round(res, Some(RoundingWitness::Sum(sum, sum_col)), None),
                Some(TapWitness::Carry(carry, arena)) => round(res, Some(RoundingWitness::Carry(carry)), Some(arena)),
                None => round(res, None, None),
            }
            tap.column(
                self.module,
                ColumnEvent::Round(self.rounding),
                &vec_znx_backend_ref_from_mut::<B, Rg>(res),
                col,
            );
        });
        if reported.is_none() {
            round(res, None, None);
        }
    }
}

/// A backend the operations of this crate are captured on: one with the kernels their references call, on ring
/// `Rg` and, for the scratch queries, on the standard ring, and with the product steps of this crate.
///
/// Implemented for every backend that has them.
pub trait CaptureBase<Rg: Ring>:
    Backend<ZnxWord = i64>
    + HalScalarZnxImpl<Rg>
    + HalMatZnxImpl<Rg>
    + HalSvpImpl<Rg>
    + crate::oep::ReferenceProducts<Rg>
    + HalCnvImpl<Rg>
    + HalScalarZnxImpl
    + HalMatZnxImpl
    + HalSvpImpl
    + HalCnvImpl
    + HalVecZnxMonomialImpl
    + HalScalarZnxCIImpl
    + HalVecZnxCIImpl
    + GGLWEProductDigitsStridedImpl<Rg>
    + 'static
{
}

impl<B, Rg: Ring> CaptureBase<Rg> for B where
    B: Backend<ZnxWord = i64>
        + HalScalarZnxImpl<Rg>
        + HalMatZnxImpl<Rg>
        + HalSvpImpl<Rg>
        + crate::oep::ReferenceProducts<Rg>
        + HalCnvImpl<Rg>
        + HalScalarZnxImpl
        + HalMatZnxImpl
        + HalSvpImpl
        + HalCnvImpl
        + HalVecZnxMonomialImpl
        + HalScalarZnxCIImpl
        + HalVecZnxCIImpl
        + GGLWEProductDigitsStridedImpl<Rg>
        + 'static
{
}

// SAFETY: the interleaved-digit product of `B` and its product fused with the inverse transform and the
// normalization, each on the operands of `B`, and the reference bodies of the other steps.
unsafe impl<B: CaptureBase<Rg>, Rg: Ring> GGLWEProductDigitsStridedImpl<Rg> for Capturing<B> {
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
        B::gglwe_product_digits_strided_tmp_bytes(
            module.reinterpret::<B>(),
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
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        dsize: usize,
        product_limbs: usize,
        pmat: &VmpPMatBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        B::gglwe_product_digits_strided(
            module.reinterpret::<B>(),
            &mut retag::dft_mut(res),
            &retag::dft_ref(a),
            dsize,
            product_limbs,
            &retag::vmp_ref(pmat),
            &mut scratch.borrow().into_backend::<B>(),
        )
    }

    fn gglwe_product_fused_tmp_bytes<K>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, Rg>>::gglwe_product_fused_tmp_bytes_reference(
            module,
            res_size,
            product_size,
            a_size,
            key_infos,
        )
    }

    fn gglwe_product_fused(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        product_size: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        term_count: usize,
        addends: &[Option<(&VecZnxDftBackendRef<'_, Self, Rg>, usize)>],
        automorphism: Option<&<Self as ::poulpy_hal::oep::HalVecZnxDftImpl<Rg>>::AutomorphismPlan>,
        accumulate: bool,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, Rg>>::gglwe_product_fused_reference(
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

    fn gglwe_products_from_dft_tmp_bytes<K>(
        module: &Module<Self>,
        count: usize,
        rank: usize,
        source_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, Rg>>::gglwe_products_from_dft_tmp_bytes_reference(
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
        res: &mut [VecZnxDftBackendMut<'_, Self, Rg>],
        output_size: usize,
        accumulate: &[bool],
        sources: &mut [VecZnxDftBackendMut<'_, Self, Rg>],
        source_sizes: &[usize],
        source_base2k: usize,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, Rg>>::gglwe_products_from_dft_reference(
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

    /// The larger of the reference and backend scratch requirements.
    fn gglwe_product_idft_normalize_tmp_bytes<K>(
        module: &Module<Self>,
        res_size: usize,
        product_size: usize,
        a_size: usize,
        key_infos: &K,
    ) -> usize
    where
        K: GGLWEInfos,
    {
        <Module<Self> as GGLWEProductDigitsStridedReference<Self, Rg>>::gglwe_product_idft_normalize_tmp_bytes_reference(
            module,
            res_size,
            product_size,
            a_size,
            key_infos,
        )
        .max(B::gglwe_product_idft_normalize_tmp_bytes(
            module.reinterpret::<B>(),
            res_size,
            product_size,
            a_size,
            key_infos,
        ))
    }

    /// The step of `B`, then reported as the normalizations of its columns in order: what the reference of the
    /// step reports, one `vec_znx_idft_normalize` per column.
    ///
    /// Under a tap that takes a witness of a rounding to come, the step of `B` is handed a witness that asks the
    /// tap for each column as it is rounded, and reports it. A step with addends in the transform domain is the
    /// reference, which rounds through the kernel of this backend, each column asked for its own. A caller that
    /// takes the witnesses itself has the reference of the step too, each rounding run through its witness.
    fn gglwe_product_idft_normalize(
        module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_dft: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        key: &GGLWEPreparedBackendRef<'_, Self, Rg>,
        term_count: usize,
        addends: &[Option<(&VecZnxDftBackendRef<'_, Self, Rg>, usize)>],
        body: Option<(&VecZnxBackendRef<'_, Self, Rg>, usize)>,
        a_base2k: usize,
        witness: Option<&mut dyn GGLWEProductRoundings<Self, Rg>>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        assert_gglwe_product_idft_normalize("gglwe_product_idft_normalize", res, res_dft, a, key, addends, body);
        assert!(
            scratch.available()
                >= <Self as GGLWEProductDigitsStridedImpl<Rg>>::gglwe_product_idft_normalize_tmp_bytes(
                    module,
                    res.size(),
                    res_dft.size(),
                    a.size(),
                    key
                ),
            "gglwe_product_idft_normalize: scratch below its query"
        );
        if let Some(witness) = witness {
            return gglwe_product_idft_normalize_witnessed_derived(
                module, res, res_base2k, res_k, res_offset, res_dft, a, key, term_count, addends, body, a_base2k, witness,
                scratch,
            );
        }
        if !addends.is_empty() {
            return <Module<Self> as GGLWEProductDigitsStridedReference<Self, Rg>>::gglwe_product_idft_normalize_reference(
                module, res, res_base2k, res_k, res_offset, res_dft, a, key, term_count, addends, body, a_base2k, scratch,
            );
        }
        let rounding = RoundingShape {
            n: res_dft.n(),
            res_size: res.size(),
            res_base2k,
            res_k,
            res_offset,
            a_size: res_dft.size(),
            a_base2k,
            idft: true,
        };
        let module: &Module<B> = module.reinterpret::<B>();
        let cols: usize = res_dft.cols();
        let mut roundings =
            (report::<B, Rg, _>(|tap| tap.witnesses()) == Some(true)).then_some(TappedRoundings { module, rounding });
        B::gglwe_product_idft_normalize(
            module,
            res,
            res_base2k,
            res_k,
            res_offset,
            &mut retag::dft_mut(res_dft),
            &retag::dft_ref(a),
            &base_key(key),
            term_count,
            &[],
            body,
            a_base2k,
            roundings.as_mut().map(|w| w as &mut dyn GGLWEProductRoundings<B, Rg>),
            &mut scratch.borrow().into_backend::<B>(),
        );
        if roundings.is_none() {
            for col in 0..cols {
                report::<B, Rg, _>(|tap| {
                    tap.column(
                        module,
                        ColumnEvent::Round(rounding),
                        &vec_znx_backend_ref_from_mut::<B, Rg>(res),
                        col,
                    )
                });
            }
        }
    }
}

/// A borrowed coefficient operand of the base backend, as seen by its capturing module.
/// Views reuse the original bytes and lifetime because the wrapper forwards all storage types.
/// Metadata reads and updates, including canonical flags, reach the original operand.
pub struct Captured<T, BE>(T, PhantomData<BE>);

/// A borrowed coefficient operand of the capturing module, as seen by a base kernel.
/// This reverses [`Captured`] under the same storage and metadata contract.
pub struct BaseOperand<T, BE>(T, PhantomData<BE>);

macro_rules! operand_metadata {
    ($operand:ident) => {
        impl<T, BE> $operand<T, BE> {
            pub fn new(operand: T) -> Self {
                Self(operand, PhantomData)
            }
        }

        impl<T: Deref<Target: LWEInfos>, BE> LWEInfos for $operand<T, BE> {
            fn noise(&self) -> Option<ComponentNoise> {
                self.0.noise()
            }
            fn n(&self) -> Degree {
                self.0.n()
            }
            fn log_n(&self) -> usize {
                self.0.log_n()
            }
            fn max_k(&self) -> TorusPrecision {
                self.0.max_k()
            }
            fn k(&self) -> TorusPrecision {
                self.0.k()
            }
            fn size(&self) -> usize {
                self.0.size()
            }
            fn base2k(&self) -> Base2K {
                self.0.base2k()
            }
            fn max_size(&self) -> usize {
                self.0.max_size()
            }
        }

        impl<T: Deref<Target: GLWEInfos>, BE> GLWEInfos for $operand<T, BE> {
            fn rank(&self) -> Rank {
                self.0.rank()
            }
            fn glwe_layout(&self) -> GLWELayout {
                self.0.glwe_layout()
            }
        }

        impl<T: Deref<Target: IntPolyInfos>, BE> IntPolyInfos for $operand<T, BE> {
            fn encoded_k(&self) -> TorusPrecision {
                self.0.encoded_k()
            }
        }

        impl<T: Deref<Target: GLWEPlaintextInfos>, BE> GLWEPlaintextInfos for $operand<T, BE> {
            fn plaintext_meta(&self) -> Option<GLWEPlaintextMeta> {
                self.0.plaintext_meta()
            }
        }

        impl<T: DerefMut<Target: SetGLWEPlaintextInfos>, BE> SetGLWEPlaintextInfos for $operand<T, BE> {
            fn set_plaintext_meta(&mut self, metadata: Option<GLWEPlaintextMeta>) {
                self.0.set_plaintext_meta(metadata);
            }
        }

        impl<T: DerefMut<Target: SetK>, BE> SetK for $operand<T, BE> {
            fn set_k(&mut self, k: TorusPrecision) {
                self.0.set_k(k);
            }
        }
    };
}
operand_metadata!(Captured);
operand_metadata!(BaseOperand);

macro_rules! capture_view {
    ($operand:ident, $from:ty, $to:ty) => {
        impl<T: Deref<Target: GLWEToBackendRef<$from, Rg>>, BE: Backend + 'static, Rg: Ring> GLWEToBackendRef<$to, Rg>
            for $operand<T, BE>
        {
            fn to_backend_ref(&self) -> GLWEBackendRef<'_, $to, Rg> {
                self.0.to_backend_ref()
            }
            fn is_canonical(&self) -> bool {
                self.0.is_canonical()
            }
        }

        impl<T: DerefMut<Target: GLWEToBackendMut<$from, Rg>>, BE: Backend + 'static, Rg: Ring> GLWEToBackendMut<$to, Rg>
            for $operand<T, BE>
        {
            fn to_backend_mut(&mut self) -> GLWEBackendMut<'_, $to, Rg> {
                self.0.to_backend_mut()
            }
            fn set_noise(&mut self, metadata: Option<ComponentNoise>) {
                self.0.set_noise(metadata);
            }
            fn set_statement(&mut self, statement: Option<Statement>) {
                self.0.set_statement(statement);
            }
            fn set_canonical(&mut self, canonical: bool) {
                self.0.set_canonical(canonical);
            }
        }
    };
}

capture_view!(Captured, BE, Capturing<BE>);
capture_view!(BaseOperand, Capturing<BE>, BE);

/// A prepared secret of `BE`, as [`Capturing<BE>`] reads it.
pub struct CapturedSecret<'a, BE: Backend + 'static, Rg: Ring>(pub GLWESecretPreparedBackendRef<'a, BE, Rg>);

impl<BE: Backend + 'static, Rg: Ring> GLWESecretPreparedToBackendRef<Capturing<BE>, Rg> for CapturedSecret<'_, BE, Rg> {
    fn to_backend_ref(&self) -> GLWESecretPreparedBackendRef<'_, Capturing<BE>, Rg> {
        GLWESecretPrepared {
            data: retag::capturing_svp_ref(&self.0.data),
            dist: self.0.dist,
        }
    }
}

/// The prepared key `key` of [`Capturing<BE>`], as `BE` reads it.
fn base_key<'a, BE: Backend + 'static, Rg: Ring>(
    key: &'a GGLWEPreparedBackendRef<'_, Capturing<BE>, Rg>,
) -> GGLWEPreparedBackendRef<'a, BE, Rg> {
    GGLWEPrepared {
        noise: key.noise.clone(),
        data: retag::vmp_ref(&key.data),
        k_aux: key.k_aux,
        base2k: key.base2k,
        k_digit: key.k_digit,
        k_offset: key.k_offset,
        dnum: key.dnum,
        stride: key.stride,
    }
}

/// The prepared key `key` of `BE`, as [`Capturing<BE>`] reads it.
pub fn captured_key<'a, BE: Backend + 'static, Rg: Ring>(
    key: &'a GGLWEPreparedBackendRef<'_, BE, Rg>,
) -> GGLWEPreparedBackendRef<'a, Capturing<BE>, Rg> {
    GGLWEPrepared {
        noise: key.noise.clone(),
        data: retag::capturing_vmp_ref(&key.data),
        k_aux: key.k_aux,
        base2k: key.base2k,
        k_digit: key.k_digit,
        k_offset: key.k_offset,
        dnum: key.dnum,
        stride: key.stride,
    }
}
