//! Prepared operands for hoisted CKKS `ct×ct` multiplication.

use crate::CKKSInfos;
use poulpy_core::layouts::{
    Base2K, Degree, GLWEInfos, GLWELayout, GLWEPlaintextInfos, GLWEPlaintextMeta, IntPolyInfos, LWEInfos, Rank, TorusPrecision,
};
use poulpy_hal::layouts::{
    Backend, CnvPVecLBackendRef, CnvPVecLOwned, CnvPVecLToBackendRef, CnvPVecR, CnvPVecRBackendMut, CnvPVecRBackendRef,
    CnvPVecROwned, CnvPVecRToBackendMut, CnvPVecRToBackendRef, PrepareHint, Ring, ScratchArena, Standard,
};
use std::marker::PhantomData;

/// A CKKS ciphertext prepared as the left operand of a `ct×ct` product.
///
/// Allocated by
/// [`CKKSLeftOperandPreparedFactory::ckks_left_operand_prepared_alloc_from_infos`](crate::api::CKKSLeftOperandPreparedFactory::ckks_left_operand_prepared_alloc_from_infos)
/// and filled by
/// [`CKKSLeftOperandPreparedFactory::ckks_left_operand_prepare`](crate::api::CKKSLeftOperandPreparedFactory::ckks_left_operand_prepare),
/// or produced by
/// [`CKKSLeftOperandPreparedFactory::ckks_left_operand_prepare_alloc`](crate::api::CKKSLeftOperandPreparedFactory::ckks_left_operand_prepare_alloc),
/// and consumed by
/// [`CKKSDotProductOps::ckks_dot_product_prepared`](crate::api::CKKSDotProductOps::ckks_dot_product_prepared).
/// It bundles the backend-resident convolution operand with the layout and
/// metadata of the ciphertext it was prepared from, which its infos report, so
/// a product reads the operand without its source. It carries no noise
/// estimate: only fresh ciphertexts do.
pub struct CKKSLeftOperandPrepared<BE: Backend, Rg: Ring = Standard> {
    /// Backend-resident prepared convolution operand.
    pub(crate) prep: CnvPVecLOwned<BE, Rg>,
    /// Limb count consumed at prepare time: `ceil(k / base2k)`.
    pub(crate) size: usize,
    /// Ring degree, radix, width `k` and rank of the source ciphertext.
    pub(crate) layout: GLWELayout,
    /// Plaintext metadata of the source ciphertext, `None` when it has none.
    pub(crate) meta: Option<GLWEPlaintextMeta>,
}

/// A CKKS ciphertext prepared as the right operand of a `ct×ct` product.
///
/// Allocated by
/// [`CKKSRightOperandPreparedFactory::ckks_right_operand_prepared_alloc_from_infos`](crate::api::CKKSRightOperandPreparedFactory::ckks_right_operand_prepared_alloc_from_infos)
/// and filled by
/// [`CKKSRightOperandPreparedFactory::ckks_right_operand_prepare`](crate::api::CKKSRightOperandPreparedFactory::ckks_right_operand_prepare),
/// or produced by
/// [`CKKSRightOperandPreparedFactory::ckks_right_operand_prepare_alloc`](crate::api::CKKSRightOperandPreparedFactory::ckks_right_operand_prepare_alloc),
/// and consumed by
/// [`CKKSMulOps::ckks_mul_prepared_assign`](crate::api::CKKSMulOps::ckks_mul_prepared_assign)
/// and [`CKKSDotProductOps::ckks_dot_product_prepared`](crate::api::CKKSDotProductOps::ckks_dot_product_prepared).
/// It bundles the backend-resident convolution operand with the layout and
/// metadata of the ciphertext it was prepared from, which its infos report, so
/// the multiply can derive the result precision without re-reading the source.
/// It carries no noise estimate: only fresh ciphertexts do.
/// Preparing once and multiplying many times (e.g. the same `X^{gsp}` across a
/// BSGS giant-step level) hoists the forward transform out of the per-multiply
/// path. `P` is the storage of the convolution operand, owned by default.
pub struct CKKSRightOperandPrepared<BE: Backend, Rg: Ring = Standard, P = CnvPVecROwned<BE, Rg>> {
    /// Backend-resident prepared convolution operand.
    pub(crate) prep: P,
    /// Limb count consumed at prepare time: `ceil(k / base2k)`.
    pub(crate) size: usize,
    /// Ring degree, radix, width `k` and rank of the source ciphertext;
    /// prepared operands are long-lived cached objects, so the products
    /// validate it against the destination before use.
    pub(crate) layout: GLWELayout,
    /// Plaintext metadata of the source ciphertext, `None` when it has none.
    pub(crate) meta: Option<GLWEPlaintextMeta>,
    pub(crate) _backend: PhantomData<fn() -> (BE, Rg)>,
}

/// The former name of [`CKKSRightOperandPrepared`].
#[deprecated(note = "renamed to `CKKSRightOperandPrepared`")]
pub type CKKSPreparedRight<BE, Rg = Standard> = CKKSRightOperandPrepared<BE, Rg>;

impl<BE: Backend, Rg: Ring> CKKSLeftOperandPrepared<BE, Rg> {
    /// The prepared convolution operand, on `ceil(k / base2k)` limbs and `rank + 1` columns of the source.
    pub fn cnv(&self) -> &CnvPVecLOwned<BE, Rg> {
        &self.prep
    }
}

impl<BE: Backend, Rg: Ring, P> CKKSRightOperandPrepared<BE, Rg, P> {
    /// The prepared convolution operand, on `ceil(k / base2k)` limbs and `rank + 1` columns of the source.
    pub fn cnv(&self) -> &P {
        &self.prep
    }
}

/// Degree, columns and limbs of an operand prepared from a source of `infos`: its degree, held at least at the
/// backend's minimum, its `rank + 1` columns and its `ceil(k / base2k)` limbs.
pub(crate) fn prepared_shape<BE: Backend>(infos: &impl GLWEInfos) -> (usize, usize, usize) {
    (
        infos.n().as_usize().max(BE::MIN_DEGREE),
        infos.rank().as_usize() + 1,
        infos.size(),
    )
}

/// The convolution storage of a right operand carved from scratch for the widest source it is prepared from, viewed at
/// the shape of its last preparation.
pub(crate) struct CnvPVecRSlot<'a, BE: Backend + 'a, Rg: Ring> {
    buf: BE::BufMut<'a>,
    n: usize,
    cols: usize,
    size: usize,
    _ring: PhantomData<Rg>,
}

impl<'a, BE: Backend + 'a, Rg: Ring> CnvPVecRSlot<'a, BE, Rg> {
    fn bytes(&self) -> usize {
        BE::cnv_pvec_right_bytes_of(self.n, self.cols, self.size, PrepareHint::Reuse)
    }
}

impl<'a, BE: Backend + 'a, Rg: Ring> CnvPVecRToBackendRef<BE, Rg> for CnvPVecRSlot<'a, BE, Rg> {
    fn to_backend_ref(&self) -> CnvPVecRBackendRef<'_, BE, Rg> {
        let bytes = self.bytes();
        CnvPVecR::from_data(
            BE::region_ref_mut(&self.buf, 0, bytes),
            self.n,
            self.cols,
            self.size,
            PrepareHint::Reuse,
        )
    }
}

impl<'a, BE: Backend + 'a, Rg: Ring> CnvPVecRToBackendMut<BE, Rg> for CnvPVecRSlot<'a, BE, Rg> {
    fn to_backend_mut(&mut self) -> CnvPVecRBackendMut<'_, BE, Rg> {
        let bytes = self.bytes();
        CnvPVecR::from_data(
            BE::region_mut_ref(&mut self.buf, 0, bytes),
            self.n,
            self.cols,
            self.size,
            PrepareHint::Reuse,
        )
    }
}

/// A right operand prepared into scratch.
pub(crate) type CKKSRightOperandPreparedSlot<'a, BE, Rg> = CKKSRightOperandPrepared<BE, Rg, CnvPVecRSlot<'a, BE, Rg>>;

impl<'a, BE: Backend + 'a, Rg: Ring> CKKSRightOperandPrepared<BE, Rg, CnvPVecRSlot<'a, BE, Rg>> {
    /// An empty right operand over `buf`, which holds the widest source it is prepared from under
    /// [`PrepareHint::Reuse`].
    pub(crate) fn slot(buf: BE::BufMut<'a>) -> Self {
        Self {
            prep: CnvPVecRSlot {
                buf,
                n: 0,
                cols: 0,
                size: 0,
                _ring: PhantomData,
            },
            size: 0,
            layout: GLWELayout {
                n: 0_usize.into(),
                base2k: 0_usize.into(),
                k: 0_usize.into(),
                rank: 0_usize.into(),
            },
            meta: None,
            _backend: PhantomData,
        }
    }

    /// Shapes the operand for a preparation from `a`, as one allocated from its infos.
    pub(crate) fn reshape<A: GLWEInfos>(&mut self, a: &A) {
        let (n, cols, size) = prepared_shape::<BE>(a);
        assert!(
            BE::cnv_pvec_right_bytes_of(n, cols, size, PrepareHint::Reuse) <= BE::len_bytes_mut(&self.prep.buf),
            "the source is wider than the prepared slot"
        );
        (self.prep.n, self.prep.cols, self.prep.size) = (n, cols, size);
        self.size = size;
        self.layout = a.glwe_layout();
    }
}

/// Carving of prepared right operands out of a [`ScratchArena`].
pub(crate) trait ScratchArenaTakeCKKSRightOperandPrepared<'a, BE: Backend + 'a>: Sized {
    /// `count` empty right operands, each holding a source of the layout of `infos` or narrower under
    /// [`PrepareHint::Reuse`], [`CKKSRightOperandPreparedFactory::ckks_right_operand_prepared_bytes_of_from_infos`](crate::api::CKKSRightOperandPreparedFactory::ckks_right_operand_prepared_bytes_of_from_infos)
    /// bytes each, beside the remaining arena.
    fn take_ckks_right_operand_prepared_slice_scratch<A: GLWEInfos, Rg: Ring>(
        self,
        count: usize,
        infos: &A,
    ) -> (Vec<CKKSRightOperandPreparedSlot<'a, BE, Rg>>, Self);
}

impl<'a, BE: Backend + 'a> ScratchArenaTakeCKKSRightOperandPrepared<'a, BE> for ScratchArena<'a, BE> {
    fn take_ckks_right_operand_prepared_slice_scratch<A: GLWEInfos, Rg: Ring>(
        self,
        count: usize,
        infos: &A,
    ) -> (Vec<CKKSRightOperandPreparedSlot<'a, BE, Rg>>, Self) {
        let (n, cols, size) = prepared_shape::<BE>(infos);
        let bytes = BE::cnv_pvec_right_bytes_of(n, cols, size, PrepareHint::Reuse);
        let mut slots = Vec::with_capacity(count);
        let mut arena = self;
        for _ in 0..count {
            let (buf, rest) = arena.take_region(bytes);
            slots.push(CKKSRightOperandPrepared::slot(buf));
            arena = rest;
        }
        (slots, arena)
    }
}

// The core products read a prepared operand where it is, through its convolution operand.
impl<BE: Backend, Rg: Ring> CnvPVecLToBackendRef<BE, Rg> for CKKSLeftOperandPrepared<BE, Rg> {
    fn to_backend_ref(&self) -> CnvPVecLBackendRef<'_, BE, Rg> {
        self.prep.to_backend_ref()
    }
}

impl<BE: Backend, Rg: Ring, P: CnvPVecRToBackendRef<BE, Rg>> CnvPVecRToBackendRef<BE, Rg>
    for CKKSRightOperandPrepared<BE, Rg, P>
{
    fn to_backend_ref(&self) -> CnvPVecRBackendRef<'_, BE, Rg> {
        self.prep.to_backend_ref()
    }
}

// The infos of both prepared operands report the source ciphertext, so they are
// `CKKSCtBounds`; `max_size` is the prepared limb count.
macro_rules! impl_prepared_infos {
    ($name:ident $(, $p:ident)?) => {
        impl<BE: Backend, Rg: Ring $(, $p)?> LWEInfos for $name<BE, Rg $(, $p)?> {
            fn n(&self) -> Degree {
                self.layout.n
            }

            fn base2k(&self) -> Base2K {
                self.layout.base2k
            }

            fn max_size(&self) -> usize {
                self.size
            }

            fn k(&self) -> TorusPrecision {
                self.layout.k
            }
        }

        impl<BE: Backend, Rg: Ring $(, $p)?> GLWEInfos for $name<BE, Rg $(, $p)?> {
            fn rank(&self) -> Rank {
                self.layout.rank
            }
        }

        impl<BE: Backend, Rg: Ring $(, $p)?> GLWEPlaintextInfos for $name<BE, Rg $(, $p)?> {
            fn plaintext_meta(&self) -> Option<GLWEPlaintextMeta> {
                self.meta
            }
        }

        impl<BE: Backend, Rg: Ring $(, $p)?> CKKSInfos for $name<BE, Rg $(, $p)?> {}
    };
}

impl_prepared_infos!(CKKSLeftOperandPrepared);
impl_prepared_infos!(CKKSRightOperandPrepared, P);

impl<BE: Backend, Rg: Ring, P> IntPolyInfos for CKKSRightOperandPrepared<BE, Rg, P> {
    /// Its whole stored width, as a plaintext's: every prepared limb enters a product.
    fn encoded_k(&self) -> TorusPrecision {
        self.max_k()
    }
}
