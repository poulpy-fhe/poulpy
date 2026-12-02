//! The GBFV ciphertext prepared as the left operand of ciphertext multiplications.

use std::{fmt, sync::Arc};

use poulpy_core::layouts::{Base2K, Degree, GLWEInfos, GLWELayout, LWEInfos, Rank, TorusPrecision};
use poulpy_hal::{
    api::CnvPVecAlloc,
    layouts::{
        Backend, CnvPVecL, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecLOwned, CnvPVecLToBackendMut, CnvPVecLToBackendRef,
        PrepareHint, ScratchArena,
    },
};

use super::{GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextModulusPreparedInfos, sealed};

/// A GBFV ciphertext `b` prepared once as the left operand of ciphertext multiplications.
///
/// It holds `t b 2^-t_k`, the ciphertext times the plaintext modulus `t` that every product
/// with it needs, scaled down by the width `t_k` of `t` so it does not wrap, at the precision
/// `k + t_k`, prepared as a left convolution operand under [`PrepareHint::Reuse`]. A
/// multiplication by it transforms only its other operand and takes one product, with no
/// product by `t`. It records `t`, and its infos report the ciphertext it was prepared from.
///
/// Allocated by
/// [`gbfv_left_operand_prepared_alloc_from_infos`](crate::api::GBFVLeftOperandPreparedFactory::gbfv_left_operand_prepared_alloc_from_infos)
/// without a ciphertext, and filled on the backend by
/// [`gbfv_left_operand_prepare`](crate::api::GBFVLeftOperandPreparedFactory::gbfv_left_operand_prepare).
/// [`GBFVLeftOperandPreparedViewMut`] is the same operand carved from an arena.
pub struct GBFVLeftOperandPrepared<BE: Backend> {
    ptxt_mod: Option<Arc<GBFVPlaintextModulus>>,
    prep: CnvPVecLOwned<BE>,
    layout: GLWELayout,
    t_k: TorusPrecision,
}

/// A [`GBFVLeftOperandPrepared`] carved from a [`ScratchArena`], for an operand prepared and
/// multiplied by within one call. The carve also holds the operand of a narrower ciphertext.
pub struct GBFVLeftOperandPreparedViewMut<'a, BE: Backend> {
    ptxt_mod: Option<Arc<GBFVPlaintextModulus>>,
    prep: CnvPVecLSlot<'a, BE>,
    layout: GLWELayout,
    t_k: TorusPrecision,
}

/// The convolution storage of a carved left operand: a region of the arena, viewed at the shape of
/// the operand it holds, so one carve serves every operand it is wide enough for.
struct CnvPVecLSlot<'a, BE: Backend + 'a> {
    buf: BE::BufMut<'a>,
    n: usize,
    cols: usize,
    size: usize,
}

impl<'a, BE: Backend + 'a> CnvPVecLSlot<'a, BE> {
    fn bytes(&self) -> usize {
        BE::cnv_pvec_left_bytes_of(self.n, self.cols, self.size, PrepareHint::Reuse)
    }

    /// Views the slot as an operand of degree `n`, `cols` columns and `size` limbs.
    ///
    /// # Panics
    ///
    /// When that operand is wider than the region.
    fn reshape(&mut self, n: usize, cols: usize, size: usize) {
        assert!(
            BE::cnv_pvec_left_bytes_of(n, cols, size, PrepareHint::Reuse) <= BE::len_bytes_mut(&self.buf),
            "gbfv left operand: the ciphertext is wider than the carve"
        );
        (self.n, self.cols, self.size) = (n, cols, size);
    }

    fn to_backend_ref(&self) -> CnvPVecLBackendRef<'_, BE> {
        CnvPVecL::from_data(
            BE::region_ref_mut(&self.buf, 0, self.bytes()),
            self.n,
            self.cols,
            self.size,
            PrepareHint::Reuse,
        )
    }

    fn to_backend_mut(&mut self) -> CnvPVecLBackendMut<'_, BE> {
        let bytes: usize = self.bytes();
        CnvPVecL::from_data(
            BE::region_mut_ref(&mut self.buf, 0, bytes),
            self.n,
            self.cols,
            self.size,
            PrepareHint::Reuse,
        )
    }
}

impl<'a, BE: Backend + 'a> GBFVLeftOperandPreparedViewMut<'a, BE> {
    /// Views the carve as the left operand of a ciphertext of the layout of `ct_infos`, holding
    /// none yet.
    ///
    /// # Panics
    ///
    /// When that layout is wider than the one the carve was taken for.
    pub(crate) fn reshape<C: GLWEInfos>(&mut self, ct_infos: &C) {
        self.layout = ct_infos.glwe_layout();
        self.ptxt_mod = None;
        let size: usize = self.scaled_size();
        self.prep
            .reshape(self.layout.n.as_usize(), self.layout.rank.as_usize() + 1, size);
    }
}

/// The layout of a prepared left operand: the ciphertext it is prepared from, which its
/// [`GLWEInfos`] report, and the width `t_k` of the plaintext modulus it is scaled by.
pub trait GBFVLeftOperandPreparedInfos: GLWEInfos {
    /// The width `t_k` of `t` the ciphertext is scaled by.
    fn t_k(&self) -> TorusPrecision;

    /// The layout of the scaled ciphertext it holds, `t b 2^-t_k`, at the precision `k + t_k`.
    ///
    /// # Panics
    ///
    /// When the precision overflows `u32`.
    fn scaled_layout(&self) -> GLWELayout {
        GLWELayout {
            k: TorusPrecision(
                self.k()
                    .as_u32()
                    .checked_add(self.t_k().as_u32())
                    .expect("gbfv left operand: precision overflows u32"),
            ),
            ..self.glwe_layout()
        }
    }

    /// The precision `k + t_k` of the scaled ciphertext.
    fn scaled_k(&self) -> TorusPrecision {
        self.scaled_layout().k
    }

    /// The limbs of the prepared operand: `ceil((k + t_k) / base2k)`.
    fn scaled_size(&self) -> usize {
        self.scaled_layout().size()
    }
}

/// A prepared left operand read on the backend: its layout, the plaintext modulus it records
/// and its convolution operand. Implemented for every type with these bounds.
pub trait GBFVLeftOperandPreparedToBackendRef<BE: Backend>:
    GBFVLeftOperandPreparedInfos + GBFVInfos + CnvPVecLToBackendRef<BE>
{
}

impl<BE: Backend, T> GBFVLeftOperandPreparedToBackendRef<BE> for T where
    T: GBFVLeftOperandPreparedInfos + GBFVInfos + CnvPVecLToBackendRef<BE>
{
}

/// A prepared left operand written on the backend, which records the plaintext modulus of its
/// preparation: [`GBFVLeftOperandPrepared`] and [`GBFVLeftOperandPreparedViewMut`].
pub trait GBFVLeftOperandPreparedToBackendMut<BE: Backend>:
    GBFVLeftOperandPreparedToBackendRef<BE> + CnvPVecLToBackendMut<BE> + sealed::RecordPtxtMod
{
}

impl<BE: Backend, T> GBFVLeftOperandPreparedToBackendMut<BE> for T where
    T: GBFVLeftOperandPreparedToBackendRef<BE> + CnvPVecLToBackendMut<BE> + sealed::RecordPtxtMod
{
}

impl<BE: Backend> GBFVLeftOperandPrepared<BE> {
    /// The left operand of a ciphertext of the layout of `ct_infos`, for a plaintext modulus `t`
    /// of the width of `ptxt_mod_infos`, holding none yet.
    pub(crate) fn alloc_from_infos<M, C, P>(module: &M, ct_infos: &C, ptxt_mod_infos: &P) -> Self
    where
        M: CnvPVecAlloc<BE> + ?Sized,
        C: GLWEInfos,
        P: GBFVPlaintextModulusPreparedInfos,
    {
        let layout: GLWELayout = ct_infos.glwe_layout();
        Self {
            ptxt_mod: None,
            prep: module.cnv_pvec_left_alloc(
                layout.n.as_usize(),
                layout.rank.as_usize() + 1,
                ptxt_mod_infos.scaled_by_t_layout(&layout).size(),
                PrepareHint::Reuse,
            ),
            layout,
            t_k: ptxt_mod_infos.t_k(),
        }
    }

    /// The prepared convolution operand, `rank + 1` columns on the limbs of
    /// [`GBFVLeftOperandPreparedInfos::scaled_k`].
    pub fn cnv(&self) -> &CnvPVecLOwned<BE> {
        &self.prep
    }
}

/// Carves [`GBFVLeftOperandPreparedViewMut`] workspaces from a [`ScratchArena`].
pub trait ScratchArenaTakeGBFVLeftOperandPrepared<'a, BE: Backend>: Sized {
    /// Carves the left operand of a ciphertext of the layout of `ct_infos` for a plaintext
    /// modulus `t` of the width of `ptxt_mod_infos`, sized as
    /// [`gbfv_left_operand_prepared_bytes_of_from_infos`](crate::api::GBFVLeftOperandPreparedFactory::gbfv_left_operand_prepared_bytes_of_from_infos),
    /// holding none yet.
    fn take_gbfv_left_operand_prepared_scratch<C, P>(
        self,
        ct_infos: &C,
        ptxt_mod_infos: &P,
    ) -> (GBFVLeftOperandPreparedViewMut<'a, BE>, Self)
    where
        BE: 'a,
        C: GLWEInfos,
        P: GBFVPlaintextModulusPreparedInfos;
}

impl<'a, BE: Backend + 'a> ScratchArenaTakeGBFVLeftOperandPrepared<'a, BE> for ScratchArena<'a, BE> {
    fn take_gbfv_left_operand_prepared_scratch<C, P>(
        self,
        ct_infos: &C,
        ptxt_mod_infos: &P,
    ) -> (GBFVLeftOperandPreparedViewMut<'a, BE>, Self)
    where
        C: GLWEInfos,
        P: GBFVPlaintextModulusPreparedInfos,
    {
        let layout: GLWELayout = ct_infos.glwe_layout();
        let (n, cols, size): (usize, usize, usize) = (
            layout.n.as_usize(),
            layout.rank.as_usize() + 1,
            ptxt_mod_infos.scaled_by_t_layout(&layout).size(),
        );
        let (buf, scratch) = self.take_region(BE::cnv_pvec_left_bytes_of(n, cols, size, PrepareHint::Reuse));
        (
            GBFVLeftOperandPreparedViewMut {
                ptxt_mod: None,
                prep: CnvPVecLSlot { buf, n, cols, size },
                layout,
                t_k: ptxt_mod_infos.t_k(),
            },
            scratch,
        )
    }
}

macro_rules! impl_left_operand_infos {
    ($($ty:ident$(<$lt:lifetime>)?),+) => {$(
        impl<$($lt,)? BE: Backend> GBFVInfos for $ty<$($lt,)? BE> {
            /// The plaintext modulus the ciphertext encrypts under, once prepared.
            fn ptxt_mod(&self) -> Option<&Arc<GBFVPlaintextModulus>> {
                self.ptxt_mod.as_ref()
            }
        }

        impl<$($lt,)? BE: Backend> sealed::RecordPtxtMod for $ty<$($lt,)? BE> {
            fn record_ptxt_mod(&mut self, ptxt_mod: Arc<GBFVPlaintextModulus>) {
                self.ptxt_mod = Some(ptxt_mod);
            }
        }

        // The infos report the ciphertext the operand is prepared from.
        impl<$($lt,)? BE: Backend> LWEInfos for $ty<$($lt,)? BE> {
            fn n(&self) -> Degree {
                self.layout.n
            }

            fn base2k(&self) -> Base2K {
                self.layout.base2k
            }

            fn max_size(&self) -> usize {
                self.layout.size()
            }

            fn k(&self) -> TorusPrecision {
                self.layout.k
            }
        }

        impl<$($lt,)? BE: Backend> GLWEInfos for $ty<$($lt,)? BE> {
            fn rank(&self) -> Rank {
                self.layout.rank
            }
        }

        impl<$($lt,)? BE: Backend> GBFVLeftOperandPreparedInfos for $ty<$($lt,)? BE> {
            fn t_k(&self) -> TorusPrecision {
                self.t_k
            }
        }

        // The core products read the prepared ciphertext where it is, through its convolution operand.
        impl<$($lt,)? BE: Backend> CnvPVecLToBackendRef<BE> for $ty<$($lt,)? BE> {
            fn to_backend_ref(&self) -> CnvPVecLBackendRef<'_, BE> {
                self.prep.to_backend_ref()
            }
        }

        impl<$($lt,)? BE: Backend> CnvPVecLToBackendMut<BE> for $ty<$($lt,)? BE> {
            fn to_backend_mut(&mut self) -> CnvPVecLBackendMut<'_, BE> {
                self.prep.to_backend_mut()
            }
        }

        // The layout and whether it is prepared; the prepared operand is opaque.
        impl<$($lt,)? BE: Backend> fmt::Debug for $ty<$($lt,)? BE> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($ty))
                    .field("layout", &self.layout)
                    .field("t_k", &self.t_k.as_usize())
                    .field("prepared", &self.ptxt_mod.is_some())
                    .finish()
            }
        }
    )+};
}

impl_left_operand_infos!(GBFVLeftOperandPrepared, GBFVLeftOperandPreparedViewMut<'a>);
