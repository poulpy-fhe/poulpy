//! Transform preparation reference implementations.
//!
//! Implements docs/guides/linear_transformation.md: diagonals are encoded by the scheme-aware
//! caller (CKKS), then turned into right convolution operands (`CnvPVecR`).
//! The resident transform is allocated up-front as a
//! `LinearTransformation<PreparedDiagonal<…>>` via
//! [`LinearTransformation::alloc_prepared`] from a [`LinearTransformationLayout`]
//! and a plaintext-shape proxy; this module's `_into` function only fills the
//! pre-allocated `CnvPVecR` slots, performing zero `CnvPVecR` allocations.
//! Backends forward to them from their [`crate::oep::GLWELinearTransformationImpl`]
//! impl.

use poulpy_hal::layouts::CnvPVecRToBackendMut;
use poulpy_hal::{
    api::{CnvOps, CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Backend, PrepareHint, Ring, ScratchArena},
};

use crate::layouts::{
    GLWEInfos, GLWEToBackendRef, LWEInfos, LinearTransformation, LinearTransformationDiagonal, LinearTransformationGiantStep,
    LinearTransformationLayout, LinearTransformationPlan, galois_is_identity, prepared::PreparedDiagonal,
};

impl<BE: Backend, Rg: Ring> LinearTransformation<PreparedDiagonal<BE::OwnedBuf, BE, Rg>> {
    /// Pre-allocates a resident (prepared) linear transformation sized for the
    /// given BSGS `layout` and plaintext shape `pt_infos`.
    ///
    /// Convenience for the layout-driven flow: builds the BSGS index via
    /// `layout.index()` and forwards to [`Self::alloc_prepared_from_index`].
    pub fn alloc_prepared<M, P>(module: &M, layout: &LinearTransformationLayout, pt_infos: &P) -> Self
    where
        M: CnvPVecAlloc<BE>,
        P: GLWEInfos,
    {
        Self::alloc_prepared_from_index(module, &layout.index(), pt_infos)
    }

    /// Pre-allocates a resident transform sized for an explicit BSGS `index`.
    ///
    /// Each slot takes the diagonal's degree, at least `MIN_DEGREE`, `base2k`, `k` and `rank + 1` columns, so a degree-`n`
    /// diagonal gets a degree-`n` slot and a ciphertext diagonal a slot of its columns; the convolution buffers are
    /// zeroed and populated by `glwe_linear_transformation_rhs_prepare`. The
    /// per-diagonal `log_scale` and real-slot claim are left at `0` and `false`
    /// for the scheme layer to set.
    pub fn alloc_prepared_from_index<M, P>(module: &M, index: &LinearTransformationPlan, pt_infos: &P) -> Self
    where
        M: CnvPVecAlloc<BE>,
        P: GLWEInfos,
    {
        let cols = pt_infos.rank().as_usize() + 1;
        let pt_size = pt_infos.size();
        let pt_n = pt_infos.n().as_usize().max(BE::MIN_DEGREE);
        let base2k = pt_infos.base2k();
        let k = pt_infos.k();

        let mut giant_steps = Vec::with_capacity(index.giant_galois.len());
        for (g, &galois) in index.giant_galois.iter().enumerate() {
            let babies = &index.index[g];
            let mut diagonals = Vec::with_capacity(babies.len());
            for &baby_galois in babies {
                diagonals.push(LinearTransformationDiagonal {
                    baby_galois,
                    plaintext: PreparedDiagonal {
                        cnv: module.cnv_pvec_right_alloc(pt_n, cols, pt_size, PrepareHint::Reuse),
                        base2k,
                        k,
                        plaintext_meta: Default::default(),
                    },
                });
            }
            giant_steps.push(LinearTransformationGiantStep { galois, diagonals });
        }

        LinearTransformation {
            baby_galois: index.baby_galois.clone(),
            rotations: index.rotations,
            giant_steps,
        }
    }

    /// The bytes [`Self::alloc_prepared_from_index`] allocates for `index` and diagonals of the layout of `pt_infos`.
    ///
    /// # Panics
    ///
    /// When the count overflows `usize`.
    pub fn bytes_of_prepared_from_index<M, P>(module: &M, index: &LinearTransformationPlan, pt_infos: &P) -> usize
    where
        M: CnvPVecBytesOf + ?Sized,
        P: GLWEInfos,
    {
        let diagonal: usize = module.cnv_pvec_right_bytes_of(
            pt_infos.n().as_usize().max(BE::MIN_DEGREE),
            pt_infos.rank().as_usize() + 1,
            pt_infos.size(),
            PrepareHint::Reuse,
        );
        index
            .index
            .iter()
            .map(Vec::len)
            .sum::<usize>()
            .checked_mul(diagonal)
            .expect("bytes_of_prepared_from_index: the byte count overflows usize")
    }

    /// Sets the scheme's claim on every diagonal; called by the scheme layer during the populate step.
    pub fn set_plaintext_meta(&mut self, meta: crate::layouts::GLWEPlaintextMeta) {
        for gs in &mut self.giant_steps {
            for d in &mut gs.diagonals {
                d.plaintext.set_plaintext_meta(meta);
            }
        }
    }

    /// The scheme's claim, shared by every diagonal.
    pub fn plaintext_meta(&self) -> crate::layouts::GLWEPlaintextMeta {
        self.first_diagonal_plaintext()
            .expect("prepared linear transformation has no diagonals")
            .plaintext_meta()
    }
}

/// Reference impl: scratch bytes for `glwe_linear_transformation_rhs_prepare`.
///
/// Sized at the module degree, an upper bound for a diagonal of any degree, which
/// is prepared at its own degree; a ciphertext diagonal may need a normalized copy.
pub fn glwe_linear_transformation_rhs_prepare_tmp_bytes_reference<BE, M, P, Rg: Ring>(module: &M, pt_infos: &P) -> usize
where
    BE: Backend,
    M: CnvOps<BE, Rg> + crate::api::GLWENormalize<BE, Rg> + crate::api::GLWEBytesOf<BE>,
    P: GLWEInfos,
{
    if pt_infos.rank().as_usize() > 0 {
        return crate::glwe_right_operand_prepare_tmp_bytes(module, pt_infos.size(), pt_infos);
    }
    module.cnv_pvec_right_prepare_tmp_bytes(pt_infos.size(), pt_infos.size())
}

/// Reference impl: encodes every diagonal of `lt` into the matching
/// pre-allocated `CnvPVecR` slot in `prepared`, the right preparation embedding a plaintext diagonal below
/// `MIN_DEGREE` at that degree.
///
/// `prepared` must have been sized via
/// [`LinearTransformation::alloc_prepared`](LinearTransformation::alloc_prepared)
/// for the same BSGS schedule (giant rotations and baby rotations) that `lt`
/// follows.
pub fn glwe_linear_transformation_rhs_prepare_reference<BE, M, P, Rg: Ring>(
    module: &M,
    prepared: &mut LinearTransformation<PreparedDiagonal<BE::OwnedBuf, BE, Rg>>,
    lt: &LinearTransformation<P>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: CnvPVecAlloc<BE> + CnvOps<BE, Rg> + crate::api::GLWENormalize<BE, Rg>,
    P: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    assert!(
        lt.baby_galois.first().is_none_or(|&galois| galois_is_identity(galois)),
        "baby_galois must start with the identity"
    );
    // Every diagonal and its slot are checked before the first is prepared.
    for gs in &lt.giant_steps {
        for d in &gs.diagonals {
            assert_diagonal_slot(prepared, gs.galois, d.baby_galois, &d.plaintext);
        }
    }
    for gs in &lt.giant_steps {
        for d in &gs.diagonals {
            prepare_diagonal_slot(module, prepared, gs.galois, d.baby_galois, &d.plaintext, scratch);
        }
    }
}

/// Reference impl: encodes the diagonal `pt` of the giant step `giant` and the baby step `baby` into its
/// pre-allocated `CnvPVecR` slot in `prepared`, as [`glwe_linear_transformation_rhs_prepare_reference`] encodes each
/// diagonal of a transformation.
pub fn glwe_linear_transformation_rhs_prepare_diagonal_reference<BE, M, P, Rg: Ring>(
    module: &M,
    prepared: &mut LinearTransformation<PreparedDiagonal<BE::OwnedBuf, BE, Rg>>,
    giant: i64,
    baby: i64,
    pt: &P,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: CnvPVecAlloc<BE> + CnvOps<BE, Rg> + crate::api::GLWENormalize<BE, Rg>,
    P: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    assert_diagonal_slot(prepared, giant, baby, pt);
    prepare_diagonal_slot(module, prepared, giant, baby, pt, scratch);
}

/// Refuses a diagonal `plaintext` of the giant step `giant` and the baby step `baby` of another `base2k`, `k`,
/// degree or rank than the cache `prepared`, a plaintext diagonal whose allocation is not its effective width, or one
/// `prepared` has no slot for.
fn assert_diagonal_slot<BE, P, Rg: Ring>(
    prepared: &LinearTransformation<PreparedDiagonal<BE::OwnedBuf, BE, Rg>>,
    giant: i64,
    baby: i64,
    plaintext: &P,
) where
    BE: Backend,
    P: GLWEInfos,
{
    let first = prepared
        .first_diagonal_plaintext()
        .expect("prepared linear transformation has no diagonals");
    let (pt_base2k, pt_k) = (first.base2k(), first.k());
    assert_eq!(
        plaintext.base2k(),
        pt_base2k,
        "linear transformation diagonal base2k does not match prepared cache"
    );
    assert_eq!(
        plaintext.k(),
        pt_k,
        "linear transformation diagonal k does not match prepared cache"
    );
    // The diagonal is an integer poly encoded across its full physical width (`max_k`), so it is consumed at `max_k`,
    // not the (possibly smaller) effective `k`, otherwise the low limb's data is truncated. A ciphertext diagonal is
    // read at its width, whatever its allocation.
    if plaintext.rank().as_usize() == 0 {
        assert_eq!(
            pt_k.as_usize().div_ceil(pt_base2k.as_usize()),
            plaintext.max_size(),
            "linear transformation plaintext size does not match its effective precision"
        );
    }
    // Only a plaintext diagonal is embedded at the floor; a ciphertext diagonal is prepared at its degree.
    let prepared_n = match plaintext.rank().as_usize() {
        0 => plaintext.n().as_usize().max(BE::MIN_DEGREE),
        _ => plaintext.n().as_usize(),
    };
    assert_eq!(
        prepared_n,
        first.n().as_usize(),
        "linear transformation diagonal degree does not match prepared cache"
    );
    assert_eq!(
        plaintext.rank().as_usize() + 1,
        first.cnv().cols(),
        "linear transformation diagonal rank does not match prepared cache"
    );
    assert!(
        prepared
            .giant_steps
            .iter()
            .find(|p| p.galois == giant)
            .is_some_and(|p| p.diagonals.iter().any(|p| p.baby_galois == baby)),
        "prepared cache has no diagonal slot for a diagonal of the transformation"
    );
}

/// Prepares the diagonal `plaintext`, checked by [`assert_diagonal_slot`], into the slot of the giant step `giant` and
/// the baby step `baby` of `prepared`.
fn prepare_diagonal_slot<BE, M, P, Rg: Ring>(
    module: &M,
    prepared: &mut LinearTransformation<PreparedDiagonal<BE::OwnedBuf, BE, Rg>>,
    giant: i64,
    baby: i64,
    plaintext: &P,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: CnvPVecAlloc<BE> + CnvOps<BE, Rg> + crate::api::GLWENormalize<BE, Rg>,
    P: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    let slot = prepared
        .giant_steps
        .iter_mut()
        .find(|p| p.galois == giant)
        .and_then(|p| p.diagonals.iter_mut().find(|p| p.baby_galois == baby))
        .expect("checked by assert_diagonal_slot");
    // A ciphertext diagonal is read canonical, as the products read it.
    if plaintext.rank().as_usize() > 0 {
        let pt_k = slot.plaintext.k().as_usize();
        crate::glwe_right_operand_prepare(module, slot.plaintext.cnv_mut(), plaintext, pt_k, scratch);
        return;
    }
    let plaintext_backend = plaintext.to_backend_ref();
    module.cnv_pvec_right_prepare(
        &mut slot.plaintext.cnv_mut().to_backend_mut(),
        &plaintext_backend.data,
        scratch,
    );
}
