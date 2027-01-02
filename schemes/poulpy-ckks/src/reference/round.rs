use crate::CKKSResult as Result;
use poulpy_core::{
    GLWENormalize,
    gadget::precision_limbs,
    layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, LWEInfos},
};
use poulpy_hal::{
    api::{ModuleN, ScratchArenaTakeVecZnx, VecZnxAdd, VecZnxNormalize, VecZnxNormalizeTmpBytes},
    layouts::{
        Backend, Module, Ring, ScratchArena, Standard, VecZnxBackendMut, VecZnxBackendRef, VecZnxToBackendMut, VecZnxToBackendRef,
    },
};

use crate::oep::CKKSShapedRoundingImpl;
use crate::{CKKSInfos, Scale, SetCKKSInfos, SlotLayout, error::CKKSCompositionError, shaping::ShapingProfile};

/// Reference of the [`CKKSRoundImpl`](crate::oep::CKKSRoundImpl) family,
/// selected by [`impl_ckks_round_reference_full!`](crate::impl_ckks_round_reference_full).
pub trait CKKSRoundReference<BE: Backend, Rg: Ring = Standard>: ModuleN {
    /// Scratch of [`Self::ckks_round_reference`].
    fn ckks_round_tmp_bytes_reference<R, A>(&self, res: &R, a: &A) -> usize
    where
        BE: CKKSShapedRoundingImpl<Rg>,
        Self: GLWENormalize<BE, Rg> + VecZnxNormalizeTmpBytes,
        R: GLWEInfos,
        A: GLWEInfos;

    /// [`CKKSRoundOps::ckks_round`](crate::api::CKKSRoundOps::ckks_round): rounds through the backend
    /// normalization and, for a replicated layout, the selected shaped rounding
    /// [`CKKSShapedRoundingImpl::ckks_shaped_round`].
    fn ckks_round_reference<R, A>(&self, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        BE: CKKSShapedRoundingImpl<Rg>,
        Self: GLWENormalize<BE, Rg> + VecZnxNormalize<BE, Rg> + VecZnxNormalizeTmpBytes + VecZnxAdd<BE, Rg>,
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos + CKKSInfos + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos + CKKSInfos;
}

impl<BE: Backend, Rg: Ring> CKKSRoundReference<BE, Rg> for Module<BE> {
    fn ckks_round_tmp_bytes_reference<R, A>(&self, _res: &R, a: &A) -> usize
    where
        BE: CKKSShapedRoundingImpl<Rg>,
        Self: GLWENormalize<BE, Rg> + VecZnxNormalizeTmpBytes,
        R: GLWEInfos,
        A: GLWEInfos,
    {
        let cols = a.rank().as_usize() + 1;
        let shaped = BE::ckks_shaped_round_tmp_bytes(self, a.n().as_usize(), cols, a.size());
        shaped.max(self.glwe_normalize_tmp_bytes())
    }

    fn ckks_round_reference<R, A>(&self, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        BE: CKKSShapedRoundingImpl<Rg>,
        Self: GLWENormalize<BE, Rg> + VecZnxNormalize<BE, Rg> + VecZnxNormalizeTmpBytes + VecZnxAdd<BE, Rg>,
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos + CKKSInfos + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos + CKKSInfos,
    {
        let invalid = |reason: String| CKKSCompositionError::InvalidOperand {
            op: "ckks_round",
            reason,
        };
        if res.rank() != a.rank() {
            return Err(invalid("source and destination ranks differ".into()).into());
        }
        if res.n() != a.n() {
            return Err(invalid("source and destination degrees differ".into()).into());
        }
        crate::ensure_operand_degrees("ckks_round", self, [a.n()])?;
        let (src_k, dst_k) = (a.k().as_usize(), res.k().as_usize());
        if dst_k > src_k {
            return Err(invalid(format!("res.k()={dst_k} exceeds a.k()={src_k}")).into());
        }
        let drop = src_k - dst_k;
        if drop > a.log_delta() {
            return Err(invalid(format!("dropping {drop} bits exceeds log_delta={}", a.log_delta())).into());
        }
        let shaping = match a.slot_layout() {
            SlotLayout::Replicated(layout) if drop > 0 => Some(ShapingProfile::<Rg>::for_op("ckks_round", &layout)?),
            _ => None,
        };
        if let Some(profile) = &shaping
            && profile.period() > a.n().as_usize()
        {
            return Err(invalid(format!("period 2^{} exceeds the ring", profile.log_r())).into());
        }

        crate::ckks_ensure!(
            scratch.available() >= CKKSRoundReference::<BE, Rg>::ckks_round_tmp_bytes_reference(self, res, a),
            "ckks_round: insufficient scratch"
        );
        res.set_meta(a.meta());
        res.set_scale(Scale::Log(a.log_delta() - drop));
        res.set_k(dst_k.into());
        match shaping {
            None => self.glwe_normalize(res, a, scratch),
            Some(profile) => shaped_round::<BE, Rg, _, _>(self, res, a, &profile, scratch),
        }
        res.set_noise(None);
        Ok(())
    }
}

/// Shaped rounding of every column of `src` to `dst.k()`, at the depth `src` holds under it up to
/// `profile.max_pass_bits()`, from the limbs of `src` its precision covers. `dst` is flagged canonical once written.
fn shaped_round<BE, Rg, Dst, Src>(
    module: &Module<BE>,
    dst: &mut Dst,
    src: &Src,
    profile: &ShapingProfile<Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: CKKSShapedRoundingImpl<Rg>,
    Rg: Ring,
    Module<BE>: VecZnxNormalize<BE, Rg> + VecZnxAdd<BE, Rg>,
    Dst: GLWEToBackendMut<BE, Rg> + GLWEInfos + CKKSInfos,
    Src: GLWEToBackendRef<BE, Rg> + GLWEInfos + CKKSInfos,
{
    let k = dst.k().as_usize();
    let lambda = (src.k().as_usize() - k).min(profile.max_pass_bits());
    let (src_base2k, dst_base2k) = (src.base2k().as_usize(), dst.base2k().as_usize());
    let source = src.to_backend_ref();
    let live = precision_limbs::<BE, Rg>(source.data(), src.base2k(), src.k()).expect("a rounding drops bits of its source");
    BE::ckks_shaped_round(
        module,
        dst.to_backend_mut().data_mut(),
        dst_base2k,
        k,
        &live,
        src_base2k,
        profile,
        lambda,
        scratch,
    );
    dst.set_canonical(true);
}

/// Scratch of [`shaped_round_reference`], which rounds one column at a time, for a source of `size` limbs.
pub fn shaped_round_tmp_bytes_reference<BE, Rg>(module: &Module<BE>, n: usize, size: usize) -> usize
where
    BE: Backend,
    Rg: Ring,
    Module<BE>: VecZnxNormalizeTmpBytes,
{
    2 * BE::scratch_aligned(BE::vec_znx_bytes_of(n, 1, 1))
        + BE::scratch_aligned(BE::vec_znx_bytes_of(n, 1, 2))
        + 2 * BE::scratch_aligned(BE::vec_znx_bytes_of(n, 1, size))
        + module.vec_znx_normalize_tmp_bytes()
}

/// Reference of [`CKKSShapedRoundingImpl::ckks_shaped_round`], with `k = res_k`:
/// the `λ` bits under `k`, read modulo `2^λ` after rounding at
/// `k + λ`, give `h = [U^(-1)·c]_(2^λ)` and the carry
/// `κ = (c − g·h)/2^λ`; adding `κ·2^-k − c·2^-(k+λ)` leaves a value on the
/// `2^-k` grid up to the bits under `k + λ`, which the final normalization drops.
/// The correction is added to the column unnormalized, so the final normalization
/// is the only one of `a`.
#[allow(clippy::too_many_arguments)]
pub fn shaped_round_reference<BE, Rg>(
    module: &Module<BE>,
    res: &mut VecZnxBackendMut<'_, BE, Rg>,
    res_base2k: usize,
    res_k: usize,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_base2k: usize,
    profile: &ShapingProfile<Rg>,
    lambda: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: CKKSShapedRoundingImpl<Rg>,
    Rg: Ring,
    Module<BE>: VecZnxNormalize<BE, Rg> + VecZnxAdd<BE, Rg>,
{
    let n = a.n();
    // The limbs of `a` reach `res_k + lambda`, the last bit of the correction.
    let size = a.size();

    let (mut low, scratch) = scratch.borrow().take_vec_znx_scratch::<Rg>(n, 1, 1);
    let (mut h, scratch) = scratch.take_vec_znx_scratch::<Rg>(n, 1, 1);
    let (mut carry, scratch) = scratch.take_vec_znx_scratch::<Rg>(n, 1, 2);
    let (mut correction, scratch) = scratch.take_vec_znx_scratch::<Rg>(n, 1, size);
    let (mut sum, mut scratch) = scratch.take_vec_znx_scratch::<Rg>(n, 1, size);
    for col in 0..a.cols() {
        module.vec_znx_normalize(
            1,
            &mut low.to_backend_mut(),
            lambda,
            lambda,
            res_k as i64,
            0,
            a,
            a_base2k,
            col,
            &mut scratch.borrow(),
        );
        <BE as CKKSShapedRoundingImpl<Rg>>::ckks_shaped_round_correction(
            module,
            &mut carry.to_backend_mut(),
            &mut h.to_backend_mut(),
            &low.to_backend_ref(),
            profile,
            lambda,
        );
        // `κ·2^-λ − c·2^-2λ` at radix `λ`, scaled to `κ·2^-k − c·2^-(k+λ)`.
        module.vec_znx_normalize(
            1,
            &mut correction.to_backend_mut(),
            a_base2k,
            size * a_base2k,
            lambda as i64 - res_k as i64,
            0,
            &carry.to_backend_ref(),
            lambda,
            0,
            &mut scratch.borrow(),
        );
        module.vec_znx_add(1, &mut sum.to_backend_mut(), 0, a, col, &correction.to_backend_ref(), 0);
        module.vec_znx_normalize(
            1,
            res,
            res_base2k,
            res_k,
            0,
            col,
            &sum.to_backend_ref(),
            a_base2k,
            0,
            &mut scratch.borrow(),
        );
    }
}
