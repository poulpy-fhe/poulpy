//! Portable algorithms expressed with HAL operations.
//! Inter-family core operations dispatch through the selected backend hooks.
use crate::api::GLWENormalize;

use crate::api::GLWEBytesOf;
use poulpy_hal::layouts::VecZnxDftBackendMut;
use poulpy_hal::{
    api::{
        ModuleN, ScratchArenaTakeVecZnx, ScratchArenaTakeVecZnxBig, ScratchArenaTakeVecZnxDft, VecZnxBigBytesOf,
        VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes, VecZnxDftApply, VecZnxDftBytesOf, VecZnxGadgetDecompose,
        VecZnxGadgetDecomposeTmpBytes, VecZnxIdftApply, VecZnxIdftApplyTmpBytes, VecZnxNormalize, VecZnxNormalizeTmpBytes,
        VmpApplyDftToDft, VmpApplyDftToDftAdd, VmpApplyDftToDftTmpBytes,
    },
    layouts::{
        Backend, Module, Ring, ScratchArena, Standard, VecZnxBackendRef, VecZnxBigToBackendRef, VecZnxDftToBackendRef,
        VecZnxToBackendRef,
    },
};

use crate::{
    ScratchArenaTakeGLWE,
    api::GLWEExternalProductDft,
    gadget::{gglwe_gadget_input_size, precision_limbs},
    layouts::{
        GGSWInfos, GGSWPreparedBackendRef, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, LWEInfos,
        gadget_product_limbs,
    },
    oep::gglwe_product_digit_output_size,
    reference::external_product::GLWEExternalProductReference,
};

/// Limbs of the external-product operand of `a_infos` against `ggsw_infos`,
/// and the scratch its digit layout takes: none for whole-limb digits,
/// otherwise every column of `a` laid out on the digit grid.
fn external_product_operand<BE, M, A, G>(module: &M, a_infos: &A, ggsw_infos: &G) -> (usize, usize)
where
    BE: Backend,
    M: ModuleN + VecZnxGadgetDecomposeTmpBytes,
    A: GLWEInfos,
    G: GGSWInfos,
{
    let (base2k, k_digit, dnum) = (ggsw_infos.base2k(), ggsw_infos.k_digit(), ggsw_infos.dnum());
    let a_size: usize = a_infos.k().div_ceil(base2k) as usize;
    let size: usize = gglwe_gadget_input_size(base2k, k_digit, dnum, a_infos.k(), a_size);
    let bytes: usize = if ggsw_infos.digits_aligned() {
        0
    } else {
        BE::scratch_aligned(BE::vec_znx_bytes_of(module.n(), (ggsw_infos.rank() + 1).into(), size))
            + module.vec_znx_gadget_decompose_tmp_bytes()
    };
    (size, bytes)
}

/// Compatibility export for the public layout calculation.
pub use crate::layouts::glwe_external_product_output_size;

/// The digit loop over the first `a_size` limbs of every column of `a`: the
/// limbs the precision of the operand covers, as the scratch query counts
/// them, and not the allocated width of its buffer.
fn glwe_external_product_dft_fill<BE, M, Rg: Ring>(
    module: &M,
    res_dft: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    a_size: usize,
    ggsw: &GGSWPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEBytesOf<BE>
        + ModuleN
        + VecZnxDftBytesOf
        + VmpApplyDftToDftTmpBytes
        + VecZnxNormalizeTmpBytes
        + VecZnxDftApply<BE, Rg>
        + VmpApplyDftToDft<BE, Rg>
        + VmpApplyDftToDftAdd<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes,
{
    const {
        assert!(
            BE::DFT_LIMBS_CONTIGUOUS,
            "the reference external product requires contiguous DFT limbs; override GLWEExternalProductImpl::glwe_external_product_dft for other layouts"
        );
    }
    let cols: usize = (ggsw.rank() + 1).into();
    let dsize: usize = ggsw.dsize().into();
    let product_terms = ggsw
        .n()
        .as_usize()
        .saturating_mul(ggsw.dnum().as_usize())
        .saturating_mul(dsize)
        .saturating_mul(cols);
    let product_limbs = gadget_product_limbs(ggsw.base2k(), product_terms);
    // Same shape as `gglwe_product_dft_reference`, and the same two
    // constraints hold; see the comment there for why. In short:
    // `di == 0` is the overwriting pass and must run at the **full**
    // width so no limb of `res_dft` keeps stale scratch, and it must be
    // `di == 0` because `vmp_apply_dft_to_dft` covers its destination
    // fully only at `limb_offset == 0`. The accumulating passes may keep
    // the narrow view. The spill width includes both the elementary
    // two-limb product and the accumulation growth for this shape.
    //
    // The one difference from the keyswitch: there the operand arrives
    // already in DFT and each digit is sliced out with
    // `vec_znx_dft_copy`, here it arrives in coefficients and the stride
    // is folded into `vec_znx_dft_apply`, so no full-width DFT of `a` is
    // ever materialized.
    for di in 0..dsize {
        let (mut a_dft, mut scratch_1) = scratch.borrow().take_vec_znx_dft_scratch(a.n(), cols, (a_size + di) / dsize);

        for j in 0..cols {
            module.vec_znx_dft_apply(dsize, dsize - 1 - di, &mut a_dft, j, a, j);
        }

        if di == 0 {
            module.vmp_apply_dft_to_dft(res_dft, &a_dft.to_backend_ref(), &ggsw.data, 0, &mut scratch_1.borrow());
        } else {
            let res_compute_size = gglwe_product_digit_output_size(res_dft.size(), ggsw.size(), dsize, di, product_limbs);
            let mut res_view = res_dft.with_size_mut(res_compute_size);
            module.vmp_apply_dft_to_dft_add(
                &mut res_view,
                &a_dft.to_backend_ref(),
                &ggsw.data,
                di,
                &mut scratch_1.borrow(),
            );
        }
    }
}

/// Callable contiguous-limb DFT external-product algorithm and its workspace query.
pub trait GLWEExternalProductDftReference<BE: Backend, Rg: Ring = Standard> {
    /// Workspace for the contiguous-limb algorithm, including input normalization.
    fn glwe_external_product_dft_tmp_bytes_reference<R, A, B>(&self, res_infos: &R, a_infos: &A, b_infos: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GGSWInfos;

    /// Fills the DFT output using the portable contiguous-limb digit loop.
    fn glwe_external_product_dft_reference<'r, A>(
        &self,
        res_dft: &mut poulpy_hal::layouts::VecZnxDftBackendMut<'r, BE, Rg>,
        a: &A,
        ggsw: &GGSWPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        A: GLWEToBackendRef<BE, Rg>;
}

impl<BE: Backend, Rg: Ring> GLWEExternalProductDftReference<BE, Rg> for Module<BE>
where
    Self: ModuleN
        + VecZnxGadgetDecompose<BE, Rg>
        + VecZnxGadgetDecomposeTmpBytes
        + VecZnxDftBytesOf
        + VmpApplyDftToDftTmpBytes
        + VecZnxNormalizeTmpBytes
        + VecZnxDftApply<BE, Rg>
        + VmpApplyDftToDft<BE, Rg>
        + VmpApplyDftToDftAdd<BE, Rg>
        + VecZnxBigBytesOf
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxNormalize<BE, Rg>
        + GLWENormalize<BE, Rg>,
{
    fn glwe_external_product_dft_tmp_bytes_reference<R, A, B>(&self, res_infos: &R, a_infos: &A, b_infos: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GGSWInfos,
    {
        let align: usize = BE::SCRATCH_ALIGN;
        let (operand_size, operand_bytes) = external_product_operand::<BE, _, _, _>(self, a_infos, b_infos);
        let in_size: usize = operand_size.div_ceil(b_infos.dsize().into());
        let output_size = glwe_external_product_output_size::<BE, _, _, _>(res_infos, a_infos, b_infos);
        let cols: usize = (b_infos.rank() + 1).into();
        let lvl_0: usize = operand_bytes + self.vec_znx_dft_bytes_of(self.n(), cols, in_size);
        let lvl_1: usize = if b_infos.dsize() > 1 {
            self.vec_znx_dft_bytes_of(self.n(), cols, output_size)
        } else {
            0
        };
        let lvl_2: usize = self.vmp_apply_dft_to_dft_tmp_bytes(output_size, in_size, in_size, cols, cols, b_infos.size());
        let lvl_3: usize =
            self.vec_znx_big_bytes_of(self.n(), cols, output_size).next_multiple_of(align) + self.vec_znx_idft_apply_tmp_bytes();
        BE::scratch_aligned(self.glwe_bytes_of_from_infos(a_infos))
            + (lvl_0.next_multiple_of(align) + lvl_1.next_multiple_of(align) + lvl_2)
                .max(lvl_3)
                .max(self.glwe_normalize_tmp_bytes())
    }

    fn glwe_external_product_dft_reference<'r, A>(
        &self,
        res_dft: &mut VecZnxDftBackendMut<'r, BE, Rg>,
        a: &A,
        ggsw: &GGSWPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        A: GLWEToBackendRef<BE, Rg>,
    {
        let (mut a_tmp, mut scratch) = scratch.borrow().take_glwe_scratch(&a.to_backend_ref());
        let a = if a.is_canonical() {
            a.to_backend_ref()
        } else {
            self.glwe_normalize(&mut a_tmp, a, &mut scratch.borrow());
            a_tmp.to_backend_ref()
        };
        if ggsw.digits_aligned() {
            glwe_external_product_dft_fill(self, res_dft, &a.data, a.size(), ggsw, &mut scratch);
            return;
        }
        // Every column of `a` is a gadget operand: lay them all out on the
        // digit grid once, and the interleaved loop reads that layout.
        let cols: usize = (ggsw.rank() + 1).into();
        let (base2k, k_digit) = (ggsw.base2k(), ggsw.k_digit());
        let size: usize = gglwe_gadget_input_size(base2k, k_digit, ggsw.dnum(), a.k(), a.size());
        let (mut digits, mut scratch_1) = scratch.borrow().take_vec_znx_scratch(a.n().as_usize(), cols, size);
        // An input of precision 0 has no digit: the loop below reads no limb.
        if let Some(a_live) = precision_limbs::<BE, Rg>(&a.data, base2k, a.k()).filter(|_| size > 0) {
            for j in 0..cols {
                self.vec_znx_gadget_decompose(
                    &mut digits,
                    j,
                    &a_live,
                    j,
                    base2k.as_usize(),
                    k_digit.as_usize(),
                    &mut scratch_1.borrow(),
                );
            }
        }
        glwe_external_product_dft_fill(self, res_dft, &digits.to_backend_ref(), size, ggsw, &mut scratch_1);
    }
}

// === Free-function defaults for GLWEExternalProductReference ===

pub fn glwe_external_product_dft_fill_tmp_bytes_reference<BE, M, A, G>(module: &M, a_infos: &A, ggsw_infos: &G) -> usize
where
    BE: Backend,
    M: ModuleN + VecZnxDftBytesOf + VmpApplyDftToDftTmpBytes + VecZnxGadgetDecomposeTmpBytes,
    A: GLWEInfos,
    G: GGSWInfos,
{
    let align: usize = BE::SCRATCH_ALIGN;
    let (operand_size, operand_bytes) = external_product_operand::<BE, _, _, _>(module, a_infos, ggsw_infos);
    let in_size: usize = operand_size.div_ceil(ggsw_infos.dsize().into());
    let ggsw_size: usize = ggsw_infos.size();
    let cols: usize = (ggsw_infos.rank() + 1).into();
    let lvl_0: usize = operand_bytes + module.vec_znx_dft_bytes_of(module.n(), cols, in_size);
    let lvl_1: usize = if ggsw_infos.dsize() > 1 {
        module.vec_znx_dft_bytes_of(module.n(), cols, ggsw_size)
    } else {
        0
    };
    let lvl_2: usize = module.vmp_apply_dft_to_dft_tmp_bytes(ggsw_size, in_size, in_size, cols, cols, ggsw_size);
    lvl_0.next_multiple_of(align) + lvl_1.next_multiple_of(align) + lvl_2
}

pub fn glwe_external_product_tmp_bytes_reference<BE, M, R, A, G, Rg: Ring>(
    module: &M,
    res_infos: &R,
    a_infos: &A,
    ggsw_infos: &G,
) -> usize
where
    BE: Backend,
    M: GLWEBytesOf<BE>
        + GLWEExternalProductReference<BE, Rg>
        + GLWEExternalProductDft<BE, Rg>
        + GLWENormalize<BE, Rg>
        + ModuleN
        + VecZnxDftBytesOf
        + VecZnxBigBytesOf
        + VmpApplyDftToDftTmpBytes
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalizeTmpBytes,
    R: GLWEInfos,
    A: GLWEInfos,
    G: GGSWInfos,
{
    let align: usize = BE::SCRATCH_ALIGN;
    let cols: usize = res_infos.rank().as_usize() + 1;
    let output_size = glwe_external_product_output_size::<BE, _, _, _>(res_infos, a_infos, ggsw_infos);
    let lvl_0: usize = module.vec_znx_dft_bytes_of(module.n(), cols, output_size);
    let lvl_1: usize = module
        .vec_znx_big_bytes_of(module.n(), cols, output_size)
        .next_multiple_of(align)
        + module
            .vec_znx_idft_apply_tmp_bytes()
            .max(module.vec_znx_big_normalize_tmp_bytes());
    let lvl_2: usize = if a_infos.base2k() != ggsw_infos.base2k() {
        let a_conv_infos = GLWELayout {
            n: a_infos.n(),
            base2k: ggsw_infos.base2k(),
            k: a_infos.k(),
            rank: a_infos.rank(),
        };
        let lvl_2_0: usize = module.glwe_bytes_of_from_infos(&a_conv_infos);
        let lvl_2_1: usize = module
            .glwe_normalize_tmp_bytes()
            .max(module.glwe_external_product_dft_tmp_bytes(res_infos, &a_conv_infos, ggsw_infos));
        lvl_2_0 + lvl_2_1
    } else {
        module.glwe_external_product_dft_tmp_bytes(res_infos, a_infos, ggsw_infos)
    };
    lvl_0.next_multiple_of(align) + lvl_1.max(lvl_2)
}

pub fn glwe_external_product_reference<BE, M, R, A, Rg: Ring>(
    module: &M,
    res: &mut R,
    a: &A,
    ggsw: &GGSWPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEBytesOf<BE>
        + GLWEExternalProductReference<BE, Rg>
        + GLWEExternalProductDft<BE, Rg>
        + GLWENormalize<BE, Rg>
        + ModuleN
        + VecZnxBigBytesOf
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxIdftApply<BE, Rg>
        + VmpApplyDftToDftTmpBytes
        + VecZnxNormalizeTmpBytes
        + VecZnxDftApply<BE, Rg>
        + VmpApplyDftToDft<BE, Rg>
        + VmpApplyDftToDftAdd<BE, Rg>
        + VecZnxIdftApplyTmpBytes,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
    A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
{
    assert_eq!(ggsw.rank(), a.rank());
    assert_eq!(ggsw.rank(), res.rank());
    assert_eq!(ggsw.n(), res.n());
    assert_eq!(a.n(), res.n());
    assert!(
        scratch.available() >= module.glwe_external_product_tmp_bytes_reference(res, a, ggsw),
        "scratch.available(): {} < GLWEExternalProduct::glwe_external_product_tmp_bytes: {}",
        scratch.available(),
        module.glwe_external_product_tmp_bytes_reference(res, a, ggsw)
    );

    let output_size = glwe_external_product_output_size::<BE, _, _, _>(res, a, ggsw);

    let a_base2k: usize = a.base2k().into();
    let ggsw_base2k: usize = ggsw.base2k().into();
    let res_base2k: usize = res.base2k().into();
    let res_k = res.k().as_usize();
    let cols: usize = (res.rank() + 1).into();
    let (mut res_dft, scratch_1) =
        scratch
            .borrow()
            .take_vec_znx_dft_scratch(res.n().as_usize(), (res.rank() + 1).into(), output_size);

    let mut scratch = scratch_1;
    if a_base2k != ggsw_base2k {
        scratch.scope(|scratch_phase| {
            let (mut a_conv, mut scratch_2) = scratch_phase.take_glwe_scratch(&GLWELayout {
                n: a.n(),
                base2k: ggsw.base2k(),
                k: a.k(),
                rank: a.rank(),
            });
            module.glwe_normalize(&mut a_conv, a, &mut scratch_2.borrow());
            module.glwe_external_product_dft(&mut res_dft, &a_conv, ggsw, &mut scratch_2);
        });
    } else {
        module.glwe_external_product_dft(&mut res_dft, a, ggsw, &mut scratch.borrow());
    }

    let (mut res_big, mut scratch) = scratch
        .borrow()
        .take_vec_znx_big_scratch(res.n().as_usize(), cols, res_dft.size());
    let res_dft_ref = res_dft.to_backend_ref();
    for col in 0..cols {
        module.vec_znx_idft_apply(&mut res_big, col, &res_dft_ref, col, &mut scratch.borrow());
    }
    let res_big_ref = res_big.to_backend_ref();
    res.set_canonical(true);
    let mut res_ref = res.to_backend_mut();
    for j in 0..cols {
        module.vec_znx_big_normalize(
            &mut res_ref.data,
            res_base2k,
            res_k,
            0,
            j,
            &res_big_ref,
            ggsw_base2k,
            j,
            None,
            &mut scratch.borrow(),
        );
    }
}

pub fn glwe_external_product_assign_reference<BE, M, R, Rg: Ring>(
    module: &M,
    res: &mut R,
    ggsw: &GGSWPreparedBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    M: GLWEBytesOf<BE>
        + GLWEExternalProductReference<BE, Rg>
        + GLWEExternalProductDft<BE, Rg>
        + GLWENormalize<BE, Rg>
        + ModuleN
        + VecZnxBigBytesOf
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxIdftApply<BE, Rg>
        + VmpApplyDftToDftTmpBytes
        + VecZnxNormalizeTmpBytes
        + VecZnxDftApply<BE, Rg>
        + VmpApplyDftToDft<BE, Rg>
        + VmpApplyDftToDftAdd<BE, Rg>
        + VecZnxIdftApplyTmpBytes,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
{
    assert_eq!(ggsw.rank(), res.rank());
    assert_eq!(ggsw.n(), res.n());
    assert!(
        scratch.available() >= module.glwe_external_product_tmp_bytes_reference(res, res, ggsw),
        "scratch.available(): {} < GLWEExternalProduct::glwe_external_product_tmp_bytes: {}",
        scratch.available(),
        module.glwe_external_product_tmp_bytes_reference(res, res, ggsw)
    );

    let output_size = glwe_external_product_output_size::<BE, _, _, _>(res, res, ggsw);
    let res_base2k: usize = res.base2k().as_usize();
    let res_k = res.k().as_usize();
    let ggsw_base2k: usize = ggsw.base2k().as_usize();
    let cols: usize = (res.rank() + 1).into();
    if !res.is_canonical() && res_base2k == ggsw_base2k {
        module.glwe_normalize_assign(res, scratch);
    }
    let (mut res_dft, scratch_1) =
        scratch
            .borrow()
            .take_vec_znx_dft_scratch(res.n().as_usize(), (res.rank() + 1).into(), output_size);

    let mut scratch = scratch_1;
    if res_base2k != ggsw_base2k {
        scratch.scope(|scratch_phase| {
            let (mut res_conv, mut scratch_2) = scratch_phase.take_glwe_scratch(&GLWELayout {
                n: res.n(),
                base2k: ggsw.base2k(),
                k: res.k(),
                rank: res.rank(),
            });
            module.glwe_normalize(&mut res_conv, res, &mut scratch_2.borrow());
            module.glwe_external_product_dft(&mut res_dft, &res_conv, ggsw, &mut scratch_2);
        });
    } else {
        module.glwe_external_product_dft(&mut res_dft, res, ggsw, &mut scratch.borrow());
    }

    let (mut res_big, mut scratch) = scratch
        .borrow()
        .take_vec_znx_big_scratch(res.n().as_usize(), cols, res_dft.size());
    let res_dft_ref = res_dft.to_backend_ref();
    for col in 0..cols {
        module.vec_znx_idft_apply(&mut res_big, col, &res_dft_ref, col, &mut scratch.borrow());
    }
    let res_big_ref = res_big.to_backend_ref();
    res.set_canonical(true);
    let mut res_ref = res.to_backend_mut();
    for j in 0..cols {
        module.vec_znx_big_normalize(
            &mut res_ref.data,
            res_base2k,
            res_k,
            0,
            j,
            &res_big_ref,
            ggsw_base2k,
            j,
            None,
            &mut scratch.borrow(),
        );
    }
}
