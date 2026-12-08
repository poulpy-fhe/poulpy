//! The products of a linear transformation whose diagonals are of the rank of its source.
//!
//! A giant step's product is the dot product of its baby steps by its diagonals, summed over the terms of a sum
//! and relinearized once: the baby-step kernel sums the tensor columns of every pair in DFT, then the one-pass
//! relinearization brings back to digits the column it key-switches only, leaving the product in DFT before the
//! normalization that `glwe_mul_prepared_relinearize_sum` would end with, so the giant-step loop rotates and sums it
//! with one final normalization. Where the one-pass relinearization does not apply, the columns are normalized into a
//! tensor, relinearized, then transformed.

use crate::layouts::BabyStepOperand;
use poulpy_hal::{
    api::{
        ModuleN, ScratchArenaTakeVecZnxDft, VecZnxDftApply, VecZnxDftBytesOf, VecZnxGadgetDecompose,
        VecZnxGadgetDecomposeTmpBytes, VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes,
    },
    layouts::{Backend, Module, Ring, ScratchArena, VecZnxDftBackendMut},
};

use crate::{
    ScratchArenaTakeGLWE,
    api::GLWEBytesOf,
    gadget::{
        cnv_offset_to_limb_offset, cnv_product_terms, normalize_input_limb_bound_guarded, normalize_input_limb_bound_with_offset,
    },
    layouts::{
        GGLWEInfos, GLWEDiagonalProd, GLWEInfos, GLWELayout, GetTensorKey, LWEInfos, LinearTransformation, TorusPrecision,
        prepared::{GLWETensorKeyPreparedBackendRef, LinearTransformationBabySteps},
    },
    oep::{GGLWEProductDigitsStridedImpl, GLWETensoringImpl},
    reference::{
        keyswitching::GGLWEProductReference,
        linear_transformation::giant_steps::GiantProducts,
        operations::{
            GLWETensoringReference, OnePassShape, glwe_relinearize_columns, glwe_relinearize_columns_tmp_bytes, one_pass_shape,
            product_tensor_k,
        },
    },
};

/// The products of the transforms `lts` from the baby caches `babies`, into a result of the layout `res`: giant step
/// `g`'s is the dot product of the baby steps of every term by its diagonals of giant step `g`.
pub(super) struct CiphertextProducts<'a, BE: Backend, P, L, Rg: Ring> {
    babies: &'a [&'a LinearTransformationBabySteps<BE, Rg, L>],
    lts: &'a [&'a LinearTransformation<P>],
    diagonal: &'a P,
    tsk: GLWETensorKeyPreparedBackendRef<'a, BE, Rg>,
    res: GLWELayout,
    tensor: GLWELayout,
    cnv_offset: usize,
    shape: OnePassShape,
}

impl<'a, BE, P, L, Rg: Ring> CiphertextProducts<'a, BE, P, L, Rg>
where
    BE: Backend,
    P: GLWEDiagonalProd<BE, Rg>,
    L: BabyStepOperand<BE, Rg>,
{
    pub(super) fn new<T: GetTensorKey<BE, Rg>>(
        babies: &'a [&'a LinearTransformationBabySteps<BE, Rg, L>],
        lts: &'a [&'a LinearTransformation<P>],
        tsk_source: &'a T,
        res: GLWELayout,
        cnv_offset: usize,
    ) -> Self {
        let (lhs, diagonal) = (babies[0], lts[0].first_diagonal_plaintext().expect("checked non-empty"));
        let cols = res.rank.as_usize() + 1;
        // 1. Checks, once per evaluation and before any write: every baby cache and diagonal at the degree, base2k and
        //    rank of `res` and at the first one's width.
        assert!(
            babies.iter().all(|b| b.cols() == cols && b.k() == lhs.k()),
            "every baby cache must hold the rank of res and the first cache's width"
        );
        for (&b, lt) in babies.iter().zip(lts) {
            for gs in &lt.giant_steps {
                for d in &gs.diagonals {
                    assert!(
                        b.baby(d.baby_galois).n() == res.n.as_usize(),
                        "a baby step is not at the degree of res"
                    );
                    let p = &d.plaintext;
                    assert!(
                        (p.n(), p.base2k(), p.rank(), p.k(), p.size())
                            == (res.n, res.base2k, res.rank, diagonal.k(), diagonal.size()),
                        "a ciphertext diagonal is not at the degree, base2k and rank of res and the first diagonal's width"
                    );
                }
            }
        }
        // 2. The key looked up once at the wider operand's width (`GetTensorKey::get_tensor_key`), and the tensor at the
        //    width of `res` where it is wider, as far as the key decomposes (`product_tensor_k`).
        let operands_k = lhs.k().max(diagonal.k());
        let tsk = tsk_source.get_tensor_key(operands_k).unwrap_or_else(|e| panic!("{e}"));
        let tensor = GLWELayout {
            k: product_tensor_k(operands_k, res.k, &tsk),
            ..res
        };
        // 3. The route and the column limbs (`one_pass_shape`): one-pass at rank 1, `cnv_offset >= base2k` and `tsk` at
        //    the base2k of `res` while it keeps the two-step noise, else a tensor.
        let shape = one_pass_shape(
            &res,
            &tensor,
            &tsk,
            lhs.size(),
            diagonal.size(),
            lhs.k(),
            diagonal.k(),
            cnv_offset,
        );
        Self {
            babies,
            lts,
            diagonal,
            tsk,
            res,
            tensor,
            cnv_offset,
            shape,
        }
    }
}

impl<BE, P, L, Rg: Ring> GiantProducts<BE, Rg> for CiphertextProducts<'_, BE, P, L, Rg>
where
    BE: GLWETensoringImpl<Rg> + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: GLWETensoringReference<BE, Rg>
        + GLWEBytesOf<BE>
        + VecZnxDftBytesOf
        + VecZnxIdftNormalize<BE, Rg>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxDftApply<BE, Rg>
        + GGLWEProductReference<BE, Rg>
        + VecZnxGadgetDecompose<BE, Rg>
        + VecZnxGadgetDecomposeTmpBytes,
    P: GLWEDiagonalProd<BE, Rg>,
    L: BabyStepOperand<BE, Rg>,
{
    fn size(&self) -> usize {
        self.shape.dft_out_size(self.res.size())
    }

    /// The tensor route normalizes each product, the low bits of the offset included.
    fn cnv_offset_lo(&self) -> i64 {
        if self.shape.one_pass {
            cnv_offset_to_limb_offset(self.cnv_offset, self.res.base2k.as_usize()).1
        } else {
            0
        }
    }

    /// The one-pass route leaves the low bits of the offset below `res_k` to the final normalization.
    fn switch_k(&self, res_k: usize) -> usize {
        res_k + self.cnv_offset_lo() as usize
    }

    fn batch(&self, _module: &Module<BE>) -> usize {
        1
    }

    fn tmp_bytes(&self, module: &Module<BE>, _n: usize) -> usize {
        ciphertext_products_tmp_bytes(
            module,
            &self.res,
            self.babies[0].size(),
            self.diagonal.size(),
            self.tensor.k,
            &self.tsk,
        )
    }

    fn products(
        &self,
        module: &Module<BE>,
        prods: &mut [VecZnxDftBackendMut<'_, BE, Rg>],
        steps: core::ops::Range<usize>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        let (n, cols) = (self.res.n.as_usize(), self.res.rank.as_usize() + 1);
        let (cnv_offset_hi, _) = cnv_offset_to_limb_offset(self.cnv_offset, self.res.base2k.as_usize());
        for (prod, g) in prods.iter_mut().zip(steps) {
            // 1. The pairs of giant step `g` over every term: a baby step and a diagonal, prepared or a GLWE view
            //    (`GLWEDiagonalProd::operand`).
            let pairs = self.babies.iter().zip(self.lts).flat_map(|(lhs, lt)| {
                lt.giant_steps[g]
                    .diagonals
                    .iter()
                    .map(move |d| (lhs.baby(d.baby_galois), d.plaintext.operand()))
            });
            // 2. The tensor route's result, and the tensor columns in DFT: `diag[i] = sum a[i] * b[i]` and `cross`, in row
            //    order of `i < j`, `sum a[i] * b[j] + a[j] * b[i]`.
            let (mut tmp, scratch) = scratch.borrow().take_glwe_scratch(&self.res);
            let (mut diag, scratch) = scratch.take_vec_znx_dft_scratch(n, cols, self.shape.dft_size);
            let (mut cross, mut scratch) = scratch.take_vec_znx_dft_scratch(n, cols * (cols - 1) / 2, self.shape.dft_size);
            // 3. Baby-step kernel, `GLWETensoringImpl::glwe_tensor_apply_prepared_sum_dft`. Reference, per pair:
            //    `cnv_pvec_right_prepare` of a GLWE view, `cnv_apply_dft` (first pair) or `cnv_apply_dft_add` into `diag`,
            //    `cnv_pairwise_apply_dft` into `cross` (then `vec_znx_dft_add_assign` after the first pair); once:
            //    `vec_znx_dft_sub_assign` of `diag` from `cross`.
            BE::glwe_tensor_apply_prepared_sum_dft(
                module,
                cnv_offset_hi,
                &mut diag,
                &mut cross,
                pairs,
                self.diagonal.size(),
                self.diagonal.k(),
                &mut scratch,
            );
            // 4. Relinearization into `prod`, left in DFT (`glwe_relinearize_columns`).
            //    One-pass: `vec_znx_idft_normalize` of `d2 = diag[1]` alone, `gglwe_gadget_dft_apply`, then
            //    `GGLWEProductDigitsStridedImpl::gglwe_product_fused` of `tsk` with `d0 = diag[0]` and `d1 = cross[0]`
            //    added in DFT, its low `cnv_offset` bits left to the final normalization.
            //    Tensor: `vec_znx_idft_normalize` of every column into a tensor, `GLWETensoringImpl::glwe_tensor_relinearize`
            //    into `tmp`, then `vec_znx_dft_apply` into `prod`.
            glwe_relinearize_columns(
                module,
                self.cnv_offset,
                &mut tmp,
                self.res.k,
                &self.tensor,
                &mut diag,
                &mut cross,
                &self.shape,
                &&self.tsk,
                &mut scratch,
                Some(prod),
            );
        }
    }
}

/// The tensor of a giant step's product into a result of the layout `res`, from babies of `a_size` limbs and diagonals
/// of `b_size` limbs of widths up to `tensor_k`, with the widest digits of `d2` and tensor columns in DFT, at any offset.
fn ciphertext_products_shape<R, K, Rg: Ring>(
    res: &R,
    a_size: usize,
    b_size: usize,
    tensor_k: TorusPrecision,
    tsk: &K,
) -> (GLWELayout, usize, usize)
where
    R: GLWEInfos,
    K: GGLWEInfos,
{
    let (n, base2k) = (res.n().as_usize(), res.base2k().as_usize());
    let tensor = GLWELayout {
        k: product_tensor_k(tensor_k, res.k(), tsk),
        ..res.glwe_layout()
    };
    let d2_size = normalize_input_limb_bound_with_offset(a_size + b_size, tensor.size(), base2k, base2k, base2k as i64 - 1);
    let dft_size = normalize_input_limb_bound_guarded(
        a_size + b_size,
        tensor.size(),
        base2k,
        base2k,
        base2k as i64 - 1,
        cnv_product_terms::<Rg>(n, a_size, b_size),
    );
    (tensor, d2_size, dft_size)
}

/// Limbs of the product of a giant step of [`CiphertextProducts`] in DFT, at any offset, with the arguments of
/// [`ciphertext_products_tmp_bytes`]: at most those of `tsk` or of the tensor columns, or those of `res`.
pub(super) fn ciphertext_products_size<R, K, Rg: Ring>(
    res: &R,
    a_size: usize,
    b_size: usize,
    tensor_k: TorusPrecision,
    tsk: &K,
) -> usize
where
    R: GLWEInfos,
    K: GGLWEInfos,
{
    let (_, _, dft_size) = ciphertext_products_shape::<R, K, Rg>(res, a_size, b_size, tensor_k, tsk);
    tsk.size().max(dft_size).max(res.size())
}

/// Bytes the product of a giant step of [`CiphertextProducts`] takes beside it, into a result of the layout `res`
/// from babies of `a_size` limbs and diagonals of `b_size` limbs of widths up to `tensor_k`: the result, the tensor
/// columns in DFT and the larger of the baby-step kernel and the relinearization of either route.
pub(super) fn ciphertext_products_tmp_bytes<BE, R, K, Rg: Ring>(
    module: &Module<BE>,
    res: &R,
    a_size: usize,
    b_size: usize,
    tensor_k: TorusPrecision,
    tsk: &K,
) -> usize
where
    BE: GLWETensoringImpl<Rg> + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: ModuleN + GLWEBytesOf<BE> + VecZnxDftBytesOf + VecZnxIdftNormalizeTmpBytes + VecZnxGadgetDecomposeTmpBytes,
    R: GLWEInfos,
    K: GGLWEInfos,
{
    let (n, cols) = (res.n().as_usize(), res.rank().as_usize() + 1);
    let (tensor, d2_size, dft_size) = ciphertext_products_shape::<R, K, Rg>(res, a_size, b_size, tensor_k, tsk);
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(res))
        + BE::scratch_aligned(module.vec_znx_dft_bytes_of(n, cols, dft_size))
        + BE::scratch_aligned(module.vec_znx_dft_bytes_of(n, cols * (cols - 1) / 2, dft_size))
        + BE::glwe_tensor_apply_prepared_sum_dft_tmp_bytes(module, &tensor, a_size, b_size).max(
            glwe_relinearize_columns_tmp_bytes(module, res, &tensor, dft_size, d2_size, tsk, true, true),
        )
}
