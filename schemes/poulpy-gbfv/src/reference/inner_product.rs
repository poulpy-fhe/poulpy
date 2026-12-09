//! Reference inner product of GBFV bootstrapping, composed of the core key switch and the GBFV
//! mod raise: the sparse-secret encapsulation around the mod raise to `p` or `p^2`.
//!
//! A key switch rewrites the mask of a ciphertext from one secret to another and leaves its
//! phase, so the message `m / t`, in place: both switches are the core key switch, on the
//! sparse-secret encapsulation keys.

use anyhow::Result;
use poulpy_core::{
    GLWEKeyswitch, GLWEShift,
    api::GLWEBytesOf,
    layouts::{GGLWEInfos, GLWEInfos, GLWELayout, LWEInfos, TorusPrecision, prepared::GGLWEPreparedBackendRef},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, ScratchArena},
};

use crate::{
    api::GBFVModRaiseOps,
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVModRaisePrepared, ScratchArenaTakeGBFVCiphertext,
        SetGBFVInfos, layout_at,
        validation::{check_inner_product_operands, check_keyswitch_key, check_scratch},
    },
};

/// Reference bodies of [`GBFVInnerProductImpl`](crate::oep::GBFVInnerProductImpl), which
/// [`impl_gbfv_inner_product_reference_full!`](crate::impl_gbfv_inner_product_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVInnerProductReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_inner_product_reference`]: the rounded ciphertext, at the layout
    /// of the destination, beside the larger of the sparse ciphertext with the larger of its key
    /// switch, into it or in place, the shift that normalizes the input into it and the rounding,
    /// and the switch of the rounded ciphertext back to the dense secret into the destination.
    fn gbfv_inner_product_tmp_bytes_reference<R, A, K1, K2>(
        &self,
        sparse_k: TorusPrecision,
        res_infos: &R,
        a_infos: &A,
        mod_raise: &GBFVModRaisePrepared<BE>,
        dense_to_sparse_infos: &K1,
        sparse_to_dense_infos: &K2,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K1: GGLWEInfos,
        K2: GGLWEInfos,
        Self: GLWEKeyswitch<BE> + GLWEShift<BE> + GLWEBytesOf<BE> + GBFVModRaiseOps<BE>,
    {
        let sparse: GLWELayout = layout_at(a_infos, sparse_k);
        let encapsulated: usize = self
            .glwe_keyswitch_tmp_bytes(&sparse, a_infos, dense_to_sparse_infos)
            .max(self.glwe_keyswitch_tmp_bytes(&sparse, &sparse, dense_to_sparse_infos))
            .max(self.glwe_shift_tmp_bytes(sparse.max_size()))
            .max(self.gbfv_mod_raise_tmp_bytes(res_infos, &sparse, mod_raise));
        BE::scratch_aligned(self.glwe_bytes_of_from_infos(&sparse))
            .checked_add(encapsulated)
            .map(|rounding| rounding.max(self.glwe_keyswitch_tmp_bytes(res_infos, res_infos, sparse_to_dense_infos)))
            .and_then(|steps| BE::scratch_aligned(self.glwe_bytes_of_from_infos(&res_infos.glwe_layout())).checked_add(steps))
            .expect("gbfv inner product: scratch size overflows usize")
    }

    /// Writes the inner product of `a` into `res`: the core `glwe_keyswitch` of `a` with
    /// `dense_to_sparse` into a sparse ciphertext of precision `sparse_k` carved from the arena
    /// (when it is narrower than `a`, `a` is first normalized into it by `glwe_lsh` with a zero
    /// shift and switched in place, so the key covers the narrower width), its mod raise with
    /// [`GBFVModRaiseOps::gbfv_mod_raise`] into a ciphertext carved at the layout of `res`, and the
    /// core `glwe_keyswitch` of it into `res` with `sparse_to_dense`. `res` records, after that
    /// last write, the modulus of the mod raise and no noise estimate. Every step is checked first,
    /// so that none refuses after the first write: it refuses, before writing, the operands
    /// [`GBFVInnerProductOps::gbfv_inner_product`](crate::api::GBFVInnerProductOps::gbfv_inner_product)
    /// documents.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_inner_product_reference<D, A>(
        &self,
        sparse_k: TorusPrecision,
        res: &mut D,
        a: &A,
        mod_raise: &GBFVModRaisePrepared<BE>,
        dense_to_sparse: &GGLWEPreparedBackendRef<'_, BE>,
        sparse_to_dense: &GGLWEPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        Self: ModuleN + GLWEKeyswitch<BE> + GLWEShift<BE> + GLWEBytesOf<BE> + GBFVModRaiseOps<BE>,
    {
        const OP: &str = "gbfv_inner_product";
        let recorded = check_inner_product_operands(OP, self.n(), &*res, a, mod_raise, sparse_k)?;
        let sparse: GLWELayout = layout_at(a, sparse_k);
        check_keyswitch_key(OP, &sparse, dense_to_sparse, a.k().min(sparse_k))?;
        check_keyswitch_key(OP, &*res, sparse_to_dense, res.k())?;
        check_scratch(
            OP,
            self.gbfv_inner_product_tmp_bytes_reference(sparse_k, &*res, a, mod_raise, dense_to_sparse, sparse_to_dense),
            scratch.available(),
        )?;
        let (mut rounded, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&res.glwe_layout());
        {
            let (mut encapsulated, mut rest) = rest.borrow().take_gbfv_ciphertext_scratch(&sparse);
            if sparse.k < a.k() {
                self.glwe_lsh(&mut encapsulated, a, 0, &mut rest.borrow());
                self.glwe_keyswitch_assign(&mut encapsulated, dense_to_sparse, &mut rest.borrow());
            } else {
                self.glwe_keyswitch(&mut encapsulated, a, dense_to_sparse, &mut rest.borrow());
            }
            encapsulated.set_ptxt_mod_id(recorded);
            self.gbfv_mod_raise(&mut rounded, &encapsulated, mod_raise, &mut rest)?;
        }
        self.glwe_keyswitch(res, &rounded, sparse_to_dense, &mut rest);
        res.set_noise(None);
        res.set_ptxt_mod_id(mod_raise.modulus().id());
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVInnerProductReference<BE> for Module<BE> {}
