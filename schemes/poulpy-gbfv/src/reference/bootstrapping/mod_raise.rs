//! Reference mod raise of GBFV bootstrapping, composed of the core key switch and the GBFV mod
//! up: the sparse-secret encapsulation around the mod up to `p` or `p^2`.
//!
//! A key switch rewrites the mask of a ciphertext from one secret to another and leaves its
//! phase, so the message `m / t`, in place: both switches are the core key switch, on the
//! sparse-secret encapsulation keys.

use anyhow::Result;
use poulpy_core::{
    GLWEKeyswitch, GLWEShift,
    api::GLWEBytesOf,
    layouts::{GGLWEPreparedToBackendRef, GLWEInfos, GLWELayout, LWEInfos, TorusPrecision},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Module, ScratchArena},
};

use crate::{
    layouts::{
        GBFVBootstrappingContextPrepared, GBFVBootstrappingKeySource, GBFVBootstrappingKeysLayout, GBFVCiphertextToBackendMut,
        GBFVCiphertextToBackendRef, GBFVModRaisePrepared, GBFVPlaintextModulusId, ScratchArenaTakeGBFVCiphertext, SetGBFVInfos,
        layout_at,
        validation::{check_keyswitch_key, check_mod_raise_operands, check_scratch},
    },
    oep::{GBFVEncodingImpl, GBFVModUpImpl},
};

/// Reference bodies of the mod raise of
/// [`GBFVBootstrappingImpl`](crate::oep::GBFVBootstrappingImpl), which
/// [`impl_gbfv_bootstrapping_reference_full!`](crate::impl_gbfv_bootstrapping_reference_full)
/// forwards to; an override reproduces them bit for bit. The mod up runs through the backend's
/// [`GBFVModUpImpl`].
pub trait GBFVModRaiseReference<BE: GBFVEncodingImpl<ZnxWord = i64>>: std::borrow::Borrow<Module<BE>> {
    /// Scratch of [`Self::gbfv_mod_raise_reference`]: the rounded ciphertext, at the layout
    /// of the destination, beside the larger of the sparse ciphertext with the larger of its key
    /// switch, into it or in place, the shift that normalizes the input into it and the rounding,
    /// and the switch of the rounded ciphertext back to the dense secret into the destination,
    /// with the encapsulation keys of `keys_layout`.
    fn gbfv_mod_raise_tmp_bytes_reference<R, A>(
        &self,
        res_infos: &R,
        a_infos: &A,
        context: &GBFVBootstrappingContextPrepared<BE>,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        BE: GBFVModUpImpl,
        Module<BE>: GLWEKeyswitch<BE> + GLWEShift<BE> + GLWEBytesOf<BE>,
    {
        let module: &Module<BE> = std::borrow::Borrow::borrow(self);
        let (dense_to_sparse, sparse_to_dense) = (&keys_layout.dense_to_sparse, &keys_layout.sparse_to_dense);
        let sparse: GLWELayout = layout_at(a_infos, context.plan().sparse_k);
        let encapsulated: usize = module
            .glwe_keyswitch_tmp_bytes(&sparse, a_infos, dense_to_sparse)
            .max(module.glwe_keyswitch_tmp_bytes(&sparse, &sparse, dense_to_sparse))
            .max(module.glwe_shift_tmp_bytes(sparse.max_size()))
            .max(BE::gbfv_mod_up_tmp_bytes(module, res_infos, &sparse, context.mod_raise()));
        BE::scratch_aligned(module.glwe_bytes_of_from_infos(&sparse))
            .checked_add(encapsulated)
            .map(|rounding| rounding.max(module.glwe_keyswitch_tmp_bytes(res_infos, res_infos, sparse_to_dense)))
            .and_then(|steps| BE::scratch_aligned(module.glwe_bytes_of_from_infos(&res_infos.glwe_layout())).checked_add(steps))
            .expect("gbfv mod raise: scratch size overflows usize")
    }

    /// Writes the mod raise of `a` into `res`, on the context's mod raise
    /// ([`GBFVBootstrappingContextPrepared::mod_raise`]) at the sparse precision `sparse_k` of its
    /// plan: the core `glwe_keyswitch` of `a` with the dense-to-sparse key of `keys` into a
    /// sparse ciphertext of precision `sparse_k` carved from the arena (when it is narrower than
    /// `a`, `a` is first normalized into it by `glwe_lsh` with a zero shift and switched in place,
    /// so the key covers the narrower width), its mod up with [`GBFVModUpImpl::gbfv_mod_up`] into
    /// a ciphertext carved at the layout of `res`, and the core `glwe_keyswitch` of it into `res`
    /// with the sparse-to-dense key. The keys are looked up for the smaller of the precisions of
    /// `a` and `sparse_k`, and for that of `res`. `res` records, after that last write, the
    /// modulus of the mod raise and no noise estimate. Every step is checked first, so that none
    /// refuses after the first write: it refuses, before writing, the operands
    /// [`GBFVBootstrappingOps::gbfv_mod_raise`](crate::api::GBFVBootstrappingOps::gbfv_mod_raise)
    /// documents.
    fn gbfv_mod_raise_reference<D, A, K>(
        &self,
        res: &mut D,
        a: &A,
        context: &GBFVBootstrappingContextPrepared<BE>,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        K: GBFVBootstrappingKeySource<BE>,
        BE: GBFVModUpImpl,
        Module<BE>: ModuleN + GLWEKeyswitch<BE> + GLWEShift<BE> + GLWEBytesOf<BE>,
    {
        const OP: &str = "gbfv_mod_raise";
        let module: &Module<BE> = std::borrow::Borrow::borrow(self);
        let mod_raise: &GBFVModRaisePrepared<BE> = context.mod_raise();
        let sparse_k: TorusPrecision = context.plan().sparse_k;
        let source: GBFVPlaintextModulusId = context.mod_raise_source().id();
        check_mod_raise_operands(OP, module.n(), &*res, a, source, mod_raise)?;
        let sparse: GLWELayout = layout_at(a, sparse_k);
        let sparse_input_k: TorusPrecision = a.k().min(sparse_k);
        let dense_to_sparse = keys.get_dense_to_sparse_key(sparse_input_k).map_err(|e| {
            anyhow::Error::new(e).context(format!("{OP}: the dense-to-sparse key does not cover the sparse ciphertext"))
        })?;
        let sparse_to_dense = keys.get_sparse_to_dense_key(res.k()).map_err(|e| {
            anyhow::Error::new(e).context(format!("{OP}: the sparse-to-dense key does not cover the destination"))
        })?;
        check_keyswitch_key(OP, &sparse, dense_to_sparse, sparse_input_k)?;
        check_keyswitch_key(OP, &*res, sparse_to_dense, res.k())?;
        check_scratch(
            OP,
            self.gbfv_mod_raise_tmp_bytes_reference(&*res, a, context, keys.keys_layout()),
            scratch.available(),
        )?;
        let (dense_to_sparse, sparse_to_dense) = (dense_to_sparse.to_backend_ref(), sparse_to_dense.to_backend_ref());
        let (mut rounded, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&res.glwe_layout());
        {
            let (mut encapsulated, mut rest) = rest.borrow().take_gbfv_ciphertext_scratch(&sparse);
            if sparse.k < a.k() {
                module.glwe_lsh(&mut encapsulated, a, 0, &mut rest.borrow());
                module.glwe_keyswitch_assign(&mut encapsulated, &dense_to_sparse, &mut rest.borrow());
            } else {
                module.glwe_keyswitch(&mut encapsulated, a, &dense_to_sparse, &mut rest.borrow());
            }
            encapsulated.set_ptxt_mod_id(source);
            BE::gbfv_mod_up(module, &mut rounded, &encapsulated, mod_raise, &mut rest)?;
        }
        module.glwe_keyswitch(res, &rounded, &sparse_to_dense, &mut rest);
        res.set_noise(None);
        res.set_ptxt_mod_id(mod_raise.modulus().id());
        Ok(())
    }
}

impl<BE: GBFVEncodingImpl<ZnxWord = i64>> GBFVModRaiseReference<BE> for Module<BE> {}
