use crate::CKKSResult as Result;
use poulpy_core::layouts::{Degree, GGLWEInfos, GLWELayout, GetAutomorphismKey, prepared::GGLWEPreparedToBackendRef};
use poulpy_hal::layouts::{Backend, Ring, ScratchArena, Standard};

use crate::{
    CKKSCtBounds,
    layouts::{CKKSCiphertextOwned, CKKSFoldKeysLayout},
};

/// Planning queries of [`CKKSFoldOps`], from layouts only and for inputs of any ring:
/// the allocation layout of the folded ciphertexts and the scratch bound. `degree`
/// is the degree the batch folds into, the bootstrap degree, at most the module's.
pub trait CKKSFoldLayoutOps<BE: Backend> {
    /// Allocation layout of the ciphertexts of `degree` that inputs like `ct_in`
    /// fold into with keys like `keys`. The fold sets CKKS metadata from the batch:
    /// merging clears sparsity, and merging or pairing sets complex slots.
    fn ckks_fold_layout<C>(&self, degree: Degree, ct_in: &C, keys: &CKKSFoldKeysLayout) -> GLWELayout
    where
        C: CKKSCtBounds;

    /// Scratch bound of [`CKKSFoldOps::ckks_fold`] and [`CKKSFoldOps::ckks_unfold`] for
    /// outputs like `ct_out`, inputs like `ct_in` of any ring folded into `degree`, and
    /// keys like `keys`.
    fn ckks_fold_tmp_bytes<C1, C2>(&self, degree: Degree, ct_out: &C1, ct_in: &C2, keys: &CKKSFoldKeysLayout) -> usize
    where
        C1: CKKSCtBounds,
        C2: CKKSCtBounds;
}

/// Folds CKKS ciphertexts of ring `R` into the standard ciphertexts of the bootstrap
/// degree that a bootstrap refreshes, and unfolds the refreshed ones. The bootstrap
/// degree is the degree of the folded ciphertexts, at most the module's.
///
/// The reference implementation supports `Standard` inputs: complex inputs are
/// packed alone, and consecutive real inputs in pairs `x + i·y`, at any input degree.
/// It also supports `ConjugateInvariant` inputs of degree `n`: each is embedded into
/// the standard ring of degree `2n` and paired, and unfolding takes the relative
/// trace back, at one bit of budget; their keys are those of the embedded secret.
/// Ring packing merges `g = N/n` of the resulting ciphertexts of degree `n` as
/// `Σ_j X^j·ct_j(X^g)` and
/// switches them to the bootstrap secret with an inbound ring-switch key; unfolding
/// switches back with an outbound one, splits and converts. Inputs under the
/// bootstrap secret at its degree need no ring-switch key. Inputs must share their
/// layout, scale and sparsity; outputs their layout, and are labeled like the inputs.
pub trait CKKSFoldOps<BE: Backend, R: Ring> {
    /// Number of ciphertexts of `degree` that `ins` folds into.
    fn ckks_fold_count(&self, degree: Degree, ins: &[CKKSCiphertextOwned<BE, R>]) -> usize;

    /// Galois elements of the input-secret automorphism keys [`Self::ckks_unfold`] may
    /// use on inputs like `ct_in`, from its metadata alone: `−1` splits pairs of real
    /// inputs, and one element per level of sparsity splits sparse inputs, at the degree
    /// of their packed parts. The caller names the input ring, as in
    /// `CKKSFoldOps::<_, Standard>::ckks_unfold_galois_elements(&module, &layout)`.
    fn ckks_unfold_galois_elements<C>(&self, ct_in: &C) -> Vec<i64>
    where
        C: CKKSCtBounds;

    /// Folds `ins` into `folded`, which holds [`Self::ckks_fold_count`] ciphertexts
    /// of [`CKKSFoldLayoutOps::ckks_fold_layout`], whose degree is the fold's.
    ///
    /// `inbound` switches the packed inputs from their secret to the bootstrap secret:
    /// the prepared [`RingSwitchKeys::inbound`](crate::layouts::RingSwitchKeys::inbound)
    /// of [`RingSwitchKeysLayout::generate`](crate::layouts::RingSwitchKeysLayout::generate),
    /// whose `max_input_k` covers the input width. Inputs already under the bootstrap secret
    /// at its degree pass `None`. Any prepared gadget key fits `S`: the fold checks its
    /// layout ([`GGLWEInfos`]) and hands its backend view
    /// ([`GGLWEPreparedToBackendRef`]) to the key switch.
    ///
    /// # Errors
    ///
    /// `InvalidOperand` when `folded` is empty, of more than one degree, of a rank other
    /// than 1 or claims more width than it stores, when `ins` is empty, claims more width
    /// than it stores, has a radix the backend cannot hold, a rank other than 1, a scale
    /// above its width, or members differing in layout, scale or sparsity, when the fold
    /// degree exceeds the module's, the input sparsity reaches the packed degree, the
    /// packed degree does not divide the fold degree, or inputs of a smaller degree or of
    /// another radix than `folded` come without `inbound`, when `inbound` has a radix the
    /// backend cannot hold, a gadget layout its backend view or the fold degree
    /// contradicts, or a `max_input_k` below the input width, and when `folded` does not
    /// hold [`Self::ckks_fold_count`] ciphertexts.
    /// `folded` is untouched on `Err`.
    fn ckks_fold<S>(
        &self,
        folded: &mut [CKKSCiphertextOwned<BE, Standard>],
        ins: &[CKKSCiphertextOwned<BE, R>],
        inbound: Option<&S>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        S: GGLWEPreparedToBackendRef<BE, Standard> + GGLWEInfos;

    /// Unfolds `folded`, the ciphertexts of [`Self::ckks_fold`] once bootstrapped, into
    /// `outs`, labeled like the inputs they were folded from: their slot kinds give the
    /// pairs, their scale and sparsity the split. Each output must have a requested
    /// width `k` at least as large as every refreshed ciphertext. `folded` is
    /// overwritten. Invalid layouts and missing or incompatible keys are rejected
    /// before any ciphertext is changed.
    ///
    /// `outbound` switches `folded` back from the bootstrap secret to the input secret:
    /// the prepared [`RingSwitchKeys::outbound`](crate::layouts::RingSwitchKeys::outbound),
    /// whose `max_input_k` covers the width of `folded`; `None` when [`Self::ckks_fold`] took
    /// none. `automorphisms`, keys of the input secret for the elements of
    /// [`Self::ckks_unfold_galois_elements`], split real pairs and sparse
    /// inputs, the sparse ones decomposing `log_sparsity` bits beyond the width of
    /// `folded`; `None` when there are neither.
    ///
    /// # Errors
    ///
    /// `InvalidOperand` as [`Self::ckks_fold`] for `folded`, `outs` in place of the inputs
    /// and `outbound` in place of `inbound`, and when a ciphertext of `folded` has a radix
    /// the backend cannot hold, a scale above its width, no bit of message budget above its
    /// scale, or a width above that of `outs`, or `outbound` does not cover that width.
    /// `MissingAutomorphismKey` or `AutomorphismKeyTooNarrow` when `automorphisms` is `None` or refuses an element of
    /// [`Self::ckks_unfold_galois_elements`] at the width it splits, and `InvalidOperand`
    /// when the key it returns has a gadget layout its backend view or the packed degree
    /// contradicts. `outs` and `folded` are untouched on `Err`.
    fn ckks_unfold<S, H>(
        &self,
        outs: &mut [CKKSCiphertextOwned<BE, R>],
        folded: &mut [CKKSCiphertextOwned<BE, Standard>],
        automorphisms: Option<&H>,
        outbound: Option<&S>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        S: GGLWEPreparedToBackendRef<BE, Standard> + GGLWEInfos,
        H: GetAutomorphismKey<BE, Standard>;
}
