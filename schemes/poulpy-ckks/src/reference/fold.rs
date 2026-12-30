//! Folding of CKKS ciphertexts into the standard ciphertexts a bootstrap refreshes.
//!
//! A per-ring step maps each input to a standard ciphertext of
//! degree `n` and back. Ring packing in between merges `g = N/n` of them, real pairs
//! as `x + i·y`, into `Σ_j X^j·ct_j(X^g)` of the bootstrap degree `N`, and switches
//! it to the bootstrap secret; unpacking switches back, and the component at `X^j`
//! of the result is `X^(-j)·ct` restricted to `X^g`, since the input secret lies in
//! that subring. Merging and splitting only move coefficients.

use poulpy_core::layouts::{GLWEPlaintextInfos, SetGLWEPlaintextInfos};
use std::collections::HashMap;

use crate::CKKSResult as Result;
use poulpy_core::{
    GLWEAdd, GLWEAutomorphism, GLWECIEmbed, GLWECITrace, GLWEKeyswitch, GLWENormalize, GLWERotate, GLWEShift, GLWESub,
    GLWESwitchDegree,
    layouts::{
        Base2K, Degree, GGLWEInfos, GLWE, GLWEAlloc, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef,
        GetAutomorphismKey, GetGaloisElement, LWEInfos, ModuleCoreAlloc, Rank, SetK, TorusPrecision,
        prepared::GGLWEPreparedToBackendRef,
    },
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, ConjugateInvariant, Module, Ring, ScratchArena, Standard, ZnxWord, galois_element},
};

use crate::{
    CKKSCompositionError, CKKSCtBounds, CKKSInfos, CKKSLayout, GLWEPlaintextMeta, Scale, SetCKKSInfos, SlotsKind,
    api::{CKKSAddOps, CKKSConjugateOps, CKKSImagOps, CKKSSubOps},
    invalid_operand,
    layouts::{
        CKKSCiphertextAlloc, CKKSCiphertextOwned, CKKSFoldKeysLayout,
        validation::{validate_gadget_backend_view, validate_storage_capacity},
    },
    reference::ring_map::{ckks_ci_embed_keyless, ckks_ci_trace_keyless},
};

/// Batch positions: an input alone, or a real pair `(re, im)`.
pub(crate) type Unit = (usize, Option<usize>);

/// Per-ring step of the fold around ring packing, for inputs of this ring
/// refreshed on the standard ring of `BE`.
pub(crate) trait FoldRing<BE: Backend>: Ring {
    /// Groups `ins`, or outputs labeled like them, into units; a pair shares one
    /// packed ciphertext as `re + i·im`.
    fn units(ins: &[CKKSCiphertextOwned<BE, Self>]) -> Vec<Unit>;

    /// Whether real pairs split with the conjugation key of the input secret.
    const CONJUGATE_PAIRS: bool;

    /// Degree of the standard ciphertexts that represent inputs of degree `n`.
    fn packed_degree(n: usize) -> usize;

    /// Metadata of the standard ciphertext that represents an input labeled `meta`.
    fn packed_meta(meta: GLWEPlaintextMeta) -> GLWEPlaintextMeta;

    /// Writes `src` into `dst`, a standard ciphertext of the packed degree, canonical at
    /// its width.
    fn to_standard(
        module: &Module<BE>,
        dst: &mut CKKSCiphertextOwned<BE, Standard>,
        src: &CKKSCiphertextOwned<BE, Self>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;

    /// Writes the unit `outs` from `part`, its refreshed standard ciphertext of the
    /// packed degree under the input secret, keeping the labels of `outs`.
    /// `part` is canonical at the output radix; required keys are prevalidated.
    fn from_standard<H>(
        module: &Module<BE>,
        outs: &mut [CKKSCiphertextOwned<BE, Self>],
        part: &CKKSCiphertextOwned<BE, Standard>,
        automorphisms: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        H: GetAutomorphismKey<BE, Standard>;
}

/// Standard inputs: complex ones alone, consecutive real ones in pairs, split back
/// with the conjugation keys of the input secret as `z + conj(z)` and
/// `(z − conj(z))/i`. Halving drops one bit of the paired outputs.
impl<BE> FoldRing<BE> for Standard
where
    BE: Backend,
    Module<BE>: ModuleN
        + GLWESwitchDegree<BE>
        + GLWENormalize<BE>
        + CKKSAddOps<BE>
        + CKKSSubOps<BE>
        + CKKSImagOps<BE>
        + CKKSConjugateOps<BE>
        + CKKSCiphertextAlloc<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
{
    fn units(ins: &[CKKSCiphertextOwned<BE, Self>]) -> Vec<Unit> {
        let mut units = Vec::new();
        let mut i = 0;
        while i < ins.len() {
            let paired = i + 1 < ins.len() && ins[i].slots().is_real() && ins[i + 1].slots().is_real();
            units.push((i, paired.then_some(i + 1)));
            i += 1 + usize::from(paired);
        }
        units
    }

    const CONJUGATE_PAIRS: bool = true;

    fn packed_degree(n: usize) -> usize {
        n
    }

    fn packed_meta(meta: GLWEPlaintextMeta) -> GLWEPlaintextMeta {
        meta
    }

    fn to_standard(
        module: &Module<BE>,
        dst: &mut CKKSCiphertextOwned<BE, Standard>,
        src: &CKKSCiphertextOwned<BE, Self>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        // The merge accepts both half-radix endpoints and recenters before any digit reader.
        if src.inner.is_canonical() && src.max_size() == dst.max_size() {
            module.glwe_switch_degree(dst, src);
        } else {
            module.glwe_normalize(dst, src, scratch);
        }
        dst.set_meta(src.meta());
        Ok(())
    }

    fn from_standard<H>(
        module: &Module<BE>,
        outs: &mut [CKKSCiphertextOwned<BE, Self>],
        part: &CKKSCiphertextOwned<BE, Standard>,
        automorphisms: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        H: GetAutomorphismKey<BE, Standard>,
    {
        let meta = outs[0].meta();
        match outs {
            [out] => {
                out.set_k(part.k());
                module.glwe_switch_degree(out, part);
                out.set_meta(meta);
            }
            [left, right] => {
                let mut conj = module.ckks_ciphertext_alloc_from_glwe_infos(part);
                module.ckks_conjugate_into(&mut conj, part, automorphisms, scratch)?;
                module.ckks_add_into(left, part, &conj, scratch)?;
                module.ckks_sub_into(right, part, &conj, scratch)?;
                module.ckks_div_i_assign(right, scratch)?;
                // Both hold twice their part; relabeling at the input scale drops that bit.
                for out in [left, right] {
                    out.set_meta(meta);
                    out.set_k(out.k() - 1);
                }
            }
            _ => unreachable!("a unit has one or two ciphertexts"),
        }
        Ok(())
    }
}

/// Conjugate-invariant inputs of degree `n`: embedded in the standard ring of degree
/// `2n` and paired, then traced back. The embedded secret is invariant under
/// conjugation, so the split is keyless: the outputs are the traces of the real part
/// at `X^j` and of the imaginary part at `X^(j + N/2)`. The trace's factor of two
/// costs one bit of every output. Sparse inputs keep their sparsity, so their pairs
/// fill and split at degree `2n`, with automorphism keys of the embedded secret.
impl<BE> FoldRing<BE> for ConjugateInvariant
where
    BE: Backend,
    Module<BE>: ModuleN
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWESwitchDegree<BE>
        + GLWERotate<BE>
        + GLWENormalize<BE>
        + GLWENormalize<BE, ConjugateInvariant>
        + GLWECIEmbed<BE>
        + GLWECITrace<BE>
        + CKKSImagOps<BE>
        + CKKSCiphertextAlloc<BE>,
    GLWE<BE::OwnedBuf, BE::ZnxWord>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
    GLWE<BE::OwnedBuf, BE::ZnxWord, ConjugateInvariant>:
        GLWEToBackendMut<BE, ConjugateInvariant> + GLWEToBackendRef<BE, ConjugateInvariant>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
{
    const CONJUGATE_PAIRS: bool = false;

    fn units(ins: &[CKKSCiphertextOwned<BE, Self>]) -> Vec<Unit> {
        (0..ins.len())
            .step_by(2)
            .map(|i| (i, (i + 1 < ins.len()).then_some(i + 1)))
            .collect()
    }

    fn packed_degree(n: usize) -> usize {
        2 * n
    }

    fn packed_meta(meta: GLWEPlaintextMeta) -> GLWEPlaintextMeta {
        GLWEPlaintextMeta {
            slots: SlotsKind::Real,
            ..meta
        }
    }

    fn to_standard(
        module: &Module<BE>,
        dst: &mut CKKSCiphertextOwned<BE, Standard>,
        src: &CKKSCiphertextOwned<BE, Self>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let mut normalized;
        let src = if src.inner.is_canonical() && src.max_size() == dst.max_size() {
            src
        } else {
            normalized = CKKSCiphertextOwned::<BE, Self>::from_inner(module.glwe_alloc_from_infos(src), src.meta());
            module.glwe_normalize(&mut normalized.inner, &src.inner, scratch);
            &normalized
        };
        ckks_ci_embed_keyless("ckks_fold", module, dst, src)?;
        dst.set_meta(<Self as FoldRing<BE>>::packed_meta(src.meta()));
        Ok(())
    }

    fn from_standard<H>(
        module: &Module<BE>,
        outs: &mut [CKKSCiphertextOwned<BE, Self>],
        part: &CKKSCiphertextOwned<BE, Standard>,
        _automorphisms: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        H: GetAutomorphismKey<BE, Standard>,
    {
        let log_delta = outs[0].log_delta();
        // The imaginary part is the real part of `−i·part`, `X^(−n)·part` at degree `2n`.
        let mut rotated = module.ckks_ciphertext_alloc_from_glwe_infos(part);
        module.ckks_div_i_into(&mut rotated, part, scratch)?;
        for (out, src) in outs.iter_mut().zip([part, &rotated]) {
            ckks_ci_trace_keyless("ckks_unfold", module, out, src, scratch)?;
            // Labeled at the input scale like standard outputs, keeping the trace's width.
            out.set_meta(GLWEPlaintextMeta {
                scale: Scale::Log(log_delta),
                ..out.meta()
            });
        }
        Ok(())
    }
}

/// Reference planning queries of [`CKKSFoldLayoutOps`](crate::api::CKKSFoldLayoutOps).
pub trait CKKSFoldLayoutReference<BE: Backend> {
    fn ckks_fold_layout_reference<C: CKKSCtBounds>(&self, degree: Degree, ct_in: &C, keys: &CKKSFoldKeysLayout) -> GLWELayout;

    fn ckks_fold_tmp_bytes_reference<C1, C2>(&self, degree: Degree, ct_out: &C1, ct_in: &C2, keys: &CKKSFoldKeysLayout) -> usize
    where
        C1: CKKSCtBounds,
        C2: CKKSCtBounds;
}

impl<BE> CKKSFoldLayoutReference<BE> for Module<BE>
where
    BE: Backend,
    Module<BE>: GLWEKeyswitch<BE>
        + GLWENormalize<BE>
        + GLWENormalize<BE, ConjugateInvariant>
        + GLWEAutomorphism<BE>
        + GLWEShift<BE>
        + GLWECITrace<BE>
        + CKKSAddOps<BE>
        + CKKSSubOps<BE>
        + CKKSImagOps<BE>
        + CKKSConjugateOps<BE>,
{
    fn ckks_fold_layout_reference<C: CKKSCtBounds>(&self, degree: Degree, ct_in: &C, keys: &CKKSFoldKeysLayout) -> GLWELayout {
        let base2k = keys.ring_switch.map_or(ct_in.base2k(), |keys| keys.inbound.base2k());
        layout(degree.as_usize(), base2k, ct_in.k())
    }

    /// Covers every input ring: the packed parts are sized at the fold degree.
    fn ckks_fold_tmp_bytes_reference<C1, C2>(&self, degree: Degree, ct_out: &C1, ct_in: &C2, keys: &CKKSFoldKeysLayout) -> usize
    where
        C1: CKKSCtBounds,
        C2: CKKSCtBounds,
    {
        let folded = self.ckks_fold_layout_reference(degree, ct_in, keys);
        let refreshed = GLWELayout { k: ct_out.k(), ..folded };
        let packed = layout(degree.as_usize(), ct_in.base2k(), ct_in.k());
        let size = packed.size().max(folded.size()).max(refreshed.size());
        let switches = keys.ring_switch.map_or(0, |keys| {
            self.glwe_keyswitch_tmp_bytes(&folded, &packed, &keys.inbound)
                .max(self.glwe_keyswitch_tmp_bytes(&refreshed, &refreshed, &keys.outbound))
        });
        // Unfold converts to the output radix before splitting. Sparse parts need
        // log_sparsity guard bits; real pairs also need conjugation and division by i,
        // conjugate-invariant ones a trace.
        let part = CKKSLayout {
            glwe_layout: layout(degree.as_usize(), ct_out.base2k(), ct_out.k()),
            meta: GLWEPlaintextMeta {
                log_sparsity: ct_in.log_sparsity(),
                ..ct_out.meta()
            },
        };
        // Pair and sparse splitting uses keys at the input degree, which may be
        // smaller than the fold degree.
        let split = keys.automorphism.map_or(0, |key| {
            let part = CKKSLayout {
                glwe_layout: layout(key.n().as_usize(), part.base2k(), part.k()),
                meta: part.meta,
            };
            let wide = layout(key.n().as_usize(), part.base2k(), part.k() + part.log_sparsity() as u32);
            self.ckks_conjugate_tmp_bytes(&part, &key)
                .max(self.glwe_automorphism_tmp_bytes(&wide, &wide, &key))
                .max(self.glwe_shift_tmp_bytes(wide.size()))
        });
        switches
            .max(self.ckks_add_tmp_bytes(size))
            .max(self.ckks_mul_i_tmp_bytes(size))
            .max(split)
            .max(<Self as GLWENormalize<BE>>::glwe_normalize_tmp_bytes(self))
            .max(<Self as GLWENormalize<BE, ConjugateInvariant>>::glwe_normalize_tmp_bytes(
                self,
            ))
            .max(self.ckks_add_tmp_bytes(part.size()))
            .max(self.ckks_sub_tmp_bytes(part.size()))
            .max(self.ckks_div_i_tmp_bytes(part.size()))
            .max(self.glwe_ci_trace_tmp_bytes(ct_out, &part))
    }
}

/// Reference fold of inputs of ring `R`, [`CKKSFoldOps`](crate::api::CKKSFoldOps).
pub trait CKKSFoldReference<BE: Backend, R: Ring> {
    fn ckks_fold_count_reference(&self, degree: Degree, ins: &[CKKSCiphertextOwned<BE, R>]) -> usize;

    fn ckks_unfold_galois_elements_reference<C: CKKSCtBounds>(&self, ct_in: &C) -> Vec<i64>;

    fn ckks_fold_reference<S>(
        &self,
        folded: &mut [CKKSCiphertextOwned<BE, Standard>],
        ins: &[CKKSCiphertextOwned<BE, R>],
        inbound: Option<&S>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        S: GGLWEPreparedToBackendRef<BE, Standard> + GGLWEInfos;

    /// Unfolds `folded`, the ciphertexts of [`Self::ckks_fold_reference`] once
    /// bootstrapped, into `outs`, labeled like the inputs they were folded from;
    /// `folded` is switched back and normalized in place.
    fn ckks_unfold_reference<S, H>(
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

impl<BE, R> CKKSFoldReference<BE, R> for Module<BE>
where
    BE: Backend,
    R: FoldRing<BE>,
    Module<BE>: ModuleN
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWESwitchDegree<BE>
        + GLWERotate<BE>
        + GLWEAdd<BE, Standard>
        + GLWESub<BE, Standard>
        + GLWEShift<BE, Standard>
        + GLWENormalize<BE, Standard>
        + GLWEAutomorphism<BE, Standard>
        + GLWEKeyswitch<BE, Standard>
        + CKKSAddOps<BE, Standard>
        + CKKSImagOps<BE>
        + CKKSCiphertextAlloc<BE>,
    GLWE<BE::OwnedBuf, BE::ZnxWord, Standard>: GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
{
    fn ckks_fold_count_reference(&self, degree: Degree, ins: &[CKKSCiphertextOwned<BE, R>]) -> usize {
        let Some(input) = ins.first() else {
            return 0;
        };
        let g = degree.as_usize() / R::packed_degree(input.n().as_usize());
        R::units(ins).len().div_ceil((g << input.log_sparsity()).max(1))
    }

    /// `−1` when real inputs pair and split with the conjugation key, and one element
    /// per level of sparsity, at the degree of the packed parts.
    fn ckks_unfold_galois_elements_reference<C: CKKSCtBounds>(&self, ct_in: &C) -> Vec<i64> {
        let pairs = R::CONJUGATE_PAIRS && ct_in.slots().is_real();
        let log_g = ct_in.log_sparsity();
        pairs
            .then_some(-1)
            .into_iter()
            .chain(sparse_split_galois_elements(R::packed_degree(ct_in.n().as_usize()), log_g))
            .collect()
    }

    fn ckks_fold_reference<S>(
        &self,
        folded: &mut [CKKSCiphertextOwned<BE, Standard>],
        ins: &[CKKSCiphertextOwned<BE, R>],
        inbound: Option<&S>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        S: GGLWEPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    {
        for ct in ins {
            crate::layouts::validation::ensure_full_layout("ckks_fold", crate::GLWEPlaintextInfos::slot_layout(ct))?;
        }
        const OP: &str = "ckks_fold";
        let module = self;
        let degree = folded_degree(OP, folded)?;
        let g = validate_fold(OP, module, ins, degree, inbound.is_some())?;
        let input = &ins[0];
        match inbound {
            Some(inbound) => validate_ring_switch_key(OP, "inbound ring-switch key", inbound, degree, input.k())?,
            // Only the key switch changes the radix.
            None => crate::ckks_ensure_operand!(
                OP,
                folded.iter().all(|ct| ct.base2k() == input.base2k()),
                "without inbound, folded must share the radix of the inputs"
            ),
        }
        let units = R::units(ins);
        // A group fills every coefficient: `g` positions of the bootstrap degree, each
        // holding `2^log_g` sparse parts.
        let span = g << input.log_sparsity();
        crate::ckks_ensure_operand!(
            OP,
            folded.len() == units.len().div_ceil(span),
            "the batch folds into {} ciphertexts, got {}",
            units.len().div_ceil(span),
            folded.len()
        );
        let n = R::packed_degree(input.n().as_usize());
        for (dst, group) in folded.iter_mut().zip(units.chunks(span)) {
            let to_standard = |i: usize, scratch: &mut ScratchArena<'_, BE>| {
                let mut part = module.ckks_ciphertext_alloc_from_glwe_infos(&layout(n, input.base2k(), input.k()));
                R::to_standard(module, &mut part, &ins[i], scratch).map(|_| part)
            };
            let mut parts = Vec::with_capacity(group.len());
            let mut imags = Vec::new();
            for &(re, im) in group {
                parts.push(to_standard(re, scratch)?);
                if let Some(im) = im {
                    imags.push(to_standard(im, scratch)?);
                }
            }
            let mut meta = parts[0].meta();
            if span > 1 || !imags.is_empty() {
                meta.slots = SlotsKind::Complex;
            }
            // The group shares the input secret, so it is merged before one inbound switch.
            let mut packed = module.ckks_ciphertext_alloc_from_glwe_infos(&layout(degree, input.base2k(), input.k()));
            let real = parts.iter().enumerate().map(|(j, ct)| (j as i64, ct));
            let imag = group
                .iter()
                .enumerate()
                .filter(|(_, u)| u.1.is_some())
                .map(|(j, _)| j as i64)
                .zip(&imags);
            packed.set_meta(meta);
            match inbound {
                Some(key) => {
                    // Multiplication by i adds N/2 to each monomial shift. The key switch
                    // normalizes the combined sum before reading its digits.
                    let rotated = imag.map(|(j, ct)| (j + (degree / 2) as i64, ct));
                    merge(module, &mut packed, real.chain(rotated), scratch);
                    dst.set_meta(meta);
                    module.glwe_keyswitch(dst, &packed, &key.to_backend_ref(), scratch);
                }
                None => {
                    // Without a switch the raw sum of the two centered components is observable.
                    merge(module, &mut packed, real, scratch);
                    module.glwe_normalize_assign(&mut packed, scratch);
                    if !imags.is_empty() {
                        let mut imaginary = module.ckks_ciphertext_alloc_from_glwe_infos(&packed);
                        merge(module, &mut imaginary, imag, scratch);
                        module.glwe_normalize_assign(&mut imaginary, scratch);
                        imaginary.set_meta(meta);
                        module.ckks_mul_i_assign(&mut imaginary, scratch)?;
                        module.ckks_add_assign(&mut packed, &imaginary, scratch)?;
                    }
                    dst.set_meta(meta);
                    dst.set_k(packed.k());
                    module.glwe_switch_degree(dst, &packed);
                }
            }
            // Merged by raw limb copies: merging clears sparsity, a lone part keeps its own.
            dst.set_log_sparsity(if span > 1 { 0 } else { parts[0].log_sparsity() });
        }
        Ok(())
    }

    fn ckks_unfold_reference<S, H>(
        &self,
        outs: &mut [CKKSCiphertextOwned<BE, R>],
        folded: &mut [CKKSCiphertextOwned<BE, Standard>],
        automorphisms: Option<&H>,
        outbound: Option<&S>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        S: GGLWEPreparedToBackendRef<BE, Standard> + GGLWEInfos,
        H: GetAutomorphismKey<BE, Standard>,
    {
        for ct in folded.iter() {
            crate::layouts::validation::ensure_full_layout("ckks_unfold", crate::GLWEPlaintextInfos::slot_layout(ct))?;
        }
        const OP: &str = "ckks_unfold";
        let module = self;
        let degree = folded_degree(OP, folded)?;
        let g = validate_fold(OP, module, outs, degree, outbound.is_some())?;
        let units = R::units(outs);
        let (n, log_delta, log_g) = (
            R::packed_degree(outs[0].n().as_usize()),
            outs[0].log_delta(),
            outs[0].log_sparsity(),
        );
        let span = g << log_g;
        crate::ckks_ensure_operand!(
            OP,
            folded.len() == units.len().div_ceil(span),
            "the batch unfolds from {} ciphertexts, got {}",
            units.len().div_ceil(span),
            folded.len()
        );
        // Retain the validated views so a custom key source is not queried again
        // after any folded ciphertext or output has been changed.
        let mut group_keys = Vec::with_capacity(folded.len());
        for (src, group) in folded.iter().zip(units.chunks(span)) {
            crate::ckks_ensure_operand!(
                OP,
                src.base2k().as_usize() <= <BE::ZnxWord as ZnxWord>::BITS - 2,
                "folded ciphertext radix exceeds the backend limit"
            );
            crate::ckks_ensure_operand!(
                OP,
                src.log_delta() <= src.k().as_usize(),
                "the folded scale exceeds the width"
            );
            crate::ckks_ensure_operand!(
                OP,
                src.k().as_usize() > log_delta + 1,
                "a folded ciphertext has no message budget"
            );
            crate::ckks_ensure_operand!(
                OP,
                src.k() <= outs[0].k(),
                "unfold output width {} does not cover refreshed width {}",
                outs[0].k(),
                src.k()
            );
            if let Some(outbound) = outbound {
                validate_ring_switch_key(OP, "outbound ring-switch key", outbound, degree, src.k())?;
            }
            let pairs = R::CONJUGATE_PAIRS && group.iter().any(|(_, im)| im.is_some());
            let required = pairs
                .then_some((-1, src.k()))
                .into_iter()
                .chain(sparse_split_galois_elements(n, log_g).map(|p| (p, src.k() + log_g as u32)));
            let mut keys = Vec::new();
            for (p, k) in required {
                let missing = |source| CKKSCompositionError::automorphism_key_lookup(OP, p, k.into(), source);
                let key = automorphisms
                    .ok_or_else(|| {
                        missing(poulpy_core::CoreError::GGLWEKeyUse {
                            op: OP,
                            detail: "no automorphism keys were given".to_string(),
                        })
                    })?
                    .get_automorphism_key(p, k)
                    .map_err(missing)?;
                validate_ring_switch_key(OP, "unfold automorphism key", &&key, n, k)?;
                keys.push(key);
            }
            group_keys.push(keys);
        }
        for ((src, group), keys) in folded.iter_mut().zip(units.chunks(span)).zip(&group_keys) {
            let keys: HashMap<_, _> = keys.iter().map(|key| (key.p(), key)).collect();
            if let Some(outbound) = outbound {
                module.glwe_keyswitch_assign(src, &outbound.to_backend_ref(), scratch);
            } else {
                module.glwe_normalize_assign(src, scratch);
            }
            let mut converted;
            let src = if src.base2k() == outs[0].base2k() {
                &*src
            } else {
                converted = module.ckks_ciphertext_alloc_from_glwe_infos(&layout(degree, outs[0].base2k(), src.k()));
                module.glwe_normalize(&mut converted, src, scratch);
                converted.set_meta(src.meta());
                &converted
            };
            let meta = src.meta();
            for t in 0..g.min(group.len()) {
                let mut part = module.ckks_ciphertext_alloc_from_glwe_infos(&layout(n, src.base2k(), src.k()));
                extract(module, &mut part, src, t);
                part.set_meta(meta);
                part.set_log_sparsity(log_g);
                let parts = if log_g > 0 {
                    split_sparse(module, &part, log_g, &keys, scratch)?
                } else {
                    vec![part]
                };
                for (u, part) in parts.iter().enumerate() {
                    let Some(&(re, im)) = group.get(t + g * u) else {
                        continue;
                    };
                    let end = im.unwrap_or(re) + 1;
                    R::from_standard(module, &mut outs[re..end], part, &keys, scratch)?;
                }
            }
        }
        Ok(())
    }
}

/// Elements that split sparse parts of degree `n` merged `2^log_g` at a time, from
/// the order-2 automorphism down: level `l` fixes `Z[X^(2^l)]` and negates `X^(2^(l−1))`.
fn sparse_split_galois_elements(n: usize, log_g: usize) -> impl Iterator<Item = i64> {
    (1..=log_g).map(move |l| galois_element(1 << (n.ilog2() as usize - 1 - l), 2 * n as i64))
}

/// Splits `part`, which holds `Σ_u X^u·p_u` with every `p_u` in `Z[X^(2^log_g)]`, into
/// the `p_u` by the reverse of their merge: one right shift by `log_g` at the root,
/// then `c ± φ(c)` per level, with `X^(−2^(l−1))` on the odd side. Every leaf is the
/// normalized trace of `X^(−u)·part` onto `Z[X^(2^log_g)]`, which is exact on the
/// torus, unlike a halving at each level. The levels multiply the rounding of the
/// shift and of every automorphism by up to `2^log_g`, so the tree runs `log_g` bits
/// wider than `part`. Only internal nodes need normalized digits for the next automorphism.
/// The last sums and differences are exact on the wider grid and round directly into the leaves.
fn split_sparse<BE, H>(
    module: &Module<BE>,
    part: &CKKSCiphertextOwned<BE>,
    log_g: usize,
    automorphisms: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<Vec<CKKSCiphertextOwned<BE>>>
where
    BE: Backend,
    H: GetAutomorphismKey<BE>,
    Module<BE>: GLWESwitchDegree<BE>
        + GLWERotate<BE>
        + GLWEAdd<BE>
        + GLWESub<BE>
        + GLWEShift<BE>
        + GLWENormalize<BE>
        + GLWEAutomorphism<BE>
        + CKKSCiphertextAlloc<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
{
    let n = part.n().as_usize();
    let wide = layout(n, part.base2k(), part.k() + log_g as u32);
    let mut root = module.ckks_ciphertext_alloc_from_glwe_infos(&wide);
    module.glwe_switch_degree(&mut root, part);
    module.glwe_rsh_assign(log_g, &mut root, scratch);
    let mut nodes = vec![root];
    let mut image = module.ckks_ciphertext_alloc_from_glwe_infos(&wide);
    let mut difference = module.ckks_ciphertext_alloc_from_glwe_infos(&wide);
    for (level, p) in sparse_split_galois_elements(n, log_g).enumerate() {
        let key = automorphisms
            .get_automorphism_key(p, wide.k)
            .map_err(|source| CKKSCompositionError::automorphism_key_lookup("ckks_unfold", p, wide.k.into(), source))?;
        let mut odds = Vec::with_capacity(nodes.len());
        for node in &mut nodes {
            module.glwe_automorphism(&mut image, node, &key, scratch);
            module.glwe_sub(&mut difference, node, &image);
            if level + 1 < log_g {
                module.glwe_normalize_assign(&mut difference, scratch);
            }
            let mut odd = module.ckks_ciphertext_alloc_from_glwe_infos(&wide);
            module.glwe_rotate(-(1 << level), &mut odd, &difference);
            odds.push(odd);
            module.glwe_add_assign(node, &image);
            if level + 1 < log_g {
                module.glwe_normalize_assign(node, scratch);
            }
        }
        nodes.extend(odds);
    }
    Ok(nodes
        .iter()
        .map(|node| {
            let mut leaf = module.ckks_ciphertext_alloc_from_glwe_infos(part);
            module.glwe_normalize(&mut leaf, node, scratch);
            leaf.set_meta(part.meta());
            leaf
        })
        .collect())
}

/// Checks that `cts`, the inputs of a fold or the outputs of an unfold labeled
/// like them, are a nonempty rank-1 batch sharing one layout, scale and sparsity,
/// and returns the number `g` of packed ciphertexts merged into a ciphertext of
/// `degree`, which needs a ring switch when it exceeds one.
fn validate_fold<BE, R>(
    op: &'static str,
    module: &Module<BE>,
    cts: &[CKKSCiphertextOwned<BE, R>],
    degree: usize,
    ring_switch: bool,
) -> Result<usize>
where
    BE: Backend,
    R: FoldRing<BE>,
    Module<BE>: ModuleN,
{
    crate::ckks_ensure_operand!(op, !cts.is_empty(), "a fold needs at least one ciphertext");
    let head = &cts[0];
    for ct in cts {
        validate_storage_capacity("fold ciphertext", ct).map_err(|e| invalid_operand(op, e))?;
        crate::ckks_ensure_operand!(
            op,
            ct.base2k().as_usize() <= <BE::ZnxWord as ZnxWord>::BITS - 2,
            "ciphertext radix exceeds the backend limit"
        );
    }
    crate::ckks_ensure_operand!(op, head.rank().as_usize() == 1, "folding supports rank-1 ciphertexts only");
    crate::ckks_ensure_operand!(op, head.log_delta() <= head.k().as_usize(), "the scale exceeds the width");
    crate::ckks_ensure_operand!(
        op,
        cts.iter().all(|ct| ct.glwe_layout() == head.glwe_layout()
            && ct.log_delta() == head.log_delta()
            && ct.log_sparsity() == head.log_sparsity()),
        "a batch must share its layout, scale and sparsity"
    );
    crate::ckks_ensure_operand!(
        op,
        degree <= module.n(),
        "the fold degree {degree} exceeds the module degree {}",
        module.n()
    );
    let n = R::packed_degree(head.n().as_usize());
    crate::ckks_ensure_operand!(
        op,
        head.log_sparsity() < n.ilog2() as usize,
        "fold ciphertext sparsity exceeds its packed degree"
    );
    crate::ckks_ensure_operand!(
        op,
        degree.is_multiple_of(n),
        "the packed degree {n} must divide the fold degree {degree}"
    );
    let g = degree / n;
    crate::ckks_ensure_operand!(
        op,
        g == 1 || ring_switch,
        "merging inputs of a smaller degree needs ring-switch keys"
    );
    Ok(g)
}

/// The degree of `folded`, which its ciphertexts share.
fn folded_degree<C: GLWEInfos>(op: &'static str, folded: &[C]) -> Result<usize> {
    for ct in folded {
        validate_storage_capacity("folded ciphertext", ct).map_err(|e| invalid_operand(op, e))?;
        crate::ckks_ensure_operand!(op, ct.rank().as_usize() == 1, "folded ciphertexts must have rank 1");
    }
    let degree = folded.first().map_or(0, |ct| ct.n().as_usize());
    crate::ckks_ensure_operand!(
        op,
        degree > 0 && folded.iter().all(|ct| ct.n().as_usize() == degree),
        "a fold needs folded ciphertexts of one degree"
    );
    Ok(degree)
}

/// `key` switches inputs of `degree` up to `k` bits wide: a radix the backend holds, a gadget layout whose backend
/// view matches it, and a `max_input_k` of at least `k`.
fn validate_ring_switch_key<BE, S>(op: &'static str, name: &str, key: &S, degree: usize, k: TorusPrecision) -> Result<()>
where
    BE: Backend,
    S: GGLWEPreparedToBackendRef<BE> + GGLWEInfos,
{
    let base2k = key.base2k();
    crate::ckks_ensure_operand!(
        op,
        (1..=<BE::ZnxWord as ZnxWord>::BITS - 2).contains(&base2k.as_usize()),
        "invalid {name} radix"
    );
    validate_gadget_backend_view(
        name,
        key,
        &key.to_backend_ref(),
        degree,
        base2k,
        k.as_usize().div_ceil(base2k.as_usize()),
    )
    .map_err(|e| invalid_operand(op, e))?;
    crate::ckks_ensure_operand!(
        op,
        k <= key.gglwe_layout().max_input_k(),
        "the input is wider than the {name}'s max_input_k"
    );
    Ok(())
}

fn layout(n: usize, base2k: Base2K, k: TorusPrecision) -> GLWELayout {
    GLWELayout {
        n: n.into(),
        base2k,
        k,
        rank: Rank(1),
    }
}

/// Writes `Σ X^shift·src(X^g)` into `dst`, whose degree is `g` times that of each
/// `src`; all share the radix and precision of `dst`.
fn merge<'s, BE, D, S>(
    module: &Module<BE>,
    dst: &mut D,
    srcs: impl IntoIterator<Item = (i64, &'s S)>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend,
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWESwitchDegree<BE>
        + GLWERotate<BE>
        + GLWEAdd<BE>
        + GLWENormalize<BE>,
    GLWE<BE::OwnedBuf, BE::ZnxWord>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
    D: GLWEToBackendMut<BE> + GLWEInfos,
    S: GLWEToBackendRef<BE> + GLWEInfos + 's,
{
    let mut embedded = None;
    let mut shifted = None;
    // Dense masks can overlap and be correlated. Each digit contributes at most 2^(base2k - 1).
    let headroom = BE::ZnxWord::BITS - 1 - dst.base2k().as_usize();
    let limit = 1usize << headroom.min(usize::BITS as usize - 1);
    let mut terms = 0;
    for (shift, src) in srcs {
        if terms == 0 && shift == 0 {
            module.glwe_switch_degree(dst, src);
            // Even a single canonical term can contain the positive half-radix endpoint.
            dst.set_canonical(false);
            terms = 1;
            continue;
        }
        if terms == limit {
            module.glwe_normalize_assign(dst, scratch);
            terms = 1;
        }
        let shifted = shifted.get_or_insert_with(|| module.glwe_alloc_from_infos(dst));
        if src.n() == dst.n() {
            module.glwe_rotate(shift, shifted, src);
        } else {
            let embedded = embedded.get_or_insert_with(|| module.glwe_alloc_from_infos(dst));
            module.glwe_switch_degree(embedded, src);
            module.glwe_rotate(shift, shifted, embedded);
        }
        if terms == 0 {
            module.glwe_switch_degree(dst, shifted);
        } else {
            module.glwe_add_assign(dst, shifted);
        }
        terms += 1;
    }
}

/// Writes the component of `src` at `X^j`, `X^(-j)·src` restricted to `X^g`, into
/// `dst` of `1/g` its degree. The kept coefficients are copies, so `dst` inherits
/// the canonical flag of `src`.
fn extract<BE, D, S>(module: &Module<BE>, dst: &mut D, src: &S, j: usize)
where
    BE: Backend,
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWESwitchDegree<BE> + GLWERotate<BE>,
    GLWE<BE::OwnedBuf, BE::ZnxWord>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
    D: GLWEToBackendMut<BE> + GLWEInfos,
    S: GLWEToBackendRef<BE> + GLWEInfos,
{
    let mut shifted = module.glwe_alloc_from_infos(src);
    module.glwe_rotate(-(j as i64), &mut shifted, src);
    module.glwe_switch_degree(dst, &shifted);
    dst.set_canonical(src.to_backend_ref().is_canonical());
}
