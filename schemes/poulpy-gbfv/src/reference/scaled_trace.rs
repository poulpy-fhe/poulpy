//! Reference GBFV scaled trace, composed of core operations.
//!
//! The scaled trace onto the subring of degree `d` is the core normalized trace over the levels
//! `log2(d)..log2(N)`, forward: each level divides the ciphertext by 2 on the torus, then adds
//! its Galois conjugate, Magma's `RevScaledTrace`.
//!
//! It uses automorphisms that naturally also occur in SlotToCoeff / CoeffToSlot to enable
//! overlap: level `i` applies `X -> X^(5^(2^(i - 1)))` (and level 0, for `d = 1`, the
//! conjugation `X -> X^-1`).

use std::ops::Range;

use anyhow::Result;
use poulpy_core::{
    GLWECopy, GLWETrace,
    layouts::{Degree, GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, LWEInfos, TorusPrecision},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, ScratchArena},
};

use crate::layouts::{
    GBFVInfos, SetGBFVInfos,
    validation::{check_automorphism_key, check_scaled_trace_operands, check_scratch, scaled_trace_levels},
};

/// Reference bodies of [`GBFVScaledTraceImpl`](crate::oep::GBFVScaledTraceImpl), which
/// [`impl_gbfv_scaled_trace_reference_full!`](crate::impl_gbfv_scaled_trace_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVScaledTraceReference<BE: Backend<ZnxWord = i64>> {
    /// The Galois elements of the core trace over the levels of the subring of degree
    /// `subring_n` of a degree-`n` ciphertext, forward, in the order it applies them.
    fn gbfv_scaled_trace_galois_elements_reference(&self, n: Degree, subring_n: Degree) -> Vec<i64>
    where
        Self: GLWETrace<BE>,
    {
        let levels: Range<usize> = scaled_trace_levels(n.as_usize(), subring_n.as_usize())
            .unwrap_or_else(|e| panic!("gbfv_scaled_trace_galois_elements: {e}"));
        self.glwe_trace_galois_elements(n, levels, false)
    }

    /// Scratch of [`Self::gbfv_scaled_trace_reference`] and
    /// [`Self::gbfv_scaled_trace_assign_reference`]: the larger of the core trace, into the
    /// destination or in place, and the copy an empty trace is.
    fn gbfv_scaled_trace_tmp_bytes_reference<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
        Self: GLWETrace<BE> + GLWECopy<BE>,
    {
        self.glwe_trace_tmp_bytes(res_infos, a_infos, key_infos)
            .max(self.glwe_trace_assign_tmp_bytes(res_infos, key_infos))
            .max(self.glwe_copy_tmp_bytes(res_infos, a_infos))
    }

    /// Writes the scaled trace of `a` onto the subring of degree `subring_n` into `dst`: the core
    /// `glwe_trace` over the levels `log2(subring_n)..log2(N)`, forward and normalized, its keys
    /// read at the larger of the precisions of `a` and `dst`, at which it copies `a` before
    /// tracing. `dst` records `t` and no noise estimate. Refuses, before writing, the operands
    /// [`GBFVScaledTraceOps::gbfv_scaled_trace`](crate::api::GBFVScaledTraceOps::gbfv_scaled_trace)
    /// documents.
    fn gbfv_scaled_trace_reference<D, A, H>(
        &self,
        subring_n: Degree,
        dst: &mut D,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetAutomorphismKey<BE>,
        Self: ModuleN + GLWETrace<BE> + GLWECopy<BE>,
    {
        const OP: &str = "gbfv_scaled_trace";
        let (recorded, levels) = check_scaled_trace_operands(OP, self.n(), &*dst, a, subring_n)?;
        let recorded = recorded.clone();
        let width: TorusPrecision = a.k().max(dst.k());
        let galois: Vec<i64> = self.glwe_trace_galois_elements(dst.n(), levels.clone(), false);
        let mut bytes: usize = self.glwe_copy_tmp_bytes(&*dst, a);
        for &g in &galois {
            let key = check_automorphism_key(OP, &*dst, keys, g, width)?;
            bytes = bytes.max(self.gbfv_scaled_trace_tmp_bytes_reference(&*dst, a, &key));
        }
        check_scratch(OP, bytes, scratch.available())?;
        self.glwe_trace(dst, levels, false, true, a, keys, scratch);
        dst.set_noise(None);
        dst.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Replaces `dst` by its scaled trace onto the subring of degree `subring_n`: the core
    /// `glwe_trace_assign` over the levels `log2(subring_n)..log2(N)`, forward and normalized,
    /// its keys read at the precision of `dst`. `dst` keeps its plaintext modulus and no noise
    /// estimate. Refuses, before writing, the operands
    /// [`GBFVScaledTraceOps::gbfv_scaled_trace_assign`](crate::api::GBFVScaledTraceOps::gbfv_scaled_trace_assign)
    /// documents.
    fn gbfv_scaled_trace_assign_reference<D, H>(
        &self,
        subring_n: Degree,
        dst: &mut D,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        H: GetAutomorphismKey<BE>,
        Self: ModuleN + GLWETrace<BE> + GLWECopy<BE>,
    {
        const OP: &str = "gbfv_scaled_trace_assign";
        let (_, levels) = check_scaled_trace_operands(OP, self.n(), &*dst, &*dst, subring_n)?;
        let galois: Vec<i64> = self.glwe_trace_galois_elements(dst.n(), levels.clone(), false);
        let mut bytes: usize = 0;
        for &g in &galois {
            let key = check_automorphism_key(OP, &*dst, keys, g, dst.k())?;
            bytes = bytes.max(self.glwe_trace_assign_tmp_bytes(&*dst, &key));
        }
        check_scratch(OP, bytes, scratch.available())?;
        self.glwe_trace_assign(dst, levels, false, true, keys, scratch);
        dst.set_noise(None);
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVScaledTraceReference<BE> for Module<BE> {}
