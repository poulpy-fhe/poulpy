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
    layouts::{Degree, GGLWEInfos, GLWEInfos, GetAutomorphismKey, LWEInfos, TorusPrecision},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, ScratchArena},
};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef,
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

    /// Writes the scaled trace of `a` onto the subring of degree `subring_n` into `res`: the core
    /// `glwe_trace` over the levels `log2(subring_n)..log2(N)`, forward and normalized, its keys
    /// read at the larger of the precisions of `a` and `res`, at which it copies `a` before
    /// tracing. `res` records `t` and no noise estimate. Refuses, before writing, the operands
    /// [`GBFVScaledTraceOps::gbfv_scaled_trace`](crate::api::GBFVScaledTraceOps::gbfv_scaled_trace)
    /// documents.
    fn gbfv_scaled_trace_reference<D, A, H>(
        &self,
        subring_n: Degree,
        res: &mut D,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetAutomorphismKey<BE>,
        Self: ModuleN + GLWETrace<BE> + GLWECopy<BE>,
    {
        const OP: &str = "gbfv_scaled_trace";
        let (recorded, levels) = check_scaled_trace_operands::<BE, _, _>(OP, self.n(), &*res, a, subring_n)?;
        let recorded = recorded.clone();
        let width: TorusPrecision = a.k().max(res.k());
        let galois: Vec<i64> = self.glwe_trace_galois_elements(res.n(), levels.clone(), false);
        let mut bytes: usize = self.glwe_copy_tmp_bytes(&*res, a);
        for &g in &galois {
            let key = check_automorphism_key(OP, &*res, keys, g, width)?;
            bytes = bytes.max(self.gbfv_scaled_trace_tmp_bytes_reference(&*res, a, &key));
        }
        check_scratch(OP, bytes, scratch.available())?;
        self.glwe_trace(res, levels, false, true, a, keys, scratch);
        res.set_noise(None);
        res.set_ptxt_mod(recorded);
        Ok(())
    }

    /// Replaces `res` by its scaled trace onto the subring of degree `subring_n`: the core
    /// `glwe_trace_assign` over the levels `log2(subring_n)..log2(N)`, forward and normalized,
    /// its keys read at the precision of `res`, within the query it shares with
    /// [`Self::gbfv_scaled_trace_reference`]. `res` keeps its plaintext modulus and no noise
    /// estimate. Refuses, before writing, the operands
    /// [`GBFVScaledTraceOps::gbfv_scaled_trace_assign`](crate::api::GBFVScaledTraceOps::gbfv_scaled_trace_assign)
    /// documents.
    fn gbfv_scaled_trace_assign_reference<D, H>(
        &self,
        subring_n: Degree,
        res: &mut D,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        H: GetAutomorphismKey<BE>,
        Self: ModuleN + GLWETrace<BE> + GLWECopy<BE>,
    {
        const OP: &str = "gbfv_scaled_trace_assign";
        let (_, levels) = check_scaled_trace_operands::<BE, _, _>(OP, self.n(), &*res, &*res, subring_n)?;
        let galois: Vec<i64> = self.glwe_trace_galois_elements(res.n(), levels.clone(), false);
        let mut bytes: usize = self.glwe_copy_tmp_bytes(&*res, &*res);
        for &g in &galois {
            let key = check_automorphism_key(OP, &*res, keys, g, res.k())?;
            bytes = bytes.max(self.gbfv_scaled_trace_tmp_bytes_reference(&*res, &*res, &key));
        }
        check_scratch(OP, bytes, scratch.available())?;
        self.glwe_trace_assign(res, levels, false, true, keys, scratch);
        res.set_noise(None);
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVScaledTraceReference<BE> for Module<BE> {}
