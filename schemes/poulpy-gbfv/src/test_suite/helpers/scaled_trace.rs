//! Scaled traces on exactly their query, the subrings they are run onto and the projection they are checked
//! against.

use std::collections::HashMap;

use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::{
    layouts::{Degree, GLWEAutomorphismKeyPrepared, GLWEInfos},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::GBFVScaledTraceOps,
    layouts::{GBFVCiphertextOwned, GBFVPlaintextModulus},
    oep::GBFVScaledTraceImpl,
    test_suite::helpers::{Host, TestLayouts, encryption::CiphertextState},
};

/// Scaled traces of the tests and their query.
pub(crate) trait ScaledTraceTestOps<BE: Backend> {
    /// Writes the scaled trace of `a` onto the subring of degree `subring_n` into `dst`, in an arena of
    /// `bytes`, or of exactly its query.
    fn scaled_trace(
        &self,
        subring_n: usize,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
        bytes: Option<usize>,
    ) -> Result<()>
    where
        BE: GBFVScaledTraceImpl;

    /// Replaces `dst` by its scaled trace onto the subring of degree `subring_n`, in an arena of
    /// exactly its query.
    fn scaled_trace_assign(
        &self,
        subring_n: usize,
        dst: &mut GBFVCiphertextOwned<BE>,
        keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
    ) -> Result<()>
    where
        BE: GBFVScaledTraceImpl;

    /// The query of the scaled trace of `a` into `dst` with the automorphism keys of the tests, which
    /// all share the layout of [`TestLayouts::automorphism_key`].
    fn scaled_trace_bytes(&self, dst: &GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>) -> usize
    where
        BE: GBFVScaledTraceImpl;
}

impl<BE: Backend> ScaledTraceTestOps<BE> for Module<BE> {
    fn scaled_trace(
        &self,
        subring_n: usize,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
        bytes: Option<usize>,
    ) -> Result<()>
    where
        BE: GBFVScaledTraceImpl,
    {
        let bytes: usize = bytes.unwrap_or_else(|| self.scaled_trace_bytes(dst, a));
        CiphertextState::unchanged::<BE, _>(&[a], || {
            with_scratch::<BE, _>(bytes, |scratch| {
                self.gbfv_scaled_trace(Degree(subring_n as u32), dst, a, keys, scratch)
            })
        })
    }

    fn scaled_trace_assign(
        &self,
        subring_n: usize,
        dst: &mut GBFVCiphertextOwned<BE>,
        keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
    ) -> Result<()>
    where
        BE: GBFVScaledTraceImpl,
    {
        let bytes: usize = self.scaled_trace_bytes(dst, dst);
        with_scratch::<BE, _>(bytes, |scratch| {
            self.gbfv_scaled_trace_assign(Degree(subring_n as u32), dst, keys, scratch)
        })
    }

    fn scaled_trace_bytes(&self, dst: &GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>) -> usize
    where
        BE: GBFVScaledTraceImpl,
    {
        self.gbfv_scaled_trace_tmp_bytes(dst, a, &TestLayouts::automorphism_key(&a.glwe_layout()))
    }
}

impl Host {
    /// `a` projected onto the subring of degree `subring_n`: its coefficients at the multiples of
    /// `a.len() / subring_n`, the others zero.
    pub(crate) fn project_subring(a: &[IBig], subring_n: usize) -> Vec<IBig> {
        let step: usize = a.len() / subring_n;
        a.iter()
            .enumerate()
            .map(|(i, c)| if i % step == 0 { c.clone() } else { IBig::ZERO })
            .collect()
    }

    /// The subring degrees of the scaled trace tests for `t`: from the degree of `t` up to the ring's.
    pub(crate) fn scaled_trace_subrings(t: &GBFVPlaintextModulus, n: usize) -> Vec<usize> {
        [1, 2, 16, 64, n].into_iter().filter(|&d| d >= t.n() && d <= n).collect()
    }
}
