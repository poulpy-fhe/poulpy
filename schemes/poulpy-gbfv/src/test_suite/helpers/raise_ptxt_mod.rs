//! Plaintext modulus raise fixtures: the test moduli and the raise on exactly its query.

use anyhow::Result;
use poulpy_core::test_suite::with_scratch;
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    layouts::{GBFVCiphertextOwned, GBFVPlaintextModulus, GBFVRaisePtxtModPrepared},
    oep::GBFVRaisePtxtModImpl,
    test_suite::helpers::{
        TestModuli, bootstrapping::square_times_unit, encoding::binomial_modulus, encryption::CiphertextState,
    },
};

/// The plaintext modulus raise of the tests.
pub(crate) trait RaisePtxtModTestOps<BE: Backend> {
    /// Raises the plaintext modulus of `a` with `raise` into `dst` through the backend's
    /// [`GBFVRaisePtxtModImpl`], in an arena of exactly its query, and checks `a` is unchanged.
    fn raise_ptxt_mod(
        &self,
        raise: &GBFVRaisePtxtModPrepared<BE>,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
    ) -> Result<()>
    where
        BE: GBFVRaisePtxtModImpl;
}

impl<BE: Backend> RaisePtxtModTestOps<BE> for Module<BE> {
    fn raise_ptxt_mod(
        &self,
        raise: &GBFVRaisePtxtModPrepared<BE>,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
    ) -> Result<()>
    where
        BE: GBFVRaisePtxtModImpl,
    {
        let bytes: usize = BE::gbfv_raise_ptxt_mod_tmp_bytes(self, &*dst, a, raise);
        CiphertextState::unchanged::<BE, _>(&[a], || {
            with_scratch::<BE, _>(bytes, |scratch| BE::gbfv_raise_ptxt_mod(self, dst, a, raise, scratch))
        })
    }
}

impl TestModuli {
    /// The pairs `(t, t_sq)` of the raise tests: the integer `2^16 + 1` and the binomial
    /// `X^32 - 2` ([`binomial_modulus`]), each with its square and with its square times the
    /// unit `1 + X + X^2` ([`square_times_unit`]), of degree 4 and 64.
    pub(crate) fn raise_ptxt_mod() -> Vec<(GBFVPlaintextModulus, GBFVPlaintextModulus)> {
        let integer: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
        let binomial: GBFVPlaintextModulus = binomial_modulus();
        vec![
            (integer.clone(), integer.square().unwrap()),
            (integer.clone(), square_times_unit(&integer, 4)),
            (binomial.clone(), binomial.square().unwrap()),
            (binomial.clone(), square_times_unit(&binomial, 64)),
        ]
    }
}
