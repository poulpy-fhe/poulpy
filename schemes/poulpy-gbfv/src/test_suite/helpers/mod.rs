//! Fixtures shared by the noise and parity suites: the test encoders and, per family, the host models, the keys and
//! each operation run on exactly its own query through core's scratch helpers.

pub(crate) mod add;
pub(crate) mod automorphism;
pub(crate) mod bootstrapping;
pub(crate) mod bootstrapping_n14;
pub(crate) mod encoding;
pub(crate) mod encryption;
pub(crate) mod grid;
pub(crate) mod inner_product;
pub(crate) mod keys;
pub(crate) mod linear_transformation;
pub(crate) mod mod_switch;
pub(crate) mod mul;
pub(crate) mod polynomial_evaluation;
pub(crate) mod scaled_trace;

use dashu_int::{UBig, fast_div::ConstDivisor};
use poulpy_hal::layouts::Module;

use crate::{
    layouts::{GBFVBatchEncoder, GBFVPlaintextModulus},
    oep::GBFVEncodingImpl,
};

/// Plaintext digit widths the tests run at.
pub(crate) const BASE2K: [usize; 2] = [17, 50];

/// `X^32 - 2` at degree 512, as in the Magma reference parameters, of characteristic `2^16 + 1`.
pub(crate) fn magma_modulus() -> GBFVPlaintextModulus {
    let mut coeffs: Vec<i64> = vec![0; 512];
    coeffs[0] = -2;
    coeffs[32] = 1;
    GBFVPlaintextModulus::new(&coeffs).expect("valid plaintext modulus")
}

/// `w^k mod m`.
pub(crate) fn pow_mod(w: &UBig, k: &UBig, m: &UBig) -> UBig {
    ConstDivisor::new(m.clone()).reduce(w.clone()).pow(k).residue()
}

/// The encoder of the Magma modulus with `e = 3` and `n = 512`.
pub(crate) fn magma_encoder<BE: GBFVEncodingImpl>(module: &Module<BE>) -> GBFVBatchEncoder<BE> {
    GBFVBatchEncoder::new(module, &magma_modulus(), 3, 9).expect("valid encoder parameters")
}

/// The encoder of `t = 29 * 2^57 + 1` with `e = 3` and `n = 64`: `p^e` has 186 bits.
pub(crate) fn wide_encoder<BE: GBFVEncodingImpl>(module: &Module<BE>) -> GBFVBatchEncoder<BE> {
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).expect("valid plaintext modulus");
    GBFVBatchEncoder::new(module, &t, 3, 6).expect("valid encoder parameters")
}
