//! Fixtures shared by the noise and parity suites: scratch arenas of exactly a query, the test encoders and, per
//! family, the host models, the keys and each operation run on its own query.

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

use std::marker::PhantomData;

use anyhow::Result;
use dashu_int::{UBig, fast_div::ConstDivisor};
use poulpy_hal::layouts::{Backend, Module, ScratchArena, ScratchOwned};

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

/// Runs with exactly `bytes` accessible poisoned scratch bytes, surrounded by guards it
/// asserts untouched, and reports whether the accessible bytes end zero.
fn scratch_run<BE: Backend, T>(bytes: usize, run: impl FnOnce(&mut ScratchArena<'_, BE>) -> T) -> (T, bool) {
    let guard: usize = BE::scratch_aligned(64);
    let mut owned: ScratchOwned<BE> = ScratchOwned::<BE> {
        data: BE::from_host_bytes(&vec![0xA5; guard + bytes + guard]),
        _phantom: PhantomData,
    };
    let result: T = {
        let (_, rest) = owned.arena().split_at(guard);
        let (mut exact, _) = rest.split_at(bytes);
        assert_eq!(exact.available(), bytes);
        run(&mut exact)
    };
    let host: Vec<u8> = BE::to_host_bytes(&owned.data);
    assert!(host[..guard].iter().all(|v| *v == 0xA5), "scratch prefix overwritten");
    assert!(
        host[guard + bytes..guard + bytes + guard].iter().all(|v| *v == 0xA5),
        "scratch suffix overwritten"
    );
    (result, host[guard..guard + bytes].iter().all(|v| *v == 0))
}

/// Runs with exactly `bytes` accessible poisoned scratch bytes, surrounded by guards.
pub(crate) fn with_scratch<BE: Backend, T>(bytes: usize, run: impl FnOnce(&mut ScratchArena<'_, BE>) -> T) -> T {
    scratch_run(bytes, run).0
}

/// As [`with_scratch`], for an operation handling a secret: once it succeeds, every
/// accessible byte is zero.
pub(crate) fn with_wiped_scratch<BE: Backend, T>(
    bytes: usize,
    run: impl FnOnce(&mut ScratchArena<'_, BE>) -> Result<T>,
) -> Result<T> {
    let (result, wiped): (Result<T>, bool) = scratch_run(bytes, run);
    assert!(result.is_err() || wiped, "the operation left data in its scratch");
    result
}
