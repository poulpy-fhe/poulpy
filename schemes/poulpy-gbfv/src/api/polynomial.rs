//! Public GBFV polynomial evaluation.

use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, Parity};
use poulpy_hal::layouts::ScratchArena;

use crate::{
    layouts::{GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPolynomialPrepared, SetGBFVInfos},
    oep::{GBFVAddImpl, GBFVMulImpl},
};

/// Homomorphic evaluation of polynomials with integer coefficients.
///
/// A polynomial `f(x) = sum_i c_i x^i` is precomputed once, offline, by
/// [`Self::gbfv_polynomial_prepare_host`] into a [`GBFVPolynomialPrepared`] for one plaintext
/// modulus `t`: its coefficients are split into baby steps of `2^ceil(bit_len(deg) / 2)` powers,
/// and each non-zero coefficient is reduced modulo `t` and prepared as a multiplier on the
/// backend, its flattened representative, or scaled onto the torus as the constant term of a
/// block. [`Self::gbfv_polynomial_evaluate`] then evaluates `f` at a ciphertext with the core
/// BSGS engine: the powers of `x` it reads, each of depth `ceil(log2(power))`; each baby step
/// a sum of powers times their precomputed coefficients; and the giant steps as a binary tree
/// that prepares each giant power once per level with `t` in it. Its depth is
/// `ceil(log2(deg + 1))`. A polynomial of parity [`Parity::Odd`] or [`Parity::Even`] reads
/// only the powers of its parity in the baby steps.
///
/// The evaluation is a composition of the GBFV operations, each of which a backend
/// implements, so it has no extension point of its own. Its intermediates, the powers and the
/// baby steps, are allocated, as in the CKKS evaluation.
///
/// # Errors
///
/// The precomputation refuses, before allocating, a plaintext modulus not prepared, a
/// polynomial of degree below 1, coefficients that break the parity, a coefficient wider than
/// the plaintexts the plaintext modulus is prepared for (`|c| > 2^(pt_k - 2)`), and an arena
/// below its query. The evaluation refuses, before writing, a ciphertext without a plaintext
/// modulus, a destination of another degree, `base2k` or rank, a plaintext modulus not
/// prepared, prepared for another layout than the ciphertext's or another modulus than it
/// records, a polynomial precomputed for another plaintext modulus, and an arena below its
/// query, and returns the errors of the operations it runs, such as a tensor key that does not
/// cover a product.
pub trait GBFVPolynomialOps<BE: GBFVMulImpl + GBFVAddImpl> {
    /// Scratch of [`Self::gbfv_polynomial_prepare_host`] through `ptxt_mod`.
    fn gbfv_polynomial_prepare_host_tmp_bytes(&self, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize;

    /// Precomputes `f(x) = sum_i coeffs[i] x^i`, of parity `parity`, for its evaluation at the
    /// ciphertexts of the layout and plaintext modulus of `ptxt_mod`.
    fn gbfv_polynomial_prepare_host(
        &self,
        coeffs: &[IBig],
        parity: Parity,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVPolynomialPrepared<BE>>;

    /// Scratch of [`Self::gbfv_polynomial_evaluate`] for a destination of the layout of
    /// `res_infos`, a ciphertext of the layout of `x_infos` and the tensor key of `tsk`.
    fn gbfv_polynomial_evaluate_tmp_bytes<R, A, T>(
        &self,
        res_infos: &R,
        x_infos: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        T: GGLWEInfos;

    /// Computes `dst = f(x)`, `f` precomputed for the plaintext modulus of `x` and `ptxt_mod`,
    /// prepared for the layout of `x`, relinearized with `tsk`.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_polynomial_evaluate<D, A, H>(
        &self,
        dst: &mut D,
        x: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetTensorKey<BE> + GGLWEInfos;
}
