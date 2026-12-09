//! Public GBFV polynomial evaluation.

use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GLWEPlaintextAlloc, GetTensorKey, ModuleCoreAlloc, Parity};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Backend, ScratchArena},
};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
    GBFVPlaintextScaledBytesOf, GBFVPlaintextToBackendRef, GBFVPolynomialPrepared,
};

/// Homomorphic evaluation of polynomials with integer coefficients.
///
/// A polynomial `f(x) = sum_i c_i x^i` with integer coefficients, composed with an optional
/// ring element `el`, is precomputed once, offline, by [`GBFVPolynomialPreparedFactory::gbfv_polynomial_prepare_host`]
/// into a [`GBFVPolynomialPrepared`] of `el f(x)` for one plaintext modulus `t`: its
/// coefficients are split into baby steps by core's depth-optimal monomial decomposition
/// (`SplitStrategy::MinDepth`), blocks of `2^s` powers and, for the leading one, of fewer, and each
/// non-zero product `el c_i` is reduced modulo `t` and prepared as a multiplier on the
/// backend, its flattened representative, or scaled onto the torus as the constant term of a
/// block. So a constant `el` folds into the evaluation at no online cost.
/// [`Self::gbfv_eval_poly`] then evaluates `f` at a ciphertext `a` by core's factored
/// evaluation of its BSGS program: the powers of `a` it reads, each of depth
/// `ceil(log2(power))`; each baby step a sum of powers times their precomputed coefficients;
/// and the giant steps as a binary tree that prepares each giant power once with `t` in it. Its depth is
/// `ceil(log2(deg + 1))`. A polynomial of parity [`Parity::Odd`] or [`Parity::Even`] reads
/// only the powers of its parity in the baby steps.
///
/// Both operations go through the extension point
/// [`GBFVPolynomialEvaluationImpl`](crate::oep::GBFVPolynomialEvaluationImpl), whose reference, selected with
/// [`impl_gbfv_polynomial_evaluation_reference_full!`](crate::impl_gbfv_polynomial_evaluation_reference_full),
/// composes the GBFV operations through the selected backend with core's factored evaluation.
/// The intermediates of the evaluation, the powers, the temporaries and the prepared giant
/// powers, come from the arena.
///
/// # Errors
///
/// The evaluation refuses, before any operation, a ciphertext without a plaintext modulus, a
/// destination of another degree, `base2k` or rank, a plaintext modulus not prepared, prepared
/// for another layout than the ciphertext's or another modulus than it records, a polynomial
/// precomputed for another plaintext modulus or prepared for another degree, `base2k` or width
/// than that plaintext modulus, a tensor key that does not cover the square of `a` or differs
/// from it in `base2k` or rank, and an arena below its query, then returns the errors of the
/// operations it runs. On every error `res` is left untouched: the evaluation writes it only by
/// copying the result into it, after every operation that can refuse. The refusals of the
/// precomputation are those of [`GBFVPolynomialPreparedFactory::gbfv_polynomial_prepare_host`].
pub trait GBFVPolynomialEvaluationOps<BE: Backend> {
    /// Scratch of [`Self::gbfv_eval_poly`] for a destination of the layout of
    /// `res_infos`, a ciphertext of the layout of `a_infos`, the polynomial `poly`, a plaintext
    /// modulus prepared at the layout of `ptxt_mod_infos` (a prepared plaintext modulus or its
    /// layout) and the tensor key of `tsk`: the powers of `a` the evaluation of `poly` stores
    /// come from the arena.
    fn gbfv_eval_poly_tmp_bytes<R, A, M, T>(
        &self,
        res_infos: &R,
        a_infos: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod_infos: &M,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos;

    /// Computes `res = el f(a)` for the polynomial `poly`, precomputed by
    /// [`GBFVPolynomialPreparedFactory::gbfv_polynomial_prepare_host`] for the plaintext modulus
    /// `a` records, with `ptxt_mod` that modulus prepared for the layout of `a` and every product
    /// relinearized with `tsk`.
    fn gbfv_eval_poly<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE>;
}

/// Allocates and prepares [`GBFVPolynomialPrepared`] on a module. The preparation goes through
/// the extension point [`GBFVPolynomialEvaluationImpl`](crate::oep::GBFVPolynomialEvaluationImpl).
pub trait GBFVPolynomialPreparedFactory<BE: Backend>
where
    Self: Sized
        + CnvPVecAlloc<BE>
        + CnvPVecBytesOf
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWEPlaintextAlloc
        + GBFVPlaintextScaledBytesOf<BE>,
{
    /// The prepared polynomial of the integer coefficients `coeffs` and parity `parity` for a
    /// plaintext modulus prepared at the layout of `ptxt_mod_infos` (a prepared plaintext modulus
    /// or its layout), holding none yet: a scaled constant term and a prepared multiplier
    /// allocated for each non-zero coefficient, which [`Self::gbfv_polynomial_prepare_host`]
    /// fills.
    fn gbfv_polynomial_prepared_alloc_from_infos<M>(
        &self,
        coeffs: &[IBig],
        parity: Parity,
        ptxt_mod_infos: &M,
    ) -> GBFVPolynomialPrepared<BE>
    where
        M: GBFVPlaintextModulusPreparedInfos,
    {
        GBFVPolynomialPrepared::alloc_from_infos(self, coeffs, parity, ptxt_mod_infos)
    }

    /// Bytes of the prepared polynomial [`Self::gbfv_polynomial_prepared_alloc_from_infos`]
    /// allocates: a scaled constant term per block of the evaluation holding a non-zero one and
    /// a multiplier per other non-zero coefficient.
    ///
    /// # Panics
    ///
    /// When the count overflows `usize`.
    fn gbfv_polynomial_prepared_bytes_of_from_infos<M>(&self, coeffs: &[IBig], parity: Parity, ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos,
    {
        GBFVPolynomialPrepared::<BE>::bytes_of_from_infos(self, coeffs, parity, ptxt_mod_infos)
    }

    /// Scratch of [`Self::gbfv_polynomial_prepare_host`] of the coefficients `coeffs` through a
    /// plaintext modulus prepared at the layout of `ptxt_mod_infos` (a prepared plaintext modulus
    /// or its layout), for an `el` of any degree it serves.
    fn gbfv_polynomial_prepare_host_tmp_bytes<M>(&self, coeffs: &[IBig], ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos;

    /// Precomputes `el f(x) = sum_i (el coeffs[i]) x^i` into `res`, allocated for `coeffs`, `f` the
    /// integer polynomial of coefficients `coeffs` and `el` a ring element, `1` when `None`, for
    /// its evaluation at the ciphertexts of the layout and plaintext modulus of `ptxt_mod`. Each
    /// product `el c` is formed and flattened modulo `t` here, once, on the backend. As in
    /// encryption, `el` may be any representative at most `pt_k` bits wide, of a degree dividing
    /// the ciphertext degree, standing for its embedding `X -> X^(N/n)`. `res` records `t`.
    ///
    /// # Errors
    ///
    /// Refuses, before computing, a plaintext modulus not prepared, a polynomial of degree below
    /// 1, coefficients that break the parity `res` is allocated for, a coefficient wider than the
    /// plaintexts the plaintext modulus is prepared for (`|c| > 2^(pt_k - 2)`), a `res` allocated
    /// for other coefficients or another layout than the plaintext modulus prepares, an `el` it
    /// is not prepared for (wider than its `pt_k`, of another `base2k`, or of a degree that does
    /// not divide the ciphertext degree), and an arena below its query. On every error `res` is
    /// left untouched.
    fn gbfv_polynomial_prepare_host<P>(
        &self,
        res: &mut GBFVPolynomialPrepared<BE>,
        coeffs: &[IBig],
        el: Option<&P>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<BE>;
}
