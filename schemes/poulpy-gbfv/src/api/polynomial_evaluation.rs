//! Public GBFV polynomial evaluation.

use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::{
    GLWEPlaintextBytesOf,
    layouts::{
        Degree, GGLWEInfos, GLWEInfos, GLWEPlaintextAlloc, GLWEPlaintextLayout, GetTensorKey, LWEInfos, ModuleCoreAlloc, Parity,
        TorusPrecision,
    },
};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Backend, PrepareHint, ScratchArena},
};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
    GBFVPlaintextToBackendRef, GBFVPolynomialPrepared,
    polynomial_prepared::{polynomial_degree, polynomial_log_split},
};

/// Homomorphic evaluation of polynomials with integer coefficients.
///
/// A polynomial `f(x) = sum_i c_i x^i` with integer coefficients, composed with an optional
/// ring element `el`, is precomputed once, offline, by [`GBFVPolynomialPreparedFactory::gbfv_polynomial_prepare_host`]
/// into a [`GBFVPolynomialPrepared`] of `el f(x)` for one plaintext modulus `t`: its
/// coefficients are split into baby steps of `2^s` powers, `s` the depth-optimal split of the CKKS
/// evaluation (`SplitStrategy::MinDepth`), and each
/// non-zero product `el c_i` is reduced modulo `t` and prepared as a multiplier on the
/// backend, its flattened representative, or scaled onto the torus as the constant term of a
/// block. So a constant `el` folds into the evaluation at no online cost.
/// [`Self::gbfv_polynomial_eval`] then evaluates `f` at a ciphertext with the core
/// BSGS engine: the powers of `x` it reads, each of depth `ceil(log2(power))`; each baby step
/// a sum of powers times their precomputed coefficients; and the giant steps as a binary tree
/// that prepares each giant power once per level with `t` in it. Its depth is
/// `ceil(log2(deg + 1))`. A polynomial of parity [`Parity::Odd`] or [`Parity::Even`] reads
/// only the powers of its parity in the baby steps.
///
/// Both operations go through the extension point
/// [`GBFVPolynomialEvaluationImpl`](crate::oep::GBFVPolynomialEvaluationImpl), whose reference, selected with
/// [`impl_gbfv_polynomial_evaluation_reference_full!`](crate::impl_gbfv_polynomial_evaluation_reference_full),
/// composes the GBFV operations through the selected backend with the core BSGS engine. The
/// intermediates of the evaluation, the powers and the baby steps, are allocated, as in the CKKS
/// evaluation.
///
/// # Errors
///
/// The precomputation refuses, before allocating, a plaintext modulus not prepared, a
/// polynomial of degree below 1, coefficients that break the parity, a coefficient wider than
/// the plaintexts the plaintext modulus is prepared for (`|c| > 2^(pt_k - 2)`), an `el` it
/// is not prepared for (wider than its `pt_k`, of another `base2k`, or of a degree that does not
/// divide the ciphertext degree), and an arena
/// below its query. The evaluation refuses, before writing, a ciphertext without a plaintext
/// modulus, a destination of another degree, `base2k` or rank, a plaintext modulus not
/// prepared, prepared for another layout than the ciphertext's or another modulus than it
/// records, a polynomial precomputed for another plaintext modulus, and an arena below its
/// query, and returns the errors of the operations it runs, such as a tensor key that does not
/// cover a product.
pub trait GBFVPolynomialEvaluationOps<BE: Backend> {
    /// Scratch of [`Self::gbfv_polynomial_eval`] for a destination of the layout of
    /// `res_infos`, a ciphertext of the layout of `x_infos`, the polynomial `poly`, a plaintext
    /// modulus prepared at the layout of `ptxt_mod_infos` (a prepared plaintext modulus or its
    /// layout) and the tensor key of `tsk`: the powers of `x` the evaluation of `poly` stores
    /// come from the arena.
    fn gbfv_polynomial_eval_tmp_bytes<R, A, M, T>(
        &self,
        res_infos: &R,
        x_infos: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod_infos: &M,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos;

    /// Computes `res = f(x)`, `f` precomputed for the plaintext modulus of `x` and `ptxt_mod`,
    /// prepared for the layout of `x`, relinearized with `tsk`.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_polynomial_eval<D, A, H>(
        &self,
        res: &mut D,
        x: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE> + GGLWEInfos;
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
        + GLWEPlaintextBytesOf<BE>,
{
    /// The prepared polynomial of the integer coefficients `coeffs` and parity `parity` for the
    /// plaintext modulus prepared as `infos` (or its layout), holding none yet: a scaled constant
    /// term and a prepared multiplier allocated for each non-zero coefficient, which
    /// [`Self::gbfv_polynomial_prepare_host`] fills.
    fn gbfv_polynomial_prepared_alloc_from_infos<A>(
        &self,
        coeffs: &[IBig],
        parity: Parity,
        infos: &A,
    ) -> GBFVPolynomialPrepared<BE>
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        GBFVPolynomialPrepared::alloc_from_infos(self, coeffs, parity, infos)
    }

    /// Bytes of the prepared polynomial [`Self::gbfv_polynomial_prepared_alloc_from_infos`]
    /// allocates.
    fn gbfv_polynomial_prepared_bytes_of_from_infos<A>(&self, coeffs: &[IBig], parity: Parity, infos: &A) -> usize
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        let degree: usize = polynomial_degree(coeffs);
        let base: usize = 1 << polynomial_log_split(degree, parity);
        let non_zero = |index: usize| coeffs.get(index).is_some_and(|c| *c != IBig::ZERO);
        let constants: usize = (0..=degree).step_by(base).filter(|&start| non_zero(start)).count();
        let multipliers: usize = (0..=degree).filter(|&i| i % base != 0 && non_zero(i)).count();
        let view: usize = self.glwe_plaintext_bytes_of_from_infos(&GLWEPlaintextLayout {
            n: Degree(1),
            base2k: infos.base2k(),
            k: TorusPrecision(infos.base2k().as_u32()),
        });
        let multiplier: usize =
            self.cnv_pvec_right_bytes_of(infos.n().as_usize(), 1, infos.t_layout().size(), PrepareHint::Reuse);
        constants * self.glwe_plaintext_bytes_of_from_infos(&infos.scaled_layout())
            + multipliers * multiplier
            + (degree + 1).div_ceil(base) * view
    }

    /// Scratch of [`Self::gbfv_polynomial_prepare_host`] through a plaintext modulus prepared at
    /// the layout of `ptxt_mod_infos` (a prepared plaintext modulus or its layout), for an `el`
    /// of any degree it serves.
    fn gbfv_polynomial_prepare_host_tmp_bytes<M>(&self, ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos;

    /// Precomputes `el f(x) = sum_i (el coeffs[i]) x^i` into `res`, allocated for `coeffs`, `f` the
    /// integer polynomial of coefficients `coeffs` and `el` a ring element, `1` when `None`, for
    /// its evaluation at the ciphertexts of the layout and plaintext modulus of `ptxt_mod`. Each
    /// product `el c` is formed and flattened modulo `t` here, once, on the backend. As in
    /// encryption, `el` may be any representative at most `pt_k` bits wide, of a degree dividing
    /// the ciphertext degree, standing for its embedding `X -> X^(N/n)`. `res` records `t`.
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
