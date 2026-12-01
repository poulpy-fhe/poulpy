use crate::CKKSResult as Result;
use poulpy_core::layouts::GetTensorKey;
use poulpy_hal::layouts::{Backend, Ring, ScratchArena, Standard};

use poulpy_core::layouts::{BSGSMeta, GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, SetBSGSMeta};

use crate::{CKKSCtBounds, SetCKKSInfos};

pub use poulpy_core::layouts::{BSGSPolynomialInfos, Basis, Parity, PolynomialInputTransform, PowerBasisHelper};

pub trait CKKSPolynomialEvaluationOps<BE: Backend, Rg: Ring = Standard> {
    /// Scratch bytes for [`Self::ckks_eval_poly_from_power_basis`] into `res`, `x`, the first power, standing for
    /// every power of the basis, which the evaluation refuses wider than it: the temporaries and prepared operands of
    /// the compiled program, folded or not, and its largest operation.
    fn ckks_eval_poly_from_power_basis_tmp_bytes<R, A, B, T>(&self, res: &R, x: &A, poly: &B, tsk: &T) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        B: BSGSPolynomialInfos<BE, Rg>,
        B::Coeffs: CKKSCtBounds,
        T: GGLWEInfos;

    /// Scratch bytes for [`Self::ckks_eval_poly`] of `src` into `dst`: the transformed input and the powers, carved at
    /// most at the width of `src`, beside the input transform, the population of the power basis, the evaluation from
    /// it and the final product of a transform times the input.
    fn ckks_eval_poly_tmp_bytes<R, S, B, T>(&self, dst: &R, src: &S, poly: &B, tsk: &T) -> usize
    where
        R: CKKSCtBounds,
        S: CKKSCtBounds,
        B: BSGSPolynomialInfos<BE, Rg>,
        B::Coeffs: CKKSCtBounds,
        T: GGLWEInfos;

    /// Evaluates the polynomial `poly` on the powers of `power_basis` into `res`. Each constant is a pre-encoded
    /// plaintext, real or complex.
    ///
    /// Scratch: [`Self::ckks_eval_poly_from_power_basis_tmp_bytes`].
    ///
    /// # Errors
    ///
    /// Before anything is written: `InvalidOperand` when `poly` has no baby step, an empty one or a basis other than
    /// that of `power_basis`, or when its constants are of another [slot layout](crate::SlotLayout) than the power
    /// basis, `PlaintextDegreeMismatch` for a constant whose degree does not embed into the power basis',
    /// `InvalidOperand` for a power `power_basis` lacks, of another degree or slot layout than the first or wider than
    /// it, `MultiplicationPrecisionUnderflow` for a product the powers' budgets cannot pay,
    /// `MissingRelinearizationKey` or `RelinearizationKeyTooNarrow` when the program runs a product and `tsk` holds no
    /// key at the widest width a product decomposes, and `Internal` for an arena below the query of the program it
    /// runs, with the first power standing for every power, then the refusals of
    /// [`CKKSFactoredPolynomialEvaluationOps::ckks_eval_poly_factored`](crate::api::CKKSFactoredPolynomialEvaluationOps::ckks_eval_poly_factored)
    /// before any write. Then the errors of the evaluation's products and additions
    /// (`InsufficientHomomorphicCapacity`), which can come after `res` is written: `res` is untouched only on the first
    /// refusals.
    ///
    /// # Metadata
    ///
    /// ```text
    /// log_delta_out  = log_delta of the powers
    /// log_budget_out = log_budget of the powers − poly.consumed_bits(log_delta, coefficient log_delta)
    /// k_out          = min(log_delta_out + log_budget_out, res.k)   (a narrower res drops budget)
    /// slots          = join of the powers' and every constant c's
    /// slot_layout    = the powers'
    /// log_sparsity   = min(the powers', log2(n / c.n) of every constant c), n the powers' degree
    /// canonical flag = set after an odd polynomial of one baby step summed by one dot product, or when the final copy
    ///                  into a res narrower than the evaluated value normalizes, unless the leading term is added
    ///                  after it (a last baby step of one constant, whose power the basis holds); cleared otherwise
    /// ```
    ///
    /// The slot layout of the constants picks the circuit of each baby step, both routes giving that metadata:
    /// integer constants on the full layout, plaintext products rounded once with shaping on a replicated layout.
    fn ckks_eval_poly_from_power_basis<R, B, A, G, H>(
        &self,
        res: &mut R,
        power_basis: &G,
        poly: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
        B: BSGSPolynomialInfos<BE, Rg>,
        B::Coeffs: CKKSCtBounds + GLWEToBackendRef<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + BSGSMeta,
        G: PowerBasisHelper<BE, A, Rg>,
        H: GetTensorKey<BE, Rg>;

    /// Builds the power basis internally then evaluates the polynomial.
    ///
    /// Scratch: [`Self::ckks_eval_poly_tmp_bytes`].
    ///
    /// # Errors
    ///
    /// Before any work: `InvalidOperand` when `bsgs` has no baby step or an empty one, or when its constants are of
    /// another slot layout than `src`, `PlaintextDegreeMismatch` for a constant whose degree does not embed into
    /// `src`'s, `MissingRelinearizationKey` or `RelinearizationKeyTooNarrow` for a polynomial with a product when `tsk`
    /// holds no key at the width of the square of `src`, its widest product, and `Internal` for an arena below
    /// [`Self::ckks_eval_poly_tmp_bytes`], sized with that key. Then the errors of the input transform and of
    /// the power basis' products, which write only temporaries in `scratch`, then those of
    /// [`Self::ckks_eval_poly_from_power_basis`] and, for the transforms times the input, of the
    /// final product by `src`, which can come after `dst` is written: `dst` is untouched only on the errors before
    /// the evaluation.
    ///
    /// # Metadata
    ///
    /// As [`Self::ckks_eval_poly_from_power_basis`] on the power basis of `src`, after its input
    /// transform, whose bits `bsgs.consumed_bits` counts.
    fn ckks_eval_poly<R, S, B, H>(
        &self,
        dst: &mut R,
        src: &S,
        bsgs: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
        S: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        B: BSGSPolynomialInfos<BE, Rg>,
        B::Coeffs: CKKSCtBounds + GLWEToBackendRef<BE, Rg>,
        H: GetTensorKey<BE, Rg>;
}
