use crate::{CKKSCtBounds, CKKSResult, SetCKKSInfos, polynomial::EncodedFactoredPolynomial};
use poulpy_core::layouts::{GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, IntPolyInfos};
use poulpy_hal::layouts::{Backend, Ring, ScratchArena, Standard};
/// Evaluation of a checked factored polynomial, whose constants are pre-encoded plaintexts, on one or more
/// ciphertexts.
///
/// # Metadata
///
/// Each step inherits the scale, capacity, slots and sparsity of its selected CKKS operations. A zero step, which
/// selects none, takes its seed's scale, slots, slot layout and sparsity at the smaller of the seed's and its
/// destination's `k`. The intermediate values take the layout and metadata of the first input; the last step writes the
/// result at its width. Inputs have a common degree and slot layout.
///
/// # Errors
///
/// Before anything is written: `InvalidOperand` for a wrong number of inputs, inputs of another degree, rank, radix or
/// slot layout than the first, a result of another degree or rank than the inputs or of a degree the module does not
/// serve, or constants of another slot layout, `PlaintextBase2KMismatch` for a constant of another radix than the
/// inputs, `PlaintextDegreeMismatch` for a constant of a degree that does not embed in the inputs',
/// `MultiplicationPrecisionUnderflow` for a product the budgets its operands carry through the program cannot pay,
/// `MissingRelinearizationKey` or `RelinearizationKeyTooNarrow` for a program with a product when `tsk` holds no key
/// at the widest width a product decomposes, and `Internal` for an arena below
/// [`Self::ckks_eval_poly_factored_tmp_bytes`], sized with that key. Then each step propagates its selected
/// operation's refusals, the capacity of a destination narrower than its value included, which can come after `res`
/// is written: `res` is untouched only on the first refusals.
pub trait CKKSFactoredPolynomialEvaluationOps<BE: Backend, Rg: Ring = Standard> {
    /// Sizes the simultaneously live temporaries, at the layout of the first input, the prepared right operands and, on
    /// a replicated layout, the left operands of the values the weighted sums read, at the widest input allocation, and
    /// the largest selected operation.
    fn ckks_eval_poly_factored_tmp_bytes<R, A, P, T>(
        &self,
        res: &R,
        a: &[&A],
        poly: &EncodedFactoredPolynomial<'_, P>,
        tsk: &T,
    ) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        P: CKKSCtBounds + IntPolyInfos,
        T: GGLWEInfos;
    /// Evaluates the program on its ordered inputs. Coefficient plaintexts stay on the backend.
    fn ckks_eval_poly_factored<R, A, P, H>(
        &self,
        res: &mut R,
        a: &[&A],
        poly: &EncodedFactoredPolynomial<'_, P>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> CKKSResult<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos,
        H: GetTensorKey<BE, Rg>;
}
