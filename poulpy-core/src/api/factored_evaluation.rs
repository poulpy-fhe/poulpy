use anyhow::Result;
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena, Standard};

use crate::layouts::{EncodedFactoredPolynomial, GLWEBackendRef, GLWEToBackendRef, GetTensorKey};

/// The destination-free operations of a [`GLWEFactoredOps`] policy: prepared right operands and the end of a value.
pub trait GLWEFactoredPrepare<BE: Backend, Rg: Ring = Standard> {
    /// The slot a right operand is prepared into, once for every product that reads it.
    type Prepared;

    /// Prepares `a` into `dst` as the right operand of [`GLWEFactoredOps::mul_prepared_assign`].
    fn prepare_right(
        &self,
        module: &Module<BE>,
        dst: &mut Self::Prepared,
        a: &GLWEBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;

    /// Step value `value` has no further reader.
    fn release(&self, value: usize);
}

/// Arithmetic policy of a factored polynomial evaluation.
///
/// The schedule of [`GLWEFactoredEvaluation::glwe_eval_factored`] owns the order of the operations and the liveness of
/// the values; the policy owns every operation, the precision, normalization and metadata of its outputs. `D` is the
/// destination of a step, a temporary or the result, and `P` a plaintext of the bound tables; a step reads an input or
/// an earlier step's temporary through its [`GLWEBackendRef`]. The evaluation bounds the policy at `D = V` and at
/// `D = R`, the result, so one implementation generic over `D` serves both.
pub trait GLWEFactoredOps<BE: Backend, D, P, Rg: Ring = Standard>: GLWEFactoredPrepare<BE, Rg> {
    /// Readies a free temporary for a new value from `like`, the first input.
    fn reset(&self, dst: &mut D, like: &GLWEBackendRef<'_, BE, Rg>);

    /// `dst = a`.
    fn copy(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;

    /// `dst = 0` with the metadata of the value `seed`.
    fn zero_like(&self, module: &Module<BE>, dst: &mut D, seed: &GLWEBackendRef<'_, BE, Rg>) -> Result<()>;

    /// `dst = a²`, relinearized with `tsk`.
    fn square_into<H: GetTensorKey<BE, Rg>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE, Rg>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;

    /// `dst = dst²`, relinearized with `tsk`.
    fn square_assign<H: GetTensorKey<BE, Rg>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;

    /// `dst = a·b`, relinearized with `tsk`.
    fn mul_into<H: GetTensorKey<BE, Rg>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE, Rg>,
        b: &GLWEBackendRef<'_, BE, Rg>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;

    /// `dst = dst·b`, relinearized with `tsk`.
    fn mul_assign<H: GetTensorKey<BE, Rg>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        b: &GLWEBackendRef<'_, BE, Rg>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;

    /// `dst = dst·b`, relinearized with `tsk`, `b` from [`GLWEFactoredPrepare::prepare_right`].
    fn mul_prepared_assign<H: GetTensorKey<BE, Rg>>(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        b: &Self::Prepared,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;

    /// `dst = Σ_t operands[t]·table[coefficients[t]]` in one pass, `values[t]` the value number of `operands[t]`, the
    /// step's constant then added by [`Self::add_plaintext`]. Returning `false` leaves `dst` untouched and selects the
    /// composed sequence: [`Self::zero_like`] from the last term, [`Self::add_plaintext`] of the step's constant when it
    /// has one, then [`Self::mul_add_plaintext`] for each term in order.
    #[allow(clippy::too_many_arguments)]
    fn try_weighted_sum(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        operands: &[GLWEBackendRef<'_, BE, Rg>],
        values: &[usize],
        coefficients: &[usize],
        table: &[P],
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<bool>;

    /// `dst += a`.
    fn add_assign(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;

    /// `dst -= a`.
    fn sub_assign(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;

    /// `dst += pt`.
    fn add_plaintext(&self, module: &Module<BE>, dst: &mut D, pt: &P, scratch: &mut ScratchArena<'_, BE>) -> Result<()>;

    /// `dst += a·pt`.
    fn mul_add_plaintext(
        &self,
        module: &Module<BE>,
        dst: &mut D,
        a: &GLWEBackendRef<'_, BE, Rg>,
        pt: &P,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;

    /// `dst = dst·2^bits`.
    fn mul_pow2(&self, module: &Module<BE>, dst: &mut D, bits: u32, scratch: &mut ScratchArena<'_, BE>) -> Result<()>;

    /// Ends a step, after its factor and its updates. The result of an evaluation carries no noise estimate, so a
    /// policy whose operations can leave one clears it here.
    fn finish(&self, dst: &mut D);
}

/// Evaluation of a factored polynomial program.
pub trait GLWEFactoredEvaluation<BE: Backend, Rg: Ring = Standard> {
    /// Evaluates `program` on `inputs` into `res`, every operation supplied by `ops`.
    ///
    /// Steps run in order. A step other than a preparation and the last writes the temporary of `temporaries` that
    /// [`FactoredPolynomial::temporary`](crate::layouts::FactoredPolynomial::temporary) names: in place over the value it
    /// takes over ([`FactoredPolynomial::reuse`](crate::layouts::FactoredPolynomial::reuse)), else after
    /// [`GLWEFactoredOps::reset`] from `inputs[0]`. A preparation fills a slot of `prepared` through
    /// [`GLWEFactoredPrepare::prepare_right`], a slot no other live prepared operand holds. The last step writes `res`.
    /// A weighted sum is [`GLWEFactoredOps::try_weighted_sum`] or, when the policy declines it, the composed sequence
    /// that method names; its constant is added by [`GLWEFactoredOps::add_plaintext`] after the one-pass sum or before
    /// the first product. The updates follow the factor, then [`GLWEFactoredOps::finish`]. After its last reader, a
    /// step value is released through [`GLWEFactoredPrepare::release`]; inputs are never released. The canonical state,
    /// width and metadata of `res`, of the temporaries and of the prepared slots are those the policy's operations
    /// leave.
    ///
    /// # Errors
    ///
    /// Before any write, when `inputs` does not hold
    /// [`FactoredPolynomial::input_count`](crate::layouts::FactoredPolynomial::input_count) operands, `temporaries`
    /// holds fewer than [`FactoredPolynomial::temporaries`](crate::layouts::FactoredPolynomial::temporaries) or
    /// `prepared` fewer than
    /// [`FactoredPolynomial::prepared_operands`](crate::layouts::FactoredPolynomial::prepared_operands); then the errors
    /// of `ops`.
    #[allow(clippy::too_many_arguments)]
    fn glwe_eval_factored<Ops, R, A, V, P, H>(
        &self,
        res: &mut R,
        inputs: &[&A],
        temporaries: &mut [V],
        prepared: &mut [<Ops as GLWEFactoredPrepare<BE, Rg>>::Prepared],
        program: &EncodedFactoredPolynomial<'_, P>,
        ops: &Ops,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Ops: GLWEFactoredOps<BE, V, P, Rg> + GLWEFactoredOps<BE, R, P, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
        V: GLWEToBackendRef<BE, Rg>,
        H: GetTensorKey<BE, Rg>;
}
