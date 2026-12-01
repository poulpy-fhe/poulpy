use anyhow::Result;
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena};

use crate::{
    GLWEFactoredEvaluation, GLWEFactoredOps, GLWEFactoredPrepare,
    layouts::{EncodedFactoredPolynomial, GLWEToBackendRef, GetTensorKey},
    oep::GLWEFactoredEvaluationImpl,
};

impl<BE: Backend + GLWEFactoredEvaluationImpl<Rg>, Rg: Ring> GLWEFactoredEvaluation<BE, Rg> for Module<BE> {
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
        H: GetTensorKey<BE, Rg>,
    {
        BE::glwe_eval_factored::<Ops, R, A, V, P, H>(self, res, inputs, temporaries, prepared, program, ops, tsk, scratch)
    }
}
