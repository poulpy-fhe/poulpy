//! The schedule of a factored polynomial evaluation over a caller-supplied arithmetic policy.
//!
//! The schedule composes `GLWEFactoredOps` rather than HAL kernels: it orders the policy's operations over the
//! temporaries the program assigns, while the policy owns precision, normalization and metadata.

use crate::{
    api::{GLWEFactoredOps, GLWEFactoredPrepare},
    layouts::{
        EncodedFactoredPolynomial, Factor, FactorStep, FactorUpdate, FactoredPolynomial, GLWEBackendRef, GLWEToBackendRef,
        GetTensorKey,
    },
    utils::recycled,
};
use anyhow::{Result, anyhow, ensure};
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena};

/// The allocation every weighted sum lists its operands in.
type SpareOperands<'s, BE, Rg> = Vec<GLWEBackendRef<'s, BE, Rg>>;

/// Runs the steps of `encoded` in order, each into the holder the program assigns it: a temporary, written in place
/// over the value it takes over or reset from the first input, a prepared slot, or `res` for the last step. The default
/// body of [`GLWEFactoredEvaluationImpl::glwe_eval_factored`](crate::oep::GLWEFactoredEvaluationImpl::glwe_eval_factored),
/// public for counting probes, which have no reference to forward to; it carries no stability promise.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn glwe_eval_factored_derived<BE, Ops, R, A, V, P, H, Rg>(
    module: &Module<BE>,
    res: &mut R,
    inputs: &[&A],
    temporaries: &mut [V],
    prepared: &mut [<Ops as GLWEFactoredPrepare<BE, Rg>>::Prepared],
    encoded: &EncodedFactoredPolynomial<'_, P>,
    ops: &Ops,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Rg: Ring,
    Ops: GLWEFactoredOps<BE, V, P, Rg> + GLWEFactoredOps<BE, R, P, Rg>,
    A: GLWEToBackendRef<BE, Rg>,
    V: GLWEToBackendRef<BE, Rg>,
    H: GetTensorKey<BE, Rg>,
{
    let program = encoded.program();
    ensure!(
        inputs.len() == program.input_count(),
        "the program reads {} inputs, {} given",
        program.input_count(),
        inputs.len()
    );
    ensure!(
        temporaries.len() >= program.temporaries(),
        "the program needs {} temporaries, {} given",
        program.temporaries(),
        temporaries.len()
    );
    ensure!(
        prepared.len() >= program.prepared_operands(),
        "the program needs {} prepared slots, {} given",
        program.prepared_operands(),
        prepared.len()
    );
    let eval = Evaluation {
        module,
        ops,
        encoded,
        tsk,
    };
    let like = inputs[0];
    let mut spare = SpareOperands::<BE, Rg>::new();
    for (i, step) in program.steps().iter().enumerate() {
        if let Factor::PrepareRight(v) = step.factor {
            let values: Values<'_, A, V, <Ops as GLWEFactoredPrepare<BE, Rg>>::Prepared> = Values {
                program,
                inputs,
                below: &*temporaries,
                above: &[],
                prepared: &[],
            };
            ops.prepare_right(module, &mut prepared[program.holder(i)], &values.get(v), scratch)?;
        } else {
            let (below, dst, above): (&[V], Option<&mut V>, &[V]) = match program.temporary(i) {
                Some(t) => {
                    let (below, rest) = temporaries.split_at_mut(t);
                    let (dst, above) = rest.split_at_mut(1);
                    (below, Some(&mut dst[0]), above)
                }
                None => (&*temporaries, None, &[]),
            };
            let values = Values {
                program,
                inputs,
                below,
                above,
                prepared: &*prepared,
            };
            if let Some(dst) = dst {
                let in_place = program.reuse(i).is_some();
                if !in_place {
                    ops.reset(dst, &like.to_backend_ref());
                }
                eval.step(dst, in_place, step, &values, &mut spare, scratch)?;
            } else {
                eval.step(res, false, step, &values, &mut spare, scratch)?;
            }
        }
        for &v in program.release_after(i) {
            ops.release(v);
        }
    }
    Ok(())
}

struct Evaluation<'c, BE: Backend, Ops, P, H> {
    module: &'c Module<BE>,
    ops: &'c Ops,
    encoded: &'c EncodedFactoredPolynomial<'c, P>,
    tsk: &'c H,
}

/// The values a step reads: the inputs, the temporaries around its destination and the prepared slots, where the
/// program assigns them.
struct Values<'t, A, V, Pr> {
    program: &'t FactoredPolynomial,
    inputs: &'t [&'t A],
    below: &'t [V],
    above: &'t [V],
    prepared: &'t [Pr],
}

impl<'t, A, V, Pr> Values<'t, A, V, Pr> {
    fn get<BE: Backend, Rg: Ring>(&self, v: usize) -> GLWEBackendRef<'t, BE, Rg>
    where
        A: GLWEToBackendRef<BE, Rg>,
        V: GLWEToBackendRef<BE, Rg>,
    {
        let Some(step) = v.checked_sub(self.inputs.len()) else {
            return self.inputs[v].to_backend_ref();
        };
        let t = self.program.holder(step);
        if t < self.below.len() {
            self.below[t].to_backend_ref()
        } else {
            self.above[t - self.below.len() - 1].to_backend_ref()
        }
    }

    fn prepared(&self, v: usize) -> &'t Pr {
        &self.prepared[self.program.holder(v - self.inputs.len())]
    }
}

impl<BE: Backend, Ops, P, H> Evaluation<'_, BE, Ops, P, H> {
    /// Writes the factor of a step other than a preparation into `dst`, over the value `dst` holds when `in_place`,
    /// then its updates.
    fn step<D, A, V, Rg: Ring>(
        &self,
        dst: &mut D,
        in_place: bool,
        step: &FactorStep,
        values: &Values<'_, A, V, Ops::Prepared>,
        spare: &mut SpareOperands<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Ops: GLWEFactoredOps<BE, D, P, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
        V: GLWEToBackendRef<BE, Rg>,
        H: GetTensorKey<BE, Rg>,
    {
        let (module, ops, tsk) = (self.module, self.ops, self.tsk);
        match &step.factor {
            Factor::Value(v) => {
                if !in_place {
                    ops.copy(module, dst, &values.get(*v), scratch)?;
                }
            }
            Factor::Zero(v) => ops.zero_like(module, dst, &values.get(*v))?,
            Factor::Square(v) => {
                if in_place {
                    ops.square_assign(module, dst, tsk, scratch)?;
                } else {
                    ops.square_into(module, dst, &values.get(*v), tsk, scratch)?;
                }
            }
            Factor::Product(a, b) => {
                if in_place {
                    ops.mul_assign(module, dst, &values.get(*b), tsk, scratch)?;
                } else {
                    ops.mul_into(module, dst, &values.get(*a), &values.get(*b), tsk, scratch)?;
                }
            }
            Factor::PreparedProduct(a, b) => {
                if !in_place {
                    ops.copy(module, dst, &values.get(*a), scratch)?;
                }
                ops.mul_prepared_assign(module, dst, values.prepared(*b), tsk, scratch)?;
            }
            Factor::WeightedSum {
                table,
                values: terms,
                coefficients,
                constant,
            } => {
                let plaintexts = self.encoded.table(*table);
                let mut operands = recycled(std::mem::take(spare));
                operands.extend(terms.iter().map(|&v| values.get(v)));
                let fused = ops.try_weighted_sum(module, dst, &operands, terms, coefficients, plaintexts, scratch)?;
                if !fused {
                    let seed = operands.last().ok_or_else(|| anyhow!("empty weighted sum"))?;
                    ops.zero_like(module, dst, seed)?;
                }
                if let Some(c) = constant {
                    ops.add_plaintext(module, dst, &plaintexts[*c], scratch)?;
                }
                if !fused {
                    for (a, &c) in operands.iter().zip(coefficients) {
                        ops.mul_add_plaintext(module, dst, a, &plaintexts[c], scratch)?;
                    }
                }
                *spare = recycled(operands);
            }
            // The schedule fills the prepared slot.
            Factor::PrepareRight(_) => return Ok(()),
        }
        for update in &step.updates {
            match *update {
                FactorUpdate::Add(v) => ops.add_assign(module, dst, &values.get(v), scratch)?,
                FactorUpdate::Sub(v) => ops.sub_assign(module, dst, &values.get(v), scratch)?,
                FactorUpdate::AddPlaintext(pt) => ops.add_plaintext(module, dst, self.encoded.plaintext(pt), scratch)?,
                FactorUpdate::MulAddPlaintext(v, pt) => {
                    ops.mul_add_plaintext(module, dst, &values.get(v), self.encoded.plaintext(pt), scratch)?
                }
                FactorUpdate::MulPow2(bits) => ops.mul_pow2(module, dst, bits, scratch)?,
            }
        }
        ops.finish(dst);
        Ok(())
    }
}
