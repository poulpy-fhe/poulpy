//! The standard ring of [`DifferentSamplingFFT64Portable`]: the core families, its in-place trace counting its calls
//! and adding an extra its query reports, and its factored evaluation counting its calls, which the CKKS probes read.
use super::carry::with_marked_bytes;
use crate::hal_impl::delegating_backend::DifferentSamplingFFT64Portable;
use poulpy_core::layouts::{
    EncodedFactoredPolynomial, Factor, FactorStep, FactorUpdate, GGLWEInfos, GLWEBackendRef, GLWEInfos, GLWEToBackendMut,
    GLWEToBackendRef, GetAutomorphismKey, GetTensorKey, LWEInfos,
};
use poulpy_core::{GLWEAutomorphism, GLWEFactoredOps, GLWEFactoredPrepare, GLWEShift, GLWETrace};
use poulpy_hal::layouts::{Module, ScratchArena, Standard};
use std::cell::Cell;
use std::ops::Range;

thread_local! {
    pub(super) static TRACE_ASSIGN_CALLS: Cell<usize> = const { Cell::new(0) };
    pub(super) static TRACE_EXTRA: Cell<usize> = const { Cell::new(0) };
    pub(super) static CORE_FACTORED_CALLS: Cell<usize> = const { Cell::new(0) };
}

poulpy_core::impl_ggsw_conversion_reference_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_decompression_reference_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_decryption_reference_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_encryption_reference_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_operations_reference_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_preparation_reference_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_secret_reference_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_gglwe_external_product_derived_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_gglwe_keyswitch_derived_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_ggsw_external_product_derived_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_ggsw_keyswitch_derived_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_automorphism_reference_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_glwe_external_product_reference_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_glwe_keyswitch_reference_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_glwe_linear_transformation_reference_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_glwe_tensoring_reference_full!(DifferentSamplingFFT64Portable, Standard);
poulpy_core::impl_gglwe_product_digits_strided_reference_full!(DifferentSamplingFFT64Portable, Standard);

// The derived body is crate-private to core, so the override runs its same-radix steps, the only ones the probes take.
unsafe impl poulpy_core::oep::GLWETraceImpl<Standard> for DifferentSamplingFFT64Portable {
    fn glwe_trace_assign_tmp_bytes<A, K>(module: &Module<Self>, a_infos: &A, key_infos: &K) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        TRACE_EXTRA.get()
            + GLWEShift::<Self, Standard>::glwe_shift_tmp_bytes(module, a_infos.size()).max(
                GLWEAutomorphism::<Self, Standard>::glwe_automorphism_tmp_bytes(module, a_infos, a_infos, key_infos),
            )
    }

    fn glwe_trace_assign<R, H>(
        module: &Module<Self>,
        res: &mut R,
        levels: Range<usize>,
        reverse: bool,
        normalize: bool,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Standard> + GLWEInfos,
        H: GetAutomorphismKey<Self, Standard>,
    {
        TRACE_ASSIGN_CALLS.set(TRACE_ASSIGN_CALLS.get() + 1);
        with_marked_bytes(TRACE_EXTRA.get(), scratch, |scratch| {
            for p in GLWETrace::<Self, Standard>::glwe_trace_galois_elements(module, res.n(), levels, reverse) {
                let key = keys.get_automorphism_key(p, res.k()).unwrap();
                assert_eq!(res.base2k(), key.base2k(), "the counted trace runs at the keys' radix only");
                if normalize {
                    module.glwe_rsh_assign(1, res, scratch);
                }
                module.glwe_automorphism_add_assign(res, &key, scratch);
            }
        });
        res.set_noise(None);
    }
}

/// The values a step reads: the inputs and the temporaries around its destination.
struct Values<'t, A, V> {
    inputs: &'t [&'t A],
    below: &'t [V],
    above: &'t [V],
}

impl<'t, A, V> Values<'t, A, V>
where
    A: GLWEToBackendRef<DifferentSamplingFFT64Portable, Standard>,
    V: GLWEToBackendRef<DifferentSamplingFFT64Portable, Standard>,
{
    fn get(&self, temporary: impl Fn(usize) -> usize, v: usize) -> GLWEBackendRef<'t, DifferentSamplingFFT64Portable, Standard> {
        let Some(step) = v.checked_sub(self.inputs.len()) else {
            return self.inputs[v].to_backend_ref();
        };
        let t = temporary(step);
        if t < self.below.len() {
            self.below[t].to_backend_ref()
        } else {
            self.above[t - self.below.len() - 1].to_backend_ref()
        }
    }
}

/// The factor and updates of a step other than a preparation into `dst`, over the value it holds when `in_place`.
#[allow(clippy::too_many_arguments)]
fn step_into<Ops, D, A, V, P, H>(
    module: &Module<DifferentSamplingFFT64Portable>,
    ops: &Ops,
    dst: &mut D,
    in_place: bool,
    step: &FactorStep,
    encoded: &EncodedFactoredPolynomial<'_, P>,
    values: &Values<'_, A, V>,
    prepared: &[<Ops as GLWEFactoredPrepare<DifferentSamplingFFT64Portable, Standard>>::Prepared],
    slot_of: &[Option<usize>],
    tsk: &H,
    scratch: &mut ScratchArena<'_, DifferentSamplingFFT64Portable>,
) -> anyhow::Result<()>
where
    Ops: GLWEFactoredOps<DifferentSamplingFFT64Portable, D, P, Standard>,
    A: GLWEToBackendRef<DifferentSamplingFFT64Portable, Standard>,
    V: GLWEToBackendRef<DifferentSamplingFFT64Portable, Standard>,
    H: GetTensorKey<DifferentSamplingFFT64Portable, Standard>,
{
    let program = encoded.program();
    let inputs = program.input_count();
    let temporary = |step: usize| program.temporary(step).expect("a read step value holds a temporary");
    let get = |v: usize| values.get(temporary, v);
    match &step.factor {
        Factor::Value(v) => {
            if !in_place {
                ops.copy(module, dst, &get(*v), scratch)?;
            }
        }
        Factor::Zero(v) => ops.zero_like(module, dst, &get(*v))?,
        Factor::Square(v) => {
            if in_place {
                ops.square_assign(module, dst, tsk, scratch)?;
            } else {
                ops.square_into(module, dst, &get(*v), tsk, scratch)?;
            }
        }
        Factor::Product(a, b) => {
            if in_place {
                ops.mul_assign(module, dst, &get(*b), tsk, scratch)?;
            } else {
                ops.mul_into(module, dst, &get(*a), &get(*b), tsk, scratch)?;
            }
        }
        Factor::PreparedProduct(a, b) => {
            if !in_place {
                ops.copy(module, dst, &get(*a), scratch)?;
            }
            let slot = slot_of[*b - inputs].expect("a prepared product reads a prepared value");
            ops.mul_prepared_assign(module, dst, &prepared[slot], tsk, scratch)?;
        }
        Factor::WeightedSum { table, terms, constant } => {
            let plaintexts = encoded.table(*table);
            let operands: Vec<_> = terms.iter().map(|&(v, c)| (get(v), v, c)).collect();
            let fused = ops.try_weighted_sum(module, dst, &operands, plaintexts, scratch)?;
            if !fused {
                ops.zero_like(module, dst, &operands[operands.len() - 1].0)?;
            }
            if let Some(c) = constant {
                ops.add_plaintext(module, dst, &plaintexts[*c], scratch)?;
            }
            if !fused {
                for (a, _, c) in &operands {
                    ops.mul_add_plaintext(module, dst, a, &plaintexts[*c], scratch)?;
                }
            }
        }
        Factor::PrepareRight(_) => unreachable!("the schedule prepares"),
    }
    for update in &step.updates {
        match *update {
            FactorUpdate::Add(v) => ops.add_assign(module, dst, &get(v), scratch)?,
            FactorUpdate::Sub(v) => ops.sub_assign(module, dst, &get(v), scratch)?,
            FactorUpdate::AddPlaintext(pt) => ops.add_plaintext(module, dst, encoded.plaintext(pt), scratch)?,
            FactorUpdate::MulAddPlaintext(v, pt) => {
                ops.mul_add_plaintext(module, dst, &get(v), encoded.plaintext(pt), scratch)?
            }
            FactorUpdate::MulPow2(bits) => ops.mul_pow2(module, dst, bits, scratch)?,
        }
    }
    ops.finish(dst);
    Ok(())
}

// The derived body is crate-private to core, so the override runs the same schedule through the caller's policy, its
// prepared slots taken from a free list of their own: a slot holds an operand whatever its index.
unsafe impl poulpy_core::oep::GLWEFactoredEvaluationImpl<Standard> for DifferentSamplingFFT64Portable {
    fn glwe_eval_factored<Ops, R, A, V, P, H>(
        module: &Module<Self>,
        res: &mut R,
        inputs: &[&A],
        temporaries: &mut [V],
        prepared: &mut [<Ops as GLWEFactoredPrepare<Self, Standard>>::Prepared],
        encoded: &EncodedFactoredPolynomial<'_, P>,
        ops: &Ops,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> anyhow::Result<()>
    where
        Ops: GLWEFactoredOps<Self, V, P, Standard> + GLWEFactoredOps<Self, R, P, Standard>,
        A: GLWEToBackendRef<Self, Standard>,
        V: GLWEToBackendRef<Self, Standard>,
        H: GetTensorKey<Self, Standard>,
    {
        CORE_FACTORED_CALLS.set(CORE_FACTORED_CALLS.get() + 1);
        let program = encoded.program();
        anyhow::ensure!(
            inputs.len() == program.input_count()
                && temporaries.len() >= program.temporaries()
                && prepared.len() >= program.prepared_operands(),
            "the counted factored evaluation takes the derived body's operands"
        );
        let like = inputs[0];
        let mut slot_of: Vec<Option<usize>> = vec![None; program.steps().len()];
        let mut free: Vec<usize> = (0..program.prepared_operands()).rev().collect();
        for (i, step) in program.steps().iter().enumerate() {
            if let Factor::PrepareRight(v) = step.factor {
                let slot = free.pop().expect("the program's prepared peak bounds the live slots");
                let values = Values {
                    inputs,
                    below: &*temporaries,
                    above: &[],
                };
                let a = values.get(|s| program.temporary(s).expect("a read step value holds a temporary"), v);
                ops.prepare_right(module, &mut prepared[slot], &a, scratch)?;
                slot_of[i] = Some(slot);
            } else if let Some(t) = program.temporary(i) {
                let (below, rest) = temporaries.split_at_mut(t);
                let (dst, above) = rest.split_at_mut(1);
                let values = Values { inputs, below, above };
                let in_place = program.reuse(i).is_some();
                if !in_place {
                    GLWEFactoredOps::<Self, V, P, Standard>::reset(ops, &mut dst[0], &like.to_backend_ref());
                }
                step_into(
                    module,
                    ops,
                    &mut dst[0],
                    in_place,
                    step,
                    encoded,
                    &values,
                    prepared,
                    &slot_of,
                    tsk,
                    scratch,
                )?;
            } else {
                let values = Values {
                    inputs,
                    below: &*temporaries,
                    above: &[],
                };
                step_into(
                    module, ops, res, false, step, encoded, &values, prepared, &slot_of, tsk, scratch,
                )?;
            }
            for &v in program.release_after(i) {
                free.extend(slot_of[v - program.input_count()]);
                ops.release(v);
            }
        }
        Ok(())
    }
}
