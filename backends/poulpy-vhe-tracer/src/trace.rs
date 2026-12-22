//! What a caller says about a traced run: which containers hold its operands, and which its outputs.

use std::ops::Range;

use poulpy_hal::layouts::{
    MatZnxBackendMut, MatZnxBackendRef, Module, Ring, ScalarZnxBackendMut, SvpPPolBackendMut, VecZnxBackendMut, VecZnxBackendRef,
    VmpPMatBackendMut, ZnxViewMut,
};
use poulpy_vhe::{
    capture::{ColumnEvent, ReplayPlan},
    layouts::{Circuit, CircuitOperandRole, CircuitValueLayout},
};

use crate::{
    backend::{Tracer, reset, state, take},
    limbs,
    state::{Handle, Holder, State},
};

/// The columns of an output operand of a traced run, as the run left them.
pub struct Output {
    pub(crate) ring: u8,
    pub(crate) layout: CircuitValueLayout,
    pub(crate) columns: Vec<Vec<Handle>>,
}

fn layout(n: usize, base2k: usize, size: usize) -> CircuitValueLayout {
    CircuitValueLayout { n, base2k, size }
}

/// Declares the columns `cols` of `a` one operand of the run `module` traces, of role `role` and held as `holder`
/// says: each a value of the limbs of `a`, read at the radix width `base2k`. The run reads them as inputs.
///
/// # Panics
///
/// If `role` is an output or noise: an output is given to [`end`], and noise is what a sampling kernel draws.
pub fn declare_vec_znx<Rg: Ring>(
    module: &Module<Tracer>,
    role: CircuitOperandRole,
    holder: Holder,
    base2k: usize,
    a: &mut VecZnxBackendMut<'_, Tracer, Rg>,
    cols: Range<usize>,
) {
    let mut state = state(module);
    let values: Vec<usize> = state.operand::<Rg>(role, holder, layout(a.n(), base2k, a.size()), cols.len());
    for (col, value) in cols.zip(values) {
        limbs::write(&mut state, a, col, Some(value));
    }
}

/// Declares the columns `cols` of the scalars `a` one operand of the run `module` traces, as [`declare_vec_znx`]
/// does: each a value of one limb, read at the radix width `base2k`.
pub fn declare_scalar_znx<Rg: Ring>(
    module: &Module<Tracer>,
    role: CircuitOperandRole,
    holder: Holder,
    base2k: usize,
    a: &mut ScalarZnxBackendMut<'_, Tracer, Rg>,
    cols: Range<usize>,
) {
    let mut state = state(module);
    let values: Vec<usize> = state.operand::<Rg>(role, holder, layout(a.n(), base2k, 1), cols.len());
    for (col, value) in cols.zip(values) {
        let handle: Handle = state.leaf(value, 0);
        limbs::put(a.at_mut(col, 0), handle);
    }
}

/// Declares the matrix `a` one operand of the run `module` traces, as [`declare_vec_znx`] does: its rows in
/// order, each its input columns in order, each its output columns in order, a value of the limbs of `a` each,
/// read at the radix width `base2k`.
pub fn declare_mat_znx<Rg: Ring>(
    module: &Module<Tracer>,
    role: CircuitOperandRole,
    holder: Holder,
    base2k: usize,
    a: &mut MatZnxBackendMut<'_, Tracer, Rg>,
) {
    let (n, rows, cols_in, cols_out, size): (usize, usize, usize, usize, usize) =
        (a.n(), a.rows(), a.cols_in(), a.cols_out(), a.size());
    let mut state = state(module);
    let values: Vec<usize> = state.operand::<Rg>(role, holder, layout(n, base2k, size), rows * cols_in * cols_out);
    for (index, value) in values.into_iter().enumerate() {
        let (cell, col_out): (usize, usize) = (index / cols_out, index % cols_out);
        for limb in 0..size {
            // A matrix stores row, input column, limb, output column.
            let at: usize = ((cell * size + limb) * cols_out + col_out) * n;
            let handle: Handle = state.leaf(value, limb);
            limbs::put(&mut a.raw_mut()[at..at + n], handle);
        }
    }
}

/// Declares the columns of the prepared scalars `a` one operand of the run `module` traces, as
/// [`declare_vec_znx`] does: each a value of one limb, read at the radix width `base2k`.
pub fn declare_svp_ppol<Rg: Ring>(
    module: &Module<Tracer>,
    role: CircuitOperandRole,
    holder: Holder,
    base2k: usize,
    a: &mut SvpPPolBackendMut<'_, Tracer, Rg>,
) {
    let mut state = state(module);
    let values: Vec<usize> = state.operand::<Rg>(role, holder, layout(a.n(), base2k, 1), a.cols());
    for (col, value) in values.into_iter().enumerate() {
        let handle: Handle = state.leaf(value, 0);
        limbs::put(a.at_mut(col, 0), handle);
    }
}

/// Declares the prepared matrix `a` one operand of the run `module` traces, as [`declare_vec_znx`] does: its rows
/// in order, each its input columns in order, each its output columns in order, a value of the limbs of `a` each,
/// read at the radix width `base2k`.
pub fn declare_vmp_pmat<Rg: Ring>(
    module: &Module<Tracer>,
    role: CircuitOperandRole,
    holder: Holder,
    base2k: usize,
    a: &mut VmpPMatBackendMut<'_, Tracer, Rg>,
) {
    let (n, rows, cols_in, cols_out, size): (usize, usize, usize, usize, usize) =
        (a.n(), a.rows(), a.cols_in(), a.cols_out(), a.size());
    let mut state = state(module);
    let values: Vec<usize> = state.operand::<Rg>(role, holder, layout(n, base2k, size), rows * cols_in * cols_out);
    for (index, value) in values.into_iter().enumerate() {
        let (cell, col_out): (usize, usize) = (index / cols_out, index % cols_out);
        for limb in 0..size {
            // A prepared matrix keeps the order of the matrix: row, input column, limb, output column.
            let at: usize = ((cell * size + limb) * cols_out + col_out) * n;
            let handle: Handle = state.leaf(value, limb);
            limbs::put(&mut a.raw_mut()[at..at + n], handle);
        }
    }
}

/// The columns `cols` of `a` as an output operand of a traced run, read at the radix width `base2k`.
pub fn output_vec_znx<Rg: Ring>(a: &VecZnxBackendRef<'_, Tracer, Rg>, base2k: usize, cols: Range<usize>) -> Output {
    Output {
        ring: Rg::WIRE_TAG,
        layout: layout(a.n(), base2k, a.size()),
        columns: cols.map(|col| limbs::column(a, col)).collect(),
    }
}

/// The matrix `a` as an output operand of a traced run, read at the radix width `base2k`: its rows in order, each
/// its input columns in order, each its output columns in order, as [`declare_mat_znx`] orders them.
pub fn output_mat_znx<Rg: Ring>(a: &MatZnxBackendRef<'_, Tracer, Rg>, base2k: usize) -> Output {
    let (n, cells, cols_out, size): (usize, usize, usize, usize) = (a.n(), a.rows() * a.cols_in(), a.cols_out(), a.size());
    // A matrix stores row, input column, limb, output column.
    let limb = |cell: usize, col_out: usize, limb: usize| -> Handle {
        let at: usize = ((cell * size + limb) * cols_out + col_out) * n;
        limbs::get(&a.raw()[at..at + n])
    };
    Output {
        ring: Rg::WIRE_TAG,
        layout: layout(n, base2k, size),
        columns: (0..cells * cols_out)
            .map(|index| (0..size).map(|j| limb(index / cols_out, index % cols_out, j)).collect())
            .collect(),
    }
}

/// Begins a run on `module`: what it traced so far is dropped, whether or not a kernel refused it, and a limb
/// written before is one the run did not write.
pub fn begin(module: &Module<Tracer>) {
    reset(module);
}

/// What a traced run renders.
pub struct Traced<Rg: Ring> {
    /// The circuit a proof of the run states.
    pub circuit: Circuit<Rg>,
    /// Per normalization of a sum on wide words of the run (`vec_znx_big_normalize`, `vec_znx_idft_normalize`), in
    /// order, the column of the sums of a [`Trace`](poulpy_vhe::layouts::Trace) of the circuit that holds that
    /// sum: the place of the node it states among those with a product, `None` when the circuit has no
    /// accumulator for it. It is how the run of a backend, which reports its sums in that order, fills a trace.
    pub rounds: Vec<Option<usize>>,
}

/// Ends the run `module` traced since it was built, since [`begin`] or since the last call, with `outputs` its
/// output operands, in order, and renders it. The module then traces a new run.
///
/// The values of the circuit are the operands declared, in the order they were, then the masks the run drew that are
/// no output, a public plaintext operand each, then the noise it drew, a noise operand each, both in the order they
/// were drawn, then the values its nodes wrote that are no output, then the outputs. A node states a normalization
/// of the run, in the order the run normalized.
///
/// # Panics
///
/// If a column of an output holds a product that was not normalized, or the run does not make a circuit: [`Circuit::new`] says when.
pub fn end<Rg: Ring>(module: &Module<Tracer>, outputs: &[Output]) -> Traced<Rg> {
    end_with_replay(module, outputs).0
}

/// Renders the circuit and the reporting boundaries of the run in execution order.
/// Validate the returned schedule with [`ReplayPlan::prepare`](poulpy_vhe::capture::ReplayPlan::prepare)
/// before allocating traces. Use [`crate::end_chain`] for a computation that crosses rings or maps.
///
/// # Panics
///
/// As [`end`], or if the run crosses a map or uses another ring.
pub fn end_with_replay<Rg: Ring>(module: &Module<Tracer>, outputs: &[Output]) -> (Traced<Rg>, ReplayPlan) {
    let run: State = take(module);
    let graph = run.finish(outputs);
    assert!(
        graph.maps.is_empty()
            && graph.blocks.iter().all(|block| block.ring == Rg::WIRE_TAG)
            && graph.replay.events.iter().all(|event| event.ring == Rg::WIRE_TAG),
        "a run spanning maps or rings requires end_chain"
    );
    let circuit = Circuit::with_assertion_degrees(graph.values, graph.operands, graph.nodes, graph.assertion_degrees)
        .with_masks(graph.masks);
    let plan = graph.replay;
    let rounds = plan
        .events
        .iter()
        .filter(|e| matches!(e.kind, ColumnEvent::Round(_)))
        .map(|e| e.product)
        .collect();
    (Traced { circuit, rounds }, plan)
}
