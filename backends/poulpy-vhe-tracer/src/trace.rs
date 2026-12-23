//! What a caller says about a traced run: which containers hold its operands, and which its outputs.

use std::{ops::Range, thread};

use poulpy_hal::layouts::{
    MatZnxBackendMut, MatZnxBackendRef, Module, Ring, ScalarZnxBackendMut, SvpPPolBackendMut, VecZnxBackendMut, VecZnxBackendRef,
    VmpPMatBackendMut, ZnxViewMut,
};
use poulpy_vhe::{
    capture::{ColumnEvent, ReplayPlan},
    layouts::{Circuit, CircuitOperandRole, CircuitValueLayout},
};

use crate::{
    backend::{Tracer, reset, restore_state, state, take},
    chain::{TracedChain, partition},
    limbs,
    state::{ConstantScope, Handle, Holder, State},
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

impl Output {
    /// The columns `cols` of `a` as an output operand of a traced run, read at the radix width `base2k`.
    pub fn vec_znx<Rg: Ring>(a: &VecZnxBackendRef<'_, Tracer, Rg>, base2k: usize, cols: Range<usize>) -> Self {
        Self {
            ring: Rg::WIRE_TAG,
            layout: layout(a.n(), base2k, a.size()),
            columns: cols.map(|col| limbs::column(a, col)).collect(),
        }
    }

    /// The matrix `a` as an output operand of a traced run, read at the radix width `base2k`: its rows in order, each
    /// its input columns in order, each its output columns in order, as [`Tracing::declare_mat_znx`] orders them.
    pub fn mat_znx<Rg: Ring>(a: &MatZnxBackendRef<'_, Tracer, Rg>, base2k: usize) -> Self {
        let (n, cells, cols_out, size): (usize, usize, usize, usize) = (a.n(), a.rows() * a.cols_in(), a.cols_out(), a.size());
        // A matrix stores row, input column, limb, output column.
        let limb = |cell: usize, col_out: usize, limb: usize| -> Handle {
            let at: usize = ((cell * size + limb) * cols_out + col_out) * n;
            limbs::get(&a.raw()[at..at + n])
        };
        Self {
            ring: Rg::WIRE_TAG,
            layout: layout(n, base2k, size),
            columns: (0..cells * cols_out)
                .map(|index| (0..size).map(|j| limb(index / cols_out, index % cols_out, j)).collect())
                .collect(),
        }
    }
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

/// A traced run, on the module that traces it. [`begin`](Self::begin) it, declare its operands, run the computation on
/// the module and end it with its outputs. While [`with_constants`](Self::with_constants) is active, tracing on this
/// module from another thread panics.
pub trait Tracing {
    /// Begins a run: what it traced so far is dropped, whether or not a kernel refused it, and a limb
    /// written before is one the run did not write.
    ///
    /// # Panics
    ///
    /// If [`with_constants`](Self::with_constants) is active. The run is left unchanged.
    fn begin(&self);

    /// Declares the columns `cols` of `a` one operand of the run, of role `role` and held as `holder`
    /// says: each a value of the limbs of `a`, read at the radix width `base2k`. The run reads them as inputs.
    ///
    /// # Panics
    ///
    /// If `role` is an output or noise: an output is given to [`end`](Self::end), and noise is what a sampling kernel draws.
    fn declare_vec_znx<Rg: Ring>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        base2k: usize,
        a: &mut VecZnxBackendMut<'_, Tracer, Rg>,
        cols: Range<usize>,
    );

    /// Declares the columns `cols` of the scalars `a` one operand of the run, as [`declare_vec_znx`](Self::declare_vec_znx)
    /// does: each a value of one limb, read at the radix width `base2k`.
    fn declare_scalar_znx<Rg: Ring>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        base2k: usize,
        a: &mut ScalarZnxBackendMut<'_, Tracer, Rg>,
        cols: Range<usize>,
    );

    /// Declares the matrix `a` one operand of the run, as [`declare_vec_znx`](Self::declare_vec_znx) does: its rows in
    /// order, each its input columns in order, each its output columns in order, a value of the limbs of `a` each,
    /// read at the radix width `base2k`.
    fn declare_mat_znx<Rg: Ring>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        base2k: usize,
        a: &mut MatZnxBackendMut<'_, Tracer, Rg>,
    );

    /// Declares the columns of the prepared scalars `a` one operand of the run, as
    /// [`declare_vec_znx`](Self::declare_vec_znx) does: each a value of one limb, read at the radix width `base2k`.
    fn declare_svp_ppol<Rg: Ring>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        base2k: usize,
        a: &mut SvpPPolBackendMut<'_, Tracer, Rg>,
    );

    /// Declares the prepared matrix `a` one operand of the run, as [`declare_vec_znx`](Self::declare_vec_znx) does: its rows
    /// in order, each its input columns in order, each its output columns in order, a value of the limbs of `a` each,
    /// read at the radix width `base2k`.
    fn declare_vmp_pmat<Rg: Ring>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        base2k: usize,
        a: &mut VmpPMatBackendMut<'_, Tracer, Rg>,
    );

    /// Runs `encode`, the setup of the run, and makes every column encoded inside it a constant that `holder` holds: the
    /// matrices of a homomorphic transform, the coefficients of a polynomial, the weights of a model encoded as
    /// plaintexts. What it encodes must not change from run to run. Consecutive columns of one holder, block, ring and layout are one
    /// operand, so an anchor commits to all of them. An operand the caller declares inside keeps its own holder.
    ///
    /// Under [`Holder::Anchored`], [`TracedChain::anchored_constant`] gives the columns to commit to.
    /// Supply only encodings with every digit in `[-2^(base2k - 1), 2^(base2k - 1))`. The tracer does
    /// not check caller-supplied digits. Use [`Holder::Public`] for unnormalized constants.
    /// The CKKS shaping polynomial and CGGI switch unit stay public if their coefficients exceed
    /// this range. A shaping polynomial is declared only on first
    /// use in a ring at a given radix. Later uses share its holder, even in a different scope.
    /// Encode input-dependent PaCo branches outside the scope. The tracer refuses them inside it.
    ///
    /// Scopes may nest on the same thread within one run. Returning or unwinding restores the outer scope.
    /// Finish all scopes before beginning or ending a run on this module.
    ///
    /// # Panics
    ///
    /// If `holder` is [`Holder::Private`] or another thread is running `with_constants` on this module, before
    /// running `encode`. Begin a new run after a kernel panics.
    fn with_constants<T>(&self, holder: Holder, encode: impl FnOnce() -> T) -> T;

    /// Ends the run traced since the module was built, since [`begin`](Self::begin) or since the last call, with `outputs` its
    /// output operands, in order, and renders it. The module then traces a new run.
    ///
    /// The values of the circuit are the operands declared, in the order they were, then the masks the run drew that are
    /// no output, a public plaintext operand each, then the noise it drew, a noise operand each, both in the order they
    /// were drawn, then the values its nodes wrote that are no output, then the outputs. A node states a normalization
    /// of the run, in the order the run normalized.
    ///
    /// # Panics
    ///
    /// If [`with_constants`](Self::with_constants) is active, leaving the run unchanged. Also if a column of an
    /// output holds a product that was not normalized or the run does not make a circuit, as [`Circuit::new`] specifies.
    fn end<Rg: Ring>(&self, outputs: &[Output]) -> Traced<Rg>;

    /// Renders the circuit and the reporting boundaries of the run in execution order.
    /// Validate the returned schedule with [`ReplayPlan::prepare`](poulpy_vhe::capture::ReplayPlan::prepare)
    /// before allocating traces. Use [`end_chain`](Self::end_chain) for a computation that crosses rings or maps.
    ///
    /// # Panics
    ///
    /// As [`end`](Self::end), or if the run crosses a map or uses another ring.
    fn end_with_replay<Rg: Ring>(&self, outputs: &[Output]) -> (Traced<Rg>, ReplayPlan);

    /// Ends the run and connects its typed circuits in dependency order.
    ///
    /// # Panics
    ///
    /// As [`end`](Self::end).
    fn end_chain(&self, outputs: &[Output]) -> TracedChain;
}

impl State {
    pub(crate) fn declare_scalar<Rg: Ring>(
        &mut self,
        role: CircuitOperandRole,
        holder: Holder,
        base2k: usize,
        a: &mut ScalarZnxBackendMut<'_, Tracer, Rg>,
        cols: Range<usize>,
    ) {
        let values = self.operand::<Rg>(role, holder, layout(a.n(), base2k, 1), cols.len());
        for (col, value) in cols.zip(values) {
            limbs::put(a.at_mut(col, 0), self.leaf(value, 0));
        }
    }
}

impl Tracing for Module<Tracer> {
    fn begin(&self) {
        reset(self);
    }

    fn declare_vec_znx<Rg: Ring>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        base2k: usize,
        a: &mut VecZnxBackendMut<'_, Tracer, Rg>,
        cols: Range<usize>,
    ) {
        let mut state = state(self);
        let values: Vec<usize> = state.operand::<Rg>(role, holder, layout(a.n(), base2k, a.size()), cols.len());
        for (col, value) in cols.zip(values) {
            limbs::write(&mut state, a, col, Some(value));
        }
    }

    fn declare_scalar_znx<Rg: Ring>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        base2k: usize,
        a: &mut ScalarZnxBackendMut<'_, Tracer, Rg>,
        cols: Range<usize>,
    ) {
        state(self).declare_scalar(role, holder, base2k, a, cols);
    }

    fn declare_mat_znx<Rg: Ring>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        base2k: usize,
        a: &mut MatZnxBackendMut<'_, Tracer, Rg>,
    ) {
        let (n, rows, cols_in, cols_out, size): (usize, usize, usize, usize, usize) =
            (a.n(), a.rows(), a.cols_in(), a.cols_out(), a.size());
        let mut state = state(self);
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

    fn declare_svp_ppol<Rg: Ring>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        base2k: usize,
        a: &mut SvpPPolBackendMut<'_, Tracer, Rg>,
    ) {
        let mut state = state(self);
        let values: Vec<usize> = state.operand::<Rg>(role, holder, layout(a.n(), base2k, 1), a.cols());
        for (col, value) in values.into_iter().enumerate() {
            let handle: Handle = state.leaf(value, 0);
            limbs::put(a.at_mut(col, 0), handle);
        }
    }

    fn declare_vmp_pmat<Rg: Ring>(
        &self,
        role: CircuitOperandRole,
        holder: Holder,
        base2k: usize,
        a: &mut VmpPMatBackendMut<'_, Tracer, Rg>,
    ) {
        let (n, rows, cols_in, cols_out, size): (usize, usize, usize, usize, usize) =
            (a.n(), a.rows(), a.cols_in(), a.cols_out(), a.size());
        let mut state = state(self);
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

    fn with_constants<T>(&self, holder: Holder, encode: impl FnOnce() -> T) -> T {
        assert!(
            !matches!(holder, Holder::Private { .. }),
            "the verifier holds a constant or an anchor to it"
        );
        /// Restores the scope around the call when it returns or unwinds.
        struct Scope<'a>(&'a Module<Tracer>, Option<ConstantScope>);
        impl Drop for Scope<'_> {
            fn drop(&mut self) {
                restore_state(self.0).scope = self.1;
            }
        }
        let outer = state(self).scope.replace(ConstantScope {
            owner: thread::current().id(),
            holder,
            last: None,
        });
        let _scope = Scope(self, outer);
        encode()
    }

    fn end<Rg: Ring>(&self, outputs: &[Output]) -> Traced<Rg> {
        self.end_with_replay(outputs).0
    }

    fn end_with_replay<Rg: Ring>(&self, outputs: &[Output]) -> (Traced<Rg>, ReplayPlan) {
        let run: State = take(self);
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

    fn end_chain(&self, outputs: &[Output]) -> TracedChain {
        partition(take(self).finish(outputs))
    }
}
