//! The operands of the operations of this crate in a proof: what a prover and a verifier need of a `GLWE` and of a
//! `GGLWE` evaluation key, whatever the circuit that reads them.
//!
//! A circuit names its operands by role, in order ([`operands`](poulpy_vhe::layouts::Circuit::operands)). A `GLWE` is the
//! columns of one, its body first: a session is fed them ([`GLWESessionFeed`]) and a verifier writes them into its
//! bindings ([`GLWEBind`]). A `GGLWE` evaluation key is the columns [`gglwe_circuit_layouts`] lays out: the prover
//! commits to it ([`GGLWECommit`]) or feeds it to the session ([`GGLWESessionFeed`]), and the verifier holds an
//! anchor to it or its columns ([`GGLWEBind`]).

use poulpy_hal::{
    layouts::{Backend, Module, Ring, ScratchArena, Standard, VecZnxBackendRef, mat_znx_at_backend_ref_from_ref},
    oep::HalVecZnxImpl,
    source::Source,
};
use poulpy_vhe::{
    api::{VHECommit, VHECommitSize, VHESessionFeed},
    layouts::{
        Anchor, AnchorLaw, ChainBindings, CircuitOperand, CircuitOperandRole, CircuitValueLayout, Opening, ProofArena, Prover,
        ProverBackend, ProverSession,
    },
    oep::{VHECommitImpl, VHECommitSizeImpl, VHESessionFeedImpl},
};

use crate::layouts::{GGLWEInfos, GGLWEToBackendRef, GLWEInfos, GLWEToBackendRef};

/// Layouts of the columns of a `GGLWE` of layout `infos` as an operand of a circuit: its `dnum` rows in order, each
/// its `rank_in` ciphertexts in order, each its `rank_out + 1` columns, the body first.
///
/// The layouts of the anchor to that key, which [`GGLWECommit::gglwe_commit`] commits to.
pub fn gglwe_circuit_layouts<A: GGLWEInfos>(infos: &A) -> Vec<CircuitValueLayout> {
    let (dnum, rank_in, rank_out): (usize, usize, usize) = (infos.dnum().into(), infos.rank_in().into(), infos.rank_out().into());
    vec![glwe_circuit_layout(infos); dnum * rank_in * (rank_out + 1)]
}

/// Ring-independent workspace queries for [`GGLWECommit`].
pub trait GGLWECommitSize<P: ProverBackend, BE: Backend> {
    /// Scratch required by [`gglwe_commit`](GGLWECommit::gglwe_commit) to a key of layout `infos`.
    fn gglwe_commit_tmp_bytes<A>(&self, module: &Module<BE>, infos: &A) -> usize
    where
        A: GGLWEInfos;

    /// Bytes of proof arena required by [`gglwe_commit`](GGLWECommit::gglwe_commit) to a key of layout `infos`.
    fn gglwe_commit_arena_bytes<A>(&self, module: &Module<BE>, infos: &A) -> usize
    where
        A: GGLWEInfos;
}

/// Commitment to a `GGLWE` evaluation key.
pub trait GGLWECommit<P: ProverBackend, BE: Backend, Rg: Ring = Standard>: GGLWECommitSize<P, BE> {
    /// Writes into `res` an anchor to the columns of `key`, at the layouts [`gglwe_circuit_layouts`] gives, each
    /// canonical, and into `res_opening` its opening, as `vhe_commit` does.
    ///
    /// The anchor is the one a circuit with that key anchored is proven relative to. It states that every limb of
    /// the key is within its radix, not whose key it is.
    ///
    /// # Panics
    ///
    /// As `vhe_commit`.
    #[allow(clippy::too_many_arguments)]
    fn gglwe_commit<K>(
        &self,
        module: &Module<BE>,
        res: &mut Anchor,
        res_opening: &mut Opening<P>,
        key: &K,
        source_xr: &mut Source,
        arena: &mut ProofArena<P>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        K: GGLWEToBackendRef<BE, Rg> + GGLWEInfos;
}

/// Feeding of a `GGLWE` evaluation key the verifier holds to a proof in progress.
pub trait GGLWESessionFeed<P: ProverBackend, BE: Backend, Rg: Ring = Standard> {
    /// Feeds `session` the columns of `key`, evaluation key `index` of the circuit of its block in progress.
    ///
    /// A session is fed an evaluation key the verifier holds once, by the first block that reads it. It is not fed
    /// an anchored key: the opening it was opened with carries its columns, so a prover that anchors its keys holds
    /// them prepared for the computation and committed for the proof system, and in no third form.
    ///
    /// # Panics
    ///
    /// Before any write, unless the session waits for those columns, at the layouts [`gglwe_circuit_layouts`] gives
    /// for `key` and in its ring: it waits for none of an anchored key.
    fn gglwe_session_feed<K>(&self, module: &Module<BE>, session: &mut ProverSession<'_, P>, index: usize, key: &K)
    where
        K: GGLWEToBackendRef<BE, Rg> + GGLWEInfos;
}

/// What a verifier holds of a `GGLWE` evaluation key it has no anchor to.
pub trait GGLWEBind<BE: Backend, Rg: Ring = Standard> {
    /// Writes into `res` the columns of `key`, evaluation key `index` of the chain `res` was allocated for. Every block
    /// that names it reads that copy.
    ///
    /// # Panics
    ///
    /// Before any write, unless `res` holds that key in the ring of `key` at the layouts [`gglwe_circuit_layouts`] gives:
    /// it holds none of an anchored key.
    fn gglwe_bind<K>(&self, res: &mut ChainBindings<'_, BE>, index: usize, key: &K)
    where
        K: GGLWEToBackendRef<BE, Rg> + GGLWEInfos;
}

impl<P: VHECommitSizeImpl<BE>, BE: Backend> GGLWECommitSize<P, BE> for Prover<P> {
    fn gglwe_commit_tmp_bytes<A>(&self, module: &Module<BE>, infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        self.vhe_commit_tmp_bytes(module, &gglwe_circuit_layouts(infos))
    }

    fn gglwe_commit_arena_bytes<A>(&self, module: &Module<BE>, infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        self.vhe_commit_arena_bytes(module, &gglwe_circuit_layouts(infos))
    }
}

impl<P, BE: Backend, Rg: Ring> GGLWECommit<P, BE, Rg> for Prover<P>
where
    P: VHECommitImpl<BE, Rg> + VHECommitSizeImpl<BE>,
{
    fn gglwe_commit<K>(
        &self,
        module: &Module<BE>,
        res: &mut Anchor,
        res_opening: &mut Opening<P>,
        key: &K,
        source_xr: &mut Source,
        arena: &mut ProofArena<P>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        K: GGLWEToBackendRef<BE, Rg> + GGLWEInfos,
    {
        let layouts: Vec<CircuitValueLayout> = gglwe_circuit_layouts(key);
        let key = key.to_backend_ref();
        let (rows, cols_in): (usize, usize) = (key.data.rows(), key.data.cols_in());
        // The ciphertexts of the key, read where they are: a commitment copies none.
        let ciphertexts: Vec<VecZnxBackendRef<'_, BE, Rg>> = (0..rows)
            .flat_map(|row| (0..cols_in).map(move |col_in| (row, col_in)))
            .map(|(row, col_in)| mat_znx_at_backend_ref_from_ref::<BE, Rg>(&key.data, row, col_in))
            .collect();
        self.vhe_commit(
            module,
            AnchorLaw::Canonical,
            res,
            res_opening,
            &ciphertexts,
            &layouts,
            source_xr,
            arena,
            scratch,
        );
    }
}

impl<P, BE: Backend, Rg: Ring> GGLWESessionFeed<P, BE, Rg> for Prover<P>
where
    P: VHESessionFeedImpl<BE, Rg>,
{
    fn gglwe_session_feed<K>(&self, module: &Module<BE>, session: &mut ProverSession<'_, P>, index: usize, key: &K)
    where
        K: GGLWEToBackendRef<BE, Rg> + GGLWEInfos,
    {
        let chain = session.chain();
        assert!(session.block() < chain.blocks().len(), "the session has no block in progress");
        let circuit = chain.circuit(session.block());
        let layouts: Vec<CircuitValueLayout> = gglwe_circuit_layouts(key);
        let operand: Option<&CircuitOperand> = circuit
            .operands()
            .iter()
            .filter(|operand| operand.role == CircuitOperandRole::Key)
            .nth(index);
        let pending: Vec<usize> = session.pending();
        let waits = |operand: &&CircuitOperand| {
            operand.cols == layouts.len()
                && (0..operand.cols).all(|col| {
                    circuit.values()[operand.start + col].layout == layouts[col] && pending.contains(&(operand.start + col))
                })
        };
        let start: usize = operand
            .filter(waits)
            .expect("the session does not wait for the columns of this evaluation key")
            .start;

        let key = key.to_backend_ref();
        let (rows, cols_in, cols_out): (usize, usize, usize) = (key.data.rows(), key.data.cols_in(), key.data.cols_out());
        for (index, (row, col_in)) in (0..rows)
            .flat_map(|row| (0..cols_in).map(move |col_in| (row, col_in)))
            .enumerate()
        {
            let ciphertext = mat_znx_at_backend_ref_from_ref::<BE, Rg>(&key.data, row, col_in);
            for col_out in 0..cols_out {
                self.vhe_session_feed(module, session, start + index * cols_out + col_out, &ciphertext, col_out);
            }
        }
    }
}

impl<BE: HalVecZnxImpl<Rg>, Rg: Ring> GGLWEBind<BE, Rg> for Module<BE> {
    fn gglwe_bind<K>(&self, res: &mut ChainBindings<'_, BE>, index: usize, key: &K)
    where
        K: GGLWEToBackendRef<BE, Rg> + GGLWEInfos,
    {
        let layouts: Vec<CircuitValueLayout> = gglwe_circuit_layouts(key);
        let key = key.to_backend_ref();
        let (rows, cols_in, cols_out): (usize, usize, usize) = (key.data.rows(), key.data.cols_in(), key.data.cols_out());
        let chain = res.chain();
        let held = chain
            .keys()
            .get(index)
            .is_some_and(|operand| operand.anchor.is_none() && operand.ring == Rg::WIRE_TAG && operand.layouts == layouts);
        let Some((block, start)) = chain.first_use(CircuitOperandRole::Key, index).filter(|_| held) else {
            panic!("the bindings do not hold this evaluation key")
        };
        for (index, (row, col_in)) in (0..rows)
            .flat_map(|row| (0..cols_in).map(move |col_in| (row, col_in)))
            .enumerate()
        {
            let ciphertext = mat_znx_at_backend_ref_from_ref::<BE, Rg>(&key.data, row, col_in);
            for col_out in 0..cols_out {
                let value = start + index * cols_out + col_out;
                assert!(
                    res.write(self, block, value, layouts[0].base2k, &ciphertext, col_out).is_ok(),
                    "the module or the storage of this evaluation key does not serve its columns"
                );
            }
        }
    }
}

/// Feeding of a `GLWE` operand to a proof in progress.
pub trait GLWESessionFeed<P: ProverBackend, BE: Backend, Rg: Ring = Standard> {
    /// Feeds `session` the columns of `a` its block in progress waits for, as operand `index` among the operands of
    /// role `role` of its circuit, the body first.
    ///
    /// A wire brings the others from a block before, and the session waits for none of an operand it derives or
    /// an anchor carries. The last value a block waits for completes it, so the operands are fed after what the
    /// session derives from the trace of the run
    /// ([`vhe_session_derive`](poulpy_vhe::api::VHESessionDerive::vhe_session_derive)).
    ///
    /// # Panics
    ///
    /// Before any write, unless the session has a block in progress whose circuit has that operand, of the
    /// columns of `a`, each at its degree, its `base2k` and its limbs, and unless `a` is canonical when the session
    /// waits for one of its columns that no node writes: such a value has limbs of at most half the radix, which
    /// only the canonical flag guarantees.
    fn glwe_session_feed<A>(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P>,
        role: CircuitOperandRole,
        index: usize,
        a: &A,
    ) where
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos;
}

/// What a verifier holds of a `GLWE` operand.
pub trait GLWEBind<BE: Backend, Rg: Ring = Standard> {
    /// Writes into `res` the columns of `a` as operand `index` among the operands of role `role` of the circuit of block
    /// `block`, the body first. Copies only verifier-held columns, preserving their original positions when a wire
    /// supplies part of the operand.
    ///
    /// # Panics
    ///
    /// Before any write, unless the operand matches the ring, degree, radix, limb count
    /// and column count of `a`, `res` holds at least one column, and `a` is canonical when it is an input or a
    /// plaintext, which no node writes. An output no node writes is canonical too, which is not checked.
    fn glwe_bind<A>(&self, res: &mut ChainBindings<'_, BE>, block: usize, role: CircuitOperandRole, index: usize, a: &A)
    where
        A: GLWEToBackendRef<BE, Rg>;
}

impl<P, BE: Backend, Rg: Ring> GLWESessionFeed<P, BE, Rg> for Prover<P>
where
    P: VHESessionFeedImpl<BE, Rg>,
{
    fn glwe_session_feed<A>(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P>,
        role: CircuitOperandRole,
        index: usize,
        a: &A,
    ) where
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
    {
        let chain = session.chain();
        assert!(session.block() < chain.blocks().len(), "the session has no block in progress");
        let circuit = chain.circuit(session.block());
        let layout = glwe_circuit_layout(a);
        let cols: usize = usize::from(a.rank()) + 1;
        let start: usize = circuit
            .operands()
            .iter()
            .filter(|operand| operand.role == role)
            .nth(index)
            .filter(|operand| operand.cols == cols && (0..cols).all(|col| circuit.values()[operand.start + col].layout == layout))
            .expect("the circuit of the block in progress has no such operand at the layout of this ciphertext")
            .start;
        // What the session waits for is read before it is fed: its last value completes the block.
        let pending: Vec<usize> = session.pending();
        let written: Vec<bool> = circuit.written();
        assert!(
            a.is_canonical()
                || (0..cols)
                    .filter(|col| pending.contains(&(start + col)))
                    .all(|col| written[start + col]),
            "a ciphertext the circuit reads as it is fed is not canonical"
        );
        let a = a.to_backend_ref();
        for col in (0..cols).filter(|col| pending.contains(&(start + col))) {
            self.vhe_session_feed(module, session, start + col, &a.data, col);
        }
    }
}

impl<BE: HalVecZnxImpl<Rg>, Rg: Ring> GLWEBind<BE, Rg> for Module<BE> {
    fn glwe_bind<A>(&self, res: &mut ChainBindings<'_, BE>, block: usize, role: CircuitOperandRole, index: usize, a: &A)
    where
        A: GLWEToBackendRef<BE, Rg>,
    {
        assert!(
            a.is_canonical() || !matches!(role, CircuitOperandRole::Input | CircuitOperandRole::Plaintext),
            "a ciphertext the circuit reads as it is held is not canonical"
        );
        let a = a.to_backend_ref();
        let layout = glwe_circuit_layout(&a);
        let circuit = res.chain().circuit(block);
        let cols = a.data.cols();
        let Some(start) = circuit
            .operands()
            .iter()
            .filter(|operand| operand.role == role)
            .nth(index)
            .filter(|operand| {
                let columns = &circuit.values()[operand.start..operand.start + operand.cols];
                circuit.ring() == Rg::WIRE_TAG && operand.cols == cols && columns.iter().all(|column| column.layout == layout)
            })
            .filter(|operand| (0..cols).any(|col| res.get(block, operand.start + col).is_some()))
            .map(|operand| operand.start)
        else {
            panic!("the bindings do not hold this operand at the layout of this ciphertext")
        };
        for col in 0..cols {
            let value = start + col;
            if res.get(block, value).is_none() {
                continue;
            }
            assert!(
                res.write(self, block, value, layout.base2k, &a.data, col).is_ok(),
                "the module or the storage of this ciphertext does not serve its columns"
            );
        }
    }
}

/// Layout of each column of the ciphertext on both sides of the proof.
fn glwe_circuit_layout(a: &impl GLWEInfos) -> CircuitValueLayout {
    CircuitValueLayout {
        n: a.n().into(),
        base2k: a.base2k().into(),
        size: a.max_size(),
    }
}
