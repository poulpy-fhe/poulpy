//! Transparent proofs of a chain with coefficient maps between typed blocks.

use std::cell::OnceCell;

use super::*;
use poulpy_hal::{
    api::{VecZnxCIEmbed, VecZnxCITrace, VecZnxSwitchRing},
    layouts::{ConjugateInvariant, ReaderFrom, Standard, WriterTo, vec_znx_backend_mut, vec_znx_backend_ref_from_ref},
    oep::{HalVecZnxBigImpl, HalVecZnxImpl},
};
use poulpy_vhe::{
    ByRing, ChainBindings, MixedChain, RingColumn, RingFeed, Trace,
    api::{VHEProverCircuitPrepare, VHESession, VHESessionDerive, VHESessionFeed, VHEVerifierCircuitPrepare},
    capture::{BlockTrace, ColumnMap},
    oep::proof_header_check,
};

/// A typed prepared circuit and its single-block session descriptor.
struct PreparedBlock<T, Rg: Ring> {
    prepared: T,
    local: CircuitChain<Rg>,
}
impl<T, Rg: Ring> PreparedBlock<T, Rg> {
    /// The typed single-block chain used to open this circuit's session.
    fn session_chain(&self) -> &CircuitChain<Rg> {
        &self.local
    }
}

macro_rules! preparation {
    ($name:ident, $prepare:ident, $handle:ident, $circuit:ident, $method:ident) => {
        #[doc = "One typed singleton preparation per distinct circuit of an agreed mixed chain."]
        pub struct $name<'a, W: OracleRounding> {
            chain: &'a MixedChain,
            circuits: Vec<
                ByRing<
                    PreparedBlock<$circuit<VHEOracle<W>, Standard>, Standard>,
                    PreparedBlock<$circuit<VHEOracle<W>, ConjugateInvariant>, ConjugateInvariant>,
                >,
            >,
        }

        impl<W: OracleRounding> $name<'_, W> {
            fn block(
                &self,
                i: usize,
            ) -> &ByRing<
                PreparedBlock<$circuit<VHEOracle<W>, Standard>, Standard>,
                PreparedBlock<$circuit<VHEOracle<W>, ConjugateInvariant>, ConjugateInvariant>,
            > {
                &self.circuits[self.chain.blocks()[i].circuit]
            }
        }

        #[doc = "Prepares the chain's distinct circuits for reuse across oracle calls."]
        pub fn $prepare<'a, W: OracleRounding>(chain: &'a MixedChain, handle: &$handle<VHEOracle<W>>) -> $name<'a, W> {
            let circuits = (0..chain.circuits().len())
                .map(|i| match chain.session_chain(i) {
                    ByRing::Standard(local) => ByRing::Standard(PreparedBlock {
                        prepared: handle.$method(local.circuit(0)),
                        local,
                    }),
                    ByRing::Invariant(local) => ByRing::Invariant(PreparedBlock {
                        prepared: handle.$method(local.circuit(0)),
                        local,
                    }),
                })
                .collect();
            $name { chain, circuits }
        }
    };
}

preparation!(
    PreparedProver,
    prepare_prover,
    Prover,
    ProverCircuitPrepared,
    vhe_prover_circuit_prepare
);
preparation!(
    PreparedVerifier,
    prepare_verifier,
    Verifier,
    VerifierCircuitPrepared,
    vhe_verifier_circuit_prepare
);

fn mixed_tag<W: OracleRounding>() -> u32 {
    u32::from_le_bytes(match W::ROUNDING {
        Rounding::Values => *b"OMVL",
        Rounding::Sum => *b"OMS2",
        Rounding::Carry => *b"OMCR",
    })
}

fn local_anchors<Rg: Ring>(chain: &poulpy_vhe::MixedChain, block: usize, local: &CircuitChain<Rg>) -> Vec<usize> {
    let mut selected = vec![0; local.anchors().len()];
    // Both lists follow circuit operand order, but their entries name different chain slots.
    for (local_slot, global_slot) in local.block_anchors(0).into_iter().zip(chain.block_anchors(block)) {
        selected[local_slot] = global_slot;
    }
    selected
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn prove_block<'a, BE, Rg, W>(
    prover: &Prover<VHEOracle<W>>,
    module: &Module<BE>,
    block: &PreparedBlock<ProverCircuitPrepared<VHEOracle<W>, Rg>, Rg>,
    trace: &Trace<BE, Rg>,
    read: &dyn Fn(usize) -> Option<(VecZnxBackendRef<'a, BE, Rg>, usize)>,
    anchors: &[&Anchor],
    openings: &[&Opening<VHEOracle<W>>],
    source: &mut Source,
    arena: &mut ProofArena<VHEOracle<W>>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Proof
where
    BE: Backend<ZnxWord = i64> + HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg>,
    BE::BigWord: Into<i128>,
    Rg: OracleRing,
    W: OracleRounding,
{
    let circuits = [&block.prepared];
    let mut session = prover.vhe_session_open(&circuits, block.session_chain(), anchors, openings, source, arena);
    if session.block() == 0 {
        prover.vhe_session_derive(module, &mut session, trace, read, scratch);
    }
    for value in session.pending() {
        let (a, col) = read(value).expect("missing operand feed for mixed chain");
        prover.vhe_session_feed(module, &mut session, value, &a, col);
    }
    let mut proof = Proof::default();
    prover.vhe_session_finish(&mut proof, session);
    proof
}

fn map_degree<Rg: OracleRing>(
    module: &Module<Arith>,
    source: &VecZnxOwned<i64, Rg>,
    map: ColumnMap,
    to: CircuitValueLayout,
) -> VecZnxOwned<i64, Rg> {
    if map == ColumnMap::Identity {
        return source.clone();
    }
    debug_assert_eq!(map, ColumnMap::SwitchDegree);
    let mut out = vec_znx_alloc_zeroed::<Arith, Rg>(to.n, 1, to.size);
    module.vec_znx_switch_ring(
        &mut vec_znx_backend_mut::<Arith, Rg>(&mut out),
        0,
        &vec_znx_backend_ref::<Arith, Rg>(source),
        0,
    );
    out
}

fn mapped(
    module: &Module<Arith>,
    source: &RingColumn<Arith>,
    map: ColumnMap,
    to: CircuitValueLayout,
) -> Result<RingColumn<Arith>> {
    macro_rules! apply {
        ($ring:ty,$variant:ident,$method:ident,$source:expr) => {{
            let mut out = vec_znx_alloc_zeroed::<Arith, $ring>(to.n, 1, to.size);
            module.$method(
                &mut vec_znx_backend_mut::<Arith, $ring>(&mut out),
                0,
                &vec_znx_backend_ref::<Arith, _>($source),
                0,
            );
            ByRing::$variant(out)
        }};
    }
    // HAL maps have word semantics. Check the exact image before handing them
    // a source that may itself be an unnormalized limb or a previous trace.
    match (map, source) {
        (ColumnMap::EmbedCI, ByRing::Invariant(a)) => {
            if (0..to.size.min(a.size())).any(|j| a.at(0, j)[1..].contains(&i64::MIN)) {
                return Err(VHEError::Rejected);
            }
        }
        (ColumnMap::RelativeTrace, ByRing::Standard(a)) => {
            for j in 0..to.size.min(a.size()) {
                let x = a.at(0, j);
                if x[0].checked_mul(2).is_none() || (1..to.n).any(|i| x[i].checked_sub(x[2 * to.n - i]).is_none()) {
                    return Err(VHEError::Rejected);
                }
            }
        }
        _ => {}
    }
    Ok(match (map, source) {
        (ColumnMap::Identity | ColumnMap::SwitchDegree, ByRing::Standard(a)) => ByRing::Standard(map_degree(module, a, map, to)),
        (ColumnMap::Identity | ColumnMap::SwitchDegree, ByRing::Invariant(a)) => {
            ByRing::Invariant(map_degree(module, a, map, to))
        }
        (ColumnMap::EmbedCI, ByRing::Invariant(a)) => apply!(Standard, Standard, vec_znx_ci_embed, a),
        (ColumnMap::RelativeTrace, ByRing::Standard(a)) => apply!(ConjugateInvariant, Invariant, vec_znx_ci_trace, a),
        _ => unreachable!("checked map has incompatible endpoints"),
    })
}

/// Peak arithmetic scratch required by any of the chain blocks.
pub fn prove_tmp_bytes<BE, W>(
    prover: &Prover<VHEOracle<W>>,
    module: &Module<BE>,
    prepared: &PreparedProver<'_, W>,
    traces: &[BlockTrace<BE>],
) -> usize
where
    BE: Backend<ZnxWord = i64>
        + HalVecZnxImpl<Standard>
        + HalVecZnxBigImpl<Standard>
        + HalVecZnxImpl<ConjugateInvariant>
        + HalVecZnxBigImpl<ConjugateInvariant>,
    BE::BigWord: Into<i128>,
    W: OracleRounding,
{
    assert!(traces.len() == prepared.chain.blocks().len(), "wrong number of block traces");
    traces
        .iter()
        .enumerate()
        .map(|(i, t)| {
            macro_rules! size {
                ($block:expr,$trace:expr) => {{
                    let c = $block.session_chain().circuit(0);
                    $trace.assert_circuit(c);
                    assert!(
                        c.product_slots().next().is_none()
                            || match W::ROUNDING {
                                Rounding::Sum => $trace.kept() == Rounding::Sum,
                                Rounding::Carry => $trace.kept().needs_witness(),
                                Rounding::Values => true,
                            },
                        "trace does not keep the requested rounding witnesses"
                    );
                    prover.vhe_session_derive_tmp_bytes(module, c, $trace)
                }};
            }
            match (prepared.block(i), t) {
                (ByRing::Standard(b), ByRing::Standard(t)) => size!(b, t),
                (ByRing::Invariant(b), ByRing::Invariant(t)) => size!(b, t),
                _ => panic!("trace belongs to another ring"),
            }
        })
        .max()
        .unwrap_or(0)
}

/// The oracle uses no caller proof arena.
pub const fn prove_arena_bytes() -> usize {
    0
}

/// The mixed verifier uses its prepared arithmetic modules and no caller scratch.
pub const fn verify_tmp_bytes() -> usize {
    0
}

/// The mixed verifier uses no caller proof arena.
pub const fn verify_arena_bytes() -> usize {
    0
}

/// Proves typed singleton sessions in chain order and records their wire exports.
#[allow(clippy::too_many_arguments)]
pub fn prove<'a, BE, W>(
    prover: &Prover<VHEOracle<W>>,
    module: &Module<BE>,
    prepared: &PreparedProver<'_, W>,
    traces: &'a [BlockTrace<BE>],
    read: &'a dyn Fn(usize, usize) -> Option<RingFeed<'a, BE>>,
    anchors: &[&Anchor],
    openings: &[&Opening<VHEOracle<W>>],
    source: &mut Source,
    arena: &mut ProofArena<VHEOracle<W>>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Proof
where
    BE: Backend<ZnxWord = i64>
        + HalVecZnxImpl<Standard>
        + HalVecZnxBigImpl<Standard>
        + HalVecZnxImpl<ConjugateInvariant>
        + HalVecZnxBigImpl<ConjugateInvariant>,
    BE::BigWord: Into<i128>,
    W: OracleRounding,
{
    assert!(
        scratch.available() >= prove_tmp_bytes(prover, module, prepared, traces),
        "insufficient mixed proof scratch"
    );
    arena.assert_capacity(prove_arena_bytes());
    let chain = prepared.chain;
    assert!(chain.anchors().len() == anchors.len(), "wrong number of mixed chain anchors");
    assert!(anchors.len() == openings.len(), "wrong number of mixed chain openings");
    // Each part keeps its own allocation: a growing buffer would release unwiped bytes.
    let mut parts: Vec<Words> = Vec::new();
    let feed = chain.resolve_feeds(traces, read);
    for (i, b) in chain.blocks().iter().enumerate() {
        let incoming = chain.wired_in(i);
        let exports = chain
            .live(i)
            .into_iter()
            .filter_map(|(block, v)| (block == i && !b.is_external(v) && incoming[v].is_none()).then_some(v));
        macro_rules! prove {
            ($variant:ident,$block:expr,$trace:expr) => {{
                let selected = local_anchors(chain, i, $block.session_chain());
                let anchors = selected.iter().map(|&a| anchors[a]).collect::<Vec<_>>();
                let openings = selected.iter().map(|&a| openings[a]).collect::<Vec<_>>();
                // Serialize each wire export from the same view that the typed
                // session checked and fed, even if the caller's reader is stateful.
                let feeds: Vec<_> = (0..incoming.len()).map(|_| OnceCell::new()).collect();
                let read = |v: usize| {
                    let (a, col) = feeds[v]
                        .get_or_init(|| match feed(i, v)? {
                            ByRing::$variant(f) => Some(f),
                            _ => None,
                        })
                        .as_ref()?;
                    Some((vec_znx_backend_ref_from_ref::<BE, _>(a), *col))
                };
                let proof = prove_block(
                    prover, module, $block, $trace, &read, &anchors, &openings, source, arena, scratch,
                );
                let mut part = Words::default();
                proof.write_to(&mut part.0).unwrap();
                parts.push(part);
                for v in exports {
                    let (a, col) = read(v).expect("missing wire source");
                    parts.push(column_with_tail::<BE, _>(&a, col, 0));
                }
            }};
        }
        match (prepared.block(i), &traces[i]) {
            (ByRing::Standard(block), ByRing::Standard(t)) => prove!(Standard, block, t),
            (ByRing::Invariant(block), ByRing::Invariant(t)) => prove!(Invariant, block, t),
            _ => panic!("trace belongs to another ring"),
        };
    }
    let claims = anchors
        .iter()
        .map(|anchor| Claim {
            anchor: *anchor.digest(),
        })
        .collect();
    let mut payload = Wiping(Vec::with_capacity(parts.iter().map(|part| part.0.len()).sum()));
    for part in &parts {
        payload.0.extend_from_slice(&part.0);
    }
    let proof = CircuitProof::new(
        mixed_tag::<W>(),
        digest(Domain::Chain, chain.encoding()),
        claims,
        Vec::new(),
        payload.release(),
    );
    match chain.kind() {
        ProofKind::Circuit => Proof::Circuit(proof),
        ProofKind::Encryption => Proof::Encryption(proof),
    }
}

/// Verifies each typed session using checked imports and verifier-held bindings.
#[allow(clippy::too_many_arguments)]
pub fn verify<BE, W>(
    prepared: &PreparedVerifier<'_, W>,
    bindings: &ChainBindings<BE>,
    anchors: &[&Anchor],
    proof: &Proof,
    arena: &mut ProofArena<VHEOracle<W>>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend<ZnxWord = i64>,
    W: OracleRounding,
{
    assert!(
        scratch.available() >= verify_tmp_bytes(),
        "insufficient mixed verification scratch"
    );
    arena.assert_capacity(verify_arena_bytes());
    let chain = prepared.chain;
    if proof.proof().system() != mixed_tag::<W>() || anchors.iter().any(|a| a.system() != W::WIRE_TAG) {
        return Err(VHEError::System);
    }
    if proof.kind() != chain.kind() {
        return Err(VHEError::Kind);
    }
    if *proof.proof().circuit() != digest(Domain::Chain, chain.encoding()) {
        return Err(VHEError::Circuit);
    }
    let fits = |(anchor, op): (&&Anchor, &CircuitChainOperand)| {
        anchor.layouts() == op.layouts && matches!(anchor.law(), AnchorLaw::Secret(_)) == (op.role == CircuitOperandRole::Secret)
    };
    if anchors.len() != chain.anchors().len()
        || !anchors.iter().zip(chain.anchors()).all(fits)
        || proof.claims().len() != anchors.len()
        || !proof
            .claims()
            .iter()
            .zip(anchors)
            .all(|(claim, a)| claim.anchor == *a.digest())
    {
        return Err(VHEError::Anchor);
    }
    if !proof.tags().is_empty() {
        return Err(VHEError::Malformed);
    }
    if !std::ptr::eq(chain, bindings.chain()) && chain != bindings.chain() {
        return Err(VHEError::Circuit);
    }
    let module = (0..chain.blocks().len())
        .map(|i| match prepared.block(i) {
            ByRing::Standard(b) => b.prepared.data(),
            ByRing::Invariant(b) => b.prepared.data(),
        })
        .max_by_key(|m| m.n())
        .expect("a chain has a block");
    let mut bytes = proof.proof().payload();
    let mut before = HashMap::new();
    for (i, b) in chain.blocks().iter().enumerate() {
        let mut proof = Proof::default();
        proof.read_from(&mut bytes).map_err(|_| VHEError::Malformed)?;
        let incoming = chain.wired_in(i);
        let live = chain.live(i);
        let mut bridge = HashMap::new();
        for (w, map) in b.incoming() {
            bridge.insert(
                w.to,
                mapped(
                    module,
                    before.get(&(w.block, w.from)).ok_or(VHEError::Rejected)?,
                    map,
                    chain.circuit(i).values()[w.to].layout,
                )?,
            );
        }
        before.retain(|source, _| live.binary_search(source).is_ok());
        for &(block, v) in &live {
            if block == i && !b.is_external(v) && incoming[v].is_none() {
                let layout = chain.circuit(i).values()[v].layout;
                bridge.insert(
                    v,
                    match prepared.block(i) {
                        ByRing::Standard(_) => {
                            ByRing::Standard(column_from_bytes(&mut bytes, layout).ok_or(VHEError::Malformed)?)
                        }
                        ByRing::Invariant(_) => {
                            ByRing::Invariant(column_from_bytes(&mut bytes, layout).ok_or(VHEError::Malformed)?)
                        }
                    },
                );
            }
        }
        let mut read = |v: usize| {
            let column = match bridge.remove(&v) {
                Some(a) => a,
                None => match bindings.get(i, v).ok_or(VHEError::Rejected)? {
                    ByRing::Standard(a) => ByRing::Standard(a.to_host_owned::<BE>()),
                    ByRing::Invariant(a) => ByRing::Invariant(a.to_host_owned::<BE>()),
                },
            };
            if live.binary_search(&(i, v)).is_ok() {
                before.insert((i, v), column.clone());
            }
            Ok(column)
        };
        macro_rules! verify {
            ($variant:ident,$block:expr) => {{
                let local = $block.session_chain();
                let anchors = local_anchors(chain, i, local)
                    .into_iter()
                    .map(|anchor| anchors[anchor])
                    .collect::<Vec<_>>();
                proof_header_check::<VHEOracle<W>, _>(local, &chain_digest(local), &anchors, &proof)?;
                verify_payload(
                    &[&$block.prepared],
                    local,
                    &anchors,
                    proof.proof(),
                    proof.proof().payload(),
                    |v| incoming[v].is_some(),
                    |_, v, _| match read(v)? {
                        ByRing::$variant(a) => Ok(a),
                        _ => Err(VHEError::Rejected),
                    },
                )?;
            }};
        }
        match prepared.block(i) {
            ByRing::Standard(block) => verify!(Standard, block),
            ByRing::Invariant(block) => verify!(Invariant, block),
        }
    }
    if !bytes.is_empty() {
        return Err(VHEError::Malformed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use poulpy_hal::layouts::ZnxViewMut;

    #[test]
    fn exact_maps_refuse_unrepresentable_words_before_wrapping() {
        let m = Module::<Arith>::new(16);
        let layout = |n| CircuitValueLayout { n, size: 1, base2k: 8 };
        let mut a = vec_znx_alloc_zeroed::<Arith, ConjugateInvariant>(8, 1, 1);
        a.at_mut(0, 0)[1] = i64::MIN;
        assert!(matches!(
            mapped(&m, &ByRing::Invariant(a), ColumnMap::EmbedCI, layout(16)),
            Err(VHEError::Rejected)
        ));
        for i in [0, 1] {
            let mut a = vec_znx_alloc_zeroed::<Arith, Standard>(16, 1, 1);
            a.at_mut(0, 0)[i] = i64::MAX;
            a.at_mut(0, 0)[15] = -1;
            assert!(matches!(
                mapped(&m, &ByRing::Standard(a), ColumnMap::RelativeTrace, layout(8)),
                Err(VHEError::Rejected)
            ));
        }
    }
}
