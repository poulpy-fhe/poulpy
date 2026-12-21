//! The `poulpy-vhe` families of the oracle.

use std::collections::HashMap;

use poulpy_cpu_oracle::{OracleRing, Poseidon2};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{
        Backend, Module, Ring, ScratchArena, Standard, VecZnx, VecZnxBackendRef, VecZnxBig, VecZnxBigBackendRef, VecZnxOwned,
        VecZnxShape, ZnxView, ZnxViewMut, vec_znx_alloc_zeroed, vec_znx_backend_ref,
    },
    oep::HalVecZnxImpl,
    prng::PRNGId,
    sampling::Distribution,
    source::{PrivateSeed, PublicSeed, Source},
    wipe_bytes,
};
use poulpy_vhe::{
    error::{Result, VHEError},
    layouts::{
        Anchor, AnchorLaw, Circuit, CircuitChain, CircuitChainOperand, CircuitOperandRole, CircuitProof, CircuitValueKind,
        CircuitValueLayout, Claim, Digest, Instance, Opening, Proof, ProofArena, ProofKind, Prover, ProverBackend,
        ProverCircuitPrepared, ProverSession, Rounding, Verifier, VerifierCircuitPrepared, VerifierKeys, Wipe,
    },
    oep::{
        VHECircuitPrepareImpl, VHECommitImpl, VHECommitSizeImpl, VHEHandleImpl, VHEOpeningTransferImpl, VHESessionFeedImpl,
        VHESessionImpl, VHEVerifyImpl, accumulator_window, anchor_header_check, assert_anchor_law, assert_column_storage,
        assert_commit_operands, assert_commit_scratch, assert_module_degree, assert_session_operands,
        vhe_verify_masks_host_tmp_bytes, vhe_verify_preflight,
    },
};

use crate::{
    OracleRounding, VHEOracle,
    eval::{Arith, Claimed, Seed, is_canonical, satisfies},
};

/// What every arena query returns: the oracle heap-allocates its temporaries.
const ARENA_BYTES: usize = 0;

impl<W: OracleRounding> ProverBackend for VHEOracle<W> {
    const WIRE_TAG: u32 = W::WIRE_TAG;
    const ROUNDING: Rounding = W::ROUNDING;
    const ZERO_KNOWLEDGE: bool = false;
    const TRANSPARENT_TEST_SYSTEM: bool = true;

    type Params = ();
    type ProverHandle = ();
    type VerifierHandle = ();
    type ProverCircuit = ();
    /// The arithmetic the verifier evaluates the circuit in, at the largest degree of its values and nodes, which
    /// samples under the common PRNG of the sampled values of the circuit.
    type VerifierCircuit = Module<Arith>;
    type Opening = OracleOpening;
    type Arena = ();
    type Session = OracleSession;
}

/// The columns an anchor commits to, in host words, as its payload holds them: the oracle commits in the clear.
#[derive(Default)]
pub struct OracleOpening {
    columns: Vec<u8>,
}

impl Wipe for OracleOpening {
    fn wipe(&mut self) {
        wipe_bytes(&mut self.columns);
    }
}

/// What the oracle holds of a proof in progress, in host words.
pub struct OracleSession {
    /// Per value of the block in progress, the words it was fed, then the seed of a sampled value, empty when the
    /// session was not fed it.
    fed: Vec<Vec<u8>>,
    /// Per node of the block in progress, the words of the accumulator it was fed, or those of the quotient then
    /// of the remainder of its carry, empty when it was fed neither.
    summed: Vec<Vec<u8>>,
    /// The accumulators and the carries of the complete blocks, in block then node order.
    sums: Vec<u8>,
    claims: Vec<Claim>,
    /// Per anchor, the columns its opening carries: the coins of a block derive from those of a secret key.
    openings: Vec<Vec<u8>>,
    /// The tags of the complete blocks with coins, in order.
    tags: Vec<PublicSeed>,
    /// The values of the complete blocks the verifier does not hold, in block then value order, a sampled one
    /// followed by its seed.
    payload: Vec<u8>,
    /// Per anchor, the digest of the columns its opening carries, then per complete block the digest of the
    /// values it was fed that the verifier holds, in value order: a proof is of the values its session was opened
    /// with and fed, those the verifier supplies or has an anchor to included.
    bound: Vec<u8>,
}

impl Wipe for OracleSession {
    fn wipe(&mut self) {
        self.fed
            .iter_mut()
            .chain(&mut self.summed)
            .chain(&mut self.openings)
            .for_each(|words| wipe_bytes(words));
        wipe_bytes(&mut self.payload);
        wipe_bytes(&mut self.sums);
        wipe_bytes(&mut self.bound);
    }
}

/// What a digest names, which separates digests of equal bytes.
#[derive(Clone, Copy)]
#[repr(u8)]
enum Domain {
    Circuit,
    Anchor,
    Chain,
    /// The values of a block the verifier supplies.
    Supplied,
    /// The columns an opening holds.
    Opening,
    /// The secret key the coins of a block derive from.
    Key,
    /// What the coins of a block are bound to beside that key.
    Context,
    Tag,
    Seed,
}

/// 32 bytes separating the inputs a test gives the oracle: four FNV-1a lanes, which resist no adversary.
fn digest(domain: Domain, bytes: impl IntoIterator<Item = u8>) -> Digest {
    let mut lanes: [u64; 4] = std::array::from_fn(|i| 0xcbf2_9ce4_8422_2325 ^ ((domain as u64) << 8 | i as u64));
    for byte in bytes {
        for lane in &mut lanes {
            *lane = (*lane ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let mut digest = [0; 32];
    for (chunk, lane) in digest.chunks_exact_mut(8).zip(lanes) {
        chunk.copy_from_slice(&lane.to_le_bytes());
    }
    Digest::from(digest)
}

fn circuit_digest<Rg: Ring>(circuit: &Circuit<Rg>) -> Digest {
    digest(Domain::Circuit, circuit.encoding())
}

fn chain_digest<Rg: Ring>(chain: &CircuitChain<Rg>) -> Digest {
    digest(Domain::Chain, chain.encoding())
}

/// The tag and the seed of the coins of block `block` of `chain`, proven relative to the anchors of digests
/// `anchors`, `None` for a block without coins: digests, which resist no adversary, of `columns`, the words of the
/// secret key the coins derive from, of the chain, which states the sequence number of the block, of the place of
/// the block in it, of the anchors and of `private`, the words of its private values, in order. The seed is the
/// digest of the key and of the tag.
fn coins<Rg: Ring>(
    chain: &CircuitChain<Rg>,
    block: usize,
    anchors: impl Iterator<Item = Digest>,
    columns: &[u8],
    private: &[u8],
) -> Option<(Seed, Seed)> {
    chain.blocks()[block].coins?;
    let key: Digest = digest(Domain::Key, columns.iter().copied());
    let mut stated: Vec<u8> = chain_digest(chain).as_bytes().to_vec();
    stated.extend((block as u64).to_le_bytes());
    anchors.for_each(|anchor| stated.extend(anchor.as_bytes()));
    stated.extend(private);
    let context: Digest = digest(Domain::Context, stated.iter().copied());
    wipe_bytes(&mut stated);
    let keyed = |domain, of: Digest| *digest(domain, key.as_bytes().iter().chain(of.as_bytes()).copied()).as_bytes();
    let tag: Seed = keyed(Domain::Tag, context);
    Some((tag, keyed(Domain::Seed, Digest::from(tag))))
}

/// The anchor of `chain` to the secret key the coins of block `block` derive from, `None` for a block without coins.
fn coins_anchor<Rg: Ring>(chain: &CircuitChain<Rg>, block: usize) -> Option<usize> {
    let coins = chain.blocks()[block].coins?;
    Some(chain.secrets()[coins.secret].anchor.expect("a secret key is anchored"))
}

/// The coins of block `block` of `chain`, the block in progress of a session of state `state`, from the private
/// values it was fed.
fn session_coins<Rg: Ring>(chain: &CircuitChain<Rg>, block: usize, state: &OracleSession) -> Option<(Seed, Seed)> {
    let anchor: usize = coins_anchor(chain, block)?;
    let mut private: Vec<u8> = Vec::new();
    for (value, words) in chain.circuit(block).values().iter().zip(&state.fed) {
        if matches!(value.kind, CircuitValueKind::Private { .. }) {
            private.extend_from_slice(words);
        }
    }
    let anchors = state.claims.iter().map(|claim| claim.anchor);
    let coins: Option<(Seed, Seed)> = coins(chain, block, anchors, &state.openings[anchor], &private);
    wipe_bytes(&mut private);
    coins
}

/// Per value of block `block` of `chain`, whether it travels in the proof: the verifier has neither it nor an
/// anchor to it, and no wire brings it from a block before.
fn in_payload<Rg: Ring>(chain: &CircuitChain<Rg>, block: usize) -> Vec<bool> {
    let live: Vec<(usize, usize)> = chain.live(block);
    let values = chain.circuit(block).values().iter().zip(chain.wired_in(block));
    values
        .enumerate()
        .map(|(index, (value, wired_in))| {
            let hidden = matches!(
                value.kind,
                CircuitValueKind::Private { .. } | CircuitValueKind::Sampled { .. } | CircuitValueKind::Internal
            );
            let forwarded = live.contains(&(block, index)) && !chain.blocks()[block].is_external(index);
            wired_in.is_none() && (hidden || forwarded)
        })
        .collect()
}

/// The digest of an anchor to columns of `layouts`, each of `law`, whose distribution has a wire form.
fn anchor_digest(law: AnchorLaw, layouts: &[CircuitValueLayout], payload: &[u8]) -> Digest {
    let mut bytes: Vec<u8> = Vec::new();
    match law {
        AnchorLaw::Secret(dist) => {
            bytes.push(0);
            dist.write_to(&mut bytes).expect("a distribution with a law has a wire form");
        }
        AnchorLaw::Canonical => bytes.push(1),
    }
    for layout in layouts {
        for dimension in [layout.n, layout.base2k, layout.size] {
            bytes.extend((dimension as u64).to_le_bytes());
        }
    }
    digest(Domain::Anchor, bytes.into_iter().chain(payload.iter().copied()))
}

/// Whether `column`, the coefficients of one secret column, is in the support of `dist`, at its Hamming weight when
/// `dist` fixes one, as `Anchor` states it.
fn is_of(dist: Distribution, column: &[i64]) -> bool {
    let weight = || column.iter().filter(|c| **c != 0).count();
    let ternary = || column.iter().all(|c| (-1..=1).contains(c));
    let binary = || column.iter().all(|c| (0..=1).contains(c));
    match dist {
        Distribution::TernaryFixed(h) => ternary() && weight() == h,
        Distribution::TernaryProb(_) => ternary(),
        Distribution::BinaryFixed(h) => binary() && weight() == h,
        Distribution::BinaryProb(_) => binary(),
        Distribution::BinaryBlock(b) => {
            b != 0 && binary() && column.chunks(b).all(|block| block.iter().filter(|c| **c != 0).count() <= 1)
        }
        Distribution::ZERO => weight() == 0,
        Distribution::NONE | Distribution::ENCAPSULATED(_) => false,
    }
}

/// The words of a host column in the proof's little-endian limb order.
fn column_bytes<Rg: Ring>(host: &VecZnxOwned<i64, Rg>, col: usize) -> impl Iterator<Item = u8> + '_ {
    (0..host.size()).flat_map(move |j| host.at(col, j).iter().flat_map(|word| word.to_le_bytes()))
}

/// Gathers only the visible words of one column, whose storage the caller checked. The shape's offsets include both
/// the limb stride and the coefficient window.
fn host_column<BE: Backend, W>(data: &BE::BufRef<'_>, shape: VecZnxShape, col: usize) -> AlignedBuf {
    let limb_bytes = shape.n().checked_mul(size_of::<W>()).expect("limb size overflow");
    let len = shape.size().checked_mul(limb_bytes).expect("column size overflow");
    let offset = |j| {
        shape
            .scalar_offset(col, j)
            .checked_mul(size_of::<W>())
            .expect("column offset overflow")
    };
    let mut host = alloc_aligned::<u8>(len);
    if len != 0 && shape.is_dense() && shape.cols() == 1 {
        BE::copy_view_to_host(&BE::region_ref(data, offset(0), len), &mut host[..len]);
    } else if len != 0 {
        for (j, limb) in host[..len].chunks_exact_mut(limb_bytes).enumerate() {
            BE::copy_view_to_host(&BE::region_ref(data, offset(j), limb_bytes), limb);
        }
    }
    host
}

/// Appends a column to the proof or commitment in little-endian limb order.
fn append_column<BE: Backend<ZnxWord = i64>, Rg: Ring>(bytes: &mut Vec<u8>, a: &VecZnxBackendRef<'_, BE, Rg>, a_col: usize) {
    let data = host_column::<BE, i64>(a.data(), a.shape(), a_col);
    let mut host: VecZnxOwned<i64, Rg> = VecZnx::from_data(data, a.n(), 1, a.size());
    bytes.reserve(a.n() * a.size() * size_of::<i64>());
    bytes.extend(column_bytes(&host, 0));
    wipe_bytes(host.data_mut());
}

/// The residual bit shift and the raw words aligned to the logical accumulator, in little-endian order.
fn sum_to_bytes<BE: Backend, Rg: Ring>(
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_col: usize,
    layout: CircuitValueLayout,
    offset: i64,
) -> Vec<u8>
where
    BE::BigWord: Into<i128>,
{
    let data = host_column::<BE, BE::BigWord>(&a.data, a.shape(), a_col);
    let mut host: VecZnxBig<AlignedBuf, BE::BigWord, BE, Rg> = VecZnxBig::from_data(data, a.n(), 1, a.size());
    let (raw, pad, count, shift) = accumulator_window(layout.base2k, layout.size, host.size(), offset);
    let stride = layout.n * size_of::<i128>();
    let length = 1 + stride * layout.size;
    let mut bytes = Vec::with_capacity(length);
    bytes.push(shift as u8);
    bytes.resize(1 + pad * stride, 0);
    for j in raw..raw + count {
        for &word in host.at(0, j) {
            bytes.extend_from_slice(&Into::<i128>::into(word).to_le_bytes());
        }
    }
    wipe_bytes(&mut host.data);
    bytes.resize(length, 0);
    bytes
}

fn value_bytes(layout: &CircuitValueLayout) -> Option<usize> {
    layout.n.checked_mul(layout.size)?.checked_mul(8)
}

/// What a session is fed: a value of its block in progress, or the accumulator or the carry of one of its nodes.
#[derive(Clone, Copy)]
enum Held {
    Value(usize),
    Sum(usize),
}

/// What a proof of an oracle fed `rounding` holds of node `node` of `circuit`, read from the head of `bytes`,
/// which it leaves past it: `None` unless the bytes are there.
fn claimed_from_bytes<Rg: OracleRing>(
    chain: &CircuitChain<Rg>,
    block: usize,
    node: usize,
    rounding: Rounding,
    bytes: &mut &[u8],
) -> Option<Claimed<Rg>> {
    let circuit = chain.circuit(block);
    match (rounding, circuit.accumulator(node)) {
        (Rounding::Values, _) | (_, None) => Some(Claimed::Nothing),
        (Rounding::Sum, Some(layout)) => {
            let shift = u32::from(take(bytes, 1)?[0]);
            if shift as usize >= layout.base2k {
                return None;
            }
            let words = take(bytes, value_bytes(&layout)?.checked_mul(2)?)?.chunks_exact(16);
            Some(Claimed::Sum {
                shift,
                words: words
                    .map(|word| i128::from_le_bytes(word.try_into().expect("chunks of 16 bytes")))
                    .collect(),
            })
        }
        (Rounding::Carry, Some(_)) => {
            let quotient: VecZnxOwned<i64, Rg> = column_from_bytes(bytes, chain.quotient(block, node)?)?;
            let remainder: Option<VecZnxOwned<i64, Rg>> = match circuit.remainder(node) {
                Some(layout) => Some(column_from_bytes(bytes, layout)?),
                None => None,
            };
            Some(Claimed::Carry(quotient, remainder))
        }
    }
}

/// The first `len` bytes of `bytes`, which it leaves past them.
fn take<'a>(bytes: &mut &'a [u8], len: usize) -> Option<&'a [u8]> {
    let (head, tail) = bytes.split_at_checked(len)?;
    *bytes = tail;
    Some(head)
}

/// Reads a column of `layout` from the head of `bytes`, as [`column_bytes`] writes it.
fn column_from_bytes<Rg: Ring>(bytes: &mut &[u8], layout: CircuitValueLayout) -> Option<VecZnxOwned<i64, Rg>> {
    let mut words = take(bytes, value_bytes(&layout)?)?.chunks_exact(8);
    let mut column: VecZnxOwned<i64, Rg> = vec_znx_alloc_zeroed::<Arith, Rg>(layout.n, 1, layout.size);
    for j in 0..layout.size {
        for (dst, word) in column.at_mut(0, j).iter_mut().zip(&mut words) {
            *dst = i64::from_le_bytes(word.try_into().expect("chunks of 8 bytes"));
        }
    }
    Some(column)
}

/// A value read on the host, with its seed when it is sampled.
type Read<Rg> = (VecZnxOwned<i64, Rg>, Option<Seed>);

/// Splits `bytes` into values of `layouts`, in order, each followed by its seed when the layout is one of a sampled
/// value, `None` unless the bytes are exactly theirs.
fn values_from_bytes<Rg: Ring>(
    mut bytes: &[u8],
    layouts: impl Iterator<Item = (CircuitValueLayout, bool)>,
) -> Option<Vec<Read<Rg>>> {
    let values: Vec<Read<Rg>> = layouts
        .map(|(layout, sampled)| {
            let value: VecZnxOwned<i64, Rg> = column_from_bytes(&mut bytes, layout)?;
            let seed: Option<Seed> = match sampled {
                true => Some(take(&mut bytes, 32)?.try_into().expect("a seed of 32 bytes")),
                false => None,
            };
            Some((value, seed))
        })
        .collect::<Option<_>>()?;
    bytes.is_empty().then_some(values)
}

/// The columns `anchor` commits to, `None` unless its payload is exactly theirs.
fn anchored_columns<Rg: Ring>(anchor: &Anchor) -> Option<Vec<Read<Rg>>> {
    values_from_bytes(anchor.payload(), anchor.layouts().iter().map(|layout| (*layout, false)))
}

fn is_sampled(kind: CircuitValueKind) -> bool {
    matches!(kind, CircuitValueKind::Sampled { .. })
}

unsafe impl<W: OracleRounding> VHEHandleImpl for VHEOracle<W> {
    fn prover_new(_params: &()) -> Prover<Self> {
        Prover::from_handle(())
    }

    fn verifier_new(_params: &()) -> Verifier<Self> {
        Verifier::from_handle(())
    }

    fn proof_arena_alloc(bytes: usize) -> ProofArena<Self> {
        ProofArena::from_data(bytes, ())
    }

    fn vhe_anchor_verify_arena_bytes(_verifier: &Verifier<Self>, _layouts: &[CircuitValueLayout]) -> usize {
        ARENA_BYTES
    }

    /// Reads the payload as the words of each column and checks each against `law`.
    fn vhe_anchor_verify(
        _verifier: &Verifier<Self>,
        law: AnchorLaw,
        a: &Anchor,
        layouts: &[CircuitValueLayout],
        arena: &mut ProofArena<Self>,
    ) -> Result<()> {
        assert_anchor_law(law, layouts);
        arena.assert_capacity(ARENA_BYTES);
        anchor_header_check::<Self>(a, law, layouts)?;
        // The ring of the columns is not read: a law is about their words.
        let columns: Vec<Read<Standard>> = anchored_columns(a).ok_or(VHEError::Malformed)?;
        if *a.digest() != anchor_digest(law, layouts, a.payload()) {
            return Err(VHEError::Rejected);
        }
        let holds = |((column, _), layout): (&Read<Standard>, &CircuitValueLayout)| match law {
            // A secret has one limb.
            AnchorLaw::Secret(dist) => is_of(dist, column.at(0, 0)),
            AnchorLaw::Canonical => is_canonical(column, layout.base2k, layout.size * layout.base2k),
        };
        match columns.iter().zip(layouts).all(holds) {
            true => Ok(()),
            false => Err(VHEError::Rejected),
        }
    }
}

unsafe impl<Rg: OracleRing, W: OracleRounding> VHECircuitPrepareImpl<Rg> for VHEOracle<W> {
    fn vhe_prover_circuit_prepare(_prover: &Prover<Self>, circuit: &Circuit<Rg>) -> ProverCircuitPrepared<Self, Rg> {
        ProverCircuitPrepared::from_data(circuit.clone(), circuit_digest(circuit), ())
    }

    fn vhe_verifier_circuit_prepare(_verifier: &Verifier<Self>, circuit: &Circuit<Rg>) -> VerifierCircuitPrepared<Self, Rg> {
        let degrees = circuit.values().iter().map(|value| value.layout.n);
        let nodes = (0..circuit.nodes().len()).map(|node| circuit.node_degree(node));
        let n: usize = degrees.chain(nodes).max().expect("a circuit has a value");
        let sampled = circuit.values().iter().find_map(|value| match value.kind {
            CircuitValueKind::Sampled { prng, .. } => Some(prng),
            _ => None,
        });
        let module: Module<Arith> = match sampled {
            Some(PRNGId::Poseidon2) => Module::<Arith>::with_prng::<Poseidon2>(n as u64),
            Some(PRNGId::ChaCha8) | None => Module::<Arith>::new(n as u64),
        };
        VerifierCircuitPrepared::from_data(circuit.clone(), circuit_digest(circuit), module)
    }
}

unsafe impl<Rg: OracleRing, W: OracleRounding> VHESessionImpl<Rg> for VHEOracle<W> {
    fn vhe_session_arena_bytes(
        _prover: &Prover<Self>,
        _circuits: &[&ProverCircuitPrepared<Self, Rg>],
        _chain: &CircuitChain<Rg>,
    ) -> usize {
        ARENA_BYTES
    }

    /// The oracle draws nothing from `source_xr`.
    fn vhe_session_open<'a>(
        _prover: &Prover<Self>,
        circuits: &'a [&'a ProverCircuitPrepared<Self, Rg>],
        chain: &'a CircuitChain<Rg>,
        anchors: &[&Anchor],
        openings: &[&Opening<Self>],
        _source_xr: &mut Source,
        arena: &'a mut ProofArena<Self>,
    ) -> ProverSession<'a, Self, Rg> {
        assert_session_operands(circuits, chain, anchors, openings);
        arena.assert_capacity(ARENA_BYTES);

        let claims = |anchor: &&Anchor| Claim {
            anchor: *anchor.digest(),
        };
        let opened = |opening: &&Opening<Self>| *digest(Domain::Opening, opening.data().columns.iter().copied()).as_bytes();
        let state = OracleSession {
            fed: Vec::new(),
            summed: Vec::new(),
            sums: Vec::new(),
            claims: anchors.iter().map(claims).collect(),
            openings: openings.iter().map(|opening| opening.data().columns.clone()).collect(),
            tags: Vec::new(),
            payload: Vec::new(),
            bound: openings.iter().flat_map(opened).collect(),
        };
        let mut session = ProverSession::from_data(circuits, chain, arena, state);
        session.drain_complete(|s| complete_block(s, s.block()));
        session
    }

    /// The digests `coins` defines, of the columns the opening carries and of the private values the block was
    /// fed.
    fn vhe_session_coins(
        _prover: &Prover<Self>,
        res_tag: &mut PublicSeed,
        res_seed: &mut PrivateSeed,
        session: &mut ProverSession<'_, Self, Rg>,
    ) {
        session.assert_coins();
        let coins: Option<(Seed, Seed)> = session_coins(session.chain(), session.block(), session.data());
        let (tag, mut seed): (Seed, Seed) = coins.expect("the session found its block in progress to have coins");
        *res_tag = PublicSeed::from(tag);
        res_seed.copy_from(&PrivateSeed::from(seed));
        wipe_bytes(&mut seed);
    }

    /// Writes the digest of what each opening carries and of what each block was fed of the
    /// values the verifier supplies, then the values of every block the verifier does not hold, then the
    /// accumulators or the carries it was fed, in the clear. The tags are those of the blocks with coins.
    fn vhe_session_finish(_prover: &Prover<Self>, res: &mut Proof, session: ProverSession<'_, Self, Rg>) {
        session.assert_complete();

        let chain: &CircuitChain<Rg> = session.chain();
        let mut payload: Vec<u8> = session.data().bound.clone();
        payload.extend_from_slice(&session.data().payload);
        payload.extend_from_slice(&session.data().sums);
        let state: &OracleSession = session.data();
        let proof = CircuitProof::new(
            Self::WIRE_TAG,
            chain_digest(chain),
            state.claims.clone(),
            state.tags.clone(),
            payload,
        );
        *res = match chain.kind() {
            ProofKind::Circuit => Proof::Circuit(proof),
            ProofKind::Encryption => Proof::Encryption(proof),
        };
    }
}

unsafe impl<BE: Backend, W: OracleRounding> VHECommitSizeImpl<BE> for VHEOracle<W> {
    fn vhe_commit_tmp_bytes(_prover: &Prover<Self>, _module: &Module<BE>, _layouts: &[CircuitValueLayout]) -> usize {
        0
    }

    fn vhe_commit_arena_bytes(_prover: &Prover<Self>, _module: &Module<BE>, _layouts: &[CircuitValueLayout]) -> usize {
        ARENA_BYTES
    }
}

unsafe impl<BE: Backend<ZnxWord = i64>, Rg: OracleRing, W: OracleRounding> VHECommitImpl<BE, Rg> for VHEOracle<W> {
    /// Writes the columns in the clear: the oracle draws nothing from `source_xr` and takes no scratch.
    fn vhe_commit(
        prover: &Prover<Self>,
        module: &Module<BE>,
        law: AnchorLaw,
        res: &mut Anchor,
        res_opening: &mut Opening<Self>,
        a: &[VecZnxBackendRef<'_, BE, Rg>],
        layouts: &[CircuitValueLayout],
        _source_xr: &mut Source,
        arena: &mut ProofArena<Self>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        let columns = || a.iter().flat_map(|a| (0..a.cols()).map(move |col| (a, col)));
        assert_commit_operands(a, law, layouts);
        columns().for_each(|(a, _)| assert_module_degree(module, a.n()));
        columns().for_each(|(a, col)| assert_column_storage::<BE, i64>(a.data(), a.shape(), col));
        assert_commit_scratch(scratch, Self::vhe_commit_tmp_bytes(prover, module, layouts));
        arena.assert_capacity(ARENA_BYTES);

        let mut payload: Vec<u8> = Vec::new();
        columns().for_each(|(a, col)| append_column::<BE, Rg>(&mut payload, a, col));
        let digest: Digest = anchor_digest(law, layouts, &payload);
        *res_opening = Opening::from_data(OracleOpening {
            columns: payload.clone(),
        });
        *res = Anchor::new(Self::WIRE_TAG, digest, law, layouts.to_vec(), payload);
    }
}

unsafe impl<BE, Rg: OracleRing, W: OracleRounding> VHESessionFeedImpl<BE, Rg> for VHEOracle<W>
where
    BE: Backend<ZnxWord = i64>,
    BE::BigWord: Into<i128>,
{
    /// Copies the column to the host, where the oracle runs. A block that lacks no value is proven before the call
    /// returns: the oracle keeps the values the verifier does not hold, and evaluates nothing.
    fn vhe_session_feed(
        _prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self, Rg>,
        value: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
    ) {
        assert_module_degree(module, a.n());
        assert_column_storage::<BE, i64>(a.data(), a.shape(), a_col);
        hold(
            session,
            Held::Value(value),
            |s| s.accept(value, a, a_col),
            |_| {
                let mut bytes = Vec::new();
                append_column::<BE, Rg>(&mut bytes, a, a_col);
                bytes
            },
        );
    }

    /// As `vhe_session_feed`, the seed kept after the words of the column.
    fn vhe_session_feed_sampled(
        _prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self, Rg>,
        value: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        seed: &PrivateSeed,
    ) {
        assert_module_degree(module, a.n());
        assert_column_storage::<BE, i64>(a.data(), a.shape(), a_col);
        hold(
            session,
            Held::Value(value),
            |s| s.accept_sampled(value, a, a_col),
            |_| {
                let mut bytes = Vec::new();
                append_column::<BE, Rg>(&mut bytes, a, a_col);
                bytes.extend_from_slice(seed.as_bytes());
                bytes
            },
        );
    }

    /// Copies the limbs of the accumulator to the host, as words of 128 bits.
    fn vhe_session_feed_accumulator(
        _prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self, Rg>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, BE, Rg>,
        a_col: usize,
    ) {
        assert_module_degree(module, a.n());
        assert_column_storage::<BE, BE::BigWord>(&a.data, a.shape(), a_col);
        hold(
            session,
            Held::Sum(node),
            |s| s.accept_accumulator(node, a, a_col),
            |circuit| sum_to_bytes::<BE, Rg>(a, a_col, circuit.accumulator(node).expect("an accepted node has a sum"), 0),
        );
    }

    fn vhe_session_feed_accumulator_at(
        _prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self, Rg>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, BE, Rg>,
        a_col: usize,
        offset: i64,
    ) {
        assert_module_degree(module, a.n());
        assert_column_storage::<BE, BE::BigWord>(&a.data, a.shape(), a_col);
        hold(
            session,
            Held::Sum(node),
            |s| s.accept_padded_accumulator(node, a, a_col),
            |circuit| {
                sum_to_bytes::<BE, Rg>(
                    a,
                    a_col,
                    circuit.accumulator(node).expect("an accepted node has a sum"),
                    offset,
                )
            },
        );
    }

    /// Copies the limbs of the quotient, then those of the remainder, to the host.
    fn vhe_session_feed_carry(
        _prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self, Rg>,
        node: usize,
        quotient: &VecZnxBackendRef<'_, BE, Rg>,
        quotient_col: usize,
        remainder: Option<(&VecZnxBackendRef<'_, BE, Rg>, usize)>,
    ) {
        assert_module_degree(module, quotient.n());
        if let Some((remainder, _)) = remainder {
            assert_module_degree(module, remainder.n());
        }
        assert_column_storage::<BE, i64>(quotient.data(), quotient.shape(), quotient_col);
        if let Some((remainder, remainder_col)) = remainder {
            assert_column_storage::<BE, i64>(remainder.data(), remainder.shape(), remainder_col);
        }
        hold(
            session,
            Held::Sum(node),
            |s| s.accept_carry(node, quotient, quotient_col, remainder),
            |_| {
                let mut bytes = Vec::new();
                append_column::<BE, Rg>(&mut bytes, quotient, quotient_col);
                if let Some((remainder, remainder_col)) = remainder {
                    append_column::<BE, Rg>(&mut bytes, remainder, remainder_col);
                }
                bytes
            },
        );
    }
}

unsafe impl<BE: Backend<ZnxWord = i64> + HalVecZnxImpl<Rg>, Rg: OracleRing, W: OracleRounding> VHEVerifyImpl<BE, Rg>
    for VHEOracle<W>
{
    /// The scratch of the check of the masks.
    fn vhe_verify_tmp_bytes(
        _verifier: &Verifier<Self>,
        _module: &Module<BE>,
        _circuits: &[&VerifierCircuitPrepared<Self, Rg>],
        chain: &CircuitChain<Rg>,
    ) -> usize {
        vhe_verify_masks_host_tmp_bytes::<BE, Rg>(chain)
    }

    fn vhe_verify_arena_bytes(
        _verifier: &Verifier<Self>,
        _module: &Module<BE>,
        _circuits: &[&VerifierCircuitPrepared<Self, Rg>],
        _chain: &CircuitChain<Rg>,
    ) -> usize {
        ARENA_BYTES
    }

    /// Rebuilds the assignment of each block from its instance, the keys, the anchors, the blocks before and the
    /// proof, and evaluates its circuit on it in the arithmetic of `poulpy-cpu-oracle`. An accumulator the proof
    /// holds is the sum that evaluation finds, limb for limb, and a carry the one of the rounding of that sum. The
    /// tag of a block with coins is the one `coins` gives on that assignment, the seeds of its sampled values
    /// those its seed draws, in order, and its masks the draws of that tag
    /// ([`vhe_verify_preflight`]).
    ///
    /// # Panics
    ///
    /// Also when a sum or a product of a circuit leaves the exact range of that arithmetic, which the chain, the
    /// instances, the keys and the anchors decide, never the proof.
    fn vhe_verify(
        verifier: &Verifier<Self>,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<Self, Rg>],
        chain: &CircuitChain<Rg>,
        instances: &[&Instance<BE, Rg>],
        keys: &VerifierKeys<BE, Rg>,
        anchors: &[&Anchor],
        proof: &Proof,
        arena: &mut ProofArena<Self>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let payload = vhe_verify_preflight(
            verifier,
            module,
            circuits,
            chain,
            instances,
            keys,
            anchors,
            &chain_digest(chain),
            proof,
            arena,
            scratch,
        )?;
        verify_payload(circuits, chain, anchors, proof.tags(), payload, |block, value, slot| {
            let column = slot.map_or_else(|| instances[block].at(value), |slot| keys.at(slot));
            let view = vec_znx_backend_ref::<BE, Rg>(column);
            let data = host_column::<BE, i64>(view.data(), view.shape(), 0);
            VecZnx::from_data(data, view.n(), 1, view.size())
        })
    }
}

/// Checks the payload against the circuits of `chain` after the header and masks have been checked. `supplied` reads the
/// column the verifier holds of a value of a block, given its index among the shared columns when it has one.
fn verify_payload<Rg: OracleRing, W: OracleRounding>(
    circuits: &[&VerifierCircuitPrepared<VHEOracle<W>, Rg>],
    chain: &CircuitChain<Rg>,
    anchors: &[&Anchor],
    tags: &[PublicSeed],
    payload: &[u8],
    supplied: impl Fn(usize, usize, Option<usize>) -> VecZnxOwned<i64, Rg>,
) -> Result<()> {
    let anchored: Vec<Vec<Read<Rg>>> = anchors
        .iter()
        .map(|anchor| anchored_columns(anchor))
        .collect::<Option<_>>()
        .ok_or(VHEError::Malformed)?;

    let blocks: usize = chain.blocks().len();
    let (opened, payload): (&[u8], &[u8]) = payload.split_at_checked(32 * anchors.len()).ok_or(VHEError::Malformed)?;
    let (bound, payload): (&[u8], &[u8]) = payload.split_at_checked(32 * blocks).ok_or(VHEError::Malformed)?;
    let layouts: Vec<(CircuitValueLayout, bool)> = (0..blocks)
        .flat_map(|block| {
            let values = chain.circuit(block).values().iter().zip(in_payload(chain, block));
            values.filter_map(|(value, in_payload)| in_payload.then_some((value.layout, is_sampled(value.kind))))
        })
        .collect();
    // The values, then the accumulators or the carries, each of a size the chain fixes.
    let values_bytes: Option<usize> = layouts.iter().try_fold(0usize, |bytes, (layout, sampled)| {
        bytes
            .checked_add(value_bytes(layout)?)?
            .checked_add(if *sampled { 32 } else { 0 })
    });
    let (payload, mut sums): (&[u8], &[u8]) = values_bytes
        .and_then(|bytes| payload.split_at_checked(bytes))
        .ok_or(VHEError::Malformed)?;
    let mut proven = values_from_bytes::<Rg>(payload, layouts.into_iter())
        .ok_or(VHEError::Malformed)?
        .into_iter();
    let mut summed: Vec<Vec<Claimed<Rg>>> = Vec::with_capacity(blocks);
    for block in 0..blocks {
        let claimed: Option<Vec<Claimed<Rg>>> = (0..chain.circuit(block).nodes().len())
            .map(|node| claimed_from_bytes(chain, block, node, W::ROUNDING, &mut sums))
            .collect();
        summed.push(claimed.ok_or(VHEError::Malformed)?);
    }
    if !sums.is_empty() {
        return Err(VHEError::Malformed);
    }

    // The columns the session was opened with are those the anchors commit to.
    let opens = |(anchor, opened): (&&Anchor, &[u8])| {
        digest(Domain::Opening, anchor.payload().iter().copied())
            .as_bytes()
            .as_slice()
            == opened
    };
    if !anchors.iter().zip(opened.chunks_exact(32)).all(opens) {
        return Err(VHEError::Rejected);
    }

    // A session is fed a column of a key or of a constant by the first block that names it.
    let shared = |operands: &[CircuitChainOperand]| operands.iter().map(|operand| operand.layouts.len()).sum::<usize>();
    let mut fed: Vec<bool> = vec![false; shared(chain.keys()) + shared(chain.constants()) + shared(chain.secrets())];
    // The verified columns a later block takes, by source block and value.
    let mut wired: HashMap<(usize, usize), VecZnxOwned<i64, Rg>> = HashMap::new();
    // The header check found one tag per block with coins.
    let mut tags = tags.iter();
    for block in 0..blocks {
        let circuit: &Circuit<Rg> = chain.circuit(block);
        let module: &Module<Arith> = circuits[chain.blocks()[block].circuit].data();
        let (wired_in, in_payload, slots) = (chain.wired_in(block), in_payload(chain, block), chain.shared_columns(block));
        let block_anchors: Vec<usize> = chain.block_anchors(block);
        let value = |index: usize| -> Read<Rg> {
            if let Some(source) = wired_in[index] {
                return (wired[&source].clone(), None);
            }
            if let CircuitValueKind::Anchored { anchor, col } = circuit.values()[index].kind {
                return anchored[block_anchors[anchor]][col].clone();
            }
            if in_payload[index] {
                return proven.next().expect("one value per value in the proof");
            }
            (supplied(block, index, slots[index]), None)
        };
        let (assignment, seeds): (Vec<VecZnxOwned<i64, Rg>>, Vec<Option<Seed>>) = (0..circuit.values().len()).map(value).unzip();

        // A public input holds digits. The nodes check what they write, a wire brings a column its source block
        // checked, and a constant may hold any word.
        let mut bounded: Vec<bool> = circuit.written().iter().map(|written| !written).collect();
        for operand in circuit.operands() {
            if operand.role == CircuitOperandRole::Constant {
                bounded[operand.start..operand.start + operand.cols].fill(false);
            }
        }
        let holds_digits = |(index, column): (usize, &VecZnxOwned<i64, Rg>)| {
            let value = circuit.values()[index];
            let half: u64 = 1 << (value.layout.base2k - 1);
            !bounded[index]
                || value.kind != CircuitValueKind::Public
                || wired_in[index].is_some()
                || (0..column.size()).all(|j| column.at(0, j).iter().all(|word| word.unsigned_abs() <= half))
        };
        if !assignment.iter().enumerate().all(holds_digits) {
            return Err(VHEError::Rejected);
        }

        // The values the verifier supplied are those the session was fed.
        let supplied = assignment
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                wired_in[*index].is_none()
                    && !in_payload[*index]
                    && !matches!(circuit.values()[*index].kind, CircuitValueKind::Anchored { .. })
                    && slots[*index].is_none_or(|slot| !std::mem::replace(&mut fed[slot], true))
            })
            .flat_map(|(_, column)| column_bytes(column, 0));
        if digest(Domain::Supplied, supplied).as_bytes().as_slice() != &bound[32 * block..32 * (block + 1)] {
            return Err(VHEError::Rejected);
        }
        if !satisfies(module, circuit, &assignment, &seeds, &summed[block], |node| {
            chain.quotient(block, node)
        }) {
            return Err(VHEError::Rejected);
        }
        if let Some(anchor) = coins_anchor(chain, block) {
            let private: Vec<u8> = circuit
                .values()
                .iter()
                .zip(&assignment)
                .filter(|(value, _)| matches!(value.kind, CircuitValueKind::Private { .. }))
                .flat_map(|(_, column)| column_bytes(column, 0))
                .collect();
            let digests = anchors.iter().map(|anchor| *anchor.digest());
            let (tag, seed): (Seed, Seed) = coins(chain, block, digests, anchors[anchor].payload(), &private)
                .expect("a block with an anchor of coins has coins");
            let mut source: Source = module.source(seed);
            let mut sampled = circuit.sampled().into_iter();
            let drawn: bool = sampled.all(|value| seeds[value] == Some(*source.new_private_seed().as_bytes()));
            if tags.next().map(PublicSeed::as_bytes) != Some(&tag) || !drawn {
                return Err(VHEError::Rejected);
            }
        }

        let live: Vec<(usize, usize)> = chain.live(block);
        wired.extend(
            assignment
                .into_iter()
                .enumerate()
                .map(|(value, column)| ((block, value), column)),
        );
        wired.retain(|source, _| live.contains(source));
    }
    Ok(())
}

/// Copy a feed only after acceptance, using the original block even if acceptance advanced the session.
fn hold<'a, Rg: Ring, W: OracleRounding>(
    session: &mut ProverSession<'a, VHEOracle<W>, Rg>,
    held: Held,
    accept: impl FnOnce(&mut ProverSession<'a, VHEOracle<W>, Rg>) -> bool,
    bytes: impl FnOnce(&Circuit<Rg>) -> Vec<u8>,
) {
    session.record_feed(
        accept,
        |session, block| {
            let circuit = session.chain().circuit(block);
            let state = session.data_mut();
            state.fed.resize(circuit.values().len(), Vec::new());
            state.summed.resize(circuit.nodes().len(), Vec::new());
            match held {
                Held::Value(value) => state.fed[value] = bytes(circuit),
                Held::Sum(node) => state.summed[node] = bytes(circuit),
            }
        },
        complete_block,
    );
}

/// Keep the tag, move values the verifier does not hold into the payload and bind the rest.
/// A block with no feeds binds the empty byte string.
fn complete_block<Rg: Ring, W: OracleRounding>(session: &mut ProverSession<'_, VHEOracle<W>, Rg>, block: usize) {
    let chain = session.chain();
    let state = session.data_mut();
    if let Some((tag, mut seed)) = session_coins(chain, block, state) {
        state.tags.push(PublicSeed::from(tag));
        wipe_bytes(&mut seed);
    }
    let OracleSession {
        fed,
        summed,
        sums,
        payload,
        bound,
        ..
    } = state;
    for words in summed.iter_mut() {
        sums.extend_from_slice(words);
        wipe_bytes(words);
    }
    summed.clear();
    let private = in_payload(chain, block);
    let supplied = fed
        .iter()
        .zip(&private)
        .filter(|(_, included)| !**included)
        .flat_map(|(words, _)| words.iter().copied());
    bound.extend_from_slice(digest(Domain::Supplied, supplied).as_bytes());
    for (words, included) in fed.iter_mut().zip(private) {
        if included {
            payload.extend_from_slice(words);
        }
        wipe_bytes(words);
    }
    fed.clear();
}

/// The columns move as they are: each oracle has one implementation.
unsafe impl<W: OracleRounding> VHEOpeningTransferImpl<VHEOracle<W>> for VHEOracle<W> {
    fn vhe_opening_transfer(src: &Opening<Self>, dst: &mut Opening<Self>) {
        *dst = Opening::from_data(OracleOpening {
            columns: src.data().columns.clone(),
        });
    }
}

#[cfg(test)]
mod tests {
    use poulpy_hal::{api::VecZnxBigAlloc, layouts::VecZnxBigToBackendRef};
    use poulpy_vhe::layouts::{
        CircuitChainBlock, CircuitFactor, CircuitNode, CircuitOperand, CircuitOutput, CircuitTerm, CircuitValue,
    };

    use super::*;

    #[test]
    fn test_sum_to_bytes_window() {
        let module = Module::<Arith>::new(16);
        let mut wide = module.vec_znx_big_alloc::<Standard>(16, 2, 4);
        let mut dense = module.vec_znx_big_alloc::<Standard>(8, 1, 2);
        for j in 0..2 {
            let word = -(1i128 << (70 + j));
            wide.at_mut(1, 1 + 2 * j)[4..12].fill(word);
            dense.at_mut(0, j).fill(word);
        }
        let window = wide.to_backend_ref().window_coeffs(4, 8).window_limbs(1, 2, 2);
        let layout = CircuitValueLayout {
            n: 8,
            base2k: 8,
            size: 2,
        };
        for offset in [-9, 0, 9] {
            assert_eq!(
                sum_to_bytes(&window, 1, layout, offset),
                sum_to_bytes(&dense.to_backend_ref(), 0, layout, offset)
            );
        }
    }

    /// Two inputs and the output of `v2 = canon(v0 * v1)` at `N = 8`, in radix width 8.
    fn product_chain() -> CircuitChain {
        let value = CircuitValue {
            layout: CircuitValueLayout {
                n: 8,
                base2k: 8,
                size: 1,
            },
            kind: CircuitValueKind::Public,
        };
        let operand = |(start, role)| CircuitOperand { role, start, cols: 1 };
        let roles = [
            CircuitOperandRole::Input,
            CircuitOperandRole::Input,
            CircuitOperandRole::Output,
        ];
        let node = CircuitNode {
            terms: vec![CircuitTerm {
                coeff: 1,
                shift: 0,
                rotate: 0,
                factors: vec![CircuitFactor::new(0), CircuitFactor::new(1)],
            }],
            k: 8,
            out: CircuitOutput::Value(2),
        };
        let circuit = Circuit::new(
            vec![value; 3],
            roles.into_iter().enumerate().map(operand).collect(),
            vec![node],
        );
        let block = CircuitChainBlock::in_order(0, &circuit, vec![]);
        CircuitChain::new(vec![circuit], vec![block])
    }

    #[test]
    fn test_claimed_from_bytes_refusals() {
        let chain = product_chain();
        let claimed = |rounding, mut bytes: &[u8]| claimed_from_bytes(&chain, 0, 0, rounding, &mut bytes).map(|_| bytes.len());
        // A sum of two limbs of 128-bit words after its residual shift, which is below the radix width.
        let mut sum = vec![0; 1 + 2 * 8 * 16];
        for (shift, held) in [(0, Some(0)), (7, Some(0)), (8, None), (u8::MAX, None)] {
            sum[0] = shift;
            assert_eq!(claimed(Rounding::Sum, &sum), held);
        }
        sum[0] = 0;
        for len in [0, 1, sum.len() - 1] {
            assert_eq!(claimed(Rounding::Sum, &sum[..len]), None);
        }
        // What follows the claim of a node is left to the next one.
        sum.push(0);
        assert_eq!(claimed(Rounding::Sum, &sum), Some(1));

        let words = |layout: Option<CircuitValueLayout>| value_bytes(&layout.expect("the rounding drops bits")).unwrap();
        let carry = vec![0; words(chain.quotient(0, 0)) + words(chain.circuit(0).remainder(0))];
        assert_eq!(claimed(Rounding::Carry, &carry), Some(0));
        for len in [0, words(chain.quotient(0, 0)), carry.len() - 1] {
            assert_eq!(claimed(Rounding::Carry, &carry[..len]), None);
        }
        assert_eq!(claimed(Rounding::Values, &carry), Some(carry.len()));
    }

    #[test]
    fn test_values_from_bytes_refusals() {
        let layout = CircuitValueLayout {
            n: 2,
            base2k: 8,
            size: 1,
        };
        let read = |bytes: &[u8]| values_from_bytes::<Standard>(bytes, [(layout, false), (layout, true)].into_iter());
        // Two columns of two words, the second followed by its seed.
        let bytes: Vec<u8> = (0..64).collect();
        let values = read(&bytes).expect("the bytes are those of the layouts");
        assert_eq!(values[1].0.at(0, 0)[1].to_le_bytes(), bytes[24..32]);
        assert_eq!((values[0].1, values[1].1.unwrap().as_slice()), (None, &bytes[32..]));
        for refused in [&bytes[..0], &bytes[..32], &bytes[..63], &[&bytes, [0].as_slice()].concat()] {
            assert!(read(refused).is_none());
        }
    }

    #[test]
    fn test_is_of_support_and_weight() {
        let ternary: [i64; 8] = [0, 1, -1, 0, 0, 1, 0, 0];
        assert!(is_of(Distribution::TernaryFixed(3), &ternary));
        assert!(!is_of(Distribution::TernaryFixed(2), &ternary));
        assert!(!is_of(Distribution::TernaryFixed(4), &ternary));
        assert!(is_of(Distribution::TernaryProb(0.5), &ternary));
        assert!(!is_of(Distribution::BinaryProb(0.5), &ternary));
        assert!(!is_of(Distribution::BinaryFixed(3), &ternary));
        assert!(!is_of(Distribution::ZERO, &ternary));

        let binary: [i64; 8] = [0, 1, 0, 0, 1, 0, 0, 0];
        assert!(is_of(Distribution::BinaryFixed(2), &binary));
        assert!(!is_of(Distribution::BinaryFixed(3), &binary));
        assert!(is_of(Distribution::TernaryFixed(2), &binary));
        // One block of four holds one coefficient, and the block of eight two.
        assert!(is_of(Distribution::BinaryBlock(4), &binary));
        assert!(is_of(Distribution::BinaryBlock(2), &binary));
        assert!(!is_of(Distribution::BinaryBlock(8), &binary));

        let outside: [i64; 8] = [2, 0, 0, 0, 0, 0, 0, 0];
        assert!(!is_of(Distribution::TernaryFixed(1), &outside));
        assert!(!is_of(Distribution::TernaryProb(0.5), &outside));
        assert!(!is_of(Distribution::BinaryBlock(4), &outside));

        assert!(is_of(Distribution::ZERO, &[0; 8]));
        assert!(!is_of(Distribution::NONE, &[0; 8]));
        assert!(!is_of(Distribution::ENCAPSULATED("test"), &[0; 8]));
    }
}
