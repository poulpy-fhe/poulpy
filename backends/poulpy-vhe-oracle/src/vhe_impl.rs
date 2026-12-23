//! The `poulpy-vhe` families of the oracle.

mod maps;

use std::{collections::HashMap, mem};

use poulpy_cpu_oracle::{OracleRing, Poseidon2};
use poulpy_hal::{
    AlignedBuf, alloc_aligned, cast_mut,
    layouts::{
        Backend, ConjugateInvariant, HostDataRef, Module, Ring, ScratchArena, Standard, VecZnx, VecZnxBackendRef, VecZnxBig,
        VecZnxBigBackendRef, VecZnxOwned, VecZnxShape, ZnxView, ZnxViewMut, vec_znx_alloc_zeroed,
    },
    oep::{HalVecZnxBigImpl, HalVecZnxImpl},
    prng::PRNGId,
    sampling::Distribution,
    source::{PrivateSeed, PublicSeed, Source},
    wipe_bytes,
};
use poulpy_vhe::{
    capture::ColumnMap,
    error::{Result, VHEError},
    layouts::{
        Anchor, AnchorLaw, ByRing, ChainBindings, Circuit, CircuitChain, CircuitChainOperand, CircuitOperandRole, CircuitProof,
        CircuitValue, CircuitValueKind, CircuitValueLayout, Claim, Digest, Opening, Proof, ProofArena, ProofKind, Prover,
        ProverBackend, ProverCircuitPrepared, ProverSession, RingCircuit, RingFeed, Rounding, Verifier, VerifierCircuitPrepared,
        Wipe,
    },
    oep::{
        VHECircuitPrepareImpl, VHECommitImpl, VHECommitSizeImpl, VHEHandleImpl, VHEOpeningTransferImpl, VHEProveChainImpl,
        VHESessionFeedImpl, VHESessionImpl, VHEVerifyImpl, accumulator_window, anchor_header_check, assert_anchor_law,
        assert_column_storage, assert_commit_operands, assert_commit_scratch, assert_module_degree, assert_session_operands,
        vhe_verify_masks_host_tmp_bytes, vhe_verify_preflight,
    },
};

use maps::mapped;

use crate::{
    OracleRounding, VHEOracle,
    eval::{Arith, Claimed, Column, Seed, is_canonical, named, satisfies},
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
    /// The verifier module covers every value and node, with at least the minimum transform degree,
    /// and uses the common PRNG of the sampled values.
    type VerifierCircuit = Module<Arith>;
    type Opening = OracleOpening;
    type Arena = ();
    type Session = OracleSession;
}

/// Keep each secret in its own allocation until it is released to the public proof or anchor.
/// Dropping a partial transfer or a partially assembled session must erase it too.
#[derive(Clone, Default)]
struct Wiping<T: AsMut<[u8]>>(T);

impl<T: AsMut<[u8]>> Drop for Wiping<T> {
    fn drop(&mut self) {
        wipe_bytes(self.0.as_mut());
    }
}

impl<T: AsMut<[u8]> + Default> Wiping<T> {
    fn release(mut self) -> T {
        mem::take(&mut self.0)
    }
}

type Words = Wiping<Vec<u8>>;

/// The public digest identifies the law and column layouts even when two openings hold the same words.
#[derive(Default)]
pub struct OracleOpening {
    anchor: Digest,
    columns: Words,
}

impl Wipe for OracleOpening {
    fn wipe(&mut self) {
        *self = Self::default();
    }
}

/// What the oracle holds of a proof in progress, in host words.
pub struct OracleSession {
    /// The same chain encoding binds every coined block and the finished proof.
    chain: Digest,
    /// Per value of the block in progress, the words it was fed, then the seed of a sampled value, empty when the
    /// session was not fed it.
    fed: Vec<Words>,
    /// Per node of the block in progress, the words of the accumulator it was fed, or those of the quotient then
    /// of the remainder of its carry, empty when it was fed neither.
    summed: Vec<Words>,
    /// The accumulators and the carries of the complete blocks, in block then node order.
    sums: Vec<Words>,
    claims: Vec<Claim>,
    /// Per anchor, the digest of the columns its opening carries when it is a secret key, which the coins of a block
    /// derive from, and zeros otherwise.
    keys: Vec<Wiping<Seed>>,
    /// The tags of the complete blocks with coins, in order.
    tags: Vec<PublicSeed>,
    /// The values of the complete blocks the verifier does not hold, in block then value order, a sampled one
    /// followed by its seed.
    payload: Vec<Words>,
    /// Per anchor, the digest of its opening, then per complete block the digest of the
    /// values it was fed that the verifier holds, in value order: a proof is of the values its session was opened
    /// with and fed, those the verifier supplies or has an anchor to included.
    bound: Words,
}

impl Wipe for OracleSession {
    fn wipe(&mut self) {
        self.fed.clear();
        self.summed.clear();
        self.keys.clear();
        self.payload.clear();
        self.sums.clear();
        self.bound = Words::default();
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
    /// The anchor and the columns an opening holds.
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
    let mut out = [0; 32];
    digest_into(domain, bytes, &mut out);
    Digest::from(out)
}

/// A private seed is written directly into guarded storage, never returned as a copyable digest.
fn digest_into(domain: Domain, bytes: impl IntoIterator<Item = u8>, out: &mut Seed) {
    let mut lanes: [u64; 4] = std::array::from_fn(|i| 0xcbf2_9ce4_8422_2325 ^ ((domain as u64) << 8 | i as u64));
    for byte in bytes {
        for lane in &mut lanes {
            *lane = (*lane ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    for (chunk, lane) in out.chunks_exact_mut(8).zip(&lanes) {
        chunk.copy_from_slice(&lane.to_le_bytes());
    }
    wipe_bytes(cast_mut(&mut lanes));
}

fn circuit_digest(circuit: &RingCircuit) -> Digest {
    digest(Domain::Circuit, circuit.encoding())
}

fn chain_digest(chain: &CircuitChain) -> Digest {
    digest(Domain::Chain, chain.encoding())
}

fn opening_digest(anchor: &Digest, columns: &[u8]) -> Digest {
    digest(Domain::Opening, anchor.as_bytes().iter().chain(columns).copied())
}

/// Writes into `res` the digest of the columns of a secret key that the coins of a block derive from.
fn key_digest(res: &mut Seed, columns: &[u8]) {
    digest_into(Domain::Key, columns.iter().copied(), res);
}

/// The tag of a block with coins binds the secret key, by its digest `key`, the chain (including the sequence number),
/// the block index, the anchors and the private inputs. Only the caller drawing samples needs the seed.
fn coins(
    chain: &Digest,
    block: usize,
    anchors: impl Iterator<Item = Digest>,
    key: &Seed,
    private: impl Iterator<Item = u8>,
    res_seed: Option<&mut PrivateSeed>,
) -> PublicSeed {
    let stated = (*chain.as_bytes())
        .into_iter()
        .chain((block as u64).to_le_bytes())
        .chain(anchors.flat_map(|anchor| *anchor.as_bytes()))
        .chain(private);
    let mut context = Wiping([0; 32]);
    digest_into(Domain::Context, stated, &mut context.0);
    let tag = digest(Domain::Tag, key.iter().chain(&context.0).copied());
    if let Some(res_seed) = res_seed {
        let mut seed = Wiping([0; 32]);
        digest_into(Domain::Seed, key.iter().chain(tag.as_bytes()).copied(), &mut seed.0);
        res_seed.copy_from(&PrivateSeed::from(seed.0));
    }
    PublicSeed::from(*tag.as_bytes())
}

/// The anchor of `chain` to the secret key the coins of block `block` derive from, `None` for a block without coins.
fn coins_anchor(chain: &CircuitChain, block: usize) -> Option<usize> {
    let coins = chain.blocks()[block].coins?;
    Some(chain.secrets()[coins.secret].anchor.expect("a secret key is anchored"))
}

/// The coins of block `block` of `chain`, the block in progress of a session of state `state`, from the private
/// values it was fed.
fn session_coins(
    chain: &CircuitChain,
    block: usize,
    state: &OracleSession,
    res_seed: Option<&mut PrivateSeed>,
) -> Option<PublicSeed> {
    let anchor = coins_anchor(chain, block)?;
    let private = chain
        .circuit(block)
        .values()
        .iter()
        .zip(&state.fed)
        .filter(|(value, _)| matches!(value.kind, CircuitValueKind::Private { .. }))
        .flat_map(|(_, words)| words.0.iter().copied());
    let anchors = state.claims.iter().map(|claim| claim.anchor);
    Some(coins(&state.chain, block, anchors, &state.keys[anchor].0, private, res_seed))
}

/// Per value of block `block` of `chain`, whether it travels in the proof: the verifier has neither it nor an
/// anchor to it, and no wire brings it from a block before.
fn in_payload(chain: &CircuitChain, block: usize, last: &[Option<usize>]) -> Vec<bool> {
    let wired_in = chain.wired_in(block);
    chain
        .circuit(block)
        .values()
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let hidden = matches!(
                value.kind,
                CircuitValueKind::Private { .. } | CircuitValueKind::Sampled { .. } | CircuitValueKind::Internal
            );
            // Only public columns can be wired. The destination of a mapped wire can itself start one.
            hidden || (last[index].is_some() && wired_in[index].is_none() && !chain.blocks()[block].is_external(index))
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
/// `dist` fixes one, as [`AnchorLaw`] states it. `dist` has a law at that degree.
fn is_of(dist: Distribution, column: &[i64]) -> bool {
    let weight = || column.iter().filter(|c| **c != 0).count();
    let ternary = || column.iter().all(|c| (-1..=1).contains(c));
    let binary = || column.iter().all(|c| (0..=1).contains(c));
    match dist {
        Distribution::TernaryFixed(h) => ternary() && weight() == h,
        Distribution::TernaryProb(_) => ternary(),
        Distribution::BinaryFixed(h) => binary() && weight() == h,
        Distribution::BinaryProb(_) => binary(),
        Distribution::BinaryBlock(b) => binary() && column.chunks(b).all(|block| block.iter().filter(|c| **c != 0).count() <= 1),
        Distribution::ZERO => weight() == 0,
        Distribution::NONE | Distribution::ENCAPSULATED(_) => false,
    }
}

/// The words of a host vector of one column in the proof's little-endian limb order.
fn column_bytes<Rg: Ring>(host: &VecZnx<impl HostDataRef, i64, Rg>) -> impl Iterator<Item = u8> + '_ {
    (0..host.size()).flat_map(|j| host.at(0, j).iter().flat_map(|word| word.to_le_bytes()))
}

/// Gathers only the visible words of one column, whose storage the caller checked. The shape's offsets include both
/// the limb stride and the coefficient window.
fn host_column<BE: Backend, W>(data: &BE::BufRef<'_>, shape: VecZnxShape, col: usize) -> Wiping<AlignedBuf> {
    let limb_bytes = shape.n().checked_mul(size_of::<W>()).expect("limb size overflow");
    let len = shape.size().checked_mul(limb_bytes).expect("column size overflow");
    let offset = |j| {
        shape
            .scalar_offset(col, j)
            .checked_mul(size_of::<W>())
            .expect("column offset overflow")
    };
    let mut host = Wiping(alloc_aligned::<u8>(len));
    if len != 0 && shape.is_dense() && shape.cols() == 1 {
        BE::copy_view_to_host(&BE::region_ref(data, offset(0), len), &mut host.0[..len]);
    } else if len != 0 {
        for (j, limb) in host.0[..len].chunks_exact_mut(limb_bytes).enumerate() {
            BE::copy_view_to_host(&BE::region_ref(data, offset(j), limb_bytes), limb);
        }
    }
    host
}

/// Append a column only to storage already reserved for the entire feed or commitment.
/// Growing the allocation after a partial write would release unwiped bytes.
fn append_column<BE: Backend<ZnxWord = i64>, Rg: Ring>(bytes: &mut Words, a: &VecZnxBackendRef<'_, BE, Rg>, a_col: usize) {
    let data = host_column::<BE, i64>(a.data(), a.shape(), a_col);
    let host = VecZnx::<_, i64, Rg>::from_data(data.0.as_slice(), a.n(), 1, a.size());
    bytes.0.extend(column_bytes(&host));
}

fn column_with_tail<BE: Backend<ZnxWord = i64>, Rg: Ring>(a: &VecZnxBackendRef<'_, BE, Rg>, a_col: usize, tail: usize) -> Words {
    let len = VecZnx::<&[u8], i64, Rg>::bytes_of(a.n(), 1, a.size())
        .checked_add(tail)
        .expect("feed size overflow");
    let mut bytes = Wiping(Vec::with_capacity(len));
    append_column::<BE, Rg>(&mut bytes, a, a_col);
    bytes
}

/// The residual bit shift and the raw words aligned to the logical accumulator, in little-endian order.
fn sum_to_bytes<BE: Backend, Rg: Ring>(
    a: &VecZnxBigBackendRef<'_, BE, Rg>,
    a_col: usize,
    layout: CircuitValueLayout,
    offset: i64,
) -> Words
where
    BE::BigWord: Into<i128>,
{
    let (raw, pad, count, shift) = accumulator_window(layout.base2k, layout.size, a.size(), offset);
    let stride = layout.n.checked_mul(size_of::<i128>()).expect("limb size overflow");
    let length = stride
        .checked_mul(layout.size)
        .and_then(|bytes| bytes.checked_add(1))
        .expect("accumulator size overflow");
    let mut bytes = Wiping(Vec::with_capacity(length));
    bytes.0.push(shift as u8);
    if count > 0 {
        // Only this window is part of the feed. A raw accumulator may have unused limbs on either side.
        let shape = a.shape().window_limbs(raw, 1, count);
        let data = host_column::<BE, BE::BigWord>(&a.data, shape, a_col);
        let host = VecZnxBig::<_, BE::BigWord, BE, Rg>::from_data(data.0.as_slice(), a.n(), 1, count);
        bytes.0.resize(1 + pad * stride, 0);
        for j in 0..count {
            for &word in host.at(0, j) {
                bytes.0.extend_from_slice(&Into::<i128>::into(word).to_le_bytes());
            }
        }
    }
    bytes.0.resize(length, 0);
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

/// What a proof of an oracle fed `rounding` holds of node `node` of block `block`, read from the head of `bytes`,
/// which it leaves past it: `None` unless the bytes are there.
fn claimed_from_bytes(chain: &CircuitChain, block: usize, node: usize, rounding: Rounding, bytes: &mut &[u8]) -> Option<Claimed> {
    let circuit = chain.circuit(block);
    match (rounding, circuit.accumulator(node)) {
        (Rounding::Values, _) | (_, None) => Some(Claimed::Nothing),
        (Rounding::Sum, Some(layout)) => {
            let shift = u32::from(bytes.split_off(..1)?[0]);
            if shift as usize >= layout.base2k {
                return None;
            }
            let words = bytes.split_off(..value_bytes(&layout)?.checked_mul(2)?)?.chunks_exact(16);
            Some(Claimed::Sum {
                shift,
                words: words
                    .map(|word| i128::from_le_bytes(word.try_into().expect("chunks of 16 bytes")))
                    .collect(),
            })
        }
        (Rounding::Carry, Some(_)) => {
            let quotient = column_from_bytes(bytes, chain.quotient(block, node)?)?;
            let remainder = match circuit.remainder(node) {
                Some(layout) => Some(column_from_bytes(bytes, layout)?),
                None => None,
            };
            Some(Claimed::Carry(quotient, remainder))
        }
    }
}

/// Reads a column of `layout` from the head of `bytes`, as [`column_bytes`] writes it.
fn column_from_bytes(bytes: &mut &[u8], layout: CircuitValueLayout) -> Option<Column> {
    let mut words = bytes.split_off(..value_bytes(&layout)?)?.chunks_exact(8);
    let mut column: Column = vec_znx_alloc_zeroed::<Arith, Standard>(layout.n, 1, layout.size);
    for j in 0..layout.size {
        for (dst, word) in column.at_mut(0, j).iter_mut().zip(&mut words) {
            *dst = i64::from_le_bytes(word.try_into().expect("chunks of 8 bytes"));
        }
    }
    Some(column)
}

/// A value read on the host, with its seed when it is sampled.
type Read = (Column, Option<Seed>);

/// Reads the values of `layouts`, in order, from the head of `bytes`, each followed by its seed when the layout is one
/// of a sampled value: `None` unless the bytes are there.
fn values_from_bytes(bytes: &mut &[u8], layouts: impl Iterator<Item = (CircuitValueLayout, bool)>) -> Option<Vec<Read>> {
    layouts
        .map(|(layout, sampled)| {
            let value = column_from_bytes(bytes, layout)?;
            let seed: Option<Seed> = match sampled {
                true => Some(bytes.split_off(..32)?.try_into().expect("a seed of 32 bytes")),
                false => None,
            };
            Some((value, seed))
        })
        .collect()
}

/// The columns `anchor` commits to, `None` unless its payload is exactly theirs.
fn anchored_columns(anchor: &Anchor) -> Option<Vec<Read>> {
    let mut bytes = anchor.payload();
    let columns = values_from_bytes(&mut bytes, anchor.layouts().iter().map(|layout| (*layout, false)))?;
    bytes.is_empty().then_some(columns)
}

/// The host words of the column of `feed`, which the verifier holds.
fn held_column<BE: Backend<ZnxWord = i64>>(feed: RingFeed<'_, BE>) -> Column {
    fn words<BE: Backend<ZnxWord = i64>, Rg: Ring>(a: &VecZnxBackendRef<'_, BE, Rg>, a_col: usize) -> Column {
        let data = host_column::<BE, i64>(a.data(), a.shape(), a_col);
        VecZnx::from_data(data.release(), a.n(), 1, a.size())
    }
    match feed {
        ByRing::Standard((a, col)) => words::<BE, _>(&a, col),
        ByRing::Invariant((a, col)) => words::<BE, _>(&a, col),
    }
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
        let columns: Vec<Read> = anchored_columns(a).ok_or(VHEError::Malformed)?;
        if *a.digest() != anchor_digest(law, layouts, a.payload()) {
            return Err(VHEError::Rejected);
        }
        let holds = |((column, _), layout): (&Read, &CircuitValueLayout)| match law {
            // A secret has one limb.
            AnchorLaw::Secret(dist) => is_of(dist, column.at(0, 0)),
            AnchorLaw::Canonical => is_canonical(column, layout.base2k, None),
        };
        match columns.iter().zip(layouts).all(holds) {
            true => Ok(()),
            false => Err(VHEError::Rejected),
        }
    }
}

unsafe impl<W: OracleRounding> VHECircuitPrepareImpl for VHEOracle<W> {
    fn vhe_prover_circuit_prepare(_prover: &Prover<Self>, circuit: RingCircuit) -> ProverCircuitPrepared<Self> {
        let digest = circuit_digest(&circuit);
        ProverCircuitPrepared::from_data(circuit, digest, ())
    }

    fn vhe_verifier_circuit_prepare(_verifier: &Verifier<Self>, circuit: RingCircuit) -> VerifierCircuitPrepared<Self> {
        let degrees = circuit.values().iter().map(|value| value.layout.n);
        let nodes = (0..circuit.nodes().len()).map(|node| circuit.node_degree(node));
        let n = degrees.chain(nodes).fold(Arith::MIN_DEGREE, usize::max);
        let sampled = circuit.values().iter().find_map(|value| match value.kind {
            CircuitValueKind::Sampled { prng, .. } => Some(prng),
            _ => None,
        });
        let module: Module<Arith> = match sampled {
            Some(PRNGId::Poseidon2) => Module::<Arith>::with_prng::<Poseidon2>(n as u64),
            Some(PRNGId::ChaCha8) | None => Module::<Arith>::new(n as u64),
        };
        let digest = circuit_digest(&circuit);
        VerifierCircuitPrepared::from_data(circuit, digest, module)
    }
}

unsafe impl<W: OracleRounding> VHESessionImpl for VHEOracle<W> {
    fn vhe_session_arena_bytes(
        _prover: &Prover<Self>,
        _circuits: &[&ProverCircuitPrepared<Self>],
        _chain: &CircuitChain,
    ) -> usize {
        ARENA_BYTES
    }

    /// The oracle draws nothing from `source_xr`.
    fn vhe_session_open<'a>(
        _prover: &Prover<Self>,
        circuits: &'a [&'a ProverCircuitPrepared<Self>],
        chain: &'a CircuitChain,
        anchors: &[&Anchor],
        openings: &[&Opening<Self>],
        _source_xr: &mut Source,
        arena: &'a mut ProofArena<Self>,
    ) -> ProverSession<'a, Self> {
        assert_session_operands(circuits, chain, anchors, openings);
        arena.assert_capacity(ARENA_BYTES);

        let claims = |anchor: &&Anchor| Claim {
            anchor: *anchor.digest(),
        };
        let opened = |opening: &&Opening<Self>| {
            let data = opening.data();
            *opening_digest(&data.anchor, &data.columns.0).as_bytes()
        };
        let bindings = openings
            .len()
            .checked_add(chain.blocks().len())
            .and_then(|len| len.checked_mul(32))
            .expect("binding size overflow");
        let mut bound = Wiping(Vec::with_capacity(bindings));
        bound.0.extend(openings.iter().flat_map(opened));
        // Each digest is written where the session keeps it: a moved digest would leave a copy behind.
        let mut keys = vec![Wiping([0; 32]); openings.len()];
        for ((key, opening), anchor) in keys.iter_mut().zip(openings).zip(chain.anchors()) {
            if anchor.role == CircuitOperandRole::Secret {
                key_digest(&mut key.0, &opening.data().columns.0);
            }
        }
        let state = OracleSession {
            chain: chain_digest(chain),
            fed: Vec::new(),
            summed: Vec::new(),
            sums: Vec::new(),
            claims: anchors.iter().map(claims).collect(),
            keys,
            tags: Vec::new(),
            payload: Vec::new(),
            bound,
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
        session: &mut ProverSession<'_, Self>,
    ) {
        session.assert_coins();
        *res_tag = session_coins(session.chain(), session.block(), session.data(), Some(res_seed))
            .expect("the session found its block in progress to have coins");
    }

    /// Writes the digest of what each opening carries and of what each block was fed of the
    /// values the verifier supplies, then the values of every block the verifier does not hold, then the
    /// accumulators or the carries it was fed, in the clear. The tags are those of the blocks with coins.
    fn vhe_session_finish(_prover: &Prover<Self>, res: &mut Proof, session: ProverSession<'_, Self>) {
        session.assert_complete();

        let chain = session.chain();
        let state = session.data();
        let columns = state.payload.iter().chain(&state.sums);
        let len = columns
            .clone()
            .try_fold(state.bound.0.len(), |len, column| len.checked_add(column.0.len()))
            .expect("proof size overflow");
        let mut payload = Wiping(Vec::with_capacity(len));
        payload.0.extend_from_slice(&state.bound.0);
        for column in columns {
            payload.0.extend_from_slice(&column.0);
        }
        let proof = CircuitProof::new(
            Self::WIRE_TAG,
            state.chain,
            state.claims.clone(),
            state.tags.clone(),
            payload.release(),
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

        let len = layouts
            .iter()
            .try_fold(0usize, |len, layout| len.checked_add(value_bytes(layout)?))
            .expect("commitment size overflow");
        let mut payload = Wiping(Vec::with_capacity(len));
        columns().for_each(|(a, col)| append_column::<BE, Rg>(&mut payload, a, col));
        let digest: Digest = anchor_digest(law, layouts, &payload.0);
        *res_opening = Opening::from_data(OracleOpening {
            anchor: digest,
            columns: payload.clone(),
        });
        *res = Anchor::new(Self::WIRE_TAG, digest, law, layouts.to_vec(), payload.release());
    }
}

// SAFETY: all three methods use the selected session and replay implementations on both rings.
unsafe impl<BE, W: OracleRounding> VHEProveChainImpl<BE> for VHEOracle<W>
where
    BE: Backend<ZnxWord = i64>
        + HalVecZnxImpl<Standard>
        + HalVecZnxBigImpl<Standard>
        + HalVecZnxImpl<ConjugateInvariant>
        + HalVecZnxBigImpl<ConjugateInvariant>,
    BE::BigWord: Into<i128>,
{
    poulpy_vhe::impl_vhe_prove_chain_derived!(BE);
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
        session: &mut ProverSession<'_, Self>,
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
            |_| column_with_tail::<BE, Rg>(a, a_col, 0),
        );
    }

    /// As `vhe_session_feed`, the seed kept after the words of the column.
    fn vhe_session_feed_sampled(
        _prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self>,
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
                let mut bytes = column_with_tail::<BE, Rg>(a, a_col, seed.as_bytes().len());
                bytes.0.extend_from_slice(seed.as_bytes());
                bytes
            },
        );
    }

    /// Copies the limbs of the accumulator to the host, as words of 128 bits.
    fn vhe_session_feed_accumulator(
        _prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self>,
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
        session: &mut ProverSession<'_, Self>,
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
        session: &mut ProverSession<'_, Self>,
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
                let tail = remainder.map_or(0, |(r, _)| VecZnx::<&[u8], i64, Rg>::bytes_of(r.n(), 1, r.size()));
                let mut bytes = column_with_tail::<BE, Rg>(quotient, quotient_col, tail);
                if let Some((remainder, remainder_col)) = remainder {
                    append_column::<BE, Rg>(&mut bytes, remainder, remainder_col);
                }
                bytes
            },
        );
    }
}

unsafe impl<BE, W: OracleRounding> VHEVerifyImpl<BE> for VHEOracle<W>
where
    BE: Backend<ZnxWord = i64> + HalVecZnxImpl<Standard> + HalVecZnxImpl<ConjugateInvariant>,
{
    /// The scratch of the check of the masks.
    fn vhe_verify_tmp_bytes(
        _verifier: &Verifier<Self>,
        _module: &Module<BE>,
        _circuits: &[&VerifierCircuitPrepared<Self>],
        chain: &CircuitChain,
    ) -> usize {
        vhe_verify_masks_host_tmp_bytes::<BE>(chain)
    }

    fn vhe_verify_arena_bytes(
        _verifier: &Verifier<Self>,
        _module: &Module<BE>,
        _circuits: &[&VerifierCircuitPrepared<Self>],
        _chain: &CircuitChain,
    ) -> usize {
        ARENA_BYTES
    }

    /// Rebuilds the assignment of each block from the bindings, the anchors, the blocks before and the proof, and
    /// evaluates its circuit on it in the arithmetic of `poulpy-cpu-oracle`. An accumulator the proof
    /// holds is the sum that evaluation finds, limb for limb, and a carry the one of the rounding of that sum. The
    /// tag of a block with coins is the one `coins` gives on that assignment, the seeds of its sampled values
    /// those its seed draws, in order, and its masks the draws of that tag
    /// ([`vhe_verify_preflight`]).
    fn vhe_verify(
        verifier: &Verifier<Self>,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<Self>],
        bindings: &ChainBindings<'_, BE>,
        anchors: &[&Anchor],
        proof: &Proof,
        arena: &mut ProofArena<Self>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let payload = vhe_verify_preflight(
            verifier,
            module,
            circuits,
            bindings,
            anchors,
            &chain_digest(bindings.chain()),
            proof,
            arena,
            scratch,
        )?;
        verify_payload(circuits, bindings, anchors, proof.proof(), payload)
    }
}

/// Whether `assignment` satisfies `circuit`, and the assignment.
fn block_holds<Rg: OracleRing>(
    module: &Module<Arith>,
    circuit: &Circuit<Rg>,
    assignment: Vec<Column>,
    seeds: &[Option<Seed>],
    claimed: &[Claimed],
) -> (bool, Vec<Column>) {
    let assignment: Vec<VecZnxOwned<i64, Rg>> = assignment.into_iter().map(named).collect();
    let holds = satisfies(module, circuit, &assignment, seeds, claimed);
    (holds, assignment.into_iter().map(named).collect())
}

/// Checks the payload against the circuits and the wires of the chain of `bindings` after the header and masks have been
/// checked.
fn verify_payload<BE: Backend<ZnxWord = i64>, W: OracleRounding>(
    circuits: &[&VerifierCircuitPrepared<VHEOracle<W>>],
    bindings: &ChainBindings<'_, BE>,
    anchors: &[&Anchor],
    proof: &CircuitProof,
    payload: &[u8],
) -> Result<()> {
    let chain = bindings.chain();
    let anchored: Vec<Vec<Read>> = anchors
        .iter()
        .map(|anchor| anchored_columns(anchor))
        .collect::<Option<_>>()
        .ok_or(VHEError::Malformed)?;

    let blocks: usize = chain.blocks().len();
    let (opened, payload): (&[u8], &[u8]) = payload.split_at_checked(32 * anchors.len()).ok_or(VHEError::Malformed)?;
    let (bound, mut payload): (&[u8], &[u8]) = payload.split_at_checked(32 * blocks).ok_or(VHEError::Malformed)?;
    // The values, then the accumulators or the carries, each of a size the chain fixes.
    let layouts = (0..blocks).flat_map(|block| {
        let values = chain
            .circuit(block)
            .values()
            .iter()
            .zip(in_payload(chain, block, &chain.last_taken(block)));
        let sampled = |kind| matches!(kind, CircuitValueKind::Sampled { .. });
        values.filter_map(move |(value, in_payload)| in_payload.then_some((value.layout, sampled(value.kind))))
    });
    let mut proven = values_from_bytes(&mut payload, layouts)
        .ok_or(VHEError::Malformed)?
        .into_iter();
    let mut summed: Vec<Vec<Claimed>> = Vec::with_capacity(blocks);
    for block in 0..blocks {
        let claimed: Option<Vec<Claimed>> = (0..chain.circuit(block).nodes().len())
            .map(|node| claimed_from_bytes(chain, block, node, W::ROUNDING, &mut payload))
            .collect();
        summed.push(claimed.ok_or(VHEError::Malformed)?);
    }
    if !payload.is_empty() {
        return Err(VHEError::Malformed);
    }

    let opens = |(anchor, opened): (&&Anchor, &[u8])| opening_digest(anchor.digest(), anchor.payload()).as_bytes() == opened;
    if !anchors.iter().zip(opened.chunks_exact(32)).all(opens) {
        return Err(VHEError::Rejected);
    }

    // The two ends of a wire can be of any degree of the chain, so its map runs on the widest module.
    let widest = circuits.iter().map(|circuit| circuit.data()).max_by_key(|module| module.n());
    let widest: &Module<Arith> = widest.expect("a chain has a circuit");
    // A session is fed a column of a key or of a constant by the first block that names it.
    let shared = |operands: &[CircuitChainOperand]| operands.iter().map(|operand| operand.layouts.len()).sum::<usize>();
    let mut fed: Vec<bool> = vec![false; shared(chain.keys()) + shared(chain.constants()) + shared(chain.secrets())];
    // Keep a column only until the last block reading it has built its assignment.
    let mut wired: HashMap<(usize, usize), (usize, Column)> = HashMap::new();
    // The header check found one tag per block with coins.
    let mut tags = proof.tags().iter();
    for block in 0..blocks {
        let circuit = chain.circuit(block);
        let module: &Module<Arith> = circuits[chain.blocks()[block].circuit].data();
        let last = chain.last_taken(block);
        let (wired_in, in_payload, slots) = (
            chain.wired_in(block),
            in_payload(chain, block, &last),
            chain.shared_columns(block),
        );
        let mut maps = vec![ColumnMap::Identity; circuit.values().len()];
        for (wire, map) in chain.blocks()[block].incoming() {
            maps[wire.to] = map;
        }
        let block_anchors: Vec<usize> = chain.block_anchors(block);
        let value = |index: usize| -> Result<Read> {
            let CircuitValue { layout, kind } = circuit.values()[index];
            if let Some(source) = wired_in[index] {
                let ring = chain.circuit(source.0).ring();
                return Ok((mapped(widest, &wired[&source].1, ring, maps[index], layout)?, None));
            }
            if let CircuitValueKind::Anchored { anchor, col } = kind {
                return Ok(anchored[block_anchors[anchor]][col].clone());
            }
            if in_payload[index] {
                return Ok(proven.next().expect("one value per value in the proof"));
            }
            let held = bindings.feed(block, index).expect("the verifier holds every other value");
            Ok((held_column::<BE>(held), None))
        };
        let (assignment, seeds): (Vec<Column>, Vec<Option<Seed>>) =
            (0..circuit.values().len()).map(value).collect::<Result<_>>()?;
        for source in wired_in.iter().flatten() {
            if wired.get(source).is_some_and(|(reader, _)| *reader == block) {
                wired.remove(source);
            }
        }

        // A public input holds digits. The nodes check what they write, a wire brings the image of a column its
        // source block checked, and a constant may hold any word.
        let mut bounded: Vec<bool> = circuit.written().iter().map(|written| !written).collect();
        for operand in circuit.operands() {
            if operand.role == CircuitOperandRole::Constant {
                bounded[operand.start..operand.start + operand.cols].fill(false);
            }
        }
        let holds_digits = |(index, column): (usize, &Column)| {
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
                    && slots[*index].is_none_or(|slot| !mem::replace(&mut fed[slot], true))
            })
            .flat_map(|(_, column)| column_bytes(column));
        if digest(Domain::Supplied, supplied).as_bytes().as_slice() != &bound[32 * block..32 * (block + 1)] {
            return Err(VHEError::Rejected);
        }
        let (holds, assignment) = match circuit {
            ByRing::Standard(circuit) => block_holds(module, circuit, assignment, &seeds, &summed[block]),
            ByRing::Invariant(circuit) => block_holds(module, circuit, assignment, &seeds, &summed[block]),
        };
        if !holds {
            return Err(VHEError::Rejected);
        }
        if let Some(anchor) = coins_anchor(chain, block) {
            let private = circuit
                .values()
                .iter()
                .zip(&assignment)
                .filter(|(value, _)| matches!(value.kind, CircuitValueKind::Private { .. }))
                .flat_map(|(_, column)| column_bytes(column));
            let digests = anchors.iter().map(|anchor| *anchor.digest());
            let mut seed = PrivateSeed::from([0; 32]);
            let mut key = Wiping([0; 32]);
            key_digest(&mut key.0, anchors[anchor].payload());
            let tag = coins(proof.circuit(), block, digests, &key.0, private, Some(&mut seed));
            let mut source: Source = module.source(*seed.as_bytes());
            let mut sampled = circuit.sampled().into_iter();
            let drawn: bool = sampled.all(|value| seeds[value] == Some(*source.new_private_seed().as_bytes()));
            if tags.next() != Some(&tag) || !drawn {
                return Err(VHEError::Rejected);
            }
        }

        for (value, (column, reader)) in assignment.into_iter().zip(last).enumerate() {
            if let Some(reader) = reader {
                wired.insert((block, value), (reader, column));
            }
        }
    }
    Ok(())
}

/// Copy a feed only after acceptance, using the original block even if acceptance advanced the session.
fn hold<'a, W: OracleRounding>(
    session: &mut ProverSession<'a, VHEOracle<W>>,
    held: Held,
    accept: impl FnOnce(&mut ProverSession<'a, VHEOracle<W>>) -> bool,
    bytes: impl FnOnce(&RingCircuit) -> Words,
) {
    session.record_feed(
        accept,
        |session, block| {
            let circuit = session.chain().circuit(block);
            let state = session.data_mut();
            state.fed.resize_with(circuit.values().len(), Words::default);
            state.summed.resize_with(circuit.nodes().len(), Words::default);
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
fn complete_block<W: OracleRounding>(session: &mut ProverSession<'_, VHEOracle<W>>, block: usize) {
    let chain = session.chain();
    let state = session.data_mut();
    if let Some(tag) = session_coins(chain, block, state, None) {
        state.tags.push(tag);
    }
    let OracleSession {
        fed,
        summed,
        sums,
        payload,
        bound,
        ..
    } = state;
    sums.extend(summed.drain(..).filter(|words| !words.0.is_empty()));
    let private = in_payload(chain, block, &chain.last_taken(block));
    let supplied = fed
        .iter()
        .zip(&private)
        .filter(|(_, included)| !**included)
        .flat_map(|(words, _)| words.0.iter().copied());
    bound.0.extend_from_slice(digest(Domain::Supplied, supplied).as_bytes());
    payload.extend(
        fed.drain(..)
            .zip(private)
            .filter_map(|(words, included)| included.then_some(words)),
    );
}

/// The columns move as they are: each oracle has one implementation.
unsafe impl<W: OracleRounding> VHEOpeningTransferImpl<VHEOracle<W>> for VHEOracle<W> {
    fn vhe_opening_transfer(src: &Opening<Self>, dst: &mut Opening<Self>) {
        *dst = Opening::from_data(OracleOpening {
            anchor: src.data().anchor,
            columns: src.data().columns.clone(),
        });
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use poulpy_hal::{api::VecZnxBigAlloc, cast, layouts::VecZnxBigToBackendRef};
    use poulpy_vhe::layouts::{CircuitChainBlock, CircuitFactor, CircuitNode, CircuitOperand, CircuitOutput, CircuitTerm};

    use super::*;
    use crate::Values;

    #[test]
    fn test_wiping_on_drop_and_unwind() {
        let mut bytes = [0xAA; 32];
        drop(Wiping(&mut bytes));
        assert_eq!(bytes, [0; 32]);

        let interrupted = catch_unwind(AssertUnwindSafe(|| {
            let buffer = Wiping(&mut bytes);
            buffer.0[..8].fill(0x55);
            panic!("interrupted transfer");
        }));
        assert!(interrupted.is_err());
        assert_eq!(bytes, [0; 32]);
    }

    #[test]
    fn test_sum_to_bytes_reads_only_logical_limbs() {
        // Only the helper sees these views. Leave the unused suffix unbacked to catch any overread.
        let mut raw = alloc_aligned::<i128>(8);
        raw.fill(42);
        let prefix = VecZnxBig::<_, i128, Arith, Standard>::from_data(cast::<_, u8>(&raw), 8, 1, 3);
        let layout = CircuitValueLayout {
            n: 8,
            base2k: 8,
            size: 1,
        };
        let encoded = sum_to_bytes::<Arith, _>(&prefix, 0, layout, 0);
        assert_eq!(encoded.0[0], 0);
        assert_eq!(encoded.0[1..], 42i128.to_le_bytes().repeat(8));

        let absent = VecZnxBig::<_, i128, Arith, Standard>::from_data([].as_slice(), 8, 1, 3);
        for offset in [-8, 24] {
            let encoded = sum_to_bytes::<Arith, _>(&absent, 0, layout, offset);
            assert_eq!(encoded.0, vec![0; 1 + layout.n * size_of::<i128>()]);
        }
    }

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
                sum_to_bytes(&window, 1, layout, offset).0,
                sum_to_bytes(&dense.to_backend_ref(), 0, layout, offset).0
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
        let circuit = Circuit::<Standard>::new(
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
        let read = |mut bytes: &[u8]| {
            let values = values_from_bytes(&mut bytes, [(layout, false), (layout, true)].into_iter())?;
            Some((values, bytes.len()))
        };
        // Two columns of two words, the second followed by its seed, and one byte left to what follows.
        let bytes: Vec<u8> = (0..65).collect();
        let (values, left) = read(&bytes).expect("the bytes are those of the layouts");
        assert_eq!(values[1].0.at(0, 0)[1].to_le_bytes(), bytes[24..32]);
        assert_eq!((values[0].1, values[1].1.unwrap().as_slice()), (None, &bytes[32..64]));
        assert_eq!(left, 1);
        for len in [0, 32, 63] {
            assert!(read(&bytes[..len]).is_none());
        }
    }

    #[test]
    fn test_coins_inputs() {
        let of = |chain: u8, block, anchor: u8, columns: &[u8], private: &[u8]| {
            let mut seed = PrivateSeed::from([0; 32]);
            let [chain, anchor] = [chain, anchor].map(|byte| Digest::from([byte; 32]));
            let (mut key, private) = (Wiping([0; 32]), || private.iter().copied());
            key_digest(&mut key.0, columns);
            let tag = coins(&chain, block, [anchor].into_iter(), &key.0, private(), Some(&mut seed));
            assert_eq!(coins(&chain, block, [anchor].into_iter(), &key.0, private(), None), tag);
            (*tag.as_bytes(), *seed.as_bytes())
        };
        let outputs = [
            of(1, 0, 2, &[3], &[4]),
            of(9, 0, 2, &[3], &[4]),
            of(1, 1, 2, &[3], &[4]),
            of(1, 0, 9, &[3], &[4]),
            of(1, 0, 2, &[9], &[4]),
            of(1, 0, 2, &[3], &[9]),
        ];
        assert_eq!(outputs[0], of(1, 0, 2, &[3], &[4]));
        for (i, (tag, seed)) in outputs.iter().enumerate() {
            // The seed is not one the public tag gives.
            assert_ne!(seed, digest(Domain::Seed, *tag).as_bytes());
            assert!(outputs[..i].iter().all(|other| other.0 != *tag && other.1 != *seed));
        }
    }

    #[test]
    fn test_vhe_anchor_verify_payload_length() {
        let layouts = [CircuitValueLayout {
            n: 2,
            base2k: 8,
            size: 1,
        }];
        let verifier = Verifier::<VHEOracle>::from_handle(());
        // The digest is the one of the payload, whose length alone is wrong.
        for (len, expected) in [(15, Err(VHEError::Malformed)), (16, Ok(())), (17, Err(VHEError::Malformed))] {
            let (law, payload) = (AnchorLaw::Canonical, vec![0; len]);
            let digest = anchor_digest(law, &layouts, &payload);
            let anchor = Anchor::new(VHEOracle::<Values>::WIRE_TAG, digest, law, layouts.to_vec(), payload);
            let mut arena = VHEOracle::proof_arena_alloc(0);
            assert_eq!(
                VHEOracle::vhe_anchor_verify(&verifier, law, &anchor, &layouts, &mut arena),
                expected
            );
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
