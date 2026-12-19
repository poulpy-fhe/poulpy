//! The `poulpy-vhe` families of the oracle.

use std::collections::HashMap;

use poulpy_cpu_oracle::{ChaCha8, OracleRing, Poseidon2};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    api::VecZnxSwitchRing,
    layouts::{
        Backend, Module, Ring, ScratchArena, Standard, VecZnx, VecZnxBackendRef, VecZnxBig, VecZnxBigBackendRef, VecZnxOwned,
        VecZnxShape, ZnxView, ZnxViewMut, vec_znx_alloc_zeroed, vec_znx_backend_mut, vec_znx_backend_ref,
    },
    oep::HalVecZnxImpl,
    prng::PRNGId,
    sampling::Distribution,
    source::{PrivateSeed, PublicSeed, Source},
    wipe_bytes,
};
use poulpy_vhe::capture::ColumnMap;
use poulpy_vhe::{
    Wipe,
    error::{Result, VHEError},
    layouts::{
        Anchor, AnchorLaw, Circuit, CircuitChain, CircuitChainOperand, CircuitOperandRole, CircuitProof, CircuitValueKind,
        CircuitValueLayout, Claim, Digest, Instance, Opening, Proof, ProofArena, ProofKind, Prover, ProverBackend,
        ProverCircuitPrepared, ProverSession, Rounding, Verifier, VerifierCircuitPrepared, VerifierKeys,
    },
    oep::{
        VHECircuitPrepareImpl, VHECommitSizeImpl, VHEHandleImpl, VHEOpeningTransferImpl, VHEProofImpl, VHESessionImpl,
        accumulator_window, anchor_header_check, assert_anchor_law, assert_column_storage, assert_commit_operands,
        assert_instances, assert_module_degree, assert_session_operands, assert_verifier_degrees, assert_verify_scratch,
        proof_header_check, vhe_verify_masks, vhe_verify_masks_tmp_bytes,
    },
};

use crate::{
    OracleRounding, VHEOracle,
    eval::{Arith, Claimed, Seed, is_canonical, satisfies},
};

impl<W: OracleRounding> ProverBackend for VHEOracle<W> {
    const WIRE_TAG: u32 = W::WIRE_TAG;
    const ROUNDING: Rounding = W::ROUNDING;

    type Params = ();
    type ProverHandle = ();
    type VerifierHandle = ();
    type ProverCircuit = ();
    /// The arithmetic the verifier evaluates the circuit in, at the largest degree of its values, which samples
    /// under the common PRNG of the sampled values of the circuit.
    type VerifierCircuit = Module<Arith>;
    type Opening = OracleOpening;
    /// The oracle heap-allocates its temporaries.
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

/// 32 bytes separating the inputs a test gives the oracle: four FNV-1a lanes, which resist no adversary.
/// The source of `seed` under `prng`: stream zero of the seed, from the oracle's instance of the PRNG.
fn source_under(prng: PRNGId, seed: [u8; 32]) -> Source {
    match prng {
        PRNGId::ChaCha8 => Source::from_prng::<ChaCha8>(seed),
        PRNGId::Poseidon2 => Source::from_prng::<Poseidon2>(seed),
    }
}

fn digest(domain: u8, bytes: &[u8]) -> Digest {
    digest_bytes(domain, bytes.iter().copied())
}

fn digest_bytes(domain: u8, bytes: impl Iterator<Item = u8>) -> Digest {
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
    digest(0, &circuit.encoding())
}

fn wrap_proof(
    tag: u32,
    kind: ProofKind,
    encoding: Vec<u8>,
    claims: Vec<Claim>,
    tags: Vec<PublicSeed>,
    payload: Vec<u8>,
) -> Proof {
    let proof = CircuitProof::new(tag, digest(2, &encoding), claims, tags, payload);
    match kind {
        ProofKind::Circuit => Proof::Circuit(proof),
        ProofKind::Encryption => Proof::Encryption(proof),
    }
}

/// Verified source columns held through the last block that reads them.
struct WireValues<T> {
    columns: HashMap<(usize, usize), T>,
    expire: Vec<Vec<(usize, usize)>>,
}

impl<T> WireValues<T> {
    fn new(blocks: usize) -> Self {
        Self {
            columns: HashMap::new(),
            expire: vec![Vec::new(); blocks],
        }
    }

    fn keep<U>(&mut self, block: usize, last: Vec<Option<usize>>, assignment: Vec<U>, wrap: impl Fn(U) -> T) {
        for source in self.expire[block].drain(..) {
            self.columns.remove(&source);
        }
        for (v, (last, a)) in last.into_iter().zip(assignment).enumerate() {
            if let Some(last) = last {
                self.columns.insert((block, v), wrap(a));
                self.expire[last].push((block, v));
            }
        }
    }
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
    let key: Digest = digest(5, columns);
    let mut stated: Vec<u8> = digest(2, &chain.encoding()).as_bytes().to_vec();
    stated.extend((block as u64).to_le_bytes());
    anchors.for_each(|anchor| stated.extend(anchor.as_bytes()));
    stated.extend(private);
    let context: Digest = digest(6, &stated);
    wipe_bytes(&mut stated);
    let tag: Digest = digest(7, &[key.as_bytes().as_slice(), context.as_bytes()].concat());
    let seed: Digest = digest(8, &[key.as_bytes().as_slice(), tag.as_bytes()].concat());
    Some((*tag.as_bytes(), *seed.as_bytes()))
}

/// The coins of block `block` of `chain`, the block in progress of a session of state `state`, from the private
/// values it was fed.
fn session_coins<Rg: Ring>(chain: &CircuitChain<Rg>, block: usize, state: &OracleSession) -> Option<(Seed, Seed)> {
    let anchor: usize = chain.block_anchors(block)[chain.coins_anchor(block)?];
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
    let values = chain.circuit(block).values().iter();
    let wires = chain.wired_in(block).into_iter().zip(chain.wired_out(block));
    values
        .zip(wires)
        .enumerate()
        .map(|(index, (value, (wired_in, wired_out)))| {
            wired_in.is_none() && (in_proof(value.kind) || wired_out && !chain.blocks()[block].is_external(index))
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
    bytes.extend(payload);
    digest(1, &bytes)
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

/// Gather only the visible words of one column. The shape's offsets include both the limb stride
/// and the coefficient window. Finish reading before accepting the feed into the session.
fn host_column<BE: Backend, W>(data: &BE::BufRef<'_>, shape: VecZnxShape, col: usize) -> AlignedBuf {
    assert_column_storage::<BE, W>(data, shape, col);
    let limb_bytes = shape.n().checked_mul(size_of::<W>()).expect("limb size overflow");
    let len = shape.size().checked_mul(limb_bytes).expect("column size overflow");
    let offset = |j| {
        shape
            .scalar_offset(col, j)
            .checked_mul(size_of::<W>())
            .expect("column offset overflow")
    };
    let mut host = alloc_aligned::<u8>(len);
    if shape.is_dense() && shape.cols() == 1 {
        BE::copy_view_to_host(data, &mut host[..len]);
    } else if len != 0 {
        for (j, limb) in host[..len].chunks_exact_mut(limb_bytes).enumerate() {
            BE::copy_view_to_host(&BE::region_ref(data, offset(j), limb_bytes), limb);
        }
    }
    host
}

/// Append a column to the proof or commitment in little-endian limb order.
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
    let mut take = |len: usize| -> Option<&[u8]> {
        let (head, tail) = bytes.split_at_checked(len)?;
        *bytes = tail;
        Some(head)
    };
    let mut column = |layout: CircuitValueLayout| -> Option<VecZnxOwned<i64, Rg>> {
        let mut words = take(value_bytes(&layout)?)?.chunks_exact(8).map(word);
        let mut value: VecZnxOwned<i64, Rg> = vec_znx_alloc_zeroed::<Arith, Rg>(layout.n, 1, layout.size);
        for j in 0..layout.size {
            value.at_mut(0, j).iter_mut().zip(&mut words).for_each(|(c, word)| *c = word);
        }
        Some(value)
    };
    match (rounding, circuit.accumulator(node)) {
        (Rounding::Values, _) | (_, None) => Some(Claimed::Nothing),
        (Rounding::Sum, Some(layout)) => {
            let shift = u32::from(take(1)?[0]);
            if shift as usize >= layout.base2k {
                return None;
            }
            let words = take(value_bytes(&layout)?.checked_mul(2)?)?.chunks_exact(16);
            Some(Claimed::Sum {
                shift,
                words: words
                    .map(|word| i128::from_le_bytes(word.try_into().expect("chunks of 16 bytes")))
                    .collect(),
            })
        }
        (Rounding::Carry, Some(_)) => {
            let quotient: VecZnxOwned<i64, Rg> = column(chain.quotient(block, node)?)?;
            let remainder: Option<VecZnxOwned<i64, Rg>> = match circuit.remainder(node) {
                Some(layout) => Some(column(layout)?),
                None => None,
            };
            Some(Claimed::Carry(quotient, remainder))
        }
    }
}

fn word(bytes: &[u8]) -> i64 {
    i64::from_le_bytes(bytes.try_into().expect("chunks of 8 bytes"))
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
            let (head, tail) = bytes.split_at_checked(value_bytes(&layout)?)?;
            bytes = tail;
            let mut value: VecZnxOwned<i64, Rg> = vec_znx_alloc_zeroed::<Arith, Rg>(layout.n, 1, layout.size);
            let mut words = head.chunks_exact(8).map(word);
            for j in 0..layout.size {
                value.at_mut(0, j).iter_mut().zip(&mut words).for_each(|(c, word)| *c = word);
            }
            if !sampled {
                return Some((value, None));
            }
            let (seed, tail) = bytes.split_first_chunk::<32>()?;
            bytes = tail;
            Some((value, Some(*seed)))
        })
        .collect::<Option<_>>()?;
    bytes.is_empty().then_some(values)
}

/// Whether a value of this kind is one the verifier has neither it nor an anchor to.
fn in_proof(kind: CircuitValueKind) -> bool {
    matches!(
        kind,
        CircuitValueKind::Private { .. } | CircuitValueKind::Sampled { .. } | CircuitValueKind::Internal
    )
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
        0
    }

    /// Reads the payload as the words of each column and checks each against `law`.
    fn vhe_anchor_verify(
        _verifier: &Verifier<Self>,
        a: &Anchor,
        law: AnchorLaw,
        layouts: &[CircuitValueLayout],
        _arena: &mut ProofArena<Self>,
    ) -> Result<()> {
        assert_anchor_law(law, layouts);
        anchor_header_check::<Self>(a, law, layouts)?;
        // The layouts and the law of the anchor are now those the verifier chose.
        let sound = |layout: &CircuitValueLayout| layout.n.is_power_of_two() && (1..=62).contains(&layout.base2k);
        let bytes: Option<usize> = layouts.iter().try_fold(0usize, |bytes, layout| {
            bytes.checked_add(value_bytes(layout)?).filter(|_| sound(layout))
        });
        if bytes != Some(a.payload().len()) {
            return Err(VHEError::Malformed);
        }
        if *a.digest() != anchor_digest(law, layouts, a.payload()) {
            return Err(VHEError::Rejected);
        }
        // The ring of the columns is not read: a law is about their words.
        let columns = values_from_bytes::<Standard>(a.payload(), layouts.iter().map(|layout| (*layout, false)));
        let columns: Vec<Read<Standard>> = columns.ok_or(VHEError::Malformed)?;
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
        let n: usize = circuit.max_degree();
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
        0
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

        let claims = |anchor: &&Anchor| Claim {
            anchor: *anchor.digest(),
        };
        let opened = |opening: &&Opening<Self>| *digest(4, &opening.data().columns).as_bytes();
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
        session.drain_complete(empty_block);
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

    /// Writes the block count, the digest of what each opening carries and of what each block was fed of the
    /// values the verifier supplies, then the values of every block the verifier does not hold, then the
    /// accumulators or the carries it was fed, in the clear. The tags are those of the blocks with coins.
    fn vhe_session_finish(_prover: &Prover<Self>, res: &mut Proof, session: ProverSession<'_, Self, Rg>) {
        session.assert_complete();

        let chain: &CircuitChain<Rg> = session.chain();
        let mut payload: Vec<u8> = (chain.blocks().len() as u64).to_le_bytes().to_vec();
        payload.extend_from_slice(&session.data().bound);
        payload.extend_from_slice(&session.data().payload);
        payload.extend_from_slice(&session.data().sums);
        *res = wrap_proof(
            Self::WIRE_TAG,
            chain.kind(),
            chain.encoding(),
            session.data().claims.clone(),
            session.data().tags.clone(),
            payload,
        );
    }
}

unsafe impl<BE: Backend, W: OracleRounding> VHECommitSizeImpl<BE> for VHEOracle<W> {
    fn vhe_commit_tmp_bytes(_prover: &Prover<Self>, _module: &Module<BE>, _layouts: &[CircuitValueLayout]) -> usize {
        0
    }

    fn vhe_commit_arena_bytes(_prover: &Prover<Self>, _module: &Module<BE>, _layouts: &[CircuitValueLayout]) -> usize {
        0
    }
}

unsafe impl<BE, Rg: OracleRing, W: OracleRounding> VHEProofImpl<BE, Rg> for VHEOracle<W>
where
    BE: Backend<ZnxWord = i64> + HalVecZnxImpl<Rg>,
    BE::BigWord: Into<i128>,
{
    /// Writes the columns in the clear: the oracle draws nothing from `source_xr` and takes no scratch.
    fn vhe_commit(
        _prover: &Prover<Self>,
        module: &Module<BE>,
        law: AnchorLaw,
        res: &mut Anchor,
        res_opening: &mut Opening<Self>,
        a: &[VecZnxBackendRef<'_, BE, Rg>],
        layouts: &[CircuitValueLayout],
        _source_xr: &mut Source,
        _arena: &mut ProofArena<Self>,
        _scratch: &mut ScratchArena<'_, BE>,
    ) {
        assert_commit_operands(a, law, layouts);
        for column in a.iter().filter(|a| a.cols() != 0) {
            assert_module_degree(module, column.n());
        }

        let mut payload: Vec<u8> = Vec::new();
        for a in a {
            for col in 0..a.cols() {
                append_column::<BE, Rg>(&mut payload, a, col);
            }
        }
        let digest: Digest = anchor_digest(law, layouts, &payload);
        *res_opening = Opening::from_data(OracleOpening {
            columns: payload.clone(),
        });
        *res = Anchor::new(Self::WIRE_TAG, digest, law, layouts.to_vec(), payload);
    }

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
        let block: usize = session.block();
        let mut bytes = Vec::new();
        append_column::<BE, Rg>(&mut bytes, a, a_col);
        let complete = session.accept(value, a, a_col);
        hold(session, block, Held::Value(value), bytes, complete);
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
        let block: usize = session.block();
        let mut bytes = Vec::new();
        append_column::<BE, Rg>(&mut bytes, a, a_col);
        bytes.extend_from_slice(seed.as_bytes());
        let complete = session.accept_sampled(value, a, a_col);
        hold(session, block, Held::Value(value), bytes, complete);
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
        let block = session.block();
        assert_column_storage::<BE, BE::BigWord>(&a.data, a.shape(), a_col);
        let complete = session.accept_accumulator(node, a, a_col);
        let layout = session
            .chain()
            .circuit(block)
            .accumulator(node)
            .expect("an accepted node has a sum");
        let bytes = sum_to_bytes::<BE, Rg>(a, a_col, layout, 0);
        hold(session, block, Held::Sum(node), bytes, complete);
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
        let block = session.block();
        assert_column_storage::<BE, BE::BigWord>(&a.data, a.shape(), a_col);
        let complete = session.accept_padded_accumulator(node, a, a_col);
        let layout = session
            .chain()
            .circuit(block)
            .accumulator(node)
            .expect("an accepted node has a sum");
        let bytes = sum_to_bytes::<BE, Rg>(a, a_col, layout, offset);
        hold(session, block, Held::Sum(node), bytes, complete);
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
        if let Some((r, _)) = remainder {
            assert_module_degree(module, r.n());
        }
        let block: usize = session.block();
        let mut bytes = Vec::new();
        append_column::<BE, Rg>(&mut bytes, quotient, quotient_col);
        if let Some((remainder, remainder_col)) = remainder {
            append_column::<BE, Rg>(&mut bytes, remainder, remainder_col);
        }
        let complete = session.accept_carry(node, quotient, quotient_col, remainder);
        hold(session, block, Held::Sum(node), bytes, complete);
    }

    /// The scratch of the check of the masks.
    fn vhe_verify_tmp_bytes(
        _verifier: &Verifier<Self>,
        _module: &Module<BE>,
        _circuits: &[&VerifierCircuitPrepared<Self, Rg>],
        chain: &CircuitChain<Rg>,
    ) -> usize {
        vhe_verify_masks_tmp_bytes::<BE, Rg>(chain)
    }

    fn vhe_verify_arena_bytes(
        _verifier: &Verifier<Self>,
        _module: &Module<BE>,
        _circuits: &[&VerifierCircuitPrepared<Self, Rg>],
        _chain: &CircuitChain<Rg>,
    ) -> usize {
        0
    }

    /// Rebuilds the assignment of each block from its instance, the keys, the anchors, the blocks before and the
    /// proof, and evaluates its circuit on it in the arithmetic of `poulpy-cpu-oracle`. An accumulator the proof
    /// holds is the sum that evaluation finds, limb for limb, and a carry the one of the rounding of that sum. The
    /// tag of a block with coins is the one `coins` gives on that assignment, the seeds of its sampled values
    /// those its seed draws, in order, and its masks the draws of that tag
    /// ([`vhe_verify_masks`]).
    ///
    /// # Panics
    ///
    /// Also when a sum or a product of a circuit leaves the exact range of that arithmetic, which the chain, the
    /// instances, the keys and the anchors decide, never the proof.
    fn vhe_verify(
        _verifier: &Verifier<Self>,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<Self, Rg>],
        chain: &CircuitChain<Rg>,
        instances: &[&Instance<BE, Rg>],
        keys: &VerifierKeys<BE, Rg>,
        anchors: &[&Anchor],
        proof: &Proof,
        _arena: &mut ProofArena<Self>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        assert_instances(circuits, chain, instances, keys);
        assert_verifier_degrees(module, instances, keys);
        assert_verify_scratch(scratch, vhe_verify_masks_tmp_bytes::<BE, Rg>(chain));
        proof_header_check::<Self, Rg>(chain, &digest(2, &chain.encoding()), anchors, proof)?;
        vhe_verify_masks(module, chain, instances, proof.tags(), scratch)?;
        verify_session(
            circuits,
            chain,
            anchors,
            proof,
            |_| false,
            |block, value, shared| {
                let column = shared.map_or_else(|| instances[block].at(value), |slot| keys.at(slot));
                let view = vec_znx_backend_ref::<BE, Rg>(column);
                let data = host_column::<BE, i64>(view.data(), view.shape(), 0);
                Ok(VecZnx::from_data(data, view.n(), 1, view.size()))
            },
        )
        .map(drop)
    }
}

/// Verifies a typed transcript and returns the last block's assignment for its enclosing chain.
fn verify_session<Rg: OracleRing, W: OracleRounding>(
    circuits: &[&VerifierCircuitPrepared<VHEOracle<W>, Rg>],
    chain: &CircuitChain<Rg>,
    anchors: &[&Anchor],
    proof: &Proof,
    imported: impl Fn(usize) -> bool,
    mut read: impl FnMut(usize, usize, Option<usize>) -> Result<VecZnxOwned<i64, Rg>>,
) -> Result<Vec<VecZnxOwned<i64, Rg>>> {
    proof_header_check::<VHEOracle<W>, Rg>(chain, &digest(2, &chain.encoding()), anchors, proof)?;

    // The header check found the layouts of the anchors to be the chain's.
    let anchored: Vec<Vec<Read<Rg>>> = anchors
        .iter()
        .map(|anchor| values_from_bytes(anchor.payload(), anchor.layouts().iter().map(|layout| (*layout, false))))
        .collect::<Option<_>>()
        .ok_or(VHEError::Malformed)?;

    let (count, payload): (&[u8; 8], &[u8]) = proof.proof().payload().split_first_chunk().ok_or(VHEError::Malformed)?;
    if u64::from_le_bytes(*count) != chain.blocks().len() as u64 {
        return Err(VHEError::Malformed);
    }
    let (opened, payload): (&[u8], &[u8]) = payload.split_at_checked(32 * anchors.len()).ok_or(VHEError::Malformed)?;
    let (bound, payload): (&[u8], &[u8]) = payload
        .split_at_checked(32 * chain.blocks().len())
        .ok_or(VHEError::Malformed)?;
    let layouts: Vec<(CircuitValueLayout, bool)> = (0..chain.blocks().len())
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
    let (payload, sums): (&[u8], &[u8]) = values_bytes
        .and_then(|bytes| payload.split_at_checked(bytes))
        .ok_or(VHEError::Malformed)?;
    let proven = values_from_bytes::<Rg>(payload, layouts.into_iter()).ok_or(VHEError::Malformed)?;
    let mut proven = proven.into_iter();
    let mut sums: &[u8] = sums;
    let mut summed: Vec<Vec<Claimed<Rg>>> = Vec::new();
    for block in 0..chain.blocks().len() {
        let circuit: &Circuit<Rg> = chain.circuit(block);
        let block: Option<Vec<Claimed<Rg>>> = (0..circuit.nodes().len())
            .map(|node| claimed_from_bytes(chain, block, node, W::ROUNDING, &mut sums))
            .collect();
        summed.push(block.ok_or(VHEError::Malformed)?);
    }
    if !sums.is_empty() {
        return Err(VHEError::Malformed);
    }

    // The columns the session was opened with are those the anchors commit to.
    let opens = |(anchor, opened): (&&Anchor, &[u8])| digest(4, anchor.payload()).as_bytes() == opened;
    if !anchors.iter().zip(opened.chunks_exact(32)).all(opens) {
        return Err(VHEError::Rejected);
    }

    // A session is fed a column of a key or of a constant by the first block that names it.
    let shared = |operands: &[CircuitChainOperand]| operands.iter().map(|operand| operand.layouts.len()).sum::<usize>();
    let mut held: Vec<bool> = vec![false; shared(chain.keys()) + shared(chain.constants()) + shared(chain.secrets())];
    let mut before = WireValues::new(chain.blocks().len());
    // The header check found one tag per block with coins.
    let mut tags = proof.tags().iter();
    let stated: Vec<(Digest, &[u8])> = anchors.iter().map(|anchor| (*anchor.digest(), anchor.payload())).collect();
    for block in 0..chain.blocks().len() {
        let circuit: &Circuit<Rg> = chain.circuit(block);
        // A column of a key or of a constant that is not anchored is at its index among them in `keys`.
        let (wired_in, in_payload, key_slots) = (chain.wired_in(block), in_payload(chain, block), chain.shared_columns(block));
        // An anchor of the block is the anchor of the chain to the operand the block names.
        let anchors: Vec<usize> = chain.block_anchors(block);
        let incoming = &chain.blocks()[block];
        let mut maps = vec![ColumnMap::Identity; circuit.values().len()];
        for (wire, map) in incoming.incoming() {
            maps[wire.to] = map;
        }
        let value = |index: usize| -> Result<Read<Rg>> {
            if let Some((source, from)) = wired_in[index] {
                let mapped = map_degree(
                    circuits[incoming.circuit].data(),
                    &before.columns[&(source, from)],
                    maps[index],
                    circuit.values()[index].layout,
                );
                return Ok((mapped, None));
            }
            if let CircuitValueKind::Anchored { anchor, col } = circuit.values()[index].kind {
                return Ok(anchored[anchors[anchor]][col].clone());
            }
            if in_payload[index] {
                return Ok(proven.next().expect("one value per value in the proof"));
            }
            let a = read(block, index, key_slots[index])?;
            let layout = circuit.values()[index].layout;
            if (a.n(), a.cols(), a.size()) != (layout.n, 1, layout.size) {
                return Err(VHEError::Rejected);
            }
            Ok((a, None))
        };
        let (assignment, seeds): (Vec<VecZnxOwned<i64, Rg>>, Vec<Option<Seed>>) =
            (0..circuit.values().len()).map(value).collect::<Result<_>>()?;
        // Exact outputs are checked by their defining nodes. Imported words have
        // the propagated bound of an already checked source, not a fresh digit bound.
        let mut constants = vec![false; circuit.values().len()];
        for op in circuit.operands().iter().filter(|op| op.role == CircuitOperandRole::Constant) {
            constants[op.start..op.start + op.cols].fill(true);
        }
        for (i, written) in circuit.written().into_iter().enumerate() {
            let value = circuit.values()[i];
            if !written
                && !constants[i]
                && value.kind == CircuitValueKind::Public
                && wired_in[i].is_none()
                && !imported(i)
                && (0..value.layout.size).any(|j| {
                    assignment[i]
                        .at(0, j)
                        .iter()
                        .any(|x| x.unsigned_abs() > 1u64 << (value.layout.base2k - 1))
                })
            {
                return Err(VHEError::Rejected);
            }
        }
        // The values the verifier supplied are those the session was fed.
        let supplied = assignment
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                wired_in[*index].is_none()
                    && !in_payload[*index]
                    && !matches!(circuit.values()[*index].kind, CircuitValueKind::Anchored { .. })
                    && key_slots[*index].is_none_or(|slot| !std::mem::replace(&mut held[slot], true))
            })
            .flat_map(|(_, value)| column_bytes(value, 0));
        if digest_bytes(3, supplied).as_bytes() != &bound[32 * block..32 * (block + 1)] {
            return Err(VHEError::Rejected);
        }
        if !satisfies(
            circuits[chain.blocks()[block].circuit].data(),
            circuit,
            &assignment,
            &seeds,
            &summed[block],
            |node| chain.quotient(block, node),
        ) {
            return Err(VHEError::Rejected);
        }
        if let Some(named) = chain.coins_anchor(block) {
            let mut private: Vec<u8> = Vec::new();
            for (value, words) in circuit.values().iter().zip(&assignment) {
                if matches!(value.kind, CircuitValueKind::Private { .. }) {
                    private.extend(column_bytes(words, 0));
                }
            }
            let digests = stated.iter().map(|(digest, _)| *digest);
            let (tag, seed): (Seed, Seed) = coins(chain, block, digests, stated[anchors[named]].1, &private)
                .expect("a block with an anchor of coins has coins");
            let prng = circuits[chain.blocks()[block].circuit].data().prng();
            let mut source: Source = source_under(prng, seed);
            let mut sampled = circuit.sampled().into_iter();
            let drawn: bool = sampled.all(|value| seeds[value] == Some(*source.new_private_seed().as_bytes()));
            if tags.next().map(PublicSeed::as_bytes) != Some(&tag) || !drawn {
                return Err(VHEError::Rejected);
            }
        }
        if block + 1 == chain.blocks().len() {
            return Ok(assignment);
        }
        before.keep(block, chain.last_taken(block), assignment, std::convert::identity);
    }
    unreachable!("a chain has at least one block")
}

/// Keeps `bytes`, what `session` was fed as `held` of its block `block`, and once the block is complete keeps the
/// tag of its coins, moves what the verifier does not hold of it into the payload and binds the rest.
fn hold<Rg: Ring, W: OracleRounding>(
    session: &mut ProverSession<'_, VHEOracle<W>, Rg>,
    block: usize,
    held: Held,
    bytes: Vec<u8>,
    complete: bool,
) {
    let chain: &CircuitChain<Rg> = session.chain();
    let state: &mut OracleSession = session.data_mut();
    state.fed.resize(chain.circuit(block).values().len(), Vec::new());
    state.summed.resize(chain.circuit(block).nodes().len(), Vec::new());
    match held {
        Held::Value(value) => state.fed[value] = bytes,
        Held::Sum(node) => state.summed[node] = bytes,
    }
    if !complete {
        return;
    }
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
    bound.extend_from_slice(digest_bytes(3, supplied).as_bytes());
    for (words, included) in fed.iter_mut().zip(private) {
        if included {
            payload.extend_from_slice(words);
        }
        wipe_bytes(words);
    }
    fed.clear();
    session.drain_complete(empty_block);
}

/// An empty block still commits to its supplied columns, the empty byte string.
fn empty_block<Rg: Ring, W: OracleRounding>(session: &mut ProverSession<'_, VHEOracle<W>, Rg>) {
    session.data_mut().bound.extend_from_slice(digest(3, &[]).as_bytes());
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
    use super::*;

    #[test]
    fn a_windowed_sum_has_the_same_encoding_as_its_visible_limbs() {
        use poulpy_hal::{
            api::VecZnxBigAlloc,
            layouts::{Standard, VecZnxBigToBackendRef},
        };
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

    #[test]
    fn a_column_is_of_a_distribution_by_its_support_and_its_weight() {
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

pub mod mixed;
