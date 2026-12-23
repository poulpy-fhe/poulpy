use dashu_int::UBig;
use std::{
    any::Any,
    collections::{BTreeMap, HashSet},
    sync::Arc,
};

use crate::capture::ColumnMap;
use poulpy_hal::layouts::{ConjugateInvariant, Ring, Standard};

use crate::layouts::{
    Circuit, CircuitMask, CircuitNode, CircuitOperand, CircuitOperandRole, CircuitValue, CircuitValueKind, CircuitValueLayout,
    ProofKind,
};

/// A ring-tagged object retaining its static ring type in each branch.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ByRing<S, I> {
    /// The object of the standard ring.
    Standard(S),
    /// The object of the conjugate-invariant ring.
    Invariant(I),
}

/// A circuit of either supported ring.
pub type RingCircuit = ByRing<Circuit<Standard>, Circuit<ConjugateInvariant>>;

impl<Rg: Ring> From<&Circuit<Rg>> for RingCircuit {
    fn from(circuit: &Circuit<Rg>) -> Self {
        circuit.clone().into()
    }
}

impl From<&RingCircuit> for RingCircuit {
    fn from(circuit: &RingCircuit) -> Self {
        circuit.clone()
    }
}

impl<Rg: Ring> From<Circuit<Rg>> for RingCircuit {
    fn from(circuit: Circuit<Rg>) -> Self {
        if Rg::WIRE_TAG == Standard::WIRE_TAG {
            ByRing::Standard(circuit.retag())
        } else {
            ByRing::Invariant(circuit.retag())
        }
    }
}

/// The methods of [`Circuit`] that do not depend on its ring.
macro_rules! ring_circuit {
    ($($(#[$doc:meta])* $vis:vis fn $name:ident(&self $(, $arg:ident: $ty:ty)*) -> $ret:ty;)+) => {
        impl RingCircuit {
            $(
                $(#[$doc])*
                $vis fn $name(&self $(, $arg: $ty)*) -> $ret {
                    match self {
                        Self::Standard(c) => c.$name($($arg),*),
                        Self::Invariant(c) => c.$name($($arg),*),
                    }
                }
            )+
        }
    };
}
ring_circuit! {
    /// As [`Circuit::values`].
    pub fn values(&self) -> &[CircuitValue];
    /// As [`Circuit::operands`].
    pub fn operands(&self) -> &[CircuitOperand];
    /// As [`Circuit::nodes`].
    pub fn nodes(&self) -> &[CircuitNode];
    /// As [`Circuit::masks`].
    pub fn masks(&self) -> &[CircuitMask];
    /// As [`Circuit::column`].
    pub fn column(&self, role: CircuitOperandRole, index: usize, col: usize) -> usize;
    /// As [`Circuit::written`].
    pub fn written(&self) -> Vec<bool>;
    /// As [`Circuit::sampled`].
    pub fn sampled(&self) -> Vec<usize>;
    /// As [`Circuit::shared`].
    pub fn shared(&self) -> Vec<bool>;
    /// As [`Circuit::products`].
    pub fn products(&self) -> Vec<usize>;
    /// As [`Circuit::node_degree`].
    pub fn node_degree(&self, node: usize) -> usize;
    /// As [`Circuit::accumulator`].
    pub fn accumulator(&self, node: usize) -> Option<CircuitValueLayout>;
    /// As [`Circuit::quotient`]. For a block of a chain use [`CircuitChain::quotient`].
    pub fn quotient(&self, node: usize) -> Option<CircuitValueLayout>;
    /// As [`Circuit::remainder`].
    pub fn remainder(&self, node: usize) -> Option<CircuitValueLayout>;
    /// As [`Circuit::encoding`].
    pub fn encoding(&self) -> Vec<u8>;
    pub(crate) fn secret(&self) -> bool;
    fn bounds(&self, inputs: Vec<(usize, Vec<UBig>)>) -> (Vec<usize>, Vec<Vec<UBig>>);
    fn widths(&self) -> &Arc<[usize]>;
    fn quotient_with_widths(&self, node: usize, widths: &[usize]) -> Option<CircuitValueLayout>;
    fn write_encoding(&self, out: &mut dyn FnMut(&[u8])) -> ();
}

impl RingCircuit {
    /// [`Ring::WIRE_TAG`] of the ring of the circuit.
    pub fn ring(&self) -> u8 {
        match self {
            Self::Standard(_) => Standard::WIRE_TAG,
            Self::Invariant(_) => ConjugateInvariant::WIRE_TAG,
        }
    }

    /// The circuit, `None` when `Rg` is not its ring.
    pub fn typed<Rg: Ring>(&self) -> Option<&Circuit<Rg>> {
        let circuit: &dyn Any = match self {
            Self::Standard(c) => c,
            Self::Invariant(c) => c,
        };
        circuit.downcast_ref()
    }
}

/// Position in the chain's shared columns and the first block and value that supply it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct SharedOrigin {
    slot: usize,
    block: usize,
    value: usize,
}

/// One repeated operand or identity wire, mapping local columns to the block that supplies them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FeedSource {
    start: usize,
    cols: usize,
    block: usize,
    from: usize,
}

/// Disjoint ranges in local value order, shared by replay and retained checkpoints.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct FeedSources(Arc<[Box<[FeedSource]>]>);

impl FeedSources {
    /// Walk the same aliases as `resolve` in local value order, without a search per column.
    fn aliases(&self, block: usize) -> impl Iterator<Item = (usize, (usize, usize))> + '_ {
        self.0[block]
            .iter()
            .flat_map(|range| (0..range.cols).map(move |col| (range.start + col, (range.block, range.from + col))))
    }

    pub(super) fn resolve(&self, block: usize, value: usize) -> (usize, usize) {
        let ranges = self.0.get(block).expect("a circuit chain has no such block");
        let end = ranges.partition_point(|range| range.start <= value);
        if let Some(range) = ranges[..end].last() {
            let col = value - range.start;
            if col < range.cols {
                return (range.block, range.from + col);
            }
        }
        (block, value)
    }
}

/// An incoming wire supplies value `to` from value `from` of the earlier block `block`.
/// An identity wire aliases its source. A mapped wire supplies the result of its coefficient map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CircuitWire {
    /// The block the value is taken from, by its place in the chain.
    pub block: usize,
    /// The value taken, among the values of the circuit of `block`.
    pub from: usize,
    /// The value it supplies, among the values of the circuit of the block the wire comes in.
    pub to: usize,
}

/// Where a column of a block comes from in the statement of a chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColumnSource {
    /// A column the verifier supplies. For a shared key or constant, this is its first use.
    Binding {
        /// Block that first supplies the column.
        block: usize,
        /// Value in that block.
        value: usize,
    },
    /// A column of a committed operand.
    Anchor {
        /// Index in [`CircuitChain::anchors`], in chain order.
        anchor: usize,
        /// Column within that operand.
        col: usize,
    },
    /// An earlier block supplies the source. The proof must establish the exact map, even
    /// when a capture retains the destination.
    Wire {
        /// Source and destination of the connection.
        wire: CircuitWire,
        /// Coefficient map, including [`ColumnMap::Identity`] for an alias.
        map: ColumnMap,
    },
    /// A private, sampled or internal value, or a computed output kept between blocks.
    Witness,
}

/// One local value in [`CircuitChain::column_routes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColumnRoute {
    /// Index in the block's [`Circuit::values`].
    pub value: usize,
    /// How this block obtains the column.
    pub source: ColumnSource,
    /// Last block that takes this column through a wire. Excludes shared operand uses.
    pub last_taken: Option<usize>,
}

/// Indices in local order. The statement retains the original wire order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BlockRoutes {
    wires: Box<[usize]>,
    anchors: Box<[usize]>,
}

/// A block's public randomness parameters.
///
/// The proof system derives a public tag from the secret key `secret`, the sequence number `sequence`,
/// the chain, the block position, the anchors and the block's private inputs. The verifier knows the
/// sequence number from the chain. The tag and the key determine a secret seed for the sampled values,
/// drawn in order. The proof binds these derivations and draws
/// ([`vhe_session_coins`](crate::api::VHESession::vhe_session_coins)). The verifier uses the public tag
/// to reproduce the block's [masks](crate::layouts::CircuitMask) in order. A block without sampled
/// values needs only the public tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CircuitCoins {
    /// The secret key of the chain the coins derive from, one the block names.
    pub secret: usize,
    /// The sequence number of the block.
    pub sequence: u64,
}

/// One block of a [`CircuitChain`]: the circuit of that index among the circuits of the chain, the wires that bring
/// it values of blocks before it, which evaluation keys, constants and secret keys of the chain its circuit reads,
/// and its coins when it has some.
///
/// `keys[j]` is the evaluation key of the chain that the `j`-th evaluation key of the circuit is, and so are
/// `constants` and `secrets`: a block names one per operand of that role, each once.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CircuitChainBlock {
    /// The index of the circuit of the block among the circuits of the chain.
    pub circuit: usize,
    wires: Vec<(CircuitWire, ColumnMap)>,
    external: Vec<usize>,
    /// The evaluation keys of the chain the block names, one per evaluation key of its circuit, in operand order.
    pub keys: Vec<usize>,
    /// The constants of the chain the block names, one per constant of its circuit, in operand order.
    pub constants: Vec<usize>,
    /// The secret keys of the chain the block names, one per secret key of its circuit, in operand order.
    pub secrets: Vec<usize>,
    /// The coins of the block, when it has some.
    pub coins: Option<CircuitCoins>,
}

impl CircuitChainBlock {
    /// A block of circuit `circuit` with `wires`, without coins, of a circuit without a key, a constant or a secret
    /// key until [`with_keys`](Self::with_keys), [`with_constants`](Self::with_constants) and
    /// [`with_secrets`](Self::with_secrets) name them.
    pub fn new(circuit: usize, wires: Vec<CircuitWire>) -> Self {
        Self {
            circuit,
            external: Vec::new(),
            wires: wires.into_iter().map(|w| (w, ColumnMap::Identity)).collect(),
            keys: Vec::new(),
            constants: Vec::new(),
            secrets: Vec::new(),
            coins: None,
        }
    }

    /// A block of circuit `circuit` of a chain, which is `of`, with `wires`, without coins, that names the operands
    /// of the chain in the order of its own: its `j`-th evaluation key is the `j`-th of the chain, and so are its
    /// constants and its secret keys.
    pub fn in_order<Rg: Ring>(circuit: usize, of: &Circuit<Rg>, wires: Vec<CircuitWire>) -> Self {
        let names = |role: CircuitOperandRole| -> Vec<usize> {
            (0..of.operands().iter().filter(|operand| operand.role == role).count()).collect()
        };
        Self {
            circuit,
            external: Vec::new(),
            wires: wires.into_iter().map(|w| (w, ColumnMap::Identity)).collect(),
            keys: names(CircuitOperandRole::Key),
            constants: names(CircuitOperandRole::Constant),
            secrets: names(CircuitOperandRole::Secret),
            coins: None,
        }
    }

    /// Appends a wire that applies `map` to its source. Wire order is part of the statement.
    pub fn mapped(mut self, wire: CircuitWire, map: ColumnMap) -> Self {
        self.wires.push((wire, map));
        self
    }

    /// Also expose to the verifier these sources, each a value a wire of a later block exports: a computed output
    /// a wire carries stays internal without it. The chain exposes forwarded public columns with no producer
    /// itself, so declaring one changes nothing.
    ///
    /// # Panics
    ///
    /// If a value is declared twice. [`CircuitChain::new`] refuses a value that is not a public input, plaintext or
    /// output column of the circuit, is the destination of a wire, or is exported by no wire.
    pub fn external_inputs(mut self, mut values: Vec<usize>) -> Self {
        values.sort_unstable();
        assert!(values.windows(2).all(|pair| pair[0] != pair[1]), "duplicate external input");
        self.external = values;
        self
    }

    /// The incoming wires and their coefficient maps, in wire order.
    pub fn incoming(&self) -> impl Iterator<Item = (CircuitWire, ColumnMap)> + '_ {
        self.wires.iter().copied()
    }

    /// Whether the verifier holds this exported column at this block: a declared external source or, on a block of
    /// a built chain, a forwarded input the chain exposes itself.
    pub fn is_external(&self, value: usize) -> bool {
        self.external.binary_search(&value).is_ok()
    }

    /// The block, its circuit reading the evaluation keys `keys` of the chain, in the order of its operands.
    pub fn with_keys(mut self, keys: Vec<usize>) -> Self {
        self.keys = keys;
        self
    }

    /// The block, its circuit reading the constants `constants` of the chain, in the order of its operands.
    pub fn with_constants(mut self, constants: Vec<usize>) -> Self {
        self.constants = constants;
        self
    }

    /// The block, its circuit reading the secret keys `secrets` of the chain, in the order of its operands.
    pub fn with_secrets(mut self, secrets: Vec<usize>) -> Self {
        self.secrets = secrets;
        self
    }

    /// The block, with coins derived from the secret key `secret` of the chain under the sequence number `sequence`.
    pub fn with_coins(mut self, secret: usize, sequence: u64) -> Self {
        self.coins = Some(CircuitCoins { secret, sequence });
        self
    }

    /// What the block names, per role of [`CircuitChain::SHARED`].
    fn shared(&self) -> [&[usize]; 3] {
        [&self.keys, &self.constants, &self.secrets]
    }
}

/// An operand the blocks of a chain share: an evaluation key, a constant or a secret key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CircuitChainOperand {
    /// The role of the operand in the circuits that read it: an evaluation key, a constant or a secret key.
    pub role: CircuitOperandRole,
    /// [`Ring::WIRE_TAG`] of the circuits that read it.
    pub ring: u8,
    /// Layouts of its columns, in order.
    pub layouts: Vec<CircuitValueLayout>,
    /// The anchor of the chain that commits to its columns, `None` when the verifier holds them.
    pub anchor: Option<usize>,
}

/// A computation spread over circuits: the statement of a proof.
///
/// A chain is a graph of blocks, each one assignment of a [`Circuit`], given in an order in which a block comes
/// after every block it reads. A block takes some of its values from blocks before it, through wires, and a proof
/// of the chain proves every block and that the wired values agree.
///
/// A proof system proves the blocks in order, absorbing the preceding proofs as it goes.
/// [`live`](Self::live) lists the wired values a proof must keep after a block.
/// The session also retains shared operands, including public keys and constants, until their
/// last reader. The order of the blocks and the order of the wires within each block affect the digest.
///
/// - **Rings.** Each block is of the ring of its circuit, and a chain can hold blocks of both. A shared operand is of
///   one ring, that of the blocks that read it.
/// - **Wires.** An identity wire aliases a public column of an earlier block to an unwritten public value
///   of a later block with the same ring and layout. A wire with another [`ColumnMap`] brings the image of its source
///   under the map, over the integers: it can change the ring and the degree, preserves the radix and truncates or
///   zero-extends the limb window.
///   The verifier holds a forwarded column without a writer or incoming wire at its source.
///   Computed intermediates are existential unless explicitly exposed.
/// - **Shared operands.** The evaluation keys, the constants and the secret keys are the chain's. A block names
///   those its circuit reads, so two blocks read one key at different places among their operands, and a block
///   has only the operands it uses. A proof is given each once.
/// - **Anchors.** The anchors of the chain are its anchored evaluation keys, then its anchored constants, then its
///   secret keys, each in the order of the chain. An anchor of a block is the anchor of the chain to the operand
///   the block names.
/// - **Coins.** A block has coins or not ([`CircuitCoins`]). One that has some samples a value or has a mask, and
///   its randomness is a function of a secret key it reads and of a sequence number the chain states. The masks of
///   its circuit are values the verifier holds: no wire starts or ends at one.
///
/// A chain fixes the circuits, their connections and the resulting witness layouts.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CircuitChain {
    circuits: Vec<RingCircuit>,
    /// Maximum quotient widths over the uses of each distinct circuit.
    widths: Vec<Arc<[usize]>>,
    blocks: Arc<[CircuitChainBlock]>,
    /// The shared operands of the chain, per role of [`Self::SHARED`], in order.
    shared: [Vec<CircuitChainOperand>; 3],
    shared_origins: [Vec<SharedOrigin>; 3],
    pub(super) feed_sources: FeedSources,
    /// The anchored shared operands, in anchor order.
    anchors: Vec<CircuitChainOperand>,
    routes: Vec<BlockRoutes>,
    /// Per source block, the last use of each wired column.
    last: Vec<BTreeMap<usize, usize>>,
}

impl CircuitChain {
    /// Marker opening the encoding of a chain, which changes with the encoding.
    const ENCODING_MARKER: [u8; 8] = *b"VHECHAI4";

    /// The roles of the operands the blocks share, in the order their columns are counted in.
    const SHARED: [CircuitOperandRole; 3] = [
        CircuitOperandRole::Key,
        CircuitOperandRole::Constant,
        CircuitOperandRole::Secret,
    ];

    /// Builds the chain of `blocks` over `circuits`.
    ///
    /// # Panics
    ///
    /// Unless:
    /// - there is at least one block, each of a circuit of `circuits`;
    /// - a wire joins compatible public columns outside shared operands, comes from an earlier block and
    ///   ends at an unwritten value with no other incoming wire. Every wire starts at the original source or a
    ///   mapped value. An identity destination is only an alias;
    /// - a block names one evaluation key, one constant and one secret key of the chain per operand of that role of
    ///   its circuit, none twice, and every one of the chain is named by a block;
    /// - the blocks that name an evaluation key, a constant or a secret key agree on the layouts of its columns and
    ///   on whether it is anchored;
    /// - every external input a block declares is a public input, plaintext or output column of its circuit, is
    ///   the destination of no wire, and is a value a wire of a later block exports;
    /// - a block with coins names the secret key they derive from, its circuit has a sampled value or a mask, and
    ///   no wire starts or ends at a mask of its circuit.
    pub fn new<C: Into<RingCircuit>>(circuits: Vec<C>, mut blocks: Vec<CircuitChainBlock>) -> Self {
        let circuits: Vec<RingCircuit> = circuits.into_iter().map(Into::into).collect();
        assert!(!blocks.is_empty(), "a circuit chain has no block");
        assert!(
            blocks.iter().all(|block| block.circuit < circuits.len()),
            "a block of a circuit chain names a circuit the chain does not have"
        );

        // A chain without a hole names no operand at or past the number of names of its role.
        let names = |role: usize| blocks.iter().flat_map(move |block| block.shared()[role]);
        assert!(
            (0..3).all(|role| {
                let len = names(role).count();
                names(role).all(|name| *name < len)
            }),
            "a circuit chain has a key, a constant or a secret no block names"
        );
        let count = |role: usize| names(role).max().map_or(0, |last| last + 1);
        let mut shared: [Vec<Option<CircuitChainOperand>>; 3] = [0, 1, 2].map(|role| vec![None; count(role)]);
        let mut shared_origins = shared
            .each_ref()
            .map(|operands| vec![SharedOrigin::default(); operands.len()]);
        let shared_columns: Vec<_> = circuits.iter().map(RingCircuit::shared).collect();
        let mut last = vec![BTreeMap::new(); blocks.len()];
        let mut identities = vec![HashSet::new(); blocks.len()];
        let mut feed_sources = Vec::with_capacity(blocks.len());
        for (position, block) in blocks.iter().enumerate() {
            let circuit = &circuits[block.circuit];
            let mut ranges = Vec::new();
            for (index, names) in block.shared().into_iter().enumerate() {
                let role = Self::SHARED[index];
                let shared = &mut shared[index];
                let origins = &mut shared_origins[index];
                let operands = || circuit.operands().iter().filter(|operand| operand.role == role);
                assert!(
                    names.len() == operands().count(),
                    "a block of a circuit chain does not name each key, constant and secret of its circuit"
                );
                assert!(
                    names.iter().collect::<HashSet<_>>().len() == names.len(),
                    "a block of a circuit chain names a key, a constant or a secret twice"
                );
                for (operand, &name) in operands().zip(names) {
                    let found: CircuitChainOperand = Self::shared_operand(circuit, operand);
                    if let Some(known) = &shared[name] {
                        assert!(
                            *known == found,
                            "the blocks of a circuit chain differ on a key, a constant or a secret they share"
                        );
                        ranges.push(FeedSource {
                            start: operand.start,
                            cols: operand.cols,
                            block: origins[name].block,
                            from: origins[name].value,
                        });
                    } else {
                        origins[name].block = position;
                        origins[name].value = operand.start;
                        shared[name] = Some(found);
                    }
                }
            }

            if let Some(coins) = block.coins {
                assert!(
                    block.secrets.contains(&coins.secret),
                    "the coins of a block of a circuit chain derive from a secret the block does not name"
                );
                assert!(
                    !circuit.sampled().is_empty() || !circuit.masks().is_empty(),
                    "a block of a circuit chain has coins and neither a sampled value nor a mask"
                );
            }

            let (written, mut wired): (Vec<bool>, Vec<bool>) = (circuit.written(), vec![false; circuit.values().len()]);
            let public = |circuit: &RingCircuit, value: usize| -> Option<CircuitValueLayout> {
                let value = circuit.values().get(value)?;
                (value.kind == CircuitValueKind::Public).then_some(value.layout)
            };
            for (wire, map) in block.incoming() {
                assert!(
                    wire.block < position,
                    "a wire of a circuit chain does not come from a block before its own"
                );
                let source: &CircuitChainBlock = &blocks[wire.block];
                let before = &circuits[source.circuit];
                let (from, to) = (public(before, wire.from), public(circuit, wire.to));
                assert!(
                    from.zip(to).is_some_and(|(from, to)| from.base2k == to.base2k
                        && map.applies((before.ring(), from.n), (circuit.ring(), to.n))
                        && (map != ColumnMap::Identity || from.size == to.size))
                        && !shared_columns[source.circuit][wire.from]
                        && !shared_columns[block.circuit][wire.to],
                    "a wire of a circuit chain does not join two public values of one layout"
                );
                assert!(
                    !identities[wire.block].contains(&wire.from),
                    "a wire of a circuit chain starts at the destination of an identity wire"
                );
                assert!(
                    !written[wire.to] && !wired[wire.to],
                    "a wire of a circuit chain ends at a value its block already has"
                );
                let mask = |block: &CircuitChainBlock, value: usize| {
                    block.coins.is_some() && circuits[block.circuit].masks().iter().any(|mask| mask.value == value)
                };
                assert!(
                    !mask(source, wire.from) && !mask(block, wire.to),
                    "a wire of a circuit chain joins a mask of a block with coins"
                );
                wired[wire.to] = true;
                last[wire.block].insert(wire.from, position);
                if map == ColumnMap::Identity {
                    identities[position].insert(wire.to);
                    ranges.push(FeedSource {
                        start: wire.to,
                        cols: 1,
                        block: wire.block,
                        from: wire.from,
                    });
                }
            }
            ranges.sort_unstable_by_key(|range| range.start);
            feed_sources.push(ranges.into_boxed_slice());
            if !block.external.is_empty() {
                let mut source = vec![false; circuit.values().len()];
                for operand in circuit.operands().iter().filter(|o| {
                    matches!(
                        o.role,
                        CircuitOperandRole::Input | CircuitOperandRole::Plaintext | CircuitOperandRole::Output
                    )
                }) {
                    source[operand.start..operand.start + operand.cols].fill(true);
                }
                assert!(
                    block
                        .external
                        .iter()
                        .all(|&v| public(circuit, v).is_some() && source[v] && !wired[v]),
                    "an external input is not an unwired public input, plaintext or output column of its block"
                );
            }
        }

        assert!(
            shared.iter().flatten().all(Option::is_some),
            "a circuit chain has a key, a constant or a secret no block names"
        );
        // A map truncates or pads the limb axis before its coefficient action.
        // Only relative trace increases a magnitude, by at most a factor of two.
        let mut widths: Vec<_> = circuits.iter().map(|c| c.widths().clone()).collect();
        let mut live = BTreeMap::<(usize, usize), Vec<UBig>>::new();
        for (i, block) in blocks.iter_mut().enumerate() {
            // A declaration that no wire exports would change the encoding and not the statement.
            assert!(
                block.external.iter().all(|value| last[i].contains_key(value)),
                "an external input is not a value a wire exports"
            );
            if block.wires.is_empty() && last[i].is_empty() {
                continue;
            }
            let circuit = &circuits[block.circuit];
            // Only a produced or imported value may be existential. Resolve this
            // once so the encoding, bindings and proof systems agree on its owner.
            if !last[i].is_empty() {
                let mut produced = circuit.written();
                for (wire, _) in block.incoming() {
                    produced[wire.to] = true;
                }
                block.external.extend(last[i].keys().copied().filter(|&v| !produced[v]));
                block.external.sort_unstable();
                block.external.dedup();
            }
            let inputs = block
                .incoming()
                .map(|(wire, map)| {
                    let key = (wire.block, wire.from);
                    let mut limbs = live[&key].clone();
                    limbs.resize(circuit.values()[wire.to].layout.size, UBig::ZERO);
                    if map == ColumnMap::RelativeTrace {
                        for bound in &mut limbs {
                            *bound <<= 1usize;
                        }
                    }
                    (wire.to, limbs)
                })
                .collect();
            for (wire, _) in &block.wires {
                if last[wire.block][&wire.from] == i {
                    live.remove(&(wire.block, wire.from));
                }
            }
            // Propagate the bounds of this use alone, even for a repeated circuit.
            let (sizes, mut bounds) = circuit.bounds(inputs);
            let layout = &mut widths[block.circuit];
            if layout.iter().zip(&sizes).any(|(width, size)| width < size) {
                for (width, size) in Arc::make_mut(layout).iter_mut().zip(sizes) {
                    *width = (*width).max(size);
                }
            }
            for &v in last[i].keys() {
                live.insert((i, v), std::mem::take(&mut bounds[v]));
            }
        }
        let mut shared: [Vec<CircuitChainOperand>; 3] = shared.map(|operands| operands.into_iter().flatten().collect());
        let mut anchors: Vec<CircuitChainOperand> = Vec::new();
        let mut slot = 0;
        for (operand, origin) in shared.iter_mut().flatten().zip(shared_origins.iter_mut().flatten()) {
            origin.slot = slot;
            slot += operand.layouts.len();
            if operand.anchor.is_some() {
                operand.anchor = Some(anchors.len());
                anchors.push(operand.clone());
            }
        }
        // Keep one index per wire and anchored operand, without a value table per use of a circuit.
        let routes = blocks
            .iter()
            .map(|block| {
                let mut wires: Box<[_]> = (0..block.wires.len()).collect();
                wires.sort_unstable_by_key(|&i| block.wires[i].0.to);
                let anchors = Self::named(&circuits[block.circuit], block)
                    .filter_map(|(_, role, name)| shared[role][name].anchor)
                    .collect();
                BlockRoutes { wires, anchors }
            })
            .collect();
        Self {
            circuits,
            widths,
            blocks: blocks.into(),
            shared,
            shared_origins,
            feed_sources: FeedSources(feed_sources.into()),
            anchors,
            routes,
            last,
        }
    }

    /// The shared operand `operand` of `circuit` is: its layouts, and whether its columns are anchored, with no anchor
    /// of the chain yet.
    fn shared_operand(circuit: &RingCircuit, operand: &CircuitOperand) -> CircuitChainOperand {
        let columns = &circuit.values()[operand.start..operand.start + operand.cols];
        let anchored: bool = matches!(columns[0].kind, CircuitValueKind::Anchored { .. });
        CircuitChainOperand {
            role: operand.role,
            ring: circuit.ring(),
            layouts: columns.iter().map(|column| column.layout).collect(),
            anchor: anchored.then_some(0),
        }
    }

    /// Per shared operand of the circuit of block `block`, in the order of its operands, its role as an index of
    /// [`Self::SHARED`] and the operand of the chain the block names for it.
    fn named<'a>(
        circuit: &'a RingCircuit,
        block: &'a CircuitChainBlock,
    ) -> impl Iterator<Item = (&'a CircuitOperand, usize, usize)> {
        let names = block.shared();
        let mut next: [usize; 3] = [0; 3];
        circuit.operands().iter().filter_map(move |operand| {
            let role: usize = Self::SHARED.iter().position(|role| *role == operand.role)?;
            let name: usize = names[role][next[role]];
            next[role] += 1;
            Some((operand, role, name))
        })
    }

    /// The circuits in the supplied order. Multiple entries may have the same circuit.
    pub fn circuits(&self) -> &[RingCircuit] {
        &self.circuits
    }

    /// The blocks, in the order they are proven. Each lists among its external inputs
    /// ([`CircuitChainBlock::is_external`]) the forwarded public columns the chain exposes itself.
    pub fn blocks(&self) -> &[CircuitChainBlock] {
        &self.blocks
    }

    /// Keep a routed replay tied to the exact wiring and shared operand names.
    pub(crate) fn block_schedule(&self) -> &Arc<[CircuitChainBlock]> {
        &self.blocks
    }

    fn block(&self, block: usize) -> &CircuitChainBlock {
        self.blocks.get(block).expect("a circuit chain has no such block")
    }

    /// The circuit of block `block`.
    ///
    /// # Panics
    ///
    /// If `block` is not a block of the chain.
    pub fn circuit(&self, block: usize) -> &RingCircuit {
        &self.circuits[self.block(block).circuit]
    }

    pub(crate) fn widths(&self, block: usize) -> &Arc<[usize]> {
        &self.widths[self.block(block).circuit]
    }

    /// The layout of the quotient of node `node` of block `block`, `None` for a node that rounds no product, including
    /// the bounds its incoming wires propagate. All blocks of one circuit use the same widths.
    ///
    /// # Panics
    ///
    /// If `block` is not a block of the chain or `node` is not a node of its circuit.
    pub fn quotient(&self, block: usize, node: usize) -> Option<CircuitValueLayout> {
        self.circuit(block).quotient_with_widths(node, self.widths(block))
    }

    /// One route per value of `block` in local value order, without allocating. The wire order
    /// of [`CircuitChainBlock::incoming`] still determines the encoding.
    ///
    /// A wire destination can itself supply a later block after a nonidentity map. For a captured
    /// run, read the endpoints with [`CapturedChain::feed`](crate::CapturedChain::feed) at
    /// `(wire.block, wire.from)` and `(block, wire.to)`. An identity destination aliases its source.
    ///
    /// # Panics
    ///
    /// If `block` is not a block of the chain.
    pub fn column_routes(&self, block: usize) -> impl ExactSizeIterator<Item = ColumnRoute> + '_ {
        let values = self.circuit(block).values();
        let descriptor = &self.blocks[block];
        let routes = &self.routes[block];
        let mut incoming = routes.wires.iter().map(|&i| descriptor.wires[i]).peekable();
        let mut outgoing = self.last[block].iter().peekable();
        let mut external = descriptor.external.iter().copied().peekable();
        let mut aliases = self.feed_sources.aliases(block).peekable();
        values.iter().enumerate().map(move |(value, column)| {
            let last_taken = outgoing.next_if(|&(&v, _)| v == value).map(|(_, &last)| last);
            let exposed = external.next_if_eq(&value).is_some();
            // Advance aliases even for identity wires and repeated anchors. Their statement source
            // remains the wire or anchor, regardless of which column supplies the captured value.
            let origin = aliases.next_if(|&(v, _)| v == value);
            let source = if let Some((wire, map)) = incoming.next_if(|(wire, _)| wire.to == value) {
                ColumnSource::Wire { wire, map }
            } else {
                match column.kind {
                    CircuitValueKind::Anchored { anchor, col } => ColumnSource::Anchor {
                        anchor: routes.anchors[anchor],
                        col,
                    },
                    CircuitValueKind::Public if last_taken.is_none() || exposed => {
                        let (block, value) = origin.map_or((block, value), |(_, first)| first);
                        ColumnSource::Binding { block, value }
                    }
                    _ => ColumnSource::Witness,
                }
            };
            ColumnRoute {
                value,
                source,
                last_taken,
            }
        })
    }

    pub(crate) fn incoming_wire(&self, block: usize, value: usize) -> Option<(CircuitWire, ColumnMap)> {
        let wires = &self.blocks[block].wires;
        let order = &self.routes[block].wires;
        let index = order.binary_search_by_key(&value, |&i| wires[i].0.to).ok()?;
        Some(wires[order[index]])
    }

    /// For each value in `block`, the source block and source value of its incoming wire, if any.
    /// See [`CircuitChainBlock::incoming`] for the coefficient maps applied to those sources.
    ///
    /// # Panics
    ///
    /// If `block` is not a block of the chain.
    pub fn wired_in(&self, block: usize) -> Vec<Option<(usize, usize)>> {
        let mut wired: Vec<Option<(usize, usize)>> = vec![None; self.circuit(block).values().len()];
        for (wire, _) in &self.block(block).wires {
            wired[wire.to] = Some((wire.block, wire.from));
        }
        wired
    }

    /// Per value of block `block`, the last block that takes it through a wire, `None` when none does.
    ///
    /// # Panics
    ///
    /// If `block` is not a block of the chain.
    pub fn last_taken(&self, block: usize) -> Vec<Option<usize>> {
        let mut last: Vec<Option<usize>> = vec![None; self.circuit(block).values().len()];
        for (&value, &position) in &self.last[block] {
            last[value] = Some(position);
        }
        last
    }

    /// The wired columns that a later block still needs after `block`, in source block and value order.
    /// This list excludes shared operands. The session separately retains those operands, including
    /// public keys and constants, until their last reader.
    ///
    /// # Panics
    ///
    /// If `block` is not a block of the chain.
    pub fn live(&self, block: usize) -> Vec<(usize, usize)> {
        assert!(block < self.blocks.len(), "a circuit chain has no such block");
        self.last[..=block]
            .iter()
            .enumerate()
            .flat_map(|(source, taken)| {
                taken
                    .iter()
                    .filter_map(move |(&value, &last)| (last > block).then_some((source, value)))
            })
            .collect()
    }

    /// The evaluation keys of the chain, in order.
    pub fn keys(&self) -> &[CircuitChainOperand] {
        &self.shared[0]
    }

    /// The constants of the chain, in order.
    pub fn constants(&self) -> &[CircuitChainOperand] {
        &self.shared[1]
    }

    /// The secret keys of the chain, in order.
    pub fn secrets(&self) -> &[CircuitChainOperand] {
        &self.shared[2]
    }

    /// The first block that reads evaluation key, constant or secret key `index` of the given role,
    /// and its first value in that block. Anchored operands also have a first use, though the verifier's
    /// bindings omit them. Returns `None` when the chain has no such shared operand.
    pub fn first_use(&self, role: CircuitOperandRole, index: usize) -> Option<(usize, usize)> {
        let role = Self::SHARED.iter().position(|shared| *shared == role)?;
        let origin = self.shared_origins[role].get(index)?;
        Some((origin.block, origin.value))
    }

    /// The anchored operands of the chain, in anchor order: its anchored evaluation keys, then its anchored
    /// constants, then its secret keys.
    pub fn anchors(&self) -> &[CircuitChainOperand] {
        &self.anchors
    }

    pub(crate) fn anchor_indices(&self, block: usize) -> &[usize] {
        &self.routes.get(block).expect("a circuit chain has no such block").anchors
    }

    /// Per anchor of the circuit of block `block`, the anchor of the chain it is.
    ///
    /// # Panics
    ///
    /// If `block` is not a block of the chain.
    pub fn block_anchors(&self, block: usize) -> Vec<usize> {
        self.anchor_indices(block).to_vec()
    }

    /// The anchor of the chain that commits to value `value` of block `block`, and its column there. `None` for a value
    /// that is not anchored. The callback that gives a replay its operands finds a committed column by it, and one the
    /// verifier holds by [`ChainBindings::feed`](crate::layouts::ChainBindings::feed).
    ///
    /// # Panics
    ///
    /// If `block` is not a block of the chain or `value` is not a value of its circuit.
    pub fn anchored_column(&self, block: usize, value: usize) -> Option<(usize, usize)> {
        match self.circuit(block).values()[value].kind {
            CircuitValueKind::Anchored { anchor, col } => Some((self.anchor_indices(block)[anchor], col)),
            _ => None,
        }
    }

    /// The blocks with coins, in order.
    pub fn coined(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.blocks.len()).filter(|block| self.blocks[*block].coins.is_some())
    }

    /// Per value of block `block`, its index among the columns of the evaluation keys of the chain, then of its
    /// constants, then of its secret keys, `None` for a value the blocks do not share.
    ///
    /// # Panics
    ///
    /// If `block` is not a block of the chain.
    pub fn shared_columns(&self, block: usize) -> Vec<Option<usize>> {
        let mut columns = vec![None; self.circuit(block).values().len()];
        for (operand, role, name) in Self::named(self.circuit(block), self.block(block)) {
            let start = self.shared_origins[role][name].slot;
            for col in 0..operand.cols {
                columns[operand.start + col] = Some(start + col);
            }
        }
        columns
    }

    /// [`ProofKind::Encryption`] when the chain has a secret key, [`ProofKind::Circuit`] otherwise.
    pub fn kind(&self) -> ProofKind {
        match self.secrets().is_empty() {
            true => ProofKind::Circuit,
            false => ProofKind::Encryption,
        }
    }

    /// The canonical bytes of the chain, from which a proof system derives the digest a proof names it by.
    ///
    /// The header contains `VHECHAI4`, the circuit count and the block count, followed by each
    /// length-prefixed circuit encoding. Each block gives its circuit index, wire count and counted
    /// list of external source indices. Wires follow in declaration order, each with a one-byte
    /// [`ColumnMap`] tag and its source block, source value and destination value. Counted lists
    /// of key, constant and secret operand indices follow. Each block ends with `0` for no coins,
    /// or `1` followed by the secret key index and sequence number. All numbers except the map
    /// tags use little-endian 64-bit words.
    pub fn encoding(&self) -> Vec<u8> {
        let mut bytes: Vec<u8> = Vec::with_capacity(self.encoding_len());
        self.write_encoding(&mut |part: &[u8]| bytes.extend_from_slice(part));
        bytes
    }

    /// The length of [`Self::encoding`].
    pub fn encoding_len(&self) -> usize {
        let mut len: usize = 0;
        self.write_encoding(&mut |part: &[u8]| len += part.len());
        len
    }

    /// Hands `out` the bytes of [`Self::encoding`], one part after the other, without allocating.
    pub fn write_encoding(&self, out: &mut dyn FnMut(&[u8])) {
        fn words(out: &mut dyn FnMut(&[u8]), words: &[usize]) {
            for &word in words {
                out(&(word as u64).to_le_bytes());
            }
        }
        out(&Self::ENCODING_MARKER);
        words(out, &[self.circuits.len(), self.blocks.len()]);
        for circuit in &self.circuits {
            let mut len: usize = 0;
            circuit.write_encoding(&mut |part: &[u8]| len += part.len());
            words(out, &[len]);
            circuit.write_encoding(out);
        }
        for block in self.blocks() {
            words(out, &[block.circuit, block.wires.len()]);
            words(out, &[block.external.len()]);
            words(out, &block.external);
            for (wire, map) in block.incoming() {
                out(&[map as u8]);
                words(out, &[wire.block, wire.from, wire.to]);
            }
            for names in block.shared() {
                words(out, &[names.len()]);
                words(out, names);
            }
            match block.coins {
                None => words(out, &[0]),
                Some(coins) => {
                    words(out, &[1, coins.secret]);
                    out(&coins.sequence.to_le_bytes());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_suite::assert_refusal;
    use poulpy_hal::prng::PRNGId;

    use crate::layouts::{CircuitFactor, CircuitMask, CircuitNode, CircuitOutput, CircuitTerm};

    #[test]
    fn test_circuit_chain_block_incoming_reordered() {
        let [identity, mapped] = [0, 1].map(|v| CircuitWire {
            block: 0,
            from: v,
            to: v,
        });
        let mut block = CircuitChainBlock::new(1, vec![identity]).mapped(mapped, ColumnMap::SwitchDegree);
        block.wires.swap(0, 1);
        assert_eq!(
            block.incoming().collect::<Vec<_>>(),
            [(mapped, ColumnMap::SwitchDegree), (identity, ColumnMap::Identity)]
        );
    }

    #[test]
    fn test_circuit_chain_encoding_identity_wires() {
        let c = Circuit::<Standard>::new(
            vec![
                CircuitValue {
                    layout: CircuitValueLayout {
                        n: 8,
                        base2k: 12,
                        size: 1
                    },
                    kind: CircuitValueKind::Public
                };
                2
            ],
            vec![CircuitOperand {
                role: CircuitOperandRole::Input,
                start: 0,
                cols: 2,
            }],
            vec![],
        );
        let build = |order: [usize; 2]| {
            let wires = order.map(|v| CircuitWire {
                block: 0,
                from: v,
                to: v,
            });
            CircuitChain::new(
                vec![c.clone()],
                vec![CircuitChainBlock::new(0, vec![]), CircuitChainBlock::new(0, wires.to_vec())],
            )
        };
        let chain = build([0, 1]);
        let bytes = chain.encoding();
        assert_eq!(&bytes[..8], b"VHECHAI4");
        assert_eq!(chain.encoding_len(), bytes.len());
        let reversed = build([1, 0]);
        assert_ne!(bytes, reversed.encoding());
        // The encoded order differs, but both iterations visit the same local destinations.
        assert!(chain.column_routes(1).eq(reversed.column_routes(1)));
        for (value, route) in reversed.column_routes(1).enumerate() {
            let wire = CircuitWire {
                block: 0,
                from: value,
                to: value,
            };
            assert_eq!(route.value, value);
            assert_eq!(
                route.source,
                ColumnSource::Wire {
                    wire,
                    map: ColumnMap::Identity
                }
            );
            assert_eq!(reversed.incoming_wire(1, value), Some((wire, ColumnMap::Identity)));
        }
        let words = |fields: &[u64]| fields.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let mut blocks = words(&[0, 0, 2, 0, 1, 0, 0, 0, 0]); // Both sources are external.
        blocks.extend(words(&[0, 2, 0]));
        for v in [0, 1] {
            blocks.push(0); // Identity map.
            blocks.extend(words(&[0, v, v]));
        }
        blocks.extend(words(&[0, 0, 0, 0])); // No shared operands or coins.
        assert_eq!(&bytes[32 + c.encoding().len()..], blocks);
    }

    /// An input, a key and an output, `v2 = canon(v0 * v1)`, the input of `size` limbs.
    fn circuit(size: usize) -> Circuit {
        let value = |size: usize| CircuitValue {
            layout: CircuitValueLayout { n: 8, base2k: 12, size },
            kind: CircuitValueKind::Public,
        };
        let operand = |role: CircuitOperandRole, start: usize| CircuitOperand { role, start, cols: 1 };
        Circuit::new(
            vec![value(size), value(2), value(1)],
            vec![
                operand(CircuitOperandRole::Input, 0),
                operand(CircuitOperandRole::Key, 1),
                operand(CircuitOperandRole::Output, 2),
            ],
            vec![CircuitNode {
                terms: vec![CircuitTerm {
                    coeff: 1,
                    shift: 0,
                    rotate: 0,
                    factors: [0, 1].map(CircuitFactor::new).to_vec(),
                }],
                k: 12,
                out: CircuitOutput::Value(2),
            }],
        )
    }

    /// A block of the circuit, its wires given as `(block, from, to)`.
    fn block(wires: &[(usize, usize, usize)]) -> CircuitChainBlock {
        let wires = wires.iter().map(|&(block, from, to)| CircuitWire { block, from, to });
        CircuitChainBlock::new(0, wires.collect()).with_keys(vec![0])
    }

    #[test]
    fn test_circuit_chain_wired_in() {
        let chain: CircuitChain = CircuitChain::new(vec![circuit(1)], vec![block(&[]), block(&[(0, 2, 0)]), block(&[])]);
        assert_eq!(chain.kind(), ProofKind::Circuit);
        assert_eq!(chain.keys().len(), 1);
        assert!(chain.anchors().is_empty());
        assert_eq!(chain.wired_in(0), [None, None, None]);
        assert_eq!(chain.last_taken(0), [None, None, Some(1)]);
        assert_eq!(chain.wired_in(1), [Some((0, 2)), None, None]);
        assert_eq!(chain.last_taken(1), [None, None, None]);
        assert_eq!(chain.last_taken(2), [None, None, None]);
        assert_eq!((chain.live(0), chain.live(1), chain.live(2)), (vec![(0, 2)], vec![], vec![]));

        // The circuits, the order of the blocks and each wire, the block it comes from included, change the bytes.
        let chains: Vec<Vec<u8>> = [
            CircuitChain::new(vec![circuit(1)], vec![block(&[]), block(&[(0, 2, 0)])]),
            CircuitChain::new(vec![circuit(1)], vec![block(&[]), block(&[(0, 0, 0)])]),
            CircuitChain::new(vec![circuit(1)], vec![block(&[]), block(&[])]),
            CircuitChain::new(vec![circuit(1)], vec![block(&[])]),
            CircuitChain::new(vec![circuit(2)], vec![block(&[])]),
            CircuitChain::new(vec![circuit(1)], vec![block(&[]), block(&[]), block(&[(0, 2, 0)])]),
            CircuitChain::new(vec![circuit(1)], vec![block(&[]), block(&[]), block(&[(1, 2, 0)])]),
        ]
        .iter()
        .map(CircuitChain::encoding)
        .collect();
        for (i, a) in chains.iter().enumerate() {
            assert!(chains[i + 1..].iter().all(|b| a != b));
        }
    }

    #[test]
    fn test_circuit_chain_circuit_identity() {
        let product = circuit(1);
        let mut node = product.nodes()[0].clone();
        node.out = CircuitOutput::Limbs(2);
        node.k = 0;
        node.terms[0].factors.truncate(1);
        node.terms[0].coeff = 1 << 30;
        let source = Circuit::new(product.values().to_vec(), product.operands().to_vec(), vec![node]);
        let wire = CircuitWire {
            block: 0,
            from: 2,
            to: 0,
        };
        let single = |c: &Circuit| CircuitChain::new(vec![c.clone()], vec![CircuitChainBlock::in_order(0, c, vec![])]);
        let chain = CircuitChain::new(
            vec![source.clone(), product.clone()],
            vec![
                CircuitChainBlock::in_order(0, &source, vec![]),
                CircuitChainBlock::in_order(1, &product, vec![wire]),
            ],
        );
        let chained = chain.circuit(1);
        assert_eq!(chained.encoding(), product.encoding());
        assert_eq!(chained.typed(), Some(&product));
        assert!(chained.typed::<ConjugateInvariant>().is_none());
        let chained = chained.typed::<Standard>().unwrap();
        // The two populated product limbs each have bound 8 * 2^11 * 2^11.
        // Carrying through both and the empty leading limb in radix 2^12 gives 3.
        // The wire scales both bounds by 2^30, giving 2^31 + 2^19 after the same
        // three divisions. With two sign/headroom bits these take 1 and 3 limbs.
        assert_eq!(product.quotient(0).unwrap().size, 1);
        assert_eq!(chain.quotient(1, 0).unwrap().size, 3);
        assert_eq!(single(chained), single(&product));
        assert_eq!(single(chained).quotient(0, 0), product.quotient(0));
        // The chain keeps the circuits it was given, which a session is opened with.
        assert_eq!(chain.circuits(), [source, product].map(RingCircuit::from));
    }

    /// A block exposes to the verifier a source a wire of a later block exports, and nothing else: a value the
    /// verifier already holds, or one no wire takes, would change the encoding and not the statement.
    #[test]
    fn test_circuit_chain_block_external_inputs() {
        let two = |first: CircuitChainBlock, second: CircuitChainBlock| CircuitChain::new(vec![circuit(1)], vec![first, second]);
        let exposed: CircuitChain = two(block(&[]).external_inputs(vec![2]), block(&[(0, 2, 0)]));
        assert_ne!(exposed.encoding(), two(block(&[]), block(&[(0, 2, 0)])).encoding());
        for (first, second, message) in [
            (vec![0], vec![], "an external input is not a value a wire exports"),
            (vec![], vec![2], "an external input is not a value a wire exports"),
            (
                vec![1],
                vec![],
                "an external input is not an unwired public input, plaintext or output column of its block",
            ),
            (
                vec![],
                vec![0],
                "an external input is not an unwired public input, plaintext or output column of its block",
            ),
        ] {
            assert_refusal(message, || {
                two(block(&[]).external_inputs(first), block(&[(0, 2, 0)]).external_inputs(second))
            });
        }
        assert_refusal("duplicate external input", || block(&[]).external_inputs(vec![2, 2]));
    }

    #[test]
    fn test_circuit_chain_live_column_order() {
        let chain: CircuitChain = CircuitChain::new(vec![circuit(1)], vec![block(&[]), block(&[(0, 2, 0)]), block(&[(0, 0, 0)])]);
        assert_eq!(chain.last_taken(0), [Some(2), None, Some(1)]);
        assert_eq!(chain.live(0), [(0, 0), (0, 2)]);
        assert_eq!(chain.live(1), [(0, 0)]);
        assert!(chain.live(2).is_empty());
    }

    /// The output of the first block is the input of the second and of the fourth, and the output of the second
    /// the input of the third: a value is alive from its block to the last block that takes it.
    #[test]
    fn test_circuit_chain_live_until_last_use() {
        let blocks = vec![block(&[]), block(&[(0, 2, 0)]), block(&[(1, 2, 0)]), block(&[(0, 2, 0)])];
        let chain: CircuitChain = CircuitChain::new(vec![circuit(1)], blocks);
        assert_eq!(chain.wired_in(3), [Some((0, 2)), None, None]);
        assert_eq!(chain.last_taken(0), [None, None, Some(3)]);
        assert_eq!(chain.last_taken(1), [None, None, Some(2)]);
        assert_eq!(chain.last_taken(2), [None, None, None]);
        assert_eq!(chain.live(0), [(0, 2)]);
        assert_eq!(chain.live(1), [(0, 2), (1, 2)]);
        assert_eq!(chain.live(2), [(0, 2)]);
        assert_eq!(chain.live(3), []);
    }

    /// An input, then one column of `size` limbs per shared operand of `shared`, anchored or not, then an output:
    /// the sum of the products of the input by each.
    fn sharing(shared: &[(CircuitOperandRole, bool, usize)]) -> Circuit {
        let layout = |size: usize| CircuitValueLayout { n: 8, base2k: 12, size };
        let public = |size: usize| CircuitValue {
            layout: layout(size),
            kind: CircuitValueKind::Public,
        };
        let operand = |role: CircuitOperandRole, start: usize| CircuitOperand { role, start, cols: 1 };
        let (mut values, mut operands) = (vec![public(1)], vec![operand(CircuitOperandRole::Input, 0)]);
        let mut anchor: usize = 0;
        for &(role, anchored, size) in shared {
            operands.push(operand(role, values.len()));
            values.push(match anchored {
                true => CircuitValue {
                    layout: layout(size),
                    kind: CircuitValueKind::Anchored { anchor, col: 0 },
                },
                false => public(size),
            });
            anchor += usize::from(anchored);
        }
        let out: usize = values.len();
        operands.push(operand(CircuitOperandRole::Output, out));
        values.push(public(1));
        let terms: Vec<CircuitTerm> = (1..out)
            .map(|value| CircuitTerm {
                coeff: 1,
                shift: 0,
                rotate: 0,
                factors: [0, value].map(CircuitFactor::new).to_vec(),
            })
            .collect();
        Circuit::new(
            values,
            operands,
            vec![CircuitNode {
                terms,
                k: 12,
                out: CircuitOutput::Value(out),
            }],
        )
    }

    #[test]
    fn test_circuit_chain_shared_columns() {
        let c = sharing(&[(CircuitOperandRole::Key, false, 1), (CircuitOperandRole::Constant, false, 1)]);
        let blocks = [0, 1, 0].map(|i| CircuitChainBlock::new(0, vec![]).with_keys(vec![i]).with_constants(vec![i]));
        let chain = CircuitChain::new(vec![c], blocks.to_vec());
        assert!(chain.live(0).is_empty());
        assert!(chain.live(1).is_empty());
        assert_eq!(chain.feed_sources.aliases(2).collect::<Vec<_>>(), [(1, (0, 1)), (2, (0, 2))]);
        assert_eq!(chain.shared_columns(0), chain.shared_columns(2));
    }

    #[test]
    fn test_circuit_chain_block_operands() {
        use CircuitOperandRole::{Constant, Key, Secret};
        let layout = |size: usize| CircuitValueLayout { n: 8, base2k: 12, size };
        let shared = |role: CircuitOperandRole, size: usize, anchor: Option<usize>| CircuitChainOperand {
            ring: Standard::WIRE_TAG,
            role,
            layouts: vec![layout(size)],
            anchor,
        };
        let block = |circuit: usize| CircuitChainBlock::new(circuit, Vec::new());

        // The first block reads a constant, a secret key and two evaluation keys, the second key of the chain
        // before the first, and the second block the first key and another constant.
        let circuits = || {
            vec![
                sharing(&[(Constant, true, 1), (Secret, true, 1), (Key, false, 2), (Key, true, 3)]),
                sharing(&[(Key, true, 3), (Constant, true, 1)]),
            ]
        };
        let blocks: Vec<CircuitChainBlock> = vec![
            block(0).with_keys(vec![1, 0]).with_constants(vec![0]).with_secrets(vec![0]),
            block(1).with_keys(vec![0]).with_constants(vec![1]),
        ];
        let chain: CircuitChain = CircuitChain::new(circuits(), blocks.clone());
        assert_eq!(chain.kind(), ProofKind::Encryption);
        // The anchors of the chain: its anchored keys, then its anchored constants, then its secret keys.
        assert_eq!(chain.keys(), [shared(Key, 3, Some(0)), shared(Key, 2, None)]);
        assert_eq!(
            chain.constants(),
            [shared(Constant, 1, Some(1)), shared(Constant, 1, Some(2))]
        );
        assert_eq!(chain.secrets(), [shared(Secret, 1, Some(3))]);
        assert_eq!(
            chain.anchors(),
            [
                shared(Key, 3, Some(0)),
                shared(Constant, 1, Some(1)),
                shared(Constant, 1, Some(2)),
                shared(Secret, 1, Some(3))
            ]
        );
        // The columns count the keys of the chain, then its constants, then its secret keys, and the anchors of a
        // block, in the order of its operands, are those of the operands it names.
        assert_eq!(chain.shared_columns(0), [None, Some(2), Some(4), Some(1), Some(0), None]);
        assert_eq!(chain.shared_columns(1), [None, Some(0), Some(3), None]);
        assert_eq!(chain.block_anchors(0), [1, 3, 0]);
        assert_eq!(chain.block_anchors(1), [0, 2]);
        for block in 0..2 {
            let routes = chain.column_routes(block).filter_map(|route| match route.source {
                ColumnSource::Anchor { anchor, col } => Some((anchor, col)),
                _ => None,
            });
            assert!(routes.eq(chain.block_anchors(block).into_iter().map(|anchor| (anchor, 0))));
        }
        let anchored = |block: usize| -> Vec<Option<(usize, usize)>> {
            let values = 0..chain.circuit(block).values().len();
            values.map(|value| chain.anchored_column(block, value)).collect()
        };
        assert_eq!(
            anchored(0).into_iter().flatten().collect::<Vec<_>>(),
            [1, 3, 0].map(|anchor| (anchor, 0))
        );
        assert_eq!(
            anchored(1).into_iter().flatten().collect::<Vec<_>>(),
            [0, 2].map(|anchor| (anchor, 0))
        );

        // A block in the order of its circuit names its `j`-th operand of a role as the `j`-th of the chain.
        let in_order: CircuitChainBlock = CircuitChainBlock::in_order(0, &circuits()[0], Vec::new());
        assert_eq!(
            in_order,
            block(0).with_keys(vec![0, 1]).with_constants(vec![0]).with_secrets(vec![0])
        );

        // What a block names is part of the statement: the second block reading the constant of the first.
        let mut same_constant: Vec<CircuitChainBlock> = blocks.clone();
        same_constant[1].constants = vec![0];
        let other: CircuitChain = CircuitChain::new(circuits(), same_constant);
        assert_eq!(other.constants().len(), 1);
        assert_ne!(other.encoding(), chain.encoding());

        let each: &str = "a block of a circuit chain does not name each key, constant and secret of its circuit";
        let twice: &str = "a block of a circuit chain names a key, a constant or a secret twice";
        let hole: &str = "a circuit chain has a key, a constant or a secret no block names";
        let differ: &str = "the blocks of a circuit chain differ on a key, a constant or a secret they share";
        let with = |message, change: &dyn Fn(&mut Vec<CircuitChainBlock>)| {
            let mut blocks: Vec<CircuitChainBlock> = blocks.clone();
            change(&mut blocks);
            assert_refusal(message, || CircuitChain::new(circuits(), blocks));
        };
        // One name per operand of a role, none twice, and none past the operands the blocks name.
        with(each, &|blocks| blocks[1].constants = Vec::new());
        with(each, &|blocks| blocks[0].secrets = vec![0, 1]);
        with(twice, &|blocks| blocks[0].keys = vec![0, 0]);
        with(hole, &|blocks| blocks[1].constants = vec![2]);
        with(hole, &|blocks| blocks[0].secrets = vec![1]);
        with(hole, &|blocks| blocks[1].keys = vec![usize::MAX]);
        // The blocks that name an operand agree on its layouts, and on whether it is anchored.
        with(differ, &|blocks| blocks[1].keys = vec![1]);
        let keys = |first: (bool, usize), second: (bool, usize)| {
            let circuits = vec![sharing(&[(Key, first.0, first.1)]), sharing(&[(Key, second.0, second.1)])];
            assert_refusal(differ, || {
                CircuitChain::new(circuits, vec![block(0).with_keys(vec![0]), block(1).with_keys(vec![0])])
            });
        };
        keys((true, 2), (true, 3));
        keys((true, 2), (false, 2));
    }

    /// An input, one column per secret key of `secrets`, a noise when `noisy`, and an output: the sum of the
    /// products of the input by each secret key, and of the noise.
    fn encrypting(secrets: usize, noisy: bool) -> Circuit {
        let value = |kind: CircuitValueKind| CircuitValue {
            layout: CircuitValueLayout {
                n: 8,
                base2k: 12,
                size: 1,
            },
            kind,
        };
        let operand = |role: CircuitOperandRole, start: usize| CircuitOperand { role, start, cols: 1 };
        let (mut values, mut operands) = (
            vec![value(CircuitValueKind::Public)],
            vec![operand(CircuitOperandRole::Input, 0)],
        );
        let term = |factors: &[usize]| CircuitTerm {
            coeff: 1,
            shift: 0,
            rotate: 0,
            factors: factors.iter().copied().map(CircuitFactor::new).collect(),
        };
        let mut terms: Vec<CircuitTerm> = Vec::new();
        for anchor in 0..secrets {
            terms.push(term(&[0, values.len()]));
            operands.push(operand(CircuitOperandRole::Secret, values.len()));
            values.push(value(CircuitValueKind::Anchored { anchor, col: 0 }));
        }
        if noisy {
            terms.push(term(&[values.len()]));
            operands.push(operand(CircuitOperandRole::Noise, values.len()));
            values.push(value(CircuitValueKind::Sampled {
                prng: PRNGId::ChaCha8,
                eta: 2,
                k: 12,
            }));
        }
        let out: usize = values.len();
        operands.push(operand(CircuitOperandRole::Output, out));
        values.push(value(CircuitValueKind::Public));
        Circuit::new(
            values,
            operands,
            vec![CircuitNode {
                terms,
                k: 12,
                out: CircuitOutput::Value(out),
            }],
        )
    }

    /// A block of each ring has coins: each derives them from a secret key of its own ring, and a key is of one ring.
    #[test]
    fn test_circuit_chain_new_coins_of_both_rings() {
        let standard = encrypting(1, true);
        let invariant = Circuit::<ConjugateInvariant>::new(
            standard.values().to_vec(),
            standard.operands().to_vec(),
            standard.nodes().to_vec(),
        );
        let circuits = || vec![RingCircuit::from(&standard), RingCircuit::from(&invariant)];
        let block = |circuit, secret| {
            let block = CircuitChainBlock::new(circuit, vec![]).with_secrets(vec![secret]);
            block.with_coins(secret, 9)
        };
        let chain = CircuitChain::new(circuits(), vec![block(0, 0), block(1, 1), block(0, 0)]);
        assert_eq!(chain.coined().collect::<Vec<_>>(), [0, 1, 2]);
        let rings: Vec<u8> = chain.secrets().iter().map(|secret| secret.ring).collect();
        assert_eq!(rings, [Standard::WIRE_TAG, ConjugateInvariant::WIRE_TAG]);
        assert_eq!(chain.circuit(1).ring(), ConjugateInvariant::WIRE_TAG);
        assert_refusal(
            "the blocks of a circuit chain differ on a key, a constant or a secret they share",
            || CircuitChain::new(circuits(), vec![block(0, 0), block(1, 0)]),
        );
    }

    #[test]
    fn test_circuit_chain_block_with_coins() {
        let block = |secrets: &[usize]| CircuitChainBlock::new(0, Vec::new()).with_secrets(secrets.to_vec());
        let chain = |blocks: Vec<CircuitChainBlock>| CircuitChain::new(vec![encrypting(2, true)], blocks);

        // The second block reads the secret keys of the chain in the other order: its coins derive from the first
        // of the chain, the second anchor of its circuit.
        let coined: CircuitChain = chain(vec![
            block(&[0, 1]),
            block(&[1, 0]).with_coins(0, 7),
            block(&[0, 1]).with_coins(1, 8),
        ]);
        assert_eq!(coined.coined().collect::<Vec<usize>>(), [1, 2]);
        let encoding = coined.encoding();
        assert_eq!(&encoding[..8], b"VHECHAI4");
        for (i, word) in [1u64, 1, 8].into_iter().enumerate() {
            let at = encoding.len() - 24 + i * 8;
            assert_eq!(encoding[at..at + 8], word.to_le_bytes());
        }
        assert_eq!(coined.blocks()[0].coins, None);
        assert_eq!(coined.blocks()[1].coins, Some(CircuitCoins { secret: 0, sequence: 7 }));
        assert_eq!(
            [0, 1, 2].map(|block| coined.block_anchors(block)),
            [vec![0, 1], vec![1, 0], vec![0, 1]]
        );

        // That a block has coins, the secret key they derive from and its sequence number are part of the
        // statement.
        let chains: Vec<Vec<u8>> = [
            vec![block(&[0, 1])],
            vec![block(&[0, 1]).with_coins(0, 0)],
            vec![block(&[0, 1]).with_coins(0, 1)],
            vec![block(&[0, 1]).with_coins(1, 0)],
            vec![block(&[0, 1]).with_coins(1, 1)],
        ]
        .into_iter()
        .map(|blocks| chain(blocks).encoding())
        .collect();
        for (i, a) in chains.iter().enumerate() {
            assert!(chains[i + 1..].iter().all(|b| a != b));
        }

        assert_refusal(
            "the coins of a block of a circuit chain derive from a secret the block does not name",
            || CircuitChain::new(vec![encrypting(1, true)], vec![block(&[0]).with_coins(1, 0)]),
        );
        assert_refusal(
            "a block of a circuit chain has coins and neither a sampled value nor a mask",
            || CircuitChain::new(vec![encrypting(1, false)], vec![block(&[0]).with_coins(0, 0)]),
        );
        let rounding = || encrypting(1, false).with_masks(vec![CircuitMask { value: 0, k: 12 }]);
        let rounded: CircuitChain = CircuitChain::new(vec![rounding()], vec![block(&[0]).with_coins(0, 3)]);
        assert_eq!(rounded.blocks()[0].coins, Some(CircuitCoins { secret: 0, sequence: 3 }));

        // No wire starts or ends at a mask of a block with coins: its verifier holds what it draws again. The
        // second block takes the input of the first, which is the mask of the circuit.
        let masked = || encrypting(1, true).with_masks(vec![CircuitMask { value: 0, k: 12 }]);
        let wired = |coins: [bool; 2]| -> Vec<CircuitChainBlock> {
            let wire = CircuitWire {
                block: 0,
                from: 0,
                to: 0,
            };
            let coined = |place: usize, wires: Vec<CircuitWire>| match coins[place] {
                true => CircuitChainBlock::new(0, wires)
                    .with_secrets(vec![0])
                    .with_coins(0, place as u64),
                false => CircuitChainBlock::new(0, wires).with_secrets(vec![0]),
            };
            vec![coined(0, Vec::new()), coined(1, vec![wire])]
        };
        CircuitChain::new(vec![masked()], wired([false, false]));
        CircuitChain::new(vec![encrypting(1, true)], wired([true, true]));
        for coins in [[true, false], [false, true], [true, true]] {
            assert_refusal("a wire of a circuit chain joins a mask of a block with coins", || {
                CircuitChain::new(vec![masked()], wired(coins))
            });
        }
    }

    #[test]
    fn test_circuit_chain_reused_columns() {
        let c = Circuit::<Standard>::new(
            vec![
                CircuitValue {
                    layout: CircuitValueLayout {
                        n: 8,
                        base2k: 12,
                        size: 1
                    },
                    kind: CircuitValueKind::Public
                };
                5
            ],
            vec![
                CircuitOperand {
                    role: CircuitOperandRole::Key,
                    start: 0,
                    cols: 2,
                },
                CircuitOperand {
                    role: CircuitOperandRole::Input,
                    start: 2,
                    cols: 1,
                },
                CircuitOperand {
                    role: CircuitOperandRole::Key,
                    start: 3,
                    cols: 2,
                },
            ],
            vec![],
        );
        let block = |names| CircuitChainBlock::new(0, vec![]).with_keys(names);
        let chain = CircuitChain::new(vec![c], vec![block(vec![1, 0]), block(vec![0, 1])]);
        let mut count = 0;
        let slots = chain.binding_slots(|_, _| count += 1);
        assert_eq!(count, 6);
        assert_eq!(slots[0], [0, 1, 2, 3, 4].map(Some));
        assert_eq!(slots[1], [3, 4, 5, 0, 1].map(Some));
        assert_eq!(
            chain.feed_sources.aliases(1).collect::<Vec<_>>(),
            [(0, (0, 3)), (1, (0, 4)), (3, (0, 0)), (4, (0, 1))]
        );
        // The middle column is a local input between two repeated keys.
        assert_eq!(
            [0, 1, 2, 3, 4].map(|value| chain.feed_sources.resolve(1, value)),
            [(0, 3), (0, 4), (1, 2), (0, 0), (0, 1)]
        );
        for route in chain.column_routes(1) {
            let (block, value) = chain.feed_sources.resolve(1, route.value);
            assert_eq!(route.source, ColumnSource::Binding { block, value });
        }
        // Key 0 of the chain is the second of the first block.
        let first_use = |role, index| chain.first_use(role, index);
        assert_eq!(first_use(CircuitOperandRole::Key, 0), Some((0, 3)));
        assert_eq!(first_use(CircuitOperandRole::Key, 1), Some((0, 0)));
        assert_eq!(first_use(CircuitOperandRole::Key, 2), None);
        assert_eq!(first_use(CircuitOperandRole::Constant, 0), None);
        assert_eq!(first_use(CircuitOperandRole::Input, 0), None);
    }

    #[test]
    fn test_circuit_chain_new_mapped_wires() {
        let input = |n| {
            Circuit::<Standard>::new(
                vec![CircuitValue {
                    layout: CircuitValueLayout { n, base2k: 8, size: 1 },
                    kind: CircuitValueKind::Public,
                }],
                vec![CircuitOperand {
                    role: CircuitOperandRole::Input,
                    start: 0,
                    cols: 1,
                }],
                vec![],
            )
        };
        let circuits = vec![input(8), input(16)];
        let wire = |block| CircuitWire { block, from: 0, to: 0 };
        let route = |source| {
            vec![
                CircuitChainBlock::new(0, vec![]),
                CircuitChainBlock::new(0, vec![wire(0)]),
                CircuitChainBlock::new(1, vec![]).mapped(wire(source), ColumnMap::SwitchDegree),
                CircuitChainBlock::new(0, vec![]).mapped(wire(2), ColumnMap::SwitchDegree),
            ]
        };
        assert_refusal(
            "a wire of a circuit chain starts at the destination of an identity wire",
            || CircuitChain::new(circuits.clone(), route(1)),
        );
        // A degree switch joins two degrees, never one degree to itself.
        assert_refusal(
            "a wire of a circuit chain does not join two public values of one layout",
            || {
                let same = vec![
                    CircuitChainBlock::new(0, vec![]),
                    CircuitChainBlock::new(0, vec![]).mapped(wire(0), ColumnMap::SwitchDegree),
                ];
                CircuitChain::new(circuits.clone(), same)
            },
        );
        let chain = CircuitChain::new(circuits.clone(), route(0));
        // Only the identity aliases its source. Each degree switch owns its result.
        assert_eq!(chain.feed_sources.resolve(1, 0), (0, 0));
        assert_eq!(chain.feed_sources.resolve(2, 0), (2, 0));
        assert_eq!(chain.feed_sources.resolve(3, 0), (3, 0));
        let encoding = chain.encoding();
        assert_eq!(&encoding[..8], b"VHECHAI4");
        let mut records = &encoding[24..];
        for circuit in &circuits {
            let bytes = circuit.encoding();
            assert_eq!(records[..8], (bytes.len() as u64).to_le_bytes());
            assert_eq!(&records[8..8 + bytes.len()], bytes);
            records = &records[8 + bytes.len()..];
        }
        assert_eq!(chain.live(1), [(0, 0)]);
        assert_eq!(chain.live(2), [(2, 0)]);
    }

    #[test]
    fn test_circuit_chain_new_wire_refusals() {
        let before = "a wire of a circuit chain does not come from a block before its own";
        let written = "a wire of a circuit chain ends at a value its block already has";
        let layout = "a wire of a circuit chain does not join two public values of one layout";
        let refused = |message, size, blocks| assert_refusal(message, || CircuitChain::new(vec![circuit(size)], blocks));
        refused("a circuit chain has no block", 1, vec![]);
        refused(
            "a block of a circuit chain names a circuit the chain does not have",
            1,
            vec![CircuitChainBlock::new(1, Vec::new())],
        );
        refused(before, 1, vec![block(&[(0, 2, 0)])]);
        refused(before, 1, vec![block(&[]), block(&[(1, 2, 0)])]);
        refused(before, 1, vec![block(&[(1, 2, 0)]), block(&[])]);
        refused(before, 1, vec![block(&[]), block(&[(2, 2, 0)])]);
        refused(written, 1, vec![block(&[]), block(&[(0, 2, 2)])]);
        refused(layout, 1, vec![block(&[]), block(&[(0, 1, 1)])]);
        refused(layout, 2, vec![block(&[]), block(&[(0, 1, 0)])]);
        refused(written, 1, vec![block(&[]), block(&[(0, 2, 0), (0, 0, 0)])]);
        refused(layout, 1, vec![block(&[]), block(&[(0, 3, 0)])]);
        refused(layout, 2, vec![block(&[]), block(&[(0, 2, 0)])]);
        let relayed = vec![block(&[]), block(&[(0, 2, 0)]), block(&[(1, 0, 0)])];
        refused(
            "a wire of a circuit chain starts at the destination of an identity wire",
            1,
            relayed,
        );
        let direct = vec![block(&[]), block(&[(0, 2, 0)]), block(&[(0, 2, 0)])];
        CircuitChain::new(vec![circuit(1)], direct);
    }

    #[test]
    fn test_circuit_chain_block_index_refusals() {
        let chain = CircuitChain::new(vec![circuit(1)], vec![block(&[])]);
        let missing = "a circuit chain has no such block";
        assert_refusal(missing, || chain.circuit(1));
        assert_refusal(missing, || chain.column_routes(1));
        assert_refusal(missing, || chain.block_anchors(1));
        assert_refusal(missing, || chain.live(1));
        assert_refusal(missing, || chain.shared_columns(1));
        assert_refusal(missing, || chain.wired_in(1));
        assert_refusal(missing, || chain.last_taken(1));
    }
}
