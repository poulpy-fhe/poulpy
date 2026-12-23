//! What a traced run knows: the symbolic content of every limb it wrote, the values it met and the nodes it stated.
//!
//! A limb of a vector holds an integer polynomial. Its symbolic content is a sum of monomials, each an integer times
//! a power of `X` times one limb of a value, or the product of two. A value is a column of limbs the circuit names:
//! one the caller declared, one a source kernel wrote, or the output of a node. A normalization turns the content
//! of the limbs it reads into the terms of a node and makes its output a value.

use std::{
    collections::BTreeMap,
    iter, mem,
    sync::atomic::{AtomicUsize, Ordering},
    thread::ThreadId,
};

use poulpy_hal::{
    layouts::{EncodedRole, Ring},
    prng::PRNGId,
    sampling::Distribution,
};
use poulpy_vhe::{
    capture::{ColumnEvent, ColumnMap, ReplayEvent, ReplayPlan, RoundingShape},
    layouts::{
        CircuitFactor, CircuitMask, CircuitNode, CircuitOperand, CircuitOperandRole, CircuitOutput, CircuitTerm, CircuitValue,
        CircuitValueKind, CircuitValueLayout,
    },
};

use crate::Output;
#[cfg(feature = "enable-bin-fhe")]
use crate::tfhe::Rotations;
#[cfg(feature = "enable-bin-fhe")]
use poulpy_hal::layouts::Standard;
#[cfg(feature = "enable-ckks")]
use std::collections::HashMap;

/// The symbolic content of a limb, as the first word of the limb holds it: the run that wrote it and its index
/// among the contents of that run. `0` is the zero polynomial, in every run.
pub(crate) type Handle = usize;

/// A positive handle carries a tag above every canonical digit (radix at most 62 bits).
/// The remaining bits hold the same 23-bit run number and its local index.
const HANDLE_TAG: usize = 1 << 62;
pub(crate) const INDEX_BITS: u32 = 39;

/// CGGI reserves one tag bit for its public monomial table.
const TAG_BITS: u32 = INDEX_BITS - cfg!(feature = "enable-bin-fhe") as u32;

/// The five bits under the tag hold the base two logarithm of the degree of the content.
const CONTENT_BITS: u32 = TAG_BITS - 5;

/// The least degree of a ring the content of `handle` is a polynomial of: 1 for a constant.
pub(crate) fn degree(handle: Handle) -> usize {
    1 << (handle >> CONTENT_BITS & 31)
}

/// Whether `word` carries a symbolic run tag.
pub(crate) fn is_handle(word: i64) -> bool {
    // Run zero is never issued.
    word >= (HANDLE_TAG | (1 << INDEX_BITS)) as i64
}

/// The runs traced so far in this process, so that no two share a handle.
static RUNS: AtomicUsize = AtomicUsize::new(1);

/// A selected coefficient is a scalar, fixed by subsequent automorphisms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LimbMap {
    Galois(i64),
    #[cfg(feature = "enable-bin-fhe")]
    Coefficient(usize),
    #[cfg(feature = "enable-bin-fhe")]
    SelectedRotation(usize, usize),
}

/// Limb `limb` of value `value`, read through `map`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Limb {
    pub value: usize,
    pub limb: usize,
    map: LimbMap,
}

/// A monomial exponent as a fraction of the cyclotomic order, in units of 2^-64.
/// Substitution into a larger power-of-two degree preserves this fraction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Rotation(u64);

impl Rotation {
    fn new(power: i64, n: usize) -> Self {
        Self((power as u64) << (63 - n.trailing_zeros()))
    }

    fn exponent(self, n: usize) -> i64 {
        (self.0 >> (63 - n.trailing_zeros())) as i64
    }

    /// The base two logarithm of the least degree the power is an integer at.
    fn log_degree(self) -> u32 {
        63u32.saturating_sub(self.0.trailing_zeros())
    }
}

/// `coeff * X^rotate` times a limb, or times the product of two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Mono {
    pub coeff: i64,
    rotate: Rotation,
    pub a: Limb,
    pub b: Option<Limb>,
}

/// Who holds the columns of an operand the caller declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holder {
    /// The verifier holds them.
    Public,
    /// The verifier holds an anchor to them.
    Anchored,
    /// The prover hides them: each canonical at precision `k`, within `bound` when it has one.
    Private { k: usize, bound: Option<u64> },
}

/// Who holds the columns encoded inside a call of [`with_constants`](crate::Tracing::with_constants), and the last
/// operand they made, which the next column can join.
#[derive(Clone, Copy)]
pub(crate) struct ConstantScope {
    pub(crate) owner: ThreadId,
    pub(crate) holder: Holder,
    pub(crate) last: Option<usize>,
}

/// Where a value comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin {
    /// Column `col` of operand `operand` of the run.
    Operand { operand: usize, col: usize },
    /// A uniform column a source kernel wrote at precision `k`.
    Uniform { k: usize },
    /// Noise a source kernel drew.
    Sampled { prng: PRNGId, eta: usize, k: usize },
    /// The output of a node.
    Node,
}

struct Value {
    block: BlockId,
    layout: CircuitValueLayout,
    origin: Origin,
}

pub(crate) struct Operand {
    mapped: bool,
    role: CircuitOperandRole,
    holder: Holder,
    /// The values of its columns, in order.
    values: Vec<usize>,
    /// Whether a map wrote it from a column with coefficients in `{-1, 0, 1}` and kept them there.
    image: bool,
    /// The distribution of a secret, when the run knows it.
    pub(crate) dist: Option<Distribution>,
}

/// A ring at one level of the map dependency graph.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) struct BlockId {
    pub(crate) level: usize,
    pub(crate) ring: u8,
}

pub(crate) struct RunGraph {
    pub(crate) values: Vec<CircuitValue>,
    pub(crate) operands: Vec<CircuitOperand>,
    pub(crate) nodes: Vec<CircuitNode>,
    pub(crate) assertion_degrees: BTreeMap<usize, usize>,
    pub(crate) blocks: Vec<BlockId>,
    pub(crate) maps: Vec<(usize, usize, ColumnMap)>,
    pub(crate) events: Vec<BlockId>,
    pub(crate) available: Vec<Option<usize>>,
    pub(crate) replay: ReplayPlan,
    pub(crate) constants: Vec<(usize, Option<Vec<i64>>)>,
    /// The uniform columns the run wrote, in the order it wrote them, with their precision.
    pub(crate) masks: Vec<CircuitMask>,
    /// The distribution of each secret, in the order of the operands, `None` for one the run does not know.
    pub(crate) secrets: Vec<Option<Distribution>>,
}

/// The symbolic state of a traced run.
#[derive(Default)]
pub(crate) struct State {
    /// The tagged number of this run in the process.
    run: usize,
    /// The content of every handle of the run. The first is the zero polynomial.
    contents: Vec<Vec<Mono>>,
    values: Vec<Value>,
    /// The nodes, over the values of the run.
    nodes: Vec<CircuitNode>,
    assertion_degrees: BTreeMap<usize, usize>,
    pub(crate) operands: Vec<Operand>,
    /// The digits of the constants the run encoded, limb after limb, `None` for a column that held symbols.
    constants: Vec<(usize, Option<Vec<i64>>)>,
    pub(crate) scope: Option<ConstantScope>,
    /// The values the verifier pads with zeros, with the coefficients before the padding.
    pub(crate) padded: Vec<(usize, usize)>,
    // The first arithmetic use supplies a signed radix for a draw, at least two bits even for a one-bit gadget read.
    pending_scalars: Vec<usize>,
    #[cfg(feature = "enable-ckks")]
    pub(crate) shaping: HashMap<(u8, usize, Vec<i64>), usize>,
    /// Per normalization of a sum on wide words, in order: the place among the nodes with a product of the node
    /// it states, `None` when it states none or one without a product.
    replay: ReplayPlan,
    event_blocks: Vec<BlockId>,
    available: Vec<Option<usize>>,
    levels: [usize; 2],
    maps: Vec<(usize, usize, ColumnMap)>,
    #[cfg(feature = "enable-bin-fhe")]
    pub(crate) rotations: Option<Rotations>,
    #[cfg(feature = "enable-bin-fhe")]
    pub(crate) switching: bool,
    #[cfg(feature = "enable-bin-fhe")]
    pub(crate) route: Option<Vec<i64>>,
    /// The nodes with a product so far.
    products: usize,
    /// Whether the next rounding of a sum on wide words is the one of `vec_znx_idft_normalize`, which a capturing
    /// run reports with its own carry query.
    pub(crate) idft: bool,
    /// The secret key columns read at another radix width than their own: the column, that radix width, and the
    /// value that is the column there, one per block that reads it.
    rereads: Vec<(usize, usize, usize)>,
}

impl State {
    pub(crate) fn new() -> Self {
        let run = RUNS.fetch_add(1, Ordering::Relaxed);
        let tag = HANDLE_TAG >> INDEX_BITS;
        assert!(run < tag, "exhausted symbolic run numbers");
        Self {
            run: tag | run,
            contents: vec![Vec::new()],
            ..Self::default()
        }
    }

    /// Bind the host switch to the exact limbs in the two LWE views. A key switch
    /// leaves handles to full GLWE columns even when the LWE kept only their prefixes.
    #[cfg(feature = "enable-bin-fhe")]
    pub(crate) fn switch(
        &mut self,
        n: usize,
        modulus: usize,
        dim: usize,
        radix: usize,
        sign: i64,
        columns: [Vec<Handle>; 2],
    ) -> Option<[usize; 2]> {
        let k = modulus.ilog2() as usize;
        let extended = modulus > 2 * n;
        let size = columns[0].len();
        assert!(
            columns
                .iter()
                .all(|limbs| limbs.len() == size && limbs.iter().any(|&h| h != 0)),
            "switch requires declared LWE columns"
        );
        let precision = size.checked_mul(radix).expect("switch precision overflow");
        let digit = CircuitValueLayout { n, base2k: k, size: 1 };
        let unit = (precision > k || extended).then(|| {
            let layout = CircuitValueLayout { base2k: radix, ..digit };
            // The all-ones switch unit is a public integer polynomial at radix one.
            self.encoded::<Standard>(EncodedRole::Constant, layout, radix > 1, || Some(vec![1; n]))
        });
        let mut digits = [0; 2];
        for (col, id) in digits.iter_mut().enumerate() {
            let limbs = &columns[col];
            let count = if col == 0 { 1 } else { dim };
            let mut terms = if let Some((source, rotation)) = self.rotated_column(limbs) {
                let layout = self.values[source].layout;
                assert!((layout.n, layout.base2k) == (n, radix), "switch source layout mismatch");
                Self::prefix(source, rotation, n, count)
            } else {
                let terms = self.terms(limbs, radix, 0, n);
                assert!(
                    count == n || terms.iter().all(|t| t.rotate == 0 && t.factors[0].coeff.is_some()),
                    "unsupported switch source window"
                );
                terms
            };
            assert!(
                terms.iter().all(|t| t.factors.len() == 1),
                "switch requires normalized LWE columns"
            );
            for term in &mut terms {
                term.coeff = term.coeff.checked_mul(sign).expect("switch sign overflow");
            }
            // Shift a verifier-supplied unit by half a quantum of the full
            // input grid after signing. No adjacent point can cross a tie.
            if let Some(unit) = unit.filter(|_| precision > k) {
                terms.push(CircuitTerm {
                    coeff: 1,
                    shift: -i64::try_from(precision - radix + 1).unwrap_or_else(|_| panic!("switch shift overflow")),
                    rotate: 0,
                    factors: vec![CircuitFactor::new(unit)],
                });
            }
            if extended {
                // Equality modulo 2^k fixes both the polynomial index and the signed
                // shift. In particular it justifies skipping a zero rotation.
                let route = self.route.as_ref().expect("extended rotation requires public routing");
                for (i, &power) in route[col..col + count].iter().enumerate() {
                    if power != 0 {
                        terms.push(CircuitTerm {
                            coeff: -power,
                            shift: radix as i64 - k as i64,
                            rotate: i as i64,
                            factors: vec![CircuitFactor::new(unit.unwrap()).coeff(0)],
                        });
                    }
                }
                self.nodes.push(CircuitNode {
                    terms,
                    k,
                    out: CircuitOutput::Zero,
                });
                continue;
            }
            let v = self.value(Standard::WIRE_TAG, digit, Origin::Node);
            self.nodes.push(CircuitNode {
                terms,
                k,
                out: CircuitOutput::Value(v),
            });
            self.report::<Standard>(ColumnEvent::Limbs { base2k: k }, digit, Some(v), None);

            *id = v;
        }
        (!extended).then_some(digits)
    }

    /// The content of `handle`.
    ///
    /// # Panics
    ///
    /// If the run did not write it.
    fn content(&self, handle: Handle) -> &[Mono] {
        if handle == 0 {
            return &[];
        }
        let index: usize = handle & ((1 << INDEX_BITS) - 1) & !(31 << CONTENT_BITS);
        assert!(
            handle >> INDEX_BITS == self.run && index < self.contents.len(),
            "a traced run reads a limb it did not write: declare operands after the run begins"
        );
        &self.contents[index]
    }

    /// The handle of `content`, like monomials merged and those of coefficient zero dropped.
    fn intern(&mut self, content: Vec<Mono>) -> Handle {
        let mut merged: Vec<Mono> = Vec::with_capacity(content.len());
        for mono in content {
            match merged
                .iter_mut()
                .find(|other| (other.rotate, other.a, other.b) == (mono.rotate, mono.a, mono.b))
            {
                Some(other) => {
                    other.coeff = other
                        .coeff
                        .checked_add(mono.coeff)
                        .expect("a symbolic coefficient overflows a word")
                }
                None => merged.push(mono),
            }
        }
        merged.retain(|mono| mono.coeff != 0);
        if merged.is_empty() {
            return 0;
        }
        assert!(
            self.contents.len() < 1 << CONTENT_BITS,
            "a traced run has more contents than a handle indexes"
        );
        let log_degree: u32 = merged.iter().map(|mono| self.log_degree(mono)).max().unwrap_or(0);
        self.contents.push(merged);
        self.run << INDEX_BITS | (log_degree as usize) << CONTENT_BITS | (self.contents.len() - 1)
    }

    /// The base two logarithm of the least degree of a ring `mono` is a polynomial of.
    fn log_degree(&self, mono: &Mono) -> u32 {
        let read = |limb: &Limb| match limb.map {
            LimbMap::Galois(_) => self.values[limb.value].layout.n.trailing_zeros(),
            #[cfg(feature = "enable-bin-fhe")]
            LimbMap::Coefficient(_) => 0,
            #[cfg(feature = "enable-bin-fhe")]
            LimbMap::SelectedRotation(digit, _) => {
                let n = |value: usize| self.values[value].layout.n.trailing_zeros();
                n(limb.value).max(n(digit))
            }
        };
        let factors = iter::once(&mono.a).chain(&mono.b);
        factors.map(read).fold(mono.rotate.log_degree(), u32::max)
    }

    /// Whether `handle` reads whole zero-padded columns of at most `n` coefficients.
    pub(crate) fn is_padded(&self, handle: Handle, n: usize) -> bool {
        let padded = |limb: &Limb| {
            let mut columns = self.padded.iter();
            limb.map == LimbMap::Galois(1) && columns.any(|&(value, count)| value == limb.value && count <= n)
        };
        let whole = |mono: &Mono| mono.rotate == Rotation::default() && mono.b.is_none() && padded(&mono.a);
        self.content(handle).iter().all(whole)
    }

    /// Limb `limb` of value `value`.
    pub(crate) fn leaf(&mut self, value: usize, limb: usize) -> Handle {
        self.intern(vec![Mono {
            coeff: 1,
            rotate: Rotation::default(),
            a: Limb {
                value,
                limb,
                map: LimbMap::Galois(1),
            },
            b: None,
        }])
    }

    /// `a + sign * b`.
    pub(crate) fn add(&mut self, a: Handle, b: Handle, sign: i64) -> Handle {
        if b == 0 {
            return a;
        }
        if a == 0 && sign == 1 {
            return b;
        }
        let scaled = self.content(b).iter().map(|mono| Mono {
            coeff: sign.checked_mul(mono.coeff).expect("a symbolic coefficient overflows a word"),
            ..*mono
        });
        let content: Vec<Mono> = self.content(a).iter().copied().chain(scaled).collect();
        self.intern(content)
    }

    /// `-a`.
    pub(crate) fn neg(&mut self, a: Handle) -> Handle {
        self.add(0, a, -1)
    }

    /// `X^p * a`.
    pub(crate) fn rotate(&mut self, a: Handle, p: i64, n: usize) -> Handle {
        let content: Vec<Mono> = self
            .content(a)
            .iter()
            .map(|mono| Mono {
                rotate: Rotation(mono.rotate.0.wrapping_add(Rotation::new(p, n).0)),
                ..*mono
            })
            .collect();
        self.intern(content)
    }

    /// Apply a rotation to each summand, distributing it onto one factor
    /// even when the summand is already a product of two limbs.
    #[cfg(feature = "enable-bin-fhe")]
    pub(crate) fn rotate_by(&mut self, a: Handle, v: usize, i: usize) -> Handle {
        let mut terms = self.content(a).to_vec();
        for mono in &mut terms {
            // The first product may already read the rotated lookup table.
            let target = if mono.a.map == LimbMap::Galois(1) {
                &mut mono.a
            } else {
                mono.b.as_mut().expect("a free factor for the selected shift")
            };
            assert!(target.map == LimbMap::Galois(1));
            target.map = LimbMap::SelectedRotation(v, i);
        }
        self.intern(terms)
    }

    /// `tau_galois(a)`.
    pub(crate) fn automorphism<Rg: Ring>(&mut self, a: Handle, galois: i64) -> Handle {
        let through = |limb: Limb| Limb {
            map: match limb.map {
                LimbMap::Galois(g) => LimbMap::Galois(
                    (g as i128 * galois as i128)
                        .rem_euclid(Rg::CYCLOTOMIC_ORDER_FACTOR as i128 * self.values[limb.value].layout.n as i128)
                        as i64,
                ),
                #[cfg(feature = "enable-bin-fhe")]
                scalar @ LimbMap::Coefficient(_) => scalar,
                #[cfg(feature = "enable-bin-fhe")]
                LimbMap::SelectedRotation(..) => panic!("normalize a selected rotation before an automorphism"),
            },
            ..limb
        };
        let content: Vec<Mono> = self
            .content(a)
            .iter()
            .map(|mono| Mono {
                coeff: mono.coeff,
                rotate: Rotation(mono.rotate.0.wrapping_mul(galois as u64)),
                a: through(mono.a),
                b: mono.b.map(through),
            })
            .collect();
        self.intern(content)
    }

    /// `a * b`, the limbs of `a` first.
    ///
    /// # Panics
    ///
    /// If a monomial of `a` or of `b` is a product already: a node has terms of at most two factors.
    pub(crate) fn mul(&mut self, a: Handle, b: Handle) -> Handle {
        self.sum_products([(a, b)])
    }

    /// Accumulates a dot product without retaining handles for its partial sums.
    pub(crate) fn sum_products(&mut self, pairs: impl IntoIterator<Item = (Handle, Handle)>) -> Handle {
        let mut content = Vec::new();
        for (a, b) in pairs {
            for left in self.content(a) {
                for right in self.content(b) {
                    assert!(
                        left.b.is_none() && right.b.is_none(),
                        "the run multiplies a product: a node has terms of at most two factors"
                    );
                    content.push(Mono {
                        coeff: left
                            .coeff
                            .checked_mul(right.coeff)
                            .expect("a symbolic coefficient overflows a word"),
                        rotate: Rotation(left.rotate.0.wrapping_add(right.rotate.0)),
                        a: left.a,
                        b: Some(right.a),
                    });
                }
            }
        }
        self.intern(content)
    }

    fn value(&mut self, ring: u8, layout: CircuitValueLayout, origin: Origin) -> usize {
        self.values.push(Value {
            layout,
            origin,
            block: BlockId {
                ring,
                level: self.levels[ring as usize],
            },
        });
        self.values.len() - 1
    }

    /// Declares an operand of `cols` columns of layout `layout`, and gives the values of its columns.
    pub(crate) fn operand<Rg: Ring>(
        &mut self,
        role: CircuitOperandRole,
        holder: Holder,
        layout: CircuitValueLayout,
        cols: usize,
    ) -> Vec<usize> {
        assert!(
            role != CircuitOperandRole::Output && role != CircuitOperandRole::Noise,
            "an output is declared when the run ends, and noise by the kernel that draws it"
        );
        let operand: usize = self.operands.len();
        let values: Vec<usize> = (0..cols)
            .map(|col| self.value(Rg::WIRE_TAG, layout, Origin::Operand { operand, col }))
            .collect();
        self.operands.push(Operand {
            mapped: false,
            role,
            holder,
            values: values.clone(),
            image: false,
            dist: None,
        });
        values
    }

    /// Declares a column of layout `layout` the run encoded, and gives its value. Inside a scope of constants it is one,
    /// whatever its role, and joins the operand before it when that is a constant of the scope of the same layout and
    /// block. Outside, a constant or a plaintext the verifier holds, an operand of its own.
    ///
    /// `words` gives the digits of a constant, limb after limb, `None` for a column that held symbols.
    /// An internal integer polynomial outside the signed radix sets `can_anchor` to false and stays public.
    pub(crate) fn encoded<Rg: Ring>(
        &mut self,
        role: EncodedRole,
        layout: CircuitValueLayout,
        can_anchor: bool,
        words: impl FnOnce() -> Option<Vec<i64>>,
    ) -> usize {
        let constant: bool = role == EncodedRole::Constant || self.scope.is_some();
        let operand_role = match constant {
            true => CircuitOperandRole::Constant,
            false => CircuitOperandRole::Plaintext,
        };
        let block = BlockId {
            ring: Rg::WIRE_TAG,
            level: self.levels[Rg::WIRE_TAG as usize],
        };
        let holder = self.scope.filter(|_| can_anchor).map_or(Holder::Public, |scope| scope.holder);
        let last = self.scope.and_then(|scope| scope.last).filter(|&operand| {
            let first = &self.values[self.operands[operand].values[0]];
            operand + 1 == self.operands.len()
                && self.operands[operand].holder == holder
                && (first.layout, first.block) == (layout, block)
        });
        let value: usize = match last {
            Some(operand) => {
                let col: usize = self.operands[operand].values.len();
                let value: usize = self.value(Rg::WIRE_TAG, layout, Origin::Operand { operand, col });
                self.operands[operand].values.push(value);
                value
            }
            None => {
                let value: usize = self.operand::<Rg>(operand_role, holder, layout, 1)[0];
                if let Some(scope) = &mut self.scope {
                    scope.last = Some(self.operands.len() - 1);
                }
                value
            }
        };
        if constant {
            self.constants.push((value, words()));
        }
        let kind = ColumnEvent::Encoded {
            role,
            base2k: layout.base2k,
        };
        self.report::<Rg>(kind, layout, Some(value), None);
        value
    }

    pub(crate) fn ternary<Rg: Ring>(&mut self, n: usize) -> Handle {
        let layout = CircuitValueLayout { n, base2k: 2, size: 1 };
        let v = self.operand::<Rg>(
            CircuitOperandRole::Plaintext,
            Holder::Private { k: 2, bound: Some(1) },
            layout,
            1,
        )[0];
        self.pending_scalars.push(v);
        self.report::<Rg>(ColumnEvent::Ternary, layout, Some(v), None);
        self.leaf(v, 0)
    }

    /// Column `col` of a secret the run draws from `dist`, which the prover commits to after the run. The columns of one
    /// secret, drawn in a row, are one operand.
    pub(crate) fn secret<Rg: Ring>(&mut self, n: usize, col: usize, dist: Distribution) -> Handle {
        assert!(
            n.is_power_of_two(),
            "the tracer states a sampled secret of a power-of-two degree"
        );
        let layout = CircuitValueLayout { n, base2k: 2, size: 1 };
        let block = BlockId {
            ring: Rg::WIRE_TAG,
            level: self.levels[Rg::WIRE_TAG as usize],
        };
        let drawn = self.operands.last().filter(|operand| {
            let first = operand.values[0];
            (operand.dist, operand.values.len()) == (Some(dist), col)
                && self.pending_scalars.contains(&first)
                && (self.values[first].layout, self.values[first].block) == (layout, block)
        });
        let v = if drawn.is_some() {
            let operand = self.operands.len() - 1;
            let v = self.value(Rg::WIRE_TAG, layout, Origin::Operand { operand, col });
            self.operands[operand].values.push(v);
            v
        } else {
            let v = self.operand::<Rg>(CircuitOperandRole::Secret, Holder::Anchored, layout, 1)[0];
            self.operands.last_mut().unwrap().dist = Some(dist);
            v
        };
        self.pending_scalars.push(v);
        self.report::<Rg>(ColumnEvent::Secret(dist), layout, Some(v), None);
        self.leaf(v, 0)
    }

    /// A uniform column of layout `layout` a source kernel wrote at precision `k`.
    pub(crate) fn uniform<Rg: Ring>(&mut self, layout: CircuitValueLayout, k: usize) -> usize {
        let v = self.value(Rg::WIRE_TAG, layout, Origin::Uniform { k });
        self.report::<Rg>(
            ColumnEvent::Uniform {
                base2k: layout.base2k,
                k,
            },
            layout,
            Some(v),
            None,
        );
        v
    }

    /// Noise of layout `layout` drawn from the centered binomial of `eta` at precision `k` under `prng`.
    pub(crate) fn sampled<Rg: Ring>(&mut self, layout: CircuitValueLayout, prng: PRNGId, eta: usize, k: usize) -> usize {
        self.report::<Rg>(
            ColumnEvent::Sample {
                base2k: layout.base2k,
                k,
                eta,
            },
            layout,
            None,
            None,
        );
        let value = self.value(Rg::WIRE_TAG, layout, Origin::Sampled { prng, eta, k });
        *self.available.last_mut().unwrap() = Some(value);
        value
    }

    /// The factor that reads the limbs `start..start + size` of value `value` through `map`.
    fn factor(&self, value: usize, map: LimbMap, start: usize, size: usize) -> CircuitFactor {
        let factor = match map {
            LimbMap::Galois(g) => CircuitFactor::new(value).galois(g),
            #[cfg(feature = "enable-bin-fhe")]
            LimbMap::Coefficient(i) => CircuitFactor::new(value).coeff(i),
            #[cfg(feature = "enable-bin-fhe")]
            LimbMap::SelectedRotation(v, i) => CircuitFactor {
                rotate_by: Some((v, i)),
                ..CircuitFactor::new(value)
            },
        };
        match (start, size) == (0, self.values[value].layout.size) {
            true => factor,
            false => factor.limbs(start, size),
        }
    }

    /// The terms that state the column of limbs `limbs`, limb `j` weighing `2^(-base2k * (j + 1))`, times
    /// `2^offset`.
    ///
    /// A value of one limb that a limb of the column holds alone may be of another radix width, as a scalar a
    /// kernel reads at a radix width of its own: the limb weighs what the column gives it, which is the value
    /// times a power of two, and the term reads the value whole.
    ///
    /// # Panics
    ///
    /// If the limbs read a value of another radix width than `base2k` that has several limbs, or in a product:
    /// [`normalize`](Self::normalize) reads the secret key columns of a product at `base2k` before.
    fn terms(&mut self, limbs: &[Handle], base2k: usize, offset: i64, n: usize) -> Vec<CircuitTerm> {
        let reads = |v: &usize| {
            let mut read = limbs.iter().flat_map(|&h| self.content(h));
            read.any(|m| m.a.value == *v || m.b.is_some_and(|b| b.value == *v))
        };
        let read: Vec<usize> = self.pending_scalars.iter().copied().filter(reads).collect();
        for v in read {
            assert!(base2k >= 2, "a sampled scalar requires a signed radix");
            let Origin::Operand { operand, .. } = self.values[v].origin else {
                unreachable!()
            };
            // An anchor to a secret is to columns of one radix.
            let Operand { values, holder, .. } = &mut self.operands[operand];
            for &v in &*values {
                self.values[v].layout.base2k = base2k;
            }
            self.pending_scalars.retain(|v| !values.contains(v));
            if let Holder::Private { k, .. } = holder {
                *k = base2k;
            }
        }
        // Monomials of one factor, by what they read and by the limbs between the one read and the one written,
        // each with the limbs written.
        type Single = (i64, i64, usize, LimbMap, i64);
        // Monomials of two factors, by what they read, each with the limb written and the two limbs read.
        type Double = (i64, i64, usize, LimbMap, usize, LimbMap);
        type Products = Vec<(usize, usize, usize)>;
        let mut singles: Vec<(Single, Vec<usize>)> = Vec::new();
        let mut doubles: Vec<(Double, Products)> = Vec::new();
        // The values of one limb read at another radix width than their own, a term each.
        let mut scaled: Vec<CircuitTerm> = Vec::new();
        for (j, &handle) in limbs.iter().enumerate() {
            for mono in self.content(handle) {
                let read = |limb: &Limb| {
                    assert!(
                        self.values[limb.value].layout.base2k == base2k,
                        "a normalization reads a value of another radix width than the one it is told"
                    );
                };
                let own: CircuitValueLayout = self.values[mono.a.value].layout;
                match mono.b {
                    None if own.base2k != base2k => {
                        assert!(
                            own.size == 1,
                            "a normalization reads a value of several limbs at another radix width than its own"
                        );
                        // The limb weighs `2^(-base2k * (j + 1))` in the column and `2^-own.base2k` in its value.
                        scaled.push(CircuitTerm {
                            coeff: mono.coeff,
                            shift: own.base2k as i64 - (base2k * (j + 1)) as i64 + offset,
                            rotate: mono.rotate.exponent(n),
                            factors: vec![self.factor(mono.a.value, mono.a.map, 0, 1)],
                        });
                    }
                    None => {
                        read(&mono.a);
                        let key: Single = (
                            mono.coeff,
                            mono.rotate.exponent(n),
                            mono.a.value,
                            mono.a.map,
                            mono.a.limb as i64 - j as i64,
                        );
                        match singles.iter_mut().find(|(other, _)| *other == key) {
                            Some((_, written)) => written.push(j),
                            None => singles.push((key, vec![j])),
                        }
                    }
                    Some(b) => {
                        read(&mono.a);
                        read(&b);
                        let key: Double = (mono.coeff, mono.rotate.exponent(n), mono.a.value, mono.a.map, b.value, b.map);
                        match doubles.iter_mut().find(|(other, _)| *other == key) {
                            Some((_, pairs)) => pairs.push((j, mono.a.limb, b.limb)),
                            None => doubles.push((key, vec![(j, mono.a.limb, b.limb)])),
                        }
                    }
                }
            }
        }

        let shift = |limbs: i64| limbs * base2k as i64 + offset;
        let mut terms: Vec<CircuitTerm> = Vec::new();
        for ((coeff, rotate, value, map, gap), written) in singles {
            // A run of consecutive limbs written reads a window, its first limb landing on the first of the run.
            for run in runs(&written) {
                terms.push(CircuitTerm {
                    coeff,
                    shift: shift(-(run.0 as i64)),
                    rotate,
                    factors: vec![self.factor(value, map, (run.0 as i64 + gap) as usize, run.1)],
                });
            }
        }
        for ((coeff, rotate, a, a_map, b, b_map), pairs) in doubles {
            for (a_start, a_size, b_start, b_size, limbs) in rectangles(&pairs, offset.div_euclid(base2k as i64)) {
                terms.push(CircuitTerm {
                    coeff,
                    shift: shift(limbs),
                    rotate,
                    factors: vec![self.factor(a, a_map, a_start, a_size), self.factor(b, b_map, b_start, b_size)],
                });
            }
        }
        terms.extend(scaled);
        terms
    }

    pub(crate) fn report<Rg: Ring>(
        &mut self,
        kind: ColumnEvent,
        layout: CircuitValueLayout,
        value: Option<usize>,
        product: Option<usize>,
    ) {
        self.available.push(value);
        self.event_blocks.push(BlockId {
            ring: Rg::WIRE_TAG,
            level: self.levels[Rg::WIRE_TAG as usize],
        });
        self.replay.events.push(ReplayEvent {
            kind,
            ring: Rg::WIRE_TAG,
            n: layout.n,
            size: layout.size,
            value,
            product,
        });
    }

    /// The exact integer columns produced by a limbwise expression.
    pub(crate) fn exact_limbs<Rg: Ring>(&mut self, layout: CircuitValueLayout, limbs: &[Handle]) -> usize {
        let terms = self.terms(limbs, layout.base2k, 0, layout.n);
        let value = self.value(Rg::WIRE_TAG, layout, Origin::Node);
        self.nodes.push(CircuitNode {
            terms,
            k: 0,
            out: CircuitOutput::Limbs(value),
        });
        value
    }

    /// Requires a column at the supplied precision to be zero modulo one.
    #[cfg(feature = "enable-ckks")]
    pub(crate) fn assert_integer(&mut self, layout: CircuitValueLayout, limbs: &[Handle]) {
        let terms = self.terms(limbs, layout.base2k, 0, layout.n);
        if !terms.is_empty() {
            if terms
                .iter()
                .flat_map(|t| &t.factors)
                .all(|f| self.values[f.value].layout.n < layout.n)
            {
                self.assertion_degrees.insert(self.nodes.len(), layout.n);
            }
            let node = CircuitNode {
                terms,
                k: layout.size * layout.base2k,
                out: CircuitOutput::Zero,
            };
            assert!(!node.has_product(), "an integer assertion has no wide rounding witness");
            self.nodes.push(node);
        }
    }

    /// Whether the statement bounds the coefficients of value `value` by one: a column of a secret key, a scalar the run
    /// samples, or the image of one by a map that keeps the bound.
    fn is_ternary(&self, value: usize) -> bool {
        let Origin::Operand { operand, .. } = self.values[value].origin else {
            return false;
        };
        let Operand { role, holder, image, .. } = self.operands[operand];
        let CircuitValueLayout { base2k, size, .. } = self.values[value].layout;
        let scalar = size == 1
            && holder
                == Holder::Private {
                    k: base2k,
                    bound: Some(1),
                };
        role == CircuitOperandRole::Secret || image || scalar
    }

    /// `limb`, or, when its value is of another radix width than `base2k`, the limb of the value that is it there:
    /// `canon` of it on one limb at `base2k`, which a node states the first time a block reads it. The value
    /// [has its coefficients](Self::is_ternary) in `{-1, 0, 1}`: it has the same limb at any radix width of two bits or
    /// more.
    ///
    /// # Panics
    ///
    /// If the value is of another radix width and may have other coefficients, or if `base2k` is 1.
    fn at_radix(&mut self, limb: Limb, base2k: usize) -> Limb {
        let own: CircuitValueLayout = self.values[limb.value].layout;
        if own.base2k == base2k {
            return limb;
        }
        assert!(
            self.is_ternary(limb.value),
            "a product reads a value of another radix width than the one it is told, which is no secret key"
        );
        assert!(
            base2k >= 2,
            "a product reads a secret key of another radix width at one bit, which has no limb for 1"
        );
        let ring: u8 = self.values[limb.value].block.ring;
        let level: usize = self.levels[ring as usize];
        // No kernel reports the column, so a replay cannot hand it from one block to another.
        let known = |&&(from, at, value): &&(usize, usize, usize)| {
            (from, at, self.values[value].block.level) == (limb.value, base2k, level)
        };
        if let Some(&(_, _, value)) = self.rereads.iter().find(known) {
            return Limb { value, ..limb };
        }
        let value: usize = self.value(ring, CircuitValueLayout { base2k, ..own }, Origin::Node);
        self.nodes.push(CircuitNode {
            terms: vec![CircuitTerm {
                coeff: 1,
                shift: own.base2k as i64 - base2k as i64,
                rotate: 0,
                factors: vec![CircuitFactor::new(limb.value)],
            }],
            k: base2k,
            out: CircuitOutput::Value(value),
        });
        self.rereads.push((limb.value, base2k, value));
        Limb { value, ..limb }
    }

    /// The column of limbs `limbs`, each product of it reading its factors at the radix width `base2k`: a factor
    /// of another radix width is read through [`at_radix`](Self::at_radix), but for a ternary scalar, which
    /// [`terms`](Self::terms) puts at `base2k`. The sum of the product is then on the limbs the run has it on.
    fn products_at_radix(&mut self, limbs: &[Handle], base2k: usize) -> Vec<Handle> {
        let mut column: Vec<Handle> = Vec::with_capacity(limbs.len());
        for &handle in limbs {
            let foreign =
                |limb: &Limb| self.values[limb.value].layout.base2k != base2k && !self.pending_scalars.contains(&limb.value);
            let rereads = |mono: &Mono| mono.b.is_some_and(|b| foreign(&mono.a) || foreign(&b));
            if !self.content(handle).iter().any(rereads) {
                column.push(handle);
                continue;
            }
            let mut content: Vec<Mono> = self.content(handle).to_vec();
            for mono in &mut content {
                let Some(b) = mono.b else { continue };
                for factor in [&mut mono.a, mono.b.insert(b)] {
                    if !self.pending_scalars.contains(&factor.value) {
                        *factor = self.at_radix(*factor, base2k);
                    }
                }
            }
            column.push(self.intern(content));
        }
        column
    }

    /// States `out = canon(2^offset * [[limbs]], out.base2k, k, out.size)` for the column of limbs `limbs` at
    /// the radix width `base2k`, and gives the value `out`. A column that is zero states nothing: its
    /// normalization is zero, and `None` is given. `wide` says the limbs are wide words, a sum a run on a backend
    /// may keep.
    ///
    /// # Panics
    ///
    /// If the column holds a product and `wide` does not hold: a product is rounded from wide words.
    pub(crate) fn normalize<Rg: Ring>(
        &mut self,
        limbs: &[Handle],
        base2k: usize,
        offset: i64,
        k: usize,
        out: CircuitValueLayout,
        wide: bool,
    ) -> Option<usize> {
        let limbs: Vec<Handle> = self.products_at_radix(limbs, base2k);
        let limbs: &[Handle] = &limbs;
        // A single narrow limb is an integer at any radix. A scalar view can
        // change its weight without changing the source column. Compensate in
        // the equation, retaining the actual kernel shape for replay. A gadget
        // row reads at one bit, but a fresh scalar still needs a signed digit.
        let source_bits = match limbs {
            [h] if !wide && *h != 0 => self
                .content(*h)
                .iter()
                .flat_map(|m| [Some(m.a), m.b].into_iter().flatten())
                .find(|f| !self.pending_scalars.contains(&f.value))
                .map(|f| self.values[f.value].layout.base2k)
                .unwrap_or(base2k.max(2)),
            _ => base2k,
        };
        let shift = offset
            .checked_add(source_bits as i64 - base2k as i64)
            .expect("scalar shift overflow");
        let terms = self.terms(limbs, source_bits, shift, out.n);
        let node = CircuitNode {
            terms,
            k,
            out: CircuitOutput::Value(self.values.len()),
        };
        let product = node.has_product();
        assert!(wide || !product, "the run normalizes a product that is not on wide words");
        let shape = RoundingShape {
            n: out.n,
            res_size: out.size,
            res_base2k: out.base2k,
            res_k: k,
            res_offset: offset,
            a_size: limbs.len(),
            a_base2k: base2k,
            idft: wide && mem::take(&mut self.idft),
        };
        let kind = if wide {
            ColumnEvent::Round(shape)
        } else {
            ColumnEvent::Normalize(shape)
        };
        let index = (wide && product).then_some(self.products);
        self.products += usize::from(product);
        if node.terms.is_empty() {
            self.report::<Rg>(kind, out, None, index);
            return None;
        }
        let value = self.value(Rg::WIRE_TAG, out, Origin::Node);
        let derived = (wide && product)
            || matches!(node.terms.as_slice(), [term] if term.column().is_some_and(|f| self.values[f.value].layout.n == out.n));
        self.report::<Rg>(kind, out, (!derived).then_some(value), index);
        *self.available.last_mut().unwrap() = Some(value);
        self.nodes.push(node);
        Some(value)
    }

    /// States `out = digits of k bits of [[limbs]]`, as `vec_znx_gadget_decompose` lays them out, and gives the
    /// value `out`, `None` for a column that is zero.
    pub(crate) fn digits<Rg: Ring>(&mut self, limbs: &[Handle], k: usize, out: CircuitValueLayout) -> Option<usize> {
        let mut terms = self.terms(limbs, out.base2k, 0, out.n);
        let input = CircuitValueLayout {
            size: limbs.len(),
            ..out
        };
        let direct = matches!(terms.as_slice(), [term] if term.shift == 0 && term.column().is_some_and(|f| self.values[f.value].layout.n == out.n));
        let saved = if !terms.is_empty() && !direct {
            let value = self.value(Rg::WIRE_TAG, input, Origin::Node);
            self.nodes.push(CircuitNode {
                terms,
                k: 0,
                out: CircuitOutput::Limbs(value),
            });
            terms = vec![CircuitTerm {
                coeff: 1,
                shift: 0,
                rotate: 0,
                factors: vec![CircuitFactor::new(value)],
            }];
            Some(value)
        } else {
            None
        };
        self.report::<Rg>(ColumnEvent::DecomposeInput { base2k: out.base2k, k }, input, saved, None);
        self.report::<Rg>(ColumnEvent::Digits { base2k: out.base2k, k }, out, None, None);
        if terms.is_empty() {
            return None;
        }
        let value = self.value(Rg::WIRE_TAG, out, Origin::Node);
        *self.available.last_mut().unwrap() = Some(value);
        self.nodes.push(CircuitNode {
            terms,
            k,
            out: CircuitOutput::Digits(value),
        });
        Some(value)
    }

    pub(crate) fn map<Src: Ring, Dst: Ring>(
        &mut self,
        map: ColumnMap,
        limbs: &[Handle],
        n: usize,
        m: usize,
        size: usize,
    ) -> Option<usize> {
        assert!(map.applies((Src::WIRE_TAG, n), (Dst::WIRE_TAG, m)), "incompatible ring map");
        // The relative trace doubles coefficients. The other maps move them, up to their sign.
        let source = match limbs {
            [h] => self.content(*h),
            _ => &[],
        };
        let ternary = |mono: &Mono| mono.coeff.abs() == 1 && mono.b.is_none() && self.is_ternary(mono.a.value);
        let image = map != ColumnMap::RelativeTrace && matches!(source, [mono] if ternary(mono));
        let factor = limbs.iter().flat_map(|&h| self.content(h)).next();
        // A symbolically zero map has zero coefficients at every radix.
        let radix = factor.map_or(1, |mono| self.values[mono.a.value].layout.base2k);
        let zero = factor.is_none();
        let input = CircuitValueLayout {
            n,
            base2k: radix,
            size: limbs.len(),
        };
        let output = CircuitValueLayout {
            n: m,
            base2k: radix,
            size,
        };
        let source = self
            .whole(limbs)
            .filter(|&v| {
                self.values[v].layout == input
                    && match self.values[v].origin {
                        Origin::Node => true,
                        Origin::Operand { operand, .. } => {
                            matches!(
                                self.operands[operand].role,
                                CircuitOperandRole::Input | CircuitOperandRole::Plaintext
                            ) && self.operands[operand].holder == Holder::Public
                        }
                        _ => false,
                    }
            })
            .unwrap_or_else(|| self.exact_limbs::<Src>(input, limbs));
        self.report::<Src>(ColumnEvent::MapInput(map), input, Some(source), None);
        *self.event_blocks.last_mut().unwrap() = self.values[source].block;
        let level = self.values[source].block.level + 1;
        let dest = &mut self.levels[Dst::WIRE_TAG as usize];
        *dest = (*dest).max(level);
        let destination = self.operand::<Dst>(CircuitOperandRole::Input, Holder::Public, output, 1)[0];
        let operand = self.operands.last_mut().unwrap();
        (operand.mapped, operand.image) = (true, image);
        self.maps.push((source, destination, map));
        self.report::<Dst>(ColumnEvent::MapOutput(map), output, Some(destination), None);
        (!zero).then_some(destination)
    }

    /// Whether these are the original columns of one verifier-held input, in order.
    #[cfg(feature = "enable-ckks")]
    pub(crate) fn public_input<Rg: Ring>(&self, layout: CircuitValueLayout, columns: &[Vec<Handle>]) -> bool {
        let mut source = None;
        !columns.is_empty()
            && columns.iter().enumerate().all(|(index, limbs)| {
                let Some(v) = self.whole(limbs) else { return false };
                let Origin::Operand { operand, col } = self.values[v].origin else {
                    return false;
                };
                let op = &self.operands[operand];
                self.values[v].block.ring == Rg::WIRE_TAG
                    && self.values[v].layout == layout
                    && op.role == CircuitOperandRole::Input
                    && op.holder == Holder::Public
                    && op.values.len() == columns.len()
                    && col == index
                    && *source.get_or_insert(operand) == operand
                    && !op.mapped
            })
    }

    /// The value the column of limbs `limbs` is, whole and as it is, when it is one.
    fn whole(&self, limbs: &[Handle]) -> Option<usize> {
        let (source, rotation) = self.rotated_column(limbs)?;
        (rotation == Rotation::default()).then_some(source)
    }

    fn rotated_column(&self, limbs: &[Handle]) -> Option<(usize, Rotation)> {
        let first: &Mono = match self.content(*limbs.first()?) {
            [mono] => mono,
            _ => return None,
        };
        let value: usize = first.a.value;
        let is = |(j, handle): (usize, &Handle)| match self.content(*handle) {
            [mono] => {
                *mono
                    == Mono {
                        coeff: 1,
                        rotate: first.rotate,
                        a: Limb {
                            value,
                            limb: j,
                            map: LimbMap::Galois(1),
                        },
                        b: None,
                    }
            }
            _ => false,
        };
        (self.values[value].layout.size == limbs.len() && limbs.iter().enumerate().all(is)).then_some((value, first.rotate))
    }

    /// Prepared public monomials use the high half of the run's index space.
    /// They cannot be mistaken for ordinary polynomial contents.
    #[cfg(feature = "enable-bin-fhe")]
    pub(crate) fn monomial(&self, power: usize) -> Handle {
        assert!(power < 1 << CONTENT_BITS);
        self.run << INDEX_BITS | 1 << TAG_BITS | power
    }

    #[cfg(feature = "enable-bin-fhe")]
    pub(crate) fn power(&self, handle: Handle, n: usize) -> Option<i64> {
        let power = handle.checked_sub(self.monomial(0))?;
        (power < 2 * n).then_some(power as i64)
    }

    /// Read one coefficient directly in the consuming node, with no copy or rounding.
    #[cfg(feature = "enable-bin-fhe")]
    pub(crate) fn coefficient(&mut self, limbs: &[Handle], i: usize) -> Vec<Handle> {
        let Some(value) = self.whole(limbs) else {
            assert!(limbs.iter().all(|&h| h == 0));
            return limbs.to_vec();
        };
        assert!(i < self.values[value].layout.n);
        (0..limbs.len())
            .map(|limb| {
                self.intern(vec![Mono {
                    coeff: 1,
                    rotate: Rotation::default(),
                    a: Limb {
                        value,
                        limb,
                        map: LimbMap::Coefficient(i),
                    },
                    b: None,
                }])
            })
            .collect()
    }

    // Core can rotate a switched GLWE before extracting the LWE. Select the
    // requested prefix after that rotation, including the sign at X^n = -1.
    #[cfg(feature = "enable-bin-fhe")]
    fn prefix(source: usize, rotation: Rotation, n: usize, count: usize) -> Vec<CircuitTerm> {
        assert!(count <= n);
        let power = rotation.exponent(n);
        if count == n {
            return vec![CircuitTerm {
                coeff: 1,
                shift: 0,
                rotate: power,
                factors: vec![CircuitFactor::new(source)],
            }];
        }
        (0..count)
            .map(|i| {
                let at = (i as i64 - power).rem_euclid(2 * n as i64) as usize;
                CircuitTerm {
                    coeff: if at < n { 1 } else { -1 },
                    shift: 0,
                    rotate: i as i64,
                    factors: vec![CircuitFactor::new(source).coeff(at % n)],
                }
            })
            .collect()
    }

    /// The circuit of the run, with `outputs` its output operands: each its columns, a column its limbs, at the
    /// radix width given with it.
    ///
    /// The values of the circuit are the operands of the run, in the order it declared them, then the uniform
    /// columns it wrote that are no output, a public plaintext operand each, then the noise it drew, a noise operand
    /// each, then the values its nodes wrote that are no output, then the outputs. Its masks are the uniform columns
    /// the run wrote, in the order it wrote them.
    ///
    /// # Panics
    ///
    /// If a column of an output reads a product.
    pub(crate) fn finish(mut self, outputs: &[Output]) -> RunGraph {
        // The value of every output column: the one a node or a source wrote there, or one a node of limbs
        // copies there.
        let mut claimed: Vec<bool> = vec![false; self.values.len()];
        let mut output_values: Vec<Vec<usize>> = Vec::new();
        for output in outputs {
            let mut values: Vec<usize> = Vec::new();
            for limbs in &output.columns {
                let own = |value: &usize| {
                    matches!(self.values[*value].origin, Origin::Node | Origin::Uniform { .. })
                        && self.values[*value].layout == output.layout
                        && !claimed[*value]
                };
                let value: usize = match self.whole(limbs).filter(own) {
                    Some(value) => value,
                    None => {
                        let terms: Vec<CircuitTerm> = self.terms(limbs, output.layout.base2k, 0, output.layout.n);
                        assert!(
                            terms.iter().all(|term| term.factors.len() == 1),
                            "an output column of the run holds a product that was not normalized"
                        );
                        let value = self.value(output.ring, output.layout, Origin::Node);
                        self.nodes.push(CircuitNode {
                            terms,
                            k: 0,
                            out: CircuitOutput::Limbs(value),
                        });
                        claimed.push(false);
                        value
                    }
                };
                claimed[value] = true;
                values.push(value);
            }
            output_values.push(values);
        }
        // An internal mask has no output binding. The verifier regenerates it from the public seed.
        for (v, value) in self.values.iter().enumerate() {
            if matches!(value.origin, Origin::Uniform { .. }) && !claimed[v] {
                self.operands.push(Operand {
                    mapped: false,
                    role: CircuitOperandRole::Plaintext,
                    holder: Holder::Public,
                    values: vec![v],
                    image: false,
                    dist: None,
                });
            }
        }

        // The order of the values of the circuit, operand by operand.
        let mut order: Vec<usize> = Vec::new();
        let mut operands: Vec<CircuitOperand> = Vec::new();
        let mut kinds: Vec<Option<CircuitValueKind>> = vec![None; self.values.len()];
        let mut anchors: usize = 0;
        for operand in &self.operands {
            operands.push(CircuitOperand {
                role: operand.role,
                start: order.len(),
                cols: operand.values.len(),
            });
            for (col, &value) in operand.values.iter().enumerate() {
                kinds[value] = Some(match operand.holder {
                    Holder::Public => CircuitValueKind::Public,
                    Holder::Anchored => CircuitValueKind::Anchored { anchor: anchors, col },
                    Holder::Private { k, bound } => CircuitValueKind::Private { k, bound },
                });
                order.push(value);
            }
            anchors += usize::from(operand.holder == Holder::Anchored);
        }
        for (value, drawn) in self.values.iter().enumerate() {
            if let Origin::Sampled { prng, eta, k } = drawn.origin {
                operands.push(CircuitOperand {
                    role: CircuitOperandRole::Noise,
                    start: order.len(),
                    cols: 1,
                });
                kinds[value] = Some(CircuitValueKind::Sampled { prng, eta, k });
                order.push(value);
            }
        }
        for (value, written) in self.values.iter().enumerate() {
            if written.origin == Origin::Node && !claimed[value] {
                kinds[value] = Some(CircuitValueKind::Internal);
                order.push(value);
            }
        }
        for values in &output_values {
            operands.push(CircuitOperand {
                role: CircuitOperandRole::Output,
                start: order.len(),
                cols: values.len(),
            });
            for &value in values {
                kinds[value] = Some(CircuitValueKind::Public);
                order.push(value);
            }
        }

        let mut index: Vec<usize> = vec![usize::MAX; self.values.len()];
        for (position, &value) in order.iter().enumerate() {
            index[value] = position;
        }
        let values: Vec<CircuitValue> = order
            .iter()
            .map(|&value| CircuitValue {
                layout: self.values[value].layout,
                kind: kinds[value].expect("every value of the run has a kind"),
            })
            .collect();
        let renamed = |factor: &CircuitFactor| CircuitFactor {
            value: index[factor.value],
            rotate_by: factor.rotate_by.map(|(v, i)| (index[v], i)),
            ..*factor
        };
        let nodes: Vec<CircuitNode> = self
            .nodes
            .iter()
            .map(|node| CircuitNode {
                terms: node
                    .terms
                    .iter()
                    .map(|term| CircuitTerm {
                        factors: term.factors.iter().map(renamed).collect(),
                        ..term.clone()
                    })
                    .collect(),
                k: node.k,
                out: match node.out {
                    CircuitOutput::Value(out) => CircuitOutput::Value(index[out]),
                    CircuitOutput::Limbs(out) => CircuitOutput::Limbs(index[out]),
                    CircuitOutput::Digits(out) => CircuitOutput::Digits(index[out]),
                    CircuitOutput::Zero => CircuitOutput::Zero,
                },
            })
            .collect();
        for event in &mut self.replay.events {
            event.value = event
                .value
                .filter(|&value| !claimed[value] || matches!(event.kind, ColumnEvent::MapInput(_) | ColumnEvent::MapOutput(_)))
                .map(|value| index[value]);
        }
        let secrets = self.operands.iter().filter(|op| op.role == CircuitOperandRole::Secret);
        let secrets = secrets.map(|op| op.dist).collect();
        RunGraph {
            secrets,
            values,
            operands,
            nodes,
            assertion_degrees: self.assertion_degrees,
            blocks: order.iter().map(|&v| self.values[v].block).collect(),
            maps: self
                .maps
                .into_iter()
                .map(|(from, to, map)| (index[from], index[to], map))
                .collect(),
            events: self.event_blocks,
            available: self.available.into_iter().map(|v| v.map(|v| index[v])).collect(),
            replay: self.replay,
            constants: self.constants.into_iter().map(|(v, words)| (index[v], words)).collect(),
            masks: self
                .values
                .iter()
                .enumerate()
                .filter_map(|(value, drawn)| match drawn.origin {
                    Origin::Uniform { k } => Some(CircuitMask { value: index[value], k }),
                    _ => None,
                })
                .collect(),
        }
    }
}

/// The runs of consecutive integers of `sorted`, each its first and its length.
fn runs(sorted: &[usize]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &x in sorted {
        match runs.last_mut() {
            Some((start, len)) if *start + *len == x => *len += 1,
            _ => runs.push((x, 1)),
        }
    }
    runs
}

/// Windows of two factors whose products are exactly `pairs`, each the limb written and the limbs read of the first
/// and of the second factor: per window pair, the first limb and the limbs of each window, and the limbs `q` such
/// that the product of limb `i` of the first window and limb `l` of the second lands at limb `i + l + 1 - q`. The
/// term of a window pair keeps the products that land at limb `kept` or past it, and drops the others, which weigh
/// integers once scaled: `kept` is `floor(offset / base2k)` for a column scaled by `2^offset`.
///
/// One pair of windows when the products it keeps are exactly the pairs, up to pairs it drops, and otherwise a
/// window of one limb of one factor against runs of the other, whichever factor gives fewer.
fn rectangles(pairs: &[(usize, usize, usize)], kept: i64) -> Vec<(usize, usize, usize, usize, i64)> {
    let min_max = |of: fn(&(usize, usize, usize)) -> usize| -> (usize, usize) {
        let all = || pairs.iter().map(of);
        (
            all().min().expect("a term has a product"),
            all().max().expect("a term has a product"),
        )
    };
    let ((a_min, a_max), (b_min, b_max)) = (min_max(|pair| pair.1), min_max(|pair| pair.2));
    let lands = |q: i64, pair: &(usize, usize, usize)| (pair.1 - a_min) as i64 + (pair.2 - b_min) as i64 + 1 - q == pair.0 as i64;
    let q: i64 = (pairs[0].1 - a_min) as i64 + (pairs[0].2 - b_min) as i64 + 1 - pairs[0].0 as i64;
    let within: usize = (a_min..=a_max)
        .flat_map(|i| (b_min..=b_max).map(move |l| (i - a_min) as i64 + (l - b_min) as i64 + 1 - q))
        .filter(|limb| *limb >= kept)
        .count();
    let distinct: bool = pairs
        .iter()
        .enumerate()
        .all(|(index, pair)| pairs[..index].iter().all(|other| (other.1, other.2) != (pair.1, pair.2)));
    let held: usize = pairs.iter().filter(|pair| pair.0 as i64 >= kept).count();
    if distinct && within == held && pairs.iter().all(|pair| lands(q, pair)) {
        return vec![(a_min, a_max - a_min + 1, b_min, b_max - b_min + 1, q)];
    }

    // One limb of a factor against runs of the other, the gap between the limb read and the limb written fixed.
    let by = |fixed: fn(&(usize, usize, usize)) -> usize, other: fn(&(usize, usize, usize)) -> usize| {
        let mut groups: Vec<((usize, i64), Vec<usize>)> = Vec::new();
        for pair in pairs {
            let key: (usize, i64) = (fixed(pair), other(pair) as i64 - pair.0 as i64);
            match groups.iter_mut().find(|(known, _)| *known == key) {
                Some((_, read)) => read.push(other(pair)),
                None => groups.push((key, vec![other(pair)])),
            }
        }
        let mut windows: Vec<(usize, usize, usize, i64)> = Vec::new();
        for ((limb, gap), mut read) in groups {
            read.sort_unstable();
            for (start, len) in runs(&read) {
                // The first limb of the run lands at `start - gap`.
                windows.push((limb, start, len, 1 - (start as i64 - gap)));
            }
        }
        windows
    };
    let (by_a, by_b) = (by(|pair| pair.1, |pair| pair.2), by(|pair| pair.2, |pair| pair.1));
    match by_a.len() <= by_b.len() {
        true => by_a
            .into_iter()
            .map(|(limb, start, len, q)| (limb, 1, start, len, q))
            .collect(),
        false => by_b
            .into_iter()
            .map(|(limb, start, len, q)| (start, len, limb, 1, q))
            .collect(),
    }
}
