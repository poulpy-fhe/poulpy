use std::{collections::BTreeMap, marker::PhantomData, panic::panic_any, sync::Arc};

use dashu_int::{UBig, ops::BitTest};
use poulpy_hal::{
    layouts::{MAX_RING_DEGREE, Ring, Standard, rounding_remainder_size},
    prng::PRNGId,
    sampling::Noise,
};

/// Shape of one circuit value: a single column of `size` limbs of degree `n`, read at radix width `base2k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CircuitValueLayout {
    /// Degree of the column.
    pub n: usize,
    /// Radix width the column is read at, in bits per limb.
    pub base2k: usize,
    /// Limbs of the column.
    pub size: usize,
}

impl CircuitValueLayout {
    fn fits_precision(self, k: usize) -> bool {
        self.size.checked_mul(self.base2k).is_some_and(|bits| k <= bits)
    }

    pub(super) fn validate(self) -> Result<(), &'static str> {
        let Self { n, base2k, size } = self;
        if !n.is_power_of_two() {
            return Err("a circuit value's degree is not a power of two");
        }
        if n > MAX_RING_DEGREE as usize {
            return Err("circuit value exceeds the maximum ring degree");
        }
        if !(1..=62).contains(&base2k) {
            return Err("a circuit value's base2k is outside 1..=62");
        }
        if size == 0 {
            return Err("a circuit value has no limb");
        }
        Ok(())
    }
}

/// Who holds a circuit value, and what a proof states about it beyond the nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CircuitValueKind {
    /// A public column supplied by the verifier or connected by a chain wire.
    /// The verifier still supplies a forwarded external source.
    Public,
    /// Column `col` of the values anchor `anchor` commits to: the verifier holds the anchor in place of the value.
    /// A secret key is anchored, one limb whose distribution its anchor states, and an evaluation key or a
    /// constant may be, each column canonical as its anchor states.
    Anchored { anchor: usize, col: usize },
    /// A secret input, canonical at precision `k`; with a bound, `2^k` times its value has every coefficient in
    /// `[-bound, bound]`.
    Private { k: usize, bound: Option<u64> },
    /// A secret input the prover drew from a seed only it holds, by the sampling laws of [`poulpy_hal::api`] under
    /// the PRNG `prng`. The draw is added at precision `k` exactly as `vec_znx_add_noise` adds it to zero.
    /// Its scaled coefficient can exceed a balanced digit. Only the node consuming it rounds its sum.
    Sampled { prng: PRNGId, eta: usize, k: usize },
    /// The output of a node that the verifier does not receive.
    Internal,
}

/// One value of a [`Circuit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CircuitValue {
    /// Shape of the value.
    pub layout: CircuitValueLayout,
    /// Who holds the value, and what a proof states about it.
    pub kind: CircuitValueKind,
}

/// A mask of a [`Circuit`]: the public value `value`, which the computation draws uniformly at precision `k`, as
/// `vec_znx_fill_uniform_source` of [`poulpy_hal::api`] does at the radix width of its layout. The draw is a
/// function of its source alone: no module's PRNG enters it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CircuitMask {
    /// The value drawn.
    pub value: usize,
    /// Precision of the draw, in bits.
    pub k: usize,
}

/// An operand's role fixes who holds its columns and their public limb bounds.
/// Each discriminant is the role's tag in [`Circuit::encoding`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CircuitOperandRole {
    /// An encrypted input, [`Public`](CircuitValueKind::Public).
    Input = 0,
    /// A plaintext input, [`Public`](CircuitValueKind::Public), or [`Private`](CircuitValueKind::Private) when the
    /// prover hides it.
    Plaintext = 1,
    /// An evaluation key, [`Public`](CircuitValueKind::Public), or [`Anchored`](CircuitValueKind::Anchored) when the
    /// verifier holds an anchor to it in place of its columns.
    Key = 2,
    /// An encrypted output, [`Public`](CircuitValueKind::Public).
    Output = 3,
    /// A secret key, [`Anchored`](CircuitValueKind::Anchored), of one limb.
    Secret = 4,
    /// Noise the prover drew, [`Sampled`](CircuitValueKind::Sampled).
    Noise = 5,
    /// A plaintext the computation fixes, the same whatever its keys and its inputs, such as the matrices of a
    /// linear transformation: [`Public`](CircuitValueKind::Public), or [`Anchored`](CircuitValueKind::Anchored) as
    /// an evaluation key is.
    Constant = 6,
}

/// An object the computation handles as one: the `cols` consecutive values of a [`Circuit`] from value `start`, its
/// columns, of one layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CircuitOperand {
    /// Who holds the columns, and their public limb bounds.
    pub role: CircuitOperandRole,
    /// The first value of the operand.
    pub start: usize,
    /// Number of columns, consecutive values from `start`.
    pub cols: usize,
}

/// The limbs `start..start + size` of a value, read as a value of `size` limbs at the same radix width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CircuitLimbs {
    /// The first limb read.
    pub start: usize,
    /// Number of limbs read.
    pub size: usize,
}

/// A value as a term reads it: whole or on a window of its limbs, through an automorphism, or one coefficient of
/// it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CircuitFactor {
    /// The value read, by its index among the values of the circuit.
    pub value: usize,
    /// Galois element of the automorphism the value is read through, `1` for the value itself.
    pub galois: i64,
    /// The limbs read, every limb of the value when `None`.
    pub limbs: Option<CircuitLimbs>,
    /// With `Some(i)`, the factor is the constant polynomial of coefficient `i` of what it reads.
    pub coeff: Option<usize>,
    /// With `Some((v, i))`, an additional monomial in the term's ring, standard only: `X` to the signed coefficient
    /// `i` of `v`, an internal value of one limb that an earlier node writes with `Value` at `k = base2k`.
    pub rotate_by: Option<(usize, usize)>,
}

impl CircuitFactor {
    /// Whether this factor reads a constant polynomial at the given source layout.
    pub(crate) fn is_scalar(&self, source: &CircuitValueLayout) -> bool {
        self.coeff.is_some() || source.n == 1
    }

    /// The value `value` itself.
    pub fn new(value: usize) -> Self {
        Self {
            value,
            galois: 1,
            limbs: None,
            coeff: None,
            rotate_by: None,
        }
    }

    /// The factor read through the automorphism `tau_galois`.
    pub fn galois(self, galois: i64) -> Self {
        Self { galois, ..self }
    }

    /// The factor read on the limbs `start..start + size` of its value.
    pub fn limbs(self, start: usize, size: usize) -> Self {
        Self {
            limbs: Some(CircuitLimbs { start, size }),
            ..self
        }
    }

    /// The constant polynomial of coefficient `coeff` of the factor.
    pub fn coeff(self, coeff: usize) -> Self {
        Self {
            coeff: Some(coeff),
            ..self
        }
    }
}

/// `coeff * 2^shift * X^rotate` times the ring product of one or two factors.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CircuitTerm {
    /// Integer coefficient of the term.
    pub coeff: i64,
    /// Signed binary shift of the term, in bits.
    pub shift: i64,
    /// Exponent of the monomial, taken modulo twice the degree: `0` outside the standard ring.
    pub rotate: i64,
    /// The one or two factors of the product.
    pub factors: Vec<CircuitFactor>,
}

impl CircuitTerm {
    /// Returns the monomial exponent with the selected digits added using wrapping arithmetic.
    /// For each [`CircuitFactor::rotate_by`] selection `(v, i)`, `digit(v, i)` supplies coefficient `i` of value `v`.
    pub fn rotation(&self, digit: impl Fn(usize, usize) -> i64) -> i64 {
        self.factors
            .iter()
            .filter_map(|f| f.rotate_by)
            .fold(self.rotate, |s, (v, i)| s.wrapping_add(digit(v, i)))
    }

    /// The column or limb window read directly by a shifted normalization.
    pub fn column(&self) -> Option<&CircuitFactor> {
        let [factor] = self.factors.as_slice() else { return None };
        (self.coeff == 1 && self.rotate == 0 && factor.rotate_by.is_none() && factor.galois == 1 && factor.coeff.is_none())
            .then_some(factor)
    }
}

/// What the sum of a node is compared with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CircuitOutput {
    /// The value of that index, which the node makes canonical: the sum, rounded.
    Value(usize),
    /// The value of that index, limb by limb: the sum with no carry propagated and no rounding, as an addition or
    /// a rotation leaves it.
    Limbs(usize),
    /// Zero: the rounded sum is an integer coefficient-wise.
    Zero,
    /// The value of that index, as the digits of what the node reads, for a gadget whose digits are `k` bits wide:
    /// the layout `vec_znx_gadget_decompose` writes, each digit on `ceil(k / base2k)` limbs.
    Digits(usize),
}

impl CircuitOutput {
    /// The value the node writes, none for [`Zero`](Self::Zero).
    pub fn value(&self) -> Option<usize> {
        match *self {
            Self::Value(out) | Self::Limbs(out) | Self::Digits(out) => Some(out),
            Self::Zero => None,
        }
    }
}

/// One constraint of a [`Circuit`]: the sum of `terms` against `out`, rounded at precision `k` unless `out` is
/// [`Limbs`](CircuitOutput::Limbs). With [`Digits`](CircuitOutput::Digits), `k` is the width of a digit.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CircuitNode {
    /// The terms of the sum.
    pub terms: Vec<CircuitTerm>,
    /// Precision of the rounding in bits, or digit width for [`Digits`](CircuitOutput::Digits), `0` for
    /// [`Limbs`](CircuitOutput::Limbs).
    pub k: usize,
    /// What the sum is compared with.
    pub out: CircuitOutput,
}

impl CircuitNode {
    /// Whether this node rounds a product and therefore has an accumulator slot.
    pub fn has_product(&self) -> bool {
        !matches!(self.out, CircuitOutput::Limbs(_)) && self.terms.iter().any(|t| t.factors.len() == 2)
    }
}

/// The three indices of one product, in the order of the statement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CircuitProduct {
    /// Index in a replay schedule and the product storage of a trace.
    pub slot: usize,
    /// Node index used for session queries and explicit accumulator feeds.
    pub node: usize,
    /// Circuit value written by this node, or `None` for a zero assertion.
    pub output: Option<usize>,
}

/// Kind of proof a circuit yields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProofKind {
    /// The circuit has no secret key: the proof is about a computation on public and committed values.
    Circuit,
    /// The circuit has a secret key: the proof is about values encrypted under it.
    Encryption,
}

/// A set of constraints over polynomials of the ring `Rg`, in the value model of [`poulpy_hal::api`].
///
/// A value is one column: with layout `(n, base2k, size)` and limbs `v[j]` it denotes
/// `[[v]] = sum_j v[j] * 2^(-base2k * (j + 1))`. A factor reads a value whole, or on a window of its limbs, the
/// value `w` of limbs `w[j] = v[start + j]`. It denotes `tau_galois([[w]])`, or, when it reads a coefficient, the
/// constant polynomial of coefficient `i` of `[[w]]`. A term denotes `coeff * 2^shift * X^rotate` times the product
/// in the output ring of its factors. Each selected rotation adds the signed digit at its address
/// to the exponent after lifting to that ring. A factor at degree `n` is read through its automorphism at source degree
/// and included at degree `N` by `X -> X^(N/n)` before applying the monomial.
/// The values a node reads share one radix width, as the operands of a normalization do, and its output has its own. A node with output `Value(o)` holds when
///
/// ```text
/// values[o] = canon(sum of the terms, o.base2k, k, o.size)
/// ```
///
/// and a node with output `Zero` when `rnd(sum of the terms, k)` is an integer coefficient-wise. A node with output
/// `Limbs(o)` has no precision. It holds when every limb of `values[o]` is the sum of the
/// limbs its terms put there, with no carry: with `shift = q * base2k + r` and `0 <= r < base2k` for each term, and
/// limbs outside the windows count as zero. A one-factor term supplies limb `j+q` of its transformed
/// source to output limb `j`. A two-factor term supplies all products of transformed limbs `u,v` with
/// `u+v+1=j+q`. Both are multiplied by `coeff * 2^r * X^rotate`. An empty sum sets every output word to zero.
///
/// A node with output `Digits(o)` has one term, one factor read as it is, with no coefficient, shift, monomial or
/// automorphism. The factor and output have the same degree and radix. The digit width `k` in bits can
/// be any positive integer that fits the output layout. With `w` what the factor reads, it holds when
///
/// ```text
/// values[o] = what vec_znx_gadget_decompose(res, 0, w, 0, base2k, k) writes into a column of o.size limbs
/// ```
///
/// which [`poulpy_hal::api::VecZnxGadgetDecompose`] defines: the digits of `rnd([[w]], dnum * k)`, each in
/// `[-2^(k - 1), 2^(k - 1))`, for the `dnum = o.size / ceil(k / base2k)` digits the output holds, each laid out on
/// its limbs, the lower ones within the radix. It is the operand of a gadget product whose digits are not whole
/// limbs, which no rounding at one radix states.
///
/// The sum of a node that rounds a product is its accumulator, [`accumulator`](Self::accumulator): the sum before its
/// rounding, limb by limb at the radix width of the values the node reads, limb `j` weighing
/// `2^(-base2k * (j + 1))`. With `shift = q * base2k + r` and `0 <= r < base2k`, a term of one factor puts
/// `coeff * 2^r` times limb `i` of what it reads at limb `i - q`, and a term of two factors `coeff * 2^r` times the
/// product in `R_n` of limb `i` of its first factor, through its monomial, and limb `l` of its second at limb
/// `i + l + 1 - q`. A limb above limb 0 weighs an integer and is dropped. It is what a normalization of
/// `poulpy-hal` rounds, a `VecZnxBig`, and a proof system that proves a rounding from it asks to be fed it
/// ([`Rounding::Sum`](crate::layouts::Rounding::Sum)).
///
/// The carry of a node that rounds a product is what its rounding leaves beside its output, in place of the sum: with
/// `sum` the value of the accumulator and `out` the value of the output, zero for `Zero`,
///
/// ```text
/// sum = out + quotient + error      quotient = rnd(sum, k) - out      error = sum - rnd(sum, k)
/// ```
///
/// the quotient an integer coefficient-wise and the error what the rounding drops. The carry is the quotient and
/// the remainder [`vec_znx_big_normalize`](poulpy_hal::api::VecZnxBigNormalize::vec_znx_big_normalize) writes
/// beside the output when it rounds the sum with no offset under a carry witness, and its contract defines their
/// limbs: the quotient at the radix width of the output, that of the values read for `Zero`, on the limbs
/// [`quotient`](Self::quotient) gives, and the remainder at the radix width of the values read, on the limbs
/// [`remainder`](Self::remainder) gives. A node whose rounding drops no bit has no remainder: its error is zero. A
/// proof system that proves a rounding from its carry asks to be fed it
/// ([`Rounding::Carry`](crate::layouts::Rounding::Carry)).
///
/// An assignment satisfies the circuit when every node holds, each [`Private`](CircuitValueKind::Private)
/// value is canonical at its precision and within its bound, and each [`Sampled`](CircuitValueKind::Sampled)
/// value is the draw its law gives for some seed. An unwritten [`Public`](CircuitValueKind::Public)
/// column has limbs of magnitude at most `2^(base2k - 1)`, including inputs, plaintexts, keys,
/// unwritten outputs and masks. Public [constants](CircuitOperandRole::Constant) may use the full
/// signed word, including `-2^63`. A value supplied by a chain wire inherits its source's bound
/// through the coefficient map.
///
/// The masks of a circuit ([`CircuitMask`]) are the public values the computation draws uniformly, in the order
/// it draws them. They constrain no assignment of the circuit alone: in a block of a chain with coins
/// ([`CircuitCoins`](crate::layouts::CircuitCoins)), they are the draws of the tag of the block.
///
/// A circuit with a secret input, a secret key, a private or a sampled value, needs a zero-knowledge proof system,
/// whatever its kind: a private plaintext of a homomorphic evaluation is as secret as an encryption's. So does a
/// circuit with an anchored evaluation key or constant its owner keeps secret, such as the weights of a model: a
/// circuit does not tell one from an anchored key that is public.
///
/// The values that are not [`Internal`](CircuitValueKind::Internal) are the columns of the operands of the circuit,
/// each with a [`CircuitOperandRole`]: its inputs, encrypted or plaintext, its evaluation keys, its constants, its
/// outputs, its secrets and its noise. Feed only the current block's
/// [pending values](crate::layouts::ProverSession::pending), using [`column`](Self::column) for
/// operand columns. Wires, openings and shared columns the session holds need no feed.
/// The verifier holds the public ones in its [`ChainBindings`](crate::layouts::ChainBindings).
///
/// A circuit holds no operand data. Its structure can depend on public inputs,
/// including the route selected by the ciphertext in an extended blind rotation.
/// Both parties bind the resulting circuit through [`Self::encoding`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Circuit<Rg: Ring = Standard> {
    values: Arc<[CircuitValue]>,
    operands: Arc<[CircuitOperand]>,
    nodes: Arc<[CircuitNode]>,
    /// The values the computation draws uniformly, in the order it draws them.
    masks: Arc<[CircuitMask]>,
    /// The anchored operands, in anchor order.
    anchors: Arc<[CircuitOperand]>,
    /// Ambient polynomial degree of each node.
    degrees: Arc<[usize]>,
    /// Number of quotient limbs for each rounded product node.
    quotients: Arc<[usize]>,
    /// Common generator of the sampled operands, checked once during circuit construction.
    pub(crate) sampling_prng: Option<PRNGId>,
    _ring: PhantomData<Rg>,
}

/// Per limb `0..size` of the sum of `node`, a bound on the magnitude of its coefficients, with `bounds` those of the
/// limbs of each value and `degree` the terms a coefficient of a product in the ring sums.
fn sum_bounds(node: &CircuitNode, values: &[CircuitValue], bounds: &[Vec<UBig>], degree: u128, size: usize) -> Vec<UBig> {
    let window = |factor: &CircuitFactor| -> &[UBig] {
        let limbs: &[UBig] = &bounds[factor.value];
        factor
            .limbs
            .map_or(limbs, |window| &limbs[window.start..window.start + window.size])
    };
    let mut sum = vec![UBig::ZERO; size];
    for term in &node.terms {
        let base2k = values[term.factors[0].value].layout.base2k as i64;
        let (q, r): (i128, u32) = (term.shift.div_euclid(base2k) as i128, term.shift.rem_euclid(base2k) as u32);
        let multiplier = UBig::from(term.coeff.unsigned_abs()) << r as usize;
        let mut add = |limb: i128, bound: &UBig| {
            if let Some(word) = usize::try_from(limb).ok().and_then(|limb| sum.get_mut(limb)) {
                *word += &multiplier * bound;
            }
        };
        let a: &[UBig] = window(&term.factors[0]);
        let Some(factor) = term.factors.get(1) else {
            for (i, a) in a.iter().enumerate() {
                add(i as i128 - q, a);
            }
            continue;
        };
        // A factor that reads a coefficient is a constant: its product has the terms of its other factor.
        let constant: bool = term
            .factors
            .iter()
            .any(|factor| factor.is_scalar(&values[factor.value].layout));
        let terms: u128 = if constant { 1 } else { degree };
        for (i, a) in a.iter().enumerate() {
            for (l, b) in window(factor).iter().enumerate() {
                add((i + l + 1) as i128 - q, &(a * b * terms));
            }
        }
    }
    sum
}

impl<Rg: Ring> Circuit<Rg> {
    /// Marker opening [`Self::encoding`], which changes with the encoding.
    const ENCODING_MARKER: u64 = u64::from_le_bytes(*b"VHECIRC2");

    /// Builds the circuit of `values`, grouped into `operands` and constrained by `nodes`, without a mask until
    /// [`with_masks`](Self::with_masks) names them.
    ///
    /// # Panics
    ///
    /// Unless:
    /// - every layout has a power-of-two degree up to [`MAX_RING_DEGREE`], `1 <= base2k <= 62` and at least one limb;
    /// - a private value's `k` is at most its `size * base2k` and its bound below `2^63`;
    /// - all sampled values use the same PRNG, including in a block without coins;
    /// - a sampled value's `eta` is in `1..=32` and its `k` positive and at most its `size * base2k`.
    ///   With one live limb (`k <= base2k`), `eta * 2^pad <= 2^61` where `pad = base2k - k`,
    ///   as required by [`Noise::binomial_in_last_limb`].
    /// - the operands are in the order of their values, each with at least one column, of one layout, and hold
    ///   exactly the values that are not [`Internal`](CircuitValueKind::Internal);
    /// - the columns of an operand are of the kind of its role: a plaintext's all public or all private, a noise's
    ///   sampled, a secret key's anchored and of one limb, an evaluation key's and a constant's all public or all
    ///   anchored;
    /// - column `c` of the `a`-th anchored operand is `Anchored { anchor: a, col: c }`;
    /// - only an exact limb output can have no terms. Each term has one or two factors with an odd Galois element.
    /// - a factor reads limbs its value has, at least one, and a coefficient below the degree, through no
    ///   automorphism;
    /// - a factor's `rotate_by`, in the standard ring only, names an internal value of one limb that an earlier node
    ///   writes with `Value` at `k = base2k`, and a coefficient below its degree;
    /// - a term has a monomial only in the standard ring;
    /// - source degrees divide the evaluation degree and the values a node reads share one radix;
    /// - a node reads only inputs and outputs of earlier nodes, and writes a value no other node writes;
    /// - a node's `k` is at most `size * base2k` of the value it makes canonical;
    /// - a node that writes limbs has the radix of its output and `k = 0`;
    /// - a node that writes digits has one term, `1 * 2^0 * X^0` times one factor that reads no coefficient and
    ///   goes through no automorphism, at the degree and `base2k` of its output, a `k` of at least 1, and an output of a
    ///   nonzero multiple of `ceil(k / base2k)` limbs;
    /// - the nodes write every [`Internal`](CircuitValueKind::Internal) value and otherwise only columns of
    ///   [`Output`](CircuitOperandRole::Output) operands.
    pub fn new(values: Vec<CircuitValue>, operands: Vec<CircuitOperand>, nodes: Vec<CircuitNode>) -> Self {
        Self::with_assertion_degrees(values, operands, nodes, [])
    }

    /// Builds a circuit with explicit ambient degrees for output-free assertions.
    /// Each pair names a zero node and a power-of-two degree up to [`MAX_RING_DEGREE`]
    /// divisible by all of its source degrees.
    ///
    /// # Panics
    ///
    /// As [`Circuit::new`], and unless each pair names a node with output [`Zero`](CircuitOutput::Zero), once,
    /// at such a degree.
    pub fn with_assertion_degrees(
        values: Vec<CircuitValue>,
        operands: Vec<CircuitOperand>,
        nodes: Vec<CircuitNode>,
        assertions: impl IntoIterator<Item = (usize, usize)>,
    ) -> Self {
        let mut explicit = BTreeMap::new();
        for (index, n) in assertions {
            assert!(
                nodes.get(index).is_some_and(|node| node.out == CircuitOutput::Zero)
                    && n.is_power_of_two()
                    && n <= MAX_RING_DEGREE as usize
                    && explicit.insert(index, n).is_none(),
                "invalid ambient assertion degree"
            );
        }
        let mut sampling_prng = None;
        for value in &values {
            if let Err(message) = value.layout.validate() {
                panic_any(message);
            }
            let base2k = value.layout.base2k;
            match value.kind {
                CircuitValueKind::Private { k, bound } => {
                    assert!(
                        value.layout.fits_precision(k),
                        "a private circuit value's k exceeds its limbs"
                    );
                    assert!(
                        bound.is_none_or(|bound| bound < 1 << 63),
                        "a private circuit value's bound is not below 2^63"
                    );
                }
                CircuitValueKind::Sampled { prng, eta, k } => {
                    assert!(
                        *sampling_prng.get_or_insert(prng) == prng,
                        "the sampled values of a circuit use different PRNGs"
                    );
                    assert!((1..=32).contains(&eta), "a sampled circuit value's eta is outside 1..=32");
                    assert!(
                        k > 0 && value.layout.fits_precision(k),
                        "a sampled circuit value's k is zero or exceeds its limbs"
                    );
                    assert!(
                        k > base2k || (Noise::CenteredBinomial { eta }).binomial_in_last_limb(base2k, k),
                        "a sample with one live limb exceeds the 2^61 scaled bound"
                    );
                }
                CircuitValueKind::Public | CircuitValueKind::Anchored { .. } | CircuitValueKind::Internal => {}
            }
        }

        let internal = |values: &[CircuitValue]| values.iter().all(|value| value.kind == CircuitValueKind::Internal);
        let mut roles: Vec<Option<CircuitOperandRole>> = vec![None; values.len()];
        let mut anchors: Vec<CircuitOperand> = Vec::new();
        let mut next: usize = 0;
        for operand in &operands {
            let end: usize = operand
                .start
                .checked_add(operand.cols)
                .filter(|end| operand.cols >= 1 && *end <= values.len())
                .expect("a circuit operand has no column or reaches past the values");
            assert!(operand.start >= next, "the operands of a circuit overlap or are out of order");
            assert!(
                internal(&values[next..operand.start]),
                "a circuit value that is not internal belongs to no operand"
            );
            let columns: &[CircuitValue] = &values[operand.start..end];
            assert!(
                columns.iter().all(|column| column.layout == columns[0].layout),
                "the columns of a circuit operand differ in layout"
            );
            let public: bool = columns[0].kind == CircuitValueKind::Public;
            let fits = |(col, column): (usize, &CircuitValue)| match (operand.role, column.kind) {
                (CircuitOperandRole::Input | CircuitOperandRole::Output, kind) => kind == CircuitValueKind::Public,
                (
                    CircuitOperandRole::Plaintext | CircuitOperandRole::Key | CircuitOperandRole::Constant,
                    CircuitValueKind::Public,
                ) => public,
                (CircuitOperandRole::Plaintext, CircuitValueKind::Private { .. }) => !public,
                (CircuitOperandRole::Noise, CircuitValueKind::Sampled { .. }) => true,
                (
                    CircuitOperandRole::Secret | CircuitOperandRole::Key | CircuitOperandRole::Constant,
                    CircuitValueKind::Anchored { anchor, col: named },
                ) => !public && anchor == anchors.len() && named == col,
                _ => false,
            };
            assert!(
                columns.iter().enumerate().all(fits),
                "a circuit operand holds a value its role does not allow"
            );
            assert!(
                operand.role != CircuitOperandRole::Secret || columns[0].layout.size == 1,
                "a secret key of a circuit has more than one limb"
            );
            if !public && matches!(columns[0].kind, CircuitValueKind::Anchored { .. }) {
                anchors.push(*operand);
            }
            roles[operand.start..end].fill(Some(operand.role));
            next = end;
        }
        assert!(
            internal(&values[next..]),
            "a circuit value that is not internal belongs to no operand"
        );

        let mut digits = vec![false; values.len()];
        let mut written: Vec<bool> = vec![false; values.len()];
        let is_output: Vec<bool> = {
            let mut is_output = vec![false; values.len()];
            for out in nodes.iter().filter_map(|node| node.out.value()) {
                assert!(out < values.len(), "a circuit node writes a value out of range");
                assert!(!is_output[out], "two circuit nodes write the same value");
                is_output[out] = true;
            }
            is_output
        };
        let mut degrees = Vec::with_capacity(nodes.len());
        for (i, node) in nodes.iter().enumerate() {
            assert!(
                !node.terms.is_empty() || matches!(node.out, CircuitOutput::Limbs(_)),
                "only a limb sum may be empty"
            );
            // The shape of each term is checked before an assertion infers its degree from what the terms read.
            for term in &node.terms {
                assert!(
                    (1..=2).contains(&term.factors.len()),
                    "a circuit term does not have one or two factors"
                );
                assert!(
                    term.factors.iter().all(|factor| factor.value < values.len()),
                    "a circuit term reads a value out of range"
                );
            }
            let degree = node
                .out
                .value()
                .map(|out| values[out].layout.n)
                .or_else(|| explicit.get(&i).copied())
                .unwrap_or_else(|| {
                    node.terms
                        .iter()
                        .flat_map(|term| &term.factors)
                        .map(|f| values[f.value].layout.n)
                        .max()
                        .expect("an assertion has a term of a factor")
                });
            degrees.push(degree);
            let mut base2k: Option<usize> = None;
            for term in &node.terms {
                assert!(
                    term.rotate == 0 || Rg::WIRE_TAG == Standard::WIRE_TAG,
                    "a circuit term has a monomial outside the standard ring"
                );
                for factor in &term.factors {
                    assert!(factor.galois % 2 != 0, "a circuit factor's Galois element is even");
                    assert!(
                        !is_output[factor.value] || written[factor.value],
                        "a circuit node reads the output of a later node"
                    );
                    if let Some((v, j)) = factor.rotate_by {
                        assert!(
                            Rg::WIRE_TAG == Standard::WIRE_TAG && v < digits.len() && digits[v] && j < values[v].layout.n,
                            "rotation requires a prior internal digit in the standard ring"
                        );
                    }
                    let layout: CircuitValueLayout = values[factor.value].layout;
                    assert!(
                        factor.limbs.is_none_or(|limbs| {
                            limbs.size >= 1 && limbs.start.checked_add(limbs.size).is_some_and(|end| end <= layout.size)
                        }),
                        "a circuit factor reads limbs its value does not have"
                    );
                    assert!(
                        factor.coeff.is_none_or(|coeff| coeff < layout.n && factor.galois == 1),
                        "a circuit factor reads a coefficient past the degree, or one through an automorphism"
                    );
                    assert!(
                        degree.is_multiple_of(layout.n) && (!matches!(node.out, CircuitOutput::Digits(_)) || degree == layout.n),
                        "a circuit factor has an incompatible degree"
                    );
                    assert!(
                        *base2k.get_or_insert(layout.base2k) == layout.base2k,
                        "the values a circuit node reads differ in base2k"
                    );
                }
            }
            let Some(out) = node.out.value() else {
                continue;
            };
            let layout: CircuitValueLayout = values[out].layout;
            digits[out] = matches!(node.out, CircuitOutput::Value(_))
                && values[out].kind == CircuitValueKind::Internal
                && layout.size == 1
                && node.k == layout.base2k;
            match node.out {
                CircuitOutput::Value(_) => {
                    assert!(layout.fits_precision(node.k), "a circuit node's k exceeds its output's limbs")
                }
                CircuitOutput::Limbs(_) => assert!(
                    base2k.is_none_or(|b| b == layout.base2k) && node.k == 0,
                    "a circuit node that writes limbs has another base2k than its output or a precision"
                ),
                CircuitOutput::Digits(_) => {
                    assert!(
                        matches!(node.terms.as_slice(), [t] if t.shift == 0 && t.column().is_some())
                            && base2k == Some(layout.base2k),
                        "a circuit node that writes digits does not read one value as it is, at the base2k of its output"
                    );
                    assert!(
                        node.k >= 1 && layout.size.is_multiple_of(node.k.div_ceil(layout.base2k)),
                        "a circuit node that writes digits has no digit width, or an output that is not whole digits"
                    );
                }
                CircuitOutput::Zero => unreachable!("a node with output zero writes no value"),
            }
            written[out] = true;
        }
        for ((value, role), is_output) in values.iter().zip(&roles).zip(&is_output) {
            match (value.kind, role) {
                (CircuitValueKind::Internal, _) => {
                    assert!(*is_output, "an internal circuit value is not the output of a node")
                }
                (_, Some(CircuitOperandRole::Output)) => {}
                _ => assert!(!*is_output, "an input of a circuit is the output of a node"),
            }
        }

        let mut circuit = Self {
            values: values.into(),
            operands: operands.into(),
            nodes: nodes.into(),
            masks: Default::default(),
            anchors: anchors.into(),
            degrees: degrees.into(),
            quotients: Default::default(),
            sampling_prng,
            _ring: PhantomData,
        };
        circuit.quotients = circuit.bounds(Vec::new()).0.into();
        circuit
    }

    /// The circuit, with `masks` the values its computation draws uniformly, in the order it draws them.
    ///
    /// # Panics
    ///
    /// Unless each is a [`Public`](CircuitValueKind::Public) value of the circuit that no node writes, no column of
    /// an evaluation key or of a constant, named once, at a precision of at least one bit and at most its
    /// `size * base2k`.
    pub fn with_masks(mut self, masks: Vec<CircuitMask>) -> Self {
        let (written, shared): (Vec<bool>, Vec<bool>) = (self.written(), self.shared());
        for (index, mask) in masks.iter().enumerate() {
            let value: Option<&CircuitValue> = self.values.get(mask.value);
            assert!(
                value.is_some_and(|value| value.kind == CircuitValueKind::Public) && !written[mask.value],
                "a mask of a circuit is not a public value that no node writes"
            );
            assert!(
                !shared[mask.value],
                "a mask of a circuit is a column of an evaluation key or of a constant"
            );
            assert!(
                masks[..index].iter().all(|other| other.value != mask.value),
                "a value of a circuit is a mask twice"
            );
            assert!(
                mask.k > 0 && self.values[mask.value].layout.fits_precision(mask.k),
                "a mask of a circuit has a precision of zero or past its limbs"
            );
        }
        self.masks = masks.into();
        self
    }

    /// The values the computation draws uniformly, in the order it draws them.
    pub fn masks(&self) -> &[CircuitMask] {
        &self.masks
    }

    /// Per node, the limbs of its quotient, zero for a node that rounds no product.
    ///
    /// Canonical and gadget digits are bounded by `2^(base2k - 1)`. The last live limb of a raw sample
    /// can reach `eta * 2^pad`. A limb written without carry is bounded by the sum of its terms.
    /// Propagating these bounds from the last limb bounds the carry by `h`, the quotient by `h + 1`,
    /// and `m` is the least with `h + 1 <= 2^(b * m - 2)`.
    pub(crate) fn bounds(&self, inputs: Vec<(usize, Vec<UBig>)>) -> (Vec<usize>, Vec<Vec<UBig>>) {
        let digit = |value: &CircuitValue| {
            let CircuitValueLayout { base2k, size, .. } = value.layout;
            if let CircuitValueKind::Sampled { eta, k, .. } = value.kind {
                let live = k.div_ceil(base2k);
                let pad = live * base2k - k;
                if (Noise::CenteredBinomial { eta }).binomial_in_last_limb(base2k, k) {
                    let mut bounds = vec![UBig::ZERO; size];
                    bounds[live - 1] = UBig::from(eta) << pad;
                    return bounds;
                }
            }
            vec![UBig::ONE << (base2k - 1); size]
        };
        let mut bounds: Vec<Vec<UBig>> = self.values.iter().map(digit).collect();
        // Public constants may encode integer polynomials at the consumer's
        // radix, without normalizing their coefficients.
        for op in self.operands().iter().filter(|op| op.role == CircuitOperandRole::Constant) {
            for (i, bound) in bounds.iter_mut().enumerate().skip(op.start).take(op.cols) {
                if self.values[i].kind == CircuitValueKind::Public {
                    bound.fill(UBig::ONE << 63usize);
                }
            }
        }
        for (v, limbs) in inputs {
            bounds[v] = limbs;
        }
        // The standard ring that holds a product has half the cyclotomic order of the ring for degree.
        let degree = |n: usize| (n as u128) * (Rg::CYCLOTOMIC_ORDER_FACTOR as u128) / 2;
        let mut quotients: Vec<usize> = Vec::with_capacity(self.nodes.len());
        for (index, node) in self.nodes.iter().enumerate() {
            if let CircuitOutput::Limbs(out) = node.out {
                bounds[out] = sum_bounds(
                    node,
                    &self.values,
                    &bounds,
                    degree(self.values[out].layout.n),
                    self.values[out].layout.size,
                );
            }
            let Some(CircuitValueLayout { n, base2k, size }) = self.accumulator(index) else {
                quotients.push(0);
                continue;
            };
            let sum = sum_bounds(node, &self.values, &bounds, degree(n), size);
            let h = sum
                .iter()
                .rev()
                .fold(UBig::ZERO, |h, limb| (h + limb + ((1u64 << base2k) - 1)) >> base2k);
            // The least `bits` with `h + 1 <= 2^bits`.
            let bits: usize = h.bit_len();
            let radix: usize = node.out.value().map_or(base2k, |out| self.values[out].layout.base2k);
            quotients.push((bits + 2).div_ceil(radix).max(1));
        }
        (quotients, bounds)
    }

    /// The same circuit under another name of its ring, which the caller checked.
    pub(super) fn retag<To: Ring>(self) -> Circuit<To> {
        debug_assert_eq!(Rg::WIRE_TAG, To::WIRE_TAG);
        let Self {
            values,
            operands,
            nodes,
            masks,
            anchors,
            degrees,
            quotients,
            sampling_prng,
            _ring,
        } = self;
        Circuit {
            values,
            operands,
            nodes,
            masks,
            anchors,
            degrees,
            quotients,
            sampling_prng,
            _ring: PhantomData,
        }
    }

    pub(crate) fn widths(&self) -> &Arc<[usize]> {
        &self.quotients
    }

    /// The evaluation degree of a node, including an output-free assertion.
    ///
    /// # Panics
    ///
    /// If `index` is outside [`Self::nodes`].
    pub fn node_degree(&self, index: usize) -> usize {
        *self.degrees.get(index).expect("the circuit has no such node")
    }

    /// The values in statement order, including internal values.
    pub fn values(&self) -> &[CircuitValue] {
        &self.values
    }

    /// The operands, in the order of their values.
    pub fn operands(&self) -> &[CircuitOperand] {
        &self.operands
    }

    /// The value that is column `col` of operand `index` among the operands of role `role`.
    ///
    /// # Panics
    ///
    /// If the circuit has no such column.
    pub fn column(&self, role: CircuitOperandRole, index: usize, col: usize) -> usize {
        let mut operands = self.operands.iter().filter(|operand| operand.role == role);
        let operand: &CircuitOperand = operands.nth(index).expect("the circuit has no such operand");
        assert!(col < operand.cols, "the circuit operand has no such column");
        operand.start + col
    }

    /// Per value, whether every assignment of a proof shares it: the columns of the operands of role
    /// [`Key`](CircuitOperandRole::Key), [`Constant`](CircuitOperandRole::Constant) and
    /// [`Secret`](CircuitOperandRole::Secret). No node writes them.
    pub fn shared(&self) -> Vec<bool> {
        let mut shared: Vec<bool> = vec![false; self.values.len()];
        for operand in self.operands.iter() {
            if matches!(
                operand.role,
                CircuitOperandRole::Key | CircuitOperandRole::Constant | CircuitOperandRole::Secret
            ) {
                shared[operand.start..operand.start + operand.cols].fill(true);
            }
        }
        shared
    }

    /// The nodes, in the order they are evaluated.
    pub fn nodes(&self) -> &[CircuitNode] {
        &self.nodes
    }

    /// Per value, whether a node writes it.
    pub fn written(&self) -> Vec<bool> {
        let mut written: Vec<bool> = vec![false; self.values.len()];
        for out in self.nodes.iter().filter_map(|node| node.out.value()) {
            written[out] = true;
        }
        written
    }

    /// The layout of the accumulator of node `node`, `None` for a node that rounds no product: its degree, the radix
    /// width of the values the node reads, and the limbs its terms reach, as the documentation of the type defines
    /// the accumulator.
    ///
    /// # Panics
    ///
    /// If `node` is not a node of the circuit.
    pub fn accumulator(&self, node: usize) -> Option<CircuitValueLayout> {
        let (base2k, extent) = self.accumulator_extent(node)?;
        Some(CircuitValueLayout {
            n: self.node_degree(node),
            base2k,
            size: usize::try_from(extent.max(1)).expect("the limbs of an accumulator fit a word"),
        })
    }

    /// Radix and signed exclusive end before reserving a limb for an empty sum.
    pub(crate) fn accumulator_extent(&self, node: usize) -> Option<(usize, i128)> {
        let node = self.nodes.get(node).expect("the circuit has no such node");
        if !node.has_product() {
            return None;
        }
        let layout = |factor: &CircuitFactor| self.values[factor.value].layout;
        let base2k = layout(&node.terms[0].factors[0]).base2k;
        let read = |factor: &CircuitFactor| factor.limbs.map_or(layout(factor).size, |limbs| limbs.size) as i128;
        // A term of two factors of `a` and `b` limbs reaches limb `a + b - 1 - q`, and one of `a` limbs `a - 1 - q`.
        let limbs =
            |term: &CircuitTerm| term.factors.iter().map(read).sum::<i128>() - term.shift.div_euclid(base2k as i64) as i128;
        Some((base2k, node.terms.iter().map(limbs).max()?))
    }

    /// Products in statement order, with the indices needed by capture and proving.
    /// Assign these slots before execution. Even independent products report in this order.
    pub fn product_slots(&self) -> impl Iterator<Item = CircuitProduct> + '_ {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| node.has_product())
            .enumerate()
            .map(|(slot, (node, constraint))| CircuitProduct {
                slot,
                node,
                output: constraint.out.value(),
            })
    }

    /// The node indices of [`Self::product_slots`], in order.
    pub fn products(&self) -> Vec<usize> {
        self.product_slots().map(|product| product.node).collect()
    }

    /// The layout of the quotient of node `node`, `None` for a node that rounds no product: its degree, the radix width
    /// of its output, that of the values it reads when its output is [`Zero`](CircuitOutput::Zero), and the limbs
    /// that hold the quotient of any sum of the node, as the documentation of the type defines the quotient.
    ///
    /// The limbs follow from the circuit alone, with every limb a node reads within the digits of its radix width,
    /// `[-2^(base2k - 1), 2^(base2k - 1)]` for canonical and gadget digits, within the scaled support
    /// for a raw binomial sample, at most `2^63` in magnitude for a column of a constant, and a limb a
    /// node writes without carry within the sum of what its terms put there.
    /// For a block in a chain use [`crate::CircuitChain::quotient`] to include incoming wire bounds.
    ///
    /// # Panics
    ///
    /// If `node` is not a node of the circuit.
    pub fn quotient(&self, node: usize) -> Option<CircuitValueLayout> {
        self.quotient_with_widths(node, self.widths())
    }

    pub(crate) fn quotient_with_widths(&self, node: usize, widths: &[usize]) -> Option<CircuitValueLayout> {
        let CircuitValueLayout { n, base2k, .. } = self.accumulator(node)?;
        let radix: usize = self.nodes[node]
            .out
            .value()
            .map_or(base2k, |out| self.values[out].layout.base2k);
        Some(CircuitValueLayout {
            n,
            base2k: radix,
            size: widths[node],
        })
    }

    /// The layout of the remainder of node `node`, `None` for a node that rounds no product and for one whose rounding
    /// drops no bit: its degree, the radix width of the values it reads, and the limbs of its sum from the one
    /// that holds its precision down, as the documentation of the type defines the remainder.
    ///
    /// # Panics
    ///
    /// If `node` is not a node of the circuit.
    pub fn remainder(&self, node: usize) -> Option<CircuitValueLayout> {
        let CircuitValueLayout { n, base2k, size } = self.accumulator(node)?;
        let size: usize = rounding_remainder_size(self.nodes[node].k, 0, size, base2k);
        (size != 0).then_some(CircuitValueLayout { n, base2k, size })
    }

    /// The [`Sampled`](CircuitValueKind::Sampled) values, in order.
    pub fn sampled(&self) -> Vec<usize> {
        let sampled = |value: &usize| matches!(self.values[*value].kind, CircuitValueKind::Sampled { .. });
        (0..self.values.len()).filter(sampled).collect()
    }

    /// Whether the circuit has a secret input: a secret key, a private value or a sampled value. An anchored
    /// evaluation key or constant may be secret too, which the circuit does not tell.
    pub(crate) fn secret(&self) -> bool {
        let hidden = |value: &CircuitValue| {
            matches!(
                value.kind,
                CircuitValueKind::Private { .. } | CircuitValueKind::Sampled { .. }
            )
        };
        self.kind() == ProofKind::Encryption || self.values.iter().any(hidden)
    }

    /// The anchored operands, in anchor order: the secret keys, and the evaluation keys and the constants the
    /// verifier holds an anchor to.
    pub fn anchors(&self) -> &[CircuitOperand] {
        &self.anchors
    }

    /// Layouts of the columns of anchor `anchor`, the columns of the anchored operand of that index, in order.
    ///
    /// # Panics
    ///
    /// If `anchor` is not an anchor of the circuit.
    pub fn anchor_layouts(&self, anchor: usize) -> Vec<CircuitValueLayout> {
        let operand: &CircuitOperand = self.anchors.get(anchor).expect("anchor out of range");
        let columns: &[CircuitValue] = &self.values[operand.start..operand.start + operand.cols];
        columns.iter().map(|column| column.layout).collect()
    }

    /// [`ProofKind::Encryption`] when the circuit has a secret key, [`ProofKind::Circuit`] otherwise.
    pub fn kind(&self) -> ProofKind {
        let secret = |operand: &CircuitOperand| operand.role == CircuitOperandRole::Secret;
        match self.operands.iter().any(secret) {
            true => ProofKind::Encryption,
            false => ProofKind::Circuit,
        }
    }

    /// The canonical bytes of the circuit: equal circuits, and only they, give equal bytes.
    ///
    /// Little-endian 64-bit words give `VHECIRC2`, the ring's wire tag, value, operand and node counts, then per value
    /// its layout (`n`, `base2k`, `size`), its kind's tag and the kind's three fields, zero when absent: `Public` 0;
    /// `Anchored` 1, the anchor and the column; `Private` 2, `k` and the bound plus one, zero for none; `Internal` 3;
    /// `Sampled` 5, `k`, `eta` and the PRNG. Then per operand
    /// its role, first value and column count, then per node `k`, the output's tag (zero for `Zero`, one for
    /// `Value`, two for `Limbs`, three for `Digits`) and index, the term count, and per term `coeff`, `shift`,
    /// `rotate`, the factor count
    /// and each factor's value, Galois element, first limb and limb count (zero for every limb) and coefficient plus
    /// one (zero for none). Every circuit ends with the mask count and each mask's value and precision.
    /// A selected rotation prefixes the odd Galois element with zero and the value and coefficient indices.
    /// For a zero assertion the output index holds its explicit ambient degree, or zero when a factor has that degree.
    pub fn encoding(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.write_encoding(&mut |part: &[u8]| bytes.extend_from_slice(part));
        bytes
    }

    /// Hands `out` the bytes of [`Self::encoding`], one part after the other.
    pub(super) fn write_encoding(&self, out: &mut dyn FnMut(&[u8])) {
        let mut words = |fields: &[u64]| {
            for word in fields {
                out(&word.to_le_bytes());
            }
        };
        words(&[
            Self::ENCODING_MARKER,
            Rg::WIRE_TAG as u64,
            self.values.len() as u64,
            self.operands.len() as u64,
            self.nodes.len() as u64,
        ]);
        for value in self.values.iter() {
            let (tag, a, b, c): (u64, u64, u64, u64) = match value.kind {
                CircuitValueKind::Public => (0, 0, 0, 0),
                CircuitValueKind::Anchored { anchor, col } => (1, anchor as u64, col as u64, 0),
                CircuitValueKind::Private { k, bound } => (2, k as u64, bound.map_or(0, |bound| bound + 1), 0),
                CircuitValueKind::Internal => (3, 0, 0, 0),
                // Tag 4 is reserved.
                CircuitValueKind::Sampled { prng, eta, k } => (5, k as u64, eta as u64, prng as u64),
            };
            words(&[
                value.layout.n as u64,
                value.layout.base2k as u64,
                value.layout.size as u64,
                tag,
                a,
                b,
                c,
            ]);
        }
        for operand in self.operands.iter() {
            words(&[operand.role as u64, operand.start as u64, operand.cols as u64]);
        }
        for (i, node) in self.nodes.iter().enumerate() {
            let (tag, out): (u64, u64) = match node.out {
                CircuitOutput::Zero => {
                    let n = self.node_degree(i);
                    let inferred = node
                        .terms
                        .iter()
                        .flat_map(|t| &t.factors)
                        .any(|f| self.values[f.value].layout.n == n);
                    (0, if inferred { 0 } else { n as u64 })
                }
                CircuitOutput::Value(out) => (1, out as u64),
                CircuitOutput::Limbs(out) => (2, out as u64),
                CircuitOutput::Digits(out) => (3, out as u64),
            };
            words(&[node.k as u64, tag, out, node.terms.len() as u64]);
            for term in &node.terms {
                words(&[
                    term.coeff as u64,
                    term.shift as u64,
                    term.rotate as u64,
                    term.factors.len() as u64,
                ]);
                for factor in &term.factors {
                    let (start, size): (usize, usize) = factor.limbs.map_or((0, 0), |limbs| (limbs.start, limbs.size));
                    words(&[factor.value as u64]);
                    if let Some((v, i)) = factor.rotate_by {
                        words(&[0, v as u64, i as u64]);
                    }
                    words(&[
                        factor.galois as u64,
                        start as u64,
                        size as u64,
                        factor.coeff.map_or(0, |coeff| coeff as u64 + 1),
                    ]);
                }
            }
        }
        words(&[self.masks.len() as u64]);
        for mask in self.masks.iter() {
            words(&[mask.value as u64, mask.k as u64]);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::test_suite::assert_refusal;
    use poulpy_hal::layouts::ConjugateInvariant;

    use super::*;

    const LAYOUT: CircuitValueLayout = CircuitValueLayout {
        n: 8,
        base2k: 12,
        size: 3,
    };

    /// The one limb of a secret column.
    const SECRET_LAYOUT: CircuitValueLayout = CircuitValueLayout { size: 1, ..LAYOUT };

    fn value(kind: CircuitValueKind) -> CircuitValue {
        let layout: CircuitValueLayout = match kind {
            CircuitValueKind::Anchored { .. } => SECRET_LAYOUT,
            _ => LAYOUT,
        };
        CircuitValue { layout, kind }
    }

    fn sampled(eta: usize, k: usize) -> CircuitValueKind {
        CircuitValueKind::Sampled {
            prng: PRNGId::ChaCha8,
            eta,
            k,
        }
    }

    fn operand(role: CircuitOperandRole, start: usize, cols: usize) -> CircuitOperand {
        CircuitOperand { role, start, cols }
    }

    fn term(values: &[usize]) -> CircuitTerm {
        CircuitTerm {
            coeff: 1,
            shift: 0,
            rotate: 0,
            factors: values.iter().map(|&value| CircuitFactor::new(value)).collect(),
        }
    }

    /// `v2 = canon(v0 * v1)` and `v3 = canon(v2)`, with `v0` an input, `v1` an evaluation key, `v2` internal and
    /// `v3` an output, all of [`LAYOUT`].
    fn evaluation_circuit() -> Parts {
        let layout = |kind: CircuitValueKind| CircuitValue { layout: LAYOUT, kind };
        let values = vec![
            layout(CircuitValueKind::Public),
            layout(CircuitValueKind::Public),
            layout(CircuitValueKind::Internal),
            layout(CircuitValueKind::Public),
        ];
        let operands = vec![
            operand(CircuitOperandRole::Input, 0, 1),
            operand(CircuitOperandRole::Key, 1, 1),
            operand(CircuitOperandRole::Output, 3, 1),
        ];
        let nodes = vec![
            CircuitNode {
                terms: vec![term(&[0, 1])],
                k: 36,
                out: CircuitOutput::Value(2),
            },
            CircuitNode {
                terms: vec![term(&[2])],
                k: 36,
                out: CircuitOutput::Value(3),
            },
        ];
        (values, operands, nodes)
    }

    type Parts = (Vec<CircuitValue>, Vec<CircuitOperand>, Vec<CircuitNode>);

    /// `v2 = canon(v0 * v1)`, `v3 = canon(v2 + v4)`, with `v0` an input, `v1` a secret, `v2` internal, `v3` an
    /// output and `v4` a noise.
    fn encryption_circuit() -> Parts {
        let values = vec![
            value(CircuitValueKind::Public),
            value(CircuitValueKind::Anchored { anchor: 0, col: 0 }),
            value(CircuitValueKind::Internal),
            value(CircuitValueKind::Public),
            value(sampled(21, 30)),
        ];
        let operands = vec![
            operand(CircuitOperandRole::Input, 0, 1),
            operand(CircuitOperandRole::Secret, 1, 1),
            operand(CircuitOperandRole::Output, 3, 1),
            operand(CircuitOperandRole::Noise, 4, 1),
        ];
        let nodes = vec![
            CircuitNode {
                terms: vec![term(&[0, 1])],
                k: 36,
                out: CircuitOutput::Value(2),
            },
            CircuitNode {
                terms: vec![term(&[2]), term(&[4])],
                k: 30,
                out: CircuitOutput::Value(3),
            },
        ];
        (values, operands, nodes)
    }

    fn build((values, operands, nodes): Parts) -> Circuit {
        Circuit::new(values, operands, nodes)
    }

    #[test]
    fn test_circuit_with_masks() {
        let mask = |&(value, k): &(usize, usize)| CircuitMask { value, k };
        let masked =
            |masks: &[(usize, usize)]| -> Circuit { build(encryption_circuit()).with_masks(masks.iter().map(mask).collect()) };
        assert!(build(encryption_circuit()).masks().is_empty());
        assert_eq!(masked(&[(0, 30)]).masks(), [mask(&(0, 30))]);

        // That a value is a mask, and its precision, are part of the statement.
        let encodings: [Vec<u8>; 3] = [masked(&[]), masked(&[(0, 30)]), masked(&[(0, 36)])].map(|circuit| circuit.encoding());
        assert_eq!(encodings[0], build(encryption_circuit()).encoding());
        for (index, encoding) in encodings.iter().enumerate() {
            assert!(encodings[index + 1..].iter().all(|other| encoding != other));
        }

        // A secret, an internal value, the output of a node, a noise and a value the circuit does not have are no
        // masks, nor is a column of an evaluation key, a value is a mask once, and its precision has a bit and lies
        // within its limbs.
        for value in 1..=5 {
            assert_refusal("a mask of a circuit is not a public value that no node writes", || {
                masked(&[(value, 12)])
            });
        }
        let keyed = |value: usize| build(evaluation_circuit()).with_masks(vec![mask(&(value, 12))]);
        assert_eq!(keyed(0).masks().len(), 1);
        assert_refusal(
            "a mask of a circuit is a column of an evaluation key or of a constant",
            || keyed(1),
        );
        assert_refusal("a value of a circuit is a mask twice", || masked(&[(0, 30), (0, 30)]));
        for k in [0, 37] {
            assert_refusal("a mask of a circuit has a precision of zero or past its limbs", || {
                masked(&[(0, k)])
            });
        }
        masked(&[(0, 1)]);
        masked(&[(0, 36)]);
    }

    #[test]
    fn test_circuit_index_refusals() {
        let c = build(evaluation_circuit());
        let index = c.nodes().len();
        let missing = "the circuit has no such node";
        assert_refusal(missing, || c.node_degree(index));
        assert_refusal(missing, || c.accumulator(index));
        assert_refusal(missing, || c.quotient(index));
        assert_refusal(missing, || c.remainder(index));
        assert_refusal("anchor out of range", || c.anchor_layouts(0));
        assert_refusal("the circuit has no such operand", || {
            c.column(CircuitOperandRole::Input, 1, 0)
        });
        assert_refusal("the circuit operand has no such column", || {
            c.column(CircuitOperandRole::Input, 0, 1)
        });
    }

    #[test]
    fn test_circuit_kind_anchors_and_operands() {
        let parts: Parts = encryption_circuit();
        let circuit: Circuit = build(parts.clone());
        assert_eq!(circuit.kind(), ProofKind::Encryption);
        assert_eq!(circuit.anchors(), &[parts.1[1]]);
        assert_eq!(circuit.anchor_layouts(0), vec![SECRET_LAYOUT]);
        assert_eq!(circuit.operands(), parts.1);
        assert_eq!(circuit.column(CircuitOperandRole::Noise, 0, 0), 4);
        assert_eq!(circuit.shared(), [false, true, false, false, false]);
        assert_eq!(circuit.written(), [false, false, true, true, false]);

        let public: Circuit = Circuit::new(
            vec![value(CircuitValueKind::Public), value(CircuitValueKind::Public)],
            vec![
                operand(CircuitOperandRole::Key, 0, 1),
                operand(CircuitOperandRole::Output, 1, 1),
            ],
            vec![CircuitNode {
                terms: vec![term(&[0])],
                k: 36,
                out: CircuitOutput::Value(1),
            }],
        );
        assert_eq!(public.kind(), ProofKind::Circuit);
        assert!(public.anchors().is_empty());

        // A hidden plaintext alone does not make an encryption proof.
        let (mut values, mut operands, nodes) = encryption_circuit();
        values[1] = value(CircuitValueKind::Private { k: 36, bound: None });
        operands[1].role = CircuitOperandRole::Plaintext;
        assert_eq!(build((values, operands, nodes)).kind(), ProofKind::Circuit);
    }

    #[test]
    fn test_circuit_new_operand_columns() {
        // An input of two columns and an output written by one node per column.
        let parts = || -> Parts {
            let node = |value: usize| CircuitNode {
                terms: vec![term(&[value])],
                k: 36,
                out: CircuitOutput::Value(value + 2),
            };
            (
                vec![value(CircuitValueKind::Public); 4],
                vec![
                    operand(CircuitOperandRole::Input, 0, 2),
                    operand(CircuitOperandRole::Output, 2, 2),
                ],
                vec![node(0), node(1)],
            )
        };
        build(parts());

        let refused = |message, alter: &dyn Fn(&mut Parts)| {
            let mut parts = parts();
            alter(&mut parts);
            assert_refusal(message, || build(parts));
        };
        let invalid = "a circuit operand has no column or reaches past the values";
        let unassigned = "a circuit value that is not internal belongs to no operand";
        refused("the columns of a circuit operand differ in layout", &|parts| {
            parts.0[1].layout.size = 2
        });
        refused(invalid, &|parts| parts.1[1].cols = 3);
        refused(invalid, &|parts| parts.1[0].cols = 0);
        refused("the operands of a circuit overlap or are out of order", &|parts| {
            parts.1[0].cols = 3
        });
        refused(unassigned, &|parts| parts.1.swap(0, 1));
        refused(unassigned, &|parts| parts.1.truncate(1));
        refused("an input of a circuit is the output of a node", &|parts| {
            parts.1[1].role = CircuitOperandRole::Key
        });
    }

    #[test]
    fn test_circuit_new_key_and_constant_kinds() {
        let role_error = "a circuit operand holds a value its role does not allow";
        // An anchored evaluation key keeps its limbs, is an anchor of the circuit and makes no encryption proof.
        for role in [CircuitOperandRole::Key, CircuitOperandRole::Constant] {
            let (mut values, mut operands, nodes) = evaluation_circuit();
            operands[1].role = role;
            let public: Circuit = build((values.clone(), operands.clone(), nodes.clone()));
            assert!(public.anchors().is_empty());
            let expected = if role == CircuitOperandRole::Constant {
                63
            } else {
                LAYOUT.base2k - 1
            };
            assert_eq!(public.bounds(Vec::new()).1[1], vec![UBig::ONE << expected; LAYOUT.size]);
            assert_eq!(public.shared(), [false, true, false, false]);

            values[1].kind = CircuitValueKind::Anchored { anchor: 0, col: 0 };
            let anchored: Circuit = build((values.clone(), operands.clone(), nodes.clone()));
            assert_eq!(anchored.anchors(), &[operands[1]]);
            assert_eq!(anchored.anchor_layouts(0), vec![LAYOUT]);
            assert_eq!(anchored.kind(), ProofKind::Circuit);
            assert_ne!(anchored.encoding(), public.encoding());

            values[1].kind = CircuitValueKind::Anchored { anchor: 1, col: 0 };
            assert_refusal(role_error, || build((values.clone(), operands.clone(), nodes.clone())));
            values[1].kind = CircuitValueKind::Private { k: 36, bound: None };
            assert_refusal(role_error, || build((values, operands, nodes)));
        }

        // Its columns are all public or all anchored, and the anchors count every anchored operand, in order.
        let (mut values, mut operands, mut nodes) = encryption_circuit();
        values.extend([value(CircuitValueKind::Public); 2]);
        operands.push(operand(CircuitOperandRole::Key, 5, 2));
        nodes[1].terms.push(term(&[5, 6]));
        build((values.clone(), operands.clone(), nodes.clone()));
        values[5].kind = CircuitValueKind::Anchored { anchor: 1, col: 0 };
        assert_refusal(role_error, || build((values.clone(), operands.clone(), nodes.clone())));
        values[6].kind = CircuitValueKind::Anchored { anchor: 1, col: 1 };
        let circuit: Circuit = build((values, operands.clone(), nodes));
        assert_eq!(circuit.anchors(), &[operands[1], operands[4]]);
        assert_eq!(circuit.anchor_layouts(1), vec![LAYOUT; 2]);
        assert_eq!(circuit.kind(), ProofKind::Encryption);
    }

    #[test]
    fn test_circuit_new_factor_windows() {
        let with = |factor: CircuitFactor| -> Parts {
            let (values, operands, mut nodes) = evaluation_circuit();
            nodes[0].terms[0].factors[0] = factor;
            (values, operands, nodes)
        };
        let whole = CircuitFactor::new(0);
        for factor in [
            whole.limbs(0, 3),
            whole.limbs(2, 1),
            whole.limbs(1, 2).galois(5),
            whole.coeff(7),
        ] {
            build(with(factor));
        }
        for factor in [
            whole.limbs(0, 0),
            whole.limbs(3, 1),
            whole.limbs(1, 3),
            whole.limbs(usize::MAX, 2),
        ] {
            assert_refusal("a circuit factor reads limbs its value does not have", || build(with(factor)));
        }
        for factor in [whole.coeff(8), whole.coeff(0).galois(3)] {
            assert_refusal(
                "a circuit factor reads a coefficient past the degree, or one through an automorphism",
                || build(with(factor)),
            );
        }
    }

    #[test]
    fn test_circuit_new_bound_and_term_refusals() {
        let private = |bound: u64| {
            let value = value(CircuitValueKind::Private {
                k: 36,
                bound: Some(bound),
            });
            build((vec![value], vec![operand(CircuitOperandRole::Plaintext, 0, 1)], vec![]))
        };
        private((1 << 63) - 1);
        assert_refusal("a private circuit value's bound is not below 2^63", || private(1 << 63));

        let refused = |message, alter: &dyn Fn(&mut Parts)| {
            let mut parts = evaluation_circuit();
            alter(&mut parts);
            assert_refusal(message, || build(parts));
        };
        let empty = "a circuit term does not have one or two factors";
        let range = "a circuit term reads a value out of range";
        refused("a circuit node writes a value out of range", &|parts| {
            parts.2[1].out = CircuitOutput::Value(7)
        });
        refused("only a limb sum may be empty", &|parts| parts.2[1].terms.clear());
        refused(range, &|parts| parts.2[1].terms[0].factors[0].value = 9);
        refused(empty, &|parts| parts.2[1].terms[0].factors.clear());
        refused(empty, &|parts| parts.2[0].terms[0].factors.push(CircuitFactor::new(0)));
        refused("a circuit factor's Galois element is even", &|parts| {
            parts.2[1].terms[0].factors[0].galois = 2
        });
        // An assertion infers its degree from what its terms read, after their shape is checked.
        for (message, factors) in [(range, vec![CircuitFactor::new(9)]), (empty, vec![])] {
            refused(message, &|parts| {
                parts.2[1].out = CircuitOutput::Zero;
                parts.2[1].terms[0].factors = factors.clone();
            });
        }
    }

    #[test]
    fn test_circuit_new_selected_rotations() {
        let with = |v, j| {
            let (mut values, operands, mut nodes) = evaluation_circuit();
            values[2].layout.size = 1;
            nodes[0].k = values[2].layout.base2k;
            nodes[1].terms[0].factors[0].rotate_by = Some((v, j));
            (values, operands, nodes)
        };
        let a = build(with(2, 0));
        assert_ne!(a.encoding(), build(with(2, 1)).encoding());
        let error = "rotation requires a prior internal digit in the standard ring";
        for (value, coefficient) in [(2, LAYOUT.n), (0, 0), (3, 0), (usize::MAX, 0)] {
            assert_refusal(error, || build(with(value, coefficient)));
        }
        let mut future = with(2, 0);
        future.2[0].terms[0].factors[0].rotate_by = Some((2, 0));
        assert_refusal(error, || build(future));
    }

    #[test]
    fn test_circuit_new_monomial_ring_refusal() {
        let (values, operands, mut nodes) = evaluation_circuit();
        nodes[1].terms[0].rotate = -3;
        build((values.clone(), operands.clone(), nodes.clone()));
        assert_refusal("a circuit term has a monomial outside the standard ring", || {
            Circuit::<ConjugateInvariant>::new(values, operands, nodes)
        });
    }

    #[test]
    fn test_circuit_new_limbs_nodes() {
        let limbs = || -> Parts {
            let (values, operands, mut nodes) = evaluation_circuit();
            nodes[1] = CircuitNode {
                terms: vec![term(&[2]), term(&[0])],
                k: 0,
                out: CircuitOutput::Limbs(3),
            };
            (values, operands, nodes)
        };
        let circuit: Circuit = build(limbs());
        assert_eq!(circuit.written(), [false, false, true, true]);

        let altered = |alter: &dyn Fn(&mut Parts)| {
            let mut parts: Parts = limbs();
            alter(&mut parts);
            build(parts)
        };
        altered(&|parts| parts.2[1].terms[0] = term(&[2, 0]));
        altered(&|parts| parts.0[3].layout.n = 16);
        let invalid = "a circuit node that writes limbs has another base2k than its output or a precision";
        assert_refusal(invalid, || altered(&|parts| parts.2[1].k = 36));
        assert_refusal(invalid, || altered(&|parts| parts.0[3].layout.base2k = 10));
        assert_refusal("a circuit factor has an incompatible degree", || {
            altered(&|parts| parts.0[3].layout.n = 4)
        });
        assert_refusal("two circuit nodes write the same value", || {
            altered(&|parts| parts.2[0].out = CircuitOutput::Value(3))
        });
        let c = Circuit::<Standard>::new(
            vec![CircuitValue {
                layout: CircuitValueLayout {
                    n: 8,
                    size: 1,
                    base2k: 8,
                },
                kind: CircuitValueKind::Public,
            }],
            vec![CircuitOperand {
                role: CircuitOperandRole::Input,
                start: 0,
                cols: 1,
            }],
            vec![CircuitNode {
                terms: vec![term(&[0])],
                k: 8,
                out: CircuitOutput::Zero,
            }],
        );
        let words = [
            u64::from_le_bytes(*b"VHECIRC2"),
            0,
            1,
            1,
            1,
            8,
            8,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            8,
            0,
            0,
            1,
            1,
            0,
            0,
            1,
            0,
            1,
            0,
            0,
            0,
            0, // No masks.
        ];
        assert_eq!(c.encoding(), words.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>());
    }

    #[test]
    fn test_circuit_new_digits_nodes() {
        let digits = |k: usize, size: usize| -> Parts {
            let (mut values, operands, mut nodes) = evaluation_circuit();
            values[3].layout.size = size;
            nodes[1] = CircuitNode {
                terms: vec![term(&[2])],
                k,
                out: CircuitOutput::Digits(3),
            };
            (values, operands, nodes)
        };
        // Digits of one limb, of three, and of two limbs that are not whole: 18 bits at a radix of 12.
        for (k, size) in [(12, 3), (36, 3), (18, 4), (30, 6)] {
            let circuit: Circuit = build(digits(k, size));
            assert_eq!(circuit.written(), [false, false, true, true]);
            assert_ne!(circuit.encoding(), build(digits(k - 1, size)).encoding());
        }
        let width = "a circuit node that writes digits has no digit width, or an output that is not whole digits";
        assert_refusal(width, || build(digits(18, 3)));
        assert_refusal(width, || build(digits(0, 3)));
        let refused = |alter: &dyn Fn(&mut Parts)| {
            let mut parts = digits(18, 4);
            alter(&mut parts);
            assert_refusal(
                "a circuit node that writes digits does not read one value as it is, at the base2k of its output",
                || build(parts),
            );
        };
        refused(&|parts| parts.2[1].terms.push(term(&[0])));
        refused(&|parts| parts.2[1].terms[0] = term(&[2, 0]));
        refused(&|parts| parts.2[1].terms[0].coeff = 2);
        refused(&|parts| parts.2[1].terms[0].shift = 12);
        refused(&|parts| parts.2[1].terms[0].rotate = 1);
        refused(&|parts| parts.2[1].terms[0].factors[0].galois = 3);
        refused(&|parts| parts.2[1].terms[0].factors[0].coeff = Some(0));
        refused(&|parts| parts.0[3].layout.base2k = 10);
        let mut window = digits(18, 4);
        window.2[1].terms[0].factors[0] = CircuitFactor::new(2).limbs(0, 2);
        build(window);
    }

    #[test]
    fn test_product_slots_preserve_statement_order() {
        let (values, operands, mut nodes) = evaluation_circuit();
        nodes.push(CircuitNode {
            out: CircuitOutput::Zero,
            ..nodes[0].clone()
        });
        let circuit = build((values.clone(), operands.clone(), nodes.clone()));
        // The assertion reads only inputs, so it could run first. Its position still identifies the statement.
        nodes.rotate_right(1);
        let reordered = build((values, operands, nodes));
        assert_ne!(circuit.encoding(), reordered.encoding());
        assert_eq!(reordered.product_slots().next().unwrap().output, None);
        assert_eq!(circuit.products(), [0, 2]);
        assert_eq!(
            circuit.product_slots().collect::<Vec<_>>(),
            [
                CircuitProduct {
                    slot: 0,
                    node: 0,
                    output: Some(2)
                },
                CircuitProduct {
                    slot: 1,
                    node: 2,
                    output: None
                },
            ]
        );
    }

    #[test]
    fn test_circuit_accumulator() {
        let (values, operands, mut nodes) = evaluation_circuit();
        let circuit: Circuit = build((values.clone(), operands.clone(), nodes.clone()));
        // Limbs `i` and `l` of two values of three limbs meet at limb `i + l + 1`.
        assert_eq!(circuit.accumulator(0), Some(CircuitValueLayout { size: 6, ..LAYOUT }));
        assert_eq!(circuit.accumulator(1), None);

        // A shift of one limb, a window of one limb, and a term of one factor that reaches further.
        nodes[0].terms[0].shift = 12;
        nodes[0].terms[0].factors[0] = CircuitFactor::new(0).limbs(2, 1);
        let circuit: Circuit = build((values.clone(), operands.clone(), nodes.clone()));
        assert_eq!(circuit.accumulator(0), Some(CircuitValueLayout { size: 3, ..LAYOUT }));
        nodes[0].terms[0].shift = 13;
        nodes[0].terms.push(CircuitTerm {
            shift: -12,
            ..term(&[1])
        });
        let circuit: Circuit = build((values, operands, nodes));
        assert_eq!(circuit.accumulator(0), Some(CircuitValueLayout { size: 4, ..LAYOUT }));
    }

    /// One limb of [`LAYOUT`].
    const LIMB: CircuitValueLayout = CircuitValueLayout { size: 1, ..LAYOUT };

    /// `v2 = canon(coeff * 2^shift * v0 * v1)` at precision `k`, with `v0` an input and `v1` an evaluation key of
    /// one limb each, the key read as `key`, and `v2` an output of `out`.
    fn product_circuit(coeff: i64, shift: i64, key: CircuitFactor, k: usize, out: CircuitValueLayout) -> Parts {
        let public = |layout: CircuitValueLayout| CircuitValue {
            layout,
            kind: CircuitValueKind::Public,
        };
        let operands = vec![
            operand(CircuitOperandRole::Input, 0, 1),
            operand(CircuitOperandRole::Key, 1, 1),
            operand(CircuitOperandRole::Output, 2, 1),
        ];
        let product = CircuitTerm {
            coeff,
            shift,
            rotate: 0,
            factors: vec![CircuitFactor::new(0), key],
        };
        let nodes = vec![CircuitNode {
            terms: vec![product],
            k,
            out: CircuitOutput::Value(2),
        }];
        (vec![public(LIMB), public(LIMB), public(out)], operands, nodes)
    }

    #[test]
    fn test_circuit_quotient() {
        let limbs = |circuit: &Circuit, node: usize| circuit.quotient(node).map(|quotient| (quotient.base2k, quotient.size));
        let of = |parts: Parts| limbs(&build(parts), 0);
        let product = |coeff: i64, shift: i64| product_circuit(coeff, shift, CircuitFactor::new(1), 12, LIMB);

        // Two limbs within 2^11 meet at limb 1 through the 8 terms of a product of degree 8: a word within
        // `coeff * 8 * 2^22`, so a sum within `h = 2 * coeff`. The quotient is within `h + 1` and its limbs hold two
        // bits more than `h`: one limb of 12 bits up to `h = 1023`, two from `h = 1024`.
        assert_eq!((of(product(511, 0)), of(product(512, 0))), (Some((12, 1)), Some((12, 2))));
        assert_eq!((of(product(-511, 0)), of(product(-512, 0))), (Some((12, 1)), Some((12, 2))));
        // The bits of a shift weigh as a coefficient does, and its limbs move the product: at limb 0 the sum is
        // within `h = coeff * 2^13`, on two limbs up to 22 bits.
        assert_eq!((of(product(63, 3)), of(product(64, 3))), (Some((12, 1)), Some((12, 2))));
        assert_eq!((of(product(511, 12)), of(product(512, 12))), (Some((12, 2)), Some((12, 3))));
        // A factor that reads a coefficient is a constant, and its product has one term: `h = ceil(coeff / 4)`.
        let constant = |coeff: i64| product_circuit(coeff, 0, CircuitFactor::new(1).coeff(0), 12, LIMB);
        assert_eq!((of(constant(4092)), of(constant(4093))), (Some((12, 1)), Some((12, 2))));
        // The conjugate-invariant ring of degree 8 multiplies in the standard ring of degree 16: `h = 4 * coeff`.
        let invariant = |coeff: i64| {
            let (values, operands, nodes) = product(coeff, 0);
            let circuit = Circuit::<ConjugateInvariant>::new(values, operands, nodes);
            circuit.quotient(0).map(|quotient| quotient.size)
        };
        assert_eq!((invariant(255), invariant(256)), (Some(1), Some(2)));

        // The quotient is at the radix width of the output, 13 bits on three limbs of 5, and at that of the values
        // read when the node states an integer.
        let narrow = CircuitValueLayout {
            base2k: 5,
            size: 3,
            ..LAYOUT
        };
        let (values, operands, mut nodes) = product_circuit(512, 0, CircuitFactor::new(1), 12, narrow);
        assert_eq!(of((values.clone(), operands.clone(), nodes.clone())), Some((5, 3)));
        nodes[0].out = CircuitOutput::Zero;
        assert_eq!(of((values, operands, nodes)), Some((12, 2)));

        // A term of one factor adds the limbs it reads where its shift puts them: limb 1 of two, within
        // `coeff * 2^11`, lands on limb 0, above the `2^13` the product carries there, so `h = ceil(2 + coeff / 2)`.
        let shifted = |coeff: i64| {
            let (mut values, mut operands, mut nodes) = product(1, 0);
            values.insert(
                2,
                CircuitValue {
                    layout: CircuitValueLayout { size: 2, ..LAYOUT },
                    kind: CircuitValueKind::Public,
                },
            );
            operands[2] = operand(CircuitOperandRole::Plaintext, 2, 1);
            operands.push(operand(CircuitOperandRole::Output, 3, 1));
            nodes[0].out = CircuitOutput::Value(3);
            nodes[0].terms.push(CircuitTerm {
                coeff,
                shift: 12,
                ..term(&[2])
            });
            (values, operands, nodes)
        };
        assert_eq!((of(shifted(2042)), of(shifted(2043))), (Some((12, 1)), Some((12, 2))));

        // A limb a node writes without carry is within the sum of its terms: twice a limb is within 2^12, and its
        // product by a limb within `coeff * 8 * 2^23`, so `h = 4 * coeff`.
        let doubled = |coeff: i64| {
            let (mut values, mut operands, mut nodes) = product(coeff, 0);
            values.insert(
                2,
                CircuitValue {
                    layout: LIMB,
                    kind: CircuitValueKind::Internal,
                },
            );
            operands[2] = operand(CircuitOperandRole::Output, 3, 1);
            nodes[0].terms[0].factors[0] = CircuitFactor::new(2);
            nodes[0].out = CircuitOutput::Value(3);
            nodes.insert(
                0,
                CircuitNode {
                    terms: vec![CircuitTerm { coeff: 2, ..term(&[0]) }],
                    k: 0,
                    out: CircuitOutput::Limbs(2),
                },
            );
            let circuit: Circuit = build((values, operands, nodes));
            (limbs(&circuit, 0), limbs(&circuit, 1))
        };
        assert_eq!((doubled(255), doubled(256)), ((None, Some((12, 1))), (None, Some((12, 2)))));
    }

    #[test]
    fn test_circuit_remainder() {
        // The sum of a product of two limbs of 12 bits has 24 bits.
        let two = CircuitValueLayout { size: 2, ..LAYOUT };
        let remainder =
            |k: usize, out: CircuitValueLayout| build(product_circuit(1, 0, CircuitFactor::new(1), k, out)).remainder(0);
        let of = |size: usize| Some(CircuitValueLayout { size, ..LAYOUT });
        assert_eq!(remainder(24, two), None);
        assert_eq!((remainder(23, two), remainder(13, two)), (of(1), of(1)));
        assert_eq!((remainder(12, two), remainder(1, two)), (of(2), of(2)));
        assert_eq!(remainder(0, two), of(3));
        // It is at the radix width of the values read, whatever that of the output.
        let narrow = CircuitValueLayout {
            base2k: 5,
            size: 3,
            ..LAYOUT
        };
        assert_eq!(remainder(12, narrow), of(2));

        // A node that rounds no product has no carry.
        let circuit: Circuit = build(evaluation_circuit());
        assert!(circuit.quotient(0).is_some() && circuit.remainder(0).is_some());
        assert_eq!((circuit.quotient(1), circuit.remainder(1)), (None, None));
    }

    #[test]
    fn test_circuit_encoding() {
        let (values, operands, nodes) = encryption_circuit();
        let encoding = |values: &[CircuitValue], operands: &[CircuitOperand], nodes: &[CircuitNode]| {
            Circuit::<Standard>::new(values.to_vec(), operands.to_vec(), nodes.to_vec()).encoding()
        };
        assert_eq!(encoding(&values, &operands, &nodes), encoding(&values, &operands, &nodes));

        // The ring, the parameters of a sampling, a bound, a role, a precision, a coefficient, a Galois element and
        // an output each change the bytes.
        let mut encodings: Vec<Vec<u8>> = vec![
            encoding(&values, &operands, &nodes),
            Circuit::<ConjugateInvariant>::new(values.clone(), operands.clone(), nodes.clone()).encoding(),
        ];
        let mut other = values.clone();
        other[4].kind = sampled(22, 30);
        encodings.push(encoding(&other, &operands, &nodes));
        other[4].kind = sampled(21, 29);
        encodings.push(encoding(&other, &operands, &nodes));
        let mut plaintext = operands.clone();
        plaintext[3].role = CircuitOperandRole::Plaintext;
        for bound in [Some(21), Some(22), None] {
            other[4].kind = CircuitValueKind::Private { k: 30, bound };
            encodings.push(encoding(&other, &plaintext, &nodes));
        }
        let mut other = operands.clone();
        other[0].role = CircuitOperandRole::Key;
        encodings.push(encoding(&values, &other, &nodes));
        let mut other = nodes.clone();
        other[1].k = 29;
        encodings.push(encoding(&values, &operands, &other));
        let mut other = nodes.clone();
        other[1].terms[1].coeff = -1;
        encodings.push(encoding(&values, &operands, &other));
        let mut other = nodes.clone();
        other[1].terms[0].factors[0].galois = 5;
        encodings.push(encoding(&values, &operands, &other));
        let mut other = nodes.clone();
        other[1].out = CircuitOutput::Zero;
        encodings.push(encoding(&values, &operands, &other));
        // So do a monomial, a window of limbs and a coefficient, and writing limbs.
        let mut other = nodes.clone();
        other[1].terms[0].rotate = 1;
        encodings.push(encoding(&values, &operands, &other));
        for factor in [
            CircuitFactor::new(2).limbs(0, 3),
            CircuitFactor::new(2).limbs(0, 2),
            CircuitFactor::new(2).limbs(1, 2),
            CircuitFactor::new(2).coeff(0),
            CircuitFactor::new(2).coeff(1),
        ] {
            let mut other = nodes.clone();
            other[1].terms[0].factors[0] = factor;
            encodings.push(encoding(&values, &operands, &other));
        }
        let mut other = nodes.clone();
        other[1] = CircuitNode {
            terms: vec![term(&[2])],
            k: 0,
            out: CircuitOutput::Limbs(3),
        };
        encodings.push(encoding(&values, &operands, &other));
        other[1].out = CircuitOutput::Value(3);
        encodings.push(encoding(&values, &operands, &other));
        for (i, a) in encodings.iter().enumerate() {
            for b in &encodings[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    fn assertion_circuit(n: usize, assertion: usize) -> Circuit {
        let input = CircuitValue {
            layout: CircuitValueLayout { n, ..LAYOUT },
            kind: CircuitValueKind::Public,
        };
        Circuit::with_assertion_degrees(
            vec![input],
            vec![operand(CircuitOperandRole::Input, 0, 1)],
            vec![CircuitNode {
                terms: vec![term(&[0])],
                k: 12,
                out: CircuitOutput::Zero,
            }],
            [(0, assertion)],
        )
    }

    #[test]
    fn test_circuit_degree_limits() {
        let max = MAX_RING_DEGREE as usize;
        assert_eq!(assertion_circuit(1, max).node_degree(0), max);
        assert_eq!(assertion_circuit(max, max).node_degree(0), max);
    }

    #[test]
    fn test_circuit_assertion_degree_refusal() {
        assert_refusal("invalid ambient assertion degree", || {
            assertion_circuit(1, MAX_RING_DEGREE as usize * 2);
        });
    }

    #[test]
    fn test_circuit_new_value_degree_refusal() {
        assert_refusal("circuit value exceeds the maximum ring degree", || {
            let mut input = value(CircuitValueKind::Public);
            input.layout.n = MAX_RING_DEGREE as usize * 2;
            build((vec![input], vec![operand(CircuitOperandRole::Input, 0, 1)], vec![]));
        });
    }

    #[test]
    fn test_circuit_new_later_output_refusal() {
        assert_refusal("a circuit node reads the output of a later node", || {
            let (values, operands, mut nodes) = encryption_circuit();
            nodes.swap(0, 1);
            build((values, operands, nodes));
        });
    }

    #[test]
    fn test_circuit_new_written_input_refusal() {
        assert_refusal("an input of a circuit is the output of a node", || {
            // The noise in place of the output.
            let (values, operands, mut nodes) = encryption_circuit();
            nodes[1] = CircuitNode {
                terms: vec![term(&[2])],
                k: 30,
                out: CircuitOutput::Value(4),
            };
            build((values, operands, nodes));
        });
    }

    #[test]
    fn test_circuit_new_unwritten_internal_refusal() {
        assert_refusal("an internal circuit value is not the output of a node", || {
            let (mut values, operands, nodes) = encryption_circuit();
            values.push(value(CircuitValueKind::Internal));
            build((values, operands, nodes));
        });
    }

    #[test]
    fn test_circuit_new_value_without_operand_refusal() {
        assert_refusal("a circuit value that is not internal belongs to no operand", || {
            let (mut values, operands, nodes) = encryption_circuit();
            values[2].kind = CircuitValueKind::Private { k: 36, bound: None };
            build((values, operands, nodes));
        });
    }

    #[test]
    fn test_circuit_new_secret_column_refusal() {
        assert_refusal("a circuit operand holds a value its role does not allow", || {
            let (mut values, operands, nodes) = encryption_circuit();
            values[1].kind = CircuitValueKind::Anchored { anchor: 0, col: 1 };
            build((values, operands, nodes));
        });
    }

    #[test]
    fn test_circuit_new_role_refusal() {
        assert_refusal("a circuit operand holds a value its role does not allow", || {
            let (values, mut operands, nodes) = encryption_circuit();
            operands[3].role = CircuitOperandRole::Input;
            build((values, operands, nodes));
        });
    }

    #[test]
    fn test_circuit_new_noise_kind_refusal() {
        assert_refusal("a circuit operand holds a value its role does not allow", || {
            let (mut values, operands, nodes) = encryption_circuit();
            values[4].kind = CircuitValueKind::Private { k: 30, bound: Some(21) };
            build((values, operands, nodes));
        });
    }

    #[test]
    fn test_circuit_new_prng_refusal() {
        assert_refusal("the sampled values of a circuit use different PRNGs", || {
            let other = CircuitValueKind::Sampled {
                prng: PRNGId::Poseidon2,
                eta: 3,
                k: 12,
            };
            build((
                vec![value(sampled(3, 12)), value(other)],
                vec![
                    operand(CircuitOperandRole::Noise, 0, 1),
                    operand(CircuitOperandRole::Noise, 1, 1),
                ],
                vec![],
            ));
        });
    }

    #[test]
    fn test_circuit_bounds_of_a_sample() {
        let (mut values, operands, nodes) = encryption_circuit();
        values[4].kind = sampled(21, 13);
        let circuit = build((values, operands, nodes));
        let (_, bounds) = circuit.bounds(Vec::new());
        assert_eq!(bounds[4], [UBig::ZERO, UBig::from(21u32 << 11), UBig::ZERO]);
    }

    #[test]
    fn test_circuit_new_single_limb_sample_bound() {
        let sample = |eta| {
            let mut sample = value(sampled(eta, 1));
            sample.layout = CircuitValueLayout {
                base2k: 62,
                size: 1,
                ..LAYOUT
            };
            build((vec![sample], vec![operand(CircuitOperandRole::Noise, 0, 1)], vec![]))
        };
        assert_eq!(sample(1).bounds(vec![]).1[0], [UBig::ONE << 61usize]);
        for eta in [2, 3, 32] {
            assert_refusal("a sample with one live limb exceeds the 2^61 scaled bound", || sample(eta));
        }
    }

    #[test]
    fn test_circuit_new_precision_overflow() {
        let layout = CircuitValueLayout {
            base2k: 32,
            size: usize::MAX / 32 + 1,
            ..LAYOUT
        };
        let single = |kind, role| build((vec![CircuitValue { layout, kind }], vec![operand(role, 0, 1)], vec![]));
        assert_refusal("a private circuit value's k exceeds its limbs", || {
            single(CircuitValueKind::Private { k: 1, bound: None }, CircuitOperandRole::Plaintext)
        });
        assert_refusal("a sampled circuit value's k is zero or exceeds its limbs", || {
            single(sampled(1, 1), CircuitOperandRole::Noise)
        });
        let mut parts = evaluation_circuit();
        parts.0[3].layout = layout;
        assert_refusal("a circuit node's k exceeds its output's limbs", || build(parts));
    }

    #[test]
    fn test_circuit_new_sampling_law_refusal() {
        assert_refusal("a sampled circuit value's eta is outside 1..=32", || {
            let (mut values, operands, nodes) = encryption_circuit();
            values[4].kind = sampled(33, 30);
            build((values, operands, nodes));
        });
    }

    #[test]
    fn test_circuit_new_secret_size_refusal() {
        assert_refusal("a secret key of a circuit has more than one limb", || {
            let (mut values, operands, nodes) = encryption_circuit();
            values[1].layout = LAYOUT;
            build((values, operands, nodes));
        });
    }

    #[test]
    fn test_circuit_new_input_radix_refusal() {
        assert_refusal("the values a circuit node reads differ in base2k", || {
            let (mut values, operands, nodes) = encryption_circuit();
            values[4].layout.base2k = 10;
            build((values, operands, nodes));
        });
    }

    #[test]
    fn test_circuit_new_output_radix() {
        let (mut values, operands, nodes) = encryption_circuit();
        values[3].layout.base2k = 10;
        build((values, operands, nodes));
    }

    #[test]
    fn test_circuit_new_precision_refusal() {
        assert_refusal("a circuit node's k exceeds its output's limbs", || {
            let (values, operands, mut nodes) = encryption_circuit();
            nodes[0].k = 37;
            build((values, operands, nodes));
        });
    }
}
