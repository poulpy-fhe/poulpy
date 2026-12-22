//! The circuit of the key switch of a `GLWE`.
//!
//! A key switch of `a = (b, a[0], .., a[r_in - 1])` is one normalization per column of its output. The key is
//! stored as rows of `r_in` ciphertexts of `r_out + 1` columns, and read at digits of `k_digit` bits, its own or a
//! coarser width: digit `q` is then stored row `(q + 1) * stride - 1`, with `stride` the ratio of the two widths. A
//! digit spans `dsize = ceil(k_digit / base2k)` limbs of the gadget operand `m[j]` of mask column `j`. Limb `i` of
//! that operand belongs to digit `i / dsize`, at place `skip(i) = dsize - 1 - i % dsize` above its lowest limb, and
//! multiplies the row of its digit, read from limb `skip(i)` on, so the circuit ends with
//!
//! ```text
//! res[c] = canon([c = 0] * body + sum over (i, j) of 2^base2k * m[j].limbs(i, 1) * key[row(i)][j][c].limbs(skip(i), ..))
//! ```
//!
//! for `0 <= c <= r_out`, over the limbs `i` of the operand and `0 <= j < r_in`, with `row(i)` the stored row of
//! digit `i / dsize`, rounded at the precision of the output. Each product reads the limbs of the key the gadget
//! product of the crate computes, and `body` the limbs that product has: these counts are those of
//! [`gglwe_product_output_size`] and [`gglwe_product_digit_output_size`], so the sum is the accumulator the
//! reference normalizes, limb for limb.
//!
//! What `body` and `m[j]` are is what the reference computes before the product, each step one node writing internal
//! values:
//!
//! ```text
//! conv[c]   = canon(a[c])                      at the radix of the key, 0 <= c <= r_in
//! low       = canon(2^-k_offset * conv[0])     on the limbs of the accumulator
//! digits[j] = the digits of k_digit bits of mask column j, as vec_znx_gadget_decompose lays them out
//! ```
//!
//! - `conv` exists when the input is at another radix than the key, or the key has a row offset `k_offset`: the
//!   input is rebuilt at the radix of the key;
//! - `low` exists when the body rebuilt is lowered by an offset, or has limbs under those of the accumulator. `body`
//!   is then `low`. It is `conv[0]` when `conv` alone exists, and `b` otherwise, canonical and at the radix of the key;
//! - `digits` exist when a digit is not whole limbs: `m[j]` is then `digits[j]`, the digits of the mask column, of
//!   `conv` when it exists, on the limbs its precision covers. `m[j]` is that mask column otherwise.
//!
//! The operands are the input, the key as it is stored and the output, in this order.
//!
//! A run on [`crate::capture`] produces the trace. The session derives the intermediate values
//! from that trace with [`vhe_session_derive`](poulpy_vhe::api::VHESessionDerive::vhe_session_derive)
//! and receives the remaining columns through [`crate::vhe::operands`].

use poulpy_vhe::layouts::{
    Circuit, CircuitFactor, CircuitNode, CircuitOperand, CircuitOperandRole, CircuitOutput, CircuitTerm, CircuitValue,
    CircuitValueKind, CircuitValueLayout,
};

use crate::{
    gadget::{gglwe_gadget_input_size, gglwe_product_output_size},
    layouts::{GGLWEInfos, GGLWELayout, GLWEInfos, LWEInfos, TorusPrecision, assert_key_covers},
    oep::gglwe_product_digit_output_size,
    reference::keyswitching::glwe::gglwe_product_limbs,
    vhe::operands::gglwe_circuit_layouts,
};
use poulpy_hal::layouts::Ring;

/// The values and the nodes of [`glwe_keyswitch_circuit`]: the input, its body first, the input rebuilt when it
/// exists, its body lowered when it exists, the digits when they exist, the key as it is stored, row by row then ciphertext
/// by ciphertext, then the output, its body first. A node per internal value, in that order, then one per column of
/// the output.
struct KeyswitchValues {
    rank_in: usize,
    rank_out: usize,
    /// Rows the key is stored on.
    rows: usize,
    /// Stored rows per digit read.
    stride: usize,
    /// Whether the input is rebuilt at the radix of the key.
    converts: bool,
    /// Whether the body of the rebuilt input is lowered or rounded onto the limbs of the accumulator.
    lowers: bool,
    /// Whether the mask is laid out in digits that are not whole limbs.
    decomposes: bool,
}

impl KeyswitchValues {
    /// Of the key switch of an input of layout `a_infos`, of `a_size` limbs at the radix of the key, under a key stored
    /// at `key_infos` and read at `view`, whose accumulator has `output_size` limbs.
    fn of<A: GLWEInfos, K: GGLWEInfos>(
        a_infos: &A,
        key_infos: &K,
        view: &GGLWELayout,
        a_size: usize,
        output_size: usize,
    ) -> Self {
        let offset = view.k_offset.as_usize() != 0;
        let converts = a_infos.base2k() != view.base2k || offset;
        Self {
            rank_in: key_infos.rank_in().into(),
            rank_out: key_infos.rank_out().into(),
            rows: key_infos.dnum().into(),
            stride: view.stride,
            converts,
            lowers: converts && (offset || a_size > output_size),
            decomposes: !view.digits_aligned(),
        }
    }

    const fn input(&self, col: usize) -> usize {
        col
    }

    /// Column `col` of the input rebuilt at the radix of the key.
    const fn rebuilt(&self, col: usize) -> usize {
        self.rank_in + 1 + col
    }

    /// The body of the rebuilt input, lowered.
    const fn lowered(&self) -> usize {
        2 * (self.rank_in + 1)
    }

    /// The digits of mask column `col`.
    const fn digits(&self, col: usize) -> usize {
        self.rank_in + 1 + self.digits_node(col)
    }

    /// Column `col_out` of ciphertext `col_in` of the stored row digit `digit` is read from.
    const fn key(&self, digit: usize, col_in: usize, col_out: usize) -> usize {
        self.stored(0) + (((digit + 1) * self.stride - 1) * self.rank_in + col_in) * (self.rank_out + 1) + col_out
    }

    /// Column `col` of the key as it is stored.
    const fn stored(&self, col: usize) -> usize {
        self.rank_in + 1 + self.output_node(0) + col
    }

    const fn output(&self, col: usize) -> usize {
        self.stored(self.rows * self.rank_in * (self.rank_out + 1)) + col
    }

    /// The node that writes the digits of mask column `col`.
    const fn digits_node(&self, col: usize) -> usize {
        (if self.converts { self.rank_in + 1 } else { 0 }) + self.lowers as usize + col
    }

    /// The node that writes column `col` of the output.
    const fn output_node(&self, col: usize) -> usize {
        self.digits_node(0) + (if self.decomposes { self.rank_in } else { 0 }) + col
    }
}

/// The layout a key stored at `key_infos` is read at with digits of `k_digit` bits.
fn read_at<K: GGLWEInfos>(key_infos: &K, k_digit: TorusPrecision) -> GGLWELayout {
    assert!(
        key_infos.stride() == 1,
        "the layout of the key is not the one it is stored at"
    );
    key_infos
        .gglwe_layout()
        .at_k_digit(k_digit)
        // The error formats the layout of the key.
        .unwrap_or_else(|_| panic!("the key is not read at this digit width"))
}

/// The circuit of the key switch of a ciphertext of layout `a_infos` into one of layout `res_infos` under a key
/// stored at layout `key_infos` and read at digits of `k_digit` bits, as the module documentation states it.
///
/// `k_digit` is the digit width of `key_infos` or a coarser one [`GGLWELayout::at_k_digit`] allows: the key operand
/// is the key as it is stored either way, so one anchor serves every width the key is read at. With `key_anchored`
/// the key is the one anchor of the circuit, and the verifier holds its columns otherwise.
///
/// The input is canonical, whatever its radix, as a public value no node writes: a session and an instance refuse
/// another. A key switch takes a lazy input too, but its run cannot be proven.
///
/// # Panics
///
/// As `glwe_keyswitch` on these layouts, and unless the input has a limb, `key_infos` is the layout the key is
/// stored at and it is read at `k_digit`.
pub fn glwe_keyswitch_circuit<Rg: Ring, R: GLWEInfos, A: GLWEInfos, K: GGLWEInfos>(
    res_infos: &R,
    a_infos: &A,
    key_infos: &K,
    k_digit: TorusPrecision,
    key_anchored: bool,
) -> Circuit<Rg> {
    assert!(
        a_infos.rank() == key_infos.rank_in() && res_infos.rank() == key_infos.rank_out(),
        "the ranks of the input and of the output are not those of the key"
    );
    assert!(
        a_infos.n() == key_infos.n() && res_infos.n() == key_infos.n(),
        "the input, the output and the key differ in degree"
    );
    let view: GGLWELayout = read_at(key_infos, k_digit);
    assert_key_covers("glwe_keyswitch_circuit", a_infos.k(), &view);

    let (n, base2k, dsize): (usize, usize, usize) = (view.n.into(), view.base2k.into(), view.dsize().into());
    let (a_k, key_size): (usize, usize) = (a_infos.k().into(), view.max_size());
    // The limbs of the input its precision covers at the radix of the key, then those of the gadget operand.
    let a_size: usize = a_k.div_ceil(base2k);
    assert!(a_size != 0, "the input of a key switch has no limb");
    let operand_size: usize = gglwe_gadget_input_size(view.base2k, view.k_digit, view.dnum, a_infos.k(), a_size);
    // The accumulator of the gadget product has `output_size` limbs. A digit past the lowest computes fewer of
    // them, and none past the limbs of the key.
    let output_size: usize = gglwe_product_output_size(res_infos, a_infos, &view);
    let values: KeyswitchValues = KeyswitchValues::of(a_infos, key_infos, &view, a_size, output_size);
    let (rank_in, rank_out): (usize, usize) = (values.rank_in, values.rank_out);
    let product_limbs: usize = gglwe_product_limbs(&view, 1);
    let key_limbs = |skip: usize| -> usize {
        gglwe_product_digit_output_size(output_size, key_size, dsize, skip, product_limbs).min(key_size.saturating_sub(skip))
    };

    let value = |base2k: usize, size: usize, kind: CircuitValueKind| CircuitValue {
        layout: CircuitValueLayout { n, base2k, size },
        kind,
    };
    let key = |(col, layout): (usize, CircuitValueLayout)| CircuitValue {
        layout,
        kind: match key_anchored {
            true => CircuitValueKind::Anchored { anchor: 0, col },
            false => CircuitValueKind::Public,
        },
    };
    let key_layouts: Vec<CircuitValueLayout> = gglwe_circuit_layouts(key_infos);
    let key_cols: usize = key_layouts.len();
    let internal = |count: usize, size: usize| (0..count).map(move |_| value(base2k, size, CircuitValueKind::Internal));
    let circuit_values: Vec<CircuitValue> = (0..=rank_in)
        .map(|_| value(a_infos.base2k().into(), a_infos.max_size(), CircuitValueKind::Public))
        .chain(internal(if values.converts { rank_in + 1 } else { 0 }, a_size))
        .chain(internal(usize::from(values.lowers), output_size))
        .chain(internal(if values.decomposes { rank_in } else { 0 }, operand_size))
        .chain(key_layouts.into_iter().enumerate().map(key))
        .chain((0..=rank_out).map(|_| value(res_infos.base2k().into(), res_infos.max_size(), CircuitValueKind::Public)))
        .collect();

    let operand = |role: CircuitOperandRole, start: usize, cols: usize| CircuitOperand { role, start, cols };
    let operands: Vec<CircuitOperand> = vec![
        operand(CircuitOperandRole::Input, values.input(0), rank_in + 1),
        operand(CircuitOperandRole::Key, values.stored(0), key_cols),
        operand(CircuitOperandRole::Output, values.output(0), rank_out + 1),
    ];

    let term = |shift: i64, factors: Vec<CircuitFactor>| CircuitTerm {
        coeff: 1,
        shift,
        rotate: 0,
        factors,
    };
    // The input at the radix of the key, on the limbs its precision covers.
    let source = |col: usize| -> CircuitFactor {
        let value: usize = if values.converts {
            values.rebuilt(col)
        } else {
            values.input(col)
        };
        CircuitFactor::new(value).limbs(0, a_size)
    };
    let rebuilt = |col: usize| CircuitNode {
        terms: vec![term(0, vec![CircuitFactor::new(values.input(col))])],
        k: a_k,
        out: CircuitOutput::Value(values.rebuilt(col)),
    };
    let lowered = CircuitNode {
        terms: vec![term(
            -(view.k_offset.as_usize() as i64),
            vec![CircuitFactor::new(values.rebuilt(0))],
        )],
        k: output_size * base2k,
        out: CircuitOutput::Value(values.lowered()),
    };
    let digits = |col: usize| CircuitNode {
        terms: vec![term(0, vec![source(col + 1)])],
        k: view.k_digit.into(),
        out: CircuitOutput::Digits(values.digits(col)),
    };
    let output = |col_out: usize| -> CircuitNode {
        let mut terms: Vec<CircuitTerm> = Vec::new();
        // The body is added back on the limbs the accumulator has.
        if col_out == 0 {
            let body: CircuitFactor = match (values.lowers, values.converts) {
                (true, _) => CircuitFactor::new(values.lowered()),
                (_, true) => source(0),
                _ => CircuitFactor::new(values.input(0)).limbs(0, a_size.min(output_size)),
            };
            terms.push(term(0, vec![body]));
        }
        // One limb of a value weighs `2^-base2k`: the limb of the operand is read as the integer it is. The key
        // covers the input, so it has a row for the digit of every limb.
        for limb in 0..operand_size {
            let (digit, skip): (usize, usize) = (limb / dsize, dsize - 1 - limb % dsize);
            let size: usize = key_limbs(skip);
            if size == 0 {
                continue;
            }
            for col_in in 0..rank_in {
                let operand: CircuitFactor = match values.decomposes {
                    true => CircuitFactor::new(values.digits(col_in)).limbs(limb, 1),
                    false => source(col_in + 1).limbs(limb, 1),
                };
                let key = CircuitFactor::new(values.key(digit, col_in, col_out)).limbs(skip, size);
                terms.push(term(base2k as i64, vec![operand, key]));
            }
        }
        CircuitNode {
            terms,
            k: res_infos.k().into(),
            out: CircuitOutput::Value(values.output(col_out)),
        }
    };
    let nodes: Vec<CircuitNode> = (0..if values.converts { rank_in + 1 } else { 0 })
        .map(rebuilt)
        .chain(values.lowers.then_some(lowered))
        .chain((0..if values.decomposes { rank_in } else { 0 }).map(digits))
        .chain((0..=rank_out).map(output))
        .collect();
    Circuit::new(circuit_values, operands, nodes)
}

#[cfg(test)]
mod tests {
    use poulpy_hal::layouts::Standard;
    use poulpy_vhe::layouts::{Circuit, CircuitValueLayout};

    use super::glwe_keyswitch_circuit;
    use crate::layouts::{Base2K, Degree, GGLWELayout, GLWELayout, Rank, TorusPrecision, k_digit_of};

    /// The figures of the guide: at degree `2^16`, `base2k = 52` and 1296 bits, read in 5 digits of 6 limbs, a
    /// column of a key switch is rounded from a sum of 27 limbs, and its carry is 2 limbs of quotient and 3 of
    /// remainder.
    #[test]
    fn the_carry_of_a_key_switch_is_a_few_limbs_of_its_sum() {
        let (n, base2k, k, dsize): (u32, u32, u32, u32) = (1 << 16, 52, 1296, 6);
        let glwe = GLWELayout {
            n: Degree(n),
            base2k: Base2K(base2k),
            k: TorusPrecision(k),
            rank: Rank(1),
        };
        let digit: u32 = dsize * base2k;
        let dnum = GGLWELayout::dnum_for_input(TorusPrecision(k.next_multiple_of(digit)), k_digit_of(base2k, dsize));
        assert_eq!(dnum.0, 5);
        let key = GGLWELayout {
            n: Degree(n),
            base2k: Base2K(base2k),
            k_aux: TorusPrecision(digit),
            rank_in: Rank(1),
            rank_out: Rank(1),
            dnum,
            k_digit: k_digit_of(base2k, dsize),
            k_offset: TorusPrecision(0),
            stride: 1,
        };
        let circuit: Circuit<Standard> = glwe_keyswitch_circuit(&glwe, &glwe, &key, key.k_digit, false);
        let limbs = |size: usize| {
            Some(CircuitValueLayout {
                n: n as usize,
                base2k: base2k as usize,
                size,
            })
        };
        let products: Vec<usize> = circuit.products();
        assert_eq!(products.len(), 2);
        for node in products {
            assert_eq!(
                (circuit.accumulator(node), circuit.quotient(node), circuit.remainder(node)),
                (limbs(27), limbs(2), limbs(3))
            );
        }
    }
}
