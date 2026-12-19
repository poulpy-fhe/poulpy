//! The circuits of the generation of evaluation keys under secret keys.
//!
//! A key generated under a secret key is a `GGLWE`: `dnum` rows of `r_in` ciphertexts of `r_out + 1` columns, each
//! a secret-key encryption, under a secret key `s'`, of a polynomial `m[c]` placed on the gadget digit of its row.
//! Row `d` of ciphertext `c` is the circuit
//!
//! ```text
//! g    = canon(2^-(k_offset + (d + 1) * k_digit) * m[c])       at the precision of the key
//! key  = canon(e + g - sum_j a[j] * s'[j])
//! ```
//!
//! where `(key, a[0], .., a[r_out - 1])` are the columns of that ciphertext and `e` its noise.
//! The body is rounded once at the key precision. The gadget plaintext `g` is internal.
//! For each input column the reference generates the ciphertexts in row order.
//! The circuit lists the noise operands and the uniformly drawn mask columns in that same order.
//!
//! What `m` and `s'` are is the key:
//!
//! - a switching key from `s_in` to `s_out` ([`glwe_switching_key_encrypt_sk_circuit`]): `m[c] = s_in[c]` and
//!   `s' = s_out`, two secret keys, each with its anchor, `s_in` first;
//! - the automorphism key of the Galois element `p` ([`glwe_automorphism_key_encrypt_sk_circuit`]): `m[c] = s[c]`
//!   and `s'[j] = tau_q(s[j])` with `q` the inverse of `p`, one secret key and one anchor, which the products read
//!   through the automorphism;
//! - a tensor key ([`glwe_tensor_key_encrypt_sk_circuit`]): `m` is the products of the pairs of columns of `s` and
//!   `s' = s`, one secret key and one anchor.
//!
//! The products a tensor key encrypts are internal values, each written by a node:
//!
//! ```text
//! r[i]    = canon(s[i])                 on one limb at a radix width of 17, for 0 <= i < r_out
//! m[i, j] = canon(r[i] * r[j])          on one limb at a radix width of 17, for 0 <= i <= j < r_out
//! ```
//!
//! in the order of the pairs the key stores, `(0, 0), (0, 1), .., (1, 1), ..`. The reference multiplies the secret
//! at that radix width, whatever the radix of the key, and the sum of a node is on the limbs of the values it
//! reads: `r[i]` is the secret key read there, the same limb, its coefficients being in `{-1, 0, 1}`.
//!
//! The operands are the secret keys, the noise of each ciphertext, and the key as it is stored
//! ([`gglwe_circuit_layouts`]), in this order.
//!
//! A secret key is a column of one limb at the radix of the key, as the circuit of an encryption under it reads
//! it: one anchor to a secret key then serves the proofs of its encryptions and of its keys at that radix. The
//! limb weighs `2^-base2k`, so the gadget plaintext is its value times `2^(base2k - k_offset - (d + 1) * k_digit)`.
//!
//! Beyond the equations, a proof of one of these circuits states of each secret input what the generation does to
//! get it:
//!
//! - a secret key is the one its anchor commits to, of the distribution the anchor states: a session is opened
//!   with the openings of the anchors and is not fed the keys, and its derivation is given their columns, which it
//!   reads to derive the gadget plaintexts;
//! - the noise of each ciphertext is the one [`Noise::ENCRYPTION`] draws from a seed, as `vec_znx_add_noise`
//!   samples it.
//!
//! Each circuit is written here once, as a function of the layout of the key, beside the reference it states:
//! [`glwe_switching_key_encrypt_sk_reference`](crate::reference::encryption::GLWESwitchingKeyEncryptSkReference),
//! [`glwe_automorphism_key_encrypt_sk_reference`](crate::reference::encryption::GLWEAutomorphismKeyEncryptSkReference)
//! and the generation of a tensor key, which is the tensor of the secret key
//! ([`glwe_secret_tensor_from_glwe_secret_reference`](crate::reference::secret::SecretReference)) then
//! [`gglwe_encrypt_sk_reference`](crate::reference::encryption::GGLWEEncryptSkReference). It is the one the tracing
//! backend of `poulpy-vhe-tracer` renders from that reference, node for node, which its tests check, from secret
//! keys of the degree of the key: a circuit has one degree.

use poulpy_hal::{layouts::Ring, prng::PRNGId};
use poulpy_vhe::layouts::{
    Circuit, CircuitFactor, CircuitMask, CircuitNode, CircuitOperand, CircuitOperandRole, CircuitOutput, CircuitTerm,
    CircuitValue, CircuitValueKind, CircuitValueLayout,
};

use crate::{
    Noise,
    gadget::gglwe_gadget_row_position,
    layouts::{GGLWEInfos, assert_no_row_offset, galois_inverse, pairs},
    vhe::operands::gglwe_circuit_layouts,
};

/// Radix width the reference computes the tensor of a secret key at: a constant of its body, which the circuit
/// restates, and which the rendering of the tracer holds it to.
const TENSOR_BASE2K: usize = 17;

/// What a key generated under a secret key encrypts, and under which secret key.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Generated {
    /// The columns of a first secret key, under a second.
    Switching,
    /// The columns of the secret key, under that key read through the automorphism of that Galois element.
    Automorphism(i64),
    /// The products of the pairs of columns of the secret key, under that key.
    Tensor,
}

/// The values of the circuit of a key of `dnum` rows of `rank_in` ciphertexts of `rank_out + 1` columns: the secret
/// keys, the noise of each ciphertext, the secret key read at the radix of its tensor and that tensor when the key
/// is a tensor key, the gadget plaintext of each ciphertext, then the key as it is stored.
struct KeyValues {
    generated: Generated,
    rank_in: usize,
    rank_out: usize,
    dnum: usize,
}

impl KeyValues {
    /// Columns of the secret keys.
    const fn secrets(&self) -> usize {
        match self.generated {
            Generated::Switching => self.rank_in + self.rank_out,
            Generated::Automorphism(_) | Generated::Tensor => self.rank_out,
        }
    }

    /// Column `col` of the secret key the rows are encrypted under.
    const fn secret(&self, col: usize) -> usize {
        match self.generated {
            Generated::Switching => self.rank_in + col,
            Generated::Automorphism(_) | Generated::Tensor => col,
        }
    }

    /// The noise of row `row` of ciphertext `col_in`.
    const fn noise(&self, col_in: usize, row: usize) -> usize {
        self.secrets() + col_in * self.dnum + row
    }

    /// Column `col` of the secret key of a tensor key, read at the radix of its tensor.
    const fn reread(&self, col: usize) -> usize {
        self.noise(self.rank_in, 0) + col
    }

    /// Product `index` of the tensor of the secret key of a tensor key.
    const fn pair(&self, index: usize) -> usize {
        self.reread(self.rank_out) + index
    }

    /// The polynomial ciphertext `col_in` encrypts.
    const fn encrypted(&self, col_in: usize) -> usize {
        match self.generated {
            Generated::Switching | Generated::Automorphism(_) => col_in,
            Generated::Tensor => self.pair(col_in),
        }
    }

    /// The gadget plaintext of row `row` of ciphertext `col_in`.
    const fn gadget(&self, col_in: usize, row: usize) -> usize {
        let start: usize = match self.generated {
            Generated::Switching | Generated::Automorphism(_) => self.noise(self.rank_in, 0),
            Generated::Tensor => self.pair(self.rank_in),
        };
        start + col_in * self.dnum + row
    }

    /// Column `col_out` of ciphertext `col_in` of row `row` of the key, the body first.
    const fn key(&self, row: usize, col_in: usize, col_out: usize) -> usize {
        self.gadget(self.rank_in, 0) + (row * self.rank_in + col_in) * (self.rank_out + 1) + col_out
    }
}

/// The circuit of the generation `generated` of a key of layout `key_infos`, as the module documentation states
/// it, its noise drawn under `prng`.
///
/// # Panics
///
/// Unless the rows of the key, with their offset, are within its precision.
fn generated_key_circuit<Rg: Ring, A: GGLWEInfos>(key_infos: &A, generated: Generated, prng: PRNGId) -> Circuit<Rg> {
    let (n, base2k, k): (usize, usize, usize) = (key_infos.n().into(), key_infos.base2k().into(), key_infos.k().into());
    let (k_digit, k_offset): (usize, usize) = (key_infos.k_digit().into(), key_infos.k_offset().into());
    let values = KeyValues {
        generated,
        rank_in: key_infos.rank_in().into(),
        rank_out: key_infos.rank_out().into(),
        dnum: key_infos.dnum().into(),
    };
    let (rank_in, rank_out, dnum): (usize, usize, usize) = (values.rank_in, values.rank_out, values.dnum);
    assert!(
        k_offset + dnum * k_digit <= k,
        "the gadget rows, with their offset, exceed the key precision"
    );
    let Noise::CenteredBinomial { eta } = Noise::ENCRYPTION else {
        unreachable!("the encryption noise is a centered binomial")
    };
    let key_layouts: Vec<CircuitValueLayout> = gglwe_circuit_layouts(key_infos);
    // A ciphertext of the key is encrypted on the limbs it is stored on, and its plaintext on those of its precision.
    let size: usize = key_layouts[0].size;

    let value_at = |base2k: usize, size: usize, kind: CircuitValueKind| CircuitValue {
        layout: CircuitValueLayout { n, base2k, size },
        kind,
    };
    let value = |size: usize, kind: CircuitValueKind| value_at(base2k, size, kind);
    let anchored = |anchor: usize, cols: usize| (0..cols).map(move |col| value(1, CircuitValueKind::Anchored { anchor, col }));
    let secrets: Vec<CircuitValue> = match generated {
        Generated::Switching => anchored(0, rank_in).chain(anchored(1, rank_out)).collect(),
        Generated::Automorphism(_) | Generated::Tensor => anchored(0, rank_out).collect(),
    };
    // The secret key read at the radix of its tensor, then the tensor.
    let tensor_values: Vec<CircuitValue> = match generated {
        Generated::Tensor => vec![value_at(TENSOR_BASE2K, 1, CircuitValueKind::Internal); rank_out + rank_in],
        Generated::Switching | Generated::Automorphism(_) => Vec::new(),
    };
    let noise = CircuitValueKind::Sampled { prng, eta, k };
    let circuit_values: Vec<CircuitValue> = secrets
        .into_iter()
        .chain((0..rank_in * dnum).map(|_| value(size, noise)))
        .chain(tensor_values)
        .chain((0..rank_in * dnum).map(|_| value(key_infos.size(), CircuitValueKind::Internal)))
        .chain(key_layouts.iter().map(|&layout| CircuitValue {
            layout,
            kind: CircuitValueKind::Public,
        }))
        .collect();

    let operand = |role: CircuitOperandRole, start: usize, cols: usize| CircuitOperand { role, start, cols };
    let secret_operands: Vec<CircuitOperand> = match generated {
        Generated::Switching => vec![
            operand(CircuitOperandRole::Secret, 0, rank_in),
            operand(CircuitOperandRole::Secret, rank_in, rank_out),
        ],
        Generated::Automorphism(_) | Generated::Tensor => vec![operand(CircuitOperandRole::Secret, 0, rank_out)],
    };
    let operands: Vec<CircuitOperand> = secret_operands
        .into_iter()
        .chain((0..rank_in * dnum).map(|index| operand(CircuitOperandRole::Noise, values.noise(0, 0) + index, 1)))
        .chain([operand(CircuitOperandRole::Output, values.key(0, 0, 0), key_layouts.len())])
        .collect();

    let term = |coeff: i64, shift: i64, factors: Vec<CircuitFactor>| CircuitTerm {
        coeff,
        shift,
        rotate: 0,
        factors,
    };
    let read = |value: usize| vec![CircuitFactor::new(value)];
    // A factor names its automorphism modulo twice the degree.
    let galois: i64 = match generated {
        Generated::Automorphism(p) => galois_inverse(p).rem_euclid(2 * n as i64),
        Generated::Switching | Generated::Tensor => 1,
    };
    // The radix width of the polynomials the key encrypts, each of one limb.
    let encrypted_base2k: usize = match generated {
        Generated::Tensor => TENSOR_BASE2K,
        Generated::Switching | Generated::Automorphism(_) => base2k,
    };

    let mut nodes: Vec<CircuitNode> = Vec::new();
    if generated == Generated::Tensor {
        nodes.extend((0..rank_out).map(|col| CircuitNode {
            terms: vec![term(1, base2k as i64 - TENSOR_BASE2K as i64, read(values.secret(col)))],
            k: TENSOR_BASE2K,
            out: CircuitOutput::Value(values.reread(col)),
        }));
        // The pairs `(i, j)` with `i <= j`, in the order the key stores them.
        let ordered = (0..rank_out).flat_map(|i| (i..rank_out).map(move |j| (i, j)));
        nodes.extend(ordered.enumerate().map(|(index, (i, j))| CircuitNode {
            terms: vec![term(
                1,
                TENSOR_BASE2K as i64,
                vec![CircuitFactor::new(values.reread(i)), CircuitFactor::new(values.reread(j))],
            )],
            k: TENSOR_BASE2K,
            out: CircuitOutput::Value(values.pair(index)),
        }));
    }
    for (col_in, row) in (0..rank_in).flat_map(|col_in| (0..dnum).map(move |row| (col_in, row))) {
        let position: usize = gglwe_gadget_row_position(k, row, k_digit, k_offset);
        nodes.push(CircuitNode {
            terms: vec![term(
                1,
                encrypted_base2k as i64 - position as i64,
                read(values.encrypted(col_in)),
            )],
            k,
            out: CircuitOutput::Value(values.gadget(col_in, row)),
        });
        nodes.push(super::encryption::encryption_body(
            base2k,
            k,
            values.key(row, col_in, 0),
            values.noise(col_in, row),
            values.gadget(col_in, row),
            (0..rank_out).map(|col| {
                (
                    values.key(row, col_in, col + 1),
                    CircuitFactor::new(values.secret(col)).galois(galois),
                )
            }),
        ));
    }
    // The masks of the ciphertexts, in the order the generation encrypts them.
    let ciphertexts = (0..rank_in).flat_map(|col_in| (0..dnum).map(move |row| (col_in, row)));
    let masks: Vec<CircuitMask> = ciphertexts
        .flat_map(|(col_in, row)| (0..rank_out).map(move |col| (col_in, row, col)))
        .map(|(col_in, row, col)| CircuitMask {
            value: values.key(row, col_in, col + 1),
            k,
        })
        .collect();
    Circuit::new(circuit_values, operands, nodes).with_masks(masks)
}

/// The circuit of the generation of a switching key of layout `key_infos` under secret keys, as the module
/// documentation states it: the key encrypts the secret key it switches from, of `rank_in` columns, under the one
/// it switches to, of `rank_out` columns.
///
/// The two secret keys are the anchors of the circuit, the one the key switches from first. The noise of each
/// ciphertext is sampled: the centered binomial of [`Noise::ENCRYPTION`], drawn at the precision of the key under
/// `prng`, the PRNG of the module that generates.
///
/// # Panics
///
/// Unless the rows of the key, with their offset, are within its precision.
pub fn glwe_switching_key_encrypt_sk_circuit<Rg: Ring, A: GGLWEInfos>(key_infos: &A, prng: PRNGId) -> Circuit<Rg> {
    generated_key_circuit(key_infos, Generated::Switching, prng)
}

/// The circuit of the generation of the automorphism key of the Galois element `p`, of layout `key_infos`, under
/// its secret key, as the module documentation states it: the key encrypts the secret key under that key read
/// through the automorphism of the inverse of `p`.
///
/// The secret key is the one anchor of the circuit. The noise of each ciphertext is sampled, as
/// [`glwe_switching_key_encrypt_sk_circuit`] states it.
///
/// # Panics
///
/// Unless the input and the output rank of the key are equal, `p` is odd, and the rows of the key, with their
/// offset, are within its precision.
pub fn glwe_automorphism_key_encrypt_sk_circuit<Rg: Ring, A: GGLWEInfos>(key_infos: &A, p: i64, prng: PRNGId) -> Circuit<Rg> {
    assert!(
        key_infos.rank_in() == key_infos.rank_out(),
        "the key's input and output ranks differ"
    );
    generated_key_circuit(key_infos, Generated::Automorphism(p), prng)
}

/// The circuit of the generation of a tensor key of layout `key_infos` under its secret key, as the module
/// documentation states it: the key encrypts the products of the pairs of columns of the secret key under that
/// key.
///
/// The secret key is the one anchor of the circuit. The noise of each ciphertext is sampled, as
/// [`glwe_switching_key_encrypt_sk_circuit`] states it.
///
/// # Panics
///
/// Unless the input rank of the key is the count of the pairs of columns of its secret key, the key has no row
/// offset, and its rows are within its precision.
pub fn glwe_tensor_key_encrypt_sk_circuit<Rg: Ring, A: GGLWEInfos>(key_infos: &A, prng: PRNGId) -> Circuit<Rg> {
    assert!(
        usize::from(key_infos.rank_in()) == pairs(key_infos.rank_out().into()),
        "the key's input rank is not the count of the pairs of columns of its secret key"
    );
    assert_no_row_offset("glwe_tensor_key_encrypt_sk_circuit", key_infos);
    generated_key_circuit(key_infos, Generated::Tensor, prng)
}
