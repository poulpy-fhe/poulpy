//! The circuit of the secret-key encryption of a `GLWE`.
//!
//! [`crate::capture`] records the noise seed and the requested witness of the body rounding.
//! A session derives the noise from that trace
//! ([`vhe_session_derive`](poulpy_vhe::api::VHESessionDerive::vhe_session_derive)), then receives the operands
//! ([`crate::vhe::operands`]).
//!
//! The secret-key encryption of a `GLWE` of rank `r` on `size` limbs is the circuit
//!
//! ```text
//! c = canon(pt + e - sum_i a[i] * s[i])
//! ```
//!
//! at the precision of the ciphertext. The operands are the secret key, the noise, the plaintext and
//! the ciphertext, in this order. The masks `a[i]` are drawn uniformly at the ciphertext precision.
//!
//! The proof also establishes how the encryption obtained each secret input.
//!
//! - the secret key is the one its anchor commits to, of the distribution the anchor states, at its Hamming weight:
//!   a session is opened with the opening of that anchor and is not fed the key;
//! - the noise is the full draw of [`Noise::ENCRYPTION`] from a seed. Its carry enters the body rounding.
//! - a plaintext the prover hides is within a bound the circuit names.

use poulpy_hal::{layouts::Ring, prng::PRNGId};
use poulpy_vhe::layouts::{
    Circuit, CircuitFactor, CircuitMask, CircuitNode, CircuitOperand, CircuitOperandRole, CircuitOutput, CircuitTerm,
    CircuitValue, CircuitValueKind, CircuitValueLayout,
};

use crate::{
    Noise,
    layouts::{GLWEInfos, LWEInfos},
};

/// The values of [`glwe_encrypt_sk_circuit`] at rank `rank`: the secret key, the noise, the plaintext,
/// then the ciphertext, its body first.
struct Values {
    rank: usize,
}

impl Values {
    const fn secret(&self, i: usize) -> usize {
        i
    }

    const fn noise(&self) -> usize {
        self.rank
    }

    const fn plaintext(&self) -> usize {
        self.rank + 1
    }

    const fn body(&self) -> usize {
        self.rank + 2
    }

    const fn mask(&self, i: usize) -> usize {
        self.rank + 3 + i
    }
}

/// The circuit of the secret-key encryption of a plaintext of layout `pt_infos` into a ciphertext of layout
/// `ct_infos`, as the module documentation states it.
///
/// The secret key is the one anchor of the circuit. The noise is sampled: the centered binomial of
/// [`Noise::ENCRYPTION`], drawn at the precision of the ciphertext under `prng`, the PRNG of the module that
/// encrypts. The plaintext is private with `pt_bound = Some(bound)`: canonical at its own precision `k`, with every
/// coefficient of `2^k` times its value in `[-bound, bound]`. It is public with `None`.
///
/// # Panics
///
/// Unless the plaintext has the degree and the `base2k` of the ciphertext, a limb and at most the limbs allocated
/// for the ciphertext, and `bound` is below `2^63`.
pub fn glwe_encrypt_sk_circuit<Rg: Ring, A: GLWEInfos, B: LWEInfos>(
    ct_infos: &A,
    pt_infos: &B,
    pt_bound: Option<u64>,
    prng: PRNGId,
) -> Circuit<Rg> {
    let (n, base2k, size): (usize, usize, usize) = (ct_infos.n().into(), ct_infos.base2k().into(), ct_infos.size());
    let rank: usize = ct_infos.rank().into();
    assert!(
        usize::from(pt_infos.n()) == n
            && usize::from(pt_infos.base2k()) == base2k
            && (1..=ct_infos.max_size()).contains(&pt_infos.max_size())
            && pt_infos.size() != 0,
        "the plaintext does not have the degree and the base2k of the ciphertext, a limb and at most its limbs"
    );
    let Noise::CenteredBinomial { eta } = Noise::ENCRYPTION else {
        unreachable!("the encryption noise is a centered binomial")
    };

    let values: Values = Values { rank };
    let value = |size: usize, kind: CircuitValueKind| CircuitValue {
        layout: CircuitValueLayout { n, base2k, size },
        kind,
    };
    let plaintext: CircuitValueKind = match pt_bound {
        Some(bound) => CircuitValueKind::Private {
            k: pt_infos.k().into(),
            bound: Some(bound),
        },
        None => CircuitValueKind::Public,
    };
    let noise = CircuitValueKind::Sampled {
        prng,
        eta,
        k: ct_infos.k().into(),
    };
    let secret = (0..rank).map(|col| value(1, CircuitValueKind::Anchored { anchor: 0, col }));
    // The noise is drawn into the sum, on the limbs of its products and of the plaintext.
    let circuit_values: Vec<CircuitValue> = secret
        .chain([value(size.max(pt_infos.size()), noise), value(pt_infos.max_size(), plaintext)])
        .chain((0..=rank).map(|_| value(ct_infos.max_size(), CircuitValueKind::Public)))
        .collect();

    let operand = |role: CircuitOperandRole, start: usize, cols: usize| CircuitOperand { role, start, cols };
    let operands: Vec<CircuitOperand> = vec![
        operand(CircuitOperandRole::Secret, values.secret(0), rank),
        operand(CircuitOperandRole::Noise, values.noise(), 1),
        operand(CircuitOperandRole::Plaintext, values.plaintext(), 1),
        operand(CircuitOperandRole::Output, values.body(), rank + 1),
    ];

    let body = encryption_body(
        base2k,
        ct_infos.k().into(),
        values.body(),
        values.noise(),
        CircuitFactor::new(values.plaintext()).limbs(0, pt_infos.size()),
        (0..rank).map(|i| (values.mask(i), CircuitFactor::new(values.secret(i)))),
    );
    let mask = |i: usize| CircuitMask {
        value: values.mask(i),
        k: ct_infos.k().into(),
    };
    Circuit::new(circuit_values, operands, vec![body]).with_masks((0..rank).map(mask).collect())
}

/// One wide sum per ciphertext, including those of a generated key. Each secret is one limb of
/// weight `2^-base2k`, so the product has a shift of `base2k`. The sum reads the limbs the precisions cover:
/// `message` names those of the plaintext.
pub(super) fn encryption_body(
    base2k: usize,
    k: usize,
    out: usize,
    noise: usize,
    message: CircuitFactor,
    masks: impl Iterator<Item = (usize, CircuitFactor)>,
) -> CircuitNode {
    let addends = [CircuitFactor::new(noise), message].map(|factor| CircuitTerm {
        coeff: 1,
        shift: 0,
        rotate: 0,
        factors: vec![factor],
    });
    let products = masks.map(|(mask, secret)| CircuitTerm {
        coeff: -1,
        shift: base2k as i64,
        rotate: 0,
        factors: vec![CircuitFactor::new(mask).limbs(0, k.div_ceil(base2k)), secret],
    });
    CircuitNode {
        terms: addends.into_iter().chain(products).collect(),
        k,
        out: CircuitOutput::Value(out),
    }
}
