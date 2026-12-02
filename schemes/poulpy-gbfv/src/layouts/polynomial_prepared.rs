//! A polynomial with integer coefficients, precomputed for its homomorphic evaluation.

use std::{fmt, sync::Arc};

use dashu_int::IBig;
use poulpy_core::layouts::{
    BSGSPolynomial, BSGSProgram, Basis, GLWEPlaintextAlloc, ModuleCoreAlloc, Parity, ScalarRing, SplitStrategy, TorusPrecision,
};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::Backend,
};

use super::{GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextScaled, GBFVPlaintextScaledBytesOf, GBFVRightOperandPrepared};
use crate::layouts::GBFVPlaintextModulusPreparedInfos;

/// One coefficient of a [`GBFVPolynomialBabyStep`], precomputed for the plaintext modulus `t`:
/// a plaintext of the tables of core's factored evaluation.
pub enum GBFVPolynomialCoefficient<BE: Backend> {
    /// A zero coefficient: nothing is added or multiplied.
    Zero,
    /// A non-zero constant term, scaled onto the torus as the addend of a ciphertext.
    Constant(GBFVPlaintextScaled<BE>),
    /// A non-zero coefficient of a power `x^i`, `i >= 1`: the constant reduced modulo `t` and
    /// prepared as the multiplier of a ciphertext.
    Term(GBFVRightOperandPrepared<BE>),
}

/// One baby step of a [`GBFVPolynomialPrepared`]: the coefficients of the powers `x^0` to
/// `x^(len - 1)` of one block of the polynomial, which core's factored evaluation reads as the
/// table of its weighted sum ([`Self::coefficients`]).
pub struct GBFVPolynomialBabyStep<BE: Backend> {
    pub(crate) coeffs: Vec<GBFVPolynomialCoefficient<BE>>,
}

impl<BE: Backend> GBFVPolynomialBabyStep<BE> {
    /// The number of coefficients of the block, `x^0` to `x^(len - 1)`.
    pub fn len(&self) -> usize {
        self.coeffs.len()
    }

    /// Whether the block has no coefficient.
    pub fn is_empty(&self) -> bool {
        self.coeffs.is_empty()
    }

    /// The coefficients of `x^0` to `x^(len - 1)`.
    pub fn coefficients(&self) -> &[GBFVPolynomialCoefficient<BE>] {
        &self.coeffs
    }

    /// The scaled constant term, if non-zero.
    pub fn constant(&self) -> Option<&GBFVPlaintextScaled<BE>> {
        match self.coeffs.first() {
            Some(GBFVPolynomialCoefficient::Constant(constant)) => Some(constant),
            _ => None,
        }
    }

    /// The prepared coefficient of `x^i`, `i >= 1`, if non-zero.
    pub fn term(&self, i: usize) -> Option<&GBFVRightOperandPrepared<BE>> {
        match self.coeffs.get(i) {
            Some(GBFVPolynomialCoefficient::Term(term)) => Some(term),
            _ => None,
        }
    }
}

/// A polynomial `f(x) = sum_i c_i x^i` with integer coefficients, precomputed for its
/// homomorphic evaluation under the plaintext modulus `t`, which it records.
///
/// The coefficients are split into the baby steps of a BSGS evaluation by core's depth-optimal
/// monomial decomposition, blocks of `2^log_split` powers and, for the leading one, of fewer, and
/// each non-zero coefficient is precomputed once, on the backend, by
/// [`gbfv_polynomial_prepare_host`](crate::api::GBFVPolynomialPreparedFactory::gbfv_polynomial_prepare_host):
/// reduced modulo `t` and prepared as a multiplier, or scaled onto the torus for a constant
/// term. So an evaluation multiplies by the small flattened representative of each
/// coefficient, and reduces nothing online.
pub struct GBFVPolynomialPrepared<BE: Backend> {
    pub(crate) ptxt_mod: Option<Arc<GBFVPlaintextModulus>>,
    pub(crate) degree: usize,
    pub(crate) log_split: usize,
    pub(crate) parity: Parity,
    pub(crate) baby_steps: Vec<GBFVPolynomialBabyStep<BE>>,
    pub(crate) program: Option<BSGSProgram>,
    pub(crate) level_drop: TorusPrecision,
}

/// The arithmetic of integer coefficients, for core's decomposition, which only slices a
/// monomial polynomial.
struct IntegerRing;

impl ScalarRing<IBig> for IntegerRing {
    fn zero(&self) -> IBig {
        IBig::ZERO
    }

    fn add_assign(&self, res: &mut IBig, a: &IBig) {
        *res += a;
    }

    fn sub_assign(&self, res: &mut IBig, a: &IBig) {
        *res -= a;
    }

    fn mul(&self, a: &IBig, b: &IBig) -> IBig {
        a * b
    }
}

/// The BSGS split of a polynomial: its `log_split`, its blocks, each the first power it holds and
/// its length, and the program evaluating them, none for a constant.
struct PolynomialSplit {
    log_split: usize,
    blocks: Vec<(usize, usize)>,
    program: Option<BSGSProgram>,
}

impl PolynomialSplit {
    /// The split of the coefficients `coeffs` of `parity` by core's depth-optimal monomial
    /// decomposition, which slices them into contiguous blocks, lowest powers first; a constant
    /// is one block.
    fn of(coeffs: &[IBig], parity: Parity) -> Self {
        let degree: usize = polynomial_degree(coeffs);
        if degree == 0 {
            return Self {
                log_split: 1,
                blocks: vec![(0, 1)],
                program: None,
            };
        }
        let bsgs: BSGSPolynomial<()> = BSGSPolynomial::decompose_with(
            Basis::Monomial,
            &coeffs[..=degree],
            parity,
            SplitStrategy::MinDepth,
            &IntegerRing,
            |block| Ok(vec![(); block.len()]),
        )
        .expect("gbfv polynomial: a polynomial of degree at least 1 decomposes");
        let blocks: Vec<(usize, usize)> = bsgs
            .baby_steps()
            .iter()
            .scan(0, |start, block| {
                let first: usize = *start;
                *start += block.len();
                Some((first, block.len()))
            })
            .collect();
        Self {
            log_split: bsgs.log_split(),
            blocks,
            program: bsgs.program(false).cloned(),
        }
    }
}

/// The degree of the polynomial of coefficients `coeffs`: the highest power with a non-zero
/// coefficient, `0` for a constant or empty one.
pub(crate) fn polynomial_degree(coeffs: &[IBig]) -> usize {
    coeffs.iter().rposition(|c| *c != IBig::ZERO).unwrap_or(0)
}

impl<BE: Backend> GBFVPolynomialPrepared<BE> {
    /// The prepared polynomial of the coefficients `coeffs` and parity `parity` for the plaintext
    /// modulus layout of `infos`, holding none yet: its blocks, with a scaled constant term and a
    /// prepared multiplier allocated for each non-zero coefficient.
    pub(crate) fn alloc_from_infos<M, A>(module: &M, coeffs: &[IBig], parity: Parity, infos: &A) -> Self
    where
        M: CnvPVecAlloc<BE> + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWEPlaintextAlloc,
        A: GBFVPlaintextModulusPreparedInfos,
    {
        let split: PolynomialSplit = PolynomialSplit::of(coeffs, parity);
        let non_zero = |index: usize| coeffs.get(index).is_some_and(|c| *c != IBig::ZERO);
        let baby_steps: Vec<GBFVPolynomialBabyStep<BE>> = split
            .blocks
            .iter()
            .map(|&(start, len)| GBFVPolynomialBabyStep {
                coeffs: (start..start + len)
                    .map(|i| match (non_zero(i), i == start) {
                        (false, _) => GBFVPolynomialCoefficient::Zero,
                        (true, true) => GBFVPolynomialCoefficient::Constant(GBFVPlaintextScaled::alloc_from_infos(module, infos)),
                        (true, false) => {
                            GBFVPolynomialCoefficient::Term(GBFVRightOperandPrepared::alloc_from_infos(module, infos))
                        }
                    })
                    .collect(),
            })
            .collect();
        Self {
            ptxt_mod: None,
            degree: polynomial_degree(coeffs),
            log_split: split.log_split,
            parity,
            baby_steps,
            program: split.program,
            level_drop: TorusPrecision(0),
        }
    }

    /// The bytes of [`Self::alloc_from_infos`]: a scaled constant term per block holding a
    /// non-zero one and a multiplier per other non-zero coefficient.
    ///
    /// # Panics
    ///
    /// When the count overflows `usize`.
    pub(crate) fn bytes_of_from_infos<M, A>(module: &M, coeffs: &[IBig], parity: Parity, infos: &A) -> usize
    where
        M: CnvPVecBytesOf + GBFVPlaintextScaledBytesOf<BE>,
        A: GBFVPlaintextModulusPreparedInfos,
    {
        let blocks: Vec<(usize, usize)> = PolynomialSplit::of(coeffs, parity).blocks;
        let non_zero = |index: usize| coeffs.get(index).is_some_and(|c| *c != IBig::ZERO);
        let constants: usize = blocks.iter().filter(|&&(start, _)| non_zero(start)).count();
        let multipliers: usize = blocks
            .iter()
            .flat_map(|&(start, len)| start + 1..start + len)
            .filter(|&i| non_zero(i))
            .count();
        constants
            .checked_mul(module.gbfv_plaintext_scaled_bytes_of_from_infos(infos))
            .zip(multipliers.checked_mul(GBFVRightOperandPrepared::<BE>::bytes_of_from_infos(module, infos)))
            .and_then(|(constants, multipliers)| constants.checked_add(multipliers))
            .expect("gbfv polynomial: byte size overflows usize")
    }

    /// The degree of the polynomial.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// The number of powers per baby step, `2^log_split`; the leading baby steps may hold fewer.
    pub fn base(&self) -> usize {
        1 << self.log_split
    }

    /// The first power each baby step holds, lowest first: the blocks are contiguous.
    pub(crate) fn block_starts(&self) -> impl Iterator<Item = usize> + '_ {
        self.baby_steps.iter().scan(0, |start, block| {
            let first: usize = *start;
            *start += block.len();
            Some(first)
        })
    }

    /// The BSGS program evaluating the baby steps, none for a constant.
    pub(crate) fn program(&self) -> Option<&BSGSProgram> {
        self.program.as_ref()
    }

    /// The parity of the polynomial: the powers its coefficients may be non-zero at.
    pub fn parity(&self) -> Parity {
        self.parity
    }

    /// The baby steps, lowest powers first.
    pub fn baby_steps(&self) -> &[GBFVPolynomialBabyStep<BE>] {
        &self.baby_steps
    }

    /// The precision the evaluation drops per ciphertext product, `0` by default.
    pub fn level_drop(&self) -> TorusPrecision {
        self.level_drop
    }

    /// Sets the precision the evaluation drops per ciphertext product: each power of `x` and
    /// each product of the giant steps is written at the lower of the precisions of its factors
    /// less `drop`, and each baby step is switched down to the precision of its deepest power
    /// before the giant steps, so the evaluation works on fewer limbs as its noise grows. A drop
    /// below the noise growth of a product, about 12 to 16 bits for the bootstrapping
    /// polynomials, keeps the noise budget; `0`, the default, evaluates every product at the
    /// precision of the input.
    pub fn set_level_drop(&mut self, drop: TorusPrecision) {
        self.level_drop = drop;
    }
}

impl<BE: Backend> GBFVInfos for GBFVPolynomialPrepared<BE> {
    /// The plaintext modulus the coefficients are precomputed for, once prepared.
    fn ptxt_mod(&self) -> Option<&Arc<GBFVPlaintextModulus>> {
        self.ptxt_mod.as_ref()
    }
}

/// The degree, split, parity, precision drop and whether it is prepared; the prepared
/// coefficients are opaque.
impl<BE: Backend> fmt::Debug for GBFVPolynomialPrepared<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVPolynomialPrepared")
            .field("degree", &self.degree)
            .field("base", &self.base())
            .field("parity", &self.parity)
            .field("level_drop", &self.level_drop.as_usize())
            .field("baby_steps", &self.baby_steps.len())
            .field("prepared", &self.ptxt_mod.is_some())
            .finish()
    }
}
