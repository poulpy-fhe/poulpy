//! Evaluation of a circuit as `Circuit` defines it, in the arithmetic of `poulpy-cpu-oracle`.
//!
//! Ring operations use the arithmetic backend. Each logical limb is an exact signed integer, and coefficient
//! rounding and centered digits use the CPU oracle definitions.

use std::borrow::Cow;

use dashu_int::IBig;
use poulpy_cpu_oracle::{NTT4x30Oracle, OracleRing, centered_digits, round_ties_even};
use poulpy_hal::{
    api::{
        CnvOps, CnvPVecAlloc, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAddNoise, VecZnxAutomorphism, VecZnxBigAlloc,
        VecZnxDftAlloc, VecZnxGadgetDecompose, VecZnxGadgetDecomposeTmpBytes, VecZnxIdftApply, VecZnxIdftApplyTmpBytes,
        VecZnxRotate, VecZnxSwitchRing,
    },
    layouts::{
        Backend, CnvPVecLToBackendMut, CnvPVecLToBackendRef, CnvPVecRToBackendMut, CnvPVecRToBackendRef, Module, PrepareHint,
        ScratchArena, ScratchOwned, Standard, VecZnx, VecZnxBigToBackendMut, VecZnxDftOwned, VecZnxDftToBackendMut,
        VecZnxDftToBackendRef, VecZnxOwned, ZnxView, ZnxViewMut, vec_znx_alloc_zeroed, vec_znx_backend_mut, vec_znx_backend_ref,
    },
    sampling::Noise,
    source::PrivateSeed,
};
use poulpy_vhe::layouts::{
    Circuit, CircuitFactor, CircuitNode, CircuitOutput, CircuitValue, CircuitValueKind, CircuitValueLayout,
};

/// The arithmetic the oracle evaluates in: exact integers, on both rings.
pub(crate) type Arith = NTT4x30Oracle;

/// The bytes of the seed a sampled value travels with.
pub(crate) type Seed = [u8; 32];

/// What a prover claims of the rounding of a node, beside its values.
pub(crate) enum Claimed<Rg: OracleRing> {
    Nothing,
    /// The words of its accumulator, limb by limb.
    Sum {
        words: Vec<i128>,
        shift: u32,
    },
    /// Its quotient and, when its rounding drops bits, its remainder, each at its layout.
    Carry(VecZnxOwned<i64, Rg>, Option<VecZnxOwned<i64, Rg>>),
}

/// Bound on the coefficients of a product of two limbs, below half the modulus of the transform of [`Arith`].
const PRODUCT_MAX: u128 = 1 << 118;

/// Whether `value` is canonical at radix `base2k` and precision `k`, or on all limbs for an anchor.
pub(crate) fn is_canonical<Rg: OracleRing>(value: &VecZnxOwned<i64, Rg>, base2k: usize, k: Option<usize>) -> bool {
    let (live, pad) = k.map_or((value.size(), 0), |k| (k.div_ceil(base2k), (base2k - k % base2k) % base2k));
    let half: i64 = 1 << (base2k - 1);
    (0..value.size()).all(|j| {
        value.at(0, j).iter().all(|&c| {
            if j >= live {
                c == 0
            } else {
                (-half..half).contains(&c) && (j + 1 < live || c & ((1 << pad) - 1) == 0)
            }
        })
    })
}

/// Whether `2^k` times `value`, canonical at radix `base2k` and precision `k`, has every coefficient in
/// `[-bound, bound]`.
fn is_within<Rg: OracleRing>(value: &VecZnxOwned<i64, Rg>, base2k: usize, k: usize, bound: u64) -> bool {
    let live: usize = k.div_ceil(base2k);
    let limit: u128 = (bound as u128) << (live * base2k - k);
    // The integer read from the first limbs of canonical digits never shrinks in magnitude as limbs are added once
    // it is not zero, so the first one past the limit, or past the word, settles the answer.
    (0..value.n()).all(|i| {
        (0..live)
            .try_fold(0i128, |acc, j| {
                acc.checked_mul(1 << base2k)?
                    .checked_add(value.at(0, j)[i] as i128)
                    .filter(|acc| acc.unsigned_abs() <= limit)
            })
            .is_some()
    })
}

/// Whether `value`, at radix `base2k`, is what the centered binomial of `eta` draws from `seed` at precision `k`
/// under the PRNG of `module`: the sampling is an operation of [`Arith`], which adds it to a zero column.
fn is_sampled<Rg: OracleRing>(
    module: &Module<Arith>,
    value: &VecZnxOwned<i64, Rg>,
    base2k: usize,
    (eta, k): (usize, usize),
    seed: &Seed,
) -> bool {
    let mut drawn: VecZnxOwned<i64, Rg> = vec_znx_alloc_zeroed::<Arith, Rg>(value.n(), 1, value.size());
    module.vec_znx_add_noise(
        base2k,
        k,
        &mut vec_znx_backend_mut::<Arith, Rg>(&mut drawn),
        0,
        Noise::CenteredBinomial { eta },
        &PrivateSeed::from(*seed),
    );
    (0..value.size()).all(|j| drawn.at(0, j) == value.at(0, j))
}

fn magnitude<Rg: OracleRing>(value: &VecZnxOwned<i64, Rg>) -> u128 {
    (0..value.size())
        .flat_map(|j| value.at(0, j).iter())
        .map(|c| c.unsigned_abs() as u128)
        .max()
        .unwrap_or(0)
}

/// Multiplies a standard-ring column by its term monomial.
fn rotated<Rg: OracleRing>(module: &Module<Arith>, a: &VecZnxOwned<i64, Rg>, rotate: i64) -> VecZnxOwned<i64, Rg> {
    let source = VecZnx::from_shape(Arith::view(a.data()), a.shape());
    let mut image = vec_znx_alloc_zeroed::<Arith, Standard>(a.n(), 1, a.size());
    module.vec_znx_rotate(rotate, &mut vec_znx_backend_mut::<Arith, Standard>(&mut image), 0, &source, 0);
    VecZnx::from_data(image.into_data(), a.n(), 1, a.size())
}

fn embedded<Rg: OracleRing>(module: &Module<Arith>, a: &VecZnxOwned<i64, Rg>, n: usize) -> VecZnxOwned<i64, Rg> {
    let mut image = vec_znx_alloc_zeroed::<Arith, Rg>(n, 1, a.size());
    module.vec_znx_switch_ring(
        &mut vec_znx_backend_mut::<Arith, Rg>(&mut image),
        0,
        &vec_znx_backend_ref::<Arith, Rg>(a),
        0,
    );
    image
}

/// What `factor` reads of `value`, times `X^rotate`: the value or a window of its limbs through the automorphism
/// of the factor, or the constant polynomial of one of its coefficients. Written into `image` unless it is `value`
/// itself.
fn read<'a, Rg: OracleRing>(
    module: &Module<Arith>,
    value: &'a VecZnxOwned<i64, Rg>,
    factor: &CircuitFactor,
    rotate: i64,
    degree: usize,
    image: &'a mut Option<VecZnxOwned<i64, Rg>>,
) -> &'a VecZnxOwned<i64, Rg> {
    if factor.limbs.is_none() && factor.coeff.is_none() && factor.galois == 1 && rotate == 0 && value.n() == degree {
        return value;
    }
    let (start, size): (usize, usize) = factor.limbs.map_or((0, value.size()), |limbs| (limbs.start, limbs.size));
    let mut read: VecZnxOwned<i64, Rg> = vec_znx_alloc_zeroed::<Arith, Rg>(value.n(), 1, size);
    for j in 0..size {
        match factor.coeff {
            Some(coeff) => read.at_mut(0, j)[0] = value.at(0, start + j)[coeff],
            None => read.at_mut(0, j).copy_from_slice(value.at(0, start + j)),
        }
    }
    if factor.galois != 1 {
        let mut through: VecZnxOwned<i64, Rg> = vec_znx_alloc_zeroed::<Arith, Rg>(value.n(), 1, size);
        module.vec_znx_automorphism(
            factor.galois,
            &mut vec_znx_backend_mut::<Arith, Rg>(&mut through),
            0,
            &vec_znx_backend_ref::<Arith, Rg>(&read),
            0,
        );
        read = through;
    }
    if read.n() != degree {
        read = embedded(module, &read, degree);
    }
    if rotate != 0 {
        read = rotated(module, &read, rotate);
    }
    image.insert(read)
}

struct Sum {
    n: usize,
    size: usize,
    k: usize,
    words: Vec<IBig>,
}

impl Sum {
    fn add_limb(&mut self, limb: i128, coeff: i64, shift: u32, words: impl Iterator<Item = i128>) {
        if (0..self.size as i128).contains(&limb) {
            let scale = IBig::from(coeff) << shift as usize;
            for (dst, word) in self.words[limb as usize * self.n..].iter_mut().zip(words) {
                *dst += &scale * word;
            }
        }
    }

    fn coefficient(&self, i: usize, b: usize) -> IBig {
        (0..self.size).fold(IBig::ZERO, |a, j| (a << b) + &self.words[j * self.n + i])
    }
}

/// Signed coefficient slices for a transform whose modulus can hold products of `bits`-bit magnitudes.
/// The usual single slice borrows the original storage.
fn pieces<Rg: OracleRing>(
    a: &VecZnxOwned<i64, Rg>,
    magnitude: u128,
    bits: u32,
) -> impl Iterator<Item = (u32, Cow<'_, VecZnxOwned<i64, Rg>>)> {
    let width = magnitude.ilog2() + 1;
    (0..width).step_by(bits as usize).map(move |shift| {
        if width <= bits {
            return (0, Cow::Borrowed(a));
        }
        let mut part = vec_znx_alloc_zeroed::<Arith, Rg>(a.n(), 1, a.size());
        for j in 0..a.size() {
            for (dst, &x) in part.at_mut(0, j).iter_mut().zip(a.at(0, j)) {
                let digit = (x.unsigned_abs() >> shift) & ((1u64 << bits) - 1);
                *dst = x.signum() * digit as i64;
            }
        }
        (shift, Cow::Owned(part))
    })
}

/// Split before a signed permutation so neither image needs the word +2^63.
/// Both the linear sum and the convolution accumulate the slices at their exact weights.
fn images<Rg: OracleRing>(
    module: &Module<Arith>,
    value: &VecZnxOwned<i64, Rg>,
    factor: &CircuitFactor,
    rotate: i64,
    n: usize,
    mut emit: impl FnMut(u32, &VecZnxOwned<i64, Rg>),
) {
    let mut image = None;
    if (rotate != 0 || factor.galois != 1) && (0..value.size()).any(|j| value.at(0, j).contains(&i64::MIN)) {
        for (shift, part) in pieces(value, 1 << 63, 63) {
            emit(shift, read(module, &part, factor, rotate, n, &mut None));
        }
    } else {
        emit(0, read(module, value, factor, rotate, n, &mut image));
    }
}

/// Emits the limb products of a convolution, each with its coefficient shift and output limb.
fn convolution<Rg: OracleRing>(
    module: &Module<Arith>,
    a: &VecZnxOwned<i64, Rg>,
    b: &VecZnxOwned<i64, Rg>,
    scratch: &mut ScratchArena<'_, Arith>,
    mut add: impl FnMut(u32, usize, &[i128]),
) {
    let (ma, mb) = (magnitude(a), magnitude(b));
    if ma == 0 || mb == 0 {
        return;
    }
    // Below the transform floor, embed both operands after the monomial acts at the node degree.
    // The product lies in that same subring, with its coefficients at multiples of the degree ratio.
    let n = a.n().max(Arith::MIN_DEGREE);
    let lifted = (a.n() < n).then(|| (embedded(module, a, n), embedded(module, b, n)));
    let (a, b) = lifted.as_ref().map_or((a, b), |(a, b)| (a, b));
    let degree = Rg::std_degree(n) as u128;
    let bound = ma.saturating_mul(mb).saturating_mul(degree);
    let bits = if bound <= PRODUCT_MAX {
        64
    } else {
        (PRODUCT_MAX.ilog2() - degree.ilog2()) / 2
    };
    let maximum = (1u128 << bits) - 1;
    let max_terms = usize::try_from(PRODUCT_MAX / (ma.min(maximum) * mb.min(maximum) * degree)).unwrap_or(usize::MAX);
    let chunk = if a.size() <= max_terms {
        b.size()
    } else {
        b.size().min(max_terms)
    };
    // Prepare each coefficient slice once. A chunk fits every sum of limb products
    // entering one inverse transform, including the dense middle limb.
    let left: Vec<_> = pieces(a, ma, bits)
        .map(|(shift, part)| {
            let mut prepared = module.cnv_pvec_left_alloc::<Rg>(n, 1, a.size(), PrepareHint::Reuse);
            module.cnv_pvec_left_prepare(
                &mut prepared.to_backend_mut(),
                &vec_znx_backend_ref::<Arith, Rg>(&part),
                scratch,
            );
            (shift, prepared)
        })
        .collect();
    for (right_shift, part) in pieces(b, mb, bits) {
        for start in (0..b.size()).step_by(chunk) {
            let count = chunk.min(b.size() - start);
            let stride = n * size_of::<i64>();
            let column = VecZnx::from_data(
                &Arith::view(part.data())[start * stride..(start + count) * stride],
                n,
                1,
                count,
            );
            let mut right = module.cnv_pvec_right_alloc::<Rg>(n, 1, count, PrepareHint::Reuse);
            module.cnv_pvec_right_prepare(&mut right.to_backend_mut(), &column, scratch);
            let size = a.size() + count - 1;
            let mut dft: VecZnxDftOwned<Arith, Rg> = module.vec_znx_dft_alloc(n, 1, size);
            let mut product = module.vec_znx_big_alloc::<Rg>(n, 1, size);
            for (left_shift, prepared) in &left {
                module.cnv_apply_dft(
                    0,
                    &mut dft.to_backend_mut(),
                    0,
                    &prepared.to_backend_ref(),
                    0,
                    &right.to_backend_ref(),
                    0,
                    1,
                    scratch,
                );
                module.vec_znx_idft_apply(&mut product.to_backend_mut(), 0, &dft.to_backend_ref(), 0, scratch);
                for j in 0..size {
                    add(left_shift + right_shift, start + j, product.at(0, j));
                }
            }
        }
    }
}

/// A linear rounding has no accumulator witness. Its shifts can leave arbitrarily long runs of empty
/// limbs. Shorten gaps below the rounding position without changing which side of a tie the sum lies on.
/// For an integrality test we can also shorten gaps above that position, moving the precision with it.
fn linear_extent(node: &CircuitNode, layouts: &[CircuitValue], b: usize, starts: &mut [i128]) -> (usize, usize) {
    // Each term contributes at most 2^(63 + 63 + b - 1) per limb. Even with usize::MAX terms and
    // the geometric tail of all lower limbs, the part below this gap is less than a quarter unit
    // of the limb above. It can only break an exact tie or distinguish zero, both by its sign.
    let gap = (63 + 63 + b - 1 + usize::BITS as usize + 3).div_ceil(b) as i128;
    let mut ranges: Vec<_> = node
        .terms
        .iter()
        .enumerate()
        .map(|(i, term)| {
            let a = term.factors[0];
            let size = a.limbs.map_or(layouts[a.value].layout.size, |l| l.size);
            (starts[i], starts[i] + size as i128, i)
        })
        .collect();
    let end = ranges.iter().map(|&(_, end, _)| end).max().unwrap_or(0).max(1);
    let mut k = node.k as i128;
    if node.out == CircuitOutput::Zero {
        k = k.min(end * b as i128);
    }
    let cut = (k + b as i128 - 1) / b as i128;
    // Keep the limb containing the rounding position, even when no term reaches it.
    ranges.push((cut - 1, cut, starts.len()));
    ranges.sort_unstable();
    let mut covered = if node.out == CircuitOutput::Zero { 0 } else { cut };
    let mut skipped = 0;
    for (start, stop, i) in ranges {
        skipped += (start - covered - gap).max(0);
        if i == starts.len() {
            k -= skipped * b as i128;
        } else {
            starts[i] -= skipped;
        }
        covered = covered.max(stop);
    }
    (usize::try_from(end - skipped).expect("linear sum size overflow"), k as usize)
}

/// The logical sum of a node, dropping limbs above limb zero as specified by the circuit.
fn node_sum<Rg: OracleRing>(
    module: &Module<Arith>,
    circuit: &Circuit<Rg>,
    values: &[VecZnxOwned<i64, Rg>],
    index: usize,
    scratch: &mut ScratchArena<'_, Arith>,
) -> Sum {
    let node = &circuit.nodes()[index];
    let n = circuit.node_degree(index);
    let base2k = circuit.values()[node.terms[0].factors[0].value].layout.base2k;

    // Limb `j` of the sum weighs `2^(-base2k * (j + 1))`. A term `2^(q * base2k + r) * a`, or `* a * b`, puts
    // `2^r` times limb `j` of `a` at limb `j - q`, or times the product of limbs `i` and `l` at limb `i + l + 1 - q`.
    let mut starts: Vec<_> = node
        .terms
        .iter()
        .map(|term| -i128::from(term.shift.div_euclid(base2k as i64)))
        .collect();
    let (size, k) = match node.out {
        CircuitOutput::Limbs(out) => (values[out].size(), 0),
        _ => match circuit.accumulator(index) {
            Some(layout) => (layout.size, node.k),
            None => linear_extent(node, circuit.values(), base2k, &mut starts),
        },
    };
    let mut sum = Sum {
        n,
        size,
        k,
        words: vec![IBig::ZERO; n.checked_mul(size).expect("node sum size overflow")],
    };

    for (term, first) in node.terms.iter().zip(starts) {
        if first >= size as i128 {
            continue;
        }
        let shift = term.shift.rem_euclid(base2k as i64) as u32;
        let factors = &term.factors;
        let rotation = term.rotation(|v, i| values[v].at(0, 0)[i]);
        images(module, &values[factors[0].value], &factors[0], rotation, n, |left, a| {
            let Some(factor) = factors.get(1) else {
                for j in 0..a.size() {
                    sum.add_limb(
                        first + j as i128,
                        term.coeff,
                        shift + left,
                        a.at(0, j).iter().map(|&c| c as i128),
                    );
                }
                return;
            };
            images(module, &values[factor.value], factor, 0, n, |right, b| {
                convolution(module, a, b, scratch, |bits, limb, words| {
                    sum.add_limb(
                        first + limb as i128 + 1,
                        term.coeff,
                        shift + left + right + bits,
                        words.iter().step_by(words.len() / n).copied(),
                    );
                });
            });
        });
    }

    sum
}

/// Whether node `index` of `circuit` holds on `values`: its sum, limb by limb, is the value it writes, or, rounded
/// at its precision, is canonical the value it writes or an integer, or the value it writes holds the digits of
/// what it reads. A sum that is `claimed` is also those words, limb for limb, and a carry that is `claimed` the one
/// of the rounding of the sum.
fn node_holds<Rg: OracleRing>(
    module: &Module<Arith>,
    circuit: &Circuit<Rg>,
    values: &[VecZnxOwned<i64, Rg>],
    index: usize,
    claimed: &Claimed<Rg>,
    quotient_layout: Option<CircuitValueLayout>,
    scratch: &mut ScratchArena<'_, Arith>,
) -> bool {
    let node: &CircuitNode = &circuit.nodes()[index];
    if node.terms.is_empty() {
        let CircuitOutput::Limbs(out) = node.out else {
            unreachable!("only a limb sum may be empty")
        };
        return (0..values[out].size()).all(|j| values[out].at(0, j).iter().all(|&word| word == 0));
    }
    let n = circuit.node_degree(index);
    let base2k = circuit.values()[node.terms[0].factors[0].value].layout.base2k;
    let out: CircuitValueLayout = match node.out {
        CircuitOutput::Value(out) => circuit.values()[out].layout,
        // The digit layout is an operation of the arithmetic, on what the one factor of the node reads.
        CircuitOutput::Digits(out) => {
            let out: &VecZnxOwned<i64, Rg> = &values[out];
            let factor: &CircuitFactor = &node.terms[0].factors[0];
            let mut image: Option<VecZnxOwned<i64, Rg>> = None;
            let read: &VecZnxOwned<i64, Rg> = read(module, &values[factor.value], factor, 0, n, &mut image);
            let mut digits: VecZnxOwned<i64, Rg> = vec_znx_alloc_zeroed::<Arith, Rg>(n, 1, out.size());
            module.vec_znx_gadget_decompose(
                &mut vec_znx_backend_mut::<Arith, Rg>(&mut digits),
                0,
                &vec_znx_backend_ref::<Arith, Rg>(read),
                0,
                base2k,
                node.k,
                scratch,
            );
            return (0..out.size()).all(|j| digits.at(0, j) == out.at(0, j));
        }
        CircuitOutput::Limbs(out) => {
            // The sum has every limb of the output, and its limbs past them are not read.
            let out: &VecZnxOwned<i64, Rg> = &values[out];
            let sum = node_sum(module, circuit, values, index, scratch);
            return (0..out.size()).all(|j| {
                out.at(0, j)
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| sum.words[j * n + i] == IBig::from(v))
            });
        }
        CircuitOutput::Zero => CircuitValueLayout { n, base2k, size: 0 },
    };
    let sum = node_sum(module, circuit, values, index, scratch);
    if let Claimed::Sum { words, shift } = claimed
        && (words.len() != n * sum.size
            || words
                .iter()
                .enumerate()
                .any(|(i, &v)| sum.words[i] != (IBig::from(v) << *shift as usize)))
    {
        return false;
    }
    let (quotient, remainder) = match claimed {
        Claimed::Carry(q, r) => {
            let fits = |v: &VecZnxOwned<i64, Rg>, l: CircuitValueLayout| v.n() == l.n && v.size() == l.size;
            if !quotient_layout.is_some_and(|l| fits(q, l))
                || !match (circuit.remainder(index), r) {
                    (None, None) => true,
                    (Some(l), Some(v)) => fits(v, l),
                    _ => false,
                }
            {
                return false;
            }
            (Some(q), r.as_ref())
        }
        _ => (None, None),
    };
    // A sum can exceed the wide word of [`Arith`], so its rounding is checked on the integers the normalization of
    // `poulpy-cpu-oracle` is defined by. The digits of the carry and of the output are those of one rounded integer.
    let bits = base2k.checked_mul(sum.size).expect("node sum precision overflow");
    // Beyond the last limb no rounding takes place. Padding cannot affect integrality or the quotient.
    let (k, size) = if node.out == CircuitOutput::Zero {
        let k = sum.k.min(bits);
        (k, k.div_ceil(base2k))
    } else {
        (sum.k, out.size)
    };
    let head = quotient.map_or(0, |q| q.size());
    (0..n).all(|i| {
        let numerator = sum.coefficient(i, base2k);
        let rounded = if k < bits {
            round_ties_even(numerator.clone(), bits - k)
        } else {
            &numerator << (k - bits)
        };
        let mut equal = true;
        if let Some(r) = remainder {
            let error = numerator - (&rounded << (bits - k));
            centered_digits(error, r.size(), base2k, r.size() * base2k, |j, v| equal &= r.at(0, j)[i] == v);
        }
        centered_digits(rounded, head + size, out.base2k, head * out.base2k + k, |j, v| {
            let expected = if j < head {
                quotient.unwrap().at(0, j)[i]
            } else {
                node.out.value().map_or(0, |a| values[a].at(0, j - head)[i])
            };
            equal &= v == expected;
        });
        equal
    })
}

/// Scratch for the operations of [`Arith`] a node of `circuit` runs.
fn scratch<Rg: OracleRing>(module: &Module<Arith>, circuit: &Circuit<Rg>) -> ScratchOwned<Arith> {
    let size: usize = circuit.values().iter().map(|value| value.layout.size).max().unwrap_or(0);
    ScratchOwned::alloc(
        module
            .vec_znx_idft_apply_tmp_bytes()
            .max(<Module<Arith> as CnvOps<Arith, Rg>>::cnv_apply_dft_tmp_bytes(
                module,
                0,
                2 * size,
                size,
                size,
            ))
            .max(<Module<Arith> as CnvOps<Arith, Rg>>::cnv_pvec_left_prepare_tmp_bytes(
                module, size, size,
            ))
            .max(<Module<Arith> as CnvOps<Arith, Rg>>::cnv_pvec_right_prepare_tmp_bytes(
                module, size, size,
            ))
            .max(module.vec_znx_gadget_decompose_tmp_bytes()),
    )
}

/// Whether the assignment `values`, one entry per value of `circuit` at its layout, satisfies it, with `seeds` the
/// seed of each sampled value: a sampled value without one does not. `claimed` holds, per node, what a prover
/// claims of its rounding: nothing, its accumulator, on the limbs of [`Circuit::accumulator`], or its carry. A sum
/// that is not the sum of its node does not satisfy the circuit either, nor does a carry that is not the one of its
/// rounding.
///
/// The nodes are evaluated in order and the evaluation stops at the first that does not hold, so a node reads a
/// private or internal value only after its defining check. A sampled column must match the raw noise addition.
pub(crate) fn satisfies<Rg: OracleRing>(
    module: &Module<Arith>,
    circuit: &Circuit<Rg>,
    values: &[VecZnxOwned<i64, Rg>],
    seeds: &[Option<Seed>],
    claimed: &[Claimed<Rg>],
    quotient: impl Fn(usize) -> Option<CircuitValueLayout>,
) -> bool {
    let input_holds = |((value, data), seed): ((&CircuitValue, &VecZnxOwned<i64, Rg>), &Option<Seed>)| match value.kind {
        CircuitValueKind::Private { k, bound } => {
            let base2k: usize = value.layout.base2k;
            is_canonical(data, base2k, Some(k)) && bound.is_none_or(|bound| is_within(data, base2k, k, bound))
        }
        // The sampled values of a circuit share one PRNG, which its preparation gave `module`.
        CircuitValueKind::Sampled { eta, k, .. } => seed
            .as_ref()
            .is_some_and(|seed| is_sampled(module, data, value.layout.base2k, (eta, k), seed)),
        _ => true,
    };
    if !circuit.values().iter().zip(values).zip(seeds).all(input_holds) {
        return false;
    }

    let mut scratch: ScratchOwned<Arith> = scratch(module, circuit);
    (0..circuit.nodes().len())
        .zip(claimed)
        .all(|(node, claimed)| node_holds(module, circuit, values, node, claimed, quotient(node), &mut scratch.borrow()))
}

#[cfg(test)]
mod tests {
    use poulpy_hal::layouts::{ConjugateInvariant, Ring, Standard};
    use poulpy_vhe::layouts::{CircuitOperand, CircuitOperandRole, CircuitTerm};

    use super::*;

    const N: usize = 8;
    const BASE2K: usize = 4;

    fn value<Rg: OracleRing>(limbs: &[[i64; N]]) -> VecZnxOwned<i64, Rg> {
        let mut value: VecZnxOwned<i64, Rg> = vec_znx_alloc_zeroed::<Arith, Rg>(N, 1, limbs.len());
        for (j, limb) in limbs.iter().enumerate() {
            value.at_mut(0, j).copy_from_slice(limb);
        }
        value
    }

    fn constant(c: i64) -> [i64; N] {
        let mut limb = [0; N];
        limb[0] = c;
        limb
    }

    fn monomial(degree: usize) -> [i64; N] {
        let mut limb = [0; N];
        limb[degree] = 1;
        limb
    }

    fn public(base2k: usize, size: usize) -> CircuitValue {
        CircuitValue {
            layout: CircuitValueLayout { n: N, base2k, size },
            kind: CircuitValueKind::Public,
        }
    }

    fn term(coeff: i64, shift: i64, factors: &[(usize, i64)]) -> CircuitTerm {
        CircuitTerm {
            coeff,
            shift,
            rotate: 0,
            factors: factors
                .iter()
                .map(|&(value, galois)| CircuitFactor::new(value).galois(galois))
                .collect(),
        }
    }

    /// Whether `out`, of one limb, is the sum of `terms` over `inputs` rounded at precision `k`.
    fn holds<Rg: OracleRing>(inputs: &[&[[i64; N]]], terms: Vec<CircuitTerm>, k: usize, out: [i64; N]) -> bool {
        holds_as::<Rg>(inputs, terms, Some(k), &[out])
    }

    /// Whether `out` is the sum of `terms` over `inputs`, rounded at precision `k`, or limb by limb without one.
    fn holds_as<Rg: OracleRing>(inputs: &[&[[i64; N]]], terms: Vec<CircuitTerm>, k: Option<usize>, out: &[[i64; N]]) -> bool {
        let node = CircuitNode {
            terms,
            k: k.unwrap_or(0),
            out: match k {
                Some(_) => CircuitOutput::Value(inputs.len()),
                None => CircuitOutput::Limbs(inputs.len()),
            },
        };
        satisfied::<Rg>(inputs, node, out, None)
    }

    /// Whether `node`, which writes the value after `inputs`, holds on them and `out`, with `sum` its accumulator.
    fn satisfied<Rg: OracleRing>(inputs: &[&[[i64; N]]], node: CircuitNode, out: &[[i64; N]], sum: Option<Vec<i128>>) -> bool {
        claimed::<Rg>(
            BASE2K,
            inputs,
            node,
            out,
            sum.map_or(Claimed::Nothing, |words| Claimed::Sum { words, shift: 0 }),
        )
    }

    /// Whether `node`, which writes the value after `inputs`, holds on them and `out`, with `claimed` what is
    /// claimed of its rounding.
    fn claimed<Rg: OracleRing>(
        base2k: usize,
        inputs: &[&[[i64; N]]],
        node: CircuitNode,
        out: &[[i64; N]],
        claimed: Claimed<Rg>,
    ) -> bool {
        let mut values: Vec<CircuitValue> = inputs.iter().map(|input| public(base2k, input.len())).collect();
        values.push(public(base2k, out.len()));
        let operand = |role: CircuitOperandRole, start: usize| CircuitOperand { role, start, cols: 1 };
        let mut operands: Vec<CircuitOperand> = (0..inputs.len()).map(|i| operand(CircuitOperandRole::Input, i)).collect();
        operands.push(operand(CircuitOperandRole::Output, inputs.len()));
        let circuit: Circuit<Rg> = Circuit::new(values, operands, vec![node]);
        let mut assignment: Vec<VecZnxOwned<i64, Rg>> = inputs.iter().map(|input| value(input)).collect();
        assignment.push(value(out));
        satisfies(
            &Module::<Arith>::new(N as u64),
            &circuit,
            &assignment,
            &vec![None; assignment.len()],
            &[claimed],
            |i| circuit.quotient(i),
        )
    }

    #[test]
    fn test_satisfies_zero_assertion_degree() {
        let terms = vec![
            term(1, 0, &[(0, 1)]),
            CircuitTerm {
                rotate: N as i64,
                ..term(1, 0, &[(0, 1)])
            },
        ];
        let circuit = |degree: Option<usize>| {
            Circuit::<Standard>::with_assertion_degrees(
                vec![public(BASE2K, 1)],
                vec![CircuitOperand {
                    role: CircuitOperandRole::Input,
                    start: 0,
                    cols: 1,
                }],
                vec![CircuitNode {
                    terms: terms.clone(),
                    k: BASE2K,
                    out: CircuitOutput::Zero,
                }],
                degree.into_iter().map(|n| (0, n)),
            )
        };
        let small = circuit(None::<usize>);
        let large = circuit(Some(2 * N));
        assert_ne!(small.encoding(), large.encoding());
        let module = Module::<Arith>::new(2 * N as u64);
        let holds = |c| {
            satisfies(&module, c, &[value(&[constant(1)])], &[None], &[Claimed::Nothing], |i| {
                c.quotient(i)
            })
        };
        assert!(holds(&small));
        assert!(!holds(&large));
    }

    #[test]
    fn test_satisfies_extreme_shifts_and_precision() {
        let a = [constant(1)];
        let linear = |coeff, shift| term(coeff, shift, &[(0, 1)]);
        // 1/16 lies exactly halfway between 0 and 1/8. A term of arbitrarily small
        // magnitude can break the tie, including after larger terms cancel.
        for (coeff, expected) in [(1, 2), (-1, 0), (0, 0)] {
            let terms = vec![linear(1, 0), linear(coeff, i64::MIN), linear(3, -1024), linear(-6, -1025)];
            assert!(holds::<Standard>(&[&a], terms, 3, constant(expected)));
        }
        let integral = |k, terms| {
            satisfied::<Standard>(
                &[&a],
                CircuitNode {
                    terms,
                    k,
                    out: CircuitOutput::Zero,
                },
                &[constant(0)],
                None,
            )
        };
        assert!(integral(usize::MAX, vec![linear(1, 0), linear(-1, 0)]));
        assert!(!integral(usize::MAX, vec![linear(1, 0)]));
        assert!(integral(usize::MAX, vec![term(1, 0, &[(0, 1), (0, 1)]), linear(-1, -4)]));
        // At precision 1027, 2^-1028 is the midpoint between zero and the first positive unit.
        assert!(integral(1027, vec![linear(1, -1024)]));
        assert!(!integral(1027, vec![linear(1, -1024), linear(1, i64::MIN)]));
        assert!(!integral(1028, vec![linear(1, -1024)]));
    }

    #[test]
    fn test_convolution_across_chunks() {
        fn check<Rg: OracleRing>() {
            let x = (1i64 << 61) - 1;
            let a = [x, 1 - x, x - 2];
            let b = [3 - x, x - 4, x - 5];
            // These magnitudes require splitting each coefficient and dividing the right operand
            // into chunks. The two constant polynomials still multiply by ordinary convolution.
            let mut words = vec![0i128; 5 * N];
            for (i, &left) in a.iter().enumerate() {
                for (j, &right) in b.iter().enumerate() {
                    words[(i + j) * N] += i128::from(left) * i128::from(right);
                }
            }
            let node = CircuitNode {
                terms: vec![term(1, 62, &[(0, 1), (1, 1)])],
                k: 0,
                out: CircuitOutput::Value(2),
            };
            assert!(claimed::<Rg>(
                62,
                &[&a.map(constant), &b.map(constant)],
                node,
                &[constant(0)],
                Claimed::Sum { words, shift: 0 }
            ));
        }
        check::<Standard>();
        check::<ConjugateInvariant>();
    }

    #[test]
    fn test_satisfies_full_width_products() {
        fn check<Rg: OracleRing>() {
            let b = 62;
            let x = -(1i64 << 61);
            let operands = [CircuitOperandRole::Input, CircuitOperandRole::Output]
                .into_iter()
                .enumerate()
                .map(|(start, role)| CircuitOperand { role, start, cols: 1 })
                .collect();
            // (-2^61)^2 needs more bits than the four transform primes. Multiplying it
            // by 2^61 + 3 and summing the terms also exceeds a signed 128-bit word.
            let node = CircuitNode {
                terms: vec![term(1, 123, &[(0, 1), (0, 1)]), term(3, 62, &[(0, 1), (0, 1)])],
                k: b,
                out: CircuitOutput::Value(1),
            };
            let circuit = Circuit::<Rg>::new(vec![public(b, 1); 2], operands, vec![node]);
            let m = Module::<Arith>::new(N as u64);
            let mut input = constant(x);
            input[1] = x;
            // In the invariant basis (X + X^-1)^2 = 2 + X^2 + X^-2.
            let mut square = constant(if Rg::WIRE_TAG == Standard::WIRE_TAG { 1 } else { 3 });
            square[1] = 2;
            square[2] = 1;
            let zeros = [0; N];
            let mut values = [value(&[input]), value(&[zeros])];
            let n_limbs = circuit.quotient(0).unwrap().size;
            let mut quotient = vec![[0i64; N]; n_limbs];
            for (i, &c) in square.iter().enumerate() {
                let whole = (IBig::from(c) * (IBig::from(x) * x) * ((IBig::ONE << 61usize) + 3i32)) >> b;
                centered_digits(whole, n_limbs, b, n_limbs * b, |j, v| quotient[j][i] = v);
            }
            let holds = |values: &[_], claim| satisfies(&m, &circuit, values, &[None, None], &[claim], |i| circuit.quotient(i));
            assert!(holds(&values, Claimed::Nothing));
            let scaled = (i128::from(x).pow(2) >> 61) * ((1i128 << 61) + 3);
            let mut words = square.into_iter().map(|c| i128::from(c) * scaled).collect::<Vec<_>>();
            assert!(holds(
                &values,
                Claimed::Sum {
                    words: words.clone(),
                    shift: 61
                }
            ));
            words[0] += 1;
            assert!(!holds(&values, Claimed::Sum { words, shift: 61 }));
            assert!(holds(&values, Claimed::Carry(value(&quotient), None)));
            quotient[0][0] ^= 1;
            assert!(!holds(&values, Claimed::Carry(value(&quotient), None)));
            values[1].at_mut(0, 0)[0] = 1;
            assert!(!holds(&values, Claimed::Nothing));
        }
        // A valid raw word can still exceed i128 after its residual shift.
        let x = 1i64 << 53;
        let node = CircuitNode {
            terms: vec![term(1, 123, &[(0, 1), (0, 1)])],
            k: 62,
            out: CircuitOutput::Value(1),
        };
        let mut words = vec![0; N];
        words[0] = i128::from(x).pow(2);
        for bad in [false, true] {
            words[0] += i128::from(bad);
            assert_eq!(
                claimed::<Standard>(
                    62,
                    &[&[constant(x)]],
                    node.clone(),
                    &[constant(0)],
                    Claimed::Sum {
                        words: words.clone(),
                        shift: 61
                    },
                ),
                !bad
            );
        }
        check::<Standard>();
        check::<ConjugateInvariant>();
    }

    #[test]
    fn test_satisfies_empty_limb_sum() {
        for holds in [holds_as::<Standard>, holds_as::<ConjugateInvariant>] {
            let mut out = [[0; N]; 2];
            assert!(holds(&[], vec![], None, &out));
            out[1][N - 1] = 1;
            assert!(!holds(&[], vec![], None, &out));
        }
    }

    #[test]
    fn test_satisfies_gadget_digits() {
        let digits = |k: usize, factor: CircuitFactor| CircuitNode {
            terms: vec![CircuitTerm {
                coeff: 1,
                shift: 0,
                rotate: 0,
                factors: vec![factor],
            }],
            k,
            out: CircuitOutput::Digits(1),
        };
        // 1/16 + 2/256 + 3/4096 is 291/4096: two digits of 6 bits, 5 and -29, each on a limb of 2 bits over one of 4,
        // 5 = 0 * 16 + 5 and -29 = -2 * 16 + 3.
        let a = [constant(1), constant(2), constant(3)];
        let out = [constant(0), constant(5), constant(-2), constant(3)];
        for holds in [satisfied::<Standard>, satisfied::<ConjugateInvariant>] {
            assert!(holds(&[&a], digits(6, CircuitFactor::new(0)), &out, None));
            let mut other = out;
            other[3] = constant(4);
            assert!(!holds(&[&a], digits(6, CircuitFactor::new(0)), &other, None));
            // The same limbs are not the digits of another width, nor of fewer limbs of the input.
            assert!(!holds(&[&a], digits(7, CircuitFactor::new(0)), &out, None));
            assert!(!holds(&[&a], digits(6, CircuitFactor::new(0).limbs(0, 2)), &out, None));
            // Whole-limb digits of a canonical value are its limbs.
            assert!(holds(&[&a], digits(4, CircuitFactor::new(0)), &a, None));
            assert!(holds(&[&a], digits(8, CircuitFactor::new(0).limbs(0, 2)), &a[..2], None));
        }
    }

    #[test]
    fn test_satisfies_claimed_sum() {
        // X / 16 times the integer polynomial X + 2: limb 0 of the sum is X^2 + 2X, and it rounds to itself.
        let mut b = monomial(1);
        b[0] = 2;
        let mut sum = [0i128; N];
        (sum[1], sum[2]) = (2, 1);
        let mut out = monomial(2);
        out[1] = 2;
        let product = || CircuitNode {
            terms: vec![term(1, 4, &[(0, 1), (1, 1)])],
            k: 4,
            out: CircuitOutput::Value(2),
        };
        let holds = satisfied::<Standard>;
        let inputs: [&[[i64; N]]; 2] = [&[monomial(1)], &[b]];
        assert!(holds(&inputs, product(), &[out], None));
        assert!(holds(&inputs, product(), &[out], Some(sum.to_vec())));
        // Off by one word, by a multiple of the radix the rounding absorbs, and of another length.
        let mut other = sum;
        other[5] = 1;
        assert!(!holds(&inputs, product(), &[out], Some(other.to_vec())));
        other = sum;
        other[2] += 16;
        assert!(!holds(&inputs, product(), &[out], Some(other.to_vec())));
        assert!(!holds(&inputs, product(), &[out], Some(sum[..N - 1].to_vec())));
        assert!(!holds(&inputs, product(), &[out], Some([sum, [0; N]].concat())));
    }

    #[test]
    fn test_satisfies_claimed_carry() {
        // A product of two limbs, at limb `1 - shift / 4` of its sum, rounded to a sixteenth.
        let product = |shift: i64| CircuitNode {
            terms: vec![term(1, shift, &[(0, 1), (1, 1)])],
            k: 4,
            out: CircuitOutput::Value(2),
        };
        let carry = |a: i64, b: i64, shift: i64, out: i64, quotient: &[i64], remainder: Option<[i64; 2]>| {
            let quotient: Vec<[i64; N]> = quotient.iter().map(|c| constant(*c)).collect();
            let remainder = remainder.map(|limbs| value::<Standard>(&limbs.map(constant)));
            claimed::<Standard>(
                BASE2K,
                &[&[constant(a)], &[constant(b)]],
                product(shift),
                &[constant(out)],
                Claimed::Carry(value(&quotient), remainder),
            )
        };
        // 7/16 * 7/16 * 16 is 49/16, three and a sixteenth: the sum has one limb, and its rounding drops no bit.
        // Its words are at most 8 * 8 * 8, so its quotient at most 33, on two limbs.
        assert!(carry(7, 7, 4, 1, &[0, 3], None));
        assert!(!carry(7, 7, 4, 1, &[0, 2], None));
        assert!(!carry(7, 7, 4, 1, &[1, 3], None));
        assert!(!carry(7, 7, 4, 1, &[3], None));
        assert!(!carry(7, 7, 4, 1, &[0, 3], Some([0, 0])));
        // 49/256 is three sixteenths and 1/256: the error is 1/256, and the remainder that error on the two limbs
        // of the sum from the one that holds the precision down, canonical. The sum is at most 2, and its quotient
        // on one limb.
        assert!(carry(7, 7, 0, 3, &[0], Some([0, 1])));
        assert!(!carry(7, 7, 0, 3, &[0], Some([0, 2])));
        assert!(!carry(7, 7, 0, 3, &[0], Some([1, -15])));
        assert!(!carry(7, 7, 0, 3, &[1], Some([0, 1])));
        assert!(!carry(7, 7, 0, 3, &[0], None));
        // A tie goes to the even side, and its remainder is half a sixteenth from the side it came from: 8/256
        // is half a sixteenth above 0, canonical as 1/16 - 8/256, and 24/256 half a sixteenth below 2/16.
        assert!(carry(2, 4, 0, 0, &[0], Some([1, -8])));
        assert!(!carry(2, 4, 0, 0, &[0], Some([0, -8])));
        assert!(carry(6, 4, 0, 2, &[0], Some([0, -8])));
        assert!(!carry(6, 4, 0, 2, &[0], Some([1, -8])));
        // A negative sum: -49/256 is -3/16 - 1/256, of remainder -1/256, and -49/16 is -1/16 less 3, a quotient
        // of limbs 0 and -3.
        assert!(carry(-7, 7, 0, -3, &[0], Some([0, -1])));
        assert!(carry(-7, 7, 4, -1, &[0, -3], None));
    }

    #[test]
    fn test_satisfies_ties_to_even() {
        // 1/16 + 8/256 = 1.5/16 rounds to 2/16, and 1/16 - 8/256 = 0.5/16 to 0.
        assert!(holds::<Standard>(
            &[&[constant(1), constant(8)]],
            vec![term(1, 0, &[(0, 1)])],
            4,
            constant(2)
        ));
        assert!(holds::<Standard>(
            &[&[constant(1), constant(-8)]],
            vec![term(1, 0, &[(0, 1)])],
            4,
            constant(0)
        ));
        assert!(!holds::<Standard>(
            &[&[constant(1), constant(-8)]],
            vec![term(1, 0, &[(0, 1)])],
            4,
            constant(1)
        ));
        // 3 * 2^1 * 3/16 = 18/16 is 2/16 modulo 1, and 2^5 * (1/16 + 3/256) = 2 + 6/16.
        assert!(holds::<Standard>(
            &[&[constant(3)]],
            vec![term(3, 1, &[(0, 1)])],
            4,
            constant(2)
        ));
        assert!(holds::<Standard>(
            &[&[constant(1), constant(3)]],
            vec![term(1, 5, &[(0, 1)])],
            4,
            constant(6)
        ));
        // 7/16 + 1/16 = 8/16 is -8/16 modulo 1, the canonical digit.
        assert!(holds::<Standard>(
            &[&[constant(7)], &[constant(1)]],
            vec![term(1, 0, &[(0, 1)]), term(1, 0, &[(1, 1)])],
            4,
            constant(-8)
        ));
        assert!(!holds::<Standard>(
            &[&[constant(7)], &[constant(1)]],
            vec![term(1, 0, &[(0, 1)]), term(1, 0, &[(1, 1)])],
            4,
            constant(8)
        ));
    }

    #[test]
    fn test_satisfies_ring() {
        let negate = |limb: [i64; N]| limb.map(|c| -c);
        // X * X^7 = -1 and tau_3(X^3) = X^9 = -X in Z[X]/(X^8 + 1); the product of two limbs weighs 2^-8.
        let product = vec![term(1, 4, &[(0, 1), (1, 1)])];
        assert!(holds::<Standard>(
            &[&[monomial(1)], &[monomial(7)]],
            product.clone(),
            4,
            constant(-1)
        ));
        assert!(holds::<Standard>(
            &[&[monomial(3)]],
            vec![term(1, 0, &[(0, 3)])],
            4,
            negate(monomial(1))
        ));
        // (X + X^-1)^2 = 2 + (X^2 + X^-2) and tau_3(X + X^-1) = X^3 + X^-3 in the conjugate-invariant ring.
        let mut square = constant(2);
        square[2] = 1;
        assert!(holds::<ConjugateInvariant>(
            &[&[monomial(1)], &[monomial(1)]],
            product.clone(),
            4,
            square
        ));
        assert!(!holds::<Standard>(&[&[monomial(1)], &[monomial(1)]], product, 4, square));
        assert!(holds::<ConjugateInvariant>(
            &[&[monomial(1)]],
            vec![term(1, 0, &[(0, 3)])],
            4,
            monomial(3)
        ));
    }

    #[test]
    fn test_satisfies_factor_windows() {
        let reads = |factor: CircuitFactor, shift: i64| {
            vec![CircuitTerm {
                coeff: 1,
                shift,
                rotate: 0,
                factors: vec![factor],
            }]
        };
        let mut a = [constant(1), monomial(2), monomial(5)];
        a[2][3] = 3;
        // Limb 1 alone is X^2 / 16, and limbs 1 and 2, at precision 8, are themselves.
        let whole = CircuitFactor::new(0);
        assert!(holds::<Standard>(&[&a], reads(whole.limbs(1, 1), 0), 4, monomial(2)));
        assert!(!holds::<Standard>(&[&a], reads(whole.limbs(0, 1), 0), 4, monomial(2)));
        assert!(holds_as::<Standard>(
            &[&a],
            reads(whole.limbs(1, 2), 0),
            Some(8),
            &[a[1], a[2]]
        ));
        // tau_3(X^2) = X^6 on the window, and the window as an integer polynomial times a limb of another value.
        assert!(holds::<Standard>(
            &[&a],
            reads(whole.limbs(1, 1).galois(3), 0),
            4,
            monomial(6)
        ));
        let product = CircuitTerm {
            coeff: 1,
            shift: 4,
            rotate: 0,
            factors: vec![whole.limbs(1, 1), CircuitFactor::new(1)],
        };
        assert!(holds::<Standard>(&[&a, &[monomial(1)]], vec![product], 4, monomial(3)));
        // Coefficient 3 of limb 2 is 3, a constant polynomial, and coefficient 5 of it is 1.
        assert!(holds::<Standard>(&[&a], reads(whole.limbs(2, 1).coeff(3), 0), 4, constant(3)));
        assert!(holds::<Standard>(&[&a], reads(whole.limbs(2, 1).coeff(5), 0), 4, constant(1)));
        assert!(!holds::<Standard>(
            &[&a],
            reads(whole.limbs(2, 1).coeff(4), 0),
            4,
            constant(1)
        ));
        // The coefficient of every limb: 1/16 at coefficient 0, and 2^8 * 3/4096 = 3/16 at coefficient 3.
        assert!(holds::<Standard>(&[&a], reads(whole.coeff(0), 0), 4, constant(1)));
        assert!(holds::<Standard>(&[&a], reads(whole.coeff(3), 8), 4, constant(3)));
        assert!(holds::<ConjugateInvariant>(
            &[&a],
            reads(whole.limbs(2, 1).coeff(3), 0),
            4,
            constant(3)
        ));
    }

    #[test]
    fn test_satisfies_term_rotation() {
        let rotated = |rotate: i64, factors: &[(usize, i64)]| {
            let mut term: CircuitTerm = term(1, 0, factors);
            term.rotate = rotate;
            vec![term]
        };
        let negate = |limb: [i64; N]| limb.map(|c| -c);
        // X^3 * X^7 = -X^2, X^-1 * X = 1 and X^16 = 1 in Z[X]/(X^8 + 1).
        assert!(holds::<Standard>(
            &[&[monomial(7)]],
            rotated(3, &[(0, 1)]),
            4,
            negate(monomial(2))
        ));
        assert!(holds::<Standard>(&[&[monomial(1)]], rotated(-1, &[(0, 1)]), 4, constant(1)));
        assert!(holds::<Standard>(&[&[monomial(1)]], rotated(16, &[(0, 1)]), 4, monomial(1)));
        assert!(!holds::<Standard>(&[&[monomial(1)]], rotated(8, &[(0, 1)]), 4, monomial(1)));
        // X * tau_3(X^3) = -X^2: the monomial multiplies the image of the factor.
        assert!(holds::<Standard>(
            &[&[monomial(3)]],
            rotated(1, &[(0, 3)]),
            4,
            negate(monomial(2))
        ));
        // X^2 * (X * X^7) = -X^2, the product of two limbs weighing 2^-8.
        let mut product: CircuitTerm = term(1, 4, &[(0, 1), (1, 1)]);
        product.rotate = 2;
        assert!(holds::<Standard>(
            &[&[monomial(1)], &[monomial(7)]],
            vec![product],
            4,
            negate(monomial(2))
        ));
    }

    #[test]
    fn test_satisfies_limbs_output() {
        let sum = vec![term(1, 0, &[(0, 1)]), term(1, 0, &[(1, 1)])];
        let (a, b) = ([constant(7), constant(-8)], [constant(7), constant(3)]);
        // 7 + 7 = 14 stays in its limb, where a canonical sum carries.
        assert!(holds_as::<Standard>(
            &[&a, &b],
            sum.clone(),
            None,
            &[constant(14), constant(-5)]
        ));
        assert!(!holds_as::<Standard>(
            &[&a, &b],
            sum.clone(),
            Some(8),
            &[constant(14), constant(-5)]
        ));
        assert!(holds_as::<Standard>(
            &[&a, &b],
            sum.clone(),
            Some(8),
            &[constant(-2), constant(-5)]
        ));
        assert!(!holds_as::<Standard>(
            &[&a, &b],
            sum.clone(),
            None,
            &[constant(-2), constant(-5)]
        ));
        // An output of fewer limbs drops the last ones, and one of more has zero limbs past the sum.
        assert!(holds_as::<Standard>(&[&a, &b], sum.clone(), None, &[constant(14)]));
        assert!(holds_as::<Standard>(
            &[&a, &b],
            sum.clone(),
            None,
            &[constant(14), constant(-5), constant(0)]
        ));
        assert!(!holds_as::<Standard>(
            &[&a, &b],
            sum,
            None,
            &[constant(14), constant(-5), constant(1)]
        ));
        // A shift by a limb moves limbs, a shift within one scales them, and a monomial and an automorphism act on
        // each: 2^4 * a puts limb 1 at limb 0, and 3 * 2 * X * tau_3(b) is 6 X b limb by limb.
        assert!(holds_as::<Standard>(
            &[&a],
            vec![term(1, 4, &[(0, 1)])],
            None,
            &[constant(-8), constant(0)]
        ));
        let mut scaled: CircuitTerm = term(3, 1, &[(0, 3)]);
        scaled.rotate = 1;
        let x = |c: i64| monomial(1).map(|m| c * m);
        assert!(holds_as::<Standard>(&[&b], vec![scaled], None, &[x(42), x(18)]));
        // A coefficient is written to coefficient 0 of each limb.
        let mut c = [monomial(2), monomial(2)];
        c[1][2] = 5;
        let coefficient = CircuitTerm {
            coeff: 1,
            shift: 0,
            rotate: 0,
            factors: vec![CircuitFactor::new(0).coeff(2)],
        };
        assert!(holds_as::<Standard>(
            &[&c],
            vec![coefficient],
            None,
            &[constant(1), constant(5)]
        ));
    }

    #[test]
    fn test_is_sampled() {
        let module: Module<Arith> = Module::<Arith>::new(N as u64);
        let law = (21, 2 * BASE2K);
        let mut drawn: VecZnxOwned<i64, Standard> = vec_znx_alloc_zeroed::<Arith, Standard>(N, 1, 2);
        module.vec_znx_add_noise(
            BASE2K,
            2 * BASE2K,
            &mut vec_znx_backend_mut::<Arith, Standard>(&mut drawn),
            0,
            Noise::CenteredBinomial { eta: 21 },
            &PrivateSeed::from([1; 32]),
        );
        assert!(is_sampled(&module, &drawn, BASE2K, law, &[1; 32]));
        assert!(!is_sampled(&module, &drawn, BASE2K, law, &[2; 32]));
        // One unit off is within the bound of the law and is not its draw.
        let shift: i64 = if drawn.at(0, 1)[0] < 7 { 1 } else { -1 };
        drawn.at_mut(0, 1)[0] += shift;
        assert!(is_canonical(&drawn, BASE2K, None));
        assert!(!is_sampled(&module, &drawn, BASE2K, law, &[1; 32]));
    }

    #[test]
    fn test_is_canonical_and_within_bound() {
        let canonical = |limbs: &[[i64; N]], k: usize| is_canonical(&value::<Standard>(limbs), BASE2K, Some(k));
        assert!(canonical(&[constant(-8), constant(7)], 8));
        assert!(!canonical(&[constant(8), constant(0)], 8));
        // At precision 6 the last two bits of limb 1 are zero, and at precision 4 limb 1 is.
        assert!(canonical(&[constant(1), constant(4)], 6));
        assert!(!canonical(&[constant(1), constant(2)], 6));
        assert!(!canonical(&[constant(1), constant(4)], 4));

        // 2^8 * (1/16 - 3/256) = 13 and 2^6 * (1/16 + 4/256) = 5.
        let within = |limbs: &[[i64; N]], k: usize, bound: u64| is_within(&value::<Standard>(limbs), BASE2K, k, bound);
        assert!(within(&[constant(1), constant(-3)], 8, 13));
        assert!(!within(&[constant(1), constant(-3)], 8, 12));
        assert!(within(&[constant(-1), constant(3)], 8, 13));
        assert!(within(&[constant(1), constant(4)], 6, 5));
        assert!(!within(&[constant(1), constant(4)], 6, 4));
    }
}
