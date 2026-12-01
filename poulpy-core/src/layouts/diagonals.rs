//! Generic diagonal representation of a square slot-matrix linear map.
//!
//! A homomorphic linear transformation evaluates `w = M·v` where `M` is an
//! `s×s` matrix over the `s = cols` slots and `v` is the slot vector, `s` a power of two. `M` is
//! stored in *diagonal form*: only the non-zero generalized diagonals
//!
//! ```text
//! diag_i[j] = M[j][(j + i) mod s]
//! ```
//!
//! are kept, each under the Galois element `5^i` of the rotation by `i` slots
//! ([`galois_of_rotation`]), in a map `5^i -> diag_i`. This module provides:
//!
//! - [`Diagonals<T>`]: the diagonal map over a scalar `T`
//!   (`f64`, `i64`, a residue of `Z/q`, ...).
//! - [`Evaluate`] — a trait abstracting "a diagonal map that can be evaluated
//!   on a plaintext-domain input". Implemented here for [`Diagonals<T>`];
//!   schemes whose slot domain is complex (CKKS) implement it for their own
//!   complex wrapper (e.g. `poulpy_ckks::layouts::ComplexDiagonals`).
//! - [`DiagonalArithmetic`]: the per-scalar arithmetic used by `evaluate`, given a context: none for a number, the
//!   modulus of a residue ([`ZqResidue`]).
//!
//! [`Diagonals<T>`] is strictly **one-dimensional** — it represents the matrix
//! of a single slot vector of length `slots`. Multi-dimensional packings (e.g.
//! SIMD-batched rows × cols, where the same transform is applied independently
//! to several `slots`-length blocks of one larger value vector) are
//! scheme-specific and belong in a thin wrapper above this type: such a
//! wrapper iterates over each block and calls [`Diagonals::evaluate`] on the
//! corresponding sub-slice. Keeping the core map 1D keeps the algebra clean
//! (`(B·a)[j] = Σ_k B[j][k]·a[k]`) and pushes packing concerns to the scheme
//! layer.
//!
//! A diagonal is stored as **one period** of its values: [`Diagonals::set`]
//! takes a vector whose length divides `slots`, and the diagonal reads
//! `diag_i[j] = v[j mod v.len()]`. A full-length vector is a dense diagonal;
//! a shorter one is a periodic diagonal stored once, which a scheme encodes on
//! that many slots, at a degree smaller by the factor `slots / v.len()`. Every
//! reader indexes modulo the stored length.

use std::{collections::BTreeMap, marker::PhantomData};

use dashu_int::IBig;
use poulpy_hal::api::{ZqAdd, ZqFromIBig, ZqMul, ZqSub};

use super::{
    LinearTransformationLayout, LinearTransformationStrategy, galois_compose, galois_inverse, galois_of_rotation, galois_rotation,
};

/// Element-wise arithmetic on the scalar carried by [`Diagonals`], given its [`Self::Context`].
///
/// Blanket-implemented, with no context, for every numeric scalar that is `Clone` and supports `Zero` / `-` / `*`
/// (`f64`, `i64`, extended-precision floats such as `f128`, etc.), and implemented for the residues [`ZqResidue`] of a
/// modulus `q`, whose context is that modulus, so the diagonal helpers are generic over the scheme's slot scalar.
pub trait DiagonalArithmetic: Clone {
    /// What the arithmetic needs beside the values: `()` for a number, the modulus for a residue.
    type Context;
    /// The additive identity.
    fn zero(ctx: &Self::Context) -> Self;
    /// `self += rhs`.
    fn add_assign(&mut self, rhs: &Self, ctx: &Self::Context);
    /// `self -= rhs`.
    fn sub_assign(&mut self, rhs: &Self, ctx: &Self::Context);
    /// Returns `self * rhs`.
    fn mul(&self, rhs: &Self, ctx: &Self::Context) -> Self;
}

impl<T> DiagonalArithmetic for T
where
    T: Clone + num_traits::Zero + core::ops::Sub<Output = T> + core::ops::Mul<Output = T>,
{
    type Context = ();
    fn zero(_: &()) -> Self {
        <T as num_traits::Zero>::zero()
    }
    fn add_assign(&mut self, rhs: &Self, _: &()) {
        // `num_traits::Zero` implies `Add<Output = Self>`.
        *self = self.clone() + rhs.clone();
    }
    fn sub_assign(&mut self, rhs: &Self, _: &()) {
        *self = self.clone() - rhs.clone();
    }
    fn mul(&self, rhs: &Self, _: &()) -> Self {
        self.clone() * rhs.clone()
    }
}

/// [`DiagonalArithmetic`] of a scalar needing no context, a float or an integer, which generic code calls with
/// `&()`: blanket-implemented for every such scalar, the bound of the real and complex diagonal maps of the schemes.
pub trait RealDiagonalArithmetic: DiagonalArithmetic<Context = ()> {}

impl<T: DiagonalArithmetic<Context = ()>> RealDiagonalArithmetic for T {}

/// A residue `W` in `[0, q)` of the modulus `M`, the scalar of a [`Diagonals`] map over `Z/q`, whose arithmetic is the
/// modulus's: `M` is the precomputed modulus a backend instantiates its words with, `W` those words.
pub struct ZqResidue<W, M> {
    pub value: W,
    _modulus: PhantomData<fn() -> M>,
}

impl<W, M> ZqResidue<W, M> {
    /// The residue `value`, in `[0, q)`.
    pub fn new(value: W) -> Self {
        Self {
            value,
            _modulus: PhantomData,
        }
    }
}

impl<W: Clone, M> Clone for ZqResidue<W, M> {
    fn clone(&self) -> Self {
        Self::new(self.value.clone())
    }
}

impl<W: PartialEq, M> PartialEq for ZqResidue<W, M> {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<W: Eq, M> Eq for ZqResidue<W, M> {}

impl<W: std::fmt::Debug, M> std::fmt::Debug for ZqResidue<W, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.value.fmt(f)
    }
}

impl<W, M> DiagonalArithmetic for ZqResidue<W, M>
where
    W: Clone,
    M: ZqAdd<W> + ZqSub<W> + ZqMul<W> + ZqFromIBig<W>,
{
    type Context = M;
    fn zero(ctx: &M) -> Self {
        Self::new(ctx.zq_from_ibig(&IBig::ZERO))
    }
    fn add_assign(&mut self, rhs: &Self, ctx: &M) {
        self.value = ctx.zq_add(&self.value, &rhs.value);
    }
    fn sub_assign(&mut self, rhs: &Self, ctx: &M) {
        self.value = ctx.zq_sub(&self.value, &rhs.value);
    }
    fn mul(&self, rhs: &Self, ctx: &M) -> Self {
        Self::new(ctx.zq_mul(&self.value, &rhs.value))
    }
}

/// Plaintext-domain evaluator for "a diagonal map that represents a linear
/// transformation on slot vectors".
///
/// Abstracted as a trait so different flavors of diagonal map (real, complex,
/// integer, scheme-specific permutations) share the same call shape:
///
/// ```ignore
/// let out = d.evaluate(input, strategy, &());
/// ```
///
/// `In` / `Out` differ by flavor: real diagonals take `&[T]` → `Vec<T>`; the
/// CKKS complex wrapper takes `(&[T], &[T])` → `(Vec<T>, Vec<T>)` so the same
/// trait covers both.
pub trait Evaluate<In, Out> {
    /// What the scalar arithmetic needs beside the values: `()` for a number, the modulus for a residue.
    type Context;
    /// Evaluates the linear transformation on `input`, following the BSGS
    /// `strategy` so the result matches the homomorphic engine bit-by-bit (up to
    /// scheme precision).
    fn evaluate(&self, input: In, strategy: LinearTransformationStrategy, ctx: &Self::Context) -> Out;
}

/// The non-zero generalized diagonals of a square slot-matrix linear map.
///
/// One-dimensional: the matrix has `slots × slots` shape and every diagonal is a
/// length-`slots` vector, stored as one period of its values (see the module
/// docs). Keys are the Galois elements of the diagonals' rotations, taken modulo `slots`; none
/// conjugates.
/// See the module docs for the diagonal convention and for how schemes layer
/// multi-dimensional packings on top.
#[derive(Clone, Debug)]
pub struct Diagonals<T> {
    slots: usize,
    /// One period of each diagonal, by rotation in `[0, slots)`.
    map: BTreeMap<i64, Vec<T>>,
}

impl<T> Diagonals<T> {
    /// Creates an empty map for a `slots × slots` matrix, `slots` a power of two.
    pub fn new(slots: usize) -> Self {
        assert!(slots.is_power_of_two(), "diagonals require a power-of-two slot count");
        Self {
            slots,
            map: BTreeMap::new(),
        }
    }

    /// Slot vector length (= the matrix dimension this map represents).
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Sets the diagonal of the Galois element `galois` (its rotation taken modulo `slots`) from
    /// one period of its values: `values.len()` divides `slots` and the diagonal reads
    /// `diag[j] = values[j % values.len()]`. A full-length vector is a dense
    /// diagonal; a shorter one stores a periodic diagonal once.
    pub fn set(&mut self, galois: i64, values: Vec<T>) {
        assert!(
            !values.is_empty() && self.slots.is_multiple_of(values.len()),
            "diagonal length ({}) must divide slots ({})",
            values.len(),
            self.slots,
        );
        self.map.insert(galois_rotation(galois, self.slots), values);
    }

    /// Returns one period of the diagonal of the Galois element `galois` (its rotation taken
    /// modulo `slots`), if present: `diag[j] = v[j % v.len()]`.
    pub fn get(&self, galois: i64) -> Option<&Vec<T>> {
        self.map.get(&galois_rotation(galois, self.slots))
    }

    /// The slot count after which the diagonal of `galois` repeats, the length
    /// of its stored period; `None` when the diagonal is absent.
    pub fn period(&self, galois: i64) -> Option<usize> {
        self.get(galois).map(Vec::len)
    }

    /// The Galois elements of the stored non-zero diagonals, by increasing rotation in
    /// `[0, slots)`.
    pub fn galois(&self) -> Vec<i64> {
        self.map.keys().map(|&rotation| galois_of_rotation(rotation)).collect()
    }

    /// True when no diagonal is stored.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Left-rotates `src` by the rotation `k` of the Galois element `galois` into `out`:
    /// `out[j] = src[(j + k) mod src.len()]`.
    ///
    /// The slot-rotation convention of the diagonals, `rot(v, k)[j] = v[(j+k) mod n]`, on a
    /// slice that need not be a stored diagonal: diagonal-map flavors built on this type
    /// (e.g. the CKKS `ComplexDiagonals`) apply their baby and giant pre-rotations with it,
    /// under the same convention as the homomorphic engine. `src` is read as a periodic
    /// vector of a power-of-two length, so `out` may be any multiple of its length: one stored
    /// period rotates into any replication of itself.
    ///
    /// # Panics
    ///
    /// When `galois` conjugates.
    pub fn rotate_slots_into(src: &[T], galois: i64, out: &mut [T])
    where
        T: Clone,
    {
        let n = src.len();
        let k = galois_rotation(galois, n) as usize;
        debug_assert!(out.len().is_multiple_of(n));
        for (j, slot) in out.iter_mut().enumerate() {
            *slot = src[(j + k) % n].clone();
        }
    }
}

impl<T: DiagonalArithmetic> Diagonals<T> {
    /// The diagonals of the map whose output slot `i + q period` sums `w x[(j + q period) mod slots]` over the
    /// `terms` `(i, j, w)`, for every `q < slots / period`: a map that repeats under a common shift of its input and
    /// output by `period`, given by the terms of its first `period` outputs. Term `(i, j, w)` adds `w` at position `i`
    /// of the diagonal of the rotation `(j - i) mod slots`, so terms on one entry add up. Every diagonal a term reaches
    /// is stored over `period` slots, whatever its values.
    ///
    /// # Panics
    ///
    /// When `slots` is not a power of two, `period` is zero or does not divide `slots`, or a term has `i >= period` or
    /// `j >= slots`.
    pub fn from_slot_map(
        slots: usize,
        period: usize,
        terms: impl IntoIterator<Item = (usize, usize, T)>,
        ctx: &T::Context,
    ) -> Self {
        let mut diagonals = Self::new(slots);
        assert!(
            period > 0 && slots.is_multiple_of(period),
            "slot map period must divide the slots"
        );
        for (i, j, w) in terms {
            assert!(i < period && j < slots, "slot map term out of range");
            let offset = (j as i64 - i as i64).rem_euclid(slots as i64);
            diagonals
                .map
                .entry(offset)
                .or_insert_with(|| vec![<T as DiagonalArithmetic>::zero(ctx); period])[i]
                .add_assign(&w, ctx);
        }
        diagonals
    }
}

impl<T: Clone + PartialEq> Diagonals<T> {
    /// Stores every diagonal at the smallest period they all repeat with: the longest of their smallest periods, all
    /// powers of two, the slot count an encoder encodes the map on.
    pub fn shrink_period(&mut self) {
        let period = self.map.values().map(|values| min_period(values)).fold(1, usize::max);
        for values in self.map.values_mut() {
            let len = values.len();
            if len > period {
                values.truncate(period);
            } else if len < period {
                *values = (0..period).map(|t| values[t % len].clone()).collect();
            }
        }
    }
}

/// The smallest `p` dividing `v.len()` with `v[t] == v[t mod p]` for every `t`.
fn min_period<T: PartialEq>(v: &[T]) -> usize {
    let repeats = |p: usize| v.iter().enumerate().all(|(t, x)| *x == v[t % p]);
    let mut period = v.len();
    let (mut rest, mut f) = (v.len(), 2);
    // Periods dividing the length are closed under gcd, so dividing out each prime while the quotient still repeats
    // reaches the smallest.
    while rest > 1 {
        if f * f > rest {
            f = rest;
        }
        if rest.is_multiple_of(f) {
            while rest.is_multiple_of(f) {
                rest /= f;
            }
            while period.is_multiple_of(f) && repeats(period / f) {
                period /= f;
            }
        }
        f += 1;
    }
    period
}

impl<T> Diagonals<T> {
    /// Transposes the underlying matrix in place.
    ///
    /// Uses the identity `diag_i(Mᵀ) = rot(diag_(-i)(M), i)`: every
    /// `(5^j, diag_j(M))` entry is rebucketed to `(5^(-j), rot(diag_j(M), -j))`, the inverse
    /// Galois element. The diagonal vectors are rotated in place via
    /// [`slice::rotate_left`] and the map's value storage is reused — no
    /// per-element clones, no extra `Vec<T>` allocations.
    ///
    /// After [`Self::transpose`], [`Self::evaluate`] on `self` computes
    /// `Mᵀ·v = v·M` (where `M` was the matrix before the call).
    ///
    /// A stored period rotates by the same amount modulo its length.
    pub fn transpose(&mut self) {
        let slots = self.slots as i64;
        let old = std::mem::take(&mut self.map);
        for (j, mut vec) in old {
            // In-place cyclic left rotation by (-j) mod slots, matching the
            // `rot(v, k)[i] = v[(i + k) mod n]` convention.
            let period = vec.len();
            vec.rotate_left((-j).rem_euclid(slots) as usize % period);
            self.map.insert((-j).rem_euclid(slots), vec);
        }
    }
}

impl<'a, T: DiagonalArithmetic> Evaluate<&'a [T], Vec<T>> for Diagonals<T> {
    type Context = T::Context;

    /// Evaluates `M·input` in the clear (the raw `slots × slots` matrix-vector
    /// product), mirroring the homomorphic BSGS schedule (`strategy`) so the
    /// result matches a homomorphic evaluation of the same transform. `input`
    /// has length [`Self::slots`].
    fn evaluate(&self, input: &'a [T], strategy: LinearTransformationStrategy, ctx: &T::Context) -> Vec<T> {
        let slots = self.slots;
        assert_eq!(input.len(), slots, "input length must equal slots");
        let index = LinearTransformationLayout {
            galois: self.galois(),
            slots,
            strategy,
        }
        .index();

        let mut out = vec![T::zero(ctx); slots];
        let mut buff = vec![T::zero(ctx); slots];
        let mut rot_in = vec![T::zero(ctx); slots];
        let mut rot_diag = vec![T::zero(ctx); slots];

        for (g, &giant) in index.giant_galois.iter().enumerate() {
            buff.iter_mut().for_each(|x| *x = T::zero(ctx));
            for &baby in &index.index[g] {
                let diag = self
                    .get(galois_compose(giant, baby))
                    .expect("schedule references a missing diagonal");
                Self::rotate_slots_into(input, baby, &mut rot_in);
                Self::rotate_slots_into(diag, galois_inverse(giant), &mut rot_diag);
                for j in 0..slots {
                    buff[j].add_assign(&rot_in[j].mul(&rot_diag[j], ctx), ctx);
                }
            }
            // Giant rotation, folded straight into the output.
            let giant_rot = galois_rotation(giant, slots) as usize;
            for j in 0..slots {
                out[j].add_assign(&buff[(j + giant_rot) % slots], ctx);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // (M·v)[j] = Σ_k M[j][k] v[k]
    fn matvec(m: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
        m.iter().map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum()).collect()
    }

    fn diagonals_of(m: &[Vec<f64>]) -> Diagonals<f64> {
        let s = m.len();
        let mut d = Diagonals::new(s);
        for i in 0..s {
            let col: Vec<f64> = (0..s).map(|j| m[j][(j + i) % s]).collect();
            if col.iter().any(|&x| x != 0.0) {
                d.set(galois_of_rotation(i as i64), col);
            }
        }
        d
    }

    #[test]
    fn real_evaluate_matches_matvec() {
        let m = vec![
            vec![1.0, 2.0, 3.0, 4.0],
            vec![5.0, 6.0, 7.0, 8.0],
            vec![9.0, 10.0, 11.0, 12.0],
            vec![13.0, 14.0, 15.0, 16.0],
        ];
        let v = vec![1.0, -2.0, 0.5, 3.0];
        let want = matvec(&m, &v);
        let d = diagonals_of(&m);
        for strategy in [
            LinearTransformationStrategy::Direct,
            LinearTransformationStrategy::Bsgs { giant_step: 2 },
        ] {
            let got = d.evaluate(&v, strategy, &());
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-9, "{strategy:?}: {got:?} != {want:?}");
            }
        }
    }

    fn matvec_i64(m: &[Vec<i64>], v: &[i64]) -> Vec<i64> {
        m.iter().map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum()).collect()
    }

    /// The `slots x slots` matrix of [`Diagonals::from_slot_map`]'s terms, repeated under shifts by `period`.
    fn dense_of(slots: usize, period: usize, terms: &[(usize, usize, i64)]) -> Vec<Vec<i64>> {
        let mut m = vec![vec![0; slots]; slots];
        for q in 0..slots / period {
            for &(i, j, w) in terms {
                m[i + q * period][(j + q * period) % slots] += w;
            }
        }
        m
    }

    fn assert_evaluates(d: &Diagonals<i64>, m: &[Vec<i64>]) {
        let v: Vec<i64> = (0..m.len() as i64).map(|x| 3 * x - 7).collect();
        let want = matvec_i64(m, &v);
        for strategy in [
            LinearTransformationStrategy::Direct,
            LinearTransformationStrategy::Bsgs { giant_step: 2 },
        ] {
            assert_eq!(d.evaluate(&v, strategy, &()), want, "{strategy:?}");
        }
    }

    #[test]
    fn from_slot_map_matches_matvec() {
        // Two terms on entry (1, 5) add up, and the zero term stores diagonal 1 all the same.
        let terms = [(0, 3, 2), (1, 5, 4), (1, 5, -1), (2, 2, 7), (5, 0, 3), (7, 1, -2), (6, 7, 0)];
        let d = Diagonals::from_slot_map(8, 8, terms, &());
        assert_eq!(d.galois(), (0..5).map(galois_of_rotation).collect::<Vec<_>>());
        assert!(d.galois().iter().all(|&p| d.period(p) == Some(8)));
        assert_evaluates(&d, &dense_of(8, 8, &terms));
    }

    /// Arithmetic modulo an odd `q` below `2^31`, on `u64` residues.
    struct SmallModulus(u64);

    impl ZqAdd<u64> for SmallModulus {
        fn zq_add(&self, a: &u64, b: &u64) -> u64 {
            (a + b) % self.0
        }
    }

    impl ZqSub<u64> for SmallModulus {
        fn zq_sub(&self, a: &u64, b: &u64) -> u64 {
            (a + self.0 - b) % self.0
        }
    }

    impl ZqMul<u64> for SmallModulus {
        fn zq_mul(&self, a: &u64, b: &u64) -> u64 {
            (a * b) % self.0
        }
    }

    impl ZqFromIBig<u64> for SmallModulus {
        fn zq_from_ibig(&self, value: &IBig) -> u64 {
            let q = IBig::from(self.0);
            u64::try_from(((value % &q) + &q) % &q).expect("a residue fits the word")
        }
    }

    /// A map over the residues of a modulus evaluates as the integer map reduced modulo it, on every strategy.
    #[test]
    fn residue_diagonals_evaluate_as_the_integer_map() {
        let q: u64 = 65537;
        let modulus = SmallModulus(q);
        let residue = |x: i64| ZqResidue::<u64, SmallModulus>::new(x.rem_euclid(q as i64) as u64);
        let terms = [
            (0, 3, 2i64),
            (1, 5, 40000),
            (1, 5, -1),
            (2, 2, 7),
            (5, 0, 30000),
            (7, 1, -2),
            (6, 7, 0),
        ];
        let integers = Diagonals::from_slot_map(8, 8, terms, &());
        let residues = Diagonals::from_slot_map(8, 8, terms.map(|(i, j, w)| (i, j, residue(w))), &modulus);
        let input: Vec<i64> = (0..8).map(|j| 9000 * j - 31000).collect();
        let input_residues: Vec<_> = input.iter().map(|&x| residue(x)).collect();
        for strategy in [
            LinearTransformationStrategy::Direct,
            LinearTransformationStrategy::Bsgs { giant_step: 2 },
            LinearTransformationStrategy::Bsgs { giant_step: 4 },
        ] {
            let want: Vec<_> = integers.evaluate(&input, strategy, &()).into_iter().map(residue).collect();
            assert_eq!(residues.evaluate(&input_residues, strategy, &modulus), want, "{strategy:?}");
        }
    }

    #[test]
    fn from_slot_map_repeats_over_the_period() {
        let terms = [(0, 1, 5), (1, 11, -3), (2, 2, 1), (3, 7, 2)];
        let d = Diagonals::from_slot_map(16, 4, terms, &());
        assert!(d.galois().iter().all(|&p| d.period(p) == Some(4)));
        assert_evaluates(&d, &dense_of(16, 4, &terms));
    }

    #[test]
    fn shrink_period_stores_the_common_smallest_period() {
        let rot = galois_of_rotation;
        let mut d = Diagonals::new(16);
        d.set(rot(0), vec![1, 2, 3, 4, 1, 2, 3, 4]);
        d.set(rot(1), vec![4, 5]);
        d.set(rot(5), vec![6; 16]);
        let m: Vec<Vec<i64>> = (0..16)
            .map(|r| {
                (0..16)
                    .map(|c| d.get(rot(c as i64 - r as i64)).map_or(0, |v| v[r % v.len()]))
                    .collect()
            })
            .collect();
        d.shrink_period();
        assert_eq!(d.get(rot(0)), Some(&vec![1, 2, 3, 4]));
        assert_eq!(d.get(rot(1)), Some(&vec![4, 5, 4, 5]));
        assert_eq!(d.get(rot(5)), Some(&vec![6; 4]));
        assert_evaluates(&d, &m);

        let mut powers = Diagonals::from_slot_map(16, 16, (0..16).map(|i| (i, (i + 3) % 16, (i % 4) as i64)), &());
        powers.shrink_period();
        assert_eq!(powers.get(rot(3)), Some(&vec![0, 1, 2, 3]));

        let mut empty = Diagonals::<i64>::new(8);
        empty.shrink_period();
        assert!(empty.is_empty());
    }

    #[test]
    #[should_panic(expected = "slot map period must divide the slots")]
    fn from_slot_map_rejects_a_period_not_dividing_the_slots() {
        Diagonals::from_slot_map(16, 5, [(0, 0, 1i64)], &());
    }

    #[test]
    #[should_panic(expected = "slot map period must divide the slots")]
    fn from_slot_map_rejects_a_zero_period() {
        Diagonals::from_slot_map(16, 0, [(0, 0, 1i64)], &());
    }

    #[test]
    #[should_panic(expected = "slot map term out of range")]
    fn from_slot_map_rejects_an_output_past_the_period() {
        Diagonals::from_slot_map(16, 4, [(4, 0, 1i64)], &());
    }

    #[test]
    #[should_panic(expected = "slot map term out of range")]
    fn from_slot_map_rejects_an_input_past_the_slots() {
        Diagonals::from_slot_map(16, 4, [(0, 16, 1i64)], &());
    }

    #[test]
    fn transpose_evaluate_matches_matvec_transpose() {
        // After d.transpose(), d.evaluate(v) should equal Mᵀ·v == v·M.
        let m = vec![
            vec![1.0, 2.0, 3.0, 4.0],
            vec![5.0, 6.0, 7.0, 8.0],
            vec![9.0, 10.0, 11.0, 12.0],
            vec![13.0, 14.0, 15.0, 16.0],
        ];
        let v = vec![1.0, -2.0, 0.5, 3.0];
        let mt: Vec<Vec<f64>> = (0..4).map(|i| (0..4).map(|j| m[j][i]).collect()).collect();
        let want = matvec(&mt, &v);
        let mut dt = diagonals_of(&m);
        dt.transpose();
        for strategy in [
            LinearTransformationStrategy::Direct,
            LinearTransformationStrategy::Bsgs { giant_step: 2 },
        ] {
            let got = dt.evaluate(&v, strategy, &());
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-9, "{strategy:?}: {got:?} != {want:?}");
            }
        }
    }
}
