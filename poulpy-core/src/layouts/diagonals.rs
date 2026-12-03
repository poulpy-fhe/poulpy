//! Generic diagonal representation of a square slot-matrix linear map.
//!
//! A homomorphic linear transformation evaluates `w = M·v` where `M` is an
//! `s×s` matrix over the `s` slots of a plaintext and `v` is the slot vector. The Galois elements
//! permute the slots, `σ_g(v)[j] = v[src_g(j)]`, as the scheme's plaintext layout fixes: the
//! [`SlotPermutation`] the scheme implements, core knowing no rows, columns or slot order. `M` is
//! stored in *diagonal form*: only the non-zero generalized diagonals
//!
//! ```text
//! diag_g[j] = M[j][src_g(j)]
//! ```
//!
//! are kept, each under its Galois element `g`, so that `M·v = Σ_g diag_g ⊙ σ_g(v)`. Core's
//! layout, [`RotationSlots`], has the `s` slots of one row the rotations `5^i` permute,
//! `src_(5^i)(j) = (j + i) mod s`, so `diag_i[j] = M[j][(j + i) mod s]` under the Galois element
//! `5^i` of the rotation by `i` slots
//! ([`galois_of_rotation`]). This module provides:
//!
//! - [`Diagonals<T, L>`]: the diagonal map over a scalar `T`
//!   (`f64`, `i64`, a residue of `Z/q`, ...) and a slot layout `L`, [`RotationSlots`] by default.
//! - [`SlotPermutation`], the slot layout a map reads its slots through, and [`RotationSlots`].
//! - [`Evaluate`] — a trait abstracting "a diagonal map that can be evaluated
//!   on a plaintext-domain input". Implemented here for [`Diagonals<T, L>`];
//!   schemes whose slot domain is complex (CKKS) implement it for their own
//!   complex wrapper (e.g. `poulpy_ckks::layouts::ComplexDiagonals`).
//! - The scalar arithmetic `evaluate`, `compose`, `scale` and the slot-map builders run is a [`ScalarRing`] value:
//!   [`PlainRing`](super::PlainRing) for a number, [`ZqRing`](super::ZqRing) for the residues of a modulus of `Z/q`.
//!
//! [`Diagonals<T, L>`] is **one-dimensional** — it represents the matrix
//! of a single slot vector of length `slots`. Multi-dimensional packings (e.g.
//! SIMD-batched rows × cols, where the same transform is applied independently
//! to several `slots`-length blocks of one larger value vector) are
//! scheme-specific and belong in a thin wrapper above this type, or in the scheme's
//! [`SlotPermutation`]: such a wrapper iterates over each block and calls
//! [`Diagonals::evaluate`] on the corresponding sub-slice. Keeping the core map 1D keeps the
//! algebra clean (`(B·a)[j] = Σ_k B[j][k]·a[k]`) and pushes packing concerns to the scheme layer.
//!
//! A diagonal is stored as **one period** of its values: [`Diagonals::set`]
//! takes a vector whose length divides `slots`, and the diagonal reads
//! `diag[j] = v[tile(j, v.len())]`, the layout's [`SlotPermutation::tile`], `j mod v.len()` on
//! [`RotationSlots`]. A full-length vector is a dense diagonal;
//! a shorter one is a periodic diagonal stored once, which a scheme encodes on
//! that many slots, at a degree smaller by the factor `slots / v.len()`. Every
//! reader indexes through the tiling of the stored length.

use std::collections::BTreeMap;

use num_traits::ToPrimitive;

use super::{
    Base2K, LinearTransformationLayout, LinearTransformationStrategy, PlainScalar, ScalarRing, TorusPrecision, galois_compose,
    galois_from_parts, galois_inverse, galois_of_rotation, galois_parts, galois_rotation,
};

/// Plaintext-domain evaluator for "a diagonal map that represents a linear
/// transformation on slot vectors".
///
/// Abstracted as a trait so different flavors of diagonal map (real, complex,
/// integer, scheme-specific permutations) share the same call shape:
///
/// ```ignore
/// let out = d.evaluate(input, strategy, &PlainRing);
/// ```
///
/// `In` / `Out` differ by flavor: [`Diagonals<T, L>`] takes `&[T]` → `Vec<T>`; the
/// CKKS complex wrapper takes `(&[T], &[T])` → `(Vec<T>, Vec<T>)` so the same
/// trait covers both.
pub trait Evaluate<In, Out, R> {
    /// Evaluates the linear transformation on `input` with the scalar arithmetic of `ring`, following the BSGS
    /// `strategy` so the result matches the homomorphic engine bit-by-bit (up to
    /// scheme precision).
    fn evaluate(&self, input: In, strategy: LinearTransformationStrategy, ring: &R) -> Out;
}

/// How the Galois elements permute the slots of a plaintext layout, which the scheme's encoder fixes: the only
/// view core's diagonal maps have of their slots.
///
/// The elements the layout serves act as a group on its slots: `src_g` is a permutation, `src_g ∘ src_h`
/// is `src_(g h)`, and the identity leaves every slot. A stored period of `len` slots, a power of two dividing
/// [`Self::slots`], is a quotient of the layout: [`Self::tile`] maps the first `len` slots onto themselves, and
/// `tile(src_g(j), len) = tile(src_g(tile(j, len)), len)` for every element `g` and slot `j`.
pub trait SlotPermutation {
    /// The number of slots, the dimension of the maps over them.
    fn slots(&self) -> usize;

    /// The slot count of the maps' [`LinearTransformationLayout`]: the rotations of their Galois elements are taken
    /// modulo it.
    fn rotations(&self) -> usize;

    /// The Galois element the diagonal of `galois` is keyed by: elements permuting the slots alike share it.
    ///
    /// # Panics
    ///
    /// When `galois` does not permute these slots.
    fn canonical(&self, galois: i64) -> i64;

    /// Writes into `out[j]`, for every slot `j < out.len()`, `out.len()` at most [`Self::slots`], the slot whose
    /// value `galois` brings to `j`: `σ_galois(v)[j] = v[out[j]]`.
    ///
    /// # Panics
    ///
    /// When `galois` does not permute these slots.
    fn sources_into(&self, galois: i64, out: &mut [usize]);

    /// The canonical Galois element bringing the value of slot `source` to slot `slot`.
    fn between(&self, slot: usize, source: usize) -> i64;

    /// The position of slot `slot` in a stored period of `len` slots: `slot mod len` unless the layout says
    /// otherwise.
    fn tile(&self, slot: usize, len: usize) -> usize {
        slot % len
    }
}

/// The `slots` slots of one row, which the rotations `5^i` permute, `src_(5^i)(j) = (j + i) mod slots`, `slots` a
/// power of two: the layout of [`Diagonals::new`]. The generator `-1` does not permute them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotationSlots {
    slots: usize,
}

impl RotationSlots {
    /// The layout of `slots` slots.
    ///
    /// # Panics
    ///
    /// When `slots` is not a power of two.
    pub fn new(slots: usize) -> Self {
        assert!(slots.is_power_of_two(), "diagonals require a power-of-two slot count");
        Self { slots }
    }

    /// The rotation of `galois` modulo the slot count.
    fn rotation(&self, galois: i64) -> usize {
        let (minus_one, rotation) = galois_parts(galois);
        assert!(!minus_one, "the generator -1 does not permute rotation slots");
        rotation as usize % self.slots
    }
}

impl SlotPermutation for RotationSlots {
    fn slots(&self) -> usize {
        self.slots
    }

    fn rotations(&self) -> usize {
        self.slots
    }

    fn canonical(&self, galois: i64) -> i64 {
        galois_of_rotation(self.rotation(galois) as i64)
    }

    fn sources_into(&self, galois: i64, out: &mut [usize]) {
        let rotation: usize = self.rotation(galois);
        for (slot, source) in out.iter_mut().enumerate() {
            *source = (slot + rotation) % self.slots;
        }
    }

    fn between(&self, slot: usize, source: usize) -> i64 {
        galois_of_rotation((source as i64 - slot as i64).rem_euclid(self.slots as i64))
    }
}

/// The non-zero generalized diagonals of a square slot-matrix linear map over the slots of the layout `L`.
///
/// One-dimensional: the matrix has `slots × slots` shape and every diagonal is a
/// length-`slots` vector, stored as one period of its values (see the module
/// docs). Keys are the Galois elements of the diagonals in the layout's canonical form
/// ([`SlotPermutation::canonical`]).
/// See the module docs for the diagonal convention and for how schemes layer
/// multi-dimensional packings on top.
#[derive(Clone, Debug)]
pub struct Diagonals<T, L = RotationSlots> {
    layout: L,
    /// One period of each diagonal, by the exponents of `-1` and of `5` of its canonical Galois element.
    map: BTreeMap<(bool, i64), Vec<T>>,
}

impl<T> Diagonals<T> {
    /// Creates an empty map for a `slots × slots` matrix over [`RotationSlots`], `slots` a power of two.
    pub fn new(slots: usize) -> Self {
        Self::with_layout(RotationSlots::new(slots))
    }

    /// Left-rotates `src` by the rotation `k` of the Galois element `galois` into `out`:
    /// `out[j] = src[(j + k) mod src.len()]`.
    ///
    /// The slot-rotation convention of [`RotationSlots`], `rot(v, k)[j] = v[(j+k) mod n]`, on a
    /// slice that need not be a stored diagonal: diagonal-map flavors built on this type
    /// (e.g. the CKKS `ComplexDiagonals`) apply their baby and giant pre-rotations with it,
    /// under the same convention as the homomorphic engine. `src` is read as a periodic
    /// vector of a power-of-two length, so `out` may be any multiple of its length: one stored
    /// period rotates into any replication of itself.
    ///
    /// # Panics
    ///
    /// When `galois` carries the generator `-1`.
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

impl<T, L: SlotPermutation> Diagonals<T, L> {
    /// Creates an empty map for a matrix over the slots of `layout`.
    pub fn with_layout(layout: L) -> Self {
        Self {
            layout,
            map: BTreeMap::new(),
        }
    }

    /// The slot layout of the map.
    pub fn layout(&self) -> &L {
        &self.layout
    }

    /// Slot vector length (= the matrix dimension this map represents).
    pub fn slots(&self) -> usize {
        self.layout.slots()
    }

    /// The slot count of the map's [`LinearTransformationLayout`] ([`SlotPermutation::rotations`]).
    pub fn rotations(&self) -> usize {
        self.layout.rotations()
    }

    /// The key of the diagonal of `galois`.
    fn key(&self, galois: i64) -> (bool, i64) {
        galois_parts(self.layout.canonical(galois))
    }

    /// Sets the diagonal of the Galois element `galois`, in the layout's canonical form, from
    /// one period of its values: `values.len()` divides `slots` and the diagonal reads
    /// `diag[j] = values[tile(j, values.len())]`. A full-length vector is a dense
    /// diagonal; a shorter one stores a periodic diagonal once.
    ///
    /// # Panics
    ///
    /// When the length does not divide `slots`, or `galois` does not permute the layout's slots.
    pub fn set(&mut self, galois: i64, values: Vec<T>) {
        assert!(
            !values.is_empty() && self.slots().is_multiple_of(values.len()),
            "diagonal length ({}) must divide slots ({})",
            values.len(),
            self.slots(),
        );
        let key = self.key(galois);
        self.map.insert(key, values);
    }

    /// Returns one period of the diagonal of the Galois element `galois`, in the layout's
    /// canonical form, if present: `diag[j] = v[tile(j, v.len())]`.
    pub fn get(&self, galois: i64) -> Option<&Vec<T>> {
        self.map.get(&self.key(galois))
    }

    /// The slot count after which the diagonal of `galois` repeats, the length
    /// of its stored period; `None` when the diagonal is absent.
    pub fn period(&self, galois: i64) -> Option<usize> {
        self.get(galois).map(Vec::len)
    }

    /// The canonical Galois elements of the stored non-zero diagonals, by increasing rotation,
    /// those carrying the generator `-1` last.
    pub fn galois(&self) -> Vec<i64> {
        self.map
            .keys()
            .map(|&(minus_one, rotation)| galois_from_parts(minus_one, rotation))
            .collect()
    }

    /// True when no diagonal is stored.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Applies `galois` to the slot vector `src` under the map's layout into `out`:
    /// `out[j] = src[tile(src_galois(j), src.len())]` for every `j < out.len()`, `src` read as a
    /// periodic vector whose length divides [`Self::slots`] and `out` at most that long. On
    /// [`RotationSlots`] it is [`Diagonals::rotate_slots_into`].
    ///
    /// # Panics
    ///
    /// When `galois` does not permute the layout's slots.
    pub fn permute_slots_into(&self, src: &[T], galois: i64, out: &mut [T])
    where
        T: Clone,
    {
        let mut sources: Vec<usize> = vec![0; out.len()];
        self.layout.sources_into(galois, &mut sources);
        for (slot, source) in out.iter_mut().zip(sources) {
            *slot = src[self.layout.tile(source, src.len())].clone();
        }
    }
}

impl<T: Clone> Diagonals<T> {
    /// The diagonals of the map whose output slot `i + q period` sums `w x[(j + q period) mod slots]` over the
    /// `terms` `(i, j, w)`, for every `q < slots / period`: a map that repeats under a common shift of its input and
    /// output by `period`, given by the terms of its first `period` outputs. Term `(i, j, w)` adds `w` at position `i`
    /// of the diagonal of the rotation `(j - i) mod slots`, so terms on one entry add up, by the arithmetic of `ring`.
    /// Every diagonal a term reaches is stored over `period` slots, whatever its values. It is
    /// [`Diagonals::from_slot_terms`] on [`RotationSlots`].
    ///
    /// # Panics
    ///
    /// When `slots` is not a power of two, `period` is zero or does not divide `slots`, or a term has `i >= period` or
    /// `j >= slots`.
    pub fn from_slot_map<R: ScalarRing<T>>(
        slots: usize,
        period: usize,
        terms: impl IntoIterator<Item = (usize, usize, T)>,
        ring: &R,
    ) -> Self {
        Self::from_slot_terms(RotationSlots::new(slots), period, terms, ring)
    }
}

impl<T: Clone, L: SlotPermutation> Diagonals<T, L> {
    /// The diagonals over the slots of `layout` of the map given by the terms of its first `period` outputs: term
    /// `(i, j, w)` adds `w` at position `i` of the diagonal of the element bringing slot `j` to slot `i`
    /// ([`SlotPermutation::between`]), so terms on one entry add up, by the arithmetic of `ring`. Every output slot
    /// at position `i` of the period ([`SlotPermutation::tile`]) takes the same diagonal values. Every diagonal a
    /// term reaches is stored over `period` slots, whatever its values.
    ///
    /// # Panics
    ///
    /// When `period` is zero or does not divide the layout's slot count, or a term has `i >= period` or
    /// `j >= slots`.
    pub fn from_slot_terms<R: ScalarRing<T>>(
        layout: L,
        period: usize,
        terms: impl IntoIterator<Item = (usize, usize, T)>,
        ring: &R,
    ) -> Self {
        let mut diagonals = Self::with_layout(layout);
        let slots = diagonals.slots();
        assert!(
            period > 0 && slots.is_multiple_of(period),
            "slot map period must divide the slots"
        );
        for (i, j, w) in terms {
            assert!(i < period && j < slots, "slot map term out of range");
            let key = galois_parts(diagonals.layout.between(i, j));
            let diagonal = diagonals.map.entry(key).or_insert_with(|| vec![ring.zero(); period]);
            ring.add_assign(&mut diagonal[i], &w);
        }
        diagonals
    }

    /// The composition `self ∘ rhs` (apply `rhs` first): the diagonal form of the matrix product
    /// `self · rhs`, by the arithmetic of `ring`.
    ///
    /// The two slot counts may differ as long as one divides the other, the smaller map read
    /// periodically over the larger one's layout, which the result takes. Galois elements compose,
    /// `diag_(a b)[j] += A_a[j] B_b[src_a(j)]`, in the order of [`Self::galois`] on both sides, so
    /// the result carries at most `|A| |B|` diagonals, fewer when products coincide. Each stored
    /// period is read through its tiling, and an output diagonal is stored at the longest period
    /// of its terms.
    ///
    /// # Panics
    ///
    /// When neither slot count divides the other.
    pub fn compose<R: ScalarRing<T>>(&self, rhs: &Self, ring: &R) -> Self
    where
        L: Clone,
    {
        let (ta, tb) = (self.slots(), rhs.slots());
        assert!(
            ta.is_multiple_of(tb) || tb.is_multiple_of(ta),
            "compose requires nested tiles, got {ta} and {tb}"
        );
        let mut out = Self::with_layout(if ta >= tb { self.layout.clone() } else { rhs.layout.clone() });
        let mut sources: Vec<usize> = vec![0; out.slots()];
        for (&(a_minus_one, a_rotation), a) in &self.map {
            let ga: i64 = out.layout.canonical(galois_from_parts(a_minus_one, a_rotation));
            out.layout.sources_into(ga, &mut sources);
            for (&(b_minus_one, b_rotation), b) in &rhs.map {
                let key = out.key(galois_compose(ga, galois_from_parts(b_minus_one, b_rotation)));
                let len = out.map.get(&key).map_or(1, Vec::len).max(a.len()).max(b.len());
                let mut acc: Vec<T> = (0..len)
                    .map(|j| {
                        out.map
                            .get(&key)
                            .map_or_else(|| ring.zero(), |v| v[out.layout.tile(j, v.len())].clone())
                    })
                    .collect();
                for (j, value) in acc.iter_mut().enumerate() {
                    let term = ring.mul(&a[out.layout.tile(j, a.len())], &b[out.layout.tile(sources[j], b.len())]);
                    ring.add_assign(value, &term);
                }
                out.map.insert(key, acc);
            }
        }
        out
    }

    /// Multiplies every stored value by `scale`, by the arithmetic of `ring`.
    pub fn scale<R: ScalarRing<T>>(&mut self, scale: &T, ring: &R) {
        for values in self.map.values_mut() {
            for value in values.iter_mut() {
                *value = ring.mul(value, scale);
            }
        }
    }
}

impl<T, L: SlotPermutation> Diagonals<T, L> {
    /// Transposes the underlying matrix in place.
    ///
    /// Uses the identity `diag_g(Mᵀ)[j] = diag_(g^-1)(M)[src_g(j)]`: every `(h, diag_h(M))`
    /// entry is rebucketed to the inverse Galois element `h^-1`, its stored period permuted by
    /// `h^-1` through the layout's tiling, in place by swaps along the cycles of that
    /// permutation, the map's value storage reused — no per-element clones, no extra `Vec<T>`
    /// allocations.
    ///
    /// After [`Self::transpose`], [`Self::evaluate`] on `self` computes
    /// `Mᵀ·v = v·M` (where `M` was the matrix before the call).
    pub fn transpose(&mut self) {
        let old = std::mem::take(&mut self.map);
        for ((minus_one, rotation), mut values) in old {
            let inverse: i64 = self.layout.canonical(galois_inverse(galois_from_parts(minus_one, rotation)));
            let mut sources: Vec<usize> = vec![0; values.len()];
            self.layout.sources_into(inverse, &mut sources);
            for source in sources.iter_mut() {
                *source = self.layout.tile(*source, values.len());
            }
            permute_in_place(&mut values, &mut sources);
            self.map.insert(galois_parts(inverse), values);
        }
    }
}

/// Rearranges `values` in place so that `values[j]` takes the value at `sources[j]`, `sources` a permutation of the
/// positions, which it leaves as the identity: one swap per move along each cycle.
fn permute_in_place<T>(values: &mut [T], sources: &mut [usize]) {
    for start in 0..values.len() {
        let mut j: usize = start;
        loop {
            let source: usize = sources[j];
            sources[j] = j;
            if source == start || source == j {
                break;
            }
            values.swap(j, source);
            j = source;
        }
    }
}

impl<T: Clone + PartialEq, L> Diagonals<T, L> {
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

impl<T: PlainScalar + PartialOrd + ToPrimitive, L> Diagonals<T, L> {
    /// The `k` of the fewest limbs of `2^base2k` that hold every integer up to the largest magnitude among the entries
    /// of the diagonals, scaled by `2^log_scale`: one limb for an empty map, and [`i128::BITS`] limbs past the
    /// integers of an `i128`. The largest magnitude is read as an `f64`, rounded up.
    ///
    /// A scheme whose encoding bounds the coefficients of a plaintext by the entries of its diagonal allocates the
    /// diagonals at this `k`, whatever their scale: entries below one take fewer limbs than their scale does.
    pub fn smallest_k(&self, base2k: Base2K, log_scale: usize) -> TorusPrecision {
        let zero = T::zero();
        let mut largest = zero;
        for &entry in self.map.values().flatten() {
            let magnitude = if entry < zero { zero - entry } else { entry };
            if magnitude > largest {
                largest = magnitude;
            }
        }
        let limbs = largest
            .to_f64()
            .map(|largest| largest * 2f64.powi(log_scale as i32))
            .filter(|&scaled| scaled < 2f64.powi(126))
            .map_or(i128::BITS as usize, |scaled| {
                let bound = scaled.ceil() as i128;
                // The `f64` is the entry to within one part in `2^52`.
                base2k.fewest_limbs(bound + (bound >> 52) + 1)
            });
        ((limbs * base2k.as_usize()) as u32).into()
    }
}

impl<'a, T: Clone, R: ScalarRing<T>, L: SlotPermutation> Evaluate<&'a [T], Vec<T>, R> for Diagonals<T, L> {
    /// Evaluates `M·input` in the clear (the raw `slots × slots` matrix-vector
    /// product), mirroring the homomorphic BSGS schedule (`strategy`) so the
    /// result matches a homomorphic evaluation of the same transform. `input`
    /// has length [`Self::slots`].
    fn evaluate(&self, input: &'a [T], strategy: LinearTransformationStrategy, ring: &R) -> Vec<T> {
        let slots = self.slots();
        assert_eq!(input.len(), slots, "input length must equal slots");
        let index = LinearTransformationLayout {
            galois: self.galois(),
            slots: self.rotations(),
            strategy,
        }
        .index();

        let zero: T = ring.zero();
        let mut out = vec![zero.clone(); slots];
        let mut buff = vec![zero.clone(); slots];
        let mut rot_in = vec![zero.clone(); slots];
        let mut rot_diag = vec![zero.clone(); slots];
        let mut sources: Vec<usize> = vec![0; slots];

        for (g, &giant) in index.giant_galois.iter().enumerate() {
            buff.fill(zero.clone());
            for &baby in &index.index[g] {
                let diag = self
                    .get(galois_compose(giant, baby))
                    .expect("schedule references a missing diagonal");
                self.permute_slots_into(input, baby, &mut rot_in);
                self.permute_slots_into(diag, galois_inverse(giant), &mut rot_diag);
                for j in 0..slots {
                    ring.add_assign(&mut buff[j], &ring.mul(&rot_in[j], &rot_diag[j]));
                }
            }
            // Giant step, folded straight into the output.
            self.layout.sources_into(giant, &mut sources);
            for j in 0..slots {
                ring.add_assign(&mut out[j], &buff[sources[j]]);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;
    use poulpy_hal::api::{ZqAdd, ZqFromIBig, ZqMul, ZqSub};

    use crate::layouts::{PlainRing, ZqRing};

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
            let got = d.evaluate(&v, strategy, &PlainRing);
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
            assert_eq!(d.evaluate(&v, strategy, &PlainRing), want, "{strategy:?}");
        }
    }

    #[test]
    fn from_slot_map_matches_matvec() {
        // Two terms on entry (1, 5) add up, and the zero term stores diagonal 1 all the same.
        let terms = [(0, 3, 2), (1, 5, 4), (1, 5, -1), (2, 2, 7), (5, 0, 3), (7, 1, -2), (6, 7, 0)];
        let d = Diagonals::from_slot_map(8, 8, terms, &PlainRing);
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
        let ring = ZqRing(SmallModulus(q));
        let residue = |x: i64| x.rem_euclid(q as i64) as u64;
        let terms = [
            (0, 3, 2i64),
            (1, 5, 40000),
            (1, 5, -1),
            (2, 2, 7),
            (5, 0, 30000),
            (7, 1, -2),
            (6, 7, 0),
        ];
        let integers = Diagonals::from_slot_map(8, 8, terms, &PlainRing);
        let residues = Diagonals::from_slot_map(8, 8, terms.map(|(i, j, w)| (i, j, residue(w))), &ring);
        let input: Vec<i64> = (0..8).map(|j| 9000 * j - 31000).collect();
        let input_residues: Vec<u64> = input.iter().map(|&x| residue(x)).collect();
        for strategy in [
            LinearTransformationStrategy::Direct,
            LinearTransformationStrategy::Bsgs { giant_step: 2 },
            LinearTransformationStrategy::Bsgs { giant_step: 4 },
            LinearTransformationStrategy::BsgsPowersOfTwo { giant_step: 2 },
            LinearTransformationStrategy::Hypercube,
        ] {
            let want: Vec<u64> = integers
                .evaluate(&input, strategy, &PlainRing)
                .into_iter()
                .map(residue)
                .collect();
            assert_eq!(residues.evaluate(&input_residues, strategy, &ring), want, "{strategy:?}");
        }
    }

    #[test]
    fn from_slot_map_repeats_over_the_period() {
        let terms = [(0, 1, 5), (1, 11, -3), (2, 2, 1), (3, 7, 2)];
        let d = Diagonals::from_slot_map(16, 4, terms, &PlainRing);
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

        let mut powers = Diagonals::from_slot_map(16, 16, (0..16).map(|i| (i, (i + 3) % 16, (i % 4) as i64)), &PlainRing);
        powers.shrink_period();
        assert_eq!(powers.get(rot(3)), Some(&vec![0, 1, 2, 3]));

        let mut empty = Diagonals::<i64>::new(8);
        empty.shrink_period();
        assert!(empty.is_empty());
    }

    #[test]
    #[should_panic(expected = "slot map period must divide the slots")]
    fn from_slot_map_rejects_a_period_not_dividing_the_slots() {
        Diagonals::from_slot_map(16, 5, [(0, 0, 1i64)], &PlainRing);
    }

    #[test]
    #[should_panic(expected = "slot map period must divide the slots")]
    fn from_slot_map_rejects_a_zero_period() {
        Diagonals::from_slot_map(16, 0, [(0, 0, 1i64)], &PlainRing);
    }

    #[test]
    #[should_panic(expected = "slot map term out of range")]
    fn from_slot_map_rejects_an_output_past_the_period() {
        Diagonals::from_slot_map(16, 4, [(4, 0, 1i64)], &PlainRing);
    }

    #[test]
    #[should_panic(expected = "slot map term out of range")]
    fn from_slot_map_rejects_an_input_past_the_slots() {
        Diagonals::from_slot_map(16, 4, [(0, 16, 1i64)], &PlainRing);
    }

    const STRATEGIES: [LinearTransformationStrategy; 5] = [
        LinearTransformationStrategy::Direct,
        LinearTransformationStrategy::Bsgs { giant_step: 2 },
        LinearTransformationStrategy::Bsgs { giant_step: 4 },
        LinearTransformationStrategy::BsgsPowersOfTwo { giant_step: 2 },
        LinearTransformationStrategy::Hypercube,
    ];

    /// A layout of two rows the generator `-1` swaps and `rotations` columns `5` rotates, slot `2 b + a` holding
    /// `(-1)^a 5^b`: a layout core does not ship, which a scheme would.
    #[derive(Clone, Copy, Debug)]
    struct TwoRows {
        rotations: usize,
    }

    impl SlotPermutation for TwoRows {
        fn slots(&self) -> usize {
            2 * self.rotations
        }

        fn rotations(&self) -> usize {
            self.rotations
        }

        fn canonical(&self, galois: i64) -> i64 {
            let (minus_one, rotation) = galois_parts(galois);
            galois_from_parts(minus_one, rotation % self.rotations as i64)
        }

        fn sources_into(&self, galois: i64, out: &mut [usize]) {
            let (minus_one, rotation) = galois_parts(galois);
            for (j, source) in out.iter_mut().enumerate() {
                *source = 2 * ((j / 2 + rotation as usize) % self.rotations) + ((j % 2) ^ usize::from(minus_one));
            }
        }

        fn between(&self, slot: usize, source: usize) -> i64 {
            let rotation = (source / 2) as i64 - (slot / 2) as i64;
            galois_from_parts((slot ^ source) & 1 == 1, rotation.rem_euclid(self.rotations as i64))
        }
    }

    /// A dense `slots x slots` integer matrix with every entry set.
    fn dense_matrix(slots: usize, seed: i64) -> Vec<Vec<i64>> {
        (0..slots)
            .map(|r| {
                (0..slots)
                    .map(|c| (seed * (7 * r as i64 + 3 * c as i64 + 1)) % 23 - 11)
                    .collect()
            })
            .collect()
    }

    /// The map of `m` over `layout`, from its entries.
    fn map_of<L: SlotPermutation>(layout: L, m: &[Vec<i64>]) -> Diagonals<i64, L> {
        let slots = m.len();
        let terms = (0..slots).flat_map(|r| (0..slots).map(move |c| (r, c, m[r][c])));
        Diagonals::from_slot_terms(layout, slots, terms, &PlainRing)
    }

    fn assert_layout_evaluates<L: SlotPermutation>(d: &Diagonals<i64, L>, m: &[Vec<i64>]) {
        let v: Vec<i64> = (0..m.len() as i64).map(|x| 5 * x - 9).collect();
        let want = matvec_i64(m, &v);
        for strategy in STRATEGIES {
            assert_eq!(d.evaluate(&v, strategy, &PlainRing), want, "{strategy:?}");
        }
    }

    fn matmul(a: &[Vec<i64>], b: &[Vec<i64>]) -> Vec<Vec<i64>> {
        (0..a.len())
            .map(|r| (0..a.len()).map(|c| (0..a.len()).map(|k| a[r][k] * b[k][c]).sum()).collect())
            .collect()
    }

    /// On a layout the generator `-1` permutes, a permutation of the slots is the single diagonal of its element, and
    /// dense maps evaluate, transpose, compose and scale as their matrices on every strategy.
    #[test]
    fn a_scheme_layout_carries_the_generator_minus_one() {
        let layout = TwoRows { rotations: 4 };
        let g = galois_from_parts(true, 1);
        let mut sources = vec![0; 8];
        layout.sources_into(g, &mut sources);
        let permutation = Diagonals::from_slot_terms(layout, 8, (0..8).map(|j| (j, sources[j], 1i64)), &PlainRing);
        assert_eq!(permutation.galois(), vec![g]);
        assert_eq!(permutation.get(g), Some(&vec![1; 8]));
        assert_eq!(permutation.rotations(), 4);

        let (a, b) = (dense_matrix(8, 5), dense_matrix(8, 7));
        let d = map_of(layout, &a);
        assert!(d.galois().iter().any(|&g| galois_parts(g).0));
        assert_layout_evaluates(&d, &a);

        let mut t = map_of(layout, &a);
        t.transpose();
        let at: Vec<Vec<i64>> = (0..8).map(|r| (0..8).map(|c| a[c][r]).collect()).collect();
        assert_layout_evaluates(&t, &at);

        assert_layout_evaluates(&map_of(layout, &a).compose(&map_of(layout, &b), &PlainRing), &matmul(&a, &b));

        let mut tripled = map_of(layout, &a);
        tripled.scale(&3, &PlainRing);
        let a3: Vec<Vec<i64>> = a.iter().map(|row| row.iter().map(|x| 3 * x).collect()).collect();
        assert_layout_evaluates(&tripled, &a3);
    }

    /// On rotation slots the composition is the matrix product, and a map of 4 slots composes
    /// with one of 8 as its tiling: `diag[j mod 4]`, rotations modulo 4.
    #[test]
    fn compose_is_the_matrix_product() {
        let (a, b) = (dense_matrix(8, 5), dense_matrix(8, 7));
        let rotations = RotationSlots::new(8);
        assert_layout_evaluates(
            &map_of(rotations, &a).compose(&map_of(rotations, &b), &PlainRing),
            &matmul(&a, &b),
        );

        let small = map_of(RotationSlots::new(4), &dense_matrix(4, 3));
        let tiled = |v: &[i64]| -> Vec<i64> {
            (0..v.len())
                .map(|j| {
                    small
                        .galois()
                        .iter()
                        .map(|&g| small.get(g).unwrap()[j % 4] * v[(j + galois_rotation(g, 4) as usize) % v.len()])
                        .sum()
                })
                .collect()
        };
        let large = map_of(rotations, &b);
        let composed = small.compose(&large, &PlainRing);
        assert_eq!(composed.slots(), 8);
        let v: Vec<i64> = (0..8).map(|x| 2 * x - 5).collect();
        let want = tiled(&large.evaluate(&v, LinearTransformationStrategy::Direct, &PlainRing));
        assert_eq!(composed.evaluate(&v, LinearTransformationStrategy::Direct, &PlainRing), want);
    }

    #[test]
    #[should_panic(expected = "the generator -1 does not permute rotation slots")]
    fn rotation_slots_refuse_the_generator_minus_one() {
        Diagonals::<i64>::new(8).set(galois_from_parts(true, 1), vec![1]);
    }

    #[test]
    #[should_panic(expected = "compose requires nested tiles")]
    fn compose_refuses_tiles_that_do_not_nest() {
        let a = Diagonals::<i64, TwoRows>::with_layout(TwoRows { rotations: 4 });
        a.compose(&Diagonals::with_layout(TwoRows { rotations: 3 }), &PlainRing);
    }

    /// The limbs follow the largest entry at the scale, not the scale: one limb up to the integers it holds.
    #[test]
    fn smallest_k_follows_the_largest_entry_at_the_scale() {
        let mut d = Diagonals::<f64>::new(4);
        assert_eq!(d.smallest_k(Base2K(4), 10), TorusPrecision(4));
        d.set(galois_of_rotation(0), vec![0.25, -0.5]);
        d.set(galois_of_rotation(1), vec![0.125]);
        // One digit of [-8, 8) holds 0.5·2^3 = 4, not 0.5·2^4 = 8.
        assert_eq!(d.smallest_k(Base2K(4), 3), TorusPrecision(4));
        assert_eq!(d.smallest_k(Base2K(4), 4), TorusPrecision(8));
        assert_eq!(d.smallest_k(Base2K(52), 51), TorusPrecision(52));
        assert_eq!(d.smallest_k(Base2K(52), 52), TorusPrecision(104));
        assert_eq!(d.smallest_k(Base2K(52), 200), TorusPrecision(128 * 52));

        let mut integers = Diagonals::<i64>::new(2);
        integers.set(galois_of_rotation(0), vec![-6, 3]);
        assert_eq!(integers.smallest_k(Base2K(4), 0), TorusPrecision(4));
        integers.set(galois_of_rotation(1), vec![8]);
        assert_eq!(integers.smallest_k(Base2K(4), 0), TorusPrecision(8));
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
            let got = dt.evaluate(&v, strategy, &PlainRing);
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-9, "{strategy:?}: {got:?} != {want:?}");
            }
        }
    }
}
