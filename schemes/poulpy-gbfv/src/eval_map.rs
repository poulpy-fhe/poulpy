//! Sparse matrices over `Z / p^e` and the factorized SlotToCoeff and CoeffToSlot maps of
//! GBFV bootstrapping, generated on the host: a port of Magma's `EvalMap.m`.
//!
//! The matrices act on slot vectors in the natural order of the batch encoder: slot `k` of a
//! ring of degree `d` is the value at `zeta^((-1)^(k mod 2) 5^(k div 2))`, `zeta` a primitive
//! `2d`-th root of unity. Every matrix of a factorization is applied from right to left, as in
//! Magma; [`group_factors`] multiplies consecutive factors into the matrices of the stages,
//! and [`defining_moduli`] gives the modulus each stage's input is defined modulo.
//!
//! The SlotToCoeff product of [`GBFVEvalMapRoots::gbfv_factors`] on `dim` slots, with
//! `nb_slots` of them used at the positions `sp k`, `sp = dim / nb_slots`, maps a slot vector
//! `v` to slots whose interpolating polynomial has the coefficient `v_(sp k) / sp` at `sp j(k)`,
//! `j(k)` the bit reversal of `k` on `log2(nb_slots)` bits followed, when `nb_slots^2 > dim`,
//! by a right circular shift by `log2(sp)` bits; the coefficients off the multiples of `sp`
//! are not specified. CoeffToSlot maps the slots of a polynomial with coefficients only at the
//! multiples of `sp` back: slot `sp k` holds the coefficient at `sp j(k)`, the other slots are
//! zero. For BFV, `nb_slots = dim`, `j` is the bit reversal.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use anyhow::{Result, ensure};
use dashu_int::{IBig, UBig, fast_div::ConstDivisor};

use crate::{
    layouts::{GBFVBatchEncoder, GBFVPlaintextModulus, negacyclic_mul, reduce},
    oep::GBFVEncodingImpl,
    polynomial::{galois_inverse, ring_automorphism},
};

/// A square sparse matrix over `Z / q`, its entries `(row, column) -> value` in `[1, q)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GBFVSparseMatrix {
    dim: usize,
    modulus: UBig,
    entries: BTreeMap<(usize, usize), UBig>,
}

impl GBFVSparseMatrix {
    /// The zero matrix of size `dim` over `Z / modulus`.
    pub fn new(dim: usize, modulus: &UBig) -> Self {
        Self {
            dim,
            modulus: modulus.clone(),
            entries: BTreeMap::new(),
        }
    }

    /// The identity matrix of size `dim`.
    pub fn identity(dim: usize, modulus: &UBig) -> Self {
        Self::from_entries(dim, modulus, (0..dim).map(|i| (i, i, IBig::ONE)))
    }

    /// The matrix with the given entries, reduced modulo `modulus`; entries on one position
    /// add up.
    ///
    /// # Panics
    ///
    /// When an entry lies outside the matrix.
    pub fn from_entries(dim: usize, modulus: &UBig, entries: impl IntoIterator<Item = (usize, usize, IBig)>) -> Self {
        let mut res: Self = Self::new(dim, modulus);
        for (row, col, value) in entries {
            assert!(row < dim && col < dim, "sparse matrix entry outside the matrix");
            res.add_entry(row, col, reduce(&value, modulus));
        }
        res
    }

    fn add_entry(&mut self, row: usize, col: usize, value: UBig) {
        let sum: UBig = (self.entries.get(&(row, col)).cloned().unwrap_or(UBig::ZERO) + value) % &self.modulus;
        if sum == UBig::ZERO {
            self.entries.remove(&(row, col));
        } else {
            self.entries.insert((row, col), sum);
        }
    }

    /// The size of the matrix.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The modulus `q` of its entries.
    pub fn modulus(&self) -> &UBig {
        &self.modulus
    }

    /// The non-zero entries `(row, column, value)`, by row then column.
    pub fn entries(&self) -> impl Iterator<Item = (usize, usize, &UBig)> {
        self.entries.iter().map(|(&(row, col), value)| (row, col, value))
    }

    /// The entry at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> UBig {
        self.entries.get(&(row, col)).cloned().unwrap_or(UBig::ZERO)
    }

    /// The product `self rhs`.
    ///
    /// # Panics
    ///
    /// When the sizes or moduli differ.
    pub fn mul(&self, rhs: &Self) -> Self {
        assert!(
            self.dim == rhs.dim && self.modulus == rhs.modulus,
            "sparse matrix product of different shapes"
        );
        let mut rows: BTreeMap<usize, Vec<(usize, &UBig)>> = BTreeMap::new();
        for (&(row, col), value) in &rhs.entries {
            rows.entry(row).or_default().push((col, value));
        }
        let mut res: Self = Self::new(self.dim, &self.modulus);
        for (&(row, mid), a) in &self.entries {
            for &(col, b) in rows.get(&mid).map(Vec::as_slice).unwrap_or(&[]) {
                res.add_entry(row, col, (a * b) % &self.modulus);
            }
        }
        res
    }

    /// The transpose.
    pub fn transpose(&self) -> Self {
        Self {
            dim: self.dim,
            modulus: self.modulus.clone(),
            entries: self
                .entries
                .iter()
                .map(|(&(row, col), value)| ((col, row), value.clone()))
                .collect(),
        }
    }

    /// `s self`.
    pub fn scale(&self, s: &UBig) -> Self {
        let mut res: Self = Self::new(self.dim, &self.modulus);
        for (&(row, col), value) in &self.entries {
            res.add_entry(row, col, (value * s) % &self.modulus);
        }
        res
    }

    /// `self v`, with the values of `v` taken modulo `q`.
    ///
    /// # Panics
    ///
    /// When `v` does not have `dim` values.
    pub fn apply(&self, v: &[UBig]) -> Vec<UBig> {
        assert_eq!(v.len(), self.dim, "sparse matrix applied to a vector of another size");
        let mut res: Vec<UBig> = vec![UBig::ZERO; self.dim];
        for (&(row, col), value) in &self.entries {
            res[row] = (&res[row] + value * &v[col]) % &self.modulus;
        }
        res
    }

    /// The block diagonal matrix `[a 0; 0 b]`.
    fn diagonal_join(a: &Self, b: &Self) -> Self {
        let mut res: Self = Self::new(a.dim + b.dim, &a.modulus);
        for (&(row, col), value) in &a.entries {
            res.add_entry(row, col, value.clone());
        }
        for (&(row, col), value) in &b.entries {
            res.add_entry(row + a.dim, col + a.dim, value.clone());
        }
        res
    }

    /// The block matrix `[a b; c d]` of four blocks of one size.
    fn blocks(a: &Self, b: &Self, c: &Self, d: &Self) -> Self {
        let h: usize = a.dim;
        let mut res: Self = Self::new(2 * h, &a.modulus);
        for (block, dr, dc) in [(a, 0, 0), (b, 0, h), (c, h, 0), (d, h, h)] {
            for (&(row, col), value) in &block.entries {
                res.add_entry(row + dr, col + dc, value.clone());
            }
        }
        res
    }

    /// `self` repeated `repetition` times on the diagonal: the tensor product of the identity of
    /// size `repetition` with `self`, Magma's `RepeatMatrix`.
    fn repeat(&self, repetition: usize) -> Self {
        let mut res: Self = Self::new(self.dim * repetition, &self.modulus);
        for k in 0..repetition {
            for (&(row, col), value) in &self.entries {
                res.add_entry(row + k * self.dim, col + k * self.dim, value.clone());
            }
        }
        res
    }

    /// `self` interleaved with zeros: the tensor product of `self` with the matrix of size
    /// `spacing` holding a single one at `(0, 0)`, Magma's `InterleaveMatrix`.
    fn interleave(&self, spacing: usize) -> Self {
        let mut res: Self = Self::new(self.dim * spacing, &self.modulus);
        for (&(row, col), value) in &self.entries {
            res.add_entry(row * spacing, col * spacing, value.clone());
        }
        res
    }

    /// `P self P^T` for the permutation matrix `P` with `P[perm(i)][i] = 1`.
    fn conjugate(&self, perm: impl Fn(usize) -> usize) -> Self {
        let mut res: Self = Self::new(self.dim, &self.modulus);
        for (&(row, col), value) in &self.entries {
            res.add_entry(perm(row), perm(col), value.clone());
        }
        res
    }

    /// `self` restricted to the rows in `rows`: the product of the diagonal matrix with ones at
    /// `rows` and `self`.
    fn keep_rows(&self, rows: &BTreeSet<usize>) -> Self {
        Self {
            dim: self.dim,
            modulus: self.modulus.clone(),
            entries: self
                .entries
                .iter()
                .filter(|((row, _), _)| rows.contains(row))
                .map(|(&key, value)| (key, value.clone()))
                .collect(),
        }
    }
}

/// The coefficient position `j(k)` SlotToCoeff moves the used slot `k < nb_slots` of `dim`
/// slots to, in units of `dim / nb_slots`: the bit reversal of `k` on `log2(nb_slots)` bits,
/// followed, when `nb_slots^2 > dim`, by a right circular shift by `log2(dim / nb_slots)` bits.
/// CoeffToSlot moves it back.
///
/// # Panics
///
/// When `dim` and `nb_slots` are not powers of two with `nb_slots <= dim`, or `k >= nb_slots`.
pub fn slot_to_coeff_position(k: usize, dim: usize, nb_slots: usize) -> usize {
    assert!(
        dim.is_power_of_two() && nb_slots.is_power_of_two() && nb_slots <= dim && k < nb_slots,
        "slot position out of range"
    );
    let bits: usize = nb_slots.trailing_zeros() as usize;
    if bits == 0 {
        return 0;
    }
    let reversed: usize = k.reverse_bits() >> (usize::BITS as usize - bits);
    let shift: usize = if nb_slots * nb_slots > dim {
        (dim / nb_slots).trailing_zeros() as usize % bits
    } else {
        0
    };
    if shift == 0 {
        reversed
    } else {
        ((reversed >> shift) | (reversed << (bits - shift))) & (nb_slots - 1)
    }
}

/// Multiplies the factors of a decomposition, applied from right to left, into groups of the
/// given sizes, in evaluation order: the first group is the product of the last
/// `decomposition[0]` factors. Magma's `GroupFactors`.
///
/// # Errors
///
/// When the sizes do not add up to the number of factors or one of them is zero.
pub fn group_factors(factors: &[GBFVSparseMatrix], decomposition: &[usize]) -> Result<Vec<GBFVSparseMatrix>> {
    ensure!(
        decomposition.iter().sum::<usize>() == factors.len() && decomposition.iter().all(|&size| size > 0),
        "eval map: the group sizes must be positive and add up to the number of factors"
    );
    let mut groups: Vec<GBFVSparseMatrix> = Vec::with_capacity(decomposition.len());
    let mut end: usize = factors.len();
    for &size in decomposition {
        let group: &[GBFVSparseMatrix] = &factors[end - size..end];
        groups.push(group[1..].iter().fold(group[0].clone(), |acc, factor| acc.mul(factor)));
        end -= size;
    }
    Ok(groups)
}

/// The defining modulus of each stage of a SlotToCoeff (`stc`) or CoeffToSlot map on `dim`
/// slots, `nb_slots` of them used, grouped by `decomposition` in evaluation order as
/// [`group_factors`] groups its factors: Magma's `ComputeDefiningModuli`. The input of a stage
/// carries information only in the slots where its defining modulus vanishes and is defined
/// only modulo it, so [`gbfv_linear_map_precompute_host`](crate::api::GBFVLinearMapHostOps::gbfv_linear_map_precompute_host)
/// can flatten the constants of the stage modulo it, which keeps their coefficients, and the
/// noise they add, small.
///
/// `base` is the modulus of the input of the first factor, `t`, or `t^2` for the lifted maps of
/// ring bootstrapping, and `all_slots` the modulus once the information fills every slot, `p`,
/// or `p^2` when lifting. With `F` factors, of which the first `log2(nb_slots)` (in SlotToCoeff
/// order) keep the information in place and the other `nb_perm` are permutation factors that
/// each spread it to twice as many slots, the modulus of the input of factor `i` is:
/// - `base` for `i <= log2(nb_slots)`;
/// - `d_(log2(nb_slots) + j) = d sigma_r(d)`, `d` the previous entry, for `1 <= j < nb_perm`, `r`
///   the inverse of `5^(2^(nb_perm - 1 - j))` modulo `2 dim`, the rotation of the permutation,
///   from larger to smaller offset;
/// - `all_slots` after the last permutation factor, when there is one.
///
/// A SlotToCoeff stage takes the modulus of the input of its first factor, entry `b`, `b` the
/// number of factors before it, and CoeffToSlot, its inverse, reads the sequence from the end,
/// entry `F - b`. The products are computed at degree `dim`, which the automorphisms of the
/// subring of degree `dim` act on as on the whole ring, and only the moduli of the stages are
/// built, with their inverses; `base` and `all_slots` are returned as the same instances.
///
/// # Errors
///
/// When `dim` and `nb_slots` are not powers of two with `nb_slots <= dim`, `base` lives in a
/// ring of degree above `dim`, or the sizes of `decomposition` are not positive or do not add
/// up to the number of factors of [`GBFVEvalMapRoots::gbfv_factors`],
/// `log2(nb_slots) + log2(min(nb_slots, dim / nb_slots))`.
pub fn defining_moduli(
    base: &Arc<GBFVPlaintextModulus>,
    all_slots: &Arc<GBFVPlaintextModulus>,
    dim: usize,
    nb_slots: usize,
    decomposition: &[usize],
    stc: bool,
) -> Result<Vec<Arc<GBFVPlaintextModulus>>> {
    ensure!(
        dim.is_power_of_two() && nb_slots.is_power_of_two() && nb_slots <= dim,
        "defining moduli: the dimension and the number of slots must be powers of two, the slots at most the dimension"
    );
    ensure!(
        base.n() <= dim,
        "defining moduli: the base modulus must live in the ring of degree dim"
    );
    let log_nb_slots: usize = nb_slots.trailing_zeros() as usize;
    let nb_perm: usize = if nb_slots == 1 {
        0
    } else {
        nb_slots.min(dim / nb_slots).trailing_zeros() as usize
    };
    let factors: usize = log_nb_slots + nb_perm;
    ensure!(
        decomposition.iter().sum::<usize>() == factors && decomposition.iter().all(|&size| size > 0),
        "defining moduli: the group sizes must be positive and add up to the number of factors"
    );

    // Entry `i` of the sequence, `0 <= i <= F`, for the stages; the products only up to the
    // last entry a stage reads.
    let entries: Vec<usize> = decomposition
        .iter()
        .scan(0usize, |before, &size| {
            let entry: usize = if stc { *before } else { factors - *before };
            *before += size;
            Some(entry)
        })
        .collect();
    let two_dim: i64 = 2 * dim as i64;
    let mut products: Vec<Vec<IBig>> = Vec::new();
    let last: usize = entries.iter().copied().filter(|&entry| entry < factors).max().unwrap_or(0);
    if last > log_nb_slots {
        let mut current: Vec<IBig> = vec![IBig::ZERO; dim];
        for (index, c) in base.ptxt_mod().iter().enumerate() {
            current[index * (dim / base.n())] = c.clone();
        }
        for index in 1..=last - log_nb_slots {
            let rotation: i64 = (0..nb_perm - 1 - index).fold(5i64, |g, _| g * g % two_dim);
            let conjugate: Vec<IBig> = ring_automorphism(&current, galois_inverse(rotation, dim));
            current = negacyclic_mul(&current, &conjugate);
            products.push(current.clone());
        }
    }

    entries
        .into_iter()
        .map(|entry| {
            if entry <= log_nb_slots {
                Ok(base.clone())
            } else if entry == factors {
                Ok(all_slots.clone())
            } else {
                let coeffs: Vec<IBig> = products[entry - log_nb_slots - 1].clone();
                Ok(Arc::new(GBFVPlaintextModulus::from_coeffs(coeffs)?))
            }
        })
        .collect()
}

/// The roots of unity the eval map matrices are built from: a primitive root of order `order`
/// modulo `q = p^e`, the batch encoder's, so the matrices and the encoder share their slots.
#[derive(Clone, Debug)]
pub struct GBFVEvalMapRoots {
    modulus: UBig,
    root: UBig,
    order: usize,
}

impl GBFVEvalMapRoots {
    /// The roots generated by `root`, of order `order`, a power of two, modulo `modulus`.
    ///
    /// # Errors
    ///
    /// When `order` is not a power of two at least 2, `modulus` is even, or `root` is not of
    /// order `order` modulo `modulus`, `root^(order / 2) = -1`.
    pub fn new(modulus: &UBig, root: &UBig, order: usize) -> Result<Self> {
        ensure!(
            order.is_power_of_two() && order >= 2,
            "eval map: the order of the root must be a power of two at least 2"
        );
        ensure!(modulus % UBig::from(2u8) == UBig::ONE, "eval map: the modulus must be odd");
        let ring: ConstDivisor = ConstDivisor::new(modulus.clone());
        let half: UBig = ring.reduce(root.clone()).pow(&UBig::from(order / 2)).residue();
        ensure!(
            half == modulus - UBig::ONE,
            "eval map: the root must be a primitive root of unity of the given order"
        );
        Ok(Self {
            modulus: modulus.clone(),
            root: root.clone() % modulus,
            order,
        })
    }

    /// The roots of the batch encoder: its primitive `2n`-th root of unity modulo `p^e`.
    pub fn from_encoder<BE: GBFVEncodingImpl>(encoder: &GBFVBatchEncoder<BE>) -> Self {
        Self {
            modulus: encoder.modulus().clone(),
            root: encoder.root_of_unity().clone(),
            order: 2 * encoder.n(),
        }
    }

    /// The modulus `q = p^e`.
    pub fn modulus(&self) -> &UBig {
        &self.modulus
    }

    /// `root^exponent`, the exponent taken modulo the order of the root.
    fn pow(&self, exponent: i64) -> UBig {
        let e: u64 = exponent.rem_euclid(self.order as i64) as u64;
        ConstDivisor::new(self.modulus.clone())
            .reduce(self.root.clone())
            .pow(&UBig::from(e))
            .residue()
    }

    /// The inverse of `x` modulo `q`.
    fn inv(&self, x: &UBig) -> UBig {
        ConstDivisor::new(self.modulus.clone())
            .reduce(x.clone())
            .inv()
            .expect("eval map: the value is invertible modulo q")
            .residue()
    }

    /// A primitive root of unity of order `order`, or its inverse when `conjugate`: Magma's
    /// `BatchingRootOfUnity`, `root^(order(root) / order)`.
    fn root_of_order(&self, order: usize, conjugate: bool) -> Result<UBig> {
        ensure!(
            order.is_power_of_two() && self.order.is_multiple_of(order),
            "eval map: no root of unity of order {order} below the roots of order {}",
            self.order
        );
        let e: i64 = (self.order / order) as i64;
        Ok(self.pow(if conjugate { -e } else { e }))
    }

    /// The diagonal matrix of size `dim` with entries `w^(5^i)`, `w` a primitive `8 dim`-th
    /// root of unity: Magma's `ComputeWMatrix`.
    fn w_matrix(&self, dim: usize, conjugate: bool) -> Result<GBFVSparseMatrix> {
        let order: usize = 8 * dim;
        let w: UBig = self.root_of_order(order, conjugate)?;
        let ring: ConstDivisor = ConstDivisor::new(self.modulus.clone());
        let mut five: u64 = 1;
        let mut res: GBFVSparseMatrix = GBFVSparseMatrix::new(dim, &self.modulus);
        for i in 0..dim {
            res.add_entry(i, i, ring.reduce(w.clone()).pow(&UBig::from(five)).residue());
            five = five * 5 % order as u64;
        }
        Ok(res)
    }

    /// The butterfly `[I W; I -W]` of size `dim`, `W` of size `dim / 2`, or its inverse
    /// `[I I; W^-1 -W^-1] / 2`: Magma's `ComputeButterflyMatrix`.
    fn butterfly(&self, dim: usize, conjugate: bool, inverse: bool) -> Result<GBFVSparseMatrix> {
        let w: GBFVSparseMatrix = self.w_matrix(dim / 2, conjugate)?;
        let id: GBFVSparseMatrix = GBFVSparseMatrix::identity(dim / 2, &self.modulus);
        let minus_one: UBig = &self.modulus - UBig::ONE;
        if inverse {
            let w_inv: GBFVSparseMatrix = GBFVSparseMatrix {
                dim: w.dim,
                modulus: w.modulus.clone(),
                entries: w.entries.iter().map(|(&key, value)| (key, self.inv(value))).collect(),
            };
            let half: UBig = self.inv(&UBig::from(2u8));
            Ok(GBFVSparseMatrix::blocks(&id, &id, &w_inv, &w_inv.scale(&minus_one)).scale(&half))
        } else {
            Ok(GBFVSparseMatrix::blocks(&id, &w, &id, &w.scale(&minus_one)))
        }
    }

    /// The factors of the S-matrix of size `dim`, or of its inverse factor by factor: Magma's
    /// `ComputeSFactors`.
    fn s_factors(&self, dim: usize, conjugate: bool, inverse: bool) -> Result<Vec<GBFVSparseMatrix>> {
        (0..dim.trailing_zeros() as usize)
            .map(|k| Ok(self.butterfly(dim >> k, conjugate, inverse)?.repeat(1 << k)))
            .collect()
    }

    /// The factors of the CRT matrix of size `dim` in the natural slot order, or the inverse of
    /// each: Magma's `ComputeCRTFactors`, the inverses in closed form.
    fn crt_factors(&self, dim: usize, inverse: bool) -> Result<Vec<GBFVSparseMatrix>> {
        let half: usize = dim / 2;
        let r: UBig = self.root_of_order(2 * dim, false)?;
        let ring: ConstDivisor = ConstDivisor::new(self.modulus.clone());
        let r_half: UBig = ring.reduce(r.clone()).pow(&UBig::from(half)).residue();
        let r_minus_half: UBig = self.inv(&r_half);
        let id: GBFVSparseMatrix = GBFVSparseMatrix::identity(half, &self.modulus);
        let standard: Vec<GBFVSparseMatrix> = self.s_factors(half, false, inverse)?;
        let conjugate: Vec<GBFVSparseMatrix> = self.s_factors(half, true, inverse)?;
        let mut factors: Vec<GBFVSparseMatrix> = standard
            .iter()
            .zip(&conjugate)
            .map(|(s, c)| GBFVSparseMatrix::diagonal_join(s, c))
            .collect();
        // `[I x I; I y I]`, `x = r^half`, `y = r^-half`, of inverse `[y I, -x I; -I, I] / (y - x)`.
        factors.push(if inverse {
            let det_inv: UBig = self.inv(&((&r_minus_half + &self.modulus - &r_half) % &self.modulus));
            let minus_one: UBig = &self.modulus - UBig::ONE;
            GBFVSparseMatrix::blocks(
                &id.scale(&r_minus_half),
                &id.scale(&(&minus_one * &r_half % &self.modulus)),
                &id.scale(&minus_one),
                &id,
            )
            .scale(&det_inv)
        } else {
            GBFVSparseMatrix::blocks(&id, &id.scale(&r_half), &id, &id.scale(&r_minus_half))
        });
        // From the standard basis to the natural one: index `i` to `2 (i mod half) + i div half`.
        Ok(factors
            .iter()
            .map(|factor| factor.conjugate(|i| 2 * (i % half) + i / half))
            .collect())
    }

    /// The permutation of size `dim` moving index `i` to its left circular bit shift by
    /// `positions`: Magma's `ComputeBitShiftMatrix`.
    fn bit_shift(&self, dim: usize, positions: usize) -> GBFVSparseMatrix {
        let bits: usize = dim.trailing_zeros() as usize;
        let shift: usize = if bits == 0 { 0 } else { positions % bits };
        let low: usize = 1 << (bits - shift);
        GBFVSparseMatrix::from_entries(
            dim,
            &self.modulus,
            (0..dim).map(|i| ((i % low) * (1 << shift) + i / low, i, IBig::ONE)),
        )
    }

    /// The factors of the GBFV SlotToCoeff (`stc`) or CoeffToSlot map on `dim` slots, of
    /// which `nb_slots` are used, applied from right to left: Magma's `ComputeGBFVFactors`.
    /// CoeffToSlot inverts the CRT factors in closed form and transposes the permutation
    /// factors. Every factor keeps only the rows the next one reads, so the output of any group
    /// of consecutive factors is zero in the slots the rest does not read. Empty for one slot.
    ///
    /// # Errors
    ///
    /// When `dim` and `nb_slots` are not powers of two with `2 <= nb_slots <= dim`, or the
    /// roots hold no root of the orders the factors need (`2 nb_slots` and `8 nb_slots / 4`).
    pub fn gbfv_factors(&self, dim: usize, nb_slots: usize, stc: bool) -> Result<Vec<GBFVSparseMatrix>> {
        ensure!(
            dim.is_power_of_two() && nb_slots.is_power_of_two() && nb_slots <= dim,
            "eval map: the dimension and the number of slots must be powers of two, the slots at most the dimension"
        );
        if nb_slots == 1 {
            return Ok(Vec::new());
        }
        let sparsity: usize = dim / nb_slots;
        let positions: usize = if nb_slots * nb_slots > dim {
            sparsity.trailing_zeros() as usize
        } else {
            0
        };
        let p: GBFVSparseMatrix = self.bit_shift(nb_slots, positions);
        let p_t: GBFVSparseMatrix = p.transpose();
        let crt: Vec<GBFVSparseMatrix> = self
            .crt_factors(nb_slots, !stc)?
            .iter()
            .map(|factor| p_t.mul(factor).mul(&p).interleave(sparsity))
            .collect();

        // The basic permutation keeps the first half and moves the second half one position
        // forward; it is singular, so CoeffToSlot takes its transpose.
        let basic_dim: usize = 2 * nb_slots * (dim / (nb_slots * nb_slots)).max(1);
        let half_dim: usize = basic_dim / 2;
        let mut basic: GBFVSparseMatrix = GBFVSparseMatrix::from_entries(
            basic_dim,
            &self.modulus,
            (1..=basic_dim / 4).flat_map(|k| {
                [
                    (2 * k - 2, 2 * k - 2, IBig::ONE),
                    (half_dim + 2 * k - 1, half_dim + 2 * k - 2, IBig::ONE),
                ]
            }),
        );
        if !stc {
            basic = basic.transpose();
        }
        let levels: usize = nb_slots.min(sparsity).trailing_zeros() as usize;
        let permutation: Vec<GBFVSparseMatrix> = (1..=levels)
            .rev()
            .map(|iteration| {
                basic
                    .repeat(1 << (iteration - 1))
                    .interleave(dim / ((1 << (iteration - 1)) * basic_dim))
            })
            .collect();

        let mut factors: Vec<GBFVSparseMatrix> = permutation.into_iter().chain(crt).collect();
        if !stc {
            factors.reverse();
        }
        for index in 1..factors.len() {
            let read: BTreeSet<usize> = factors[index - 1].entries().map(|(_, col, _)| col).collect();
            factors[index] = factors[index].keep_rows(&read);
        }
        Ok(factors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A primitive root of unity of order `order` modulo `p^2`, `p = 1` modulo `order`.
    /// The Fermat prime `2^16 + 1`, the characteristic of the tests.
    const FERMAT_P: u64 = 65_537;

    fn root(p: u64, order: u64) -> (UBig, UBig) {
        let q: UBig = UBig::from(p) * UBig::from(p);
        let ring_p: ConstDivisor = ConstDivisor::new(UBig::from(p));
        let r: UBig = (2..p)
            .map(|g| ring_p.reduce(UBig::from(g)).pow(&UBig::from((p - 1) / order)).residue())
            .find(|r| ring_p.reduce(r.clone()).pow(&UBig::from(order / 2)).residue() == UBig::from(p - 1))
            .unwrap();
        // The Hensel lift of `r` as a root of `x^order - 1`.
        let ring: ConstDivisor = ConstDivisor::new(q.clone());
        let f: UBig = (ring.reduce(r.clone()).pow(&UBig::from(order)).residue() + &q - UBig::ONE) % &q;
        let df: UBig = ring.reduce(r.clone()).pow(&UBig::from(order - 1)).residue() * UBig::from(order) % &q;
        let df_inv: UBig = ring.reduce(df).inv().unwrap().residue();
        let lifted: UBig = (r + &q * &q - f * df_inv % &q) % &q;
        (q, lifted)
    }

    /// The slots of the polynomial `a` of degree `dim` in the natural order, and its
    /// interpolation from slots.
    struct Eval {
        q: UBig,
        roots: GBFVEvalMapRoots,
        dim: usize,
        exps: Vec<i64>,
    }

    impl Eval {
        fn new(roots: GBFVEvalMapRoots, dim: usize) -> Self {
            let two_dim: i64 = 2 * dim as i64;
            let exps: Vec<i64> = (0..dim)
                .map(|k| {
                    let five: i64 = (0..k / 2).fold(1, |acc, _| acc * 5 % two_dim);
                    if k % 2 == 0 { five } else { two_dim - five }
                })
                .collect();
            Self {
                q: roots.modulus().clone(),
                roots,
                dim,
                exps,
            }
        }

        fn zeta(&self, e: i64) -> UBig {
            // A primitive `2 dim`-th root to the power `e`.
            let step: i64 = (self.roots.order / (2 * self.dim)) as i64;
            self.roots.pow(step * e)
        }

        fn slots(&self, a: &[UBig]) -> Vec<UBig> {
            self.exps
                .iter()
                .map(|&e| {
                    a.iter()
                        .enumerate()
                        .fold(UBig::ZERO, |acc, (i, c)| (acc + c * self.zeta(e * i as i64)) % &self.q)
                })
                .collect()
        }

        fn interpolate(&self, w: &[UBig]) -> Vec<UBig> {
            let dim_inv: UBig = self.roots.inv(&UBig::from(self.dim));
            (0..self.dim)
                .map(|i| {
                    let s: UBig = self
                        .exps
                        .iter()
                        .zip(w)
                        .fold(UBig::ZERO, |acc, (&e, v)| (acc + v * self.zeta(-e * i as i64)) % &self.q);
                    s * &dim_inv % &self.q
                })
                .collect()
        }
    }

    fn product(factors: &[GBFVSparseMatrix]) -> GBFVSparseMatrix {
        factors[1..].iter().fold(factors[0].clone(), |acc, f| acc.mul(f))
    }

    const SHAPES: [(usize, usize); 7] = [(8, 8), (16, 16), (16, 2), (16, 4), (16, 8), (32, 8), (32, 16)];

    #[test]
    fn closed_form_inverses_invert_the_factors() {
        let (q, r) = root(FERMAT_P, 64);
        let roots: GBFVEvalMapRoots = GBFVEvalMapRoots::new(&q, &r, 64).unwrap();
        // A butterfly of size `dim` reads a root of order `4 dim`, a CRT factor of size `dim`
        // one of order `2 dim`: both at most 64.
        for dim in [2usize, 4, 8, 16] {
            for conjugate in [false, true] {
                let b = roots.butterfly(dim, conjugate, false).unwrap();
                let b_inv = roots.butterfly(dim, conjugate, true).unwrap();
                assert_eq!(b.mul(&b_inv), GBFVSparseMatrix::identity(dim, &q), "butterfly {dim}");
            }
        }
        for dim in [2usize, 4, 8, 16, 32] {
            let (f, f_inv) = (roots.crt_factors(dim, false).unwrap(), roots.crt_factors(dim, true).unwrap());
            for (a, a_inv) in f.iter().zip(&f_inv) {
                assert_eq!(a.mul(a_inv), GBFVSparseMatrix::identity(dim, &q), "CRT factor {dim}");
            }
        }
    }

    #[test]
    fn slot_to_coeff_and_coeff_to_slot_products() {
        let (q, r) = root(FERMAT_P, 64);
        let roots: GBFVEvalMapRoots = GBFVEvalMapRoots::new(&q, &r, 64).unwrap();
        for (dim, nb) in SHAPES {
            let sp: usize = dim / nb;
            let eval: Eval = Eval::new(roots.clone(), dim);
            let stc: GBFVSparseMatrix = product(&roots.gbfv_factors(dim, nb, true).unwrap());
            let cts: GBFVSparseMatrix = product(&roots.gbfv_factors(dim, nb, false).unwrap());
            let sp_inv: UBig = roots.inv(&UBig::from(sp));
            let mut v: Vec<UBig> = vec![UBig::ZERO; dim];
            for k in 0..nb {
                v[sp * k] = UBig::from((k as u64 + 3) * 977) % &q;
            }
            let a: Vec<UBig> = eval.interpolate(&stc.apply(&v));
            for k in 0..nb {
                assert_eq!(
                    a[sp * slot_to_coeff_position(k, dim, nb)],
                    &v[sp * k] * &sp_inv % &q,
                    "SlotToCoeff dim={dim} nb={nb} k={k}"
                );
            }
            let mut a: Vec<UBig> = vec![UBig::ZERO; dim];
            for i in 0..nb {
                a[sp * i] = UBig::from((i as u64 + 5) * 1031) % &q;
            }
            let w: Vec<UBig> = cts.apply(&eval.slots(&a));
            for k in 0..dim {
                let want: UBig = if k % sp == 0 {
                    a[sp * slot_to_coeff_position(k / sp, dim, nb)].clone()
                } else {
                    UBig::ZERO
                };
                assert_eq!(w[k], want, "CoeffToSlot dim={dim} nb={nb} slot={k}");
            }
        }
    }

    #[test]
    fn group_factors_multiplies_in_evaluation_order() {
        let (q, r) = root(FERMAT_P, 64);
        let roots: GBFVEvalMapRoots = GBFVEvalMapRoots::new(&q, &r, 64).unwrap();
        let factors: Vec<GBFVSparseMatrix> = roots.gbfv_factors(16, 8, true).unwrap();
        let n: usize = factors.len();
        let groups: Vec<GBFVSparseMatrix> = group_factors(&factors, &[1, n - 1]).unwrap();
        assert_eq!(groups[0], factors[n - 1]);
        assert_eq!(groups[1].mul(&groups[0]), product(&factors));
        assert!(group_factors(&factors, &[n]).is_ok());
        assert!(group_factors(&factors, &[n - 1]).is_err());
        assert!(group_factors(&factors, &[0, n]).is_err());
    }

    /// `a` at `zeta^e` modulo `p`, `a` of degree `n_a` dividing `dim`, `zeta` of order `2 dim`.
    fn evaluate_mod_p(a: &GBFVPlaintextModulus, zeta: &UBig, e: i64, dim: usize, p: &UBig) -> UBig {
        let ring: ConstDivisor = ConstDivisor::new(p.clone());
        let step: i64 = e * (dim / a.n()) as i64;
        let x = ring
            .reduce(zeta.clone())
            .pow(&UBig::from(step.rem_euclid(2 * dim as i64) as u64));
        let zero = ring.reduce(0u8);
        let value = a
            .ptxt_mod()
            .iter()
            .rev()
            .fold(zero.clone(), |acc, c| acc * &x + ring.reduce(reduce(c, p)));
        value.residue()
    }

    /// The slots of degree `dim`, by their exponent, at which `a` vanishes modulo `p`.
    fn zero_slots(a: &GBFVPlaintextModulus, eval: &Eval, zeta: &UBig, p: &UBig) -> BTreeSet<usize> {
        (0..eval.dim)
            .filter(|&k| evaluate_mod_p(a, zeta, eval.exps[k], eval.dim, p) == UBig::ZERO)
            .collect()
    }

    /// For each map, the defining modulus of the input of every factor, one factor per stage,
    /// vanishes modulo `p` on every slot that carries information into the factor, followed
    /// from the used slots (all slots for CoeffToSlot) through the entries of the factors, and
    /// the permutation factors double its zeros: `t` vanishes on the `nb_slots` used slots,
    /// `d_j` on `nb_slots 2^j`, and `p` on all of them.
    #[test]
    fn defining_moduli_vanish_where_the_factors_read() {
        let p: UBig = UBig::from(FERMAT_P);
        for (dim, nb_slots) in [(64, 4), (64, 16), (32, 8), (128, 8), (16, 16)] {
            let sparsity: usize = dim / nb_slots;
            let (q, lifted) = root(FERMAT_P, 2 * dim as u64);
            let zeta: UBig = &lifted % &p;
            let roots: GBFVEvalMapRoots = GBFVEvalMapRoots::new(&q, &lifted, 2 * dim).unwrap();
            let eval: Eval = Eval::new(roots.clone(), dim);
            // `t = X - zeta^(dim / sparsity)` in degree `sparsity` vanishes exactly at the used
            // slots `sparsity k`; for BFV, `t = p`.
            let t: GBFVPlaintextModulus = if sparsity == 1 {
                GBFVPlaintextModulus::new(&[FERMAT_P as i64]).unwrap()
            } else {
                let a: UBig = ConstDivisor::new(p.clone())
                    .reduce(zeta.clone())
                    .pow(&UBig::from(dim / sparsity))
                    .residue();
                let mut coeffs: Vec<IBig> = vec![IBig::ZERO; sparsity];
                coeffs[0] = -IBig::from(a);
                coeffs[1] = IBig::ONE;
                GBFVPlaintextModulus::from_coeffs(coeffs).unwrap()
            };
            let used: BTreeSet<usize> = (0..nb_slots).map(|k| sparsity * k).collect();
            assert_eq!(
                zero_slots(&t, &eval, &zeta, &p),
                used,
                "dim={dim}, nb_slots={nb_slots}: zeros of t"
            );

            let base: Arc<GBFVPlaintextModulus> = Arc::new(t);
            let all: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[FERMAT_P as i64]).unwrap());
            let log_nb_slots: usize = nb_slots.trailing_zeros() as usize;
            for stc in [true, false] {
                let context: String = format!("dim={dim}, nb_slots={nb_slots}, stc={stc}");
                let factors: Vec<GBFVSparseMatrix> = roots.gbfv_factors(dim, nb_slots, stc).unwrap();
                let count: usize = factors.len();
                let moduli: Vec<Arc<GBFVPlaintextModulus>> =
                    defining_moduli(&base, &all, dim, nb_slots, &vec![1; count], stc).unwrap();
                assert_eq!(moduli.len(), count, "{context}: one modulus per stage");
                // The slots that carry information into the next factor: the used slots into
                // SlotToCoeff, all slots into CoeffToSlot.
                let mut info: BTreeSet<usize> = if stc { used.clone() } else { (0..dim).collect() };
                for (step, modulus) in moduli.iter().enumerate() {
                    let zeros: BTreeSet<usize> = zero_slots(modulus, &eval, &zeta, &p);
                    assert!(
                        info.is_subset(&zeros),
                        "{context}: the input of factor {step} carries information where its defining modulus does not vanish"
                    );
                    let entry: usize = if stc { step } else { count - step };
                    let expected: usize = if entry <= log_nb_slots {
                        nb_slots
                    } else if entry == count {
                        dim
                    } else {
                        nb_slots << (entry - log_nb_slots)
                    };
                    assert_eq!(zeros.len(), expected, "{context}: zeros of the modulus of factor {step}");
                    // The factors apply from right to left: the last one first.
                    info = factors[count - 1 - step]
                        .entries()
                        .filter(|(_, col, _)| info.contains(col))
                        .map(|(row, _, _)| row)
                        .collect();
                }
            }
        }
    }

    #[test]
    fn defining_moduli_of_grouped_stages() {
        // `dim = 64`, `nb_slots = 16`: four CRT factors, then two permutation factors, so the
        // sequence is `t` five times, `t sigma(t)` and `p`.
        let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[-2, 1, 0, 0]).unwrap());
        let p: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[FERMAT_P as i64]).unwrap());
        let product: Vec<Arc<GBFVPlaintextModulus>> = defining_moduli(&t, &p, 64, 16, &[5, 1], true).unwrap();
        // `sigma_r` with `r = 5^-1 = 77` modulo 128 maps `X - 2` at degree 4, `X^16 - 2` at degree
        // 64, to `X^(16 * 77) - 2 = X^80 - 2 = -X^16 - 2`; the product `(X^16 - 2)(-X^16 - 2)` is
        // `4 - X^32`, stored at degree 2 as `4 - X`.
        assert_eq!(product[1].ptxt_mod(), &[4, -1].map(IBig::from));

        let stc: Vec<Arc<GBFVPlaintextModulus>> = defining_moduli(&t, &p, 64, 16, &[2, 3, 1], true).unwrap();
        assert!(Arc::ptr_eq(&stc[0], &t) && Arc::ptr_eq(&stc[1], &t), "the base is shared");
        assert_eq!(stc[2].ptxt_mod(), product[1].ptxt_mod());
        let cts: Vec<Arc<GBFVPlaintextModulus>> = defining_moduli(&t, &p, 64, 16, &[2, 3, 1], false).unwrap();
        assert!(Arc::ptr_eq(&cts[0], &p), "CoeffToSlot starts from all slots");
        assert!(Arc::ptr_eq(&cts[1], &t) && Arc::ptr_eq(&cts[2], &t));
        // One slot: no factor and no stage.
        assert!(defining_moduli(&t, &p, 4, 1, &[], true).unwrap().is_empty());
    }

    #[test]
    fn defining_moduli_rejects_invalid_parameters() {
        let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[-2, 1, 0, 0]).unwrap());
        let p: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[FERMAT_P as i64]).unwrap());
        let error = |dim: usize, nb_slots: usize, decomposition: &[usize]| -> String {
            defining_moduli(&t, &p, dim, nb_slots, decomposition, true)
                .unwrap_err()
                .to_string()
        };
        let shape: &str =
            "defining moduli: the dimension and the number of slots must be powers of two, the slots at most the dimension";
        assert_eq!(error(48, 16, &[6]), shape);
        assert_eq!(error(64, 128, &[6]), shape);
        assert_eq!(
            error(2, 2, &[1]),
            "defining moduli: the base modulus must live in the ring of degree dim"
        );
        let sizes: &str = "defining moduli: the group sizes must be positive and add up to the number of factors";
        assert_eq!(error(64, 16, &[5]), sizes);
        assert_eq!(error(64, 16, &[7]), sizes);
        assert_eq!(error(64, 16, &[0, 6]), sizes);
    }
}
