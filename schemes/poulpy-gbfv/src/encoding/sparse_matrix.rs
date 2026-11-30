//! Sparse matrices over `Z / p^e` on slot vectors, on the host.

use std::collections::{BTreeMap, BTreeSet};

use dashu_int::{IBig, UBig};

use crate::numerics::reduce;

/// A square sparse matrix over `Z / q`, its entries `(row, column) -> value` in `[1, q)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GBFVSparseMatrix {
    pub(crate) dim: usize,
    pub(crate) modulus: UBig,
    pub(crate) entries: BTreeMap<(usize, usize), UBig>,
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

    pub(crate) fn add_entry(&mut self, row: usize, col: usize, value: UBig) {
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
    pub(crate) fn diagonal_join(a: &Self, b: &Self) -> Self {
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
    pub(crate) fn blocks(a: &Self, b: &Self, c: &Self, d: &Self) -> Self {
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
    pub(crate) fn repeat(&self, repetition: usize) -> Self {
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
    pub(crate) fn interleave(&self, spacing: usize) -> Self {
        let mut res: Self = Self::new(self.dim * spacing, &self.modulus);
        for (&(row, col), value) in &self.entries {
            res.add_entry(row * spacing, col * spacing, value.clone());
        }
        res
    }

    /// `P self P^T` for the permutation matrix `P` with `P[perm(i)][i] = 1`.
    pub(crate) fn conjugate(&self, perm: impl Fn(usize) -> usize) -> Self {
        let mut res: Self = Self::new(self.dim, &self.modulus);
        for (&(row, col), value) in &self.entries {
            res.add_entry(perm(row), perm(col), value.clone());
        }
        res
    }

    /// `self` restricted to the rows in `rows`: the product of the diagonal matrix with ones at
    /// `rows` and `self`.
    pub(crate) fn keep_rows(&self, rows: &BTreeSet<usize>) -> Self {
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
