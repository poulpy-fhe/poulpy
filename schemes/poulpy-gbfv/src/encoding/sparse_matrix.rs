//! Sparse matrices over `Z / p^e` on slot vectors, on the host.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use anyhow::{Result, ensure};
use dashu_int::{IBig, UBig};

use crate::numerics::reduce;

/// A square sparse matrix over `Z / q`, its entries `(row, column) -> value` in `[1, q)`.
#[derive(Clone, PartialEq, Eq)]
pub struct GBFVSparseMatrix {
    pub(crate) dim: usize,
    pub(crate) modulus: UBig,
    pub(crate) entries: BTreeMap<(usize, usize), UBig>,
}

impl GBFVSparseMatrix {
    /// The zero matrix of size `dim` over `Z / modulus`.
    ///
    /// # Errors
    ///
    /// When `modulus` is zero.
    pub fn new(dim: usize, modulus: &UBig) -> Result<Self> {
        ensure!(*modulus != UBig::ZERO, "sparse matrix: the modulus must be positive");
        Ok(Self::zero(dim, modulus))
    }

    /// The identity matrix of size `dim`.
    ///
    /// # Errors
    ///
    /// When `modulus` is zero.
    pub fn identity(dim: usize, modulus: &UBig) -> Result<Self> {
        Self::from_entries(dim, modulus, (0..dim).map(|i| (i, i, IBig::ONE)))
    }

    /// The matrix with the given entries, reduced modulo `modulus`; entries on one position
    /// add up.
    ///
    /// # Errors
    ///
    /// When `modulus` is zero or an entry lies outside the matrix.
    pub fn from_entries(dim: usize, modulus: &UBig, entries: impl IntoIterator<Item = (usize, usize, IBig)>) -> Result<Self> {
        let mut res: Self = Self::new(dim, modulus)?;
        for (row, col, value) in entries {
            ensure!(row < dim && col < dim, "sparse matrix: an entry lies outside the matrix");
            res.add_entry(row, col, reduce(&value, modulus));
        }
        Ok(res)
    }

    /// The zero matrix of size `dim` over `Z / modulus`, `modulus` positive.
    fn zero(dim: usize, modulus: &UBig) -> Self {
        Self {
            dim,
            modulus: modulus.clone(),
            entries: BTreeMap::new(),
        }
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

    /// The product `self rhs`.
    ///
    /// # Errors
    ///
    /// When the sizes or moduli differ.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        ensure!(
            self.dim == rhs.dim && self.modulus == rhs.modulus,
            "sparse matrix: the product's operands differ in size or modulus"
        );
        let mut rows: BTreeMap<usize, Vec<(usize, &UBig)>> = BTreeMap::new();
        for (&(row, col), value) in &rhs.entries {
            rows.entry(row).or_default().push((col, value));
        }
        let mut res: Self = Self::zero(self.dim, &self.modulus);
        for (&(row, mid), a) in &self.entries {
            for &(col, b) in rows.get(&mid).map(Vec::as_slice).unwrap_or(&[]) {
                res.add_entry(row, col, (a * b) % &self.modulus);
            }
        }
        Ok(res)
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
        let mut res: Self = Self::zero(self.dim, &self.modulus);
        for (&(row, col), value) in &self.entries {
            res.add_entry(row, col, (value * s) % &self.modulus);
        }
        res
    }

    /// The block diagonal matrix `[a 0; 0 b]`.
    pub(crate) fn diagonal_join(a: &Self, b: &Self) -> Self {
        let mut res: Self = Self::zero(a.dim + b.dim, &a.modulus);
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
        let mut res: Self = Self::zero(2 * h, &a.modulus);
        for (block, dr, dc) in [(a, 0, 0), (b, 0, h), (c, h, 0), (d, h, h)] {
            for (&(row, col), value) in &block.entries {
                res.add_entry(row + dr, col + dc, value.clone());
            }
        }
        res
    }

    /// `self` repeated `repetition` times on the diagonal: the tensor product of the identity of
    /// size `repetition` with `self`.
    pub(crate) fn repeat(&self, repetition: usize) -> Self {
        let mut res: Self = Self::zero(self.dim * repetition, &self.modulus);
        for k in 0..repetition {
            for (&(row, col), value) in &self.entries {
                res.add_entry(row + k * self.dim, col + k * self.dim, value.clone());
            }
        }
        res
    }

    /// `self` interleaved with zeros: the tensor product of `self` with the matrix of size
    /// `spacing` holding a single one at `(0, 0)`.
    pub(crate) fn interleave(&self, spacing: usize) -> Self {
        let mut res: Self = Self::zero(self.dim * spacing, &self.modulus);
        for (&(row, col), value) in &self.entries {
            res.add_entry(row * spacing, col * spacing, value.clone());
        }
        res
    }

    /// `P self P^T` for the permutation matrix `P` with `P[perm(i)][i] = 1`.
    pub(crate) fn conjugate(&self, perm: impl Fn(usize) -> usize) -> Self {
        let mut res: Self = Self::zero(self.dim, &self.modulus);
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

/// The size, modulus and number of entries, and at most the first 16 entries.
impl fmt::Debug for GBFVSparseMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVSparseMatrix")
            .field("dim", &self.dim)
            .field("modulus", &self.modulus)
            .field("len", &self.entries.len())
            .field("entries", &self.entries.iter().take(16).collect::<Vec<_>>())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl GBFVSparseMatrix {
        /// `self v`, with the values of `v` taken modulo `q`: the model the unit tests apply a
        /// matrix with.
        pub(crate) fn apply(&self, v: &[UBig]) -> Vec<UBig> {
            assert_eq!(v.len(), self.dim, "sparse matrix applied to a vector of another size");
            let mut res: Vec<UBig> = vec![UBig::ZERO; self.dim];
            for (&(row, col), value) in &self.entries {
                res[row] = (&res[row] + value * &v[col]) % &self.modulus;
            }
            res
        }

        /// The entry at `(row, col)`.
        fn at(&self, row: usize, col: usize) -> UBig {
            self.entries.get(&(row, col)).cloned().unwrap_or(UBig::ZERO)
        }
    }

    fn q() -> UBig {
        UBig::from(17u8)
    }

    /// `[[1, 2], [3, 4]]` modulo 17.
    fn small() -> GBFVSparseMatrix {
        GBFVSparseMatrix::from_entries(
            2,
            &q(),
            [(0, 0, 1), (0, 1, 2), (1, 0, 3), (1, 1, 4)].map(|(r, c, v)| (r, c, IBig::from(v))),
        )
        .unwrap()
    }

    #[test]
    fn entries_reduce_and_add_up() {
        let m: GBFVSparseMatrix = GBFVSparseMatrix::from_entries(
            3,
            &q(),
            [(0, 1, 20), (0, 1, -3), (2, 2, -1), (1, 0, 17)].map(|(r, c, v)| (r, c, IBig::from(v))),
        )
        .unwrap();
        // `20 - 3 = 17` and `17` vanish modulo 17: no entry is kept for them.
        assert_eq!(
            m.entries().map(|(r, c, v)| (r, c, v.clone())).collect::<Vec<_>>(),
            vec![(2, 2, UBig::from(16u8))]
        );
        assert_eq!(m.dim(), 3);
        assert_eq!(*m.modulus(), q());
    }

    #[test]
    fn refuses_a_zero_modulus_entries_outside_and_products_of_other_shapes() {
        let message = |res: Result<GBFVSparseMatrix>| res.unwrap_err().to_string();
        for res in [
            GBFVSparseMatrix::new(2, &UBig::ZERO),
            GBFVSparseMatrix::identity(2, &UBig::ZERO),
            GBFVSparseMatrix::from_entries(2, &UBig::ZERO, []),
        ] {
            assert_eq!(message(res), "sparse matrix: the modulus must be positive");
        }
        for (row, col) in [(2, 0), (0, 2)] {
            assert_eq!(
                message(GBFVSparseMatrix::from_entries(2, &q(), [(row, col, IBig::ONE)])),
                "sparse matrix: an entry lies outside the matrix"
            );
        }
        let other = "sparse matrix: the product's operands differ in size or modulus";
        assert_eq!(message(small().mul(&GBFVSparseMatrix::identity(3, &q()).unwrap())), other);
        assert_eq!(
            message(small().mul(&GBFVSparseMatrix::identity(2, &UBig::from(19u8)).unwrap())),
            other
        );
    }

    #[test]
    fn products_and_transposes_act_on_vectors() {
        let (a, b): (GBFVSparseMatrix, GBFVSparseMatrix) = (small(), small().transpose());
        let v: Vec<UBig> = vec![UBig::from(5u8), UBig::from(7u8)];
        assert_eq!(a.mul(&b).unwrap().apply(&v), a.apply(&b.apply(&v)));
        assert_eq!(b.at(0, 1), UBig::from(3u8));
        assert_eq!(GBFVSparseMatrix::identity(2, &q()).unwrap().apply(&v), v);
        assert_eq!(
            a.scale(&UBig::from(2u8)).apply(&v),
            a.apply(&v).iter().map(|x| x * 2u8 % q()).collect::<Vec<UBig>>()
        );
    }

    #[test]
    fn block_constructions_place_their_blocks() {
        let (a, id): (GBFVSparseMatrix, GBFVSparseMatrix) = (small(), GBFVSparseMatrix::identity(2, &q()).unwrap());
        let joined: GBFVSparseMatrix = GBFVSparseMatrix::diagonal_join(&a, &id);
        assert_eq!(
            (joined.at(1, 0), joined.at(2, 2), joined.at(0, 2)),
            (UBig::from(3u8), UBig::ONE, UBig::ZERO)
        );
        let blocks: GBFVSparseMatrix = GBFVSparseMatrix::blocks(&a, &id, &id, &a);
        assert_eq!(
            (blocks.at(0, 3), blocks.at(3, 0), blocks.at(3, 3)),
            (UBig::ZERO, UBig::ZERO, UBig::from(4u8))
        );
        assert_eq!(blocks.at(1, 3), UBig::ONE);
        let repeated: GBFVSparseMatrix = a.repeat(2);
        assert_eq!(
            (repeated.dim(), repeated.at(2, 3), repeated.at(0, 3)),
            (4, UBig::from(2u8), UBig::ZERO)
        );
        let interleaved: GBFVSparseMatrix = a.interleave(2);
        assert_eq!((interleaved.at(2, 2), interleaved.at(1, 1)), (UBig::from(4u8), UBig::ZERO));
        // `P a P^T` with `P` swapping the two rows and columns.
        let conjugated: GBFVSparseMatrix = a.conjugate(|i| 1 - i);
        assert_eq!((conjugated.at(0, 0), conjugated.at(0, 1)), (UBig::from(4u8), UBig::from(3u8)));
        let kept: GBFVSparseMatrix = a.keep_rows(&BTreeSet::from([1]));
        assert_eq!((kept.at(0, 0), kept.at(1, 1)), (UBig::ZERO, UBig::from(4u8)));
    }

    #[test]
    fn debug_prints_at_most_sixteen_entries() {
        let m: GBFVSparseMatrix = GBFVSparseMatrix::identity(64, &q()).unwrap();
        let printed: String = format!("{m:?}");
        assert!(printed.contains("len: 64"), "{printed}");
        assert_eq!(printed.matches("((").count(), 16, "{printed}");
    }
}
