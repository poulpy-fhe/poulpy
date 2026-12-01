//! Complex slot-matrix linear map for CKKS, stored as the real and imaginary
//! parts of its diagonals.
//!
//! CKKS slots are complex; the canonical-embedding encoder takes the slot
//! vector as a pair `(re, im)` of real slices. To represent a complex matrix
//! `M = M_re + i·M_im` we keep two scheme-agnostic real diagonal maps
//! [`Diagonals<T>`](poulpy_core::layouts::Diagonals): one for the real parts
//! of the diagonals and one for the imaginary parts, both keyed by the Galois element of the
//! diagonal's rotation. A diagonal is "present" if either side carries it; the missing side is
//! treated as zero.
//!
//! [`ComplexDiagonals`] implements [`Evaluate`] for the complex slot domain
//! `(re_in, im_in) -> (re_out, im_out)` using the standard
//! `(a + ib)(c + id) = (ac − bd) + i(ad + bc)` expansion (the user's
//! "split re/im + 4-term product" convention), so the plaintext reference
//! matches the homomorphic evaluation slot-by-slot. The companion
//! [`ComplexDiagonals::build_transform`] performs the BSGS pre-rotation +
//! giant-step bucketing in scheme-agnostic code; only the per-diagonal encode
//! into a CKKS plaintext is supplied by the scheme layer.
//!
//! Every diagonal is stored as one period of its values ([`Diagonals::set`]);
//! the readers here index modulo the stored length, and
//! [`ComplexDiagonals::build_transform`] encodes every diagonal on the map's
//! [`ComplexDiagonals::period`], so a map of periodic diagonals (a merged DFT
//! butterfly) is encoded at the degree that holds one period.

use std::collections::BTreeSet;

use poulpy_core::layouts::{
    DiagonalRing, Diagonals, Evaluate, LinearTransformation, LinearTransformationDiagonal, LinearTransformationGiantStep,
    LinearTransformationLayout, LinearTransformationStrategy, PlainRing, PlainScalar, galois_compose, galois_inverse,
    galois_of_rotation, galois_rotation,
};

/// A complex slot-matrix linear map for CKKS.
///
/// Both real and imaginary diagonal maps share the same `rows`/`cols` packing.
#[derive(Clone, Debug)]
pub struct ComplexDiagonals<T> {
    /// Real parts of the diagonals.
    pub re: Diagonals<T>,
    /// Imaginary parts of the diagonals.
    pub im: Diagonals<T>,
}

impl<T> ComplexDiagonals<T> {
    /// Wraps a real/imaginary pair, asserting matching slot count.
    pub fn new(re: Diagonals<T>, im: Diagonals<T>) -> Self {
        assert_eq!(re.slots(), im.slots(), "complex diagonals slot count mismatch");
        Self { re, im }
    }

    /// Slot vector length shared by the real and imaginary diagonal maps.
    pub fn slots(&self) -> usize {
        self.re.slots()
    }

    /// Galois elements of the union of the real and imaginary non-zero diagonals, by increasing
    /// rotation in `[0, slots)`.
    pub fn galois(&self) -> Vec<i64> {
        let slots = self.slots();
        let rotations: BTreeSet<i64> = self
            .re
            .galois()
            .into_iter()
            .chain(self.im.galois())
            .map(|galois| galois_rotation(galois, slots))
            .collect();
        rotations.into_iter().map(galois_of_rotation).collect()
    }

    /// The slot count after which the complex diagonal of `galois` repeats: the
    /// longer of its two stored periods ([`Diagonals::period`]), both powers of
    /// two, an absent part counting as constant; `None` when neither part
    /// carries the diagonal.
    pub fn diagonal_period(&self, galois: i64) -> Option<usize> {
        match (self.re.period(galois), self.im.period(galois)) {
            (None, None) => None,
            (re, im) => Some(re.unwrap_or(1).max(im.unwrap_or(1))),
        }
    }

    /// The slot count every diagonal of the map repeats over: the longest
    /// of the [`Self::diagonal_period`]s, `slots` for an
    /// empty map. This is the slot count [`Self::build_transform`] encodes on.
    pub fn period(&self) -> usize {
        let periods: Vec<usize> = self
            .galois()
            .into_iter()
            .filter_map(|galois| self.diagonal_period(galois))
            .collect();
        if periods.is_empty() {
            return self.slots();
        }
        let period = periods.into_iter().fold(1, usize::max);
        // Every stored period divides `slots`, so the longest does.
        debug_assert!(self.slots().is_multiple_of(period));
        period
    }

    /// Transposes the underlying complex matrix in place.
    ///
    /// Since `(Bre + i·Bim)ᵀ = (Bre)ᵀ + i·(Bim)ᵀ` (transpose is entry-wise on
    /// the complex matrix), this delegates to [`Diagonals::transpose`] on each
    /// part. After the call, [`Self::evaluate`] computes `Bᵀ·v = v·B` instead
    /// of `B·v`, with no allocation of new diagonal vectors.
    pub fn transpose(&mut self) {
        self.re.transpose();
        self.im.transpose();
    }
}

impl<T: Clone, R: DiagonalRing<T>> Evaluate<(&[T], &[T]), (Vec<T>, Vec<T>), R> for ComplexDiagonals<T> {
    /// Evaluates the complex `M·(u_re + i·u_im)` in the clear, returning
    /// `(re_out, im_out)`, by decomposing into four real matrix-vector products
    /// on the underlying [`Diagonals`]:
    ///
    /// ```text
    /// (Mre + i·Mim)·(u_re + i·u_im)
    ///     = (Mre·u_re − Mim·u_im) + i·(Mre·u_im + Mim·u_re)
    /// ```
    ///
    /// Each of the four terms is one `Diagonals::evaluate(.., strategy)` call,
    /// keeping the complex math at the scheme layer and the raw 1D matrix-vector
    /// product in the generic core.
    fn evaluate(&self, (re_in, im_in): (&[T], &[T]), strategy: LinearTransformationStrategy, ring: &R) -> (Vec<T>, Vec<T>) {
        let slots = self.slots();
        assert_eq!(re_in.len(), slots, "re input length must equal slots");
        assert_eq!(im_in.len(), slots, "im input length must equal slots");

        let mut out_re = self.re.evaluate(re_in, strategy, ring); // Mre · u_re
        let mim_uim = self.im.evaluate(im_in, strategy, ring); //    Mim · u_im
        for (acc, term) in out_re.iter_mut().zip(&mim_uim) {
            ring.sub_assign(acc, term);
        }
        let mut out_im = self.re.evaluate(im_in, strategy, ring); // Mre · u_im
        let mim_ure = self.im.evaluate(re_in, strategy, ring); //    Mim · u_re
        for (acc, term) in out_im.iter_mut().zip(&mim_ure) {
            ring.add_assign(acc, term);
        }
        (out_re, out_im)
    }
}

impl<T: PlainScalar> ComplexDiagonals<T> {
    /// Entry-wise complex conjugation of the underlying matrix (negates the
    /// imaginary diagonals in place). Satisfies
    /// `conj(M·v) = conj(M)·conj(v)`.
    pub fn conjugate(&mut self) {
        for i in self.im.galois() {
            let mut v = self.im.get(i).cloned().expect("indexed diagonal present");
            for x in v.iter_mut() {
                let mut neg = DiagonalRing::<T>::zero(&PlainRing);
                PlainRing.sub_assign(&mut neg, x);
                *x = neg;
            }
            self.im.set(i, v);
        }
    }

    /// Multiplies every stored value by `s`.
    pub fn scale(&mut self, s: &T) {
        for part in [&mut self.re, &mut self.im] {
            for i in part.galois() {
                let scaled: Vec<T> = part
                    .get(i)
                    .expect("indexed diagonal present")
                    .iter()
                    .map(|x| PlainRing.mul(x, s))
                    .collect();
                part.set(i, scaled);
            }
        }
    }

    /// Composition `self ∘ rhs` (apply `rhs` first): the diagonal form of the
    /// matrix product `Self · Rhs`.
    ///
    /// Both maps are read with the tiled convention (`out[j] = Σ_i
    /// diag_i[j mod slots] · v[j+i]`), so the two slot counts may differ as
    /// long as one divides the other; the result's slot count is the larger
    /// tile. Diagonal rotations add, their Galois elements compose
    /// (`diag_{a+b}[j] += A_a[j] · B_b[j+a]`, all
    /// complex), so the output carries at most `|A|·|B|` diagonals, fewer when
    /// index sums collide. Each stored period is read modulo its length; a
    /// term repeats over the longer of its operands' periods and an output
    /// diagonal is stored at the longest of its terms' periods, all powers of
    /// two.
    pub fn compose(&self, rhs: &Self) -> Self {
        let (ta, tb) = (self.slots() as i64, rhs.slots() as i64);
        assert!(
            ta % tb == 0 || tb % ta == 0,
            "compose requires nested tiles, got {ta} and {tb}"
        );
        let t = ta.max(tb);
        let mut out = ComplexDiagonals::new(Diagonals::new(t as usize), Diagonals::new(t as usize));
        let read = |d: &Diagonals<T>, idx: i64, j: i64| -> T {
            d.get(idx).map_or_else(
                || DiagonalRing::<T>::zero(&PlainRing),
                |v| v[j.rem_euclid(v.len() as i64) as usize],
            )
        };
        for ia in self.galois() {
            let period_a = self.diagonal_period(ia).expect("indexed diagonal present");
            let shift_a = galois_rotation(ia, ta as usize);
            for ib in rhs.galois() {
                let period_b = rhs.diagonal_period(ib).expect("indexed diagonal present");
                let idx = galois_compose(ia, ib);
                let len = out.diagonal_period(idx).unwrap_or(1).max(period_a).max(period_b) as i64;
                let mut re: Vec<T> = (0..len).map(|j| read(&out.re, idx, j)).collect();
                let mut im: Vec<T> = (0..len).map(|j| read(&out.im, idx, j)).collect();
                for j in 0..len {
                    let ar = read(&self.re, ia, j);
                    let ai = read(&self.im, ia, j);
                    let br = read(&rhs.re, ib, j + shift_a);
                    let bi = read(&rhs.im, ib, j + shift_a);
                    // (ar + i·ai)(br + i·bi)
                    let mut re_term = PlainRing.mul(&ar, &br);
                    PlainRing.sub_assign(&mut re_term, &PlainRing.mul(&ai, &bi));
                    PlainRing.add_assign(&mut re[j as usize], &re_term);
                    let mut im_term = PlainRing.mul(&ar, &bi);
                    PlainRing.add_assign(&mut im_term, &PlainRing.mul(&ai, &br));
                    PlainRing.add_assign(&mut im[j as usize], &im_term);
                }
                out.re.set(idx, re);
                out.im.set(idx, im);
            }
        }
        out
    }

    /// Builds the unprepared [`LinearTransformation`] for this complex map.
    ///
    /// Performs the BSGS pre-rotation `ũ_{g,b} = sigma_g^-1(diag_{g b})` and
    /// the giant-step bucketing; `encode` only turns a pre-rotated `(re, im)`
    /// diagonal, each [`Self::period`] long (the whole `slots` for a dense
    /// map), into the scheme's encoded plaintext `P` (e.g. via `encode_reim`):
    /// a map of periodic diagonals (a merged DFT butterfly) is encoded at the
    /// degree that holds one period, the same value under the ring embedding
    /// as the dense encoding, one degree for the whole transformation. The
    /// pre-rotation keeps every period.
    pub fn build_transform<P>(
        &self,
        strategy: LinearTransformationStrategy,
        mut encode: impl FnMut(&[T], &[T]) -> P,
    ) -> LinearTransformation<P> {
        let slots = self.slots();
        let index = LinearTransformationLayout {
            galois: self.galois(),
            slots,
            strategy,
        }
        .index();

        // Every diagonal is encoded on the map's period; an absent part is the
        // constant zero, whose period is one.
        let period = self.period();
        let mut pre_re = vec![DiagonalRing::<T>::zero(&PlainRing); period];
        let mut pre_im = vec![DiagonalRing::<T>::zero(&PlainRing); period];
        let zero_block = [DiagonalRing::<T>::zero(&PlainRing)];

        let mut giant_steps = Vec::with_capacity(index.giant_galois.len());
        for (g, &giant) in index.giant_galois.iter().enumerate() {
            let inverse = galois_inverse(giant);
            let mut diagonals = Vec::with_capacity(index.index[g].len());
            for &baby in &index.index[g] {
                let d = galois_compose(giant, baby);
                let dre = self.re.get(d).map_or(&zero_block[..], |v| v.as_slice());
                let dim = self.im.get(d).map_or(&zero_block[..], |v| v.as_slice());
                Diagonals::rotate_slots_into(dre, inverse, &mut pre_re);
                Diagonals::rotate_slots_into(dim, inverse, &mut pre_im);
                let plaintext = encode(&pre_re, &pre_im);
                diagonals.push(LinearTransformationDiagonal {
                    baby_galois: baby,
                    plaintext,
                });
            }
            giant_steps.push(LinearTransformationGiantStep {
                galois: giant,
                diagonals,
            });
        }

        LinearTransformation {
            baby_galois: index.baby_galois,
            giant_steps,
            rotations: index.rotations,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn complex_evaluate_matches_matvec() {
        let mre = vec![
            vec![1.0, 0.0, 2.0, 0.0],
            vec![0.0, 3.0, 0.0, 1.0],
            vec![2.0, 0.0, 1.0, 0.0],
            vec![0.0, 1.0, 0.0, 4.0],
        ];
        let mim = vec![
            vec![0.0, 1.0, 0.0, 1.0],
            vec![1.0, 0.0, 2.0, 0.0],
            vec![0.0, 2.0, 0.0, 1.0],
            vec![1.0, 0.0, 1.0, 0.0],
        ];
        let vre = vec![1.0, -1.0, 2.0, 0.5];
        let vim = vec![0.5, 2.0, -1.0, 1.0];

        let s = 4;
        let mut want_re = vec![0.0; s];
        let mut want_im = vec![0.0; s];
        for j in 0..s {
            for k in 0..s {
                want_re[j] += mre[j][k] * vre[k] - mim[j][k] * vim[k];
                want_im[j] += mre[j][k] * vim[k] + mim[j][k] * vre[k];
            }
        }

        let cd = ComplexDiagonals::new(diagonals_of(&mre), diagonals_of(&mim));
        for strategy in [
            LinearTransformationStrategy::Direct,
            LinearTransformationStrategy::Bsgs { giant_step: 2 },
        ] {
            let (got_re, got_im) = cd.evaluate((vre.as_slice(), vim.as_slice()), strategy, &PlainRing);
            for j in 0..s {
                assert!((got_re[j] - want_re[j]).abs() < 1e-9, "{strategy:?} re");
                assert!((got_im[j] - want_im[j]).abs() < 1e-9, "{strategy:?} im");
            }
        }
    }

    #[test]
    fn compose_matches_sequential_evaluation() {
        let mre_a = vec![
            vec![1.0, 0.0, 2.0, 0.0],
            vec![0.0, 3.0, 0.0, 1.0],
            vec![2.0, 0.0, 1.0, 0.0],
            vec![0.0, 1.0, 0.0, 4.0],
        ];
        let mim_a = vec![
            vec![0.0, 1.0, 0.0, 1.0],
            vec![1.0, 0.0, 2.0, 0.0],
            vec![0.0, 2.0, 0.0, 1.0],
            vec![1.0, 0.0, 1.0, 0.0],
        ];
        let mre_b = vec![
            vec![0.5, 1.0, 0.0, 0.0],
            vec![0.0, 0.5, 1.0, 0.0],
            vec![0.0, 0.0, 0.5, 1.0],
            vec![1.0, 0.0, 0.0, 0.5],
        ];
        let mim_b = vec![
            vec![0.0, 0.0, 1.5, 0.0],
            vec![0.0, 0.0, 0.0, 1.5],
            vec![1.5, 0.0, 0.0, 0.0],
            vec![0.0, 1.5, 0.0, 0.0],
        ];
        let a = ComplexDiagonals::new(diagonals_of(&mre_a), diagonals_of(&mim_a));
        let b = ComplexDiagonals::new(diagonals_of(&mre_b), diagonals_of(&mim_b));
        let vre = vec![1.0, -1.0, 2.0, 0.5];
        let vim = vec![0.5, 2.0, -1.0, 1.0];

        let strategy = LinearTransformationStrategy::Direct;
        let (wre, wim) = b.evaluate((vre.as_slice(), vim.as_slice()), strategy, &PlainRing);
        let (want_re, want_im) = a.evaluate((wre.as_slice(), wim.as_slice()), strategy, &PlainRing);
        let (got_re, got_im) = a.compose(&b).evaluate((vre.as_slice(), vim.as_slice()), strategy, &PlainRing);
        for j in 0..4 {
            assert!((got_re[j] - want_re[j]).abs() < 1e-9, "re slot {j}");
            assert!((got_im[j] - want_im[j]).abs() < 1e-9, "im slot {j}");
        }
    }

    #[test]
    fn compose_lifts_nested_tiles() {
        // a: tile 2 (values alternate per parity), b: tile 4; compose must
        // produce the tile-4 map matching the manual tiled evaluation
        // out[j] = Σ_i d_i[j mod tile] · v[(j + i) mod 4].
        let mut a = ComplexDiagonals::new(Diagonals::new(2), Diagonals::new(2));
        let rot = galois_of_rotation;
        a.re.set(rot(0), vec![2.0, 3.0]);
        a.im.set(rot(1), vec![1.0, -1.0]);
        let mut b = ComplexDiagonals::new(Diagonals::new(4), Diagonals::new(4));
        b.re.set(rot(0), vec![1.0, 0.0, -1.0, 0.5]);
        b.re.set(rot(2), vec![0.0, 1.0, 2.0, 0.0]);

        let v: Vec<(f64, f64)> = vec![(1.0, 0.5), (-1.0, 2.0), (2.0, -1.0), (0.5, 1.0)];
        let tiled = |cd: &ComplexDiagonals<f64>, v: &[(f64, f64)]| -> Vec<(f64, f64)> {
            let t = cd.slots();
            (0..v.len())
                .map(|j| {
                    let mut acc = (0.0, 0.0);
                    for i in cd.galois() {
                        let dr = cd.re.get(i).map_or(0.0, |d| d[j % t]);
                        let di = cd.im.get(i).map_or(0.0, |d| d[j % t]);
                        let (xr, xi) = v[(j + galois_rotation(i, t) as usize) % v.len()];
                        acc.0 += dr * xr - di * xi;
                        acc.1 += dr * xi + di * xr;
                    }
                    acc
                })
                .collect()
        };
        let want = tiled(&a, &tiled(&b, &v));
        let got = tiled(&a.compose(&b), &v);
        for j in 0..4 {
            assert!((got[j].0 - want[j].0).abs() < 1e-9, "re slot {j}");
            assert!((got[j].1 - want[j].1).abs() < 1e-9, "im slot {j}");
        }
    }

    #[test]
    fn transpose_evaluate_matches_matvec_transpose() {
        // Same complex matrix as above; verify cd.transpose() then evaluate(v) == (Mᵀ·v) == (v·M).
        let mre = vec![
            vec![1.0, 0.0, 2.0, 0.0],
            vec![0.0, 3.0, 0.0, 1.0],
            vec![2.0, 0.0, 1.0, 0.0],
            vec![0.0, 1.0, 0.0, 4.0],
        ];
        let mim = vec![
            vec![0.0, 1.0, 0.0, 1.0],
            vec![1.0, 0.0, 2.0, 0.0],
            vec![0.0, 2.0, 0.0, 1.0],
            vec![1.0, 0.0, 1.0, 0.0],
        ];
        let vre = vec![1.0, -1.0, 2.0, 0.5];
        let vim = vec![0.5, 2.0, -1.0, 1.0];

        let s = 4;
        // (Mᵀ·v)[j] = Σ_k M[k][j] · v[k]  (i.e. v·M with v as a row vector).
        let mut want_re = vec![0.0; s];
        let mut want_im = vec![0.0; s];
        for j in 0..s {
            for k in 0..s {
                want_re[j] += mre[k][j] * vre[k] - mim[k][j] * vim[k];
                want_im[j] += mre[k][j] * vim[k] + mim[k][j] * vre[k];
            }
        }

        let cd = ComplexDiagonals::new(diagonals_of(&mre), diagonals_of(&mim));
        let mut cdt = cd;
        cdt.transpose();
        for strategy in [
            LinearTransformationStrategy::Direct,
            LinearTransformationStrategy::Bsgs { giant_step: 2 },
        ] {
            let (got_re, got_im) = cdt.evaluate((vre.as_slice(), vim.as_slice()), strategy, &PlainRing);
            for j in 0..s {
                assert!((got_re[j] - want_re[j]).abs() < 1e-9, "{strategy:?} re");
                assert!((got_im[j] - want_im[j]).abs() < 1e-9, "{strategy:?} im");
            }
        }
    }
}
