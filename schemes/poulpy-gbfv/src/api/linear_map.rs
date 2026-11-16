//! Precomputation of GBFV slot-matrix linear maps on the host.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, ensure};
use dashu_int::{
    IBig, UBig,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::layouts::{
    Base2K, GLWEToBackendMut, GLWEToBackendRef, LinearTransformation, LinearTransformationDiagonal,
    LinearTransformationGiantStep, LinearTransformationLayout, LinearTransformationStrategy, TorusPrecision,
    optimal_bsgs_giant_step,
};
use poulpy_hal::layouts::ScratchArena;

use crate::{
    api::GBFVEncodingHostOps,
    eval_map::GBFVSparseMatrix,
    layouts::{
        GBFVBatchEncoder, GBFVLinearMap, GBFVPlaintextAlloc, GBFVPlaintextModulus, GBFVPlaintextOwned,
        coeffs::{download_coeffs, upload_coeffs},
        validation::check_scratch,
    },
    oep::GBFVEncodingImpl,
    polynomial::{galois_inverse, ring_automorphism},
};

/// The digit width of the staging plaintexts of the precomputation.
const STAGE_BASE2K: usize = 17;

/// Precomputation of [`GBFVLinearMap`]s on the host, encoding the diagonals with the batch
/// encoder.
pub trait GBFVLinearMapHostOps<BE: GBFVEncodingImpl<ZnxWord = i64>>: GBFVEncodingHostOps<BE> + GBFVPlaintextAlloc<BE> {
    /// Standard-arena bytes of [`Self::gbfv_linear_map_precompute_host`] at degree `n`.
    fn gbfv_linear_map_precompute_host_tmp_bytes(&self, n: usize, encoder: &GBFVBatchEncoder<BE>) -> usize {
        self.gbfv_encoding_host_tmp_bytes(n, encoder)
    }

    /// Precomputes the linear map of `matrix`, over `Z / p^e` on `dim` slots in the natural
    /// order, for its evaluation in the ring of degree `n`, `dim <= n <= ` the encoder's degree:
    /// its generalized diagonals, each extended periodically to the `n` slots of degree `n`,
    /// multiplied slot by slot by the slots of `folding` when given (a ring element of a degree
    /// dividing `n`, which then multiplies the output of the map), encoded by the batch encoder,
    /// and flattened modulo `defining_modulus` when given, a ring element of a degree at most
    /// `n`, or reduced to centered residues modulo `p^e` otherwise. The schedule is core's BSGS
    /// layout of the powers of 5 the diagonals use, at the cost-optimal giant step. See
    /// [`GBFVLinearMap`].
    ///
    /// # Errors
    ///
    /// When `matrix` is zero, of another modulus than the encoder's `p^e`, or of a size `dim`
    /// that is not a power of two at least 2 and at most `n`; when `n` is not a power of two at
    /// most the encoder's degree; when `folding` is not of a power-of-two degree dividing `n`;
    /// when `defining_modulus` lives in a ring of degree above `n`; or when `scratch` is below
    /// [`Self::gbfv_linear_map_precompute_host_tmp_bytes`].
    fn gbfv_linear_map_precompute_host(
        &self,
        encoder: &GBFVBatchEncoder<BE>,
        matrix: &GBFVSparseMatrix,
        n: usize,
        folding: Option<&[IBig]>,
        defining_modulus: Option<&GBFVPlaintextModulus>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVLinearMap> {
        const OP: &str = "gbfv linear map";
        let q: &UBig = encoder.modulus();
        let dim: usize = matrix.dim();
        ensure!(matrix.modulus() == q, "{OP}: the matrix is not over the encoder's p^e");
        ensure!(
            n.is_power_of_two() && n <= encoder.n(),
            "{OP}: the ring degree must be a power of two at most the encoder's degree"
        );
        ensure!(
            dim.is_power_of_two() && dim >= 2 && dim <= n,
            "{OP}: the matrix size must be a power of two at least 2 and at most the ring degree"
        );
        ensure!(matrix.entries().next().is_some(), "{OP}: the matrix is zero");
        if let Some(f) = folding {
            ensure!(
                f.len().is_power_of_two() && n.is_multiple_of(f.len()),
                "{OP}: the folding constant must be of a power-of-two degree dividing the ring degree"
            );
        }
        if let Some(dm) = defining_modulus {
            ensure!(dm.n() <= n, "{OP}: the defining modulus must live in the ring of degree n");
        }
        check_scratch(
            OP,
            self.gbfv_linear_map_precompute_host_tmp_bytes(n, encoder),
            scratch.available(),
        )?;

        // The generalized diagonals: `M[r][c]` on `(i, j)`, `i = c_1 - r_1` modulo 2 and
        // `j = c_2 - r_2` modulo `dim / 2`, at position `r`.
        let half: usize = dim / 2;
        let mut diagonals: BTreeMap<(usize, usize), Vec<UBig>> = BTreeMap::new();
        for (r, c, value) in matrix.entries() {
            let i: usize = (c % 2 + 2 - r % 2) % 2;
            let j: usize = (c / 2 + half - r / 2) % half;
            diagonals.entry((i, j)).or_insert_with(|| vec![UBig::ZERO; dim])[r] = value.clone();
        }

        let base2k: Base2K = Base2K(STAGE_BASE2K as u32);
        let stage_k = |bits: usize| TorusPrecision(bits.next_multiple_of(STAGE_BASE2K) as u32);
        let width: TorusPrecision = stage_k(encoder.plaintext_min_k().as_usize());

        // The slots of the folding constant at degree `n`.
        let folding_slots: Option<Vec<UBig>> = match folding {
            None => None,
            Some(f) => {
                let stride: usize = n / f.len();
                let mut values: Vec<IBig> = vec![IBig::ZERO; n];
                for (index, c) in f.iter().enumerate() {
                    values[index * stride] = c.clone();
                }
                let bits: usize = values.iter().map(|c| c.unsigned_abs().bit_len()).max().unwrap_or(0) + 2;
                let mut pt: GBFVPlaintextOwned<BE> =
                    self.gbfv_plaintext_alloc(n.into(), base2k, stage_k(bits.max(width.as_usize())));
                upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt), &values);
                let mut slots: Vec<UBig> = vec![UBig::ZERO; n];
                self.gbfv_retrieve_slots_host(encoder, &mut slots, &pt, 1, scratch)?;
                Some(slots)
            }
        };

        // Each diagonal encoded at degree `n`, folded, then `Flatten(sigma_e^-1(c_e), dm)`.
        let two_n: i64 = 2 * n as i64;
        let five = |r: usize| -> i64 { (0..r).fold(1i64, |acc, _| acc * 5 % two_n) };
        let mut pt: GBFVPlaintextOwned<BE> = self.gbfv_plaintext_alloc(n.into(), base2k, width);
        let mut flattened: BTreeMap<(usize, usize), Vec<IBig>> = BTreeMap::new();
        for (&(i, j), diagonal) in &diagonals {
            let slots: Vec<IBig> = (0..n)
                .map(|k| {
                    let value: UBig = match &folding_slots {
                        Some(f) => &diagonal[k % dim] * &f[k] % q,
                        None => diagonal[k % dim].clone(),
                    };
                    IBig::from(value)
                })
                .collect();
            self.gbfv_embed_in_slots_host(encoder, &mut pt, &slots, 1, scratch)?;
            let (c, _) = download_coeffs::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(&pt));
            let e: i64 = if i == 0 { five(j) } else { two_n - five(j) };
            let u: Vec<IBig> = ring_automorphism(&c, galois_inverse(e, n));
            let f: Vec<IBig> = match defining_modulus {
                Some(dm) => dm.flatten(&u)?,
                None => u.iter().map(|x| centered(x, q)).collect(),
            };
            flattened.insert((i, j), f);
        }

        // Core's BSGS schedule of the powers of 5, shared by both transforms.
        let indexes: Vec<i64> = flattened
            .keys()
            .map(|&(_, j)| j as i64)
            .collect::<BTreeSet<i64>>()
            .into_iter()
            .collect();
        let giant_step: usize = optimal_bsgs_giant_step(indexes.iter().copied(), half);
        let plan = LinearTransformationLayout {
            indexes,
            slots: half,
            strategy: LinearTransformationStrategy::Bsgs { giant_step },
        }
        .index();
        let mut parts: [Vec<LinearTransformationGiantStep<Vec<IBig>>>; 2] = [Vec::new(), Vec::new()];
        for (giant, babies) in plan.giant_steps.iter().zip(&plan.index) {
            let mut steps: [Vec<LinearTransformationDiagonal<Vec<IBig>>>; 2] = [Vec::new(), Vec::new()];
            for &baby in babies {
                let d: usize = (giant + baby).rem_euclid(half as i64) as usize;
                for (i, step) in steps.iter_mut().enumerate() {
                    if let Some(f) = flattened.get(&(i, d)) {
                        step.push(LinearTransformationDiagonal {
                            baby,
                            plaintext: ring_automorphism(f, five(baby as usize)),
                        });
                    }
                }
            }
            for (part, diagonals) in parts.iter_mut().zip(steps) {
                if !diagonals.is_empty() {
                    part.push(LinearTransformationGiantStep { rot: *giant, diagonals });
                }
            }
        }
        let [plus, minus] = parts.map(|giant_steps| {
            (!giant_steps.is_empty()).then(|| LinearTransformation {
                baby_steps: plan.baby_steps.clone(),
                giant_steps,
                rotations: plan.rotations,
            })
        });
        Ok(GBFVLinearMap {
            n,
            dim,
            modulus: q.clone(),
            defining_modulus: defining_modulus.cloned(),
            plus,
            minus,
        })
    }
}

/// The centered residue of `x` modulo the odd `q`, in `(-q / 2, q / 2)`.
fn centered(x: &IBig, q: &UBig) -> IBig {
    let r: UBig = crate::layouts::reduce(x, q);
    if &r << 1 > *q {
        IBig::from(r) - IBig::from(q.clone())
    } else {
        IBig::from(r)
    }
}
