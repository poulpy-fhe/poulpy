//! The encoding of a slot matrix into a linear transformation, on the host: its generalized diagonals, encoded
//! by the batch encoder and scheduled by core's hypercube strategy.

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use dashu_int::{IBig, UBig};
use poulpy_core::{
    LinearTransformation, LinearTransformationDiagonal, LinearTransformationGiantStep,
    layouts::{
        Base2K, Degree, GLWEPlaintextLayout, GLWEToBackendMut, GLWEToBackendRef, LinearTransformationLayout,
        LinearTransformationPlan, LinearTransformationStrategy, TorusPrecision, galois_compose, galois_from_parts, galois_parts,
    },
};
use poulpy_hal::layouts::ScratchArena;

use crate::{
    api::GBFVEncodingHostOps,
    encoding::GBFVSparseMatrix,
    layouts::{
        GBFVBatchEncoder, GBFVLinearTransformation, GBFVPlaintextBytesOf, GBFVPlaintextModulus, ScratchArenaTakeGBFVPlaintext,
        coeffs::{download_coeffs_host, upload_coeffs_host},
        validation::check_scratch,
    },
    numerics::{giant_constant, reduce},
    oep::GBFVEncodingImpl,
};

/// The digit width of the staging plaintext of the precomputation.
const STAGE_BASE2K: usize = 17;

/// The staging plaintext of the precomputation at degree `n`: the encoder's plaintexts, on whole
/// digits of [`STAGE_BASE2K`] bits, which hold the folding constant reduced modulo `p^e` too.
fn stage_layout<BE: GBFVEncodingImpl>(n: usize, encoder: &GBFVBatchEncoder<BE>) -> GLWEPlaintextLayout {
    GLWEPlaintextLayout {
        n: Degree(n as u32),
        base2k: Base2K(STAGE_BASE2K as u32),
        k: TorusPrecision(encoder.plaintext_min_k().as_u32().next_multiple_of(STAGE_BASE2K as u32)),
    }
}

/// The scratch of [`linear_transformation_from_matrix`] at degree `n`: the staging plaintext and
/// the host encoding beside it.
pub(crate) fn linear_transformation_from_matrix_tmp_bytes<BE, M>(module: &M, n: usize, encoder: &GBFVBatchEncoder<BE>) -> usize
where
    BE: GBFVEncodingImpl,
    M: GBFVEncodingHostOps<BE> + GBFVPlaintextBytesOf<BE>,
{
    BE::scratch_aligned(module.gbfv_plaintext_bytes_of_from_infos(&stage_layout(n, encoder)))
        .checked_add(module.gbfv_encoding_host_tmp_bytes(n, encoder))
        .expect("gbfv linear transformation: scratch size overflows usize")
}

/// The linear transformation of `matrix`, as
/// [`gbfv_linear_transformation_encode_host`](crate::api::GBFVLinearTransformationHostOps::gbfv_linear_transformation_encode_host)
/// documents it, which forwards here.
pub(crate) fn linear_transformation_from_matrix<BE, M>(
    module: &M,
    matrix: &GBFVSparseMatrix,
    n: usize,
    folding: Option<&[IBig]>,
    defining_modulus: Option<&GBFVPlaintextModulus>,
    encoder: &GBFVBatchEncoder<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<GBFVLinearTransformation>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    M: GBFVEncodingHostOps<BE> + GBFVPlaintextBytesOf<BE>,
{
    const OP: &str = "gbfv linear transformation";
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
        linear_transformation_from_matrix_tmp_bytes(module, n, encoder),
        scratch.available(),
    )?;

    let half: usize = dim / 2;
    // The diagonal of `X -> X^((-1)^i 5^j)`, `j` in `[0, half)`, under its Galois element.
    let mut diagonals: BTreeMap<i64, Vec<UBig>> = BTreeMap::new();
    for (r, c, value) in matrix.entries() {
        let i: usize = (c % 2 + 2 - r % 2) % 2;
        let j: usize = (c / 2 + half - r / 2) % half;
        diagonals
            .entry(galois_from_parts(i == 1, j as i64))
            .or_insert_with(|| vec![UBig::ZERO; dim])[r] = value.clone();
    }
    let plan: LinearTransformationPlan = LinearTransformationLayout {
        galois: diagonals.keys().copied().collect(),
        slots: half,
        strategy: LinearTransformationStrategy::Hypercube,
    }
    .index();

    let stage: GLWEPlaintextLayout = stage_layout(n, encoder);
    let (mut pt, mut rest) = scratch.borrow().take_gbfv_plaintext_scratch(stage.n, stage.base2k, stage.k);

    // The slots of the folding constant are those of its coefficients modulo `p^e`, which the
    // staging plaintext holds.
    let folding_slots: Option<Vec<UBig>> = match folding {
        None => None,
        Some(f) => {
            let stride: usize = n / f.len();
            let mut values: Vec<IBig> = vec![IBig::ZERO; n];
            for (index, c) in f.iter().enumerate() {
                values[index * stride] = IBig::from(reduce(c, q));
            }
            upload_coeffs_host::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt), &values);
            let mut slots: Vec<UBig> = vec![UBig::ZERO; n];
            module
                .gbfv_decode_slots_host(&mut slots, &pt, 1, encoder, &mut rest)
                .context(OP)?;
            Some(slots)
        }
    };

    let mut giant_steps: Vec<LinearTransformationGiantStep<Vec<IBig>>> = Vec::with_capacity(plan.giant_galois.len());
    for (&giant, babies) in plan.giant_galois.iter().zip(&plan.index) {
        let mut diagonals_of_giant: Vec<LinearTransformationDiagonal<Vec<IBig>>> = Vec::with_capacity(babies.len());
        for &baby in babies {
            // The diagonal the two steps cover: their composition, its rotation modulo `half`.
            let (conjugate, rotation) = galois_parts(galois_compose(giant, baby));
            let e: i64 = galois_from_parts(conjugate, rotation % half as i64);
            let diagonal: &[UBig] = &diagonals[&e];
            let slots: Vec<IBig> = (0..n)
                .map(|k| {
                    let value: UBig = match &folding_slots {
                        Some(f) => &diagonal[k % dim] * &f[k] % q,
                        None => diagonal[k % dim].clone(),
                    };
                    IBig::from(value)
                })
                .collect();
            module
                .gbfv_encode_slots_host(&mut pt, &slots, 1, encoder, &mut rest)
                .context(OP)?;
            let (c_e, _) = download_coeffs_host::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(&pt));
            diagonals_of_giant.push(LinearTransformationDiagonal {
                baby_galois: baby,
                plaintext: giant_constant(&c_e, e, giant, defining_modulus, q).context(OP)?,
            });
        }
        giant_steps.push(LinearTransformationGiantStep {
            galois: giant,
            diagonals: diagonals_of_giant,
        });
    }
    Ok(GBFVLinearTransformation {
        n,
        dim,
        modulus: q.clone(),
        defining_modulus: defining_modulus.cloned(),
        transform: LinearTransformation {
            baby_galois: plan.baby_galois,
            giant_steps,
            rotations: plan.rotations,
        },
    })
}
