//! The encoding of a slot matrix into a linear transformation, on the host: its generalized diagonals, encoded
//! by the batch encoder and scheduled by core's hypercube strategy.

use std::collections::BTreeMap;

use anyhow::{Result, anyhow, ensure};
use dashu_int::{
    IBig, UBig,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::{
    LinearTransformation, LinearTransformationDiagonal, LinearTransformationGiantStep,
    layouts::{
        Base2K, GLWEToBackendMut, GLWEToBackendRef, LinearTransformationLayout, LinearTransformationPlan,
        LinearTransformationStrategy, TorusPrecision, galois_at, galois_compose, galois_from_parts, galois_inverse, galois_parts,
    },
};
use poulpy_hal::layouts::{Ring, ScratchArena, Standard};

use crate::{
    api::GBFVEncodingHostOps,
    encoding::GBFVSparseMatrix,
    layouts::{
        GBFVBatchEncoder, GBFVLinearTransformation, GBFVPlaintextAlloc, GBFVPlaintextModulus, GBFVPlaintextOwned,
        coeffs::{download_coeffs, upload_coeffs},
        validation::check_scratch,
    },
    numerics::{centered_rem, ring_automorphism},
    oep::GBFVEncodingImpl,
};

/// The digit width of the staging plaintexts of the precomputation.
const STAGE_BASE2K: usize = 17;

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
    M: GBFVEncodingHostOps<BE> + GBFVPlaintextAlloc<BE>,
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
    check_scratch(OP, module.gbfv_encoding_host_tmp_bytes(n, encoder), scratch.available())?;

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

    let base2k: Base2K = Base2K(STAGE_BASE2K as u32);
    let stage_k = |bits: usize| TorusPrecision(bits.next_multiple_of(STAGE_BASE2K) as u32);
    let width: TorusPrecision = stage_k(encoder.plaintext_min_k().as_usize());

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
                module.gbfv_plaintext_alloc(n.into(), base2k, stage_k(bits.max(width.as_usize())));
            upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt), &values);
            let mut slots: Vec<UBig> = vec![UBig::ZERO; n];
            module
                .gbfv_decode_slots_host(&mut slots, &pt, 1, encoder, scratch)
                .map_err(|e| anyhow!("{OP}: {e}"))?;
            Some(slots)
        }
    };

    let mut pt: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(n.into(), base2k, width);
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
                .gbfv_encode_slots_host(&mut pt, &slots, 1, encoder, scratch)
                .map_err(|e| anyhow!("{OP}: {e}"))?;
            let (c_e, _) = download_coeffs::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(&pt));
            diagonals_of_giant.push(LinearTransformationDiagonal {
                baby_galois: baby,
                plaintext: giant_constant(&c_e, e, giant, defining_modulus, q).map_err(|e| anyhow!("{OP}: {e}"))?,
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

/// Magma's constant of the diagonal `e` for the giant `g`, both Galois elements as core holds
/// them, `sigma_g^-1(Flatten(c_e, sigma_e(dm)))`,
/// `c_e` the encoded and folded diagonal at degree `n`, `dm` the defining modulus, or the
/// centered residue modulo `q` without one. As `sigma(Flatten(x, dm)) = Flatten(sigma(x),
/// sigma(dm))`, it is computed by flattening modulo `dm` itself:
/// `sigma_(g^-1 e)(Flatten(sigma_e^-1(c_e), dm))`.
fn giant_constant(c_e: &[IBig], e: i64, g: i64, defining_modulus: Option<&GBFVPlaintextModulus>, q: &UBig) -> Result<Vec<IBig>> {
    let n: usize = c_e.len();
    let order: i64 = Standard::CYCLOTOMIC_ORDER_FACTOR * n as i64;
    // The elements at the degree of the constants, in `[0, 2n)`.
    let (e, g): (i64, i64) = (galois_at(e, order).rem_euclid(order), galois_at(g, order).rem_euclid(order));
    let u: Vec<IBig> = ring_automorphism(c_e, galois_at(galois_inverse(e), order));
    let flat: Vec<IBig> = match defining_modulus {
        Some(dm) => dm.flatten(&u)?,
        None => {
            let modulus: IBig = IBig::from(q.clone());
            u.iter().map(|x| centered_rem(x.clone(), &modulus)).collect()
        }
    };
    Ok(ring_automorphism(
        &flat,
        galois_at(galois_compose(galois_inverse(g), e), order),
    ))
}
