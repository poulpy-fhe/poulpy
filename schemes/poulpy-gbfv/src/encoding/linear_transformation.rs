//! The encoding of a slot matrix into a linear transformation, on the host: its generalized diagonals, encoded
//! by the batch encoder and scheduled by core's hypercube baby-step giant-step split.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, anyhow, ensure};
use dashu_int::{
    IBig, UBig,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::{
    BsgsRotations, LinearTransformation, LinearTransformationDiagonal, LinearTransformationGiantStep,
    layouts::{
        Base2K, GLWEToBackendMut, GLWEToBackendRef, HypercubeCoordinate, HypercubeSchedule, TorusPrecision,
        hypercube_bsgs_schedule, hypercube_rotation,
    },
};
use poulpy_hal::layouts::{ScratchArena, galois_element};

use crate::{
    api::GBFVEncodingHostOps,
    encoding::GBFVSparseMatrix,
    layouts::{
        GBFVBatchEncoder, GBFVLinearTransformation, GBFVPlaintextAlloc, GBFVPlaintextModulus, GBFVPlaintextOwned,
        coeffs::{download_coeffs, upload_coeffs},
        validation::check_scratch,
    },
    numerics::{centered_rem, galois_inverse, ring_automorphism},
    oep::GBFVEncodingImpl,
};

/// The digit width of the staging plaintexts of the precomputation.
const STAGE_BASE2K: usize = 17;

/// The linear transformation of `matrix`, as
/// [`gbfv_linear_transformation_encode_host`](crate::api::GBFVLinearTransformationHostOps::gbfv_linear_transformation_encode_host)
/// documents it, which forwards here.
pub(crate) fn linear_transformation_from_matrix<BE, M>(
    module: &M,
    encoder: &GBFVBatchEncoder<BE>,
    matrix: &GBFVSparseMatrix,
    n: usize,
    folding: Option<&[IBig]>,
    defining_modulus: Option<&GBFVPlaintextModulus>,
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
    let mut diagonals: BTreeMap<HypercubeCoordinate, Vec<UBig>> = BTreeMap::new();
    for (r, c, value) in matrix.entries() {
        let i: usize = (c % 2 + 2 - r % 2) % 2;
        let j: usize = (c / 2 + half - r / 2) % half;
        diagonals.entry((i as i64, j as i64)).or_insert_with(|| vec![UBig::ZERO; dim])[r] = value.clone();
    }
    let schedule: HypercubeSchedule = hypercube_bsgs_schedule(&diagonals.keys().copied().collect(), half as i64);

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
                .gbfv_decode_slots_host(encoder, &mut slots, &pt, 1, scratch)
                .map_err(|e| anyhow!("{OP}: {e}"))?;
            Some(slots)
        }
    };

    let mut pt: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(n.into(), base2k, width);
    let mut giant_steps: Vec<LinearTransformationGiantStep<Vec<IBig>>> = Vec::with_capacity(schedule.len());
    let mut baby_steps: BTreeSet<i64> = BTreeSet::new();
    for (giant, covered) in &schedule {
        let mut diagonals_of_giant: Vec<LinearTransformationDiagonal<Vec<IBig>>> = Vec::with_capacity(covered.len());
        for &(baby, e) in covered {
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
                .gbfv_encode_slots_host(encoder, &mut pt, &slots, 1, scratch)
                .map_err(|e| anyhow!("{OP}: {e}"))?;
            let (c_e, _) = download_coeffs::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(&pt));
            let b: i64 = hypercube_rotation(baby);
            baby_steps.insert(b);
            diagonals_of_giant.push(LinearTransformationDiagonal {
                baby: b,
                plaintext: giant_constant(&c_e, e, *giant, defining_modulus, q).map_err(|e| anyhow!("{OP}: {e}"))?,
            });
        }
        giant_steps.push(LinearTransformationGiantStep {
            rot: hypercube_rotation(*giant),
            diagonals: diagonals_of_giant,
        });
    }
    Ok(GBFVLinearTransformation {
        n,
        dim,
        modulus: q.clone(),
        defining_modulus: defining_modulus.cloned(),
        transform: LinearTransformation {
            // Core wants the identity first.
            baby_steps: [0].into_iter().chain(baby_steps.into_iter().filter(|&b| b != 0)).collect(),
            giant_steps,
            rotations: BsgsRotations::PerRotation,
        },
    })
}

/// Magma's constant of the diagonal `e` for the giant `g`, `sigma_g^-1(Flatten(c_e, sigma_e(dm)))`,
/// `c_e` the encoded and folded diagonal at degree `n`, `dm` the defining modulus, or the
/// centered residue modulo `q` without one. As `sigma(Flatten(x, dm)) = Flatten(sigma(x),
/// sigma(dm))`, it is computed by flattening modulo `dm` itself:
/// `sigma_(g^-1 e)(Flatten(sigma_e^-1(c_e), dm))`.
fn giant_constant(
    c_e: &[IBig],
    e: HypercubeCoordinate,
    g: HypercubeCoordinate,
    defining_modulus: Option<&GBFVPlaintextModulus>,
    q: &UBig,
) -> Result<Vec<IBig>> {
    let n: usize = c_e.len();
    let two_n: i64 = 2 * n as i64;
    let galois = |c: HypercubeCoordinate| galois_element(hypercube_rotation(c), two_n).rem_euclid(two_n);
    let (e, g): (i64, i64) = (galois(e), galois(g));
    let u: Vec<IBig> = ring_automorphism(c_e, galois_inverse(e, n));
    let flat: Vec<IBig> = match defining_modulus {
        Some(dm) => dm.flatten(&u)?,
        None => {
            let modulus: IBig = IBig::from(q.clone());
            u.iter().map(|x| centered_rem(x.clone(), &modulus)).collect()
        }
    };
    Ok(ring_automorphism(&flat, galois_inverse(g, n) * e % two_n))
}
