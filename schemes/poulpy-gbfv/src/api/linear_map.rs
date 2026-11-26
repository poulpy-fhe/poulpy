//! Precomputation of GBFV slot-matrix linear maps on the host.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, anyhow, ensure};
use dashu_int::{
    IBig, UBig,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::layouts::{
    Base2K, BsgsRotations, GGLWEInfos, GLWEInfos, GLWEPlaintextLayout, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey,
    GetTensorKey, HypercubeCoordinate, HypercubeSchedule, LWEInfos, LinearTransformation, LinearTransformationDiagonal,
    LinearTransformationGiantStep, TorusPrecision, hypercube_bsgs_schedule, hypercube_rotation,
};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Backend, PrepareHint, ScratchArena, galois_element},
};

use crate::{
    api::GBFVEncodingHostOps,
    eval_map::GBFVSparseMatrix,
    layouts::{
        GBFVBatchEncoder, GBFVInfos, GBFVLinearMap, GBFVLinearMapPrepared, GBFVPlaintextAlloc, GBFVPlaintextModulus,
        GBFVPlaintextOwned, SetGBFVInfos,
        coeffs::{download_coeffs, upload_coeffs},
        linear_map_prepared::constant_layout,
        validation::check_scratch,
    },
    oep::{GBFVEncodingImpl, GBFVLinearMapImpl},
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
    /// order, for its evaluation in the ring of degree `n`, `dim <= n <= ` the encoder's degree,
    /// and through the embedding `X -> X^(N / n)` at the ciphertexts of any degree `N` it divides:
    /// its generalized diagonals, each extended periodically to the `n` slots of degree `n`,
    /// multiplied slot by slot by the slots of `folding` when given (a ring element of a degree
    /// dividing `n`, which then multiplies the output of the map), encoded by the batch encoder,
    /// and flattened modulo `defining_modulus` when given, a ring element of a degree at most
    /// `n`, or reduced to centered residues modulo `p^e` otherwise. The schedule is Magma's
    /// baby-step giant-step split of the automorphisms `+-5^j` the diagonals use, core's
    /// [`hypercube_bsgs_schedule`]. See [`GBFVLinearMap`].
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
                    self.gbfv_plaintext_alloc(n.into(), base2k, stage_k(bits.max(width.as_usize())));
                upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt), &values);
                let mut slots: Vec<UBig> = vec![UBig::ZERO; n];
                self.gbfv_retrieve_slots_host(encoder, &mut slots, &pt, 1, scratch)
                    .map_err(|e| anyhow!("{OP}: {e}"))?;
                Some(slots)
            }
        };

        let mut pt: GBFVPlaintextOwned<BE> = self.gbfv_plaintext_alloc(n.into(), base2k, width);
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
                self.gbfv_embed_in_slots_host(encoder, &mut pt, &slots, 1, scratch)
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
        Ok(GBFVLinearMap {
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
        None => u.iter().map(|x| centered(x, q)).collect(),
    };
    Ok(ring_automorphism(&flat, galois_inverse(g, n) * e % two_n))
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

/// Homomorphic evaluation of precomputed [`GBFVLinearMap`]s.
///
/// [`GBFVLinearMapPreparedFactory::gbfv_linear_map_prepare_host`] uploads the constants of a map once, offline, into a
/// [`GBFVLinearMapPrepared`] for the ciphertexts of one `base2k`: each an integer polynomial,
/// stored as `c 2^-k_c` at one width `k_c` that holds them all and prepared as a right operand
/// of core's BSGS evaluation. [`Self::gbfv_linear_map_apply_into`] then evaluates it at a
/// ciphertext `a` of its degree `N` with core's evaluator: the baby automorphisms `sigma_b(a)`
/// are prepared once, `c sigma_b(a)` is summed per giant step at the offset `k_c`, which
/// multiplies by each `c` exactly, and each sum is mapped by its giant automorphism `sigma_g`. So
///
/// `dst = sum_g sigma_g(sum_b c_(b, g) sigma_b(a))`,
///
/// with the integer constants `c` of the map and the automorphisms `+-5^j` and `X -> X^-1` of
/// its schedule, Magma's. As in [`GBFVMulOps::gbfv_mul_pt_into`](crate::api::GBFVMulOps), an integer
/// multiplier needs no scaling, so `dst` decrypts to that integer combination of the
/// automorphic images of the message, modulo the plaintext modulus `t` of `a`, which it
/// records; each automorphism must fix `t`, so `t` is an integer in practice, the BFV domain the
/// bootstrapping evaluates its maps in. With `t` the modulus `p^e` of the map, or the defining
/// modulus its constants were flattened by, that is the matrix applied to the slots, extended
/// periodically to the `N` slots of degree `N`. The noise grows with the constants, hence their
/// flattening.
///
/// The evaluation, like the preparation, goes through the extension point
/// [`GBFVLinearMapImpl`](crate::oep::GBFVLinearMapImpl), whose reference, composed of core
/// operations, is selected with
/// [`impl_gbfv_linear_map_reference_full!`](crate::impl_gbfv_linear_map_reference_full). The
/// baby-step cache comes from the arena.
///
/// # Errors
///
/// The evaluation refuses, before writing, a ciphertext without a plaintext modulus, a destination of another
/// degree, `base2k` or rank, a map of another `base2k` or of a degree that does not divide the
/// ciphertext degree or lies below the backend's minimum degree, an automorphism of the map that does not fix the plaintext modulus (see
/// [`GBFVAutomorphismOps`](crate::api::GBFVAutomorphismOps)), a key store without the key of
/// one of its automorphisms (the baby rotations covering the ciphertext, the others covering the
/// destination) or with a key of another `base2k` or rank, and an arena below its query.
pub trait GBFVLinearMapOps<BE: GBFVLinearMapImpl> {
    /// Scratch of [`Self::gbfv_linear_map_apply_into`] for a destination of the layout of
    /// `res_infos`, a ciphertext of the layout of `a_infos`, the prepared `map` and automorphism
    /// keys of the layout of `key_infos`, the widest the evaluation switches with.
    fn gbfv_linear_map_apply_tmp_bytes<R, A, K>(
        &self,
        res_infos: &R,
        a_infos: &A,
        map: &GBFVLinearMapPrepared<BE>,
        key_infos: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Computes `dst = M(a)`, `M` the prepared `map`, with the automorphism keys of `keys`.
    fn gbfv_linear_map_apply_into<D, A, H>(
        &self,
        dst: &mut D,
        a: &A,
        map: &GBFVLinearMapPrepared<BE>,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetAutomorphismKey<BE> + GetTensorKey<BE>;
}

/// Allocates and prepares [`GBFVLinearMapPrepared`] on a module. The preparation goes through
/// the extension point [`GBFVLinearMapImpl`].
pub trait GBFVLinearMapPreparedFactory<BE: Backend>
where
    Self: Sized + CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    /// The prepared map of `map` for the ciphertexts of `base2k`, on the schedule of `map`, every
    /// constant at one width `k_c`, the smallest multiple of `base2k` above the bit length of the
    /// widest constant plus its sign. Its constants are unspecified until
    /// [`Self::gbfv_linear_map_prepare_host`] fills them.
    ///
    /// # Panics
    ///
    /// When `base2k` is zero.
    fn gbfv_linear_map_prepared_alloc_from_infos(&self, map: &GBFVLinearMap, base2k: Base2K) -> GBFVLinearMapPrepared<BE> {
        GBFVLinearMapPrepared::alloc_from_infos(self, map, base2k)
    }

    /// Bytes of the prepared map [`Self::gbfv_linear_map_prepared_alloc_from_infos`] allocates.
    ///
    /// # Panics
    ///
    /// When `base2k` is zero.
    fn gbfv_linear_map_prepared_bytes_of_from_infos(&self, map: &GBFVLinearMap, base2k: Base2K) -> usize {
        assert!(base2k.as_usize() > 0, "gbfv linear map: base2k must be positive");
        let layout: GLWEPlaintextLayout = constant_layout(map, base2k);
        let diagonals: usize = map.transform().index().index.iter().map(Vec::len).sum();
        diagonals
            .checked_mul(self.cnv_pvec_right_bytes_of(map.n(), 1, layout.size(), PrepareHint::Reuse))
            .expect("gbfv linear map: byte size overflows usize")
    }

    /// Scratch of [`Self::gbfv_linear_map_prepare_host`] for `map` at `base2k`.
    fn gbfv_linear_map_prepare_host_tmp_bytes(&self, map: &GBFVLinearMap, base2k: Base2K) -> usize;

    /// Prepares `map` into `res`, allocated for it: every constant stored as `c 2^-k_c` and
    /// prepared on the backend, offline.
    ///
    /// # Errors
    ///
    /// Before writing, when `res` was allocated for another map or `scratch` is below
    /// [`Self::gbfv_linear_map_prepare_host_tmp_bytes`].
    fn gbfv_linear_map_prepare_host(
        &self,
        res: &mut GBFVLinearMapPrepared<BE>,
        map: &GBFVLinearMap,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;
}
