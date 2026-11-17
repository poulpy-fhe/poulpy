//! Precomputation of GBFV slot-matrix linear maps on the host.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, ensure};
use dashu_int::{
    IBig, UBig,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::layouts::{
    Base2K, BsgsRotations, GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey,
    LinearTransformation, LinearTransformationDiagonal, LinearTransformationGiantStep, TorusPrecision,
};
use poulpy_hal::layouts::{Backend, ScratchArena, galois_element};

use crate::{
    api::GBFVEncodingHostOps,
    eval_map::GBFVSparseMatrix,
    layouts::{
        GBFVBatchEncoder, GBFVInfos, GBFVLinearMap, GBFVLinearMapPrepared, GBFVPlaintextAlloc, GBFVPlaintextModulus,
        GBFVPlaintextOwned, SetGBFVInfos,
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
    /// `n`, or reduced to centered residues modulo `p^e` otherwise. The schedule is Magma's
    /// baby-step giant-step split of the automorphisms `+-5^j` the diagonals use (`BSGSSplit`
    /// of `BSGSDimensions`), or of the whole group when their dimensions do not cover them. See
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

        // Magma's BSGS split of the automorphisms `(-1)^i 5^j`, as coordinates `(i, j)`, and the
        // baby and giant automorphism of each diagonal, the first pair that covers it.
        let coordinates: BTreeSet<(i64, i64)> = flattened.keys().map(|&(i, j)| (i as i64, j as i64)).collect();
        let order: i64 = half as i64;
        let (babies, giants) = bsgs_split(&coordinates, order);
        let mut by_giant: BTreeMap<Coordinate, Vec<(Coordinate, Coordinate)>> = BTreeMap::new();
        let mut uncovered: BTreeSet<(i64, i64)> = coordinates.clone();
        for &baby in &babies {
            for &giant in &giants {
                let e: (i64, i64) = ((baby.0 + giant.0) % 2, (baby.1 + giant.1) % order);
                if uncovered.remove(&e) {
                    by_giant.entry(giant).or_default().push((baby, e));
                }
            }
        }
        debug_assert!(uncovered.is_empty(), "the split covers every diagonal");

        // Core's rotation `r` is the automorphism `X -> X^(sign(r) 5^|r|)`; `X -> X^-1` is
        // `-n / 2`, as `5^(n / 2) = 1` modulo `2n`.
        let rotation = |(i, j): (i64, i64)| -> i64 {
            match (i, j) {
                (0, j) => j,
                (_, 0) => -(n as i64 / 2),
                (_, j) => -j,
            }
        };
        let galois = |r: i64| -> i64 { galois_element(r, two_n).rem_euclid(two_n) };
        let mut giant_steps: Vec<LinearTransformationGiantStep<Vec<IBig>>> = Vec::with_capacity(by_giant.len());
        let mut baby_steps: BTreeSet<i64> = BTreeSet::from([0]);
        for (giant, covered) in by_giant {
            let g: i64 = rotation(giant);
            let g_inverse: i64 = galois_inverse(galois(g), n);
            let diagonals: Vec<LinearTransformationDiagonal<Vec<IBig>>> = covered
                .into_iter()
                .map(|(baby, (i, j))| {
                    // `sigma_g^-1(Flatten(c_e, sigma_e(dm))) = sigma_(g^-1 e)(Flatten(sigma_e^-1(c_e), dm))`.
                    let e: i64 = if i == 0 { five(j as usize) } else { two_n - five(j as usize) };
                    let f: &Vec<IBig> = &flattened[&(i as usize, j as usize)];
                    let b: i64 = rotation(baby);
                    baby_steps.insert(b);
                    LinearTransformationDiagonal {
                        baby: b,
                        plaintext: ring_automorphism(f, g_inverse * e % two_n),
                    }
                })
                .collect();
            giant_steps.push(LinearTransformationGiantStep { rot: g, diagonals });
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

/// The coordinate `(i, j)` of the automorphism `X -> X^((-1)^i 5^j)`.
type Coordinate = (i64, i64);

/// The baby and the giant automorphisms of a split, as coordinates.
type Split = (BTreeSet<Coordinate>, BTreeSet<Coordinate>);

/// A dimension of Magma's hypercube of automorphisms: the powers of its generator, `5^exp` or,
/// for `exp = -1`, `X -> X^-1`, of which `size` are needed, forward (`5^(k exp)`), backward
/// (`5^(-k exp)`) or both, a bad dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BsgsDimension {
    exp: i64,
    size: i64,
    forward: bool,
    backward: bool,
}

impl BsgsDimension {
    fn is_bad(&self) -> bool {
        self.forward && self.backward
    }
}

/// Magma's `BSGSDimensions`: the dimensions the automorphisms `(-1)^i 5^j` at `coordinates`
/// `(i, j)`, `j` modulo `order`, need: for every power of two `2^k < order`, whether `5^(2^k)`
/// and `5^(-2^k)` are among them, adjacent bad dimensions merged, the last two merged into a
/// good one when they fill the group, and `X -> X^-1` when it is among them.
fn bsgs_dimensions(coordinates: &BTreeSet<(i64, i64)>, order: i64) -> Vec<BsgsDimension> {
    let exps: BTreeSet<i64> = coordinates.iter().filter(|c| c.0 == 0).map(|c| c.1).collect();
    let exps_five: Vec<i64> = (0..order.max(1).ilog2()).map(|k| 1i64 << k).collect();
    let last: usize = exps_five.len().saturating_sub(1);
    let mut dims: Vec<BsgsDimension> = Vec::new();
    for (index, &exp) in exps_five.iter().enumerate() {
        let forward: bool = exps.contains(&exp);
        let backward: bool = index < last && exps.contains(&(-exp).rem_euclid(order));
        match dims.last_mut() {
            _ if !(forward || backward) => continue,
            Some(prev) if forward && backward && prev.is_bad() && prev.exp * prev.size == exp => prev.size *= 2,
            _ => dims.push(BsgsDimension {
                exp,
                size: 2,
                forward,
                backward,
            }),
        }
    }
    if let [.., second, last] = dims[..]
        && 2 * last.exp == order
        && 2 * second.exp * second.size == order
    {
        dims.pop();
        *dims.last_mut().unwrap() = BsgsDimension {
            exp: second.exp,
            size: 2 * second.size,
            forward: true,
            backward: false,
        };
    }
    if coordinates.contains(&(1, 0)) {
        dims.push(BsgsDimension {
            exp: -1,
            size: 2,
            forward: true,
            backward: false,
        });
    }
    dims
}

/// Magma's `BSGSSplit`: the baby and giant automorphisms, as coordinates, of the dimensions
/// `dims`, every one split into a baby and a giant part, cheapest first, so the babies stay at
/// the square root of the product of their costs; a bad dimension also steps back, by giants.
fn bsgs_split_dimensions(dims: &[BsgsDimension], order: i64) -> Split {
    let cost = |d: &BsgsDimension| -> i64 { if d.is_bad() { 2 * d.size } else { d.size } };
    let target: f64 = (dims.iter().map(cost).product::<i64>() as f64).sqrt();
    let mut sorted: Vec<&BsgsDimension> = dims.iter().collect();
    sorted.sort_by_key(|d| cost(d));
    let mut babies: BTreeSet<(i64, i64)> = BTreeSet::from([(0, 0)]);
    let mut giants: BTreeSet<(i64, i64)> = BTreeSet::from([(0, 0)]);
    for dim in sorted {
        let mut baby_size: i64 = dim.size;
        while baby_size > 1 && (babies.len() as i64 * baby_size) as f64 > target {
            baby_size /= 2;
        }
        let start_giant: i64 = if dim.is_bad() { -(dim.size / baby_size) } else { 0 };
        let direction: i64 = if dim.backward && !dim.forward { -1 } else { 1 };
        let step: (i64, i64) = if dim.exp == -1 { (1, 0) } else { (0, dim.exp) };
        let add = |c: &(i64, i64), power: i64| -> (i64, i64) {
            (
                (c.0 + power * step.0).rem_euclid(2),
                (c.1 + direction * power * step.1).rem_euclid(order),
            )
        };
        babies = babies
            .iter()
            .flat_map(|c| (0..baby_size).map(move |power| add(c, power)))
            .collect();
        giants = giants
            .iter()
            .flat_map(|c| (start_giant..dim.size / baby_size).map(move |power| add(c, baby_size * power)))
            .collect();
    }
    (babies, giants)
}

/// The baby and giant automorphisms, as coordinates `(i, j)` of `(-1)^i 5^j`, `j` modulo
/// `order`, of the BSGS evaluation of the automorphisms at `coordinates`: Magma's split of its
/// dimensions. Those cover the FFT-like maps Magma's split is made for; for the others, the
/// split of the whole group, one good dimension of the powers of 5 and `X -> X^-1` when needed.
fn bsgs_split(coordinates: &BTreeSet<(i64, i64)>, order: i64) -> Split {
    let covers = |(babies, giants): &Split| -> bool {
        coordinates.iter().all(|&(i, j)| {
            babies
                .iter()
                .any(|b| giants.contains(&((i - b.0).rem_euclid(2), (j - b.1).rem_euclid(order))))
        })
    };
    let split = bsgs_split_dimensions(&bsgs_dimensions(coordinates, order), order);
    if covers(&split) {
        return split;
    }
    let mut dims: Vec<BsgsDimension> = Vec::new();
    if order > 1 {
        dims.push(BsgsDimension {
            exp: 1,
            size: order,
            forward: true,
            backward: false,
        });
    }
    if coordinates.iter().any(|c| c.0 == 1) {
        dims.push(BsgsDimension {
            exp: -1,
            size: 2,
            forward: true,
            backward: false,
        });
    }
    bsgs_split_dimensions(&dims, order)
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
/// [`Self::gbfv_linear_map_prepare_host`] uploads the constants of a map once, offline, into a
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
/// The evaluation is a composition of core operations, as the polynomial evaluation is of
/// GBFV ones, so it has no extension point of its own. Its baby-step cache comes from the arena.
///
/// # Errors
///
/// The preparation refuses a `base2k` of zero and an arena below its query. The evaluation
/// refuses, before writing, a ciphertext without a plaintext modulus, a destination of another
/// degree, `base2k` or rank, a map of another `base2k` or degree, an automorphism of the map that does not fix the plaintext modulus (see
/// [`GBFVAutomorphismOps`](crate::api::GBFVAutomorphismOps)), a key store without the key of
/// one of its automorphisms (the baby rotations covering the ciphertext, the others covering the
/// destination) or with a key of another `base2k` or rank, and an arena below its query.
pub trait GBFVLinearMapOps<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_linear_map_prepare_host`] for `map` at `base2k`.
    fn gbfv_linear_map_prepare_host_tmp_bytes(&self, map: &GBFVLinearMap, base2k: Base2K) -> usize;

    /// Prepares `map` for its evaluation at the ciphertexts of `base2k`: every constant stored as
    /// `c 2^-k_c`, `k_c` the smallest multiple of `base2k` above the bit length of the widest
    /// constant plus its sign, and prepared on the backend, offline.
    fn gbfv_linear_map_prepare_host(
        &self,
        map: &GBFVLinearMap,
        base2k: Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVLinearMapPrepared<BE>>;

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
