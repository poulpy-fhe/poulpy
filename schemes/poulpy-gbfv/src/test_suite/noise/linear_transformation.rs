//! Linear transformations: their precomputation against the matrix, their evaluation on ciphertexts and their refusals.

use std::collections::{BTreeSet, HashMap};

use anyhow::Result;
use dashu_int::{
    IBig, UBig,
    fast_div::ConstDivisor,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::{
    layouts::{
        Base2K, GLWEAutomorphismKeyPrepared, GLWELayout, IntPolyInfos, LWEInfos, galois_at, galois_compose, galois_from_parts,
        galois_inverse, galois_parts,
    },
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{DataView, Module};

use crate::{
    api::{GBFVLinearTransformationHostOps, GBFVLinearTransformationOps, GBFVLinearTransformationPreparedFactory},
    bootstrapping::eval_map::{GBFVEvalMapRoots, group_factors},
    encoding::GBFVSparseMatrix,
    layouts::{
        GBFVBatchEncoder, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVLinearTransformation,
        GBFVLinearTransformationPrepared, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextOwned,
    },
    numerics::reduce,
    oep::{GBFVEncodingImpl, GBFVEncryptionImpl, GBFVLinearTransformationImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts, TestModuli,
        encoding::{EncodingTestOps, binomial_modulus},
        encryption::{
            CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, RANK_RADIX,
            assert_decrypts_to, assert_decrypts_to_at, decrypt,
        },
        linear_transformation::{LT_CT_K, LinearTransformationTestOps},
    },
};

/// The BFV-domain encoder of the linear transformation tests: `t = p`, Hensel exponent 2, degree 512.
fn lt_encoder<BE: GBFVEncodingImpl>(module: &Module<BE>) -> GBFVBatchEncoder<BE> {
    module.lt_encoder(2)
}

/// `map` precomputed at degree 512, in an arena of exactly its query.
fn precompute_linear_transformation<BE>(
    module: &Module<BE>,
    encoder: &GBFVBatchEncoder<BE>,
    matrix: &GBFVSparseMatrix,
    folding: Option<&[IBig]>,
    defining_modulus: Option<&GBFVPlaintextModulus>,
) -> Result<GBFVLinearTransformation>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearTransformationHostOps<BE>,
{
    module.precompute_linear_transformation_at(encoder, matrix, 512, folding, defining_modulus)
}

/// The Galois element at degree `n` of the step `p`, held as core holds it: `(-1)^c (5^j mod 2n)`.
fn step_galois(p: i64, n: usize) -> i64 {
    galois_at(p, 2 * n as i64)
}

/// The evaluation of `map` at the ring element `v` of a degree `n` the map's divides, in the
/// clear, as the homomorphic evaluation computes it: `sum_g sigma_g(sum_b c(b, g) sigma_b(v))`
/// over its giant and baby rotations at degree `n`, its constants embedded, modulo `p^e`.
fn evaluate_linear_transformation_host(map: &GBFVLinearTransformation, v: &[IBig]) -> Vec<IBig> {
    let q: IBig = IBig::from(map.modulus().clone());
    evaluate_linear_transformation_unreduced(map, v)
        .iter()
        .map(|c| c % &q)
        .collect()
}

/// [`evaluate_linear_transformation_host`] before its reduction modulo `p^e`: the integer combination of
/// automorphic images the map stands for.
fn evaluate_linear_transformation_unreduced(map: &GBFVLinearTransformation, v: &[IBig]) -> Vec<IBig> {
    let n: usize = v.len();
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for gs in &map.transform().giant_steps {
        let mut inner: Vec<IBig> = vec![IBig::ZERO; n];
        for d in &gs.diagonals {
            let rotated: Vec<IBig> = Host::ring_automorphism(v, step_galois(d.baby_galois, n));
            inner = Host::sum(&inner, &Host::negacyclic_product(&Host::embedded(&d.plaintext, n), &rotated));
        }
        res = Host::sum(&res, &Host::ring_automorphism(&inner, step_galois(gs.galois, n)));
    }
    res
}

/// The coordinate `(i, j)`, `j` modulo `order`, of the step `p`, `X -> X^((-1)^i 5^j)`.
fn step_coordinate(p: i64, order: i64) -> (i64, i64) {
    let (conjugate, rotation) = galois_parts(p);
    (i64::from(conjugate), rotation % order)
}

/// Whether `map` applies an automorphism `X -> X^(-5^j)`: a step that conjugates.
fn uses_minus(map: &GBFVLinearTransformation) -> bool {
    map.transform()
        .giant_steps
        .iter()
        .flat_map(|gs| gs.diagonals.iter().map(|d| d.baby_galois).chain([gs.galois]))
        .any(|p| galois_parts(p).0)
}

/// The ring element of degree 512 whose slots, in the natural order, are `slots` repeated.
fn encode_periodic<BE>(module: &Module<BE>, encoder: &GBFVBatchEncoder<BE>, slots: &[UBig]) -> Vec<IBig>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
{
    let values: Vec<IBig> = (0..encoder.n()).map(|k| IBig::from(slots[k % slots.len()].clone())).collect();
    module
        .embed(encoder, &values, 1, CT_BASE2K)
        .unwrap()
        .into_iter()
        .map(IBig::from)
        .collect()
}

impl Host {
    /// `matrix v`, the values of `v` taken modulo the modulus of `matrix`.
    fn matrix_apply(matrix: &GBFVSparseMatrix, v: &[UBig]) -> Vec<UBig> {
        let q: &UBig = matrix.modulus();
        let mut res: Vec<UBig> = vec![UBig::ZERO; matrix.dim()];
        for (row, col, value) in matrix.entries() {
            res[row] = (&res[row] + value * &v[col]) % q;
        }
        res
    }
}

/// A precomputed linear transformation evaluates its matrix: for random sparse matrices of 16 and 32
/// slots, with diagonals of both signs `+-5^j`, over `p^e` of 34, 49 and 186 bits, the slots of
/// the evaluation at a random vector, extended periodically to the slots of the encoder's
/// degree, are the product of the matrix by the vector; with a folding constant, multiplied
/// slot by slot by its slots.
pub fn test_gbfv_linear_transformation_encode_host<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearTransformationHostOps<BE>,
{
    for encoder in [lt_encoder(module), module.lt_encoder(3), module.wide_encoder()] {
        let q: UBig = encoder.modulus().clone();
        let n: usize = encoder.n();
        for (index, dim) in [16usize, 32].into_iter().enumerate() {
            let context: String = format!("{} bits, dim={dim}", q.bit_len());
            let matrix: GBFVSparseMatrix = Host::random_sparse_matrix(dim, 3, &q, 1000 + 10 * index as u64);
            let v: Vec<UBig> = Host::reduced(&Host::pseudo_random(dim, 2000 + index as u64, q.bit_len()), &q);
            let x: Vec<IBig> = encode_periodic(module, &encoder, &v);
            let mv: Vec<UBig> = Host::matrix_apply(&matrix, &v);
            let folding: Vec<IBig> = Host::pseudo_random(64, 3000 + index as u64, 8);
            let folding_slots: Vec<UBig> = module.retrieve(&encoder, &Host::embedded(&folding, n), 1).unwrap();
            for (fold, form) in [(None, "without folding"), (Some(folding.as_slice()), "with folding")] {
                let map: GBFVLinearTransformation = module
                    .precompute_linear_transformation_at(&encoder, &matrix, n, fold, None)
                    .unwrap();
                assert!(uses_minus(&map), "{context}: the matrix has diagonals of -5^j");
                let got: Vec<UBig> = module
                    .retrieve(&encoder, &evaluate_linear_transformation_host(&map, &x), 1)
                    .unwrap();
                let want: Vec<UBig> = (0..n)
                    .map(|k| match fold {
                        None => mv[k % dim].clone(),
                        Some(_) => &mv[k % dim] * &folding_slots[k] % &q,
                    })
                    .collect();
                assert_eq!(got, want, "{context}, {form}: not M v");
            }
        }
    }
}

/// The linear transformations of the SlotToCoeff and CoeffToSlot factors compute the two maps, for BFV
/// (`nb_slots = dim`) and GBFV (`nb_slots < dim`, with and without the cyclic shift), each
/// factor its own map and all factors in one. SlotToCoeff of a vector `v` on the slots `sp k`,
/// `sp = dim / nb_slots`, is a ring element of the subring of degree `dim` whose coefficient at
/// `sp j(k)` is `v_(sp k) / sp`, `j` `slot_to_coeff_position`: bit reversal, then for GBFV
/// the cyclic shift. These are all the coefficients of the subring of degree `nb_slots`; the
/// others are unspecified: the bootstrapping projects onto that subring with the scaled trace
/// after ModRaise and compensates the factor `1 / sp` with a post-multiplier folded into the
/// polynomial evaluation. CoeffToSlot of a ring element of the subring of degree `nb_slots`
/// has the coefficient at `sp j(k)` in slot `sp k` and zero in the other slots.
pub fn test_gbfv_linear_transformation_encode_host_slot_to_coeff<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearTransformationHostOps<BE>,
{
    let encoder: GBFVBatchEncoder<BE> = lt_encoder(module);
    let q: UBig = encoder.modulus().clone();
    let roots: GBFVEvalMapRoots = GBFVEvalMapRoots::from_encoder(&encoder);
    for (index, (dim, nb)) in [(16usize, 16usize), (16, 4), (16, 8), (32, 8), (32, 32)]
        .into_iter()
        .enumerate()
    {
        let sp: usize = dim / nb;
        let stride: usize = 512 / dim;
        let sp_inv: UBig = {
            let ring = ConstDivisor::new(q.clone());
            ring.reduce(UBig::from(sp)).inv().unwrap().residue()
        };
        for stc in [true, false] {
            let factors: Vec<GBFVSparseMatrix> = roots.gbfv_factors(dim, nb, stc).unwrap();
            for decomposition in [vec![1; factors.len()], vec![factors.len()]] {
                let maps: Vec<GBFVLinearTransformation> = group_factors(&factors, &decomposition)
                    .unwrap()
                    .iter()
                    .map(|matrix| precompute_linear_transformation(module, &encoder, matrix, None, None).unwrap())
                    .collect();
                let context: String = format!("dim={dim}, nb_slots={nb}, stages={decomposition:?}");
                if stc {
                    let mut v: Vec<UBig> = vec![UBig::ZERO; dim];
                    for (k, value) in Host::reduced(&Host::pseudo_random(nb, 4000 + index as u64, 40), &q)
                        .into_iter()
                        .enumerate()
                    {
                        v[sp * k] = value;
                    }
                    let a: Vec<IBig> = maps.iter().fold(encode_periodic(module, &encoder, &v), |x, map| {
                        evaluate_linear_transformation_host(map, &x)
                    });
                    for k in 0..nb {
                        let position: usize = stride * sp * Host::slot_to_coeff_position(k, dim, nb);
                        assert_eq!(
                            reduce(&a[position], &q),
                            &v[sp * k] * &sp_inv % &q,
                            "SlotToCoeff, {context}: slot {k}"
                        );
                    }
                } else {
                    let coeffs: Vec<UBig> = Host::reduced(&Host::pseudo_random(nb, 5000 + index as u64, 40), &q);
                    let mut a: Vec<IBig> = vec![IBig::ZERO; 512];
                    for (i, c) in coeffs.iter().enumerate() {
                        a[stride * sp * i] = IBig::from(c.clone());
                    }
                    let x: Vec<IBig> = maps
                        .iter()
                        .fold(a.clone(), |x, map| evaluate_linear_transformation_host(map, &x));
                    let got: Vec<UBig> = module.retrieve(&encoder, &x, 1).unwrap();
                    for (s, value) in got.iter().enumerate() {
                        let k: usize = s % dim;
                        let want: UBig = if k.is_multiple_of(sp) {
                            coeffs[Host::slot_to_coeff_position(k / sp, dim, nb)].clone()
                        } else {
                            UBig::ZERO
                        };
                        assert_eq!(*value, want, "CoeffToSlot, {context}: slot {s}");
                    }
                }
            }
        }
    }
}

/// The constants are flattened modulo the defining modulus: with the integer modulus `p`, they
/// differ from the centered residues modulo `p^2` by multiples of `p` and lie in
/// `[-p / 2, p / 2]`; with the polynomial `X^32 - 2`, each constant of the diagonal `e`, baby
/// `b` and giant `g`, brought back by `sigma_(g^-1 e)^-1`, is its own flattened representative.
pub fn test_gbfv_linear_transformation_encode_host_defining_modulus<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearTransformationHostOps<BE>,
{
    let encoder: GBFVBatchEncoder<BE> = lt_encoder(module);
    let q: UBig = encoder.modulus().clone();
    let matrix: GBFVSparseMatrix = Host::random_sparse_matrix(16, 3, &q, 6000);
    let plain: GBFVLinearTransformation = precompute_linear_transformation(module, &encoder, &matrix, None, None).unwrap();
    let p_mod: GBFVPlaintextModulus = TestModuli::integer(encoder.characteristic());
    let by_p: GBFVLinearTransformation = precompute_linear_transformation(module, &encoder, &matrix, None, Some(&p_mod)).unwrap();
    let t: GBFVPlaintextModulus = binomial_modulus();
    let by_t: GBFVLinearTransformation = precompute_linear_transformation(module, &encoder, &matrix, None, Some(&t)).unwrap();
    let p: IBig = IBig::from(encoder.characteristic().clone());
    let (a, b, c) = (plain.transform(), by_p.transform(), by_t.transform());
    assert_eq!(a.baby_galois, b.baby_galois, "one schedule");
    assert_eq!(a.baby_galois, c.baby_galois, "one schedule");
    let order: i64 = 8;
    for ((ga, gb), gc) in a.giant_steps.iter().zip(&b.giant_steps).zip(&c.giant_steps) {
        assert_eq!((ga.galois, gb.galois), (gc.galois, gc.galois));
        for ((da, db), dc) in ga.diagonals.iter().zip(&gb.diagonals).zip(&gc.diagonals) {
            assert_eq!((da.baby_galois, db.baby_galois), (dc.baby_galois, dc.baby_galois));
            for (x, y) in da.plaintext.iter().zip(&db.plaintext) {
                assert!((x - y) % &p == IBig::ZERO, "the flattening modulo p moves by multiples of p");
                assert!((y.unsigned_abs() << 1) <= *encoder.characteristic(), "flattened modulo p");
            }
            // The constant is `sigma_(g^-1 e)` of the flattened `sigma_e^-1(c_e)`, `e = g b`
            // up to the powers `5^order`.
            let (cb, cg) = (step_coordinate(dc.baby_galois, order), step_coordinate(gc.galois, order));
            let e: i64 = step_galois(galois_from_parts((cb.0 + cg.0) % 2 == 1, (cb.1 + cg.1) % order), 512);
            let shift: i64 = galois_at(galois_compose(galois_inverse(e), step_galois(gc.galois, 512)), 1024);
            let back: Vec<IBig> = Host::ring_automorphism(&dc.plaintext, shift);
            assert_eq!(t.flatten(&back).unwrap(), back, "flattened modulo X^32 - 2");
        }
    }
}

/// Precomputing a linear transformation refuses a matrix over another modulus, of a size that is not a
/// power of two at least 2 or above the ring degree, or zero; a ring degree that is not a power
/// of two at most the encoder's; a folding constant of a degree not dividing the ring degree; a
/// defining modulus outside the ring; and an arena below its query.
pub fn test_gbfv_linear_transformation_encode_host_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearTransformationHostOps<BE>,
{
    let encoder: GBFVBatchEncoder<BE> = lt_encoder(module);
    let q: UBig = encoder.modulus().clone();
    let matrix: GBFVSparseMatrix = Host::random_sparse_matrix(16, 2, &q, 7000);
    let refused = |matrix: &GBFVSparseMatrix,
                   n: usize,
                   folding: Option<&[IBig]>,
                   dm: Option<&GBFVPlaintextModulus>,
                   bytes: usize,
                   message: &str| {
        let err = with_scratch::<BE, _>(bytes, |scratch| {
            module.gbfv_linear_transformation_encode_host(matrix, n, folding, dm, &encoder, scratch)
        })
        .expect_err("refused");
        assert_eq!(err.to_string(), message);
    };
    let bytes: usize = module.gbfv_linear_transformation_encode_host_tmp_bytes(512, &encoder);
    let other: GBFVSparseMatrix = Host::random_sparse_matrix(16, 2, &(&q + UBig::from(2u8)), 7000);
    refused(
        &other,
        512,
        None,
        None,
        bytes,
        "gbfv linear transformation: the matrix is not over the encoder's p^e",
    );
    refused(
        &matrix,
        1024,
        None,
        None,
        bytes,
        "gbfv linear transformation: the ring degree must be a power of two at most the encoder's degree",
    );
    refused(
        &matrix,
        8,
        None,
        None,
        bytes,
        "gbfv linear transformation: the matrix size must be a power of two at least 2 and at most the ring degree",
    );
    refused(
        &Host::random_sparse_matrix(12, 2, &q, 7001),
        512,
        None,
        None,
        bytes,
        "gbfv linear transformation: the matrix size must be a power of two at least 2 and at most the ring degree",
    );
    refused(
        &GBFVSparseMatrix::new(16, &q).unwrap(),
        512,
        None,
        None,
        bytes,
        "gbfv linear transformation: the matrix is zero",
    );
    refused(
        &matrix,
        512,
        Some(&[IBig::ONE, IBig::ONE, IBig::ONE]),
        None,
        bytes,
        "gbfv linear transformation: the folding constant must be of a power-of-two degree dividing the ring degree",
    );
    refused(
        &matrix,
        256,
        None,
        Some(&TestModuli::wide_characteristic()),
        bytes,
        "gbfv linear transformation: the defining modulus must live in the ring of degree n",
    );
    refused(
        &matrix,
        512,
        None,
        None,
        bytes - 1,
        "gbfv linear transformation: scratch below its query",
    );
}

/// The online evaluation of a precomputed linear transformation gives the result of its evaluation in
/// the clear, leaving its input unchanged: for `t = p`, `t = p^2` and `t = p^3` (49 bits), the encoders' moduli, random sparse matrices of 16 and
/// 32 slots with diagonals of both signs, and matrices with diagonals of one sign only (no
/// automorphism `X -> X^(-5^j)`, or only those), each precomputed at the ciphertext degree and
/// at a quarter of it, acting through the embedding, with and without a folding constant, the decryption
/// of the map of an encryption is the clear evaluation of the map at the message modulo `t`,
/// for a message of periodic slots and a random one; for the periodic one, its slots are the
/// matrix product, multiplied by the slots of the folding constant. The result records `t` and
/// no noise estimate, and the map needs exactly the keys of its Galois elements. A map on 4
/// slots precomputed at the degree 4, below the backend's minimum degree, evaluates as well. Under the
/// non-constant `t = 5 + X^(N/2)`, which every automorphism `X -> X^(5^j)` fixes, a map without
/// `X -> X^(-5^j)` decrypts to its clear evaluation modulo `t` as well, and so does a map over
/// `p^3` of 186 bits, its constants flattened modulo its defining modulus `p`, under `t = p`.
pub fn test_gbfv_linear_transformation_eval<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl,
    BE: GBFVLinearTransformationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVLinearTransformationHostOps<BE> + GBFVLinearTransformationOps<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(module, 0x30);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, LT_CT_K);
    let sk = module.secret(&layout, 1);
    for e in [1usize, 2, 3] {
        let encoder: GBFVBatchEncoder<BE> = module.lt_encoder(e);
        let q: UBig = encoder.modulus().clone();
        let t: GBFVPlaintextModulus = TestModuli::integer(&q);
        let matrices: [(&str, GBFVSparseMatrix, bool); 4] = [
            ("random, dim 16", Host::random_sparse_matrix(16, 3, &q, 8000 + e as u64), true),
            ("random, dim 32", Host::random_sparse_matrix(32, 3, &q, 8100 + e as u64), true),
            (
                "+5^j only",
                Host::one_sign_sparse_matrix(16, &q, false, 8200 + e as u64),
                false,
            ),
            ("-5^j only", Host::one_sign_sparse_matrix(16, &q, true, 8300 + e as u64), true),
        ];
        let folding: Vec<IBig> = Host::pseudo_random(64, 8400 + e as u64, 8);
        let folding_slots: Vec<UBig> = module.retrieve(&encoder, &Host::embedded(&folding, 512), 1).unwrap();
        for (index, (name, matrix, minus)) in matrices.iter().enumerate() {
            let dim: usize = matrix.dim();
            let v: Vec<UBig> = Host::reduced(&Host::pseudo_random(dim, 8500 + index as u64, 40), &q);
            let periodic: Vec<IBig> = encode_periodic(module, &encoder, &v);
            let random: Vec<IBig> = Host::pseudo_random(n, 8600 + index as u64, 40);
            let mv: Vec<UBig> = Host::matrix_apply(matrix, &v);
            for (map_n, fold) in [n, n / 4]
                .into_iter()
                .flat_map(|map_n| [(map_n, None), (map_n, Some(folding.as_slice()))])
            {
                let context: String = format!("t=p^{e}, {name}, map degree {map_n}, folding={}", fold.is_some());
                let map: GBFVLinearTransformation = module
                    .precompute_linear_transformation_at(&encoder, matrix, map_n, fold, None)
                    .unwrap();
                assert_eq!(uses_minus(&map), *minus, "{context}: automorphisms X -> X^(-5^j)");
                let prepared: GBFVLinearTransformationPrepared<BE> = module.prepare_linear_transformation(&map);
                let galois: Vec<i64> = prepared.galois_elements(n.into());
                assert_eq!(galois, map.galois_elements(n.into()), "{context}: one set of Galois elements");
                let keys = module.automorphism_keys(&layout, 1, &galois);
                for (message, form) in [(&periodic, "periodic slots"), (&random, "random message")] {
                    let context: String = format!("{context}, {form}");
                    let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(message, CT_BASE2K);
                    let ptxt_mod: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&t, &layout, pt.encoded_k());
                    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                    module.encrypt(&mut ct, &pt, &ptxt_mod, &sk, &mut sources);
                    let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                    HostCiphertext::dirty::<BE>(&mut res, 0x5A);
                    let a_before: CiphertextState = CiphertextState::of::<BE>(&ct);
                    module.apply_linear_transformation(&mut res, &ct, &prepared, &keys).unwrap();
                    assert!(CiphertextState::of::<BE>(&ct) == a_before, "{context}: wrote its input");
                    assert_eq!(res.ptxt_mod_id(), Some(t.id()), "{context}: must record t");
                    assert!(res.noise().is_none(), "{context}: keeps no noise estimate");
                    let got: Vec<IBig> = decrypt(module, &res, &ptxt_mod, &sk, CT_BASE2K);
                    let want: Vec<IBig> = evaluate_linear_transformation_host(&map, message);
                    assert_decrypts_to(&t, &got, &t.flatten(&want).unwrap(), &context);
                    if std::ptr::eq(message, &periodic) {
                        let slots: Vec<UBig> = module.retrieve(&encoder, &got, 1).unwrap();
                        let expected: Vec<UBig> = (0..n)
                            .map(|k| match fold {
                                None => mv[k % dim].clone(),
                                Some(_) => &mv[k % dim] * &folding_slots[k] % &q,
                            })
                            .collect();
                        assert_eq!(slots, expected, "{context}: not M v");
                    }
                }
            }
        }
    }

    // A map on 4 slots at the degree 4, below the backend's minimum degree, acting through the
    // embedding.
    let encoder: GBFVBatchEncoder<BE> = module.lt_encoder(1);
    let q: UBig = encoder.modulus().clone();
    let t: GBFVPlaintextModulus = TestModuli::integer(&q);
    let matrix: GBFVSparseMatrix = Host::random_sparse_matrix(4, 3, &q, 8650);
    let v: Vec<UBig> = Host::reduced(&Host::pseudo_random(4, 8651, 40), &q);
    let periodic: Vec<IBig> = encode_periodic(module, &encoder, &v);
    let mv: Vec<UBig> = Host::matrix_apply(&matrix, &v);
    let map: GBFVLinearTransformation = module
        .precompute_linear_transformation_at(&encoder, &matrix, 4, None, None)
        .unwrap();
    let prepared: GBFVLinearTransformationPrepared<BE> = module.prepare_linear_transformation(&map);
    let keys = module.automorphism_keys(&layout, 1, &prepared.galois_elements(n.into()));
    let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&periodic, CT_BASE2K);
    let ptxt_mod: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&t, &layout, pt.encoded_k());
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut ct, &pt, &ptxt_mod, &sk, &mut sources);
    let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    HostCiphertext::dirty::<BE>(&mut res, 0x5A);
    module.apply_linear_transformation(&mut res, &ct, &prepared, &keys).unwrap();
    let got: Vec<IBig> = decrypt(module, &res, &ptxt_mod, &sk, CT_BASE2K);
    let want: Vec<IBig> = evaluate_linear_transformation_host(&map, &periodic);
    assert_decrypts_to(&t, &got, &t.flatten(&want).unwrap(), "map of degree 4");
    let expected: Vec<UBig> = (0..n).map(|k| mv[k % 4].clone()).collect();
    assert_eq!(
        module.retrieve(&encoder, &got, 1).unwrap(),
        expected,
        "map of degree 4: not M v"
    );

    // A non-constant `t`, in the subring of degree 2: every automorphism `X -> X^(5^j)` fixes it,
    // as `5^j = 1` modulo 4, so a map without `X -> X^(-5^j)` evaluates under it.
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[5, 1]).unwrap();
    let encoder: GBFVBatchEncoder<BE> = module.lt_encoder(1);
    let matrix: GBFVSparseMatrix = Host::one_sign_sparse_matrix(16, encoder.modulus(), false, 8700);
    let folding: Vec<IBig> = Host::pseudo_random(64, 8701, 8);
    let message: Vec<IBig> = Host::pseudo_random(n, 8702, 40);
    let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&message, CT_BASE2K);
    let ptxt_mod: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&t, &layout, pt.encoded_k());
    for map_n in [n, n / 4] {
        for fold in [None, Some(folding.as_slice())] {
            let context: String = format!("t={:?}, map degree {map_n}, folding={}", t.ptxt_mod(), fold.is_some());
            let map: GBFVLinearTransformation = module
                .precompute_linear_transformation_at(&encoder, &matrix, map_n, fold, None)
                .unwrap();
            let prepared: GBFVLinearTransformationPrepared<BE> = module.prepare_linear_transformation(&map);
            let keys = module.automorphism_keys(&layout, 1, &prepared.galois_elements(n.into()));
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            module.encrypt(&mut ct, &pt, &ptxt_mod, &sk, &mut sources);
            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            HostCiphertext::dirty::<BE>(&mut res, 0x5A);
            module.apply_linear_transformation(&mut res, &ct, &prepared, &keys).unwrap();
            assert_eq!(res.ptxt_mod_id(), Some(t.id()), "{context}: must record t");
            let got: Vec<IBig> = decrypt(module, &res, &ptxt_mod, &sk, CT_BASE2K);
            // The clear evaluation modulo `p`, which only `t = p` reduces by, is taken unreduced.
            let want: Vec<IBig> = evaluate_linear_transformation_unreduced(&map, &message);
            assert_decrypts_to(&t, &got, &t.flatten(&want).unwrap(), &context);
        }
    }

    // A map over `p^3` of 186 bits, at the encoder's degree 64 acting through the embedding, its
    // constants flattened modulo the defining modulus `p` of 62 bits, under `t = p`.
    let encoder: GBFVBatchEncoder<BE> = module.wide_encoder();
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
    let matrix: GBFVSparseMatrix = Host::random_sparse_matrix(16, 3, encoder.modulus(), 8800);
    let folding: Vec<IBig> = Host::pseudo_random(64, 8801, 8);
    let message: Vec<IBig> = Host::pseudo_random(n, 8802, 40);
    let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&message, CT_BASE2K);
    let ptxt_mod: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&t, &layout, pt.encoded_k());
    for fold in [None, Some(folding.as_slice())] {
        let context: String = format!("186 bits, t = p, folding={}", fold.is_some());
        let map: GBFVLinearTransformation = module
            .precompute_linear_transformation_at(&encoder, &matrix, encoder.n(), fold, Some(&t))
            .unwrap();
        let prepared: GBFVLinearTransformationPrepared<BE> = module.prepare_linear_transformation(&map);
        let keys = module.automorphism_keys(&layout, 1, &prepared.galois_elements(n.into()));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(&mut ct, &pt, &ptxt_mod, &sk, &mut sources);
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        HostCiphertext::dirty::<BE>(&mut res, 0x5A);
        module.apply_linear_transformation(&mut res, &ct, &prepared, &keys).unwrap();
        assert_eq!(res.ptxt_mod_id(), Some(t.id()), "{context}: must record t");
        let got: Vec<IBig> = decrypt(module, &res, &ptxt_mod, &sk, CT_BASE2K);
        let want: Vec<IBig> = evaluate_linear_transformation_unreduced(&map, &message);
        assert_decrypts_to(&t, &got, &t.flatten(&want).unwrap(), &context);
    }
}

/// The online evaluation at rank 1 and at rank 2 on 13-bit digits, on a subset of
/// [`test_gbfv_linear_transformation_eval`] to keep its time: a random sparse matrix of 16 slots
/// under `t = p^2` and a matrix without `X -> X^(-5^j)` under `t = 5 + X^(N/2)`, each precomputed
/// at the ciphertext degree with a folding constant and prepared at the ciphertext digit width,
/// decrypt to the clear evaluation of the map modulo `t`.
pub fn test_gbfv_linear_transformation_eval_rank_radix<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl,
    BE: GBFVLinearTransformationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVLinearTransformationHostOps<BE> + GBFVLinearTransformationOps<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(module, 0x31);
    let n: usize = module.n();
    let encoder: GBFVBatchEncoder<BE> = lt_encoder(module);
    let q: UBig = encoder.modulus().clone();
    let folding: Vec<IBig> = Host::pseudo_random(64, 8900, 8);
    let cases: [(GBFVPlaintextModulus, GBFVSparseMatrix, bool); 2] = [
        (TestModuli::integer(&q), Host::random_sparse_matrix(16, 3, &q, 8901), false),
        (
            GBFVPlaintextModulus::new(&[5, 1]).unwrap(),
            Host::one_sign_sparse_matrix(16, &q, false, 8902),
            true,
        ),
    ];
    let message: Vec<IBig> = Host::pseudo_random(n, 8903, 40);
    for (rank, base2k) in RANK_RADIX.into_iter().filter(|&radix| radix != (1, CT_BASE2K)) {
        let layout: GLWELayout = TestLayouts::ct_in(n, base2k, rank, LT_CT_K);
        let sk = module.secret(&layout, 1);
        let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&message, base2k);
        for (t, matrix, unreduced) in &cases {
            let context: String = format!("rank={rank}, base2k={base2k}, t={:?}", t.ptxt_mod());
            let map: GBFVLinearTransformation = module
                .precompute_linear_transformation_at(&encoder, matrix, n, Some(&folding), None)
                .unwrap();
            let prepared: GBFVLinearTransformationPrepared<BE> = module.prepare_linear_transformation_at(&map, base2k);
            let keys = module.automorphism_keys(&layout, 1, &prepared.galois_elements(n.into()));
            let ptxt_mod: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(t, &layout, pt.encoded_k());
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            module.encrypt(&mut ct, &pt, &ptxt_mod, &sk, &mut sources);
            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            HostCiphertext::dirty::<BE>(&mut res, 0x5A);
            module.apply_linear_transformation(&mut res, &ct, &prepared, &keys).unwrap();
            assert_eq!(res.ptxt_mod_id(), Some(t.id()), "{context}: must record t");
            let got: Vec<IBig> = decrypt(module, &res, &ptxt_mod, &sk, base2k);
            // The clear evaluation modulo `p`, which only `t = p` reduces by, is taken unreduced.
            let want: Vec<IBig> = if *unreduced {
                evaluate_linear_transformation_unreduced(&map, &message)
            } else {
                evaluate_linear_transformation_host(&map, &message)
            };
            assert_decrypts_to_at(t, &got, &t.flatten(&want).unwrap(), base2k, &context);
        }
    }
}

/// The online SlotToCoeff and CoeffToSlot maps, each factor its own map evaluated in turn and
/// all factors in one, give the result of the evaluation in the clear, modulo `t = p`, for
/// BFV (`nb_slots = dim`) and GBFV (`nb_slots < dim`, with and without the cyclic shift); the
/// SlotToCoeff result holds `v_(sp k) / sp` at the coefficient `sp j(k)` of the subring of
/// degree `dim`, and the CoeffToSlot result the coefficient at `sp j(k)` in slot `sp k`.
pub fn test_gbfv_linear_transformation_eval_slot_to_coeff<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl,
    BE: GBFVLinearTransformationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVLinearTransformationHostOps<BE> + GBFVLinearTransformationOps<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(module, 0x31);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, LT_CT_K);
    let sk = module.secret(&layout, 1);
    let encoder: GBFVBatchEncoder<BE> = module.lt_encoder(1);
    let q: UBig = encoder.modulus().clone();
    let t: GBFVPlaintextModulus = TestModuli::integer(&q);
    let roots: GBFVEvalMapRoots = GBFVEvalMapRoots::from_encoder(&encoder);
    let sp_inv = |sp: usize| -> UBig { ConstDivisor::new(q.clone()).reduce(UBig::from(sp)).inv().unwrap().residue() };
    for (index, (dim, nb)) in [(16usize, 16usize), (16, 4), (16, 8), (32, 8)].into_iter().enumerate() {
        let (sp, stride): (usize, usize) = (dim / nb, n / dim);
        for stc in [true, false] {
            let factors: Vec<GBFVSparseMatrix> = roots.gbfv_factors(dim, nb, stc).unwrap();
            for decomposition in [vec![1; factors.len()], vec![factors.len()]] {
                let context: String = format!(
                    "{}, dim={dim}, nb_slots={nb}, stages={decomposition:?}",
                    if stc { "SlotToCoeff" } else { "CoeffToSlot" }
                );
                let maps: Vec<GBFVLinearTransformation> = group_factors(&factors, &decomposition)
                    .unwrap()
                    .iter()
                    .map(|matrix| precompute_linear_transformation(module, &encoder, matrix, None, None).unwrap())
                    .collect();
                let prepared: Vec<GBFVLinearTransformationPrepared<BE>> =
                    maps.iter().map(|map| module.prepare_linear_transformation(map)).collect();
                let galois: Vec<i64> = prepared
                    .iter()
                    .flat_map(|map| map.galois_elements(n.into()))
                    .collect::<BTreeSet<i64>>()
                    .into_iter()
                    .collect();
                let keys = module.automorphism_keys(&layout, 1, &galois);
                let message: Vec<IBig> = if stc {
                    let mut v: Vec<UBig> = vec![UBig::ZERO; dim];
                    for (k, value) in Host::reduced(&Host::pseudo_random(nb, 9000 + index as u64, 40), &q)
                        .into_iter()
                        .enumerate()
                    {
                        v[sp * k] = value;
                    }
                    encode_periodic(module, &encoder, &v)
                } else {
                    let mut a: Vec<IBig> = vec![IBig::ZERO; n];
                    for (i, c) in Host::pseudo_random(nb, 9100 + index as u64, 40).into_iter().enumerate() {
                        a[stride * sp * i] = c;
                    }
                    a
                };
                let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&message, CT_BASE2K);
                let ptxt_mod: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&t, &layout, pt.encoded_k());
                let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                module.encrypt(&mut ct, &pt, &ptxt_mod, &sk, &mut sources);
                for map in &prepared {
                    let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                    module.apply_linear_transformation(&mut res, &ct, map, &keys).unwrap();
                    ct = res;
                }
                let got: Vec<IBig> = decrypt(module, &ct, &ptxt_mod, &sk, CT_BASE2K);
                let want: Vec<IBig> = maps
                    .iter()
                    .fold(message.clone(), |x, map| evaluate_linear_transformation_host(map, &x));
                assert_decrypts_to(&t, &got, &t.flatten(&want).unwrap(), &context);
                if stc {
                    let v: Vec<UBig> = module.retrieve(&encoder, &message, 1).unwrap();
                    for k in 0..nb {
                        assert_eq!(
                            reduce(&got[stride * sp * Host::slot_to_coeff_position(k, dim, nb)], &q),
                            &v[sp * k] * sp_inv(sp) % &q,
                            "{context}: slot {k}"
                        );
                    }
                } else {
                    let slots: Vec<UBig> = module.retrieve(&encoder, &got, 1).unwrap();
                    for (s, value) in slots.iter().enumerate() {
                        let k: usize = s % dim;
                        let expected: UBig = if k.is_multiple_of(sp) {
                            reduce(&message[stride * sp * Host::slot_to_coeff_position(k / sp, dim, nb)], &q)
                        } else {
                            UBig::ZERO
                        };
                        assert_eq!(*value, expected, "{context}: slot {s}");
                    }
                }
            }
        }
    }
}

/// The online evaluation of a linear transformation refuses, before writing: a ciphertext without a
/// plaintext modulus, one whose plaintext modulus an automorphism of the map does not fix, a map
/// prepared for another `base2k`, a ciphertext of a degree the map's does not divide, a
/// destination of another rank, a key store without the key of any one of its Galois elements or
/// with keys of another `base2k` or rank, every check on an empty arena, and an arena below its
/// query, with keys of one layout or, at the largest query over their layouts, of two. The
/// preparation refuses, into a prepared map which then evaluates as before, a map of another
/// schedule or of another slot modulus on an empty arena and an arena below its query.
pub fn test_gbfv_linear_transformation_eval_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl,
    BE: GBFVLinearTransformationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVLinearTransformationHostOps<BE> + GBFVLinearTransformationOps<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(module, 0x32);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, LT_CT_K);
    let sk = module.secret(&layout, 1);
    let encoder: GBFVBatchEncoder<BE> = module.lt_encoder(1);
    let q: UBig = encoder.modulus().clone();
    let t: GBFVPlaintextModulus = TestModuli::integer(&q);
    let map: GBFVLinearTransformation =
        precompute_linear_transformation(module, &encoder, &Host::random_sparse_matrix(16, 3, &q, 9200), None, None).unwrap();
    let mut prepared: GBFVLinearTransformationPrepared<BE> = module.prepare_linear_transformation(&map);
    let galois: Vec<i64> = prepared.galois_elements(n.into());
    let keys = module.automorphism_keys(&layout, 1, &galois);
    let encrypted = |ptxt_mod: &GBFVPlaintextModulus, layout: &GLWELayout, sources: &mut EncryptionSources| {
        let sk = module.secret(layout, 1);
        let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(layout.n.as_usize(), 3, 20), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, layout, pt.encoded_k());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(layout);
        module.encrypt(&mut ct, &pt, &prepared, &sk, sources);
        ct
    };
    let ct: GBFVCiphertextOwned<BE> = encrypted(&t, &layout, &mut sources);
    let bytes: usize = module.gbfv_linear_transformation_eval_tmp_bytes(&layout, &layout, &prepared, &keys[&galois[0]]);
    let refused = |dst_layout: &GLWELayout,
                   a: &GBFVCiphertextOwned<BE>,
                   map: &GBFVLinearTransformationPrepared<BE>,
                   keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
                   bytes: usize,
                   message: &str| {
        let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(dst_layout);
        CiphertextState::assert_refused::<BE>(&mut dst, false, message, |dst| {
            with_scratch::<BE, _>(bytes, |scratch| {
                module.gbfv_linear_transformation_eval(dst, a, map, keys, scratch)
            })
        });
    };
    const OP: &str = "gbfv_linear_transformation_eval";

    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused(
        &layout,
        &fresh,
        &prepared,
        &keys,
        0,
        &format!("{OP}: the ciphertext records no plaintext modulus"),
    );

    // `X^32 - 2` is fixed only by the Galois elements 1 modulo 32.
    let polynomial: GBFVCiphertextOwned<BE> = encrypted(&binomial_modulus(), &layout, &mut sources);
    let g: i64 = *galois.iter().find(|&&g| g.rem_euclid(32) != 1).unwrap();
    refused(
        &layout,
        &polynomial,
        &prepared,
        &keys,
        0,
        &format!("{OP}: X -> X^{g} does not fix the plaintext modulus: the Galois element must be 1 modulo 32"),
    );

    let mut narrow_digits: GBFVLinearTransformationPrepared<BE> =
        module.gbfv_linear_transformation_prepared_alloc_from_infos(&map, Base2K(16));
    with_scratch::<BE, _>(
        module.gbfv_linear_transformation_prepare_host_tmp_bytes(&map, Base2K(16)),
        |scratch| module.gbfv_linear_transformation_prepare_host(&mut narrow_digits, &map, scratch),
    )
    .unwrap();
    refused(
        &layout,
        &ct,
        &narrow_digits,
        &keys,
        0,
        &format!("{OP}: linear transformation and ciphertext base2k differ"),
    );

    let half_layout: GLWELayout = TestLayouts::ct_at(n / 2, 1, LT_CT_K);
    let half: GBFVCiphertextOwned<BE> = encrypted(&t, &half_layout, &mut sources);
    refused(
        &half_layout,
        &half,
        &prepared,
        &keys,
        0,
        &format!("{OP}: linear transformation degree must divide the ciphertext degree"),
    );

    refused(
        &TestLayouts::ct_at(n, 2, LT_CT_K),
        &ct,
        &prepared,
        &keys,
        0,
        &format!("{OP}: ciphertext operand and destination ranks differ"),
    );

    // A key store without the key of each Galois element in turn.
    let conjugation: i64 = -1;
    assert!(galois.contains(&conjugation), "the map applies X -> X^-1");
    for &missing in &galois {
        let without: HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>> = module.automorphism_keys(
            &layout,
            1,
            &galois.iter().copied().filter(|&g| g != missing).collect::<Vec<i64>>(),
        );
        refused(
            &layout,
            &ct,
            &prepared,
            &without,
            0,
            &format!("{OP}: no automorphism key for X -> X^{missing} covering the input"),
        );
    }
    let keys16 = module.automorphism_keys(
        &GLWELayout {
            base2k: Base2K(16),
            ..layout
        },
        1,
        &galois,
    );
    refused(
        &layout,
        &ct,
        &prepared,
        &keys16,
        0,
        &format!("{OP}: automorphism key and ciphertext base2k differ"),
    );
    let keys_rank2 = module.automorphism_keys(&TestLayouts::ct_at(n, 2, LT_CT_K), 1, &galois);
    refused(
        &layout,
        &ct,
        &prepared,
        &keys_rank2,
        0,
        &format!("{OP}: automorphism key and ciphertext ranks differ"),
    );

    refused(
        &layout,
        &ct,
        &prepared,
        &keys,
        bytes - 1,
        &format!("{OP}: scratch below its query"),
    );

    // Keys of two layouts: the arena covers the query at the layout of each.
    let mut wider = module.automorphism_keys(&TestLayouts::ct_at(n, 1, LT_CT_K + 2 * CT_BASE2K), 1, &galois);
    let mut mixed = module.automorphism_keys(&layout, 1, &galois);
    mixed.insert(galois[0], wider.remove(&galois[0]).unwrap());
    let mixed_bytes: usize = module
        .gbfv_linear_transformation_eval_tmp_bytes(&layout, &layout, &prepared, &mixed[&galois[0]])
        .max(module.gbfv_linear_transformation_eval_tmp_bytes(&layout, &layout, &prepared, &mixed[&galois[1]]));
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    with_scratch::<BE, _>(mixed_bytes, |scratch| {
        module.gbfv_linear_transformation_eval(&mut dst, &ct, &prepared, &mixed, scratch)
    })
    .unwrap();
    refused(
        &layout,
        &ct,
        &prepared,
        &mixed,
        mixed_bytes - 1,
        &format!("{OP}: scratch below its query"),
    );

    // The preparation into the prepared map, which a refusal leaves as its evaluation shows.
    let evaluated = |prepared: &GBFVLinearTransformationPrepared<BE>| {
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.apply_linear_transformation(&mut res, &ct, prepared, &keys).unwrap();
        CiphertextState::of::<BE>(&res)
    };
    let want: CiphertextState = evaluated(&prepared);
    let other_map: GBFVLinearTransformation =
        precompute_linear_transformation(module, &encoder, &Host::random_sparse_matrix(8, 3, &q, 9201), None, None).unwrap();
    // The map itself, recorded under another slot modulus.
    let mut other_modulus: GBFVLinearTransformation =
        precompute_linear_transformation(module, &encoder, &Host::random_sparse_matrix(16, 3, &q, 9200), None, None).unwrap();
    other_modulus.modulus = &q * UBig::from(3u8);
    let prepare_bytes: usize = module.gbfv_linear_transformation_prepare_host_tmp_bytes(&map, Base2K(CT_BASE2K as u32));
    for (map, bytes, message) in [
        (
            &other_map,
            0,
            "gbfv_linear_transformation_prepare_host: the prepared linear transformation was allocated for another map",
        ),
        (
            &other_modulus,
            0,
            "gbfv_linear_transformation_prepare_host: the prepared linear transformation was allocated for another map",
        ),
        (
            &map,
            prepare_bytes - 1,
            "gbfv_linear_transformation_prepare_host: scratch below its query",
        ),
    ] {
        let err = with_scratch::<BE, _>(bytes, |scratch| {
            module.gbfv_linear_transformation_prepare_host(&mut prepared, map, scratch)
        })
        .expect_err(message);
        assert_eq!(err.to_string(), message);
    }
    assert!(evaluated(&prepared) == want, "a refused preparation wrote the prepared map");
    let _ = sk;
}

/// The bytes
/// [`GBFVLinearTransformationPreparedFactory::gbfv_linear_transformation_prepared_bytes_of_from_infos`]
/// reports are those the allocation holds, for maps at the degree of the encoder, at a quarter
/// of it and at the degree 4, below the backend's minimum degree, prepared for two digit widths.
pub fn test_gbfv_linear_transformation_prepared_bytes_of_from_infos<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVLinearTransformationImpl,
    Module<BE>: GBFVLinearTransformationHostOps<BE> + GBFVLinearTransformationOps<BE>,
{
    let encoder: GBFVBatchEncoder<BE> = module.lt_encoder(1);
    let q: UBig = encoder.modulus().clone();
    for (index, (dim, map_n)) in [(16usize, 512usize), (16, 128), (4, 4)].into_iter().enumerate() {
        let map: GBFVLinearTransformation = module
            .precompute_linear_transformation_at(
                &encoder,
                &Host::random_sparse_matrix(dim, 3, &q, 9300 + index as u64),
                map_n,
                None,
                None,
            )
            .unwrap();
        for base2k in [Base2K(CT_BASE2K as u32), Base2K(50)] {
            let prepared: GBFVLinearTransformationPrepared<BE> =
                module.gbfv_linear_transformation_prepared_alloc_from_infos(&map, base2k);
            let allocated: usize = prepared
                .transform()
                .giant_steps
                .iter()
                .flat_map(|gs| gs.diagonals.iter())
                .map(|d| BE::len_bytes(d.plaintext.cnv().data()))
                .sum();
            assert_eq!(
                module.gbfv_linear_transformation_prepared_bytes_of_from_infos(&map, base2k),
                allocated,
                "map degree {map_n}, base2k {}",
                base2k.as_usize()
            );
        }
    }
}
