//! Backend-generic conformance tests of the batch encoder, encryption and decryption.
//!
//! A backend registers the functional tests with
//! [`gbfv_backend_test_suite!`](crate::gbfv_backend_test_suite) and compares two backends
//! with [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite) and, for the randomized
//! encryption, [`gbfv_encryption_parity_test_suite!`](crate::gbfv_encryption_parity_test_suite).

use std::{
    collections::{BTreeSet, HashMap},
    marker::PhantomData,
    sync::Arc,
};

use anyhow::Result;
use dashu_int::{
    IBig, UBig,
    fast_div::ConstDivisor,
    ops::{BitTest, DivEuclid, RemEuclid, UnsignedAbs},
};
use poulpy_ckks::layouts::EncapsulationKeysLayout;
use poulpy_core::{
    ComponentNoise, Distribution, GLWEAutomorphismKeyEncryptSk, GLWEDecrypt, GLWEEncryptSk, GLWEMulPreparedPlainSum,
    GLWENormalize, GLWERotate, GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk, TransferInto,
    api::{
        GLWEAutomorphismKeyPreparedFactory, GLWEBytesOf, GLWEPlaintextBytesOf, GLWESecretPreparedFactory, GLWESecretSampling,
        GLWESwitchingKeyPreparedFactory, GLWETensorKeyPreparedFactory,
    },
    layouts::{
        Base2K, Degree, Dnum, GGLWEPreparedToBackendRef, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc,
        GLWEAutomorphismKeyLayout, GLWEAutomorphismKeyPrepared, GLWEInfos, GLWELayout, GLWESecret, GLWESecretAlloc,
        GLWESecretPrepared, GLWESwitchingKey, GLWESwitchingKeyAlloc, GLWESwitchingKeyLayout, GLWESwitchingKeyPrepared,
        GLWETensorKey, GLWETensorKeyAlloc, GLWETensorKeyLayout, GLWETensorKeyPrepared, GLWEToBackendMut, GLWEToBackendRef,
        IntPolyInfos, LWEInfos, Parity, Rank, TorusPrecision, hypercube_rotation,
    },
    security::{RlweParams, SecretSpec, ValidateSecurity},
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecBytesOf, VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes, VecZnxSwitchRing},
    layouts::{Backend, CopyFromHost, CopyToHost, Module, ScratchArena, ScratchOwned, VecZnx, ZnxView, ZnxViewMut},
    source::Source,
};

use crate::{
    api::{
        GBFVAddOps, GBFVAutomorphismOps, GBFVBootstrappingOps, GBFVCiphertextPreparedFactory, GBFVDecryptOps,
        GBFVEncodingHostOps, GBFVEncodingOps, GBFVEncryptOps, GBFVGridOps, GBFVInnerProductOps, GBFVKeyswitchOps,
        GBFVLinearMapHostOps, GBFVLinearMapOps, GBFVModSwitchOps, GBFVMulOps, GBFVNoiseHostOps,
        GBFVPlaintextModulusPreparedFactory, GBFVPlaintextPreparedFactory, GBFVPlaintextScaledFactory, GBFVPolynomialOps,
        GBFVPtxtModSwitchOps, GBFVScaledTraceOps,
    },
    bootstrapping_constants::{beta, beta_square, field_multiplier, ring_post_multiplier},
    eval_map::{GBFVEvalMapRoots, GBFVSparseMatrix, defining_moduli, group_factors, slot_to_coeff_position},
    layouts::{
        GBFVBatchEncoder, GBFVBootstrappingCalibration, GBFVBootstrappingKeySet, GBFVBootstrappingKeys,
        GBFVBootstrappingKeysLayout, GBFVBootstrappingKeysPrepared, GBFVBootstrappingLevels, GBFVBootstrappingModuli,
        GBFVBootstrappingModulus, GBFVBootstrappingParams, GBFVBootstrappingSecrets, GBFVBootstrappingSetup,
        GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVCalibratedLevels, GBFVCiphertextAlloc, GBFVCiphertextOwned,
        GBFVCiphertextPrepared, GBFVGrid, GBFVInfos, GBFVLinearMap, GBFVLinearMapPrepared, GBFVPlaintextAlloc,
        GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextOwned,
        GBFVPlaintextPrepared, GBFVPlaintextScaled, GBFVPolynomialPrepared, GBFVResidues, GBFVResiduesInfos,
        GBFVResiduesToBackendMut, GBFVResiduesToBackendRef, GBFVResiduesViewMut, ScratchArenaTakeGBFVResidues, SetGBFVInfos,
        coeffs::{download_coeffs, upload_coeffs},
        read_residue, reduce, write_residue,
    },
    oep::{
        GBFVAddImpl, GBFVAutomorphismImpl, GBFVBootstrappingImpl, GBFVEncodingImpl, GBFVEncryptionImpl, GBFVGridImpl,
        GBFVInnerProductImpl, GBFVKeyswitchImpl, GBFVLinearMapImpl, GBFVModSwitchImpl, GBFVMulImpl, GBFVPolynomialImpl,
        GBFVPtxtModSwitchImpl, GBFVScaledTraceImpl,
    },
    polynomial::{LutSymmetry, galois_inverse, lowest_digit_removal_polynomial, lut_polynomial},
};

/// Plaintext digit widths the tests run at.
const BASE2K: [usize; 2] = [17, 50];

/// `X^32 - 2` at degree 512, as in the Magma reference parameters, of characteristic `2^16 + 1`.
pub fn magma_modulus() -> GBFVPlaintextModulus {
    let mut coeffs: Vec<i64> = vec![0; 512];
    coeffs[0] = -2;
    coeffs[32] = 1;
    GBFVPlaintextModulus::new(&coeffs).expect("valid plaintext modulus")
}

/// `w^k mod m`.
pub fn pow_mod(w: &UBig, k: &UBig, m: &UBig) -> UBig {
    ConstDivisor::new(m.clone()).reduce(w.clone()).pow(k).residue()
}

/// The encoder of the Magma modulus with `e = 3` and `n = 512`.
fn magma_encoder<BE: GBFVEncodingImpl>(module: &Module<BE>) -> GBFVBatchEncoder<BE> {
    GBFVBatchEncoder::new(module, &magma_modulus(), 3, 9).expect("valid encoder parameters")
}

/// The encoder of `t = 29 * 2^57 + 1` with `e = 3` and `n = 64`: `p^e` has 186 bits.
fn wide_encoder<BE: GBFVEncodingImpl>(module: &Module<BE>) -> GBFVBatchEncoder<BE> {
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).expect("valid plaintext modulus");
    GBFVBatchEncoder::new(module, &t, 3, 6).expect("valid encoder parameters")
}

/// Runs with exactly `bytes` accessible poisoned scratch bytes, surrounded by guards it
/// asserts untouched, and reports whether the accessible bytes end zero.
fn scratch_run<BE: Backend, T>(bytes: usize, run: impl FnOnce(&mut ScratchArena<'_, BE>) -> T) -> (T, bool) {
    let guard: usize = BE::scratch_aligned(64);
    let mut owned: ScratchOwned<BE> = ScratchOwned::<BE> {
        data: BE::from_host_bytes(&vec![0xA5; guard + bytes + guard]),
        _phantom: PhantomData,
    };
    let result: T = {
        let (_, rest) = owned.arena().split_at(guard);
        let (mut exact, _) = rest.split_at(bytes);
        assert_eq!(exact.available(), bytes);
        run(&mut exact)
    };
    let host: Vec<u8> = BE::to_host_bytes(&owned.data);
    assert!(host[..guard].iter().all(|v| *v == 0xA5), "scratch prefix overwritten");
    assert!(
        host[guard + bytes..guard + bytes + guard].iter().all(|v| *v == 0xA5),
        "scratch suffix overwritten"
    );
    (result, host[guard..guard + bytes].iter().all(|v| *v == 0))
}

/// Runs with exactly `bytes` accessible poisoned scratch bytes, surrounded by guards.
fn with_scratch<BE: Backend, T>(bytes: usize, run: impl FnOnce(&mut ScratchArena<'_, BE>) -> T) -> T {
    scratch_run(bytes, run).0
}

/// As [`with_scratch`], for an operation handling a secret: once it succeeds, every
/// accessible byte is zero.
fn with_wiped_scratch<BE: Backend, T>(bytes: usize, run: impl FnOnce(&mut ScratchArena<'_, BE>) -> Result<T>) -> Result<T> {
    let (result, wiped): (Result<T>, bool) = scratch_run(bytes, run);
    assert!(result.is_err() || wiped, "the operation left data in its scratch");
    result
}

/// A digit width and an encoded width one bit below the minimum of `encoder`.
fn narrow_layout<BE: GBFVEncodingImpl>(encoder: &GBFVBatchEncoder<BE>) -> (usize, u32) {
    let width: u32 = encoder.plaintext_min_k().0 - 1;
    let base2k: u32 = (2..=width)
        .find(|b| width.is_multiple_of(*b))
        .expect("a width above one has a divisor");
    (base2k as usize, width)
}

/// Deterministic signed values of at least `bits + 8` bits, in whole 32-bit words above
/// that.
fn pseudo_random(len: usize, seed: u64, bits: usize) -> Vec<IBig> {
    let mut state: u64 = seed;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state >> 32
    };
    (0..len)
        .map(|_| {
            let magnitude: UBig = (0..bits.div_ceil(32) + 1).fold(UBig::ZERO, |acc, _| (acc << 32) + UBig::from(next()));
            let value: IBig = IBig::from(magnitude >> (32 - 8));
            if next() % 2 == 0 { value } else { -value }
        })
        .collect()
}

fn reduced(values: &[IBig], q: &UBig) -> Vec<UBig> {
    values.iter().map(|v| reduce(v, q)).collect()
}

fn signed(values: &[UBig]) -> Vec<IBig> {
    values.iter().map(|v| IBig::from(v.clone())).collect()
}

/// `a(X^k)` in `Z[X]/(X^n + 1)`, `k` odd.
fn automorphism(a: &[UBig], k: usize) -> Vec<IBig> {
    let n: usize = a.len();
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (i, c) in a.iter().enumerate() {
        let e: usize = i * k % (2 * n);
        if e < n {
            res[e] += IBig::from(c.clone());
        } else {
            res[e - n] -= IBig::from(c.clone());
        }
    }
    res
}

/// `k^(-1) mod m` for odd `k` and a power of two `m`.
fn inverse_mod(k: usize, m: usize) -> usize {
    (1..m).find(|x| x * k % m == 1).expect("odd k is invertible")
}

/// The exponent `e(pos)` of every slot position of degree `n`.
fn slot_exponents(n: usize) -> Vec<usize> {
    if n == 1 {
        return vec![1];
    }
    let mut exponents: Vec<usize> = Vec::with_capacity(n);
    let mut power: usize = 1;
    for _ in 0..n / 2 {
        exponents.push(power);
        exponents.push(2 * n - power);
        power = power * 5 % (2 * n);
    }
    exponents
}

/// The value of `poly`, of degree `n`, at the root of slot exponent `e`.
fn evaluate<BE: GBFVEncodingImpl>(encoder: &GBFVBatchEncoder<BE>, poly: &[UBig], e: usize) -> UBig {
    let q: &UBig = encoder.modulus();
    let root: UBig = pow_mod(encoder.root_of_unity(), &UBig::from(encoder.n() / poly.len()), q);
    let x: UBig = pow_mod(&root, &UBig::from(e), q);
    poly.iter().rev().fold(UBig::ZERO, |acc, c| (acc * &x + c) % q)
}

/// The slot values of `poly`, in position order.
fn slots_of<BE: GBFVEncodingImpl>(encoder: &GBFVBatchEncoder<BE>, poly: &[UBig]) -> Vec<UBig> {
    slot_exponents(poly.len())
        .into_iter()
        .map(|e| evaluate(encoder, poly, e))
        .collect()
}

/// The budgets a host adapter must refuse at degree `n`: one byte below its query, and one
/// byte below its own carve. On a backend with a nonzero hook query the transform's check
/// also refuses the first, so only the second pins the adapter's own check.
fn host_budgets_refused<BE: GBFVEncodingImpl>(module: &Module<BE>, encoder: &GBFVBatchEncoder<BE>, n: usize) -> [usize; 2] {
    let carve: usize = BE::scratch_aligned(GBFVResidues::<BE::OwnedBuf>::bytes_of(n, encoder.limbs()));
    [module.gbfv_encoding_host_tmp_bytes(n, encoder) - 1, carve - 1]
}

/// A plaintext of degree `n` at the width of `encoder`.
fn plaintext<BE: GBFVEncodingImpl>(
    module: &Module<BE>,
    encoder: &GBFVBatchEncoder<BE>,
    n: usize,
    base2k: usize,
) -> GBFVPlaintextOwned<BE> {
    module.gbfv_plaintext_alloc(Degree(n as u32), Base2K(base2k as u32), encoder.plaintext_min_k())
}

/// The digits of `pt`, limb by limb.
fn digits<BE: Backend<ZnxWord = i64>>(pt: &GBFVPlaintextOwned<BE>) -> Vec<Vec<i64>> {
    let host = pt.to_host_owned::<BE>();
    (0..pt.max_size()).map(|limb| host.data().at(0, limb).to_vec()).collect()
}

/// The coefficients of `pt`, as signed integers.
fn download_host_plaintext<BE: Backend<ZnxWord = i64>>(pt: &GBFVPlaintextOwned<BE>) -> Vec<IBig> {
    download_coeffs::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(pt)).0
}

/// Overwrites the coefficients of `pt`.
fn upload_host_plaintext<BE: Backend<ZnxWord = i64>>(pt: &mut GBFVPlaintextOwned<BE>, values: &[IBig]) {
    upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(pt), values);
}

/// A plaintext at `base2k` holding `values` exactly.
fn plaintext_holding<BE: Backend<ZnxWord = i64>>(module: &Module<BE>, values: &[IBig], base2k: usize) -> GBFVPlaintextOwned<BE> {
    let bits: usize = values.iter().map(|c| c.clone().unsigned_abs().bit_len()).max().unwrap_or(0);
    let mut pt: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(
        Degree(values.len() as u32),
        Base2K(base2k as u32),
        TorusPrecision(bits as u32 + 2),
    );
    upload_host_plaintext::<BE>(&mut pt, values);
    pt
}

/// Embeds `slots` into a fresh plaintext at `base2k` and returns its coefficients.
fn embed<BE>(
    module: &Module<BE>,
    encoder: &GBFVBatchEncoder<BE>,
    slots: &[IBig],
    sparsity: usize,
    base2k: usize,
) -> Result<Vec<UBig>>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
{
    let n: usize = slots.len() * sparsity;
    let mut res: GBFVPlaintextOwned<BE> = plaintext(module, encoder, n.max(1), base2k);
    with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(n.max(1), encoder), |scratch| {
        module.gbfv_embed_in_slots_host(encoder, &mut res, slots, sparsity, scratch)
    })?;
    Ok(download_host_plaintext::<BE>(&res)
        .into_iter()
        .map(|c| UBig::try_from(c).expect("an embedded coefficient is non-negative"))
        .collect())
}

/// Retrieves the slots of `poly`, through a plaintext wide enough to hold it exactly.
fn retrieve<BE>(module: &Module<BE>, encoder: &GBFVBatchEncoder<BE>, poly: &[IBig], sparsity: usize) -> Result<Vec<UBig>>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
{
    let a: GBFVPlaintextOwned<BE> = plaintext_holding(module, poly, BASE2K[0]);
    let mut res: Vec<UBig> = vec![UBig::ZERO; poly.len().checked_div(sparsity).unwrap_or(0)];
    with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(poly.len(), encoder), |scratch| {
        module.gbfv_retrieve_slots_host(encoder, &mut res, &a, sparsity, scratch)
    })?;
    Ok(res)
}

/// Runs `run` on residues holding `values`, carved from an arena that leaves exactly
/// `extra` bytes.
fn with_residues<BE, T>(
    limbs: usize,
    values: &[UBig],
    extra: usize,
    run: impl FnOnce(&mut GBFVResiduesViewMut<'_, BE>, &mut ScratchArena<'_, BE>) -> T,
) -> T
where
    BE: Backend,
{
    let n: usize = values.len();
    let bytes: usize = GBFVResidues::<BE::OwnedBuf>::bytes_of(n, limbs);
    let mut stage: Vec<u8> = vec![0; bytes];
    for (index, value) in values.iter().enumerate() {
        write_residue(&mut stage, index, limbs, value);
    }
    with_scratch::<BE, _>(BE::scratch_aligned(bytes) + extra, |arena| {
        let (mut a, mut rest) = arena.borrow().take_gbfv_residues_scratch(n, limbs);
        BE::copy_host_to_view(&mut GBFVResiduesToBackendMut::<BE>::to_backend_mut(&mut a).data, &stage);
        run(&mut a, &mut rest)
    })
}

/// The values of `a`.
fn download_host_residues<BE: Backend>(a: &GBFVResiduesViewMut<'_, BE>) -> Vec<UBig> {
    let mut stage: Vec<u8> = vec![0; GBFVResidues::<BE::OwnedBuf>::bytes_of(a.n(), a.limbs())];
    BE::copy_view_to_host(&GBFVResiduesToBackendRef::<BE>::to_backend_ref(a).data, &mut stage);
    (0..a.n()).map(|index| read_residue(&stage, index, a.limbs())).collect()
}

/// Encoding then decoding returns the slots modulo `p^e`, for every degree up to the
/// maximum and every sparsity, at 49 and 186 bits, as Magma's "SIMD batching" test.
pub fn test_gbfv_slots_round_trip<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    for encoder in [magma_encoder(module), wide_encoder(module)] {
        let q: UBig = encoder.modulus().clone();
        for log_n in 0..=encoder.log_n() {
            for log_sparsity in 0..=log_n {
                for base2k in BASE2K {
                    let slots: Vec<IBig> = pseudo_random(1 << (log_n - log_sparsity), log_n as u64, q.bit_len());
                    let poly: Vec<UBig> = embed(module, &encoder, &slots, 1 << log_sparsity, base2k).unwrap();
                    assert_eq!(poly.len(), 1 << log_n);
                    assert!(poly.iter().all(|c| *c < q));
                    let retrieved: Vec<UBig> = retrieve(module, &encoder, &signed(&poly), 1 << log_sparsity).unwrap();
                    assert_eq!(
                        retrieved,
                        reduced(&slots, &q),
                        "log_n={log_n}, log_sparsity={log_sparsity}, base2k={base2k}"
                    );
                }
            }
        }
    }
}

/// The encoding of degree 16 at sparsity 2 takes slot `k` at the root of position `2k`,
/// `w'^(5^k mod 32)`, and zero at the roots `w'^(-5^i)` of the odd positions.
pub fn test_gbfv_embedding_takes_slot_values<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = magma_encoder(module);
    let q: UBig = encoder.modulus().clone();
    let slots: Vec<IBig> = pseudo_random(8, 3, q.bit_len());
    let poly: Vec<UBig> = embed(module, &encoder, &slots, 2, BASE2K[0]).unwrap();
    let mut power: usize = 1;
    for slot in &slots {
        assert_eq!(evaluate(&encoder, &poly, power), reduce(slot, &q));
        assert_eq!(evaluate(&encoder, &poly, 32 - power), UBig::ZERO);
        power = power * 5 % 32;
    }
}

/// Magma's automorphism tests: at sparsity 1, `X -> X^(-1)` swaps the slot pairs and
/// `X -> X^(5^(-1))` rotates by one pair; at sparsity 4, `X -> X^(25^(-1))` rotates by one
/// slot.
pub fn test_gbfv_automorphisms_rotate_slots<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = magma_encoder(module);
    let q: UBig = encoder.modulus().clone();
    for log_n in 2..=9 {
        let (n, conductor): (usize, usize) = (1 << log_n, 2 << log_n);

        let slots: Vec<UBig> = reduced(&pseudo_random(n, log_n as u64, q.bit_len()), &q);
        let poly: Vec<UBig> = embed(module, &encoder, &signed(&slots), 1, BASE2K[0]).unwrap();
        let swapped: Vec<UBig> = slots.chunks(2).flat_map(|pair| [pair[1].clone(), pair[0].clone()]).collect();
        let retrieved: Vec<UBig> = retrieve(module, &encoder, &automorphism(&poly, conductor - 1), 1).unwrap();
        assert_eq!(retrieved, swapped, "log_n={log_n}: conjugation");
        let mut rotated: Vec<UBig> = slots.clone();
        rotated.rotate_right(2);
        let retrieved: Vec<UBig> = retrieve(module, &encoder, &automorphism(&poly, inverse_mod(5, conductor)), 1).unwrap();
        assert_eq!(retrieved, rotated, "log_n={log_n}: rotation by one pair");

        let sparse: Vec<UBig> = reduced(&pseudo_random(n / 4, log_n as u64 + 16, q.bit_len()), &q);
        let poly: Vec<UBig> = embed(module, &encoder, &signed(&sparse), 4, BASE2K[0]).unwrap();
        let mut rotated: Vec<UBig> = sparse.clone();
        rotated.rotate_right(1);
        let retrieved: Vec<UBig> = retrieve(module, &encoder, &automorphism(&poly, inverse_mod(25, conductor)), 4).unwrap();
        assert_eq!(retrieved, rotated, "log_n={log_n}: rotation at sparsity 4");
    }
}

/// The negacyclic product of two encodings has the pointwise product as its slots, at 186
/// bits.
pub fn test_gbfv_slots_multiply_pointwise<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = wide_encoder(module);
    let q: UBig = encoder.modulus().clone();
    let (u, v): (Vec<IBig>, Vec<IBig>) = (pseudo_random(16, 1, q.bit_len()), pseudo_random(16, 2, q.bit_len()));
    let a: Vec<UBig> = embed(module, &encoder, &u, 2, BASE2K[0]).unwrap();
    let b: Vec<UBig> = embed(module, &encoder, &v, 2, BASE2K[0]).unwrap();
    let mut product: Vec<IBig> = vec![IBig::ZERO; 32];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            let term: IBig = IBig::from(x * y);
            if i + j < 32 {
                product[i + j] += term;
            } else {
                product[i + j - 32] -= term;
            }
        }
    }
    let expected: Vec<UBig> = u.iter().zip(&v).map(|(x, y)| reduce(&(x * y), &q)).collect();
    assert_eq!(retrieve(module, &encoder, &product, 2).unwrap(), expected);
}

/// Encoding and decoding refuse a zero sparsity, a sparsity that does not divide the
/// degree, and a degree that is not a power of two at most `n`.
pub fn test_gbfv_encoding_rejects_invalid_shapes<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = magma_encoder(module);
    let one: Vec<IBig> = vec![IBig::ONE];
    assert!(embed(module, &encoder, &one, 0, BASE2K[0]).is_err());
    assert!(embed(module, &encoder, &vec![IBig::ONE; 3], 1, BASE2K[0]).is_err());
    assert!(embed(module, &encoder, &vec![IBig::ONE; 512], 2, BASE2K[0]).is_err());
    assert!(retrieve(module, &encoder, &one, 0).is_err());
    assert!(retrieve(module, &encoder, &vec![IBig::ONE; 6], 1).is_err());
    assert!(retrieve(module, &encoder, &vec![IBig::ONE; 8], 16).is_err());
    assert!(retrieve(module, &encoder, &vec![IBig::ONE; 1024], 1).is_err());

    let zero_sparsity: String = embed(module, &encoder, &one, 0, BASE2K[0]).unwrap_err().to_string();
    assert_eq!(zero_sparsity, "batch encoder: sparsity must be positive");

    // A degree far above the encoder is refused, not sized: its query would overflow.
    let mut res: GBFVPlaintextOwned<BE> = plaintext(module, &encoder, 8, BASE2K[0]);
    with_scratch::<BE, _>(0, |scratch| {
        let refused = module.gbfv_embed_in_slots_host(&encoder, &mut res, &one, 1 << 61, scratch);
        assert_eq!(
            refused.unwrap_err().to_string(),
            "batch encoder: ring degree must be a power of two at most n"
        );
        let two: Vec<IBig> = vec![IBig::ONE; 2];
        let refused = module.gbfv_embed_in_slots_host(&encoder, &mut res, &two, 1 << (usize::BITS - 1), scratch);
        assert_eq!(refused.unwrap_err().to_string(), "batch encoder: ring degree overflows usize");
    });

    // Retrieving refuses such a degree before its query too, at any budget.
    let a: GBFVPlaintextOwned<BE> = plaintext(module, &encoder, 1024, BASE2K[0]);
    let mut slots: Vec<UBig> = vec![UBig::ZERO; 1024];
    with_scratch::<BE, _>(0, |scratch| {
        let refused = module.gbfv_retrieve_slots_host(&encoder, &mut slots, &a, 1, scratch);
        assert_eq!(
            refused.unwrap_err().to_string(),
            "batch encoder: ring degree must be a power of two at most n"
        );
    });
}

/// An encoder of a degree above the module's is refused.
pub fn test_gbfv_encoder_new_rejects_degree_above_module<BE: GBFVEncodingImpl>(module: &Module<BE>) {
    let log_n: usize = module.log_n() + 1;
    assert!(GBFVBatchEncoder::new(module, &magma_modulus(), 1, log_n).is_err());
    assert!(GBFVBatchEncoder::new(module, &magma_modulus(), 1, 1000).is_err());
}

/// The bootstrapping moduli `t`, `t^2`, `p` and `p^2` share the encoder of `t`: its root is
/// that of the encoder built from `t` alone, and each modulus has the expected characteristic
/// and is supported by it. Exponents below `2`, and the parameters the encoder refuses, are
/// refused.
pub fn test_gbfv_bootstrapping_moduli<BE: GBFVEncodingImpl>(module: &Module<BE>) {
    let wide: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).expect("valid plaintext modulus");
    let dense: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-2, -1, -1, 1]).expect("valid plaintext modulus");
    for (t, e, log_n) in [(magma_modulus(), 2, 9), (magma_modulus(), 3, 9), (wide, 3, 6), (dense, 2, 3)] {
        let context: String = format!("t={:?}, e={e}, log_n={log_n}", t.ptxt_mod());
        let moduli: GBFVBootstrappingModuli<BE> = GBFVBootstrappingModuli::new(module, &t, e, log_n).unwrap();
        let alone: GBFVBatchEncoder<BE> = GBFVBatchEncoder::new(module, &t, e, log_n).unwrap();
        let encoder: &GBFVBatchEncoder<BE> = moduli.encoder();
        assert_eq!(encoder.root_of_unity(), alone.root_of_unity(), "{context}: root");
        assert_eq!(encoder.modulus(), alone.modulus(), "{context}: p^e");
        assert_eq!(encoder.log_n(), log_n, "{context}: degree");

        let p: UBig = t.characteristic().clone();
        assert_eq!(**moduli.t(), t, "{context}: t");
        assert_eq!(**moduli.t_square(), t.square().unwrap(), "{context}: t^2");
        let expected: [(&GBFVPlaintextModulus, UBig); 4] = [
            (moduli.t(), p.clone()),
            (moduli.t_square(), p.pow(2)),
            (moduli.p(), p.clone()),
            (moduli.p_square(), p.pow(2)),
        ];
        for (modulus, characteristic) in expected {
            assert_eq!(*modulus.characteristic(), characteristic, "{context}: characteristic");
            assert!(encoder.supports(modulus), "{context}: {:?} not supported", modulus.ptxt_mod());
        }
        assert_eq!(moduli.p().ptxt_mod(), &[IBig::from(p.clone())], "{context}: p");
        assert_eq!(moduli.p_square().ptxt_mod(), &[IBig::from(p.pow(2))], "{context}: p^2");
    }

    let refused = |t: &GBFVPlaintextModulus, e: usize, log_n: usize| -> String {
        GBFVBootstrappingModuli::<BE>::new(module, t, e, log_n)
            .expect_err("refused")
            .to_string()
    };
    assert_eq!(
        refused(&magma_modulus(), 1, 9),
        "bootstrapping moduli: the hensel lifting exponent must be at least 2"
    );
    // `7` is not 1 modulo 4.
    assert_eq!(
        refused(&GBFVPlaintextModulus::new(&[7]).unwrap(), 2, 1),
        "batch encoder: characteristic must be 1 modulo 2n"
    );
    // `3 - 2X - 2X^3` has characteristic 17 but norm `17^2`: not a prime of degree one.
    assert_eq!(
        refused(&GBFVPlaintextModulus::new(&[3, -2, 0, -2]).unwrap(), 2, 2),
        "batch encoder: norm of the plaintext modulus must equal its characteristic"
    );
    assert!(GBFVBootstrappingModuli::<BE>::new(module, &magma_modulus(), 2, module.log_n() + 1).is_err());
}

/// `gbfv_encode_slots` takes the slot values at the roots of `X^n + 1`, at both widths and
/// every degree, overwriting a receiver that held other content and preserving its input.
pub fn test_gbfv_encode_slots<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    for encoder in [magma_encoder(module), wide_encoder(module)] {
        let q: UBig = encoder.modulus().clone();
        assert_eq!(encoder.plaintext_min_k().as_usize(), q.bit_len() + 2);
        for log_n in 0..=encoder.log_n() {
            let n: usize = 1 << log_n;
            let values: Vec<UBig> = reduced(&pseudo_random(n, log_n as u64, q.bit_len()), &q);
            for base2k in BASE2K {
                let mut res: GBFVPlaintextOwned<BE> = plaintext(module, &encoder, n, base2k);
                upload_host_plaintext::<BE>(&mut res, &pseudo_random(n, 9, 8));
                with_residues::<BE, _>(
                    encoder.limbs(),
                    &values,
                    module.gbfv_encoding_tmp_bytes(n, &encoder),
                    |a, rest| {
                        module.gbfv_encode_slots(&encoder, &mut res, a, rest).unwrap();
                        assert_eq!(download_host_residues(a), values, "the input changed");
                    },
                );
                let half: i64 = 1 << (base2k - 1);
                assert!(
                    digits::<BE>(&res).iter().flatten().all(|d| (-half..half).contains(d)),
                    "digits not canonical: n={n}, base2k={base2k}"
                );
                let poly: Vec<UBig> = reduced(&download_host_plaintext::<BE>(&res), &q);
                for (pos, e) in slot_exponents(n).into_iter().enumerate() {
                    assert_eq!(evaluate(&encoder, &poly, e), values[pos], "n={n}, base2k={base2k}, pos={pos}");
                }
            }
        }
    }
}

/// `gbfv_encode_slots` keeps digits canonical on coefficients with a digit exactly at the
/// balance point, `2^(base2k - 1)` on some limb, which random values do not reach.
pub fn test_gbfv_encode_slots_balance_point<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    for encoder in [magma_encoder(module), wide_encoder(module)] {
        let q: UBig = encoder.modulus().clone();
        for base2k in BASE2K {
            let poly: Vec<UBig> = (0..4)
                .map(|limb| UBig::ONE << (limb * base2k + base2k - 1))
                .map(|c| if c < q { c } else { UBig::ZERO })
                .collect();
            let mut res: GBFVPlaintextOwned<BE> = plaintext(module, &encoder, poly.len(), base2k);
            with_residues::<BE, _>(
                encoder.limbs(),
                &slots_of(&encoder, &poly),
                module.gbfv_encoding_tmp_bytes(poly.len(), &encoder),
                |a, rest| module.gbfv_encode_slots(&encoder, &mut res, a, rest).unwrap(),
            );
            assert_eq!(reduced(&download_host_plaintext::<BE>(&res), &q), poly, "base2k={base2k}");
            let half: i64 = 1 << (base2k - 1);
            assert!(
                digits::<BE>(&res).iter().flatten().all(|d| (-half..half).contains(d)),
                "digits not canonical: base2k={base2k}"
            );
        }
    }
}

/// `gbfv_decode_slots` reads signed unreduced coefficients and returns the values at the
/// roots of `X^n + 1`, at both widths and every degree, overwriting a receiver that held
/// other content and preserving its input.
pub fn test_gbfv_decode_slots<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    for encoder in [magma_encoder(module), wide_encoder(module)] {
        let q: UBig = encoder.modulus().clone();
        for log_n in 0..=encoder.log_n() {
            let n: usize = 1 << log_n;
            let poly: Vec<IBig> = pseudo_random(n, log_n as u64, q.bit_len() + 8);
            for base2k in BASE2K {
                let a: GBFVPlaintextOwned<BE> = plaintext_holding(module, &poly, base2k);
                let dirty: Vec<UBig> = vec![UBig::ONE; n];
                let got: Vec<UBig> = with_residues::<BE, _>(
                    encoder.limbs(),
                    &dirty,
                    module.gbfv_encoding_tmp_bytes(n, &encoder),
                    |res, rest| {
                        module.gbfv_decode_slots(&encoder, res, &a, rest).unwrap();
                        download_host_residues(res)
                    },
                );
                assert_eq!(download_host_plaintext::<BE>(&a), poly, "the input changed");
                let canonical: Vec<UBig> = reduced(&poly, &q);
                for (pos, e) in slot_exponents(n).into_iter().enumerate() {
                    assert_eq!(
                        got[pos],
                        evaluate(&encoder, &canonical, e),
                        "n={n}, base2k={base2k}, pos={pos}"
                    );
                }
            }
        }
    }
}

/// Encoding refuses mismatched operands before writing `res`. `small` is a module below
/// the encoder's degree.
pub fn test_gbfv_encode_slots_rejects_invalid_operands<BE: GBFVEncodingImpl<ZnxWord = i64>>(
    module: &Module<BE>,
    small: &Module<BE>,
) {
    let encoder: GBFVBatchEncoder<BE> = wide_encoder(module);
    let (base2k, limbs): (usize, usize) = (BASE2K[0], encoder.limbs());
    let refuses = |module: &Module<BE>, res_n: usize, a_n: usize, a_limbs: usize, k: Option<(usize, u32)>| {
        let (res_base2k, width): (usize, u32) = k.unwrap_or((base2k, encoder.plaintext_min_k().0));
        let mut res: GBFVPlaintextOwned<BE> =
            module.gbfv_plaintext_alloc(Degree(res_n as u32), Base2K(res_base2k as u32), TorusPrecision(width));
        let before: Vec<IBig> = pseudo_random(res_n, 5, 8);
        upload_host_plaintext::<BE>(&mut res, &before);
        let values: Vec<UBig> = vec![UBig::ONE; a_n];
        let refused: bool = with_residues::<BE, _>(a_limbs, &values, 1 << 16, |a, rest| {
            module.gbfv_encode_slots(&encoder, &mut res, a, rest).is_err()
        });
        assert!(refused, "accepted res_n={res_n}, a_n={a_n}, a_limbs={a_limbs}, k={k:?}");
        assert_eq!(download_host_plaintext::<BE>(&res), before, "a refused call wrote res");
    };
    // Degrees that differ, that are not a power of two, above the encoder, above the module.
    refuses(module, 16, 8, limbs, None);
    refuses(module, 6, 6, limbs, None);
    refuses(module, 128, 128, limbs, None);
    refuses(small, 32, 32, limbs, None);
    // Residues of another width.
    refuses(module, 8, 8, limbs + 1, None);
    // A plaintext one bit narrower than the encoder's minimum.
    refuses(module, 8, 8, limbs, Some(narrow_layout(&encoder)));
}

/// Decoding refuses mismatched operands before writing `res`.
pub fn test_gbfv_decode_slots_rejects_invalid_operands<BE: GBFVEncodingImpl<ZnxWord = i64>>(
    module: &Module<BE>,
    small: &Module<BE>,
) {
    let encoder: GBFVBatchEncoder<BE> = wide_encoder(module);
    let limbs: usize = encoder.limbs();
    let refuses = |module: &Module<BE>, res_n: usize, a_n: usize, res_limbs: usize| {
        let a: GBFVPlaintextOwned<BE> = plaintext(module, &encoder, a_n, BASE2K[0]);
        let before: Vec<UBig> = vec![UBig::from(7u8); res_n];
        with_residues::<BE, _>(res_limbs, &before, 1 << 16, |res, rest| {
            assert!(
                module.gbfv_decode_slots(&encoder, res, &a, rest).is_err(),
                "accepted res_n={res_n}, a_n={a_n}, res_limbs={res_limbs}"
            );
            assert_eq!(download_host_residues(res), before, "a refused call wrote res");
        });
    };
    refuses(module, 16, 8, limbs);
    refuses(module, 6, 6, limbs);
    refuses(module, 128, 128, limbs);
    refuses(small, 32, 32, limbs);
    refuses(module, 8, 8, limbs + 1);
}

/// Embedding refuses before writing `res`: a sparsity that is zero or overflows the degree,
/// a degree the encoder does not serve, a plaintext of another degree or too narrow.
pub fn test_gbfv_embed_in_slots_host_rejects_invalid_operands<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = wide_encoder(module);
    let refuses = |slots: usize, sparsity: usize, res_n: usize, base2k: usize, width: u32| {
        let mut res: GBFVPlaintextOwned<BE> =
            module.gbfv_plaintext_alloc(Degree(res_n as u32), Base2K(base2k as u32), TorusPrecision(width));
        let before: Vec<IBig> = pseudo_random(res_n, 5, 8);
        upload_host_plaintext::<BE>(&mut res, &before);
        let slots: Vec<IBig> = vec![IBig::ONE; slots];
        let refused: bool = with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(res_n, &encoder), |scratch| {
            module
                .gbfv_embed_in_slots_host(&encoder, &mut res, &slots, sparsity, scratch)
                .is_err()
        });
        assert!(
            refused,
            "accepted sparsity={sparsity}, res_n={res_n}, base2k={base2k}, width={width}"
        );
        assert_eq!(download_host_plaintext::<BE>(&res), before, "a refused call wrote res");
    };
    let (base2k, width): (usize, u32) = (BASE2K[0], encoder.plaintext_min_k().0);
    // A zero sparsity, and one that overflows the degree.
    refuses(1, 0, 8, base2k, width);
    refuses(2, 1 << (usize::BITS - 1), 8, base2k, width);
    // Degrees that are not a power of two, or above the encoder.
    refuses(6, 1, 6, base2k, width);
    refuses(128, 1, 128, base2k, width);
    // A plaintext of another degree, and one bit narrower than the encoder's minimum.
    refuses(8, 1, 16, base2k, width);
    let (base2k, width): (usize, u32) = narrow_layout(&encoder);
    refuses(8, 1, 8, base2k, width);
}

/// Retrieving refuses before writing `res`: a degree the encoder does not serve, a sparsity
/// that is zero or does not divide the degree, a destination of the wrong length.
pub fn test_gbfv_retrieve_slots_host_rejects_invalid_operands<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = wide_encoder(module);
    let refuses = |a_n: usize, sparsity: usize, len: usize| {
        let a: GBFVPlaintextOwned<BE> = plaintext(module, &encoder, a_n, BASE2K[0]);
        let before: Vec<UBig> = vec![UBig::from(7u8); len];
        let mut res: Vec<UBig> = before.clone();
        let refused: bool = with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(a_n, &encoder), |scratch| {
            module
                .gbfv_retrieve_slots_host(&encoder, &mut res, &a, sparsity, scratch)
                .is_err()
        });
        assert!(refused, "accepted a_n={a_n}, sparsity={sparsity}, len={len}");
        assert_eq!(res, before, "a refused call wrote res");
    };
    // Degrees that are not a power of two, or above the encoder.
    refuses(6, 1, 6);
    refuses(128, 1, 128);
    // A zero sparsity, and one that does not divide the degree.
    refuses(8, 0, 8);
    refuses(8, 3, 2);
    // Destinations of the wrong length.
    refuses(8, 2, 3);
    refuses(8, 2, 5);
}

/// `gbfv_encode_slots` runs on exactly its query's bytes, and refuses one byte less before
/// writing `res`.
pub fn test_gbfv_encode_slots_scratch_budget<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = wide_encoder(module);
    let q: &UBig = encoder.modulus();
    let n: usize = 64;
    let bytes: usize = module.gbfv_encoding_tmp_bytes(n, &encoder);
    let values: Vec<UBig> = reduced(&pseudo_random(n, 1, 186), q);
    let mut pt: GBFVPlaintextOwned<BE> = plaintext(module, &encoder, n, BASE2K[0]);
    with_residues::<BE, _>(encoder.limbs(), &values, bytes, |a, rest| {
        module.gbfv_encode_slots(&encoder, &mut pt, a, rest).unwrap();
    });
    let before: Vec<IBig> = download_host_plaintext::<BE>(&pt);
    assert_eq!(slots_of(&encoder, &reduced(&before, q)), values);
    if bytes > 0 {
        let other: Vec<UBig> = reduced(&pseudo_random(n, 2, 186), q);
        with_residues::<BE, _>(encoder.limbs(), &other, bytes - 1, |a, rest| {
            assert!(module.gbfv_encode_slots(&encoder, &mut pt, a, rest).is_err());
        });
        assert_eq!(download_host_plaintext::<BE>(&pt), before, "a refused call wrote res");
    }
}

/// `gbfv_decode_slots` runs on exactly its query's bytes, and refuses one byte less before
/// writing `res`.
pub fn test_gbfv_decode_slots_scratch_budget<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = wide_encoder(module);
    let n: usize = 64;
    let bytes: usize = module.gbfv_encoding_tmp_bytes(n, &encoder);
    let poly: Vec<UBig> = reduced(&pseudo_random(n, 1, 186), encoder.modulus());
    let a: GBFVPlaintextOwned<BE> = plaintext_holding(module, &signed(&poly), BASE2K[0]);
    let dirty: Vec<UBig> = vec![UBig::ONE; n];
    with_residues::<BE, _>(encoder.limbs(), &dirty, bytes, |res, rest| {
        module.gbfv_decode_slots(&encoder, res, &a, rest).unwrap();
        assert_eq!(download_host_residues(res), slots_of(&encoder, &poly));
    });
    if bytes > 0 {
        with_residues::<BE, _>(encoder.limbs(), &dirty, bytes - 1, |res, rest| {
            assert!(module.gbfv_decode_slots(&encoder, res, &a, rest).is_err());
            assert_eq!(download_host_residues(res), dirty, "a refused call wrote res");
        });
    }
}

/// `gbfv_embed_in_slots_host` runs on exactly its query's bytes, and refuses one byte
/// below its query and one byte below its own carve, before writing `res`.
pub fn test_gbfv_embed_in_slots_host_scratch_budget<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = wide_encoder(module);
    let q: &UBig = encoder.modulus();
    let n: usize = 64;
    let slots: Vec<IBig> = pseudo_random(n, 1, 186);
    let mut pt: GBFVPlaintextOwned<BE> = plaintext(module, &encoder, n, BASE2K[0]);
    with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(n, &encoder), |scratch| {
        module
            .gbfv_embed_in_slots_host(&encoder, &mut pt, &slots, 1, scratch)
            .unwrap();
    });
    let before: Vec<IBig> = download_host_plaintext::<BE>(&pt);
    assert_eq!(slots_of(&encoder, &reduced(&before, q)), reduced(&slots, q));

    let other: Vec<IBig> = pseudo_random(n, 2, 186);
    for bytes in host_budgets_refused(module, &encoder, n) {
        let refused: bool = with_scratch::<BE, _>(bytes, |scratch| {
            module
                .gbfv_embed_in_slots_host(&encoder, &mut pt, &other, 1, scratch)
                .is_err()
        });
        assert!(refused, "accepted {bytes} bytes");
        assert_eq!(download_host_plaintext::<BE>(&pt), before, "a refused call wrote res");
    }
}

/// `gbfv_retrieve_slots_host` runs on exactly its query's bytes, and refuses one byte
/// below its query and one byte below its own carve, before writing `res`.
pub fn test_gbfv_retrieve_slots_host_scratch_budget<BE: GBFVEncodingImpl<ZnxWord = i64>>(module: &Module<BE>) {
    let encoder: GBFVBatchEncoder<BE> = wide_encoder(module);
    let n: usize = 64;
    let poly: Vec<UBig> = reduced(&pseudo_random(n, 1, 186), encoder.modulus());
    let a: GBFVPlaintextOwned<BE> = plaintext_holding(module, &signed(&poly), BASE2K[0]);
    let mut res: Vec<UBig> = vec![UBig::ZERO; n];
    with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(n, &encoder), |scratch| {
        module.gbfv_retrieve_slots_host(&encoder, &mut res, &a, 1, scratch).unwrap();
    });
    assert_eq!(res, slots_of(&encoder, &poly));

    let before: Vec<UBig> = vec![UBig::from(7u8); n];
    res.clone_from(&before);
    for bytes in host_budgets_refused(module, &encoder, n) {
        let refused: bool = with_scratch::<BE, _>(bytes, |scratch| {
            module.gbfv_retrieve_slots_host(&encoder, &mut res, &a, 1, scratch).is_err()
        });
        assert!(refused, "accepted {bytes} bytes");
        assert_eq!(res, before, "a refused call wrote res");
    }
}

/// `gbfv_encode_slots` and `gbfv_decode_slots` agree on two backends, on values, at both
/// widths and every degree.
pub fn test_gbfv_encoding_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncodingImpl<ZnxWord = i64>,
    BT: GBFVEncodingImpl<ZnxWord = i64>,
{
    let encoders: [(GBFVBatchEncoder<BR>, GBFVBatchEncoder<BT>); 2] = [
        (magma_encoder(module_ref), magma_encoder(module_test)),
        (wide_encoder(module_ref), wide_encoder(module_test)),
    ];
    for (encoder_ref, encoder_test) in encoders {
        let q: UBig = encoder_ref.modulus().clone();
        assert_eq!(*encoder_test.modulus(), q);
        let limbs: usize = encoder_ref.limbs();
        for log_n in 0..=encoder_ref.log_n() {
            let n: usize = 1 << log_n;
            let values: Vec<UBig> = reduced(&pseudo_random(n, log_n as u64, q.bit_len()), &q);
            for base2k in BASE2K {
                let mut pt_ref: GBFVPlaintextOwned<BR> = plaintext(module_ref, &encoder_ref, n, base2k);
                let mut pt_test: GBFVPlaintextOwned<BT> = plaintext(module_test, &encoder_test, n, base2k);
                with_residues::<BR, _>(
                    limbs,
                    &values,
                    module_ref.gbfv_encoding_tmp_bytes(n, &encoder_ref),
                    |a, rest| {
                        module_ref.gbfv_encode_slots(&encoder_ref, &mut pt_ref, a, rest).unwrap();
                    },
                );
                with_residues::<BT, _>(
                    limbs,
                    &values,
                    module_test.gbfv_encoding_tmp_bytes(n, &encoder_test),
                    |a, rest| {
                        module_test.gbfv_encode_slots(&encoder_test, &mut pt_test, a, rest).unwrap();
                    },
                );
                assert_eq!(
                    digits::<BR>(&pt_ref),
                    digits::<BT>(&pt_test),
                    "encode: n={n}, base2k={base2k}"
                );
                let dirty: Vec<UBig> = vec![UBig::ONE; n];
                let got_ref: Vec<UBig> = with_residues::<BR, _>(
                    limbs,
                    &dirty,
                    module_ref.gbfv_encoding_tmp_bytes(n, &encoder_ref),
                    |res, rest| {
                        module_ref.gbfv_decode_slots(&encoder_ref, res, &pt_ref, rest).unwrap();
                        download_host_residues(res)
                    },
                );
                let got_test: Vec<UBig> = with_residues::<BT, _>(
                    limbs,
                    &dirty,
                    module_test.gbfv_encoding_tmp_bytes(n, &encoder_test),
                    |res, rest| {
                        module_test.gbfv_decode_slots(&encoder_test, res, &pt_test, rest).unwrap();
                        download_host_residues(res)
                    },
                );
                assert_eq!(got_ref, got_test, "decode: n={n}, base2k={base2k}");
                assert_eq!(got_ref, values, "decode: n={n}, base2k={base2k}");
            }
        }
    }
}

/// Operations the encryption tests run: key generation, GLWE encryption and decryption, the
/// preparation of the plaintext modulus, the allocation of prepared and scaled plaintexts,
/// and tensor and automorphism key generation.
pub trait GBFVEncryptionTestModule<BE: Backend<ZnxWord = i64>>:
    GLWEEncryptSk<BE>
    + GLWEDecrypt<BE>
    + GLWEPlaintextBytesOf<BE>
    + GLWESecretSampling<BE>
    + GLWESecretPreparedFactory<BE>
    + GBFVPlaintextModulusPreparedFactory<BE>
    + GBFVPlaintextPreparedFactory<BE>
    + GBFVPlaintextScaledFactory<BE>
    + GBFVCiphertextPreparedFactory<BE>
    + GLWETensorKeyAlloc
    + GLWETensorKeyEncryptSk<BE>
    + GLWETensorKeyPreparedFactory<BE>
    + GLWEAutomorphismKeyAlloc
    + GLWEAutomorphismKeyEncryptSk<BE>
    + GLWEAutomorphismKeyPreparedFactory<BE>
    + GLWESwitchingKeyAlloc
    + GLWESwitchingKeyEncryptSk<BE>
    + GLWESwitchingKeyPreparedFactory<BE>
    + VecZnxSwitchRing<BE>
{
}

impl<BE: Backend<ZnxWord = i64>, M> GBFVEncryptionTestModule<BE> for M where
    M: GLWEEncryptSk<BE>
        + GLWEDecrypt<BE>
        + GLWEPlaintextBytesOf<BE>
        + GLWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>
        + GBFVPlaintextModulusPreparedFactory<BE>
        + GBFVPlaintextPreparedFactory<BE>
        + GBFVPlaintextScaledFactory<BE>
        + GBFVCiphertextPreparedFactory<BE>
        + GLWETensorKeyAlloc
        + GLWETensorKeyEncryptSk<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + GLWEAutomorphismKeyAlloc
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWESwitchingKeyAlloc
        + GLWESwitchingKeyEncryptSk<BE>
        + GLWESwitchingKeyPreparedFactory<BE>
        + VecZnxSwitchRing<BE>
{
}

/// Ciphertext digit width and precision of the encryption tests: 8 limbs of 17 bits.
const CT_BASE2K: usize = 17;
const CT_K: usize = 136;

/// Hamming weight of the ternary secrets of the encryption tests.
const HAMMING_WEIGHT: usize = 128;

/// `X - 2` at degree 512: `|t|_1 = 3`, but its characteristic is `2^512 + 1`, far above the
/// ciphertext precision and the precision of the precomputed inverse.
fn wide_characteristic_modulus() -> GBFVPlaintextModulus {
    let mut coeffs: Vec<i64> = vec![0; 512];
    coeffs[0] = -2;
    coeffs[1] = 1;
    GBFVPlaintextModulus::new(&coeffs).expect("valid plaintext modulus")
}

/// Plaintext moduli of the encryption tests: the Magma binomial `X^32 - 2` in degree 16, an
/// integer of 62 bits, a dense element of degree 8, `2 + 2i` whose inverse simplifies to
/// `(1 - i) / 4`, a negative integer, and `X - 2` of characteristic `2^512 + 1`.
fn encryption_moduli() -> [GBFVPlaintextModulus; 6] {
    [
        magma_modulus(),
        GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).expect("valid plaintext modulus"),
        GBFVPlaintextModulus::new(&[3, 1, -4, 1, 5, -9, 2, 6]).expect("valid plaintext modulus"),
        GBFVPlaintextModulus::new(&[2, 2]).expect("valid plaintext modulus"),
        GBFVPlaintextModulus::new(&[-7]).expect("valid plaintext modulus"),
        wide_characteristic_modulus(),
    ]
}

fn ct_layout(n: usize, rank: u32) -> GLWELayout {
    ct_layout_at(n, rank, CT_K)
}

fn ct_layout_at(n: usize, rank: u32, k: usize) -> GLWELayout {
    GLWELayout {
        n: n.into(),
        base2k: CT_BASE2K.into(),
        k: k.into(),
        rank: Rank(rank),
    }
}

/// A prepared ternary secret of the degree and rank of `layout`, sampled from `seed`: the
/// prepared half of [`secret_pair`].
fn secret<BE>(module: &Module<BE>, layout: &GLWELayout, seed: u8) -> GLWESecretPrepared<BE::OwnedBuf, BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    secret_pair(module, layout, seed).1
}

/// `t` prepared for the ciphertexts of `layout` and plaintexts at most `pt_k` bits wide.
fn prepare<BE>(
    module: &Module<BE>,
    ptxt_mod: &GBFVPlaintextModulus,
    layout: &GLWELayout,
    pt_k: TorusPrecision,
) -> GBFVPlaintextModulusPrepared<BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVPlaintextModulusPreparedFactory<BE>,
{
    let mut prepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(layout, pt_k));
    prepare_into(module, &mut prepared, ptxt_mod).expect("t lives in the ciphertext ring");
    prepared
}

/// Prepares `ptxt_mod` into `res`, in an arena of exactly its query.
fn prepare_into<BE>(
    module: &Module<BE>,
    res: &mut GBFVPlaintextModulusPrepared<BE>,
    ptxt_mod: &GBFVPlaintextModulus,
) -> Result<()>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVPlaintextModulusPreparedFactory<BE>,
{
    with_scratch::<BE, _>(module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(&*res), |scratch| {
        module.gbfv_plaintext_modulus_prepare_host(res, ptxt_mod, scratch)
    })
}

/// A plaintext at the ciphertext digit width holding `message` flattened modulo `t`, and the
/// flattened message.
fn flattened_plaintext<BE: Backend<ZnxWord = i64>>(
    module: &Module<BE>,
    ptxt_mod: &GBFVPlaintextModulus,
    message: &[IBig],
) -> (GBFVPlaintextOwned<BE>, Vec<IBig>) {
    flattened_plaintext_at(module, ptxt_mod, message, CT_BASE2K)
}

/// [`flattened_plaintext`] in digits of `base2k` bits.
fn flattened_plaintext_at<BE: Backend<ZnxWord = i64>>(
    module: &Module<BE>,
    ptxt_mod: &GBFVPlaintextModulus,
    message: &[IBig],
    base2k: usize,
) -> (GBFVPlaintextOwned<BE>, Vec<IBig>) {
    let flat: Vec<IBig> = ptxt_mod.flatten(message).unwrap();
    (plaintext_holding(module, &flat, base2k), flat)
}

/// The error and mask sources of the encryptions of one test: every encryption draws from
/// them in turn, so each samples fresh randomness.
struct EncryptionSources {
    xe: Source,
    xa: Source,
}

impl EncryptionSources {
    /// The sources of the test tagged `tag`.
    fn new(tag: u8) -> Self {
        Self {
            xe: Source::new([tag; 32]),
            xa: Source::new([!tag; 32]),
        }
    }
}

/// Encrypts `pt` into `ct` from `sources`, in an arena of exactly its query.
fn encrypt<BE>(
    module: &Module<BE>,
    ct: &mut GBFVCiphertextOwned<BE>,
    pt: &GBFVPlaintextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    sk: &GLWESecretPrepared<BE::OwnedBuf, BE>,
    sources: &mut EncryptionSources,
) -> Result<()>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let bytes: usize = module.gbfv_encrypt_sk_tmp_bytes(&*ct, pt, ptxt_mod);
    encrypt_from(module, bytes, ct, pt, ptxt_mod, sk, &mut sources.xe, &mut sources.xa)
}

/// Encrypts `pt` into `ct` from the sources `source_xe` and `source_xa`, in an arena of
/// `bytes`, and checks what every encryption leaves: a canonical ciphertext in balanced
/// digits, a noise estimate and the recorded `t`.
#[allow(clippy::too_many_arguments)]
fn encrypt_from<BE>(
    module: &Module<BE>,
    bytes: usize,
    ct: &mut GBFVCiphertextOwned<BE>,
    pt: &GBFVPlaintextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    sk: &GLWESecretPrepared<BE::OwnedBuf, BE>,
    source_xe: &mut Source,
    source_xa: &mut Source,
) -> Result<()>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    with_wiped_scratch::<BE, _>(bytes, |scratch| {
        module.gbfv_encrypt_sk(ct, pt, ptxt_mod, sk, source_xe, source_xa, scratch)
    })?;
    let half: i64 = 1 << (ct.base2k().as_usize() - 1);
    assert!(
        GLWEToBackendRef::<BE>::is_canonical(ct),
        "encryption leaves the ciphertext canonical"
    );
    assert!(
        ciphertext_digits::<BE>(ct).iter().flatten().all(|digit| digit.abs() <= half),
        "encryption leaves balanced digits"
    );
    assert!(ct.noise().is_some(), "encryption stamps a noise estimate");
    assert_eq!(ct.ptxt_mod(), ptxt_mod.ptxt_mod(), "encryption records t");
    Ok(())
}

/// Fills every digit of `ct` with the word of the repeated byte `fill`, clears its canonical
/// flag and records `X + 7` as its plaintext modulus, so an output compared afterwards starts
/// from content the operation must overwrite.
fn dirty<BE: Backend<ZnxWord = i64>>(ct: &mut GBFVCiphertextOwned<BE>, fill: u8) {
    {
        let mut view = GLWEToBackendMut::<BE>::to_backend_mut(ct);
        let (n, cols, size): (usize, usize, usize) = (view.n().as_usize(), view.data().cols(), view.data().size());
        BE::copy_host_to_view(
            view.data_mut().data_mut(),
            &vec![fill; VecZnx::<&[u8], i64>::bytes_of(n, cols, size)],
        );
    }
    GLWEToBackendMut::<BE>::set_canonical(ct, false);
    ct.set_ptxt_mod(Arc::new(GBFVPlaintextModulus::new(&[7, 1]).unwrap()));
}

/// Decrypts `ct` under the plaintext modulus `ptxt_mod` into a plaintext at `base2k` of the
/// minimum width of that modulus, in an arena of exactly its query, and returns its
/// coefficients.
fn decrypt<BE>(
    module: &Module<BE>,
    ct: &GBFVCiphertextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    sk: &GLWESecretPrepared<BE::OwnedBuf, BE>,
    base2k: usize,
) -> Result<Vec<IBig>>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let k: usize = ptxt_mod
        .ptxt_mod()
        .map_or(base2k, |t| t.plaintext_min_k().as_usize().next_multiple_of(base2k));
    let mut pt: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(ct.n(), base2k.into(), k.into());
    upload_host_plaintext::<BE>(&mut pt, &pseudo_random(ct.n().as_usize(), 0xD1, k));
    with_wiped_scratch::<BE, _>(module.gbfv_decrypt_tmp_bytes(ct, ptxt_mod), |scratch| {
        module.gbfv_decrypt(&mut pt, ct, ptxt_mod, sk, scratch)
    })?;
    Ok(download_host_plaintext::<BE>(&pt))
}

/// Asserts that `decrypted` decrypts a message whose flattened form at the ciphertext degree
/// is `flat`: congruent to it modulo `t`, with every coefficient within
/// `|t|_1 (1/2 + 2^-CT_BASE2K) + 1/2`.
fn assert_decrypts_to(ptxt_mod: &GBFVPlaintextModulus, decrypted: &[IBig], flat: &[IBig], context: &str) {
    assert_eq!(
        ptxt_mod.flatten(decrypted).unwrap(),
        flat,
        "{context}: not the message modulo t"
    );
    let norm_1: UBig = ptxt_mod.ptxt_mod().iter().map(|c| c.unsigned_abs()).sum();
    let bound: UBig = &norm_1 * ((UBig::ONE << CT_BASE2K) + UBig::from(2u8)) + (UBig::ONE << CT_BASE2K);
    assert!(
        decrypted
            .iter()
            .all(|x| (x.clone().unsigned_abs() << (CT_BASE2K + 1)) <= bound),
        "{context}: a coefficient exceeds the decryption bound"
    );
}

/// `a(X^(n / a.len()))`, of degree `n`.
fn embedded(a: &[IBig], n: usize) -> Vec<IBig> {
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (index, value) in a.iter().enumerate() {
        res[index * (n / a.len())] = value.clone();
    }
    res
}

/// Every digit of every column of `ct`.
fn ciphertext_digits<BE: Backend<ZnxWord = i64>>(ct: &GBFVCiphertextOwned<BE>) -> Vec<Vec<i64>> {
    let host = ct.to_host_owned::<BE>();
    (0..host.data().cols())
        .flat_map(|col| (0..host.data().size()).map(move |limb| (col, limb)))
        .map(|(col, limb)| host.data().at(col, limb).to_vec())
        .collect()
}

/// Decryption returns the encrypted message modulo `t`, for an integer, a binomial, a dense
/// and a simplified `t`, a plaintext at the ciphertext degree and one of a quarter of it,
/// flattened or wider than `t` and unreduced, and both output widths; the ciphertext records
/// `t`.
pub fn test_gbfv_encrypt_sk<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x01);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout(n, 1);
    let sk = secret(module, &layout, 1);
    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        for pt_n in [n, n / 4] {
            let message: Vec<IBig> = pseudo_random(pt_n, index as u64, 52);
            let (flattened, flat) = flattened_plaintext(module, ptxt_mod, &message);
            let unreduced: GBFVPlaintextOwned<BE> = plaintext_holding(module, &message, CT_BASE2K);
            let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, unreduced.encoded_k());
            for (form, pt) in [("flattened", &flattened), ("unreduced", &unreduced)] {
                let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                encrypt(module, &mut ct, pt, &prepared, &sk, &mut sources).unwrap();
                assert_eq!(ct.ptxt_mod().map(|t| &**t), Some(ptxt_mod), "the ciphertext must record t");
                for base2k in BASE2K {
                    assert_decrypts_to(
                        ptxt_mod,
                        &decrypt(module, &ct, &prepared, &sk, base2k).unwrap(),
                        &embedded(&flat, n),
                        &format!("t={:?}, pt_n={pt_n}, {form}, base2k={base2k}", ptxt_mod.ptxt_mod()),
                    );
                }
            }
        }
    }
}

/// A characteristic far above the ciphertext precision and the precision of the precomputed
/// inverse does not matter: encryption only needs `frac(numerator / characteristic)` at that
/// precision, and decryption only needs the noise times `|t|_1` below `q`. `X - 2` has
/// characteristic `2^512 + 1` and `|t|_1 = 3`; its messages decrypt modulo `t` at every test
/// precision, and keep a budget close to `log2(q / 3)`.
pub fn test_gbfv_encrypt_sk_wide_characteristic<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x02);
    let n: usize = module.n();
    let ptxt_mod: GBFVPlaintextModulus = wide_characteristic_modulus();
    let sk = secret(module, &ct_layout(n, 1), 3);
    let (pt, flat) = flattened_plaintext(module, &ptxt_mod, &pseudo_random(n, 11, 52));
    for k in [CT_K, 5 * CT_BASE2K, 3 * CT_BASE2K] {
        let layout: GLWELayout = ct_layout_at(n, 1, k);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout, pt.encoded_k());
        let tau_k: usize = prepared.tau_k().as_usize();
        assert!(
            ptxt_mod.characteristic().bit_len() > tau_k,
            "k={k}: the characteristic must exceed the precision {tau_k} of the inverse"
        );
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();
        for base2k in BASE2K {
            let decrypted: Vec<IBig> = decrypt(module, &ct, &prepared, &sk, base2k).unwrap();
            assert_decrypts_to(&ptxt_mod, &decrypted, &flat, &format!("k={k}, base2k={base2k}"));
        }
        let budget: f64 = noise_budget(module, &ct, &sk).unwrap();
        let (low, high): (f64, f64) = (k as f64 - 3f64.log2() - 6.0, k as f64 - 1.0);
        assert!(
            (low..=high + 1e-9).contains(&budget),
            "k={k}: budget {budget} outside [{low}, {high}]"
        );
    }
}

/// The encoder's plaintext encrypts as is, unreduced modulo `t`, and its slots at the
/// sparsity of `t` survive encryption and decryption: they lie at roots of `t`, so every
/// representative modulo `t` holds them modulo `p`.
pub fn test_gbfv_encrypt_sk_slots<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x03);
    let ptxt_mod: GBFVPlaintextModulus = magma_modulus();
    let encoder: GBFVBatchEncoder<BE> = GBFVBatchEncoder::new(module, &ptxt_mod, 1, 9).unwrap();
    let sparsity: usize = ptxt_mod.n();
    let slots: Vec<IBig> = pseudo_random(512 / sparsity, 5, 17);
    let mut pt: GBFVPlaintextOwned<BE> = plaintext(module, &encoder, 512, CT_BASE2K);
    with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(512, &encoder), |scratch| {
        module.gbfv_embed_in_slots_host(&encoder, &mut pt, &slots, sparsity, scratch)
    })
    .unwrap();
    let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &ct_layout(512, 1), pt.encoded_k());
    let sk = secret(module, &ct_layout(512, 1), 2);
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout(512, 1));
    encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();
    let decrypted: Vec<IBig> = decrypt(module, &ct, &prepared, &sk, BASE2K[0]).unwrap();
    assert_eq!(
        retrieve(module, &encoder, &decrypted, sparsity).unwrap(),
        reduced(&slots, encoder.modulus())
    );
}

/// What a context computes, as its prepared operands are opaque: the plaintext modulus it
/// holds, the encryption of a fixed plaintext from fixed seeds, which reads the inverse of
/// `t`, and its decryption, which reads `t`.
fn prepared_outputs<BE>(
    module: &Module<BE>,
    prepared: &GBFVPlaintextModulusPrepared<BE>,
    sk: &GLWESecretPrepared<BE::OwnedBuf, BE>,
) -> (Option<GBFVPlaintextModulus>, Vec<Vec<i64>>, Vec<IBig>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(module.n(), 7, 20), CT_BASE2K);
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout(module.n(), 1));
    encrypt(module, &mut ct, &pt, prepared, sk, &mut EncryptionSources::new(0x70)).unwrap();
    (
        prepared.ptxt_mod().map(|t| (**t).clone()),
        ciphertext_digits::<BE>(&ct),
        decrypt(module, &ct, prepared, sk, BASE2K[0]).unwrap(),
    )
}

/// Preparing `t` into a context already prepared with another `t` gives the context a fresh
/// preparation gives, and a preparation refuses, leaving the context unchanged, a `t` outside
/// the ring of its layout or wider than its `t_k`, and an arena below the query.
pub fn test_gbfv_plaintext_modulus_prepare_host<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let layout: GLWELayout = ct_layout(module.n(), 1);
    let sk = secret(module, &layout, 4);
    let ptxt_mod: GBFVPlaintextModulus = magma_modulus();
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();

    let fresh: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout, TorusPrecision(64));
    let mut refilled: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(&layout, TorusPrecision(64)));
    prepare_into(module, &mut refilled, &seven).unwrap();
    prepare_into(module, &mut refilled, &ptxt_mod).unwrap();
    assert!(
        prepared_outputs(module, &refilled, &sk) == prepared_outputs(module, &fresh, &sk),
        "a refill differs from a fresh preparation"
    );

    let before = prepared_outputs(module, &refilled, &sk);
    let mut small: GBFVPlaintextModulusPrepared<BE> = module.gbfv_plaintext_modulus_prepared_alloc_from_infos(
        &seven.prepared_layout(&ct_layout(BE::MIN_DEGREE, 1), TorusPrecision(64)),
    );
    // `X - 2` padded to twice the minimum degree lives in the ring of that degree, above the layout's.
    let mut above_coeffs: Vec<i64> = vec![0; 2 * BE::MIN_DEGREE];
    above_coeffs[0] = -2;
    above_coeffs[1] = 1;
    let above: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&above_coeffs).unwrap();
    assert!(prepare_into(module, &mut small, &above).is_err(), "t above the ring");
    let wide: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
    assert!(prepare_into(module, &mut refilled, &wide).is_err(), "t wider than the layout");
    let short: usize = module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(&refilled) - 1;
    assert!(
        with_scratch::<BE, _>(short, |scratch| module.gbfv_plaintext_modulus_prepare_host(
            &mut refilled,
            &seven,
            scratch
        ))
        .is_err(),
        "arena below the query"
    );
    assert!(
        prepared_outputs(module, &refilled, &sk) == before,
        "a refused preparation changed the context"
    );
}

/// The data and metadata of `ct`: its digits, noise estimate, canonical flag and recorded `t`.
#[allow(clippy::type_complexity)]
fn ciphertext_state<BE: Backend<ZnxWord = i64>>(
    ct: &GBFVCiphertextOwned<BE>,
) -> (Vec<Vec<i64>>, Option<ComponentNoise>, bool, Option<GBFVPlaintextModulus>) {
    (
        ciphertext_digits::<BE>(ct),
        ct.noise(),
        GLWEToBackendRef::<BE>::is_canonical(ct),
        ct.ptxt_mod().map(|t| (**t).clone()),
    )
}

/// Asserts that encrypting `pt` into `ct` in an arena of `bytes` is refused with `message`,
/// leaving the data and metadata of `ct`, dirtied first, and both sources unchanged.
#[allow(clippy::too_many_arguments)]
fn assert_encrypt_sk_refused<BE>(
    module: &Module<BE>,
    bytes: usize,
    ct: &mut GBFVCiphertextOwned<BE>,
    pt: &GBFVPlaintextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    sk: &GLWESecretPrepared<BE::OwnedBuf, BE>,
    message: &str,
) where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    dirty::<BE>(ct, 0x3C);
    let before = ciphertext_state::<BE>(ct);
    let (mut source_xe, mut source_xa) = (Source::new([0x51; 32]), Source::new([0x52; 32]));
    let refused = with_scratch::<BE, _>(bytes, |scratch| {
        module.gbfv_encrypt_sk(ct, pt, ptxt_mod, sk, &mut source_xe, &mut source_xa, scratch)
    });
    assert_eq!(refused.unwrap_err().to_string(), message);
    assert!(ciphertext_state::<BE>(ct) == before, "{message}: a refused call wrote ct");
    assert_eq!(
        (source_xe.new_seed(), source_xa.new_seed()),
        (Source::new([0x51; 32]).new_seed(), Source::new([0x52; 32]).new_seed()),
        "{message}: a refused call drew from a source"
    );
}

/// Asserts that decrypting `ct` into `pt` in an arena of `bytes` is refused with `message`,
/// leaving `pt`, dirtied first, unchanged.
fn assert_decrypt_refused<BE>(
    module: &Module<BE>,
    bytes: usize,
    pt: &mut GBFVPlaintextOwned<BE>,
    ct: &GBFVCiphertextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    sk: &GLWESecretPrepared<BE::OwnedBuf, BE>,
    message: &str,
) where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    upload_host_plaintext::<BE>(pt, &pseudo_random(pt.n().as_usize(), 0xD2, pt.max_k().as_usize()));
    let before: Vec<IBig> = download_host_plaintext::<BE>(pt);
    let refused = with_scratch::<BE, _>(bytes, |scratch| module.gbfv_decrypt(pt, ct, ptxt_mod, sk, scratch));
    assert_eq!(refused.unwrap_err().to_string(), message);
    assert_eq!(
        download_host_plaintext::<BE>(pt),
        before,
        "{message}: a refused call wrote pt"
    );
}

/// `X - 2` in the ring of degree `2 n`, which it needs whole: a plaintext modulus above a
/// ring of degree `n`.
fn modulus_above(n: usize) -> GBFVPlaintextModulus {
    let mut coeffs: Vec<i64> = vec![0; 2 * n];
    coeffs[0] = -2;
    coeffs[1] = 1;
    let ptxt_mod: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&coeffs).expect("valid plaintext modulus");
    assert_eq!(ptxt_mod.n(), 2 * n, "t lives above the ring of degree n");
    ptxt_mod
}

/// Encryption refuses, before writing the ciphertext or drawing from a source: a plaintext
/// wider than the prepared modulus serves, of another digit width, above the ciphertext ring
/// or below the minimum degree, a plaintext modulus not prepared or prepared for another
/// ciphertext layout, a secret of another degree or rank, and an arena below the query.
pub fn test_gbfv_encrypt_sk_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let (n, min_n): (usize, usize) = (module.n(), BE::MIN_DEGREE);
    let ptxt_mod: GBFVPlaintextModulus = magma_modulus();
    let layout: GLWELayout = ct_layout(n, 1);
    let sk = secret(module, &layout, 1);
    let (pt, _) = flattened_plaintext(module, &ptxt_mod, &pseudo_random(n, 1, 20));
    let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout, TorusPrecision(128));
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let bytes: usize = module.gbfv_encrypt_sk_tmp_bytes(&ct, &pt, &prepared);

    let narrow: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout, pt.encoded_k());
    let wide: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 1, 128), CT_BASE2K);
    assert_encrypt_sk_refused(
        module,
        module.gbfv_encrypt_sk_tmp_bytes(&ct, &wide, &narrow),
        &mut ct,
        &wide,
        &narrow,
        &sk,
        "gbfv encryption: plaintext wider than the plaintext modulus is prepared for",
    );
    let flat: Vec<IBig> = ptxt_mod.flatten(&pseudo_random(n, 1, 20)).unwrap();
    let other_base2k: GBFVPlaintextOwned<BE> = plaintext_holding(module, &flat, BASE2K[1]);
    assert_encrypt_sk_refused(
        module,
        bytes,
        &mut ct,
        &other_base2k,
        &prepared,
        &sk,
        "gbfv encryption: plaintext and ciphertext base2k differ",
    );
    let elsewhere: GBFVPlaintextModulusPrepared<BE> =
        prepare(module, &ptxt_mod, &ct_layout_at(n, 1, 5 * CT_BASE2K), TorusPrecision(128));
    assert_encrypt_sk_refused(
        module,
        bytes,
        &mut ct,
        &pt,
        &elsewhere,
        &sk,
        "gbfv encryption: plaintext modulus prepared for another ciphertext layout",
    );
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(&layout, TorusPrecision(128)));
    assert_encrypt_sk_refused(
        module,
        bytes,
        &mut ct,
        &pt,
        &unprepared,
        &sk,
        "gbfv encryption: plaintext modulus not prepared",
    );
    if min_n >= 2 {
        let below: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(min_n / 2, 1, 20), CT_BASE2K);
        assert_encrypt_sk_refused(
            module,
            bytes,
            &mut ct,
            &below,
            &prepared,
            &sk,
            "gbfv encryption: plaintext degree must divide the ciphertext degree, not below the minimum degree",
        );
    }
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout(n, 2));
    assert_encrypt_sk_refused(
        module,
        module.gbfv_encrypt_sk_tmp_bytes(&rank2, &pt, &prepared),
        &mut rank2,
        &pt,
        &prepared,
        &sk,
        "gbfv encryption: ciphertext and secret ranks differ",
    );
    let sk_small = secret(module, &ct_layout(min_n, 1), 1);
    assert_encrypt_sk_refused(
        module,
        bytes,
        &mut ct,
        &pt,
        &prepared,
        &sk_small,
        "gbfv encryption: ciphertext and secret degrees differ or exceed the module degree",
    );
    assert_encrypt_sk_refused(
        module,
        bytes - 1,
        &mut ct,
        &pt,
        &prepared,
        &sk,
        "gbfv encryption: scratch below its query",
    );

    // A plaintext above the ring of a ciphertext at the minimum degree.
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let (pt_small, _) = flattened_plaintext(module, &seven, &pseudo_random(min_n, 1, 20));
    let prepared_small: GBFVPlaintextModulusPrepared<BE> = prepare(module, &seven, &ct_layout(min_n, 1), TorusPrecision(128));
    let mut ct_small: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout(min_n, 1));
    assert_encrypt_sk_refused(
        module,
        module.gbfv_encrypt_sk_tmp_bytes(&ct_small, &pt_small, &prepared_small),
        &mut ct_small,
        &pt,
        &prepared_small,
        &sk_small,
        "gbfv encryption: plaintext degree must divide the ciphertext degree, not below the minimum degree",
    );
}

/// Decryption refuses, before writing the plaintext: a ciphertext recording no plaintext
/// modulus, another one or one above its ring, a plaintext modulus not prepared or prepared
/// for another ciphertext layout, an output too narrow or of another degree, a secret of
/// another degree or rank, and an arena below the query.
pub fn test_gbfv_decrypt_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x04);
    let n: usize = module.n();
    let ptxt_mod: GBFVPlaintextModulus = magma_modulus();
    let layout: GLWELayout = ct_layout(n, 1);
    let sk = secret(module, &layout, 1);
    let (pt, _) = flattened_plaintext(module, &ptxt_mod, &pseudo_random(n, 1, 20));
    let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout, TorusPrecision(128));
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();
    let bytes: usize = module.gbfv_decrypt_tmp_bytes(&ct, &prepared);
    let min_k: usize = ptxt_mod.plaintext_min_k().as_usize();
    let mut res: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(n.into(), min_k.into(), min_k.into());

    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    assert_decrypt_refused(
        module,
        bytes,
        &mut res,
        &fresh,
        &prepared,
        &sk,
        "gbfv decryption: ciphertext records no plaintext modulus",
    );
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(&layout, TorusPrecision(128)));
    assert_decrypt_refused(
        module,
        bytes,
        &mut res,
        &ct,
        &unprepared,
        &sk,
        "gbfv decryption: plaintext modulus not prepared",
    );
    let elsewhere: GBFVPlaintextModulusPrepared<BE> =
        prepare(module, &ptxt_mod, &ct_layout_at(n, 1, 5 * CT_BASE2K), TorusPrecision(128));
    assert_decrypt_refused(
        module,
        bytes,
        &mut res,
        &ct,
        &elsewhere,
        &sk,
        "gbfv decryption: plaintext modulus prepared for another ciphertext layout",
    );
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let other: GBFVPlaintextModulusPrepared<BE> = prepare(module, &seven, &layout, TorusPrecision(128));
    assert_decrypt_refused(
        module,
        bytes,
        &mut res,
        &ct,
        &other,
        &sk,
        "gbfv decryption: ciphertext records another plaintext modulus",
    );
    let mut above: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(module, &mut above, &pt, &prepared, &sk, &mut sources).unwrap();
    above.set_ptxt_mod(Arc::new(modulus_above(n)));
    assert_decrypt_refused(
        module,
        bytes,
        &mut res,
        &above,
        &prepared,
        &sk,
        "gbfv decryption: ciphertext records another plaintext modulus",
    );
    let mut narrow: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(n.into(), (min_k - 1).into(), (min_k - 1).into());
    assert_decrypt_refused(
        module,
        bytes,
        &mut narrow,
        &ct,
        &prepared,
        &sk,
        "gbfv decryption: plaintext is narrower than the minimum width of the plaintext modulus",
    );
    let mut half: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc((n / 2).into(), min_k.into(), min_k.into());
    assert_decrypt_refused(
        module,
        bytes,
        &mut half,
        &ct,
        &prepared,
        &sk,
        "gbfv decryption: plaintext and ciphertext degrees differ",
    );
    let sk_rank2 = secret(module, &ct_layout(n, 2), 1);
    assert_decrypt_refused(
        module,
        bytes,
        &mut res,
        &ct,
        &prepared,
        &sk_rank2,
        "gbfv decryption: ciphertext and secret ranks differ",
    );
    let sk_small = secret(module, &ct_layout(BE::MIN_DEGREE, 1), 1);
    assert_decrypt_refused(
        module,
        bytes,
        &mut res,
        &ct,
        &prepared,
        &sk_small,
        "gbfv decryption: ciphertext and secret degrees differ or exceed the module degree",
    );
    assert_decrypt_refused(
        module,
        bytes - 1,
        &mut res,
        &ct,
        &prepared,
        &sk,
        "gbfv decryption: scratch below its query",
    );
}

/// The noise budget of `ct` under `sk`, in an arena of exactly its query.
fn noise_budget<BE>(module: &Module<BE>, ct: &GBFVCiphertextOwned<BE>, sk: &GLWESecretPrepared<BE::OwnedBuf, BE>) -> Result<f64>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    with_wiped_scratch::<BE, _>(module.gbfv_noise_budget_host_tmp_bytes(ct), |scratch| {
        module.gbfv_noise_budget_host(ct, sk, scratch)
    })
}

/// Right after encryption, the noise budget is close to the ciphertext modulus: the fresh
/// noise is at most `19.5` in units of `2^-k` (the Gaussian cutoff `19`, the rounding of the
/// scaled plaintext and the error of the precomputed `1/t`, below `2^-10`), so `t` times it
/// is at most `19.5 |t|_1`, and the budget lies within `log2(39) < 6` bits below
/// `log2(q / |t|_1)`, `q = 2^k`, and never above the cap `log2(q / |t|_inf)`. That holds at
/// two precisions, for every test modulus; and an encryption whose noise times `t` wraps
/// modulo `q` has no budget left.
pub fn test_gbfv_noise_budget_host<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x05);
    let n: usize = module.n();
    let sk = secret(module, &ct_layout(n, 1), 1);
    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let norm_1: f64 = ptxt_mod.ptxt_mod().iter().map(|c| c.unsigned_abs().to_f64().value()).sum();
        let norm_inf: f64 = ptxt_mod
            .ptxt_mod()
            .iter()
            .map(|c| c.unsigned_abs().to_f64().value())
            .fold(0.0, f64::max);
        let (pt, _) = flattened_plaintext(module, ptxt_mod, &pseudo_random(n, index as u64, 52));
        for k in [CT_K, 5 * CT_BASE2K] {
            let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &ct_layout_at(n, 1, k), pt.encoded_k());
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout_at(n, 1, k));
            encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();
            let budget: f64 = noise_budget(module, &ct, &sk).unwrap();
            let (low, high): (f64, f64) = (k as f64 - norm_1.log2() - 6.0, k as f64 - norm_inf.log2());
            assert!(
                (low..=high + 1e-9).contains(&budget),
                "t={:?}, k={k}: budget {budget} outside [{low}, {high}]",
                ptxt_mod.ptxt_mod()
            );
        }
    }

    // 64 coefficients of `+-2^46` leave the cap `log2(q / |t|_inf)` at 5 bits for
    // `q = 2^51`, while `t` times the noise, about `2^46 * 3.2 * 8`, wraps modulo `q`.
    let coeffs: Vec<i64> = pseudo_random(64, 9, 0)
        .iter()
        .map(|c| if *c < IBig::ZERO { -(1i64 << 46) } else { 1i64 << 46 })
        .collect();
    let ptxt_mod: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&coeffs).unwrap();
    let k: usize = 3 * CT_BASE2K;
    assert!(k - 46 > 2, "the cap alone leaves more than 2 bits");
    let layout: GLWELayout = ct_layout_at(n, 1, k);
    let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 7, 20), CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout, pt.encoded_k());
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();
    let budget: f64 = noise_budget(module, &ct, &sk).unwrap();
    assert!(budget < 2.0, "exhausted budget {budget}");
}

/// The noise budget refuses, before decrypting: a ciphertext recording no plaintext modulus
/// or one above its ring, a secret of another degree or rank, and an arena below its query.
pub fn test_gbfv_noise_budget_host_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x06);
    let n: usize = module.n();
    let ptxt_mod: GBFVPlaintextModulus = magma_modulus();
    let layout: GLWELayout = ct_layout(n, 1);
    let (pt, _) = flattened_plaintext(module, &ptxt_mod, &pseudo_random(n, 1, 20));
    let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout, pt.encoded_k());
    let sk = secret(module, &layout, 1);
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();
    let bytes: usize = module.gbfv_noise_budget_host_tmp_bytes(&ct);
    let refuses = |ct: &GBFVCiphertextOwned<BE>, sk: &GLWESecretPrepared<BE::OwnedBuf, BE>, bytes: usize, message: &str| {
        let refused = with_scratch::<BE, _>(bytes, |scratch| module.gbfv_noise_budget_host(ct, sk, scratch));
        assert_eq!(refused.unwrap_err().to_string(), message);
    };

    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refuses(
        &fresh,
        &sk,
        bytes,
        "gbfv noise budget: ciphertext records no plaintext modulus",
    );
    let mut above: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(module, &mut above, &pt, &prepared, &sk, &mut sources).unwrap();
    above.set_ptxt_mod(Arc::new(modulus_above(n)));
    refuses(
        &above,
        &sk,
        bytes,
        "gbfv noise budget: the recorded plaintext modulus must live in the ciphertext ring",
    );
    let sk_small = secret(module, &ct_layout(BE::MIN_DEGREE, 1), 1);
    refuses(
        &ct,
        &sk_small,
        bytes,
        "gbfv noise budget: ciphertext and secret degrees differ or exceed the module degree",
    );
    let sk_rank2 = secret(module, &ct_layout(n, 2), 1);
    refuses(&ct, &sk_rank2, bytes, "gbfv noise budget: ciphertext and secret ranks differ");
    refuses(&ct, &sk, bytes - 1, "gbfv noise budget: scratch below its query");
}

/// Encryption and decryption agree on two backends, digit for digit, from the same seeds.
///
/// Backends map a seed to their own random stream, so the reference must sample through the
/// tested backend: run it under
/// [`gbfv_encryption_parity_test_suite!`](crate::gbfv_encryption_parity_test_suite).
pub fn test_gbfv_encrypt_sk_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64>,
    BT: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    let n: usize = module_ref.n();
    let layout: GLWELayout = ct_layout(n, 1);
    let (sk_ref, sk_test) = (secret(module_ref, &layout, 1), secret(module_test, &layout, 1));
    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let message: Vec<IBig> = pseudo_random(n / 2, index as u64, 52);
        let pt_ref: GBFVPlaintextOwned<BR> = plaintext_holding(module_ref, &message, CT_BASE2K);
        let pt_test: GBFVPlaintextOwned<BT> = plaintext_holding(module_test, &message, CT_BASE2K);
        let prepared_ref: GBFVPlaintextModulusPrepared<BR> = prepare(module_ref, ptxt_mod, &layout, pt_ref.encoded_k());
        let prepared_test: GBFVPlaintextModulusPrepared<BT> = prepare(module_test, ptxt_mod, &layout, pt_test.encoded_k());
        let mut ct_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&layout);
        let mut ct_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&layout);
        dirty::<BR>(&mut ct_ref, 0x11);
        dirty::<BT>(&mut ct_test, 0x77);
        let seeds: [u8; 2] = [0x20 + index as u8, 0x40 + index as u8];
        let (mut xe_ref, mut xa_ref) = (Source::new([seeds[0]; 32]), Source::new([seeds[1]; 32]));
        let (mut xe_test, mut xa_test) = (Source::new([seeds[0]; 32]), Source::new([seeds[1]; 32]));
        encrypt_from(
            module_ref,
            module_ref.gbfv_encrypt_sk_tmp_bytes(&ct_ref, &pt_ref, &prepared_ref),
            &mut ct_ref,
            &pt_ref,
            &prepared_ref,
            &sk_ref,
            &mut xe_ref,
            &mut xa_ref,
        )
        .unwrap();
        encrypt_from(
            module_test,
            module_test.gbfv_encrypt_sk_tmp_bytes(&ct_test, &pt_test, &prepared_test),
            &mut ct_test,
            &pt_test,
            &prepared_test,
            &sk_test,
            &mut xe_test,
            &mut xa_test,
        )
        .unwrap();
        let context: String = format!("encrypt: t={:?}", ptxt_mod.ptxt_mod());
        assert_eq!(
            ciphertext_digits::<BR>(&ct_ref),
            ciphertext_digits::<BT>(&ct_test),
            "{context}"
        );
        assert_eq!(ct_ref.noise(), ct_test.noise(), "{context}: noise estimate");
        assert_eq!(
            GLWEToBackendRef::<BR>::is_canonical(&ct_ref),
            GLWEToBackendRef::<BT>::is_canonical(&ct_test),
            "{context}: canonical flag"
        );
        assert_eq!(ct_ref.ptxt_mod(), ct_test.ptxt_mod(), "{context}: recorded t");
        assert_eq!(
            (xe_ref.new_seed(), xa_ref.new_seed()),
            (xe_test.new_seed(), xa_test.new_seed()),
            "{context}: sources after the call"
        );
        for base2k in BASE2K {
            assert_eq!(
                decrypt(module_ref, &ct_ref, &prepared_ref, &sk_ref, base2k).unwrap(),
                decrypt(module_test, &ct_test, &prepared_test, &sk_test, base2k).unwrap(),
                "decrypt: t={:?}, base2k={base2k}",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}

/// Computes `dst = a + b`, in an arena of exactly its query.
fn add_into<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    b: &GBFVCiphertextOwned<BE>,
) -> Result<()>
where
    BE: GBFVAddImpl<ZnxWord = i64>,
{
    with_scratch::<BE, _>(module.gbfv_add_tmp_bytes(dst.size()), |scratch| {
        module.gbfv_add_into(dst, a, b, scratch)
    })
}

/// Computes `dst += a`, in an arena of exactly its query.
fn add_assign<BE>(module: &Module<BE>, dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>) -> Result<()>
where
    BE: GBFVAddImpl<ZnxWord = i64>,
{
    with_scratch::<BE, _>(module.gbfv_add_tmp_bytes(dst.size()), |scratch| {
        module.gbfv_add_assign(dst, a, scratch)
    })
}

/// `a + b`, coefficient-wise.
fn sum(a: &[IBig], b: &[IBig]) -> Vec<IBig> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// Addition encrypts the sum of the messages modulo `t`, for every test modulus and unreduced
/// messages: `gbfv_add_into` into a dirtied destination of the operands' precision, where the
/// limbs add as they are, and `gbfv_add_assign`; then, into destinations of a lower precision,
/// both from the unnormalized sum, which they normalize. Every result records `t` and no noise
/// estimate.
pub fn test_gbfv_add<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x0A);
    let n: usize = module.n();
    let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout(n, 1), ct_layout_at(n, 1, 5 * CT_BASE2K));
    let sk = secret(module, &layout, 1);
    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let (m_a, m_b): (Vec<IBig>, Vec<IBig>) = (pseudo_random(n, index as u64, 52), pseudo_random(n, 100 + index as u64, 52));
        let (pt_a, pt_b) = (
            plaintext_holding(module, &m_a, CT_BASE2K),
            plaintext_holding(module, &m_b, CT_BASE2K),
        );
        let pt_k: TorusPrecision = pt_a.encoded_k().max(pt_b.encoded_k());
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt_k);
        let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &narrow, pt_k);
        let encrypted = |pt: &GBFVPlaintextOwned<BE>, sources: &mut EncryptionSources| {
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            encrypt(module, &mut ct, pt, &prepared, &sk, sources).unwrap();
            ct
        };
        let (ct_a, ct_b) = (encrypted(&pt_a, &mut sources), encrypted(&pt_b, &mut sources));
        let check = |ct: &GBFVCiphertextOwned<BE>, prepared: &GBFVPlaintextModulusPrepared<BE>, message: &[IBig], form: &str| {
            let context: String = format!("t={:?}, {form}", ptxt_mod.ptxt_mod());
            assert_eq!(
                ct.ptxt_mod().map(|t| &**t),
                Some(ptxt_mod),
                "{context}: the sum must record t"
            );
            assert!(ct.noise().is_none(), "{context}: the sum keeps no noise estimate");
            assert_decrypts_to(
                ptxt_mod,
                &decrypt(module, ct, prepared, &sk, CT_BASE2K).unwrap(),
                &ptxt_mod.flatten(message).unwrap(),
                &context,
            );
        };

        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        dirty::<BE>(&mut res, 0x5A);
        add_into(module, &mut res, &ct_a, &ct_b).unwrap();
        check(&res, &prepared, &sum(&m_a, &m_b), "into");

        let mut acc: GBFVCiphertextOwned<BE> = encrypted(&pt_a, &mut sources);
        add_assign(module, &mut acc, &ct_b).unwrap();
        check(&acc, &prepared, &sum(&m_a, &m_b), "assign");

        // `res` is unnormalized and has more limbs than the narrow destinations.
        assert!(!GLWEToBackendRef::<BE>::is_canonical(&res));
        let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        dirty::<BE>(&mut res_narrow, 0xA5);
        add_into(module, &mut res_narrow, &res, &ct_a).unwrap();
        check(
            &res_narrow,
            &prepared_narrow,
            &sum(&sum(&m_a, &m_b), &m_a),
            "into a narrower destination",
        );

        let mut acc_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        encrypt(module, &mut acc_narrow, &pt_b, &prepared_narrow, &sk, &mut sources).unwrap();
        add_assign(module, &mut acc_narrow, &res).unwrap();
        check(
            &acc_narrow,
            &prepared_narrow,
            &sum(&sum(&m_a, &m_b), &m_b),
            "assign into a narrower destination",
        );
    }
}

/// Asserts that `run` on `dst`, dirtied first unless `keep` is set, is refused with `message`
/// and leaves the data and metadata of `dst` unchanged.
fn assert_add_refused<BE>(
    dst: &mut GBFVCiphertextOwned<BE>,
    keep: bool,
    message: &str,
    run: impl FnOnce(&mut GBFVCiphertextOwned<BE>) -> Result<()>,
) where
    BE: Backend<ZnxWord = i64>,
{
    if !keep {
        dirty::<BE>(dst, 0x3C);
    }
    let before = ciphertext_state::<BE>(dst);
    assert_eq!(run(dst).unwrap_err().to_string(), message);
    assert!(ciphertext_state::<BE>(dst) == before, "{message}: a refused call wrote dst");
}

/// Addition refuses, before writing, operands under different plaintext moduli or without
/// one, a destination of another rank, digit width or degree than the operands, and an arena
/// below its query.
pub fn test_gbfv_add_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x0B);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout(n, 1);
    let sk = secret(module, &layout, 1);
    let encrypted = |ptxt_mod: &GBFVPlaintextModulus, sources: &mut EncryptionSources| {
        let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 1, 20), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt.encoded_k());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, &prepared, &sk, sources).unwrap();
        ct
    };
    let ct: GBFVCiphertextOwned<BE> = encrypted(&magma_modulus(), &mut sources);
    let other: GBFVCiphertextOwned<BE> = encrypted(&GBFVPlaintextModulus::new(&[-7]).unwrap(), &mut sources);
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_add_into: operands record different plaintext moduli",
        |dst| add_into(module, dst, &ct, &other),
    );
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_add_into: an operand records no plaintext modulus",
        |dst| add_into(module, dst, &fresh, &ct),
    );
    // `dirty` records `X + 7`, another plaintext modulus than `ct`'s.
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_add_assign: operands record different plaintext moduli",
        |dst| add_assign(module, dst, &ct),
    );
    let mut fresh_dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    assert_add_refused::<BE>(
        &mut fresh_dst,
        true,
        "gbfv_add_assign: an operand records no plaintext modulus",
        |dst| add_assign(module, dst, &ct),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout(n, 2));
    assert_add_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_add_into: first operand and destination ranks differ",
        |dst| add_into(module, dst, &ct, &ct),
    );
    let mut base2k16: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&GLWELayout {
        base2k: Base2K(16),
        ..layout
    });
    assert_add_refused::<BE>(
        &mut base2k16,
        false,
        "gbfv_add_into: first operand and destination base2k differ",
        |dst| add_into(module, dst, &ct, &ct),
    );
    let mut half: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout(n / 2, 1));
    assert_add_refused::<BE>(
        &mut half,
        false,
        "gbfv_add_into: first operand and destination degrees differ or exceed the module degree",
        |dst| add_into(module, dst, &ct, &ct),
    );
    assert_add_refused::<BE>(&mut dst, false, "gbfv_add_into: scratch below its query", |dst| {
        with_scratch::<BE, _>(module.gbfv_add_tmp_bytes(dst.size()) - 1, |scratch| {
            module.gbfv_add_into(dst, &ct, &ct, scratch)
        })
    });
    let mut acc: GBFVCiphertextOwned<BE> = encrypted(&magma_modulus(), &mut sources);
    assert_add_refused::<BE>(&mut acc, true, "gbfv_add_assign: scratch below its query", |dst| {
        with_scratch::<BE, _>(module.gbfv_add_tmp_bytes(dst.size()) - 1, |scratch| {
            module.gbfv_add_assign(dst, &ct, scratch)
        })
    });
}

/// `pt` scaled through `ptxt_mod`, in an arena of exactly its query.
fn scale_plaintext<BE>(
    module: &Module<BE>,
    pt: &GBFVPlaintextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> GBFVPlaintextScaled<BE>
where
    BE: GBFVAddImpl,
    Module<BE>: GBFVPlaintextScaledFactory<BE>,
{
    let mut res: GBFVPlaintextScaled<BE> = module.gbfv_plaintext_scaled_alloc_from_infos(ptxt_mod);
    with_scratch::<BE, _>(module.gbfv_plaintext_scale_tmp_bytes(pt, ptxt_mod), |scratch| {
        module.gbfv_plaintext_scale(&mut res, pt, ptxt_mod, scratch)
    })
    .unwrap();
    assert_eq!(res.ptxt_mod(), ptxt_mod.ptxt_mod(), "the scaled plaintext records t");
    res
}

/// Computes `dst = a + pt`, in an arena of exactly its query.
fn add_pt_into<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    pt: &GBFVPlaintextScaled<BE>,
) -> Result<()>
where
    BE: GBFVAddImpl,
{
    with_scratch::<BE, _>(module.gbfv_add_tmp_bytes(dst.size()), |scratch| {
        module.gbfv_add_pt_into(dst, a, pt, scratch)
    })
}

/// Computes `dst += pt`, in an arena of exactly its query.
fn add_pt_assign<BE>(module: &Module<BE>, dst: &mut GBFVCiphertextOwned<BE>, pt: &GBFVPlaintextScaled<BE>) -> Result<()>
where
    BE: GBFVAddImpl,
{
    with_scratch::<BE, _>(module.gbfv_add_tmp_bytes(dst.size()), |scratch| {
        module.gbfv_add_pt_assign(dst, pt, scratch)
    })
}

/// Adding a plaintext, scaled once beforehand, encrypts the sum of the messages modulo `t`,
/// for every test modulus, an unreduced plaintext at the ciphertext degree and one of a
/// quarter of it:
/// `gbfv_add_pt_into` into a dirtied destination of the ciphertext's precision,
/// `gbfv_add_pt_assign`, and `gbfv_add_pt_into` into a destination of a lower precision from
/// an unnormalized sum, which it normalizes. Every result records `t` and no noise estimate.
pub fn test_gbfv_add_pt<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x0C);
    let n: usize = module.n();
    let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout(n, 1), ct_layout_at(n, 1, 5 * CT_BASE2K));
    let sk = secret(module, &layout, 1);
    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        for pt_n in [n, n / 4] {
            let (m_a, m_b): (Vec<IBig>, Vec<IBig>) = (
                pseudo_random(n, index as u64, 52),
                pseudo_random(pt_n, 200 + index as u64, 52),
            );
            let (pt_a, pt_b) = (
                plaintext_holding(module, &m_a, CT_BASE2K),
                plaintext_holding(module, &m_b, CT_BASE2K),
            );
            let pt_k: TorusPrecision = pt_a.encoded_k().max(pt_b.encoded_k());
            let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt_k);
            let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &narrow, pt_k);
            let pt_b_scaled: GBFVPlaintextScaled<BE> = scale_plaintext(module, &pt_b, &prepared);
            let pt_b_scaled_narrow: GBFVPlaintextScaled<BE> = scale_plaintext(module, &pt_b, &prepared_narrow);
            let mut ct_a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            encrypt(module, &mut ct_a, &pt_a, &prepared, &sk, &mut sources).unwrap();
            let m_ab: Vec<IBig> = sum(&m_a, &embedded(&m_b, n));
            let check =
                |ct: &GBFVCiphertextOwned<BE>, prepared: &GBFVPlaintextModulusPrepared<BE>, message: &[IBig], form: &str| {
                    let context: String = format!("t={:?}, pt_n={pt_n}, {form}", ptxt_mod.ptxt_mod());
                    assert_eq!(
                        ct.ptxt_mod().map(|t| &**t),
                        Some(ptxt_mod),
                        "{context}: the sum must record t"
                    );
                    assert!(ct.noise().is_none(), "{context}: the sum keeps no noise estimate");
                    assert_decrypts_to(
                        ptxt_mod,
                        &decrypt(module, ct, prepared, &sk, CT_BASE2K).unwrap(),
                        &ptxt_mod.flatten(message).unwrap(),
                        &context,
                    );
                };

            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            dirty::<BE>(&mut res, 0x5A);
            add_pt_into(module, &mut res, &ct_a, &pt_b_scaled).unwrap();
            check(&res, &prepared, &m_ab, "into");

            let mut acc: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            encrypt(module, &mut acc, &pt_a, &prepared, &sk, &mut sources).unwrap();
            add_pt_assign(module, &mut acc, &pt_b_scaled).unwrap();
            check(&acc, &prepared, &m_ab, "assign");

            // `twice` is unnormalized and has more limbs than the narrow destination.
            let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            add_into(module, &mut twice, &ct_a, &ct_a).unwrap();
            assert!(!GLWEToBackendRef::<BE>::is_canonical(&twice));
            let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
            dirty::<BE>(&mut res_narrow, 0xA5);
            add_pt_into(module, &mut res_narrow, &twice, &pt_b_scaled_narrow).unwrap();
            check(
                &res_narrow,
                &prepared_narrow,
                &sum(&m_ab, &m_a),
                "into a narrower destination",
            );
        }
    }
}

/// Scaling a plaintext refuses, before writing: a plaintext modulus not prepared, a
/// plaintext wider than it is prepared for or of another digit width than its ciphertext
/// layout, a scaled plaintext allocated for another layout, and an arena below its query.
/// Adding a plaintext refuses, before writing: a ciphertext without a plaintext modulus or
/// under another one than the plaintext is scaled by, a plaintext not scaled or scaled for
/// another layout than the destination's, a destination of another rank than the ciphertext,
/// and an arena below its query.
pub fn test_gbfv_add_pt_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x0D);
    let n: usize = module.n();
    let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout(n, 1), ct_layout_at(n, 1, 5 * CT_BASE2K));
    let sk = secret(module, &layout, 1);
    let ptxt_mod: GBFVPlaintextModulus = magma_modulus();
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 1, 20), CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout, pt.encoded_k());
    let prepared_seven: GBFVPlaintextModulusPrepared<BE> = prepare(module, &seven, &layout, pt.encoded_k());
    let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &narrow, pt.encoded_k());

    // Scaling.
    let scale_bytes: usize = module.gbfv_plaintext_scale_tmp_bytes(&pt, &prepared);
    let assert_scale_refused = |res: &mut GBFVPlaintextScaled<BE>,
                                pt: &GBFVPlaintextOwned<BE>,
                                ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
                                bytes: usize,
                                message: &str| {
        let err = with_scratch::<BE, _>(bytes, |scratch| module.gbfv_plaintext_scale(res, pt, ptxt_mod, scratch)).unwrap_err();
        assert_eq!(err.to_string(), message);
        assert!(res.ptxt_mod().is_none(), "{message}: a refused scaling recorded t");
    };
    let mut res: GBFVPlaintextScaled<BE> = module.gbfv_plaintext_scaled_alloc_from_infos(&prepared);
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(&layout, pt.encoded_k()));
    assert_scale_refused(
        &mut res,
        &pt,
        &unprepared,
        scale_bytes,
        "gbfv_plaintext_scale: plaintext modulus not prepared",
    );
    let wide_pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 2, 52), CT_BASE2K);
    assert_scale_refused(
        &mut res,
        &wide_pt,
        &prepared,
        scale_bytes,
        "gbfv_plaintext_scale: plaintext wider than the plaintext modulus is prepared for",
    );
    let pt50: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 1, 20), BASE2K[1]);
    assert_scale_refused(
        &mut res,
        &pt50,
        &prepared,
        scale_bytes,
        "gbfv_plaintext_scale: plaintext and ciphertext base2k differ",
    );
    let mut res_narrow: GBFVPlaintextScaled<BE> = module.gbfv_plaintext_scaled_alloc_from_infos(&prepared_narrow);
    assert_scale_refused(
        &mut res_narrow,
        &pt,
        &prepared,
        scale_bytes,
        "gbfv_plaintext_scale: scaled plaintext allocated for another layout than the plaintext modulus serves",
    );
    assert_scale_refused(
        &mut res,
        &pt,
        &prepared,
        scale_bytes - 1,
        "gbfv_plaintext_scale: scratch below its query",
    );

    // Addition.
    let pt_scaled: GBFVPlaintextScaled<BE> = scale_plaintext(module, &pt, &prepared);
    let encrypted = |prepared: &GBFVPlaintextModulusPrepared<BE>, sources: &mut EncryptionSources| {
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, prepared, &sk, sources).unwrap();
        ct
    };
    let ct: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    let ct_seven: GBFVCiphertextOwned<BE> = encrypted(&prepared_seven, &mut sources);
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let bytes: usize = module.gbfv_add_tmp_bytes(layout.size());
    let into = |dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, pt: &GBFVPlaintextScaled<BE>, bytes: usize| {
        with_scratch::<BE, _>(bytes, |scratch| module.gbfv_add_pt_into(dst, a, pt, scratch))
    };
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_add_pt_into: the ciphertext records no plaintext modulus",
        |dst| into(dst, &fresh, &pt_scaled, bytes),
    );
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_add_pt_into: the ciphertext records another plaintext modulus than the plaintext is scaled by",
        |dst| into(dst, &ct_seven, &pt_scaled, bytes),
    );
    let pt_unscaled: GBFVPlaintextScaled<BE> = module.gbfv_plaintext_scaled_alloc_from_infos(&prepared);
    assert_add_refused::<BE>(&mut dst, false, "gbfv_add_pt_into: plaintext not scaled", |dst| {
        into(dst, &ct, &pt_unscaled, bytes)
    });
    let pt_scaled_narrow: GBFVPlaintextScaled<BE> = scale_plaintext(module, &pt, &prepared_narrow);
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_add_pt_into: plaintext scaled for another ciphertext layout than the destination's",
        |dst| into(dst, &ct, &pt_scaled_narrow, bytes),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout(n, 2));
    assert_add_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_add_pt_into: ciphertext operand and destination ranks differ",
        |dst| into(dst, &ct, &pt_scaled, bytes),
    );
    let mut narrow_dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
    let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    add_into(module, &mut twice, &ct, &ct).unwrap();
    let narrow_bytes: usize = module.gbfv_add_tmp_bytes(narrow.size());
    assert_add_refused::<BE>(&mut narrow_dst, false, "gbfv_add_pt_into: scratch below its query", |dst| {
        into(dst, &twice, &pt_scaled_narrow, narrow_bytes - 1)
    });
    let mut acc: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    let pt_scaled_seven: GBFVPlaintextScaled<BE> = scale_plaintext(module, &pt, &prepared_seven);
    assert_add_refused::<BE>(
        &mut acc,
        true,
        "gbfv_add_pt_assign: the ciphertext records another plaintext modulus than the plaintext is scaled by",
        |dst| with_scratch::<BE, _>(bytes, |scratch| module.gbfv_add_pt_assign(dst, &pt_scaled_seven, scratch)),
    );
    assert_add_refused::<BE>(
        &mut acc,
        true,
        "gbfv_add_pt_assign: plaintext scaled for another ciphertext layout than the destination's",
        |dst| with_scratch::<BE, _>(bytes, |scratch| module.gbfv_add_pt_assign(dst, &pt_scaled_narrow, scratch)),
    );
}

/// Ciphertext and plaintext addition agree on two backends, digit for digit and in their
/// metadata, into a destination of the operands' precision and into a narrower one from an
/// unnormalized operand. The ciphertexts are encrypted once, on the reference, and moved to the
/// tested backend: the test is independent of encryption, so it runs under
/// [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite).
pub fn test_gbfv_add_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    /// The two operands, encrypted on the reference.
    fn operands<BE>(module: &Module<BE>, ptxt_mod: &GBFVPlaintextModulus, index: usize) -> [GBFVCiphertextOwned<BE>; 2]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let layout: GLWELayout = ct_layout(n, 1);
        let sk = secret(module, &layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(0x30 + index as u8);
        [0u64, 100].map(|seed| {
            let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, seed + index as u64, 52), CT_BASE2K);
            let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt.encoded_k());
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();
            ct
        })
    }

    fn sums<BE>(
        module: &Module<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
        [ct_a, ct_b]: &[GBFVCiphertextOwned<BE>; 2],
    ) -> [GBFVCiphertextOwned<BE>; 4]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout(n, 1), ct_layout_at(n, 1, 5 * CT_BASE2K));
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        add_into(module, &mut res, ct_a, ct_b).unwrap();
        let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        add_into(module, &mut res_narrow, &res, ct_a).unwrap();
        let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n / 4, 200 + index as u64, 52), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt.encoded_k());
        let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &narrow, pt.encoded_k());
        let mut res_pt: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        add_pt_into(module, &mut res_pt, ct_a, &scale_plaintext(module, &pt, &prepared)).unwrap();
        let mut res_pt_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        add_pt_into(
            module,
            &mut res_pt_narrow,
            &res,
            &scale_plaintext(module, &pt, &prepared_narrow),
        )
        .unwrap();
        [res, res_narrow, res_pt, res_pt_narrow]
    }

    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let operands_ref = operands(module_ref, ptxt_mod, index);
        let operands_test = operands_ref
            .each_ref()
            .map(|ct| transfer_ciphertext::<BR, BT>(module_test, ct));
        let got_ref = sums(module_ref, ptxt_mod, index, &operands_ref);
        let got_test = sums(module_test, ptxt_mod, index, &operands_test);
        for ((ct_ref, ct_test), form) in got_ref.iter().zip(&got_test).zip([
            "into",
            "into a narrower destination",
            "plaintext into",
            "plaintext into a narrower destination",
        ]) {
            assert!(
                ciphertext_state::<BR>(ct_ref) == ciphertext_state::<BT>(ct_test),
                "add: t={:?}, {form}",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}

/// Ciphertext precision of the multiplication tests: 10 limbs of 17 bits, so the 62-bit
/// integer modulus, whose reduced plaintexts are as wide, keeps a budget after a product.
const MUL_K: usize = 10 * CT_BASE2K;

/// A prepared tensor key of the secret [`secret`] samples from `seed` for `layout`, covering
/// products of width `k_in`, in digits of one limb: [`tensor_key_raw`] prepared.
fn tensor_key<BE>(module: &Module<BE>, layout: &GLWELayout, seed: u8, k_in: usize) -> GLWETensorKeyPrepared<BE::OwnedBuf, BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    prepare_tensor_key(module, &tensor_key_raw(module, layout, seed, k_in))
}

/// `key` prepared, in an arena of exactly its query.
fn prepare_tensor_key<BE>(module: &Module<BE>, key: &GLWETensorKey<BE::OwnedBuf, i64>) -> GLWETensorKeyPrepared<BE::OwnedBuf, BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut prepared = module.glwe_tensor_key_prepared_alloc_from_infos(key);
    with_scratch::<BE, _>(module.glwe_tensor_key_prepare_tmp_bytes(key), |scratch| {
        module.glwe_tensor_key_prepare(&mut prepared, key, scratch)
    });
    prepared
}

/// The tensor key of [`tensor_key`], unprepared: a fixture to move to another backend.
fn tensor_key_raw<BE>(module: &Module<BE>, layout: &GLWELayout, seed: u8, k_in: usize) -> GLWETensorKey<BE::OwnedBuf, i64>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut raw = module.glwe_secret_alloc_from_infos(layout);
    module.glwe_secret_fill_ternary_hw(
        &mut raw,
        HAMMING_WEIGHT.min(layout.n.as_usize()),
        &mut Source::new([seed; 32]),
    );
    let tsk_layout = GLWETensorKeyLayout {
        n: layout.n,
        base2k: layout.base2k,
        dnum: Dnum(k_in.div_ceil(CT_BASE2K) as u32),
        k_aux: TorusPrecision((CT_BASE2K + layout.n.log2()) as u32),
        rank: layout.rank,
        k_digit: TorusPrecision(CT_BASE2K as u32),
    };
    let mut tsk = module.glwe_tensor_key_alloc_from_infos(&tsk_layout);
    with_scratch::<BE, _>(module.glwe_tensor_key_encrypt_sk_tmp_bytes(&tsk_layout), |scratch| {
        module.glwe_tensor_key_encrypt_sk(
            &mut tsk,
            &raw,
            &mut Source::new([seed ^ 0x55; 32]),
            &mut Source::new([seed ^ 0xAA; 32]),
            scratch,
        )
    });
    tsk
}

/// `a b` in `Z[X] / (X^n + 1)`, `n` the common length of `a` and `b`.
fn negacyclic_product(a: &[IBig], b: &[IBig]) -> Vec<IBig> {
    let n: usize = a.len();
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            if i + j < n {
                res[i + j] += x * y;
            } else {
                res[i + j - n] -= x * y;
            }
        }
    }
    res
}

/// `pt` reduced modulo `t` and prepared through `ptxt_mod`, in an arena of exactly its query.
fn prepare_plaintext<BE>(
    module: &Module<BE>,
    pt: &GBFVPlaintextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> GBFVPlaintextPrepared<BE>
where
    BE: GBFVMulImpl,
    Module<BE>: GBFVPlaintextPreparedFactory<BE>,
{
    let mut res: GBFVPlaintextPrepared<BE> = module.gbfv_plaintext_prepared_alloc_from_infos(ptxt_mod);
    with_scratch::<BE, _>(module.gbfv_plaintext_prepare_tmp_bytes(pt, ptxt_mod), |scratch| {
        module.gbfv_plaintext_prepare(&mut res, pt, ptxt_mod, scratch)
    })
    .unwrap();
    assert_eq!(res.ptxt_mod(), ptxt_mod.ptxt_mod(), "the prepared plaintext records t");
    res
}

/// Computes `dst = a pt`, in an arena of exactly its query.
fn mul_pt_into<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    pt: &GBFVPlaintextPrepared<BE>,
) -> Result<()>
where
    BE: GBFVMulImpl,
{
    with_scratch::<BE, _>(module.gbfv_mul_pt_tmp_bytes(&*dst, a, pt), |scratch| {
        module.gbfv_mul_pt_into(dst, a, pt, scratch)
    })
}

/// Computes `dst *= pt`, in an arena of exactly its query.
fn mul_pt_assign<BE>(module: &Module<BE>, dst: &mut GBFVCiphertextOwned<BE>, pt: &GBFVPlaintextPrepared<BE>) -> Result<()>
where
    BE: GBFVMulImpl,
{
    with_scratch::<BE, _>(module.gbfv_mul_pt_tmp_bytes(&*dst, &*dst, pt), |scratch| {
        module.gbfv_mul_pt_assign(dst, pt, scratch)
    })
}

/// Multiplying by a plaintext encrypts the product of the messages modulo `t`, for every
/// test modulus and a plaintext at the ciphertext degree and one of a quarter of it, given
/// unreduced on 52 bits: `gbfv_mul_pt_into` into a dirtied destination, `gbfv_mul_pt_assign`,
/// and `gbfv_mul_pt_into` into a destination of a lower precision from an unnormalized sum.
/// The prepared plaintext is the reduced representative: preparing the flattened plaintext
/// gives the same products digit for digit, and a product costs at most `log2(n |t|_1)` bits
/// of noise budget, where the unreduced plaintext would cost more than 52 for the small
/// moduli. Every product is canonical and records `t` and no noise estimate.
pub fn test_gbfv_mul_pt<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x0E);
    let n: usize = module.n();
    let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout_at(n, 1, MUL_K), ct_layout_at(n, 1, 7 * CT_BASE2K));
    let sk = secret(module, &layout, 1);
    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let norm_1: f64 = ptxt_mod.ptxt_mod().iter().map(|c| c.unsigned_abs().to_f64().value()).sum();
        for pt_n in [n, n / 4] {
            let (m_a, m_b): (Vec<IBig>, Vec<IBig>) = (
                pseudo_random(n, index as u64, 52),
                pseudo_random(pt_n, 300 + index as u64, 52),
            );
            let pt_a: GBFVPlaintextOwned<BE> = plaintext_holding(module, &m_a, CT_BASE2K);
            let pt_b: GBFVPlaintextOwned<BE> = plaintext_holding(module, &m_b, CT_BASE2K);
            let (pt_b_flat, _) = flattened_plaintext(module, ptxt_mod, &m_b);
            let pt_k: TorusPrecision = pt_a.encoded_k().max(pt_b.encoded_k());
            let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt_k);
            let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &narrow, pt_k);
            let pt_b_prepared: GBFVPlaintextPrepared<BE> = prepare_plaintext(module, &pt_b, &prepared);
            let mut ct_a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            encrypt(module, &mut ct_a, &pt_a, &prepared, &sk, &mut sources).unwrap();
            let m_ab: Vec<IBig> = negacyclic_product(&m_a, &embedded(&m_b, n));
            let context = |form: &str| format!("t={:?}, pt_n={pt_n}, {form}", ptxt_mod.ptxt_mod());
            let check =
                |ct: &GBFVCiphertextOwned<BE>, prepared: &GBFVPlaintextModulusPrepared<BE>, message: &[IBig], form: &str| {
                    let context: String = context(form);
                    assert_eq!(
                        ct.ptxt_mod().map(|t| &**t),
                        Some(ptxt_mod),
                        "{context}: the product must record t"
                    );
                    assert!(ct.noise().is_none(), "{context}: the product keeps no noise estimate");
                    assert!(
                        GLWEToBackendRef::<BE>::is_canonical(ct),
                        "{context}: the product is normalized"
                    );
                    assert_decrypts_to(
                        ptxt_mod,
                        &decrypt(module, ct, prepared, &sk, CT_BASE2K).unwrap(),
                        &ptxt_mod.flatten(message).unwrap(),
                        &context,
                    );
                };

            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            dirty::<BE>(&mut res, 0x5A);
            mul_pt_into(module, &mut res, &ct_a, &pt_b_prepared).unwrap();
            check(&res, &prepared, &m_ab, "into");
            let drop: f64 = noise_budget(module, &ct_a, &sk).unwrap() - noise_budget(module, &res, &sk).unwrap();
            assert!(
                drop <= (n as f64 * norm_1).log2() + 1e-9,
                "{}: the product costs {drop} bits of budget",
                context("into")
            );

            let mut res_flat: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            mul_pt_into(
                module,
                &mut res_flat,
                &ct_a,
                &prepare_plaintext(module, &pt_b_flat, &prepared),
            )
            .unwrap();
            assert!(
                ciphertext_state::<BE>(&res_flat) == ciphertext_state::<BE>(&res),
                "{}: the flattened plaintext must prepare to the same multiplier",
                context("into")
            );

            let mut acc: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            encrypt(module, &mut acc, &pt_a, &prepared, &sk, &mut sources).unwrap();
            mul_pt_assign(module, &mut acc, &pt_b_prepared).unwrap();
            check(&acc, &prepared, &m_ab, "assign");

            // `twice` is unnormalized and wider than the narrow destination.
            let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            add_into(module, &mut twice, &ct_a, &ct_a).unwrap();
            assert!(!GLWEToBackendRef::<BE>::is_canonical(&twice));
            let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
            dirty::<BE>(&mut res_narrow, 0xA5);
            mul_pt_into(module, &mut res_narrow, &twice, &pt_b_prepared).unwrap();
            check(
                &res_narrow,
                &prepared_narrow,
                &sum(&m_ab, &m_ab),
                "into a narrower destination",
            );
        }
    }
}

/// Preparing a plaintext refuses, before writing: a plaintext modulus not prepared, a
/// plaintext wider than it is prepared for or of another digit width than its ciphertext
/// layout, a prepared plaintext allocated for another layout, and an arena below its query.
/// Multiplying refuses, before writing: a ciphertext without a plaintext modulus or under
/// another one than the plaintext is reduced modulo, a plaintext not prepared or of another
/// degree than the ciphertext, a destination of another rank than the ciphertext, and an arena
/// below its query.
pub fn test_gbfv_mul_pt_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x0F);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, MUL_K);
    let sk = secret(module, &layout, 1);
    let ptxt_mod: GBFVPlaintextModulus = magma_modulus();
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 1, 20), CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout, pt.encoded_k());
    let prepared_seven: GBFVPlaintextModulusPrepared<BE> = prepare(module, &seven, &layout, pt.encoded_k());

    // Preparation.
    let prepare_bytes: usize = module.gbfv_plaintext_prepare_tmp_bytes(&pt, &prepared);
    let assert_prepare_refused = |res: &mut GBFVPlaintextPrepared<BE>,
                                  pt: &GBFVPlaintextOwned<BE>,
                                  ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
                                  bytes: usize,
                                  message: &str| {
        let err = with_scratch::<BE, _>(bytes, |scratch| module.gbfv_plaintext_prepare(res, pt, ptxt_mod, scratch)).unwrap_err();
        assert_eq!(err.to_string(), message);
        assert!(res.ptxt_mod().is_none(), "{message}: a refused preparation recorded t");
    };
    let mut res: GBFVPlaintextPrepared<BE> = module.gbfv_plaintext_prepared_alloc_from_infos(&prepared);
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(&layout, pt.encoded_k()));
    assert_prepare_refused(
        &mut res,
        &pt,
        &unprepared,
        prepare_bytes,
        "gbfv_plaintext_prepare: plaintext modulus not prepared",
    );
    let wide_pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 2, 52), CT_BASE2K);
    assert_prepare_refused(
        &mut res,
        &wide_pt,
        &prepared,
        prepare_bytes,
        "gbfv_plaintext_prepare: plaintext wider than the plaintext modulus is prepared for",
    );
    let pt50: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 1, 20), BASE2K[1]);
    assert_prepare_refused(
        &mut res,
        &pt50,
        &prepared,
        prepare_bytes,
        "gbfv_plaintext_prepare: plaintext and ciphertext base2k differ",
    );
    let wide_t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
    let mut res_wide_t: GBFVPlaintextPrepared<BE> =
        module.gbfv_plaintext_prepared_alloc_from_infos(&wide_t.prepared_layout(&layout, pt.encoded_k()));
    assert_prepare_refused(
        &mut res_wide_t,
        &pt,
        &prepared,
        prepare_bytes,
        "gbfv_plaintext_prepare: prepared plaintext allocated for another layout than the plaintext modulus serves",
    );
    assert_prepare_refused(
        &mut res,
        &pt,
        &prepared,
        prepare_bytes - 1,
        "gbfv_plaintext_prepare: scratch below its query",
    );

    // Multiplication.
    let pt_prepared: GBFVPlaintextPrepared<BE> = prepare_plaintext(module, &pt, &prepared);
    let encrypted = |prepared: &GBFVPlaintextModulusPrepared<BE>, sources: &mut EncryptionSources| {
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, prepared, &sk, sources).unwrap();
        ct
    };
    let ct: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    let ct_seven: GBFVCiphertextOwned<BE> = encrypted(&prepared_seven, &mut sources);
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let bytes: usize = module.gbfv_mul_pt_tmp_bytes(&layout, &layout, &pt_prepared);
    let into = |dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, pt: &GBFVPlaintextPrepared<BE>, bytes: usize| {
        with_scratch::<BE, _>(bytes, |scratch| module.gbfv_mul_pt_into(dst, a, pt, scratch))
    };
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_pt_into: the ciphertext records no plaintext modulus",
        |dst| into(dst, &fresh, &pt_prepared, bytes),
    );
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_pt_into: the ciphertext records another plaintext modulus than the plaintext is reduced modulo",
        |dst| into(dst, &ct_seven, &pt_prepared, bytes),
    );
    let pt_unprepared: GBFVPlaintextPrepared<BE> = module.gbfv_plaintext_prepared_alloc_from_infos(&prepared);
    assert_add_refused::<BE>(&mut dst, false, "gbfv_mul_pt_into: plaintext not prepared", |dst| {
        into(dst, &ct, &pt_unprepared, bytes)
    });
    let half: GLWELayout = ct_layout_at(n / 2, 1, MUL_K);
    let pt_half: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n / 2, 1, 20), CT_BASE2K);
    let prepared_half: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &half, pt_half.encoded_k());
    let pt_prepared_half: GBFVPlaintextPrepared<BE> = prepare_plaintext(module, &pt_half, &prepared_half);
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_pt_into: plaintext and ciphertext degrees differ",
        |dst| into(dst, &ct, &pt_prepared_half, bytes),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout_at(n, 2, MUL_K));
    assert_add_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_mul_pt_into: ciphertext operand and destination ranks differ",
        |dst| into(dst, &ct, &pt_prepared, bytes),
    );
    assert_add_refused::<BE>(&mut dst, false, "gbfv_mul_pt_into: scratch below its query", |dst| {
        into(dst, &ct, &pt_prepared, bytes - 1)
    });
    let mut acc: GBFVCiphertextOwned<BE> = encrypted(&prepared_seven, &mut sources);
    assert_add_refused::<BE>(
        &mut acc,
        true,
        "gbfv_mul_pt_assign: the ciphertext records another plaintext modulus than the plaintext is reduced modulo",
        |dst| with_scratch::<BE, _>(bytes, |scratch| module.gbfv_mul_pt_assign(dst, &pt_prepared, scratch)),
    );
    let mut acc: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    assert_add_refused::<BE>(&mut acc, true, "gbfv_mul_pt_assign: scratch below its query", |dst| {
        with_scratch::<BE, _>(bytes - 1, |scratch| module.gbfv_mul_pt_assign(dst, &pt_prepared, scratch))
    });
}

/// `pt` prepared from its scaled message through `ptxt_mod`, in an arena of exactly its query.
fn prepare_scaled_plaintext<BE>(
    module: &Module<BE>,
    pt: &GBFVPlaintextScaled<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> Result<GBFVPlaintextPrepared<BE>>
where
    BE: GBFVMulImpl,
    Module<BE>: GBFVPlaintextPreparedFactory<BE>,
{
    let mut res: GBFVPlaintextPrepared<BE> = module.gbfv_plaintext_prepared_alloc_from_infos(ptxt_mod);
    with_scratch::<BE, _>(module.gbfv_plaintext_scaled_prepare_tmp_bytes(ptxt_mod), |scratch| {
        module.gbfv_plaintext_scaled_prepare(&mut res, pt, ptxt_mod, scratch)
    })?;
    Ok(res)
}

/// Preparing a scaled plaintext is the last step of preparing a plaintext: for every test
/// modulus and a plaintext at the ciphertext degree and one of a quarter of it, unreduced on 52
/// bits, scaling it with `gbfv_plaintext_scale` and preparing the scaled plaintext gives the
/// multiplier `gbfv_plaintext_prepare` gives, digit for digit in the products, and records `t`.
/// It refuses, before writing: a plaintext modulus not prepared, a plaintext not scaled,
/// scaled for another ciphertext layout or by another plaintext modulus, a prepared plaintext
/// allocated for another layout, and an arena below its query.
pub fn test_gbfv_plaintext_scaled_prepare<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x1E);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, MUL_K);
    let sk = secret(module, &layout, 1);
    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        for pt_n in [n, n / 4] {
            let context: String = format!("t={:?}, pt_n={pt_n}", ptxt_mod.ptxt_mod());
            let pt_a: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 700 + index as u64, 52), CT_BASE2K);
            let pt_b: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(pt_n, 800 + index as u64, 52), CT_BASE2K);
            let prepared: GBFVPlaintextModulusPrepared<BE> =
                prepare(module, ptxt_mod, &layout, pt_a.encoded_k().max(pt_b.encoded_k()));
            let from_scaled: GBFVPlaintextPrepared<BE> =
                prepare_scaled_plaintext(module, &scale_plaintext(module, &pt_b, &prepared), &prepared).unwrap();
            assert_eq!(
                from_scaled.ptxt_mod(),
                prepared.ptxt_mod(),
                "{context}: the prepared plaintext records t"
            );
            let mut ct_a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            encrypt(module, &mut ct_a, &pt_a, &prepared, &sk, &mut sources).unwrap();
            let mut want: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            mul_pt_into(module, &mut want, &ct_a, &prepare_plaintext(module, &pt_b, &prepared)).unwrap();
            let mut got: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            mul_pt_into(module, &mut got, &ct_a, &from_scaled).unwrap();
            assert!(
                ciphertext_state::<BE>(&got) == ciphertext_state::<BE>(&want),
                "{context}: the scaled plaintext must prepare to the multiplier of the plaintext"
            );
        }
    }

    // Refusals.
    let ptxt_mod: GBFVPlaintextModulus = magma_modulus();
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 1, 20), CT_BASE2K);
    let narrow: GLWELayout = ct_layout_at(n, 1, 7 * CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout, pt.encoded_k());
    let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &narrow, pt.encoded_k());
    let prepared_seven: GBFVPlaintextModulusPrepared<BE> = prepare(module, &seven, &layout, pt.encoded_k());
    let scaled: GBFVPlaintextScaled<BE> = scale_plaintext(module, &pt, &prepared);
    let bytes: usize = module.gbfv_plaintext_scaled_prepare_tmp_bytes(&prepared);
    let refused = |res: &mut GBFVPlaintextPrepared<BE>,
                   pt: &GBFVPlaintextScaled<BE>,
                   ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
                   bytes: usize,
                   message: &str| {
        let err = with_scratch::<BE, _>(bytes, |scratch| {
            module.gbfv_plaintext_scaled_prepare(res, pt, ptxt_mod, scratch)
        })
        .expect_err(message);
        assert_eq!(err.to_string(), message);
        assert!(res.ptxt_mod().is_none(), "{message}: a refused preparation recorded t");
    };
    const OP: &str = "gbfv_plaintext_scaled_prepare";
    let mut res: GBFVPlaintextPrepared<BE> = module.gbfv_plaintext_prepared_alloc_from_infos(&prepared);
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(&layout, pt.encoded_k()));
    refused(
        &mut res,
        &scaled,
        &unprepared,
        bytes,
        &format!("{OP}: plaintext modulus not prepared"),
    );
    let unscaled: GBFVPlaintextScaled<BE> = module.gbfv_plaintext_scaled_alloc_from_infos(&prepared);
    refused(&mut res, &unscaled, &prepared, bytes, &format!("{OP}: plaintext not scaled"));
    refused(
        &mut res,
        &scale_plaintext(module, &pt, &prepared_narrow),
        &prepared,
        bytes,
        &format!("{OP}: plaintext scaled for another ciphertext layout than the plaintext modulus serves"),
    );
    refused(
        &mut res,
        &scale_plaintext(module, &pt, &prepared_seven),
        &prepared,
        bytes,
        &format!("{OP}: the plaintext is scaled by another plaintext modulus than the one prepared"),
    );
    let wide_t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
    let mut res_wide_t: GBFVPlaintextPrepared<BE> =
        module.gbfv_plaintext_prepared_alloc_from_infos(&wide_t.prepared_layout(&layout, pt.encoded_k()));
    refused(
        &mut res_wide_t,
        &scaled,
        &prepared,
        bytes,
        &format!("{OP}: prepared plaintext allocated for another layout than the plaintext modulus serves"),
    );
    refused(
        &mut res,
        &scaled,
        &prepared,
        bytes - 1,
        &format!("{OP}: scratch below its query"),
    );
}

/// Plaintext multiplication agrees on two backends, digit for digit and in its metadata: into a
/// destination of the ciphertext's precision, in place, and into a narrower one from an
/// unnormalized operand. The ciphertext is encrypted once, on the reference, and moved to the
/// tested backend: the test is independent of encryption, so it runs under
/// [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite).
pub fn test_gbfv_mul_pt_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    /// The ciphertext operand, encrypted on the reference.
    fn operand<BE>(module: &Module<BE>, ptxt_mod: &GBFVPlaintextModulus, index: usize) -> GBFVCiphertextOwned<BE>
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let layout: GLWELayout = ct_layout_at(n, 1, MUL_K);
        let sk = secret(module, &layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(0x40 + index as u8);
        let pt_a: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, index as u64, 52), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt_a.encoded_k());
        let mut ct_a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct_a, &pt_a, &prepared, &sk, &mut sources).unwrap();
        ct_a
    }

    fn products<BE>(
        module: &Module<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
        ct_a: &GBFVCiphertextOwned<BE>,
    ) -> [GBFVCiphertextOwned<BE>; 3]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout_at(n, 1, MUL_K), ct_layout_at(n, 1, 7 * CT_BASE2K));
        // The operand's plaintext, rebuilt on this backend for the width `t` is prepared at.
        let pt_a: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, index as u64, 52), CT_BASE2K);
        let pt_b: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n / 4, 300 + index as u64, 52), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt_a.encoded_k());
        let pt_b_prepared: GBFVPlaintextPrepared<BE> = prepare_plaintext(module, &pt_b, &prepared);
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        mul_pt_into(module, &mut res, ct_a, &pt_b_prepared).unwrap();
        let mut acc: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        add_into(module, &mut acc, ct_a, ct_a).unwrap();
        let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        mul_pt_into(module, &mut res_narrow, &acc, &pt_b_prepared).unwrap();
        mul_pt_assign(module, &mut acc, &pt_b_prepared).unwrap();
        [res, acc, res_narrow]
    }

    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let operand_ref: GBFVCiphertextOwned<BR> = operand(module_ref, ptxt_mod, index);
        let operand_test: GBFVCiphertextOwned<BT> = transfer_ciphertext::<BR, BT>(module_test, &operand_ref);
        let got_ref = products(module_ref, ptxt_mod, index, &operand_ref);
        let got_test = products(module_test, ptxt_mod, index, &operand_test);
        for ((ct_ref, ct_test), form) in got_ref
            .iter()
            .zip(&got_test)
            .zip(["into", "assign", "into a narrower destination"])
        {
            assert!(
                ciphertext_state::<BR>(ct_ref) == ciphertext_state::<BT>(ct_test),
                "mul_pt: t={:?}, {form}",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}

/// Computes `dst = a b`, in an arena of exactly its query.
fn mul_into<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    b: &GBFVCiphertextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
) -> Result<()>
where
    BE: GBFVMulImpl,
{
    with_scratch::<BE, _>(module.gbfv_mul_tmp_bytes(&*dst, a, b, ptxt_mod, tsk), |scratch| {
        module.gbfv_mul_into(dst, a, b, ptxt_mod, tsk, scratch)
    })
}

/// Computes `dst *= a`, in an arena of exactly its query.
fn mul_assign<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
) -> Result<()>
where
    BE: GBFVMulImpl,
{
    with_scratch::<BE, _>(module.gbfv_mul_tmp_bytes(&*dst, &*dst, a, ptxt_mod, tsk), |scratch| {
        module.gbfv_mul_assign(dst, a, ptxt_mod, tsk, scratch)
    })
}

/// Multiplying two ciphertexts encrypts the product of the messages modulo `t`, for every
/// test modulus and unreduced 52-bit messages: `gbfv_mul_into` into a dirtied destination,
/// `gbfv_mul_assign`, `gbfv_mul_into` from an unnormalized first operand, and into a
/// destination of a lower precision from an unnormalized second operand. Every product is
/// canonical, records `t` and no noise estimate, and keeps a positive noise budget.
pub fn test_gbfv_mul<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x10);
    let n: usize = module.n();
    let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout_at(n, 1, MUL_K), ct_layout_at(n, 1, 7 * CT_BASE2K));
    let sk = secret(module, &layout, 1);
    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let (m_a, m_b): (Vec<IBig>, Vec<IBig>) = (pseudo_random(n, index as u64, 52), pseudo_random(n, 400 + index as u64, 52));
        let pt_a: GBFVPlaintextOwned<BE> = plaintext_holding(module, &m_a, CT_BASE2K);
        let pt_b: GBFVPlaintextOwned<BE> = plaintext_holding(module, &m_b, CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt_a.encoded_k());
        let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &narrow, pt_a.encoded_k());
        let tsk = tensor_key(module, &layout, 1, MUL_K + prepared.t_k().as_usize());
        let encrypted = |pt: &GBFVPlaintextOwned<BE>, sources: &mut EncryptionSources| {
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            encrypt(module, &mut ct, pt, &prepared, &sk, sources).unwrap();
            ct
        };
        let (ct_a, ct_b) = (encrypted(&pt_a, &mut sources), encrypted(&pt_b, &mut sources));
        let m_ab: Vec<IBig> = negacyclic_product(&m_a, &m_b);
        let context = |form: &str| format!("t={:?}, {form}", ptxt_mod.ptxt_mod());
        let check = |ct: &GBFVCiphertextOwned<BE>, prepared: &GBFVPlaintextModulusPrepared<BE>, message: &[IBig], form: &str| {
            let context: String = context(form);
            assert_eq!(
                ct.ptxt_mod().map(|t| &**t),
                Some(ptxt_mod),
                "{context}: the product must record t"
            );
            assert!(ct.noise().is_none(), "{context}: the product keeps no noise estimate");
            assert!(
                GLWEToBackendRef::<BE>::is_canonical(ct),
                "{context}: the product is normalized"
            );
            assert!(
                noise_budget(module, ct, &sk).unwrap() > 0.0,
                "{context}: the product has no budget left"
            );
            assert_decrypts_to(
                ptxt_mod,
                &decrypt(module, ct, prepared, &sk, CT_BASE2K).unwrap(),
                &ptxt_mod.flatten(message).unwrap(),
                &context,
            );
        };

        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        dirty::<BE>(&mut res, 0x5A);
        mul_into(module, &mut res, &ct_a, &ct_b, &prepared, &tsk).unwrap();
        check(&res, &prepared, &m_ab, "into");

        let mut acc: GBFVCiphertextOwned<BE> = encrypted(&pt_a, &mut sources);
        mul_assign(module, &mut acc, &ct_b, &prepared, &tsk).unwrap();
        check(&acc, &prepared, &m_ab, "assign");

        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        add_into(module, &mut twice, &ct_a, &ct_a).unwrap();
        assert!(!GLWEToBackendRef::<BE>::is_canonical(&twice));
        let m_2ab: Vec<IBig> = sum(&m_ab, &m_ab);
        let mut res_unnormalized: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        mul_into(module, &mut res_unnormalized, &twice, &ct_b, &prepared, &tsk).unwrap();
        check(&res_unnormalized, &prepared, &m_2ab, "into from an unnormalized operand");

        let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        dirty::<BE>(&mut res_narrow, 0xA5);
        mul_into(module, &mut res_narrow, &ct_b, &twice, &prepared, &tsk).unwrap();
        check(&res_narrow, &prepared_narrow, &m_2ab, "into a narrower destination");
    }
}

/// Multiplying two ciphertexts refuses, before writing: operands without a plaintext modulus
/// or under different ones, a destination of another rank than the operands, operands of rank
/// 2, a plaintext modulus not prepared, prepared for another digit width or another modulus
/// than the operands record, a tensor key that does not cover the product, and an arena below
/// its query.
pub fn test_gbfv_mul_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x11);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, MUL_K);
    let sk = secret(module, &layout, 1);
    let ptxt_mod: GBFVPlaintextModulus = magma_modulus();
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 1, 20), CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout, pt.encoded_k());
    let prepared_seven: GBFVPlaintextModulusPrepared<BE> = prepare(module, &seven, &layout, pt.encoded_k());
    let tsk = tensor_key(module, &layout, 1, MUL_K + prepared.t_k().as_usize());
    let encrypted = |prepared: &GBFVPlaintextModulusPrepared<BE>, sources: &mut EncryptionSources| {
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, prepared, &sk, sources).unwrap();
        ct
    };
    let ct: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    let ct_seven: GBFVCiphertextOwned<BE> = encrypted(&prepared_seven, &mut sources);
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let bytes: usize = module.gbfv_mul_tmp_bytes(&layout, &layout, &layout, &prepared, &tsk);
    let into = |dst: &mut GBFVCiphertextOwned<BE>,
                a: &GBFVCiphertextOwned<BE>,
                b: &GBFVCiphertextOwned<BE>,
                prepared: &GBFVPlaintextModulusPrepared<BE>,
                tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
                bytes: usize| {
        with_scratch::<BE, _>(bytes, |scratch| module.gbfv_mul_into(dst, a, b, prepared, tsk, scratch))
    };
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_into: an operand records no plaintext modulus",
        |dst| into(dst, &ct, &fresh, &prepared, &tsk, bytes),
    );
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_into: operands record different plaintext moduli",
        |dst| into(dst, &ct, &ct_seven, &prepared, &tsk, bytes),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout_at(n, 2, MUL_K));
    assert_add_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_mul_into: first operand and destination ranks differ",
        |dst| into(dst, &ct, &ct, &prepared, &tsk, bytes),
    );
    let mut rank2_operand: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout_at(n, 2, MUL_K));
    rank2_operand.set_ptxt_mod(Arc::new(ptxt_mod.clone()));
    assert_add_refused::<BE>(&mut rank2, false, "gbfv_mul_into: only rank 1 is supported", |dst| {
        into(dst, &rank2_operand, &rank2_operand, &prepared, &tsk, bytes)
    });
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(&layout, pt.encoded_k()));
    assert_add_refused::<BE>(&mut dst, false, "gbfv_mul_into: plaintext modulus not prepared", |dst| {
        into(dst, &ct, &ct, &unprepared, &tsk, bytes)
    });
    let layout50: GLWELayout = GLWELayout {
        base2k: BASE2K[1].into(),
        ..layout
    };
    let prepared50: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout50, pt.encoded_k());
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_into: plaintext modulus prepared for another degree or base2k than the ciphertexts",
        |dst| into(dst, &ct, &ct, &prepared50, &tsk, bytes),
    );
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_into: the ciphertexts record another plaintext modulus than the prepared one",
        |dst| into(dst, &ct, &ct, &prepared_seven, &tsk, bytes),
    );
    let short_tsk = tensor_key(module, &layout, 1, MUL_K);
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_into: the tensor key does not cover the product",
        |dst| into(dst, &ct, &ct, &prepared, &short_tsk, bytes),
    );
    assert_add_refused::<BE>(&mut dst, false, "gbfv_mul_into: scratch below its query", |dst| {
        into(dst, &ct, &ct, &prepared, &tsk, bytes - 1)
    });
    let mut acc: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    assert_add_refused::<BE>(
        &mut acc,
        true,
        "gbfv_mul_assign: operands record different plaintext moduli",
        |dst| {
            with_scratch::<BE, _>(bytes, |scratch| {
                module.gbfv_mul_assign(dst, &ct_seven, &prepared, &tsk, scratch)
            })
        },
    );
    assert_add_refused::<BE>(&mut acc, true, "gbfv_mul_assign: scratch below its query", |dst| {
        with_scratch::<BE, _>(bytes - 1, |scratch| {
            module.gbfv_mul_assign(dst, &ct, &prepared, &tsk, scratch)
        })
    });
}

/// `a` prepared through `ptxt_mod` as a factor of ciphertext multiplications, in an arena of
/// exactly its query.
fn prepare_ciphertext<BE>(
    module: &Module<BE>,
    a: &GBFVCiphertextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> GBFVCiphertextPrepared<BE>
where
    BE: GBFVMulImpl,
    Module<BE>: GBFVCiphertextPreparedFactory<BE>,
{
    let mut res: GBFVCiphertextPrepared<BE> = module.gbfv_ciphertext_prepared_alloc_from_infos(a, ptxt_mod);
    with_scratch::<BE, _>(module.gbfv_ciphertext_prepare_tmp_bytes(a, ptxt_mod), |scratch| {
        module.gbfv_ciphertext_prepare(&mut res, a, ptxt_mod, scratch)
    })
    .unwrap();
    assert_eq!(res.ptxt_mod(), a.ptxt_mod(), "the prepared ciphertext records t");
    res
}

/// Computes `dst = a b`, `b` prepared, in an arena of exactly its query.
fn mul_prepared_into<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    b: &GBFVCiphertextPrepared<BE>,
    tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
) -> Result<()>
where
    BE: GBFVMulImpl,
{
    with_scratch::<BE, _>(module.gbfv_mul_prepared_tmp_bytes(&*dst, a, b, tsk), |scratch| {
        module.gbfv_mul_prepared_into(dst, a, b, tsk, scratch)
    })
}

/// Computes `dst *= b`, `b` prepared, in an arena of exactly its query.
fn mul_prepared_assign<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    b: &GBFVCiphertextPrepared<BE>,
    tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
) -> Result<()>
where
    BE: GBFVMulImpl,
{
    with_scratch::<BE, _>(module.gbfv_mul_prepared_tmp_bytes(&*dst, &*dst, b, tsk), |scratch| {
        module.gbfv_mul_prepared_assign(dst, b, tsk, scratch)
    })
}

/// Computes `dst = a^2`, in an arena of exactly its query.
fn square_into<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
) -> Result<()>
where
    BE: GBFVMulImpl,
{
    with_scratch::<BE, _>(module.gbfv_square_tmp_bytes(&*dst, a, ptxt_mod, tsk), |scratch| {
        module.gbfv_square_into(dst, a, ptxt_mod, tsk, scratch)
    })
}

/// Computes `dst = dst^2`, in an arena of exactly its query.
fn square_assign<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
) -> Result<()>
where
    BE: GBFVMulImpl,
{
    with_scratch::<BE, _>(module.gbfv_square_tmp_bytes(&*dst, &*dst, ptxt_mod, tsk), |scratch| {
        module.gbfv_square_assign(dst, ptxt_mod, tsk, scratch)
    })
}

/// A copy of `ct`: its digits, uploaded into a ciphertext of its layout, its canonical flag and
/// its plaintext modulus, with no noise estimate.
fn copy_ciphertext<BE>(module: &Module<BE>, ct: &GBFVCiphertextOwned<BE>) -> GBFVCiphertextOwned<BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVCiphertextAlloc<BE>,
{
    let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct.glwe_layout());
    upload_ciphertext_digits::<BE>(&mut res, &ciphertext_digits::<BE>(ct));
    GLWEToBackendMut::<BE>::set_canonical(&mut res, GLWEToBackendRef::<BE>::is_canonical(ct));
    if let Some(t) = ct.ptxt_mod() {
        res.set_ptxt_mod(t.clone());
    }
    res
}

/// Multiplying by a prepared ciphertext gives, digit for digit and in its metadata, the
/// product of [`GBFVMulOps::gbfv_mul_into`] with the prepared ciphertext as its first operand,
/// for every test modulus: `gbfv_mul_prepared_into` into a dirtied destination, reusing the
/// prepared ciphertext for a second product, `gbfv_mul_prepared_assign`, and into a narrower
/// destination from an unnormalized operand. Every product decrypts to the product of the
/// messages modulo `t`.
pub fn test_gbfv_mul_prepared<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x12);
    let n: usize = module.n();
    let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout_at(n, 1, MUL_K), ct_layout_at(n, 1, 7 * CT_BASE2K));
    let sk = secret(module, &layout, 1);
    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let messages: Vec<Vec<IBig>> = (0..3).map(|i| pseudo_random(n, 500 + 10 * i + index as u64, 52)).collect();
        let pts: Vec<GBFVPlaintextOwned<BE>> = messages.iter().map(|m| plaintext_holding(module, m, CT_BASE2K)).collect();
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pts[0].encoded_k());
        let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &narrow, pts[0].encoded_k());
        let tsk = tensor_key(module, &layout, 1, MUL_K + prepared.t_k().as_usize());
        let cts: Vec<GBFVCiphertextOwned<BE>> = pts
            .iter()
            .map(|pt| {
                let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                encrypt(module, &mut ct, pt, &prepared, &sk, &mut sources).unwrap();
                ct
            })
            .collect();
        let (ct_a, ct_b, ct_c) = (&cts[0], &cts[1], &cts[2]);
        let b: GBFVCiphertextPrepared<BE> = prepare_ciphertext(module, ct_b, &prepared);
        let check = |got: &GBFVCiphertextOwned<BE>,
                     want: &GBFVCiphertextOwned<BE>,
                     prepared: &GBFVPlaintextModulusPrepared<BE>,
                     message: &[IBig],
                     form: &str| {
            let context: String = format!("t={:?}, {form}", ptxt_mod.ptxt_mod());
            assert!(
                ciphertext_state::<BE>(got) == ciphertext_state::<BE>(want),
                "{context}: not the unprepared product"
            );
            assert_decrypts_to(
                ptxt_mod,
                &decrypt(module, got, prepared, &sk, CT_BASE2K).unwrap(),
                &ptxt_mod.flatten(message).unwrap(),
                &context,
            );
        };
        let unprepared = |dst_layout: &GLWELayout, a: &GBFVCiphertextOwned<BE>| {
            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(dst_layout);
            mul_into(module, &mut res, ct_b, a, &prepared, &tsk).unwrap();
            res
        };

        for (a, m, form) in [
            (ct_a, &messages[0], "into"),
            (ct_c, &messages[2], "into, reusing the prepared ciphertext"),
        ] {
            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            dirty::<BE>(&mut res, 0x5A);
            mul_prepared_into(module, &mut res, a, &b, &tsk).unwrap();
            check(
                &res,
                &unprepared(&layout, a),
                &prepared,
                &negacyclic_product(m, &messages[1]),
                form,
            );
        }

        let m_ab: Vec<IBig> = negacyclic_product(&messages[0], &messages[1]);
        let mut acc: GBFVCiphertextOwned<BE> = copy_ciphertext(module, ct_a);
        mul_prepared_assign(module, &mut acc, &b, &tsk).unwrap();
        check(&acc, &unprepared(&layout, ct_a), &prepared, &m_ab, "assign");

        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        add_into(module, &mut twice, ct_a, ct_a).unwrap();
        assert!(!GLWEToBackendRef::<BE>::is_canonical(&twice));
        let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        dirty::<BE>(&mut res_narrow, 0xA5);
        mul_prepared_into(module, &mut res_narrow, &twice, &b, &tsk).unwrap();
        check(
            &res_narrow,
            &unprepared(&narrow, &twice),
            &prepared_narrow,
            &sum(&m_ab, &m_ab),
            "into a narrower destination from an unnormalized operand",
        );
    }
}

/// Squaring gives, digit for digit and in its metadata, the product of
/// [`GBFVMulOps::gbfv_mul_into`] of the ciphertext by itself, for every test modulus:
/// `gbfv_square_into` into a dirtied destination and `gbfv_square_assign`, of a fresh and of an
/// unnormalized ciphertext. Every square decrypts to the square of the message modulo `t`.
pub fn test_gbfv_square<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x13);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, MUL_K);
    let sk = secret(module, &layout, 1);
    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let m: Vec<IBig> = pseudo_random(n, 600 + index as u64, 52);
        let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &m, CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt.encoded_k());
        let tsk = tensor_key(module, &layout, 1, MUL_K + prepared.t_k().as_usize());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();
        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        add_into(module, &mut twice, &ct, &ct).unwrap();
        assert!(!GLWEToBackendRef::<BE>::is_canonical(&twice));
        let m_sq: Vec<IBig> = negacyclic_product(&m, &m);
        let m_2sq: Vec<IBig> = sum(&m_sq, &m_sq);
        for (a, message, form) in [(&ct, m_sq.clone(), "fresh"), (&twice, sum(&m_2sq, &m_2sq), "unnormalized")] {
            let context: String = format!("t={:?}, {form}", ptxt_mod.ptxt_mod());
            let mut want: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            mul_into(module, &mut want, a, a, &prepared, &tsk).unwrap();
            assert_decrypts_to(
                ptxt_mod,
                &decrypt(module, &want, &prepared, &sk, CT_BASE2K).unwrap(),
                &ptxt_mod.flatten(&message).unwrap(),
                &context,
            );

            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            dirty::<BE>(&mut res, 0x5A);
            square_into(module, &mut res, a, &prepared, &tsk).unwrap();
            assert!(
                ciphertext_state::<BE>(&res) == ciphertext_state::<BE>(&want),
                "{context}: square_into is not the product by itself"
            );

            let mut acc: GBFVCiphertextOwned<BE> = copy_ciphertext(module, a);
            square_assign(module, &mut acc, &prepared, &tsk).unwrap();
            assert!(
                ciphertext_state::<BE>(&acc) == ciphertext_state::<BE>(&want),
                "{context}: square_assign is not the product by itself"
            );
        }
    }
}

/// Preparing a ciphertext refuses, before writing: a ciphertext without a plaintext modulus,
/// a plaintext modulus not prepared or another than the ciphertext records, a prepared
/// ciphertext allocated for another layout, and an arena below its query. Multiplying by a
/// prepared ciphertext refuses: a ciphertext without a plaintext modulus or under another one,
/// a prepared ciphertext not prepared or of another degree, a destination of another rank, a
/// tensor key that does not cover the product, and an arena below its query. Squaring refuses
/// a plaintext modulus another than the ciphertext records, a tensor key that does not cover
/// the product and an arena below its query.
pub fn test_gbfv_mul_prepared_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x14);
    let n: usize = module.n();
    let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout_at(n, 1, MUL_K), ct_layout_at(n, 1, 7 * CT_BASE2K));
    let sk = secret(module, &layout, 1);
    let ptxt_mod: GBFVPlaintextModulus = magma_modulus();
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 1, 20), CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout, pt.encoded_k());
    let prepared_seven: GBFVPlaintextModulusPrepared<BE> = prepare(module, &seven, &layout, pt.encoded_k());
    let tsk = tensor_key(module, &layout, 1, MUL_K + prepared.t_k().as_usize());
    let short_tsk = tensor_key(module, &layout, 1, MUL_K);
    let encrypted = |prepared: &GBFVPlaintextModulusPrepared<BE>, sources: &mut EncryptionSources| {
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, prepared, &sk, sources).unwrap();
        ct
    };
    let ct: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    let ct_seven: GBFVCiphertextOwned<BE> = encrypted(&prepared_seven, &mut sources);
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    // Preparation.
    let prepare_bytes: usize = module.gbfv_ciphertext_prepare_tmp_bytes(&layout, &prepared);
    let assert_prepare_refused = |res: &mut GBFVCiphertextPrepared<BE>,
                                  a: &GBFVCiphertextOwned<BE>,
                                  ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
                                  bytes: usize,
                                  message: &str| {
        let err = with_scratch::<BE, _>(bytes, |scratch| module.gbfv_ciphertext_prepare(res, a, ptxt_mod, scratch)).unwrap_err();
        assert_eq!(err.to_string(), message);
        assert!(res.ptxt_mod().is_none(), "{message}: a refused preparation recorded t");
    };
    let mut res: GBFVCiphertextPrepared<BE> = module.gbfv_ciphertext_prepared_alloc_from_infos(&layout, &prepared);
    assert_prepare_refused(
        &mut res,
        &fresh,
        &prepared,
        prepare_bytes,
        "gbfv_ciphertext_prepare: an operand records no plaintext modulus",
    );
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(&layout, pt.encoded_k()));
    assert_prepare_refused(
        &mut res,
        &ct,
        &unprepared,
        prepare_bytes,
        "gbfv_ciphertext_prepare: plaintext modulus not prepared",
    );
    assert_prepare_refused(
        &mut res,
        &ct,
        &prepared_seven,
        prepare_bytes,
        "gbfv_ciphertext_prepare: the ciphertexts record another plaintext modulus than the prepared one",
    );
    let mut res_narrow: GBFVCiphertextPrepared<BE> = module.gbfv_ciphertext_prepared_alloc_from_infos(&narrow, &prepared);
    assert_prepare_refused(
        &mut res_narrow,
        &ct,
        &prepared,
        prepare_bytes,
        "gbfv_ciphertext_prepare: prepared ciphertext allocated for another layout",
    );
    assert_prepare_refused(
        &mut res,
        &ct,
        &prepared,
        prepare_bytes - 1,
        "gbfv_ciphertext_prepare: scratch below its query",
    );

    // Multiplication by a prepared ciphertext.
    let b: GBFVCiphertextPrepared<BE> = prepare_ciphertext(module, &ct, &prepared);
    let bytes: usize = module.gbfv_mul_prepared_tmp_bytes(&layout, &layout, &b, &tsk);
    let into =
        |dst: &mut GBFVCiphertextOwned<BE>,
         a: &GBFVCiphertextOwned<BE>,
         b: &GBFVCiphertextPrepared<BE>,
         tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
         bytes: usize| { with_scratch::<BE, _>(bytes, |scratch| module.gbfv_mul_prepared_into(dst, a, b, tsk, scratch)) };
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_prepared_into: the ciphertext records no plaintext modulus",
        |dst| into(dst, &fresh, &b, &tsk, bytes),
    );
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_prepared_into: the ciphertexts record different plaintext moduli",
        |dst| into(dst, &ct_seven, &b, &tsk, bytes),
    );
    let b_unprepared: GBFVCiphertextPrepared<BE> = module.gbfv_ciphertext_prepared_alloc_from_infos(&layout, &prepared);
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_prepared_into: prepared ciphertext not prepared",
        |dst| into(dst, &ct, &b_unprepared, &tsk, bytes),
    );
    let half: GLWELayout = ct_layout_at(n / 2, 1, MUL_K);
    let prepared_half: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &half, pt.encoded_k());
    let mut zero_half: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&half);
    zero_half.set_ptxt_mod(Arc::new(ptxt_mod.clone()));
    let b_half: GBFVCiphertextPrepared<BE> = prepare_ciphertext(module, &zero_half, &prepared_half);
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_prepared_into: prepared ciphertext and ciphertext degrees, base2k or ranks differ",
        |dst| into(dst, &ct, &b_half, &tsk, bytes),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout_at(n, 2, MUL_K));
    assert_add_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_mul_prepared_into: ciphertext operand and destination ranks differ",
        |dst| into(dst, &ct, &b, &tsk, bytes),
    );
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_prepared_into: the tensor key does not cover the product",
        |dst| into(dst, &ct, &b, &short_tsk, bytes),
    );
    assert_add_refused::<BE>(&mut dst, false, "gbfv_mul_prepared_into: scratch below its query", |dst| {
        into(dst, &ct, &b, &tsk, bytes - 1)
    });
    let mut acc_seven: GBFVCiphertextOwned<BE> = encrypted(&prepared_seven, &mut sources);
    assert_add_refused::<BE>(
        &mut acc_seven,
        true,
        "gbfv_mul_prepared_assign: the ciphertexts record different plaintext moduli",
        |dst| with_scratch::<BE, _>(bytes, |scratch| module.gbfv_mul_prepared_assign(dst, &b, &tsk, scratch)),
    );
    let mut acc: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    assert_add_refused::<BE>(&mut acc, true, "gbfv_mul_prepared_assign: scratch below its query", |dst| {
        with_scratch::<BE, _>(bytes - 1, |scratch| module.gbfv_mul_prepared_assign(dst, &b, &tsk, scratch))
    });

    // Squaring.
    let square_bytes: usize = module.gbfv_square_tmp_bytes(&layout, &layout, &prepared, &tsk);
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_square_into: the ciphertexts record another plaintext modulus than the prepared one",
        |dst| {
            with_scratch::<BE, _>(square_bytes, |scratch| {
                module.gbfv_square_into(dst, &ct, &prepared_seven, &tsk, scratch)
            })
        },
    );
    assert_add_refused::<BE>(&mut dst, false, "gbfv_square_into: scratch below its query", |dst| {
        with_scratch::<BE, _>(square_bytes - 1, |scratch| {
            module.gbfv_square_into(dst, &ct, &prepared, &tsk, scratch)
        })
    });
    assert_add_refused::<BE>(
        &mut acc,
        true,
        "gbfv_square_assign: the tensor key does not cover the product",
        |dst| {
            with_scratch::<BE, _>(square_bytes, |scratch| {
                module.gbfv_square_assign(dst, &prepared, &short_tsk, scratch)
            })
        },
    );
    assert_add_refused::<BE>(&mut acc, true, "gbfv_square_assign: scratch below its query", |dst| {
        with_scratch::<BE, _>(square_bytes - 1, |scratch| {
            module.gbfv_square_assign(dst, &prepared, &tsk, scratch)
        })
    });
}

/// The two products by `t` of the ciphertext multiplication agree digit for digit: term by
/// term in the coefficient domain and through the transform domain, for every test modulus
/// with at most three terms and a three-term `X^3 + X^2 - 5`, on a fresh and an unnormalized
/// ciphertext. The prepared modulus records the terms of `t`.
pub fn test_gbfv_scale_by_t_paths<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GLWERotate<BE>
        + GLWEMulPreparedPlainSum<BE>
        + CnvOps<BE>
        + CnvPVecBytesOf
        + VecZnxBigNormalize<BE>
        + VecZnxBigNormalizeTmpBytes
        + GLWENormalize<BE>
        + GLWEBytesOf<BE>,
{
    use crate::reference::mul::{
        SPARSE_T_MAX_TERMS, scale_by_t_dense, scale_by_t_dense_tmp_bytes, scale_by_t_sparse, scale_by_t_sparse_tmp_bytes,
        scaled_by_t,
    };
    let mut sources: EncryptionSources = EncryptionSources::new(0x15);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, MUL_K);
    let sk = secret(module, &layout, 1);
    let three_terms: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-5, 0, 1, 1]).unwrap();
    for ptxt_mod in encryption_moduli().iter().chain([&three_terms]) {
        let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 7, 52), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt.encoded_k());
        let stride: usize = n / ptxt_mod.n();
        let terms: Vec<usize> = (0..ptxt_mod.n())
            .filter(|&i| ptxt_mod.ptxt_mod()[i] != IBig::ZERO)
            .map(|i| i * stride)
            .collect();
        assert_eq!(prepared.t_terms(), terms.as_slice(), "t={:?}: terms", ptxt_mod.ptxt_mod());
        if terms.len() > SPARSE_T_MAX_TERMS {
            continue;
        }
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();
        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        add_into(module, &mut twice, &ct, &ct).unwrap();
        for (a, form) in [(&ct, "fresh"), (&twice, "unnormalized")] {
            let scaled = scaled_by_t(a, &prepared);
            let mut sparse: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&scaled);
            let mut dense: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&scaled);
            dirty::<BE>(&mut sparse, 0x5A);
            dirty::<BE>(&mut dense, 0xA5);
            with_scratch::<BE, _>(scale_by_t_sparse_tmp_bytes(module, a, &prepared), |scratch| {
                scale_by_t_sparse(module, &mut sparse, a, &prepared, scratch)
            });
            with_scratch::<BE, _>(scale_by_t_dense_tmp_bytes(module, a, &prepared), |scratch| {
                scale_by_t_dense(module, &mut dense, a, &prepared, scratch)
            });
            assert!(
                ciphertext_digits::<BE>(&sparse) == ciphertext_digits::<BE>(&dense),
                "t={:?}, {form}: the coefficient-domain product by t differs",
                ptxt_mod.ptxt_mod()
            );
            assert!(
                GLWEToBackendRef::<BE>::is_canonical(&sparse),
                "t={:?}, {form}: not normalized",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}

/// Ciphertext multiplication agrees on two backends, digit for digit and in its metadata: into a
/// destination of the operands' precision, in place, into a narrower one from an unnormalized
/// operand, by a prepared ciphertext into and in place, and squaring into and in place. The
/// ciphertexts are encrypted and the tensor key generated once, on the reference, and moved to
/// the tested backend, which prepares its own: the test is independent of encryption, so it runs
/// under [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite).
pub fn test_gbfv_mul_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    /// The plaintexts of the two operands, and `t` prepared for them.
    fn plaintexts<BE>(
        module: &Module<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
    ) -> ([GBFVPlaintextOwned<BE>; 2], GBFVPlaintextModulusPrepared<BE>)
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let pt_a: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, index as u64, 52), CT_BASE2K);
        let pt_b: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 400 + index as u64, 52), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &ct_layout_at(n, 1, MUL_K), pt_a.encoded_k());
        ([pt_a, pt_b], prepared)
    }

    /// The two operands and the tensor key, encrypted and generated on the reference.
    #[allow(clippy::type_complexity)]
    fn fixtures<BE>(
        module: &Module<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
    ) -> ([GBFVCiphertextOwned<BE>; 2], GLWETensorKey<BE::OwnedBuf, i64>)
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let layout: GLWELayout = ct_layout_at(module.n(), 1, MUL_K);
        let sk = secret(module, &layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(0x50 + index as u8);
        let (pts, prepared) = plaintexts(module, ptxt_mod, index);
        let tsk = tensor_key_raw(module, &layout, 1, MUL_K + prepared.t_k().as_usize());
        let cts = pts.each_ref().map(|pt| {
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            encrypt(module, &mut ct, pt, &prepared, &sk, &mut sources).unwrap();
            ct
        });
        (cts, tsk)
    }

    fn products<BE>(
        module: &Module<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
        [ct_a, ct_b]: &[GBFVCiphertextOwned<BE>; 2],
        tsk: &GLWETensorKey<BE::OwnedBuf, i64>,
    ) -> [GBFVCiphertextOwned<BE>; 7]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout_at(n, 1, MUL_K), ct_layout_at(n, 1, 7 * CT_BASE2K));
        let (_, prepared) = plaintexts(module, ptxt_mod, index);
        let tsk = prepare_tensor_key(module, tsk);
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        mul_into(module, &mut res, ct_a, ct_b, &prepared, &tsk).unwrap();
        let mut acc: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        add_into(module, &mut acc, ct_a, ct_a).unwrap();
        let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        mul_into(module, &mut res_narrow, ct_b, &acc, &prepared, &tsk).unwrap();
        mul_assign(module, &mut acc, ct_b, &prepared, &tsk).unwrap();
        let b: GBFVCiphertextPrepared<BE> = prepare_ciphertext(module, ct_b, &prepared);
        let mut res_prepared: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        mul_prepared_into(module, &mut res_prepared, ct_a, &b, &tsk).unwrap();
        let mut acc_prepared: GBFVCiphertextOwned<BE> = copy_ciphertext(module, ct_a);
        mul_prepared_assign(module, &mut acc_prepared, &b, &tsk).unwrap();
        let mut res_square: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        square_into(module, &mut res_square, ct_a, &prepared, &tsk).unwrap();
        let mut acc_square: GBFVCiphertextOwned<BE> = copy_ciphertext(module, ct_b);
        square_assign(module, &mut acc_square, &prepared, &tsk).unwrap();
        [res, acc, res_narrow, res_prepared, acc_prepared, res_square, acc_square]
    }

    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let (cts_ref, tsk_ref) = fixtures(module_ref, ptxt_mod, index);
        let cts_test = cts_ref.each_ref().map(|ct| transfer_ciphertext::<BR, BT>(module_test, ct));
        let tsk_test = transfer_tensor_key::<BR, BT>(module_test, &tsk_ref);
        let got_ref = products(module_ref, ptxt_mod, index, &cts_ref, &tsk_ref);
        let got_test = products(module_test, ptxt_mod, index, &cts_test, &tsk_test);
        for ((ct_ref, ct_test), form) in got_ref.iter().zip(&got_test).zip([
            "into",
            "assign",
            "into a narrower destination",
            "prepared into",
            "prepared assign",
            "square into",
            "square assign",
        ]) {
            assert!(
                ciphertext_state::<BR>(ct_ref) == ciphertext_state::<BT>(ct_test),
                "mul: t={:?}, {form}",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}

/// Prepared automorphism keys of the secret [`secret`] samples from `seed` for `layout`, one
/// per element of `galois`, covering inputs of the precision of `layout`, in digits of one limb:
/// [`automorphism_keys_raw`] prepared.
fn automorphism_keys<BE>(
    module: &Module<BE>,
    layout: &GLWELayout,
    seed: u8,
    galois: &[i64],
) -> HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    prepare_automorphism_keys(module, &automorphism_keys_raw(module, layout, seed, galois))
}

/// `keys` prepared, each in an arena of exactly its query.
fn prepare_automorphism_keys<BE>(
    module: &Module<BE>,
    keys: &HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>,
) -> HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    keys.iter()
        .map(|(&g, key)| {
            let mut prepared = module.glwe_automorphism_key_prepared_alloc_from_infos(key);
            with_scratch::<BE, _>(module.glwe_automorphism_key_prepare_tmp_bytes(key), |scratch| {
                module.glwe_automorphism_key_prepare(&mut prepared, key, scratch)
            });
            (g, prepared)
        })
        .collect()
}

/// The automorphism keys of [`automorphism_keys`], unprepared: fixtures to move to another
/// backend.
fn automorphism_keys_raw<BE>(
    module: &Module<BE>,
    layout: &GLWELayout,
    seed: u8,
    galois: &[i64],
) -> HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut raw = module.glwe_secret_alloc_from_infos(layout);
    module.glwe_secret_fill_ternary_hw(
        &mut raw,
        HAMMING_WEIGHT.min(layout.n.as_usize()),
        &mut Source::new([seed; 32]),
    );
    let key_layout: GLWEAutomorphismKeyLayout = automorphism_key_layout(layout);
    let bytes: usize = module.glwe_automorphism_key_encrypt_sk_tmp_bytes(&key_layout);
    galois
        .iter()
        .map(|&g| {
            let mut key = module.glwe_automorphism_key_alloc_from_infos(&key_layout);
            with_scratch::<BE, _>(bytes, |scratch| {
                module.glwe_automorphism_key_encrypt_sk(
                    &mut key,
                    g,
                    &raw,
                    &mut Source::new([seed ^ 0x33; 32]),
                    &mut Source::new([seed ^ 0xCC; 32]),
                    scratch,
                )
            });
            (g, key)
        })
        .collect()
}

/// The layout of the automorphism keys of ciphertexts of `layout`: inputs of its precision,
/// in digits of one limb.
fn automorphism_key_layout(layout: &GLWELayout) -> GLWEAutomorphismKeyLayout {
    GLWEAutomorphismKeyLayout {
        n: layout.n,
        base2k: layout.base2k,
        dnum: Dnum(layout.k.as_usize().div_ceil(CT_BASE2K) as u32),
        k_aux: TorusPrecision((CT_BASE2K + layout.n.log2()) as u32),
        rank: layout.rank,
        k_digit: TorusPrecision(CT_BASE2K as u32),
    }
}

/// `a(X^galois)` in `Z[X] / (X^n + 1)`, `n = a.len()`.
fn ring_automorphism(a: &[IBig], galois: i64) -> Vec<IBig> {
    let n: usize = a.len();
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (j, c) in a.iter().enumerate() {
        let e: usize = (j as i64 * galois).rem_euclid(2 * n as i64) as usize;
        if e < n {
            res[e] += c;
        } else {
            res[e - n] -= c;
        }
    }
    res
}

/// Galois elements `X -> X^g` other than the identity of the ring of degree `n` that fix a
/// plaintext modulus of cyclotomic index `index`: up to three of `1 + index`, `1 + 3 index`,
/// `-1` and `5`, each `1` modulo `index`.
fn allowed_galois(n: usize, index: usize) -> Vec<i64> {
    let two_n: i64 = 2 * n as i64;
    let mut res: Vec<i64> = Vec::new();
    for g in [1 + index as i64, 1 + 3 * index as i64, two_n - 1, 5] {
        let g: i64 = g.rem_euclid(two_n);
        if g.rem_euclid(index as i64) == 1 && g != 1 && !res.contains(&g) {
            res.push(g);
        }
    }
    res.truncate(3);
    res
}

/// Computes `dst = sigma(a)`, `sigma: X -> X^galois`, in an arena of exactly its query.
fn automorphism_into<BE>(
    module: &Module<BE>,
    galois: i64,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
) -> Result<()>
where
    BE: GBFVAutomorphismImpl,
{
    let bytes: usize = module.gbfv_automorphism_tmp_bytes(&*dst, a, &automorphism_key_layout(&a.glwe_layout()));
    with_scratch::<BE, _>(bytes, |scratch| module.gbfv_automorphism_into(galois, dst, a, keys, scratch))
}

/// Computes `dst = sigma(dst)`, in an arena of exactly its query.
fn automorphism_assign<BE>(
    module: &Module<BE>,
    galois: i64,
    dst: &mut GBFVCiphertextOwned<BE>,
    keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
) -> Result<()>
where
    BE: GBFVAutomorphismImpl,
{
    let bytes: usize = module.gbfv_automorphism_tmp_bytes(&*dst, &*dst, &automorphism_key_layout(&dst.glwe_layout()));
    with_scratch::<BE, _>(bytes, |scratch| module.gbfv_automorphism_assign(galois, dst, keys, scratch))
}

/// An automorphism `X -> X^g` with `g = 1` modulo the index `2 n_t` of the plaintext modulus
/// encrypts the image of the message modulo `t`, for every test modulus and up to three such
/// `g` (`-1` among them for an integer `t`): `gbfv_automorphism_into` into a dirtied
/// destination, `gbfv_automorphism_assign`, and into a narrower destination from an
/// unnormalized ciphertext. The identity, the only allowed element for a `t` that needs the
/// whole ring, takes no key. Every result records `t` and no noise estimate.
pub fn test_gbfv_automorphism<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVAutomorphismImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x16);
    let n: usize = module.n();
    let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout(n, 1), ct_layout_at(n, 1, 5 * CT_BASE2K));
    let sk = secret(module, &layout, 1);
    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let m: Vec<IBig> = pseudo_random(n, 700 + index as u64, 52);
        let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &m, CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt.encoded_k());
        let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &narrow, pt.encoded_k());
        let galois: Vec<i64> = allowed_galois(n, 2 * ptxt_mod.n());
        let keys = automorphism_keys(module, &layout, 1, &galois);
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();
        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        add_into(module, &mut twice, &ct, &ct).unwrap();
        assert!(!GLWEToBackendRef::<BE>::is_canonical(&twice));
        let check = |got: &GBFVCiphertextOwned<BE>, prepared: &GBFVPlaintextModulusPrepared<BE>, message: &[IBig], form: &str| {
            let context: String = format!("t={:?}, {form}", ptxt_mod.ptxt_mod());
            assert_eq!(got.ptxt_mod().map(|t| &**t), Some(ptxt_mod), "{context}: must record t");
            assert!(got.noise().is_none(), "{context}: keeps no noise estimate");
            assert_decrypts_to(
                ptxt_mod,
                &decrypt(module, got, prepared, &sk, CT_BASE2K).unwrap(),
                &ptxt_mod.flatten(message).unwrap(),
                &context,
            );
        };

        for g in galois.iter().copied().chain([1, 1 + 2 * n as i64]) {
            let image: Vec<IBig> = ring_automorphism(&m, g);
            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            dirty::<BE>(&mut res, 0x5A);
            automorphism_into(module, g, &mut res, &ct, &keys).unwrap();
            check(&res, &prepared, &image, &format!("g={g}, into"));

            let mut acc: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            encrypt(module, &mut acc, &pt, &prepared, &sk, &mut sources).unwrap();
            automorphism_assign(module, g, &mut acc, &keys).unwrap();
            check(&acc, &prepared, &image, &format!("g={g}, assign"));

            let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
            dirty::<BE>(&mut res_narrow, 0xA5);
            automorphism_into(module, g, &mut res_narrow, &twice, &keys).unwrap();
            check(
                &res_narrow,
                &prepared_narrow,
                &sum(&image, &image),
                &format!("g={g}, into a narrower destination from an unnormalized ciphertext"),
            );
        }
    }
}

/// An automorphism refuses, before writing: a ciphertext without a plaintext modulus, an even
/// Galois element, one that is not `1` modulo the index of the plaintext modulus, a key store
/// without its key, a destination of another rank, and an arena below its query.
pub fn test_gbfv_automorphism_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAutomorphismImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x17);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout(n, 1);
    let sk = secret(module, &layout, 1);
    // `X^32 - 2` lies in the subring of degree 16: index 32.
    let ptxt_mod: GBFVPlaintextModulus = magma_modulus();
    assert_eq!(2 * ptxt_mod.n(), 32);
    let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 1, 20), CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, &ptxt_mod, &layout, pt.encoded_k());
    let keys = automorphism_keys(module, &layout, 1, &[33, 17]);
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let bytes: usize = module.gbfv_automorphism_tmp_bytes(&layout, &layout, &keys[&33]);
    let into = |g: i64, dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, bytes: usize| {
        with_scratch::<BE, _>(bytes, |scratch| module.gbfv_automorphism_into(g, dst, a, &keys, scratch))
    };
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_automorphism_into: the ciphertext records no plaintext modulus",
        |dst| into(33, dst, &fresh, bytes),
    );
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_automorphism_into: the Galois element must be odd",
        |dst| into(34, dst, &ct, bytes),
    );
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_automorphism_into: X -> X^17 does not fix the plaintext modulus: the Galois element must be 1 modulo 32",
        |dst| into(17, dst, &ct, bytes),
    );
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_automorphism_into: no automorphism key for X -> X^65 covering the input",
        |dst| into(65, dst, &ct, bytes),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout(n, 2));
    assert_add_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_automorphism_into: ciphertext operand and destination ranks differ",
        |dst| into(33, dst, &ct, bytes),
    );
    assert_add_refused::<BE>(&mut dst, false, "gbfv_automorphism_into: scratch below its query", |dst| {
        into(33, dst, &ct, bytes - 1)
    });
    let mut acc: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(module, &mut acc, &pt, &prepared, &sk, &mut sources).unwrap();
    assert_add_refused::<BE>(
        &mut acc,
        true,
        "gbfv_automorphism_assign: X -> X^17 does not fix the plaintext modulus: the Galois element must be 1 modulo 32",
        |dst| with_scratch::<BE, _>(bytes, |scratch| module.gbfv_automorphism_assign(17, dst, &keys, scratch)),
    );
    assert_add_refused::<BE>(&mut acc, true, "gbfv_automorphism_assign: scratch below its query", |dst| {
        with_scratch::<BE, _>(bytes - 1, |scratch| module.gbfv_automorphism_assign(33, dst, &keys, scratch))
    });
}

/// Automorphisms agree on two backends, digit for digit and in their metadata: into a
/// destination of the ciphertext's precision, in place, and into a narrower one from an
/// unnormalized ciphertext. The ciphertext is encrypted and the keys generated once, on the
/// reference, and moved to the tested backend, which prepares its own: the test is independent
/// of encryption, so it runs under [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite).
pub fn test_gbfv_automorphism_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVAutomorphismImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVAutomorphismImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    /// The ciphertext and its automorphism keys, encrypted and generated on the reference.
    #[allow(clippy::type_complexity)]
    fn fixtures<BE>(
        module: &Module<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
    ) -> (GBFVCiphertextOwned<BE>, HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>)
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let layout: GLWELayout = ct_layout(n, 1);
        let sk = secret(module, &layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(0x60 + index as u8);
        let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 800 + index as u64, 52), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt.encoded_k());
        let keys = automorphism_keys_raw(module, &layout, 1, &allowed_galois(n, 2 * ptxt_mod.n()));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();
        (ct, keys)
    }

    fn images<BE>(
        module: &Module<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        ct: &GBFVCiphertextOwned<BE>,
        keys: &HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>,
    ) -> Vec<GBFVCiphertextOwned<BE>>
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVAutomorphismImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout(n, 1), ct_layout_at(n, 1, 5 * CT_BASE2K));
        let galois: Vec<i64> = allowed_galois(n, 2 * ptxt_mod.n());
        let keys = prepare_automorphism_keys(module, keys);
        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        add_into(module, &mut twice, ct, ct).unwrap();
        let mut res: Vec<GBFVCiphertextOwned<BE>> = Vec::new();
        for g in galois {
            let mut into: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            automorphism_into(module, g, &mut into, ct, &keys).unwrap();
            let mut narrow_into: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
            automorphism_into(module, g, &mut narrow_into, &twice, &keys).unwrap();
            let mut assign: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            add_into(module, &mut assign, ct, &twice).unwrap();
            automorphism_assign(module, g, &mut assign, &keys).unwrap();
            res.extend([into, narrow_into, assign]);
        }
        res
    }

    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let (ct_ref, keys_ref) = fixtures(module_ref, ptxt_mod, index);
        let ct_test: GBFVCiphertextOwned<BT> = transfer_ciphertext::<BR, BT>(module_test, &ct_ref);
        let keys_test = transfer_automorphism_keys::<BR, BT>(module_test, &keys_ref);
        let got_ref = images(module_ref, ptxt_mod, &ct_ref, &keys_ref);
        let got_test = images(module_test, ptxt_mod, &ct_test, &keys_test);
        assert_eq!(got_ref.len(), got_test.len());
        for (i, (ct_ref, ct_test)) in got_ref.iter().zip(&got_test).enumerate() {
            assert!(
                ciphertext_state::<BR>(ct_ref) == ciphertext_state::<BT>(ct_test),
                "automorphism: t={:?}, image {i}",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}

/// The characteristic `p = 2^16 + 1` of the digit removal tests, whose slots hold values
/// modulo `p^2`.
const DIGIT_P: u64 = 65_537;

/// The noise bound of the digit removal tests: the polynomial has degree at most `4B + 1 = 9`.
const DIGIT_B: usize = 2;

/// Ciphertext precision of the polynomial tests: 24 limbs of 17 bits, for depth 4 under
/// `t = p^2`.
const POLY_K: usize = 24 * CT_BASE2K;

/// The plaintext moduli of the digit removal tests: `(t0, t = t0^2, sparsity)`, `t0` of norm
/// `p = 2^16 + 1` and `t` of characteristic `p^2`, whose slots the encoder of `t0` with Hensel
/// exponent 2 reaches modulo `p^2`. BFV: `t0 = p`, `t = p^2`. GBFV: `t0 = X^32 - 2`, the Magma
/// modulus, and `t = X^64 - 4 X^32 + 4`.
fn digit_removal_moduli() -> [(&'static str, GBFVPlaintextModulus, GBFVPlaintextModulus); 2] {
    let p: i64 = DIGIT_P as i64;
    let mut squared: Vec<i64> = vec![0; 512];
    squared[0] = 4;
    squared[32] = -4;
    squared[64] = 1;
    [
        (
            "BFV, t = p^2",
            GBFVPlaintextModulus::new(&[p]).unwrap(),
            GBFVPlaintextModulus::new(&[p * p]).unwrap(),
        ),
        (
            "GBFV, t = (X^32 - 2)^2",
            magma_modulus(),
            GBFVPlaintextModulus::new(&squared).unwrap(),
        ),
    ]
}

/// The coefficients of `f`, in `[0, q)`, as their centered representatives modulo `q`.
fn centered(f: &[UBig], q: &UBig) -> Vec<IBig> {
    f.iter()
        .map(|c| {
            if c << 1 > *q {
                IBig::from(c.clone()) - IBig::from(q.clone())
            } else {
                IBig::from(c.clone())
            }
        })
        .collect()
}

/// `el f` precomputed through `ptxt_mod`, `el = 1` when absent, in an arena of exactly its
/// query.
fn prepare_polynomial<BE>(
    module: &Module<BE>,
    coeffs: &[IBig],
    el: Option<&GBFVPlaintextOwned<BE>>,
    parity: Parity,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> Result<GBFVPolynomialPrepared<BE>>
where
    BE: GBFVMulImpl + GBFVAddImpl,
    BE: GBFVPolynomialImpl,
    Module<BE>: GBFVPolynomialOps<BE>,
{
    with_scratch::<BE, _>(module.gbfv_polynomial_prepare_host_tmp_bytes(ptxt_mod), |scratch| {
        module.gbfv_polynomial_prepare_host(coeffs, el, parity, ptxt_mod, scratch)
    })
}

/// Computes `dst = f(x)`, in an arena of exactly its query.
fn evaluate_polynomial<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    x: &GBFVCiphertextOwned<BE>,
    poly: &GBFVPolynomialPrepared<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
) -> Result<()>
where
    BE: GBFVMulImpl + GBFVAddImpl,
    BE: GBFVPolynomialImpl,
    Module<BE>: GBFVPolynomialOps<BE>,
{
    with_scratch::<BE, _>(
        module.gbfv_polynomial_evaluate_tmp_bytes(&*dst, x, ptxt_mod, tsk),
        |scratch| module.gbfv_polynomial_evaluate(dst, x, poly, ptxt_mod, tsk, scratch),
    )
}

/// A digit removal case: the encoder of `t0` with Hensel exponent 2, slots `p m + e` with
/// `|e| <= B`, encrypted under `t`, the plaintext modulus prepared, a secret and a tensor key
/// covering the products, and the digit removal polynomial precomputed odd.
struct DigitRemovalCase<BE: GBFVEncodingImpl> {
    encoder: GBFVBatchEncoder<BE>,
    sparsity: usize,
    messages: Vec<u64>,
    prepared: GBFVPlaintextModulusPrepared<BE>,
    sk: GLWESecretPrepared<BE::OwnedBuf, BE>,
    tsk: GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ct: GBFVCiphertextOwned<BE>,
    f: Vec<IBig>,
    /// A ring element of random slots modulo `p^2`, to compose with `f`.
    el: GBFVPlaintextOwned<BE>,
    el_slots: Vec<UBig>,
}

fn digit_removal_case<BE>(
    module: &Module<BE>,
    t0: &GBFVPlaintextModulus,
    t: &GBFVPlaintextModulus,
    seed: u64,
    sources: &mut EncryptionSources,
) -> DigitRemovalCase<BE>
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let (plain, pt) = digit_removal_plain(module, t0, t, seed);
    let layout: GLWELayout = ct_layout_at(512, 1, POLY_K);
    let sk = secret(module, &layout, 1);
    let tsk = tensor_key(module, &layout, 1, POLY_K + plain.prepared.t_k().as_usize());
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(module, &mut ct, &pt, &plain.prepared, &sk, sources).unwrap();
    let DigitRemovalPlain {
        encoder,
        sparsity,
        messages,
        prepared,
        f,
        el,
        el_slots,
    } = plain;
    DigitRemovalCase {
        encoder,
        sparsity,
        messages,
        prepared,
        sk,
        tsk,
        ct,
        f,
        el,
        el_slots,
    }
}

/// The part of a [`DigitRemovalCase`] that needs no secret, and the plaintext it encrypts.
struct DigitRemovalPlain<BE: GBFVEncodingImpl> {
    encoder: GBFVBatchEncoder<BE>,
    sparsity: usize,
    messages: Vec<u64>,
    prepared: GBFVPlaintextModulusPrepared<BE>,
    f: Vec<IBig>,
    el: GBFVPlaintextOwned<BE>,
    el_slots: Vec<UBig>,
}

/// The plaintexts, `t` prepared and the polynomial of a [`DigitRemovalCase`] of `seed`, built
/// on `module` from host values, with the plaintext its ciphertext encrypts.
fn digit_removal_plain<BE>(
    module: &Module<BE>,
    t0: &GBFVPlaintextModulus,
    t: &GBFVPlaintextModulus,
    seed: u64,
) -> (DigitRemovalPlain<BE>, GBFVPlaintextOwned<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let p: UBig = UBig::from(DIGIT_P);
    let q: UBig = &p * &p;
    assert_eq!(*t.characteristic(), q, "t has characteristic p^2");
    let encoder: GBFVBatchEncoder<BE> = GBFVBatchEncoder::new(module, t0, 2, 9).unwrap();
    assert_eq!(*encoder.modulus(), q, "the encoder reaches the slots modulo p^2");
    let sparsity: usize = t0.n();
    let slots: usize = 512 / sparsity;
    let messages: Vec<u64> = pseudo_random(slots, seed, 16)
        .into_iter()
        .map(|m| u64::try_from(m.unsigned_abs() % UBig::from(DIGIT_P)).unwrap())
        .collect();
    let errors: Vec<IBig> = pseudo_random(slots, seed + 1, 8)
        .into_iter()
        .map(|e| IBig::from(i64::try_from(e.unsigned_abs() % UBig::from(2 * DIGIT_B + 1)).unwrap()) - DIGIT_B as i64)
        .collect();
    let values: Vec<IBig> = messages
        .iter()
        .zip(&errors)
        .map(|(&m, e)| IBig::from(DIGIT_P) * IBig::from(m) + e)
        .collect();
    let mut pt: GBFVPlaintextOwned<BE> = plaintext(module, &encoder, 512, CT_BASE2K);
    with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(512, &encoder), |scratch| {
        module.gbfv_embed_in_slots_host(&encoder, &mut pt, &values, sparsity, scratch)
    })
    .unwrap();
    let layout: GLWELayout = ct_layout_at(512, 1, POLY_K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, t, &layout, pt.encoded_k());
    let f: Vec<IBig> = centered(&lowest_digit_removal_polynomial(&p, DIGIT_B).unwrap(), &q);
    let el_values: Vec<IBig> = pseudo_random(slots, seed + 2, 40);
    let el_slots: Vec<UBig> = reduced(&el_values, &q);
    let mut el: GBFVPlaintextOwned<BE> = plaintext(module, &encoder, 512, CT_BASE2K);
    with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(512, &encoder), |scratch| {
        module.gbfv_embed_in_slots_host(&encoder, &mut el, &el_values, sparsity, scratch)
    })
    .unwrap();
    let plain = DigitRemovalPlain {
        encoder,
        sparsity,
        messages,
        prepared,
        f,
        el,
        el_slots,
    };
    (plain, pt)
}

/// Evaluating the lowest digit removal polynomial modulo `p^2`, `p = 2^16 + 1`, `B = 2`, removes
/// the lowest digit of every slot `p m + e`, `|e| <= B`, of a BFV ciphertext under `t = p^2`
/// and of a GBFV ciphertext under `t = (X^32 - 2)^2`, both of characteristic `p^2`: the slots of
/// the result are `p m` modulo `p^2`. The polynomial, of degree at most 9, is precomputed odd,
/// its coefficients flattened modulo `t` beforehand. The same polynomial plus `7`, precomputed
/// of full parity, adds the constant: the slots are `p m + 7`. Both composed with a ring
/// element `el` of random slots `s` modulo `p^2`, folded into the precomputation, give the
/// slots `s p m` and `s (p m + 7)`. Every result records `t`, has
/// no noise estimate and a positive noise budget.
pub fn test_gbfv_polynomial_digit_removal<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    BE: GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVPolynomialOps<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x18);
    let q: UBig = UBig::from(DIGIT_P) * UBig::from(DIGIT_P);
    for (index, (label, t0, t)) in digit_removal_moduli().iter().enumerate() {
        let case: DigitRemovalCase<BE> = digit_removal_case(module, t0, t, 900 + 10 * index as u64, &mut sources);
        let mut g: Vec<IBig> = case.f.clone();
        g[0] += 7;
        for (coeffs, el, parity, constant, form) in [
            (&case.f, None, Parity::Odd, 0u64, "digit removal, odd"),
            (&g, None, Parity::Full, 7, "digit removal plus 7, full parity"),
            (&case.f, Some(&case.el), Parity::Odd, 0, "el times digit removal, odd"),
            (
                &g,
                Some(&case.el),
                Parity::Full,
                7,
                "el times digit removal plus 7, full parity",
            ),
        ] {
            let context: String = format!("{label}, {form}");
            let poly: GBFVPolynomialPrepared<BE> = prepare_polynomial(module, coeffs, el, parity, &case.prepared).unwrap();
            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&case.ct);
            dirty::<BE>(&mut res, 0x5A);
            evaluate_polynomial(module, &mut res, &case.ct, &poly, &case.prepared, &case.tsk).unwrap();
            assert_eq!(res.ptxt_mod().map(|t| &**t), Some(t), "{context}: must record t");
            assert!(res.noise().is_none(), "{context}: keeps no noise estimate");
            let budget: f64 = noise_budget(module, &res, &case.sk).unwrap();
            assert!(budget > 0.0, "{context}: no noise budget left ({budget})");
            let decrypted: Vec<IBig> = decrypt(module, &res, &case.prepared, &case.sk, CT_BASE2K).unwrap();
            let want: Vec<UBig> = case
                .messages
                .iter()
                .zip(&case.el_slots)
                .map(|(&m, s)| {
                    let removed: UBig = UBig::from(DIGIT_P) * UBig::from(m) + UBig::from(constant);
                    if el.is_some() { (s * removed) % &q } else { removed % &q }
                })
                .collect();
            assert_eq!(
                retrieve(module, &case.encoder, &decrypted, case.sparsity).unwrap(),
                want,
                "{context}: the slots are not (el) (p m + {constant})"
            );
        }
    }
}

/// Precomputing a polynomial refuses a plaintext modulus not prepared, a polynomial of degree
/// below 1, coefficients that break the parity, one wider than the plaintexts the modulus
/// serves, and an `el` of another digit width; evaluating refuses a ciphertext without a plaintext modulus, a plaintext modulus
/// prepared for another layout, and a polynomial precomputed for another plaintext modulus.
pub fn test_gbfv_polynomial_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    BE: GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVPolynomialOps<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x19);
    let [(_, t0, t), (_, other_t0, other_t)] = digit_removal_moduli();
    let case: DigitRemovalCase<BE> = digit_removal_case(module, &t0, &t, 950, &mut sources);
    let refused = |coeffs: &[IBig], parity: Parity, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>, message: &str| {
        let err = prepare_polynomial(module, coeffs, None, parity, ptxt_mod)
            .err()
            .expect("refused");
        assert_eq!(err.to_string(), message);
    };
    let layout: GLWELayout = ct_layout_at(512, 1, POLY_K);
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&t.prepared_layout(&layout, case.prepared.pt_k()));
    refused(
        &case.f,
        Parity::Odd,
        &unprepared,
        "gbfv_polynomial_prepare_host: plaintext modulus not prepared",
    );
    refused(
        &[IBig::from(3)],
        Parity::Full,
        &case.prepared,
        "gbfv_polynomial_prepare_host: the polynomial must have degree at least 1",
    );
    refused(
        &case.f,
        Parity::Even,
        &case.prepared,
        "gbfv_polynomial_prepare_host: the coefficient of x^1 breaks the parity of the polynomial",
    );
    let wide: Vec<IBig> = vec![IBig::ZERO, IBig::ONE << case.prepared.pt_k().as_usize()];
    refused(
        &wide,
        Parity::Odd,
        &case.prepared,
        "gbfv_polynomial_prepare_host: a coefficient is wider than the plaintext modulus is prepared for",
    );

    let el50: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(512, 3, 20), BASE2K[1]);
    let err = prepare_polynomial(module, &case.f, Some(&el50), Parity::Odd, &case.prepared)
        .err()
        .expect("refused");
    assert_eq!(
        err.to_string(),
        "gbfv_polynomial_prepare_host: plaintext and ciphertext base2k differ"
    );

    let poly: GBFVPolynomialPrepared<BE> = prepare_polynomial(module, &case.f, None, Parity::Odd, &case.prepared).unwrap();
    let other: DigitRemovalCase<BE> = digit_removal_case(module, &other_t0, &other_t, 960, &mut sources);
    let poly_other: GBFVPolynomialPrepared<BE> =
        prepare_polynomial(module, &other.f, None, Parity::Odd, &other.prepared).unwrap();
    let evaluate =
        |dst: &mut GBFVCiphertextOwned<BE>,
         x: &GBFVCiphertextOwned<BE>,
         poly: &GBFVPolynomialPrepared<BE>,
         ptxt_mod: &GBFVPlaintextModulusPrepared<BE>| { evaluate_polynomial(module, dst, x, poly, ptxt_mod, &case.tsk) };
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_polynomial_evaluate: the ciphertext records no plaintext modulus",
        |dst| evaluate(dst, &fresh, &poly, &case.prepared),
    );
    let elsewhere: GBFVPlaintextModulusPrepared<BE> =
        prepare(module, &t, &ct_layout_at(512, 1, POLY_K - CT_BASE2K), case.prepared.pt_k());
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_polynomial_evaluate: plaintext modulus prepared for another ciphertext layout",
        |dst| evaluate(dst, &case.ct, &poly, &elsewhere),
    );
    assert_add_refused::<BE>(
        &mut dst,
        false,
        "gbfv_polynomial_evaluate: the polynomial is precomputed for another plaintext modulus",
        |dst| evaluate(dst, &case.ct, &poly_other, &case.prepared),
    );
}

/// Polynomial evaluation agrees on two backends, digit for digit and in its metadata: the
/// digit removal polynomial, composed with a ring element, evaluated at a GBFV ciphertext under
/// `t = (X^32 - 2)^2`. The ciphertext is encrypted and the tensor key generated once, on the
/// reference, and moved to the tested backend, which prepares its own: the test is independent
/// of encryption, so it runs under [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite).
pub fn test_gbfv_polynomial_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    BT: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    BR: GBFVPolynomialImpl,
    Module<BR>: GBFVEncryptionTestModule<BR> + GBFVPolynomialOps<BR>,
    BT: GBFVPolynomialImpl,
    Module<BT>: GBFVEncryptionTestModule<BT> + GBFVPolynomialOps<BT>,
{
    fn evaluated<BE>(
        module: &Module<BE>,
        ct: &GBFVCiphertextOwned<BE>,
        tsk: &GLWETensorKey<BE::OwnedBuf, i64>,
    ) -> GBFVCiphertextOwned<BE>
    where
        BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
        BE: GBFVPolynomialImpl,
        Module<BE>: GBFVEncryptionTestModule<BE> + GBFVPolynomialOps<BE>,
    {
        let [_, (_, t0, t)] = digit_removal_moduli();
        let (plain, _) = digit_removal_plain(module, &t0, &t, 970);
        let tsk = prepare_tensor_key(module, tsk);
        let poly: GBFVPolynomialPrepared<BE> =
            prepare_polynomial(module, &plain.f, Some(&plain.el), Parity::Odd, &plain.prepared).unwrap();
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(ct);
        evaluate_polynomial(module, &mut res, ct, &poly, &plain.prepared, &tsk).unwrap();
        res
    }

    // The ciphertext and the tensor key, encrypted and generated on the reference.
    let [_, (_, t0, t)] = digit_removal_moduli();
    let mut sources: EncryptionSources = EncryptionSources::new(0x70);
    let case: DigitRemovalCase<BR> = digit_removal_case(module_ref, &t0, &t, 970, &mut sources);
    // The tensor key of the case, unprepared: the same seed and layout.
    let tsk_ref = tensor_key_raw(
        module_ref,
        &ct_layout_at(512, 1, POLY_K),
        1,
        POLY_K + case.prepared.t_k().as_usize(),
    );
    let ct_test: GBFVCiphertextOwned<BT> = transfer_ciphertext::<BR, BT>(module_test, &case.ct);
    let tsk_test = transfer_tensor_key::<BR, BT>(module_test, &tsk_ref);
    assert!(
        ciphertext_state::<BR>(&evaluated(module_ref, &case.ct, &tsk_ref))
            == ciphertext_state::<BT>(&evaluated(module_test, &ct_test, &tsk_test)),
        "polynomial evaluation differs between the backends"
    );
}

/// The characteristic of the linear map tests, the Fermat prime `2^16 + 1`, `1` modulo
/// `2 * 512`, so the BFV-domain encoder of `t = p` with Hensel exponent 2 has all 512 slots
/// modulo `p^2`.
const LT_P: u64 = 65_537;

/// The BFV-domain encoder of the linear map tests: `t = p`, Hensel exponent 2, degree 512.
fn lt_encoder<BE: GBFVEncodingImpl>(module: &Module<BE>) -> GBFVBatchEncoder<BE> {
    lt_encoder_at(module, 2)
}

/// `map` precomputed at degree 512, in an arena of exactly its query.
fn precompute_linear_map<BE>(
    module: &Module<BE>,
    encoder: &GBFVBatchEncoder<BE>,
    matrix: &GBFVSparseMatrix,
    folding: Option<&[IBig]>,
    defining_modulus: Option<&GBFVPlaintextModulus>,
) -> Result<GBFVLinearMap>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearMapHostOps<BE>,
{
    precompute_linear_map_at(module, encoder, matrix, 512, folding, defining_modulus)
}

/// `map` precomputed at degree `n`, in an arena of exactly its query.
fn precompute_linear_map_at<BE>(
    module: &Module<BE>,
    encoder: &GBFVBatchEncoder<BE>,
    matrix: &GBFVSparseMatrix,
    n: usize,
    folding: Option<&[IBig]>,
    defining_modulus: Option<&GBFVPlaintextModulus>,
) -> Result<GBFVLinearMap>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearMapHostOps<BE>,
{
    with_scratch::<BE, _>(module.gbfv_linear_map_precompute_host_tmp_bytes(n, encoder), |scratch| {
        module.gbfv_linear_map_precompute_host(encoder, matrix, n, folding, defining_modulus, scratch)
    })
}

/// The Galois element of core's rotation `r` at degree `n`: `sign(r) 5^|r|` modulo `2n`.
fn rotation_galois(r: i64, n: usize) -> i64 {
    poulpy_hal::layouts::galois_element(r, 2 * n as i64)
}

/// The evaluation of `map` at the ring element `v` of a degree `n` the map's divides, in the
/// clear, as the homomorphic evaluation computes it: `sum_g sigma_g(sum_b c(b, g) sigma_b(v))`
/// over its giant and baby rotations at degree `n`, its constants embedded, modulo `p^e`.
fn evaluate_linear_map_host(map: &GBFVLinearMap, v: &[IBig]) -> Vec<IBig> {
    let q: IBig = IBig::from(map.modulus().clone());
    evaluate_linear_map_unreduced(map, v).iter().map(|c| c % &q).collect()
}

/// [`evaluate_linear_map_host`] before its reduction modulo `p^e`: the integer combination of
/// automorphic images the map stands for.
fn evaluate_linear_map_unreduced(map: &GBFVLinearMap, v: &[IBig]) -> Vec<IBig> {
    let n: usize = v.len();
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for gs in &map.transform().giant_steps {
        let mut inner: Vec<IBig> = vec![IBig::ZERO; n];
        for d in &gs.diagonals {
            let rotated: Vec<IBig> = ring_automorphism(v, rotation_galois(d.baby, n));
            inner = sum(&inner, &negacyclic_product(&embedded(&d.plaintext, n), &rotated));
        }
        res = sum(&res, &ring_automorphism(&inner, rotation_galois(gs.rot, n)));
    }
    res
}

/// The coordinate `(i, j)`, `j` modulo `order`, of core's rotation `r`, the inverse of
/// `hypercube_rotation`.
fn rotation_coordinate(r: i64, order: i64) -> (i64, i64) {
    match r {
        r if r == hypercube_rotation((1, 0)) => (1, 0),
        r if r < 0 => (1, (-r).rem_euclid(order)),
        r => (0, r.rem_euclid(order)),
    }
}

/// Whether `map` applies an automorphism `X -> X^(-5^j)`: a negative rotation.
fn uses_minus(map: &GBFVLinearMap) -> bool {
    map.transform()
        .giant_steps
        .iter()
        .flat_map(|gs| gs.diagonals.iter().map(|d| d.baby).chain([gs.rot]))
        .any(|r| r < 0)
}

/// The ring element of degree 512 whose slots, in the natural order, are `slots` repeated.
fn encode_periodic<BE>(module: &Module<BE>, encoder: &GBFVBatchEncoder<BE>, slots: &[UBig]) -> Vec<IBig>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
{
    let values: Vec<IBig> = (0..encoder.n()).map(|k| IBig::from(slots[k % slots.len()].clone())).collect();
    embed(module, encoder, &values, 1, CT_BASE2K)
        .unwrap()
        .into_iter()
        .map(IBig::from)
        .collect()
}

/// A random sparse matrix of size `dim` modulo `q`, about `density` entries per row.
fn random_sparse_matrix(dim: usize, density: usize, q: &UBig, seed: u64) -> GBFVSparseMatrix {
    let positions: Vec<IBig> = pseudo_random(dim * density, seed, 20);
    let values: Vec<IBig> = pseudo_random(dim * density, seed + 1, 40);
    GBFVSparseMatrix::from_entries(
        dim,
        q,
        positions.iter().zip(&values).enumerate().map(|(index, (pos, value))| {
            let col: usize = usize::try_from(pos.unsigned_abs() % UBig::from(dim)).unwrap();
            (index / density, col, value.clone())
        }),
    )
}

/// A precomputed linear map evaluates its matrix: for random sparse matrices of 16 and 32
/// slots, with diagonals of both signs `+-5^j`, over `p^e` of 34, 49 and 186 bits, the slots of
/// the evaluation at a random vector, extended periodically to the slots of the encoder's
/// degree, are the product of the matrix by the vector; with a folding constant, multiplied
/// slot by slot by its slots.
pub fn test_gbfv_linear_map<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearMapHostOps<BE>,
{
    for encoder in [lt_encoder(module), lt_encoder_at(module, 3), wide_encoder(module)] {
        let q: UBig = encoder.modulus().clone();
        let n: usize = encoder.n();
        for (index, dim) in [16usize, 32].into_iter().enumerate() {
            let context: String = format!("{} bits, dim={dim}", q.bit_len());
            let matrix: GBFVSparseMatrix = random_sparse_matrix(dim, 3, &q, 1000 + 10 * index as u64);
            let v: Vec<UBig> = reduced(&pseudo_random(dim, 2000 + index as u64, q.bit_len()), &q);
            let x: Vec<IBig> = encode_periodic(module, &encoder, &v);
            let mv: Vec<UBig> = matrix.apply(&v);
            let folding: Vec<IBig> = pseudo_random(64, 3000 + index as u64, 8);
            let folding_slots: Vec<UBig> = retrieve(module, &encoder, &embedded(&folding, n), 1).unwrap();
            for (fold, form) in [(None, "without folding"), (Some(folding.as_slice()), "with folding")] {
                let map: GBFVLinearMap = precompute_linear_map_at(module, &encoder, &matrix, n, fold, None).unwrap();
                assert!(uses_minus(&map), "{context}: the matrix has diagonals of -5^j");
                let got: Vec<UBig> = retrieve(module, &encoder, &evaluate_linear_map_host(&map, &x), 1).unwrap();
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

/// The linear maps of the SlotToCoeff and CoeffToSlot factors compute the two maps, for BFV
/// (`nb_slots = dim`) and GBFV (`nb_slots < dim`, with and without the cyclic shift), each
/// factor its own map and all factors in one. SlotToCoeff of a vector `v` on the slots `sp k`,
/// `sp = dim / nb_slots`, is a ring element of the subring of degree `dim` whose coefficient at
/// `sp j(k)` is `v_(sp k) / sp`, `j` [`slot_to_coeff_position`]: bit reversal, then for GBFV
/// the cyclic shift. These are all the coefficients of the subring of degree `nb_slots`; the
/// others are unspecified: the bootstrapping projects onto that subring with the scaled trace
/// after ModRaise and compensates the factor `1 / sp` with a post-multiplier folded into the
/// polynomial evaluation. CoeffToSlot of a ring element of the subring of degree `nb_slots`
/// has the coefficient at `sp j(k)` in slot `sp k` and zero in the other slots.
pub fn test_gbfv_linear_map_slot_to_coeff<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearMapHostOps<BE>,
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
                let maps: Vec<GBFVLinearMap> = group_factors(&factors, &decomposition)
                    .unwrap()
                    .iter()
                    .map(|matrix| precompute_linear_map(module, &encoder, matrix, None, None).unwrap())
                    .collect();
                let context: String = format!("dim={dim}, nb_slots={nb}, stages={decomposition:?}");
                if stc {
                    let mut v: Vec<UBig> = vec![UBig::ZERO; dim];
                    for (k, value) in reduced(&pseudo_random(nb, 4000 + index as u64, 40), &q)
                        .into_iter()
                        .enumerate()
                    {
                        v[sp * k] = value;
                    }
                    let a: Vec<IBig> = maps.iter().fold(encode_periodic(module, &encoder, &v), |x, map| {
                        evaluate_linear_map_host(map, &x)
                    });
                    for k in 0..nb {
                        let position: usize = stride * sp * slot_to_coeff_position(k, dim, nb);
                        assert_eq!(
                            reduce(&a[position], &q),
                            &v[sp * k] * &sp_inv % &q,
                            "SlotToCoeff, {context}: slot {k}"
                        );
                    }
                } else {
                    let coeffs: Vec<UBig> = reduced(&pseudo_random(nb, 5000 + index as u64, 40), &q);
                    let mut a: Vec<IBig> = vec![IBig::ZERO; 512];
                    for (i, c) in coeffs.iter().enumerate() {
                        a[stride * sp * i] = IBig::from(c.clone());
                    }
                    let x: Vec<IBig> = maps.iter().fold(a.clone(), |x, map| evaluate_linear_map_host(map, &x));
                    let got: Vec<UBig> = retrieve(module, &encoder, &x, 1).unwrap();
                    for (s, value) in got.iter().enumerate() {
                        let k: usize = s % dim;
                        let want: UBig = if k.is_multiple_of(sp) {
                            coeffs[slot_to_coeff_position(k / sp, dim, nb)].clone()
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
pub fn test_gbfv_linear_map_defining_modulus<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearMapHostOps<BE>,
{
    let encoder: GBFVBatchEncoder<BE> = lt_encoder(module);
    let q: UBig = encoder.modulus().clone();
    let matrix: GBFVSparseMatrix = random_sparse_matrix(16, 3, &q, 6000);
    let plain: GBFVLinearMap = precompute_linear_map(module, &encoder, &matrix, None, None).unwrap();
    let p_mod: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[LT_P as i64]).unwrap();
    let by_p: GBFVLinearMap = precompute_linear_map(module, &encoder, &matrix, None, Some(&p_mod)).unwrap();
    let t: GBFVPlaintextModulus = magma_modulus();
    let by_t: GBFVLinearMap = precompute_linear_map(module, &encoder, &matrix, None, Some(&t)).unwrap();
    let p: IBig = IBig::from(LT_P);
    let (a, b, c) = (plain.transform(), by_p.transform(), by_t.transform());
    assert_eq!(a.baby_steps, b.baby_steps, "one schedule");
    assert_eq!(a.baby_steps, c.baby_steps, "one schedule");
    let order: i64 = 8;
    for ((ga, gb), gc) in a.giant_steps.iter().zip(&b.giant_steps).zip(&c.giant_steps) {
        assert_eq!((ga.rot, gb.rot), (gc.rot, gc.rot));
        for ((da, db), dc) in ga.diagonals.iter().zip(&gb.diagonals).zip(&gc.diagonals) {
            assert_eq!((da.baby, db.baby), (dc.baby, dc.baby));
            for (x, y) in da.plaintext.iter().zip(&db.plaintext) {
                assert!((x - y) % &p == IBig::ZERO, "the flattening modulo p moves by multiples of p");
                assert!((y.unsigned_abs() << 1) <= UBig::from(LT_P), "flattened modulo p");
            }
            // The constant is `sigma_(g^-1 e)` of the flattened `sigma_e^-1(c_e)`, `e = g b`
            // up to the powers `5^order`.
            let (cb, cg) = (rotation_coordinate(dc.baby, order), rotation_coordinate(gc.rot, order));
            let e: i64 = rotation_galois(hypercube_rotation(((cb.0 + cg.0) % 2, (cb.1 + cg.1) % order)), 512);
            let shift: i64 = galois_inverse(e, 512) * rotation_galois(gc.rot, 512) % 1024;
            let back: Vec<IBig> = ring_automorphism(&dc.plaintext, shift);
            assert_eq!(t.flatten(&back).unwrap(), back, "flattened modulo X^32 - 2");
        }
    }
}

/// Precomputing a linear map refuses a matrix over another modulus, of a size that is not a
/// power of two at least 2 or above the ring degree, or zero; a ring degree that is not a power
/// of two at most the encoder's; a folding constant of a degree not dividing the ring degree; a
/// defining modulus outside the ring; and an arena below its query.
pub fn test_gbfv_linear_map_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearMapHostOps<BE>,
{
    let encoder: GBFVBatchEncoder<BE> = lt_encoder(module);
    let q: UBig = encoder.modulus().clone();
    let matrix: GBFVSparseMatrix = random_sparse_matrix(16, 2, &q, 7000);
    let refused = |matrix: &GBFVSparseMatrix,
                   n: usize,
                   folding: Option<&[IBig]>,
                   dm: Option<&GBFVPlaintextModulus>,
                   bytes: usize,
                   message: &str| {
        let err = with_scratch::<BE, _>(bytes, |scratch| {
            module.gbfv_linear_map_precompute_host(&encoder, matrix, n, folding, dm, scratch)
        })
        .err()
        .expect("refused");
        assert_eq!(err.to_string(), message);
    };
    let bytes: usize = module.gbfv_linear_map_precompute_host_tmp_bytes(512, &encoder);
    let other: GBFVSparseMatrix = random_sparse_matrix(16, 2, &(&q + UBig::from(2u8)), 7000);
    refused(
        &other,
        512,
        None,
        None,
        bytes,
        "gbfv linear map: the matrix is not over the encoder's p^e",
    );
    refused(
        &matrix,
        1024,
        None,
        None,
        bytes,
        "gbfv linear map: the ring degree must be a power of two at most the encoder's degree",
    );
    refused(
        &matrix,
        8,
        None,
        None,
        bytes,
        "gbfv linear map: the matrix size must be a power of two at least 2 and at most the ring degree",
    );
    refused(
        &random_sparse_matrix(12, 2, &q, 7001),
        512,
        None,
        None,
        bytes,
        "gbfv linear map: the matrix size must be a power of two at least 2 and at most the ring degree",
    );
    refused(
        &GBFVSparseMatrix::new(16, &q),
        512,
        None,
        None,
        bytes,
        "gbfv linear map: the matrix is zero",
    );
    refused(
        &matrix,
        512,
        Some(&[IBig::ONE, IBig::ONE, IBig::ONE]),
        None,
        bytes,
        "gbfv linear map: the folding constant must be of a power-of-two degree dividing the ring degree",
    );
    refused(
        &matrix,
        256,
        None,
        Some(&wide_characteristic_modulus()),
        bytes,
        "gbfv linear map: the defining modulus must live in the ring of degree n",
    );
    refused(
        &matrix,
        512,
        None,
        None,
        bytes - 1,
        "gbfv linear map: scratch below its query",
    );
}

/// The ciphertext precision of the online linear map tests: room for the noise of several
/// maps in a row.
const LT_CT_K: usize = 14 * CT_BASE2K;

/// `map` prepared for the ciphertexts of the tests' `base2k`.
fn prepare_linear_map<BE>(module: &Module<BE>, map: &GBFVLinearMap) -> GBFVLinearMapPrepared<BE>
where
    BE: Backend<ZnxWord = i64>,
    BE: GBFVLinearMapImpl,
    Module<BE>: GBFVLinearMapOps<BE>,
{
    let base2k: Base2K = Base2K(CT_BASE2K as u32);
    with_scratch::<BE, _>(module.gbfv_linear_map_prepare_host_tmp_bytes(map, base2k), |scratch| {
        module.gbfv_linear_map_prepare_host(map, base2k, scratch)
    })
    .unwrap()
}

/// `dst = map(a)`, in an arena of exactly its query, sized with the keys of `keys`.
fn apply_linear_map<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    map: &GBFVLinearMapPrepared<BE>,
    keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
) -> Result<()>
where
    BE: Backend<ZnxWord = i64>,
    BE: GBFVLinearMapImpl,
    Module<BE>: GBFVLinearMapOps<BE>,
{
    let key = keys.values().next().expect("the maps of the tests rotate");
    let bytes: usize = module.gbfv_linear_map_apply_tmp_bytes(&*dst, a, map, key);
    with_scratch::<BE, _>(bytes, |scratch| module.gbfv_linear_map_apply_into(dst, a, map, keys, scratch))
}

/// The encoder of `t = p` with Hensel exponent `e`, degree 512: all 512 slots modulo `p^e`.
fn lt_encoder_at<BE: GBFVEncodingImpl>(module: &Module<BE>, e: usize) -> GBFVBatchEncoder<BE> {
    GBFVBatchEncoder::new(module, &GBFVPlaintextModulus::new(&[LT_P as i64]).unwrap(), e, 9).unwrap()
}

/// The integer plaintext modulus `q`, the modulus of an encoder; `GBFVPlaintextModulus` takes
/// `i64` coefficients, so `q` has at most 63 bits.
fn integer_modulus(q: &UBig) -> GBFVPlaintextModulus {
    GBFVPlaintextModulus::new(&[i64::try_from(q).unwrap()]).unwrap()
}

/// A random sparse matrix of size `dim` modulo `q` whose entries all lie on the diagonals of
/// `+5^j` or, when `negative`, all on those of `-5^j`: column and row of the same parity, or
/// not.
fn one_sign_sparse_matrix(dim: usize, q: &UBig, negative: bool, seed: u64) -> GBFVSparseMatrix {
    let positions: Vec<IBig> = pseudo_random(2 * dim, seed, 20);
    let values: Vec<IBig> = pseudo_random(2 * dim, seed + 1, 40);
    GBFVSparseMatrix::from_entries(
        dim,
        q,
        positions.iter().zip(&values).enumerate().map(|(index, (pos, value))| {
            let row: usize = index / 2;
            let col: usize = usize::try_from(pos.unsigned_abs() % UBig::from(dim)).unwrap();
            let col: usize = if (col % 2 != row % 2) == negative { col } else { col ^ 1 };
            (row, col, value.clone())
        }),
    )
}

/// The online evaluation of a precomputed linear map gives the result of its evaluation in
/// the clear: for `t = p`, `t = p^2` and `t = p^3` (49 bits), the encoders' moduli, random sparse matrices of 16 and
/// 32 slots with diagonals of both signs, and matrices with diagonals of one sign only (no
/// automorphism `X -> X^(-5^j)`, or only those), each precomputed at the ciphertext degree and
/// at a quarter of it, acting through the embedding, with and without a folding constant, the decryption
/// of the map of an encryption is the clear evaluation of the map at the message modulo `t`,
/// for a message of periodic slots and a random one; for the periodic one, its slots are the
/// matrix product, multiplied by the slots of the folding constant. The result records `t` and
/// no noise estimate, and the map needs exactly the keys of its Galois elements. Under the
/// non-constant `t = 5 + X^(N/2)`, which every automorphism `X -> X^(5^j)` fixes, a map without
/// `X -> X^(-5^j)` decrypts to its clear evaluation modulo `t` as well, and so does a map over
/// `p^3` of 186 bits, its constants flattened modulo its defining modulus `p`, under `t = p`.
pub fn test_gbfv_linear_map_apply<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl,
    BE: GBFVLinearMapImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVLinearMapHostOps<BE> + GBFVLinearMapOps<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x30);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, LT_CT_K);
    let sk = secret(module, &layout, 1);
    for e in [1usize, 2, 3] {
        let encoder: GBFVBatchEncoder<BE> = lt_encoder_at(module, e);
        let q: UBig = encoder.modulus().clone();
        let t: GBFVPlaintextModulus = integer_modulus(&q);
        let matrices: [(&str, GBFVSparseMatrix, bool); 4] = [
            ("random, dim 16", random_sparse_matrix(16, 3, &q, 8000 + e as u64), true),
            ("random, dim 32", random_sparse_matrix(32, 3, &q, 8100 + e as u64), true),
            ("+5^j only", one_sign_sparse_matrix(16, &q, false, 8200 + e as u64), false),
            ("-5^j only", one_sign_sparse_matrix(16, &q, true, 8300 + e as u64), true),
        ];
        let folding: Vec<IBig> = pseudo_random(64, 8400 + e as u64, 8);
        let folding_slots: Vec<UBig> = retrieve(module, &encoder, &embedded(&folding, 512), 1).unwrap();
        for (index, (name, matrix, minus)) in matrices.iter().enumerate() {
            let dim: usize = matrix.dim();
            let v: Vec<UBig> = reduced(&pseudo_random(dim, 8500 + index as u64, 40), &q);
            let periodic: Vec<IBig> = encode_periodic(module, &encoder, &v);
            let random: Vec<IBig> = pseudo_random(n, 8600 + index as u64, 40);
            let mv: Vec<UBig> = matrix.apply(&v);
            for (map_n, fold) in [n, n / 4]
                .into_iter()
                .flat_map(|map_n| [(map_n, None), (map_n, Some(folding.as_slice()))])
            {
                let context: String = format!("t=p^{e}, {name}, map degree {map_n}, folding={}", fold.is_some());
                let map: GBFVLinearMap = precompute_linear_map_at(module, &encoder, matrix, map_n, fold, None).unwrap();
                assert_eq!(uses_minus(&map), *minus, "{context}: automorphisms X -> X^(-5^j)");
                let prepared: GBFVLinearMapPrepared<BE> = prepare_linear_map(module, &map);
                let galois: Vec<i64> = prepared.galois_elements(n);
                assert_eq!(galois, map.galois_elements(n), "{context}: one set of Galois elements");
                let keys = automorphism_keys(module, &layout, 1, &galois);
                for (message, form) in [(&periodic, "periodic slots"), (&random, "random message")] {
                    let context: String = format!("{context}, {form}");
                    let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, message, CT_BASE2K);
                    let ptxt_mod: GBFVPlaintextModulusPrepared<BE> = prepare(module, &t, &layout, pt.encoded_k());
                    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                    encrypt(module, &mut ct, &pt, &ptxt_mod, &sk, &mut sources).unwrap();
                    let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                    dirty::<BE>(&mut res, 0x5A);
                    apply_linear_map(module, &mut res, &ct, &prepared, &keys).unwrap();
                    assert_eq!(res.ptxt_mod().map(|t| &**t), Some(&t), "{context}: must record t");
                    assert!(res.noise().is_none(), "{context}: keeps no noise estimate");
                    let got: Vec<IBig> = decrypt(module, &res, &ptxt_mod, &sk, CT_BASE2K).unwrap();
                    let want: Vec<IBig> = evaluate_linear_map_host(&map, message);
                    assert_decrypts_to(&t, &got, &t.flatten(&want).unwrap(), &context);
                    if std::ptr::eq(message, &periodic) {
                        let slots: Vec<UBig> = retrieve(module, &encoder, &got, 1).unwrap();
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

    // A non-constant `t`, in the subring of degree 2: every automorphism `X -> X^(5^j)` fixes it,
    // as `5^j = 1` modulo 4, so a map without `X -> X^(-5^j)` evaluates under it.
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[5, 1]).unwrap();
    let encoder: GBFVBatchEncoder<BE> = lt_encoder_at(module, 1);
    let matrix: GBFVSparseMatrix = one_sign_sparse_matrix(16, encoder.modulus(), false, 8700);
    let folding: Vec<IBig> = pseudo_random(64, 8701, 8);
    let message: Vec<IBig> = pseudo_random(n, 8702, 40);
    let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &message, CT_BASE2K);
    let ptxt_mod: GBFVPlaintextModulusPrepared<BE> = prepare(module, &t, &layout, pt.encoded_k());
    for map_n in [n, n / 4] {
        for fold in [None, Some(folding.as_slice())] {
            let context: String = format!("t={:?}, map degree {map_n}, folding={}", t.ptxt_mod(), fold.is_some());
            let map: GBFVLinearMap = precompute_linear_map_at(module, &encoder, &matrix, map_n, fold, None).unwrap();
            let prepared: GBFVLinearMapPrepared<BE> = prepare_linear_map(module, &map);
            let keys = automorphism_keys(module, &layout, 1, &prepared.galois_elements(n));
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            encrypt(module, &mut ct, &pt, &ptxt_mod, &sk, &mut sources).unwrap();
            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            dirty::<BE>(&mut res, 0x5A);
            apply_linear_map(module, &mut res, &ct, &prepared, &keys).unwrap();
            assert_eq!(res.ptxt_mod().map(|t| &**t), Some(&t), "{context}: must record t");
            let got: Vec<IBig> = decrypt(module, &res, &ptxt_mod, &sk, CT_BASE2K).unwrap();
            // The clear evaluation modulo `p`, which only `t = p` reduces by, is taken unreduced.
            let want: Vec<IBig> = evaluate_linear_map_unreduced(&map, &message);
            assert_decrypts_to(&t, &got, &t.flatten(&want).unwrap(), &context);
        }
    }

    // A map over `p^3` of 186 bits, at the encoder's degree 64 acting through the embedding, its
    // constants flattened modulo the defining modulus `p` of 62 bits, under `t = p`.
    let encoder: GBFVBatchEncoder<BE> = wide_encoder(module);
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
    let matrix: GBFVSparseMatrix = random_sparse_matrix(16, 3, encoder.modulus(), 8800);
    let folding: Vec<IBig> = pseudo_random(64, 8801, 8);
    let message: Vec<IBig> = pseudo_random(n, 8802, 40);
    let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &message, CT_BASE2K);
    let ptxt_mod: GBFVPlaintextModulusPrepared<BE> = prepare(module, &t, &layout, pt.encoded_k());
    for fold in [None, Some(folding.as_slice())] {
        let context: String = format!("186 bits, t = p, folding={}", fold.is_some());
        let map: GBFVLinearMap = precompute_linear_map_at(module, &encoder, &matrix, encoder.n(), fold, Some(&t)).unwrap();
        let prepared: GBFVLinearMapPrepared<BE> = prepare_linear_map(module, &map);
        let keys = automorphism_keys(module, &layout, 1, &prepared.galois_elements(n));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, &ptxt_mod, &sk, &mut sources).unwrap();
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        dirty::<BE>(&mut res, 0x5A);
        apply_linear_map(module, &mut res, &ct, &prepared, &keys).unwrap();
        assert_eq!(res.ptxt_mod().map(|t| &**t), Some(&t), "{context}: must record t");
        let got: Vec<IBig> = decrypt(module, &res, &ptxt_mod, &sk, CT_BASE2K).unwrap();
        let want: Vec<IBig> = evaluate_linear_map_unreduced(&map, &message);
        assert_decrypts_to(&t, &got, &t.flatten(&want).unwrap(), &context);
    }
}

/// The online SlotToCoeff and CoeffToSlot maps, each factor its own map evaluated in turn and
/// all factors in one, give the result of the evaluation in the clear, modulo `t = p`, for
/// BFV (`nb_slots = dim`) and GBFV (`nb_slots < dim`, with and without the cyclic shift); the
/// SlotToCoeff result holds `v_(sp k) / sp` at the coefficient `sp j(k)` of the subring of
/// degree `dim`, and the CoeffToSlot result the coefficient at `sp j(k)` in slot `sp k`.
pub fn test_gbfv_linear_map_apply_slot_to_coeff<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl,
    BE: GBFVLinearMapImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVLinearMapHostOps<BE> + GBFVLinearMapOps<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x31);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, LT_CT_K);
    let sk = secret(module, &layout, 1);
    let encoder: GBFVBatchEncoder<BE> = lt_encoder_at(module, 1);
    let q: UBig = encoder.modulus().clone();
    let t: GBFVPlaintextModulus = integer_modulus(&q);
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
                let maps: Vec<GBFVLinearMap> = group_factors(&factors, &decomposition)
                    .unwrap()
                    .iter()
                    .map(|matrix| precompute_linear_map(module, &encoder, matrix, None, None).unwrap())
                    .collect();
                let prepared: Vec<GBFVLinearMapPrepared<BE>> = maps.iter().map(|map| prepare_linear_map(module, map)).collect();
                let galois: Vec<i64> = prepared
                    .iter()
                    .flat_map(|map| map.galois_elements(n))
                    .collect::<BTreeSet<i64>>()
                    .into_iter()
                    .collect();
                let keys = automorphism_keys(module, &layout, 1, &galois);
                let message: Vec<IBig> = if stc {
                    let mut v: Vec<UBig> = vec![UBig::ZERO; dim];
                    for (k, value) in reduced(&pseudo_random(nb, 9000 + index as u64, 40), &q)
                        .into_iter()
                        .enumerate()
                    {
                        v[sp * k] = value;
                    }
                    encode_periodic(module, &encoder, &v)
                } else {
                    let mut a: Vec<IBig> = vec![IBig::ZERO; n];
                    for (i, c) in pseudo_random(nb, 9100 + index as u64, 40).into_iter().enumerate() {
                        a[stride * sp * i] = c;
                    }
                    a
                };
                let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &message, CT_BASE2K);
                let ptxt_mod: GBFVPlaintextModulusPrepared<BE> = prepare(module, &t, &layout, pt.encoded_k());
                let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                encrypt(module, &mut ct, &pt, &ptxt_mod, &sk, &mut sources).unwrap();
                for map in &prepared {
                    let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                    apply_linear_map(module, &mut res, &ct, map, &keys).unwrap();
                    ct = res;
                }
                let got: Vec<IBig> = decrypt(module, &ct, &ptxt_mod, &sk, CT_BASE2K).unwrap();
                let want: Vec<IBig> = maps.iter().fold(message.clone(), |x, map| evaluate_linear_map_host(map, &x));
                assert_decrypts_to(&t, &got, &t.flatten(&want).unwrap(), &context);
                if stc {
                    let v: Vec<UBig> = retrieve(module, &encoder, &message, 1).unwrap();
                    for k in 0..nb {
                        assert_eq!(
                            reduce(&got[stride * sp * slot_to_coeff_position(k, dim, nb)], &q),
                            &v[sp * k] * sp_inv(sp) % &q,
                            "{context}: slot {k}"
                        );
                    }
                } else {
                    let slots: Vec<UBig> = retrieve(module, &encoder, &got, 1).unwrap();
                    for (s, value) in slots.iter().enumerate() {
                        let k: usize = s % dim;
                        let expected: UBig = if k.is_multiple_of(sp) {
                            reduce(&message[stride * sp * slot_to_coeff_position(k / sp, dim, nb)], &q)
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

/// The online evaluation of a linear map refuses, before writing: a ciphertext without a
/// plaintext modulus, one whose plaintext modulus an automorphism of the map does not fix, a map
/// prepared for another `base2k`, a ciphertext of a degree the map's does not divide, a key
/// store without one of its keys, and an arena below its query; the preparation refuses a
/// `base2k` of zero.
pub fn test_gbfv_linear_map_apply_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl,
    BE: GBFVLinearMapImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVLinearMapHostOps<BE> + GBFVLinearMapOps<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x32);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, LT_CT_K);
    let sk = secret(module, &layout, 1);
    let encoder: GBFVBatchEncoder<BE> = lt_encoder_at(module, 1);
    let q: UBig = encoder.modulus().clone();
    let t: GBFVPlaintextModulus = integer_modulus(&q);
    let map: GBFVLinearMap = precompute_linear_map(module, &encoder, &random_sparse_matrix(16, 3, &q, 9200), None, None).unwrap();
    let prepared: GBFVLinearMapPrepared<BE> = prepare_linear_map(module, &map);
    let galois: Vec<i64> = prepared.galois_elements(n);
    let keys = automorphism_keys(module, &layout, 1, &galois);
    let encrypted = |ptxt_mod: &GBFVPlaintextModulus, layout: &GLWELayout, sources: &mut EncryptionSources| {
        let sk = secret(module, layout, 1);
        let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(layout.n.as_usize(), 3, 20), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, layout, pt.encoded_k());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(layout);
        encrypt(module, &mut ct, &pt, &prepared, &sk, sources).unwrap();
        ct
    };
    let ct: GBFVCiphertextOwned<BE> = encrypted(&t, &layout, &mut sources);
    let bytes: usize = module.gbfv_linear_map_apply_tmp_bytes(&layout, &layout, &prepared, &keys[&galois[0]]);
    let refused = |a: &GBFVCiphertextOwned<BE>,
                   map: &GBFVLinearMapPrepared<BE>,
                   keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
                   bytes: usize,
                   message: &str| {
        let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&a.glwe_layout());
        dirty::<BE>(&mut dst, 0x3C);
        let before: Vec<IBig> = download_coeffs::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(&dst)).0;
        let err = with_scratch::<BE, _>(bytes, |scratch| {
            module.gbfv_linear_map_apply_into(&mut dst, a, map, keys, scratch)
        })
        .expect_err("refused");
        assert_eq!(err.to_string(), message);
        assert_eq!(
            download_coeffs::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(&dst)).0,
            before,
            "{message}: wrote the destination"
        );
    };
    const OP: &str = "gbfv_linear_map_apply_into";

    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused(
        &fresh,
        &prepared,
        &keys,
        bytes,
        &format!("{OP}: the ciphertext records no plaintext modulus"),
    );

    // `X^32 - 2` is fixed only by the Galois elements 1 modulo 32.
    let polynomial: GBFVCiphertextOwned<BE> = encrypted(&magma_modulus(), &layout, &mut sources);
    let g: i64 = *galois.iter().find(|&&g| g.rem_euclid(32) != 1).unwrap();
    refused(
        &polynomial,
        &prepared,
        &keys,
        bytes,
        &format!("{OP}: X -> X^{g} does not fix the plaintext modulus: the Galois element must be 1 modulo 32"),
    );

    let narrow_digits: GBFVLinearMapPrepared<BE> =
        with_scratch::<BE, _>(module.gbfv_linear_map_prepare_host_tmp_bytes(&map, Base2K(16)), |scratch| {
            module.gbfv_linear_map_prepare_host(&map, Base2K(16), scratch)
        })
        .unwrap();
    refused(
        &ct,
        &narrow_digits,
        &keys,
        bytes,
        &format!("{OP}: linear map and ciphertext base2k differ"),
    );

    let half: GBFVCiphertextOwned<BE> = encrypted(&t, &ct_layout_at(n / 2, 1, LT_CT_K), &mut sources);
    refused(
        &half,
        &prepared,
        &keys,
        bytes,
        &format!("{OP}: linear map degree must divide the ciphertext degree, not below the minimum degree"),
    );

    let conjugation: i64 = -1;
    assert!(galois.contains(&conjugation), "the map applies X -> X^-1");
    let without: HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>> = automorphism_keys(
        module,
        &layout,
        1,
        &galois.iter().copied().filter(|&g| g != conjugation).collect::<Vec<i64>>(),
    );
    refused(
        &ct,
        &prepared,
        &without,
        bytes,
        &format!("{OP}: no automorphism key for X -> X^{conjugation} covering the input"),
    );

    refused(&ct, &prepared, &keys, bytes - 1, &format!("{OP}: scratch below its query"));

    let err = with_scratch::<BE, _>(module.gbfv_linear_map_prepare_host_tmp_bytes(&map, Base2K(0)), |scratch| {
        module.gbfv_linear_map_prepare_host(&map, Base2K(0), scratch)
    })
    .err()
    .expect("refused");
    assert_eq!(err.to_string(), "gbfv_linear_map_prepare_host: base2k must be positive");
    let _ = sk;
}

/// A backend's unprepared secret.
type RawSecret<BE> = GLWESecret<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord>;
/// A backend's prepared secret.
type PreparedSecret<BE> = GLWESecretPrepared<<BE as Backend>::OwnedBuf, BE>;
/// A backend's prepared switching key.
type PreparedSwitchingKey<BE> = GLWESwitchingKeyPrepared<<BE as Backend>::OwnedBuf, BE>;
/// An unprepared switching key on `BE`.
type RawSwitchingKey<BE> = GLWESwitchingKey<<BE as Backend>::OwnedBuf, i64>;

/// A ternary secret of the degree and rank of `layout`, sampled from `seed`, and its preparation.
fn secret_pair<BE>(module: &Module<BE>, layout: &GLWELayout, seed: u8) -> (RawSecret<BE>, PreparedSecret<BE>)
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut raw = module.glwe_secret_alloc_from_infos(layout);
    module.glwe_secret_fill_ternary_hw(
        &mut raw,
        HAMMING_WEIGHT.min(layout.n.as_usize()),
        &mut Source::new([seed; 32]),
    );
    let mut sk = module.glwe_secret_prepared_alloc_from_infos(layout);
    module.glwe_secret_prepare(&mut sk, &raw);
    (raw, sk)
}

/// A switching key for the ciphertexts of `layout`, one digit per limb, covering their
/// precision, at the digit width `base2k`.
fn switching_key_layout(layout: &GLWELayout, base2k: usize) -> GLWESwitchingKeyLayout {
    GLWESwitchingKeyLayout {
        n: layout.n,
        base2k: Base2K(base2k as u32),
        dnum: Dnum(layout.k.as_usize().div_ceil(base2k) as u32),
        k_aux: TorusPrecision((base2k + layout.n.log2()) as u32),
        k_digit: TorusPrecision(base2k as u32),
        k_offset: TorusPrecision(0),
        rank_in: layout.rank,
        rank_out: layout.rank,
    }
}

/// `key` prepared, in an arena of exactly its query.
fn prepare_switching_key<BE>(module: &Module<BE>, key: &GLWESwitchingKey<BE::OwnedBuf, BE::ZnxWord>) -> PreparedSwitchingKey<BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut prepared = module.glwe_switching_key_prepared_alloc_from_infos(key);
    with_scratch::<BE, _>(module.glwe_switching_key_prepare_tmp_bytes(key), |scratch| {
        module.glwe_switching_key_prepare(&mut prepared, key, scratch)
    });
    prepared
}

/// The prepared switching key of `key_layout` from `sk_in` to `sk_out`: [`switching_key_raw`]
/// prepared.
fn switching_key<BE>(
    module: &Module<BE>,
    key_layout: &GLWESwitchingKeyLayout,
    sk_in: &RawSecret<BE>,
    sk_out: &RawSecret<BE>,
    seed: u8,
) -> PreparedSwitchingKey<BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    prepare_switching_key(module, &switching_key_raw(module, key_layout, sk_in, sk_out, seed))
}

/// The switching key of [`switching_key`], unprepared: a fixture to move to another backend.
fn switching_key_raw<BE>(
    module: &Module<BE>,
    key_layout: &GLWESwitchingKeyLayout,
    sk_in: &RawSecret<BE>,
    sk_out: &RawSecret<BE>,
    seed: u8,
) -> RawSwitchingKey<BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut key = module.glwe_switching_key_alloc_from_infos(key_layout);
    with_scratch::<BE, _>(module.glwe_switching_key_encrypt_sk_tmp_bytes(key_layout), |scratch| {
        module.glwe_switching_key_encrypt_sk(
            &mut key,
            sk_in,
            sk_out,
            &mut Source::new([seed; 32]),
            &mut Source::new([!seed; 32]),
            scratch,
        )
    });
    key
}

/// The prepared sparse-secret encapsulation keys `(dense_to_sparse, sparse_to_dense)` of the
/// dense secret `sk`, of the layouts `dense_to_sparse_layout` and `sparse_to_dense_layout`,
/// generated by CKKS ([`EncapsulationKeysLayout::generate_keys`]) with a sparse secret of
/// `hamming_weight` non-zero coefficients.
fn encapsulation_keys<BE>(
    module: &Module<BE>,
    dense_to_sparse_layout: &GLWESwitchingKeyLayout,
    sparse_to_dense_layout: &GLWESwitchingKeyLayout,
    sk: &RawSecret<BE>,
    hamming_weight: usize,
    seed: u8,
) -> (PreparedSwitchingKey<BE>, PreparedSwitchingKey<BE>)
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let (dense_to_sparse, sparse_to_dense) = encapsulation_keys_raw(
        module,
        dense_to_sparse_layout,
        sparse_to_dense_layout,
        sk,
        hamming_weight,
        seed,
    );
    (
        prepare_switching_key(module, &dense_to_sparse),
        prepare_switching_key(module, &sparse_to_dense),
    )
}

/// The encapsulation keys of [`encapsulation_keys`], unprepared: fixtures to move to another
/// backend.
fn encapsulation_keys_raw<BE>(
    module: &Module<BE>,
    dense_to_sparse_layout: &GLWESwitchingKeyLayout,
    sparse_to_dense_layout: &GLWESwitchingKeyLayout,
    sk: &RawSecret<BE>,
    hamming_weight: usize,
    seed: u8,
) -> (RawSwitchingKey<BE>, RawSwitchingKey<BE>)
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let layout: EncapsulationKeysLayout = EncapsulationKeysLayout {
        dense_to_sparse: *dense_to_sparse_layout,
        sparse_to_dense: Some(*sparse_to_dense_layout),
    };
    let (dense_to_sparse, sparse_to_dense) = with_scratch::<BE, _>(layout.generate_tmp_bytes(module, 0), |scratch| {
        layout.generate_keys(
            module,
            sk,
            hamming_weight,
            0,
            &mut Source::new([seed; 32]),
            &mut Source::new([seed ^ 0x5A; 32]),
            &mut Source::new([!seed; 32]),
            scratch,
        )
    })
    .expect("valid encapsulation key parameters");
    let sparse_to_dense = sparse_to_dense.expect("the layout has a sparse-to-dense key");
    (dense_to_sparse, sparse_to_dense)
}

/// Switches `a` into `dst` with `key`, in an arena of exactly its query.
fn keyswitch_into<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    key: &PreparedSwitchingKey<BE>,
) -> Result<()>
where
    BE: GBFVKeyswitchImpl,
{
    let bytes: usize = module.gbfv_keyswitch_tmp_bytes(&*dst, a, key);
    with_scratch::<BE, _>(bytes, |scratch| {
        module.gbfv_keyswitch_into(dst, a, &key.to_backend_ref(), scratch)
    })
}

/// Switches `dst` in place with `key`, in an arena of exactly its query.
fn keyswitch_assign<BE>(module: &Module<BE>, dst: &mut GBFVCiphertextOwned<BE>, key: &PreparedSwitchingKey<BE>) -> Result<()>
where
    BE: GBFVKeyswitchImpl,
{
    let bytes: usize = module.gbfv_keyswitch_tmp_bytes(&*dst, &*dst, key);
    with_scratch::<BE, _>(bytes, |scratch| {
        module.gbfv_keyswitch_assign(dst, &key.to_backend_ref(), scratch)
    })
}

/// `gbfv_keyswitch_into` and `gbfv_keyswitch_assign` move a ciphertext of `m` under `t` from one
/// secret to another, into a destination of the same and of a lower precision, for the Magma
/// binomial and an integer `t`, the in-place form giving the bits of the out-of-place one on a
/// copy of the input; with the sparse-secret encapsulation keys of CKKS, a ciphertext switched to
/// the sparse secret at a small precision and back decrypts to `m` under the dense secret. The
/// result records `t`.
pub fn test_gbfv_keyswitch<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVKeyswitchImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x71);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout(n, 1);
    let narrow: GLWELayout = ct_layout_at(n, 1, 4 * CT_BASE2K);
    let (raw_in, sk_in) = secret_pair(module, &layout, 1);
    let (raw_out, sk_out) = secret_pair(module, &layout, 2);
    let key = switching_key(module, &switching_key_layout(&layout, CT_BASE2K), &raw_in, &raw_out, 3);
    let narrow_key: GLWESwitchingKeyLayout = switching_key_layout(&narrow, CT_BASE2K);
    let (dense_to_sparse, sparse_to_dense) = encapsulation_keys(module, &narrow_key, &narrow_key, &raw_in, 32.min(n / 4), 4);

    let moduli: [GBFVPlaintextModulus; 2] = [magma_modulus(), GBFVPlaintextModulus::new(&[-7]).unwrap()];
    for (index, t) in moduli.iter().enumerate() {
        let context: String = format!("t={:?}", t.ptxt_mod());
        let (pt, flat) = flattened_plaintext(module, t, &pseudo_random(n, index as u64, 52));
        let prepared = prepare(module, t, &layout, pt.encoded_k());
        let prepared_narrow = prepare(module, t, &narrow, pt.encoded_k());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, &prepared, &sk_in, &mut sources).unwrap();
        let expected: Vec<IBig> = embedded(&flat, n);

        let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        dirty::<BE>(&mut dst, 0x3C);
        keyswitch_into(module, &mut dst, &ct, &key).unwrap();
        assert_eq!(dst.ptxt_mod().map(|t| &**t), Some(t), "{context}: must record t");
        let decrypted: Vec<IBig> = decrypt(module, &dst, &prepared, &sk_out, CT_BASE2K).unwrap();
        assert_decrypts_to(t, &decrypted, &expected, &format!("{context}: into"));

        let mut low: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        keyswitch_into(module, &mut low, &ct, &key).unwrap();
        let decrypted: Vec<IBig> = decrypt(module, &low, &prepared_narrow, &sk_out, CT_BASE2K).unwrap();
        assert_decrypts_to(t, &decrypted, &expected, &format!("{context}: into a lower precision"));

        // The in-place form on an exact copy of the input gives the bits of the out-of-place one.
        let mut in_place: GBFVCiphertextOwned<BE> = copy_ciphertext(module, &ct);
        keyswitch_assign(module, &mut in_place, &key).unwrap();
        assert!(
            ciphertext_state::<BE>(&in_place) == ciphertext_state::<BE>(&dst),
            "{context}: the in-place switch differs from the out-of-place one"
        );

        // Encapsulation: to the sparse secret at the small precision, then back to the dense one.
        let mut sparse: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        keyswitch_into(module, &mut sparse, &ct, &dense_to_sparse).unwrap();
        keyswitch_assign(module, &mut sparse, &sparse_to_dense).unwrap();
        let decrypted: Vec<IBig> = decrypt(module, &sparse, &prepared_narrow, &sk_in, CT_BASE2K).unwrap();
        assert_decrypts_to(t, &decrypted, &expected, &format!("{context}: encapsulation round trip"));
    }
}

/// `gbfv_keyswitch_into` and `gbfv_keyswitch_assign` refuse, leaving the destination unchanged, a
/// ciphertext that records no plaintext modulus, a destination of another rank, a key that does
/// not cover the input or of another degree, `base2k` or rank, and an arena below the query.
pub fn test_gbfv_keyswitch_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVKeyswitchImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x72);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout(n, 1);
    let (raw_in, sk_in) = secret_pair(module, &layout, 1);
    let (raw_out, _) = secret_pair(module, &layout, 2);
    let key = switching_key(module, &switching_key_layout(&layout, CT_BASE2K), &raw_in, &raw_out, 3);
    let t: GBFVPlaintextModulus = magma_modulus();
    let (pt, _) = flattened_plaintext(module, &t, &pseudo_random(n, 1, 52));
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(
        module,
        &mut ct,
        &pt,
        &prepare(module, &t, &layout, pt.encoded_k()),
        &sk_in,
        &mut sources,
    )
    .unwrap();

    let refused = |dst: &mut GBFVCiphertextOwned<BE>,
                   a: Option<&GBFVCiphertextOwned<BE>>,
                   key: &PreparedSwitchingKey<BE>,
                   bytes: Option<usize>,
                   message: &str| {
        dirty::<BE>(dst, 0x3C);
        let before = ciphertext_state::<BE>(dst);
        let err = match a {
            Some(a) => {
                let bytes: usize = bytes.unwrap_or_else(|| module.gbfv_keyswitch_tmp_bytes(&*dst, a, key));
                with_scratch::<BE, _>(bytes, |scratch| {
                    module.gbfv_keyswitch_into(dst, a, &key.to_backend_ref(), scratch)
                })
            }
            None => {
                let bytes: usize = bytes.unwrap_or_else(|| module.gbfv_keyswitch_tmp_bytes(&*dst, &*dst, key));
                with_scratch::<BE, _>(bytes, |scratch| {
                    module.gbfv_keyswitch_assign(dst, &key.to_backend_ref(), scratch)
                })
            }
        }
        .unwrap_err();
        assert_eq!(err.to_string(), message);
        assert!(
            ciphertext_state::<BE>(dst) == before,
            "{message}: a refused call wrote the destination"
        );
    };

    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused(
        &mut dst,
        Some(&fresh),
        &key,
        None,
        "gbfv_keyswitch_into: the ciphertext records no plaintext modulus",
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout(n, 2));
    refused(
        &mut rank2,
        Some(&ct),
        &key,
        None,
        "gbfv_keyswitch_into: ciphertext operand and destination ranks differ",
    );
    let short = switching_key(
        module,
        &switching_key_layout(&ct_layout_at(n, 1, 2 * CT_BASE2K), CT_BASE2K),
        &raw_in,
        &raw_out,
        5,
    );
    refused(
        &mut dst,
        Some(&ct),
        &short,
        None,
        "gbfv_keyswitch_into: the switching key does not cover the input",
    );
    let other_base2k = switching_key(module, &switching_key_layout(&layout, CT_BASE2K - 1), &raw_in, &raw_out, 6);
    refused(
        &mut dst,
        Some(&ct),
        &other_base2k,
        None,
        "gbfv_keyswitch_into: switching key and ciphertext base2k differ",
    );
    // The query of a mismatched key is not defined: these refusals run on the budget of the valid
    // key, as the key check comes before the scratch check.
    let valid_bytes: usize = module.gbfv_keyswitch_tmp_bytes(&dst, &ct, &key);
    let half_layout: GLWELayout = ct_layout(n / 2, 1);
    let (half_in, _) = secret_pair(module, &half_layout, 7);
    let (half_out, _) = secret_pair(module, &half_layout, 8);
    let half_key = switching_key(module, &switching_key_layout(&half_layout, CT_BASE2K), &half_in, &half_out, 9);
    refused(
        &mut dst,
        Some(&ct),
        &half_key,
        Some(valid_bytes),
        "gbfv_keyswitch_into: switching key and ciphertext degrees differ",
    );
    let rank2_layout: GLWELayout = ct_layout(n, 2);
    let (rank2_in, _) = secret_pair(module, &rank2_layout, 10);
    let (rank2_out, _) = secret_pair(module, &rank2_layout, 11);
    let rank2_key = switching_key(
        module,
        &switching_key_layout(&rank2_layout, CT_BASE2K),
        &rank2_in,
        &rank2_out,
        12,
    );
    refused(
        &mut dst,
        Some(&ct),
        &rank2_key,
        Some(valid_bytes),
        "gbfv_keyswitch_into: switching key and ciphertext ranks differ",
    );
    let bytes: usize = module.gbfv_keyswitch_tmp_bytes(&dst, &ct, &key);
    refused(
        &mut dst,
        Some(&ct),
        &key,
        Some(bytes - 1),
        "gbfv_keyswitch_into: scratch below its query",
    );
    let mut unrecorded: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let err = with_scratch::<BE, _>(module.gbfv_keyswitch_tmp_bytes(&unrecorded, &unrecorded, &key), |scratch| {
        module.gbfv_keyswitch_assign(&mut unrecorded, &key.to_backend_ref(), scratch)
    })
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        "gbfv_keyswitch_assign: the ciphertext records no plaintext modulus"
    );
    refused(
        &mut dst,
        None,
        &short,
        None,
        "gbfv_keyswitch_assign: the switching key does not cover the input",
    );
}

/// Overwrites the digits of `ct`, column by column and limb by limb as [`ciphertext_digits`]
/// lists them, and leaves its metadata.
fn upload_ciphertext_digits<BE: Backend<ZnxWord = i64>>(ct: &mut GBFVCiphertextOwned<BE>, digits: &[Vec<i64>]) {
    let mut view = GLWEToBackendMut::<BE>::to_backend_mut(ct);
    let (n, cols, size): (usize, usize, usize) = (view.n().as_usize(), view.data().cols(), view.data().size());
    let mut host: VecZnx<_, i64> = VecZnx::from_data(
        poulpy_hal::alloc_aligned::<u8>(VecZnx::<&[u8], i64>::bytes_of(n, cols, size)),
        n,
        cols,
        size,
    );
    for col in 0..cols {
        for limb in 0..size {
            host.at_mut(col, limb).copy_from_slice(&digits[col * size + limb]);
        }
    }
    BE::copy_host_to_view(view.data_mut().data_mut(), host.data().as_ref());
}

/// Digits of a ciphertext of `cols` columns and `size` limbs of `base2k` bits at degree `n`:
/// pseudo-random balanced digits from `seed`, with the extremal digits `-2^(base2k - 1)` and
/// `2^(base2k - 1) - 1` and zero on the first coefficients of every limb.
fn random_digits(n: usize, cols: usize, size: usize, base2k: usize, seed: u64) -> Vec<Vec<i64>> {
    let half: i64 = 1 << (base2k - 1);
    (0..cols * size)
        .map(|row| {
            let mut limb: Vec<i64> = pseudo_random(n, seed * 1000 + row as u64, base2k)
                .into_iter()
                .map(|x| i64::try_from(x.rem_euclid(&IBig::from(2 * half))).unwrap() - half)
                .collect();
            limb[0] = -half;
            limb[1] = half - 1;
            limb[2] = 0;
            limb
        })
        .collect()
}

/// The host model of the rounding to the grid `(1 / m) Z`, on the digits of a ciphertext as
/// [`ciphertext_digits`] lists them: each coefficient `X / 2^W` of `a` becomes the nearest
/// multiple `y / m` of `1 / m`, `y` taken in `[-m/2, m/2)`, then `y / m` at `res_k` bits, in the
/// balanced digits of `res_size` limbs of `res_base2k` bits.
fn round_to_grid_model(
    a: &[Vec<i64>],
    cols: usize,
    a_base2k: usize,
    m: &UBig,
    res_base2k: usize,
    res_k: usize,
    res_size: usize,
) -> Vec<Vec<i64>> {
    let a_size: usize = a.len() / cols;
    let n: usize = a[0].len();
    let m: IBig = IBig::from(m.clone());
    let round = |num: IBig, den: &IBig| -> IBig { ((num << 1) + den).div_euclid(&(den << 1)) };
    let mut res: Vec<Vec<i64>> = vec![vec![0; n]; cols * res_size];
    for col in 0..cols {
        for i in 0..n {
            let x: IBig = (0..a_size).fold(IBig::ZERO, |acc, l| (acc << a_base2k) + IBig::from(a[col * a_size + l][i]));
            let mut y: IBig = round(&m * x, &(IBig::ONE << (a_base2k * a_size)));
            y = IBig::from(y.rem_euclid(&m));
            if IBig::from(2) * &y >= m {
                y -= &m;
            }
            let mut value: IBig = round(y << res_k, &m) << (res_base2k * res_size - res_k);
            for l in (0..res_size).rev() {
                let base: IBig = IBig::ONE << res_base2k;
                let half: IBig = IBig::ONE << (res_base2k - 1);
                let digit: IBig = IBig::from((&value + &half).rem_euclid(&base)) - &half;
                value = (value - &digit) >> res_base2k;
                res[col * res_size + l][i] = i64::try_from(digit).unwrap();
            }
        }
    }
    res
}

/// The integer plaintext moduli `M` of the grid tests: `p` and `p^2` for `p = 2^16 + 1`, and
/// `p^2` and `p^3`, of 124 and 186 bits, for `p = 29 * 2^57 + 1`.
fn grid_moduli() -> Vec<Arc<GBFVPlaintextModulus>> {
    let small: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
    let wide: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
    let cube: GBFVPlaintextModulus = GBFVPlaintextModulus::from_coeffs(vec![IBig::from(wide.characteristic().pow(3))]).unwrap();
    vec![
        Arc::new(small.clone()),
        Arc::new(small.square().unwrap()),
        Arc::new(wide.square().unwrap()),
        Arc::new(cube),
    ]
}

/// Rounds `a` to the grid of `grid` into `dst`, in an arena of exactly its query.
fn round_to_grid<BE: GBFVGridImpl>(
    module: &Module<BE>,
    grid: &GBFVGrid<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
) -> Result<()> {
    let bytes: usize = module.gbfv_round_to_grid_tmp_bytes(dst.n().as_usize(), grid);
    with_scratch::<BE, _>(bytes, |scratch| module.gbfv_round_to_grid(grid, dst, a, scratch))
}

/// `gbfv_round_to_grid` matches the host model on pseudo-random and extremal digits, for `M` of
/// 17 to 186 bits, both digit widths, a destination of whole limbs and one with a partial last
/// limb, and ranks 1 and 2; the result is canonical, has no noise estimate and records the
/// grid's modulus; the input is unchanged.
pub fn test_gbfv_round_to_grid<BE>(module: &Module<BE>)
where
    BE: GBFVGridImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let n: usize = module.n();
    let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[65_537]).unwrap());
    for (index, modulus) in grid_moduli().iter().enumerate() {
        let grid: GBFVGrid<BE> = GBFVGrid::new(module, modulus).unwrap();
        assert!(
            Arc::ptr_eq(grid.modulus(), modulus),
            "the grid keeps the instance of its modulus"
        );
        for base2k in BASE2K {
            for rank in [1, 2] {
                let a_layout: GLWELayout = GLWELayout {
                    n: n.into(),
                    base2k: base2k.into(),
                    k: (2 * base2k).into(),
                    rank: Rank(rank),
                };
                for res_k in [8 * base2k, 8 * base2k - 5] {
                    let context: String = format!("M={}, base2k={base2k}, rank={rank}, k={res_k}", modulus.characteristic());
                    let res_layout: GLWELayout = GLWELayout {
                        k: res_k.into(),
                        ..a_layout
                    };
                    let cols: usize = rank as usize + 1;
                    let mut a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&a_layout);
                    let digits: Vec<Vec<i64>> = random_digits(n, cols, a.size(), base2k, index as u64 * 10 + rank as u64);
                    upload_ciphertext_digits::<BE>(&mut a, &digits);
                    a.set_ptxt_mod(t.clone());
                    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&res_layout);
                    dirty::<BE>(&mut dst, 0x5A);
                    round_to_grid(module, &grid, &mut dst, &a).unwrap();
                    let expected: Vec<Vec<i64>> =
                        round_to_grid_model(&digits, cols, base2k, modulus.characteristic(), base2k, res_k, dst.size());
                    assert!(ciphertext_digits::<BE>(&dst) == expected, "{context}: digits");
                    assert!(ciphertext_digits::<BE>(&a) == digits, "{context}: the input changed");
                    assert!(GLWEToBackendRef::<BE>::is_canonical(&dst), "{context}: canonical");
                    assert!(dst.noise().is_none(), "{context}: no noise estimate");
                    assert!(
                        dst.ptxt_mod().is_some_and(|recorded| Arc::ptr_eq(recorded, modulus)),
                        "{context}: must record the grid's modulus"
                    );
                }
            }
        }
    }
}

/// A ciphertext of `m` under the integer `p`, rounded to the grid of `p^2`, decrypts under `p^2`
/// to `p m + e'`, and rounded to the grid of `p`, under `p` to `m + e'`, `e'` the rounding errors
/// times the secret, small: the multiple of the grid's modulus that the phase carries vanishes.
/// For `p = 2^16 + 1` and `p = 29 * 2^57 + 1`, the input `log2(p^2)` bits and four limbs wide,
/// as the rounding multiplies its error by `M`.
pub fn test_gbfv_round_to_grid_decrypts<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVGridImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x81);
    let n: usize = module.n();
    let out_layout: GLWELayout = ct_layout_at(n, 1, 14 * CT_BASE2K);
    let sk = secret(module, &out_layout, 1);
    // The rounding errors are at most 1/2 per coefficient, times a secret of `HAMMING_WEIGHT`
    // ternary coefficients.
    let bound: UBig = UBig::from(HAMMING_WEIGHT as u64 / 2 + 1);
    for p in [65_537i64, 4_179_340_454_199_820_289] {
        let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[p]).unwrap());
        // The rounding multiplies the error of the input by `M`: the input holds four limbs past
        // `p^2`, so that it stays far below `1 / 2`.
        let in_layout: GLWELayout = ct_layout_at(
            n,
            1,
            (t.square().unwrap().characteristic().bit_len() / CT_BASE2K + 4) * CT_BASE2K,
        );
        let (pt, flat) = flattened_plaintext(module, &t, &pseudo_random(n, p as u64 % 97, 52));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&in_layout);
        encrypt(
            module,
            &mut ct,
            &pt,
            &prepare(module, &t, &in_layout, pt.encoded_k()),
            &sk,
            &mut sources,
        )
        .unwrap();
        for (modulus, scale) in [(Arc::new(t.square().unwrap()), IBig::from(p)), (t.clone(), IBig::ONE)] {
            let m: IBig = IBig::from(modulus.characteristic().clone());
            let context: String = format!("p={p}, M={m}");
            let grid: GBFVGrid<BE> = GBFVGrid::new(module, &modulus).unwrap();
            let mut raised: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&out_layout);
            round_to_grid(module, &grid, &mut raised, &ct).unwrap();
            let prepared = prepare(module, &modulus, &out_layout, TorusPrecision((m.bit_len() + 2) as u32));
            let decrypted: Vec<IBig> = decrypt(module, &raised, &prepared, &sk, CT_BASE2K).unwrap();
            for (i, (got, want)) in decrypted.iter().zip(&flat).enumerate() {
                let error: IBig = IBig::from((got - &scale * want + (&m >> 1)).rem_euclid(&m)) - (&m >> 1);
                assert!((&error).unsigned_abs() <= bound, "{context}: coefficient {i} off by {error}");
            }
        }
    }
}

/// `gbfv_round_to_grid` refuses, leaving the destination unchanged, a ciphertext that records no
/// plaintext modulus and a destination of another rank, degree or digit width; a grid of a
/// modulus that is not an integer is refused.
pub fn test_gbfv_round_to_grid_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVGridImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    const OP: &str = "gbfv_round_to_grid";
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, 2 * CT_BASE2K);
    assert_eq!(
        GBFVGrid::<BE>::new(module, &Arc::new(magma_modulus()))
            .err()
            .unwrap()
            .to_string(),
        "grid: the modulus must be an integer"
    );
    let grid: GBFVGrid<BE> = GBFVGrid::new(module, &grid_moduli()[1]).unwrap();
    let refused = |dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, message: &str| {
        dirty::<BE>(dst, 0x3C);
        let before = ciphertext_state::<BE>(dst);
        assert_eq!(
            round_to_grid(module, &grid, dst, a).unwrap_err().to_string(),
            format!("{OP}: {message}")
        );
        assert!(
            ciphertext_state::<BE>(dst) == before,
            "{message}: a refused call wrote the destination"
        );
    };
    let mut a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused(&mut dst, &a, "the ciphertext records no plaintext modulus");
    a.set_ptxt_mod(Arc::new(GBFVPlaintextModulus::new(&[65_537]).unwrap()));
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout_at(n, 2, 2 * CT_BASE2K));
    refused(&mut rank2, &a, "ciphertext operand and destination ranks differ");
    let mut half: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout_at(n / 2, 1, 2 * CT_BASE2K));
    refused(
        &mut half,
        &a,
        "ciphertext operand and destination degrees differ or exceed the module degree",
    );
    let mut base2k16: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&GLWELayout {
        base2k: Base2K(16),
        ..layout
    });
    refused(&mut base2k16, &a, "ciphertext operand and destination base2k differ");
}

/// The rounding to a grid gives the same digits on both backends, from the same input digits,
/// for every grid modulus, both digit widths and a destination with a partial last limb.
pub fn test_gbfv_round_to_grid_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVGridImpl,
    BT: GBFVGridImpl,
{
    let n: usize = module_ref.n().min(module_test.n());
    let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[65_537]).unwrap());
    for (index, modulus) in grid_moduli().iter().enumerate() {
        let grid_ref: GBFVGrid<BR> = GBFVGrid::new(module_ref, modulus).unwrap();
        let grid_test: GBFVGrid<BT> = GBFVGrid::new(module_test, modulus).unwrap();
        for base2k in BASE2K {
            let a_layout: GLWELayout = GLWELayout {
                n: n.into(),
                base2k: base2k.into(),
                k: (2 * base2k).into(),
                rank: Rank(1),
            };
            let res_layout: GLWELayout = GLWELayout {
                k: (8 * base2k - 5).into(),
                ..a_layout
            };
            let mut a_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&a_layout);
            let mut a_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&a_layout);
            let digits: Vec<Vec<i64>> = random_digits(n, 2, a_ref.size(), base2k, 100 + index as u64);
            upload_ciphertext_digits::<BR>(&mut a_ref, &digits);
            upload_ciphertext_digits::<BT>(&mut a_test, &digits);
            a_ref.set_ptxt_mod(t.clone());
            a_test.set_ptxt_mod(t.clone());
            let mut res_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&res_layout);
            let mut res_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&res_layout);
            round_to_grid(module_ref, &grid_ref, &mut res_ref, &a_ref).unwrap();
            round_to_grid(module_test, &grid_test, &mut res_test, &a_test).unwrap();
            assert!(
                ciphertext_state::<BR>(&res_ref) == ciphertext_state::<BT>(&res_test),
                "M={}, base2k={base2k}: the backends differ",
                modulus.characteristic()
            );
        }
    }
}

/// Runs the inner product of `a` into `dst` on `grid` at the sparse precision `sparse_k`, in an
/// arena of `bytes`, or of exactly its query.
#[allow(clippy::too_many_arguments)]
fn inner_product<BE: GBFVInnerProductImpl>(
    module: &Module<BE>,
    grid: &GBFVGrid<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    sparse_k: usize,
    dense_to_sparse: &PreparedSwitchingKey<BE>,
    sparse_to_dense: &PreparedSwitchingKey<BE>,
    bytes: Option<usize>,
) -> Result<()> {
    let sparse_k: TorusPrecision = TorusPrecision(sparse_k as u32);
    let bytes: usize =
        bytes.unwrap_or_else(|| module.gbfv_inner_product_tmp_bytes(&*dst, a, grid, sparse_k, dense_to_sparse, sparse_to_dense));
    with_scratch::<BE, _>(bytes, |scratch| {
        module.gbfv_inner_product(
            grid,
            dst,
            a,
            sparse_k,
            &dense_to_sparse.to_backend_ref(),
            &sparse_to_dense.to_backend_ref(),
            scratch,
        )
    })
}

/// The sparse precision of the inner product for the BFV modulus `p`: four limbs past `p^2`, as
/// the rounding multiplies the error of the sparse ciphertext by `M <= p^2`.
fn inner_product_sparse_k(p: &GBFVPlaintextModulus) -> usize {
    (p.square().unwrap().characteristic().bit_len() / CT_BASE2K + 4) * CT_BASE2K
}

/// The inner product of a ciphertext of `m` under the BFV modulus `p`, with the sparse-secret
/// encapsulation keys of CKKS, decrypts under `p^2` to `p m + e'` on the grid of `p^2` and under
/// `p` to `m + e'` on the grid of `p`, `|e'| <= h / 2 + 2` for a sparse secret of `h` non-zero
/// coefficients: the rounding errors times the sparse secret, the error of the switches being
/// negligible. For `p = 2^16 + 1` and `p = 29 * 2^57 + 1`; the result records the grid's
/// modulus.
pub fn test_gbfv_inner_product<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVInnerProductImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x91);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, 14 * CT_BASE2K);
    let (raw, sk) = secret_pair(module, &layout, 1);
    let hamming_weight: usize = 32.min(n / 4);
    let bound: UBig = UBig::from(hamming_weight / 2 + 2);
    for p in [65_537i64, 4_179_340_454_199_820_289] {
        let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[p]).unwrap());
        let sparse_k: usize = inner_product_sparse_k(&t);
        let (dense_to_sparse, sparse_to_dense) = encapsulation_keys(
            module,
            &switching_key_layout(&ct_layout_at(n, 1, sparse_k), CT_BASE2K),
            &switching_key_layout(&layout, CT_BASE2K),
            &raw,
            hamming_weight,
            5,
        );
        let (pt, flat) = flattened_plaintext(module, &t, &pseudo_random(n, p as u64 % 89, 52));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(
            module,
            &mut ct,
            &pt,
            &prepare(module, &t, &layout, pt.encoded_k()),
            &sk,
            &mut sources,
        )
        .unwrap();
        for (modulus, scale) in [(Arc::new(t.square().unwrap()), IBig::from(p)), (t.clone(), IBig::ONE)] {
            let m: IBig = IBig::from(modulus.characteristic().clone());
            let context: String = format!("p={p}, M={m}");
            let grid: GBFVGrid<BE> = GBFVGrid::new(module, &modulus).unwrap();
            let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            dirty::<BE>(&mut dst, 0x5A);
            inner_product(
                module,
                &grid,
                &mut dst,
                &ct,
                sparse_k,
                &dense_to_sparse,
                &sparse_to_dense,
                None,
            )
            .unwrap();
            assert!(
                dst.ptxt_mod().is_some_and(|recorded| Arc::ptr_eq(recorded, &modulus)),
                "{context}: must record the grid's modulus"
            );
            let prepared = prepare(module, &modulus, &layout, TorusPrecision((m.bit_len() + 2) as u32));
            let decrypted: Vec<IBig> = decrypt(module, &dst, &prepared, &sk, CT_BASE2K).unwrap();
            for (i, (got, want)) in decrypted.iter().zip(&flat).enumerate() {
                let error: IBig = IBig::from((got - &scale * want + (&m >> 1)).rem_euclid(&m)) - (&m >> 1);
                assert!((&error).unsigned_abs() <= bound, "{context}: coefficient {i} off by {error}");
            }
        }
    }
}

/// `gbfv_inner_product` refuses, before writing the destination: a ciphertext that records no
/// plaintext modulus or one whose powers do not give the grid's modulus, a zero sparse
/// precision, a dense-to-sparse key that does not cover the sparse ciphertext, a sparse-to-dense
/// key that does not cover the destination, a destination of another rank and an arena below
/// the query.
pub fn test_gbfv_inner_product_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVInnerProductImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    const OP: &str = "gbfv_inner_product";
    let mut sources: EncryptionSources = EncryptionSources::new(0x92);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, 8 * CT_BASE2K);
    let (raw, sk) = secret_pair(module, &layout, 1);
    let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[65_537]).unwrap());
    let sparse_k: usize = inner_product_sparse_k(&t);
    let sparse_key: GLWESwitchingKeyLayout = switching_key_layout(&ct_layout_at(n, 1, sparse_k), CT_BASE2K);
    let dense_key: GLWESwitchingKeyLayout = switching_key_layout(&layout, CT_BASE2K);
    let (dense_to_sparse, sparse_to_dense) = encapsulation_keys(module, &sparse_key, &dense_key, &raw, 16, 6);
    let grid: GBFVGrid<BE> = GBFVGrid::new(module, &Arc::new(t.square().unwrap())).unwrap();
    let (pt, _) = flattened_plaintext(module, &t, &pseudo_random(n, 3, 52));
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(
        module,
        &mut ct,
        &pt,
        &prepare(module, &t, &layout, pt.encoded_k()),
        &sk,
        &mut sources,
    )
    .unwrap();

    let refused = |dst: &mut GBFVCiphertextOwned<BE>,
                   a: &GBFVCiphertextOwned<BE>,
                   grid: &GBFVGrid<BE>,
                   sparse_k: usize,
                   keys: (&PreparedSwitchingKey<BE>, &PreparedSwitchingKey<BE>),
                   bytes: Option<usize>,
                   message: &str| {
        dirty::<BE>(dst, 0x3C);
        let before = ciphertext_state::<BE>(dst);
        let err = inner_product(module, grid, dst, a, sparse_k, keys.0, keys.1, bytes).unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert!(
            ciphertext_state::<BE>(dst) == before,
            "{message}: a refused call wrote the destination"
        );
    };
    let keys = (&dense_to_sparse, &sparse_to_dense);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused(
        &mut dst,
        &fresh,
        &grid,
        sparse_k,
        keys,
        None,
        "the ciphertext records no plaintext modulus",
    );
    let wide: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap());
    let other: GBFVGrid<BE> = GBFVGrid::new(module, &Arc::new(wide.square().unwrap())).unwrap();
    refused(
        &mut dst,
        &ct,
        &other,
        sparse_k,
        keys,
        None,
        "the grid's modulus must be p or p^2, p the integer plaintext modulus of the ciphertext",
    );
    refused(&mut dst, &ct, &grid, 0, keys, None, "the sparse precision must be positive");
    refused(
        &mut dst,
        &ct,
        &grid,
        sparse_k + CT_BASE2K,
        keys,
        None,
        "the switching key does not cover the input",
    );
    refused(
        &mut dst,
        &ct,
        &grid,
        sparse_k,
        (&dense_to_sparse, &dense_to_sparse),
        None,
        "the switching key does not cover the input",
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout_at(n, 2, 8 * CT_BASE2K));
    refused(
        &mut rank2,
        &ct,
        &grid,
        sparse_k,
        keys,
        None,
        "ciphertext operand and destination ranks differ",
    );
    let bytes: usize = module.gbfv_inner_product_tmp_bytes(
        &dst,
        &ct,
        &grid,
        TorusPrecision(sparse_k as u32),
        &dense_to_sparse,
        &sparse_to_dense,
    );
    refused(
        &mut dst,
        &ct,
        &grid,
        sparse_k,
        keys,
        Some(bytes - 1),
        "scratch below its query",
    );
}

/// The key switch gives the same ciphertexts on both backends: into a destination of the same
/// and of a lower precision, in place, and the encapsulation round trip with the sparse-secret
/// keys of CKKS, for every encryption test modulus. The ciphertext is encrypted and the keys
/// generated once, on the reference, and moved to the tested backend, which prepares its own.
pub fn test_gbfv_keyswitch_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVKeyswitchImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVKeyswitchImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    /// The ciphertext and the switching and encapsulation keys, encrypted and generated on the
    /// reference.
    fn fixtures<BE>(
        module: &Module<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        index: usize,
    ) -> (GBFVCiphertextOwned<BE>, [RawSwitchingKey<BE>; 3])
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout(n, 1), ct_layout_at(n, 1, 4 * CT_BASE2K));
        let (raw_in, sk_in) = secret_pair(module, &layout, 1);
        let (raw_out, _) = secret_pair(module, &layout, 2);
        let key = switching_key_raw(module, &switching_key_layout(&layout, CT_BASE2K), &raw_in, &raw_out, 3);
        let narrow_key: GLWESwitchingKeyLayout = switching_key_layout(&narrow, CT_BASE2K);
        let (dense_to_sparse, sparse_to_dense) =
            encapsulation_keys_raw(module, &narrow_key, &narrow_key, &raw_in, 32.min(n / 4), 4);
        let mut sources: EncryptionSources = EncryptionSources::new(0xA0 + index as u8);
        let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 900 + index as u64, 52), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, ptxt_mod, &layout, pt.encoded_k());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, &prepared, &sk_in, &mut sources).unwrap();
        (ct, [key, dense_to_sparse, sparse_to_dense])
    }

    fn switched<BE>(
        module: &Module<BE>,
        ct: &GBFVCiphertextOwned<BE>,
        keys: &[RawSwitchingKey<BE>; 3],
    ) -> Vec<GBFVCiphertextOwned<BE>>
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVKeyswitchImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout(n, 1), ct_layout_at(n, 1, 4 * CT_BASE2K));
        let [key, dense_to_sparse, sparse_to_dense] = keys.each_ref().map(|key| prepare_switching_key(module, key));
        let mut into: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        keyswitch_into(module, &mut into, ct, &key).unwrap();
        let mut low: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        keyswitch_into(module, &mut low, ct, &key).unwrap();
        let mut in_place: GBFVCiphertextOwned<BE> = copy_ciphertext(module, ct);
        keyswitch_assign(module, &mut in_place, &key).unwrap();
        let mut sparse: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        keyswitch_into(module, &mut sparse, ct, &dense_to_sparse).unwrap();
        keyswitch_assign(module, &mut sparse, &sparse_to_dense).unwrap();
        vec![into, low, in_place, sparse]
    }

    for (index, ptxt_mod) in encryption_moduli().iter().enumerate() {
        let (ct_ref, keys_ref) = fixtures(module_ref, ptxt_mod, index);
        let ct_test: GBFVCiphertextOwned<BT> = transfer_ciphertext::<BR, BT>(module_test, &ct_ref);
        let keys_test = keys_ref
            .each_ref()
            .map(|key| transfer_switching_key::<BR, BT>(module_test, key));
        let got_ref = switched(module_ref, &ct_ref, &keys_ref);
        let got_test = switched(module_test, &ct_test, &keys_test);
        assert_eq!(got_ref.len(), got_test.len());
        for (i, (ct_ref, ct_test)) in got_ref.iter().zip(&got_test).enumerate() {
            assert!(
                ct_ref.noise().is_none(),
                "keyswitch: the reference output carries a noise estimate"
            );
            assert!(
                ciphertext_state::<BR>(ct_ref) == ciphertext_state::<BT>(ct_test),
                "keyswitch: t={:?}, output {i}",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}

/// The inner product gives the same ciphertexts on both backends, on the grids of `p^2` and `p`,
/// for `p = 2^16 + 1` and `p = 29 * 2^57 + 1`. The ciphertext is encrypted and the encapsulation
/// keys generated once, on the reference, and moved to the tested backend, which prepares its
/// own.
pub fn test_gbfv_inner_product_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVInnerProductImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVInnerProductImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    /// The ciphertext and the encapsulation keys, encrypted and generated on the reference.
    fn fixtures<BE>(module: &Module<BE>, p: i64) -> (GBFVCiphertextOwned<BE>, [RawSwitchingKey<BE>; 2])
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64>,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let layout: GLWELayout = ct_layout_at(n, 1, 14 * CT_BASE2K);
        let (raw, sk) = secret_pair(module, &layout, 1);
        let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[p]).unwrap());
        let sparse_k: usize = inner_product_sparse_k(&t);
        let (dense_to_sparse, sparse_to_dense) = encapsulation_keys_raw(
            module,
            &switching_key_layout(&ct_layout_at(n, 1, sparse_k), CT_BASE2K),
            &switching_key_layout(&layout, CT_BASE2K),
            &raw,
            32.min(n / 4),
            5,
        );
        let mut sources: EncryptionSources = EncryptionSources::new(0xB0 + (p % 7) as u8);
        let (pt, _) = flattened_plaintext(module, &t, &pseudo_random(n, p as u64 % 83, 52));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(
            module,
            &mut ct,
            &pt,
            &prepare(module, &t, &layout, pt.encoded_k()),
            &sk,
            &mut sources,
        )
        .unwrap();
        (ct, [dense_to_sparse, sparse_to_dense])
    }

    fn products<BE>(
        module: &Module<BE>,
        p: i64,
        ct: &GBFVCiphertextOwned<BE>,
        keys: &[RawSwitchingKey<BE>; 2],
    ) -> Vec<GBFVCiphertextOwned<BE>>
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVInnerProductImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let layout: GLWELayout = ct_layout_at(module.n(), 1, 14 * CT_BASE2K);
        let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[p]).unwrap());
        let sparse_k: usize = inner_product_sparse_k(&t);
        let [dense_to_sparse, sparse_to_dense] = keys.each_ref().map(|key| prepare_switching_key(module, key));
        [Arc::new(t.square().unwrap()), t.clone()]
            .iter()
            .map(|modulus| {
                let grid: GBFVGrid<BE> = GBFVGrid::new(module, modulus).unwrap();
                let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                inner_product(
                    module,
                    &grid,
                    &mut dst,
                    ct,
                    sparse_k,
                    &dense_to_sparse,
                    &sparse_to_dense,
                    None,
                )
                .unwrap();
                dst
            })
            .collect()
    }

    for p in [65_537i64, 4_179_340_454_199_820_289] {
        let (ct_ref, keys_ref) = fixtures(module_ref, p);
        let ct_test: GBFVCiphertextOwned<BT> = transfer_ciphertext::<BR, BT>(module_test, &ct_ref);
        let keys_test = keys_ref
            .each_ref()
            .map(|key| transfer_switching_key::<BR, BT>(module_test, key));
        let got_ref = products(module_ref, p, &ct_ref, &keys_ref);
        let got_test = products(module_test, p, &ct_test, &keys_test);
        for (i, (ct_ref, ct_test)) in got_ref.iter().zip(&got_test).enumerate() {
            assert!(
                ct_ref.noise().is_none(),
                "inner product: the reference output carries a noise estimate"
            );
            assert!(
                ciphertext_state::<BR>(ct_ref) == ciphertext_state::<BT>(ct_test),
                "inner product: p={p}, grid {i}"
            );
        }
    }
}

/// Writes the scaled trace of `a` onto the subring of degree `subring_n` into `dst`, in an arena of
/// `bytes`, or of exactly its query.
fn scaled_trace<BE>(
    module: &Module<BE>,
    subring_n: usize,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
    bytes: Option<usize>,
) -> Result<()>
where
    BE: GBFVScaledTraceImpl,
{
    let bytes: usize = bytes.unwrap_or_else(|| scaled_trace_bytes(module, dst, a));
    with_scratch::<BE, _>(bytes, |scratch| {
        module.gbfv_scaled_trace(Degree(subring_n as u32), dst, a, keys, scratch)
    })
}

/// Replaces `dst` by its scaled trace onto the subring of degree `subring_n`, in an arena of
/// exactly its query.
fn scaled_trace_assign<BE>(
    module: &Module<BE>,
    subring_n: usize,
    dst: &mut GBFVCiphertextOwned<BE>,
    keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
) -> Result<()>
where
    BE: GBFVScaledTraceImpl,
{
    let bytes: usize = scaled_trace_bytes(module, dst, dst);
    with_scratch::<BE, _>(bytes, |scratch| {
        module.gbfv_scaled_trace_assign(Degree(subring_n as u32), dst, keys, scratch)
    })
}

/// The query of the scaled trace of `a` into `dst` with the automorphism keys of the tests, which
/// all share the layout of [`automorphism_key_layout`].
fn scaled_trace_bytes<BE>(module: &Module<BE>, dst: &GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>) -> usize
where
    BE: GBFVScaledTraceImpl,
{
    module.gbfv_scaled_trace_tmp_bytes(dst, a, &automorphism_key_layout(&a.glwe_layout()))
}

/// `a` projected onto the subring of degree `subring_n`: its coefficients at the multiples of
/// `a.len() / subring_n`, the others zero.
fn project_subring(a: &[IBig], subring_n: usize) -> Vec<IBig> {
    let step: usize = a.len() / subring_n;
    a.iter()
        .enumerate()
        .map(|(i, c)| if i % step == 0 { c.clone() } else { IBig::ZERO })
        .collect()
}

/// The subring degrees of the scaled trace tests for `t`: from the degree of `t` up to the ring's.
fn scaled_trace_subrings(t: &GBFVPlaintextModulus, n: usize) -> Vec<usize> {
    [1, 2, 16, 64, n].into_iter().filter(|&d| d >= t.n() && d <= n).collect()
}

/// The scaled trace of a ciphertext of `m` onto the subring of degree `d` decrypts to the
/// projection of `m` onto it, its coefficients at the multiples of `N / d`, for an integer `t`
/// and the Magma binomial and every subring from the degree of `t` up to the whole ring (a
/// copy): into a destination of the same and of a lower precision, the in-place form on a copy of
/// the input giving the bits of the out-of-place one. The Galois elements are `log2(N / d)`,
/// each fixing the subring; the result records `t` and has no noise estimate.
pub fn test_gbfv_scaled_trace<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVScaledTraceImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0xC1);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout(n, 1);
    let narrow: GLWELayout = ct_layout_at(n, 1, 5 * CT_BASE2K);
    let sk = secret(module, &layout, 1);
    let moduli: [GBFVPlaintextModulus; 2] = [GBFVPlaintextModulus::new(&[65_537]).unwrap(), magma_modulus()];
    for (index, t) in moduli.iter().enumerate() {
        let (pt, flat) = flattened_plaintext(module, t, &pseudo_random(n, 40 + index as u64, 52));
        let prepared = prepare(module, t, &layout, pt.encoded_k());
        let prepared_narrow = prepare(module, t, &narrow, pt.encoded_k());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();
        for subring_n in scaled_trace_subrings(t, n) {
            let context: String = format!("t={:?}, d={subring_n}", t.ptxt_mod());
            let galois: Vec<i64> = module.gbfv_scaled_trace_galois_elements(Degree(n as u32), Degree(subring_n as u32));
            assert_eq!(
                galois.len(),
                (n / subring_n).trailing_zeros() as usize,
                "{context}: one element per level"
            );
            assert!(
                galois.iter().all(|g| g.rem_euclid(2 * subring_n as i64) == 1),
                "{context}: every automorphism fixes the subring"
            );
            let keys = automorphism_keys(module, &layout, 1, &galois);
            let expected: Vec<IBig> = t.flatten(&project_subring(&flat, subring_n)).unwrap();

            let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            dirty::<BE>(&mut dst, 0x3C);
            scaled_trace(module, subring_n, &mut dst, &ct, &keys, None).unwrap();
            assert_eq!(dst.ptxt_mod().map(|t| &**t), Some(t), "{context}: must record t");
            assert!(dst.noise().is_none(), "{context}: no noise estimate");
            let decrypted: Vec<IBig> = decrypt(module, &dst, &prepared, &sk, CT_BASE2K).unwrap();
            assert_decrypts_to(t, &decrypted, &expected, &context);

            let mut low: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
            scaled_trace(module, subring_n, &mut low, &ct, &keys, None).unwrap();
            let decrypted: Vec<IBig> = decrypt(module, &low, &prepared_narrow, &sk, CT_BASE2K).unwrap();
            assert_decrypts_to(t, &decrypted, &expected, &format!("{context}: lower precision"));

            let mut in_place: GBFVCiphertextOwned<BE> = copy_ciphertext(module, &ct);
            scaled_trace_assign(module, subring_n, &mut in_place, &keys).unwrap();
            assert!(
                ciphertext_state::<BE>(&in_place) == ciphertext_state::<BE>(&dst),
                "{context}: the in-place trace differs from the out-of-place one"
            );
        }
    }
}

/// `gbfv_scaled_trace` and `gbfv_scaled_trace_assign` refuse, leaving the destination unchanged, a
/// ciphertext that records no plaintext modulus, a destination of another rank, a subring degree
/// that is not a power of two or exceeds the degree, a subring that does not hold `t`, a missing
/// key and an arena below the query.
pub fn test_gbfv_scaled_trace_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVScaledTraceImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0xC2);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout(n, 1);
    let sk = secret(module, &layout, 1);
    let t: GBFVPlaintextModulus = magma_modulus();
    let (pt, _) = flattened_plaintext(module, &t, &pseudo_random(n, 41, 52));
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(
        module,
        &mut ct,
        &pt,
        &prepare(module, &t, &layout, pt.encoded_k()),
        &sk,
        &mut sources,
    )
    .unwrap();
    let galois: Vec<i64> = module.gbfv_scaled_trace_galois_elements(Degree(n as u32), Degree(16));
    let keys = automorphism_keys(module, &layout, 1, &galois);
    let bytes: usize = scaled_trace_bytes(module, &ct, &ct);

    let refused = |dst: &mut GBFVCiphertextOwned<BE>,
                   a: &GBFVCiphertextOwned<BE>,
                   subring_n: usize,
                   keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
                   bytes: usize,
                   message: &str| {
        dirty::<BE>(dst, 0x3C);
        let before = ciphertext_state::<BE>(dst);
        let err = scaled_trace(module, subring_n, dst, a, keys, Some(bytes)).unwrap_err();
        assert_eq!(err.to_string(), format!("gbfv_scaled_trace: {message}"));
        assert!(
            ciphertext_state::<BE>(dst) == before,
            "{message}: a refused call wrote the destination"
        );
    };
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused(
        &mut dst,
        &fresh,
        16,
        &keys,
        bytes,
        "the ciphertext records no plaintext modulus",
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout(n, 2));
    refused(
        &mut rank2,
        &ct,
        16,
        &keys,
        bytes,
        "ciphertext operand and destination ranks differ",
    );
    let degree: &str = "the subring degree must be a power of two at most the ciphertext degree";
    refused(&mut dst, &ct, 24, &keys, bytes, degree);
    refused(&mut dst, &ct, 2 * n, &keys, bytes, degree);
    refused(&mut dst, &ct, 8, &keys, bytes, "the subring must hold the plaintext modulus");
    let mut partial = automorphism_keys(module, &layout, 1, &galois);
    partial.remove(&galois[1]);
    refused(
        &mut dst,
        &ct,
        16,
        &partial,
        bytes,
        &format!("no automorphism key for X -> X^{} covering the input", galois[1]),
    );
    refused(&mut dst, &ct, 16, &keys, bytes - 1, "scratch below its query");
    let mut unrecorded: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let err = with_scratch::<BE, _>(bytes, |scratch| {
        module.gbfv_scaled_trace_assign(Degree(16), &mut unrecorded, &keys, scratch)
    })
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        "gbfv_scaled_trace_assign: the ciphertext records no plaintext modulus"
    );
}

/// The scaled trace gives the same ciphertexts on both backends, onto every test subring, into a
/// destination of the same and of a lower precision and in place. The ciphertext is encrypted
/// and the keys generated once, on the reference, and moved to the tested backend, which
/// prepares its own.
pub fn test_gbfv_scaled_trace_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVScaledTraceImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVScaledTraceImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>,
{
    type Keys<BE> = Vec<(usize, HashMap<i64, GLWEAutomorphismKey<<BE as Backend>::OwnedBuf, i64>>)>;

    /// The ciphertext and, per subring, its automorphism keys, encrypted and generated on the
    /// reference.
    fn fixtures<BE>(module: &Module<BE>, t: &GBFVPlaintextModulus, index: usize) -> (GBFVCiphertextOwned<BE>, Keys<BE>)
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVScaledTraceImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let layout: GLWELayout = ct_layout(n, 1);
        let sk = secret(module, &layout, 1);
        let mut sources: EncryptionSources = EncryptionSources::new(0xC8 + index as u8);
        let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &pseudo_random(n, 950 + index as u64, 52), CT_BASE2K);
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(
            module,
            &mut ct,
            &pt,
            &prepare(module, t, &layout, pt.encoded_k()),
            &sk,
            &mut sources,
        )
        .unwrap();
        let keys: Keys<BE> = scaled_trace_subrings(t, n)
            .into_iter()
            .map(|subring_n| {
                let galois: Vec<i64> = module.gbfv_scaled_trace_galois_elements(Degree(n as u32), Degree(subring_n as u32));
                (subring_n, automorphism_keys_raw(module, &layout, 1, &galois))
            })
            .collect();
        (ct, keys)
    }

    fn traces<BE>(module: &Module<BE>, ct: &GBFVCiphertextOwned<BE>, keys: &Keys<BE>) -> Vec<GBFVCiphertextOwned<BE>>
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVScaledTraceImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let n: usize = module.n();
        let (layout, narrow): (GLWELayout, GLWELayout) = (ct_layout(n, 1), ct_layout_at(n, 1, 5 * CT_BASE2K));
        let mut res: Vec<GBFVCiphertextOwned<BE>> = Vec::new();
        for (subring_n, keys) in keys {
            let (subring_n, keys) = (*subring_n, prepare_automorphism_keys(module, keys));
            let mut into: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            scaled_trace(module, subring_n, &mut into, ct, &keys, None).unwrap();
            let mut low: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
            scaled_trace(module, subring_n, &mut low, ct, &keys, None).unwrap();
            let mut in_place: GBFVCiphertextOwned<BE> = copy_ciphertext(module, ct);
            scaled_trace_assign(module, subring_n, &mut in_place, &keys).unwrap();
            res.extend([into, low, in_place]);
        }
        res
    }

    let moduli: [GBFVPlaintextModulus; 2] = [GBFVPlaintextModulus::new(&[65_537]).unwrap(), magma_modulus()];
    for (index, t) in moduli.iter().enumerate() {
        let (ct_ref, keys_ref) = fixtures(module_ref, t, index);
        let ct_test: GBFVCiphertextOwned<BT> = transfer_ciphertext::<BR, BT>(module_test, &ct_ref);
        let keys_test: Vec<_> = keys_ref
            .iter()
            .map(|(subring_n, keys)| (*subring_n, transfer_automorphism_keys::<BR, BT>(module_test, keys)))
            .collect();
        let got_ref = traces(module_ref, &ct_ref, &keys_ref);
        let got_test = traces(module_test, &ct_test, &keys_test);
        assert_eq!(got_ref.len(), got_test.len());
        for (i, (ct_ref, ct_test)) in got_ref.iter().zip(&got_test).enumerate() {
            assert!(
                ct_ref.noise().is_none(),
                "scaled trace: the reference output carries a noise estimate"
            );
            assert!(
                ciphertext_state::<BR>(ct_ref) == ciphertext_state::<BT>(ct_test),
                "scaled trace: t={:?}, output {i}",
                t.ptxt_mod()
            );
        }
    }
}

/// Switches `ct` to the modulus `target` of `moduli`.
fn switch_ptxt_mod<BE>(
    module: &Module<BE>,
    ct: &mut GBFVCiphertextOwned<BE>,
    moduli: &GBFVBootstrappingModuli<BE>,
    target: GBFVBootstrappingModulus,
) -> Result<()>
where
    BE: GBFVPtxtModSwitchImpl + GBFVEncodingImpl,
{
    module.gbfv_switch_ptxt_mod_assign(ct, moduli, target)
}

/// `gbfv_switch_ptxt_mod_assign` reinterprets a ciphertext of `m` under `t` as one of
/// `(M / t) m` under each target `M`: `beta m` under `p`, `beta = p / t` the numerator of
/// `1 / t`, `t m` under `t^2` and `p beta m` under `p^2`, for the Magma binomial, a dense `t`
/// and an integer `t` whose square exceeds a word. The data and the canonical flag are
/// unchanged, the noise estimate of the encryption is cleared, the ciphertext records the
/// instance of `moduli`, a chain of switches equals the direct one, and switching back to `t`
/// decrypts to `m` again.
pub fn test_gbfv_switch_ptxt_mod<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl + GBFVPtxtModSwitchImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    use GBFVBootstrappingModulus::{P, PSquare, T, TSquare};
    let mut sources: EncryptionSources = EncryptionSources::new(0x61);
    let n: usize = module.n();
    let wide: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).expect("valid plaintext modulus");
    let dense: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-2, -1, -1, 1]).expect("valid plaintext modulus");
    let cases = [
        (magma_modulus(), 2, 9, CT_K),
        (dense, 2, 3, CT_K),
        (wide, 3, 6, 12 * CT_BASE2K),
    ];
    for (index, (t, e, log_n, k)) in cases.into_iter().enumerate() {
        let moduli: GBFVBootstrappingModuli<BE> = GBFVBootstrappingModuli::new(module, &t, e, log_n).unwrap();
        let layout: GLWELayout = ct_layout_at(n, 1, k);
        let sk = secret(module, &layout, 1);
        let (pt, flat) = flattened_plaintext(module, &t, &pseudo_random(n, index as u64, 52));
        let prepared = |which: GBFVBootstrappingModulus| prepare(module, moduli.get(which), &layout, pt.encoded_k());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(module, &mut ct, &pt, &prepared(T), &sk, &mut sources).unwrap();
        assert!(ct.noise().is_some(), "encryption stamps a noise estimate");
        let before = (ciphertext_digits::<BE>(&ct), GLWEToBackendRef::<BE>::is_canonical(&ct));

        // `M / t` for each target `M`.
        let p: IBig = IBig::from(t.characteristic().clone());
        let beta: Vec<IBig> = t.numerator().to_vec();
        let ratio = |which: GBFVBootstrappingModulus| -> Vec<IBig> {
            match which {
                T => vec![IBig::ONE],
                P => beta.clone(),
                TSquare => t.ptxt_mod().to_vec(),
                PSquare => beta.iter().map(|c| c * &p).collect(),
            }
        };
        let check = |ct: &GBFVCiphertextOwned<BE>, which: GBFVBootstrappingModulus, context: &str| {
            let target: &GBFVPlaintextModulus = moduli.get(which);
            assert!(
                ct.ptxt_mod().is_some_and(|recorded| Arc::ptr_eq(recorded, moduli.get(which))),
                "{context}: must record the instance of the target"
            );
            assert!(
                (ciphertext_digits::<BE>(ct), GLWEToBackendRef::<BE>::is_canonical(ct)) == before,
                "{context}: the switch changed the data or the canonical flag"
            );
            assert!(ct.noise().is_none(), "{context}: the switch keeps no noise estimate");
            let message: Vec<IBig> = negacyclic_product(&flat, &embedded(&ratio(which), n));
            let expected: Vec<IBig> = target.flatten(&message).unwrap();
            let decrypted: Vec<IBig> = decrypt(module, ct, &prepared(which), &sk, CT_BASE2K).unwrap();
            assert_decrypts_to(target, &decrypted, &expected, context);
        };

        let context: String = format!("t={:?}", t.ptxt_mod());
        for target in [P, TSquare, PSquare, T] {
            switch_ptxt_mod(module, &mut ct, &moduli, target).unwrap();
            check(&ct, target, &format!("{context}: t -> {target:?}"));
            switch_ptxt_mod(module, &mut ct, &moduli, T).unwrap();
            check(&ct, T, &format!("{context}: {target:?} -> t"));
        }
        for path in [[P, PSquare], [TSquare, P], [PSquare, TSquare]] {
            for &target in &path {
                switch_ptxt_mod(module, &mut ct, &moduli, target).unwrap();
            }
            check(&ct, path[1], &format!("{context}: t -> {path:?}"));
        }
    }
}

/// `gbfv_switch_ptxt_mod_assign` refuses, leaving the ciphertext unchanged, a ciphertext that
/// records no plaintext modulus, one that records a modulus outside the bootstrapping moduli,
/// even the `t` of other moduli, and one above the module degree.
pub fn test_gbfv_switch_ptxt_mod_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl + GBFVPtxtModSwitchImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    const OP: &str = "gbfv_switch_ptxt_mod_assign";
    let n: usize = module.n();
    let moduli: GBFVBootstrappingModuli<BE> = GBFVBootstrappingModuli::new(module, &magma_modulus(), 2, 9).unwrap();
    let refused = |ct: &mut GBFVCiphertextOwned<BE>, message: &str| {
        let before = ciphertext_state::<BE>(ct);
        let err = switch_ptxt_mod(module, ct, &moduli, GBFVBootstrappingModulus::P).unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert!(
            ciphertext_state::<BE>(ct) == before,
            "{message}: a refused call wrote the ciphertext"
        );
    };

    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout(n, 1));
    refused(&mut ct, "the ciphertext records no plaintext modulus");
    dirty::<BE>(&mut ct, 0x3C);
    refused(&mut ct, "the ciphertext records none of the bootstrapping moduli");
    let other: GBFVBootstrappingModuli<BE> =
        GBFVBootstrappingModuli::new(module, &GBFVPlaintextModulus::new(&[-2, -1, -1, 1]).unwrap(), 2, 3).unwrap();
    ct.set_ptxt_mod(other.t().clone());
    refused(&mut ct, "the ciphertext records none of the bootstrapping moduli");

    let mut above: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout(2 * n, 1));
    above.set_ptxt_mod(moduli.t().clone());
    refused(&mut above, "the ciphertext degree exceeds the module degree");
}

/// The bootstrapping moduli of the Magma modulus `X^32 - 2`: `t` of degree 16 and `p = 65537`,
/// with the encoder at degree 512.
fn setup_moduli<BE: GBFVEncodingImpl>(module: &Module<BE>) -> Arc<GBFVBootstrappingModuli<BE>> {
    Arc::new(GBFVBootstrappingModuli::new(module, &magma_modulus(), 2, 9).unwrap())
}

/// The bootstrapping setup of `params`, in an arena of exactly its query.
fn bootstrapping_setup<BE>(
    module: &Module<BE>,
    moduli: &Arc<GBFVBootstrappingModuli<BE>>,
    params: GBFVBootstrappingParams,
) -> Result<GBFVBootstrappingSetup<BE>>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearMapHostOps<BE>,
{
    with_scratch::<BE, _>(GBFVBootstrappingSetup::tmp_bytes(module, moduli, &params), |scratch| {
        GBFVBootstrappingSetup::new(module, moduli.clone(), params, scratch)
    })
}

/// `setup` prepared for the ciphertexts of `layout`, in an arena of exactly its query.
fn prepare_setup<BE>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetup<BE>,
    layout: &GLWELayout,
) -> Result<GBFVBootstrappingSetupPrepared<BE>>
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVGridImpl + GBFVLinearMapImpl + GBFVPolynomialImpl + GBFVScaledTraceImpl,
    Module<BE>: GBFVLinearMapOps<BE> + GBFVPolynomialOps<BE> + GBFVPlaintextModulusPreparedFactory<BE> + GBFVPlaintextAlloc<BE>,
{
    with_scratch::<BE, _>(setup.prepare_tmp_bytes(module, layout), |scratch| {
        setup.prepare(module, layout, scratch)
    })
}

/// Asserts that two precomputed linear maps are the same: degree, size, modulus, defining
/// modulus and every constant of their schedule.
fn assert_same_map(got: &GBFVLinearMap, want: &GBFVLinearMap, context: &str) {
    assert_eq!(
        (got.n(), got.dim(), got.modulus()),
        (want.n(), want.dim(), want.modulus()),
        "{context}"
    );
    assert_eq!(got.defining_modulus(), want.defining_modulus(), "{context}: defining modulus");
    let (a, b) = (got.transform(), want.transform());
    assert_eq!(a.baby_steps, b.baby_steps, "{context}: baby steps");
    assert_eq!(a.giant_steps.len(), b.giant_steps.len(), "{context}: giant steps");
    for (ga, gb) in a.giant_steps.iter().zip(&b.giant_steps) {
        assert_eq!(ga.rot, gb.rot, "{context}: giant rotation");
        assert_eq!(ga.diagonals.len(), gb.diagonals.len(), "{context}: diagonals");
        for (da, db) in ga.diagonals.iter().zip(&gb.diagonals) {
            assert_eq!(da.baby, db.baby, "{context}: baby rotation");
            assert_eq!(da.plaintext, db.plaintext, "{context}: constant");
        }
    }
}

/// The stages a setup must hold: the factors grouped by `decomposition`, flattened modulo the
/// defining moduli from `base` and `all_slots`, `first` folded into the first stage and `last`
/// into the last, each precomputed on its own.
#[allow(clippy::too_many_arguments)]
fn expected_stages<BE>(
    module: &Module<BE>,
    moduli: &GBFVBootstrappingModuli<BE>,
    dim: usize,
    nb_slots: usize,
    stc: bool,
    decomposition: &[usize],
    (base, all_slots): (&Arc<GBFVPlaintextModulus>, &Arc<GBFVPlaintextModulus>),
    (first, last): (Option<&[IBig]>, Option<&[IBig]>),
) -> Vec<GBFVLinearMap>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearMapHostOps<BE>,
{
    let roots: GBFVEvalMapRoots = GBFVEvalMapRoots::from_encoder(moduli.encoder());
    let groups: Vec<GBFVSparseMatrix> = group_factors(&roots.gbfv_factors(dim, nb_slots, stc).unwrap(), decomposition).unwrap();
    let defining = defining_moduli(base, all_slots, dim, nb_slots, decomposition, stc).unwrap();
    let stages: usize = groups.len();
    groups
        .iter()
        .zip(&defining)
        .enumerate()
        .map(|(index, (matrix, modulus))| {
            let folding: Option<&[IBig]> = if index == 0 && first.is_some() {
                first
            } else if index + 1 == stages {
                last
            } else {
                None
            };
            precompute_linear_map_at(module, moduli.encoder(), matrix, dim, folding, Some(modulus)).unwrap()
        })
        .collect()
}

/// The bootstrapping setup of the Magma modulus `X^32 - 2` in the subring of degree 64, four
/// slots and four factors per direction, for both variants: the stages are the grouped factors,
/// flattened modulo their defining moduli (from `t^2` and `p^2` for the CoeffToSlot stages of
/// ring bootstrapping), with `beta^2` folded into the last CoeffToSlot stage (ring), or the field
/// multiplier into the first SlotToCoeff stage and `beta` into the last CoeffToSlot stage
/// (field), and nothing left unfolded; without `stc_first`, the leading SlotToCoeff stages of at
/// most `log2(nb_slots)` factors are deferred; the polynomial is the centered digit removal
/// polynomial times the post-multiplier under `t^2` (ring) or the centered lookup table
/// polynomial under `t` (field). The preparation for degree-512 ciphertexts holds every stage,
/// the polynomial under its modulus, the grid of `p^2` (ring) or `p` (field), and the Galois
/// elements of the stages and of the scaled trace onto the subring of degree 4.
pub fn test_gbfv_bootstrapping_setup<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVGridImpl + GBFVLinearMapImpl + GBFVPolynomialImpl + GBFVScaledTraceImpl,
    Module<BE>: GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVPlaintextModulusPreparedFactory<BE>
        + GBFVPlaintextAlloc<BE>,
{
    let moduli: Arc<GBFVBootstrappingModuli<BE>> = setup_moduli(module);
    let t: &Arc<GBFVPlaintextModulus> = moduli.t();
    let p: UBig = moduli.encoder().characteristic().clone();
    let (dim, nb_slots, noise_bound): (usize, usize, usize) = (64, 4, 2);
    let identity: Vec<UBig> = (0..4u8).map(UBig::from).collect();
    // An odd table vanishes where a message interval meets its own negation, at 0 and p / 2.
    let odd: Vec<UBig> = vec![UBig::ZERO, UBig::from(5u8), UBig::ZERO, &p - UBig::from(5u8)];
    let variants: [(&str, GBFVBootstrappingVariant); 4] = [
        ("ring", GBFVBootstrappingVariant::Ring { stc_first: true }),
        ("ring, not stc_first", GBFVBootstrappingVariant::Ring { stc_first: false }),
        (
            "field",
            GBFVBootstrappingVariant::Field {
                lut: identity,
                symmetry: LutSymmetry::None,
            },
        ),
        (
            "field, odd table",
            GBFVBootstrappingVariant::Field {
                lut: odd,
                symmetry: LutSymmetry::Odd,
            },
        ),
    ];
    let layout: GLWELayout = ct_layout(module.n(), 1);
    for (label, variant) in variants {
        for (stc_decomposition, cts_decomposition) in [(vec![1usize, 1, 2], vec![2usize, 1, 1]), (vec![4], vec![1, 1, 1, 1])] {
            let context: String = format!("{label}, stages {stc_decomposition:?} / {cts_decomposition:?}");
            let params = GBFVBootstrappingParams {
                dim,
                stc_decomposition: stc_decomposition.clone(),
                cts_decomposition: cts_decomposition.clone(),
                noise_bound,
                sparse_hamming_weight: 32,
                variant: variant.clone(),
            };
            let setup: GBFVBootstrappingSetup<BE> = bootstrapping_setup(module, &moduli, params.clone()).unwrap();
            assert!(Arc::ptr_eq(setup.moduli(), &moduli), "{context}: the moduli are shared");
            assert_eq!(setup.params(), &params, "{context}");
            assert_eq!(setup.nb_slots(), nb_slots, "{context}");
            assert!(
                setup.stc_multiplier().is_none() && setup.cts_multiplier().is_none(),
                "{context}: every constant is folded"
            );

            let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
            let (stc_first, cts_last, cts_moduli) = match &variant {
                GBFVBootstrappingVariant::Ring { .. } => (None, beta_square(t).unwrap(), (moduli.t_square(), moduli.p_square())),
                GBFVBootstrappingVariant::Field { lut, .. } => (
                    Some(field_multiplier(t, dim, nb_slots, &UBig::from(lut.len())).unwrap()),
                    beta(t).unwrap(),
                    (moduli.t(), moduli.p()),
                ),
            };
            let stc: Vec<GBFVLinearMap> = expected_stages(
                module,
                &moduli,
                dim,
                nb_slots,
                true,
                &stc_decomposition,
                (t, moduli.p()),
                (stc_first.as_deref(), None),
            );
            let cts: Vec<GBFVLinearMap> = expected_stages(
                module,
                &moduli,
                dim,
                nb_slots,
                false,
                &cts_decomposition,
                cts_moduli,
                (None, Some(&cts_last)),
            );
            assert_eq!(setup.stc_maps().len(), stc.len(), "{context}: SlotToCoeff stages");
            assert_eq!(setup.cts_maps().len(), cts.len(), "{context}: CoeffToSlot stages");
            for (index, (got, want)) in setup.stc_maps().iter().zip(&stc).enumerate() {
                assert_same_map(got, want, &format!("{context}: SlotToCoeff stage {index}"));
            }
            for (index, (got, want)) in setup.cts_maps().iter().zip(&cts).enumerate() {
                assert_same_map(got, want, &format!("{context}: CoeffToSlot stage {index}"));
            }

            let deferred: usize = match (&variant, stc_decomposition.as_slice()) {
                (GBFVBootstrappingVariant::Ring { stc_first: false }, [1, 1, 2]) => 2,
                _ => 0,
            };
            assert_eq!(setup.stc_deferred(), deferred, "{context}: deferred stages");

            let polynomial = setup.polynomial();
            match &variant {
                GBFVBootstrappingVariant::Ring { .. } => {
                    let f: Vec<UBig> = lowest_digit_removal_polynomial(&p, noise_bound).unwrap();
                    assert_eq!(polynomial.coeffs(), centered(&f, &(&p * &p)).as_slice(), "{context}");
                    assert_eq!(
                        polynomial.el(),
                        Some(ring_post_multiplier(t, dim, nb_slots).unwrap().as_slice()),
                        "{context}"
                    );
                    assert_eq!(polynomial.parity(), Parity::Odd, "{context}");
                    assert_eq!(polynomial.modulus(), GBFVBootstrappingModulus::TSquare, "{context}");
                }
                GBFVBootstrappingVariant::Field { lut, symmetry } => {
                    let scale: UBig = &p / UBig::from(lut.len());
                    let f: Vec<UBig> = lut_polynomial(&p, noise_bound, &scale, lut, *symmetry).unwrap();
                    assert_eq!(polynomial.coeffs(), centered(&f, &p).as_slice(), "{context}");
                    assert_eq!(polynomial.el(), None, "{context}");
                    // The parity of the table's symmetry, full without one.
                    let parity: Parity = match symmetry {
                        LutSymmetry::Odd => Parity::Odd,
                        LutSymmetry::Even => Parity::Even,
                        LutSymmetry::None => Parity::Full,
                    };
                    assert_eq!(polynomial.parity(), parity, "{context}");
                    assert_eq!(polynomial.modulus(), GBFVBootstrappingModulus::T, "{context}");
                }
            }

            let prepared: GBFVBootstrappingSetupPrepared<BE> = prepare_setup(module, &setup, &layout).unwrap();
            assert!(Arc::ptr_eq(prepared.moduli(), &moduli), "{context}: the moduli are shared");
            assert_eq!(prepared.nb_slots(), nb_slots, "{context}");
            assert_eq!(prepared.stc_maps().len(), stc.len(), "{context}");
            assert_eq!(prepared.cts_maps().len(), cts.len(), "{context}");
            assert_eq!(prepared.stc_deferred(), deferred, "{context}");
            let grid_modulus = if ring { moduli.p_square() } else { moduli.p() };
            assert!(Arc::ptr_eq(prepared.grid().modulus(), grid_modulus), "{context}: grid");
            let evaluated = moduli.get(polynomial.modulus());
            assert!(
                prepared.polynomial_ptxt_mod().ptxt_mod().is_some_and(|m| m == evaluated),
                "{context}: the polynomial's modulus"
            );
            assert!(prepared.polynomial_ptxt_mod().serves(&layout), "{context}");
            assert_eq!(prepared.polynomial().degree(), polynomial.coeffs().len() - 1, "{context}");

            let mut galois: BTreeSet<i64> = stc
                .iter()
                .chain(&cts)
                .flat_map(|map| map.galois_elements(module.n()))
                .collect();
            galois.extend(module.gbfv_scaled_trace_galois_elements(layout.n, Degree(nb_slots as u32)));
            let galois: Vec<i64> = galois.into_iter().collect();
            assert_eq!(setup.galois_elements(module, layout.n), galois, "{context}: Galois elements");
            assert_eq!(prepared.galois_elements(), galois.as_slice(), "{context}: Galois elements");
        }
    }
}

/// With one slot, `t` of the degree of the subring, there are no factors, so the constants are
/// left to the bootstrapping: `beta^2` after CoeffToSlot for ring bootstrapping, the field
/// multiplier after SlotToCoeff and `beta` after CoeffToSlot for field bootstrapping. The
/// preparation holds no stage and only the keys of the scaled trace onto the integers.
pub fn test_gbfv_bootstrapping_setup_one_slot<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVGridImpl + GBFVLinearMapImpl + GBFVPolynomialImpl + GBFVScaledTraceImpl,
    Module<BE>: GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVPlaintextModulusPreparedFactory<BE>
        + GBFVPlaintextAlloc<BE>,
{
    let moduli: Arc<GBFVBootstrappingModuli<BE>> = setup_moduli(module);
    let t: &Arc<GBFVPlaintextModulus> = moduli.t();
    let dim: usize = t.n();
    let lut: Vec<UBig> = (0..4u8).map(UBig::from).collect();
    let layout: GLWELayout = ct_layout(module.n(), 1);
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        GBFVBootstrappingVariant::Field {
            lut: lut.clone(),
            symmetry: LutSymmetry::None,
        },
    ] {
        let params = GBFVBootstrappingParams {
            dim,
            stc_decomposition: Vec::new(),
            cts_decomposition: Vec::new(),
            noise_bound: 2,
            sparse_hamming_weight: 32,
            variant: variant.clone(),
        };
        let setup: GBFVBootstrappingSetup<BE> = bootstrapping_setup(module, &moduli, params).unwrap();
        assert_eq!(setup.nb_slots(), 1);
        assert!(setup.stc_maps().is_empty() && setup.cts_maps().is_empty());
        assert_eq!(setup.stc_deferred(), 0);
        match &variant {
            GBFVBootstrappingVariant::Ring { .. } => {
                assert_eq!(setup.stc_multiplier(), None);
                assert_eq!(setup.cts_multiplier(), Some(beta_square(t).unwrap().as_slice()));
            }
            GBFVBootstrappingVariant::Field { .. } => {
                let multiplier: Vec<IBig> = field_multiplier(t, dim, 1, &UBig::from(lut.len())).unwrap();
                assert_eq!(setup.stc_multiplier(), Some(multiplier.as_slice()));
                assert_eq!(setup.cts_multiplier(), Some(beta(t).unwrap().as_slice()));
            }
        }
        let prepared: GBFVBootstrappingSetupPrepared<BE> = prepare_setup(module, &setup, &layout).unwrap();
        assert!(prepared.stc_maps().is_empty() && prepared.cts_maps().is_empty());
        // Each unfolded constant is prepared as the multiplier under its modulus: the
        // SlotToCoeff one under `p`, the CoeffToSlot one under `p^2` (ring) or `p` (field).
        let cts_modulus = match &variant {
            GBFVBootstrappingVariant::Ring { .. } => moduli.p_square(),
            GBFVBootstrappingVariant::Field { .. } => moduli.p(),
        };
        for (got, constant, modulus) in [
            (prepared.stc_multiplier(), setup.stc_multiplier(), moduli.p()),
            (prepared.cts_multiplier(), setup.cts_multiplier(), cts_modulus),
        ] {
            assert_eq!(
                got.is_some(),
                constant.is_some(),
                "a prepared multiplier per unfolded constant"
            );
            if let Some(got) = got {
                assert!(got.ptxt_mod().is_some_and(|m| m == modulus), "prepared under its modulus");
            }
        }
        let trace: BTreeSet<i64> = module
            .gbfv_scaled_trace_galois_elements(layout.n, Degree(1))
            .into_iter()
            .collect();
        assert_eq!(prepared.galois_elements(), trace.into_iter().collect::<Vec<i64>>().as_slice());
    }
}

/// The setup refuses a dimension that is not a power of two between the degree of `t` and the
/// encoder's degree, decompositions of a zero size or that do not add up to the number of
/// factors, noise intervals that overlap, a lookup table of fewer than two entries, and an
/// arena below its query; the preparation refuses a ciphertext degree below the dimension or
/// above the module degree, and an arena below its query.
pub fn test_gbfv_bootstrapping_setup_rejects_invalid_parameters<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVGridImpl + GBFVLinearMapImpl + GBFVPolynomialImpl + GBFVScaledTraceImpl,
    Module<BE>: GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVPlaintextModulusPreparedFactory<BE>
        + GBFVPlaintextAlloc<BE>,
{
    const OP: &str = "gbfv bootstrapping setup";
    let moduli: Arc<GBFVBootstrappingModuli<BE>> = setup_moduli(module);
    let params = GBFVBootstrappingParams {
        dim: 64,
        stc_decomposition: vec![2, 2],
        cts_decomposition: vec![2, 2],
        noise_bound: 2,
        sparse_hamming_weight: 32,
        variant: GBFVBootstrappingVariant::Ring { stc_first: true },
    };
    let error = |params: GBFVBootstrappingParams| {
        let Err(err) = bootstrapping_setup(module, &moduli, params) else {
            panic!("the setup accepted invalid parameters");
        };
        err.to_string()
    };
    let dimension: String =
        format!("{OP}: the dimension must be a power of two between the degree of t and the encoder's degree");
    for dim in [48, 8, 1024] {
        assert_eq!(
            error(GBFVBootstrappingParams { dim, ..params.clone() }),
            dimension,
            "dim={dim}"
        );
    }
    let sizes: &str = "eval map: the group sizes must be positive and add up to the number of factors";
    for decomposition in [vec![1, 2], vec![0, 4], vec![]] {
        assert_eq!(
            error(GBFVBootstrappingParams {
                stc_decomposition: decomposition.clone(),
                ..params.clone()
            }),
            sizes,
            "SlotToCoeff {decomposition:?}"
        );
        assert_eq!(
            error(GBFVBootstrappingParams {
                cts_decomposition: decomposition.clone(),
                ..params.clone()
            }),
            sizes,
            "CoeffToSlot {decomposition:?}"
        );
    }
    assert_eq!(
        error(GBFVBootstrappingParams {
            noise_bound: 32_769,
            ..params.clone()
        }),
        "digit removal polynomial: the noise interval [-B, B] must hold distinct residues modulo p"
    );
    let field = |lut: Vec<UBig>, noise_bound: usize| GBFVBootstrappingParams {
        noise_bound,
        variant: GBFVBootstrappingVariant::Field {
            lut,
            symmetry: LutSymmetry::None,
        },
        ..params.clone()
    };
    let four: Vec<UBig> = (0..4u8).map(UBig::from).collect();
    assert_eq!(
        error(field(four.clone(), 8_192)),
        "lut polynomial: two inputs congruent modulo p have different outputs"
    );
    assert_eq!(
        error(field(vec![UBig::ZERO], 2)),
        "bootstrapping constants: the auxiliary modulus must be in 2..=p"
    );
    let bytes: usize = GBFVBootstrappingSetup::tmp_bytes(module, &moduli, &params);
    let Err(err) = with_scratch::<BE, _>(bytes - 1, |scratch| {
        GBFVBootstrappingSetup::new(module, moduli.clone(), params.clone(), scratch)
    }) else {
        panic!("the setup accepted a short arena");
    };
    assert_eq!(err.to_string(), format!("{OP}: scratch below its query"));

    const PREP: &str = "gbfv bootstrapping setup preparation";
    let setup: GBFVBootstrappingSetup<BE> = bootstrapping_setup(module, &moduli, params).unwrap();
    let prepare_error = |layout: &GLWELayout, bytes: usize| {
        let Err(err) = with_scratch::<BE, _>(bytes, |scratch| setup.prepare(module, layout, scratch)) else {
            panic!("the preparation accepted invalid operands");
        };
        err.to_string()
    };
    let degree: String =
        format!("{PREP}: the ciphertext degree must be a power of two between the dimension and the module degree");
    for n in [32, 2 * module.n()] {
        let layout: GLWELayout = ct_layout(n, 1);
        assert_eq!(prepare_error(&layout, 0), degree, "n={n}");
    }
    let layout: GLWELayout = ct_layout(module.n(), 1);
    let bytes: usize = setup.prepare_tmp_bytes(module, &layout);
    assert_eq!(prepare_error(&layout, bytes - 1), format!("{PREP}: scratch below its query"));
}

/// The ring bootstrapping setup of the keys tests: the Magma modulus in the subring of degree
/// 64, two stages per direction.
fn keys_test_setup<BE>(module: &Module<BE>, sparse_hamming_weight: usize) -> GBFVBootstrappingSetup<BE>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearMapHostOps<BE>,
{
    let params = GBFVBootstrappingParams {
        dim: 64,
        stc_decomposition: vec![2, 2],
        cts_decomposition: vec![2, 2],
        noise_bound: 2,
        sparse_hamming_weight,
        variant: GBFVBootstrappingVariant::Ring { stc_first: true },
    };
    bootstrapping_setup(module, &setup_moduli(module), params).unwrap()
}

/// The key layouts of a bootstrapping of the ciphertexts of `layout`: one automorphism key per
/// element of `galois` covering them, a tensor key covering products of width `k_in`, both
/// in digits of one limb, and both encapsulation keys at the digit width of `layout`.
fn bootstrapping_keys_layout(galois: &[i64], layout: &GLWELayout, k_in: usize) -> GBFVBootstrappingKeysLayout {
    GBFVBootstrappingKeysLayout {
        automorphism_keys: galois.iter().map(|&g| (g, automorphism_key_layout(layout))).collect(),
        tensor_key: GLWETensorKeyLayout {
            n: layout.n,
            base2k: layout.base2k,
            dnum: Dnum(k_in.div_ceil(CT_BASE2K) as u32),
            k_aux: TorusPrecision((CT_BASE2K + layout.n.log2()) as u32),
            rank: layout.rank,
            k_digit: TorusPrecision(CT_BASE2K as u32),
        },
        encapsulation: EncapsulationKeysLayout {
            dense_to_sparse: switching_key_layout(layout, CT_BASE2K),
            sparse_to_dense: Some(switching_key_layout(layout, CT_BASE2K)),
        },
    }
}

/// The bootstrapping keys of `sk` at `layout`, in an arena of exactly their query, which the
/// generation wipes.
fn generate_bootstrapping_keys<BE>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetup<BE>,
    sk: &RawSecret<BE>,
    layout: &GBFVBootstrappingKeysLayout,
    bytes: usize,
) -> Result<GBFVBootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>>
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVScaledTraceImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    with_wiped_scratch::<BE, _>(bytes, |scratch| {
        setup.generate_keys(
            module,
            sk,
            layout,
            &mut Source::new([0x71; 32]),
            &mut Source::new([0x72; 32]),
            &mut Source::new([0x73; 32]),
            scratch,
        )
    })
}

/// The bootstrapping keys of a ring bootstrapping setup: one automorphism key per Galois
/// element of the setup, each for its element, and the scratch of the preparation within that
/// of the layouts. The prepared keys serve the operations of the bootstrapping under the dense
/// secret: the scaled trace onto the subring of the slots reads the automorphism keys, a square
/// the tensor key, and the encapsulation keys switch to the sparse secret and back, each
/// decrypting to the expected message; the access trait answers with the encapsulation keys.
pub fn test_gbfv_bootstrapping_keys<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl + GBFVScaledTraceImpl + GBFVMulImpl + GBFVKeyswitchImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVLinearMapHostOps<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0xB7);
    let n: usize = module.n();
    let setup: GBFVBootstrappingSetup<BE> = keys_test_setup(module, 32);
    let layout: GLWELayout = ct_layout_at(n, 1, MUL_K);
    let (raw, sk) = secret_pair(module, &layout, 1);
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
    let (pt, flat) = flattened_plaintext(module, &t, &pseudo_random(n, 77, 52));
    let prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, &t, &layout, pt.encoded_k());

    let galois: Vec<i64> = setup.galois_elements(module, Degree(n as u32));
    let keys_layout: GBFVBootstrappingKeysLayout = bootstrapping_keys_layout(&galois, &layout, MUL_K + prepared.t_k().as_usize());
    let set = generate_bootstrapping_keys(module, &setup, &raw, &keys_layout, keys_layout.generate_tmp_bytes(module)).unwrap();
    assert_eq!(
        set.automorphism_keys.keys().copied().collect::<BTreeSet<i64>>(),
        galois.iter().copied().collect::<BTreeSet<i64>>(),
        "one automorphism key per Galois element"
    );
    for (&g, key) in &set.automorphism_keys {
        assert_eq!(key.p(), g, "the key of {g} is for {g}");
    }
    let bytes: usize = set.prepare_tmp_bytes(module);
    assert!(
        bytes <= keys_layout.prepare_tmp_bytes(module),
        "the layouts' query covers the set's"
    );
    let keys: GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> =
        with_scratch::<BE, _>(bytes, |scratch| set.prepare(module, scratch)).unwrap();
    assert_eq!(keys.automorphism_keys.len(), galois.len());
    let (dense_to_sparse, sparse_to_dense) = GBFVBootstrappingKeys::<BE>::encapsulation_keys(&keys);
    assert!(std::ptr::eq(dense_to_sparse, &keys.dense_to_sparse) && std::ptr::eq(sparse_to_dense, &keys.sparse_to_dense));

    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(module, &mut ct, &pt, &prepared, &sk, &mut sources).unwrap();

    let mut traced: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    with_scratch::<BE, _>(scaled_trace_bytes(module, &traced, &ct), |scratch| {
        module.gbfv_scaled_trace(Degree(setup.nb_slots() as u32), &mut traced, &ct, &keys, scratch)
    })
    .unwrap();
    assert_decrypts_to(
        &t,
        &decrypt(module, &traced, &prepared, &sk, CT_BASE2K).unwrap(),
        &t.flatten(&project_subring(&flat, setup.nb_slots())).unwrap(),
        "scaled trace with the automorphism keys",
    );

    let mut squared: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    square_into(module, &mut squared, &ct, &prepared, &keys.tensor_key).unwrap();
    assert_decrypts_to(
        &t,
        &decrypt(module, &squared, &prepared, &sk, CT_BASE2K).unwrap(),
        &t.flatten(&negacyclic_product(&flat, &flat)).unwrap(),
        "square with the tensor key",
    );

    let mut sparse: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    keyswitch_into(module, &mut sparse, &ct, &keys.dense_to_sparse).unwrap();
    let mut back: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    keyswitch_into(module, &mut back, &sparse, &keys.sparse_to_dense).unwrap();
    assert_decrypts_to(
        &t,
        &decrypt(module, &back, &prepared, &sk, CT_BASE2K).unwrap(),
        &flat,
        "to the sparse secret and back",
    );
}

/// The key generation refuses, before any draw, a secret that is not set or of a degree below
/// the dimension, automorphism key layouts other than those of the Galois elements of the setup,
/// a key layout of another degree, a layout without a sparse-to-dense key, a sparse Hamming
/// weight of zero, and an arena below its query; the preparation refuses an arena below its
/// query, when it takes any.
pub fn test_gbfv_bootstrapping_keys_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl + GBFVScaledTraceImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVLinearMapHostOps<BE>,
{
    const OP: &str = "gbfv bootstrapping keys";
    let n: usize = module.n();
    let setup: GBFVBootstrappingSetup<BE> = keys_test_setup(module, 32);
    let layout: GLWELayout = ct_layout(n, 1);
    let (raw, _) = secret_pair(module, &layout, 1);
    let galois: Vec<i64> = setup.galois_elements(module, Degree(n as u32));
    let keys_layout: GBFVBootstrappingKeysLayout = bootstrapping_keys_layout(&galois, &layout, CT_K);
    let bytes: usize = keys_layout.generate_tmp_bytes(module);
    let refused = |setup: &GBFVBootstrappingSetup<BE>,
                   sk: &RawSecret<BE>,
                   keys_layout: &GBFVBootstrappingKeysLayout,
                   bytes: usize,
                   message: &str| {
        let Err(err) = with_scratch::<BE, _>(bytes, |scratch| {
            setup.generate_keys(
                module,
                sk,
                keys_layout,
                &mut Source::new([1; 32]),
                &mut Source::new([2; 32]),
                &mut Source::new([3; 32]),
                scratch,
            )
        }) else {
            panic!("{message}: the generation accepted invalid operands");
        };
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
    };

    let unset: RawSecret<BE> = module.glwe_secret_alloc_from_infos(&layout);
    refused(&setup, &unset, &keys_layout, bytes, "the secret is not set");
    let (small, _) = secret_pair(module, &ct_layout(32, 1), 1);
    refused(
        &setup,
        &small,
        &keys_layout,
        bytes,
        "the secret's degree must be a power of two between the dimension and the module degree",
    );
    let exactly: &str = "the automorphism key layouts must be exactly those of the Galois elements of the setup";
    let missing: GBFVBootstrappingKeysLayout = bootstrapping_keys_layout(&galois[1..], &layout, CT_K);
    refused(&setup, &raw, &missing, bytes, exactly);
    let mut extra: GBFVBootstrappingKeysLayout = keys_layout.clone();
    extra.automorphism_keys.insert(3, automorphism_key_layout(&layout));
    refused(&setup, &raw, &extra, bytes, exactly);
    let mut other_degree: GBFVBootstrappingKeysLayout = keys_layout.clone();
    other_degree.tensor_key.n = Degree(n as u32 / 2);
    refused(
        &setup,
        &raw,
        &other_degree,
        bytes,
        "a key layout's degree or ranks differ from the secret's",
    );
    let mut one_way: GBFVBootstrappingKeysLayout = keys_layout.clone();
    one_way.encapsulation.sparse_to_dense = None;
    refused(&setup, &raw, &one_way, bytes, "the layout has no sparse-to-dense key");
    refused(
        &keys_test_setup(module, 0),
        &raw,
        &keys_layout,
        bytes,
        "the sparse secret's Hamming weight must be in 1..=n",
    );
    refused(&setup, &raw, &keys_layout, bytes - 1, "scratch below its query");

    // A backend whose preparation takes no scratch has no short arena to refuse.
    let set = generate_bootstrapping_keys(module, &setup, &raw, &keys_layout, bytes).unwrap();
    let prepare_bytes: usize = set.prepare_tmp_bytes(module);
    if prepare_bytes > 0 {
        let Err(err) = with_scratch::<BE, _>(prepare_bytes - 1, |scratch| set.prepare(module, scratch)) else {
            panic!("the preparation accepted a short arena");
        };
        assert_eq!(
            err.to_string(),
            "gbfv bootstrapping keys preparation: scratch below its query"
        );
    }
}

/// Magma's parameters (`Crypto/Params.m`, `Bootstrapping/Ring_bootstrapping_test.m`): the ring
/// degree `n = m / 2`, the characteristic `p`, the noise bound `K` of the digit extraction and the
/// Hamming weights of the dense and sparse secrets.
const MAGMA_LOG_N: usize = 14;
const MAGMA_K: usize = 15;
const MAGMA_DENSE_H: usize = 1024;
const MAGMA_SPARSE_H: usize = 32;

/// Magma's `t = x^(2^11) - 2^(2^1)` in the subring of conductor `2^15`, the whole ring.
fn magma_ring_bootstrapping_modulus() -> GBFVPlaintextModulus {
    let mut coeffs: Vec<i64> = vec![0; 1 << MAGMA_LOG_N];
    coeffs[0] = -4;
    coeffs[1 << 11] = 1;
    GBFVPlaintextModulus::new(&coeffs).expect("valid plaintext modulus")
}

/// The digit width of the ciphertexts and keys of the Magma bootstrapping tests.
const BOOT_BASE2K: usize = 17;

/// The precision of the ciphertexts of the Magma bootstrapping tests, in place of Magma's
/// ciphertext modulus `q = 2^420`: 19 digits, so that every key under the dense secret, its
/// gadget of 5 digits of 68 bits (Magma's `dnum = 5`) and its guard of one such digit, is
/// `6 * 68 = 408` bits wide, within the 128-bit bound of the dense secret (424 bits in core's
/// `RlweParams` table), as is the tensor key, which covers
/// the `k + t_k <= 340` bits of the products.
const BOOT_K: usize = 19 * BOOT_BASE2K;

/// The gadget digit width and number of digits of the keys under the dense secret.
const BOOT_KEY_DIGIT: usize = 4 * BOOT_BASE2K;
const BOOT_DNUM: usize = 5;

/// The precision of the sparse ciphertext of the inner product, Magma's `sparse_q = 2^60`: the
/// rounding to the grid of `p^2` multiplies its error, about `2^-42`, by `p^2 ~ 2^32`. Its key,
/// 3 digits of 17 bits and a guard digit, is `68` bits wide under the sparse secret, within its
/// 128-bit bound (77 bits in core's `RlweParams` table).
const BOOT_SPARSE_K: usize = 3 * BOOT_BASE2K;

/// A parameter set of the `N = 2^14` bootstrapping runs: the digit width, the precision of the
/// ciphertexts and the gadgets of the keys, each key with a guard of one of its digits, and the
/// schedule presets ([`Self::levels`]). A run validates it against the 128-bit bounds of the
/// secrets: every key under the dense secret within 424 bits, the dense-to-sparse key within
/// 77.
///
/// [`Self::MAGMA`] serves every backend; [`Self::NTT`], of digits too wide for the FFT64
/// backends, only the NTT backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GBFVN14Params {
    /// The name of the set, in benchmark ids.
    pub name: &'static str,
    /// The digit width of the ciphertexts and keys.
    pub base2k: usize,
    /// The precision of the ciphertexts.
    pub k: usize,
    /// The digit width of the automorphism and sparse-to-dense keys.
    pub key_digit: usize,
    /// The number of digits of the automorphism and sparse-to-dense keys.
    pub dnum: usize,
    /// The digit width of the tensor key, whose digits cover `k + t_k`.
    pub tensor_digit: usize,
    /// The precision of the sparse ciphertext of the inner product.
    pub sparse_k: usize,
    /// The digit width of the dense-to-sparse key, whose digits cover `sparse_k`.
    pub sparse_digit: usize,
}

impl GBFVN14Params {
    /// The parameters of the tests, mirroring Magma's: 17-bit digits, which the FFT64 backends
    /// take at this degree (at most 19 at a failure probability of `2^-128`), ciphertexts of 323
    /// bits, keys of 5 digits of 68 bits, a sparse ciphertext of 51 bits and its key of digits of
    /// 17 bits.
    pub const MAGMA: Self = Self {
        name: "magma",
        base2k: BOOT_BASE2K,
        k: BOOT_K,
        key_digit: BOOT_KEY_DIGIT,
        dnum: BOOT_DNUM,
        tensor_digit: BOOT_KEY_DIGIT,
        sparse_k: BOOT_SPARSE_K,
        sparse_digit: BOOT_BASE2K,
    };

    /// The parameters of the NTT backends: 47-bit digits (four 30-bit primes take up to 54 at
    /// this degree and a failure probability of `2^-128`), ciphertexts of 329 bits in 7 limbs
    /// instead of 19, keys of 7 digits of 47 bits and a tensor key of digits of 47 bits; the
    /// sparse ciphertext and its key as [`Self::MAGMA`]'s, the widest its 77-bit bound allows. A
    /// bootstrapping leaves about the noise budget of [`Self::MAGMA`], which tracks the precision
    /// `k` (the worst cases of the presets: 1 bit more for ring, 3 for field).
    pub const NTT: Self = Self {
        name: "ntt",
        base2k: 47,
        k: 329,
        key_digit: 47,
        dnum: 7,
        tensor_digit: 47,
        sparse_k: BOOT_SPARSE_K,
        sparse_digit: BOOT_BASE2K,
    };

    /// The layout of the ciphertexts at degree `n`.
    fn layout(&self, n: usize) -> GLWELayout {
        GLWELayout {
            n: n.into(),
            base2k: self.base2k.into(),
            k: self.k.into(),
            rank: Rank(1),
        }
    }

    /// The schedule preset of ring (`ring`) or field bootstrapping on this set, with the worst
    /// case its calibration measured: that of the preset whose digits and precisions this set
    /// has, whatever its name.
    ///
    /// # Panics
    ///
    /// Panics for a set with the digits and precisions of neither [`Self::MAGMA`] nor
    /// [`Self::NTT`]: there is no schedule preset to return.
    pub fn levels(&self, ring: bool) -> (GBFVBootstrappingLevels, f64) {
        let is = |preset: &Self| {
            Self {
                name: preset.name,
                ..*self
            } == *preset
        };
        if is(&Self::NTT) {
            (n14_ntt_levels(ring), n14_ntt_worst_case(ring))
        } else if is(&Self::MAGMA) {
            (n14_levels(ring), n14_worst_case(ring))
        } else {
            panic!("{}: no schedule preset for these digits and precisions", self.name)
        }
    }
}

/// Magma's field bootstrapping test (`Field_bootstrapping_test.m`): the auxiliary modulus 4, so
/// slots in `[0, 4)`, and the lookup table `[3, 0, 1, 2]`.
const MAGMA_LUT: [u8; 4] = [3, 0, 1, 2];

/// Bootstraps `ct` into `dst` with the operation of the variant of `prepared`.
#[allow(clippy::too_many_arguments)]
fn magma_bootstrap<BE>(
    module: &Module<BE>,
    prepared: &GBFVBootstrappingSetupPrepared<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    ct: &GBFVCiphertextOwned<BE>,
    keys: &GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>,
    keys_layout: &GBFVBootstrappingKeysLayout,
    bytes: usize,
) -> Result<()>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVBootstrappingOps<BE>,
{
    let sparse_k: TorusPrecision = BOOT_SPARSE_K.into();
    with_scratch::<BE, _>(bytes, |scratch| match prepared.params().variant {
        GBFVBootstrappingVariant::Ring { .. } => {
            module.gbfv_ring_bootstrap(prepared, dst, ct, sparse_k, keys, keys_layout, scratch)
        }
        GBFVBootstrappingVariant::Field { .. } => {
            module.gbfv_field_bootstrap(prepared, dst, ct, sparse_k, keys, keys_layout, scratch)
        }
    })
}

/// Ring bootstrapping with Magma's parameters and its test (`Ring_bootstrapping_test.m`), see
/// [`test_magma_bootstrapping`]: random slots in `[0, p)`, decomposition without `stc_first`,
/// the output decrypting to the same slots.
pub fn test_gbfv_ring_bootstrapping<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    test_magma_bootstrapping(module, GBFVBootstrappingVariant::Ring { stc_first: false });
}

/// Field bootstrapping with Magma's parameters and its test (`Field_bootstrapping_test.m`), see
/// [`test_magma_bootstrapping`]: random slots in `[0, 4)`, the auxiliary modulus, and the
/// lookup table `[3, 0, 1, 2]`, the output decrypting to `lut[m]`.
pub fn test_gbfv_field_bootstrapping<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    test_magma_bootstrapping(
        module,
        GBFVBootstrappingVariant::Field {
            lut: MAGMA_LUT.iter().map(|&v| UBig::from(v)).collect(),
            symmetry: LutSymmetry::None,
        },
    );
}

/// The keys of the bootstrapping tests at `N = 2^14`, for the setup and the ciphertexts of
/// `layout`: the automorphism keys of the setup's Galois elements and the sparse-to-dense key of
/// 5 digits of 68 bits and a guard digit under the dense secret, the tensor key of as many such
/// digits as the products need, and the dense-to-sparse key of 3 digits of 17 bits and a guard
/// digit.
fn n14_keys_layout<BE>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetup<BE>,
    prepared: &GBFVBootstrappingSetupPrepared<BE>,
    layout: &GLWELayout,
    p: &GBFVN14Params,
) -> GBFVBootstrappingKeysLayout
where
    BE: GBFVEncodingImpl + GBFVGridImpl + GBFVLinearMapImpl + GBFVScaledTraceImpl,
{
    let galois: Vec<i64> = setup.galois_elements(module, layout.n);
    let dense_key = |dnum: usize| GLWESwitchingKeyLayout {
        n: layout.n,
        base2k: layout.base2k,
        dnum: Dnum(dnum as u32),
        k_aux: TorusPrecision(p.key_digit as u32),
        k_digit: TorusPrecision(p.key_digit as u32),
        k_offset: TorusPrecision(0),
        rank_in: layout.rank,
        rank_out: layout.rank,
    };
    let tensor_k: usize = p.k + prepared.polynomial_ptxt_mod().t_k().as_usize();
    GBFVBootstrappingKeysLayout {
        automorphism_keys: galois
            .iter()
            .map(|&g| {
                (
                    g,
                    GLWEAutomorphismKeyLayout {
                        n: layout.n,
                        base2k: layout.base2k,
                        dnum: Dnum(p.dnum as u32),
                        k_aux: TorusPrecision(p.key_digit as u32),
                        rank: layout.rank,
                        k_digit: TorusPrecision(p.key_digit as u32),
                    },
                )
            })
            .collect(),
        tensor_key: GLWETensorKeyLayout {
            n: layout.n,
            base2k: layout.base2k,
            dnum: Dnum(tensor_k.div_ceil(p.tensor_digit) as u32),
            k_aux: TorusPrecision(p.tensor_digit as u32),
            rank: layout.rank,
            k_digit: TorusPrecision(p.tensor_digit as u32),
        },
        encapsulation: EncapsulationKeysLayout {
            dense_to_sparse: GLWESwitchingKeyLayout {
                dnum: Dnum(p.sparse_k.div_ceil(p.sparse_digit) as u32),
                k_aux: TorusPrecision(p.sparse_digit as u32),
                k_digit: TorusPrecision(p.sparse_digit as u32),
                ..dense_key(1)
            },
            sparse_to_dense: Some(dense_key(p.dnum)),
        },
    }
}

/// Bootstrapping with Magma's parameters and its tests (`Ring_bootstrapping_test.m`,
/// `Field_bootstrapping_test.m`): the whole ring of degree `2^14` (conductor `2^15`),
/// `p = 2^16 + 1`, `t = X^2048 - 4`, so 2048 slots, the SlotToCoeff and CoeffToSlot
/// decompositions `[5, 5, 4]` and `[4, 5, 5]`, `K = 15`, and ternary secrets of Hamming weight
/// 1024 (dense) and 32 (sparse), for the bootstrapping `variant`. As Magma's tests, it encrypts
/// random slots, bootstraps and decrypts them back, `lut[m]` for field bootstrapping.
///
/// Poulpy has no ciphertext modulus: the ciphertexts have 323 bits of precision and every key
/// under the dense secret at most 408, within Magma's `q = 2^420`, with 5 digits as Magma's
/// `dnum` (the bootstrapping constants of this module); the sparse ciphertext of the inner
/// product 51 bits and its key 68,
/// near Magma's `sparse_q = 2^60`. The encryption noise has deviation 3.2, core's, Magma's being
/// `sqrt(20 / 2)`. The ciphertexts and every key are within the 128-bit bounds of their secrets,
/// 424 bits for the dense secret and 77 for the sparse one, which the test validates against
/// core's `RlweParams` table, as the CKKS presets do.
///
/// Before the bootstrapping it checks the refusals, each leaving both ciphertexts unchanged: a
/// ciphertext that does not record `t`, a missing automorphism key, an arena below its query
/// and the operation of the other variant. After it, the ciphertext is unchanged, and the result
/// records `t` and decrypts to the expected slots. It prints the
/// noise budget before and after.
///
/// It then bootstraps again on the calibrated precision schedule preset of these parameters
/// (that of [`test_gbfv_bootstrapping_calibration_n14`]), into a destination at the precision of
/// the last step, prints both timings and asserts the same slots and a noise budget within 5 bits
/// of its own without a schedule or of the worst case the calibration measured without one.
///
/// It then measures the computational budget a bootstrapped ciphertext leaves: the smallest
/// input budget that still bootstraps, found by adding to the body of the input noise of
/// increasing size, two bits at a time, until the result no longer decrypts to the expected
/// slots. That threshold covers both what the next bootstrapping needs before its digit
/// extraction (the leading SlotToCoeff stages) and the headroom that keeps the noise inside the
/// domain the polynomial interpolates (`|e| <= K` after the inner product). The output budget
/// less the threshold is what computation may spend between two bootstraps, which the test
/// prints and asserts positive.
pub fn test_magma_bootstrapping<BE>(module: &Module<BE>, variant: GBFVBootstrappingVariant)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
    let (name, op): (&str, &str) = if ring {
        ("ring bootstrapping", "gbfv_ring_bootstrap")
    } else {
        ("field bootstrapping", "gbfv_field_bootstrap")
    };
    let n: usize = 1 << MAGMA_LOG_N;
    assert_eq!(module.n(), n, "the Magma parameters take a module of degree 2^14");
    let start = std::time::Instant::now();
    let (moduli, setup, layout, prepared, keys_layout) = n14_setup(module, variant.clone(), &GBFVN14Params::MAGMA);
    let t: &GBFVPlaintextModulus = moduli.t();
    let nb_slots: usize = setup.nb_slots();
    assert_eq!(nb_slots, 2048);
    // Without `stc_first`, the stages of 5 and 5 factors keep the slots in place and are
    // deferred; field bootstrapping defers none.
    assert_eq!(setup.stc_deferred(), if ring { 2 } else { 0 });
    assert_eq!(bootstrapping_steps(&prepared), gbfv_bootstrapping_n14_steps(ring));
    eprintln!("{name}: setup in {:?}", start.elapsed());

    // The dense secret of Hamming weight 1024.
    let mut raw: RawSecret<BE> = module.glwe_secret_alloc_from_infos(&layout);
    module.glwe_secret_fill_ternary_hw(&mut raw, MAGMA_DENSE_H, &mut Source::new([0xD5; 32]));
    let mut sk: PreparedSecret<BE> = module.glwe_secret_prepared_alloc_from_infos(&layout);
    module.glwe_secret_prepare(&mut sk, &raw);

    let galois: Vec<i64> = setup.galois_elements(module, layout.n);
    // 128 bits of security against core's table, as the CKKS presets validate: the ciphertexts
    // and every key under the dense secret, the dense-to-sparse key under the sparse one.
    let dense = SecretSpec::of(&raw);
    let secrets = GBFVBootstrappingSecrets {
        dense,
        sparse: SecretSpec::new(n, Distribution::TernaryFixed(MAGMA_SPARSE_H)),
    };
    layout.validate_security_128(&dense, &RlweParams).unwrap();
    keys_layout.validate_security_128(&secrets, &RlweParams).unwrap();
    let start = std::time::Instant::now();
    let set = with_wiped_scratch::<BE, _>(keys_layout.generate_tmp_bytes(module), |scratch| {
        setup.generate_keys(
            module,
            &raw,
            &keys_layout,
            &mut Source::new([0x81; 32]),
            &mut Source::new([0x82; 32]),
            &mut Source::new([0x83; 32]),
            scratch,
        )
    })
    .unwrap();
    let mut keys: GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> =
        with_scratch::<BE, _>(set.prepare_tmp_bytes(module), |scratch| set.prepare(module, scratch)).unwrap();
    drop(set);
    eprintln!(
        "{name}: {} automorphism keys generated and prepared in {:?}",
        galois.len(),
        start.elapsed()
    );

    // Random slots, in `[0, p)` for ring bootstrapping and in `[0, 4)` for field bootstrapping,
    // embedded in the slots of `t` and encrypted under `t`, as Magma's tests; the bootstrapping
    // returns them, through the lookup table for field bootstrapping.
    let p: UBig = moduli.encoder().characteristic().clone();
    let sparsity: usize = n / nb_slots;
    let vector: Vec<UBig> = match &variant {
        GBFVBootstrappingVariant::Ring { .. } => reduced(&pseudo_random(nb_slots, 0xB0, 20), &p),
        GBFVBootstrappingVariant::Field { lut, .. } => reduced(&pseudo_random(nb_slots, 0xB0, 20), &UBig::from(lut.len())),
    };
    let expected: Vec<UBig> = match &variant {
        GBFVBootstrappingVariant::Ring { .. } => vector.clone(),
        GBFVBootstrappingVariant::Field { lut, .. } => {
            vector.iter().map(|m| lut[usize::try_from(m).unwrap()].clone() % &p).collect()
        }
    };
    let embedded: Vec<IBig> = embed(
        module,
        moduli.encoder(),
        &vector.iter().cloned().map(IBig::from).collect::<Vec<IBig>>(),
        sparsity,
        BOOT_BASE2K,
    )
    .unwrap()
    .into_iter()
    .map(IBig::from)
    .collect();
    let (pt, _) = flattened_plaintext(module, t, &embedded);
    let t_prepared: GBFVPlaintextModulusPrepared<BE> = prepare(module, t, &layout, pt.encoded_k());
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(module, &mut ct, &pt, &t_prepared, &sk, &mut EncryptionSources::new(0xB1)).unwrap();
    ct.set_ptxt_mod(moduli.t().clone());
    let before: f64 = noise_budget(module, &ct, &sk).unwrap();

    let bytes: usize = if ring {
        module.gbfv_ring_bootstrap_tmp_bytes(&layout, &layout, &prepared, BOOT_SPARSE_K.into(), &keys_layout)
    } else {
        module.gbfv_field_bootstrap_tmp_bytes(&layout, &layout, &prepared, BOOT_SPARSE_K.into(), &keys_layout)
    };
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let refused = |dst: &mut GBFVCiphertextOwned<BE>,
                   ct: &GBFVCiphertextOwned<BE>,
                   keys: &GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>,
                   bytes: usize,
                   message: &str| {
        let (dst_before, ct_before) = (ciphertext_state::<BE>(dst), ciphertext_state::<BE>(ct));
        let Err(err) = magma_bootstrap(module, &prepared, dst, ct, keys, &keys_layout, bytes) else {
            panic!("{message}: the bootstrapping accepted invalid operands");
        };
        assert_eq!(err.to_string(), format!("{op}: {message}"));
        assert!(ciphertext_state::<BE>(dst) == dst_before, "{message}: wrote the destination");
        assert!(ciphertext_state::<BE>(ct) == ct_before, "{message}: wrote the ciphertext");
    };
    let mut under_p: GBFVCiphertextOwned<BE> = copy_ciphertext(module, &ct);
    under_p.set_ptxt_mod(moduli.p().clone());
    refused(
        &mut dst,
        &under_p,
        &keys,
        bytes,
        "the ciphertext does not record the plaintext modulus t of the setup",
    );
    let missing: i64 = galois[0];
    let key = keys.automorphism_keys.remove(&missing).unwrap();
    refused(
        &mut dst,
        &ct,
        &keys,
        bytes,
        &format!("no automorphism key for X -> X^{missing} covering the input"),
    );
    keys.automorphism_keys.insert(missing, key);
    refused(&mut dst, &ct, &keys, bytes - 1, "scratch below its query");
    // The operation of the other variant.
    {
        let (dst_before, ct_before) = (ciphertext_state::<BE>(&dst), ciphertext_state::<BE>(&ct));
        let Err(err) = with_scratch::<BE, _>(bytes, |scratch| {
            let sparse_k: TorusPrecision = BOOT_SPARSE_K.into();
            if ring {
                module.gbfv_field_bootstrap(&prepared, &mut dst, &ct, sparse_k, &keys, &keys_layout, scratch)
            } else {
                module.gbfv_ring_bootstrap(&prepared, &mut dst, &ct, sparse_k, &keys, &keys_layout, scratch)
            }
        }) else {
            panic!("the operation of the other variant accepted the setup");
        };
        let other_op: &str = if ring { "gbfv_field_bootstrap" } else { "gbfv_ring_bootstrap" };
        let own: &str = if ring { "ring" } else { "field" };
        assert_eq!(
            err.to_string(),
            format!("{other_op}: the setup is one of {own} bootstrapping")
        );
        assert!(ciphertext_state::<BE>(&dst) == dst_before && ciphertext_state::<BE>(&ct) == ct_before);
    }

    let input = ciphertext_state::<BE>(&ct);
    let start = std::time::Instant::now();
    magma_bootstrap(module, &prepared, &mut dst, &ct, &keys, &keys_layout, bytes).unwrap();
    eprintln!("{name}: bootstrapped in {:?}", start.elapsed());
    assert!(ciphertext_state::<BE>(&ct) == input, "the ciphertext is unchanged");
    assert!(
        dst.ptxt_mod().is_some_and(|recorded| Arc::ptr_eq(recorded, moduli.t())),
        "the result records the setup's t"
    );
    assert!(dst.noise().is_none(), "no noise estimate");
    let after: f64 = noise_budget(module, &dst, &sk).unwrap();
    eprintln!("{name}: noise budget {before:.1} bits before, {after:.1} bits after, of {BOOT_K}");

    let decrypted: Vec<IBig> = decrypt(module, &dst, &t_prepared, &sk, BOOT_BASE2K).unwrap();
    let result: Vec<UBig> = retrieve(module, moduli.encoder(), &decrypted, sparsity)
        .unwrap()
        .into_iter()
        .map(|slot| slot % &p)
        .collect();
    assert!(
        result == expected,
        "the bootstrapped ciphertext decrypts to the expected slots"
    );

    // The same bootstrapping on the calibrated precision schedule of these parameters.
    let levels: GBFVBootstrappingLevels = n14_levels(ring);
    let leveled: GBFVBootstrappingSetupPrepared<BE> =
        with_scratch::<BE, _>(setup.prepare_with_levels_tmp_bytes(module, &layout, &levels), |scratch| {
            setup.prepare_with_levels(module, &layout, &levels, scratch)
        })
        .unwrap();
    let out_layout: GLWELayout = GLWELayout {
        k: levels.deferred_k.last().copied().unwrap_or(levels.poly_k),
        ..layout
    };
    let leveled_bytes: usize = if ring {
        module.gbfv_ring_bootstrap_tmp_bytes(&out_layout, &layout, &leveled, BOOT_SPARSE_K.into(), &keys_layout)
    } else {
        module.gbfv_field_bootstrap_tmp_bytes(&out_layout, &layout, &leveled, BOOT_SPARSE_K.into(), &keys_layout)
    };
    let mut leveled_dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&out_layout);
    let start = std::time::Instant::now();
    magma_bootstrap(module, &leveled, &mut leveled_dst, &ct, &keys, &keys_layout, leveled_bytes).unwrap();
    eprintln!("{name}: bootstrapped on the precision schedule in {:?}", start.elapsed());
    assert!(
        ciphertext_state::<BE>(&ct) == input,
        "the schedule leaves the ciphertext unchanged"
    );
    let leveled_after: f64 = noise_budget(module, &leveled_dst, &sk).unwrap();
    eprintln!(
        "{name}: noise budget {leveled_after:.1} bits after bootstrapping on the schedule, of {}",
        out_layout.k.as_usize()
    );
    let t_out: GBFVPlaintextModulusPrepared<BE> = prepare(module, t, &out_layout, pt.encoded_k());
    let decrypted: Vec<IBig> = decrypt(module, &leveled_dst, &t_out, &sk, BOOT_BASE2K).unwrap();
    let result: Vec<UBig> = retrieve(module, moduli.encoder(), &decrypted, sparsity)
        .unwrap()
        .into_iter()
        .map(|slot| slot % &p)
        .collect();
    assert!(result == expected, "the schedule decrypts to the expected slots");
    // Within 5 bits of its own budget without a schedule, or of the worst case the calibration
    // measured without one: a ciphertext of lower noise than usual loses a few bits of its own.
    assert!(
        fresh_passes(leveled_after, after, n14_worst_case(ring)),
        "the schedule keeps the budget: {leveled_after:.1} bits against {after:.1}"
    );

    // The smallest input budget that still bootstraps: noise of `2^level` added to the body.
    let bootstraps = |input: &GBFVCiphertextOwned<BE>| -> bool {
        let mut out: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        magma_bootstrap(module, &prepared, &mut out, input, &keys, &keys_layout, bytes).unwrap();
        let decrypted: Vec<IBig> = decrypt(module, &out, &t_prepared, &sk, BOOT_BASE2K).unwrap();
        let slots: Vec<UBig> = retrieve(module, moduli.encoder(), &decrypted, sparsity)
            .unwrap()
            .into_iter()
            .map(|slot| slot % &p)
            .collect();
        slots == expected
    };
    let mut threshold: Option<f64> = None;
    for level in (-60i64..=-10).step_by(2) {
        // `2^level` on the torus: up to `2^b` units of limb `j`, `2^(b - 17 (j + 1)) = 2^level`.
        let limb: usize = ((-level) as usize).div_ceil(BOOT_BASE2K) - 1;
        let bits: usize = (level + (BOOT_BASE2K * (limb + 1)) as i64) as usize;
        let mut digits: Vec<Vec<i64>> = ciphertext_digits::<BE>(&ct);
        let half: i64 = 1 << bits;
        for (coeff, e) in digits[limb].iter_mut().zip(pseudo_random(n, 0xE0 + limb as u64, 32)) {
            // Uniform in `[-2^b, 2^b)`.
            *coeff += i64::try_from(e.rem_euclid(&IBig::from(2 * half))).unwrap() - half;
        }
        let mut noisy: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        upload_ciphertext_digits::<BE>(&mut noisy, &digits);
        GLWEToBackendMut::<BE>::set_canonical(&mut noisy, false);
        noisy.set_ptxt_mod(moduli.t().clone());
        let budget: f64 = noise_budget(module, &noisy, &sk).unwrap();
        let ok: bool = bootstraps(&noisy);
        eprintln!(
            "{name}: input noise 2^{level}, budget {budget:.1} bits: {}",
            if ok { "bootstraps" } else { "fails" }
        );
        if !ok {
            break;
        }
        threshold = Some(budget);
    }
    let threshold: f64 = threshold.expect("an input with noise 2^-60 bootstraps");
    eprintln!(
        "{name}: computational budget {:.1} bits ({after:.1} after bootstrapping, {threshold:.1} needed to bootstrap)",
        after - threshold
    );
    assert!(after > threshold, "a bootstrapped ciphertext bootstraps again");
}

/// A bootstrapping of the tests: its moduli, setup prepared for one ciphertext layout, keys and
/// secret. [`small_bootstrapping`] builds it at the small parameters of the default suites (the
/// Magma modulus `X^32 - 2`, degree 16, `p = 2^16 + 1`, at the module degree 512, the setup in the
/// subring of degree `dim`, ciphertexts of 323 bits, `K = 15`, ternary secrets of Hamming weight
/// 128 and 32, the keys of [`bootstrapping_keys_layout`]; not secure, the parameters exercise the
/// pipeline), and [`n14_bootstrapping`] at those of the `N = 2^14` tests.
struct TestBootstrapping<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl> {
    moduli: Arc<GBFVBootstrappingModuli<BE>>,
    setup: GBFVBootstrappingSetup<BE>,
    prepared: GBFVBootstrappingSetupPrepared<BE>,
    /// The prepared keys, on the side that evaluates: `None` on a client
    /// ([`GBFVBootstrappingRun::n14_with_client`]).
    keys: Option<GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>>,
    keys_layout: GBFVBootstrappingKeysLayout,
    layout: GLWELayout,
    /// The prepared dense secret, on the side that encrypts and decrypts: `None` on the
    /// evaluated backend of [`GBFVBootstrappingRun::n14_with_client`].
    sk: Option<PreparedSecret<BE>>,
    sparse_k: usize,
    /// The Hamming weight of the dense secret.
    dense_h: usize,
}

/// The setup, prepared setup and keys of a [`TestBootstrapping`] of `variant` in the subring of
/// degree `dim`, with the decompositions `stc` and `cts`.
fn small_bootstrapping<BE>(
    module: &Module<BE>,
    dim: usize,
    stc: &[usize],
    cts: &[usize],
    variant: GBFVBootstrappingVariant,
) -> TestBootstrapping<BE>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>:
        GBFVEncryptionTestModule<BE> + GBFVLinearMapHostOps<BE> + GBFVLinearMapOps<BE> + GBFVPolynomialOps<BE> + GBFVMulOps<BE>,
{
    small_bootstrapping_and_keys(module, dim, stc, cts, variant).0
}

/// [`small_bootstrapping`] and its key set, unprepared: the keys a client sends to the backend
/// that evaluates ([`small_bootstrapping_with_keys`]).
fn small_bootstrapping_and_keys<BE>(
    module: &Module<BE>,
    dim: usize,
    stc: &[usize],
    cts: &[usize],
    variant: GBFVBootstrappingVariant,
) -> (TestBootstrapping<BE>, GBFVBootstrappingKeySet<BE::OwnedBuf, i64>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>:
        GBFVEncryptionTestModule<BE> + GBFVLinearMapHostOps<BE> + GBFVLinearMapOps<BE> + GBFVPolynomialOps<BE> + GBFVMulOps<BE>,
{
    let mut boot: TestBootstrapping<BE> = small_setup(module, dim, stc, cts, variant);
    let (raw, sk) = secret_pair(module, &boot.layout, 0x2B);
    let set = generate_bootstrapping_keys(
        module,
        &boot.setup,
        &raw,
        &boot.keys_layout,
        boot.keys_layout.generate_tmp_bytes(module),
    )
    .unwrap();
    boot.keys = Some(with_scratch::<BE, _>(set.prepare_tmp_bytes(module), |scratch| set.prepare(module, scratch)).unwrap());
    boot.sk = Some(sk);
    (boot, set)
}

/// The setup of [`small_bootstrapping`] with the keys `set` it receives, prepared, and no secret:
/// the side that evaluates.
fn small_bootstrapping_with_keys<BE>(
    module: &Module<BE>,
    dim: usize,
    stc: &[usize],
    cts: &[usize],
    variant: GBFVBootstrappingVariant,
    set: &GBFVBootstrappingKeySet<BE::OwnedBuf, i64>,
) -> TestBootstrapping<BE>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>:
        GBFVEncryptionTestModule<BE> + GBFVLinearMapHostOps<BE> + GBFVLinearMapOps<BE> + GBFVPolynomialOps<BE> + GBFVMulOps<BE>,
{
    let mut boot: TestBootstrapping<BE> = small_setup(module, dim, stc, cts, variant);
    boot.keys = Some(with_scratch::<BE, _>(set.prepare_tmp_bytes(module), |scratch| set.prepare(module, scratch)).unwrap());
    boot
}

/// The moduli, setup, layouts and setup prepared without a schedule of [`small_bootstrapping`],
/// with neither keys nor secret.
fn small_setup<BE>(
    module: &Module<BE>,
    dim: usize,
    stc: &[usize],
    cts: &[usize],
    variant: GBFVBootstrappingVariant,
) -> TestBootstrapping<BE>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>:
        GBFVEncryptionTestModule<BE> + GBFVLinearMapHostOps<BE> + GBFVLinearMapOps<BE> + GBFVPolynomialOps<BE> + GBFVMulOps<BE>,
{
    let moduli: Arc<GBFVBootstrappingModuli<BE>> = setup_moduli(module);
    let params = GBFVBootstrappingParams {
        dim,
        stc_decomposition: stc.to_vec(),
        cts_decomposition: cts.to_vec(),
        noise_bound: MAGMA_K,
        sparse_hamming_weight: MAGMA_SPARSE_H,
        variant,
    };
    let setup: GBFVBootstrappingSetup<BE> = bootstrapping_setup(module, &moduli, params).unwrap();
    let layout: GLWELayout = ct_layout_at(module.n(), 1, BOOT_K);
    let prepared: GBFVBootstrappingSetupPrepared<BE> = prepare_setup(module, &setup, &layout).unwrap();
    let galois: Vec<i64> = setup.galois_elements(module, layout.n);
    let keys_layout: GBFVBootstrappingKeysLayout =
        bootstrapping_keys_layout(&galois, &layout, BOOT_K + prepared.polynomial_ptxt_mod().t_k().as_usize());
    let sparse_k: usize = inner_product_sparse_k(moduli.p());
    TestBootstrapping {
        moduli,
        setup,
        prepared,
        keys: None,
        keys_layout,
        layout,
        sk: None,
        sparse_k,
        dense_h: HAMMING_WEIGHT.min(module.n()),
    }
}

/// The moduli, setup, ciphertext layout, setup prepared without a schedule and keys layout of the
/// `N = 2^14` tests for `variant`: the whole ring of degree `2^14`, `t = X^2048 - 4`, the
/// decompositions `[5, 5, 4]` and `[4, 5, 5]`, `K = 15`, the sparse weight 32, ciphertexts of 323
/// bits and the keys of [`n14_keys_layout`].
#[allow(clippy::type_complexity)]
fn n14_setup<BE>(
    module: &Module<BE>,
    variant: GBFVBootstrappingVariant,
    p: &GBFVN14Params,
) -> (
    Arc<GBFVBootstrappingModuli<BE>>,
    GBFVBootstrappingSetup<BE>,
    GLWELayout,
    GBFVBootstrappingSetupPrepared<BE>,
    GBFVBootstrappingKeysLayout,
)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>:
        GBFVEncryptionTestModule<BE> + GBFVLinearMapHostOps<BE> + GBFVLinearMapOps<BE> + GBFVPolynomialOps<BE> + GBFVMulOps<BE>,
{
    let n: usize = 1 << MAGMA_LOG_N;
    assert_eq!(module.n(), n, "the N = 2^14 parameters take a module of degree 2^14");
    let t: GBFVPlaintextModulus = magma_ring_bootstrapping_modulus();
    let moduli: Arc<GBFVBootstrappingModuli<BE>> = Arc::new(GBFVBootstrappingModuli::new(module, &t, 2, MAGMA_LOG_N).unwrap());
    let params = GBFVBootstrappingParams {
        dim: n,
        stc_decomposition: vec![5, 5, 4],
        cts_decomposition: vec![4, 5, 5],
        noise_bound: MAGMA_K,
        sparse_hamming_weight: MAGMA_SPARSE_H,
        variant,
    };
    let setup: GBFVBootstrappingSetup<BE> = bootstrapping_setup(module, &moduli, params).unwrap();
    let layout: GLWELayout = p.layout(n);
    let prepared: GBFVBootstrappingSetupPrepared<BE> = prepare_setup(module, &setup, &layout).unwrap();
    let keys_layout: GBFVBootstrappingKeysLayout = n14_keys_layout(module, &setup, &prepared, &layout, p);
    // 128 bits of security against core's table: the ciphertexts and every key under the dense
    // secret, the dense-to-sparse key under the sparse one.
    let dense = SecretSpec::new(n, Distribution::TernaryFixed(MAGMA_DENSE_H));
    let secrets = GBFVBootstrappingSecrets {
        dense,
        sparse: SecretSpec::new(n, Distribution::TernaryFixed(MAGMA_SPARSE_H)),
    };
    layout
        .validate_security_128(&dense, &RlweParams)
        .unwrap_or_else(|e| panic!("{}: ciphertexts below 128 bits of security: {e}", p.name));
    keys_layout
        .validate_security_128(&secrets, &RlweParams)
        .unwrap_or_else(|e| panic!("{}: keys below 128 bits of security: {e}", p.name));
    (moduli, setup, layout, prepared, keys_layout)
}

/// A [`TestBootstrapping`] at the parameters of the `N = 2^14` tests
/// ([`test_magma_bootstrapping`]): the whole ring of degree `2^14`, `t = X^2048 - 4`, the
/// decompositions `[5, 5, 4]` and `[4, 5, 5]`, `K = 15`, secrets of Hamming weight 1024 and 32,
/// the digits and precisions of `p` ([`n14_keys_layout`]); the secret and keys of `seed`
/// ([`TestBootstrapping::seeded_keys`]).
fn n14_bootstrapping<BE>(
    module: &Module<BE>,
    variant: GBFVBootstrappingVariant,
    seed: u8,
    p: &GBFVN14Params,
) -> TestBootstrapping<BE>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>:
        GBFVEncryptionTestModule<BE> + GBFVLinearMapHostOps<BE> + GBFVLinearMapOps<BE> + GBFVPolynomialOps<BE> + GBFVMulOps<BE>,
{
    let (moduli, setup, layout, prepared, keys_layout) = n14_setup(module, variant, p);
    let (sk, keys) = seeded_keys(module, &setup, &keys_layout, &layout, MAGMA_DENSE_H, seed);
    TestBootstrapping {
        moduli,
        setup,
        prepared,
        keys: Some(keys),
        keys_layout,
        layout,
        sk: Some(sk),
        sparse_k: p.sparse_k,
        dense_h: MAGMA_DENSE_H,
    }
}

/// A dense secret of Hamming weight `dense_h` at the layout `layout` and the bootstrapping keys of
/// `setup` under it, of the layouts `keys_layout`, all drawn from sources of `seed`.
fn seeded_keys<BE>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetup<BE>,
    keys_layout: &GBFVBootstrappingKeysLayout,
    layout: &GLWELayout,
    dense_h: usize,
    seed: u8,
) -> (PreparedSecret<BE>, GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let (sk, set) = seeded_key_set(module, setup, keys_layout, layout, dense_h, seed);
    let keys: GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> =
        with_scratch::<BE, _>(set.prepare_tmp_bytes(module), |scratch| set.prepare(module, scratch)).unwrap();
    (sk, keys)
}

/// [`seeded_keys`] with the keys unprepared: the set a client generates and sends to the backend
/// that evaluates.
fn seeded_key_set<BE>(
    module: &Module<BE>,
    setup: &GBFVBootstrappingSetup<BE>,
    keys_layout: &GBFVBootstrappingKeysLayout,
    layout: &GLWELayout,
    dense_h: usize,
    seed: u8,
) -> (PreparedSecret<BE>, GBFVBootstrappingKeySet<BE::OwnedBuf, BE::ZnxWord>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut raw: RawSecret<BE> = module.glwe_secret_alloc_from_infos(layout);
    module.glwe_secret_fill_ternary_hw(&mut raw, dense_h, &mut Source::new([seed; 32]));
    let mut sk: PreparedSecret<BE> = module.glwe_secret_prepared_alloc_from_infos(layout);
    module.glwe_secret_prepare(&mut sk, &raw);
    let set = with_wiped_scratch::<BE, _>(keys_layout.generate_tmp_bytes(module), |scratch| {
        setup.generate_keys(
            module,
            &raw,
            keys_layout,
            &mut Source::new([seed ^ 0x11; 32]),
            &mut Source::new([seed ^ 0x22; 32]),
            &mut Source::new([seed ^ 0x33; 32]),
            scratch,
        )
    })
    .unwrap();
    (sk, set)
}

/// The key set `set` of another backend, moved to the backend of `module`, key by key.
fn transfer_key_set<BC, BE>(
    module: &Module<BE>,
    set: &GBFVBootstrappingKeySet<BC::OwnedBuf, i64>,
) -> GBFVBootstrappingKeySet<BE::OwnedBuf, i64>
where
    BC: Backend<ZnxWord = i64>,
    BE: Backend<ZnxWord = i64>,
    BC::OwnedBuf: CopyToHost,
    BE::OwnedBuf: CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    GBFVBootstrappingKeySet {
        automorphism_keys: transfer_automorphism_keys::<BC, BE>(module, &set.automorphism_keys),
        tensor_key: transfer_tensor_key::<BC, BE>(module, &set.tensor_key),
        dense_to_sparse: transfer_switching_key::<BC, BE>(module, &set.dense_to_sparse),
        sparse_to_dense: transfer_switching_key::<BC, BE>(module, &set.sparse_to_dense),
    }
}

/// The switching key `key` of another backend, moved to the backend of `module`.
fn transfer_switching_key<BC, BE>(module: &Module<BE>, key: &RawSwitchingKey<BC>) -> RawSwitchingKey<BE>
where
    BC: Backend<ZnxWord = i64>,
    BE: Backend<ZnxWord = i64>,
    BC::OwnedBuf: CopyToHost,
    BE::OwnedBuf: CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut moved = module.glwe_switching_key_alloc_from_infos(key);
    key.transfer_into(&mut moved);
    moved
}

/// The tensor key `key` of another backend, moved to the backend of `module`.
fn transfer_tensor_key<BC, BE>(module: &Module<BE>, key: &GLWETensorKey<BC::OwnedBuf, i64>) -> GLWETensorKey<BE::OwnedBuf, i64>
where
    BC: Backend<ZnxWord = i64>,
    BE: Backend<ZnxWord = i64>,
    BC::OwnedBuf: CopyToHost,
    BE::OwnedBuf: CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut moved = module.glwe_tensor_key_alloc_from_infos(key);
    key.transfer_into(&mut moved);
    moved
}

/// The automorphism keys `keys` of another backend, moved to the backend of `module`.
fn transfer_automorphism_keys<BC, BE>(
    module: &Module<BE>,
    keys: &HashMap<i64, GLWEAutomorphismKey<BC::OwnedBuf, i64>>,
) -> HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>
where
    BC: Backend<ZnxWord = i64>,
    BE: Backend<ZnxWord = i64>,
    BC::OwnedBuf: CopyToHost,
    BE::OwnedBuf: CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    keys.iter()
        .map(|(&g, key)| {
            let mut moved = module.glwe_automorphism_key_alloc_from_infos(key);
            key.transfer_into(&mut moved);
            (g, moved)
        })
        .collect()
}

/// The ciphertext `ct` of another backend, moved to the backend of `module`, with its plaintext
/// modulus.
fn transfer_ciphertext<BC, BE>(module: &Module<BE>, ct: &GBFVCiphertextOwned<BC>) -> GBFVCiphertextOwned<BE>
where
    BC: Backend<ZnxWord = i64>,
    BE: Backend<ZnxWord = i64>,
    BC::OwnedBuf: CopyToHost,
    BE::OwnedBuf: CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut moved: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(ct);
    (**ct).transfer_into(&mut *moved);
    if let Some(ptxt_mod) = ct.ptxt_mod() {
        moved.set_ptxt_mod(ptxt_mod.clone());
    }
    moved
}

impl<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl> TestBootstrapping<BE> {
    /// The prepared dense secret; panics on the evaluated backend of a run with a client.
    fn sk(&self) -> &PreparedSecret<BE> {
        self.sk.as_ref().expect("the secret lives on the client")
    }

    /// The prepared keys; panics on a client.
    fn keys(&self) -> &GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> {
        self.keys.as_ref().expect("the keys live on the evaluated backend")
    }

    /// The ring element of the subring of degree `dim` whose slots of `t` hold `vector`, embedded
    /// at the module degree.
    fn message(&self, module: &Module<BE>, vector: &[UBig]) -> Vec<IBig> {
        let dim: usize = self.setup.params().dim;
        let slots: Vec<IBig> = vector.iter().cloned().map(IBig::from).collect();
        let poly: Vec<IBig> = embed(module, self.moduli.encoder(), &slots, dim / vector.len(), CT_BASE2K)
            .unwrap()
            .into_iter()
            .map(IBig::from)
            .collect();
        embedded(&poly, module.n())
    }

    /// `t` prepared for the ciphertexts of the setup's layout and plaintexts of `pt_k` bits.
    fn t_prepared(&self, module: &Module<BE>, pt_k: TorusPrecision) -> GBFVPlaintextModulusPrepared<BE>
    where
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        prepare(module, self.moduli.t(), &self.layout, pt_k)
    }

    /// A fresh encryption under `t` of the slots `vector`, from the sources of `seed`.
    fn encrypt(&self, module: &Module<BE>, vector: &[UBig], seed: u8) -> GBFVCiphertextOwned<BE>
    where
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let (pt, _) = flattened_plaintext_at(
            module,
            self.moduli.t(),
            &self.message(module, vector),
            self.layout.base2k.as_usize(),
        );
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&self.layout);
        encrypt(
            module,
            &mut ct,
            &pt,
            &self.t_prepared(module, pt.encoded_k()),
            self.sk(),
            &mut EncryptionSources::new(seed),
        )
        .unwrap();
        ct.set_ptxt_mod(self.moduli.t().clone());
        ct
    }

    /// `ct` bootstrapped with the operation of the setup's variant, in an arena of its query.
    fn bootstrap(&self, module: &Module<BE>, ct: &GBFVCiphertextOwned<BE>) -> GBFVCiphertextOwned<BE>
    where
        Module<BE>: GBFVBootstrappingOps<BE>,
    {
        self.bootstrap_at(module, ct, self.layout.k)
    }

    /// [`Self::bootstrap`] into a destination of the precision `k`.
    fn bootstrap_at(&self, module: &Module<BE>, ct: &GBFVCiphertextOwned<BE>, k: TorusPrecision) -> GBFVCiphertextOwned<BE>
    where
        Module<BE>: GBFVBootstrappingOps<BE>,
    {
        let sparse_k: TorusPrecision = self.sparse_k.into();
        let layout: &GLWELayout = &self.layout;
        let dst_layout: GLWELayout = GLWELayout { k, ..*layout };
        let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&dst_layout);
        match self.setup.params().variant {
            GBFVBootstrappingVariant::Ring { .. } => {
                let bytes =
                    module.gbfv_ring_bootstrap_tmp_bytes(&dst_layout, layout, &self.prepared, sparse_k, &self.keys_layout);
                with_scratch::<BE, _>(bytes, |s| {
                    module.gbfv_ring_bootstrap(&self.prepared, &mut dst, ct, sparse_k, self.keys(), &self.keys_layout, s)
                })
            }
            GBFVBootstrappingVariant::Field { .. } => {
                let bytes =
                    module.gbfv_field_bootstrap_tmp_bytes(&dst_layout, layout, &self.prepared, sparse_k, &self.keys_layout);
                with_scratch::<BE, _>(bytes, |s| {
                    module.gbfv_field_bootstrap(&self.prepared, &mut dst, ct, sparse_k, self.keys(), &self.keys_layout, s)
                })
            }
        }
        .unwrap();
        dst
    }

    /// The slots of `t` that `ct` decrypts to, modulo `p`: the coefficients of the subring of
    /// degree `dim`, through the batch encoder.
    fn slots(&self, module: &Module<BE>, ct: &GBFVCiphertextOwned<BE>, nb_slots: usize) -> Vec<UBig>
    where
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let dim: usize = self.setup.params().dim;
        let t_prepared: GBFVPlaintextModulusPrepared<BE> = prepare(
            module,
            self.moduli.t(),
            &GLWELayout {
                k: ct.k(),
                ..self.layout
            },
            TorusPrecision(64),
        );
        let decrypted: Vec<IBig> = decrypt(module, ct, &t_prepared, self.sk(), self.layout.base2k.as_usize()).unwrap();
        let stride: usize = module.n() / dim;
        for (index, c) in decrypted.iter().enumerate() {
            assert!(
                index % stride == 0 || *c == IBig::ZERO,
                "the result lives in the subring of degree {dim}"
            );
        }
        let subring: Vec<IBig> = decrypted.into_iter().step_by(stride).collect();
        let p: &UBig = self.moduli.encoder().characteristic();
        retrieve(module, self.moduli.encoder(), &subring, dim / nb_slots)
            .unwrap()
            .into_iter()
            .map(|slot| slot % p)
            .collect()
    }
}

/// One step of the bootstrapping, as [`GBFVBootstrappingRun::steps`] lists them in the order
/// the bootstrapping runs them: the operations it is built from, without the precision and
/// plaintext-modulus switches between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GBFVBootstrappingStep {
    /// The SlotToCoeff stage of the setup's map `i`
    /// ([`GBFVBootstrappingSetupPrepared::stc_maps`]): before the inner product from the number
    /// of deferred stages on, after the polynomial below it.
    SlotToCoeff(usize),
    /// The field multiplier of a field setup without SlotToCoeff stages.
    StcMultiplier,
    /// The inner product with the sparse secret, its grid rounding included.
    InnerProduct,
    /// The scaled trace to the slots' subring.
    ScaledTrace,
    /// The CoeffToSlot stage of the setup's map `i`
    /// ([`GBFVBootstrappingSetupPrepared::cts_maps`]).
    CoeffToSlot(usize),
    /// The folded constant of a setup without CoeffToSlot stages.
    CtsMultiplier,
    /// The digit-extraction polynomial.
    Polynomial,
}

impl std::fmt::Display for GBFVBootstrappingStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SlotToCoeff(i) => write!(f, "stc{i}"),
            Self::StcMultiplier => write!(f, "stc_multiplier"),
            Self::InnerProduct => write!(f, "inner_product"),
            Self::ScaledTrace => write!(f, "scaled_trace"),
            Self::CoeffToSlot(i) => write!(f, "cts{i}"),
            Self::CtsMultiplier => write!(f, "cts_multiplier"),
            Self::Polynomial => write!(f, "polynomial"),
        }
    }
}

/// The steps of [`GBFVBootstrappingRun::n14`] for `ring`, without building it: the SlotToCoeff
/// stage after the two deferred ones, the inner product, the trace, the three CoeffToSlot stages,
/// the polynomial and the two deferred stages for ring bootstrapping, the three SlotToCoeff stages
/// first for field bootstrapping.
pub fn gbfv_bootstrapping_n14_steps(ring: bool) -> Vec<GBFVBootstrappingStep> {
    use GBFVBootstrappingStep::*;
    let middle = [
        InnerProduct,
        ScaledTrace,
        CoeffToSlot(0),
        CoeffToSlot(1),
        CoeffToSlot(2),
        Polynomial,
    ];
    if ring {
        [&[SlotToCoeff(2)][..], &middle, &[SlotToCoeff(0), SlotToCoeff(1)]].concat()
    } else {
        [&[SlotToCoeff(0), SlotToCoeff(1), SlotToCoeff(2)][..], &middle].concat()
    }
}

/// The steps of the bootstrapping of `setup`, in the order it runs them.
fn bootstrapping_steps<BE: GBFVBootstrappingImpl>(setup: &GBFVBootstrappingSetupPrepared<BE>) -> Vec<GBFVBootstrappingStep> {
    use GBFVBootstrappingStep::*;
    let ring: bool = matches!(setup.params().variant, GBFVBootstrappingVariant::Ring { .. });
    let deferred: usize = setup.stc_deferred();
    let mut steps: Vec<GBFVBootstrappingStep> = (deferred..setup.stc_maps().len()).map(SlotToCoeff).collect();
    if !ring && setup.stc_maps().is_empty() {
        steps.push(StcMultiplier);
    }
    steps.extend([InnerProduct, ScaledTrace]);
    steps.extend((0..setup.cts_maps().len()).map(CoeffToSlot));
    if setup.cts_maps().is_empty() {
        steps.push(CtsMultiplier);
    }
    steps.push(Polynomial);
    steps.extend((0..deferred).map(SlotToCoeff));
    steps
}

impl<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl> TestBootstrapping<BE> {
    /// The bootstrapping of `a` replayed step by step through the API, each operation in an arena
    /// of its own query, as the bootstrapping runs it: at each step's precision, with the
    /// precision and plaintext-modulus switches between them. It stops before `stop`, returning
    /// that step's input and the precision of its output, or runs to the end, returning the
    /// result and its precision.
    fn replay(
        &self,
        module: &Module<BE>,
        a: &GBFVCiphertextOwned<BE>,
        stop: Option<GBFVBootstrappingStep>,
    ) -> (GBFVCiphertextOwned<BE>, TorusPrecision)
    where
        Module<BE>: GBFVEncryptionTestModule<BE> + GBFVLinearMapOps<BE> + GBFVPolynomialOps<BE> + GBFVMulOps<BE>,
    {
        use GBFVBootstrappingStep::*;
        let setup: &GBFVBootstrappingSetupPrepared<BE> = &self.prepared;
        let moduli: &GBFVBootstrappingModuli<BE> = &self.moduli;
        let levels: &GBFVBootstrappingLevels = setup.levels();
        let layout: GLWELayout = self.layout;
        let sparse_k: TorusPrecision = self.sparse_k.into();
        let keys = self.keys();
        // The query of an operation looking up automorphism keys is the largest over their layouts.
        let keys_layout: &GBFVBootstrappingKeysLayout = &self.keys_layout;
        let ring: bool = matches!(setup.params().variant, GBFVBootstrappingVariant::Ring { .. });
        let at = |k: TorusPrecision| GLWELayout { k, ..layout };
        let switch = |cur: &GBFVCiphertextOwned<BE>, k: TorusPrecision| {
            let mut out: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&at(k));
            with_scratch::<BE, _>(module.gbfv_mod_switch_tmp_bytes(&at(k), cur), |s| {
                module.gbfv_mod_switch_into(&mut out, cur, s)
            })
            .unwrap();
            out
        };
        let (dense_to_sparse, sparse_to_dense) = keys.encapsulation_keys();
        let (dense_to_sparse, sparse_to_dense) = (dense_to_sparse.to_backend_ref(), sparse_to_dense.to_backend_ref());

        let mut cur: GBFVCiphertextOwned<BE> = switch(a, levels.leading_k);
        module
            .gbfv_switch_ptxt_mod_assign(&mut cur, moduli, GBFVBootstrappingModulus::P)
            .unwrap();
        let mut deferred_started: bool = false;
        for step in bootstrapping_steps(setup) {
            let deferred: bool = matches!(step, SlotToCoeff(i) if i < setup.stc_deferred());
            if step == Polynomial {
                let modulus = if ring {
                    GBFVBootstrappingModulus::TSquare
                } else {
                    GBFVBootstrappingModulus::T
                };
                module.gbfv_switch_ptxt_mod_assign(&mut cur, moduli, modulus).unwrap();
                if cur.k() != levels.poly_k {
                    cur = switch(&cur, levels.poly_k);
                }
            }
            if deferred && !deferred_started {
                module
                    .gbfv_switch_ptxt_mod_assign(&mut cur, moduli, GBFVBootstrappingModulus::P)
                    .unwrap();
                deferred_started = true;
            }
            let out_k: TorusPrecision = match step {
                SlotToCoeff(i) if i < setup.stc_deferred() => levels.deferred_k[i],
                SlotToCoeff(_) => levels.leading_k,
                InnerProduct => layout.k,
                CoeffToSlot(i) => levels.cts_k[i],
                Polynomial => levels.poly_k,
                StcMultiplier | ScaledTrace | CtsMultiplier => cur.k(),
            };
            if stop == Some(step) {
                return (cur, out_k);
            }
            let mut out: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&at(out_k));
            match step {
                SlotToCoeff(i) | CoeffToSlot(i) => {
                    let map = match step {
                        SlotToCoeff(_) => &setup.stc_maps()[i],
                        _ => &setup.cts_maps()[i],
                    };
                    let bytes: usize = keys_layout
                        .automorphism_key_layouts()
                        .map(|key| module.gbfv_linear_map_apply_tmp_bytes(&out, &cur, map, key))
                        .max()
                        .unwrap_or(0);
                    with_scratch::<BE, _>(bytes, |s| module.gbfv_linear_map_apply_into(&mut out, &cur, map, keys, s)).unwrap();
                }
                StcMultiplier | CtsMultiplier => {
                    let multiplier = match step {
                        StcMultiplier => setup.stc_multiplier(),
                        _ => setup.cts_multiplier(),
                    }
                    .expect("a setup without stages has its multiplier");
                    with_scratch::<BE, _>(module.gbfv_mul_pt_tmp_bytes(&cur, &cur, multiplier), |s| {
                        module.gbfv_mul_pt_assign(&mut cur, multiplier, s)
                    })
                    .unwrap();
                    continue;
                }
                InnerProduct => {
                    let bytes: usize = module.gbfv_inner_product_tmp_bytes(
                        &out,
                        &cur,
                        setup.grid(),
                        sparse_k,
                        &dense_to_sparse,
                        &sparse_to_dense,
                    );
                    with_scratch::<BE, _>(bytes, |s| {
                        module.gbfv_inner_product(setup.grid(), &mut out, &cur, sparse_k, &dense_to_sparse, &sparse_to_dense, s)
                    })
                    .unwrap();
                }
                ScaledTrace => {
                    let bytes: usize = keys_layout
                        .automorphism_key_layouts()
                        .map(|key| module.gbfv_scaled_trace_tmp_bytes(&cur, &cur, key))
                        .max()
                        .unwrap_or(0);
                    with_scratch::<BE, _>(bytes, |s| {
                        module.gbfv_scaled_trace_assign(Degree(setup.nb_slots() as u32), &mut cur, keys, s)
                    })
                    .unwrap();
                    continue;
                }
                Polynomial => {
                    let tsk = keys.tensor_key();
                    let bytes: usize = module.gbfv_polynomial_evaluate_tmp_bytes(&out, &cur, setup.polynomial_ptxt_mod(), tsk);
                    with_scratch::<BE, _>(bytes, |s| {
                        module.gbfv_polynomial_evaluate(&mut out, &cur, setup.polynomial(), setup.polynomial_ptxt_mod(), tsk, s)
                    })
                    .unwrap();
                }
            }
            cur = out;
        }
        assert!(stop.is_none(), "{stop:?} is not a step of the setup");
        module
            .gbfv_switch_ptxt_mod_assign(&mut cur, moduli, GBFVBootstrappingModulus::T)
            .unwrap();
        let k: TorusPrecision = cur.k();
        (cur, k)
    }
}

impl<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl> TestBootstrapping<BE>
where
    Module<BE>:
        GBFVEncryptionTestModule<BE> + GBFVLinearMapHostOps<BE> + GBFVLinearMapOps<BE> + GBFVPolynomialOps<BE> + GBFVMulOps<BE>,
{
    /// Prepares the setup on the schedule preset of `params` when `scheduled`.
    fn n14_schedule(&mut self, module: &Module<BE>, ring: bool, scheduled: bool, params: &GBFVN14Params) {
        if scheduled {
            let (levels, _): (GBFVBootstrappingLevels, f64) = params.levels(ring);
            self.prepared = with_scratch::<BE, _>(
                self.setup.prepare_with_levels_tmp_bytes(module, &self.layout, &levels),
                |scratch| self.setup.prepare_with_levels(module, &self.layout, &levels, scratch),
            )
            .unwrap();
        }
    }
}

/// The input slots of the `N = 2^14` runs and the slots their bootstrapping returns.
fn n14_slots<BE>(boot: &TestBootstrapping<BE>, variant: &GBFVBootstrappingVariant) -> (Vec<UBig>, Vec<UBig>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
{
    let p: UBig = boot.moduli.encoder().characteristic().clone();
    let vector: Vec<UBig> = bootstrapping_input(variant, boot.setup.nb_slots(), &p, 0xB1);
    let expected: Vec<UBig> = bootstrapped_slots(variant, &vector, &p);
    (vector, expected)
}

/// The ring or field bootstrapping of the `N = 2^14` tests ([`test_magma_bootstrapping`]), built
/// once for a benchmark: the setup, prepared on the schedule preset of the tests or without a
/// schedule, the keys of a seeded secret, an encryption of random slots and the slots its
/// bootstrapping returns. [`Self::check`] verifies a bootstrapping's result, and
/// [`Self::step_input`] gives the input of each step, as the bootstrapping computes it.
///
/// [`Self::n14_with_client`] splits the run as an application does: a client backend holds the
/// secret, generates the keys and encrypts, and the evaluated backend holds only the setup, the
/// prepared keys and the ciphertexts.
pub struct GBFVBootstrappingRun<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl> {
    boot: TestBootstrapping<BE>,
    input: GBFVCiphertextOwned<BE>,
    expected: Vec<UBig>,
    /// With a client: a result moved to the client and decrypted there, as its slots and noise
    /// budget. `None` when the evaluated backend holds the secret.
    on_client: Option<ClientCheck<BE>>,
}

/// The slots and noise budget of a result, decrypted on the client of a
/// [`GBFVBootstrappingRun::n14_with_client`].
type ClientCheck<BE> = Box<dyn Fn(&GBFVCiphertextOwned<BE>) -> (Vec<UBig>, f64)>;

/// The variant of the `N = 2^14` runs: ring bootstrapping, or field bootstrapping with the lookup
/// table of the tests.
fn n14_variant(ring: bool) -> GBFVBootstrappingVariant {
    if ring {
        GBFVBootstrappingVariant::Ring { stc_first: false }
    } else {
        GBFVBootstrappingVariant::Field {
            lut: MAGMA_LUT.iter().map(|&v| UBig::from(v)).collect(),
            symmetry: LutSymmetry::None,
        }
    }
}

impl<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl> GBFVBootstrappingRun<BE>
where
    Module<BE>:
        GBFVEncryptionTestModule<BE> + GBFVLinearMapHostOps<BE> + GBFVLinearMapOps<BE> + GBFVPolynomialOps<BE> + GBFVMulOps<BE>,
{
    /// Ring bootstrapping (`ring`) or field bootstrapping with the lookup table of the tests, at
    /// the parameters of the `N = 2^14` tests, on their schedule preset when `scheduled`, for a
    /// module of degree `2^14`.
    pub fn n14(module: &Module<BE>, ring: bool, scheduled: bool) -> Self {
        Self::n14_with_params(module, ring, scheduled, &GBFVN14Params::MAGMA)
    }

    /// [`Self::n14`] on the parameter set `params`, on its schedule preset when `scheduled`;
    /// panics unless `params` keeps 128 bits of security. A set of [`GBFVN14Params::NTT`]'s digits
    /// takes an NTT backend.
    pub fn n14_with_params(module: &Module<BE>, ring: bool, scheduled: bool, params: &GBFVN14Params) -> Self {
        let variant: GBFVBootstrappingVariant = n14_variant(ring);
        let mut boot: TestBootstrapping<BE> = n14_bootstrapping(module, variant.clone(), 0xBE, params);
        boot.n14_schedule(module, ring, scheduled, params);
        let (vector, expected) = n14_slots(&boot, &variant);
        let input: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0xB2);
        Self {
            boot,
            input,
            expected,
            on_client: None,
        }
    }

    /// [`Self::n14_with_params`] with the client `client`: it samples the secret, generates the keys and
    /// encrypts the input, of the same seeds as [`Self::n14`], and decrypts the results
    /// [`Self::check`] reads; `module` receives the keys and the input, and prepares the keys and
    /// the setup itself. The secret never reaches `module`.
    pub fn n14_with_client<BC>(
        module: &Module<BE>,
        client: Module<BC>,
        ring: bool,
        scheduled: bool,
        params: &GBFVN14Params,
    ) -> Self
    where
        BE: 'static,
        BC: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl + 'static,
        Module<BC>: GBFVEncryptionTestModule<BC>
            + GBFVLinearMapHostOps<BC>
            + GBFVLinearMapOps<BC>
            + GBFVPolynomialOps<BC>
            + GBFVMulOps<BC>,
        BE::OwnedBuf: CopyToHost + CopyFromHost,
        BC::OwnedBuf: CopyToHost + CopyFromHost,
    {
        let variant: GBFVBootstrappingVariant = n14_variant(ring);
        // The client's side: the setup its encoder and layouts come from, the secret and the keys.
        let (moduli, setup, layout, prepared, keys_layout) = n14_setup(&client, variant.clone(), params);
        let (sk, set) = seeded_key_set(&client, &setup, &keys_layout, &layout, MAGMA_DENSE_H, 0xBE);
        let client_boot: TestBootstrapping<BC> = TestBootstrapping {
            moduli,
            setup,
            prepared,
            keys: None,
            keys_layout,
            layout,
            sk: Some(sk),
            sparse_k: params.sparse_k,
            dense_h: MAGMA_DENSE_H,
        };
        // The evaluated backend's side: its own setup, and the keys it receives, prepared.
        let (moduli, setup, layout, prepared, keys_layout) = n14_setup(module, variant.clone(), params);
        let moved = transfer_key_set::<BC, BE>(module, &set);
        drop(set);
        let keys: GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> =
            with_scratch::<BE, _>(moved.prepare_tmp_bytes(module), |scratch| moved.prepare(module, scratch)).unwrap();
        let mut boot: TestBootstrapping<BE> = TestBootstrapping {
            moduli,
            setup,
            prepared,
            keys: Some(keys),
            keys_layout,
            layout,
            sk: None,
            sparse_k: params.sparse_k,
            dense_h: MAGMA_DENSE_H,
        };
        boot.n14_schedule(module, ring, scheduled, params);
        let (vector, expected) = n14_slots(&boot, &variant);
        let input: GBFVCiphertextOwned<BE> = transfer_ciphertext::<BC, BE>(module, &client_boot.encrypt(&client, &vector, 0xB2));
        let nb_slots: usize = boot.setup.nb_slots();
        let on_client: ClientCheck<BE> = Box::new(move |out: &GBFVCiphertextOwned<BE>| {
            let out: GBFVCiphertextOwned<BC> = transfer_ciphertext::<BE, BC>(&client, out);
            let slots: Vec<UBig> = client_boot.slots(&client, &out, nb_slots);
            (slots, noise_budget(&client, &out, client_boot.sk()).unwrap())
        });
        Self {
            boot,
            input,
            expected,
            on_client: Some(on_client),
        }
    }

    /// The prepared setup.
    pub fn setup(&self) -> &GBFVBootstrappingSetupPrepared<BE> {
        &self.boot.prepared
    }

    /// The prepared keys.
    pub fn keys(&self) -> &GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> {
        self.boot.keys()
    }

    /// The layouts of the keys.
    pub fn keys_layout(&self) -> &GBFVBootstrappingKeysLayout {
        &self.boot.keys_layout
    }

    /// The precision of the sparse ciphertext of the inner product.
    pub fn sparse_k(&self) -> TorusPrecision {
        self.boot.sparse_k.into()
    }

    /// The encryption the bootstrapping reads.
    pub fn input(&self) -> &GBFVCiphertextOwned<BE> {
        &self.input
    }

    /// The layout of the bootstrapping's result: the setup's, at the precision of the last step.
    pub fn output_layout(&self) -> GLWELayout {
        let levels: &GBFVBootstrappingLevels = self.boot.prepared.levels();
        GLWELayout {
            k: levels.deferred_k.last().copied().unwrap_or(levels.poly_k),
            ..self.boot.layout
        }
    }

    /// The steps of the bootstrapping, in the order it runs them.
    pub fn steps(&self) -> Vec<GBFVBootstrappingStep> {
        bootstrapping_steps(&self.boot.prepared)
    }

    /// The input of `step`, as the bootstrapping of [`Self::input`] computes it, and the layout of
    /// the step's output.
    pub fn step_input(&self, module: &Module<BE>, step: GBFVBootstrappingStep) -> (GBFVCiphertextOwned<BE>, GLWELayout) {
        let (input, k) = self.boot.replay(module, &self.input, Some(step));
        (input, GLWELayout { k, ..self.boot.layout })
    }

    /// The noise budget of `out`, a bootstrapping of [`Self::input`], in bits; panics unless it
    /// decrypts to the slots the bootstrapping returns.
    pub fn check(&self, module: &Module<BE>, out: &GBFVCiphertextOwned<BE>) -> f64 {
        let (slots, budget): (Vec<UBig>, f64) = match &self.on_client {
            Some(on_client) => on_client(out),
            None => (
                self.boot.slots(module, out, self.boot.setup.nb_slots()),
                noise_budget(module, out, self.boot.sk()).unwrap(),
            ),
        };
        assert_eq!(slots, self.expected, "the bootstrapping decrypts to the expected slots");
        budget
    }
}

/// The step-by-step replay of [`GBFVBootstrappingRun`] reproduces the bootstrapping bit for bit:
/// ring and field bootstrapping at small parameters, with SlotToCoeff and CoeffToSlot stages
/// (deferred ones for ring) and without any (the multipliers), each without a schedule and on the
/// schedule of [`test_gbfv_bootstrapping_levels`]. The replay stops before each step it lists.
pub fn test_gbfv_bootstrapping_steps<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    use GBFVBootstrappingStep::*;
    for (dim, stc, cts) in [(64usize, vec![1usize, 1, 2], vec![2usize, 1, 1]), (16, vec![], vec![])] {
        for variant in [
            GBFVBootstrappingVariant::Ring { stc_first: false },
            magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
        ] {
            let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
            let mut boot: TestBootstrapping<BE> = small_bootstrapping(module, dim, &stc, &cts, variant.clone());
            let p: UBig = boot.moduli.encoder().characteristic().clone();
            let vector: Vec<UBig> = bootstrapping_input(&variant, boot.setup.nb_slots(), &p, 0xC3);
            let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0xC4);
            for scheduled in [false, true] {
                let context: String = format!("{variant:?}, dim {dim}, scheduled {scheduled}");
                if scheduled {
                    let levels: GBFVBootstrappingLevels = small_levels(ring, dim == 16);
                    boot.prepared = with_scratch::<BE, _>(
                        boot.setup.prepare_with_levels_tmp_bytes(module, &boot.layout, &levels),
                        |scratch| boot.setup.prepare_with_levels(module, &boot.layout, &levels, scratch),
                    )
                    .unwrap();
                }
                let steps: Vec<GBFVBootstrappingStep> = bootstrapping_steps(&boot.prepared);
                let expected: Vec<GBFVBootstrappingStep> = match (dim, ring) {
                    (64, true) => vec![
                        SlotToCoeff(2),
                        InnerProduct,
                        ScaledTrace,
                        CoeffToSlot(0),
                        CoeffToSlot(1),
                        CoeffToSlot(2),
                        Polynomial,
                        SlotToCoeff(0),
                        SlotToCoeff(1),
                    ],
                    (64, false) => vec![
                        SlotToCoeff(0),
                        SlotToCoeff(1),
                        SlotToCoeff(2),
                        InnerProduct,
                        ScaledTrace,
                        CoeffToSlot(0),
                        CoeffToSlot(1),
                        CoeffToSlot(2),
                        Polynomial,
                    ],
                    (_, true) => vec![InnerProduct, ScaledTrace, CtsMultiplier, Polynomial],
                    (_, false) => vec![StcMultiplier, InnerProduct, ScaledTrace, CtsMultiplier, Polynomial],
                };
                assert_eq!(steps, expected, "{context}: the steps");
                let levels: &GBFVBootstrappingLevels = boot.prepared.levels();
                let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
                let (replayed, k) = boot.replay(module, &ct, None);
                assert_eq!(k, out_k, "{context}: the precision of the replay");
                let bootstrapped: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, &ct, out_k);
                assert!(
                    ciphertext_state::<BE>(&replayed) == ciphertext_state::<BE>(&bootstrapped),
                    "{context}: the replay reproduces the bootstrapping"
                );
                for step in steps {
                    let (input, _) = boot.replay(module, &ct, Some(step));
                    assert_eq!(input.n(), boot.layout.n, "{context}: the input of {step}");
                }
            }
        }
    }
}

/// The calibration of a precision schedule refuses, before any draw, a calibration without seeds,
/// a negative tolerance (per point or combined), a dense distribution it cannot draw (none, zero, a weight above the
/// degree, a probability outside `[0, 1]`), a setup prepared with a schedule and an arena below
/// its query.
pub fn test_gbfv_bootstrapping_calibration_rejects_invalid_parameters<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    const OP: &str = "gbfv bootstrapping calibration";
    let boot: TestBootstrapping<BE> =
        small_bootstrapping(module, 16, &[], &[], GBFVBootstrappingVariant::Ring { stc_first: false });
    let valid = GBFVBootstrappingCalibration::new(Distribution::TernaryFixed(boot.dense_h), boot.sparse_k.into());
    let bytes: usize = boot
        .setup
        .calibrate_levels_tmp_bytes(module, &boot.prepared, &boot.keys_layout, &valid);
    let refused = |prepared: &GBFVBootstrappingSetupPrepared<BE>,
                   calibration: &GBFVBootstrappingCalibration,
                   bytes: usize,
                   message: &str| {
        let mut source = Source::new([0x5E; 32]);
        let first: [u8; 32] = Source::new([0x5E; 32]).new_seed();
        let err = with_scratch::<BE, _>(bytes, |scratch| {
            boot.setup
                .calibrate_levels(module, prepared, &boot.keys_layout, calibration, &mut source, scratch)
        })
        .unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert_eq!(source.new_seed(), first, "{message}: drew from the source");
    };
    let n: usize = boot.layout.n.as_usize();
    refused(
        &boot.prepared,
        &GBFVBootstrappingCalibration { seeds: 0, ..valid },
        bytes,
        "the calibration needs a seed",
    );
    refused(
        &boot.prepared,
        &GBFVBootstrappingCalibration {
            tolerance_bits: -1.0,
            ..valid
        },
        bytes,
        "the tolerances must not be negative",
    );
    refused(
        &boot.prepared,
        &GBFVBootstrappingCalibration {
            combined_tolerance_bits: -1.0,
            ..valid
        },
        bytes,
        "the tolerances must not be negative",
    );
    for dense in [
        Distribution::NONE,
        Distribution::ZERO,
        Distribution::TernaryFixed(n + 1),
        Distribution::TernaryProb(1.5),
    ] {
        refused(
            &boot.prepared,
            &GBFVBootstrappingCalibration { dense, ..valid },
            bytes,
            &format!("the calibration cannot draw a dense secret of {dense:?} at degree {n}"),
        );
    }
    let scheduled: GBFVBootstrappingSetupPrepared<BE> = with_scratch::<BE, _>(
        boot.setup
            .prepare_with_levels_tmp_bytes(module, &boot.layout, &small_levels(true, true)),
        |scratch| {
            boot.setup
                .prepare_with_levels(module, &boot.layout, &small_levels(true, true), scratch)
        },
    )
    .unwrap();
    refused(&scheduled, &valid, bytes, "the setup must be prepared without a schedule");
    refused(&boot.prepared, &valid, bytes - 1, "scratch below its query");
}

/// How far a ciphertext's budget may fall on a schedule, in bits ([`fresh_passes`]): the points of
/// a schedule are calibrated one at a time within 1 bit each, so their losses add up, and the
/// budget of a single bootstrapping, the largest of its noise coefficients, varies by about 2 bits
/// at the degree 512 of the small parameters, so the difference of two runs by up to 4.
const FRESH_TOLERANCE_BITS: f64 = 5.0;

/// Whether a ciphertext bootstrapped to `scheduled` bits on a schedule, and to `plain` bits without
/// one, keeps its budget: within [`FRESH_TOLERANCE_BITS`] of its own without a schedule (a
/// ciphertext of high noise, which the schedule barely touches), or of the worst case
/// `worst_case` the calibration measured without one (a ciphertext of low noise, which loses more
/// of its own budget but stays near the worst case).
fn fresh_passes(scheduled: f64, plain: f64, worst_case: f64) -> bool {
    scheduled >= plain - FRESH_TOLERANCE_BITS || scheduled >= worst_case - FRESH_TOLERANCE_BITS
}

/// The fresh secrets of `seeds`, none of the calibration's, each with its own keys and encryption
/// of `vector`, bootstrapped without a schedule and on `levels`: each must decrypt to the expected
/// slots both ways and keep its budget ([`fresh_passes`] against `worst_case`). Returns the seeds
/// that do not keep it, after reporting every one.
fn fresh_failures<BE>(
    module: &Module<BE>,
    boot: &mut TestBootstrapping<BE>,
    levels: &GBFVBootstrappingLevels,
    worst_case: f64,
    vector: &[UBig],
    seeds: std::ops::Range<u8>,
) -> Vec<String>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let mut scheduled: GBFVBootstrappingSetupPrepared<BE> = with_scratch::<BE, _>(
        boot.setup.prepare_with_levels_tmp_bytes(module, &boot.layout, levels),
        |scratch| boot.setup.prepare_with_levels(module, &boot.layout, levels, scratch),
    )
    .unwrap();
    let variant: GBFVBootstrappingVariant = boot.setup.params().variant.clone();
    let expected: Vec<UBig> = bootstrapped_slots(&variant, vector, boot.moduli.encoder().characteristic());
    let nb: usize = boot.setup.nb_slots();
    let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
    let mut failures: Vec<String> = Vec::new();
    for seed in seeds {
        let (sk, keys) = seeded_keys(module, &boot.setup, &boot.keys_layout, &boot.layout, boot.dense_h, seed);
        let (mut sk, mut keys) = (Some(sk), Some(keys));
        std::mem::swap(&mut boot.sk, &mut sk);
        std::mem::swap(&mut boot.keys, &mut keys);
        let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, vector, seed);
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
        assert_eq!(boot.slots(module, &out, nb), expected, "seed {seed:#x}: without a schedule");
        let plain: f64 = noise_budget(module, &out, boot.sk()).unwrap();
        std::mem::swap(&mut boot.prepared, &mut scheduled);
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, &ct, out_k);
        assert_eq!(boot.slots(module, &out, nb), expected, "seed {seed:#x}: on the schedule");
        let leveled: f64 = noise_budget(module, &out, boot.sk()).unwrap();
        std::mem::swap(&mut boot.prepared, &mut scheduled);
        std::mem::swap(&mut boot.sk, &mut sk);
        std::mem::swap(&mut boot.keys, &mut keys);
        let passes: bool = fresh_passes(leveled, plain, worst_case);
        eprintln!(
            "  seed {seed:#x}: {plain:.1} bits without a schedule, {leveled:.1} on it{}",
            if passes { "" } else { " FAILS" }
        );
        if !passes {
            failures.push(format!("{seed:#x}: {plain:.1} -> {leveled:.1} bits"));
        }
    }
    failures
}

/// The precision schedule of `boot`, calibrated by the library over five seeds from a fixed source
/// ([`GBFVBootstrappingSetup::calibrate_levels`], [`GBFVBootstrappingCalibration::new`]).
fn calibrate<BE>(module: &Module<BE>, boot: &TestBootstrapping<BE>) -> GBFVCalibratedLevels
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let calibration = GBFVBootstrappingCalibration::new(Distribution::TernaryFixed(boot.dense_h), boot.sparse_k.into());
    with_scratch::<BE, _>(
        boot.setup
            .calibrate_levels_tmp_bytes(module, &boot.prepared, &boot.keys_layout, &calibration),
        |scratch| {
            boot.setup.calibrate_levels(
                module,
                &boot.prepared,
                &boot.keys_layout,
                &calibration,
                &mut Source::new([0xCA; 32]),
                scratch,
            )
        },
    )
    .unwrap()
}

/// `levels` in limbs of `base2k` bits, the drop in bits, for the calibration's report.
fn levels_in_limbs(levels: &GBFVBootstrappingLevels, base2k: usize) -> String {
    let limbs = |k: &TorusPrecision| (k.as_usize() / base2k).to_string();
    format!(
        "leading {}, cts [{}], poly {} (drop {}), deferred [{}]",
        limbs(&levels.leading_k),
        levels.cts_k.iter().map(limbs).collect::<Vec<_>>().join(", "),
        limbs(&levels.poly_k),
        levels.poly_level_drop.as_u32(),
        levels.deferred_k.iter().map(limbs).collect::<Vec<_>>().join(", ")
    )
}

/// How far below the pinned worst case ([`n14_worst_case`], [`small_worst_case`]) a calibration's
/// may fall, in bits: the worst case is the lowest budget of five seeds, which moves with the
/// draws of the backend's sampler (by up to 1.2 bits between two backends' samplers at the small
/// parameters). A worst case above the pinned one always passes: the pin is a floor.
const WORST_CASE_FLOOR_BITS: f64 = 2.0;

/// The failures of the calibration checks ([`check_calibration`]), labelled.
#[derive(Default)]
struct CalibrationFailures {
    /// Worst cases fallen below the floor of their pinned preset.
    below: Vec<String>,
    /// Schedules losing more than the tolerance on fresh secrets.
    lost: Vec<String>,
}

impl CalibrationFailures {
    fn extend(&mut self, other: Self) {
        self.below.extend(other.below);
        self.lost.extend(other.lost);
    }

    /// Panics if any check failed.
    fn assert_none(self) {
        let Self { below, lost } = self;
        assert!(
            below.is_empty(),
            "the worst case fell below the floor of the preset for {below:?}: the noise grew, re-calibrate and re-pin the presets"
        );
        assert!(
            lost.is_empty(),
            "a preset loses more than the tolerance on fresh seeds: {lost:?}"
        );
    }
}

/// The checks of a calibration against its pinned preset `pinned` (the schedule and its worst
/// case): the calibration's worst case stays above the floor ([`WORST_CASE_FLOOR_BITS`]), and the
/// pinned schedule, then the calibrated one when it differs, keep their budget on the fresh
/// secrets of `seeds` ([`fresh_failures`]). A calibrated schedule other than the pinned one is
/// reported, not refused: it follows the draws of the backend's sampler. Returns the failures,
/// labelled `label`.
fn check_calibration<BE>(
    module: &Module<BE>,
    boot: &mut TestBootstrapping<BE>,
    calibrated: &GBFVCalibratedLevels,
    pinned: &GBFVCalibratedLevels,
    vector: &[UBig],
    seeds: std::ops::Range<u8>,
    label: &str,
) -> CalibrationFailures
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let mut failures = CalibrationFailures::default();
    let (worst_case, pinned_worst): (f64, f64) = (calibrated.worst_case_budget, pinned.worst_case_budget);
    if worst_case < pinned_worst - WORST_CASE_FLOOR_BITS {
        failures
            .below
            .push(format!("{label}: {worst_case:.1} bits, pinned {pinned_worst:.1}"));
    }
    let lost: Vec<String> = fresh_failures(module, boot, &pinned.levels, pinned_worst, vector, seeds.clone());
    failures
        .lost
        .extend(lost.into_iter().map(|f| format!("{label}, the preset: {f}")));
    if calibrated.levels != pinned.levels {
        eprintln!(
            "  the preset differs: {}",
            levels_in_limbs(&pinned.levels, boot.layout.base2k.as_usize())
        );
        let lost: Vec<String> = fresh_failures(module, boot, &calibrated.levels, worst_case, vector, seeds);
        failures
            .lost
            .extend(lost.into_iter().map(|f| format!("{label}, calibrated: {f}")));
    }
    failures
}

/// Calibrates the precision schedules of ring and field bootstrapping at the parameters of the
/// `N = 2^14` tests ([`test_magma_bootstrapping`]) with the library's calibration
/// ([`GBFVBootstrappingSetup::calibrate_levels`], five seeds from a fixed source, 1 bit per point),
/// reports the schedules and checks them against the pinned presets of the `N = 2^14` tests as
/// floors (`check_calibration`): the worst case may not fall more than
/// `WORST_CASE_FLOOR_BITS` below the pinned one, a change that grows the noise past that fails
/// here until the presets are re-calibrated and re-pinned, and the pinned schedule, and the
/// calibrated one when it differs, keep on ten fresh secrets, none of the calibration's, a noise
/// budget within 5 bits of their own without a schedule or of the worst case.
pub fn test_gbfv_bootstrapping_calibration_n14<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    test_gbfv_bootstrapping_calibration_n14_with(module, &GBFVN14Params::MAGMA);
}

/// [`test_gbfv_bootstrapping_calibration_n14`] on the parameter set `params`, against its presets
/// ([`GBFVN14Params::levels`]). [`GBFVN14Params::NTT`] takes an NTT backend.
pub fn test_gbfv_bootstrapping_calibration_n14_with<BE>(module: &Module<BE>, params: &GBFVN14Params)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let mut failures = CalibrationFailures::default();
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
    ] {
        let mut boot: TestBootstrapping<BE> = n14_bootstrapping(module, variant.clone(), 0x40, params);
        let calibrated: GBFVCalibratedLevels = calibrate(module, &boot);
        eprintln!(
            "calibrated {} {variant:?}: {}, worst case {:.1} bits",
            params.name,
            levels_in_limbs(&calibrated.levels, params.base2k),
            calibrated.worst_case_budget
        );
        let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
        let p: UBig = boot.moduli.encoder().characteristic().clone();
        let vector: Vec<UBig> = bootstrapping_input(&variant, boot.setup.nb_slots(), &p, 0xB0);
        let (levels, worst_case_budget): (GBFVBootstrappingLevels, f64) = params.levels(ring);
        let pinned = GBFVCalibratedLevels {
            levels,
            worst_case_budget,
        };
        failures.extend(check_calibration(
            module,
            &mut boot,
            &calibrated,
            &pinned,
            &vector,
            0x90..0x9A,
            &format!("{variant:?}"),
        ));
    }
    failures.assert_none();
}

/// Calibrates the precision schedules of ring and field bootstrapping at the small test
/// parameters (`N = 512`, `t = X^32 - 2`), with 4 slots in the subring of degree 64 and with one
/// slot, as [`test_gbfv_bootstrapping_calibration_n14`] does, reports them and checks them against
/// the pinned presets of the small-parameter tests as floors, on twenty fresh secrets.
pub fn test_gbfv_bootstrapping_calibration_small<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let mut failures = CalibrationFailures::default();
    for (dim, stc, cts) in [(64usize, vec![1usize, 1, 2], vec![2usize, 1, 1]), (16, vec![], vec![])] {
        for variant in [
            GBFVBootstrappingVariant::Ring { stc_first: false },
            magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
        ] {
            let mut boot: TestBootstrapping<BE> = small_bootstrapping(module, dim, &stc, &cts, variant.clone());
            let calibrated: GBFVCalibratedLevels = calibrate(module, &boot);
            eprintln!(
                "calibrated {variant:?}, dim {dim}: {}, worst case {:.1} bits",
                levels_in_limbs(&calibrated.levels, boot.layout.base2k.as_usize()),
                calibrated.worst_case_budget
            );
            let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
            let one_slot: bool = dim == 16;
            let p: UBig = boot.moduli.encoder().characteristic().clone();
            let vector: Vec<UBig> = bootstrapping_input(&variant, boot.setup.nb_slots(), &p, 0xC1);
            let pinned = GBFVCalibratedLevels {
                levels: small_levels(ring, one_slot),
                worst_case_budget: small_worst_case(ring, one_slot),
            };
            failures.extend(check_calibration(
                module,
                &mut boot,
                &calibrated,
                &pinned,
                &vector,
                0x90..0xA4,
                &format!("{variant:?}, dim {dim}"),
            ));
        }
    }
    failures.assert_none();
}

/// The slots `lut[m]` a field bootstrapping of the slots `vector` decrypts to, or `vector`
/// for ring bootstrapping.
fn bootstrapped_slots(variant: &GBFVBootstrappingVariant, vector: &[UBig], p: &UBig) -> Vec<UBig> {
    match variant {
        GBFVBootstrappingVariant::Ring { .. } => vector.to_vec(),
        GBFVBootstrappingVariant::Field { lut, .. } => {
            vector.iter().map(|m| lut[usize::try_from(m).unwrap()].clone() % p).collect()
        }
    }
}

/// Random slots a bootstrapping of `variant` takes: in `[0, p)` for ring bootstrapping, in
/// `[0, aux)` for field bootstrapping.
fn bootstrapping_input(variant: &GBFVBootstrappingVariant, nb_slots: usize, p: &UBig, seed: u64) -> Vec<UBig> {
    let modulus: UBig = match variant {
        GBFVBootstrappingVariant::Ring { .. } => p.clone(),
        GBFVBootstrappingVariant::Field { lut, .. } => UBig::from(lut.len()),
    };
    reduced(&pseudo_random(nb_slots, seed, 20), &modulus)
}

/// Magma's lookup table of `Field_bootstrapping_test.m`, as a field bootstrapping variant.
fn magma_field_variant(symmetry: LutSymmetry, lut: &[u64]) -> GBFVBootstrappingVariant {
    GBFVBootstrappingVariant::Field {
        lut: lut.iter().map(|&v| UBig::from(v)).collect(),
        symmetry,
    }
}

/// Bootstrapping with one slot, at small parameters: `t = X^32 - 2` of degree 16 and the setup
/// in the subring of degree 16, so no SlotToCoeff or CoeffToSlot factor. Ring bootstrapping then
/// multiplies by `beta^2` after the trace and field bootstrapping by the field multiplier before
/// the inner product and by `beta` after the trace, Magma's `MulConstant`, with the multipliers
/// the preparation holds. The result decrypts to the slot, `lut[m]` for field bootstrapping, and
/// lives in the subring of degree 16.
pub fn test_gbfv_bootstrapping_one_slot<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
    ] {
        let boot: TestBootstrapping<BE> = small_bootstrapping(module, 16, &[], &[], variant.clone());
        assert_eq!(boot.setup.nb_slots(), 1);
        let prepared = &boot.prepared;
        assert!(prepared.stc_maps().is_empty() && prepared.cts_maps().is_empty());
        assert!(prepared.cts_multiplier().is_some(), "{variant:?}: the CoeffToSlot multiplier");
        assert_eq!(
            prepared.stc_multiplier().is_some(),
            matches!(variant, GBFVBootstrappingVariant::Field { .. }),
            "{variant:?}: the SlotToCoeff multiplier"
        );
        let p: UBig = boot.moduli.encoder().characteristic().clone();
        for seed in 0..3u8 {
            let vector: Vec<UBig> = bootstrapping_input(&variant, 1, &p, 0x51 + seed as u64);
            let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0x60 + seed);
            let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
            assert_eq!(
                boot.slots(module, &out, 1),
                bootstrapped_slots(&variant, &vector, &p),
                "{variant:?}: slot {vector:?}"
            );
        }
    }
}

/// Field bootstrapping with a lookup table of each symmetry, at small parameters (4 slots in
/// the subring of degree 64): an odd table, `[0, 5, 0, -5]`, which vanishes where a message
/// interval meets its own negation, and an even one, `[3, 1, 4, 1]`. The polynomial has the
/// table's parity, and the result decrypts to `lut[m]`.
pub fn test_gbfv_field_bootstrapping_lut_symmetry<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let p: u64 = 65_537;
    for (symmetry, lut, parity) in [
        (LutSymmetry::Odd, [0, 5, 0, p - 5], Parity::Odd),
        (LutSymmetry::Even, [3, 1, 4, 1], Parity::Even),
    ] {
        let variant: GBFVBootstrappingVariant = magma_field_variant(symmetry, &lut);
        let boot: TestBootstrapping<BE> = small_bootstrapping(module, 64, &[1, 1, 2], &[2, 1, 1], variant.clone());
        assert_eq!(boot.setup.polynomial().parity(), parity, "{symmetry:?}");
        let p: UBig = UBig::from(p);
        let vector: Vec<UBig> = bootstrapping_input(&variant, boot.setup.nb_slots(), &p, 0x71);
        let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0x72);
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
        assert_eq!(
            boot.slots(module, &out, boot.setup.nb_slots()),
            bootstrapped_slots(&variant, &vector, &p),
            "{symmetry:?}"
        );
    }
}

/// The CoeffToSlot stages of a setup act on ciphertexts as the map they factor: a ring element
/// of the subring of degree `nb_slots`, encrypted under the modulus CoeffToSlot runs under,
/// `p^2` for ring bootstrapping and `p` for field bootstrapping, becomes, once switched to `t^2`
/// or `t`, one whose slot `sp k` holds its coefficient at `sp j(k)` modulo `p^2` or `p`,
/// `sp = dim / nb_slots`, `j` [`slot_to_coeff_position`]. The constant folded into the last
/// stage, `beta^2` or `beta`, cancels the switch: a plaintext `x` modulo `p` is `x / beta`
/// modulo `t`. For ring bootstrapping this checks the lifted defining moduli, from `t^2` and
/// `p^2`: their flattening of the constants keeps these slots modulo `p^2`.
pub fn test_gbfv_bootstrapping_defining_moduli_on_ciphertexts<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let (dim, n): (usize, usize) = (64, module.n());
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: true },
        magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
    ] {
        let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
        let boot: TestBootstrapping<BE> = small_bootstrapping(module, dim, &[1, 1, 2], &[2, 1, 1], variant.clone());
        let moduli = &boot.moduli;
        let nb: usize = boot.setup.nb_slots();
        let sp: usize = dim / nb;
        let (input, output) = if ring {
            (moduli.p_square(), moduli.t_square())
        } else {
            (moduli.p(), moduli.t())
        };
        let m: UBig = input.characteristic().clone();

        // The coefficients of the subring of degree `nb`, at the positions `sp i` of degree `dim`.
        let coeffs: Vec<UBig> = reduced(&pseudo_random(nb, 0x81, 40), &m);
        let mut poly: Vec<IBig> = vec![IBig::ZERO; dim];
        for (i, c) in coeffs.iter().enumerate() {
            poly[sp * i] = IBig::from(c.clone());
        }
        let pt: GBFVPlaintextOwned<BE> = plaintext_holding(module, &embedded(&poly, n), CT_BASE2K);
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&boot.layout);
        encrypt(
            module,
            &mut ct,
            &pt,
            &prepare(module, input, &boot.layout, pt.encoded_k()),
            boot.sk(),
            &mut EncryptionSources::new(0x82),
        )
        .unwrap();
        ct.set_ptxt_mod(input.clone());

        for map in boot.prepared.cts_maps() {
            let mut y: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&boot.layout);
            let key = boot.keys_layout.automorphism_keys.values().next().unwrap();
            with_scratch::<BE, _>(module.gbfv_linear_map_apply_tmp_bytes(&y, &ct, map, key), |s| {
                module.gbfv_linear_map_apply_into(&mut y, &ct, map, boot.keys(), s)
            })
            .unwrap();
            ct = y;
        }
        let which = if ring {
            GBFVBootstrappingModulus::TSquare
        } else {
            GBFVBootstrappingModulus::T
        };
        module.gbfv_switch_ptxt_mod_assign(&mut ct, moduli, which).unwrap();

        let decrypted: Vec<IBig> = decrypt(
            module,
            &ct,
            &prepare(module, output, &boot.layout, TorusPrecision(64)),
            boot.sk(),
            CT_BASE2K,
        )
        .unwrap();
        let subring: Vec<IBig> = decrypted.into_iter().step_by(n / dim).collect();
        let got: Vec<UBig> = retrieve(module, moduli.encoder(), &subring, 1).unwrap();
        for k in 0..nb {
            assert_eq!(
                &got[sp * k] % &m,
                coeffs[slot_to_coeff_position(k, dim, nb)],
                "ring={ring}: slot {k}"
            );
        }
    }
}

/// Ring and field bootstrapping split as an application runs them, at small parameters (4 slots
/// in the subring of degree 64): the client `client` samples the secret, generates the keys and
/// encrypts the input; `module` receives the keys and the input, prepares its own keys and setup
/// and bootstraps, without the secret; the client decrypts the result, moved back, to the
/// expected slots. It exercises the transfers both ways between two backends.
pub fn test_gbfv_bootstrapping_small_with_client<BE, BC>(module: &Module<BE>, client: &Module<BC>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    BC: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    BE::OwnedBuf: CopyToHost + CopyFromHost,
    BC::OwnedBuf: CopyToHost + CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
    Module<BC>: GBFVEncryptionTestModule<BC>
        + GBFVLinearMapHostOps<BC>
        + GBFVLinearMapOps<BC>
        + GBFVPolynomialOps<BC>
        + GBFVMulOps<BC>
        + GBFVBootstrappingOps<BC>,
{
    let p: UBig = UBig::from(65_537u32);
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
    ] {
        let vector: Vec<UBig> = bootstrapping_input(&variant, 4, &p, 0x94);
        let (client_boot, set) = small_bootstrapping_and_keys(client, 64, &[1, 1, 2], &[2, 1, 1], variant.clone());
        let boot: TestBootstrapping<BE> = small_bootstrapping_with_keys(
            module,
            64,
            &[1, 1, 2],
            &[2, 1, 1],
            variant.clone(),
            &transfer_key_set::<BC, BE>(module, &set),
        );
        drop(set);
        let input: GBFVCiphertextOwned<BE> = transfer_ciphertext::<BC, BE>(module, &client_boot.encrypt(client, &vector, 0x95));
        let out: GBFVCiphertextOwned<BC> = transfer_ciphertext::<BE, BC>(client, &boot.bootstrap(module, &input));
        assert_eq!(
            client_boot.slots(client, &out, client_boot.setup.nb_slots()),
            bootstrapped_slots(&variant, &vector, client_boot.moduli.encoder().characteristic()),
            "{variant:?}: the slots bootstrapped on the backend, decrypted on the client"
        );
    }
}

/// Ring and field bootstrapping give the same bits on two backends, at small parameters (4
/// slots in the subring of degree 64, ring bootstrapping with deferred SlotToCoeff stages),
/// without a precision schedule and on the schedule of the small-parameter tests (the polynomial
/// with its precision drop included), and the reference's decrypt to the expected slots. The
/// keys are generated and the input encrypted once, on the reference, and moved to the tested
/// backend, which prepares its own keys and setup and never holds the secret.
pub fn test_gbfv_bootstrapping_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR>
        + GBFVLinearMapHostOps<BR>
        + GBFVLinearMapOps<BR>
        + GBFVPolynomialOps<BR>
        + GBFVMulOps<BR>
        + GBFVBootstrappingOps<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT>
        + GBFVLinearMapHostOps<BT>
        + GBFVLinearMapOps<BT>
        + GBFVPolynomialOps<BT>
        + GBFVMulOps<BT>
        + GBFVBootstrappingOps<BT>,
{
    /// The bootstrappings of `ct` without and on the schedule; `expected` checks their slots on
    /// the side that holds the secret.
    fn run<BE>(
        module: &Module<BE>,
        mut boot: TestBootstrapping<BE>,
        variant: &GBFVBootstrappingVariant,
        ct: &GBFVCiphertextOwned<BE>,
        expected: Option<&[UBig]>,
    ) -> [GBFVCiphertextOwned<BE>; 2]
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>
            + GBFVLinearMapHostOps<BE>
            + GBFVLinearMapOps<BE>
            + GBFVPolynomialOps<BE>
            + GBFVMulOps<BE>
            + GBFVBootstrappingOps<BE>,
    {
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, ct);
        let nb: usize = boot.setup.nb_slots();
        if let Some(expected) = expected {
            assert_eq!(boot.slots(module, &out, nb), expected, "{variant:?}: the bootstrapped slots");
        }

        let levels: GBFVBootstrappingLevels = small_levels(matches!(variant, GBFVBootstrappingVariant::Ring { .. }), false);
        boot.prepared = with_scratch::<BE, _>(
            boot.setup.prepare_with_levels_tmp_bytes(module, &boot.layout, &levels),
            |scratch| boot.setup.prepare_with_levels(module, &boot.layout, &levels, scratch),
        )
        .unwrap();
        let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
        let leveled: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, ct, out_k);
        if let Some(expected) = expected {
            assert_eq!(
                boot.slots(module, &leveled, nb),
                expected,
                "{variant:?}: the slots bootstrapped on the schedule"
            );
        }
        [out, leveled]
    }

    let p: UBig = UBig::from(65_537u32);
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
    ] {
        let vector: Vec<UBig> = bootstrapping_input(&variant, 4, &p, 0x92);
        let (boot_ref, set_ref) = small_bootstrapping_and_keys(module_ref, 64, &[1, 1, 2], &[2, 1, 1], variant.clone());
        let ct_ref: GBFVCiphertextOwned<BR> = boot_ref.encrypt(module_ref, &vector, 0x93);
        let expected: Vec<UBig> = bootstrapped_slots(&variant, &vector, boot_ref.moduli.encoder().characteristic());
        let set_test = transfer_key_set::<BR, BT>(module_test, &set_ref);
        let boot_test: TestBootstrapping<BT> =
            small_bootstrapping_with_keys(module_test, 64, &[1, 1, 2], &[2, 1, 1], variant.clone(), &set_test);
        let ct_test: GBFVCiphertextOwned<BT> = transfer_ciphertext::<BR, BT>(module_test, &ct_ref);
        let got_ref = run(module_ref, boot_ref, &variant, &ct_ref, Some(&expected));
        let got_test = run(module_test, boot_test, &variant, &ct_test, None);
        for (form, (ref_ct, test_ct)) in ["without a schedule", "on the schedule"]
            .iter()
            .zip(got_ref.iter().zip(&got_test))
        {
            assert!(
                ciphertext_state::<BR>(ref_ct) == ciphertext_state::<BT>(test_ct),
                "{variant:?}, {form}: the backends differ"
            );
        }
    }
}

/// Switches `a` to the precision of `dst`, in an arena of `bytes`, or of exactly its query.
fn mod_switch<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    bytes: Option<usize>,
) -> Result<()>
where
    BE: GBFVModSwitchImpl,
{
    let bytes: usize = bytes.unwrap_or_else(|| module.gbfv_mod_switch_tmp_bytes(&*dst, a));
    with_scratch::<BE, _>(bytes, |scratch| module.gbfv_mod_switch_into(dst, a, scratch))
}

/// The state of `ct` ([`ciphertext_state`]) on its live limbs, the `ceil(k / base2k)` limbs of
/// each column, as a ciphertext narrowed in place keeps the limbs above them.
fn live_state<BE: Backend<ZnxWord = i64>>(
    ct: &GBFVCiphertextOwned<BE>,
) -> (Vec<Vec<i64>>, Option<ComponentNoise>, bool, Option<GBFVPlaintextModulus>) {
    let (digits, noise, canonical, t) = ciphertext_state::<BE>(ct);
    let live: usize = ct.size();
    let rows: usize = digits.len() / (ct.rank().as_usize() + 1);
    let digits: Vec<Vec<i64>> = digits
        .into_iter()
        .enumerate()
        .filter(|(index, _)| index % rows < live)
        .map(|(_, row)| row)
        .collect();
    (digits, noise, canonical, t)
}

/// Rounds `dst` to the precision `k` in place, in an arena of `bytes`, or of exactly its query.
fn mod_switch_assign<BE>(module: &Module<BE>, dst: &mut GBFVCiphertextOwned<BE>, k: usize, bytes: Option<usize>) -> Result<()>
where
    BE: GBFVModSwitchImpl,
{
    let bytes: usize = bytes.unwrap_or_else(|| module.gbfv_mod_switch_tmp_bytes(&*dst, &*dst));
    with_scratch::<BE, _>(bytes, |scratch| module.gbfv_mod_switch_assign(dst, k.into(), scratch))
}

/// The modulus switch keeps the message: a ciphertext of 8 limbs switched down to 5 limbs, to a
/// precision of a partial limb, and up to 10 limbs, decrypts to its message, for an integer and
/// a polynomial `t`; the result records the ciphertext's `t` and no noise estimate. Switching
/// to the same precision copies the ciphertext; a switch to its precision or above keeps its
/// noise budget, one below leaves it positive. The in-place form gives the same bits, metadata
/// and precision as the switch into a destination. The switch refuses, leaving the destination
/// unchanged, a ciphertext that records no plaintext modulus, a destination of another rank and
/// an arena below its query; the in-place form refuses the same, and a precision of zero or
/// above the ciphertext's.
pub fn test_gbfv_mod_switch<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVModSwitchImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    const OP: &str = "gbfv_mod_switch_into";
    let mut sources: EncryptionSources = EncryptionSources::new(0xA7);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, 8 * CT_BASE2K);
    let sk = &secret(module, &layout, 1);
    for (index, t) in [GBFVPlaintextModulus::new(&[65_537]).unwrap(), magma_modulus()]
        .iter()
        .enumerate()
    {
        let (pt, flat) = flattened_plaintext(module, t, &pseudo_random(n, 0xA0 + index as u64, 52));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(
            module,
            &mut ct,
            &pt,
            &prepare(module, t, &layout, pt.encoded_k()),
            sk,
            &mut sources,
        )
        .unwrap();
        let fresh: f64 = noise_budget(module, &ct, sk).unwrap();
        for k in [5 * CT_BASE2K, 5 * CT_BASE2K - 7, 8 * CT_BASE2K, 10 * CT_BASE2K] {
            let context: String = format!("t={:?}, k={k}", t.ptxt_mod());
            let out_layout: GLWELayout = ct_layout_at(n, 1, k);
            let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&out_layout);
            dirty::<BE>(&mut dst, 0x3C);
            mod_switch(module, &mut dst, &ct, None).unwrap();
            assert_eq!(dst.ptxt_mod().map(|t| &**t), Some(t), "{context}: must record t");
            assert!(dst.noise().is_none(), "{context}: no noise estimate");
            let decrypted: Vec<IBig> =
                decrypt(module, &dst, &prepare(module, t, &out_layout, pt.encoded_k()), sk, CT_BASE2K).unwrap();
            assert_decrypts_to(t, &decrypted, &flat, &context);
            if k == 8 * CT_BASE2K {
                assert!(
                    ciphertext_digits::<BE>(&dst) == ciphertext_digits::<BE>(&ct),
                    "{context}: a switch to the same precision copies"
                );
            }
            if k <= 8 * CT_BASE2K {
                // In place: the same bits, metadata and precision as into a destination.
                let mut assigned: GBFVCiphertextOwned<BE> = copy_ciphertext(module, &ct);
                mod_switch_assign(module, &mut assigned, k, None).unwrap();
                assert_eq!(assigned.k(), TorusPrecision(k as u32), "{context}: the precision in place");
                assert!(
                    live_state::<BE>(&assigned) == live_state::<BE>(&dst),
                    "{context}: in place differs from into a destination"
                );
            }
            let budget: f64 = noise_budget(module, &dst, sk).unwrap();
            if k >= 8 * CT_BASE2K {
                assert!(
                    (budget - fresh).abs() < 0.5,
                    "{context}: budget {budget} after the switch, {fresh} before"
                );
            } else {
                assert!(
                    budget > 0.0 && budget <= fresh + 0.5,
                    "{context}: budget {budget} after the switch, {fresh} before"
                );
            }
        }
    }

    let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[65_537]).unwrap());
    let refused = |dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, bytes: Option<usize>, message: &str| {
        let before = ciphertext_state::<BE>(dst);
        let err = mod_switch(module, dst, a, bytes).unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert!(ciphertext_state::<BE>(dst) == before, "{message}: wrote the destination");
    };
    let a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout_at(n, 1, 5 * CT_BASE2K));
    refused(&mut dst, &a, None, "the ciphertext records no plaintext modulus");
    let mut a = a;
    a.set_ptxt_mod(t);
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout_at(n, 2, 5 * CT_BASE2K));
    refused(&mut rank2, &a, None, "ciphertext operand and destination ranks differ");
    let bytes: usize = module.gbfv_mod_switch_tmp_bytes(&dst, &a);
    if bytes > 0 {
        refused(&mut dst, &a, Some(bytes - 1), "scratch below its query");
    }

    // The in-place form refuses, leaving the ciphertext unchanged, the same operands, a
    // precision of zero or above the ciphertext's, and an arena below its query.
    const OP_ASSIGN: &str = "gbfv_mod_switch_assign";
    let refused_assign = |ct: &mut GBFVCiphertextOwned<BE>, k: usize, bytes: Option<usize>, message: &str| {
        let before = ciphertext_state::<BE>(ct);
        let err = mod_switch_assign(module, ct, k, bytes).unwrap_err();
        assert_eq!(err.to_string(), format!("{OP_ASSIGN}: {message}"));
        assert!(ciphertext_state::<BE>(ct) == before, "{message}: wrote the ciphertext");
    };
    let mut unrecorded: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused_assign(
        &mut unrecorded,
        5 * CT_BASE2K,
        None,
        "the ciphertext records no plaintext modulus",
    );
    let precision: &str = "the precision must be positive and at most the ciphertext's";
    refused_assign(&mut a, 0, Some(1 << 20), precision);
    refused_assign(&mut a, 8 * CT_BASE2K + 1, Some(1 << 20), precision);
    let bytes: usize = module.gbfv_mod_switch_tmp_bytes(&a, &a);
    refused_assign(&mut a, 5 * CT_BASE2K, Some(bytes - 1), "scratch below its query");
}

/// The modulus switch gives the same bits on two backends, from the same digits, to a lower
/// precision, a partial limb and a higher one, and in place to the first two.
pub fn test_gbfv_mod_switch_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVModSwitchImpl,
    BT: GBFVModSwitchImpl,
{
    let n: usize = module_ref.n().min(module_test.n());
    let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[65_537]).unwrap());
    for base2k in BASE2K {
        let a_layout: GLWELayout = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: (6 * base2k).into(),
            rank: Rank(1),
        };
        let mut a_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&a_layout);
        let mut a_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&a_layout);
        let digits: Vec<Vec<i64>> = random_digits(n, 2, a_ref.size(), base2k, 300 + base2k as u64);
        upload_ciphertext_digits::<BR>(&mut a_ref, &digits);
        upload_ciphertext_digits::<BT>(&mut a_test, &digits);
        a_ref.set_ptxt_mod(t.clone());
        a_test.set_ptxt_mod(t.clone());
        for k in [3 * base2k, 3 * base2k - 5, 8 * base2k] {
            let res_layout: GLWELayout = GLWELayout { k: k.into(), ..a_layout };
            let mut res_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&res_layout);
            let mut res_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&res_layout);
            mod_switch(module_ref, &mut res_ref, &a_ref, None).unwrap();
            mod_switch(module_test, &mut res_test, &a_test, None).unwrap();
            assert!(
                ciphertext_state::<BR>(&res_ref) == ciphertext_state::<BT>(&res_test),
                "base2k={base2k}, k={k}: the backends differ"
            );
            if k <= 6 * base2k {
                let mut in_place_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&a_layout);
                let mut in_place_test: GBFVCiphertextOwned<BT> = module_test.gbfv_ciphertext_alloc_from_infos(&a_layout);
                upload_ciphertext_digits::<BR>(&mut in_place_ref, &digits);
                upload_ciphertext_digits::<BT>(&mut in_place_test, &digits);
                in_place_ref.set_ptxt_mod(t.clone());
                in_place_test.set_ptxt_mod(t.clone());
                mod_switch_assign(module_ref, &mut in_place_ref, k, None).unwrap();
                mod_switch_assign(module_test, &mut in_place_test, k, None).unwrap();
                assert!(
                    live_state::<BR>(&in_place_ref) == live_state::<BT>(&in_place_test),
                    "base2k={base2k}, k={k}: the backends differ in place"
                );
            }
        }
    }
}

/// A polynomial evaluated with a precision drop per product, the powers and the giant-step
/// products at the lower precision of their factors less the drop, gives the same slots as
/// without one and keeps its noise budget within 2 bits: the digit removal polynomial, times
/// `el`, for both moduli of the digit removal tests, with drops of 4 and 8 bits.
pub fn test_gbfv_polynomial_level_drop<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    BE: GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVPolynomialOps<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x1D);
    for (index, (label, t0, t)) in digit_removal_moduli().iter().enumerate() {
        let case: DigitRemovalCase<BE> = digit_removal_case(module, t0, t, 1900 + 10 * index as u64, &mut sources);
        let mut poly: GBFVPolynomialPrepared<BE> =
            prepare_polynomial(module, &case.f, Some(&case.el), Parity::Odd, &case.prepared).unwrap();
        assert_eq!(poly.level_drop(), TorusPrecision(0), "no drop by default");
        let mut reference: Option<(Vec<UBig>, f64)> = None;
        for drop in [0u32, 4, 8] {
            let context: String = format!("{label}, drop {drop}");
            poly.set_level_drop(TorusPrecision(drop));
            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&case.ct);
            evaluate_polynomial(module, &mut res, &case.ct, &poly, &case.prepared, &case.tsk).unwrap();
            assert_eq!(res.ptxt_mod().map(|t| &**t), Some(t), "{context}: must record t");
            let budget: f64 = noise_budget(module, &res, &case.sk).unwrap();
            let decrypted: Vec<IBig> = decrypt(module, &res, &case.prepared, &case.sk, CT_BASE2K).unwrap();
            let slots: Vec<UBig> = retrieve(module, &case.encoder, &decrypted, case.sparsity).unwrap();
            match &reference {
                None => reference = Some((slots, budget)),
                Some((want, base)) => {
                    assert_eq!(&slots, want, "{context}: other slots than without a drop");
                    assert!(
                        budget >= base - 2.0,
                        "{context}: budget {budget} against {base} without a drop"
                    );
                }
            }
        }
    }
}

/// A precision schedule in limbs of 17 bits (`leading`, `cts`, `poly`, `deferred`) and a drop of
/// `drop` bits per product of the polynomial.
fn levels_in_limbs_of(leading: usize, cts: &[usize], poly: usize, drop: u32, deferred: &[usize]) -> GBFVBootstrappingLevels {
    levels_in_limbs_of_width(BOOT_BASE2K, leading, cts, poly, drop, deferred)
}

/// [`levels_in_limbs_of`] in limbs of `base2k` bits.
fn levels_in_limbs_of_width(
    base2k: usize,
    leading: usize,
    cts: &[usize],
    poly: usize,
    drop: u32,
    deferred: &[usize],
) -> GBFVBootstrappingLevels {
    let limbs = |l: &usize| TorusPrecision((l * base2k) as u32);
    GBFVBootstrappingLevels {
        leading_k: limbs(&leading),
        cts_k: cts.iter().map(limbs).collect(),
        poly_k: limbs(&poly),
        poly_level_drop: TorusPrecision(drop),
        deferred_k: deferred.iter().map(limbs).collect(),
    }
}

/// The precision schedule preset of the small test parameters ([`small_bootstrapping`]), for ring
/// or field bootstrapping with 4 slots in the subring of degree 64 or with one slot: calibrated by
/// the library ([`GBFVBootstrappingSetup::calibrate_levels`], five seeds, 1 bit per point) in
/// [`test_gbfv_bootstrapping_calibration_small`] (2026-11-24), with the lowest budget of its seeds
/// without a schedule ([`small_worst_case`]). In limbs of 17 bits out of 19, the drop in bits:
///
/// | Bootstrapping | Leading | CoeffToSlot | Polynomial (drop) | Deferred | Worst case |
/// |---|---|---|---|---|---|
/// | ring, 4 slots | 5 | 17, 17, 17 | 17 (12) | 13, 13 | 201.1 |
/// | field, 4 slots | 13 | 18, 18, 18 | 18 (8) | | 229.4 |
/// | ring, one slot | 5 | | 18 (12) | | 222.0 |
/// | field, one slot | 5 | | 19 (8) | | 235.1 |
///
/// The leading precision is the floor of the calibration, the 85 bits the inner product reads, but
/// for field bootstrapping with 4 slots, whose leading precision moves the budget by about the
/// tolerance.
fn small_levels(ring: bool, one_slot: bool) -> GBFVBootstrappingLevels {
    match (ring, one_slot) {
        (true, false) => levels_in_limbs_of(5, &[17, 17, 17], 17, 12, &[13, 13]),
        (false, false) => levels_in_limbs_of(13, &[18, 18, 18], 18, 8, &[]),
        (true, true) => levels_in_limbs_of(5, &[], 18, 12, &[]),
        (false, true) => levels_in_limbs_of(5, &[], 19, 8, &[]),
    }
}

/// The worst-case noise budget, in bits, the calibration of [`small_levels`] measured without a
/// schedule: the lowest of its five seeds.
fn small_worst_case(ring: bool, one_slot: bool) -> f64 {
    match (ring, one_slot) {
        (true, false) => 201.1,
        (false, false) => 229.4,
        (true, true) => 222.0,
        (false, true) => 235.1,
    }
}

/// The precision schedule preset of the `N = 2^14` tests ([`n14_bootstrapping`]), for ring or
/// field bootstrapping: calibrated by the library ([`GBFVBootstrappingSetup::calibrate_levels`],
/// five seeds, 1 bit per point) in [`test_gbfv_bootstrapping_calibration_n14`] (2026-11-24), with
/// the lowest budget of its seeds without a schedule ([`n14_worst_case`]). In limbs of 17 bits out
/// of 19, the drop in bits:
///
/// | Bootstrapping | Leading | CoeffToSlot | Polynomial (drop) | Deferred | Worst case |
/// |---|---|---|---|---|---|
/// | ring | 3 | 17, 16, 16 | 16 (16) | 9, 8 | 127.5 |
/// | field | 3 | 18, 17, 17 | 17 (12) | | 168.9 |
///
/// The leading precision is the floor of the calibration, the 51 bits the inner product reads.
fn n14_levels(ring: bool) -> GBFVBootstrappingLevels {
    if ring {
        levels_in_limbs_of(3, &[17, 16, 16], 16, 16, &[9, 8])
    } else {
        levels_in_limbs_of(3, &[18, 17, 17], 17, 12, &[])
    }
}

/// The worst-case noise budget, in bits, the calibration of [`n14_levels`] measured without a
/// schedule: the lowest of its five seeds.
fn n14_worst_case(ring: bool) -> f64 {
    if ring { 127.5 } else { 168.9 }
}

/// The precision schedule preset of [`GBFVN14Params::NTT`], for ring or field bootstrapping:
/// calibrated by the library ([`GBFVBootstrappingSetup::calibrate_levels`], five seeds, 1 bit per
/// point) in [`test_gbfv_bootstrapping_calibration_n14_with`] on an NTT backend, with
/// the lowest budget of its seeds without a schedule ([`n14_ntt_worst_case`]). In limbs of 47 bits
/// out of 7, the drop in bits:
///
/// | Bootstrapping | Leading | CoeffToSlot | Polynomial (drop) | Deferred | Worst case |
/// |---|---|---|---|---|---|
/// | ring | 2 | 7, 6, 6 | 6 (16) | 4, 4 | 128.5 |
/// | field | 2 | 7, 7, 7 | 6 (12) | | 171.8 |
///
/// The leading precision is the floor of the calibration in whole limbs, the 94 bits covering
/// the 51 the inner product reads.
fn n14_ntt_levels(ring: bool) -> GBFVBootstrappingLevels {
    if ring {
        levels_in_limbs_of_width(47, 2, &[7, 6, 6], 6, 16, &[4, 4])
    } else {
        levels_in_limbs_of_width(47, 2, &[7, 7, 7], 6, 12, &[])
    }
}

/// The worst-case noise budget, in bits, the calibration of [`n14_ntt_levels`] measured without a
/// schedule: the lowest of its five seeds.
fn n14_ntt_worst_case(ring: bool) -> f64 {
    if ring { 128.5 } else { 171.8 }
}

/// Bootstrapping on a precision schedule, at small parameters: ring and field bootstrapping
/// with 4 slots (deferred SlotToCoeff stages for ring) and with one slot, against the same
/// bootstrapping without a schedule. Each decrypts to the expected slots into a destination at
/// the precision of its last step, with a noise budget within 5 bits of the run without a
/// schedule or of the worst case the calibration measured without one; the input is left
/// unchanged. The preparation refuses a schedule with another
/// number of stages or with a precision of zero or above the ciphertexts'.
pub fn test_gbfv_bootstrapping_levels<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    for (dim, stc, cts) in [(64usize, vec![1usize, 1, 2], vec![2usize, 1, 1]), (16, vec![], vec![])] {
        for variant in [
            GBFVBootstrappingVariant::Ring { stc_first: false },
            magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
        ] {
            let mut boot: TestBootstrapping<BE> = small_bootstrapping(module, dim, &stc, &cts, variant.clone());
            let context: String = format!("{variant:?}, dim {dim}");
            let nb: usize = boot.setup.nb_slots();
            let p: UBig = boot.moduli.encoder().characteristic().clone();
            let vector: Vec<UBig> = bootstrapping_input(&variant, nb, &p, 0xC1);
            let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0xC2);
            let plain: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
            let plain_budget: f64 = noise_budget(module, &plain, boot.sk()).unwrap();

            let levels: GBFVBootstrappingLevels =
                small_levels(matches!(variant, GBFVBootstrappingVariant::Ring { .. }), dim == 16);
            let leveled = with_scratch::<BE, _>(
                boot.setup.prepare_with_levels_tmp_bytes(module, &boot.layout, &levels),
                |scratch| boot.setup.prepare_with_levels(module, &boot.layout, &levels, scratch),
            )
            .unwrap();
            assert_eq!(leveled.levels(), &levels, "{context}");
            boot.prepared = leveled;
            let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
            let input = ciphertext_state::<BE>(&ct);
            let out: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, &ct, out_k);
            assert!(ciphertext_state::<BE>(&ct) == input, "{context}: the input is unchanged");
            assert_eq!(out.k(), out_k, "{context}: the destination's precision");
            assert_eq!(
                boot.slots(module, &out, nb),
                bootstrapped_slots(&variant, &vector, &p),
                "{context}: the slots"
            );
            let budget: f64 = noise_budget(module, &out, boot.sk()).unwrap();
            assert!(
                fresh_passes(
                    budget,
                    plain_budget,
                    small_worst_case(matches!(variant, GBFVBootstrappingVariant::Ring { .. }), dim == 16)
                ),
                "{context}: budget {budget} on the schedule against {plain_budget} without"
            );

            // Refusals of the schedule.
            let refused = |levels: &GBFVBootstrappingLevels, message: &str| {
                let Err(err) = with_scratch::<BE, _>(
                    boot.setup.prepare_with_levels_tmp_bytes(module, &boot.layout, levels),
                    |scratch| boot.setup.prepare_with_levels(module, &boot.layout, levels, scratch),
                ) else {
                    panic!("{context}: accepted an invalid schedule");
                };
                assert_eq!(err.to_string(), format!("gbfv bootstrapping setup preparation: {message}"));
            };
            let mut wrong: GBFVBootstrappingLevels = levels.clone();
            wrong.cts_k.push(levels.poly_k);
            refused(&wrong, "the schedule has another number of stages than the setup");
            let precision: &str = "every precision of the schedule must be positive and at most the ciphertexts'";
            let mut wrong: GBFVBootstrappingLevels = levels.clone();
            wrong.poly_k = TorusPrecision(boot.layout.k.as_u32() + 1);
            refused(&wrong, precision);
            let mut wrong: GBFVBootstrappingLevels = levels.clone();
            wrong.leading_k = TorusPrecision(0);
            refused(&wrong, precision);
        }
    }
}

/// Registers the functional suite for the backend `$backend` in a module `$name`. With `ntt`, for
/// a backend taking the digits of [`GBFVN14Params::NTT`] (an NTT backend), the module also gets
/// the ignored `gbfv_bootstrapping_calibration_n14_ntt`, the calibration of that set's presets.
#[macro_export]
macro_rules! gbfv_backend_test_suite {
    (mod $name:ident, backend = $backend:ty, ntt $(,)?) => {
        $crate::gbfv_backend_test_suite!(@suite $name, $backend, {
            #[test]
            #[ignore = "calibration over five seeds at a ring of degree 2^14; run explicitly with --ignored --release"]
            fn gbfv_bootstrapping_calibration_n14_ntt() {
                test_gbfv_bootstrapping_calibration_n14_with(&Module::<$backend>::new(1 << 14), &GBFVN14Params::NTT);
            }
        });
    };
    (mod $name:ident, backend = $backend:ty $(,)?) => {
        $crate::gbfv_backend_test_suite!(@suite $name, $backend, {});
    };
    (@suite $name:ident, $backend:ty, { $($extra:tt)* }) => {
        mod $name {
            use ::poulpy_hal::layouts::Module;
            use $crate::test_suite::*;

            fn module() -> Module<$backend> {
                Module::<$backend>::new(512)
            }

            #[test]
            fn gbfv_slots_round_trip() {
                test_gbfv_slots_round_trip(&module());
            }

            #[test]
            fn gbfv_embedding_takes_slot_values() {
                test_gbfv_embedding_takes_slot_values(&module());
            }

            #[test]
            fn gbfv_automorphisms_rotate_slots() {
                test_gbfv_automorphisms_rotate_slots(&module());
            }

            #[test]
            fn gbfv_slots_multiply_pointwise() {
                test_gbfv_slots_multiply_pointwise(&module());
            }

            #[test]
            fn gbfv_encoding_rejects_invalid_shapes() {
                test_gbfv_encoding_rejects_invalid_shapes(&module());
            }

            #[test]
            fn gbfv_encoder_new_rejects_degree_above_module() {
                test_gbfv_encoder_new_rejects_degree_above_module(&module());
            }

            #[test]
            fn gbfv_bootstrapping_moduli() {
                test_gbfv_bootstrapping_moduli(&module());
            }

            #[test]
            fn gbfv_keyswitch() {
                test_gbfv_keyswitch(&module());
            }

            #[test]
            fn gbfv_keyswitch_rejects_invalid_operands() {
                test_gbfv_keyswitch_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_round_to_grid() {
                test_gbfv_round_to_grid(&module());
            }

            #[test]
            fn gbfv_round_to_grid_decrypts() {
                test_gbfv_round_to_grid_decrypts(&module());
            }

            #[test]
            fn gbfv_round_to_grid_rejects_invalid_operands() {
                test_gbfv_round_to_grid_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_inner_product() {
                test_gbfv_inner_product(&module());
            }

            #[test]
            fn gbfv_inner_product_rejects_invalid_operands() {
                test_gbfv_inner_product_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_scaled_trace() {
                test_gbfv_scaled_trace(&module());
            }

            #[test]
            fn gbfv_scaled_trace_rejects_invalid_operands() {
                test_gbfv_scaled_trace_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_switch_ptxt_mod() {
                test_gbfv_switch_ptxt_mod(&module());
            }

            #[test]
            fn gbfv_switch_ptxt_mod_rejects_invalid_operands() {
                test_gbfv_switch_ptxt_mod_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_bootstrapping_setup() {
                test_gbfv_bootstrapping_setup(&module());
            }

            #[test]
            fn gbfv_bootstrapping_setup_one_slot() {
                test_gbfv_bootstrapping_setup_one_slot(&module());
            }

            #[test]
            fn gbfv_bootstrapping_setup_rejects_invalid_parameters() {
                test_gbfv_bootstrapping_setup_rejects_invalid_parameters(&module());
            }

            #[test]
            fn gbfv_bootstrapping_keys() {
                test_gbfv_bootstrapping_keys(&module());
            }

            #[test]
            fn gbfv_bootstrapping_keys_rejects_invalid_operands() {
                test_gbfv_bootstrapping_keys_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_bootstrapping_one_slot() {
                test_gbfv_bootstrapping_one_slot(&module());
            }

            #[test]
            fn gbfv_bootstrapping_levels() {
                test_gbfv_bootstrapping_levels(&module());
            }

            #[test]
            fn gbfv_bootstrapping_steps() {
                test_gbfv_bootstrapping_steps(&module());
            }

            #[test]
            fn gbfv_bootstrapping_calibration_rejects_invalid_parameters() {
                test_gbfv_bootstrapping_calibration_rejects_invalid_parameters(&module());
            }

            #[test]
            fn gbfv_mod_switch() {
                test_gbfv_mod_switch(&module());
            }

            #[test]
            fn gbfv_polynomial_level_drop() {
                test_gbfv_polynomial_level_drop(&module());
            }

            #[test]
            fn gbfv_field_bootstrapping_lut_symmetry() {
                test_gbfv_field_bootstrapping_lut_symmetry(&module());
            }

            #[test]
            fn gbfv_bootstrapping_defining_moduli_on_ciphertexts() {
                test_gbfv_bootstrapping_defining_moduli_on_ciphertexts(&module());
            }

            #[test]
            #[ignore = "Magma's parameters, a ring of degree 2^14; run explicitly with --ignored --release"]
            fn gbfv_ring_bootstrapping() {
                test_gbfv_ring_bootstrapping(&Module::<$backend>::new(1 << 14));
            }

            #[test]
            #[ignore = "Magma's parameters, a ring of degree 2^14; run explicitly with --ignored --release"]
            fn gbfv_field_bootstrapping() {
                test_gbfv_field_bootstrapping(&Module::<$backend>::new(1 << 14));
            }

            #[test]
            #[ignore = "calibration over five seeds at a ring of degree 2^14; run explicitly with --ignored --release"]
            fn gbfv_bootstrapping_calibration_n14() {
                test_gbfv_bootstrapping_calibration_n14(&Module::<$backend>::new(1 << 14));
            }

            #[test]
            #[ignore = "calibration over five seeds; run explicitly with --ignored --release"]
            fn gbfv_bootstrapping_calibration_small() {
                test_gbfv_bootstrapping_calibration_small(&module());
            }

            #[test]
            fn gbfv_encode_slots() {
                test_gbfv_encode_slots(&module());
            }

            #[test]
            fn gbfv_encode_slots_balance_point() {
                test_gbfv_encode_slots_balance_point(&module());
            }

            #[test]
            fn gbfv_decode_slots() {
                test_gbfv_decode_slots(&module());
            }

            #[test]
            fn gbfv_encode_slots_rejects_invalid_operands() {
                test_gbfv_encode_slots_rejects_invalid_operands(&module(), &Module::<$backend>::new(16));
            }

            #[test]
            fn gbfv_decode_slots_rejects_invalid_operands() {
                test_gbfv_decode_slots_rejects_invalid_operands(&module(), &Module::<$backend>::new(16));
            }

            #[test]
            fn gbfv_embed_in_slots_host_rejects_invalid_operands() {
                test_gbfv_embed_in_slots_host_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_retrieve_slots_host_rejects_invalid_operands() {
                test_gbfv_retrieve_slots_host_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_encode_slots_scratch_budget() {
                test_gbfv_encode_slots_scratch_budget(&module());
            }

            #[test]
            fn gbfv_decode_slots_scratch_budget() {
                test_gbfv_decode_slots_scratch_budget(&module());
            }

            #[test]
            fn gbfv_embed_in_slots_host_scratch_budget() {
                test_gbfv_embed_in_slots_host_scratch_budget(&module());
            }

            #[test]
            fn gbfv_retrieve_slots_host_scratch_budget() {
                test_gbfv_retrieve_slots_host_scratch_budget(&module());
            }

            #[test]
            fn gbfv_encrypt_sk() {
                test_gbfv_encrypt_sk(&module());
            }

            #[test]
            fn gbfv_encrypt_sk_wide_characteristic() {
                test_gbfv_encrypt_sk_wide_characteristic(&module());
            }

            #[test]
            fn gbfv_encrypt_sk_slots() {
                test_gbfv_encrypt_sk_slots(&module());
            }

            #[test]
            fn gbfv_plaintext_modulus_prepare_host() {
                test_gbfv_plaintext_modulus_prepare_host(&module());
            }

            #[test]
            fn gbfv_encrypt_sk_rejects_invalid_operands() {
                test_gbfv_encrypt_sk_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_decrypt_rejects_invalid_operands() {
                test_gbfv_decrypt_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_noise_budget_host() {
                test_gbfv_noise_budget_host(&module());
            }

            #[test]
            fn gbfv_noise_budget_host_rejects_invalid_operands() {
                test_gbfv_noise_budget_host_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_add() {
                test_gbfv_add(&module());
            }

            #[test]
            fn gbfv_add_rejects_invalid_operands() {
                test_gbfv_add_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_add_pt() {
                test_gbfv_add_pt(&module());
            }

            #[test]
            fn gbfv_add_pt_rejects_invalid_operands() {
                test_gbfv_add_pt_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_mul_pt() {
                test_gbfv_mul_pt(&module());
            }

            #[test]
            fn gbfv_mul_pt_rejects_invalid_operands() {
                test_gbfv_mul_pt_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_plaintext_scaled_prepare() {
                test_gbfv_plaintext_scaled_prepare(&module());
            }

            #[test]
            fn gbfv_mul() {
                test_gbfv_mul(&module());
            }

            #[test]
            fn gbfv_mul_rejects_invalid_operands() {
                test_gbfv_mul_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_scale_by_t_paths() {
                test_gbfv_scale_by_t_paths(&module());
            }

            #[test]
            fn gbfv_mul_prepared() {
                test_gbfv_mul_prepared(&module());
            }

            #[test]
            fn gbfv_square() {
                test_gbfv_square(&module());
            }

            #[test]
            fn gbfv_mul_prepared_rejects_invalid_operands() {
                test_gbfv_mul_prepared_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_automorphism() {
                test_gbfv_automorphism(&module());
            }

            #[test]
            fn gbfv_automorphism_rejects_invalid_operands() {
                test_gbfv_automorphism_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_polynomial_digit_removal() {
                test_gbfv_polynomial_digit_removal(&module());
            }

            #[test]
            fn gbfv_polynomial_rejects_invalid_operands() {
                test_gbfv_polynomial_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_linear_map() {
                test_gbfv_linear_map(&module());
            }

            #[test]
            fn gbfv_linear_map_slot_to_coeff() {
                test_gbfv_linear_map_slot_to_coeff(&module());
            }

            #[test]
            fn gbfv_linear_map_defining_modulus() {
                test_gbfv_linear_map_defining_modulus(&module());
            }

            #[test]
            fn gbfv_linear_map_rejects_invalid_operands() {
                test_gbfv_linear_map_rejects_invalid_operands(&module());
            }

            #[test]
            fn gbfv_linear_map_apply() {
                test_gbfv_linear_map_apply(&module());
            }

            #[test]
            fn gbfv_linear_map_apply_slot_to_coeff() {
                test_gbfv_linear_map_apply_slot_to_coeff(&module());
            }

            #[test]
            fn gbfv_linear_map_apply_rejects_invalid_operands() {
                test_gbfv_linear_map_apply_rejects_invalid_operands(&module());
            }

            $($extra)*
        }
    };
}

/// Registers the parity suite of `$backend_test` against `$backend_ref` in a module `$name`.
#[macro_export]
macro_rules! gbfv_parity_test_suite {
    (mod $name:ident, backend_ref = $backend_ref:ty, backend_test = $backend_test:ty $(,)?) => {
        mod $name {
            use ::poulpy_hal::layouts::Module;

            #[test]
            fn gbfv_encoding() {
                $crate::test_suite::test_gbfv_encoding_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_round_to_grid() {
                $crate::test_suite::test_gbfv_round_to_grid_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_mod_switch() {
                $crate::test_suite::test_gbfv_mod_switch_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_add() {
                $crate::test_suite::test_gbfv_add_parity(&Module::<$backend_ref>::new(512), &Module::<$backend_test>::new(512));
            }

            #[test]
            fn gbfv_mul_pt() {
                $crate::test_suite::test_gbfv_mul_pt_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_mul() {
                $crate::test_suite::test_gbfv_mul_parity(&Module::<$backend_ref>::new(512), &Module::<$backend_test>::new(512));
            }

            #[test]
            fn gbfv_automorphism() {
                $crate::test_suite::test_gbfv_automorphism_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_polynomial() {
                $crate::test_suite::test_gbfv_polynomial_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_keyswitch() {
                $crate::test_suite::test_gbfv_keyswitch_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_scaled_trace() {
                $crate::test_suite::test_gbfv_scaled_trace_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_inner_product() {
                $crate::test_suite::test_gbfv_inner_product_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }

            #[test]
            fn gbfv_bootstrapping() {
                $crate::test_suite::test_gbfv_bootstrapping_parity(
                    &Module::<$backend_ref>::new(512),
                    &Module::<$backend_test>::new(512),
                );
            }
        }
    };
}

/// Registers the encryption parity suite of `$backend_test` against `$backend_ref` in a
/// module `$name`. The reference copies the draws of the tested backend, as
/// `poulpy_core::test_suite::parity::controlled_sampling` requires of it.
#[macro_export]
macro_rules! gbfv_encryption_parity_test_suite {
    (mod $name:ident, backend_ref = $backend_ref:ty, backend_test = $backend_test:ty $(,)?) => {
        mod $name {
            use ::poulpy_hal::layouts::Module;

            #[test]
            fn gbfv_encryption() {
                ::poulpy_core::test_suite::parity::controlled_sampling::with_backend_samples(
                    Module::<$backend_test>::new(512),
                    |tested| {
                        $crate::test_suite::test_gbfv_encrypt_sk_parity(&Module::<$backend_ref>::new(512), tested);
                    },
                );
            }
        }
    };
}
