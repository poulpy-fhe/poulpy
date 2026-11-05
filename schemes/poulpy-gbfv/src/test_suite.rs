//! Backend-generic conformance tests of the batch encoder.
//!
//! A backend registers the functional tests with
//! [`gbfv_backend_test_suite!`](crate::gbfv_backend_test_suite) and compares two backends
//! with [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite).

use std::marker::PhantomData;

use anyhow::Result;
use dashu_int::{
    IBig, UBig,
    fast_div::ConstDivisor,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::layouts::{Base2K, Degree, LWEInfos, TorusPrecision};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{Backend, HostDataMut, HostDataRef, Module, ScratchArena, ScratchOwned, VecZnx, ZnxView, ZnxViewMut},
};

use crate::{
    api::{GBFVEncodingHostOps, GBFVEncodingOps},
    layouts::{
        GBFVBatchEncoder, GBFVPlaintextAlloc, GBFVPlaintextModulus, GBFVPlaintextOwned, GBFVResidues, GBFVResiduesInfos,
        GBFVResiduesToBackendMut, GBFVResiduesToBackendRef, GBFVResiduesViewMut, ScratchArenaTakeGBFVResidues, read_residue,
        reduce, write_residue,
    },
    oep::GBFVEncodingImpl,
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

/// Runs with exactly `bytes` accessible poisoned scratch bytes, surrounded by guards.
fn with_scratch<BE: Backend, T>(bytes: usize, run: impl FnOnce(&mut ScratchArena<'_, BE>) -> T) -> T {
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

/// The signed integer at coefficient `index` of column 0 of `a`.
fn coeff_value<D: HostDataRef>(a: &VecZnx<D, i64>, base2k: usize, index: usize) -> IBig {
    (0..a.size()).fold(IBig::ZERO, |value, limb| (value << base2k) + IBig::from(a.at(0, limb)[index]))
}

/// Writes `value` at coefficient `index` of column 0 of `res`, in balanced digits.
fn set_coeff<D: HostDataMut>(res: &mut VecZnx<D, i64>, base2k: usize, index: usize, value: &IBig) {
    let half: IBig = IBig::ONE << (base2k - 1);
    let base: UBig = UBig::ONE << base2k;
    let mut rest: IBig = value.clone();
    for limb in (0..res.size()).rev() {
        let digit: IBig = IBig::from(reduce(&(&rest + &half), &base)) - &half;
        rest = (rest - &digit) / IBig::from(base.clone());
        res.at_mut(0, limb)[index] = i64::try_from(digit).expect("a digit fits a word");
    }
}

/// The digits of `pt`, limb by limb.
fn digits<BE: Backend<ZnxWord = i64>>(pt: &GBFVPlaintextOwned<BE>) -> Vec<Vec<i64>> {
    let host = pt.to_host_owned::<BE>();
    (0..pt.max_size()).map(|limb| host.data().at(0, limb).to_vec()).collect()
}

/// The coefficients of `pt`, as signed integers.
fn download_host_plaintext<BE: Backend<ZnxWord = i64>>(pt: &GBFVPlaintextOwned<BE>) -> Vec<IBig> {
    let host = pt.to_host_owned::<BE>();
    let base2k: usize = pt.base2k().as_usize();
    (0..pt.n().as_usize())
        .map(|index| coeff_value(host.data(), base2k, index))
        .collect()
}

/// Overwrites the coefficients of `pt`.
fn upload_host_plaintext<BE: Backend<ZnxWord = i64>>(pt: &mut GBFVPlaintextOwned<BE>, values: &[IBig]) {
    let (n, size, base2k): (usize, usize, usize) = (pt.n().as_usize(), pt.max_size(), pt.base2k().as_usize());
    let mut host: VecZnx<AlignedBuf, i64> = VecZnx::from_data(
        alloc_aligned::<u8>(VecZnx::<AlignedBuf, i64>::bytes_of(n, 1, size)),
        n,
        1,
        size,
    );
    for (index, value) in values.iter().enumerate() {
        set_coeff(&mut host, base2k, index, value);
    }
    pt.copy_from_host_bytes::<BE>(host.data().as_ref());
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

/// Registers the functional suite for the backend `$backend` in a module `$name`.
#[macro_export]
macro_rules! gbfv_backend_test_suite {
    (mod $name:ident, backend = $backend:ty $(,)?) => {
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
        }
    };
}
