//! The plaintext modulus raise against its definition, its decryption and its refusals.

use dashu_int::{
    IBig, UBig,
    ops::{BitTest, DivEuclid, Gcd, RemEuclid, UnsignedAbs},
};
use poulpy_core::{
    layouts::{Base2K, GLWELayout, GLWEToBackendRef, IntPolyInfos, LWEInfos, Rank, TorusPrecision},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::Module;

use crate::{
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulus, GBFVRaisePtxtModPrepared, SetGBFVInfos,
    },
    numerics::negacyclic_mul,
    oep::{GBFVEncryptionImpl, GBFVRaisePtxtModImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts, TestModuli,
        bootstrapping::square_times_unit,
        encryption::{CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, decrypt},
        mod_up::{MOD_UP_BASE2K, ModUpTestOps},
        raise_ptxt_mod::RaisePtxtModTestOps,
    },
};

/// `1 / u = v / d` for `u = t_sq / t`: `v` a ring element of the degree of `t` and `t_sq`, `d` a
/// positive integer with no common factor with every coefficient of `v`.
fn inverse_of_factor(t: &GBFVPlaintextModulus, t_square: &GBFVPlaintextModulus) -> (Vec<IBig>, UBig) {
    let numerator: Vec<IBig> = negacyclic_mul(t.ptxt_mod(), t_square.numerator());
    let content: UBig = numerator
        .iter()
        .fold(t_square.characteristic().clone(), |g, c| g.gcd(c.unsigned_abs()));
    let v: Vec<IBig> = numerator.iter().map(|c| c / IBig::from(content.clone())).collect();
    let d: UBig = t_square.characteristic() / &content;
    let t_times_d: Vec<IBig> = t.ptxt_mod().iter().map(|c| c * IBig::from(d.clone())).collect();
    let degree: usize = v.len().max(t.n());
    assert_eq!(
        Host::embedded(&negacyclic_mul(&v, t_square.ptxt_mod()), degree),
        Host::embedded(&t_times_d, degree),
        "v t_sq = d t"
    );
    (v, d)
}

/// The host model of the raise, on the digits of a ciphertext as `HostCiphertext::digits` lists
/// them: each column `X / 2^W` of `a`, `X` the signed values its digits sum to, becomes
/// `X v C / 2^(W + K)`, `C = round(2^K / d)`, `K = k + bits(|v|_1) + 2` for the raise's
/// precision `k`, at `res_k` bits, ties to even, in the balanced digits of `res_size` limbs of
/// `base2k` bits.
#[expect(clippy::too_many_arguments, reason = "a model of every input of the operation")]
fn raise_model(
    a: &[Vec<i64>],
    cols: usize,
    base2k: usize,
    v: &[IBig],
    d: &UBig,
    raise_k: usize,
    res_k: usize,
    res_size: usize,
) -> Vec<Vec<i64>> {
    let a_size: usize = a.len() / cols;
    let n: usize = a[0].len();
    let norm: UBig = v.iter().map(|c| c.unsigned_abs()).sum();
    let scale_k: usize = raise_k + norm.bit_len() + 2;
    let c: IBig = IBig::from(((UBig::ONE << scale_k) + (d >> 1)) / d);
    let v: Vec<IBig> = Host::embedded(v, n);
    let round = |num: IBig, den: &IBig| -> IBig {
        let quotient: IBig = (&num).div_euclid(den);
        let twice: IBig = (num - &quotient * den) << 1;
        if twice > *den || (twice == *den && quotient.bit(0)) {
            quotient + IBig::ONE
        } else {
            quotient
        }
    };
    let den: IBig = IBig::ONE << (base2k * a_size + scale_k);
    let mut res: Vec<Vec<i64>> = vec![vec![0; n]; cols * res_size];
    for col in 0..cols {
        let x: Vec<IBig> = (0..n)
            .map(|i| (0..a_size).fold(IBig::ZERO, |acc, l| (acc << base2k) + IBig::from(a[col * a_size + l][i])))
            .collect();
        for (i, y) in negacyclic_mul(&x, &v).into_iter().enumerate() {
            let mut value: IBig = round((y * &c) << res_k, &den) << (base2k * res_size - res_k);
            for l in (0..res_size).rev() {
                let base: IBig = IBig::ONE << base2k;
                let half: IBig = IBig::ONE << (base2k - 1);
                let digit: IBig = IBig::from((&value + &half).rem_euclid(&base)) - &half;
                value = (value - &digit) >> base2k;
                res[col * res_size + l][i] = i64::try_from(digit).unwrap();
            }
        }
    }
    res
}

/// `gbfv_raise_ptxt_mod` matches the host model on pseudo-random and extremal digits, for every
/// pair of moduli of the tests, the digit widths of the mod up, a destination of whole limbs and
/// one with a partial last limb, and ranks 1 and 2; the result is canonical, has no noise
/// estimate and records `t_sq`; the input is unchanged.
pub fn test_gbfv_raise_ptxt_mod<BE>(module: &Module<BE>)
where
    BE: GBFVRaisePtxtModImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let n: usize = module.n();
    for (index, (t, t_square)) in TestModuli::raise_ptxt_mod().iter().enumerate() {
        let (v, d) = inverse_of_factor(t, t_square);
        for base2k in MOD_UP_BASE2K {
            let raise_k: usize = 8 * base2k;
            let raise: GBFVRaisePtxtModPrepared<BE> =
                GBFVRaisePtxtModPrepared::new_host(module, t, t_square, base2k.into(), raise_k.into()).unwrap();
            assert!(raise.t_square() == t_square, "the raise keeps t_sq");
            for rank in [1, 2] {
                let a_layout: GLWELayout = GLWELayout {
                    n: n.into(),
                    base2k: base2k.into(),
                    k: (2 * base2k).into(),
                    rank: Rank(rank),
                };
                for res_k in [raise_k, raise_k - 5] {
                    let context: String = format!("pair {index}, base2k={base2k}, rank={rank}, k={res_k}");
                    let res_layout: GLWELayout = GLWELayout {
                        k: res_k.into(),
                        ..a_layout
                    };
                    let cols: usize = rank as usize + 1;
                    let size: usize = module.gbfv_ciphertext_alloc_from_infos(&a_layout).size();
                    let digits: Vec<Vec<i64>> =
                        HostCiphertext::random_digits(n, cols, size, base2k, index as u64 * 10 + rank as u64);
                    let a: GBFVCiphertextOwned<BE> = module.digits_ciphertext(&a_layout, &digits, t);
                    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&res_layout);
                    HostCiphertext::dirty::<BE>(&mut dst, 0x5A);
                    module.raise_ptxt_mod(&raise, &mut dst, &a).unwrap();
                    let expected: Vec<Vec<i64>> = raise_model(&digits, cols, base2k, &v, &d, raise_k, res_k, dst.size());
                    assert!(HostCiphertext::digits::<BE>(&dst) == expected, "{context}: digits");
                    assert!(GLWEToBackendRef::<BE>::is_canonical(&dst), "{context}: canonical");
                    assert!(dst.noise().is_none(), "{context}: no noise estimate");
                    assert!(dst.ptxt_mod_id() == Some(t_square.id()), "{context}: must record t_sq");
                }
            }
        }
    }
}

/// A ciphertext of `m` under `t`, raised to `t_sq`, decrypts under `t_sq` to `m + t r`, `r` a
/// ring element: congruent to `m` modulo `t`, for every pair of moduli of the tests.
pub fn test_gbfv_raise_ptxt_mod_decrypts<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVRaisePtxtModImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(module, 0x83);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, 6 * CT_BASE2K);
    let sk = module.secret(&layout, 1);
    for (index, (t, t_square)) in TestModuli::raise_ptxt_mod().iter().enumerate() {
        let context: String = format!("pair {index}");
        let (pt, flat) = module.flattened_plaintext(t, &Host::pseudo_random(n, 0x40 + index as u64, 16));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(
            &mut ct,
            &pt,
            &module.prepare_ptxt_mod(t, &layout, pt.encoded_k()),
            &sk,
            &mut sources,
        );
        let raise: GBFVRaisePtxtModPrepared<BE> =
            GBFVRaisePtxtModPrepared::new_host(module, t, t_square, layout.base2k, layout.k).unwrap();
        let mut raised: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.raise_ptxt_mod(&raise, &mut raised, &ct).unwrap();
        let prepared = module.prepare_ptxt_mod(t_square, &layout, t_square.plaintext_min_k());
        let decrypted: Vec<IBig> = decrypt(module, &raised, &prepared, &sk, CT_BASE2K);
        let difference: Vec<IBig> = decrypted.iter().zip(&flat).map(|(got, want)| got - want).collect();
        assert!(t.ideal_contains(&difference), "{context}: not m modulo t");
        assert!(
            !t_square.ideal_contains(&difference),
            "{context}: the overflow t r vanishes modulo t_sq"
        );
    }
}

/// `gbfv_raise_ptxt_mod` refuses, leaving the destination unchanged, a ciphertext that does not
/// record `t`, a destination of another rank, degree or digit width, below the backend's minimum
/// degree or the degree of `t_sq`, or above the raise's precision, a ciphertext of another digit
/// width than the raise's and, when the query takes any byte, an arena below it.
pub fn test_gbfv_raise_ptxt_mod_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVRaisePtxtModImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    const OP: &str = "gbfv_raise_ptxt_mod";
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, 2 * CT_BASE2K);
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
    let t_square: GBFVPlaintextModulus = square_times_unit(&t, 64);
    let raise: GBFVRaisePtxtModPrepared<BE> = GBFVRaisePtxtModPrepared::new_host(
        module,
        &t,
        &t_square,
        Base2K(CT_BASE2K as u32),
        TorusPrecision(8 * CT_BASE2K as u32),
    )
    .unwrap();
    // Every refusal is placed before the scratch check: it runs on an empty arena.
    let refused = |dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, message: &str| {
        HostCiphertext::dirty::<BE>(dst, 0x3C);
        let before = CiphertextState::of::<BE>(dst);
        let err = with_scratch::<BE, _>(0, |scratch| BE::gbfv_raise_ptxt_mod(module, dst, a, &raise, scratch)).unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert!(
            CiphertextState::of::<BE>(dst) == before,
            "{message}: a refused call wrote the destination"
        );
    };
    let mut a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused(&mut dst, &a, "the ciphertext's plaintext modulus is not the raise's t");
    a.set_ptxt_mod_id(t_square.id());
    refused(&mut dst, &a, "the ciphertext's plaintext modulus is not the raise's t");
    a.set_ptxt_mod_id(t.id());
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(n, 2, 2 * CT_BASE2K));
    refused(&mut rank2, &a, "ciphertext operand and destination ranks differ");
    let mut half: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(n / 2, 1, 2 * CT_BASE2K));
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
    let mut a16: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&GLWELayout {
        base2k: Base2K(16),
        ..layout
    });
    a16.set_ptxt_mod_id(t.id());
    refused(&mut base2k16, &a16, "the ciphertext's base2k is not the raise's");
    let mut wide: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(n, 1, 9 * CT_BASE2K));
    refused(&mut wide, &a, "the destination's precision exceeds the raise's");
    let below_t_square: GLWELayout = TestLayouts::ct_at(32, 1, 2 * CT_BASE2K);
    let mut small_dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below_t_square);
    let mut small: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below_t_square);
    small.set_ptxt_mod_id(t.id());
    refused(
        &mut small_dst,
        &small,
        "the destination degree is below the degree of t and t_sq",
    );
    let bytes: usize = BE::gbfv_raise_ptxt_mod_tmp_bytes(module, &dst, &a, &raise);
    if bytes > 0 {
        HostCiphertext::dirty::<BE>(&mut dst, 0x3C);
        let before = CiphertextState::of::<BE>(&dst);
        let err = with_scratch::<BE, _>(bytes - 1, |scratch| {
            BE::gbfv_raise_ptxt_mod(module, &mut dst, &a, &raise, scratch)
        })
        .unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: scratch below its query"));
        assert!(
            CiphertextState::of::<BE>(&dst) == before,
            "scratch below its query: a refused call wrote the destination"
        );
    }
    if BE::MIN_DEGREE > 1 {
        let below: GLWELayout = TestLayouts::ct_at(BE::MIN_DEGREE / 2, 1, 2 * CT_BASE2K);
        let mut small_dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below);
        let mut small: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below);
        small.set_ptxt_mod_id(t.id());
        refused(
            &mut small_dst,
            &small,
            "the destination degree is below the backend's minimum degree",
        );
    }
}
