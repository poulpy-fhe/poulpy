//! The mod raise to an integer modulus against its definition, its decryption and its refusals.

use dashu_int::{
    IBig, UBig,
    ops::{BitTest, DivEuclid, RemEuclid, UnsignedAbs},
};
use poulpy_core::{
    layouts::{Base2K, GLWELayout, GLWEToBackendRef, IntPolyInfos, LWEInfos, Rank, TorusPrecision},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVModRaiseOps,
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVModRaisePrepared, GBFVPlaintextModulus, SetGBFVInfos},
    oep::{GBFVEncryptionImpl, GBFVModRaiseImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts, TestModuli,
        encoding::binomial_modulus,
        encryption::{
            CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, HAMMING_WEIGHT, decrypt,
        },
        mod_raise::{MOD_RAISE_BASE2K, ModRaiseTestOps},
    },
};

/// The host model of the rounding to the grid `(1 / m) Z`, on the digits of a ciphertext as
/// `HostCiphertext::digits` lists them: each coefficient `X / 2^W` of `a`, `X` the signed value
/// its digits sum to, becomes the nearest multiple `y / m` of `1 / m`, `y` taken in
/// `[-m/2, m/2)`, then `y / m` at `res_k` bits, in the balanced digits of `res_size` limbs of
/// `res_base2k` bits, both roundings taking the even neighbour at a tie.
fn mod_raise_model(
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
    let round = |num: IBig, den: &IBig| -> IBig {
        let quotient: IBig = (&num).div_euclid(den);
        let twice: IBig = (num - &quotient * den) << 1;
        if twice > *den || (twice == *den && quotient.bit(0)) {
            quotient + IBig::ONE
        } else {
            quotient
        }
    };
    let in_scale: IBig = IBig::ONE << (a_base2k * a_size);
    let mut res: Vec<Vec<i64>> = vec![vec![0; n]; cols * res_size];
    for col in 0..cols {
        for i in 0..n {
            let x: IBig = (0..a_size).fold(IBig::ZERO, |acc, l| (acc << a_base2k) + IBig::from(a[col * a_size + l][i]));
            let mut y: IBig = round(&m * x, &in_scale);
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

/// `gbfv_mod_raise` matches the host model on pseudo-random and extremal digits and a tie,
/// for `M` of 17 to 186 bits, both digit widths, a destination of whole limbs and one with a
/// partial last limb, and ranks 1 and 2; the result is canonical, has no noise estimate and
/// records the mod raise's modulus; the input is unchanged.
pub fn test_gbfv_mod_raise<BE>(module: &Module<BE>)
where
    BE: GBFVModRaiseImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let n: usize = module.n();
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
    for (index, modulus) in TestModuli::mod_raise().iter().enumerate() {
        for base2k in MOD_RAISE_BASE2K {
            let mod_raise: GBFVModRaisePrepared<BE> =
                GBFVModRaisePrepared::new_host(module, modulus, base2k.into(), (8 * base2k).into()).unwrap();
            assert!(mod_raise.modulus() == modulus, "the mod raise keeps its modulus");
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
                    let mut digits: Vec<Vec<i64>> =
                        HostCiphertext::random_digits(n, cols, a.size(), base2k, index as u64 * 10 + rank as u64);
                    // Coefficient 3 holds -2^(W - 1), half of the torus: `M X / 2^W` is a tie for
                    // the odd test moduli.
                    for (row, limb) in digits.iter_mut().enumerate() {
                        limb[3] = if row % a.size() == 0 { -(1 << (base2k - 1)) } else { 0 };
                    }
                    HostCiphertext::upload_digits::<BE>(&mut a, &digits);
                    a.set_ptxt_mod_id(t.id());
                    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&res_layout);
                    HostCiphertext::dirty::<BE>(&mut dst, 0x5A);
                    module.mod_raise(&mod_raise, &mut dst, &a).unwrap();
                    let expected: Vec<Vec<i64>> =
                        mod_raise_model(&digits, cols, base2k, modulus.characteristic(), base2k, res_k, dst.size());
                    assert!(HostCiphertext::digits::<BE>(&dst) == expected, "{context}: digits");
                    assert!(HostCiphertext::digits::<BE>(&a) == digits, "{context}: the input changed");
                    assert!(GLWEToBackendRef::<BE>::is_canonical(&dst), "{context}: canonical");
                    assert!(dst.noise().is_none(), "{context}: no noise estimate");
                    assert!(
                        dst.ptxt_mod_id() == Some(modulus.id()),
                        "{context}: must record the mod raise's modulus"
                    );
                }
            }
        }
    }
}

/// A ciphertext of `m` under the integer `p`, raised to `p^2`, decrypts under `p^2` to `p m + e'`,
/// and raised to `p`, under `p` to `m + e'`, `e'` the rounding errors times the secret, small: the
/// multiple of the mod raise's modulus that the phase carries vanishes. For `p = 2^16 + 1` and
/// `p = 29 * 2^57 + 1`, the input `log2(p^2)` bits and four limbs wide, as the rounding multiplies
/// its error by `M`.
pub fn test_gbfv_mod_raise_decrypts<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVModRaiseImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x81);
    let n: usize = module.n();
    let out_layout: GLWELayout = TestLayouts::ct_at(n, 1, 14 * CT_BASE2K);
    let sk = module.secret(&out_layout, 1);
    // The rounding errors are at most 1/2 per coefficient, times a secret of `HAMMING_WEIGHT`
    // ternary coefficients.
    let bound: UBig = UBig::from(HAMMING_WEIGHT as u64 / 2 + 1);
    for p in [65_537i64, 4_179_340_454_199_820_289] {
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[p]).unwrap();
        // The rounding multiplies the error of the input by `M`: the input holds four limbs past
        // `p^2`, so that it stays far below `1 / 2`.
        let in_layout: GLWELayout = TestLayouts::ct_at(
            n,
            1,
            (t.square().unwrap().characteristic().bit_len() / CT_BASE2K + 4) * CT_BASE2K,
        );
        let (pt, flat) = module.flattened_plaintext(&t, &Host::pseudo_random(n, p as u64 % 97, 52));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&in_layout);
        module.encrypt(
            &mut ct,
            &pt,
            &module.prepare_ptxt_mod(&t, &in_layout, pt.encoded_k()),
            &sk,
            &mut sources,
        );
        for (modulus, scale) in [(t.square().unwrap(), IBig::from(p)), (t.clone(), IBig::ONE)] {
            let m: IBig = IBig::from(modulus.characteristic().clone());
            let context: String = format!("p={p}, M={m}");
            let mod_raise: GBFVModRaisePrepared<BE> =
                GBFVModRaisePrepared::new_host(module, &modulus, out_layout.base2k, out_layout.k).unwrap();
            let mut raised: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&out_layout);
            module.mod_raise(&mod_raise, &mut raised, &ct).unwrap();
            let prepared = module.prepare_ptxt_mod(&modulus, &out_layout, TorusPrecision((m.bit_len() + 2) as u32));
            let decrypted: Vec<IBig> = decrypt(module, &raised, &prepared, &sk, CT_BASE2K);
            for (i, (got, want)) in decrypted.iter().zip(&flat).enumerate() {
                let error: IBig = IBig::from((got - &scale * want + (&m >> 1)).rem_euclid(&m)) - (&m >> 1);
                assert!((&error).unsigned_abs() <= bound, "{context}: coefficient {i} off by {error}");
            }
        }
    }
}

/// `gbfv_mod_raise` refuses, leaving the destination unchanged, a ciphertext that records no
/// plaintext modulus, a destination of another rank, degree or digit width, below the backend's
/// minimum degree or above the mod raise's precision, a ciphertext of another digit width than the
/// mod raise's and, when the query takes any byte, an arena below it; a mod raise to a modulus that
/// is not an integer is refused.
pub fn test_gbfv_mod_raise_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVModRaiseImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    const OP: &str = "gbfv_mod_raise";
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, 2 * CT_BASE2K);
    assert_eq!(
        GBFVModRaisePrepared::<BE>::new_host(module, &binomial_modulus(), layout.base2k, layout.k)
            .err()
            .unwrap()
            .to_string(),
        "mod raise: the modulus must be an integer"
    );
    let mod_raise: GBFVModRaisePrepared<BE> = GBFVModRaisePrepared::new_host(
        module,
        &TestModuli::mod_raise()[1],
        Base2K(CT_BASE2K as u32),
        TorusPrecision(8 * CT_BASE2K as u32),
    )
    .unwrap();
    // Every refusal is placed before the scratch check: it runs on an empty arena.
    let refused = |dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, message: &str| {
        HostCiphertext::dirty::<BE>(dst, 0x3C);
        let before = CiphertextState::of::<BE>(dst);
        let err = with_scratch::<BE, _>(0, |scratch| module.gbfv_mod_raise(dst, a, &mod_raise, scratch)).unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert!(
            CiphertextState::of::<BE>(dst) == before,
            "{message}: a refused call wrote the destination"
        );
    };
    let mut a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused(&mut dst, &a, "the ciphertext records no plaintext modulus");
    a.set_ptxt_mod_id(GBFVPlaintextModulus::new(&[65_537]).unwrap().id());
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
    a16.set_ptxt_mod_id(GBFVPlaintextModulus::new(&[65_537]).unwrap().id());
    refused(&mut base2k16, &a16, "the ciphertext's base2k is not the mod raise's");
    let mut wide: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(n, 1, 9 * CT_BASE2K));
    refused(&mut wide, &a, "the destination's precision exceeds the mod raise's");
    let bytes: usize = module.gbfv_mod_raise_tmp_bytes(&dst, &a, &mod_raise);
    if bytes > 0 {
        HostCiphertext::dirty::<BE>(&mut dst, 0x3C);
        let before = CiphertextState::of::<BE>(&dst);
        let err =
            with_scratch::<BE, _>(bytes - 1, |scratch| module.gbfv_mod_raise(&mut dst, &a, &mod_raise, scratch)).unwrap_err();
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
        small.set_ptxt_mod_id(GBFVPlaintextModulus::new(&[65_537]).unwrap().id());
        refused(
            &mut small_dst,
            &small,
            "the destination degree is below the backend's minimum degree",
        );
    }
}
