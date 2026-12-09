//! The inner product of bootstrapping and its refusals.

use dashu_int::{
    IBig, UBig,
    ops::{BitTest, RemEuclid, UnsignedAbs},
};
use poulpy_core::layouts::{GLWELayout, GLWESwitchingKeyLayout, IntPolyInfos, TorusPrecision};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::GBFVInnerProductOps,
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVModRaisePrepared, GBFVPlaintextModulus, SetGBFVInfos},
    oep::{GBFVEncryptionImpl, GBFVInnerProductImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts,
        encoding::binomial_modulus,
        encryption::{
            CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, PreparedSwitchingKey,
            RawSecret, decrypt,
        },
        inner_product::InnerProductTestOps,
        mul::MulTestOps,
    },
};

/// The prepared sparse-secret encapsulation keys `(dense_to_sparse, sparse_to_dense)` of the
/// dense secret `sk`, of the layouts `dense_to_sparse_layout` and `sparse_to_dense_layout`,
/// generated as [`GBFVBootstrappingSetup::generate_keys`] generates them, with a sparse secret of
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
    let (dense_to_sparse, sparse_to_dense) =
        module.encapsulation_keys_raw(dense_to_sparse_layout, sparse_to_dense_layout, sk, hamming_weight, seed);
    (
        module.prepare_switching_key(&dense_to_sparse),
        module.prepare_switching_key(&sparse_to_dense),
    )
}

/// The inner product of a ciphertext of `m` under the BFV modulus `p`, with the sparse-secret
/// encapsulation keys, decrypts under `p^2` to `p m + e'` with the mod raise to `p^2` and under `p`
/// to `m + e'` with the mod raise to `p`, `|e'| <= h / 2 + 2` for a sparse secret of `h` non-zero
/// coefficients: the rounding errors times the sparse secret, the error of the switches being
/// negligible. For `p = 2^16 + 1` and `p = 29 * 2^57 + 1`, an input wider than the sparse precision
/// and one at it; the result records the mod raise's modulus.
pub fn test_gbfv_inner_product<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVInnerProductImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x91);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, 14 * CT_BASE2K);
    let (raw, sk) = module.secret_pair(&layout, 1);
    let hamming_weight: usize = 32.min(n / 4);
    let bound: UBig = UBig::from(hamming_weight / 2 + 2);
    for p in [65_537i64, 4_179_340_454_199_820_289] {
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[p]).unwrap();
        let sparse_k: usize = TestLayouts::inner_product_sparse_k(&t);
        let (dense_to_sparse, sparse_to_dense) = encapsulation_keys(
            module,
            &TestLayouts::switching_key(&TestLayouts::ct_at(n, 1, sparse_k), CT_BASE2K),
            &TestLayouts::switching_key(&layout, CT_BASE2K),
            &raw,
            hamming_weight,
            5,
        );
        let (pt, flat) = module.flattened_plaintext(&t, &Host::pseudo_random(n, p as u64 % 89, 52));
        // An input wider than the sparse precision is narrowed before its switch, one at it is not.
        for a_layout in [layout, TestLayouts::ct_at(n, 1, sparse_k)] {
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&a_layout);
            module.encrypt(
                &mut ct,
                &pt,
                &module.prepare_ptxt_mod(&t, &a_layout, pt.encoded_k()),
                &sk,
                &mut sources,
            );
            for (modulus, scale) in [(t.square().unwrap(), IBig::from(p)), (t.clone(), IBig::ONE)] {
                let m: IBig = IBig::from(modulus.characteristic().clone());
                let context: String = format!("p={p}, M={m}, k={}", a_layout.k.as_usize());
                let mod_raise: GBFVModRaisePrepared<BE> =
                    GBFVModRaisePrepared::new_host(module, &modulus, layout.base2k, layout.k).unwrap();
                let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                HostCiphertext::dirty::<BE>(&mut dst, 0x5A);
                module
                    .inner_product(&mod_raise, &mut dst, &ct, sparse_k, &dense_to_sparse, &sparse_to_dense, None)
                    .unwrap();
                assert!(
                    dst.ptxt_mod_id() == Some(modulus.id()),
                    "{context}: must record the mod raise's modulus"
                );
                let prepared = module.prepare_ptxt_mod(&modulus, &layout, TorusPrecision((m.bit_len() + 2) as u32));
                let decrypted: Vec<IBig> = decrypt(module, &dst, &prepared, &sk, CT_BASE2K);
                for (i, (got, want)) in decrypted.iter().zip(&flat).enumerate() {
                    let error: IBig = IBig::from((got - &scale * want + (&m >> 1)).rem_euclid(&m)) - (&m >> 1);
                    assert!((&error).unsigned_abs() <= bound, "{context}: coefficient {i} off by {error}");
                }
            }
        }
    }
}

/// `gbfv_inner_product` refuses, before writing the destination: a ciphertext that records no
/// plaintext modulus, one whose powers do not give the mod raise's modulus or one that is not an
/// integer, a zero sparse precision, a dense-to-sparse key that does not cover the sparse
/// ciphertext, a sparse-to-dense key that does not cover the destination, either key of another
/// degree, `base2k` or rank, a destination of another rank and an arena below the query.
pub fn test_gbfv_inner_product_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVInnerProductImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    const OP: &str = "gbfv_inner_product";
    let mut sources: EncryptionSources = EncryptionSources::new(0x92);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, 8 * CT_BASE2K);
    let (raw, sk) = module.secret_pair(&layout, 1);
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
    let sparse_k: usize = TestLayouts::inner_product_sparse_k(&t);
    let sparse_key: GLWESwitchingKeyLayout = TestLayouts::switching_key(&TestLayouts::ct_at(n, 1, sparse_k), CT_BASE2K);
    let dense_key: GLWESwitchingKeyLayout = TestLayouts::switching_key(&layout, CT_BASE2K);
    let (dense_to_sparse, sparse_to_dense) = encapsulation_keys(module, &sparse_key, &dense_key, &raw, 16, 6);
    let mod_raise: GBFVModRaisePrepared<BE> =
        GBFVModRaisePrepared::new_host(module, &t.square().unwrap(), layout.base2k, layout.k).unwrap();
    let (pt, _) = module.flattened_plaintext(&t, &Host::pseudo_random(n, 3, 52));
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(
        &mut ct,
        &pt,
        &module.prepare_ptxt_mod(&t, &layout, pt.encoded_k()),
        &sk,
        &mut sources,
    );

    let refused = |dst: &mut GBFVCiphertextOwned<BE>,
                   a: &GBFVCiphertextOwned<BE>,
                   mod_raise: &GBFVModRaisePrepared<BE>,
                   sparse_k: usize,
                   keys: (&PreparedSwitchingKey<BE>, &PreparedSwitchingKey<BE>),
                   bytes: Option<usize>,
                   message: &str| {
        HostCiphertext::dirty::<BE>(dst, 0x3C);
        let before = CiphertextState::of::<BE>(dst);
        let err = module
            .inner_product(mod_raise, dst, a, sparse_k, keys.0, keys.1, bytes)
            .unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert!(
            CiphertextState::of::<BE>(dst) == before,
            "{message}: a refused call wrote the destination"
        );
    };
    let keys = (&dense_to_sparse, &sparse_to_dense);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused(
        &mut dst,
        &fresh,
        &mod_raise,
        sparse_k,
        keys,
        Some(0),
        "the ciphertext records no plaintext modulus",
    );
    let wide: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
    let other: GBFVModRaisePrepared<BE> =
        GBFVModRaisePrepared::new_host(module, &wide.square().unwrap(), layout.base2k, layout.k).unwrap();
    refused(
        &mut dst,
        &ct,
        &other,
        sparse_k,
        keys,
        Some(0),
        "the mod raise's modulus must be p or p^2, p the integer plaintext modulus of the ciphertext",
    );
    refused(
        &mut dst,
        &ct,
        &mod_raise,
        0,
        keys,
        Some(0),
        "the sparse precision must be positive",
    );
    refused(
        &mut dst,
        &ct,
        &mod_raise,
        sparse_k + CT_BASE2K,
        keys,
        Some(0),
        "the switching key does not cover the input",
    );
    refused(
        &mut dst,
        &ct,
        &mod_raise,
        sparse_k,
        (&dense_to_sparse, &dense_to_sparse),
        Some(0),
        "the switching key does not cover the input",
    );
    // `X - 2` of characteristic `p`: `M = p^2`, but `t` is not an integer.
    let mut polynomial: GBFVCiphertextOwned<BE> = module.copy_ciphertext(&ct);
    polynomial.set_ptxt_mod_id(binomial_modulus().id());
    refused(
        &mut dst,
        &polynomial,
        &mod_raise,
        sparse_k,
        keys,
        Some(0),
        "the mod raise's modulus must be p or p^2, p the integer plaintext modulus of the ciphertext",
    );
    // Encapsulation keys of another degree, digit width or rank, in either position.
    let half: GLWELayout = TestLayouts::ct_at(n / 2, 1, 8 * CT_BASE2K);
    let (raw_half, _) = module.secret_pair(&half, 1);
    let rank_two: GLWELayout = TestLayouts::ct_at(n, 2, 8 * CT_BASE2K);
    let (raw_rank_two, _) = module.secret_pair(&rank_two, 1);
    let others = [
        (
            encapsulation_keys(
                module,
                &TestLayouts::switching_key(&TestLayouts::ct_at(n / 2, 1, sparse_k), CT_BASE2K),
                &TestLayouts::switching_key(&half, CT_BASE2K),
                &raw_half,
                16,
                7,
            ),
            "switching key and ciphertext degrees differ",
        ),
        (
            encapsulation_keys(
                module,
                &TestLayouts::switching_key(&TestLayouts::ct_at(n, 1, sparse_k), 16),
                &TestLayouts::switching_key(&layout, 16),
                &raw,
                16,
                8,
            ),
            "switching key and ciphertext base2k differ",
        ),
        (
            encapsulation_keys(
                module,
                &TestLayouts::switching_key(&TestLayouts::ct_at(n, 2, sparse_k), CT_BASE2K),
                &TestLayouts::switching_key(&rank_two, CT_BASE2K),
                &raw_rank_two,
                16,
                9,
            ),
            "switching key and ciphertext ranks differ",
        ),
    ];
    for ((other_dense_to_sparse, other_sparse_to_dense), message) in &others {
        refused(
            &mut dst,
            &ct,
            &mod_raise,
            sparse_k,
            (other_dense_to_sparse, &sparse_to_dense),
            Some(0),
            message,
        );
        refused(
            &mut dst,
            &ct,
            &mod_raise,
            sparse_k,
            (&dense_to_sparse, other_sparse_to_dense),
            Some(0),
            message,
        );
    }
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(n, 2, 8 * CT_BASE2K));
    refused(
        &mut rank2,
        &ct,
        &mod_raise,
        sparse_k,
        keys,
        Some(0),
        "ciphertext operand and destination ranks differ",
    );
    let bytes: usize = module.gbfv_inner_product_tmp_bytes(
        TorusPrecision(sparse_k as u32),
        &dst,
        &ct,
        &mod_raise,
        &dense_to_sparse,
        &sparse_to_dense,
    );
    refused(
        &mut dst,
        &ct,
        &mod_raise,
        sparse_k,
        keys,
        Some(bytes - 1),
        "scratch below its query",
    );
    if BE::MIN_DEGREE > 1 {
        let below: GLWELayout = TestLayouts::ct_at(BE::MIN_DEGREE / 2, 1, 8 * CT_BASE2K);
        let mut small_dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below);
        let small: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below);
        refused(
            &mut small_dst,
            &small,
            &mod_raise,
            sparse_k,
            keys,
            Some(0),
            "the destination degree is below the backend's minimum degree",
        );
    }
}

/// The inner product refuses, before its first key switch and with the destination untouched, a
/// mod raise of another `base2k` than the ciphertext and one rounding to a lower precision than the
/// destination's, as its rounding would refuse them.
pub fn test_gbfv_inner_product_rejects_operands_its_mod_raise_refuses<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVInnerProductImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x93);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, 8 * CT_BASE2K);
    let (raw, sk) = module.secret_pair(&layout, 1);
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
    let sparse_k: usize = TestLayouts::inner_product_sparse_k(&t);
    let sparse_key: GLWESwitchingKeyLayout = TestLayouts::switching_key(&TestLayouts::ct_at(n, 1, sparse_k), CT_BASE2K);
    let dense_key: GLWESwitchingKeyLayout = TestLayouts::switching_key(&layout, CT_BASE2K);
    let (dense_to_sparse, sparse_to_dense) = encapsulation_keys(module, &sparse_key, &dense_key, &raw, 16, 10);
    let (pt, _) = module.flattened_plaintext(&t, &Host::pseudo_random(n, 4, 52));
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(
        &mut ct,
        &pt,
        &module.prepare_ptxt_mod(&t, &layout, pt.encoded_k()),
        &sk,
        &mut sources,
    );
    let modulus: GBFVPlaintextModulus = t.square().unwrap();
    let other_base2k: GBFVModRaisePrepared<BE> =
        GBFVModRaisePrepared::new_host(module, &modulus, (CT_BASE2K - 1).into(), layout.k).unwrap();
    let narrow: GBFVModRaisePrepared<BE> =
        GBFVModRaisePrepared::new_host(module, &modulus, layout.base2k, TorusPrecision(layout.k.as_u32() - 1)).unwrap();
    for (mod_raise, message) in [
        (&other_base2k, "the ciphertext's base2k is not the mod raise's"),
        (&narrow, "the destination's precision exceeds the mod raise's"),
    ] {
        let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        HostCiphertext::dirty::<BE>(&mut dst, 0x3D);
        let before = CiphertextState::of::<BE>(&dst);
        let err = module
            .inner_product(
                mod_raise,
                &mut dst,
                &ct,
                sparse_k,
                &dense_to_sparse,
                &sparse_to_dense,
                Some(0),
            )
            .unwrap_err();
        assert_eq!(err.to_string(), format!("gbfv_inner_product: {message}"));
        assert!(
            CiphertextState::of::<BE>(&dst) == before,
            "{message}: a refused call wrote the destination"
        );
    }
}
