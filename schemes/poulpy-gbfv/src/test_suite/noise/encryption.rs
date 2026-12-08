//! Encryption and decryption under a plaintext modulus, its preparation and their refusals.

use std::sync::Arc;

use dashu_int::{IBig, ops::BitTest};
use poulpy_core::{
    api::GLWESecretPreparedFactory,
    layouts::{GLWELayout, GLWESecretPrepared, IntPolyInfos, LWEInfos, TorusPrecision},
    test_suite::with_scratch,
};
use poulpy_hal::{
    layouts::{DataView, Module},
    source::Source,
};

use crate::{
    api::{GBFVDecryptOps, GBFVEncodingHostOps, GBFVEncryptOps, GBFVPlaintextModulusPreparedFactory},
    layouts::{
        GBFVBatchEncoder, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextAlloc, GBFVPlaintextModulus,
        GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextOwned, SetGBFVInfos,
    },
    oep::{GBFVEncodingImpl, GBFVEncryptionImpl},
    test_suite::helpers::{
        BASE2K, Host, HostCiphertext, HostPlaintext, TestLayouts, TestModuli,
        encoding::{EncodingTestOps, binomial_modulus},
        encryption::{
            CT_BASE2K, CT_K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, RANK_RADIX,
            assert_decrypts_to, decrypt, noise_budget,
        },
    },
};

/// Decryption returns the encrypted message modulo `t`, for an integer, a binomial, a dense and a
/// simplified `t`, a plaintext at the ciphertext degree, one of a quarter of it and ones of degrees
/// 4 and 1, below the backend's minimum degree, flattened or wider than `t` and unreduced, and both
/// output widths, at rank 1 on 17-bit and 13-bit ciphertext digits and at rank 2 on 13-bit digits;
/// the ciphertext records `t`.
pub fn test_gbfv_encrypt_sk<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x01);
    let n: usize = module.n();
    for (rank, ct_base2k) in RANK_RADIX {
        let layout: GLWELayout = TestLayouts::ct_in(n, ct_base2k, rank, CT_K);
        let sk = module.secret(&layout, 1);
        for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
            for pt_n in [n, n / 4, 4, 1] {
                let message: Vec<IBig> = Host::pseudo_random(pt_n, index as u64, 52);
                let (flattened, flat) = module.flattened_plaintext_at(ptxt_mod, &message, ct_base2k);
                let unreduced: GBFVPlaintextOwned<BE> = module.plaintext_holding(&message, ct_base2k);
                let prepared: GBFVPlaintextModulusPrepared<BE> =
                    module.prepare_ptxt_mod(ptxt_mod, &layout, unreduced.encoded_k());
                for (form, pt) in [("flattened", &flattened), ("unreduced", &unreduced)] {
                    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                    module.encrypt(&mut ct, pt, &prepared, &sk, &mut sources);
                    assert_eq!(ct.ptxt_mod().map(|t| &**t), Some(ptxt_mod), "the ciphertext must record t");
                    for base2k in BASE2K {
                        assert_decrypts_to(
                            ptxt_mod,
                            &decrypt(module, &ct, &prepared, &sk, base2k),
                            &Host::embedded(&flat, n),
                            &format!(
                                "rank={rank}, ct_base2k={ct_base2k}, t={:?}, pt_n={pt_n}, {form}, base2k={base2k}",
                                ptxt_mod.ptxt_mod()
                            ),
                        );
                    }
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
    let ptxt_mod: GBFVPlaintextModulus = TestModuli::wide_characteristic();
    let sk = module.secret(&TestLayouts::ct(n, 1), 3);
    let (pt, flat) = module.flattened_plaintext(&ptxt_mod, &Host::pseudo_random(n, 11, 52));
    for k in [CT_K, 5 * CT_BASE2K, 3 * CT_BASE2K] {
        let layout: GLWELayout = TestLayouts::ct_at(n, 1, k);
        let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, pt.encoded_k());
        let tau_k: usize = prepared.tau_k().as_usize();
        assert!(
            ptxt_mod.characteristic().bit_len() > tau_k,
            "k={k}: the characteristic must exceed the precision {tau_k} of the inverse"
        );
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
        for base2k in BASE2K {
            let decrypted: Vec<IBig> = decrypt(module, &ct, &prepared, &sk, base2k);
            assert_decrypts_to(&ptxt_mod, &decrypted, &flat, &format!("k={k}, base2k={base2k}"));
        }
        let budget: f64 = noise_budget(module, &ct, &sk);
        let (low, high): (f64, f64) = (k as f64 - 3f64.log2() - 6.0, k as f64 - 1.0);
        assert!(
            (low..=high + 1e-9).contains(&budget),
            "k={k}: budget {budget} outside [{low}, {high}]"
        );
    }
}

/// `t = 2^33 - 1` at the ciphertext `base2k = 17`: its width plus a sign bit is two whole digits,
/// whose balanced form tops out below `t`, so `t` and its decryptions need a wider encoding.
/// Its messages decrypt modulo `t` at both output widths.
pub fn test_gbfv_encrypt_sk_full_digit_t<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x07);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct(n, 1);
    let ptxt_mod: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[(1 << 33) - 1]).unwrap();
    let sk = module.secret(&layout, 6);
    let (pt, flat) = module.flattened_plaintext(&ptxt_mod, &Host::pseudo_random(n, 13, 52));
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, pt.encoded_k());
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
    for base2k in BASE2K {
        let decrypted: Vec<IBig> = decrypt(module, &ct, &prepared, &sk, base2k);
        assert_decrypts_to(&ptxt_mod, &decrypted, &flat, &format!("base2k={base2k}"));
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
    let ptxt_mod: GBFVPlaintextModulus = binomial_modulus();
    let encoder: GBFVBatchEncoder<BE> = GBFVBatchEncoder::new(module, &ptxt_mod, 1, 9).unwrap();
    let sparsity: usize = ptxt_mod.n();
    let slots: Vec<IBig> = Host::pseudo_random(512 / sparsity, 5, 17);
    let mut pt: GBFVPlaintextOwned<BE> = module.plaintext(&encoder, 512, CT_BASE2K);
    with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(512, &encoder), |scratch| {
        module.gbfv_encode_slots_host(&mut pt, &slots, sparsity, &encoder, scratch)
    })
    .unwrap();
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &TestLayouts::ct(512, 1), pt.encoded_k());
    let sk = module.secret(&TestLayouts::ct(512, 1), 2);
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct(512, 1));
    module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
    let decrypted: Vec<IBig> = decrypt(module, &ct, &prepared, &sk, BASE2K[0]);
    assert_eq!(
        module.retrieve(&encoder, &decrypted, sparsity).unwrap(),
        Host::reduced(&slots, encoder.modulus())
    );
}

/// What a context holds and computes, as its prepared operands are opaque: the plaintext
/// modulus, the terms of `t` and their constants, the encryption of a fixed plaintext from
/// fixed seeds, which reads the inverse of `t`, and its decryption, which reads `t`.
#[allow(clippy::type_complexity)]
fn prepared_outputs<BE>(
    module: &Module<BE>,
    prepared: &GBFVPlaintextModulusPrepared<BE>,
    sk: &GLWESecretPrepared<BE::OwnedBuf, BE>,
) -> (
    Option<GBFVPlaintextModulus>,
    Vec<usize>,
    Vec<Vec<u8>>,
    Vec<Vec<i64>>,
    Vec<IBig>,
)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(module.n(), 7, 20), CT_BASE2K);
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct(module.n(), 1));
    module.encrypt(&mut ct, &pt, prepared, sk, &mut EncryptionSources::new(0x70));
    (
        prepared.ptxt_mod().map(|t| (**t).clone()),
        prepared.t_terms().to_vec(),
        prepared
            .t_term_coeffs()
            .iter()
            .map(|c| BE::to_host_bytes(c.data().data()))
            .collect(),
        HostCiphertext::digits::<BE>(&ct),
        decrypt(module, &ct, prepared, sk, BASE2K[0]),
    )
}

/// Preparing `t` into a context already prepared with others, of two and of eight terms, gives
/// the context a fresh preparation gives, its unused constants zero, and a preparation refuses,
/// leaving the context unchanged, a `t` outside the ring of its layout or wider than its `t_k`,
/// and an arena below the query.
pub fn test_gbfv_plaintext_modulus_prepare_host<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let layout: GLWELayout = TestLayouts::ct(module.n(), 1);
    let sk = module.secret(&layout, 4);
    let ptxt_mod: GBFVPlaintextModulus = binomial_modulus();
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();

    let dense: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[3, 1, -4, 1, 5, -9, 2, 6]).unwrap();

    let fresh: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&seven, &layout, TorusPrecision(64));
    let mut refilled: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&seven.prepared_layout(&layout, TorusPrecision(64)));
    for previous in [&ptxt_mod, &dense] {
        module.prepare_ptxt_mod_into(&mut refilled, previous).unwrap();
    }
    module.prepare_ptxt_mod_into(&mut refilled, &seven).unwrap();
    assert!(
        prepared_outputs(module, &refilled, &sk) == prepared_outputs(module, &fresh, &sk),
        "a refill differs from a fresh preparation"
    );

    let before = prepared_outputs(module, &refilled, &sk);
    let mut small: GBFVPlaintextModulusPrepared<BE> = module.gbfv_plaintext_modulus_prepared_alloc_from_infos(
        &seven.prepared_layout(&TestLayouts::ct(BE::MIN_DEGREE, 1), TorusPrecision(64)),
    );
    // `X - 2` padded to twice the minimum degree lives in the ring of that degree, above the layout's.
    let mut above_coeffs: Vec<i64> = vec![0; 2 * BE::MIN_DEGREE];
    above_coeffs[0] = -2;
    above_coeffs[1] = 1;
    let above: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&above_coeffs).unwrap();
    let refused = |res: &mut GBFVPlaintextModulusPrepared<BE>, ptxt_mod: &GBFVPlaintextModulus| {
        with_scratch::<BE, _>(0, |scratch| {
            module.gbfv_plaintext_modulus_prepare_host(res, ptxt_mod, scratch)
        })
        .unwrap_err()
        .to_string()
    };
    assert_eq!(
        refused(&mut small, &above),
        "gbfv plaintext modulus preparation: t must live in the ciphertext ring"
    );
    let wide: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
    assert_eq!(
        refused(&mut refilled, &wide),
        "gbfv plaintext modulus preparation: t is wider than the layout holds"
    );
    let short: usize = module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(&refilled) - 1;
    let refused = with_scratch::<BE, _>(short, |scratch| {
        module.gbfv_plaintext_modulus_prepare_host(&mut refilled, &seven, scratch)
    });
    assert_eq!(
        refused.unwrap_err().to_string(),
        "gbfv plaintext modulus preparation: scratch below its query"
    );
    assert!(
        prepared_outputs(module, &refilled, &sk) == before,
        "a refused preparation changed the context"
    );
}

/// The byte count of a prepared plaintext modulus is what its allocation holds: the inverse of
/// `t`, `t` and its three constants, for every test modulus at both digit widths and two
/// precisions.
pub fn test_gbfv_plaintext_modulus_prepared_bytes_of_from_infos<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    for ptxt_mod in TestModuli::encryption() {
        for base2k in BASE2K {
            for k in [3 * base2k, 8 * base2k - 5] {
                let layout: GLWELayout = GLWELayout {
                    base2k: base2k.into(),
                    k: k.into(),
                    ..TestLayouts::ct(module.n(), 1)
                };
                let infos = ptxt_mod.prepared_layout(&layout, TorusPrecision(64));
                let prepared: GBFVPlaintextModulusPrepared<BE> = module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&infos);
                // The allocator pads a buffer to its alignment: the constants of one limb count by their shape.
                let allocated: usize = BE::len_bytes(prepared.tau().data())
                    + BE::len_bytes(prepared.t().data())
                    + prepared
                        .t_term_coeffs()
                        .iter()
                        .map(|c| BE::vec_znx_bytes_of(c.data().n(), c.data().cols(), c.data().size()))
                        .sum::<usize>();
                assert_eq!(
                    module.gbfv_plaintext_modulus_prepared_bytes_of_from_infos(&infos),
                    allocated,
                    "t={:?}, base2k={base2k}, k={k}",
                    ptxt_mod.ptxt_mod()
                );
            }
        }
    }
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
    HostCiphertext::dirty::<BE>(ct, 0x3C);
    let before = CiphertextState::of::<BE>(ct);
    let (mut source_xe, mut source_xa) = (Source::new([0x51; 32]), Source::new([0x52; 32]));
    let refused = with_scratch::<BE, _>(bytes, |scratch| {
        module.gbfv_encrypt_sk(ct, pt, ptxt_mod, sk, &mut source_xe, &mut source_xa, scratch)
    });
    assert_eq!(refused.unwrap_err().to_string(), message);
    assert!(CiphertextState::of::<BE>(ct) == before, "{message}: a refused call wrote ct");
    assert_eq!(
        (source_xe.new_public_seed(), source_xa.new_public_seed()),
        (
            Source::new([0x51; 32]).new_public_seed(),
            Source::new([0x52; 32]).new_public_seed()
        ),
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
    HostPlaintext::upload::<BE>(pt, &Host::pseudo_random(pt.n().as_usize(), 0xD2, pt.max_k().as_usize()));
    let before: Vec<IBig> = HostPlaintext::download::<BE>(pt);
    let refused = with_scratch::<BE, _>(bytes, |scratch| module.gbfv_decrypt(pt, ct, ptxt_mod, sk, scratch));
    assert_eq!(refused.unwrap_err().to_string(), message);
    assert_eq!(
        HostPlaintext::download::<BE>(pt),
        before,
        "{message}: a refused call wrote pt"
    );
}

/// Encryption refuses, before writing the ciphertext or drawing from a source: a plaintext
/// wider than the prepared modulus serves, of another digit width or above the ciphertext
/// ring, a plaintext modulus not prepared or prepared for another
/// ciphertext layout, a secret of another degree or rank or not set, and an arena below the
/// query.
pub fn test_gbfv_encrypt_sk_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let (n, min_n): (usize, usize) = (module.n(), BE::MIN_DEGREE);
    let ptxt_mod: GBFVPlaintextModulus = binomial_modulus();
    let layout: GLWELayout = TestLayouts::ct(n, 1);
    let sk = module.secret(&layout, 1);
    let (pt, _) = module.flattened_plaintext(&ptxt_mod, &Host::pseudo_random(n, 1, 20));
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, TorusPrecision(128));
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let bytes: usize = module.gbfv_encrypt_sk_tmp_bytes(&ct, &pt, &prepared);

    let narrow: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, pt.encoded_k());
    let wide: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 1, 128), CT_BASE2K);
    assert_encrypt_sk_refused(
        module,
        0,
        &mut ct,
        &wide,
        &narrow,
        &sk,
        "gbfv encryption: plaintext wider than the plaintext modulus is prepared for",
    );
    let flat: Vec<IBig> = ptxt_mod.flatten(&Host::pseudo_random(n, 1, 20)).unwrap();
    let other_base2k: GBFVPlaintextOwned<BE> = module.plaintext_holding(&flat, BASE2K[1]);
    assert_encrypt_sk_refused(
        module,
        0,
        &mut ct,
        &other_base2k,
        &prepared,
        &sk,
        "gbfv encryption: plaintext and ciphertext base2k differ",
    );
    let elsewhere: GBFVPlaintextModulusPrepared<BE> =
        module.prepare_ptxt_mod(&ptxt_mod, &TestLayouts::ct_at(n, 1, 5 * CT_BASE2K), TorusPrecision(128));
    assert_encrypt_sk_refused(
        module,
        0,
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
        0,
        &mut ct,
        &pt,
        &unprepared,
        &sk,
        "gbfv encryption: plaintext modulus not prepared",
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct(n, 2));
    assert_encrypt_sk_refused(
        module,
        0,
        &mut rank2,
        &pt,
        &prepared,
        &sk,
        "gbfv encryption: ciphertext and secret ranks differ",
    );
    let sk_small = module.secret(&TestLayouts::ct(min_n, 1), 1);
    assert_encrypt_sk_refused(
        module,
        0,
        &mut ct,
        &pt,
        &prepared,
        &sk_small,
        "gbfv encryption: ciphertext and secret degrees differ or exceed the module degree",
    );
    let unset: GLWESecretPrepared<BE::OwnedBuf, BE> = module.glwe_secret_prepared_alloc_from_infos(&layout);
    assert_encrypt_sk_refused(
        module,
        0,
        &mut ct,
        &pt,
        &prepared,
        &unset,
        "gbfv encryption: the secret is not set",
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
    if min_n > 1 {
        let below: GLWELayout = TestLayouts::ct(min_n / 2, 1);
        let sk_below: GLWESecretPrepared<BE::OwnedBuf, BE> = module.glwe_secret_prepared_alloc_from_infos(&below);
        let mut ct_below: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below);
        assert_encrypt_sk_refused(
            module,
            0,
            &mut ct_below,
            &pt,
            &prepared,
            &sk_below,
            "gbfv encryption: the ciphertext degree is below the backend's minimum degree",
        );
    }

    // A plaintext above the ring of a ciphertext at the minimum degree.
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let prepared_small: GBFVPlaintextModulusPrepared<BE> =
        module.prepare_ptxt_mod(&seven, &TestLayouts::ct(min_n, 1), TorusPrecision(128));
    let mut ct_small: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct(min_n, 1));
    assert_encrypt_sk_refused(
        module,
        0,
        &mut ct_small,
        &pt,
        &prepared_small,
        &sk_small,
        "gbfv encryption: plaintext degree must divide the ciphertext degree",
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
    let ptxt_mod: GBFVPlaintextModulus = binomial_modulus();
    let layout: GLWELayout = TestLayouts::ct(n, 1);
    let sk = module.secret(&layout, 1);
    let (pt, _) = module.flattened_plaintext(&ptxt_mod, &Host::pseudo_random(n, 1, 20));
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, TorusPrecision(128));
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
    let bytes: usize = module.gbfv_decrypt_tmp_bytes(&ct, &prepared);
    let min_k: usize = ptxt_mod.plaintext_min_k().as_usize();
    let mut res: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(n.into(), min_k.into(), min_k.into());

    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    assert_decrypt_refused(
        module,
        0,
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
        0,
        &mut res,
        &ct,
        &unprepared,
        &sk,
        "gbfv decryption: plaintext modulus not prepared",
    );
    let elsewhere: GBFVPlaintextModulusPrepared<BE> =
        module.prepare_ptxt_mod(&ptxt_mod, &TestLayouts::ct_at(n, 1, 5 * CT_BASE2K), TorusPrecision(128));
    assert_decrypt_refused(
        module,
        0,
        &mut res,
        &ct,
        &elsewhere,
        &sk,
        "gbfv decryption: plaintext modulus prepared for another ciphertext layout",
    );
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let other: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&seven, &layout, TorusPrecision(128));
    assert_decrypt_refused(
        module,
        0,
        &mut res,
        &ct,
        &other,
        &sk,
        "gbfv decryption: ciphertext records another plaintext modulus",
    );
    let mut above: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut above, &pt, &prepared, &sk, &mut sources);
    above.set_ptxt_mod(Arc::new(TestModuli::above(n)));
    assert_decrypt_refused(
        module,
        0,
        &mut res,
        &above,
        &prepared,
        &sk,
        "gbfv decryption: ciphertext records another plaintext modulus",
    );
    let mut narrow: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(n.into(), (min_k - 1).into(), (min_k - 1).into());
    assert_decrypt_refused(
        module,
        0,
        &mut narrow,
        &ct,
        &prepared,
        &sk,
        "gbfv decryption: plaintext is narrower than the minimum width of the plaintext modulus",
    );
    let mut half: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc((n / 2).into(), min_k.into(), min_k.into());
    assert_decrypt_refused(
        module,
        0,
        &mut half,
        &ct,
        &prepared,
        &sk,
        "gbfv decryption: plaintext and ciphertext degrees differ",
    );
    let sk_rank2 = module.secret(&TestLayouts::ct(n, 2), 1);
    assert_decrypt_refused(
        module,
        0,
        &mut res,
        &ct,
        &prepared,
        &sk_rank2,
        "gbfv decryption: ciphertext and secret ranks differ",
    );
    let sk_small = module.secret(&TestLayouts::ct(BE::MIN_DEGREE, 1), 1);
    assert_decrypt_refused(
        module,
        0,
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
    if BE::MIN_DEGREE > 1 {
        let below: GLWELayout = TestLayouts::ct(BE::MIN_DEGREE / 2, 1);
        let sk_below: GLWESecretPrepared<BE::OwnedBuf, BE> = module.glwe_secret_prepared_alloc_from_infos(&below);
        let ct_below: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below);
        assert_decrypt_refused(
            module,
            0,
            &mut res,
            &ct_below,
            &prepared,
            &sk_below,
            "gbfv decryption: the ciphertext degree is below the backend's minimum degree",
        );
    }
}

/// A preparation refuses, leaving the context unchanged, a layout whose width of `t` is not whole
/// digits: `t` is written in whole digits and read at that width, so `65537` on 20 bits of
/// `base2k = 17` would decrypt and multiply off by a power of two.
pub fn test_gbfv_plaintext_modulus_prepare_host_rejects_partial_digit_width<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let ptxt_mod: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65537]).unwrap();
    let mut infos = ptxt_mod.prepared_layout(&TestLayouts::ct(module.n(), 1), TorusPrecision(64));
    infos.t_k = TorusPrecision(infos.base2k.as_u32() + 3);
    assert!(ptxt_mod.plaintext_min_k() <= infos.t_k, "the width holds t");
    let mut res: GBFVPlaintextModulusPrepared<BE> = module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&infos);
    let snapshot = |res: &GBFVPlaintextModulusPrepared<BE>| {
        (
            res.ptxt_mod().is_none(),
            res.t_terms().to_vec(),
            BE::to_host_bytes(res.tau().data()),
            BE::to_host_bytes(res.t().data()),
            res.t_term_coeffs()
                .iter()
                .map(|c| BE::to_host_bytes(c.data().data()))
                .collect::<Vec<_>>(),
        )
    };
    let before = snapshot(&res);
    let refused = with_scratch::<BE, _>(module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(&res), |scratch| {
        module.gbfv_plaintext_modulus_prepare_host(&mut res, &ptxt_mod, scratch)
    });
    assert_eq!(
        refused.unwrap_err().to_string(),
        "gbfv plaintext modulus preparation: the width of t is not a multiple of base2k"
    );
    assert!(snapshot(&res) == before, "a refused preparation changed the context");
}
