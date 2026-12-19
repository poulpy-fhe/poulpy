//! The noise budget of a ciphertext and its refusals.

use dashu_int::{IBig, ops::UnsignedAbs};
use poulpy_core::{
    api::GLWESecretPreparedFactory,
    layouts::{GLWELayout, GLWESecretPrepared, IntPolyInfos},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVNoiseHostOps,
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextOwned,
        SetGBFVInfos,
    },
    oep::GBFVEncryptionImpl,
    test_suite::helpers::{
        Host, TestLayouts, TestModuli,
        encoding::{EncodingTestOps, binomial_modulus},
        encryption::{CT_BASE2K, CT_K, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, noise_budget},
    },
};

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
    let mut sources: EncryptionSources = EncryptionSources::new(module, 0x05);
    let n: usize = module.n();
    let sk = module.secret(&TestLayouts::ct(n, 1), 1);
    for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
        let norm_1: f64 = ptxt_mod.ptxt_mod().iter().map(|c| c.unsigned_abs().to_f64().value()).sum();
        let norm_inf: f64 = ptxt_mod
            .ptxt_mod()
            .iter()
            .map(|c| c.unsigned_abs().to_f64().value())
            .fold(0.0, f64::max);
        let (pt, _) = module.flattened_plaintext(ptxt_mod, &Host::pseudo_random(n, index as u64, 52));
        for k in [CT_K, 5 * CT_BASE2K] {
            let prepared: GBFVPlaintextModulusPrepared<BE> =
                module.prepare_ptxt_mod(ptxt_mod, &TestLayouts::ct_at(n, 1, k), pt.encoded_k());
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(n, 1, k));
            module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
            let budget: f64 = noise_budget(module, &ct, ptxt_mod, &sk);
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
    let coeffs: Vec<i64> = Host::pseudo_random(64, 9, 0)
        .iter()
        .map(|c| if *c < IBig::ZERO { -(1i64 << 46) } else { 1i64 << 46 })
        .collect();
    let ptxt_mod: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&coeffs).unwrap();
    let k: usize = 3 * CT_BASE2K;
    assert!(k - 46 > 2, "the cap alone leaves more than 2 bits");
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, k);
    let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 7, 20), CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, pt.encoded_k());
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
    let budget: f64 = noise_budget(module, &ct, &ptxt_mod, &sk);
    assert!(budget < 2.0, "exhausted budget {budget}");
}

/// The noise budget refuses, before decrypting: a ciphertext recording no plaintext modulus
/// or another than the one given, a secret of another degree or rank, and an arena below its
/// query.
pub fn test_gbfv_noise_budget_host_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(module, 0x06);
    let n: usize = module.n();
    let ptxt_mod: GBFVPlaintextModulus = binomial_modulus();
    let layout: GLWELayout = TestLayouts::ct(n, 1);
    let (pt, _) = module.flattened_plaintext(&ptxt_mod, &Host::pseudo_random(n, 1, 20));
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, pt.encoded_k());
    let sk = module.secret(&layout, 1);
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
    let bytes: usize = module.gbfv_noise_budget_host_tmp_bytes(&ct);
    let refuses = |ct: &GBFVCiphertextOwned<BE>, sk: &GLWESecretPrepared<BE::OwnedBuf, BE>, bytes: usize, message: &str| {
        let refused = with_scratch::<BE, _>(bytes, |scratch| module.gbfv_noise_budget_host(ct, &ptxt_mod, sk, scratch));
        assert_eq!(refused.unwrap_err().to_string(), message);
    };

    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refuses(&fresh, &sk, 0, "gbfv noise budget: ciphertext records no plaintext modulus");
    let mut other: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut other, &pt, &prepared, &sk, &mut sources);
    other.set_ptxt_mod_id(TestModuli::above(n).id());
    refuses(
        &other,
        &sk,
        0,
        "gbfv noise budget: ciphertext records another plaintext modulus",
    );
    let sk_small = module.secret(&TestLayouts::ct(BE::MIN_DEGREE, 1), 1);
    refuses(
        &ct,
        &sk_small,
        0,
        "gbfv noise budget: ciphertext and secret degrees differ or exceed the module degree",
    );
    let sk_rank2 = module.secret(&TestLayouts::ct(n, 2), 1);
    refuses(&ct, &sk_rank2, 0, "gbfv noise budget: ciphertext and secret ranks differ");
    refuses(&ct, &sk, bytes - 1, "gbfv noise budget: scratch below its query");
    if BE::MIN_DEGREE > 1 {
        let below: GLWELayout = TestLayouts::ct(BE::MIN_DEGREE / 2, 1);
        let sk_below: GLWESecretPrepared<BE::OwnedBuf, BE> = module.glwe_secret_prepared_alloc_from_infos(&below);
        let ct_below: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below);
        refuses(
            &ct_below,
            &sk_below,
            0,
            "gbfv noise budget: the ciphertext degree is below the backend's minimum degree",
        );
    }
}
