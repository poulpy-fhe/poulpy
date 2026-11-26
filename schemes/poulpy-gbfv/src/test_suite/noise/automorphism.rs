//! Automorphisms that fix the plaintext modulus and their refusals.

use dashu_int::IBig;
use poulpy_core::layouts::{GLWELayout, GLWEToBackendRef, IntPolyInfos, LWEInfos};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVAutomorphismOps,
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared,
        GBFVPlaintextOwned,
    },
    oep::{GBFVAddImpl, GBFVAutomorphismImpl, GBFVEncryptionImpl},
    test_suite::helpers::{
        add::{add_into, assert_add_refused, sum},
        automorphism::{allowed_galois, automorphism_assign, automorphism_into, ring_automorphism},
        encoding::{plaintext_holding, pseudo_random},
        encryption::{
            CT_BASE2K, EncryptionSources, GBFVEncryptionTestModule, assert_decrypts_to, ct_layout, ct_layout_at, decrypt, dirty,
            encrypt, encryption_moduli, prepare, secret,
        },
        keys::automorphism_keys,
        magma_modulus, with_scratch,
    },
};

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
