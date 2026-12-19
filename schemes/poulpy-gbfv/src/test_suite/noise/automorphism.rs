//! Automorphisms that fix the plaintext modulus and their refusals.

use dashu_int::IBig;
use poulpy_core::{
    layouts::{Base2K, GLWELayout, GLWEToBackendRef, IntPolyInfos, LWEInfos},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVAutomorphismOps,
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared,
        GBFVPlaintextOwned,
    },
    oep::{GBFVAddImpl, GBFVAutomorphismImpl, GBFVEncryptionImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts, TestModuli,
        add::AddTestOps,
        automorphism::AutomorphismTestOps,
        encoding::{EncodingTestOps, binomial_modulus},
        encryption::{
            CT_BASE2K, CT_K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, RANK_RADIX,
            assert_decrypts_to, assert_decrypts_to_at, decrypt,
        },
        mul::MulTestOps,
    },
};

/// An automorphism `X -> X^g` with `g = 1` modulo the index `2 n_t` of the plaintext modulus
/// encrypts the image of the message modulo `t`, for every test modulus and up to three such `g`
/// (`-1` among them for an integer `t`), at rank 1 on 17-bit and 13-bit digits and at rank 2 on
/// 13-bit digits: `gbfv_automorphism` into a dirtied destination and into a narrower destination
/// from an unnormalized ciphertext, and `gbfv_automorphism_assign`, which gives the bits and
/// metadata of the former. The identity, the only allowed element for a `t` that needs the whole
/// ring, takes no key. Every result records `t` and no noise estimate.
pub fn test_gbfv_automorphism<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVAutomorphismImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(module, 0x16);
    let n: usize = module.n();
    for (rank, base2k) in RANK_RADIX {
        let (layout, narrow): (GLWELayout, GLWELayout) = (
            TestLayouts::ct_in(n, base2k, rank, CT_K),
            TestLayouts::ct_in(n, base2k, rank, 5 * CT_BASE2K),
        );
        let sk = module.secret(&layout, 1);
        for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
            let m: Vec<IBig> = Host::pseudo_random(n, 700 + index as u64, 52);
            let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&m, base2k);
            let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &layout, pt.encoded_k());
            let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &narrow, pt.encoded_k());
            let galois: Vec<i64> = Host::allowed_galois(n, 2 * ptxt_mod.n());
            let keys = module.automorphism_keys(&layout, 1, &galois);
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
            let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            module.add_into(&mut twice, &ct, &ct).unwrap();
            assert!(!GLWEToBackendRef::<BE>::is_canonical(&twice));
            let check =
                |got: &GBFVCiphertextOwned<BE>, prepared: &GBFVPlaintextModulusPrepared<BE>, message: &[IBig], form: &str| {
                    let context: String = format!("rank={rank}, base2k={base2k}, t={:?}, {form}", ptxt_mod.ptxt_mod());
                    assert_eq!(got.ptxt_mod_id(), Some(ptxt_mod.id()), "{context}: must record t");
                    assert!(got.noise().is_none(), "{context}: keeps no noise estimate");
                    assert_decrypts_to_at(
                        ptxt_mod,
                        &decrypt(module, got, prepared, &sk, base2k),
                        &ptxt_mod.flatten(message).unwrap(),
                        base2k,
                        &context,
                    );
                };

            for g in galois.iter().copied().chain([1, 1 + 2 * n as i64]) {
                let image: Vec<IBig> = Host::ring_automorphism(&m, g);
                let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                HostCiphertext::dirty::<BE>(&mut res, 0x5A);
                module.automorphism_into(g, &mut res, &ct, &keys).unwrap();
                check(&res, &prepared, &image, &format!("g={g}, into"));

                let mut acc: GBFVCiphertextOwned<BE> = module.copy_ciphertext(&ct);
                module.automorphism_assign(g, &mut acc, &keys).unwrap();
                assert!(
                    CiphertextState::of::<BE>(&acc) == CiphertextState::of::<BE>(&res),
                    "rank={rank}, base2k={base2k}, t={:?}, g={g}: the automorphism in place differs from the one into a destination",
                    ptxt_mod.ptxt_mod()
                );

                let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
                HostCiphertext::dirty::<BE>(&mut res_narrow, 0xA5);
                module.automorphism_into(g, &mut res_narrow, &twice, &keys).unwrap();
                check(
                    &res_narrow,
                    &prepared_narrow,
                    &Host::sum(&image, &image),
                    &format!("g={g}, into a narrower destination from an unnormalized ciphertext"),
                );
            }
        }
    }
}

/// An automorphism refuses, before writing: a ciphertext without a plaintext modulus, an even
/// Galois element, one that is not `1` modulo the index of the plaintext modulus, a key store
/// without its key, a key of another degree, `base2k` or rank, a destination of another rank, and
/// an arena below its query.
pub fn test_gbfv_automorphism_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAutomorphismImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(module, 0x17);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct(n, 1);
    let sk = module.secret(&layout, 1);
    // `X^32 - 2` lies in the subring of degree 16: index 32.
    let ptxt_mod: GBFVPlaintextModulus = binomial_modulus();
    assert_eq!(2 * ptxt_mod.n(), 32);
    let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 1, 20), CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, pt.encoded_k());
    let keys = module.automorphism_keys(&layout, 1, &[33, 17]);
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let bytes: usize = module.gbfv_automorphism_tmp_bytes(&layout, &layout, &keys[&33]);
    let into = |g: i64, dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, bytes: usize| {
        with_scratch::<BE, _>(bytes, |scratch| module.gbfv_automorphism(g, dst, a, &keys, scratch))
    };
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_automorphism: the ciphertext records no plaintext modulus",
        |dst| into(33, dst, &fresh, 0),
    );
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_automorphism: the Galois element must be odd", |dst| {
        into(34, dst, &ct, 0)
    });
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_automorphism: X -> X^17 does not fix the plaintext modulus: the Galois element must be 1 modulo 32",
        |dst| into(17, dst, &ct, 0),
    );
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_automorphism: no automorphism key for X -> X^65 covering the input",
        |dst| into(65, dst, &ct, 0),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct(n, 2));
    CiphertextState::assert_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_automorphism: ciphertext operand and destination ranks differ",
        |dst| into(33, dst, &ct, 0),
    );
    for (key_layout, message) in [
        (
            TestLayouts::ct(n / 2, 1),
            "gbfv_automorphism: automorphism key and ciphertext degrees differ",
        ),
        (
            GLWELayout {
                base2k: Base2K(16),
                ..layout
            },
            "gbfv_automorphism: automorphism key and ciphertext base2k differ",
        ),
        (
            TestLayouts::ct(n, 2),
            "gbfv_automorphism: automorphism key and ciphertext ranks differ",
        ),
    ] {
        let other = module.automorphism_keys(&key_layout, 1, &[33]);
        CiphertextState::assert_refused::<BE>(&mut dst, false, message, |dst| {
            with_scratch::<BE, _>(0, |scratch| module.gbfv_automorphism(33, dst, &ct, &other, scratch))
        });
    }
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_automorphism: scratch below its query", |dst| {
        into(33, dst, &ct, bytes - 1)
    });
    if BE::MIN_DEGREE > 1 {
        let below: GLWELayout = TestLayouts::ct(BE::MIN_DEGREE / 2, 1);
        let small: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below);
        let mut small_dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below);
        CiphertextState::assert_refused::<BE>(
            &mut small_dst,
            false,
            "gbfv_automorphism: the destination degree is below the backend's minimum degree",
            |dst| into(33, dst, &small, 0),
        );
    }
    let mut acc: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut acc, &pt, &prepared, &sk, &mut sources);
    CiphertextState::assert_refused::<BE>(
        &mut acc,
        true,
        "gbfv_automorphism_assign: X -> X^17 does not fix the plaintext modulus: the Galois element must be 1 modulo 32",
        |dst| with_scratch::<BE, _>(0, |scratch| module.gbfv_automorphism_assign(17, dst, &keys, scratch)),
    );
    CiphertextState::assert_refused::<BE>(&mut acc, true, "gbfv_automorphism_assign: scratch below its query", |dst| {
        with_scratch::<BE, _>(bytes - 1, |scratch| module.gbfv_automorphism_assign(33, dst, &keys, scratch))
    });
}

/// The identity, `g = 1` and `g = 1 + 2n`, in place gives the bits, metadata and flag of the
/// identity into a destination of the same layout on an unnormalized ciphertext: both normalize
/// it, and the result decrypts to its message.
pub fn test_gbfv_automorphism_identity_normalizes<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVAutomorphismImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(module, 0x17);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct(n, 1);
    let sk = module.secret(&layout, 1);
    let ptxt_mod: GBFVPlaintextModulus = binomial_modulus();
    let m: Vec<IBig> = Host::pseudo_random(n, 710, 52);
    let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&m, CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, pt.encoded_k());
    let keys = module.automorphism_keys(&layout, 1, &[]);
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
    let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.add_into(&mut twice, &ct, &ct).unwrap();
    assert!(!GLWEToBackendRef::<BE>::is_canonical(&twice));
    for g in [1, 1 + 2 * n as i64] {
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        HostCiphertext::dirty::<BE>(&mut res, 0x5B);
        module.automorphism_into(g, &mut res, &twice, &keys).unwrap();
        assert!(GLWEToBackendRef::<BE>::is_canonical(&res), "g={g}: the identity normalizes");
        let mut acc: GBFVCiphertextOwned<BE> = module.copy_ciphertext(&twice);
        module.automorphism_assign(g, &mut acc, &keys).unwrap();
        assert!(
            CiphertextState::of::<BE>(&acc) == CiphertextState::of::<BE>(&res),
            "g={g}: the identity in place differs from the one into a destination"
        );
        assert_decrypts_to(
            &ptxt_mod,
            &decrypt(module, &acc, &prepared, &sk, CT_BASE2K),
            &ptxt_mod.flatten(&Host::sum(&m, &m)).unwrap(),
            &format!("g={g}"),
        );
    }
}
