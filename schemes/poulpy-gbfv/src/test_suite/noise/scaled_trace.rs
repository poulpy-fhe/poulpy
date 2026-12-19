//! The scaled trace onto a subring and its refusals.

use std::collections::HashMap;

use dashu_int::IBig;
use poulpy_core::{
    layouts::{Base2K, Degree, GLWEAutomorphismKeyPrepared, GLWELayout, IntPolyInfos, LWEInfos},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVScaledTraceOps,
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulus},
    oep::{GBFVEncryptionImpl, GBFVScaledTraceImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts,
        encoding::binomial_modulus,
        encryption::{
            CT_BASE2K, CT_K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, RANK_RADIX,
            assert_decrypts_to_at, decrypt,
        },
        mul::MulTestOps,
        scaled_trace::ScaledTraceTestOps,
    },
};

/// The scaled trace of a ciphertext of `m` onto the subring of degree `d` decrypts to the
/// projection of `m` onto it, its coefficients at the multiples of `N / d`, for an integer `t` and
/// the binomial `X^32 - 2` and every subring from the degree of `t` up to the whole ring (a copy),
/// at rank 1 on 17-bit and 13-bit digits and at rank 2 on 13-bit digits: into a destination of the
/// same and of a lower precision, the in-place form on a copy of the input giving the bits of the
/// out-of-place one. The Galois elements are `log2(N / d)`, each fixing the subring; the result
/// records `t` and has no noise estimate.
pub fn test_gbfv_scaled_trace<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVScaledTraceImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(module, 0xC1);
    let n: usize = module.n();
    let moduli: [GBFVPlaintextModulus; 2] = [GBFVPlaintextModulus::new(&[65_537]).unwrap(), binomial_modulus()];
    for (rank, base2k) in RANK_RADIX {
        let layout: GLWELayout = TestLayouts::ct_in(n, base2k, rank, CT_K);
        let narrow: GLWELayout = TestLayouts::ct_in(n, base2k, rank, 5 * CT_BASE2K);
        let sk = module.secret(&layout, 1);
        for (index, t) in moduli.iter().enumerate() {
            let (pt, flat) = module.flattened_plaintext_at(t, &Host::pseudo_random(n, 40 + index as u64, 52), base2k);
            let prepared = module.prepare_ptxt_mod(t, &layout, pt.encoded_k());
            let prepared_narrow = module.prepare_ptxt_mod(t, &narrow, pt.encoded_k());
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
            for subring_n in Host::scaled_trace_subrings(t, n) {
                let context: String = format!("rank={rank}, base2k={base2k}, t={:?}, d={subring_n}", t.ptxt_mod());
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
                let keys = module.automorphism_keys(&layout, 1, &galois);
                let expected: Vec<IBig> = t.flatten(&Host::project_subring(&flat, subring_n)).unwrap();

                let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                HostCiphertext::dirty::<BE>(&mut dst, 0x3C);
                module.scaled_trace(subring_n, &mut dst, &ct, &keys, None).unwrap();
                assert_eq!(dst.ptxt_mod_id(), Some(t.id()), "{context}: must record t");
                assert!(dst.noise().is_none(), "{context}: no noise estimate");
                let decrypted: Vec<IBig> = decrypt(module, &dst, &prepared, &sk, base2k);
                assert_decrypts_to_at(t, &decrypted, &expected, base2k, &context);

                let mut low: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
                module.scaled_trace(subring_n, &mut low, &ct, &keys, None).unwrap();
                let decrypted: Vec<IBig> = decrypt(module, &low, &prepared_narrow, &sk, base2k);
                assert_decrypts_to_at(t, &decrypted, &expected, base2k, &format!("{context}: lower precision"));

                let mut in_place: GBFVCiphertextOwned<BE> = module.copy_ciphertext(&ct);
                module.scaled_trace_assign(subring_n, &mut in_place, &keys).unwrap();
                assert!(
                    CiphertextState::of::<BE>(&in_place) == CiphertextState::of::<BE>(&dst),
                    "{context}: the in-place trace differs from the out-of-place one"
                );
            }
        }
    }
}

/// `gbfv_scaled_trace` and `gbfv_scaled_trace_assign` refuse, leaving the destination unchanged, a
/// ciphertext that records no plaintext modulus, a destination of another rank, a subring degree
/// that is not a power of two or exceeds the degree, a subring that does not hold `t`, a missing
/// key at each of the elements, keys of another degree, `base2k` or rank and an arena below the
/// query.
pub fn test_gbfv_scaled_trace_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVScaledTraceImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(module, 0xC2);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct(n, 1);
    let sk = module.secret(&layout, 1);
    let t: GBFVPlaintextModulus = binomial_modulus();
    let (pt, _) = module.flattened_plaintext(&t, &Host::pseudo_random(n, 41, 52));
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(
        &mut ct,
        &pt,
        &module.prepare_ptxt_mod(&t, &layout, pt.encoded_k()),
        &sk,
        &mut sources,
    );
    let galois: Vec<i64> = module.gbfv_scaled_trace_galois_elements(Degree(n as u32), Degree(16));
    let keys = module.automorphism_keys(&layout, 1, &galois);
    let bytes: usize = module.scaled_trace_bytes(&ct, &ct);

    let refused = |dst: &mut GBFVCiphertextOwned<BE>,
                   a: &GBFVCiphertextOwned<BE>,
                   subring_n: usize,
                   keys: &HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>,
                   bytes: usize,
                   message: &str| {
        HostCiphertext::dirty::<BE>(dst, 0x3C);
        let before = CiphertextState::of::<BE>(dst);
        let err = module.scaled_trace(subring_n, dst, a, keys, Some(bytes)).unwrap_err();
        assert_eq!(err.to_string(), format!("gbfv_scaled_trace: {message}"));
        assert!(
            CiphertextState::of::<BE>(dst) == before,
            "{message}: a refused call wrote the destination"
        );
    };
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused(&mut dst, &fresh, 16, &keys, 0, "the ciphertext records no plaintext modulus");
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct(n, 2));
    refused(
        &mut rank2,
        &ct,
        16,
        &keys,
        0,
        "ciphertext operand and destination ranks differ",
    );
    let degree: &str = "the subring degree must be a power of two at most the ciphertext degree";
    refused(&mut dst, &ct, 24, &keys, 0, degree);
    refused(&mut dst, &ct, 2 * n, &keys, 0, degree);
    refused(&mut dst, &ct, 8, &keys, 0, "the subring must hold the plaintext modulus");
    let mut partial = module.automorphism_keys(&layout, 1, &galois);
    for &g in &galois {
        let key = partial.remove(&g).expect("a key per element");
        refused(
            &mut dst,
            &ct,
            16,
            &partial,
            0,
            &format!("no automorphism key for X -> X^{g} covering the input"),
        );
        partial.insert(g, key);
    }
    for (key_layout, message) in [
        (TestLayouts::ct(n / 2, 1), "automorphism key and ciphertext degrees differ"),
        (
            GLWELayout {
                base2k: Base2K(16),
                ..layout
            },
            "automorphism key and ciphertext base2k differ",
        ),
        (TestLayouts::ct(n, 2), "automorphism key and ciphertext ranks differ"),
    ] {
        let other = module.automorphism_keys(&key_layout, 1, &galois);
        refused(&mut dst, &ct, 16, &other, 0, message);
    }
    refused(&mut dst, &ct, 16, &keys, bytes - 1, "scratch below its query");
    if BE::MIN_DEGREE > 1 {
        let below: GLWELayout = TestLayouts::ct(BE::MIN_DEGREE / 2, 1);
        let mut small_dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below);
        let small: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below);
        refused(
            &mut small_dst,
            &small,
            1,
            &keys,
            0,
            "the destination degree is below the backend's minimum degree",
        );
    }
    let mut unrecorded: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let err = with_scratch::<BE, _>(0, |scratch| {
        module.gbfv_scaled_trace_assign(Degree(16), &mut unrecorded, &keys, scratch)
    })
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        "gbfv_scaled_trace_assign: the ciphertext records no plaintext modulus"
    );
    // The in-place form checks the query it shares with the out-of-place form.
    let mut in_place: GBFVCiphertextOwned<BE> = module.copy_ciphertext(&ct);
    let before = CiphertextState::of::<BE>(&in_place);
    let err = with_scratch::<BE, _>(bytes - 1, |scratch| {
        module.gbfv_scaled_trace_assign(Degree(16), &mut in_place, &keys, scratch)
    })
    .unwrap_err();
    assert_eq!(err.to_string(), "gbfv_scaled_trace_assign: scratch below its query");
    assert!(
        CiphertextState::of::<BE>(&in_place) == before,
        "scratch below its query: a refused call wrote the ciphertext"
    );
}
