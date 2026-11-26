//! The scaled trace onto a subring and its refusals.

use std::collections::HashMap;

use dashu_int::IBig;
use poulpy_core::layouts::{Degree, GLWEAutomorphismKeyPrepared, GLWELayout, IntPolyInfos, LWEInfos};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVScaledTraceOps,
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulus},
    oep::{GBFVEncryptionImpl, GBFVScaledTraceImpl},
    test_suite::helpers::{
        encoding::pseudo_random,
        encryption::{
            CT_BASE2K, EncryptionSources, GBFVEncryptionTestModule, assert_decrypts_to, ciphertext_state, ct_layout,
            ct_layout_at, decrypt, dirty, encrypt, flattened_plaintext, prepare, secret,
        },
        keys::automorphism_keys,
        magma_modulus,
        mul::copy_ciphertext,
        scaled_trace::{project_subring, scaled_trace, scaled_trace_assign, scaled_trace_bytes, scaled_trace_subrings},
        with_scratch,
    },
};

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
