//! Minimal end-to-end GBFV walkthrough: the shortest path from keys to a verified homomorphic
//! result under a polynomial plaintext modulus.
//!
//! ```bash
//! cargo run -p poulpy-cpu-portable --features enable-gbfv --example gbfv_hello
//! ```
//!
//! Computes `z = (a + b) * b` on encrypted slot vectors modulo `p = 2^16 + 1`, under the
//! plaintext modulus `t = X^32 - 2` of the ring of degree 512, which has 32 slots: `t` lives in
//! the subring of degree 16, and the slots a product modulo `t` keeps are one in 16 of the 512
//! of the batch encoder.
//!
//! 1. the plaintext modulus, its batch encoder and its prepared form for the ciphertext layout
//! 2. keygen (secret key + tensor/relinearization key)
//! 3. encode + encrypt `a` and `b`
//! 4. homomorphic add and multiply (with relinearization)
//! 5. decrypt + decode, then compare against the cleartext result

use anyhow::Result;
use dashu_int::{IBig, UBig};
use poulpy_core::{
    GLWETensorKeyEncryptSk,
    api::{GLWESecretPreparedFactory, GLWESecretSampling, GLWETensorKeyPreparedFactory},
    layouts::{
        Dnum, GLWELayout, GLWESecretAlloc, GLWETensorKeyAlloc, GLWETensorKeyLayout, IntPolyInfos, LWEInfos, Rank, TorusPrecision,
    },
};
use poulpy_cpu_portable::FFT64Portable;
use poulpy_gbfv::prelude::*;
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Module, ScratchOwned, Standard},
    source::Source,
};

type BackendImpl = FFT64Portable;

const LOG_N: usize = 9;
const N: usize = 1 << LOG_N;
const BASE2K: usize = 17;
/// Ciphertext torus width: 10 limbs of 17 bits.
const CT_K: usize = 10 * BASE2K;
/// Secret-key Hamming weight.
const HW: usize = 128;

fn main() -> Result<()> {
    let module = Module::<BackendImpl>::new(N as u64);
    let layout = GLWELayout {
        n: N.into(),
        base2k: BASE2K.into(),
        k: CT_K.into(),
        rank: Rank(1),
    };

    // ── 1. plaintext modulus, encoder, prepared modulus ─────────────────────
    // `t = X^32 - 2`, of norm the prime `p = 2^16 + 1` in its subring of degree 16: `N / 16 = 32`
    // slots modulo `p`, at one slot in 16 of the encoder's.
    let mut t_coeffs: Vec<i64> = vec![0; N];
    (t_coeffs[0], t_coeffs[32]) = (-2, 1);
    let t = GBFVPlaintextModulus::new(&t_coeffs)?;
    let encoder = GBFVBatchEncoder::new(&module, &t, 1, LOG_N)?;
    let p: UBig = encoder.modulus().clone();
    let sparsity: usize = t.n();
    let slots: usize = N / sparsity;
    let pt_k: TorusPrecision = encoder.plaintext_min_k();
    // Prepared for the ciphertext layout and plaintexts of the encoder's width, in whole limbs.
    let pt_infos = module.gbfv_plaintext_alloc(N.into(), BASE2K.into(), pt_k);
    let mut t_prepared =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&t.prepared_layout(&layout, pt_infos.encoded_k()));

    // ── 2. keys ─────────────────────────────────────────────────────────────
    let (mut source_xs, mut source_xe, mut source_xa) = (Source::new([1u8; 32]), Source::new([2u8; 32]), Source::new([3u8; 32]));
    let mut sk_raw = module.glwe_secret_alloc_from_infos(&layout);
    module.glwe_secret_fill_ternary_hw(&mut sk_raw, HW, &mut source_xs);
    let mut sk = module.glwe_secret_prepared_alloc_from_infos(&layout);
    module.glwe_secret_prepare(&mut sk, &sk_raw);

    // The tensor key covers a product: the ciphertext width plus the width of `t`.
    let tsk_layout = GLWETensorKeyLayout {
        n: N.into(),
        base2k: BASE2K.into(),
        dnum: Dnum((CT_K + t_prepared.t_k().as_usize()).div_ceil(BASE2K) as u32),
        k_aux: TorusPrecision((BASE2K + LOG_N) as u32),
        rank: Rank(1),
        k_digit: TorusPrecision(BASE2K as u32),
    };

    // One arena sized for every operation this example runs.
    let ct_infos = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let bytes: usize = [
        module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(&t_prepared),
        GLWETensorKeyEncryptSk::<BackendImpl, Standard>::glwe_tensor_key_encrypt_sk_tmp_bytes(&module, &tsk_layout),
        GLWETensorKeyPreparedFactory::<BackendImpl, Standard>::glwe_tensor_key_prepare_tmp_bytes(&module, &tsk_layout),
        module.gbfv_encoding_host_tmp_bytes(N, &encoder),
        module.gbfv_encrypt_sk_tmp_bytes(&ct_infos, &pt_infos, &t_prepared),
        module.gbfv_add_tmp_bytes(ct_infos.size()),
        module.gbfv_mul_tmp_bytes(&ct_infos, &ct_infos, &ct_infos, &t_prepared, &tsk_layout),
        module.gbfv_decrypt_tmp_bytes(&ct_infos, &t_prepared),
        module.gbfv_noise_budget_host_tmp_bytes(&ct_infos),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let mut scratch = ScratchOwned::<BackendImpl>::alloc(bytes);

    module.gbfv_plaintext_modulus_prepare_host(&mut t_prepared, &t, &mut scratch.borrow())?;
    let mut tsk = module.glwe_tensor_key_alloc_from_infos(&tsk_layout);
    module.glwe_tensor_key_encrypt_sk(&mut tsk, &sk_raw, &mut source_xe, &mut source_xa, &mut scratch.borrow());
    let mut tsk_prepared = module.glwe_tensor_key_prepared_alloc_from_infos(&tsk_layout);
    module.glwe_tensor_key_prepare(&mut tsk_prepared, &tsk, &mut scratch.borrow());

    // ── 3. encode + encrypt two slot vectors ────────────────────────────────
    let a: Vec<IBig> = (0..slots).map(|i| IBig::from(3 * i + 1)).collect();
    let b: Vec<IBig> = (0..slots).map(|i| IBig::from(65_000 - 7 * i)).collect();

    let mut encrypt = |values: &[IBig]| -> Result<GBFVCiphertextOwned<BackendImpl>> {
        let mut pt = module.gbfv_plaintext_alloc(N.into(), BASE2K.into(), pt_k);
        module.gbfv_encode_slots_host(&mut pt, values, sparsity, &encoder, &mut scratch.borrow())?;
        let mut ct = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.gbfv_encrypt_sk(
            &mut ct,
            &pt,
            &t_prepared,
            &sk,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        )?;
        Ok(ct)
    };
    let ct_a = encrypt(&a)?;
    let ct_b = encrypt(&b)?;
    println!(
        "fresh ct: noise budget {:.1} bits",
        module.gbfv_noise_budget_host(&ct_a, &sk, &mut scratch.borrow())?
    );

    // ── 4. z = (a + b) * b ──────────────────────────────────────────────────
    let mut ct_sum = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.gbfv_add(&mut ct_sum, &ct_a, &ct_b, &mut scratch.borrow())?;
    let mut ct_z = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.gbfv_mul(&mut ct_z, &ct_sum, &ct_b, &t_prepared, &tsk_prepared, &mut scratch.borrow())?;
    println!(
        "after add + mul: noise budget {:.1} bits",
        module.gbfv_noise_budget_host(&ct_z, &sk, &mut scratch.borrow())?
    );

    // ── 5. decrypt + decode, compare ────────────────────────────────────────
    let mut pt_z = module.gbfv_plaintext_alloc(
        N.into(),
        BASE2K.into(),
        TorusPrecision(t.plaintext_min_k().as_u32().next_multiple_of(BASE2K as u32)),
    );
    module.gbfv_decrypt(&mut pt_z, &ct_z, &t_prepared, &sk, &mut scratch.borrow())?;
    let mut z: Vec<UBig> = vec![UBig::ZERO; slots];
    module.gbfv_decode_slots_host(&mut z, &pt_z, sparsity, &encoder, &mut scratch.borrow())?;

    let modulus: IBig = IBig::from(p);
    for (i, got) in z.iter().enumerate() {
        let want: IBig = ((&a[i] + &b[i]) * &b[i]) % &modulus;
        assert_eq!(IBig::from(got.clone()), want, "slot {i}");
    }
    println!("z = (a + b) * b verified on {slots} slots modulo {modulus}");
    Ok(())
}
