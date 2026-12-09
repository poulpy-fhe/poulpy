//! Secret-key encryption under [`Noise::Rounding`], against its model: the body is the rounding, at the precision
//! `k - bits`, of the value a drawn error would be added to.

use poulpy_hal::{
    api::{
        ScalarZnxFillDistribution, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxFillUniformSource, VecZnxNormalizeAssign,
        VecZnxNormalizeTmpBytes, VecZnxSubAssign,
    },
    layouts::{HostDataMut, HostDataRef, Module, Ring, ScalarZnx, ScratchOwned, Stats, VecZnx, ZnxView},
    source::{PublicSeed, Source},
    test_suite::{TestParams, scalar_znx_backend_mut, vec_znx_backend_mut, vec_znx_backend_ref},
};

use crate::{
    ComponentNoise, GGLWEEncryptSk, GGLWENoise, GGSWEncryptSk, GGSWNoise, GLWECompressedEncryptSk, GLWEDecompress, GLWEEncryptSk,
    GLWEFill, GLWENoise, LWEDecrypt, LWEEncryptSk, Noise,
    api::{GLWESecretPreparedFactory, GLWESecretSampling, LWESecretSampling},
    dist::Distribution,
    layouts::{
        Base2K, Degree, Dnum, GGLWE, GGLWEAlloc, GGLWEInfos, GGLWELayout, GGSW, GGSWAlloc, GGSWInfos, GGSWLayout, GLWE,
        GLWEAlloc, GLWECompressedAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWESecret,
        GLWESecretAlloc, LWE, LWEAlloc, LWEInfos, LWELayout, LWEPlaintext, LWEPlaintextAlloc, LWESecret, LWESecretAlloc, Rank,
        TorusPrecision, prepared::GLWESecretPrepared,
    },
    test_suite::{
        noise::{TestBackend, glwe_noise_checked},
        poisoned_scratch,
        refusal::glwe_state,
    },
};

/// Seed of the error source every case hands its encryption: a rounding must leave it unread.
const SEED_XE: [u8; 32] = [3u8; 32];

/// Asserts `source`, built from [`SEED_XE`] and handed to an encryption under a rounding, was not read.
fn assert_unread(mut source: Source) {
    assert!(
        source.next_u128() == Source::new(SEED_XE).next_u128(),
        "a rounding read the error source"
    );
}

/// Asserts column 0 of `a`, a body, canonical at radix `base2k` and precision `k`.
fn assert_body_canonical<Rg: Ring>(a: &VecZnx<impl HostDataRef, i64, Rg>, base2k: usize, k: usize) {
    let live: usize = k.div_ceil(base2k);
    let half: i64 = 1i64 << (base2k - 1);
    let pad_mask: i64 = (1i64 << (live * base2k - k)) - 1;
    for limb in 0..a.size() {
        let digits: &[i64] = a.at(0, limb);
        if limb < live {
            assert!(
                digits.iter().all(|digit| (-half..half).contains(digit)),
                "body digit outside the radix"
            );
        } else {
            assert!(
                digits.iter().all(|&digit| digit == 0),
                "body limb past the rounding precision"
            );
        }
        if limb + 1 == live {
            assert!(
                digits.iter().all(|&digit| digit & pad_mask == 0),
                "body bits below the rounding precision"
            );
        }
    }
}

/// `(4^bits + 2) / 12`: the second moment of what rounding a uniform integer to a multiple of `2^bits` drops, the
/// even multiple of two at the same distance.
fn rounding_variance(bits: usize) -> f64 {
    (2.0 * bits as f64).exp2() / 12.0 + 1.0 / 6.0
}

/// Asserts `stats`, the error of an encryption at precision `k` under a rounding of `bits` bits, within the hard
/// bound `2^(bits - 1 - k)`, and its deviation within a factor `sqrt(2)` of the uniform residue's.
fn assert_rounding_error(stats: &Stats, k: usize, bits: usize) {
    let bound: f64 = (bits as f64 - 1.0 - k as f64).exp2();
    assert!(stats.max() <= bound, "error {} above the rounding bound {bound}", stats.max());
    let model: f64 = rounding_variance(bits).sqrt().log2() - k as f64;
    let have: f64 = stats.std().log2();
    assert!(
        (have - model).abs() <= 0.5,
        "error deviation 2^{have} against the model 2^{model}"
    );
}

/// Asserts the noise estimate of `value`, encrypted under `secret` and a rounding of `bits` bits: the body term is
/// `variance` and the `rank` mask terms are zero.
fn assert_rounding_estimate(value: &impl LWEInfos, secret: Distribution, bits: usize, rank: usize, variance: f64) {
    let noise: ComponentNoise = value.noise().expect("encryption must record its provenance");
    assert_eq!(
        noise,
        ComponentNoise::from_secret_noise_at(secret, Noise::Rounding { bits }, value.k(), rank)
    );
    assert_eq!(noise.rank(), rank);
    assert_eq!(noise.precision(), value.k());
    assert!((noise.body().variance() - variance).abs() <= variance * 1e-12);
    assert!(noise.masks().iter().all(|component| component.variance() == 0.0));
}

/// Under [`Noise::Rounding`], the secret-key encryptions of a GLWE, of a message, of zero, over caller-set masks
/// and compressed, give the body rounded at `k - bits`: canonical there, a phase within `2^(bits - 1)` units of
/// `2^-k` of the message, the masks a drawn error leaves, the estimate of the model, and an unread error source.
/// Under the zero secret the estimate is the square of the bound.
pub fn test_glwe_encrypt_sk_rounding<BE: TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GLWEEncryptSk<BE, Rg>
        + GLWECompressedEncryptSk<BE, Rg>
        + GLWEDecompress<BE, Rg>
        + GLWEFill<BE, Rg>
        + GLWENoise<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + VecZnxFillUniformSource<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let n: usize = module.n();
    let base2k: usize = params.base2k;
    let k: usize = 4 * base2k + 1;
    let seed_xa: PublicSeed = [4u8; 32].into();
    for rank in 1_usize..3 {
        let infos = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };
        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&infos);
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut Source::new([1u8; 32]));
        let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
        module.glwe_secret_prepare(&mut sk_prepared, &sk);
        let mut sk_zero: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&infos);
        module.glwe_secret_fill_zero(&mut sk_zero);
        let mut sk_zero_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
        module.glwe_secret_prepare(&mut sk_zero_prepared, &sk_zero);

        let zero: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&infos);
        let encrypt_bytes: usize = module.glwe_encrypt_sk_tmp_bytes(&infos);
        let compressed_bytes: usize = module.glwe_compressed_encrypt_sk_tmp_bytes(&infos);
        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.glwe_noise_tmp_bytes(&infos));

        // A message on a coarser grid than the four narrowest roundings, and one at the ciphertext's precision.
        for k_pt in [2 * base2k + 1, k] {
            let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> =
                module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
                    n: n.into(),
                    base2k: base2k.into(),
                    k: k_pt.into(),
                });
            module.vec_znx_fill_uniform_source(
                base2k,
                k_pt,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut pt.data),
                0,
                &mut Source::new([2u8; 32]),
            );

            // Widths below, at and above a limb, past two limbs, and the widest: one bit of the body is kept.
            for bits in [1, base2k - 1, base2k, base2k + 1, 2 * base2k + 3, k - 1] {
                let noise = Noise::Rounding { bits };
                let variance: f64 = rounding_variance(bits);
                let check = |ct: &GLWE<BE::OwnedBuf, BE::ZnxWord, Rg>, pt: &GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg>| {
                    assert!(ct.is_canonical());
                    assert_body_canonical(ct.data(), base2k, k - bits);
                    assert_rounding_estimate(ct, sk.dist, bits, rank, variance);
                    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.glwe_noise_tmp_bytes(&infos));
                    assert_rounding_error(
                        &glwe_noise_checked(module, ct, pt, &sk_prepared, &mut scratch.borrow()),
                        k,
                        bits,
                    );
                };

                // glwe_encrypt_sk: the masks are those a drawn error leaves.
                let mut ct: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
                let mut source_xe = Source::new(SEED_XE);
                module.glwe_encrypt_sk(
                    &mut ct,
                    &pt,
                    &sk_prepared,
                    noise,
                    &mut source_xe,
                    &mut Source::new(*seed_xa.as_bytes()),
                    &mut poisoned_scratch::<BE>(encrypt_bytes).borrow(),
                );
                assert_unread(source_xe);
                check(&ct, &pt);
                let mut drawn: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
                module.glwe_encrypt_sk(
                    &mut drawn,
                    &pt,
                    &sk_prepared,
                    Noise::ENCRYPTION,
                    &mut Source::new(SEED_XE),
                    &mut Source::new(*seed_xa.as_bytes()),
                    &mut poisoned_scratch::<BE>(encrypt_bytes).borrow(),
                );
                for col in 1..rank + 1 {
                    for limb in 0..ct.size() {
                        assert_eq!(
                            ct.data().at(col, limb),
                            drawn.data().at(col, limb),
                            "mask col={col} limb={limb}"
                        );
                    }
                }
                crate::test_suite::assert_wipes_scratch::<BE>(encrypt_bytes, |scratch| {
                    module.glwe_encrypt_sk(
                        &mut drawn,
                        &pt,
                        &sk_prepared,
                        noise,
                        &mut Source::new(SEED_XE),
                        &mut Source::new(*seed_xa.as_bytes()),
                        scratch,
                    );
                });
                assert!(
                    glwe_state::<BE, Rg>(&drawn) == glwe_state::<BE, Rg>(&ct),
                    "glwe_encrypt_sk is not a function of its masks"
                );

                // glwe_encrypt_sk_with_mask over the same masks.
                let mut have: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
                module.glwe_fill_mask_from_seed(&mut have, seed_xa);
                let mut source_xe = Source::new(SEED_XE);
                module.glwe_encrypt_sk_with_mask(
                    &mut have,
                    &pt,
                    &sk_prepared,
                    noise,
                    &mut source_xe,
                    &mut poisoned_scratch::<BE>(encrypt_bytes).borrow(),
                );
                assert_unread(source_xe);
                assert!(
                    glwe_state::<BE, Rg>(&have) == glwe_state::<BE, Rg>(&ct),
                    "glwe_encrypt_sk_with_mask"
                );

                // glwe_compressed_encrypt_sk: the body of the same masks.
                let mut compressed = module.glwe_compressed_alloc_from_infos::<_, Rg>(&infos);
                let mut source_xe = Source::new(SEED_XE);
                module.glwe_compressed_encrypt_sk(
                    &mut compressed,
                    &pt,
                    &sk_prepared,
                    noise,
                    seed_xa,
                    &mut source_xe,
                    &mut poisoned_scratch::<BE>(compressed_bytes).borrow(),
                );
                assert_unread(source_xe);
                assert_rounding_estimate(&compressed, sk.dist, bits, rank, variance);
                let mut have: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
                module.glwe_decompress(&mut have, &compressed);
                for col in 0..rank + 1 {
                    for limb in 0..ct.size() {
                        assert_eq!(
                            have.data().at(col, limb),
                            ct.data().at(col, limb),
                            "compressed col={col} limb={limb}"
                        );
                    }
                }

                // glwe_encrypt_zero_sk and glwe_compressed_encrypt_zero_sk.
                let mut ct: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
                let mut source_xe = Source::new(SEED_XE);
                module.glwe_encrypt_zero_sk(
                    &mut ct,
                    &sk_prepared,
                    noise,
                    &mut source_xe,
                    &mut Source::new(*seed_xa.as_bytes()),
                    &mut poisoned_scratch::<BE>(encrypt_bytes).borrow(),
                );
                assert_unread(source_xe);
                check(&ct, &zero);
                let mut source_xe = Source::new(SEED_XE);
                module.glwe_compressed_encrypt_zero_sk(
                    &mut compressed,
                    &sk_prepared,
                    noise,
                    seed_xa,
                    &mut source_xe,
                    &mut poisoned_scratch::<BE>(compressed_bytes).borrow(),
                );
                assert_unread(source_xe);
                assert_rounding_estimate(&compressed, sk.dist, bits, rank, variance);
                module.glwe_decompress(&mut have, &compressed);
                for col in 0..rank + 1 {
                    for limb in 0..ct.size() {
                        assert_eq!(
                            have.data().at(col, limb),
                            ct.data().at(col, limb),
                            "compressed zero col={col} limb={limb}"
                        );
                    }
                }

                // The zero secret: the body is the message rounded, an error only bounded.
                let mut ct: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
                module.glwe_encrypt_sk(
                    &mut ct,
                    &pt,
                    &sk_zero_prepared,
                    noise,
                    &mut Source::new(SEED_XE),
                    &mut Source::new(*seed_xa.as_bytes()),
                    &mut poisoned_scratch::<BE>(encrypt_bytes).borrow(),
                );
                assert_body_canonical(ct.data(), base2k, k - bits);
                assert_rounding_estimate(&ct, Distribution::ZERO, bits, rank, (2.0 * bits as f64 - 2.0).exp2());
                let stats: Stats = glwe_noise_checked(module, &ct, &pt, &sk_zero_prepared, &mut scratch.borrow());
                assert!(stats.max() <= (bits as f64 - 1.0 - k as f64).exp2());
            }
        }
    }
}

/// Under [`Noise::Rounding`], every row of a GGLWE and of a GGSW is a GLWE whose body is rounded at `k - bits`:
/// canonical there, a phase within `2^(bits - 1)` units of `2^-k` of the row's message, the estimate of the model,
/// and an unread error source.
pub fn test_gadget_encrypt_sk_rounding<BE: TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GGLWEEncryptSk<BE, Rg>
        + GGSWEncryptSk<BE, Rg>
        + GGLWENoise<BE, Rg>
        + GGSWNoise<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + ScalarZnxFillDistribution<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let n: usize = module.n();
    let base2k: usize = params.base2k;
    for rank in 1_usize..3 {
        let gglwe_infos = GGLWELayout {
            n: Degree(n as u32),
            base2k: Base2K(base2k as u32),
            dnum: Dnum(2),
            k_digit: TorusPrecision(base2k as u32),
            k_aux: TorusPrecision((2 * base2k + 1) as u32),
            k_offset: TorusPrecision(0),
            rank_in: Rank(rank as u32),
            rank_out: Rank(rank as u32),
            stride: 1,
        };
        let ggsw_infos = GGSWLayout {
            n: gglwe_infos.n,
            base2k: gglwe_infos.base2k,
            dnum: gglwe_infos.dnum,
            k_digit: gglwe_infos.k_digit,
            k_aux: gglwe_infos.k_aux,
            rank: gglwe_infos.rank_out,
        };
        let k: usize = gglwe_infos.k().as_usize();
        assert_eq!(ggsw_infos.k().as_usize(), k);

        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc(Rank(rank as u32));
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut Source::new([1u8; 32]));
        let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
        module.glwe_secret_prepare(&mut sk_prepared, &sk);
        let mut pt: ScalarZnx<BE::OwnedBuf, BE::ZnxWord, Rg> = module.scalar_znx_alloc(n, rank);
        for col in 0..rank {
            module.scalar_znx_fill_distribution(
                &mut scalar_znx_backend_mut::<BE, Rg>(&mut pt),
                col,
                Distribution::TernaryFixed(n),
                &Source::new([2u8; 32]).new_private_seed(),
            );
        }
        let mut gglwe_scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.gglwe_noise_tmp_bytes(&gglwe_infos));
        let mut ggsw_scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.ggsw_noise_tmp_bytes(&ggsw_infos));

        // Widths below, at and above a limb, past the lowest row, whose message the rounding then takes too, and the
        // widest: one bit of each body is kept.
        for bits in [1, base2k, base2k + 2, 2 * base2k + 3, k - 1] {
            let noise = Noise::Rounding { bits };
            let variance: f64 = rounding_variance(bits);

            let mut key: GGLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.gglwe_alloc_from_infos(&gglwe_infos);
            let mut source_xe = Source::new(SEED_XE);
            module.gglwe_encrypt_sk(
                &mut key,
                &pt,
                &sk_prepared,
                noise,
                &mut source_xe,
                &mut Source::new([4u8; 32]),
                &mut poisoned_scratch::<BE>(module.gglwe_encrypt_sk_tmp_bytes(&gglwe_infos)).borrow(),
            );
            assert_unread(source_xe);
            assert_rounding_estimate(&key, sk.dist, bits, rank, variance);
            for row in 0..key.dnum().as_usize() {
                for col in 0..rank {
                    assert_body_canonical(key.at(row, col).data(), base2k, k - bits);
                    assert_rounding_error(
                        &key.noise_stats(module, row, col, &pt.to_ref(), &sk_prepared, &mut gglwe_scratch.borrow()),
                        k,
                        bits,
                    );
                }
            }

            let mut ggsw: GGSW<BE::OwnedBuf, BE::ZnxWord, Rg> = module.ggsw_alloc_from_infos(&ggsw_infos);
            let mut pt_ggsw: ScalarZnx<BE::OwnedBuf, BE::ZnxWord, Rg> = module.scalar_znx_alloc(n, 1);
            module.scalar_znx_fill_distribution(
                &mut scalar_znx_backend_mut::<BE, Rg>(&mut pt_ggsw),
                0,
                Distribution::TernaryFixed(n),
                &Source::new([5u8; 32]).new_private_seed(),
            );
            let mut source_xe = Source::new(SEED_XE);
            module.ggsw_encrypt_sk(
                &mut ggsw,
                &pt_ggsw,
                &sk_prepared,
                noise,
                &mut source_xe,
                &mut Source::new([4u8; 32]),
                &mut poisoned_scratch::<BE>(module.ggsw_encrypt_sk_tmp_bytes(&ggsw_infos)).borrow(),
            );
            assert_unread(source_xe);
            assert_rounding_estimate(&ggsw, sk.dist, bits, rank, variance);
            for row in 0..ggsw.dnum().as_usize() {
                for col in 0..rank + 1 {
                    assert_body_canonical(ggsw.at(row, col).data(), base2k, k - bits);
                    assert_rounding_error(
                        &ggsw.noise_stats(module, row, col, &pt_ggsw.to_ref(), &sk_prepared, &mut ggsw_scratch.borrow()),
                        k,
                        bits,
                    );
                }
            }
        }
    }
}

/// Under [`Noise::Rounding`], `lwe_encrypt_sk` gives the body rounded at `k - bits`: canonical there, a phase
/// within `2^(bits - 1)` units of `2^-k` of the message, the estimate of the model, and an unread error source.
pub fn test_lwe_encrypt_sk_rounding<BE: TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: LWEEncryptSk<BE, Rg>
        + LWEDecrypt<BE, Rg>
        + VecZnxFillUniformSource<BE, Rg>
        + VecZnxSubAssign<BE, Rg>
        + VecZnxNormalizeAssign<BE, Rg>
        + VecZnxNormalizeTmpBytes,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let n: usize = module.n();
    let base2k: usize = params.base2k;
    let k: usize = 4 * base2k + 1;
    let infos = LWELayout {
        n: n.into(),
        base2k: base2k.into(),
        k: k.into(),
    };
    let mut sk: LWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.lwe_secret_alloc(n.into());
    module.lwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut Source::new([1u8; 32]));
    let mut scratch: ScratchOwned<BE> =
        ScratchOwned::alloc(module.lwe_decrypt_tmp_bytes(&infos) | module.vec_znx_normalize_tmp_bytes());
    let mut source_xa = Source::new([4u8; 32]);
    let mut source_pt = Source::new([2u8; 32]);

    for bits in [1, base2k - 1, base2k, base2k + 1, 2 * base2k + 3, k - 1] {
        let noise = Noise::Rounding { bits };
        let bound: f64 = (bits as f64 - 1.0 - k as f64).exp2();
        let mut largest: f64 = 0.0;
        // One error a ciphertext: enough of them to see the bound approached.
        for _ in 0..64 {
            let mut pt: LWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.lwe_plaintext_alloc(base2k.into(), k.into());
            module.vec_znx_fill_uniform_source(base2k, k, &mut vec_znx_backend_mut::<BE, Rg>(&mut pt.data), 0, &mut source_pt);
            let mut ct: LWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.lwe_alloc_from_infos(&infos);
            let mut source_xe = Source::new(SEED_XE);
            module.lwe_encrypt_sk(
                &mut ct,
                &pt,
                &sk,
                noise,
                &mut source_xe,
                &mut source_xa,
                &mut poisoned_scratch::<BE>(module.lwe_encrypt_sk_tmp_bytes(&infos)).borrow(),
            );
            assert_unread(source_xe);
            assert_body_canonical(&ct.body, base2k, k - bits);
            assert_rounding_estimate(&ct, sk.dist, bits, n, rounding_variance(bits));

            let mut have: LWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.lwe_plaintext_alloc(base2k.into(), k.into());
            module.lwe_decrypt(&ct, &mut have, &sk, &mut scratch.borrow());
            module.vec_znx_sub_assign(
                &mut vec_znx_backend_mut::<BE, Rg>(&mut have.data),
                0,
                &vec_znx_backend_ref::<BE, Rg>(&pt.data),
                0,
            );
            module.vec_znx_normalize_assign(
                base2k,
                k,
                0,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut have.data),
                0,
                &mut scratch.borrow(),
            );
            let error: f64 = have.data.stats(base2k, 0).max();
            assert!(error <= bound, "error {error} above the rounding bound {bound}");
            largest = largest.max(error);
        }
        assert!(largest > bound / 2.0, "errors {largest} far below the rounding bound {bound}");
    }
}
