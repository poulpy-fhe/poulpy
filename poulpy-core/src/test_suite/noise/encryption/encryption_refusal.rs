use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{DataView, Module, Ring, ScalarZnx, ScratchOwned, Standard},
    source::Source,
    test_suite::TestParams,
};

use crate::{
    GGLWECompressedEncryptSk, GGLWEEncryptSk, GGSWCompressedEncryptSk, GGSWEncryptPk, GGSWEncryptSk,
    GLWEAutomorphismKeyCompressedEncryptSk, GLWEAutomorphismKeyEncryptSk, GLWECompressedEncryptSk, GLWEEncryptPk,
    GLWEEncryptPkSmudged, GLWEEncryptSk, GLWEPublicKeyCompressedGenerate, GLWEPublicKeyGenerate,
    GLWESwitchingKeyCompressedEncryptSk, GLWESwitchingKeyEncryptSk, GLWETensorKeyCompressedEncryptSk, GLWETensorKeyEncryptSk,
    GLWEToLWEKeyEncryptSk, GetDistributionMut, LWEEncryptSk, LWESwitchingKeyEncryptSk, LWEToGLWEKeyEncryptSk, Noise,
    api::{GLWEPublicKeyPreparedFactory, GLWESecretPreparedFactory},
    dist::Distribution,
    layouts::{
        Base2K, Degree, Dnum, GGLWEAlloc, GGLWECompressedAlloc, GGLWELayout, GGSWAlloc, GGSWCompressedAlloc, GGSWLayout,
        GLWEAlloc, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyCompressedAlloc, GLWECompressedAlloc, GLWELayout,
        GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWEPublicKey, GLWEPublicKeyAlloc, GLWEPublicKeyCompressedAlloc, GLWESecret,
        GLWESecretAlloc, GLWESecretLayout, GLWESwitchingKeyAlloc, GLWESwitchingKeyCompressedAlloc, GLWETensorKeyAlloc, LWEAlloc,
        LWEInfos, LWEPlaintextAlloc, LWESecret, LWESecretAlloc, Rank, TorusPrecision,
        prepared::{GLWEPublicKeyPrepared, GLWESecretPrepared},
    },
    test_suite::refusal::{assert_refused_untouched, glwe_state, refused_noises},
};

const RANK: &str = "the ciphertext rank differs from the secret's rank";
const DEGREES: &str = "operand degrees differ";
const PT_COLS: &str = "the plaintext's column count differs from the key's input rank";
const RANK_OUT: &str = "the secret's rank differs from the key's output rank";
const PK_RANK: &str = "the ciphertext rank differs from the public key's rank";
const LAW: Distribution = Distribution::TernaryProb(0.5);

type Secret<BE, Rg> =
    GLWESecret<<BE as poulpy_hal::layouts::Backend>::OwnedBuf, <BE as poulpy_hal::layouts::Backend>::ZnxWord, Rg>;
type Prepared<BE, Rg> = GLWESecretPrepared<<BE as poulpy_hal::layouts::Backend>::OwnedBuf, BE, Rg>;
type LWESk<BE> = LWESecret<<BE as poulpy_hal::layouts::Backend>::OwnedBuf, <BE as poulpy_hal::layouts::Backend>::ZnxWord>;
type Scalar<BE, Rg> =
    ScalarZnx<<BE as poulpy_hal::layouts::Backend>::OwnedBuf, <BE as poulpy_hal::layouts::Backend>::ZnxWord, Rg>;

fn glwe_layout(n: usize, base2k: Base2K, k: u32, rank: u32) -> GLWELayout {
    GLWELayout {
        n: Degree(n as u32),
        base2k,
        k: TorusPrecision(k * base2k.as_u32()),
        rank: Rank(rank),
    }
}

fn gglwe_layout(n: usize, base2k: Base2K, rank_in: u32, rank_out: u32) -> GGLWELayout {
    GGLWELayout {
        n: Degree(n as u32),
        base2k,
        dnum: Dnum(2),
        k_digit: TorusPrecision::from(base2k),
        k_aux: TorusPrecision::from(base2k),
        k_offset: TorusPrecision(0),
        rank_in: Rank(rank_in),
        rank_out: Rank(rank_out),
        stride: 1,
    }
}

fn ggsw_layout(n: usize, base2k: Base2K, rank: u32) -> GGSWLayout {
    GGSWLayout {
        n: Degree(n as u32),
        base2k,
        dnum: Dnum(2),
        k_digit: TorusPrecision::from(base2k),
        k_aux: TorusPrecision::from(base2k),
        rank: Rank(rank),
    }
}

/// Every operand refusal, noise refusal and scratch shortfall of the LWE, GLWE, GGLWE and GGSW secret-key
/// encryptions, plain and compressed, and of public-key generation, leaves the destination, the sources and their
/// full poisoned query untouched: no mask, plaintext or secret product reaches the scratch of a refused call.
pub fn test_encryption_refuses_before_scratch<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    Module<BE>: LWEEncryptSk<BE, Rg>
        + GLWEEncryptSk<BE, Rg>
        + GLWECompressedEncryptSk<BE, Rg>
        + GGLWEEncryptSk<BE, Rg>
        + GGLWECompressedEncryptSk<BE, Rg>
        + GGSWEncryptSk<BE, Rg>
        + GGSWCompressedEncryptSk<BE, Rg>
        + GLWEPublicKeyGenerate<BE, Rg>
        + GLWEPublicKeyCompressedGenerate<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>,
{
    let n: usize = module.n();
    let base2k: Base2K = params.base2k.into();
    let half: Option<usize> = (n / 2 >= BE::MIN_DEGREE).then_some(n / 2);
    let sk = |n: usize, rank: u32| -> Prepared<BE, Rg> {
        let mut sk = module.glwe_secret_prepared_alloc_from_infos(&GLWESecretLayout {
            n: Degree(n as u32),
            rank: Rank(rank),
        });
        *sk.dist_mut() = LAW;
        sk
    };
    let pt = |n: usize| {
        module.glwe_plaintext_alloc_from_infos::<_, Rg>(&GLWEPlaintextLayout {
            n: Degree(n as u32),
            base2k,
            k: TorusPrecision(2 * base2k.as_u32()),
        })
    };
    let scalar = |n: usize, cols: usize| -> Scalar<BE, Rg> { module.scalar_znx_alloc(n, cols) };

    // lwe_encrypt_sk
    let lwe_k = TorusPrecision(2 * base2k.as_u32());
    let mut lwe = module.lwe_alloc::<Rg>(Degree(n as u32), base2k, lwe_k);
    let lwe_pt = module.lwe_plaintext_alloc::<Rg>(base2k, lwe_k);
    let lwe_sk = |n: usize| -> LWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> {
        let mut sk = module.lwe_secret_alloc(Degree(n as u32));
        *sk.dist_mut() = LAW;
        sk
    };
    let bytes: usize = module.lwe_encrypt_sk_tmp_bytes(&lwe);
    for (bytes, message, sk_n) in [
        (bytes, "the ciphertext dimension differs from the secret's dimension", n / 2),
        (bytes - 1, "scratch.available() < LWEEncryptSk::lwe_encrypt_sk_tmp_bytes", n),
    ] {
        assert_refused_untouched(
            message,
            bytes,
            &mut lwe,
            |r| r.clone(),
            |r, xe, xa, s| module.lwe_encrypt_sk(r, &lwe_pt, &lwe_sk(sk_n), Noise::ENCRYPTION, xe, xa, s),
        );
    }
    for (noise, message) in refused_noises(lwe_k.as_usize()) {
        assert_refused_untouched(
            message,
            bytes,
            &mut lwe,
            |r| r.clone(),
            |r, xe, xa, s| module.lwe_encrypt_sk(r, &lwe_pt, &lwe_sk(n), noise, xe, xa, s),
        );
    }

    // glwe_encrypt_sk, glwe_encrypt_zero_sk and glwe_encrypt_sk_with_mask; the degrees of the first two are pinned by
    // test_glwe_encrypt_degree_mismatch.
    let mut ct = module.glwe_alloc_from_infos::<_, Rg>(&glwe_layout(n, base2k, 2, 1));
    let bytes: usize = module.glwe_encrypt_sk_tmp_bytes(&ct);
    let short = "scratch.available() < GLWE::encrypt_sk_tmp_bytes";
    for (bytes, message, rank) in [(bytes, RANK, 2), (bytes - 1, short, 1)] {
        assert_refused_untouched(message, bytes, &mut ct, glwe_state::<BE, Rg>, |r, xe, xa, s| {
            module.glwe_encrypt_sk(r, &pt(n), &sk(n, rank), Noise::ENCRYPTION, xe, xa, s)
        });
        assert_refused_untouched(message, bytes, &mut ct, glwe_state::<BE, Rg>, |r, xe, xa, s| {
            module.glwe_encrypt_zero_sk(r, &sk(n, rank), Noise::ENCRYPTION, xe, xa, s)
        });
        assert_refused_untouched(message, bytes, &mut ct, glwe_state::<BE, Rg>, |r, xe, _, s| {
            module.glwe_encrypt_sk_with_mask(r, &pt(n), &sk(n, rank), Noise::ENCRYPTION, xe, s)
        });
    }
    for (noise, message) in refused_noises(ct.k().as_usize()) {
        assert_refused_untouched(message, bytes, &mut ct, glwe_state::<BE, Rg>, |r, xe, xa, s| {
            module.glwe_encrypt_sk(r, &pt(n), &sk(n, 1), noise, xe, xa, s)
        });
        assert_refused_untouched(message, bytes, &mut ct, glwe_state::<BE, Rg>, |r, xe, xa, s| {
            module.glwe_encrypt_zero_sk(r, &sk(n, 1), noise, xe, xa, s)
        });
        assert_refused_untouched(message, bytes, &mut ct, glwe_state::<BE, Rg>, |r, xe, _, s| {
            module.glwe_encrypt_sk_with_mask(r, &pt(n), &sk(n, 1), noise, xe, s)
        });
    }
    if let Some(half) = half {
        for (pt_n, sk_n) in [(half, n), (n, half)] {
            assert_refused_untouched(DEGREES, bytes, &mut ct, glwe_state::<BE, Rg>, |r, xe, _, s| {
                module.glwe_encrypt_sk_with_mask(r, &pt(pt_n), &sk(sk_n, 1), Noise::ENCRYPTION, xe, s)
            });
        }
    }

    // glwe_compressed_encrypt_sk and glwe_compressed_encrypt_zero_sk
    let layout = glwe_layout(n, base2k, 2, 1);
    let mut ct = module.glwe_compressed_alloc_from_infos::<_, Rg>(&layout);
    let bytes: usize = module.glwe_compressed_encrypt_sk_tmp_bytes(&layout);
    let short = "scratch.available() < GLWECompressedEncryptSk::glwe_compressed_encrypt_sk_tmp_bytes";
    for (bytes, message, rank) in [(bytes, RANK, 2), (bytes - 1, short, 1)] {
        assert_refused_untouched(
            message,
            bytes,
            &mut ct,
            |r| r.clone(),
            |r, xe, _, s| module.glwe_compressed_encrypt_sk(r, &pt(n), &sk(n, rank), Noise::ENCRYPTION, [1u8; 32].into(), xe, s),
        );
        assert_refused_untouched(
            message,
            bytes,
            &mut ct,
            |r| r.clone(),
            |r, xe, _, s| module.glwe_compressed_encrypt_zero_sk(r, &sk(n, rank), Noise::ENCRYPTION, [1u8; 32].into(), xe, s),
        );
    }
    for (noise, message) in refused_noises(layout.k.as_usize()) {
        assert_refused_untouched(
            message,
            bytes,
            &mut ct,
            |r| r.clone(),
            |r, xe, _, s| module.glwe_compressed_encrypt_sk(r, &pt(n), &sk(n, 1), noise, [1u8; 32].into(), xe, s),
        );
        assert_refused_untouched(
            message,
            bytes,
            &mut ct,
            |r| r.clone(),
            |r, xe, _, s| module.glwe_compressed_encrypt_zero_sk(r, &sk(n, 1), noise, [1u8; 32].into(), xe, s),
        );
    }
    if let Some(half) = half {
        for (pt_n, sk_n) in [(half, n), (n, half)] {
            assert_refused_untouched(
                DEGREES,
                bytes,
                &mut ct,
                |r| r.clone(),
                |r, xe, _, s| {
                    module.glwe_compressed_encrypt_sk(r, &pt(pt_n), &sk(sk_n, 1), Noise::ENCRYPTION, [1u8; 32].into(), xe, s)
                },
            );
        }
        assert_refused_untouched(
            DEGREES,
            bytes,
            &mut ct,
            |r| r.clone(),
            |r, xe, _, s| module.glwe_compressed_encrypt_zero_sk(r, &sk(half, 1), Noise::ENCRYPTION, [1u8; 32].into(), xe, s),
        );
    }

    // gglwe_encrypt_sk and gglwe_compressed_encrypt_sk
    let layout = gglwe_layout(n, base2k, 1, 1);
    let mut key = module.gglwe_alloc_from_infos::<_, Rg>(&layout);
    let mut key_compressed = module.gglwe_compressed_alloc_from_infos::<_, Rg>(&layout);
    let bytes: usize = module.gglwe_encrypt_sk_tmp_bytes(&layout);
    let bytes_compressed: usize = module.gglwe_compressed_encrypt_sk_tmp_bytes(&layout);
    let mut cases = vec![
        (bytes, bytes_compressed, PT_COLS, n, 2, 1),
        (bytes, bytes_compressed, RANK_OUT, n, 1, 2),
        (
            bytes - 1,
            bytes_compressed - 1,
            "scratch.available() < GGLWEEncryptSk::gglwe_encrypt_sk_tmp_bytes",
            n,
            1,
            1,
        ),
    ];
    if let Some(half) = half {
        cases.push((bytes, bytes_compressed, DEGREES, half, 1, 1));
    }
    for (bytes, bytes_compressed, message, pt_n, pt_cols, rank) in cases {
        assert_refused_untouched(
            message,
            bytes,
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| module.gglwe_encrypt_sk(r, &scalar(pt_n, pt_cols), &sk(n, rank), Noise::ENCRYPTION, xe, xa, s),
        );
        let message = message.replace("GGLWEEncryptSk::gglwe", "GGLWECompressedEncryptSk::gglwe_compressed");
        assert_refused_untouched(
            &message,
            bytes_compressed,
            &mut key_compressed,
            |r| r.clone(),
            |r, xe, _, s| {
                module.gglwe_compressed_encrypt_sk(
                    r,
                    &scalar(pt_n, pt_cols),
                    &sk(n, rank),
                    Noise::ENCRYPTION,
                    [1u8; 32].into(),
                    xe,
                    s,
                )
            },
        );
    }
    if let Some(half) = half {
        assert_refused_untouched(
            DEGREES,
            bytes,
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| module.gglwe_encrypt_sk(r, &scalar(n, 1), &sk(half, 1), Noise::ENCRYPTION, xe, xa, s),
        );
        assert_refused_untouched(
            DEGREES,
            bytes_compressed,
            &mut key_compressed,
            |r| r.clone(),
            |r, xe, _, s| {
                module.gglwe_compressed_encrypt_sk(r, &scalar(n, 1), &sk(half, 1), Noise::ENCRYPTION, [1u8; 32].into(), xe, s)
            },
        );
    }

    for (noise, message) in refused_noises(key.k().as_usize()) {
        assert_refused_untouched(
            message,
            bytes,
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| module.gglwe_encrypt_sk(r, &scalar(n, 1), &sk(n, 1), noise, xe, xa, s),
        );
        assert_refused_untouched(
            message,
            bytes_compressed,
            &mut key_compressed,
            |r| r.clone(),
            |r, xe, _, s| module.gglwe_compressed_encrypt_sk(r, &scalar(n, 1), &sk(n, 1), noise, [1u8; 32].into(), xe, s),
        );
    }

    // ggsw_encrypt_sk and ggsw_compressed_encrypt_sk
    let layout = ggsw_layout(n, base2k, 1);
    let mut ggsw = module.ggsw_alloc_from_infos::<_, Rg>(&layout);
    let mut ggsw_compressed = module.ggsw_compressed_alloc_from_infos::<_, Rg>(&layout);
    let bytes: usize = module.ggsw_encrypt_sk_tmp_bytes(&layout);
    let bytes_compressed: usize = module.ggsw_compressed_encrypt_sk_tmp_bytes(&layout);
    let mut cases = vec![
        (bytes, bytes_compressed, RANK, n, n, 2),
        (
            bytes - 1,
            bytes_compressed - 1,
            "scratch.available() < GGSWEncryptSk::ggsw_encrypt_sk_tmp_bytes",
            n,
            n,
            1,
        ),
    ];
    if let Some(half) = half {
        cases.push((bytes, bytes_compressed, DEGREES, half, n, 1));
        cases.push((bytes, bytes_compressed, DEGREES, n, half, 1));
    }
    for (bytes, bytes_compressed, message, pt_n, sk_n, rank) in cases {
        assert_refused_untouched(
            message,
            bytes,
            &mut ggsw,
            |r| r.clone(),
            |r, xe, xa, s| module.ggsw_encrypt_sk(r, &scalar(pt_n, 1), &sk(sk_n, rank), Noise::ENCRYPTION, xe, xa, s),
        );
        let message = message.replace("GGSWEncryptSk::ggsw", "GGSWCompressedEncryptSk::ggsw_compressed");
        assert_refused_untouched(
            &message,
            bytes_compressed,
            &mut ggsw_compressed,
            |r| r.clone(),
            |r, xe, _, s| {
                module.ggsw_compressed_encrypt_sk(
                    r,
                    &scalar(pt_n, 1),
                    &sk(sk_n, rank),
                    Noise::ENCRYPTION,
                    [1u8; 32].into(),
                    xe,
                    s,
                )
            },
        );
    }

    for (noise, message) in refused_noises(ggsw.k().as_usize()) {
        assert_refused_untouched(
            message,
            bytes,
            &mut ggsw,
            |r| r.clone(),
            |r, xe, xa, s| module.ggsw_encrypt_sk(r, &scalar(n, 1), &sk(n, 1), noise, xe, xa, s),
        );
        assert_refused_untouched(
            message,
            bytes_compressed,
            &mut ggsw_compressed,
            |r| r.clone(),
            |r, xe, _, s| module.ggsw_compressed_encrypt_sk(r, &scalar(n, 1), &sk(n, 1), noise, [1u8; 32].into(), xe, s),
        );
    }

    // glwe_public_key_generate and glwe_public_key_compressed_generate
    let layout = glwe_layout(n, base2k, 2, 1);
    let mut pk: GLWEPublicKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_public_key_alloc_from_infos(&layout);
    let mut pk_compressed = module.glwe_public_key_compressed_alloc_from_infos::<_, Rg>(&layout);
    let pk_state =
        |pk: &GLWEPublicKey<BE::OwnedBuf, BE::ZnxWord, Rg>| (BE::to_host_bytes(pk.data.data()), pk.noise.clone(), pk.dist);
    let bytes: usize = module.glwe_public_key_generate_tmp_bytes(&layout);
    let bytes_compressed: usize = module.glwe_public_key_compressed_generate_tmp_bytes(&layout);
    let mut cases = vec![
        (
            bytes,
            bytes_compressed,
            "invalid sk: SecretDistribution::NONE",
            n,
            1,
            Distribution::NONE,
        ),
        (
            bytes,
            bytes_compressed,
            "invalid sk: encapsulated secrets cannot back a public key",
            n,
            1,
            Distribution::ENCAPSULATED("refusal"),
        ),
        (bytes, bytes_compressed, RANK, n, 2, LAW),
        (
            bytes - 1,
            bytes_compressed - 1,
            "insufficient scratch for GLWE public key generation",
            n,
            1,
            LAW,
        ),
    ];
    if let Some(half) = half {
        cases.push((bytes, bytes_compressed, DEGREES, half, 1, LAW));
    }
    for (bytes, bytes_compressed, message, sk_n, rank, dist) in cases {
        let secret = || {
            let mut sk = sk(sk_n, rank);
            *sk.dist_mut() = dist;
            sk
        };
        assert_refused_untouched(message, bytes, &mut pk, pk_state, |r, xe, xa, s| {
            module.glwe_public_key_generate(r, &secret(), Noise::ENCRYPTION, xe, xa, s)
        });
        let message = message.replace("insufficient scratch for GLWE", "insufficient scratch for compressed GLWE");
        assert_refused_untouched(
            &message,
            bytes_compressed,
            &mut pk_compressed,
            |r| r.clone(),
            |r, xe, _, s| module.glwe_public_key_compressed_generate(r, &secret(), Noise::ENCRYPTION, [1u8; 32].into(), xe, s),
        );
    }
    for (noise, message) in refused_noises(layout.k.as_usize()) {
        assert_refused_untouched(message, bytes, &mut pk, pk_state, |r, xe, xa, s| {
            module.glwe_public_key_generate(r, &sk(n, 1), noise, xe, xa, s)
        });
        assert_refused_untouched(
            message,
            bytes_compressed,
            &mut pk_compressed,
            |r| r.clone(),
            |r, xe, _, s| module.glwe_public_key_compressed_generate(r, &sk(n, 1), noise, [1u8; 32].into(), xe, s),
        );
    }
}

/// Every operand refusal, noise refusal and scratch shortfall of the switching, automorphism and tensor key
/// encryptions, plain and compressed, leaves the key, the sources and their full poisoned query untouched: no lifted,
/// rotated or tensored secret reaches the scratch of a refused call.
pub fn test_key_encryption_refuses_before_scratch<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    Module<BE>: GLWESwitchingKeyEncryptSk<BE, Rg>
        + GLWESwitchingKeyCompressedEncryptSk<BE, Rg>
        + GLWEAutomorphismKeyEncryptSk<BE, Rg>
        + GLWEAutomorphismKeyCompressedEncryptSk<BE, Rg>
        + GLWETensorKeyEncryptSk<BE, Rg>
        + GLWETensorKeyCompressedEncryptSk<BE, Rg>,
{
    let n: usize = module.n();
    let base2k: Base2K = params.base2k.into();
    let half: Option<usize> = (n / 2 >= BE::MIN_DEGREE).then_some(n / 2);
    let secret = |n: usize, rank: u32| -> Secret<BE, Rg> {
        let mut sk = module.glwe_secret_alloc_from_infos(&GLWESecretLayout {
            n: Degree(n as u32),
            rank: Rank(rank),
        });
        *sk.dist_mut() = LAW;
        sk
    };

    // glwe_switching_key_encrypt_sk and glwe_switching_key_compressed_encrypt_sk
    let short = "scratch.available() < GLWESwitchingKeyEncryptSk::glwe_switching_key_encrypt_sk_tmp_bytes";
    let mut cases = vec![
        (n, PT_COLS, (n, 2), (n, 1)),
        (n, RANK_OUT, (n, 1), (n, 2)),
        (n, short, (n, 1), (n, 1)),
    ];
    if let Some(half) = half {
        cases.push((half, "the input secret's degree exceeds the key's", (n, 1), (half, 1)));
        cases.push((half, "the output secret's degree exceeds the key's", (half, 1), (n, 1)));
    }
    for (key_n, message, (in_n, in_rank), (out_n, out_rank)) in cases {
        let layout = gglwe_layout(key_n, base2k, 1, 1);
        let shortfall = usize::from(message == short);
        let mut key = module.glwe_switching_key_alloc_from_infos::<_, Rg>(&layout);
        let bytes: usize = module.glwe_switching_key_encrypt_sk_tmp_bytes(&layout) - shortfall;
        assert_refused_untouched(
            message,
            bytes,
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| {
                module.glwe_switching_key_encrypt_sk(
                    r,
                    &secret(in_n, in_rank),
                    &secret(out_n, out_rank),
                    Noise::ENCRYPTION,
                    xe,
                    xa,
                    s,
                )
            },
        );
        let mut key = module.glwe_switching_key_compressed_alloc_from_infos::<_, Rg>(&layout);
        let bytes: usize = module.glwe_switching_key_compressed_encrypt_sk_tmp_bytes(&layout) - shortfall;
        let message = message.replace(
            "GLWESwitchingKeyEncryptSk::glwe_switching_key",
            "GLWESwitchingKeyCompressedEncryptSk::glwe_switching_key_compressed",
        );
        assert_refused_untouched(
            &message,
            bytes,
            &mut key,
            |r| r.clone(),
            |r, xe, _, s| {
                module.glwe_switching_key_compressed_encrypt_sk(
                    r,
                    &secret(in_n, in_rank),
                    &secret(out_n, out_rank),
                    Noise::ENCRYPTION,
                    [1u8; 32].into(),
                    xe,
                    s,
                )
            },
        );
    }

    // glwe_automorphism_key_encrypt_sk and glwe_automorphism_key_compressed_encrypt_sk
    let short = "scratch.available() < GLWEAutomorphismKeyEncryptSk::glwe_automorphism_key_encrypt_sk_tmp_bytes";
    let mut cases = vec![
        ("the key's input and output ranks differ", (2, 1), 5, (n, 1)),
        (RANK_OUT, (1, 1), 5, (n, 2)),
        ("cannot invert 0", (1, 1), 0, (n, 1)),
        (short, (1, 1), 5, (n, 1)),
    ];
    if let Some(half) = half {
        cases.push((DEGREES, (1, 1), 5, (half, 1)));
    }
    for (message, (rank_in, rank_out), p, (sk_n, sk_rank)) in cases {
        let layout = gglwe_layout(n, base2k, rank_in, rank_out);
        let shortfall = usize::from(message == short);
        let mut key = module.glwe_automorphism_key_alloc_from_infos::<_, Rg>(&layout);
        // The query refuses unequal ranks itself: the equal-rank key sizes the arena.
        let bytes: usize =
            module.glwe_automorphism_key_encrypt_sk_tmp_bytes(&gglwe_layout(n, base2k, rank_out, rank_out)) - shortfall;
        assert_refused_untouched(
            message,
            bytes,
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| module.glwe_automorphism_key_encrypt_sk(r, p, &secret(sk_n, sk_rank), Noise::ENCRYPTION, xe, xa, s),
        );
        let mut key = module.glwe_automorphism_key_compressed_alloc_from_infos::<_, Rg>(&layout);
        let bytes: usize = module.glwe_automorphism_key_compressed_encrypt_sk_tmp_bytes(&layout) - shortfall;
        let message = message.replace(
            "GLWEAutomorphismKeyEncryptSk::glwe_automorphism_key",
            "GLWEAutomorphismKeyCompressedEncryptSk::glwe_automorphism_key_compressed",
        );
        assert_refused_untouched(
            &message,
            bytes,
            &mut key,
            |r| r.clone(),
            |r, xe, _, s| {
                module.glwe_automorphism_key_compressed_encrypt_sk(
                    r,
                    p,
                    &secret(sk_n, sk_rank),
                    Noise::ENCRYPTION,
                    [1u8; 32].into(),
                    xe,
                    s,
                )
            },
        );
    }

    // glwe_tensor_key_encrypt_sk and glwe_tensor_key_compressed_encrypt_sk
    let short = "insufficient scratch for GLWE tensor key encryption";
    let offset = "glwe_tensor_key_encrypt_sk: keys with a row offset are only taken by glwe_keyswitch and glwe_keyswitch_dft";
    let mut cases = vec![
        (
            "the tensor key's output rank differs from the secret's rank",
            gglwe_layout(n, base2k, 1, 1),
            (n, 2),
        ),
        (PT_COLS, gglwe_layout(n, base2k, 2, 1), (n, 1)),
        (
            offset,
            GGLWELayout {
                k_offset: TorusPrecision(1),
                ..gglwe_layout(n, base2k, 1, 1)
            },
            (n, 1),
        ),
        (short, gglwe_layout(n, base2k, 1, 1), (n, 1)),
    ];
    if let Some(half) = half {
        cases.push((DEGREES, gglwe_layout(n, base2k, 1, 1), (half, 1)));
    }
    for (message, layout, (sk_n, sk_rank)) in cases {
        let shortfall = usize::from(message == short);
        let mut key = module.glwe_tensor_key_alloc_from_infos::<_, Rg>(&layout);
        let bytes: usize = module.glwe_tensor_key_encrypt_sk_tmp_bytes(&layout) - shortfall;
        assert_refused_untouched(
            message,
            bytes,
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| module.glwe_tensor_key_encrypt_sk(r, &secret(sk_n, sk_rank), Noise::ENCRYPTION, xe, xa, s),
        );
        // The compressed tensor key layout derives its input rank and drops the row offset: a GGLWE keeps both.
        let mut key = module.gglwe_compressed_alloc_from_infos::<_, Rg>(&layout);
        let bytes: usize = module.glwe_tensor_key_compressed_encrypt_sk_tmp_bytes(&layout) - shortfall;
        let message = message
            .replace("insufficient scratch for GLWE", "insufficient scratch for compressed GLWE")
            .replace("glwe_tensor_key_encrypt_sk:", "glwe_tensor_key_compressed_encrypt_sk:");
        assert_refused_untouched(
            &message,
            bytes,
            &mut key,
            |r| r.clone(),
            |r, xe, _, s| {
                module.glwe_tensor_key_compressed_encrypt_sk(
                    r,
                    &secret(sk_n, sk_rank),
                    Noise::ENCRYPTION,
                    [1u8; 32].into(),
                    xe,
                    s,
                )
            },
        );
    }

    // An invalid noise, on each of the six.
    let layout = gglwe_layout(n, base2k, 1, 1);
    for (noise, message) in refused_noises(layout.k().as_usize()) {
        let mut key = module.glwe_switching_key_alloc_from_infos::<_, Rg>(&layout);
        assert_refused_untouched(
            message,
            module.glwe_switching_key_encrypt_sk_tmp_bytes(&layout),
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| module.glwe_switching_key_encrypt_sk(r, &secret(n, 1), &secret(n, 1), noise, xe, xa, s),
        );
        let mut key = module.glwe_switching_key_compressed_alloc_from_infos::<_, Rg>(&layout);
        assert_refused_untouched(
            message,
            module.glwe_switching_key_compressed_encrypt_sk_tmp_bytes(&layout),
            &mut key,
            |r| r.clone(),
            |r, xe, _, s| {
                module.glwe_switching_key_compressed_encrypt_sk(r, &secret(n, 1), &secret(n, 1), noise, [1u8; 32].into(), xe, s)
            },
        );
        let mut key = module.glwe_automorphism_key_alloc_from_infos::<_, Rg>(&layout);
        assert_refused_untouched(
            message,
            module.glwe_automorphism_key_encrypt_sk_tmp_bytes(&layout),
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| module.glwe_automorphism_key_encrypt_sk(r, 5, &secret(n, 1), noise, xe, xa, s),
        );
        let mut key = module.glwe_automorphism_key_compressed_alloc_from_infos::<_, Rg>(&layout);
        assert_refused_untouched(
            message,
            module.glwe_automorphism_key_compressed_encrypt_sk_tmp_bytes(&layout),
            &mut key,
            |r| r.clone(),
            |r, xe, _, s| module.glwe_automorphism_key_compressed_encrypt_sk(r, 5, &secret(n, 1), noise, [1u8; 32].into(), xe, s),
        );
        let mut key = module.glwe_tensor_key_alloc_from_infos::<_, Rg>(&layout);
        assert_refused_untouched(
            message,
            module.glwe_tensor_key_encrypt_sk_tmp_bytes(&layout),
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| module.glwe_tensor_key_encrypt_sk(r, &secret(n, 1), noise, xe, xa, s),
        );
        let mut key = module.gglwe_compressed_alloc_from_infos::<_, Rg>(&layout);
        assert_refused_untouched(
            message,
            module.glwe_tensor_key_compressed_encrypt_sk_tmp_bytes(&layout),
            &mut key,
            |r| r.clone(),
            |r, xe, _, s| module.glwe_tensor_key_compressed_encrypt_sk(r, &secret(n, 1), noise, [1u8; 32].into(), xe, s),
        );
    }
}

/// Every refusal and scratch shortfall of the public-key encryptions of a GLWE, a GLWE at a column, a smudged GLWE and
/// a GGSW leaves the destination, the sources and their full poisoned query untouched: no ephemeral or product reaches
/// the scratch of a refused call.
pub fn test_public_key_encryption_refuses_before_scratch<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    Module<BE>:
        GLWEEncryptPk<BE, Rg> + GLWEEncryptPkSmudged<BE, Rg> + GGSWEncryptPk<BE, Rg> + GLWEPublicKeyPreparedFactory<BE, Rg>,
{
    let n: usize = module.n();
    let base2k: Base2K = params.base2k.into();
    let half: Option<usize> = (n / 2 >= BE::MIN_DEGREE).then_some(n / 2);
    let pk_layout = |rank: u32| glwe_layout(n, base2k, 4, rank);
    let pk = |layout: GLWELayout, dist: Distribution, noise: Option<usize>| -> GLWEPublicKeyPrepared<BE::OwnedBuf, BE, Rg> {
        let mut pk = module.glwe_public_key_prepared_alloc_from_infos(&layout);
        *pk.dist_mut() = dist;
        pk.noise = noise.map(|rank| crate::ComponentNoise::from_secret_at(LAW, layout.k, rank));
        pk
    };
    let pt = |n: usize, base2k: Base2K| {
        module.glwe_plaintext_alloc_from_infos::<_, Rg>(&GLWEPlaintextLayout {
            n: Degree(n as u32),
            base2k,
            k: TorusPrecision(2 * base2k.as_u32()),
        })
    };

    // glwe_encrypt_pk and glwe_encrypt_pk_at_col; the radix, an unset or zero-law key and a less precise key are pinned
    // by test_glwe_encrypt_pk_rejects_imprecise_key and test_glwe_encrypt_zero_pk_rejects_*.
    let ct_layout = glwe_layout(n, base2k, 2, 1);
    let mut ct = module.glwe_alloc_from_infos::<_, Rg>(&ct_layout);
    let bytes: usize = module.glwe_encrypt_pk_tmp_bytes(&ct_layout, &pk_layout(1));
    let mut cases = vec![
        (
            module.glwe_encrypt_pk_tmp_bytes(&ct_layout, &pk_layout(2)),
            PK_RANK,
            (n, base2k),
            pk(pk_layout(2), LAW, None),
        ),
        (
            bytes,
            "the plaintext base2k differs from the public key's base2k",
            (n, Base2K(base2k.as_u32() - 1)),
            pk(pk_layout(1), LAW, None),
        ),
        (
            bytes,
            "invalid public key: secret is tagged for encapsulation",
            (n, base2k),
            pk(pk_layout(1), Distribution::ENCAPSULATED("refusal"), None),
        ),
        (
            bytes,
            "invalid public key: ephemeral distribution differs from its secret provenance",
            (n, base2k),
            pk(pk_layout(1), Distribution::BinaryProb(0.5), Some(1)),
        ),
        (
            bytes,
            "invalid public key: noise component count differs from its rank",
            (n, base2k),
            pk(pk_layout(1), LAW, Some(2)),
        ),
        (
            bytes - 1,
            "insufficient scratch for GLWE public-key encryption",
            (n, base2k),
            pk(pk_layout(1), LAW, None),
        ),
    ];
    if let Some(half) = half {
        cases.push((bytes, DEGREES, (half, base2k), pk(pk_layout(1), LAW, None)));
    }
    for (bytes, message, (pt_n, pt_base2k), pk) in &cases {
        assert_refused_untouched(message, *bytes, &mut ct, glwe_state::<BE, Rg>, |r, xu, xe, s| {
            module.glwe_encrypt_pk(r, &pt(*pt_n, *pt_base2k), pk, xu, xe, s)
        });
    }
    assert_refused_untouched(
        "invalid column: exceeds the output rank",
        bytes,
        &mut ct,
        glwe_state::<BE, Rg>,
        |r, xu, xe, s| module.glwe_encrypt_pk_at_col(r, &pt(n, base2k), 2, &pk(pk_layout(1), LAW, None), xu, xe, s),
    );

    // glwe_encrypt_pk_smudged
    let bytes: usize = module.glwe_encrypt_pk_smudged_tmp_bytes(&ct_layout, &pk_layout(1));
    for (bytes, message, flood, pk) in [
        (
            bytes,
            "invalid noise: uniform width outside the precision",
            Noise::Uniform {
                bits: ct_layout.k.as_usize(),
            },
            pk(pk_layout(1), LAW, None),
        ),
        (
            module.glwe_encrypt_pk_smudged_tmp_bytes(&ct_layout, &pk_layout(2)),
            PK_RANK,
            Noise::ENCRYPTION,
            pk(pk_layout(2), LAW, None),
        ),
        (
            bytes - 1,
            "insufficient scratch for smudged GLWE public-key encryption",
            Noise::ENCRYPTION,
            pk(pk_layout(1), LAW, None),
        ),
    ] {
        assert_refused_untouched(message, bytes, &mut ct, glwe_state::<BE, Rg>, |r, xu, xe, s| {
            module.glwe_encrypt_pk_smudged(r, &pt(n, base2k), &pk, flood, xu, xe, &mut Source::new([9u8; 32]), s)
        });
    }

    // ggsw_encrypt_pk
    let ggsw = ggsw_layout(n, base2k, 1);
    let mut res = module.ggsw_alloc_from_infos::<_, Rg>(&ggsw);
    let scalar = |n: usize| -> Scalar<BE, Rg> { module.scalar_znx_alloc(n, 1) };
    let bytes: usize = module.ggsw_encrypt_pk_tmp_bytes(&ggsw, &pk_layout(1));
    let mut cases = vec![
        (
            module.ggsw_encrypt_pk_tmp_bytes(&ggsw, &pk_layout(2)),
            PK_RANK,
            n,
            pk(pk_layout(2), LAW, None),
        ),
        (
            bytes,
            "the ciphertext base2k differs from the public key's base2k",
            n,
            pk(
                GLWELayout {
                    base2k: Base2K(base2k.as_u32() - 1),
                    ..pk_layout(1)
                },
                LAW,
                None,
            ),
        ),
        (
            bytes,
            "invalid public key: less precise than the output",
            n,
            pk(glwe_layout(n, base2k, 2, 1), LAW, None),
        ),
        (
            bytes,
            "invalid public key: SecretDistribution::NONE, ensure it has been correctly intialized through Self::generate",
            n,
            pk(pk_layout(1), Distribution::NONE, None),
        ),
        (
            bytes,
            "invalid public key: secret is tagged for encapsulation",
            n,
            pk(pk_layout(1), Distribution::ENCAPSULATED("refusal"), None),
        ),
        (
            bytes,
            "invalid public key: zero ephemeral distribution",
            n,
            pk(pk_layout(1), Distribution::ZERO, None),
        ),
        (
            bytes,
            "invalid public key: ephemeral distribution differs from its secret provenance",
            n,
            pk(pk_layout(1), Distribution::BinaryProb(0.5), Some(1)),
        ),
        (
            bytes - 1,
            "insufficient scratch for GGSW public-key encryption",
            n,
            pk(pk_layout(1), LAW, None),
        ),
    ];
    if let Some(half) = half {
        cases.push((bytes, DEGREES, half, pk(pk_layout(1), LAW, None)));
    }
    for (bytes, message, pt_n, pk) in &cases {
        assert_refused_untouched(
            message,
            *bytes,
            &mut res,
            |r| r.clone(),
            |r, xu, xe, s| module.ggsw_encrypt_pk(r, &scalar(*pt_n), pk, xu, xe, s),
        );
    }
}

/// Every operand refusal, noise refusal and scratch shortfall of the GLWE-to-LWE, LWE switching and LWE-to-GLWE key
/// encryptions leaves the key, the sources and their full poisoned query untouched: no secret embedded as a GLWE
/// secret reaches the scratch of a refused call.
pub fn test_lwe_key_encryption_refuses_before_scratch<BE: crate::test_suite::noise::TestBackend>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    Module<BE>:
        GLWEToLWEKeyEncryptSk<BE> + LWESwitchingKeyEncryptSk<BE> + LWEToGLWEKeyEncryptSk<BE> + GLWESecretPreparedFactory<BE>,
{
    let n: usize = module.n();
    let base2k: Base2K = params.base2k.into();
    let half: Option<usize> = (n / 2 >= BE::MIN_DEGREE).then_some(n / 2);
    let lwe_sk = |n: usize| -> LWESk<BE> {
        let mut sk = module.lwe_secret_alloc(Degree(n as u32));
        *sk.dist_mut() = LAW;
        sk
    };
    let secret = |n: usize, rank: u32| -> Secret<BE, Standard> {
        let mut sk = module.glwe_secret_alloc_from_infos(&GLWESecretLayout {
            n: Degree(n as u32),
            rank: Rank(rank),
        });
        *sk.dist_mut() = LAW;
        sk
    };
    let prepared = |n: usize, rank: u32| -> Prepared<BE, Standard> {
        let mut sk = module.glwe_secret_prepared_alloc_from_infos(&GLWESecretLayout {
            n: Degree(n as u32),
            rank: Rank(rank),
        });
        *sk.dist_mut() = LAW;
        sk
    };

    // glwe_to_lwe_key_encrypt_sk; a key of output rank 2 is a GGLWE, the key layout refusing it.
    let short = "insufficient scratch for GLWE-to-LWE key encryption";
    let mut cases = vec![
        (PT_COLS, gglwe_layout(n, base2k, 1, 1), n, (n, 2)),
        (RANK_OUT, gglwe_layout(n, base2k, 1, 2), n, (n, 1)),
        (short, gglwe_layout(n, base2k, 1, 1), n, (n, 1)),
    ];
    if let Some(half) = half {
        cases.push((DEGREES, gglwe_layout(n, base2k, 1, 1), n, (half, 1)));
        cases.push((
            "the LWE secret's degree exceeds the key's",
            gglwe_layout(half, base2k, 1, 1),
            n,
            (half, 1),
        ));
    }
    for (message, layout, lwe_n, (sk_n, sk_rank)) in cases {
        let mut key = module.gglwe_alloc_from_infos::<_, Standard>(&layout);
        let bytes: usize = module.glwe_to_lwe_key_encrypt_sk_tmp_bytes(&layout) - usize::from(message == short);
        assert_refused_untouched(
            message,
            bytes,
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| {
                module.glwe_to_lwe_key_encrypt_sk(r, &lwe_sk(lwe_n), &secret(sk_n, sk_rank), Noise::ENCRYPTION, xe, xa, s)
            },
        );
    }

    // lwe_switching_key_encrypt_sk; keys the LWE switching key layout refuses are switching keys.
    let short = "insufficient scratch for LWE switching key encryption";
    let valid = gglwe_layout(n, base2k, 1, 1);
    let mut cases = vec![
        (
            "LWESwitchingKey uses one-limb digits: k_digit must equal base2k",
            GGLWELayout {
                dnum: Dnum(1),
                k_digit: TorusPrecision(2 * base2k.as_u32()),
                k_aux: TorusPrecision(2 * base2k.as_u32()),
                ..valid
            },
            n,
            n,
        ),
        (
            "rank_in > 1 is not supported for LWESwitchingKey",
            gglwe_layout(n, base2k, 2, 1),
            n,
            n,
        ),
        (
            "rank_out > 1 is not supported for LWESwitchingKey",
            gglwe_layout(n, base2k, 1, 2),
            n,
            n,
        ),
        (short, valid, n, n),
    ];
    if let Some(half) = half {
        let key = gglwe_layout(half, base2k, 1, 1);
        cases.push(("the input secret's degree exceeds the key's", key, n, half));
        cases.push(("the output secret's degree exceeds the key's", key, half, n));
    }
    for (message, layout, in_n, out_n) in cases {
        let mut key = module.glwe_switching_key_alloc_from_infos::<_, Standard>(&layout);
        // The query refuses these layouts itself: the valid key of their degree sizes the arena.
        let bytes: usize = module.lwe_switching_key_encrypt_sk_tmp_bytes(&gglwe_layout(layout.n.as_usize(), base2k, 1, 1))
            - usize::from(message == short);
        assert_refused_untouched(
            message,
            bytes,
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| module.lwe_switching_key_encrypt_sk(r, &lwe_sk(in_n), &lwe_sk(out_n), Noise::ENCRYPTION, xe, xa, s),
        );
    }

    // lwe_to_glwe_key_encrypt_sk; a key of input rank 2 is a GGLWE, the key layout refusing it.
    let short = "insufficient scratch for LWE-to-GLWE key encryption";
    let mut cases = vec![
        (PT_COLS, gglwe_layout(n, base2k, 2, 1), n, (n, 1)),
        (RANK_OUT, gglwe_layout(n, base2k, 1, 1), n, (n, 2)),
        (short, gglwe_layout(n, base2k, 1, 1), n, (n, 1)),
    ];
    if let Some(half) = half {
        cases.push((DEGREES, gglwe_layout(n, base2k, 1, 1), n, (half, 1)));
        cases.push((
            "the LWE secret's degree exceeds the key's",
            gglwe_layout(half, base2k, 1, 1),
            n,
            (half, 1),
        ));
    }
    for (message, layout, lwe_n, (sk_n, sk_rank)) in cases {
        let mut key = module.gglwe_alloc_from_infos::<_, Standard>(&layout);
        // The query takes input rank 1 only: the key of input rank 1 sizes the arena.
        let bytes: usize = module.lwe_to_glwe_key_encrypt_sk_tmp_bytes(&GGLWELayout {
            rank_in: Rank(1),
            ..layout
        }) - usize::from(message == short);
        assert_refused_untouched(
            message,
            bytes,
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| {
                module.lwe_to_glwe_key_encrypt_sk(r, &lwe_sk(lwe_n), &prepared(sk_n, sk_rank), Noise::ENCRYPTION, xe, xa, s)
            },
        );
    }

    // An invalid noise, on each of the three.
    let layout = gglwe_layout(n, base2k, 1, 1);
    for (noise, message) in refused_noises(layout.k().as_usize()) {
        let mut key = module.gglwe_alloc_from_infos::<_, Standard>(&layout);
        assert_refused_untouched(
            message,
            module.glwe_to_lwe_key_encrypt_sk_tmp_bytes(&layout),
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| module.glwe_to_lwe_key_encrypt_sk(r, &lwe_sk(n), &secret(n, 1), noise, xe, xa, s),
        );
        assert_refused_untouched(
            message,
            module.lwe_to_glwe_key_encrypt_sk_tmp_bytes(&layout),
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| module.lwe_to_glwe_key_encrypt_sk(r, &lwe_sk(n), &prepared(n, 1), noise, xe, xa, s),
        );
        let mut key = module.glwe_switching_key_alloc_from_infos::<_, Standard>(&layout);
        assert_refused_untouched(
            message,
            module.lwe_switching_key_encrypt_sk_tmp_bytes(&layout),
            &mut key,
            |r| r.clone(),
            |r, xe, xa, s| module.lwe_switching_key_encrypt_sk(r, &lwe_sk(n), &lwe_sk(n), noise, xe, xa, s),
        );
    }
}
