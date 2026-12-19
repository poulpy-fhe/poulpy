use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Module, Ring, ScratchOwned},
    test_suite::TestParams,
};

use crate::{
    GLWEDecrypt, GLWEMaskInnerProduct, GLWETensorDecrypt, LWEDecrypt, LWEMatrixDecrypt,
    api::{GLWESecretPreparedFactory, GLWESecretTensorPreparedFactory},
    layouts::{
        Base2K, Degree, GLWEAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWESecretLayout,
        GLWETensorAlloc, LWEAlloc, LWEMatrixAlloc, LWEPlaintext, LWEPlaintextAlloc, LWESecret, LWESecretAlloc, Rank,
        TorusPrecision,
        prepared::{GLWESecretPrepared, GLWESecretTensorPrepared},
    },
    test_suite::refusal::{assert_refused_untouched, glwe_state},
};

const RANK: &str = "the ciphertext rank differs from the secret's rank";
const DEGREES: &str = "operand degrees differ";

/// Every refusal of the GLWE, mask, LWE, tensor and LWE-matrix decryptions leaves the plaintext and their full
/// poisoned query untouched: no phase, product or copy of the secret reaches the scratch of a refused call.
pub fn test_decryption_refuses_before_scratch<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    Module<BE>: GLWEDecrypt<BE, Rg>
        + GLWEMaskInnerProduct<BE, Rg>
        + LWEDecrypt<BE, Rg>
        + GLWETensorDecrypt<BE, Rg>
        + LWEMatrixDecrypt<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GLWESecretTensorPreparedFactory<BE, Rg>,
{
    let n: usize = module.n();
    let base2k: Base2K = params.base2k.into();
    let k = TorusPrecision(2 * base2k.as_u32());
    let half: Option<usize> = (n / 2 >= BE::MIN_DEGREE).then_some(n / 2);
    let layout = |n: usize, rank: u32| GLWELayout {
        n: Degree(n as u32),
        base2k,
        k,
        rank: Rank(rank),
    };
    let secret = |n: usize, rank: u32| -> GLWESecretPrepared<BE::OwnedBuf, BE, Rg> {
        module.glwe_secret_prepared_alloc_from_infos(&GLWESecretLayout {
            n: Degree(n as u32),
            rank: Rank(rank),
        })
    };

    // glwe_decrypt; its degrees are pinned by test_glwe_decrypt_degree_mismatch.
    let mut ct = module.glwe_alloc_from_infos::<_, Rg>(&layout(n, 1));
    // A ciphertext to normalize is staged in the scratch before the phase.
    ct.canonical = false;
    let mut pt = module.glwe_alloc_from_infos::<_, Rg>(&layout(n, 0));
    let bytes: usize = module.glwe_decrypt_tmp_bytes(&ct);
    for (bytes, message, rank) in [
        (bytes, RANK, 2),
        (bytes - 1, "scratch.available() < GLWEDecrypt::glwe_decrypt_tmp_bytes", 1),
    ] {
        assert_refused_untouched(module, message, bytes, &mut pt, glwe_state::<BE, Rg>, |pt, _, _, s| {
            module.glwe_decrypt(&ct, pt, &secret(n, rank), s)
        });
    }

    // glwe_mask_inner_product
    let ct = module.glwe_alloc_from_infos::<_, Rg>(&layout(n, 1));
    let mut unnormalized = module.glwe_alloc_from_infos::<_, Rg>(&layout(n, 1));
    unnormalized.canonical = false;
    let rank_zero = module.glwe_alloc_from_infos::<_, Rg>(&layout(n, 0));
    let bytes: usize = module.glwe_mask_inner_product_tmp_bytes(&ct);
    let mut cases = vec![
        (bytes, "GLWE mask rank must be positive", &rank_zero, (n, 1)),
        (bytes, "GLWE mask and secret key ranks must match", &ct, (n, 2)),
        (bytes, "GLWE mask must be canonical", &unnormalized, (n, 1)),
        (
            bytes - 1,
            "scratch.available() < GLWEMaskInnerProduct::glwe_mask_inner_product_tmp_bytes",
            &ct,
            (n, 1),
        ),
    ];
    if let Some(half) = half {
        cases.push((bytes, DEGREES, &ct, (half, 1)));
    }
    for (bytes, message, mask, (sk_n, sk_rank)) in cases {
        assert_refused_untouched(module, message, bytes, &mut pt, glwe_state::<BE, Rg>, |pt, _, _, s| {
            module.glwe_mask_inner_product(pt, mask, &secret(sk_n, sk_rank), s)
        });
    }

    // lwe_decrypt
    let lwe = module.lwe_alloc::<Rg>(Degree(n as u32), base2k, k);
    let mut lwe_pt = module.lwe_plaintext_alloc::<Rg>(base2k, k);
    let lwe_state = |pt: &LWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg>| (BE::to_host_bytes(pt.data.data()), pt.k, pt.base2k);
    let lwe_secret = |n: usize| -> LWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> { module.lwe_secret_alloc(Degree(n as u32)) };
    let bytes: usize = module.lwe_decrypt_tmp_bytes(&lwe);
    for (bytes, message, sk_n) in [
        (bytes, "the ciphertext dimension differs from the secret's dimension", n / 2),
        (bytes - 1, "scratch.available() < LWEDecrypt::lwe_decrypt_tmp_bytes", n),
    ] {
        assert_refused_untouched(module, message, bytes, &mut lwe_pt, lwe_state, |pt, _, _, s| {
            module.lwe_decrypt(&lwe, pt, &lwe_secret(sk_n), s)
        });
    }

    // glwe_tensor_decrypt
    let tensor = module.glwe_tensor_alloc_from_infos::<_, Rg>(&layout(n, 1));
    let plaintext = |n: usize| -> GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> {
        module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
            n: Degree(n as u32),
            base2k,
            k,
        })
    };
    let tensor_secret = |n: usize, rank: u32| -> GLWESecretTensorPrepared<BE::OwnedBuf, BE, Rg> {
        module.glwe_secret_tensor_prepared_alloc_from_infos(&GLWESecretLayout {
            n: Degree(n as u32),
            rank: Rank(rank),
        })
    };
    let plaintext_state = |pt: &GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg>| {
        (BE::to_host_bytes(pt.data.data()), pt.k, pt.base2k, pt.plaintext_meta)
    };
    let bytes: usize = module.glwe_tensor_decrypt_tmp_bytes(&tensor);
    let mut cases = vec![
        (bytes, RANK, n, (n, 2), (n, 2)),
        (
            bytes,
            "the tensor secret's rank differs from the secret's rank",
            n,
            (n, 1),
            (n, 2),
        ),
        (
            bytes - 1,
            "scratch.available() < GLWETensorDecrypt::glwe_tensor_decrypt_tmp_bytes",
            n,
            (n, 1),
            (n, 1),
        ),
    ];
    if let Some(half) = half {
        cases.push((bytes, DEGREES, half, (n, 1), (n, 1)));
        cases.push((bytes, DEGREES, n, (half, 1), (n, 1)));
        cases.push((bytes, DEGREES, n, (n, 1), (half, 1)));
    }
    for (bytes, message, pt_n, (sk_n, sk_rank), (tensor_n, tensor_rank)) in cases {
        let mut pt = plaintext(pt_n);
        assert_refused_untouched(module, message, bytes, &mut pt, plaintext_state, |pt, _, _, s| {
            module.glwe_tensor_decrypt(&tensor, pt, &secret(sk_n, sk_rank), &tensor_secret(tensor_n, tensor_rank), s)
        });
    }

    // lwe_matrix_decrypt
    let matrix = module.lwe_matrix_alloc::<Rg>(n, Degree(n as u32), base2k, k);
    let bytes: usize = module.lwe_matrix_decrypt_tmp_bytes(&matrix);
    let mut cases = vec![
        (bytes, "lwe_matrix_decrypt: secret dimension mismatch", layout(n, 0), n / 2),
        (bytes, "lwe_matrix_decrypt: plaintext must have rank 0", layout(n, 1), n),
        (
            bytes,
            "lwe_matrix_decrypt currently expects matching limb counts",
            GLWELayout {
                k: TorusPrecision(3 * base2k.as_u32()),
                ..layout(n, 0)
            },
            n,
        ),
        (
            bytes - 1,
            "scratch.available() < LWEMatrixDecrypt::lwe_matrix_decrypt_tmp_bytes",
            layout(n, 0),
            n,
        ),
    ];
    if let Some(half) = half {
        cases.push((
            bytes,
            "lwe_matrix_decrypt: plaintext ring degree is too small for row count",
            layout(half, 0),
            n,
        ));
    }
    for (bytes, message, pt_layout, sk_n) in cases {
        let mut pt = module.glwe_alloc_from_infos::<_, Rg>(&pt_layout);
        assert_refused_untouched(module, message, bytes, &mut pt, glwe_state::<BE, Rg>, |pt, _, _, s| {
            module.lwe_matrix_decrypt(&matrix, pt, &lwe_secret(sk_n), s)
        });
    }
}
