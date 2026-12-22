//! What the circuit builders refuse of the layouts of the crate.

use poulpy_hal::{layouts::Standard, prng::PRNGId};
use poulpy_vhe::layouts::Circuit;

use super::{
    glwe_automorphism_key_encrypt_sk_circuit, glwe_encrypt_sk_circuit, glwe_keyswitch_circuit, glwe_tensor_key_encrypt_sk_circuit,
};
use crate::{
    layouts::{GGLWELayout, GLWELayout, TorusPrecision},
    test_suite::refusal::assert_refusal,
};

fn refuses(message: &str, build: impl FnOnce() -> Circuit<Standard>) {
    assert_refusal(message, &mut (), |_| (), |_| drop(build()));
}

fn glwe() -> GLWELayout {
    GLWELayout {
        n: 64usize.into(),
        base2k: 12usize.into(),
        k: 36usize.into(),
        rank: 1usize.into(),
    }
}

/// A key that covers [`glwe`] with a digit to spare.
fn key() -> GGLWELayout {
    GGLWELayout {
        n: 64usize.into(),
        base2k: 12usize.into(),
        dnum: 4usize.into(),
        k_aux: 18usize.into(),
        k_digit: 12usize.into(),
        k_offset: 0usize.into(),
        rank_in: 1usize.into(),
        rank_out: 1usize.into(),
        stride: 1,
    }
}

#[test]
fn encryption_refusals() {
    let ct = glwe();
    for pt in [
        GLWELayout { n: 32usize.into(), ..ct },
        GLWELayout {
            base2k: 11usize.into(),
            ..ct
        },
        GLWELayout { k: 37usize.into(), ..ct },
        GLWELayout { k: 0usize.into(), ..ct },
    ] {
        refuses(
            "the plaintext does not have the degree and the base2k of the ciphertext, a limb and at most its limbs",
            || glwe_encrypt_sk_circuit(&ct, &pt, None, PRNGId::ChaCha8),
        );
    }
    refuses("a private circuit value's bound is not below 2^63", || {
        glwe_encrypt_sk_circuit(&ct, &ct, Some(1 << 63), PRNGId::ChaCha8)
    });
}

#[test]
fn key_generation_refusals() {
    let key = key();
    let wide = GGLWELayout {
        rank_in: 2usize.into(),
        ..key
    };
    refuses("the key's input and output ranks differ", || {
        glwe_automorphism_key_encrypt_sk_circuit(&wide, 5, PRNGId::ChaCha8)
    });
    refuses("a Galois element is odd", || {
        glwe_automorphism_key_encrypt_sk_circuit(&key, 4, PRNGId::ChaCha8)
    });
    refuses(
        "the key's input rank is not the count of the pairs of columns of its secret key",
        || glwe_tensor_key_encrypt_sk_circuit(&wide, PRNGId::ChaCha8),
    );
    let offset = GGLWELayout {
        k_offset: 1usize.into(),
        ..key
    };
    refuses(
        "assertion `left == right` failed: glwe_tensor_key_encrypt_sk_circuit: keys with a row offset are only taken by \
         glwe_keyswitch and glwe_keyswitch_dft\n  left: 1\n right: 0",
        || glwe_tensor_key_encrypt_sk_circuit(&offset, PRNGId::ChaCha8),
    );
}

#[test]
fn keyswitch_refusals() {
    let (ct, key) = (glwe(), key());
    let refuses = |message: &str, res: GLWELayout, a: GLWELayout, key: GGLWELayout, k_digit: TorusPrecision| {
        refuses(message, || glwe_keyswitch_circuit(&res, &a, &key, k_digit, false))
    };
    let wide = GLWELayout {
        rank: 2usize.into(),
        ..ct
    };
    let short = GLWELayout { n: 32usize.into(), ..ct };
    for (rank, degree) in [([wide, ct], [short, ct]), ([ct, wide], [ct, short])] {
        refuses(
            "the ranks of the input and of the output are not those of the key",
            rank[0],
            rank[1],
            key,
            key.k_digit,
        );
        refuses(
            "the input, the output and the key differ in degree",
            degree[0],
            degree[1],
            key,
            key.k_digit,
        );
    }
    let coarse = key.at_k_digit(24usize.into()).unwrap();
    refuses(
        "the layout of the key is not the one it is stored at",
        ct,
        ct,
        coarse,
        coarse.k_digit,
    );
    refuses("the key is not read at this digit width", ct, ct, key, 13usize.into());
    let past = GLWELayout {
        k: (key.max_input_k().as_usize() + 1).into(),
        ..ct
    };
    refuses(
        "glwe_keyswitch_circuit: the input is wider than the key's max_input_k",
        ct,
        past,
        key,
        key.k_digit,
    );
    let empty = GLWELayout { k: 0usize.into(), ..ct };
    refuses("the input of a key switch has no limb", ct, empty, key, key.k_digit);
}
