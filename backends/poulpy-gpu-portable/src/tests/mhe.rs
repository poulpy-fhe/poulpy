//! The `poulpy-mhe` parity suite, and the host transfers of a party.

use poulpy_core::{
    GLWEEncryptSk, Noise,
    api::{GLWEPublicKeyPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{
        GGSWLayout, GLWEAlloc, GLWEAutomorphismKeyLayout, GLWELayout, GLWEPlaintextAlloc, GLWEPublicKeyAlloc, GLWESecretAlloc,
        GLWESwitchingKeyLayout, GLWETensorKeyLayout,
    },
};
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Module, ScratchOwned},
};
use poulpy_mhe::{api::*, layouts::*};

use super::{Gpu, host_events};

poulpy_mhe::mhe_parity_test_suite!(
    mod parity,
    backend_ref = poulpy_cpu_portable::NTT4x30Portable,
    backend_test = crate::tests::Gpu,
);

/// A party generates its share of every protocol without a host transfer, from the secret to the share. The first Gaussian
/// flood of a `sigma` uploads its table.
#[test]
fn shares_stay_on_the_device() {
    const N: u32 = 256;
    let module = Module::<Gpu>::new(N as u64);
    let glwe = |k: u32, rank: u32| GLWELayout {
        n: N.into(),
        base2k: 52u32.into(),
        k: k.into(),
        rank: rank.into(),
    };
    let (ct, pk) = (glwe(156, 1), glwe(260, 1));
    let (n, base2k, dnum, k_aux, k_digit) = (ct.n, ct.base2k, 3u32.into(), 60u32.into(), 52u32.into());
    let rank = ct.rank;
    let automorphism = GLWEAutomorphismKeyLayout {
        n,
        base2k,
        dnum,
        k_aux,
        rank,
        k_digit,
    };
    let tensor = GLWETensorKeyLayout {
        n,
        base2k,
        dnum,
        k_aux,
        rank,
        k_digit,
    };
    let ggsw = GGSWLayout {
        n,
        base2k,
        dnum,
        k_aux,
        rank,
        k_digit,
    };
    let switching = GLWESwitchingKeyLayout {
        n,
        base2k,
        dnum,
        k_aux,
        rank_in: rank,
        rank_out: rank,
        k_digit,
        k_offset: 0u32.into(),
    };
    let source = |seed: u8| module.source([seed; 32]);
    let flood = Noise::Uniform { bits: 45 };

    let bytes = [
        module.mhe_glwe_public_key_share_gen_tmp_bytes(&pk),
        module.mhe_glwe_public_key_share_finalize_tmp_bytes(),
        GLWEPublicKeyPreparedFactory::<Gpu>::glwe_public_key_prepare_tmp_bytes(&module, &pk),
        module.mhe_glwe_automorphism_key_share_gen_tmp_bytes(&automorphism),
        module.mhe_glwe_switching_key_share_gen_tmp_bytes(&switching),
        module.mhe_glwe_tensor_key_share_gen_tmp_bytes(&tensor, &pk),
        module.mhe_ggsw_share_gen_tmp_bytes(&ggsw),
        GLWEEncryptSk::<Gpu>::glwe_encrypt_sk_tmp_bytes(&module, &ct),
        module.mhe_glwe_private_keyswitch_share_gen_tmp_bytes(&ct),
        module.mhe_glwe_public_keyswitch_share_gen_tmp_bytes(&ct, &ct, &pk),
        module.mhe_glwe_enc_to_share_share_gen_tmp_bytes(&ct),
        module.mhe_glwe_share_to_enc_share_gen_tmp_bytes(&ct, &glwe(156, 0)),
    ]
    .into_iter()
    .max()
    .unwrap();
    let mut scratch = ScratchOwned::<Gpu>::alloc(bytes);
    let mut a = module.glwe_alloc_from_infos(&ct);
    let mut prepared = module.glwe_secret_prepared_alloc(rank);
    let run = || {
        let [sk, sk_out] = [1u8, 2].map(|seed| {
            let mut secret = module.glwe_secret_alloc(rank);
            module.glwe_secret_fill_ternary_prob(&mut secret, 0.5, &mut source(seed));
            secret
        });
        let mut prepared_out = module.glwe_secret_prepared_alloc(rank);
        module.glwe_secret_prepare(&mut prepared, &sk);
        module.glwe_secret_prepare(&mut prepared_out, &sk_out);

        let mut pk_share = module.mhe_glwe_public_key_share_alloc_from_infos(&pk);
        module.mhe_glwe_public_key_share_gen(
            &mut pk_share,
            &prepared,
            [3; 32].into(),
            &mut source(4),
            &mut scratch.borrow(),
        );
        let mut public = module.glwe_public_key_alloc_from_infos(&pk);
        module.mhe_glwe_public_key_share_finalize(&mut public, &pk_share, &mut scratch.borrow());
        let mut public_prepared = module.glwe_public_key_prepared_alloc_from_infos(&pk);
        module.glwe_public_key_prepare(&mut public_prepared, &public, &mut scratch.borrow());

        let mut share = module.mhe_glwe_automorphism_key_share_alloc_from_infos(&automorphism);
        module.mhe_glwe_automorphism_key_share_gen(&mut share, -5, &sk, [3; 32].into(), &mut source(4), &mut scratch.borrow());
        let mut share = module.mhe_glwe_switching_key_share_alloc_from_infos(&switching);
        module.mhe_glwe_switching_key_share_gen(
            &mut share,
            &sk,
            &sk_out,
            [3; 32].into(),
            &mut source(4),
            &mut scratch.borrow(),
        );
        let mut share = module.mhe_glwe_tensor_key_share_alloc_from_infos(&tensor);
        module.mhe_glwe_tensor_key_share_gen(
            &mut share,
            &sk,
            &public_prepared,
            &mut source(5),
            &mut source(4),
            &mut scratch.borrow(),
        );
        let mut share = module.mhe_ggsw_share_alloc_from_infos(&ggsw);
        module.mhe_ggsw_share_gen(
            &mut share,
            sk.data(),
            &prepared,
            &prepared_out,
            [3; 32].into(),
            &mut source(4),
            &mut scratch.borrow(),
        );

        module.glwe_encrypt_zero_sk(&mut a, &prepared, &mut source(6), &mut source(7), &mut scratch.borrow());
        let mut share = module.mhe_glwe_private_keyswitch_share_alloc_from_infos(&glwe(156, 0));
        module.mhe_glwe_private_keyswitch_share_gen(
            &mut share,
            &a,
            &prepared,
            &prepared_out,
            flood,
            &mut source(8),
            &mut scratch.borrow(),
        );
        let mut share = module.mhe_glwe_public_keyswitch_share_alloc_from_infos(&ct);
        module.mhe_glwe_public_keyswitch_share_gen(
            &mut share,
            &a,
            &prepared,
            &public_prepared,
            flood,
            &mut source(5),
            &mut source(4),
            &mut source(8),
            &mut scratch.borrow(),
        );
        let mut share = module.mhe_glwe_enc_to_share_share_alloc_from_infos(&ct);
        let mut mask = module.glwe_plaintext_alloc_from_infos(&ct);
        module.mhe_glwe_enc_to_share_share_gen(
            &mut share,
            &mut mask,
            &a,
            &prepared,
            flood,
            &mut source(9),
            &mut source(8),
            &mut scratch.borrow(),
        );
        let mut share = module.mhe_glwe_share_to_enc_share_alloc_from_infos(&ct);
        module.mhe_glwe_share_to_enc_share_gen(
            &mut share,
            &mask,
            &prepared,
            [3; 32].into(),
            &mut source(4),
            &mut scratch.borrow(),
        );
    };
    assert_eq!(host_events(run), (0, 0, 0));

    let mut share = module.mhe_glwe_private_keyswitch_share_alloc_from_infos(&glwe(156, 0));
    for writes in [1, 0] {
        let events = host_events(|| {
            module.mhe_glwe_private_keyswitch_share_gen(
                &mut share,
                &a,
                &prepared,
                &prepared,
                Noise::Gaussian { sigma: 1024.0 },
                &mut source(8),
                &mut scratch.borrow(),
            )
        });
        assert_eq!(events, (0, writes, 0));
    }
}
