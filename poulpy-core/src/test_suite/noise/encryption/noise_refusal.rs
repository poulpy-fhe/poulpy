use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Module, Ring, ScalarZnx, ScratchOwned},
    test_suite::TestParams,
};

use crate::{
    GGSWNoise, GLWENoise,
    api::GLWESecretPreparedFactory,
    layouts::{
        Base2K, Degree, Dnum, GGLWEAlloc, GGLWELayout, GGSWAlloc, GGSWLayout, GLWEAlloc, GLWELayout, GLWEPlaintextAlloc,
        GLWEPlaintextLayout, GLWESecretLayout, Rank, TorusPrecision,
    },
    noise::GGLWENoise,
    test_suite::assert_refuses_before_scratch,
};

const RANK: &str = "the ciphertext rank differs from the secret's rank";
const DEGREES: &str = "operand degrees differ";
const PT_DEGREE: &str = "the expected message degree exceeds the measured operand's";

fn glwe_layout(n: usize, base2k: Base2K) -> GLWELayout {
    GLWELayout {
        n: Degree(n as u32),
        base2k,
        k: TorusPrecision(2 * base2k.as_u32()),
        rank: Rank(1),
    }
}

fn gglwe_layout(n: usize, base2k: Base2K) -> GGLWELayout {
    GGLWELayout {
        n: Degree(n as u32),
        base2k,
        dnum: Dnum(2),
        k_digit: TorusPrecision::from(base2k),
        k_aux: TorusPrecision::from(base2k),
        k_offset: TorusPrecision(0),
        rank_in: Rank(1),
        rank_out: Rank(1),
        stride: 1,
    }
}

fn ggsw_layout(n: usize, base2k: Base2K) -> GGSWLayout {
    GGSWLayout {
        n: Degree(n as u32),
        base2k,
        dnum: Dnum(2),
        k_digit: TorusPrecision::from(base2k),
        k_aux: TorusPrecision::from(base2k),
        rank: Rank(1),
    }
}

/// Every refusal of `glwe_noise`, `gglwe_noise` and `ggsw_noise` leaves their full poisoned query untouched:
/// the input secret of a key, staged in scratch, or a decryption never reaches the scratch of a refused call.
pub fn test_noise_refuses_before_scratch<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    Module<BE>: GLWENoise<BE, Rg> + GGLWENoise<BE, Rg> + GGSWNoise<BE, Rg> + GLWESecretPreparedFactory<BE, Rg>,
{
    let n: usize = module.n();
    let base2k: Base2K = params.base2k.into();
    let sk = |n: usize, rank: u32| {
        module.glwe_secret_prepared_alloc_from_infos(&GLWESecretLayout {
            n: Degree(n as u32),
            rank: Rank(rank),
        })
    };
    let pt_scalar = |n: usize| -> ScalarZnx<BE::OwnedBuf, BE::ZnxWord, Rg> { module.scalar_znx_alloc(n, 1) };
    let half: Option<usize> = (n / 2 >= BE::MIN_DEGREE).then_some(n / 2);

    // glwe_noise
    let ct = module.glwe_alloc_from_infos::<_, Rg>(&glwe_layout(n, base2k));
    let pt = module.glwe_plaintext_alloc_from_infos::<_, Rg>(&GLWEPlaintextLayout {
        n: Degree(n as u32),
        base2k,
        k: TorusPrecision(2 * base2k.as_u32()),
    });
    let bytes: usize = module.glwe_noise_tmp_bytes(&ct);
    assert_refuses_before_scratch::<BE>(bytes, RANK, |s| {
        module.glwe_noise(&ct, &pt, &sk(n, 2), s);
    });
    assert_refuses_before_scratch::<BE>(bytes - 1, "GLWENoise::glwe_noise_tmp_bytes", |s| {
        module.glwe_noise(&ct, &pt, &sk(n, 1), s);
    });
    if let Some(half) = half {
        assert_refuses_before_scratch::<BE>(bytes, DEGREES, |s| {
            module.glwe_noise(&ct, &pt, &sk(half, 1), s);
        });
        let ct_half = module.glwe_alloc_from_infos::<_, Rg>(&glwe_layout(half, base2k));
        assert_refuses_before_scratch::<BE>(module.glwe_noise_tmp_bytes(&ct_half), PT_DEGREE, |s| {
            module.glwe_noise(&ct_half, &pt, &sk(half, 1), s);
        });
    }

    // gglwe_noise
    let key = module.gglwe_alloc_from_infos::<_, Rg>(&gglwe_layout(n, base2k));
    let pt_n = pt_scalar(n);
    let bytes: usize = module.gglwe_noise_tmp_bytes(&key);
    assert_refuses_before_scratch::<BE>(bytes, "rows: 2 >= 2", |s| {
        module.gglwe_noise(&key, 2, 0, &pt_n.to_ref(), &sk(n, 1), s);
    });
    assert_refuses_before_scratch::<BE>(bytes, "cols: 1 >= 1", |s| {
        module.gglwe_noise(&key, 0, 1, &pt_n.to_ref(), &sk(n, 1), s);
    });
    assert_refuses_before_scratch::<BE>(bytes, RANK, |s| {
        module.gglwe_noise(&key, 0, 0, &pt_n.to_ref(), &sk(n, 2), s);
    });
    assert_refuses_before_scratch::<BE>(bytes - 1, "GGLWENoise::gglwe_noise_tmp_bytes", |s| {
        module.gglwe_noise(&key, 0, 0, &pt_n.to_ref(), &sk(n, 1), s);
    });
    if let Some(half) = half {
        assert_refuses_before_scratch::<BE>(bytes, DEGREES, |s| {
            module.gglwe_noise(&key, 0, 0, &pt_n.to_ref(), &sk(half, 1), s);
        });
        let key_half = module.gglwe_alloc_from_infos::<_, Rg>(&gglwe_layout(half, base2k));
        assert_refuses_before_scratch::<BE>(module.gglwe_noise_tmp_bytes(&key_half), PT_DEGREE, |s| {
            module.gglwe_noise(&key_half, 0, 0, &pt_n.to_ref(), &sk(half, 1), s);
        });
    }

    // ggsw_noise
    let ggsw = module.ggsw_alloc_from_infos::<_, Rg>(&ggsw_layout(n, base2k));
    let bytes: usize = module.ggsw_noise_tmp_bytes(&ggsw);
    assert_refuses_before_scratch::<BE>(bytes, "rows: 2 >= 2", |s| {
        module.ggsw_noise(&ggsw, 2, 0, &pt_n.to_ref(), &sk(n, 1), s);
    });
    assert_refuses_before_scratch::<BE>(bytes, "cols: 2 >= 2", |s| {
        module.ggsw_noise(&ggsw, 0, 2, &pt_n.to_ref(), &sk(n, 1), s);
    });
    assert_refuses_before_scratch::<BE>(bytes, RANK, |s| {
        module.ggsw_noise(&ggsw, 0, 1, &pt_n.to_ref(), &sk(n, 2), s);
    });
    assert_refuses_before_scratch::<BE>(bytes - 1, "GGSWNoise::ggsw_noise_tmp_bytes", |s| {
        module.ggsw_noise(&ggsw, 0, 1, &pt_n.to_ref(), &sk(n, 1), s);
    });
    if let Some(half) = half {
        assert_refuses_before_scratch::<BE>(bytes, DEGREES, |s| {
            module.ggsw_noise(&ggsw, 0, 1, &pt_n.to_ref(), &sk(half, 1), s);
        });
        let ggsw_half = module.ggsw_alloc_from_infos::<_, Rg>(&ggsw_layout(half, base2k));
        assert_refuses_before_scratch::<BE>(module.ggsw_noise_tmp_bytes(&ggsw_half), PT_DEGREE, |s| {
            module.ggsw_noise(&ggsw_half, 0, 1, &pt_n.to_ref(), &sk(half, 1), s);
        });
    }
}
