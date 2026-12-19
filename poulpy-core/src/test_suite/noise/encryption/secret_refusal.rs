use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{DataView, Module, Ring, ScratchOwned},
    test_suite::TestParams,
};

use crate::{
    GLWESecretTensorFromGLWESecret, LWESecretFromGLWESecret,
    layouts::{Degree, GLWESecret, GLWESecretAlloc, GLWESecretLayout, GLWESecretTensor, GLWESecretTensorAlloc, Rank},
    test_suite::{assert_refuses_before_scratch, refusal::assert_refused_untouched},
};

/// Every refusal of the tensoring of a GLWE secret and of its flattening into an LWE secret leaves the destination and
/// their full poisoned query untouched: no copy or product of the secret reaches the scratch of a refused call.
pub fn test_secret_conversion_refuses_before_scratch<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    _params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    Module<BE>: GLWESecretTensorFromGLWESecret<BE, Rg> + LWESecretFromGLWESecret<BE, Rg>,
{
    let n: usize = module.n();
    let half: Option<usize> = (n / 2 >= BE::MIN_DEGREE).then_some(n / 2);
    let secret = |n: usize, rank: u32| -> GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> {
        module.glwe_secret_alloc_from_infos(&GLWESecretLayout {
            n: Degree(n as u32),
            rank: Rank(rank),
        })
    };
    let tensor = |n: usize, rank: u32| -> GLWESecretTensor<BE::OwnedBuf, BE::ZnxWord, Rg> {
        module.glwe_secret_tensor_alloc_from_infos(&GLWESecretLayout {
            n: Degree(n as u32),
            rank: Rank(rank),
        })
    };
    let tensor_state = |t: &GLWESecretTensor<BE::OwnedBuf, BE::ZnxWord, Rg>| (BE::to_host_bytes(t.data.data()), t.rank, t.dist);

    // glwe_secret_tensor_from_glwe_secret
    let bytes: usize = module.glwe_secret_tensor_from_glwe_secret_tmp_bytes(Rank(1));
    let mut cases = vec![
        (
            bytes,
            "glwe_secret_tensor_from_glwe_secret: tensor rank differs from the secret rank",
            (n, 2),
            n,
        ),
        (
            bytes - 1,
            "insufficient scratch for GLWE secret tensor preparation",
            (n, 1),
            n,
        ),
    ];
    if let Some(half) = half {
        cases.push((bytes, "operand degrees differ", (n, 1), half));
        cases.push((bytes, "operand degrees differ", (half, 1), n));
    }
    for (bytes, message, (res_n, res_rank), src_n) in cases {
        let mut res = tensor(res_n, res_rank);
        assert_refused_untouched(module, message, bytes, &mut res, tensor_state, |res, _, _, s| {
            module.glwe_secret_tensor_from_glwe_secret(res, &secret(src_n, 1), s)
        });
    }

    // lwe_secret_from_glwe_secret
    let src = secret(n, 1);
    let bytes: usize = module.lwe_secret_from_glwe_secret_tmp_bytes(&src);
    assert_refuses_before_scratch::<BE>(
        bytes,
        "lwe_secret_from_glwe_secret: requested LWE dimension exceeds rank * N",
        |s| {
            module.lwe_secret_from_glwe_secret(&src, Degree(n as u32 + 1), s);
        },
    );
    assert_refuses_before_scratch::<BE>(bytes - 1, "insufficient scratch for LWE secret flattening", |s| {
        module.lwe_secret_from_glwe_secret(&src, Degree(n as u32), s);
    });
    if let Some(half) = half {
        let src = secret(half, 1);
        assert_refuses_before_scratch::<BE>(
            module.lwe_secret_from_glwe_secret_tmp_bytes(&src),
            "secret degree differs from the module degree",
            |s| {
                module.lwe_secret_from_glwe_secret(&src, Degree(half as u32), s);
            },
        );
    }
}
