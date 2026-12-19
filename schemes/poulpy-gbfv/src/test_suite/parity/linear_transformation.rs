//! Parity of linear transformation evaluation between two backends.

use std::collections::HashMap;

use dashu_int::{IBig, UBig};
use poulpy_core::layouts::{GLWEAutomorphismKey, GLWELayout, IntPolyInfos, LWEInfos};
use poulpy_hal::layouts::{CopyFromHost, CopyToHost, Module};

use crate::{
    api::{GBFVLinearTransformationHostOps, GBFVLinearTransformationOps},
    encoding::GBFVSparseMatrix,
    layouts::{
        GBFVBatchEncoder, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVLinearTransformation, GBFVPlaintextModulus,
        GBFVPlaintextModulusPrepared, GBFVPlaintextOwned,
    },
    oep::{GBFVEncodingImpl, GBFVEncryptionImpl, GBFVLinearTransformationImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts, TestModuli,
        encoding::EncodingTestOps,
        encryption::{CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule},
        linear_transformation::{LT_CT_K, LinearTransformationTestOps},
    },
};

/// Linear transformation evaluation agrees on two backends, digit for digit and in its metadata:
/// random maps on 16 slots, with diagonals of both signs, at the degree of the ciphertexts with a
/// folding constant and at a quarter of it, and a map on 4 slots at the degree 4, below the
/// backend's minimum degree, under the integer `t` of the encoder's modulus; and a map on 16
/// slots without `X -> X^(-5^j)`, with a folding constant, under the non-constant `t = 5 + X^(N/2)`. Each backend precomputes and prepares the map from the same matrix;
/// the ciphertext is encrypted and the automorphism keys are generated once, on the reference,
/// and transferred to the tested backend, which prepares its own: the test is independent of
/// encryption, so it runs under [`gbfv_parity_test_suite!`](crate::gbfv_parity_test_suite).
pub fn test_gbfv_linear_transformation_eval_parity<BR, BT>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl + GBFVLinearTransformationImpl,
    BT: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl + GBFVLinearTransformationImpl,
    BR::OwnedBuf: CopyToHost,
    BT::OwnedBuf: CopyFromHost,
    Module<BR>: GBFVEncryptionTestModule<BR> + GBFVLinearTransformationHostOps<BR> + GBFVLinearTransformationOps<BR>,
    Module<BT>: GBFVEncryptionTestModule<BT> + GBFVLinearTransformationHostOps<BT> + GBFVLinearTransformationOps<BT>,
{
    /// The map of `matrix` at degree `map_n`, precomputed and prepared on this backend.
    fn map<BE>(module: &Module<BE>, matrix: &GBFVSparseMatrix, map_n: usize, folding: Option<&[IBig]>) -> GBFVLinearTransformation
    where
        BE: GBFVEncodingImpl<ZnxWord = i64>,
        Module<BE>: GBFVLinearTransformationHostOps<BE>,
    {
        let encoder: GBFVBatchEncoder<BE> = module.lt_encoder(1);
        module
            .precompute_linear_transformation_at(&encoder, matrix, map_n, folding, None)
            .unwrap()
    }

    /// The evaluation of the map at `ct` with `keys`, prepared here, into a destination dirtied with
    /// `fill`.
    fn evaluated<BE>(
        module: &Module<BE>,
        map: &GBFVLinearTransformation,
        ct: &GBFVCiphertextOwned<BE>,
        keys: &HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>,
        fill: u8,
    ) -> GBFVCiphertextOwned<BE>
    where
        BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVLinearTransformationImpl,
        Module<BE>: GBFVEncryptionTestModule<BE> + GBFVLinearTransformationOps<BE>,
    {
        let prepared = module.prepare_linear_transformation(map);
        let keys = module.prepare_automorphism_keys(keys);
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(ct);
        HostCiphertext::dirty::<BE>(&mut res, fill);
        module.apply_linear_transformation(&mut res, ct, &prepared, &keys).unwrap();
        res
    }

    let n: usize = module_ref.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, LT_CT_K);
    let q: UBig = module_ref.lt_encoder(1).modulus().clone();
    // `t = q`, and the non-constant `t = 5 + X^(N/2)`, which every automorphism `X -> X^(5^j)`
    // fixes, under which a map without `X -> X^(-5^j)` evaluates.
    let (integer, polynomial): (GBFVPlaintextModulus, GBFVPlaintextModulus) =
        (TestModuli::integer(&q), GBFVPlaintextModulus::new(&[5, 1]).unwrap());
    let sk = module_ref.secret(&layout, 1);
    let mut sources: EncryptionSources = EncryptionSources::new(module_ref, 0x74);
    let folding: Vec<IBig> = Host::pseudo_random(64, 8901, 8);
    for (index, (dim, map_n, fold, t)) in [
        (16usize, n, Some(folding.as_slice()), &integer),
        (16, n / 4, None, &integer),
        (4, 4, None, &integer),
        (16, n, Some(folding.as_slice()), &polynomial),
    ]
    .into_iter()
    .enumerate()
    {
        let context: String = format!(
            "t={:?}, dim={dim}, map degree {map_n}, folding={}",
            t.ptxt_mod(),
            fold.is_some()
        );
        let seed: u64 = 8900 + 10 * index as u64;
        let matrix: GBFVSparseMatrix = if t.n() == 1 {
            Host::random_sparse_matrix(dim, 3, &q, seed)
        } else {
            Host::one_sign_sparse_matrix(dim, &q, false, seed)
        };
        let map_ref: GBFVLinearTransformation = map(module_ref, &matrix, map_n, fold);
        let map_test: GBFVLinearTransformation = map(module_test, &matrix, map_n, fold);
        let galois: Vec<i64> = map_ref.galois_elements(n.into());
        let keys_ref = module_ref.automorphism_keys_raw(&layout, 1, &galois);
        let pt: GBFVPlaintextOwned<BR> =
            module_ref.plaintext_holding(&Host::pseudo_random(n, 8950 + index as u64, 40), CT_BASE2K);
        let ptxt_mod: GBFVPlaintextModulusPrepared<BR> = module_ref.prepare_ptxt_mod(t, &layout, pt.encoded_k());
        let mut ct_ref: GBFVCiphertextOwned<BR> = module_ref.gbfv_ciphertext_alloc_from_infos(&layout);
        module_ref.encrypt(&mut ct_ref, &pt, &ptxt_mod, &sk, &mut sources);
        let ct_test: GBFVCiphertextOwned<BT> = module_test.transfer_ciphertext::<BR>(&ct_ref);
        let keys_test = module_test.transfer_automorphism_keys::<BR>(&keys_ref);
        let got_ref: GBFVCiphertextOwned<BR> = evaluated(module_ref, &map_ref, &ct_ref, &keys_ref, 0x11);
        assert!(
            got_ref.noise().is_none(),
            "{context}: the reference output carries a noise estimate"
        );
        assert!(
            CiphertextState::of::<BR>(&got_ref)
                == CiphertextState::of::<BT>(&evaluated(module_test, &map_test, &ct_test, &keys_test, 0x77)),
            "{context}: linear transformation evaluation differs between the backends"
        );
    }
}
