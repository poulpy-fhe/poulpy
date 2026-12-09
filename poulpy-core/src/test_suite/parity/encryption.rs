//! Encryption parity between caller-selected backends on the same seeds. By the
//! sampling laws of [`poulpy_hal::api`], modules of the same PRNG draw the same
//! values from a seed, so the pair is compared directly.
use super::{ParityBackend, ParityShapes, poisoned_scratch, unnormalized_twin};
use crate::{
    ComponentNoise, Distribution, GetDistribution, GetDistributionMut, Noise,
    api::*,
    layouts::*,
    oep::{DecompressionImpl, DecryptionImpl, EncryptionImpl, GLWENormalizeImpl, PreparationImpl},
};
use poulpy_hal::{
    api::{VecZnxAddAssign, VecZnxCopy, VecZnxFillUniformSource},
    layouts::*,
    oep::*,
    source::Source,
    test_suite::TestParams,
};

/// Capabilities needed by the complete encryption/decryption composition suite.
pub trait EncryptionParityBackend<Rg: Ring = Standard>:
    ParityBackend<Rg>
    + EncryptionImpl<Rg>
    + DecompressionImpl<Rg>
    + DecryptionImpl<Rg>
    + GLWENormalizeImpl<Rg>
    + PreparationImpl<Rg>
    + HalModuleImpl
    + HalVecZnxImpl<Rg>
    + HalVecZnxBigImpl<Rg>
    + HalVecZnxDftImpl<Rg>
    + HalSvpImpl<Rg>
    + HalVmpImpl<Rg>
    + HalCnvImpl<Rg>
{
}
impl<B, Rg: Ring> EncryptionParityBackend<Rg> for B where
    B: ParityBackend<Rg>
        + EncryptionImpl<Rg>
        + DecompressionImpl<Rg>
        + DecryptionImpl<Rg>
        + GLWENormalizeImpl<Rg>
        + PreparationImpl<Rg>
        + HalModuleImpl
        + HalVecZnxImpl<Rg>
        + HalVecZnxBigImpl<Rg>
        + HalVecZnxDftImpl<Rg>
        + HalSvpImpl<Rg>
        + HalVmpImpl<Rg>
        + HalCnvImpl<Rg>
{
}

#[derive(PartialEq, Eq)]
pub(crate) struct Snapshot {
    pub(crate) label: &'static str,
    pub(crate) metadata: Vec<usize>,
    pub(crate) bytes: Vec<u8>,
}

impl std::fmt::Debug for Snapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Snapshot")
            .field("label", &self.label)
            .field("metadata", &self.metadata)
            .field("bytes", &self.bytes.len())
            .finish()
    }
}
/// The noises every secret-key encryption is compared under: the drawn one, and a rounding of one bit more than a
/// limb of `base2k` bits.
pub(crate) fn parity_noises(base2k: usize) -> [Noise; 2] {
    [Noise::ENCRYPTION, Noise::Rounding { bits: base2k + 1 }]
}

/// Asserts the estimate of a secret-key encryption whose error `noise` makes.
pub(crate) fn assert_fresh_noise(value: &impl LWEInfos, noise: Noise) {
    let variance = noise.variance();
    assert_noise(value, variance);
    let estimate = value.noise().unwrap();
    assert_eq!(estimate.body().variance(), variance);
    assert!(estimate.masks().iter().all(|component| component.variance() == 0.0));
}

fn assert_noise(value: &impl LWEInfos, variance: f64) {
    let metadata = value.noise().expect("encryption must record its provenance");
    assert_eq!(metadata.parties(), 1);
    assert_eq!(metadata.secret_distribution().base(), Distribution::TernaryProb(2.0 / 3.0));
    assert_eq!(metadata.secret_distribution().parties(), 1);
    assert_eq!(metadata.precision(), value.k());
    assert!((metadata.phase_noise(value.n().as_usize()).variance() - variance).abs() <= variance * 1e-12);
}

/// The snapshot of `value`, with the estimate its label calls for: `noise` makes the error of the secret-key
/// encryptions and of the public key the others encrypt under.
pub(crate) fn snapshot_glwe<B: Backend, G: GLWEToBackendRef<B, Rg>, Rg: Ring>(
    label: &'static str,
    value: &G,
    noise: Noise,
) -> Snapshot {
    let view = value.to_backend_ref();
    if label == "encrypt_pk" || label == "encrypt_zero_pk" {
        let (rank, n) = (view.rank().as_usize() as f64, view.n().as_usize());
        let sigma2 = crate::DEFAULT_SIGMA_XE.powi(2);
        // The body carries the key's error through the ephemeral products of the ring, and a draw; the phase folds
        // the masks at weight `n`.
        let body = rank * Rg::product_moments(n).weight * (2.0 / 3.0) * noise.variance() + sigma2;
        assert_noise(&view, body + rank * n as f64 * (2.0 / 3.0) * sigma2);
        let estimate = LWEInfos::noise(&view).unwrap();
        assert_eq!(estimate.rank(), view.rank().as_usize());
        assert!((estimate.body().variance() - body).abs() <= body * 1e-12);
        assert!(estimate.masks().iter().all(|component| component.variance() == sigma2));
    } else if label.contains("encrypt") || label == "public_key_generate" {
        assert_fresh_noise(&view, noise);
        assert_eq!(LWEInfos::noise(&view).unwrap().rank(), view.rank().as_usize());
    }
    let mut bytes = vec![0; view.data.n() * view.data.cols() * view.data.size() * size_of::<i64>()];
    B::copy_view_to_host(view.data.data(), &mut bytes);
    ComponentNoise::write_optional(view.noise().as_ref(), &mut bytes).unwrap();
    Snapshot {
        label,
        metadata: vec![
            view.n().as_usize(),
            view.base2k().as_usize(),
            view.k().as_usize(),
            view.rank().as_usize(),
        ],
        bytes,
    }
}
fn poison_glwe<B: Backend, G: GLWEToBackendMut<B, Rg>, Rg: Ring>(value: &mut G) {
    let mut view = value.to_backend_mut();
    let bytes = B::len_bytes_mut(view.data.data_mut());
    B::copy_host_to_view(view.data.data_mut(), &vec![0xA5; bytes]);
}
fn poison_glwe_compressed<B: Backend, G: GLWECompressedToBackendMut<B, Rg>, Rg: Ring>(value: &mut G) {
    let mut view = value.to_backend_mut();
    let bytes = B::len_bytes_mut(view.data.data_mut());
    B::copy_host_to_view(view.data.data_mut(), &vec![0xA5; bytes]);
}
fn poison_lwe<B: Backend, G: LWEToBackendMut<B, Rg>, Rg: Ring>(value: &mut G) {
    let mut view = value.to_backend_mut();
    let body_bytes = B::len_bytes_mut(view.body.data_mut());
    B::copy_host_to_view(view.body.data_mut(), &vec![0xA5; body_bytes]);
    let mask_bytes = B::len_bytes_mut(view.mask.data_mut());
    B::copy_host_to_view(view.mask.data_mut(), &vec![0xA5; mask_bytes]);
}
pub(crate) fn source_snapshot(label: &'static str, e: &mut Source, a: &mut Source) -> Snapshot {
    Snapshot {
        label,
        metadata: vec![],
        bytes: [
            e.new_public_seed().as_bytes().as_slice(),
            a.new_public_seed().as_bytes().as_slice(),
        ]
        .concat(),
    }
}
pub(crate) fn secret<B: EncryptionParityBackend<Rg>, Rg: Ring>(
    module: &Module<B>,
    n: usize,
    rank: usize,
) -> BackendGLWESecret<B, Rg> {
    let mut secret = module.glwe_secret_alloc_from_infos(&GLWESecretLayout {
        n: n.into(),
        rank: (rank as u32).into(),
    });
    let data: Vec<i64> = (0..n * rank).map(|i| (i % 3) as i64 - 1).collect();
    let mut view = GLWESecretToBackendMut::<B, Rg>::to_backend_mut(&mut secret);
    B::copy_host_to_view(view.data.data_mut(), bytemuck::cast_slice(&data));
    drop(view);
    *secret.dist_mut() = Distribution::TernaryProb(2.0 / 3.0);
    secret
}

/// GLWE masks, secret/public-key encryption, compressed encryption and decryption.
pub fn test_glwe_encryption_parity<BR: EncryptionParityBackend<Rg>, BT: EncryptionParityBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    reference: &Module<BR>,
    tested: &Module<BT>,
) {
    fn run<B: EncryptionParityBackend<Rg>, Rg: Ring>(
        module: &Module<B>,
        n: usize,
        base2k: usize,
        rank: usize,
        k: usize,
        noise: Noise,
    ) -> Vec<Snapshot> {
        let infos = GLWELayout {
            n: (n as u32).into(),
            base2k: (base2k as u32).into(),
            k: (k as u32).into(),
            rank: (rank as u32).into(),
        };

        let sk = secret(module, n, rank);
        let mut skp = module.glwe_secret_prepared_alloc_from_infos(&sk);
        module.glwe_secret_prepare(&mut skp, &sk);
        let mut pt = module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
            n: infos.n,
            base2k: infos.base2k,
            k: (k as u32 - 1).into(),
        });
        module.vec_znx_fill_uniform_source(
            base2k,
            pt.k().as_usize(),
            &mut poulpy_hal::test_suite::vec_znx_backend_mut::<B, Rg>(&mut pt.data),
            0,
            &mut Source::new([67; 32]),
        );
        let mut out = module.glwe_alloc_from_infos(&infos);
        let mut results = Vec::new();
        let mut e = Source::new([71; 32]);
        let mut a = Source::new([73; 32]);
        poison_glwe::<B, _, Rg>(&mut out);
        module.glwe_encrypt_sk(
            &mut out,
            &pt,
            &skp,
            noise,
            &mut e,
            &mut a,
            &mut poisoned_scratch::<B>(module.glwe_encrypt_sk_tmp_bytes(&infos)).arena(),
        );
        results.push(snapshot_glwe::<B, _, Rg>("encrypt_sk", &out, noise));
        results.push(source_snapshot("encrypt_sk_sources", &mut e, &mut a));
        let mut with_mask = module.glwe_alloc_from_infos(&infos);
        poison_glwe::<B, _, Rg>(&mut with_mask);
        module.glwe_fill_mask_from_seed(&mut with_mask, [73; 32].into());
        module.glwe_encrypt_sk_with_mask(
            &mut with_mask,
            &pt,
            &skp,
            noise,
            &mut Source::new([71; 32]),
            &mut poisoned_scratch::<B>(module.glwe_encrypt_sk_tmp_bytes(&infos)).arena(),
        );
        assert_eq!(
            snapshot_glwe::<B, _, Rg>("encrypt_sk", &with_mask, noise),
            snapshot_glwe::<B, _, Rg>("encrypt_sk", &out, noise),
            "caller-filled masks must produce the same ciphertext"
        );
        let mut have = module.glwe_plaintext_alloc_from_infos(&infos);
        poison_glwe::<B, _, Rg>(&mut have);
        module.glwe_decrypt(
            &out,
            &mut have,
            &skp,
            &mut poisoned_scratch::<B>(module.glwe_decrypt_tmp_bytes(&infos)).arena(),
        );
        results.push(snapshot_glwe::<B, _, Rg>("decrypt", &have, noise));
        let mut twin = module.glwe_alloc_from_infos(&infos);
        unnormalized_twin::<B, B, Rg>(&out, &mut twin);
        let mut have_twin = module.glwe_plaintext_alloc_from_infos(&infos);
        module.glwe_decrypt(
            &twin,
            &mut have_twin,
            &skp,
            &mut poisoned_scratch::<B>(module.glwe_decrypt_tmp_bytes(&infos)).arena(),
        );
        assert!(
            snapshot_glwe::<B, _, Rg>("decrypt", &have_twin, noise).bytes == results.last().unwrap().bytes,
            "glwe_decrypt, unnormalized operand"
        );
        // The mask phase is the decryption without the body: of the ciphertext's
        // mask in place and of an allocated copy; the unnormalized twin's is rejected.
        let mut phase = module.glwe_alloc_from_infos(&GLWELayout { rank: Rank(0), ..infos });
        GLWEToBackendMut::<B, Rg>::set_noise(
            &mut phase,
            Some(crate::ComponentNoise::from_secret_at(*sk.dist(), infos.k, 0)),
        );
        poison_glwe::<B, _, Rg>(&mut phase);
        let mask_scratch = || poisoned_scratch::<B>(module.glwe_mask_inner_product_tmp_bytes(&infos));
        module.glwe_mask_inner_product(&mut phase, &out, &skp, &mut mask_scratch().arena());
        assert!(phase.noise().is_none());
        results.push(snapshot_glwe::<B, _, Rg>("mask_inner_product", &phase, noise));
        let mut mask = module.glwe_mask_alloc_from_infos(&infos);
        for j in 0..rank {
            module.vec_znx_copy(
                &mut poulpy_hal::test_suite::vec_znx_backend_mut::<B, Rg>(mask.data_mut()),
                j,
                &poulpy_hal::test_suite::vec_znx_backend_ref::<B, Rg>(out.data()),
                j + 1,
            );
        }
        let mut other = module.glwe_plaintext_alloc_from_infos(&infos);
        module.glwe_mask_inner_product(&mut other, &mask, &skp, &mut mask_scratch().arena());
        assert!(
            snapshot_glwe::<B, _, Rg>("mask_inner_product", &other, noise).bytes == results.last().unwrap().bytes,
            "glwe_mask_inner_product, allocated mask"
        );
        let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            module.glwe_mask_inner_product(&mut other, &twin, &skp, &mut mask_scratch().arena());
        }));
        assert!(rejected.is_err(), "glwe_mask_inner_product accepted an unnormalized mask");
        module.vec_znx_add_assign(
            &mut poulpy_hal::test_suite::vec_znx_backend_mut::<B, Rg>(&mut phase.data),
            0,
            &poulpy_hal::test_suite::vec_znx_backend_ref::<B, Rg>(out.data()),
            0,
        );
        module.glwe_normalize_assign(
            &mut phase,
            &mut poisoned_scratch::<B>(module.glwe_normalize_tmp_bytes()).arena(),
        );
        assert!(
            snapshot_glwe::<B, _, Rg>("decrypt", &phase, noise).bytes == snapshot_glwe::<B, _, Rg>("decrypt", &have, noise).bytes,
            "glwe_mask_inner_product plus the body"
        );
        poison_glwe::<B, _, Rg>(&mut out);
        module.glwe_encrypt_zero_sk(
            &mut out,
            &skp,
            noise,
            &mut e,
            &mut a,
            &mut poisoned_scratch::<B>(module.glwe_encrypt_sk_tmp_bytes(&infos)).arena(),
        );
        results.push(snapshot_glwe::<B, _, Rg>("encrypt_zero_sk", &out, noise));
        results.push(source_snapshot("encrypt_zero_sk_sources", &mut e, &mut a));

        for gap in [0, 1, base2k, 3 * base2k] {
            let pk_infos = GLWELayout {
                k: TorusPrecision(infos.k.0 + gap as u32),
                ..infos
            };
            let mut wide_pt = module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
                n: infos.n,
                base2k: infos.base2k,
                k: TorusPrecision(pk_infos.k.0 + base2k as u32),
            });
            module.vec_znx_fill_uniform_source(
                base2k,
                wide_pt.k().as_usize(),
                &mut poulpy_hal::test_suite::vec_znx_backend_mut::<B, Rg>(&mut wide_pt.data),
                0,
                &mut Source::new([68; 32]),
            );
            for compressed in [false, true] {
                let mut pk = module.glwe_public_key_alloc_from_infos(&pk_infos);
                for l in 0..pk.rank().as_usize() {
                    poison_glwe::<B, _, Rg>(&mut GLWEPublicKeyAtViewMut::<B, Rg>::at_view_mut(&mut pk, l));
                }
                if compressed {
                    let mut pk_compressed = module.glwe_public_key_compressed_alloc_from_infos(&pk_infos);
                    module.glwe_public_key_compressed_generate(
                        &mut pk_compressed,
                        &skp,
                        noise,
                        [89; 32].into(),
                        &mut e,
                        &mut poisoned_scratch::<B>(module.glwe_public_key_compressed_generate_tmp_bytes(&pk_infos)).arena(),
                    );
                    module.glwe_public_key_decompress(&mut pk, &pk_compressed);
                } else {
                    module.glwe_public_key_generate(
                        &mut pk,
                        &skp,
                        noise,
                        &mut e,
                        &mut a,
                        &mut poisoned_scratch::<B>(module.glwe_public_key_generate_tmp_bytes(&pk_infos)).arena(),
                    );
                }
                for l in 0..pk.rank().as_usize() {
                    results.push(snapshot_glwe::<B, _, Rg>(
                        "public_key_generate",
                        &GLWEPublicKeyAtViewRef::<B, Rg>::at_view(&pk, l),
                        noise,
                    ));
                }
                results.push(source_snapshot("public_key_generate_sources", &mut e, &mut a));
                assert_eq!(pk.dist(), sk.dist());
                let mut pkp = module.glwe_public_key_prepared_alloc_from_infos(&pk);
                module.glwe_public_key_prepare(
                    &mut pkp,
                    &pk,
                    &mut poisoned_scratch::<B>(module.glwe_public_key_prepare_tmp_bytes(&pk_infos)).arena(),
                );
                assert_eq!(pkp.dist(), pk.dist());
                assert_eq!(pkp.noise(), pk.noise());
                poison_glwe::<B, _, Rg>(&mut out);
                module.glwe_encrypt_pk(
                    &mut out,
                    &wide_pt,
                    &pkp,
                    &mut e,
                    &mut a,
                    &mut poisoned_scratch::<B>(module.glwe_encrypt_pk_tmp_bytes(&infos, &pkp)).arena(),
                );
                results.push(snapshot_glwe::<B, _, Rg>(
                    if gap == 0 { "encrypt_pk" } else { "pk_reduced" },
                    &out,
                    noise,
                ));
                results.push(source_snapshot("encrypt_pk_sources", &mut e, &mut a));
                poison_glwe::<B, _, Rg>(&mut out);
                module.glwe_encrypt_zero_pk(
                    &mut out,
                    &pkp,
                    &mut e,
                    &mut a,
                    &mut poisoned_scratch::<B>(module.glwe_encrypt_pk_tmp_bytes(&infos, &pkp)).arena(),
                );
                results.push(snapshot_glwe::<B, _, Rg>(
                    if gap == 0 { "encrypt_zero_pk" } else { "pk_zero_reduced" },
                    &out,
                    noise,
                ));
                results.push(source_snapshot("encrypt_zero_pk_sources", &mut e, &mut a));
            }
        }
        let mut compressed = module.glwe_compressed_alloc_from_infos(&infos);
        poison_glwe_compressed::<B, _, Rg>(&mut compressed);
        module.glwe_compressed_encrypt_sk(
            &mut compressed,
            &pt,
            &skp,
            noise,
            [79; 32].into(),
            &mut e,
            &mut poisoned_scratch::<B>(module.glwe_compressed_encrypt_sk_tmp_bytes(&infos)).arena(),
        );
        poison_glwe::<B, _, Rg>(&mut out);
        module.glwe_decompress(&mut out, &compressed);
        results.push(snapshot_glwe::<B, _, Rg>("compressed_encrypt_sk", &out, noise));
        results.push(source_snapshot("compressed_sources", &mut e, &mut a));
        poison_glwe_compressed::<B, _, Rg>(&mut compressed);
        module.glwe_compressed_encrypt_zero_sk(
            &mut compressed,
            &skp,
            noise,
            [79; 32].into(),
            &mut e,
            &mut poisoned_scratch::<B>(module.glwe_compressed_encrypt_sk_tmp_bytes(&infos)).arena(),
        );
        let mut zero = module.glwe_alloc_from_infos(&infos);
        poison_glwe::<B, _, Rg>(&mut zero);
        module.glwe_decompress(&mut zero, &compressed);
        results.push(snapshot_glwe::<B, _, Rg>("compressed_encrypt_zero_sk", &zero, noise));
        results.push(source_snapshot("compressed_zero_sources", &mut e, &mut a));
        assert!(out.noise().is_some());
        let previous_metadata = out.noise();
        module.glwe_fill_mask_from_seed(&mut out, [83; 32].into());
        assert!(out.noise().is_none());
        results.push(snapshot_glwe::<B, _, Rg>("mask_seed", &out, noise));
        GLWEToBackendMut::<B, Rg>::set_noise(&mut out, previous_metadata);
        module.glwe_fill_mask_from_source(&mut out, &mut a);
        assert!(out.noise().is_none());
        results.push(snapshot_glwe::<B, _, Rg>("mask_source", &out, noise));
        results.push(source_snapshot("mask_sources", &mut e, &mut a));
        results
    }
    let base2k = params.base2k.min(12);
    for &rank in &shapes.ranks {
        for k in [3 * base2k, 4 * base2k - 1, 4 * base2k + 1] {
            for noise in parity_noises(base2k) {
                assert_eq!(
                    run(reference, params.n, base2k, rank, k, noise),
                    run(tested, params.n, base2k, rank, k, noise),
                    "GLWE encryption rank={rank} k={k} noise={noise:?}"
                );
            }
        }
    }
}

/// A fresh secret-key GLWE encryption and the `lwe_matrix_decrypt` of its
/// `glwe_expand_lwe_matrix` expansion, equal on both backends; standard ring
/// only, as the LWE conversions are.
pub fn test_lwe_matrix_decrypt_parity<BR, BT>(
    params: &TestParams,
    shapes: &ParityShapes,
    reference: &Module<BR>,
    tested: &Module<BT>,
) where
    BR: EncryptionParityBackend,
    BT: EncryptionParityBackend,
    Module<BR>: GLWEExpandLWEMatrix<BR>,
    Module<BT>: GLWEExpandLWEMatrix<BT>,
{
    fn run<B>(module: &Module<B>, n: usize, base2k: usize, rank: usize, k: usize) -> Vec<Snapshot>
    where
        B: EncryptionParityBackend,
        Module<B>: GLWEExpandLWEMatrix<B>,
    {
        let infos = GLWELayout {
            n: (n as u32).into(),
            base2k: (base2k as u32).into(),
            k: (k as u32).into(),
            rank: (rank as u32).into(),
        };
        let sk = secret(module, n, rank);
        let mut skp = module.glwe_secret_prepared_alloc_from_infos(&sk);
        module.glwe_secret_prepare(&mut skp, &sk);
        let mut pt = module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
            n: infos.n,
            base2k: infos.base2k,
            k: (k as u32 - 1).into(),
        });
        module.vec_znx_fill_uniform_source(
            base2k,
            pt.k().as_usize(),
            &mut poulpy_hal::test_suite::vec_znx_backend_mut::<B, Standard>(&mut pt.data),
            0,
            &mut Source::new([67; 32]),
        );
        let mut out = module.glwe_alloc_from_infos(&infos);
        let mut e = Source::new([71; 32]);
        let mut a = Source::new([73; 32]);
        poison_glwe::<B, _, Standard>(&mut out);
        module.glwe_encrypt_sk(
            &mut out,
            &pt,
            &skp,
            Noise::ENCRYPTION,
            &mut e,
            &mut a,
            &mut poisoned_scratch::<B>(module.glwe_encrypt_sk_tmp_bytes(&infos)).arena(),
        );
        let mut results = vec![
            snapshot_glwe::<B, _, Standard>("encrypt_sk", &out, Noise::ENCRYPTION),
            source_snapshot("encrypt_sk_sources", &mut e, &mut a),
        ];
        let mut lsk = module.lwe_secret_alloc((n * rank).into());
        let data: Vec<i64> = (0..n * rank).map(|i| (i % 3) as i64 - 1).collect();
        {
            let mut view = LWESecretToBackendMut::<B>::to_backend_mut(&mut lsk);
            B::copy_host_to_view(view.data.data_mut(), bytemuck::cast_slice(&data));
        }
        *lsk.dist_mut() = *sk.dist();
        for rows in [1, n] {
            let layout = LWEMatrixLayout {
                rows,
                n: (n * rank).into(),
                base2k: infos.base2k,
                k: infos.k,
            };
            let mut matrix = module.lwe_matrix_alloc_from_infos(&layout);
            module.glwe_expand_lwe_matrix(
                &mut matrix,
                &out,
                &mut poisoned_scratch::<B>(module.glwe_expand_lwe_matrix_tmp_bytes(&layout, &infos)).arena(),
            );
            let mut plain = module.glwe_plaintext_alloc_from_infos(&infos);
            poison_glwe::<B, _, Standard>(&mut plain);
            module.lwe_matrix_decrypt(
                &matrix,
                &mut plain,
                &lsk,
                &mut poisoned_scratch::<B>(module.lwe_matrix_decrypt_tmp_bytes(&layout)).arena(),
            );
            results.push(snapshot_glwe::<B, _, Standard>("matrix_decrypt", &plain, Noise::ENCRYPTION));
        }
        results
    }
    let base2k = params.base2k.min(12);
    for &rank in &shapes.ranks {
        for k in [3 * base2k, 4 * base2k - 1, 4 * base2k + 1] {
            assert_eq!(
                run(reference, params.n, base2k, rank, k),
                run(tested, params.n, base2k, rank, k),
                "LWE matrix decryption rank={rank} k={k}"
            );
        }
    }
}

fn snapshot_lwe<B: Backend, G: LWEToBackendRef<B, Rg>, Rg: Ring>(label: &'static str, value: &G, noise: Noise) -> Snapshot {
    let view = LWEToBackendRef::<B, Rg>::to_backend_ref(value);
    if label == "lwe_encrypt_sk" {
        assert_fresh_noise(&view, noise);
        assert_eq!(LWEInfos::noise(&view).unwrap().rank(), view.n().as_usize());
    }
    let mut bytes = vec![0; view.body.n() * view.body.cols() * view.body.size() * size_of::<i64>()];
    B::copy_view_to_host(view.body.data(), &mut bytes);
    let mut mask = vec![0; view.mask.n() * view.mask.cols() * view.mask.size() * size_of::<i64>()];
    B::copy_view_to_host(view.mask.data(), &mut mask);
    bytes.extend(mask);
    Snapshot {
        label,
        metadata: vec![view.n().as_usize(), view.base2k().as_usize(), view.k().as_usize()],
        bytes,
    }
}

/// LWE encryption/decryption and masks use explicit source-consumption checks.
pub fn test_lwe_encryption_parity<BR: EncryptionParityBackend<Rg>, BT: EncryptionParityBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    _shapes: &ParityShapes,
    reference: &Module<BR>,
    tested: &Module<BT>,
) {
    fn run<B: EncryptionParityBackend<Rg>, Rg: Ring>(
        module: &Module<B>,
        n: usize,
        base2k: usize,
        k: usize,
        noise: Noise,
    ) -> Vec<Snapshot> {
        let infos = LWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
        };
        let mut sk = module.lwe_secret_alloc(n.into());
        {
            let mut view = LWESecretToBackendMut::<B, Rg>::to_backend_mut(&mut sk);
            let data: Vec<i64> = (0..n).map(|i| (i % 3) as i64 - 1).collect();
            B::copy_host_to_view(view.data.data_mut(), bytemuck::cast_slice(&data));
        }
        *sk.dist_mut() = Distribution::TernaryProb(2.0 / 3.0);
        let mut pt = module.lwe_plaintext_alloc(base2k.into(), k.into());
        {
            let mut view = LWEPlaintextToBackendMut::<B, Rg>::to_backend_mut(&mut pt);
            module.vec_znx_fill_uniform_source(base2k, k, &mut view.data, 0, &mut Source::new([89; 32]));
        }
        let mut out = module.lwe_alloc_from_infos(&infos);
        let mut e = Source::new([97; 32]);
        let mut a = Source::new([101; 32]);
        poison_lwe::<B, _, Rg>(&mut out);
        module.lwe_encrypt_sk(
            &mut out,
            &pt,
            &sk,
            noise,
            &mut e,
            &mut a,
            &mut poisoned_scratch::<B>(module.lwe_encrypt_sk_tmp_bytes(&infos)).arena(),
        );
        let mut results = vec![
            snapshot_lwe::<B, _, Rg>("lwe_encrypt_sk", &out, noise),
            source_snapshot("lwe_sources", &mut e, &mut a),
        ];
        let mut have = module.lwe_plaintext_alloc(base2k.into(), k.into());
        {
            let mut view = LWEPlaintextToBackendMut::<B, Rg>::to_backend_mut(&mut have);
            let bytes = B::len_bytes_mut(view.data.data_mut());
            B::copy_host_to_view(view.data.data_mut(), &vec![0xA5; bytes]);
        }
        module.lwe_decrypt(
            &out,
            &mut have,
            &sk,
            &mut poisoned_scratch::<B>(module.lwe_decrypt_tmp_bytes(&infos)).arena(),
        );
        let view = LWEPlaintextToBackendRef::<B, Rg>::to_backend_ref(&have);
        let mut bytes = vec![0; view.data.n() * view.data.cols() * view.data.size() * size_of::<i64>()];
        B::copy_view_to_host(view.data.data(), &mut bytes);
        results.push(Snapshot {
            label: "lwe_decrypt",
            metadata: vec![view.base2k().as_usize(), view.k().as_usize()],
            bytes,
        });
        assert!(out.noise().is_some());
        let previous_metadata = out.noise();
        module.lwe_fill_mask_from_seed(base2k, &mut out, [103; 32].into());
        assert!(out.noise().is_none());
        results.push(snapshot_lwe::<B, _, Rg>("lwe_mask_seed", &out, noise));
        LWEToBackendMut::<B, Rg>::set_noise(&mut out, previous_metadata);
        module.lwe_fill_mask_from_source(base2k, &mut out, &mut a);
        assert!(out.noise().is_none());
        results.push(snapshot_lwe::<B, _, Rg>("lwe_mask_source", &out, noise));
        results.push(source_snapshot("lwe_mask_sources", &mut e, &mut a));
        // LWECompressed has a public decompressor but no compressed encrypt
        // operation. Stage its canonical body and seed explicitly on each backend.
        let mut compact = module.lwe_compressed_alloc_from_infos(&infos);
        compact.seed = [107; 32].into();
        let mut body: Vec<i64> = (0..infos.size()).map(|i| i as i64 + 1).collect();
        let pad = (base2k - k % base2k) % base2k;
        *body.last_mut().unwrap() &= !0i64 << pad;
        B::copy_from_host(compact.data.data_mut(), bytemuck::cast_slice(&body));
        let mut before = vec![0; B::len_bytes(compact.data.data())];
        B::copy_to_host(compact.data.data(), &mut before);
        let statement = crate::layouts::Statement::from(&b"statement"[..]);
        compact.set_statement(Some(statement.clone()));
        out.set_statement(Some(crate::layouts::Statement::from(&b"stale"[..])));
        module.lwe_decompress(&mut out, &compact);
        assert_eq!(out.statement(), Some(&statement));
        results.push(snapshot_lwe::<B, _, Rg>("lwe_decompress", &out, noise));
        let mut after = vec![0; B::len_bytes(compact.data.data())];
        B::copy_to_host(compact.data.data(), &mut after);
        assert!(after == before, "lwe_decompress changed its source");
        assert_eq!(compact.seed, [107; 32].into());
        results
    }
    let b = params.base2k.min(12);
    for n in [8, reference.n()] {
        for k in [3 * b, 4 * b - 1, 4 * b + 1] {
            for noise in parity_noises(b) {
                assert_eq!(
                    run(reference, n, b, k, noise),
                    run(tested, n, b, k, noise),
                    "LWE encryption n={n} k={k} noise={noise:?}"
                );
            }
        }
    }
}

/// Registers encryption parity for a caller-selected comparison and tested backend.
///
/// The pair is compared on the same seeds. No comparison backend is fixed by
/// this suite. Sampling distributions are validated separately.
///
/// `params` is optional and defaults to degree 256 with radix 12. Callers may
/// select another supported degree. The comparison module has the size of
/// `params`, and the tested module that of the optional `test_size`, the size of
/// `params` by default.
/// The ring-generic entries run on `ring`, optional and `::poulpy_hal::layouts::Standard` by default; the form
/// without `ring` also runs the LWE-matrix decryption case, which needs standard-ring operands for
/// `glwe_expand_lwe_matrix`, so that a pair registered on both rings runs it once.
#[macro_export]
macro_rules! core_encryption_parity_test_suite {
    (mod $name:ident, backend_ref = $backend_ref:ty, backend_test = $backend_test:ty $(,)?) => {
        $crate::core_encryption_parity_test_suite!(
            mod $name,
            backend_ref = $backend_ref,
            backend_test = $backend_test,
            params = ::poulpy_hal::test_suite::TestParams { size: 256, n: 256, base2k: 12 },
        );
    };
    (
        mod $name:ident,
        backend_ref = $backend_ref:ty,
        backend_test = $backend_test:ty,
        params = $params:expr
        $(, test_size = $test_size:expr)? $(,)?
    ) => {
        mod $name {
            $crate::core_encryption_parity_test_suite!(
                @ring_tests backend_ref = $backend_ref,
                backend_test = $backend_test,
                ring = ::poulpy_hal::layouts::Standard,
                params = $params
                $(, test_size = $test_size)?
            );

            #[test]
            fn lwe_key_encryption() {
                use ::poulpy_hal::{layouts::Module, test_suite::TestParams};
                use $crate::test_suite::parity::{ParityShapes, test_lwe_key_encryption_parity};
                let params: TestParams = $params;
                let reference = Module::<$backend_ref>::new(params.size as u64);
                let tested = Module::<$backend_test>::new({
                    #[allow(unused_mut)]
                    let mut size = params.size;
                    $( size = $test_size; )?
                    size
                } as u64);
                test_lwe_key_encryption_parity(&params, &ParityShapes::default(), &reference, &tested);
            }
            #[test]
            fn lwe_matrix_decrypt() {
                use ::poulpy_hal::{layouts::Module, test_suite::TestParams};
                use $crate::test_suite::parity::{ParityShapes, test_lwe_matrix_decrypt_parity};
                let params: TestParams = $params;
                let reference = Module::<$backend_ref>::new(params.size as u64);
                let tested = Module::<$backend_test>::new({
                    #[allow(unused_mut)]
                    let mut size = params.size;
                    $( size = $test_size; )?
                    size
                } as u64);
                test_lwe_matrix_decrypt_parity(&params, &ParityShapes::default(), &reference, &tested);
            }
        }
    };
    (
        mod $name:ident,
        backend_ref = $backend_ref:ty,
        backend_test = $backend_test:ty,
        ring = $ring:ty,
        params = $params:expr
        $(, test_size = $test_size:expr)? $(,)?
    ) => {
        mod $name {
            $crate::core_encryption_parity_test_suite!(
                @ring_tests backend_ref = $backend_ref,
                backend_test = $backend_test,
                ring = $ring,
                params = $params
                $(, test_size = $test_size)?
            );
        }
    };
    (
        @ring_tests backend_ref = $backend_ref:ty,
        backend_test = $backend_test:ty,
        ring = $ring:ty,
        params = $params:expr
        $(, test_size = $test_size:expr)?
    ) => {
        #[test]
        fn glwe_encrypt_degree_mismatch() {
            $crate::test_suite::encryption::test_glwe_encrypt_degree_mismatch::<$backend_test, $ring>();
        }

        #[test]
        fn glwe_decrypt_degree_mismatch() {
            $crate::test_suite::decryption::test_glwe_decrypt_degree_mismatch::<$backend_test, $ring>();
        }

        #[test]
        fn glwe_encryption() {
            use ::poulpy_hal::{layouts::Module, test_suite::TestParams};
            use $crate::test_suite::parity::{ParityShapes, test_glwe_encryption_parity};
            let params: TestParams = $params;
            let reference = Module::<$backend_ref>::new(params.size as u64);
            let tested = Module::<$backend_test>::new({
                #[allow(unused_mut)]
                let mut size = params.size;
                $( size = $test_size; )?
                size
            } as u64);
            test_glwe_encryption_parity::<_, _, $ring>(&params, &ParityShapes::default(), &reference, &tested);
        }

        #[test]
        fn key_encryption() {
            use ::poulpy_hal::{layouts::Module, test_suite::TestParams};
            use $crate::test_suite::parity::{ParityShapes, test_key_encryption_parity};
            let params: TestParams = $params;
            let reference = Module::<$backend_ref>::new(params.size as u64);
            let tested = Module::<$backend_test>::new({
                #[allow(unused_mut)]
                let mut size = params.size;
                $( size = $test_size; )?
                size
            } as u64);
            test_key_encryption_parity::<_, _, $ring>(&params, &ParityShapes::default(), &reference, &tested);
        }

        #[test]
        fn lwe_encryption() {
            use ::poulpy_hal::{layouts::Module, test_suite::TestParams};
            use $crate::test_suite::parity::{ParityShapes, test_lwe_encryption_parity};
            let params: TestParams = $params;
            let reference = Module::<$backend_ref>::new(params.size as u64);
            let tested = Module::<$backend_test>::new({
                #[allow(unused_mut)]
                let mut size = params.size;
                $( size = $test_size; )?
                size
            } as u64);
            test_lwe_encryption_parity::<_, _, $ring>(&params, &ParityShapes::default(), &reference, &tested);
        }
    };
}
