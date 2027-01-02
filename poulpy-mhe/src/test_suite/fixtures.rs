use poulpy_core::{
    Distribution, GLWEDecrypt, GLWEEncryptSk, GetDistribution, GetDistributionMut,
    api::{GLWEPublicKeyPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{
        Base2K, Dnum, Dsize, GGLWELayout, GGSWLayout, GLWE, GLWEAlloc, GLWEInfos, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc,
        GLWEPublicKey, GLWEPublicKeyAlloc, GLWEPublicKeyPrepared, GLWESecret, GLWESecretAlloc, GLWESecretPrepared, LWEInfos,
        Rank, TorusPrecision, k_digit_of,
    },
    test_suite::refuse_before_scratch,
};
use poulpy_hal::{
    AlignedBuf,
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAddScalarAssign},
    layouts::{
        Backend, HostBackend, HostDataMut, HostDataRef, Module, ReaderFrom, Ring, ScalarZnxAsVecZnxBackendMut,
        ScalarZnxToBackendRef, ScratchArena, ScratchOwned, Standard, WriterTo,
    },
};

use crate::{api::MHEGLWEPublicKeyProtocol, layouts::MHEGLWEPublicKeyShareAlloc};

pub(crate) const BASE2K: Base2K = Base2K(12);
pub(crate) const K: TorusPrecision = TorusPrecision(33);
pub(crate) const RANK: Rank = Rank(2);
pub(crate) const DNUM: Dnum = Dnum(3);
pub(crate) const DSIZE: Dsize = Dsize(1);
pub(crate) const SEEDS: [[u8; 32]; 2] = [[1u8; 32], [2u8; 32]];
pub(crate) const SEED_XE: [u8; 32] = [3u8; 32];
pub(crate) const PARTIES: usize = 3;

/// Galois element of the automorphism key tests.
pub(crate) const P: i64 = -5;

/// Bits of the integer plaintexts of the sharing tests.
pub(crate) const LOG_MESSAGE: usize = 10;
/// Output precision of the shares-to-encryption tests.
pub(crate) const K_OUT: TorusPrecision = TorusPrecision(K.0 + 2 * BASE2K.0);

/// Core's refusal of an unset secret, which every share generation refuses with before any scratch write.
pub(crate) const UNSET_SECRET: &str = "glwe secret distribution is NONE (have you prepared the key?)";

pub(crate) type Secret<BE> = (GLWESecret<AlignedBuf, i64>, GLWESecretPrepared<AlignedBuf, BE>);

pub(crate) fn gglwe_layout<BE: Backend>(module: &Module<BE>) -> GGLWELayout {
    GGLWELayout {
        n: module.n().into(),
        base2k: BASE2K,
        dnum: DNUM,
        k_aux: TorusPrecision(DSIZE.0 * BASE2K.0 + module.log_n() as u32),
        rank_in: RANK,
        rank_out: RANK,
        k_digit: k_digit_of(BASE2K, DSIZE),
        k_offset: TorusPrecision(0),
        stride: 1,
    }
}

/// The GGSW at the rows, digits and precision of [`gglwe_layout`].
pub(crate) fn ggsw_layout<BE: Backend>(module: &Module<BE>) -> GGSWLayout {
    let gglwe = gglwe_layout(module);
    GGSWLayout {
        n: gglwe.n,
        base2k: gglwe.base2k,
        dnum: gglwe.dnum,
        k_aux: gglwe.k_aux,
        rank: RANK,
        k_digit: gglwe.k_digit,
    }
}

pub(crate) fn secret_from_seed<BE>(module: &Module<BE>, seed: [u8; 32]) -> Secret<BE>
where
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: GLWESecretSampling<BE> + GLWESecretPreparedFactory<BE>,
{
    secret_from_seed_at(module, RANK, seed)
}

pub(crate) fn secret_from_seed_at<BE>(module: &Module<BE>, rank: Rank, seed: [u8; 32]) -> Secret<BE>
where
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: GLWESecretSampling<BE> + GLWESecretPreparedFactory<BE>,
{
    let mut sk: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(rank);
    module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut module.source(seed));
    let mut sk_prepared: GLWESecretPrepared<AlignedBuf, BE> = module.glwe_secret_prepared_alloc(rank);
    module.glwe_secret_prepare(&mut sk_prepared, &sk);
    (sk, sk_prepared)
}

/// One secret per party, each from its own seed.
pub(crate) fn party_secrets<BE>(module: &Module<BE>) -> Vec<Secret<BE>>
where
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: GLWESecretSampling<BE> + GLWESecretPreparedFactory<BE>,
{
    (0..PARTIES).map(|i| secret_from_seed(module, [100 + i as u8; 32])).collect()
}

/// One secret-shaped GGLWE message per party, distinct from every party secret.
pub(crate) fn party_messages<BE>(module: &Module<BE>) -> Vec<Secret<BE>>
where
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: GLWESecretSampling<BE> + GLWESecretPreparedFactory<BE>,
{
    (0..PARTIES).map(|i| secret_from_seed(module, [70 + i as u8; 32])).collect()
}

/// The coefficient-wise sum of the secrets of `parties`.
pub(crate) fn secret_sum<BE>(module: &Module<BE>, parties: &[Secret<BE>]) -> GLWESecret<AlignedBuf, i64>
where
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: VecZnxAddScalarAssign<BE>,
{
    let rank = parties[0].0.rank();
    let mut sum: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(rank);
    for (sk, _) in parties {
        for col in 0..rank.as_usize() {
            module.vec_znx_add_scalar_assign(
                1,
                &mut ScalarZnxAsVecZnxBackendMut::<BE>::as_vec_znx_backend_mut(sum.data_mut()),
                col,
                0,
                &ScalarZnxToBackendRef::<BE>::to_backend_ref(sk.data()),
                col,
            );
        }
    }
    sum
}

/// The ideal secret: the sum of the parties' secrets. It is not ternary; the
/// tag only has to be valid, since decryption ignores it.
pub(crate) fn ideal_secret<BE>(module: &Module<BE>, parties: &[Secret<BE>]) -> GLWESecretPrepared<AlignedBuf, BE>
where
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: GLWESecretPreparedFactory<BE> + VecZnxAddScalarAssign<BE>,
{
    let mut sum: GLWESecret<AlignedBuf, i64> = secret_sum(module, parties);
    *sum.dist_mut() = Distribution::TernaryProb(0.5);
    let mut sum_prepared: GLWESecretPrepared<AlignedBuf, BE> = module.glwe_secret_prepared_alloc(sum.rank());
    module.glwe_secret_prepare(&mut sum_prepared, &sum);
    sum_prepared
}

/// The collective public key of `parties` at `layout`: the public key protocol
/// under `SEEDS[0]`, finalized and prepared.
pub(crate) fn collective_public_key<BE>(
    module: &Module<BE>,
    parties: &[Secret<BE>],
    layout: &GLWELayout,
) -> GLWEPublicKeyPrepared<AlignedBuf, BE>
where
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPublicKeyShareAlloc<BE> + MHEGLWEPublicKeyProtocol<BE> + GLWEPublicKeyPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .mhe_glwe_public_key_share_gen_tmp_bytes(layout)
            .max(module.mhe_glwe_public_key_share_finalize_tmp_bytes())
            .max(module.glwe_public_key_prepare_tmp_bytes(layout)),
    );
    let mut acc = module.mhe_glwe_public_key_share_alloc_from_infos(layout);
    let mut share = module.mhe_glwe_public_key_share_alloc_from_infos(layout);
    for (i, (_, sk)) in parties.iter().enumerate() {
        let dst = if i == 0 { &mut acc } else { &mut share };
        let mut source_xe = module.source([40 + i as u8; 32]);
        module.mhe_glwe_public_key_share_gen(dst, sk, SEEDS[0].into(), &mut source_xe, &mut scratch.borrow());
        assert_collective_metadata(dst, 1);
        if i > 0 {
            module.mhe_glwe_public_key_share_aggregate(&mut acc, &share);
        }
        assert_collective_metadata(&acc, i + 1);
        assert_fresh_noise(&acc, (i + 1) as f64 * poulpy_core::DEFAULT_SIGMA_XE.powi(2), layout.k);
        let mut components = vec![0.0; layout.rank.as_usize() + 1];
        components[0] = (i + 1) as f64 * poulpy_core::DEFAULT_SIGMA_XE.powi(2);
        assert_noise_components(&acc, &components);
    }
    let mut encoded = Vec::new();
    acc.write_to(&mut encoded).unwrap();
    let mut decoded = module.mhe_glwe_public_key_share_alloc_from_infos(layout);
    decoded.read_from(&mut encoded.as_slice()).unwrap();
    assert!(decoded == acc);
    assert_collective_metadata(&decoded, parties.len());

    let mut pk: GLWEPublicKey<AlignedBuf, i64> = module.glwe_public_key_alloc_from_infos(layout);
    module.mhe_glwe_public_key_share_finalize(&mut pk, &acc, &mut scratch.borrow());
    assert_collective_metadata(&pk, parties.len());
    assert!(
        pk.dist() == parties[0].0.dist(),
        "the key takes the parties' secret distribution"
    );
    let mut pk_prepared: GLWEPublicKeyPrepared<AlignedBuf, BE> = module.glwe_public_key_prepared_alloc_from_infos(layout);
    module.glwe_public_key_prepare(&mut pk_prepared, &pk, &mut scratch.borrow());
    assert_collective_metadata(&pk_prepared, parties.len());
    assert_fresh_noise(
        &pk_prepared,
        parties.len() as f64 * poulpy_core::DEFAULT_SIGMA_XE.powi(2),
        layout.k,
    );
    pk_prepared
}

pub(crate) fn glwe_layout_at<BE: Backend>(module: &Module<BE>, k: TorusPrecision) -> GLWELayout {
    GLWELayout {
        n: module.n().into(),
        base2k: BASE2K,
        k,
        rank: RANK,
    }
}

/// Signed integers of `log` bits, one per coefficient.
pub(crate) fn bounded_integers<BE: Backend>(module: &Module<BE>, n: usize, log: usize, seed: [u8; 32]) -> Vec<i64> {
    let mut source = module.source(seed);
    (0..n).map(|_| source.next_i64() >> (64 - log)).collect()
}

/// `data` as integers in the top-`k` window of a plaintext at `layout`.
pub(crate) fn integer_plaintext<BE>(module: &Module<BE>, layout: &GLWELayout, data: &[i64]) -> GLWEPlaintext<AlignedBuf, i64>
where
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
{
    let mut pt: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(layout);
    pt.encode_vec_i64(data, layout.k);
    pt
}

/// The integers in the top-`k` window of `pt`.
pub(crate) fn plaintext_integers(pt: &GLWEPlaintext<AlignedBuf, i64>) -> Vec<i64> {
    let mut data = vec![0i64; pt.n().as_usize()];
    pt.decode_vec_i64(&mut data, pt.k());
    data
}

/// The encryption under `sk` of `data` as integers at `layout`.
pub(crate) fn encrypt_integers<BE>(
    module: &Module<BE>,
    layout: &GLWELayout,
    data: &[i64],
    sk: &GLWESecretPrepared<AlignedBuf, BE>,
    scratch: &mut ScratchOwned<BE>,
) -> GLWE<AlignedBuf, i64>
where
    BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: GLWEEncryptSk<BE>,
    ScratchOwned<BE>: ScratchOwnedBorrow<BE>,
{
    let mut ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(layout);
    module.glwe_encrypt_sk(
        &mut ct,
        &integer_plaintext(module, layout, data),
        sk,
        &mut module.source([31u8; 32]),
        &mut module.source([32u8; 32]),
        &mut scratch.borrow(),
    );
    ct
}

/// `ct` decrypts under `sk` to `want`, as integers in its top-`k` window,
/// within `bound`.
pub(crate) fn assert_decrypts_to<BE>(
    module: &Module<BE>,
    ct: &GLWE<AlignedBuf, i64>,
    want: &[i64],
    sk: &GLWESecretPrepared<AlignedBuf, BE>,
    bound: i64,
    scratch: &mut ScratchOwned<BE>,
) where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GLWEDecrypt<BE>,
    ScratchOwned<BE>: ScratchOwnedBorrow<BE>,
{
    let mut pt: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(ct);
    module.glwe_decrypt(ct, &mut pt, sk, &mut scratch.borrow());
    for (got, want) in plaintext_integers(&pt).iter().zip(want) {
        assert!((got - want).abs() <= bound, "decrypted {got}, want {want} within {bound}");
    }
}

/// Checks both correctness and the presence of caller-sized, per-party flooding.
pub(crate) fn assert_flooded_integers(got: &[i64], want: &[i64], sigma: f64, other_variance: f64, bound: i64) {
    assert_eq!(got.len(), want.len());
    let errors: Vec<f64> = got
        .iter()
        .zip(want)
        .map(|(&got, &want)| {
            let error = got - want;
            assert!(error.abs() <= bound, "integer error {error} exceeds {bound}");
            error as f64
        })
        .collect();
    let mean = errors.iter().sum::<f64>() / errors.len() as f64;
    let variance = errors.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / errors.len() as f64;
    let flood_variance = PARTIES as f64 * sigma * sigma;
    assert!(
        variance >= 0.5 * flood_variance && variance <= 2.0 * (flood_variance + other_variance),
        "integer noise variance {variance} outside the expected flooding interval"
    );
}

/// Every field of a plaintext that a refused call must leave alone; the canonical flag is always set on a plaintext and is not stored.
pub(crate) fn plaintext_state(
    pt: &GLWEPlaintext<AlignedBuf, i64>,
) -> (
    poulpy_hal::layouts::VecZnx<AlignedBuf, i64>,
    TorusPrecision,
    Base2K,
    Option<poulpy_core::layouts::GLWEPlaintextMeta>,
) {
    (
        pt.data().clone(),
        pt.k(),
        pt.base2k(),
        poulpy_core::layouts::GLWEPlaintextInfos::plaintext_meta(pt),
    )
}

/// Assert a protocol boundary rejects a layout with the exact static message.
pub(crate) fn assert_panics_with(expected: &str, f: impl FnOnce()) {
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("expected a layout rejection");
    assert_eq!(panic_message(&*panic), Some(expected));
}

/// Runs `call` on exactly `bytes` of poisoned scratch, expecting the panic `expected` before any scratch write.
pub(crate) fn assert_refuses_with<BE: Backend>(bytes: usize, expected: &str, call: impl FnOnce(&mut ScratchArena<'_, BE>)) {
    let panic = refuse_before_scratch::<BE, ()>(bytes, call).expect_err("expected a rejection");
    assert_eq!(panic_message(&*panic), Some(expected));
}

fn panic_message(panic: &(dyn std::any::Any + Send)) -> Option<&str> {
    panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
}

/// Runs `call` one byte below its query `bytes`, expecting `expected` before any scratch write; a zero query has no
/// shorter arena.
pub(crate) fn assert_short_scratch_panics<BE: Backend>(
    bytes: usize,
    expected: &str,
    call: impl FnOnce(&mut ScratchArena<'_, BE>),
) {
    if let Some(short) = bytes.checked_sub(1) {
        assert_refuses_with::<BE>(short, expected, call);
    }
}

/// The aggregate preserves the base law and records the number of independent
/// secret contributions, including after conversion to a prepared key.
pub(crate) fn assert_collective_metadata<A: poulpy_core::layouts::LWEInfos>(infos: &A, parties: usize) {
    let metadata = infos.noise().expect("derived encryption provenance");
    assert_eq!(metadata.parties(), parties as u64);
    assert_eq!(metadata.secret_distribution().parties(), parties as u64);
    assert_eq!(metadata.secret_distribution().base(), Distribution::TernaryProb(0.5));
}

/// Checks a fresh phase estimate independently of the secret's party count.
pub(crate) fn assert_fresh_noise<A: poulpy_core::layouts::LWEInfos>(
    infos: &A,
    expected_variance: f64,
    precision: TorusPrecision,
) {
    let noise = infos.noise().expect("derived fresh noise");
    assert_eq!(noise.components().len(), noise.rank() + 1);
    assert!(noise.components().iter().all(|component| component.precision() == precision));
    let estimate = noise.phase_noise(infos.n().as_usize());
    assert_eq!(estimate.precision(), precision);
    assert!(
        (estimate.variance() - expected_variance).abs() <= 1e-12 * expected_variance.max(1.0),
        "fresh variance differs from the expected estimate"
    );
}

/// Assert raw variances before the mask components are weighted by the secret.
pub(crate) fn assert_noise_components<A: poulpy_core::layouts::LWEInfos>(infos: &A, expected: &[f64]) {
    let noise = infos.noise().expect("derived component noise");
    assert_eq!(noise.components().len(), expected.len());
    for (component, expected) in noise.components().iter().zip(expected) {
        assert!(
            (component.variance() - expected).abs() <= 1e-12 * expected.max(1.0),
            "component variance {} differs from {expected}",
            component.variance()
        );
    }
}

/// Fresh-error precision of a public-key encryption at `k`: one limb past
/// it, at most the key's precision `k_pk`.
pub(crate) fn pk_sample(k: usize, k_pk: usize) -> usize {
    ((k.div_ceil(BASE2K.as_usize()) + 1) * BASE2K.as_usize()).min(k_pk)
}

/// `(mean, variance)` in output units of a dropped-limb tail, uniform over one
/// ulp of the sampling grid.
pub(crate) fn pk_tail(k: usize, k_pk: usize) -> (f64, f64) {
    let (base2k, sample) = (BASE2K.as_usize() as f64, pk_sample(k, k_pk));
    let ulp = (-((sample - k) as f64)).exp2();
    if sample < k_pk {
        (-0.5 * (-base2k).exp2() / (1.0 - (-base2k).exp2()) * ulp, ulp * ulp / 12.0)
    } else {
        (0.0, 0.0)
    }
}

/// Second moment `(1 + 2*4^-d)/12` of the output rounding of the `d` bits a
/// public-key encryption at `k` drops; ties go to even, so its mean is 0.
pub(crate) fn pk_rounding(k: usize, k_pk: usize) -> f64 {
    let sample = pk_sample(k, k_pk);
    if sample > k {
        (1.0 + 2.0 * (-2.0 * (sample - k) as f64).exp2()) / 12.0
    } else {
        0.0
    }
}

/// Phase variance of a public-key encryption at output precision `k` under a
/// centered key at `k_pk`: inherited key error, the tail of the key limbs past
/// the sampling grid (weighted by `tail_fold`), fresh error drawn on that grid,
/// one limb past `k`, and the rounding of its `d` bits.
pub(crate) fn expected_pk_variance(inherited: f64, fresh: f64, phase_fold: f64, tail_fold: f64, k: usize, k_pk: usize) -> f64 {
    let (tau, v_t) = pk_tail(k, k_pk);
    let ulp = (-((pk_sample(k, k_pk) - k) as f64)).exp2();
    inherited + tail_fold * (tau * tau + v_t) + fresh * ulp * ulp + phase_fold * pk_rounding(k, k_pk)
}

/// The core model's coherent excess on the negacyclic ring of degree `n`: the
/// means of the ephemeral `u`, the secret `s` (each `(mean, second moment)`)
/// and a dropped-limb tail, adding up along ring products.
pub(crate) fn pk_coherent_excess(
    n: usize,
    rank: usize,
    (mu_u, q_u): (f64, f64),
    (mu_s, q_s): (f64, f64),
    (tau, v_t): (f64, f64),
) -> f64 {
    let m = Standard::product_moments(n);
    let (r, w) = (rank as f64, m.weight);
    let (v_u, v_s, q_t) = (q_u - mu_u * mu_u, q_s - mu_s * mu_s, v_t + tau * tau);
    let triple = (m.triple_weight - w * w) * v_u * v_s * q_t + m.triple_weight * v_t * (v_u * mu_s * mu_s + v_s * mu_u * mu_u)
        - w * w * q_t * (v_u * mu_s * mu_s + v_s * mu_u * mu_u + mu_u * mu_u * mu_s * mu_s);
    let single = mu_s * v_u * tau * tau * (2.0 * m.sum_cross_weight + r * mu_s * m.sum_weight)
        + r * (mu_u * tau).powi(2) * v_s * m.sum_weight
        + v_t * (mu_u * mu_s).powi(2) * m.sum_weight;
    let (a, b) = (r * mu_u * tau, r * r * mu_u * mu_s * tau);
    let mean = a * a * m.sum_square + 2.0 * a * b * m.sum_triple_sum + b * b * m.triple_sum_square;
    r * r * (triple + single) + mean - r * w * mu_u * mu_u * tau * tau
}
