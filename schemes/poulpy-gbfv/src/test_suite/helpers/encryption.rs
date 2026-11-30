//! Encryption fixtures: the test moduli and layouts, secrets, prepared plaintext moduli, encryption and
//! decryption on exactly their query, the snapshot two ciphertexts are compared through, and the tensor,
//! automorphism, switching and encapsulation keys, prepared or unprepared, with their transfer to another
//! backend.

use std::{collections::HashMap, sync::Arc};

use anyhow::Result;
use dashu_int::{IBig, UBig, ops::UnsignedAbs};
use poulpy_core::{
    ComponentNoise, Distribution, GLWEAutomorphismKeyEncryptSk, GLWEDecrypt, GLWEEncryptSk, GLWESwitchingKeyEncryptSk,
    GLWETensorKeyEncryptSk, GetDistributionMut, TransferInto,
    api::{
        GLWEAutomorphismKeyPreparedFactory, GLWEPlaintextBytesOf, GLWESecretPreparedFactory, GLWESecretSampling,
        GLWESwitchingKeyPreparedFactory, GLWETensorKeyPreparedFactory,
    },
    layouts::{
        Base2K, Dnum, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, GLWEAutomorphismKeyPrepared,
        GLWELayout, GLWESecret, GLWESecretAlloc, GLWESecretPrepared, GLWESwitchingKey, GLWESwitchingKeyAlloc,
        GLWESwitchingKeyLayout, GLWESwitchingKeyPrepared, GLWETensorKey, GLWETensorKeyAlloc, GLWETensorKeyLayout,
        GLWETensorKeyPrepared, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, Rank, TorusPrecision,
    },
    test_suite::{assert_wipes_scratch, with_scratch},
};
use poulpy_hal::{
    api::VecZnxSwitchRing,
    layouts::{Backend, CopyFromHost, CopyToHost, Module, VecZnx, ZnxView},
    source::Source,
};

use crate::{
    api::{
        GBFVAddOps, GBFVDecryptOps, GBFVEncryptOps, GBFVLeftOperandPreparedFactory, GBFVNoiseHostOps,
        GBFVPlaintextModulusPreparedFactory, GBFVRightOperandPreparedFactory,
    },
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextAlloc, GBFVPlaintextModulus,
        GBFVPlaintextModulusPrepared, GBFVPlaintextOwned, GBFVPlaintextScaledAlloc, SetGBFVInfos,
    },
    oep::GBFVEncryptionImpl,
    test_suite::helpers::encoding::{
        download_host_plaintext, magma_modulus, plaintext_holding, pseudo_random, upload_host_plaintext,
    },
};

/// Operations the encryption tests run: key generation, GLWE encryption and decryption, the
/// preparation of the plaintext modulus, the allocation of prepared and scaled plaintexts,
/// and tensor, automorphism and switching key generation. A bound of the suite functions,
/// blanket-implemented for every module implementing those operations.
pub trait GBFVEncryptionTestModule<BE: Backend<ZnxWord = i64>>:
    GLWEEncryptSk<BE>
    + GLWEDecrypt<BE>
    + GLWEPlaintextBytesOf<BE>
    + GLWESecretSampling<BE>
    + GLWESecretPreparedFactory<BE>
    + GBFVPlaintextModulusPreparedFactory<BE>
    + GBFVRightOperandPreparedFactory<BE>
    + GBFVPlaintextScaledAlloc<BE>
    + GBFVAddOps<BE>
    + GBFVLeftOperandPreparedFactory<BE>
    + GLWETensorKeyAlloc
    + GLWETensorKeyEncryptSk<BE>
    + GLWETensorKeyPreparedFactory<BE>
    + GLWEAutomorphismKeyAlloc
    + GLWEAutomorphismKeyEncryptSk<BE>
    + GLWEAutomorphismKeyPreparedFactory<BE>
    + GLWESwitchingKeyAlloc
    + GLWESwitchingKeyEncryptSk<BE>
    + GLWESwitchingKeyPreparedFactory<BE>
    + VecZnxSwitchRing<BE>
{
}

impl<BE: Backend<ZnxWord = i64>, M> GBFVEncryptionTestModule<BE> for M where
    M: GLWEEncryptSk<BE>
        + GLWEDecrypt<BE>
        + GLWEPlaintextBytesOf<BE>
        + GLWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>
        + GBFVPlaintextModulusPreparedFactory<BE>
        + GBFVRightOperandPreparedFactory<BE>
        + GBFVPlaintextScaledAlloc<BE>
        + GBFVAddOps<BE>
        + GBFVLeftOperandPreparedFactory<BE>
        + GLWETensorKeyAlloc
        + GLWETensorKeyEncryptSk<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + GLWEAutomorphismKeyAlloc
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWESwitchingKeyAlloc
        + GLWESwitchingKeyEncryptSk<BE>
        + GLWESwitchingKeyPreparedFactory<BE>
        + VecZnxSwitchRing<BE>
{
}

/// Ciphertext digit width and precision of the encryption tests: 8 limbs of 17 bits.
pub(crate) const CT_BASE2K: usize = 17;

pub(crate) const CT_K: usize = 136;

/// Hamming weight of the ternary secrets of the encryption tests.
pub(crate) const HAMMING_WEIGHT: usize = 128;

/// `X - 2` at degree 512: `|t|_1 = 3`, but its characteristic is `2^512 + 1`, far above the
/// ciphertext precision and the precision of the precomputed inverse.
pub(crate) fn wide_characteristic_modulus() -> GBFVPlaintextModulus {
    let mut coeffs: Vec<i64> = vec![0; 512];
    coeffs[0] = -2;
    coeffs[1] = 1;
    GBFVPlaintextModulus::new(&coeffs).expect("valid plaintext modulus")
}

/// Plaintext moduli of the encryption tests: the Magma binomial `X^32 - 2` in degree 16, an
/// integer of 62 bits, a dense element of degree 8, `2 + 2i` whose inverse simplifies to
/// `(1 - i) / 4`, a negative integer, and `X - 2` of characteristic `2^512 + 1`.
pub(crate) fn encryption_moduli() -> [GBFVPlaintextModulus; 6] {
    [
        magma_modulus(),
        GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).expect("valid plaintext modulus"),
        GBFVPlaintextModulus::new(&[3, 1, -4, 1, 5, -9, 2, 6]).expect("valid plaintext modulus"),
        GBFVPlaintextModulus::new(&[2, 2]).expect("valid plaintext modulus"),
        GBFVPlaintextModulus::new(&[-7]).expect("valid plaintext modulus"),
        wide_characteristic_modulus(),
    ]
}

pub(crate) fn ct_layout(n: usize, rank: u32) -> GLWELayout {
    ct_layout_at(n, rank, CT_K)
}

pub(crate) fn ct_layout_at(n: usize, rank: u32, k: usize) -> GLWELayout {
    GLWELayout {
        n: n.into(),
        base2k: CT_BASE2K.into(),
        k: k.into(),
        rank: Rank(rank),
    }
}

/// A prepared ternary secret of the degree and rank of `layout`, sampled from `seed`: the
/// prepared half of [`secret_pair`].
pub(crate) fn secret<BE>(module: &Module<BE>, layout: &GLWELayout, seed: u8) -> GLWESecretPrepared<BE::OwnedBuf, BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    secret_pair(module, layout, seed).1
}

/// `t` prepared for the ciphertexts of `layout` and plaintexts at most `pt_k` bits wide.
pub(crate) fn prepare<BE>(
    module: &Module<BE>,
    ptxt_mod: &GBFVPlaintextModulus,
    layout: &GLWELayout,
    pt_k: TorusPrecision,
) -> GBFVPlaintextModulusPrepared<BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVPlaintextModulusPreparedFactory<BE>,
{
    let mut prepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(layout, pt_k));
    prepare_into(module, &mut prepared, ptxt_mod).expect("t lives in the ciphertext ring");
    prepared
}

/// Prepares `ptxt_mod` into `res`, in an arena of exactly its query.
pub(crate) fn prepare_into<BE>(
    module: &Module<BE>,
    res: &mut GBFVPlaintextModulusPrepared<BE>,
    ptxt_mod: &GBFVPlaintextModulus,
) -> Result<()>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVPlaintextModulusPreparedFactory<BE>,
{
    with_scratch::<BE, _>(module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(&*res), |scratch| {
        module.gbfv_plaintext_modulus_prepare_host(res, ptxt_mod, scratch)
    })
}

/// A plaintext at the ciphertext digit width holding `message` flattened modulo `t`, and the
/// flattened message.
pub(crate) fn flattened_plaintext<BE: Backend<ZnxWord = i64>>(
    module: &Module<BE>,
    ptxt_mod: &GBFVPlaintextModulus,
    message: &[IBig],
) -> (GBFVPlaintextOwned<BE>, Vec<IBig>) {
    flattened_plaintext_at(module, ptxt_mod, message, CT_BASE2K)
}

/// [`flattened_plaintext`] in digits of `base2k` bits.
pub(crate) fn flattened_plaintext_at<BE: Backend<ZnxWord = i64>>(
    module: &Module<BE>,
    ptxt_mod: &GBFVPlaintextModulus,
    message: &[IBig],
    base2k: usize,
) -> (GBFVPlaintextOwned<BE>, Vec<IBig>) {
    let flat: Vec<IBig> = ptxt_mod.flatten(message).unwrap();
    (plaintext_holding(module, &flat, base2k), flat)
}

/// The random roles of the fixtures. The fixtures tagged `tag` draw the seed of each role from
/// the root `[tag; 32]`, one `new_seed()` per role in this order, so two roles never share a seed
/// and no drawn seed equals a literal one.
#[derive(Clone, Copy)]
pub(crate) enum SeedRole {
    Secret,
    SparseSecret,
    EncryptionError,
    EncryptionMask,
    TensorKeyError,
    TensorKeyMask,
    AutomorphismKeyError,
    AutomorphismKeyMask,
    SwitchingKeyError,
    SwitchingKeyMask,
}

impl SeedRole {
    /// The source of this role in the fixtures tagged `tag`.
    pub(crate) fn source(self, tag: u8) -> Source {
        let mut root: Source = Source::new([tag; 32]);
        for _ in 0..self as usize {
            root.new_seed();
        }
        Source::new(root.new_seed())
    }
}

/// The error and mask sources of the encryptions of one test: every encryption draws from
/// them in turn, so each samples fresh randomness.
pub(crate) struct EncryptionSources {
    pub(crate) xe: Source,
    pub(crate) xa: Source,
}

impl EncryptionSources {
    /// The sources of the test tagged `tag`.
    pub(crate) fn new(tag: u8) -> Self {
        Self {
            xe: SeedRole::EncryptionError.source(tag),
            xa: SeedRole::EncryptionMask.source(tag),
        }
    }
}

/// Encrypts `pt` into `ct` from `sources`, in an arena of exactly its query.
pub(crate) fn encrypt<BE>(
    module: &Module<BE>,
    ct: &mut GBFVCiphertextOwned<BE>,
    pt: &GBFVPlaintextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    sk: &GLWESecretPrepared<BE::OwnedBuf, BE>,
    sources: &mut EncryptionSources,
) where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let bytes: usize = module.gbfv_encrypt_sk_tmp_bytes(&*ct, pt, ptxt_mod);
    encrypt_from(module, bytes, ct, pt, ptxt_mod, sk, &mut sources.xe, &mut sources.xa)
}

/// Encrypts `pt` into `ct` from the sources `source_xe` and `source_xa`, in an arena of
/// `bytes` it must wipe, and checks what every encryption leaves: a ciphertext flagged and
/// holding canonical digits, a noise estimate and the recorded `t`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encrypt_from<BE>(
    module: &Module<BE>,
    bytes: usize,
    ct: &mut GBFVCiphertextOwned<BE>,
    pt: &GBFVPlaintextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    sk: &GLWESecretPrepared<BE::OwnedBuf, BE>,
    source_xe: &mut Source,
    source_xa: &mut Source,
) where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    assert_wipes_scratch::<BE>(bytes, |scratch| {
        module
            .gbfv_encrypt_sk(ct, pt, ptxt_mod, sk, source_xe, source_xa, scratch)
            .unwrap()
    });
    assert!(
        GLWEToBackendRef::<BE>::is_canonical(ct),
        "encryption leaves the ciphertext canonical"
    );
    assert_flag_honest::<BE>(ct);
    assert!(ct.noise().is_some(), "encryption stamps a noise estimate");
    assert_eq!(ct.ptxt_mod(), ptxt_mod.ptxt_mod(), "encryption records t");
}

/// Fills every digit of `ct` with the word of the repeated byte `fill`, clears its canonical
/// flag and records `X + 7` as its plaintext modulus, so an output compared afterwards starts
/// from content the operation must overwrite.
pub(crate) fn dirty<BE: Backend<ZnxWord = i64>>(ct: &mut GBFVCiphertextOwned<BE>, fill: u8) {
    {
        let mut view = GLWEToBackendMut::<BE>::to_backend_mut(ct);
        let (n, cols, size): (usize, usize, usize) = (view.n().as_usize(), view.data().cols(), view.data().size());
        BE::copy_host_to_view(
            view.data_mut().data_mut(),
            &vec![fill; VecZnx::<&[u8], i64>::bytes_of(n, cols, size)],
        );
    }
    GLWEToBackendMut::<BE>::set_canonical(ct, false);
    ct.set_ptxt_mod(Arc::new(GBFVPlaintextModulus::new(&[7, 1]).unwrap()));
}

/// Decrypts `ct` under the plaintext modulus `ptxt_mod` into a plaintext at `base2k` of the
/// minimum width of that modulus, in an arena of exactly its query it must wipe, and returns
/// its coefficients, after checking that `ct` holds canonical digits if it is flagged so.
pub(crate) fn decrypt<BE>(
    module: &Module<BE>,
    ct: &GBFVCiphertextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    sk: &GLWESecretPrepared<BE::OwnedBuf, BE>,
    base2k: usize,
) -> Vec<IBig>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    assert_flag_honest::<BE>(ct);
    let k: usize = ptxt_mod
        .ptxt_mod()
        .map_or(base2k, |t| t.plaintext_min_k().as_usize().next_multiple_of(base2k));
    let mut pt: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(ct.n(), base2k.into(), k.into());
    upload_host_plaintext::<BE>(&mut pt, &pseudo_random(ct.n().as_usize(), 0xD1, k));
    assert_wipes_scratch::<BE>(module.gbfv_decrypt_tmp_bytes(ct, ptxt_mod), |scratch| {
        module.gbfv_decrypt(&mut pt, ct, ptxt_mod, sk, scratch).unwrap()
    });
    download_host_plaintext::<BE>(&pt)
}

/// Asserts that `decrypted` decrypts a message whose flattened form at the ciphertext degree
/// is `flat`: congruent to it modulo `t`, with every coefficient within
/// `|t|_1 (1/2 + 2^-CT_BASE2K) + 1/2`.
pub(crate) fn assert_decrypts_to(ptxt_mod: &GBFVPlaintextModulus, decrypted: &[IBig], flat: &[IBig], context: &str) {
    assert_eq!(
        ptxt_mod.flatten(decrypted).unwrap(),
        flat,
        "{context}: not the message modulo t"
    );
    let norm_1: UBig = ptxt_mod.ptxt_mod().iter().map(|c| c.unsigned_abs()).sum();
    let bound: UBig = &norm_1 * ((UBig::ONE << CT_BASE2K) + UBig::from(2u8)) + (UBig::ONE << CT_BASE2K);
    assert!(
        decrypted
            .iter()
            .all(|x| (x.clone().unsigned_abs() << (CT_BASE2K + 1)) <= bound),
        "{context}: a coefficient exceeds the decryption bound"
    );
}

/// `a(X^(n / a.len()))`, of degree `n`.
pub(crate) fn embedded(a: &[IBig], n: usize) -> Vec<IBig> {
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (index, value) in a.iter().enumerate() {
        res[index * (n / a.len())] = value.clone();
    }
    res
}

/// Every digit of every column of `ct`.
pub(crate) fn ciphertext_digits<BE: Backend<ZnxWord = i64>>(ct: &GBFVCiphertextOwned<BE>) -> Vec<Vec<i64>> {
    let host = ct.to_host_owned::<BE>();
    (0..host.data().cols())
        .flat_map(|col| (0..host.data().size()).map(move |limb| (col, limb)))
        .map(|(col, limb)| host.data().at(col, limb).to_vec())
        .collect()
}

/// The data and metadata a ciphertext is compared through: its digits, precision, digit width,
/// noise estimate, canonical flag and recorded `t`.
#[derive(PartialEq)]
pub(crate) struct CiphertextState {
    pub(crate) digits: Vec<Vec<i64>>,
    pub(crate) k: TorusPrecision,
    pub(crate) base2k: Base2K,
    pub(crate) noise: Option<ComponentNoise>,
    pub(crate) canonical: bool,
    pub(crate) ptxt_mod: Option<GBFVPlaintextModulus>,
}

/// Asserts that `ct`, if flagged canonical, is canonical at its precision `k`: the digits of its
/// `ceil(k / base2k)` live limbs in `[-2^(base2k - 1), 2^(base2k - 1)]`, the bits of the last live
/// limb below `k` and every limb above it zero.
fn assert_flag_honest<BE: Backend<ZnxWord = i64>>(ct: &GBFVCiphertextOwned<BE>) {
    if !GLWEToBackendRef::<BE>::is_canonical(ct) {
        return;
    }
    let (base2k, k): (usize, usize) = (ct.base2k().as_usize(), ct.k().as_usize());
    let (live, half): (usize, i64) = (k.div_ceil(base2k), 1 << (base2k - 1));
    let below_k: i64 = (1 << (live * base2k - k)) - 1;
    let host = ct.to_host_owned::<BE>();
    for col in 0..host.data().cols() {
        for limb in 0..host.data().size() {
            let digits: &[i64] = host.data().at(col, limb);
            if limb >= live {
                assert!(
                    digits.iter().all(|&d| d == 0),
                    "flagged canonical, column {col} has a nonzero limb {limb} above k={k}"
                );
                continue;
            }
            // Closed range, as core's `GLWE` `# Normalized form` defines it.
            assert!(
                digits.iter().all(|d| (-half..=half).contains(d)),
                "flagged canonical, column {col} limb {limb} has a digit outside [-2^{}, 2^{}]",
                base2k - 1,
                base2k - 1
            );
            if limb + 1 == live {
                assert!(
                    digits.iter().all(|d| d & below_k == 0),
                    "flagged canonical, column {col} has nonzero bits below k={k} in limb {limb}"
                );
            }
        }
    }
}

/// The data and metadata of `ct`, after checking that `ct` holds canonical digits if it is
/// flagged so.
pub(crate) fn ciphertext_state<BE: Backend<ZnxWord = i64>>(ct: &GBFVCiphertextOwned<BE>) -> CiphertextState {
    assert_flag_honest::<BE>(ct);
    CiphertextState {
        digits: ciphertext_digits::<BE>(ct),
        k: ct.k(),
        base2k: ct.base2k(),
        noise: ct.noise(),
        canonical: GLWEToBackendRef::<BE>::is_canonical(ct),
        ptxt_mod: ct.ptxt_mod().map(|t| (**t).clone()),
    }
}

/// The noise budget of `ct` under `sk`, in an arena of exactly its query it must wipe, after
/// checking that `ct` holds canonical digits if it is flagged so.
pub(crate) fn noise_budget<BE>(
    module: &Module<BE>,
    ct: &GBFVCiphertextOwned<BE>,
    sk: &GLWESecretPrepared<BE::OwnedBuf, BE>,
) -> f64
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    assert_flag_honest::<BE>(ct);
    let mut budget: f64 = f64::NAN;
    assert_wipes_scratch::<BE>(module.gbfv_noise_budget_host_tmp_bytes(ct), |scratch| {
        budget = module.gbfv_noise_budget_host(ct, sk, scratch).unwrap()
    });
    budget
}

/// The ciphertext `ct` of another backend, transferred to the backend of `module`, with its plaintext
/// modulus.
pub(crate) fn transfer_ciphertext<BC, BE>(module: &Module<BE>, ct: &GBFVCiphertextOwned<BC>) -> GBFVCiphertextOwned<BE>
where
    BC: Backend<ZnxWord = i64>,
    BE: Backend<ZnxWord = i64>,
    BC::OwnedBuf: CopyToHost,
    BE::OwnedBuf: CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut moved: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(ct);
    (**ct).transfer_into(&mut *moved);
    if let Some(ptxt_mod) = ct.ptxt_mod() {
        moved.set_ptxt_mod(ptxt_mod.clone());
    }
    moved
}

/// A prepared tensor key of the secret [`secret`] samples from `seed` for `layout`, covering
/// products of width `k_in`, in digits of one limb: [`tensor_key_raw`] prepared.
pub(crate) fn tensor_key<BE>(
    module: &Module<BE>,
    layout: &GLWELayout,
    seed: u8,
    k_in: usize,
) -> GLWETensorKeyPrepared<BE::OwnedBuf, BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    prepare_tensor_key(module, &tensor_key_raw(module, layout, seed, k_in))
}

/// `key` prepared, in an arena of exactly its query.
pub(crate) fn prepare_tensor_key<BE>(
    module: &Module<BE>,
    key: &GLWETensorKey<BE::OwnedBuf, i64>,
) -> GLWETensorKeyPrepared<BE::OwnedBuf, BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut prepared = module.glwe_tensor_key_prepared_alloc_from_infos(key);
    with_scratch::<BE, _>(module.glwe_tensor_key_prepare_tmp_bytes(key), |scratch| {
        module.glwe_tensor_key_prepare(&mut prepared, key, scratch)
    });
    prepared
}

/// The tensor key of [`tensor_key`], unprepared: a fixture to transfer to another backend.
pub(crate) fn tensor_key_raw<BE>(
    module: &Module<BE>,
    layout: &GLWELayout,
    seed: u8,
    k_in: usize,
) -> GLWETensorKey<BE::OwnedBuf, i64>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut raw = module.glwe_secret_alloc_from_infos(layout);
    module.glwe_secret_fill_ternary_hw(
        &mut raw,
        HAMMING_WEIGHT.min(layout.n.as_usize()),
        &mut SeedRole::Secret.source(seed),
    );
    let tsk_layout = GLWETensorKeyLayout {
        n: layout.n,
        base2k: layout.base2k,
        dnum: Dnum(k_in.div_ceil(CT_BASE2K) as u32),
        k_aux: TorusPrecision((CT_BASE2K + layout.n.log2()) as u32),
        rank: layout.rank,
        k_digit: TorusPrecision(CT_BASE2K as u32),
    };
    let mut tsk = module.glwe_tensor_key_alloc_from_infos(&tsk_layout);
    with_scratch::<BE, _>(module.glwe_tensor_key_encrypt_sk_tmp_bytes(&tsk_layout), |scratch| {
        module.glwe_tensor_key_encrypt_sk(
            &mut tsk,
            &raw,
            &mut SeedRole::TensorKeyError.source(seed),
            &mut SeedRole::TensorKeyMask.source(seed),
            scratch,
        )
    });
    tsk
}

/// Prepared automorphism keys of the secret [`secret`] samples from `seed` for `layout`, one
/// per element of `galois`, covering inputs of the precision of `layout`, in digits of one limb:
/// [`automorphism_keys_raw`] prepared.
pub(crate) fn automorphism_keys<BE>(
    module: &Module<BE>,
    layout: &GLWELayout,
    seed: u8,
    galois: &[i64],
) -> HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    prepare_automorphism_keys(module, &automorphism_keys_raw(module, layout, seed, galois))
}

/// `keys` prepared, each in an arena of exactly its query.
pub(crate) fn prepare_automorphism_keys<BE>(
    module: &Module<BE>,
    keys: &HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>,
) -> HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    keys.iter()
        .map(|(&g, key)| {
            let mut prepared = module.glwe_automorphism_key_prepared_alloc_from_infos(key);
            with_scratch::<BE, _>(module.glwe_automorphism_key_prepare_tmp_bytes(key), |scratch| {
                module.glwe_automorphism_key_prepare(&mut prepared, key, scratch)
            });
            (g, prepared)
        })
        .collect()
}

/// The automorphism keys of [`automorphism_keys`], unprepared: fixtures to transfer to another
/// backend.
pub(crate) fn automorphism_keys_raw<BE>(
    module: &Module<BE>,
    layout: &GLWELayout,
    seed: u8,
    galois: &[i64],
) -> HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut raw = module.glwe_secret_alloc_from_infos(layout);
    module.glwe_secret_fill_ternary_hw(
        &mut raw,
        HAMMING_WEIGHT.min(layout.n.as_usize()),
        &mut SeedRole::Secret.source(seed),
    );
    let key_layout: GLWEAutomorphismKeyLayout = automorphism_key_layout(layout);
    let bytes: usize = module.glwe_automorphism_key_encrypt_sk_tmp_bytes(&key_layout);
    let (mut source_xe, mut source_xa) = (
        SeedRole::AutomorphismKeyError.source(seed),
        SeedRole::AutomorphismKeyMask.source(seed),
    );
    galois
        .iter()
        .map(|&g| {
            let mut key = module.glwe_automorphism_key_alloc_from_infos(&key_layout);
            with_scratch::<BE, _>(bytes, |scratch| {
                module.glwe_automorphism_key_encrypt_sk(&mut key, g, &raw, &mut source_xe, &mut source_xa, scratch)
            });
            (g, key)
        })
        .collect()
}

/// The layout of the automorphism keys of ciphertexts of `layout`: inputs of its precision,
/// in digits of one limb.
pub(crate) fn automorphism_key_layout(layout: &GLWELayout) -> GLWEAutomorphismKeyLayout {
    GLWEAutomorphismKeyLayout {
        n: layout.n,
        base2k: layout.base2k,
        dnum: Dnum(layout.k.as_usize().div_ceil(CT_BASE2K) as u32),
        k_aux: TorusPrecision((CT_BASE2K + layout.n.log2()) as u32),
        rank: layout.rank,
        k_digit: TorusPrecision(CT_BASE2K as u32),
    }
}

/// A backend's unprepared secret.
pub(crate) type RawSecret<BE> = GLWESecret<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord>;

/// A backend's prepared secret.
pub(crate) type PreparedSecret<BE> = GLWESecretPrepared<<BE as Backend>::OwnedBuf, BE>;

/// A backend's prepared switching key.
pub(crate) type PreparedSwitchingKey<BE> = GLWESwitchingKeyPrepared<<BE as Backend>::OwnedBuf, BE>;

/// An unprepared switching key on `BE`.
pub(crate) type RawSwitchingKey<BE> = GLWESwitchingKey<<BE as Backend>::OwnedBuf, i64>;

/// A ternary secret of the degree and rank of `layout`, sampled from `seed`, and its preparation.
pub(crate) fn secret_pair<BE>(module: &Module<BE>, layout: &GLWELayout, seed: u8) -> (RawSecret<BE>, PreparedSecret<BE>)
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut raw = module.glwe_secret_alloc_from_infos(layout);
    module.glwe_secret_fill_ternary_hw(
        &mut raw,
        HAMMING_WEIGHT.min(layout.n.as_usize()),
        &mut SeedRole::Secret.source(seed),
    );
    let mut sk = module.glwe_secret_prepared_alloc_from_infos(layout);
    module.glwe_secret_prepare(&mut sk, &raw);
    (raw, sk)
}

/// A switching key for the ciphertexts of `layout`, one digit per limb, covering their
/// precision, at the digit width `base2k`.
pub(crate) fn switching_key_layout(layout: &GLWELayout, base2k: usize) -> GLWESwitchingKeyLayout {
    GLWESwitchingKeyLayout {
        n: layout.n,
        base2k: Base2K(base2k as u32),
        dnum: Dnum(layout.k.as_usize().div_ceil(base2k) as u32),
        k_aux: TorusPrecision((base2k + layout.n.log2()) as u32),
        k_digit: TorusPrecision(base2k as u32),
        k_offset: TorusPrecision(0),
        rank_in: layout.rank,
        rank_out: layout.rank,
    }
}

/// `key` prepared, in an arena of exactly its query.
pub(crate) fn prepare_switching_key<BE>(
    module: &Module<BE>,
    key: &GLWESwitchingKey<BE::OwnedBuf, BE::ZnxWord>,
) -> PreparedSwitchingKey<BE>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut prepared = module.glwe_switching_key_prepared_alloc_from_infos(key);
    with_scratch::<BE, _>(module.glwe_switching_key_prepare_tmp_bytes(key), |scratch| {
        module.glwe_switching_key_prepare(&mut prepared, key, scratch)
    });
    prepared
}

/// The encapsulation keys of [`encapsulation_keys`], unprepared: fixtures to transfer to another
/// backend.
pub(crate) fn encapsulation_keys_raw<BE>(
    module: &Module<BE>,
    dense_to_sparse_layout: &GLWESwitchingKeyLayout,
    sparse_to_dense_layout: &GLWESwitchingKeyLayout,
    sk: &RawSecret<BE>,
    hamming_weight: usize,
    seed: u8,
) -> (RawSwitchingKey<BE>, RawSwitchingKey<BE>)
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sk_sparse: RawSecret<BE> = module.glwe_secret_alloc_from_infos(sk);
    module.glwe_secret_fill_ternary_hw(&mut sk_sparse, hamming_weight, &mut SeedRole::SparseSecret.source(seed));
    *sk_sparse.dist_mut() = Distribution::ENCAPSULATED("sparse-encapsulation");
    let (mut source_xe, mut source_xa) = (
        SeedRole::SwitchingKeyError.source(seed),
        SeedRole::SwitchingKeyMask.source(seed),
    );
    let mut encrypt = |layout: &GLWESwitchingKeyLayout, sk_in: &RawSecret<BE>, sk_out: &RawSecret<BE>| {
        let mut key = module.glwe_switching_key_alloc_from_infos(layout);
        with_scratch::<BE, _>(module.glwe_switching_key_encrypt_sk_tmp_bytes(layout), |scratch| {
            module.glwe_switching_key_encrypt_sk(&mut key, sk_in, sk_out, &mut source_xe, &mut source_xa, scratch)
        });
        key
    };
    let dense_to_sparse = encrypt(dense_to_sparse_layout, sk, &sk_sparse);
    let sparse_to_dense = encrypt(sparse_to_dense_layout, &sk_sparse, sk);
    (dense_to_sparse, sparse_to_dense)
}

/// The switching key `key` of another backend, transferred to the backend of `module`.
pub(crate) fn transfer_switching_key<BC, BE>(module: &Module<BE>, key: &RawSwitchingKey<BC>) -> RawSwitchingKey<BE>
where
    BC: Backend<ZnxWord = i64>,
    BE: Backend<ZnxWord = i64>,
    BC::OwnedBuf: CopyToHost,
    BE::OwnedBuf: CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut moved = module.glwe_switching_key_alloc_from_infos(key);
    key.transfer_into(&mut moved);
    moved
}

/// The tensor key `key` of another backend, transferred to the backend of `module`.
pub(crate) fn transfer_tensor_key<BC, BE>(
    module: &Module<BE>,
    key: &GLWETensorKey<BC::OwnedBuf, i64>,
) -> GLWETensorKey<BE::OwnedBuf, i64>
where
    BC: Backend<ZnxWord = i64>,
    BE: Backend<ZnxWord = i64>,
    BC::OwnedBuf: CopyToHost,
    BE::OwnedBuf: CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut moved = module.glwe_tensor_key_alloc_from_infos(key);
    key.transfer_into(&mut moved);
    moved
}

/// The automorphism keys `keys` of another backend, transferred to the backend of `module`.
pub(crate) fn transfer_automorphism_keys<BC, BE>(
    module: &Module<BE>,
    keys: &HashMap<i64, GLWEAutomorphismKey<BC::OwnedBuf, i64>>,
) -> HashMap<i64, GLWEAutomorphismKey<BE::OwnedBuf, i64>>
where
    BC: Backend<ZnxWord = i64>,
    BE: Backend<ZnxWord = i64>,
    BC::OwnedBuf: CopyToHost,
    BE::OwnedBuf: CopyFromHost,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    keys.iter()
        .map(|(&g, key)| {
            let mut moved = module.glwe_automorphism_key_alloc_from_infos(key);
            key.transfer_into(&mut moved);
            (g, moved)
        })
        .collect()
}
