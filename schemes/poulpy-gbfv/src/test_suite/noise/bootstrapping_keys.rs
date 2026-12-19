//! The bootstrapping keys: their generation, preparation and use, and their refusals.

use std::collections::{BTreeSet, HashMap};

use poulpy_core::{
    GLWEKeyswitch, TransferInto,
    api::{GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{
        Degree, Dnum, GGLWEPreparedToBackendRef, GLWEAutomorphismKeyAlloc, GLWELayout, GLWESecretAlloc, GLWESwitchingKeyAlloc,
        GLWETensorKeyAlloc, GLWETensorKeyLayout, IntPolyInfos, LWEInfos, SetGaloisElement, TorusPrecision,
    },
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, CopyToHost, HostBytesBackend, Module, ReaderFrom, WriterTo};

use crate::{
    api::GBFVScaledTraceOps,
    layouts::{
        GBFVBootstrappingKeySource, GBFVBootstrappingKeys, GBFVBootstrappingKeysLayout, GBFVBootstrappingKeysPrepared,
        GBFVBootstrappingParams, GBFVBootstrappingSetup, GBFVBootstrappingVariant, GBFVCiphertextAlloc, GBFVCiphertextOwned,
        GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, SetGBFVInfos,
    },
    oep::{GBFVBootstrappingImpl, GBFVEncodingImpl, GBFVEncryptionImpl, GBFVMulImpl, GBFVScaledTraceImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        Host, TestLayouts,
        bootstrapping::{BootstrappingTestOps, GBFVBootstrappingTestModule},
        encryption::{
            CT_BASE2K, CT_K, EncryptionSources, EncryptionTestOps, PreparedSecret, PreparedSwitchingKey, RawSecret, SeedRole,
            assert_decrypts_to, decrypt,
        },
        mul::{MUL_K, MulTestOps},
        scaled_trace::ScaledTraceTestOps,
    },
};

/// The tag of the sources the keys of these tests are generated from.
const KEYS_TAG: u8 = 0x71;

/// The key layouts of a bootstrapping of the ciphertexts of `layout`: one automorphism key per
/// element of `galois` covering them, a tensor key covering products of width `k_in`, both
/// in digits of one limb, and both encapsulation keys at the digit width of `layout`.
fn bootstrapping_keys_layout(galois: &[i64], layout: &GLWELayout, k_in: usize) -> GBFVBootstrappingKeysLayout {
    GBFVBootstrappingKeysLayout {
        automorphism_keys: galois.iter().map(|&g| (g, TestLayouts::automorphism_key(layout))).collect(),
        tensor_key: GLWETensorKeyLayout {
            n: layout.n,
            base2k: layout.base2k,
            dnum: Dnum(k_in.div_ceil(CT_BASE2K) as u32),
            k_aux: TorusPrecision((CT_BASE2K + layout.n.log2()) as u32),
            rank: layout.rank,
            k_digit: TorusPrecision(CT_BASE2K as u32),
        },
        dense_to_sparse: TestLayouts::switching_key(layout, CT_BASE2K),
        sparse_to_dense: TestLayouts::switching_key(layout, CT_BASE2K),
    }
}

/// Switches `a` into `dst` with `key` by the core key switch, in an arena of exactly its query;
/// `dst` records the plaintext modulus of `a`.
fn keyswitch_into<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    key: &PreparedSwitchingKey<BE>,
) where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GLWEKeyswitch<BE>,
{
    let bytes: usize = module.glwe_keyswitch_tmp_bytes(&*dst, a, key);
    with_scratch::<BE, _>(bytes, |scratch| module.glwe_keyswitch(dst, a, &key.to_backend_ref(), scratch));
    dst.set_ptxt_mod_id(a.ptxt_mod_id().expect("the input records a plaintext modulus"));
}

/// The ring bootstrapping setup of the keys tests: the binomial modulus `X^32 - 2` in the subring of degree
/// 64, two stages per direction.
fn keys_test_setup<BE>(module: &Module<BE>, sparse_hamming_weight: usize) -> GBFVBootstrappingSetup<BE>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let params = GBFVBootstrappingParams {
        dim: 64,
        stc_decomposition: vec![2, 2],
        cts_decomposition: vec![2, 2],
        noise_bound: 2,
        sparse_hamming_weight,
        variant: GBFVBootstrappingVariant::Ring { stc_first: true },
    };
    module
        .bootstrapping_setup(
            &module.bootstrapping_moduli(&GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS),
            params,
        )
        .unwrap()
}

/// The bootstrapping keys of a ring bootstrapping setup: one automorphism key per Galois
/// element of the setup, each for its element, and the scratch of the preparation within that
/// of the layouts. The prepared keys serve the operations of the bootstrapping under the dense
/// secret: the scaled trace onto the subring of the slots reads the automorphism keys, a square
/// the tensor key, and the encapsulation keys switch to the sparse secret and back, each
/// decrypting to the expected message, the intermediate under the sparse secret rebuilt from the
/// source the generation drew it from; the access trait answers with the encapsulation keys.
pub fn test_gbfv_bootstrapping_keys<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVScaledTraceImpl + GBFVMulImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE> + GLWEKeyswitch<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(module, 0xB7);
    let n: usize = module.n();
    let setup: GBFVBootstrappingSetup<BE> = keys_test_setup(module, 32);
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, MUL_K);
    let (raw, sk) = module.secret_pair(&layout, 1);
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
    let (pt, flat) = module.flattened_plaintext(&t, &Host::pseudo_random(n, 77, 52));
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&t, &layout, pt.encoded_k());

    let galois: Vec<i64> = setup.galois_elements(module, Degree(n as u32));
    let keys_layout: GBFVBootstrappingKeysLayout = bootstrapping_keys_layout(&galois, &layout, MUL_K + prepared.t_k().as_usize());
    let set = module.bootstrapping_keys(
        &setup,
        &raw,
        &keys_layout,
        setup.generate_keys_tmp_bytes(module, &keys_layout),
        KEYS_TAG,
    );
    assert_eq!(
        set.automorphism_keys.keys().copied().collect::<BTreeSet<i64>>(),
        galois.iter().copied().collect::<BTreeSet<i64>>(),
        "one automorphism key per Galois element"
    );
    for (&g, key) in &set.automorphism_keys {
        assert_eq!(key.p(), g, "the key of {g} is for {g}");
    }
    let bytes: usize = set.prepare_tmp_bytes(module);
    assert!(
        bytes <= keys_layout.prepare_tmp_bytes(module),
        "the layouts' query covers the set's"
    );
    let keys: GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> =
        with_scratch::<BE, _>(bytes, |scratch| set.prepare(module, scratch)).unwrap();
    assert_eq!(keys.automorphism_keys.len(), galois.len());
    let (dense_to_sparse, sparse_to_dense) = (
        GBFVBootstrappingKeySource::<BE>::get_dense_to_sparse_key(&keys, layout.k).unwrap(),
        GBFVBootstrappingKeySource::<BE>::get_sparse_to_dense_key(&keys, layout.k).unwrap(),
    );
    assert!(std::ptr::eq(dense_to_sparse, keys.dense_to_sparse()) && std::ptr::eq(sparse_to_dense, keys.sparse_to_dense()));

    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);

    let mut traced: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    with_scratch::<BE, _>(module.scaled_trace_bytes(&traced, &ct), |scratch| {
        module.gbfv_scaled_trace(Degree(setup.nb_slots() as u32), &mut traced, &ct, &keys, scratch)
    })
    .unwrap();
    assert_decrypts_to(
        &t,
        &decrypt(module, &traced, &prepared, &sk, CT_BASE2K),
        &t.flatten(&Host::project_subring(&flat, setup.nb_slots())).unwrap(),
        "scaled trace with the automorphism keys",
    );

    let mut squared: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.square_into(&mut squared, &ct, &prepared, &keys.tensor_key).unwrap();
    assert_decrypts_to(
        &t,
        &decrypt(module, &squared, &prepared, &sk, CT_BASE2K),
        &t.flatten(&Host::negacyclic_product(&flat, &flat)).unwrap(),
        "square with the tensor key",
    );

    let mut sparse: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    keyswitch_into(module, &mut sparse, &ct, &keys.dense_to_sparse);
    // The sparse secret is the first draw of its source, after the keys under the dense secret.
    let mut sparse_raw: RawSecret<BE> = module.glwe_secret_alloc_from_infos(&layout);
    module.glwe_secret_fill_ternary_hw(&mut sparse_raw, 32, &mut SeedRole::SparseSecret.source(module, KEYS_TAG));
    let mut sparse_sk: PreparedSecret<BE> = module.glwe_secret_prepared_alloc_from_infos(&layout);
    module.glwe_secret_prepare(&mut sparse_sk, &sparse_raw);
    assert_decrypts_to(
        &t,
        &decrypt(module, &sparse, &prepared, &sparse_sk, CT_BASE2K),
        &flat,
        "to the sparse secret",
    );
    let mut back: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    keyswitch_into(module, &mut back, &sparse, &keys.sparse_to_dense);
    assert_decrypts_to(
        &t,
        &decrypt(module, &back, &prepared, &sk, CT_BASE2K),
        &flat,
        "to the sparse secret and back",
    );
}

/// The key generation refuses, before any draw, a secret that is not set or of a degree below
/// the dimension, automorphism key layouts other than those of the Galois elements of the setup,
/// a key layout of another degree and a sparse Hamming weight of zero, on a zero-byte arena as
/// they precede the scratch check, and an arena below its query, its sources left undrawn; the preparation refuses an arena below its query, when it takes any; the bundle of the
/// keys refuses a key stored under another Galois element or of another degree.
pub fn test_gbfv_bootstrapping_keys_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    const OP: &str = "gbfv bootstrapping keys";
    let n: usize = module.n();
    let setup: GBFVBootstrappingSetup<BE> = keys_test_setup(module, 32);
    let layout: GLWELayout = TestLayouts::ct(n, 1);
    let (raw, _) = module.secret_pair(&layout, 1);
    let galois: Vec<i64> = setup.galois_elements(module, Degree(n as u32));
    let keys_layout: GBFVBootstrappingKeysLayout = bootstrapping_keys_layout(&galois, &layout, CT_K);
    let bytes: usize = setup.generate_keys_tmp_bytes(module, &keys_layout);
    let refused = |setup: &GBFVBootstrappingSetup<BE>,
                   sk: &RawSecret<BE>,
                   keys_layout: &GBFVBootstrappingKeysLayout,
                   bytes: usize,
                   message: &str| {
        let roles: [SeedRole; 3] = [
            SeedRole::SparseSecret,
            SeedRole::AutomorphismKeyError,
            SeedRole::AutomorphismKeyMask,
        ];
        let [mut xs, mut xe, mut xa] = roles.map(|role| role.source(module, 0x3A));
        let Err(err) = with_scratch::<BE, _>(bytes, |scratch| {
            setup.generate_keys(module, sk, keys_layout, &mut xs, &mut xe, &mut xa, scratch)
        }) else {
            panic!("{message}: the generation accepted invalid operands");
        };
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        for (role, source) in roles.into_iter().zip([&mut xs, &mut xe, &mut xa]) {
            assert_eq!(
                source.new_public_seed(),
                role.source(module, 0x3A).new_public_seed(),
                "{message}: drew from a source"
            );
        }
    };

    let unset: RawSecret<BE> = module.glwe_secret_alloc_from_infos(&layout);
    refused(&setup, &unset, &keys_layout, 0, "the secret is not set");
    let (small, _) = module.secret_pair(&TestLayouts::ct(32, 1), 1);
    refused(
        &setup,
        &small,
        &keys_layout,
        0,
        "the secret's degree must be a power of two between the dimension and the module degree",
    );
    let exactly: &str = "the automorphism key layouts must be exactly those of the Galois elements of the setup";
    let missing: GBFVBootstrappingKeysLayout = bootstrapping_keys_layout(&galois[1..], &layout, CT_K);
    refused(&setup, &raw, &missing, 0, exactly);
    let mut extra: GBFVBootstrappingKeysLayout = keys_layout.clone();
    extra.automorphism_keys.insert(3, TestLayouts::automorphism_key(&layout));
    refused(&setup, &raw, &extra, 0, exactly);
    let mut other_degree: GBFVBootstrappingKeysLayout = keys_layout.clone();
    other_degree.tensor_key.n = Degree(n as u32 / 2);
    refused(
        &setup,
        &raw,
        &other_degree,
        0,
        "a key layout's degree or ranks differ from the secret's",
    );
    refused(
        &keys_test_setup(module, 0),
        &raw,
        &keys_layout,
        0,
        "the sparse secret's Hamming weight must be in 1..=n",
    );
    refused(&setup, &raw, &keys_layout, bytes - 1, "scratch below its query");

    // A backend whose preparation takes no scratch has no short arena to refuse.
    let set = module.bootstrapping_keys(&setup, &raw, &keys_layout, bytes, KEYS_TAG);
    let prepare_bytes: usize = set.prepare_tmp_bytes(module);
    if prepare_bytes > 0 {
        let Err(err) = with_scratch::<BE, _>(prepare_bytes - 1, |scratch| set.prepare(module, scratch)) else {
            panic!("the preparation accepted a short arena");
        };
        assert_eq!(
            err.to_string(),
            "gbfv bootstrapping keys preparation: scratch below its query"
        );
    }

    // The bundle of the keys refuses a key stored under another Galois element and a key of
    // another degree than the tensor key.
    let GBFVBootstrappingKeys {
        mut automorphism_keys,
        tensor_key,
        dense_to_sparse,
        sparse_to_dense,
    } = set;
    let (first, second): (i64, i64) = (galois[0], galois[1]);
    let key = automorphism_keys.remove(&first).unwrap();
    let other = automorphism_keys.insert(second, key).unwrap();
    let Err(err) = GBFVBootstrappingKeys::new(automorphism_keys, tensor_key, dense_to_sparse, sparse_to_dense) else {
        panic!("the bundle accepted a key under another Galois element");
    };
    assert_eq!(
        err.to_string(),
        format!("{OP}: an automorphism key is stored under another Galois element than its own")
    );
    let narrow = module.tensor_key_raw(&TestLayouts::ct(n / 2, 1), 1, CT_K);
    let (dense_to_sparse, sparse_to_dense) =
        module.encapsulation_keys_raw(&keys_layout.dense_to_sparse, &keys_layout.sparse_to_dense, &raw, 32, 0x3C);
    let Err(err) = GBFVBootstrappingKeys::new(HashMap::from([(second, other)]), narrow, dense_to_sparse, sparse_to_dense) else {
        panic!("the bundle accepted a key of another degree");
    };
    assert_eq!(
        err.to_string(),
        format!("{OP}: a key has another degree or output rank than the tensor key")
    );
}

/// `keys` moved to host bytes, where they serialize whatever the backend's buffers.
fn keys_on_host<BE>(
    keys: &GBFVBootstrappingKeys<BE::OwnedBuf, i64>,
) -> GBFVBootstrappingKeys<<HostBytesBackend as Backend>::OwnedBuf, i64>
where
    BE: Backend<ZnxWord = i64>,
    BE::OwnedBuf: CopyToHost,
{
    let host: Module<HostBytesBackend> = Module::new(keys.tensor_key.n().as_usize() as u64);
    let automorphism_keys = keys
        .automorphism_keys
        .iter()
        .map(|(&p, key)| {
            let mut moved = host.glwe_automorphism_key_alloc_from_infos(key);
            key.transfer_into(&mut moved);
            (p, moved)
        })
        .collect();
    let mut tensor_key = host.glwe_tensor_key_alloc_from_infos(&keys.tensor_key);
    keys.tensor_key.transfer_into(&mut tensor_key);
    let mut dense_to_sparse = host.glwe_switching_key_alloc_from_infos(&keys.dense_to_sparse);
    keys.dense_to_sparse.transfer_into(&mut dense_to_sparse);
    let mut sparse_to_dense = host.glwe_switching_key_alloc_from_infos(&keys.sparse_to_dense);
    keys.sparse_to_dense.transfer_into(&mut sparse_to_dense);
    GBFVBootstrappingKeys {
        automorphism_keys,
        tensor_key,
        dense_to_sparse,
        sparse_to_dense,
    }
}

/// The bootstrapping keys serialize, moved to host bytes: the stream opens with the Galois map
/// of the automorphism keys, its count then its least element, and reads back into the keys
/// [`GBFVBootstrappingSetup::alloc_keys`] gives for the same layouts, consumed in full and
/// serializing to the same bytes. The reader refuses a receiver of other Galois elements and an
/// automorphism key filed under another element than its own; the allocation refuses the
/// layouts the generation refuses, of the degree and rank of the tensor key.
pub fn test_gbfv_bootstrapping_keys_serialization<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    BE::OwnedBuf: CopyToHost,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let n: usize = module.n();
    let setup: GBFVBootstrappingSetup<BE> = keys_test_setup(module, 32);
    let layout: GLWELayout = TestLayouts::ct(n, 1);
    let (raw, _) = module.secret_pair(&layout, 1);
    let mut galois: Vec<i64> = setup.galois_elements(module, Degree(n as u32));
    galois.sort_unstable();
    let keys_layout: GBFVBootstrappingKeysLayout = bootstrapping_keys_layout(&galois, &layout, CT_K);
    let set = keys_on_host::<BE>(&module.bootstrapping_keys(
        &setup,
        &raw,
        &keys_layout,
        setup.generate_keys_tmp_bytes(module, &keys_layout),
        KEYS_TAG,
    ));

    let mut bytes: Vec<u8> = Vec::new();
    set.write_to(&mut bytes).unwrap();
    assert_eq!(
        bytes[..8],
        (galois.len() as u64).to_le_bytes(),
        "the stream opens with the count"
    );
    assert_eq!(bytes[8..16], galois[0].to_le_bytes(), "then the least Galois element");

    let mut read = keys_on_host::<BE>(&setup.alloc_keys(module, &keys_layout).unwrap());
    let mut reader: &[u8] = &bytes;
    read.read_from(&mut reader).unwrap();
    assert!(reader.is_empty(), "the reader consumes the whole stream");
    for (&g, key) in &read.automorphism_keys {
        assert_eq!(key.p(), g, "the key read under {g} is for {g}");
    }
    let mut again: Vec<u8> = Vec::new();
    read.write_to(&mut again).unwrap();
    assert!(again == bytes, "the keys read serialize to the bytes they were read from");

    // A receiver of other Galois elements.
    let mut other = keys_on_host::<BE>(&setup.alloc_keys(module, &keys_layout).unwrap());
    let mut moved = other.automorphism_keys.remove(&galois[0]).unwrap();
    moved.set_p(3);
    other.automorphism_keys.insert(3, moved);
    let err = other.read_from(&mut bytes.as_slice()).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    assert_eq!(
        err.to_string(),
        "the serialized Galois map holds other elements than its receiver's"
    );

    // A key filed under another element than its own: the key's stream opens with its element.
    let mut misfiled: Vec<u8> = bytes.clone();
    misfiled[16..24].copy_from_slice(&galois[1].to_le_bytes());
    let mut receiver = keys_on_host::<BE>(&setup.alloc_keys(module, &keys_layout).unwrap());
    let err = receiver.read_from(&mut misfiled.as_slice()).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    assert_eq!(
        err.to_string(),
        "an automorphism key's Galois element differs from its entry's"
    );

    // The allocation refuses the layouts the generation refuses.
    let refused = |keys_layout: &GBFVBootstrappingKeysLayout, message: &str| {
        let Err(err) = setup.alloc_keys(module, keys_layout) else {
            panic!("{message}: the allocation accepted invalid layouts");
        };
        assert_eq!(err.to_string(), format!("gbfv bootstrapping keys allocation: {message}"));
    };
    let mut small: GBFVBootstrappingKeysLayout = keys_layout.clone();
    small.tensor_key.n = Degree(32);
    refused(
        &small,
        "the tensor key's degree must be a power of two between the dimension and the module degree",
    );
    refused(
        &bootstrapping_keys_layout(&galois[1..], &layout, CT_K),
        "the automorphism key layouts must be exactly those of the Galois elements of the setup",
    );
    let mut other_degree: GBFVBootstrappingKeysLayout = keys_layout.clone();
    other_degree.dense_to_sparse.n = Degree(n as u32 / 2);
    refused(&other_degree, "a key layout's degree or ranks differ from the tensor key's");
}
