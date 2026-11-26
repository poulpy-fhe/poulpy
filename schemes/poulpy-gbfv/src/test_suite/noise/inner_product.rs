//! The inner product of bootstrapping and its refusals.

use std::sync::Arc;

use dashu_int::{
    IBig, UBig,
    ops::{BitTest, RemEuclid, UnsignedAbs},
};
use poulpy_core::layouts::{GLWELayout, GLWESwitchingKeyLayout, IntPolyInfos, TorusPrecision};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::GBFVInnerProductOps,
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVGrid, GBFVInfos, GBFVPlaintextModulus},
    oep::{GBFVEncryptionImpl, GBFVInnerProductImpl},
    test_suite::helpers::{
        encoding::pseudo_random,
        encryption::{
            CT_BASE2K, EncryptionSources, GBFVEncryptionTestModule, ciphertext_state, ct_layout_at, decrypt, dirty, encrypt,
            flattened_plaintext, prepare,
        },
        inner_product::{inner_product, inner_product_sparse_k},
        keys::{
            PreparedSwitchingKey, RawSecret, encapsulation_keys_raw, prepare_switching_key, secret_pair, switching_key_layout,
        },
    },
};

/// The prepared sparse-secret encapsulation keys `(dense_to_sparse, sparse_to_dense)` of the
/// dense secret `sk`, of the layouts `dense_to_sparse_layout` and `sparse_to_dense_layout`,
/// generated as [`GBFVBootstrappingSetup::generate_keys`] generates them, with a sparse secret of
/// `hamming_weight` non-zero coefficients.
fn encapsulation_keys<BE>(
    module: &Module<BE>,
    dense_to_sparse_layout: &GLWESwitchingKeyLayout,
    sparse_to_dense_layout: &GLWESwitchingKeyLayout,
    sk: &RawSecret<BE>,
    hamming_weight: usize,
    seed: u8,
) -> (PreparedSwitchingKey<BE>, PreparedSwitchingKey<BE>)
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let (dense_to_sparse, sparse_to_dense) = encapsulation_keys_raw(
        module,
        dense_to_sparse_layout,
        sparse_to_dense_layout,
        sk,
        hamming_weight,
        seed,
    );
    (
        prepare_switching_key(module, &dense_to_sparse),
        prepare_switching_key(module, &sparse_to_dense),
    )
}

/// The inner product of a ciphertext of `m` under the BFV modulus `p`, with the sparse-secret
/// encapsulation keys, decrypts under `p^2` to `p m + e'` on the grid of `p^2` and under
/// `p` to `m + e'` on the grid of `p`, `|e'| <= h / 2 + 2` for a sparse secret of `h` non-zero
/// coefficients: the rounding errors times the sparse secret, the error of the switches being
/// negligible. For `p = 2^16 + 1` and `p = 29 * 2^57 + 1`; the result records the grid's
/// modulus.
pub fn test_gbfv_inner_product<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVInnerProductImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x91);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, 14 * CT_BASE2K);
    let (raw, sk) = secret_pair(module, &layout, 1);
    let hamming_weight: usize = 32.min(n / 4);
    let bound: UBig = UBig::from(hamming_weight / 2 + 2);
    for p in [65_537i64, 4_179_340_454_199_820_289] {
        let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[p]).unwrap());
        let sparse_k: usize = inner_product_sparse_k(&t);
        let (dense_to_sparse, sparse_to_dense) = encapsulation_keys(
            module,
            &switching_key_layout(&ct_layout_at(n, 1, sparse_k), CT_BASE2K),
            &switching_key_layout(&layout, CT_BASE2K),
            &raw,
            hamming_weight,
            5,
        );
        let (pt, flat) = flattened_plaintext(module, &t, &pseudo_random(n, p as u64 % 89, 52));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(
            module,
            &mut ct,
            &pt,
            &prepare(module, &t, &layout, pt.encoded_k()),
            &sk,
            &mut sources,
        )
        .unwrap();
        for (modulus, scale) in [(Arc::new(t.square().unwrap()), IBig::from(p)), (t.clone(), IBig::ONE)] {
            let m: IBig = IBig::from(modulus.characteristic().clone());
            let context: String = format!("p={p}, M={m}");
            let grid: GBFVGrid<BE> = GBFVGrid::new(module, &modulus).unwrap();
            let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            dirty::<BE>(&mut dst, 0x5A);
            inner_product(
                module,
                &grid,
                &mut dst,
                &ct,
                sparse_k,
                &dense_to_sparse,
                &sparse_to_dense,
                None,
            )
            .unwrap();
            assert!(
                dst.ptxt_mod().is_some_and(|recorded| Arc::ptr_eq(recorded, &modulus)),
                "{context}: must record the grid's modulus"
            );
            let prepared = prepare(module, &modulus, &layout, TorusPrecision((m.bit_len() + 2) as u32));
            let decrypted: Vec<IBig> = decrypt(module, &dst, &prepared, &sk, CT_BASE2K).unwrap();
            for (i, (got, want)) in decrypted.iter().zip(&flat).enumerate() {
                let error: IBig = IBig::from((got - &scale * want + (&m >> 1)).rem_euclid(&m)) - (&m >> 1);
                assert!((&error).unsigned_abs() <= bound, "{context}: coefficient {i} off by {error}");
            }
        }
    }
}

/// `gbfv_inner_product` refuses, before writing the destination: a ciphertext that records no
/// plaintext modulus or one whose powers do not give the grid's modulus, a zero sparse
/// precision, a dense-to-sparse key that does not cover the sparse ciphertext, a sparse-to-dense
/// key that does not cover the destination, a destination of another rank and an arena below
/// the query.
pub fn test_gbfv_inner_product_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVInnerProductImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    const OP: &str = "gbfv_inner_product";
    let mut sources: EncryptionSources = EncryptionSources::new(0x92);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, 8 * CT_BASE2K);
    let (raw, sk) = secret_pair(module, &layout, 1);
    let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[65_537]).unwrap());
    let sparse_k: usize = inner_product_sparse_k(&t);
    let sparse_key: GLWESwitchingKeyLayout = switching_key_layout(&ct_layout_at(n, 1, sparse_k), CT_BASE2K);
    let dense_key: GLWESwitchingKeyLayout = switching_key_layout(&layout, CT_BASE2K);
    let (dense_to_sparse, sparse_to_dense) = encapsulation_keys(module, &sparse_key, &dense_key, &raw, 16, 6);
    let grid: GBFVGrid<BE> = GBFVGrid::new(module, &Arc::new(t.square().unwrap())).unwrap();
    let (pt, _) = flattened_plaintext(module, &t, &pseudo_random(n, 3, 52));
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    encrypt(
        module,
        &mut ct,
        &pt,
        &prepare(module, &t, &layout, pt.encoded_k()),
        &sk,
        &mut sources,
    )
    .unwrap();

    let refused = |dst: &mut GBFVCiphertextOwned<BE>,
                   a: &GBFVCiphertextOwned<BE>,
                   grid: &GBFVGrid<BE>,
                   sparse_k: usize,
                   keys: (&PreparedSwitchingKey<BE>, &PreparedSwitchingKey<BE>),
                   bytes: Option<usize>,
                   message: &str| {
        dirty::<BE>(dst, 0x3C);
        let before = ciphertext_state::<BE>(dst);
        let err = inner_product(module, grid, dst, a, sparse_k, keys.0, keys.1, bytes).unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert!(
            ciphertext_state::<BE>(dst) == before,
            "{message}: a refused call wrote the destination"
        );
    };
    let keys = (&dense_to_sparse, &sparse_to_dense);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused(
        &mut dst,
        &fresh,
        &grid,
        sparse_k,
        keys,
        None,
        "the ciphertext records no plaintext modulus",
    );
    let wide: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap());
    let other: GBFVGrid<BE> = GBFVGrid::new(module, &Arc::new(wide.square().unwrap())).unwrap();
    refused(
        &mut dst,
        &ct,
        &other,
        sparse_k,
        keys,
        None,
        "the grid's modulus must be p or p^2, p the integer plaintext modulus of the ciphertext",
    );
    refused(&mut dst, &ct, &grid, 0, keys, None, "the sparse precision must be positive");
    refused(
        &mut dst,
        &ct,
        &grid,
        sparse_k + CT_BASE2K,
        keys,
        None,
        "the switching key does not cover the input",
    );
    refused(
        &mut dst,
        &ct,
        &grid,
        sparse_k,
        (&dense_to_sparse, &dense_to_sparse),
        None,
        "the switching key does not cover the input",
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout_at(n, 2, 8 * CT_BASE2K));
    refused(
        &mut rank2,
        &ct,
        &grid,
        sparse_k,
        keys,
        None,
        "ciphertext operand and destination ranks differ",
    );
    let bytes: usize = module.gbfv_inner_product_tmp_bytes(
        &dst,
        &ct,
        &grid,
        TorusPrecision(sparse_k as u32),
        &dense_to_sparse,
        &sparse_to_dense,
    );
    refused(
        &mut dst,
        &ct,
        &grid,
        sparse_k,
        keys,
        Some(bytes - 1),
        "scratch below its query",
    );
}
