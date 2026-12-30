//! Key lifecycle and packed-to-prepared integer parity.
use super::{
    GlweSnapshot, ParityBackend, assert_panics_with, assert_untagged, fixture_glwe, gglwe_prepared_bytes, snapshot_glwe,
    snapshot_prepared_bits,
};
use crate::{
    api::{
        BDDCircuitExecute1WTo1W, BDDCircuitExecute2WTo1W, BDDKeyEncryptSk, BDDKeyPreparedFactory, BlindRotationKeyEncryptSk,
        BlindRotationKeyPreparedFactory, CircuitBootstrappingExecute, CircuitBootstrappingKeyEncryptSk,
        CircuitBootstrappingKeyPreparedFactory, FheUintDiv, FheUintDivu, FheUintEq, FheUintIdentity, FheUintMax, FheUintMaxu,
        FheUintMin, FheUintMinu, FheUintMul, FheUintNe, FheUintNeg, FheUintNot, FheUintPrepare, FheUintPreparedEncryptSk,
        FheUintRotl, FheUintRotr, FheUintSelect, FheUintSge, FheUintSgeu, FheUintSgt, FheUintSgtu, FheUintSle, FheUintSleu,
        FheUintSll, FheUintSra, FheUintSrl, FheUintXor, GLWECmux,
    },
    bootstrapping::CGGI,
    circuits,
    layouts::{
        BDDKey, BDDKeyInfos, BDDKeyLayout, BDDKeyPrepared, BlindRotationKeyLayout, CircuitBootstrappingKeyInfos,
        CircuitBootstrappingKeyLayout, FheUint, FheUintDivisionPlan, FheUintPrepared, FheUintPreparedFactory, GetGGSWBit,
    },
    reference::{
        bdd::{BDDKeyEncryptSkReference, FheUintPreparedEncryptSkReference},
        circuit_bootstrapping::CircuitBootstrappingKeyEncryptSkReference,
    },
};
use poulpy_core::test_suite::{assert_refuses_before_scratch, with_scratch};
use poulpy_core::{
    GGSWEncryptSk, GLWEAdd, GLWEAutomorphismKeyEncryptSk, GLWECopy, GLWEExternalProduct, GLWEKeyswitch, GLWENormalize, GLWEPack,
    GLWERotate, GLWESub, GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk, GLWEToLWEKeyEncryptSk, GLWETrace, GLWEZero,
    LWEFromGLWE, LWESampleExtract, TransferInto,
    api::{
        GGLWEToGGSWKeyPreparedFactory, GGSWPreparedFactory, GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory,
        GLWESecretSampling, GLWESwitchingKeyPreparedFactory, GLWEToLWEKeyPreparedFactory, LWESecretSampling,
    },
    layouts::{
        GGLWEInfos, GGLWEPreparedToBackendRef, GGSWInfos, GGSWLayout, GGSWPreparedToBackendRef, GLWEAlloc,
        GLWEAutomorphismKeyLayout, GLWEInfos, GLWELayout, GLWESecretAlloc, GLWESwitchingKeyAlloc, GLWESwitchingKeyLayout,
        GLWETensorKeyLayout, GLWEToLWEKeyAlloc, GLWEToLWEKeyLayout, LWEAlloc, LWEInfos, LWESecretAlloc, SetGaloisElement,
    },
};
use poulpy_hal::api::VecZnxAddAssign;
use poulpy_hal::layouts::{HostBytesBackend, Module, ScratchArena, WriterTo};

fn key_layout(n: usize, bridge: bool) -> BDDKeyLayout {
    let rank = if bridge { 2usize } else { 1 };
    let aux = n.ilog2() as usize;
    BDDKeyLayout {
        cbt_layout: CircuitBootstrappingKeyLayout {
            brk_layout: BlindRotationKeyLayout {
                n_glwe: n.into(),
                n_lwe: 6usize.into(),
                base2k: 13usize.into(),
                dnum: 3usize.into(),
                k_aux: (13 + aux).into(),
                rank: rank.into(),
            },
            atk_layout: GLWEAutomorphismKeyLayout {
                n: n.into(),
                base2k: 11usize.into(),
                dnum: 4usize.into(),
                k_digit: 11usize.into(),
                k_aux: (11 + aux).into(),
                rank: rank.into(),
            },
            // Covers the output GGSW, which the row expansion switches.
            tsk_layout: GLWETensorKeyLayout {
                n: n.into(),
                base2k: 12usize.into(),
                dnum: 5usize.into(),
                k_digit: 12usize.into(),
                k_aux: (12 + aux).into(),
                rank: rank.into(),
            },
        },
        ks_glwe_layout: bridge.then_some(GLWESwitchingKeyLayout {
            n: n.into(),
            base2k: 12usize.into(),
            dnum: 4usize.into(),
            k_digit: 12usize.into(),
            k_offset: poulpy_core::layouts::TorusPrecision(0),
            k_aux: (12 + aux).into(),
            rank_in: rank.into(),
            rank_out: 1usize.into(),
        }),
        ks_lwe_layout: GLWEToLWEKeyLayout {
            n: n.into(),
            base2k: 11usize.into(),
            dnum: 4usize.into(),
            k_aux: (11 + aux).into(),
            rank_in: 1usize.into(),
        },
    }
}

/// The byte query counts the allocated components, and both forms refuse a
/// switching key of another degree than the module's.
fn check_prepared_allocation<BE: ParityBackend>(
    module: &Module<BE>,
    layout: &BDDKeyLayout,
    key: &BDDKeyPrepared<BE::OwnedBuf, CGGI, BE>,
) where
    Module<BE>: BDDKeyPreparedFactory<CGGI, BE>
        + CircuitBootstrappingKeyPreparedFactory<CGGI, BE>
        + BlindRotationKeyPreparedFactory<CGGI, BE>
        + GGSWPreparedFactory<BE>
        + GGLWEToGGSWKeyPreparedFactory<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWESwitchingKeyPreparedFactory<BE>
        + GLWEToLWEKeyPreparedFactory<BE>,
{
    let bytes = super::circuit_bootstrapping::prepared_key_bytes(&key.cbt)
        + gglwe_prepared_bytes::<BE, _>(&key.ks_lwe)
        + key.ks_glwe.as_ref().map_or(0, gglwe_prepared_bytes::<BE, _>);
    assert_eq!(module.bdd_key_prepared_bytes_of_from_infos(layout), bytes);
    let half = (module.n() / 2).into();
    let mut foreign = vec![BDDKeyLayout {
        ks_lwe_layout: GLWEToLWEKeyLayout {
            n: half,
            ..layout.ks_lwe_layout
        },
        ..*layout
    }];
    if let Some(ks_glwe) = layout.ks_glwe_layout {
        foreign.push(BDDKeyLayout {
            ks_glwe_layout: Some(GLWESwitchingKeyLayout { n: half, ..ks_glwe }),
            ..*layout
        });
    }
    for foreign in &foreign {
        assert_panics_with(
            "bdd_key_prepared_alloc_from_infos: key degree differs from the module degree",
            || module.bdd_key_prepared_alloc_from_infos(foreign),
        );
        assert_panics_with(
            "bdd_key_prepared_bytes_of_from_infos: key degree differs from the module degree",
            || module.bdd_key_prepared_bytes_of_from_infos(foreign),
        );
    }
}

fn raw_key_bytes<BE: ParityBackend>(
    module: &Module<BE>,
    key: &BDDKey<BE::OwnedBuf, CGGI, i64>,
    layout: &BDDKeyLayout,
) -> Vec<u8> {
    let host = Module::<HostBytesBackend>::new(module.n() as u64);
    let mut copy = BDDKey::alloc_from_infos(&host, layout);
    key.transfer_into(&mut copy);
    let mut bytes = Vec::new();
    copy.write_to(&mut bytes).unwrap();
    bytes
}

fn observe<BE: ParityBackend>(
    module: &Module<BE>,
    value: &FheUintPrepared<BE::OwnedBuf, u8, BE>,
) -> (GGSWLayout, Vec<GlweSnapshot>)
where
    Module<BE>: GLWEExternalProduct<BE>,
{
    let layout = GLWELayout {
        n: value.n(),
        base2k: 12usize.into(),
        k: 29usize.into(),
        rank: value.rank(),
    };
    let input = fixture_glwe(module, &layout, 53);
    (
        value.ggsw_layout(),
        value
            .bits
            .iter()
            .map(|bit| {
                let mut output = fixture_glwe(module, &layout, 59);
                with_scratch::<BE, _>(module.glwe_external_product_tmp_bytes(&output, &input, bit), |s| {
                    module.glwe_external_product(&mut output, &input, &bit.to_backend_ref(), s)
                });
                snapshot_glwe::<BE, _>(&output)
            })
            .collect(),
    )
}

/// Switching once and extracting each bit must agree with eight independent single-bit extractions.
fn check_bit_extraction<BE: ParityBackend>(
    module: &Module<BE>,
    input: &FheUint<BE::OwnedBuf, u8, i64>,
    key: &BDDKeyPrepared<BE::OwnedBuf, CGGI, BE>,
) where
    Module<BE>: GLWERotate<BE> + GLWEKeyswitch<BE> + LWEFromGLWE<BE> + LWESampleExtract<BE>,
{
    let ks = key.ks_glwe.as_ref().map(GGLWEPreparedToBackendRef::to_backend_ref);
    let kl = key.ks_lwe.to_backend_ref();
    let mut switched = module.glwe_alloc_from_infos(&GLWELayout {
        rank: 1usize.into(),
        ..input.glwe_layout()
    });
    let mut rotated = module.glwe_alloc_from_infos(&switched);
    let mut lwe_layout = input.lwe_layout();
    lwe_layout.n = key.cbt.brk_infos().n_lwe;
    let mut single = module.lwe_alloc_from_infos(&lwe_layout);
    let mut extracted = module.lwe_alloc_from_infos(&lwe_layout);
    let bytes = FheUint::<BE::OwnedBuf, u8, i64>::get_bit_lwe_tmp_bytes(module, &single, input, ks.as_ref(), &kl);
    with_scratch::<BE, _>(bytes, |s| input.switch_to_lwe_key(module, &mut switched, ks.as_ref(), &kl, s));
    for bit in 0..8 {
        let index = bit * module.n() / 8;
        assert_eq!(FheUint::<BE::OwnedBuf, u8, i64>::bit_lwe_index(module, bit), index);
        for (logical, offset) in [(bit, 2 * bit), (bit + 8, 2 * bit + 1)] {
            assert_eq!(
                FheUint::<BE::OwnedBuf, u16, i64>::bit_lwe_index(module, logical),
                offset * module.n() / 16
            );
        }
        module.glwe_rotate(-(index as i64), &mut rotated, &switched);
        module.lwe_sample_extract(&mut extracted, &rotated);
        with_scratch::<BE, _>(bytes, |s| input.get_bit_lwe(module, bit, &mut single, ks.as_ref(), &kl, s));
        assert_eq!(
            BE::to_host_bytes(single.body().data()),
            BE::to_host_bytes(extracted.body().data())
        );
        assert_eq!(
            BE::to_host_bytes(single.mask().data()),
            BE::to_host_bytes(extracted.mask().data())
        );
    }
}

fn check_select_parity<BR: ParityBackend, BT: ParityBackend>(
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
    res_ref: &FheUintPrepared<BR::OwnedBuf, u8, BR>,
    res_test: &FheUintPrepared<BT::OwnedBuf, u8, BT>,
    input_test: &FheUint<BT::OwnedBuf, u8, i64>,
) where
    Module<BR>: GLWECmux<BR>,
    Module<BT>: GLWECmux<BT>,
{
    let output = res_ref.ggsw_layout();
    let bits_layout = input_test.glwe_layout();
    assert_panics_with("invalid packed selection layouts", || {
        input_test.select_tmp_bytes(module_test, &bits_layout, &output, &bits_layout, &bits_layout)
    });
    let packed = GLWELayout {
        base2k: output.base2k,
        k: (output.k_digit.as_usize() * output.dnum.as_usize()).into(),
        ..bits_layout
    };
    let invalid = GGSWLayout {
        n: (module_test.n() * 2).into(),
        ..output
    };
    let short = GGSWLayout {
        dnum: 1usize.into(),
        ..output
    };
    assert_panics_with("invalid packed selection layouts", || {
        input_test.select_tmp_bytes(module_test, &packed, &short, &packed, &packed)
    });
    assert_panics_with("invalid packed word degree", || {
        input_test.select_tmp_bytes(module_test, &packed, &invalid, &packed, &packed)
    });
    let branches = [81, 82].map(|seed| FheUint::<_, u8, i64> {
        bits: fixture_glwe(module_ref, &packed, seed),
        _phantom: std::marker::PhantomData,
    });
    let [a, b] = &branches;
    let mut x = FheUint::<_, u8, i64>::alloc_from_infos(module_test, &packed);
    let mut y = FheUint::<_, u8, i64>::alloc_from_infos(module_test, &packed);
    a.transfer_into(&mut x);
    b.transfer_into(&mut y);
    let mut r = FheUint::<_, u8, i64>::alloc_from_infos(module_ref, &packed);
    let mut t = FheUint::<_, u8, i64>::alloc_from_infos(module_test, &packed);
    let rb = r.select_tmp_bytes(module_ref, &packed, &output, a, b);
    let tb = t.select_tmp_bytes(module_test, &packed, &output, &x, &y);
    let before = snapshot_glwe::<BT, _>(&t);
    assert_refuses_before_scratch::<BT>(tb, "invalid packed selection layouts", |s| {
        t.select(module_test, res_test.get_bit(0), &x, input_test, s)
    });
    assert_refuses_before_scratch::<BT>(tb - 1, "glwe_cmux: insufficient scratch", |s| {
        t.select(module_test, res_test.get_bit(0), &x, &y, s)
    });
    assert_eq!(before, snapshot_glwe::<BT, _>(&t));
    with_scratch::<BR, _>(rb, |s| r.select(module_ref, res_ref.get_bit(0), a, b, s));
    with_scratch::<BT, _>(tb, |s| t.select(module_test, res_test.get_bit(0), &x, &y, s));
    assert_eq!(snapshot_glwe::<BR, _>(&r), snapshot_glwe::<BT, _>(&t));
}

fn staged<BE: ParityBackend>(
    module: &Module<BE>,
    a: &FheUintPrepared<BE::OwnedBuf, u8, BE>,
    b: &FheUintPrepared<BE::OwnedBuf, u8, BE>,
    key: &mut BDDKeyPrepared<BE::OwnedBuf, CGGI, BE>,
) -> [GlweSnapshot; 5]
where
    Module<BE>: GLWEAdd<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWESub<BE>
        + GLWEPack<BE>
        + GLWENormalize<BE>
        + GLWETrace<BE>
        + GLWECopy<BE>
        + GLWEZero<BE>
        + VecZnxAddAssign<BE>
        + GLWERotate<BE>
        + CircuitBootstrappingExecute<CGGI, BE>
        + GLWECmux<BE>
        + GGSWPreparedFactory<BE>
        + FheUintPrepare<CGGI, BE>,
{
    let layout = GLWELayout {
        n: a.n(),
        rank: a.rank(),
        base2k: a.base2k(),
        k: if a.rank().as_usize() == 1 { 30usize } else { 27 }.into(),
    };
    let mut res = FheUint {
        bits: fixture_glwe(module, &layout, 83),
        _phantom: std::marker::PhantomData,
    };
    let before = [a, b].map(|w| snapshot_prepared_bits(&w.bits));
    let bytes = res.mul_tmp_bytes(module, &layout, a, b, key);
    let original = snapshot_glwe::<BE, _>(&res);
    let p = module.glwe_pack_galois_elements_iter(layout.n).last().unwrap();
    let mut wrong = module.glwe_automorphism_key_prepared_alloc_from_infos(&GLWEAutomorphismKeyLayout {
        rank: (3 - layout.rank.as_usize()).into(),
        ..key.cbt.atk_infos()
    });
    wrong.set_p(p);
    let valid = key.cbt.atk.insert(p, wrong).unwrap();
    assert_refuses_before_scratch::<BE>(bytes, "packing key rank differs from the output rank", |s| {
        res.mul(module, a, b, key, s)
    });
    key.cbt.atk.insert(p, valid);
    assert!(original == snapshot_glwe::<BE, _>(&res));
    with_scratch::<BE, _>(bytes, |s| res.mul(module, a, b, key, s));
    let product = snapshot_glwe::<BE, _>(&res);
    let mut signed = FheUintDivisionPlan::new(module, &layout, a, key);
    let signed_bytes = res.div_tmp_bytes(module, &layout, a, b, signed.layout(), key);
    with_scratch::<BE, _>(signed_bytes, |s| res.div(module, a, b, &mut signed, key, s));
    let quotient = snapshot_glwe::<BE, _>(&res);
    if let Some(bridge) = key.ks_glwe.take() {
        let snapshot = |plan: &FheUintDivisionPlan<u8, BE, true>| {
            (
                snapshot_glwe::<BE, _>(&plan.packed),
                plan.words
                    .iter()
                    .map(|word| snapshot_prepared_bits(&word.bits))
                    .collect::<Vec<_>>(),
            )
        };
        let workspace = snapshot(&signed);
        assert_refuses_before_scratch::<BE>(signed_bytes, "incompatible word extraction key", |s| {
            res.div(module, b, a, &mut signed, key, s)
        });
        assert!(workspace == snapshot(&signed));
        assert!(quotient == snapshot_glwe::<BE, _>(&res));
        key.ks_glwe = Some(bridge);
    }
    let mut unsigned = FheUintDivisionPlan::new(module, &layout, a, key);
    let bytes = res.divu_tmp_bytes(module, &layout, a, b, unsigned.layout(), key);
    with_scratch::<BE, _>(bytes, |s| res.divu(module, a, b, &mut unsigned, key, s));
    let unsigned_quotient = snapshot_glwe::<BE, _>(&res);
    with_scratch::<BE, _>(signed_bytes, |s| res.div(module, b, a, &mut signed, key, s));
    let reversed = snapshot_glwe::<BE, _>(&res);
    with_scratch::<BE, _>(bytes, |s| res.divu(module, b, a, &mut unsigned, key, s));
    assert!(before == [a, b].map(|w| snapshot_prepared_bits(&w.bits)));
    let outputs = [product, quotient, unsigned_quotient, reversed, snapshot_glwe::<BE, _>(&res)];
    assert_untagged("staged arithmetic", &outputs);
    outputs
}

/// Transfers a single raw BDD key and packed input, prepares independently, and
/// checks every prepared bit through a coefficient-domain external product.
/// Covers optional rank switching, full/custom ranges, empty ranges, reuse, and
/// supported worker counts. Prepared representations are never compared as bytes.
pub fn test_lifecycle_parity<BR: ParityBackend, BT: ParityBackend>(module_ref: &Module<BR>, module_test: &Module<BT>)
where
    Module<BR>: BDDKeyEncryptSk<CGGI, BR>
        + BDDKeyPreparedFactory<CGGI, BR>
        + CircuitBootstrappingKeyPreparedFactory<CGGI, BR>
        + BlindRotationKeyPreparedFactory<CGGI, BR>
        + GGLWEToGGSWKeyPreparedFactory<BR>
        + GLWEAutomorphismKeyPreparedFactory<BR>
        + GLWESwitchingKeyPreparedFactory<BR>
        + GLWEToLWEKeyPreparedFactory<BR>
        + FheUintPrepare<CGGI, BR>
        + GGSWPreparedFactory<BR>
        + GLWEExternalProduct<BR>
        + GLWESecretSampling<BR>
        + LWESecretSampling<BR>
        + BDDCircuitExecute1WTo1W<BR>
        + BDDCircuitExecute2WTo1W<BR>
        + GLWEAdd<BR>
        + GLWESub<BR>
        + GLWEPack<BR>
        + GLWENormalize<BR>
        + GLWETrace<BR>
        + GLWECopy<BR>
        + GLWEZero<BR>
        + VecZnxAddAssign<BR>
        + GLWERotate<BR>
        + CircuitBootstrappingExecute<CGGI, BR>
        + GLWECmux<BR>,
    Module<BT>: poulpy_hal::api::ModuleNew<BT>
        + BDDKeyPreparedFactory<CGGI, BT>
        + CircuitBootstrappingKeyPreparedFactory<CGGI, BT>
        + BlindRotationKeyPreparedFactory<CGGI, BT>
        + GGLWEToGGSWKeyPreparedFactory<BT>
        + GLWEAutomorphismKeyPreparedFactory<BT>
        + GLWESwitchingKeyPreparedFactory<BT>
        + GLWEToLWEKeyPreparedFactory<BT>
        + CircuitBootstrappingExecute<CGGI, BT>
        + FheUintPrepare<CGGI, BT>
        + GLWERotate<BT>
        + GLWEKeyswitch<BT>
        + LWEFromGLWE<BT>
        + LWESampleExtract<BT>
        + GGSWPreparedFactory<BT>
        + GLWEExternalProduct<BT>
        + BDDCircuitExecute1WTo1W<BT>
        + BDDCircuitExecute2WTo1W<BT>
        + GLWEAdd<BT>
        + GLWESub<BT>
        + GLWEPack<BT>
        + GLWENormalize<BT>
        + GLWETrace<BT>
        + GLWECopy<BT>
        + GLWEZero<BT>
        + VecZnxAddAssign<BT>
        + GLWECmux<BT>,
{
    assert_eq!(module_ref.n(), module_test.n());
    for bridge in [false, true] {
        let layout = key_layout(module_ref.n(), bridge);
        let rank = layout.cbt_layout.brk_layout.rank;
        let output = GGSWLayout {
            n: module_ref.n().into(),
            base2k: 15usize.into(),
            dnum: 2usize.into(),
            k_digit: 15usize.into(),
            k_aux: (15 + module_ref.n().ilog2() as usize).into(),
            rank,
        };
        let mut sk = module_ref.glwe_secret_alloc(rank);
        module_ref.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut module_ref.source([61; 32]));
        let mut sk_lwe = module_ref.lwe_secret_alloc(6usize.into());
        module_ref.lwe_secret_fill_binary_block(&mut sk_lwe, 3, &mut module_ref.source([67; 32]));
        let mut raw_ref = BDDKey::alloc_from_infos(module_ref, &layout);

        with_scratch::<BR, _>(module_ref.bdd_key_encrypt_sk_tmp_bytes(&layout), |s| {
            module_ref.bdd_key_encrypt_sk(
                &mut raw_ref,
                &sk_lwe,
                &sk,
                &mut module_ref.source([71; 32]),
                &mut module_ref.source([73; 32]),
                s,
            )
        });
        let mut raw_test = BDDKey::alloc_from_infos(module_test, &layout);
        raw_ref.transfer_into(&mut raw_test);
        assert!(
            raw_key_bytes(module_ref, &raw_ref, &layout) == raw_key_bytes(module_test, &raw_test, &layout),
            "raw key transfer mismatch"
        );
        let mut key_ref = module_ref.bdd_key_prepared_alloc_from_infos(&layout);
        let mut key_test = module_test.bdd_key_prepared_alloc_from_infos(&layout);
        check_prepared_allocation(module_ref, &layout, &key_ref);
        check_prepared_allocation(module_test, &layout, &key_test);
        // A late switching-key refusal would already have changed the prepared block size.
        let before = key_test.cbt.block_size();
        assert_ne!(before, raw_test.cbt.block_size());
        let mut invalid = BDDKey::alloc_from_infos(module_test, &layout);
        raw_test.transfer_into(&mut invalid);
        if let Some(mut ks) = layout.ks_glwe_layout {
            ks.k_offset = 1usize.into();
            invalid.ks_glwe = Some(module_test.glwe_switching_key_alloc_from_infos(&ks));
        } else {
            let mut ks = layout.ks_lwe_layout.gglwe_layout();
            ks.k_offset = 1usize.into();
            invalid.ks_lwe = module_test.glwe_to_lwe_key_alloc_from_infos(&ks);
        }
        assert_refuses_before_scratch::<BT>(
            module_test.bdd_key_prepare_tmp_bytes(&layout),
            "BDD switching key layout or module degree mismatch",
            |s| module_test.bdd_key_prepare(&mut key_test, &invalid, s),
        );
        assert_eq!(before, key_test.cbt.block_size());
        with_scratch::<BR, _>(module_ref.bdd_key_prepare_tmp_bytes(&layout), |s| {
            module_ref.bdd_key_prepare(&mut key_ref, &raw_ref, s)
        });
        with_scratch::<BT, _>(module_test.bdd_key_prepare_tmp_bytes(&layout), |s| {
            module_test.bdd_key_prepare(&mut key_test, &raw_test, s)
        });
        assert_eq!(key_ref.cbt_infos().brk_layout, key_test.cbt_infos().brk_layout);
        assert_eq!(key_ref.ks_lwe_infos(), key_test.ks_lwe_infos());
        assert_eq!(key_ref.ks_glwe_infos(), key_test.ks_glwe_infos());
        let bits_layout = GLWELayout {
            n: module_ref.n().into(),
            base2k: 14usize.into(),
            k: 31usize.into(),
            rank,
        };
        let input_ref = FheUint::<_, u8, i64> {
            bits: fixture_glwe(module_ref, &bits_layout, 79),
            _phantom: std::marker::PhantomData,
        };
        let mut input_test = FheUint::<_, u8, i64>::alloc_from_infos(module_test, &bits_layout);
        input_ref.transfer_into(&mut input_test);
        check_bit_extraction(module_test, &input_test, &key_test);
        let mut res_ref = module_ref.fhe_uint_prepared_alloc_from_infos(&output);
        let mut res_test = module_test.fhe_uint_prepared_alloc_from_infos(&output);
        let br_bytes = module_ref.fhe_uint_prepare_tmp_bytes(3, 1, &output, &bits_layout, &layout);
        let bt_bytes = module_test.fhe_uint_prepare_tmp_bytes(3, 1, &output, &bits_layout, &layout);
        with_scratch::<BR, _>(br_bytes, |s| {
            module_ref.fhe_uint_prepare(&mut res_ref, &input_ref, &key_ref, s)
        });
        with_scratch::<BT, _>(bt_bytes, |s| {
            module_test.fhe_uint_prepare(&mut res_test, &input_test, &key_test, s)
        });
        assert_eq!(observe(module_ref, &res_ref), observe(module_test, &res_test));
        assert_panics_with("parallel worker count must be non-zero", || {
            module_test.fhe_uint_prepare_custom_multi_thread_tmp_bytes(0, 1, 3, &output, &bits_layout, &layout)
        });
        let plan = key_test.cbt.prepare_to_constant(module_test, 1, 1, &output);
        let invalid = key_test.cbt.prepare_to_constant(module_test, 2, 1, &output);
        let other_layout = GGSWLayout {
            dnum: 1usize.into(),
            ..output
        };
        let wrong_output = key_test.cbt.prepare_to_constant(module_test, 1, 1, &other_layout);
        let input_before = snapshot_glwe::<BT, _>(&input_test);
        for (invalid, message) in [
            (&invalid, "fhe_uint_prepare: expected a binary constant plan"),
            (&wrong_output, "circuit-bootstrapping plan/output layout mismatch"),
        ] {
            let before = snapshot_prepared_bits(&res_test.bits);
            assert_refuses_before_scratch::<BT>(bt_bytes, message, |s| {
                module_test.fhe_uint_prepare_custom_multi_thread(1, &mut res_test, &input_test, 1, 1, Some(invalid), &key_test, s)
            });
            assert!(before == snapshot_prepared_bits(&res_test.bits));
        }
        let before = snapshot_prepared_bits(&res_test.bits);
        let foreign = Module::<BT>::new((2 * module_test.n()) as u64);
        assert_refuses_before_scratch::<BT>(bt_bytes, "invalid packed word degree", |s| {
            foreign.fhe_uint_prepare_custom_multi_thread(1, &mut res_test, &input_test, 1, 1, Some(&plan), &key_test, s)
        });
        assert!(before == snapshot_prepared_bits(&res_test.bits));
        let table = key_test.cbt.brk.x_pow_a.replace(Vec::new());
        assert_refuses_before_scratch::<BT>(bt_bytes, "incomplete monomial table", |s| {
            module_test.fhe_uint_prepare_custom_multi_thread(1, &mut res_test, &input_test, 1, 1, Some(&plan), &key_test, s)
        });
        assert!(before == snapshot_prepared_bits(&res_test.bits));
        key_test.cbt.brk.x_pow_a = table;

        // No binary LUT fits this layout. An empty range only clears the selectors.
        let empty_layout = GGSWLayout {
            dnum: (module_test.n() / 2).into(),
            k_digit: 1usize.into(),
            k_aux: 2usize.into(),
            ..output
        };
        let mut empty = module_test.fhe_uint_prepared_alloc_from_infos(&empty_layout);
        let bytes = module_test.fhe_uint_prepare_custom_multi_thread_tmp_bytes(2, 0, 3, &empty_layout, &bits_layout, &layout);
        assert_eq!(bytes, 0);
        with_scratch::<BT, _>(bytes, |s| {
            module_test.fhe_uint_prepare_custom_multi_thread(2, &mut empty, &input_test, 3, 0, None, &key_test, s)
        });
        assert!(
            snapshot_prepared_bits(&empty.bits)
                .iter()
                .all(|bit| bit.bytes.iter().all(|&b| b == 0))
        );

        let ranges = [(1usize, 5usize), (2, 0), (0, 8)].map(|(start, count)| {
            with_scratch::<BR, _>(br_bytes, |s| {
                module_ref.fhe_uint_prepare_custom(&mut res_ref, &input_ref, start, count, &key_ref, s)
            });
            with_scratch::<BT, _>(bt_bytes, |s| {
                module_test.fhe_uint_prepare_custom(&mut res_test, &input_test, start, count, &key_test, s)
            });
            let expected = observe(module_ref, &res_ref);
            assert_eq!(expected, observe(module_test, &res_test));
            (start, count, expected)
        });
        for selected in [None, Some(&plan)] {
            for threads in [1usize, 2, 4] {
                for &(start, count, ref expected) in &ranges {
                    let bytes = module_test.fhe_uint_prepare_custom_multi_thread_tmp_bytes(
                        threads,
                        count,
                        3,
                        &output,
                        &bits_layout,
                        &layout,
                    );
                    let workers = poulpy_hal::execution::worker_count::<BT::TaskExecutor>(threads, count);
                    assert_eq!(bytes, bt_bytes * workers);
                    let before = snapshot_prepared_bits(&res_test.bits);
                    let run = |res: &mut FheUintPrepared<_, u8, BT>, s: &mut ScratchArena<'_, BT>| {
                        module_test.fhe_uint_prepare_custom_multi_thread(
                            threads,
                            res,
                            &input_test,
                            start,
                            count,
                            selected,
                            &key_test,
                            s,
                        );
                    };
                    if bytes != 0 {
                        assert_refuses_before_scratch::<BT>(bytes - 1, "fhe_uint_prepare: insufficient scratch", |s| {
                            run(&mut res_test, s)
                        });
                        assert!(before == snapshot_prepared_bits(&res_test.bits));
                    }
                    with_scratch::<BT, _>(bytes, |s| run(&mut res_test, s));
                    assert_eq!(expected, &observe(module_test, &res_test));
                }
            }
        }
        assert_eq!(input_before, snapshot_glwe::<BT, _>(&input_test));
        let mut right_ref = module_ref.fhe_uint_prepared_alloc_from_infos(&output);
        let mut right_test = module_test.fhe_uint_prepared_alloc_from_infos(&output);
        with_scratch::<BR, _>(br_bytes, |s| {
            module_ref.fhe_uint_prepare_custom(&mut right_ref, &input_ref, 2, 4, &key_ref, s)
        });
        with_scratch::<BT, _>(bt_bytes, |s| {
            module_test.fhe_uint_prepare_custom(&mut right_test, &input_test, 2, 4, &key_test, s)
        });
        assert_eq!(
            staged(module_ref, &res_ref, &right_ref, &mut key_ref),
            staged(module_test, &res_test, &right_test, &mut key_test)
        );
        let mut expected = FheUint::<_, u8, i64>::alloc_from_infos(module_ref, &bits_layout);
        let mut actual = FheUint::<_, u8, i64>::alloc_from_infos(module_test, &bits_layout);
        let invalid = GLWELayout {
            n: (module_test.n() * 2).into(),
            ..bits_layout
        };
        assert_panics_with("invalid packed word degree", || {
            actual.identity_tmp_bytes(module_test, &invalid, &output, &key_test)
        });
        let invalid = GGSWLayout { n: invalid.n, ..output };
        assert_panics_with("invalid packed word degree", || {
            actual.xor_tmp_bytes(module_test, &bits_layout, &output, &invalid, &key_test)
        });
        assert_panics_with("invalid packed word degree", || {
            actual.sll_tmp_bytes(module_test, &bits_layout, &output, &invalid, &key_test)
        });
        if module_test.n() < u128::BITS as usize {
            let wide = FheUint::<_, u128, i64>::alloc_from_infos(module_test, &bits_layout);
            assert_panics_with("multiplication needs two coefficients per bit", || {
                wide.mul_tmp_bytes(module_test, &bits_layout, &output, &output, &key_test)
            });
            assert_panics_with("invalid packed word degree", || {
                wide.identity_tmp_bytes(module_test, &bits_layout, &output, &key_test)
            });
        }
        input_ref.transfer_into(&mut expected);
        let rb = expected.identity_tmp_bytes(module_ref, &bits_layout, &output, &key_ref);
        with_scratch::<BR, _>(rb, |s| expected.identity(module_ref, &res_ref, &key_ref, s));
        let identity = snapshot_glwe::<BR, _>(&expected);
        input_ref.transfer_into(&mut expected);
        let rb = expected.xor_tmp_bytes(module_ref, &bits_layout, &output, &output, &key_ref);
        with_scratch::<BR, _>(rb, |s| expected.xor(module_ref, &res_ref, &right_ref, &key_ref, s));
        let xor = snapshot_glwe::<BR, _>(&expected);
        assert_ne!(identity, xor);

        input_ref.transfer_into(&mut actual);
        let tb = actual.identity_tmp_bytes(module_test, &bits_layout, &output, &key_test);
        let before = snapshot_glwe::<BT, _>(&actual);
        assert_refuses_before_scratch::<BT>(tb - 1, "bdd_circuit_execute_1w_to_1w: insufficient scratch", |s| {
            actual.identity(module_test, &res_test, &key_test, s)
        });
        assert_eq!(before, snapshot_glwe::<BT, _>(&actual));
        with_scratch::<BT, _>(tb, |s| actual.identity(module_test, &res_test, &key_test, s));
        assert_eq!(identity, snapshot_glwe::<BT, _>(&actual));
        let tb = actual.xor_tmp_bytes(module_test, &bits_layout, &output, &output, &key_test);
        with_scratch::<BT, _>(tb, |s| actual.xor(module_test, &res_test, &right_test, &key_test, s));
        assert_eq!(xor, snapshot_glwe::<BT, _>(&actual));
        for threads in [1usize, 2, 4] {
            let bytes = actual.identity_multi_thread_tmp_bytes(module_test, threads, &bits_layout, &output, &key_test);
            with_scratch::<BT, _>(bytes, |s| {
                actual.identity_multi_thread(module_test, threads, &res_test, &key_test, s)
            });
            assert_eq!(identity, snapshot_glwe::<BT, _>(&actual));
            let bytes = actual.xor_multi_thread_tmp_bytes(module_test, threads, &bits_layout, &output, &output, &key_test);
            with_scratch::<BT, _>(bytes, |s| {
                actual.xor_multi_thread(module_test, threads, &res_test, &right_test, &key_test, s)
            });
            assert_eq!(xor, snapshot_glwe::<BT, _>(&actual));
        }
        macro_rules! binary_parity {
            ($($op:ident),+) => {
                $(binary_parity!(@one $op);)+
            };
            (@one $op:ident) => { paste::paste! {
                let circuit = &circuits::u8::[<$op _codegen>]::OUTPUT_CIRCUITS;
                let bytes = module_ref.bdd_circuit_execute_2w_to_1w_tmp_bytes::<_, u8, _, _, _, _>(
                    &bits_layout,
                    &output,
                    &output,
                    circuit,
                    &key_ref,
                );
                with_scratch::<BR, _>(bytes, |s| {
                    module_ref.bdd_circuit_execute_2w_to_1w(&mut expected, &res_ref, &right_ref, circuit, &key_ref, s)
                });
                let threads = 4;
                let bytes = actual.[<$op _multi_thread_tmp_bytes>](module_test, threads, &bits_layout, &output, &output, &key_test);
                let before = snapshot_glwe::<BT, _>(&actual);
                assert_refuses_before_scratch::<BT>(bytes - 1, "bdd_circuit_execute_2w_to_1w: insufficient scratch", |s| {
                    actual.[<$op _multi_thread>](module_test, threads, &res_test, &right_test, &key_test, s)
                });
                assert_eq!(before, snapshot_glwe::<BT, _>(&actual));
                with_scratch::<BT, _>(bytes, |s| {
                    actual.[<$op _multi_thread>](module_test, threads, &res_test, &right_test, &key_test, s)
                });
                assert_eq!(snapshot_glwe::<BR, _>(&expected), snapshot_glwe::<BT, _>(&actual));
            }};
        }
        binary_parity!(
            sll, srl, sra, rotl, rotr, eq, ne, sge, sgeu, sgt, sgtu, sle, sleu, min, minu, max, maxu
        );

        macro_rules! unary_parity {
            ($op:ident) => {
                paste::paste! {
                    let rb = expected.[<$op _tmp_bytes>](module_ref, &bits_layout, &output, &key_ref);
                    with_scratch::<BR, _>(rb, |s| expected.$op(module_ref, &res_ref, &key_ref, s));
                    let tb = actual.[<$op _multi_thread_tmp_bytes>](module_test, 4, &bits_layout, &output, &key_test);
                    with_scratch::<BT, _>(tb, |s| actual.[<$op _multi_thread>](module_test, 4, &res_test, &key_test, s));
                    assert_eq!(snapshot_glwe::<BR, _>(&expected), snapshot_glwe::<BT, _>(&actual));
                }
            };
        }
        unary_parity!(not);
        unary_parity!(neg);

        check_select_parity(module_ref, module_test, &res_ref, &res_test, &input_test);

        // A nonempty partial range would clear bits on both sides before a late extraction failure.
        let mut wide = layout;
        wide.cbt_layout.brk_layout.n_lwe = (module_test.n() + 2).into();
        let mut wide_brk = module_test.blind_rotation_key_prepared_alloc_from_infos(&wide.cbt_layout.brk_layout);
        wide_brk.set_distribution(key_test.cbt.brk.distribution());
        wide_brk.set_monomials(key_test.cbt.brk.x_pow_a.take());
        key_test.cbt.brk = wide_brk;
        let bytes = module_test.fhe_uint_prepare_tmp_bytes(key_test.cbt.block_size(), 1, &output, &bits_layout, &wide);
        let before = snapshot_prepared_bits(&res_test.bits);
        assert!(before[0].bytes.iter().any(|&byte| byte != 0));
        assert_refuses_before_scratch::<BT>(bytes, "more LWE coefficients", |s| {
            module_test.fhe_uint_prepare_custom(&mut res_test, &input_test, 3, 1, &key_test, s)
        });
        assert!(before == snapshot_prepared_bits(&res_test.bits));
    }
}

/// Checks randomized lifecycle overrides against the callable algorithm on the
/// same backend, from the same seeds.
pub fn test_lifecycle_reference<BE: ParityBackend>(module: &Module<BE>)
where
    Module<BE>: BDDKeyEncryptSk<CGGI, BE>
        + CircuitBootstrappingKeyEncryptSk<CGGI, BE>
        + BlindRotationKeyEncryptSk<CGGI, BE>
        + GLWETensorKeyEncryptSk<BE>
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWEToLWEKeyEncryptSk<BE>
        + GLWESwitchingKeyEncryptSk<BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>
        + FheUintPreparedEncryptSk<u8, BE>
        + GGSWEncryptSk<BE>
        + GGSWPreparedFactory<BE>
        + GLWEExternalProduct<BE>,
{
    for bridge in [false, true] {
        let layout = key_layout(module.n(), bridge);
        let mut sk = module.glwe_secret_alloc(layout.cbt_layout.brk_layout.rank);
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut module.source([83; 32]));
        let mut sk_lwe = module.lwe_secret_alloc(6usize.into());
        module.lwe_secret_fill_binary_block(&mut sk_lwe, 3, &mut module.source([89; 32]));

        let mut expected = BDDKey::alloc_from_infos(module, &layout);
        let mut actual = BDDKey::alloc_from_infos(module, &layout);
        let circuit_bytes =
            CircuitBootstrappingKeyEncryptSkReference::<CGGI, BE>::circuit_bootstrapping_key_encrypt_sk_tmp_bytes_reference(
                module,
                &layout.cbt_layout,
            );
        poulpy_core::test_suite::assert_wipes_scratch::<BE>(circuit_bytes, |scratch| {
            module.circuit_bootstrapping_key_encrypt_sk_reference(
                &mut expected.cbt,
                &sk_lwe,
                &sk,
                &mut module.source([109; 32]),
                &mut module.source([113; 32]),
                scratch,
            );
        });
        with_scratch::<BE, _>(
            module.circuit_bootstrapping_key_encrypt_sk_tmp_bytes(&layout.cbt_layout),
            |scratch| {
                module.circuit_bootstrapping_key_encrypt_sk(
                    &mut actual.cbt,
                    &sk_lwe,
                    &sk,
                    &mut module.source([109; 32]),
                    &mut module.source([113; 32]),
                    scratch,
                );
            },
        );
        assert!(
            raw_key_bytes(module, &expected, &layout) == raw_key_bytes(module, &actual, &layout),
            "key encryption parity mismatch"
        );
        let reference_bytes = BDDKeyEncryptSkReference::<CGGI, BE>::bdd_key_encrypt_sk_tmp_bytes_reference(module, &layout);
        poulpy_core::test_suite::assert_wipes_scratch::<BE>(reference_bytes, |s| {
            module.bdd_key_encrypt_sk_reference(
                &mut expected,
                &sk_lwe,
                &sk,
                &mut module.source([97; 32]),
                &mut module.source([101; 32]),
                s,
            )
        });
        with_scratch::<BE, _>(module.bdd_key_encrypt_sk_tmp_bytes(&layout), |s| {
            module.bdd_key_encrypt_sk(
                &mut actual,
                &sk_lwe,
                &sk,
                &mut module.source([97; 32]),
                &mut module.source([101; 32]),
                s,
            )
        });
        assert!(
            raw_key_bytes(module, &expected, &layout) == raw_key_bytes(module, &actual, &layout),
            "key encryption parity mismatch"
        );
        let mut sk_prepared = module.glwe_secret_prepared_alloc(layout.cbt_layout.brk_layout.rank);
        module.glwe_secret_prepare(&mut sk_prepared, &sk);
        let output = GGSWLayout {
            n: module.n().into(),
            base2k: 15usize.into(),
            dnum: 2usize.into(),
            k_digit: 15usize.into(),
            k_aux: (15 + module.n().ilog2() as usize).into(),
            rank: layout.cbt_layout.brk_layout.rank,
        };

        for value in [0u8, 0xA5, u8::MAX] {
            let mut expected = module.fhe_uint_prepared_alloc_from_infos(&output);
            let mut actual = module.fhe_uint_prepared_alloc_from_infos(&output);
            let bytes =
                FheUintPreparedEncryptSkReference::<u8, BE>::fhe_uint_prepared_encrypt_sk_tmp_bytes_reference(module, &output);
            poulpy_core::test_suite::assert_wipes_scratch::<BE>(bytes, |s| {
                module.fhe_uint_prepared_encrypt_sk_reference(
                    &mut expected,
                    value,
                    &sk_prepared,
                    &mut module.source([103; 32]),
                    &mut module.source([107; 32]),
                    s,
                )
            });
            with_scratch::<BE, _>(
                <Module<BE> as FheUintPreparedEncryptSk<u8, BE>>::fhe_uint_prepared_encrypt_sk_tmp_bytes(module, &output),
                |s| {
                    module.fhe_uint_prepared_encrypt_sk(
                        &mut actual,
                        value,
                        &sk_prepared,
                        &mut module.source([103; 32]),
                        &mut module.source([107; 32]),
                        s,
                    )
                },
            );
            for (expected_bit, actual_bit) in expected.bits.iter().zip(&actual.bits) {
                let expected_noise = expected_bit.noise().expect("reference bit is missing metadata");
                let actual_noise = actual_bit.noise().expect("delegated bit is missing metadata");
                assert_eq!(expected_noise, actual_noise);
                assert_eq!(expected_noise.precision(), expected_bit.k());
                assert_eq!(actual_noise.precision(), actual_bit.k());
            }
            assert_eq!(observe(module, &expected), observe(module, &actual));
        }
    }
}
