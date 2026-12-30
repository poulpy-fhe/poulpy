//! Folding of CKKS batches into the ciphertexts a bootstrap refreshes, and back.
use crate::Scale;
use poulpy_core::layouts::{GLWEPlaintextInfos, SetGLWEPlaintextInfos};
use std::{cell::Cell, collections::HashMap};

use super::{
    helpers::{Snapshot, assert_untagged, fixture_ciphertext, snapshot, with_scratch},
    keys::{key_layout, prepared_automorphism_key, prepared_gglwe},
};
use crate::{
    CKKSInfos, CKKSLayout, GLWEPlaintextMeta, SlotLayout, SlotsKind,
    layouts::{CKKSCiphertextAlloc, CKKSCiphertextOwned, CKKSFoldKeysLayout, RingSwitchKeys},
    oep::{CKKSFoldImpl, CKKSFoldLayoutImpl},
    test_suite::CKKSTestParams,
};
use poulpy_core::{
    GLWEFill,
    api::{GGLWEPreparedFactory, GLWEAutomorphismKeyPreparedFactory},
    layouts::{
        GGLWEInfos, GGLWEPrepared, GLWEAutomorphismKeyPrepared, GLWEInfos, GLWELayout, GetAutomorphismKey, LWEInfos, SetK,
        TorusPrecision, prepared::GLWEAutomorphismKeyPreparedBackendRef,
    },
};
use poulpy_hal::layouts::{Backend, ConjugateInvariant, Module, Ring, Standard};

type Outcome = [Vec<Snapshot>; 2];
type SwitchKeys<BE, Rg = Standard> = RingSwitchKeys<GGLWEPrepared<<BE as Backend>::OwnedBuf, BE, Rg>>;
type AutomorphismKeys<BE, Rg = Standard> = HashMap<i64, GLWEAutomorphismKeyPrepared<<BE as Backend>::OwnedBuf, BE, Rg>>;

fn layout(n: usize, base2k: usize, k: usize, log_delta: usize, slots: SlotsKind) -> CKKSLayout {
    CKKSLayout {
        glwe_layout: GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
            rank: 1usize.into(),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(log_delta),
            slots,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        },
    }
}

/// Folds `ins` into ciphertexts of `degree` and unfolds fixture refreshed ciphertexts
/// of width `k_refreshed` into outputs of the layout of `out` labeled like `ins`, each
/// within its exact guarded scratch.
fn run_case<BE, R>(
    module: &Module<BE>,
    degree: usize,
    ins: &[CKKSCiphertextOwned<BE, R>],
    out: &CKKSLayout,
    k_refreshed: usize,
    ring_switch: Option<&SwitchKeys<BE, Standard>>,
    automorphisms: Option<&AutomorphismKeys<BE, Standard>>,
) -> Outcome
where
    BE: Backend<ZnxWord = i64> + CKKSFoldLayoutImpl + CKKSFoldImpl<R>,
    R: Ring,
    Module<BE>: GLWEFill<BE, Standard> + GLWEFill<BE, R>,
{
    let keys_layout = CKKSFoldKeysLayout {
        ring_switch: ring_switch.map(RingSwitchKeys::gglwe_layout),
        automorphism: automorphisms
            .and_then(|keys| keys.values().next())
            .map(|key| key.gglwe_layout()),
    };
    let bytes = BE::ckks_fold_tmp_bytes(module, degree.into(), out, &ins[0], &keys_layout);
    let folded_layout = CKKSLayout {
        glwe_layout: BE::ckks_fold_layout(module, degree.into(), &ins[0], &keys_layout),
        meta: ins[0].meta(),
    };
    let mut folded: Vec<_> = (0..BE::ckks_fold_count(module, degree.into(), ins))
        .map(|i| fixture_ciphertext(module, &folded_layout, 150 + i as u8))
        .collect();
    with_scratch::<BE, _>(bytes, |scratch| {
        BE::ckks_fold(module, &mut folded, ins, ring_switch.map(|keys| &keys.inbound), scratch)
    })
    .expect("fold");
    let folded_snapshot = folded.iter().map(snapshot::<BE, _, Standard>).collect();
    let mut refreshed: Vec<_> = folded
        .iter()
        .enumerate()
        .map(|(i, ct)| {
            let refreshed = CKKSLayout {
                glwe_layout: GLWELayout {
                    k: k_refreshed.into(),
                    ..folded_layout.glwe_layout
                },
                meta: ct.meta(),
            };
            fixture_ciphertext(module, &refreshed, 170 + i as u8)
        })
        .collect();
    let mut outs: Vec<CKKSCiphertextOwned<BE, R>> = ins
        .iter()
        .enumerate()
        .map(|(i, ct)| fixture_ciphertext(module, &CKKSLayout { meta: ct.meta(), ..*out }, 190 + i as u8))
        .collect();
    with_scratch::<BE, _>(bytes, |scratch| {
        BE::ckks_unfold(
            module,
            &mut outs,
            &mut refreshed,
            automorphisms,
            ring_switch.map(|keys| &keys.outbound),
            scratch,
        )
    })
    .expect("unfold");
    [
        folded_snapshot,
        outs.into_iter().map(|ct| snapshot::<BE, _, R>(&ct)).collect(),
    ]
}

fn run_fold<BE>(params: CKKSTestParams, module: &Module<BE>) -> Vec<Outcome>
where
    BE: Backend<ZnxWord = i64> + CKKSFoldLayoutImpl + CKKSFoldImpl<Standard> + CKKSFoldImpl<ConjugateInvariant>,
    Module<BE>:
        GLWEFill<BE> + GLWEFill<BE, ConjugateInvariant> + GLWEAutomorphismKeyPreparedFactory<BE> + GGLWEPreparedFactory<BE>,
{
    let (n, b) = (module.n(), params.base2k);
    let (log_delta, k_in, k_refreshed, k_out) = (12, 3 * b, 4 * b, 6 * b);
    let slots = [
        SlotsKind::Complex,
        SlotsKind::Real,
        SlotsKind::Real,
        SlotsKind::Real,
        SlotsKind::Real,
    ];
    let ring_switch = RingSwitchKeys {
        inbound: prepared_gglwe(module, &key_layout(n, b, k_in, 2, 1, 1), 107),
        outbound: prepared_gglwe(module, &key_layout(n, b, k_refreshed, 1, 1, 1), 109),
    };
    let half_ring_switch = RingSwitchKeys {
        inbound: prepared_gglwe(module, &key_layout(n / 2, b, k_in, 2, 1, 1), 113),
        outbound: prepared_gglwe(module, &key_layout(n / 2, b, k_refreshed, 1, 1, 1), 127),
    };
    // Dense and sparse inputs under the bootstrap secret, then paired and packed
    // inputs under another secret. Both the input and fold degree may be smaller
    // than the module degree.
    let mut outcomes = Vec::new();
    for (fold_degree, degree, log_sparsity, ring_switch, key_seed) in [
        (n, n, 0, None, 61u8),
        (n, n, 1, None, 65),
        (n, n, 0, Some(&ring_switch), 63),
        (n, n / 2, 0, Some(&ring_switch), 67),
        (n, n / 2, 1, Some(&ring_switch), 71),
        (n / 2, n / 4, 0, Some(&half_ring_switch), 131),
    ] {
        let mut key_input = layout(degree, b, k_in, log_delta, SlotsKind::Real);
        key_input.meta.log_sparsity = log_sparsity;
        let automorphisms = <BE as CKKSFoldImpl<Standard>>::ckks_unfold_galois_elements(module, &key_input)
            .into_iter()
            .zip(key_seed..)
            .map(|(p, seed)| {
                (
                    p,
                    prepared_automorphism_key(module, &key_layout(degree, b, k_out, 2, 1, 1), p, seed),
                )
            })
            .collect();
        let seeds = if log_sparsity == 0 {
            [111u8, 113, 127, 131, 137]
        } else {
            [139u8, 149, 151, 157, 163]
        };
        let ins: Vec<_> = slots
            .iter()
            .zip(seeds)
            .map(|(&slots, seed)| {
                let mut input = layout(degree, b, k_in, log_delta, slots);
                input.meta.log_sparsity = log_sparsity;
                fixture_ciphertext::<_, Standard>(module, &input, seed)
            })
            .collect();
        let mut out = layout(degree, b, k_out, log_delta, SlotsKind::Complex);
        out.meta.log_sparsity = log_sparsity;
        outcomes.push(run_case(
            module,
            fold_degree,
            &ins,
            &out,
            k_refreshed,
            ring_switch,
            Some(&automorphisms),
        ));
    }
    // Conjugate-invariant inputs, at half the degree and merged two per bootstrap at a quarter.
    for degree in [n / 2, n / 4] {
        let ins: Vec<CKKSCiphertextOwned<BE, ConjugateInvariant>> = [199u8, 211, 223]
            .map(|seed| fixture_ciphertext(module, &layout(degree, b, k_in, log_delta, SlotsKind::Real), seed))
            .into();
        outcomes.push(run_case::<BE, ConjugateInvariant>(
            module,
            n,
            &ins,
            &layout(degree, b, k_out, log_delta, SlotsKind::Real),
            k_refreshed,
            Some(&ring_switch),
            None,
        ));
    }
    // Sixteen sparse conjugate-invariant inputs at an eighth of the degree: embedded
    // and paired at a quarter, filled four per position, then merged four per bootstrap
    // into a single folded ciphertext.
    let sparse_ci: Vec<CKKSCiphertextOwned<BE, ConjugateInvariant>> = (0..16u8)
        .map(|i| {
            let ci = CKKSLayout {
                meta: GLWEPlaintextMeta {
                    log_sparsity: 2,
                    ..layout(n / 8, b, k_in, log_delta, SlotsKind::Real).meta
                },
                ..layout(n / 8, b, k_in, log_delta, SlotsKind::Real)
            };
            fixture_ciphertext(module, &ci, 227 + i)
        })
        .collect();
    assert_eq!(BE::ckks_fold_count(module, n.into(), &sparse_ci), 1);
    let ci_automorphisms: HashMap<i64, _> =
        <BE as CKKSFoldImpl<ConjugateInvariant>>::ckks_unfold_galois_elements(module, &sparse_ci[0])
            .into_iter()
            .zip(79u8..)
            .map(|(p, seed)| {
                (
                    p,
                    prepared_automorphism_key(module, &key_layout(n / 4, b, k_out, 2, 1, 1), p, seed),
                )
            })
            .collect();
    outcomes.push(run_case::<BE, ConjugateInvariant>(
        module,
        n,
        &sparse_ci,
        &CKKSLayout {
            meta: GLWEPlaintextMeta {
                log_sparsity: 2,
                ..layout(n / 8, b, k_out, log_delta, SlotsKind::Real).meta
            },
            ..layout(n / 8, b, k_out, log_delta, SlotsKind::Real)
        },
        k_refreshed,
        Some(&ring_switch),
        Some(&ci_automorphisms),
    ));
    outcomes
}

/// A transparent ciphertext with three exactly representable dyadic terms. The
/// zero mask keeps switching noise out, while the low terms detect limb copying
/// across radices. Real inputs use a constant polynomial, complex ones also X.
fn transparent<BE: Backend<ZnxWord = i64>, Rg: Ring>(
    module: &Module<BE>,
    ct_layout: &CKKSLayout,
    value: i64,
) -> CKKSCiphertextOwned<BE, Rg> {
    let mut ct = module.ckks_ciphertext_alloc_from_infos(ct_layout);
    let (n, b) = (ct.n().as_usize(), ct.base2k().as_usize());
    let mut digits = vec![0; 2 * n * ct.max_size()];
    for (bits, numerator) in [(8usize, value), (32, 1), (52, 1)] {
        let limb = bits.div_ceil(b) - 1;
        digits[2 * limb * n] += numerator << ((limb + 1) * b - bits);
    }
    if ct.slots() == SlotsKind::Complex {
        digits[1] = 1 << (b - 8);
    }
    BE::copy_from_host(ct.inner.data_mut().data_mut(), bytemuck::cast_slice(&digits));
    ct.inner.set_canonical(true);
    ct
}

/// Key providers may resolve lazily: the preflight must retain its answer.
struct Once<'a, BE: Backend, Rg: Ring = Standard>(&'a AutomorphismKeys<BE, Rg>, Cell<bool>);

impl<BE: Backend, Rg: Ring> GetAutomorphismKey<BE, Rg> for Once<'_, BE, Rg> {
    fn lookup_automorphism_key(
        &self,
        p: i64,
        k: TorusPrecision,
    ) -> poulpy_core::Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>> {
        if self.1.replace(true) {
            return Err(poulpy_core::CoreError::GGLWEKeyUse {
                op: "fold test",
                detail: "automorphism key already retrieved".into(),
            });
        }
        self.0.get_automorphism_key(p, k)
    }
}

fn check_mixed_radices<BE>(module: &Module<BE>)
where
    BE: Backend<ZnxWord = i64> + CKKSFoldLayoutImpl + CKKSFoldImpl<Standard>,
    Module<BE>: CKKSCiphertextAlloc<BE> + GLWEFill<BE> + GLWEAutomorphismKeyPreparedFactory<BE> + GGLWEPreparedFactory<BE>,
{
    let n = module.n();
    let ring_switch = RingSwitchKeys {
        inbound: prepared_gglwe(module, &key_layout(n, 15, 60, 2, 1, 1), 201),
        outbound: prepared_gglwe(module, &key_layout(n, 17, 60, 2, 1, 1), 203),
    };
    for degree in [n, n / 2] {
        let automorphisms = HashMap::from([(
            -1,
            prepared_automorphism_key(module, &key_layout(degree, 13, 60, 2, 1, 1), -1, 205),
        )]);
        let keys_layout = CKKSFoldKeysLayout {
            ring_switch: Some(ring_switch.gglwe_layout()),
            automorphism: Some(automorphisms[&-1].gglwe_layout()),
        };
        let ins: Vec<_> = [SlotsKind::Complex, SlotsKind::Real, SlotsKind::Real]
            .into_iter()
            .enumerate()
            .map(|(i, slots)| transparent(module, &layout(degree, 12, 60, 12, slots), i as i64 + 1))
            .collect();
        let mut outs: Vec<_> = ins
            .iter()
            .map(|ct| fixture_ciphertext(module, &layout(degree, 19, 80, 12, ct.slots()), 207))
            .collect();
        let folded_layout: GLWELayout = BE::ckks_fold_layout(module, n.into(), &ins[0], &keys_layout);
        let mut folded: Vec<_> = (0..BE::ckks_fold_count(module, n.into(), &ins))
            .map(|_| module.ckks_ciphertext_alloc_from_glwe_infos(&folded_layout))
            .collect();
        let bytes = BE::ckks_fold_tmp_bytes(module, n.into(), &outs[0], &ins[0], &keys_layout);
        let once = Once(&automorphisms, Cell::new(false));
        with_scratch::<BE, _>(bytes, |scratch| {
            BE::ckks_fold(module, &mut folded, &ins, Some(&ring_switch.inbound), scratch).unwrap();
            BE::ckks_unfold(
                module,
                &mut outs,
                &mut folded,
                Some(&once),
                Some(&ring_switch.outbound),
                scratch,
            )
            .unwrap();
        });
        assert!(once.1.get(), "real pairs require the key at every input degree");
        for (i, out) in outs.iter().enumerate() {
            let paired = i > 0;
            let mut expected = transparent(module, &layout(degree, 19, 80, 12, ins[i].slots()), i as i64 + 1);
            expected.set_k((60 - usize::from(paired)).into());
            let mut expected = snapshot::<BE, _, Standard>(&expected);
            if paired {
                expected.digits.iter_mut().for_each(|digit| *digit *= 2);
            }
            let actual = snapshot::<BE, _, Standard>(out);
            assert_eq!(
                actual.layout, expected.layout,
                "unfold metadata at degree {degree}, input {i}"
            );
            assert_eq!(actual.digits, expected.digits, "unfold values at degree {degree}, input {i}");
            if !paired {
                assert!(actual.canonical, "singleton unfold must preserve canonical digits");
            }
        }
    }
}

fn check_unfold_errors<BE>(module: &Module<BE>)
where
    BE: Backend<ZnxWord = i64> + CKKSFoldLayoutImpl + CKKSFoldImpl<Standard>,
    Module<BE>: GLWEFill<BE> + GLWEAutomorphismKeyPreparedFactory<BE> + GGLWEPreparedFactory<BE>,
{
    let n = module.n();
    let outbound = prepared_gglwe(module, &key_layout(n, 17, 60, 2, 1, 1), 211);
    let empty = AutomorphismKeys::<BE>::new();
    let short = HashMap::from([(
        -1,
        prepared_automorphism_key(module, &key_layout(n, 13, 20, 1, 1, 1), -1, 213),
    )]);
    let conjugation = HashMap::from([(
        -1,
        prepared_automorphism_key(module, &key_layout(n, 13, 80, 2, 1, 1), -1, 215),
    )]);
    // A missing/short conjugation key would previously be discovered after the
    // singleton output and folded ciphertexts had already changed. Sparse keys
    // are needed before splitting too, and capacity must cover the refreshed k.
    let mixed = &[SlotsKind::Complex, SlotsKind::Real, SlotsKind::Real][..];
    let singleton = &[SlotsKind::Complex][..];
    for (name, slots, k_alloc, k_out, log_sparsity, keys) in [
        ("no keys", mixed, 80, 80usize, 0, None),
        ("missing conjugation key", mixed, 80, 80, 0, Some(&empty)),
        ("short conjugation key", mixed, 80, 80, 0, Some(&short)),
        ("missing sparse key", mixed, 80, 80, 1, Some(&conjugation)),
        ("short allocation", singleton, 20, 20, 0, None),
        ("short output width", singleton, 80, 20, 0, None),
    ] {
        let mut outs: Vec<_> = slots
            .iter()
            .map(|&slots| {
                let mut ct = fixture_ciphertext(module, &layout(n, 19, k_alloc, 12, slots), 217);
                ct.set_k(k_out.into());
                ct.set_log_sparsity(log_sparsity);
                ct
            })
            .collect();
        let mut folded: Vec<_> = (0..BE::ckks_fold_count(module, n.into(), &outs))
            .map(|_| fixture_ciphertext(module, &layout(n, 15, 60, 12, SlotsKind::Complex), 219))
            .collect();
        let before_out: Vec<_> = outs.iter().map(snapshot::<BE, _, Standard>).collect();
        let before_folded: Vec<_> = folded.iter().map(snapshot::<BE, _, Standard>).collect();
        let keys_layout = CKKSFoldKeysLayout {
            ring_switch: Some(RingSwitchKeys {
                inbound: outbound.gglwe_layout(),
                outbound: outbound.gglwe_layout(),
            }),
            automorphism: keys.and_then(|keys| keys.values().next()).map(GGLWEInfos::gglwe_layout),
        };
        let bytes = BE::ckks_fold_tmp_bytes(module, n.into(), &outs[0], &folded[0], &keys_layout);
        let result = with_scratch::<BE, _>(bytes, |scratch| {
            BE::ckks_unfold(module, &mut outs, &mut folded, keys, Some(&outbound), scratch)
        });
        assert!(result.is_err(), "{name}: invalid unfold should fail");
        assert_eq!(
            before_out,
            outs.iter().map(snapshot::<BE, _, Standard>).collect::<Vec<_>>(),
            "{name}: failed unfold changed outputs"
        );
        assert_eq!(
            before_folded,
            folded.iter().map(snapshot::<BE, _, Standard>).collect::<Vec<_>>(),
            "{name}: failed unfold changed folded ciphertexts"
        );
    }
}

/// Folding sums overlapping parts: sparse inputs share every coefficient of their
/// dense masks, and pairs add `i·y` to `x`. Uniform digits at the largest radix, and
/// the same values with non-canonical digits and a limb past their width, fold alike,
/// standard and conjugate-invariant.
fn check_large_digits<BE>(module: &Module<BE>)
where
    BE: Backend<ZnxWord = i64> + CKKSFoldLayoutImpl + CKKSFoldImpl<Standard> + CKKSFoldImpl<ConjugateInvariant>,
    Module<BE>: CKKSCiphertextAlloc<BE> + GLWEFill<BE> + GLWEFill<BE, ConjugateInvariant>,
{
    let (n, b) = (module.n(), (i64::BITS - 2) as usize);
    for degree in [n, n / 2] {
        let mut input = layout(degree, b, 2 * b, 12, SlotsKind::Real);
        input.meta.log_sparsity = 2;
        let (want, have) = if degree == n {
            large_digit_folds::<BE, Standard>(module, &input, 0)
        } else {
            large_digit_folds::<BE, ConjugateInvariant>(module, &input, 1)
        };
        assert_eq!(have, want, "non-canonical inputs of degree {degree} fold differently");
    }

    // At radix 62 only two overlapping half-radix digits fit the normalizer's input bound.
    let mut input = layout(n, b, 2 * b - 1, 12, SlotsKind::Complex);
    input.meta.log_sparsity = 3;
    let mut digits = vec![0i64; 4 * n];
    digits[3 * n..].fill(1i64 << (b - 1));
    let mut ins: Vec<CKKSCiphertextOwned<BE>> = (0..8)
        .map(|_| {
            let mut ct = module.ckks_ciphertext_alloc_from_infos(&input);
            BE::copy_from_host(ct.inner.data_mut().data_mut(), bytemuck::cast_slice(&digits));
            ct.inner.set_canonical(true);
            ct
        })
        .collect();
    let folded = fold_snapshots(module, &ins);
    digits.fill(0);
    for (i, digit) in digits[n..2 * n].iter_mut().enumerate() {
        // Of eight shifted masks, min(i + 1, 8) contribute positively, the others wrap and negate.
        *digit = (i + 1).min(8) as i64 - 4;
    }
    assert!(folded[0].canonical);
    assert_eq!(folded[0].digits, digits);

    // Each flag-clear half-ulp rounds to zero before the sum, even at matching storage size.
    digits.fill(0);
    digits[3 * n..].fill(1);
    for ct in &mut ins {
        BE::copy_from_host(ct.inner.data_mut().data_mut(), bytemuck::cast_slice(&digits));
        ct.inner.set_canonical(false);
    }
    assert!(fold_snapshots(module, &ins)[0].digits.iter().all(|&d| d == 0));

    // The conjugate-invariant embedding puts opposite signs of the same digit in the two halves.
    let input = layout(n / 2, b, 2 * b - 1, 12, SlotsKind::Real);
    let mut ci: CKKSCiphertextOwned<BE, ConjugateInvariant> = module.ckks_ciphertext_alloc_from_infos(&input);
    let mut digits = vec![0i64; 2 * n];
    digits[n + 1] = 1i64 << (b - 1);
    BE::copy_from_host(ci.inner.data_mut().data_mut(), bytemuck::cast_slice(&digits));
    ci.inner.set_canonical(true);
    let folded = fold_snapshots(module, std::slice::from_ref(&ci));
    ci.inner.set_canonical(false);
    assert_eq!(folded, fold_snapshots(module, &[ci]));
}

fn check_half_radix<BE>(module: &Module<BE>)
where
    BE: Backend<ZnxWord = i64> + CKKSFoldLayoutImpl + CKKSFoldImpl<Standard>,
    Module<BE>: CKKSCiphertextAlloc<BE>,
{
    let n = module.n();
    let input = layout(n, 12, 23, 8, SlotsKind::Complex);
    let mut src: CKKSCiphertextOwned<BE> = module.ckks_ciphertext_alloc_from_infos(&input);
    let half = 1i64 << 11;
    let mut digits = vec![0i64; 4 * n];
    digits[0] = half;
    digits[n] = -half;
    digits[2 * n + 1] = -half;
    digits[3 * n + 1] = half;
    BE::copy_from_host(src.inner.data_mut().data_mut(), bytemuck::cast_slice(&digits));
    src.inner.set_canonical(true);

    // The top carry wraps, while the low mask digit carries into the preceding limb.
    digits[0] = -half;
    digits[n + 1] = 1;
    digits[3 * n + 1] = -half;
    let folded = fold_snapshots(module, std::slice::from_ref(&src));
    assert!(folded[0].canonical);
    assert_eq!(folded[0].digits, digits);

    let mut outs: [CKKSCiphertextOwned<BE>; 1] = [module.ckks_ciphertext_alloc_from_infos(&input)];
    let keys = CKKSFoldKeysLayout {
        ring_switch: None,
        automorphism: None,
    };
    let bytes = BE::ckks_fold_tmp_bytes(module, n.into(), &outs[0], &src, &keys);
    with_scratch::<BE, _>(bytes, |scratch| {
        BE::ckks_unfold(
            module,
            &mut outs,
            std::slice::from_mut(&mut src),
            None::<&AutomorphismKeys<BE>>,
            None::<&GGLWEPrepared<BE::OwnedBuf, BE>>,
            scratch,
        )
    })
    .unwrap();
    assert_eq!(snapshot::<BE, _, Standard>(&src), folded[0]);
    assert_eq!(snapshot::<BE, _, Standard>(&outs[0]), folded[0]);
}

/// The folds of uniform inputs of `input` past the first `skip`, and of the same values with non-canonical digits.
fn large_digit_folds<BE, R>(module: &Module<BE>, input: &CKKSLayout, skip: usize) -> (Vec<Snapshot>, Vec<Snapshot>)
where
    BE: Backend<ZnxWord = i64> + CKKSFoldLayoutImpl + CKKSFoldImpl<R>,
    R: Ring,
    Module<BE>: CKKSCiphertextAlloc<BE> + GLWEFill<BE, R>,
{
    let canonical: Vec<CKKSCiphertextOwned<BE, R>> = [
        SlotsKind::Complex,
        SlotsKind::Real,
        SlotsKind::Real,
        SlotsKind::Real,
        SlotsKind::Real,
    ]
    .into_iter()
    .zip(233u8..)
    .skip(skip)
    .map(|(slots, seed)| {
        let meta = GLWEPlaintextMeta { slots, ..input.meta };
        fixture_ciphertext(module, &CKKSLayout { meta, ..*input }, seed)
    })
    .collect();
    let denormalized: Vec<_> = canonical.iter().map(|ct| denormalize(module, ct)).collect();
    (fold_snapshots(module, &canonical), fold_snapshots(module, &denormalized))
}

/// Folds `ins` into ciphertexts of the module degree, under the bootstrap secret.
fn fold_snapshots<BE, R>(module: &Module<BE>, ins: &[CKKSCiphertextOwned<BE, R>]) -> Vec<Snapshot>
where
    BE: Backend<ZnxWord = i64> + CKKSFoldLayoutImpl + CKKSFoldImpl<R>,
    R: Ring,
    Module<BE>: CKKSCiphertextAlloc<BE>,
{
    fold_batch(module, ins, None)
        .iter()
        .map(snapshot::<BE, _, Standard>)
        .collect()
}

fn fold_batch<BE, R>(
    module: &Module<BE>,
    ins: &[CKKSCiphertextOwned<BE, R>],
    inbound: Option<&GGLWEPrepared<BE::OwnedBuf, BE>>,
) -> Vec<CKKSCiphertextOwned<BE>>
where
    BE: Backend<ZnxWord = i64> + CKKSFoldLayoutImpl + CKKSFoldImpl<R>,
    R: Ring,
    Module<BE>: CKKSCiphertextAlloc<BE>,
{
    let n = module.n();
    let keys = CKKSFoldKeysLayout {
        ring_switch: inbound.map(|key| RingSwitchKeys {
            inbound: key.gglwe_layout(),
            outbound: key.gglwe_layout(),
        }),
        automorphism: None,
    };
    let folded_layout = BE::ckks_fold_layout(module, n.into(), &ins[0], &keys);
    let mut folded: Vec<_> = (0..BE::ckks_fold_count(module, n.into(), ins))
        .map(|_| module.ckks_ciphertext_alloc_from_glwe_infos(&folded_layout))
        .collect();
    let bytes = BE::ckks_fold_tmp_bytes(module, n.into(), &ins[0], &ins[0], &keys);
    with_scratch::<BE, _>(bytes, |scratch| BE::ckks_fold(module, &mut folded, ins, inbound, scratch)).unwrap();
    folded
}

// An inbound switch must see the same digits as switching a separately folded pair.
fn check_keyed_pairs<BE>(module: &Module<BE>)
where
    BE: Backend<ZnxWord = i64> + CKKSFoldLayoutImpl + CKKSFoldImpl<Standard>,
    Module<BE>: CKKSCiphertextAlloc<BE> + GLWEFill<BE> + GGLWEPreparedFactory<BE>,
{
    let n = module.n();
    for (b, key_b) in [(12, 12), (12, 15), (62, 13)] {
        let k = 2 * b - 1;
        let mut input = layout(n, b, k, 8, SlotsKind::Real);
        input.meta.log_sparsity = 2;
        let mut digits = vec![0i64; 4 * n];
        digits[3 * n..].fill(1i64 << (b - 1));
        digits[0] = -(1i64 << (b - 1));
        let ins: Vec<CKKSCiphertextOwned<BE>> = (0..8)
            .map(|_| {
                let mut ct = module.ckks_ciphertext_alloc_from_infos(&input);
                BE::copy_from_host(ct.inner.data_mut().data_mut(), bytemuck::cast_slice(&digits));
                ct.inner.set_canonical(true);
                ct
            })
            .collect();
        let key = prepared_gglwe(module, &key_layout(n, key_b, k, 1, 1, 1), 227);
        let packed = fold_batch(module, &ins, None);
        let want = fold_batch(module, &packed, Some(&key));
        let have = fold_batch(module, &ins, Some(&key));
        assert_eq!(
            snapshot::<BE, _, Standard>(&want[0]),
            snapshot::<BE, _, Standard>(&have[0]),
            "input radix {b}, key radix {key_b}"
        );
    }
}

/// Unfolding conjugate-invariant outputs at a larger scale than the refreshed
/// ciphertext relabels them without widening them past their storage.
fn check_ci_unfold_width<BE>(module: &Module<BE>)
where
    BE: Backend<ZnxWord = i64> + CKKSFoldLayoutImpl + CKKSFoldImpl<ConjugateInvariant>,
    Module<BE>: GLWEFill<BE> + GLWEFill<BE, ConjugateInvariant>,
{
    let n = module.n();
    let mut refreshed = vec![fixture_ciphertext(module, &layout(n, 12, 48, 8, SlotsKind::Complex), 241)];
    let mut outs: Vec<CKKSCiphertextOwned<BE, ConjugateInvariant>> = [243u8, 244]
        .map(|seed| fixture_ciphertext(module, &layout(n / 2, 12, 48, 12, SlotsKind::Real), seed))
        .into();
    let keys = CKKSFoldKeysLayout {
        ring_switch: None,
        automorphism: None,
    };
    let bytes = BE::ckks_fold_tmp_bytes(module, n.into(), &outs[0], &outs[0], &keys);
    with_scratch::<BE, _>(bytes, |scratch| {
        BE::ckks_unfold(
            module,
            &mut outs,
            &mut refreshed,
            None::<&AutomorphismKeys<BE>>,
            None::<&GGLWEPrepared<BE::OwnedBuf, BE>>,
            scratch,
        )
    })
    .expect("unfold");
    for out in &outs {
        assert_eq!(
            (out.k().as_usize(), out.log_delta()),
            (47, 12),
            "unfold output width and scale"
        );
    }
}

/// `ct` with each digit below its top limb moved by `±2^b` and borrowed from the limb
/// above, starting from a stored limb past its width: the same value, non-canonical.
fn denormalize<BE, Rg: Ring>(module: &Module<BE>, ct: &CKKSCiphertextOwned<BE, Rg>) -> CKKSCiphertextOwned<BE, Rg>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: CKKSCiphertextAlloc<BE>,
{
    let (n, b, k) = (ct.n().as_usize(), ct.base2k().as_usize(), ct.k());
    let size = k.as_usize().div_ceil(b);
    let mut out = module.ckks_ciphertext_alloc_from_infos(&CKKSLayout {
        glwe_layout: GLWELayout {
            k: ((size + 1) * b).into(),
            ..ct.glwe_layout()
        },
        meta: ct.meta(),
    });
    let mut digits = snapshot::<BE, _, Rg>(ct).digits;
    digits.resize(2 * n * (size + 1), 0);
    for j in (1..=size).rev() {
        for i in 0..2 * n {
            let t = if digits[j * 2 * n + i] < 0 { -1 } else { 1 };
            digits[j * 2 * n + i] -= t << b;
            digits[(j - 1) * 2 * n + i] += t;
        }
    }
    BE::copy_from_host(out.inner.data_mut().data_mut(), bytemuck::cast_slice(&digits));
    out.set_k(k);
    out.inner.set_canonical(false);
    out
}

/// Compare selected fold implementations on the same fixture inputs and keys:
/// dense and sparse complex inputs and real pairs at the module degree and below,
/// under the bootstrap secret and under another secret with ring packing, and
/// conjugate-invariant batches alone and merged.
pub fn test_fold_parity<BR, BT, F>(params: CKKSTestParams, module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: Backend<ZnxWord = i64> + CKKSFoldLayoutImpl + CKKSFoldImpl<Standard> + CKKSFoldImpl<ConjugateInvariant>,
    BT: Backend<ZnxWord = i64> + CKKSFoldLayoutImpl + CKKSFoldImpl<Standard> + CKKSFoldImpl<ConjugateInvariant>,
    Module<BR>: CKKSCiphertextAlloc<BR>
        + GLWEFill<BR>
        + GLWEFill<BR, ConjugateInvariant>
        + GLWEAutomorphismKeyPreparedFactory<BR>
        + GGLWEPreparedFactory<BR>,
    Module<BT>: CKKSCiphertextAlloc<BT>
        + GLWEFill<BT>
        + GLWEFill<BT, ConjugateInvariant>
        + GLWEAutomorphismKeyPreparedFactory<BT>
        + GGLWEPreparedFactory<BT>,
{
    assert_eq!(module_ref.n(), module_test.n());
    check_mixed_radices(module_ref);
    check_mixed_radices(module_test);
    check_unfold_errors(module_ref);
    check_unfold_errors(module_test);
    check_large_digits(module_ref);
    check_large_digits(module_test);
    check_half_radix(module_ref);
    check_half_radix(module_test);
    check_keyed_pairs(module_ref);
    check_keyed_pairs(module_test);
    check_ci_unfold_width(module_ref);
    check_ci_unfold_width(module_test);
    let want = run_fold(params, module_ref);
    assert_untagged("fold", want.iter().flatten().flatten());
    assert_eq!(want, run_fold(params, module_test), "fold differs");
}
