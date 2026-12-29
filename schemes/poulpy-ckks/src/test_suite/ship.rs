//! SHIP bootstrapping tests (host replica, HMuxRot primitive, end-to-end).

use crate::CKKSModuleInfos;
use crate::ckks_log_delta;
use poulpy_core::layouts::GLWEPlaintextInfos;
use std::f64::consts::TAU;

use poulpy_core::{
    GLWEAutomorphismKeyEncryptSk, GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk, GLWEZero,
    api::{GLWESecretPreparedFactory, GLWESwitchingKeyPreparedFactory},
    layouts::{GGLWEInfos, GGLWELayout, GGLWEToBackendRef, GLWESecretAlloc, LWEInfos, ModuleCoreAlloc},
    test_suite::assert_wipes_scratch,
};
use poulpy_hal::{
    api::{ModuleNew, ReimNew, ScalarZnxAutomorphism, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, DataView, HostBytesBackend, HostStaged, Module, ScratchArena, ScratchOwned, Standard},
    source::Source,
};

use crate::{
    CKKSCompositionError, CKKSInfos, SetCKKSInfos, SlotsKind,
    api::{CKKSCopyOps, CKKSEncodingOps, CKKSEncryptOps, CKKSShipOps, CKKSShipScalar},
    encoding::ship::masks::{ship_pre_rotated_masks, ship_pre_rotated_masks_omega2},
    layouts::CKKSPlaintextVecHostCodec,
    layouts::{
        CKKSCiphertextAlloc, CKKSCiphertextOwned, CKKSPlaintextAlloc, ShipKeySet, ShipKeysLayout, ShipPlan, ShipSecretSpec,
        ship::keyset::{HMuxRotKeyPrepared, MuxSecrets, hmux_rot_key_encrypt_sk},
    },
    oep::{CKKSEncodingImpl, CKKSShipCoeffEncodingImpl, CKKSShipImpl},
    reference::ship::ship_mux_plans,
    test_suite::{BASE19_PARAMS_F64, BASE52_PARAMS_F64, CKKSTestParams},
};

use super::helpers::{
    TestContextBackend, TestContextModule, TestScalar, alloc_ct, alloc_scratch, assert_ckks_error, assert_ckks_internal,
    assert_decrypt_precision, ckks_decrypt_decode, ckks_encrypt, ckks_encrypt_pt, ckks_spec, gen_sk_with_raw,
    refused_before_scratch, test_vector_1, want_rotate,
};
use super::parity::helpers::{Snapshot, fixture_ciphertext, poisoned_scratch, snapshot, with_scratch};
use poulpy_core::api::GLWESecretSampling;

/// SHIP suite plan on the test ring: sparse weight 32, full offset window,
/// base-4 mux with the low digit absorbed into masking.
fn ship_suite_plan(params: &CKKSTestParams) -> ShipPlan {
    const SPARSE_HW: usize = 32;
    let window = (params.n / SPARSE_HW) / 2;
    ShipPlan::new(
        params.log_n(),
        6,
        // ~14 bits of CKKS noise accumulate below log_delta_work; 30+ keeps
        // the gap model (~12.7 bits for gamma = 2^6) dominant.
        ckks_log_delta(&params.prec_meta).min(40),
        2 * params.base2k,
        SPARSE_HW,
        window,
        4,
        4,
    )
    .unwrap()
}

/// Paper-convention slot rotation: `out[i] = in[(i - r) mod m]`.
fn rot_paper(v: &[(f64, f64)], r: usize) -> Vec<(f64, f64)> {
    let m = v.len();
    (0..m).map(|i| v[(i + m - (r % m)) % m]).collect()
}

fn cmul((ar, ai): (f64, f64), (br, bi): (f64, f64)) -> (f64, f64) {
    (ar * br - ai * bi, ar * bi + ai * br)
}

/// Cleartext replica of SHIP Algorithm 1 extended to the full/complex case
/// (Lemma 4 omega_2 masks): settles the phase, conjugation, mask and
/// recombination conventions before any homomorphic code runs.
pub fn test_ship_host_replica<BE, F, E>(params: CKKSTestParams, _module: &Module<BE>, _host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE>,
    F: TestScalar,
{
    let plan = ShipPlan::new(params.log_n(), 6, 40, 0, 32, (params.n / 32) / 2, 4, 4).unwrap();
    let n = plan.n();
    let m = plan.half_n();
    let theta = plan.theta();
    let w = plan.window();
    let base2k = params.base2k;
    let q0f = 2f64.powi(base2k as i32);
    let gamma = 2f64.powi(plan.log_gamma() as i32);
    let bases = plan.mux_bases();

    let mut source = _module.source([42u8; 32]);
    let spec = ShipSecretSpec::sample(&plan, &mut source);
    let mut s = vec![0i64; n];
    for &(idx, sign) in spec.support() {
        s[idx] = sign;
    }

    // Complex cleartext payload mu with gap gamma: Re in the first m
    // coefficients, Im in the last m.
    let mu: Vec<(f64, f64)> = (0..m)
        .map(|_| (source.next_f64(-0.45, 0.45), source.next_f64(-0.45, 0.45)))
        .collect();
    let mut m_int = vec![0i64; n];
    for i in 0..m {
        m_int[i] = (q0f * mu[i].0 / gamma).round() as i64;
        m_int[i + m] = (q0f * mu[i].1 / gamma).round() as i64;
    }
    let mu_quant: Vec<(f64, f64)> = (0..m)
        .map(|i| (gamma * m_int[i] as f64 / q0f, gamma * m_int[i + m] as f64 / q0f))
        .collect();

    // Bottom ciphertext: b = m - a*s mod (X^n + 1, q0).
    let q0i = 1i64 << base2k;
    let a: Vec<i64> = (0..n)
        .map(|_| source.next_u64n(q0i as u64, (q0i - 1) as u64) as i64)
        .collect();
    let mut b = m_int.clone();
    for (j, &sj) in s.iter().enumerate() {
        if sj == 0 {
            continue;
        }
        for (i, &ai) in a.iter().enumerate() {
            let e = i + j;
            let (idx, sign) = if e >= n { (e - n, -sj) } else { (e, sj) };
            b[idx] = (b[idx] - sign * ai).rem_euclid(q0i);
        }
    }

    // Exponential cleartexts. pt0 of each half carries gamma/(4*i*pi) and is
    // seeded with the matching half of b.
    let omega = |x: i64| -> (f64, f64) {
        let phi = TAU * (x.rem_euclid(q0i) as f64) / q0f;
        (phi.cos(), phi.sin())
    };
    let pt0 = |off: usize| -> Vec<(f64, f64)> {
        (0..m)
            .map(|i| {
                let (re, im) = omega(b[i + off]);
                (gamma / (2.0 * TAU) * im, -(gamma / (2.0 * TAU)) * re)
            })
            .collect()
    };
    let pi: [Vec<(f64, f64)>; 4] = [
        (0..m).map(|i| omega(a[i])).collect(),
        (0..m).map(|i| omega(-a[i])).collect(),
        (0..m).map(|i| omega(a[i + m])).collect(),
        (0..m).map(|i| omega(-a[i + m])).collect(),
    ];

    // Per support index and coefficient half: theta-column masking then the
    // mux digit rotations, with a per-index correctness check.
    let mut v = [pt0(0), pt0(m)];
    for (k, &(j, sj)) in spec.support().iter().enumerate() {
        let p = plan.mask_rotation(k);
        let u = spec.offset(&plan, k);
        assert!(u <= 2 * w, "ship_host_replica: support index outside window");

        let mask_sets = [ship_pre_rotated_masks(j, sj, m), ship_pre_rotated_masks_omega2(j, sj, m)];
        for (half, masks) in mask_sets.iter().enumerate() {
            // Column/mux hybrid (§4.4, low-digit-column variant): the low
            // digit u0 = u mod theta is absorbed into the masking via
            // selector masks 1_{c = u0} x Rot_{p+c}(mask), paired with pi
            // rotated by p + c.
            let u0 = u % theta;
            let ct_j: Vec<(f64, f64)> = (0..m)
                .map(|i| {
                    let mut acc = (0.0, 0.0);
                    for c in 0..theta {
                        if c != u0 {
                            continue;
                        }
                        let src = (i + m - (p + c) % m) % m;
                        for k4 in 0..4 {
                            acc.0 += pi[k4][src].0 * masks[k4][src];
                            acc.1 += pi[k4][src].1 * masks[k4][src];
                        }
                    }
                    acc
                })
                .collect();

            // Mux blind rotation over the mixed-radix digits of u / theta.
            let mut rotated = ct_j;
            let mut weight = theta;
            for &base in &bases {
                let digit = (u / weight) % base;
                rotated = rot_paper(&rotated, digit * weight);
                weight *= base;
            }
            assert!(weight > 2 * w, "ship_host_replica: mux chain does not cover the window");
            assert_eq!((p + u) % m, j % m, "ship_host_replica: rotation split mismatch");

            // rotated must equal (omega^{(s_j * a * X^j)_{i + half*m}})_{i < m}.
            for (i, got) in rotated.iter().enumerate() {
                let e = i + half * m + n - j;
                let (idx, sign) = if e >= n { (e - n, sj) } else { (e, -sj) };
                let want = omega(sign * a[idx % n]);
                let err = ((got.0 - want.0).abs()).max((got.1 - want.1).abs());
                assert!(
                    err < 1e-9,
                    "ship_host_replica: blind rotation half={half} j={j} s_j={sj} slot {i}: err={err:.3e}"
                );
            }

            v[half] = (0..m).map(|i| cmul(v[half][i], rotated[i])).collect();
        }
    }

    // z_h = v_h + conj(v_h) extracts each coefficient half into real slots;
    // out = z_1 + i*z_2 ~ mu. With one conjugation:
    // out = (v_1 + i*v_2) + conj(v_1 - i*v_2).
    let mut max_err: f64 = 0.0;
    for i in 0..m {
        let (w_re, w_im) = (v[0][i].0 - v[1][i].1, v[0][i].1 + v[1][i].0); // v1 + i*v2
        let (c_re, c_im) = (v[0][i].0 + v[1][i].1, -(v[0][i].1 - v[1][i].0)); // conj(v1 - i*v2)
        let out = (w_re + c_re, w_im + c_im);
        assert!(
            (out.0 - 2.0 * v[0][i].0).abs() < 1e-12 && (out.1 - 2.0 * v[1][i].0).abs() < 1e-12,
            "ship_host_replica: one-conjugation recombination mismatch"
        );
        max_err = max_err.max((out.0 - mu_quant[i].0).abs()).max((out.1 - mu_quant[i].1).abs());
    }
    // Model: (2*pi)^2 * mu^3 / (6 * gamma^2) ~ 1.5e-4 for |mu| <= 0.45.
    assert!(
        max_err < 3e-4,
        "ship_host_replica: final error {max_err:.3e} exceeds model bound"
    );
}

/// Hoisted B-to-1 mux-rotate: a digit-position key group with `beta` on digit
/// `d` yields the paper-convention rotation `out[i] = in[i - d*weight]`; an
/// all-zero group yields (an encryption of) zero.
pub fn test_ship_mux_rotate<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend + CKKSShipImpl + poulpy_hal::oep::HalVecZnxDftImpl + poulpy_hal::oep::HalScalarZnxImpl,
    Module<BE>: TestContextModule<BE>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
{
    let m = params.n / 2;
    let k = params.k;
    let encoder = super::reference_encoder::ReferenceEncoder::<E>::new::<F>(m).unwrap();
    let (re1, im1) = test_vector_1::<F>(m);
    let (sk_raw, sk) = gen_sk_with_raw::<BE, Standard>(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);

    let mux_bytes = MuxSecrets::<BE>::bytes(module, sk_raw.n()).unwrap();
    let mut mux_storage = ScratchOwned::<BE>::alloc(mux_bytes);
    let mut xe = module.source([21u8; 32]);
    let mut xa = module.source([22u8; 32]);
    // Exercise the multi-limb gadget path. On exact backends this also covers
    // the shortened accumulator used when several mux products share one
    // normalization. Then digit widths off a limb boundary, which lay the
    // shared input out on the digit grid: below a limb, one bit past a limb
    // and one bit short of two.
    let b = params.base2k;
    let mut gen_key = |k_digit: usize, beta: bool, rot: usize, scratch: &mut ScratchOwned<BE>| {
        let key = mux_storage.arena().with_wipe(mux_bytes, |arena| {
            let (mut secrets, _) = MuxSecrets::take(module, host_module, &sk_raw, arena.borrow());
            hmux_rot_key_encrypt_sk(
                module,
                &sk_raw,
                &mut secrets,
                beta,
                rot,
                k,
                params.base2k.into(),
                k_digit,
                &mut xe,
                &mut xa,
                &mut scratch.borrow(),
            )
        });
        let mut prepared = module.glwe_switching_key_prepared_alloc_from_infos(key.key());
        module.glwe_switching_key_prepare(&mut prepared, key.key(), &mut scratch.borrow());
        HMuxRotKeyPrepared {
            key: prepared,
            gal_el: key.gal_el(),
        }
    };
    for mux_k_digit in [params.dsize.max(4) * b, b / 2 + 1, b + 1, 2 * b - 1] {
        // Base-3 digit position of weight 5 with digit value 1 selected.
        let group_rot = vec![
            gen_key(mux_k_digit, false, 0, &mut scratch),
            gen_key(mux_k_digit, true, 5, &mut scratch),
            gen_key(mux_k_digit, false, 10, &mut scratch),
        ];
        let group_id = vec![
            gen_key(mux_k_digit, true, 0, &mut scratch),
            gen_key(mux_k_digit, false, 5, &mut scratch),
        ];
        let group_zero = vec![
            gen_key(mux_k_digit, false, 0, &mut scratch),
            gen_key(mux_k_digit, false, 5, &mut scratch),
        ];

        let mux_bytes = |group: &[HMuxRotKeyPrepared<BE::OwnedBuf, BE>]| {
            BE::ckks_ship_mux_rotate_tmp_bytes(
                module,
                &alloc_ct::<_, Standard>(&params, module, k),
                &group[0].key,
                group.len(),
            )
        };
        let plans = ship_mux_plans(
            module,
            params.n,
            [group_rot.as_slice(), group_id.as_slice(), group_zero.as_slice()].into_iter(),
        );

        let ct = ckks_encrypt(
            &params,
            module,
            host_module,
            &encoder,
            &sk,
            k,
            &re1,
            &im1,
            &mut scratch.borrow(),
        );

        // digit = 1, weight = 5: paper Rot_5 = poulpy rotation by -5.
        let (want_re, want_im) = want_rotate(&re1, &im1, -5, m);
        let mut out = alloc_ct(&params, module, k);
        with_scratch::<BE, _>(module.ckks_copy_tmp_bytes(&out, &ct), |s| module.ckks_copy(&mut out, &ct, s)).unwrap();
        with_scratch::<BE, _>(mux_bytes(&group_rot), |s| {
            BE::ckks_ship_mux_rotate(module, &mut out, &group_rot, &plans, s)
        })
        .unwrap();
        assert_eq!(out.log_delta(), ct.log_delta());
        assert_eq!(out.log_budget(), ct.log_budget());
        assert_decrypt_precision(
            "mux_rotate(digit=1,weight=5)",
            &params,
            module,
            &encoder,
            &out,
            &sk,
            &want_re,
            &want_im,
            &mut scratch.borrow(),
        );

        // digit = 0: identity.
        let mut out_id = alloc_ct(&params, module, k);
        with_scratch::<BE, _>(module.ckks_copy_tmp_bytes(&out_id, &ct), |s| {
            module.ckks_copy(&mut out_id, &ct, s)
        })
        .unwrap();
        with_scratch::<BE, _>(mux_bytes(&group_id), |s| {
            BE::ckks_ship_mux_rotate(module, &mut out_id, &group_id, &plans, s)
        })
        .unwrap();
        assert_decrypt_precision(
            "mux_rotate(digit=0)",
            &params,
            module,
            &encoder,
            &out_id,
            &sk,
            &re1,
            &im1,
            &mut scratch.borrow(),
        );

        // No digit selected: all-zero cleartext.
        let zeros = vec![F::zero(); m];
        let mut out_zero = alloc_ct(&params, module, k);
        with_scratch::<BE, _>(module.ckks_copy_tmp_bytes(&out_zero, &ct), |s| {
            module.ckks_copy(&mut out_zero, &ct, s)
        })
        .unwrap();
        with_scratch::<BE, _>(mux_bytes(&group_zero), |s| {
            BE::ckks_ship_mux_rotate(module, &mut out_zero, &group_zero, &plans, s)
        })
        .unwrap();
        assert_decrypt_precision(
            "mux_rotate(empty)",
            &params,
            module,
            &encoder,
            &out_zero,
            &sk,
            &zeros,
            &zeros,
            &mut scratch.borrow(),
        );
    }

    // One operand serves the whole group: keys off a limb boundary must share
    // their digit width, and whole-limb keys cannot join them.
    let log_delta = params.prec().log_delta();
    let dirty = |k: usize| fixture_ciphertext(module, &ckks_spec(params.n, params.base2k, log_delta, k - log_delta), 77);
    for (label, k_digits) in [
        ("off-limb widths", [b / 2 + 1, b + 1]),
        ("whole-limb and off-limb", [params.dsize.max(4) * b, b + 1]),
    ] {
        let group: Vec<_> = k_digits
            .iter()
            .zip([0, 5])
            .map(|(&k_digit, rot)| gen_key(k_digit, false, rot, &mut scratch))
            .collect();
        let mut out = dirty(k);
        let before = snapshot::<BE, _, Standard>(&out);
        let plans = ship_mux_plans(module, params.n, [group.as_slice()].into_iter());
        let err = with_scratch::<BE, _>(0, |s| BE::ckks_ship_mux_rotate(module, &mut out, &group, &plans, s)).unwrap_err();
        assert_ckks_error(
            label,
            &err,
            CKKSCompositionError::InvalidOperand {
                op: "ckks_ship_bootstrap_into",
                reason: "key digits off a limb boundary differ in width or count within the group".into(),
            },
        );
        assert_eq!(
            snapshot::<BE, _, Standard>(&out),
            before,
            "a refused mux_rotate wrote its ciphertext"
        );
    }

    let group: Vec<_> = [0, 5].map(|rot| gen_key(b, false, rot, &mut scratch)).into();
    let wide_k = group[0].key.gglwe_layout().max_input_k().as_usize() + 1;
    let mut out = dirty(wide_k);
    let before = snapshot::<BE, _, Standard>(&out);
    let plans = ship_mux_plans(module, params.n, [group.as_slice()].into_iter());
    let err = with_scratch::<BE, _>(0, |s| BE::ckks_ship_mux_rotate(module, &mut out, &group, &plans, s)).unwrap_err();
    assert_ckks_error(
        "input one bit past its keys",
        &err,
        CKKSCompositionError::InvalidOperand {
            op: "ckks_ship_bootstrap_into",
            reason: "the input is wider than a key's max_input_k".into(),
        },
    );
    assert_eq!(
        snapshot::<BE, _, Standard>(&out),
        before,
        "a refused mux_rotate wrote its ciphertext"
    );
}

/// End-to-end SHIP bootstrap driver: a one-limb bottom ciphertext under the
/// dense key, holding cleartexts with gap `gamma` in its coefficients (real:
/// first `N/2` only; complex: `Re`/`Im` halves), is lifted to a slots-domain
/// ciphertext at the raised modulus.
fn ship_bootstrap_case<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
    complex: bool,
) where
    BE: TestContextBackend + CKKSShipCoeffEncodingImpl + CKKSEncodingImpl<F> + poulpy_hal::oep::HalScalarZnxImpl,
    Module<BE>: TestContextModule<BE> + CKKSShipOps<BE, F> + CKKSEncodingOps<BE, F> + GLWEZero<BE>,
    F: TestScalar + CKKSShipScalar,
    E: ReimNew<F>,
{
    let n = params.n;
    let m = n / 2;
    let base2k = params.base2k;
    let encoder = super::reference_encoder::ReferenceEncoder::<E>::new::<F>(m).unwrap();

    let plan = ship_suite_plan(&params);
    let kk = plan.raised_k(base2k);
    let big = CKKSTestParams { k: kk, ..params };

    let (sk_dense_raw, sk_dense) = gen_sk_with_raw::<BE, Standard>(&big, module, host_module, [0u8; 32]);
    let mut source = module.source([9u8; 32]);
    let spec = ShipSecretSpec::sample(&plan, &mut source);

    let keys_layout = ShipKeysLayout {
        mux_dsize: params.dsize,
        tensor_key: big.tsk_layout(),
        conjugation_key: big.atk_layout(),
        complex,
    };
    let mut scratch = alloc_scratch(&big, module);
    let generate =
        |plan: &ShipPlan, layout: &ShipKeysLayout, xe: &mut Source, xa: &mut Source, arena: &mut ScratchArena<'_, BE>| {
            ShipKeySet::generate::<BE, F>(
                module,
                host_module,
                plan,
                base2k.into(),
                &spec,
                &sk_dense_raw,
                layout,
                xe,
                xa,
                arena,
            )
        };
    let oversized = ShipPlan::new(n.ilog2() as usize, 1, usize::MAX, 1, 1, 1, 2, 1).unwrap();
    let err = ShipKeySet::generate_tmp_bytes::<BE, F>(module, &oversized, base2k.into(), &keys_layout).unwrap_err();
    assert_eq!(err.to_string(), "SHIP raised precision exceeds the layout width");
    let err = ShipKeySet::generate_tmp_bytes::<BE, F>(module, &plan, 1usize.into(), &keys_layout).unwrap_err();
    assert_eq!(err.to_string(), "SHIP base2k must be in [2, 62]");
    let bytes = ShipKeySet::generate_tmp_bytes::<BE, F>(module, &plan, base2k.into(), &keys_layout).unwrap();
    let refuse_generation = |plan: &ShipPlan, layout: &ShipKeysLayout, available, message: &str| {
        let mut xe = module.source([11u8; 32]);
        let mut xa = module.source([12u8; 32]);
        let err = refused_before_scratch::<BE, _, _>(available, |arena| generate(plan, layout, &mut xe, &mut xa, arena));
        assert_eq!(err.to_string(), message);
        assert_eq!(xe.new_public_seed(), module.source([11u8; 32]).new_public_seed());
        assert_eq!(xa.new_public_seed(), module.source([12u8; 32]).new_public_seed());
    };
    refuse_generation(&plan, &keys_layout, bytes - 1, "insufficient SHIP key generation scratch");
    let refuse_setup = |plan: &ShipPlan, layout: &ShipKeysLayout, message: &str| {
        let err = ShipKeySet::generate_tmp_bytes::<BE, F>(module, plan, base2k.into(), layout).unwrap_err();
        assert_eq!(err.to_string(), message);
        refuse_generation(plan, layout, bytes, message);
    };
    // Both keys would pass a check based on the total precision including the auxiliary bits.
    let mut narrow = keys_layout;
    narrow.tensor_key.dnum = 1usize.into();
    narrow.tensor_key.k_digit = (kk - 1).into();
    narrow.tensor_key.k_aux = (kk - 1).into();
    refuse_setup(&plan, &narrow, "SHIP tensor key does not cover the raised precision");
    let root_k = kk - (plan.tree_depth() + 1) * plan.log_delta_work();
    let mut narrow = keys_layout;
    narrow.conjugation_key.dnum = 1usize.into();
    narrow.conjugation_key.k_digit = (root_k - 1).into();
    narrow.conjugation_key.k_aux = kk.into();
    refuse_setup(&plan, &narrow, "SHIP conjugation key does not cover the product tree root");
    narrow.conjugation_key.k_digit = root_k.into();
    ShipKeySet::generate_tmp_bytes::<BE, F>(module, &plan, base2k.into(), &narrow).unwrap();
    narrow.conjugation_key.k_digit = 0usize.into();
    refuse_setup(&plan, &narrow, "invalid SHIP key digit size or precision");
    narrow.conjugation_key.k_digit = 1usize.into();
    narrow.conjugation_key.k_aux = (u32::MAX as usize).into();
    refuse_setup(&plan, &narrow, "invalid SHIP key digit size or precision");
    let unrepresentable = ShipPlan::new(
        plan.log_n(),
        plan.log_gamma(),
        127,
        plan.log_budget_out(),
        plan.sparse_hamming_weight(),
        plan.window(),
        plan.mux_base(),
        plan.theta(),
    )
    .unwrap();
    let wide = CKKSTestParams {
        k: unrepresentable.raised_k(base2k),
        ..params
    };
    let wide_layout = ShipKeysLayout {
        tensor_key: wide.tsk_layout(),
        conjugation_key: wide.atk_layout(),
        ..keys_layout
    };
    refuse_setup(&unrepresentable, &wide_layout, "SHIP selector scale cannot represent one");
    let mut key_set = None;
    assert_wipes_scratch::<BE>(bytes, |arena| {
        key_set = Some(
            generate(
                &plan,
                &keys_layout,
                &mut module.source([11u8; 32]),
                &mut module.source([12u8; 32]),
                arena,
            )
            .unwrap(),
        );
    });
    let key_set = key_set.unwrap();
    let keys = key_set.prepare(module, &mut scratch.borrow()).unwrap();

    // Bottom ciphertext: torus content sum round(q0 * mu_i / gamma) X^i, i.e.
    // value mu_i / gamma at log_delta = base2k with no budget; the complex
    // case also carries Im(mu_i) in coefficient i + m.
    let gamma = 2f64.powi(plan.log_gamma() as i32);
    let mu_re: Vec<f64> = (0..m).map(|i| ((i as f64 * 0.7639) % 1.0 - 0.5) * 0.9).collect();
    let mu_im: Vec<f64> = (0..m)
        .map(|i| {
            if complex {
                ((i as f64 * 0.4117 + 0.31) % 1.0 - 0.5) * 0.9
            } else {
                0.0
            }
        })
        .collect();
    let coeffs: Vec<F> = (0..n)
        .map(|i| {
            if i < m {
                F::from_f64(mu_re[i] / gamma).unwrap()
            } else {
                F::from_f64(mu_im[i - m] / gamma).unwrap()
            }
        })
        .collect();
    let bottom_prec = ckks_spec(n, base2k, base2k, 0);
    let mut host_pt =
        host_module.ckks_plaintext_alloc_from_slots(host_module.ckks_max_slots::<Standard>(), base2k.into(), bottom_prec.k());
    host_pt.set_meta(bottom_prec.meta());
    host_pt.encode_host_floats(&coeffs).unwrap();
    let mut coeffs_quant = vec![F::zero(); n];
    host_pt.decode_host_floats(&mut coeffs_quant).unwrap();
    let mu_quant_re: Vec<f64> = (0..m).map(|i| gamma * coeffs_quant[i].to_f64().unwrap()).collect();
    let mu_quant_im: Vec<f64> = (0..m).map(|i| gamma * coeffs_quant[i + m].to_f64().unwrap()).collect();
    let ct0 = ckks_encrypt_pt(&big, module, &sk_dense, base2k, &host_pt, &mut scratch.borrow());

    let mut out = alloc_ct(&big, module, kk);
    let ship_bytes = CKKSShipOps::<BE, F>::ckks_ship_bootstrap_tmp_bytes(module, &out, &ct0, &keys).unwrap();
    let bootstrap = |out: &mut CKKSCiphertextOwned<BE>, bytes: usize| {
        with_scratch::<BE, _>(bytes, |s| {
            if complex {
                CKKSShipOps::<BE, F>::ckks_ship_bootstrap_complex_into(module, out, &ct0, &keys, s)
            } else {
                CKKSShipOps::<BE, F>::ckks_ship_bootstrap_into(module, out, &ct0, &keys, s)
            }
        })
    };
    let op = if complex {
        "ckks_ship_bootstrap_complex_into"
    } else {
        "ckks_ship_bootstrap_into"
    };
    let before = snapshot::<BE, _, Standard>(&out);
    let err = bootstrap(&mut out, ship_bytes - 1).unwrap_err();
    assert_ckks_internal(
        "ship_bootstrap: one byte short",
        &err,
        &format!("{op}: scratch below its query"),
    );
    assert_eq!(
        snapshot::<BE, _, Standard>(&out),
        before,
        "ship_bootstrap: a refused call wrote the output"
    );
    bootstrap(&mut out, ship_bytes).unwrap();
    assert_eq!(
        out.slots(),
        if complex { SlotsKind::Complex } else { SlotsKind::Real },
        "ship_bootstrap: output slot kind"
    );
    assert!(
        out.log_budget() >= plan.log_budget_out(),
        "ship_bootstrap: no budget regained (log_budget={} < {})",
        out.log_budget(),
        plan.log_budget_out()
    );

    let (got_re, got_im) =
        ckks_decrypt_decode::<BE, F, E, Standard>(&big, module, &encoder, &out, &sk_dense, &mut scratch.borrow());
    let mut max_err: f64 = 0.0;
    for i in 0..m {
        let er = (got_re[i].to_f64().unwrap() - mu_quant_re[i]).abs();
        let ei = (got_im[i].to_f64().unwrap() - mu_quant_im[i]).abs();
        max_err = max_err.max(er).max(ei);
    }
    let measured_bits = -max_err.log2();
    // Gap model: error ~ (2*pi)^2 * mu^3 / (6 * gamma^2), 12.74 bits for
    // gamma = 2^6 and |mu| <= 0.45. The low-precision configuration allows
    // additional error from the deep keyswitch chain and encapsulation switch
    // at its smaller bottom modulus.
    let required_bits = if plan.log_delta_work() < 40 { 7.0 } else { 12.0 };
    assert!(
        measured_bits >= required_bits,
        "ship_bootstrap: precision {measured_bits:.2} bits < required {required_bits:.2}"
    );
}

/// End-to-end SHIP half bootstrap over real cleartexts.
pub fn test_ship_bootstrap<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend + CKKSShipCoeffEncodingImpl + CKKSEncodingImpl<F> + poulpy_hal::oep::HalScalarZnxImpl,
    Module<BE>: TestContextModule<BE> + CKKSShipOps<BE, F> + CKKSEncodingOps<BE, F> + GLWEZero<BE>,
    F: TestScalar + CKKSShipScalar,
    E: ReimNew<F>,
{
    ship_bootstrap_case::<BE, F, E>(params, module, host_module, false);
    // A plan of half the module's degree runs on it.
    ship_bootstrap_case::<BE, F, E>(params, &Module::<BE>::new(2 * params.n as u64), host_module, false);
}

/// End-to-end complex SHIP bootstrap: `Re`/`Im` coefficient halves refreshed
/// into complex slots through the shared mux keys and the `omega_2` masks.
pub fn test_ship_bootstrap_complex<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend + CKKSShipCoeffEncodingImpl + CKKSEncodingImpl<F> + poulpy_hal::oep::HalScalarZnxImpl,
    Module<BE>: TestContextModule<BE> + CKKSShipOps<BE, F> + CKKSEncodingOps<BE, F> + GLWEZero<BE>,
    F: TestScalar + CKKSShipScalar,
    E: ReimNew<F>,
{
    ship_bootstrap_case::<BE, F, E>(params, module, host_module, true);
}

/// The runtime validation of the SHIP drivers refuses with `InvalidOperand` of the invoked driver before any write, on
/// an empty arena: an output of another radix, and the complex driver on keys without the second mask set.
pub fn test_ship_bootstrap_into_rejects_output_radix<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend + CKKSShipCoeffEncodingImpl + CKKSEncodingImpl<F> + poulpy_hal::oep::HalScalarZnxImpl,
    Module<BE>: TestContextModule<BE> + CKKSShipOps<BE, F> + CKKSEncodingOps<BE, F> + GLWEZero<BE>,
    F: TestScalar + CKKSShipScalar,
    E: ReimNew<F>,
{
    use super::parity::{helpers::fixture_ciphertext, layout};
    use crate::{CKKSCompositionError, CKKSError};
    let base2k = params.base2k;
    let plan = ship_suite_plan(&params);
    let kk = plan.raised_k(base2k);
    let big = CKKSTestParams { k: kk, ..params };
    let (sk_dense_raw, _) = gen_sk_with_raw::<BE, Standard>(&big, module, host_module, [0u8; 32]);
    let spec = ShipSecretSpec::sample(&plan, &mut module.source([9u8; 32]));
    let keys_layout = ShipKeysLayout {
        mux_dsize: params.dsize,
        tensor_key: big.tsk_layout(),
        conjugation_key: big.atk_layout(),
        complex: false,
    };
    let mut scratch = alloc_scratch(&big, module);
    let key_set = ShipKeySet::generate::<BE, F>(
        module,
        host_module,
        &plan,
        base2k.into(),
        &spec,
        &sk_dense_raw,
        &keys_layout,
        &mut module.source([11u8; 32]),
        &mut module.source([12u8; 32]),
        &mut scratch.borrow(),
    )
    .unwrap();
    let keys = key_set.prepare(module, &mut scratch.borrow()).unwrap();
    let ct0 = fixture_ciphertext(module, &layout(params, 1, base2k, base2k, 0, SlotsKind::Complex), 41);
    let refused = |op: &'static str, what: &str, err: &CKKSError| {
        assert!(
            matches!(
                err.composition(),
                Some(CKKSCompositionError::InvalidOperand { op: got, reason }) if *got == op && reason.contains(what)
            ),
            "{op}: {what}: {err}"
        );
    };

    let mut bad = fixture_ciphertext(module, &layout(big, 1, kk, base2k, 0, SlotsKind::Complex), 31);
    let mut bad_radix = fixture_ciphertext(
        module,
        &crate::CKKSLayout {
            glwe_layout: poulpy_core::layouts::GLWELayout {
                base2k: (base2k - 1).into(),
                ..layout(big, 1, kk, base2k, 0, SlotsKind::Complex).glwe_layout
            },
            meta: bad.meta(),
        },
        32,
    );
    let before = snapshot::<BE, _, Standard>(&bad_radix);
    let err = with_scratch::<BE, _>(0, |s| {
        CKKSShipOps::<BE, F>::ckks_ship_bootstrap_into(module, &mut bad_radix, &ct0, &keys, s)
    })
    .unwrap_err();
    refused("ckks_ship_bootstrap_into", "output base2k", &err);
    assert_eq!(
        snapshot::<BE, _, Standard>(&bad_radix),
        before,
        "a refused bootstrap wrote the output"
    );

    let before = snapshot::<BE, _, Standard>(&bad);
    let err = with_scratch::<BE, _>(0, |s| {
        CKKSShipOps::<BE, F>::ckks_ship_bootstrap_complex_into(module, &mut bad, &ct0, &keys, s)
    })
    .unwrap_err();
    refused("ckks_ship_bootstrap_complex_into", "omega_2 masks", &err);
    assert_eq!(
        snapshot::<BE, _, Standard>(&bad),
        before,
        "a refused bootstrap wrote the output"
    );
}

/// The layout, the Galois element and the digits of a key.
type KeyPart = (GGLWELayout, i64, Vec<u8>);

/// Every key of a SHIP key set in storage order, then its masks.
fn ship_key_parts<BE>(keys: &ShipKeySet<BE::OwnedBuf, i64>) -> (Vec<KeyPart>, Vec<Snapshot>)
where
    BE: Backend<ZnxWord = i64>,
{
    fn part<BE: Backend<ZnxWord = i64>>(key: &(impl GGLWEToBackendRef<BE> + GGLWEInfos), p: i64) -> KeyPart {
        let view = key.to_backend_ref();
        let matrix = view.data();
        let mut bytes = vec![0; 8 * matrix.n() * matrix.rows() * matrix.cols_in() * matrix.cols_out() * matrix.size()];
        BE::copy_view_to_host(matrix.data(), &mut bytes);
        (key.gglwe_layout(), p, bytes)
    }
    let mut parts = Vec::new();
    let mut masks = Vec::new();
    for slot in &keys.index_keys {
        for mux in slot.mux_keys.iter().flatten() {
            parts.push(part::<BE>(&mux.key, mux.gal_el));
        }
        masks.extend(slot.masks.iter().chain(&slot.masks2).map(snapshot::<BE, _, Standard>));
    }
    parts.push(part::<BE>(&keys.dense_to_sparse, 0));
    parts.push(part::<BE>(&keys.tensor_key, 0));
    parts.push(part::<BE>(&keys.conjugation_key, -1));
    (parts, masks)
}

/// [`ShipKeySet::generate`] and [`ShipKeySet::prepare`] on `BT`, whose storage the host need not reach: from the same
/// seeds the keys are those of `BR`. The arenas are exactly the queries. `observe` runs the generation on `BT` with the
/// count of selector masks, which are encoded from host slots, and can check that nothing else crosses.
pub fn test_ship_keys_parity<BR, BT>(mut observe: impl FnMut(usize, &mut dyn FnMut()))
where
    BR: ShipKeyOwner,
    BT: ShipKeyOwner,
    Module<BR>: ShipKeyOwnerModule<BR>,
    Module<BT>: ShipKeyOwnerModule<BT>,
{
    fn generate<BE: ShipKeyOwner>(
        module: &Module<BE>,
        params: &CKKSTestParams,
        plan: &ShipPlan,
        layout: &ShipKeysLayout,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> ShipKeySet<BE::OwnedBuf, i64>
    where
        Module<BE>: ShipKeyOwnerModule<BE>,
    {
        let mut sk = module.glwe_secret_alloc_from_infos(&params.glwe_layout());
        module.glwe_secret_fill_ternary_hw(&mut sk, params.hw, &mut module.source([0; 32]));
        let spec = ShipSecretSpec::sample(plan, &mut module.source([9; 32]));
        ShipKeySet::generate::<BE, f64>(
            module,
            &Module::<HostBytesBackend>::new(params.n as u64),
            plan,
            params.base2k.into(),
            &spec,
            &sk,
            layout,
            &mut module.source([11; 32]),
            &mut module.source([12; 32]),
            scratch,
        )
        .unwrap()
    }

    for (base, complex) in [(BASE52_PARAMS_F64, false), (BASE19_PARAMS_F64, true)] {
        let plan = ShipPlan::new(base.log_n(), 6, 30, 2 * base.base2k, 4, 31, 4, 4).unwrap();
        let params = CKKSTestParams {
            k: plan.raised_k(base.base2k),
            ..base
        };
        let layout = ShipKeysLayout {
            mux_dsize: params.dsize,
            tensor_key: params.tsk_layout(),
            conjugation_key: params.atk_layout(),
            complex,
        };
        let radix = params.base2k.into();
        let (host, module) = (Module::<BR>::new(params.n as u64), Module::<BT>::new(params.n as u64));
        let bytes = ShipKeySet::generate_tmp_bytes::<BR, f64>(&host, &plan, radix, &layout).unwrap();
        let want = with_scratch::<BR, _>(bytes, |s| generate(&host, &params, &plan, &layout, s));

        let bytes = ShipKeySet::generate_tmp_bytes::<BT, f64>(&module, &plan, radix, &layout).unwrap();
        let mut scratch = poisoned_scratch::<BT>(bytes);
        let mut got = None;
        let masks = (1 + usize::from(complex)) * 4 * plan.theta() * plan.sparse_hamming_weight();
        // The first generation uploads what the backend caches.
        generate(&module, &params, &plan, &layout, &mut scratch.arena());
        observe(masks, &mut || {
            got = Some(generate(&module, &params, &plan, &layout, &mut scratch.arena()))
        });
        let (got, want) = (
            ship_key_parts::<BT>(&got.expect("observe runs its closure")),
            ship_key_parts::<BR>(&want),
        );
        assert_eq!(got.1.len(), masks);
        assert!(got.0 == want.0, "SHIP keys differ at radix {}", params.base2k);
        assert!(got.1 == want.1, "SHIP masks differ at radix {}", params.base2k);
    }
}

/// A backend that generates its own SHIP keys.
pub trait ShipKeyOwner: HostStaged + CKKSEncodingImpl<f64> {}

impl<BE: HostStaged + CKKSEncodingImpl<f64>> ShipKeyOwner for BE {}

/// `Module<BE>` capabilities of a [`ShipKeyOwner`].
pub trait ShipKeyOwnerModule<BE: Backend>:
    ModuleNew<BE>
    + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
    + GLWESecretSampling<BE>
    + GLWESwitchingKeyEncryptSk<BE>
    + GLWEAutomorphismKeyEncryptSk<BE>
    + GLWETensorKeyEncryptSk<BE>
    + GLWESecretPreparedFactory<BE>
    + ScalarZnxAutomorphism<BE>
    + CKKSCiphertextAlloc<BE>
    + CKKSEncryptOps<BE>
{
}

impl<BE: Backend, M> ShipKeyOwnerModule<BE> for M where
    M: ModuleNew<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWESecretSampling<BE>
        + GLWESwitchingKeyEncryptSk<BE>
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWETensorKeyEncryptSk<BE>
        + GLWESecretPreparedFactory<BE>
        + ScalarZnxAutomorphism<BE>
        + CKKSCiphertextAlloc<BE>
        + CKKSEncryptOps<BE>
{
}
