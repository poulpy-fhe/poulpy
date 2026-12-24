use poulpy_ckks::{
    oep::CKKSShapedRoundingImpl,
    reference::round::{shaped_round_reference, shaped_round_tmp_bytes_reference},
    shaping::{ShapingProfile, ShapingUnit},
};
use poulpy_hal::{
    api::ScratchOwnedAlloc,
    layouts::{
        Backend, ConjugateInvariant, Module, Ring, ScratchOwned, Standard, VecZnx, vec_znx_backend_mut, vec_znx_backend_ref,
    },
};

use super::Runtime;
use crate::runtime::{Label, Tracer};

type BE = crate::NTT4x30Gpu<Runtime>;

fn correction<R: Ring>(module: &Module<BE>, profile: &ShapingProfile<R>, lambda: usize, replay: bool) {
    let n = module.n();
    let mut values: Vec<i64> = (0..n)
        .map(|i| {
            let word = (i as u64 + 3).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(i as u32);
            (word as i64) >> (64 - lambda)
        })
        .collect();
    values[0] = i64::MAX;
    values[1] = -i64::MAX;
    let mut h = vec![0; n];
    let mut gh = vec![0; n];
    profile.shaped_multiple_host(lambda, &values, &mut h, &mut gh);
    let carry: Vec<i64> = values
        .iter()
        .zip(gh)
        .map(|(&c, gh)| ((i128::from(c) - i128::from(gh)) >> lambda) as i64)
        .chain(values.iter().map(|&c| -c))
        .collect();
    let low = VecZnx::<_, i64, R>::from_data(BE::from_host_bytes(bytemuck::cast_slice(&values)), n, 1, 1);
    let mut got_h = VecZnx::<_, i64, R>::from_data(BE::from_host_bytes(&vec![0xa5; n * 8]), n, 1, 1);
    let mut got_carry = VecZnx::<_, i64, R>::from_data(BE::from_host_bytes(&vec![0xa5; n * 16]), n, 1, 2);
    let mut apply = || {
        <BE as CKKSShapedRoundingImpl<R>>::ckks_shaped_round_correction(
            module,
            &mut vec_znx_backend_mut::<BE, R>(&mut got_carry),
            &mut vec_znx_backend_mut::<BE, R>(&mut got_h),
            &vec_znx_backend_ref::<BE, R>(&low),
            profile,
            lambda,
        )
    };
    apply();
    if replay {
        let mut recording = crate::Replay::<Runtime>::record(apply);
        let events = recording.host_events();
        assert_eq!((events.reads, events.writes, events.syncs, events.allocations), (0, 0, 0, 0));
        recording.replay();
        recording.check();
    }
    assert_eq!(
        BE::to_host_bytes(got_h.data()),
        bytemuck::cast_slice::<i64, u8>(&h),
        "preimage, lambda={lambda}"
    );
    assert_eq!(
        BE::to_host_bytes(got_carry.data()),
        bytemuck::cast_slice::<i64, u8>(&carry),
        "correction, lambda={lambda}"
    );
    assert_eq!(BE::to_host_bytes(low.data()), bytemuck::cast_slice::<i64, u8>(&values));
}

fn profiles<R: Ring>() {
    for n in [64, 128] {
        let module = Module::<BE>::new(n);
        for unit in ShapingUnit::ALL.into_iter().chain([ShapingUnit {
            log_r: 1,
            target_bits: 0,
            coeffs: &[1, 0, 0, 0],
        }]) {
            let profile = ShapingProfile::<R>::try_new(&unit.layout(1).unwrap()).unwrap();
            for lambda in [1, 32.min(profile.max_pass_bits()), profile.max_pass_bits()] {
                correction::<R>(&module, &profile, lambda, false);
            }
        }
    }
}

#[test]
fn shaped_correction_matches_reference() {
    profiles::<Standard>();
    profiles::<ConjugateInvariant>();
}

#[test]
fn shaped_correction_observed() {
    use poulpy_ckks::test_suite::round::test_shaping_observer;

    for n in [64, 1 << 12] {
        let module = Module::<BE>::new(n);
        test_shaping_observer::<BE, Standard>(&module);
        test_shaping_observer::<BE, ConjugateInvariant>(&module);
    }
}

#[test]
fn shaped_correction_replays_without_host_transfers() {
    let module = Module::<BE>::new(64);
    let profile = ShapingProfile::<ConjugateInvariant>::try_new(&ShapingUnit::U16_40.layout(1).unwrap()).unwrap();
    correction::<ConjugateInvariant>(&module, &profile, 17, true);
}

/// One module serves both rings: a unit without a conjugate-invariant shift has the same
/// coefficients on both, and each ring must still read its own table, whichever fills the
/// cache first.
#[test]
fn shaped_correction_shares_one_module_across_rings() {
    for invariant_first in [false, true] {
        let module = Module::<BE>::new(64);
        for unit in ShapingUnit::ALL {
            let layout = unit.layout(1).unwrap();
            let standard = ShapingProfile::<Standard>::try_new(&layout).unwrap();
            let invariant = ShapingProfile::<ConjugateInvariant>::try_new(&layout).unwrap();
            if invariant_first {
                correction::<ConjugateInvariant>(&module, &invariant, invariant.max_pass_bits(), false);
            }
            correction::<Standard>(&module, &standard, standard.max_pass_bits(), false);
            correction::<ConjugateInvariant>(&module, &invariant, invariant.max_pass_bits(), false);
        }
    }
}

/// `cols` columns of `size` limbs of signed `bits`-bit words.
fn limbs<R: Ring>(n: usize, cols: usize, size: usize, bits: u32, seed: &mut u64) -> VecZnx<<BE as Backend>::OwnedBuf, i64, R> {
    let words: Vec<i64> = (0..n * cols * size)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            (*seed as i64) >> (64 - bits)
        })
        .collect();
    VecZnx::from_data(BE::from_host_bytes(bytemuck::cast_slice(&words)), n, cols, size)
}

/// The rounding of every column together against the reference composition, each on its query, from destinations of
/// unrelated content. The source is `(radix, limbs, bits of a limb)`, the destination `(radix, limbs, precision)`.
fn shaped_round<R: Ring>(
    module: &Module<BE>,
    profile: &ShapingProfile<R>,
    lambda: usize,
    cols: usize,
    (a_base2k, a_size, bits): (usize, usize, u32),
    (res_base2k, res_size, res_k): (usize, usize, usize),
    replay: bool,
) {
    let n = module.n();
    let case = format!(
        "ring={} n={n} cols={cols} lambda={lambda} a=({a_base2k}, {a_size}, {bits}) res=({res_base2k}, {res_size}, {res_k})",
        R::WIRE_TAG
    );
    let mut seed = 0x5eed_0000_0000_0001u64 ^ ((lambda * 1009 + a_size * 101 + res_k * 7 + n + cols) as u64);
    let a = limbs::<R>(n, cols, a_size, bits, &mut seed);
    let source = BE::to_host_bytes(a.data());
    let mut want = limbs::<R>(n, cols, res_size, 64, &mut seed);
    let mut got = limbs::<R>(n, cols, res_size, 64, &mut seed);
    let size = a_size.max(res_size);
    let mut scratch = ScratchOwned::<BE>::alloc(shaped_round_tmp_bytes_reference::<BE, R>(module, n, size));
    shaped_round_reference::<BE, R>(
        module,
        &mut vec_znx_backend_mut::<BE, R>(&mut want),
        res_base2k,
        res_k,
        &vec_znx_backend_ref::<BE, R>(&a),
        a_base2k,
        profile,
        lambda,
        &mut scratch.arena(),
    );
    let bytes = <BE as CKKSShapedRoundingImpl<R>>::ckks_shaped_round_tmp_bytes(module, n, cols, size);
    let mut scratch = ScratchOwned::<BE>::alloc(bytes);
    let mut apply = || {
        <BE as CKKSShapedRoundingImpl<R>>::ckks_shaped_round(
            module,
            &mut vec_znx_backend_mut::<BE, R>(&mut got),
            res_base2k,
            res_k,
            &vec_znx_backend_ref::<BE, R>(&a),
            a_base2k,
            profile,
            lambda,
            &mut scratch.arena(),
        )
    };
    if replay {
        let mut recording = crate::Replay::<Runtime>::record(apply);
        let events = recording.host_events();
        assert_eq!((events.reads, events.writes, events.syncs, events.allocations), (0, 0, 0, 0));
        recording.replay();
        recording.check();
    } else {
        let tracer = Tracer::start(false);
        apply();
        let (trace, _) = tracer.finish();
        let launches: Vec<Label> = trace.launches.iter().map(|&(label, _)| label).collect();
        let expected = [
            Label::NormalizeLimbs,
            Label::ShapingPreimage,
            Label::ShapingSum,
            Label::NormalizeLimbs,
        ];
        assert_eq!(launches, expected, "{case}");
    }
    assert_eq!(BE::to_host_bytes(got.data()), BE::to_host_bytes(want.data()), "{case}");
    assert_eq!(BE::to_host_bytes(a.data()), source, "{case}: source");
}

fn shaped_rounds<R: Ring>() {
    for n in [64, 2048] {
        let module = Module::<BE>::new(n);
        for unit in [ShapingUnit::U4_10, ShapingUnit::U16_60, ShapingUnit::U32_45] {
            let profile = ShapingProfile::<R>::try_new(&unit.layout(0).unwrap()).unwrap();
            let depth = profile.max_pass_bits();
            // Destinations below and above the source in limbs, a padded last digit, a product over many narrow limbs
            // and down to the first, limbs past their radix, the widest radix, and a precision of zero.
            for (cols, a, res) in [
                (1, (52, 6, 52), (52, 3, 109)),
                (2, (52, 6, 62), (52, 8, 130)),
                (3, (45, 7, 50), (52, 4, 200)),
                (2, (5, 20, 5), (7, 3, 19)),
                (2, (62, 3, 62), (40, 3, 71)),
                (2, (52, 2, 52), (52, 1, 0)),
            ] {
                for lambda in [1, 17, depth] {
                    shaped_round::<R>(&module, &profile, lambda, cols, a, res, false);
                }
            }
        }
    }
}

#[test]
fn shaped_round_over_every_column_matches_reference() {
    shaped_rounds::<Standard>();
    shaped_rounds::<ConjugateInvariant>();
}

#[test]
fn shaped_round_replays_without_host_transfers() {
    let module = Module::<BE>::new(1024);
    let profile = ShapingProfile::<Standard>::try_new(&ShapingUnit::U32_45.layout(0).unwrap()).unwrap();
    shaped_round(&module, &profile, 23, 2, (52, 4, 52), (52, 2, 99), true);
}
