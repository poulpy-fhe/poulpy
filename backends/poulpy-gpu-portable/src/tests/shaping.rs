use poulpy_ckks::{
    oep::CKKSShapedRoundingImpl,
    shaping::{ShapingProfile, ShapingUnit},
};
use poulpy_hal::{
    api::ScratchOwnedAlloc,
    layouts::{
        Backend, ConjugateInvariant, Module, Ring, ScratchOwned, Standard, VecZnx, vec_znx_backend_mut, vec_znx_backend_ref,
    },
};

use super::Runtime;

type BE = crate::NTT4x30Gpu<Runtime>;

fn correction<R: Ring>(module: &Module<BE>, profile: &ShapingProfile<R>, lambda: usize, replay: bool) {
    let n = module.n();
    let values: Vec<i64> = (0..n)
        .map(|i| {
            let word = (i as u64 + 3).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(i as u32);
            (word as i64) >> (64 - lambda)
        })
        .collect();
    let mut h = vec![0; n];
    let mut gh = vec![0; n];
    profile.shaped_multiple_host(lambda, &values, &mut h, &mut gh);
    let carry: Vec<i64> = values
        .iter()
        .zip(gh)
        .map(|(&c, gh)| (c - gh) >> lambda)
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
fn limbs(n: usize, cols: usize, size: usize, bits: u32, seed: &mut u64) -> VecZnx<<BE as Backend>::OwnedBuf, i64, Standard> {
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

/// The one-launch rounding against the reference composition, from output buffers of unrelated content.
#[allow(clippy::too_many_arguments)]
fn round_case(
    module: &Module<BE>,
    profile: &ShapingProfile<Standard>,
    lambda: usize,
    (a_base2k, a_size, bits): (usize, usize, u32),
    (res_base2k, res_size, res_k): (usize, usize, usize),
    scratch: &mut ScratchOwned<BE>,
    replay: bool,
) {
    let n = module.n();
    let cols = 2;
    let mut seed = 0x5eed_0000_0000_0001u64 ^ ((lambda * 1009 + a_size * 101 + res_k * 7 + n) as u64);
    let a = limbs(n, cols, a_size, bits, &mut seed);
    let mut want = limbs(n, cols, res_size, 64, &mut seed);
    let mut got = limbs(n, cols, res_size, 64, &mut seed);
    poulpy_ckks::reference::round::shaped_round_reference::<BE, Standard>(
        module,
        &mut vec_znx_backend_mut::<BE, Standard>(&mut want),
        res_base2k,
        res_k,
        &vec_znx_backend_ref::<BE, Standard>(&a),
        a_base2k,
        profile,
        lambda,
        &mut scratch.arena(),
    );
    let mut apply = || {
        <BE as CKKSShapedRoundingImpl<Standard>>::ckks_shaped_round(
            module,
            &mut vec_znx_backend_mut::<BE, Standard>(&mut got),
            res_base2k,
            res_k,
            &vec_znx_backend_ref::<BE, Standard>(&a),
            a_base2k,
            profile,
            lambda,
            &mut scratch.arena(),
        )
    };
    let tracer = crate::runtime::Tracer::start(false);
    apply();
    let (trace, _) = tracer.finish();
    let launches: Vec<_> = trace.launches.iter().map(|&(label, _)| label).collect();
    assert_eq!(launches, [crate::runtime::Label::ShapingRound], "one launch");
    if replay {
        let mut recording = crate::Replay::<Runtime>::record(apply);
        let events = recording.host_events();
        assert_eq!((events.reads, events.writes, events.syncs, events.allocations), (0, 0, 0, 0));
        recording.replay();
        recording.check();
    }
    assert_eq!(
        BE::to_host_bytes(got.data()),
        BE::to_host_bytes(want.data()),
        "n={n} lambda={lambda} a=({a_base2k}, {a_size}, {bits}) res=({res_base2k}, {res_size}, {res_k})"
    );
}

#[test]
fn shaped_round_in_one_launch_matches_reference() {
    let mut scratch = ScratchOwned::<BE>::alloc(1 << 24);
    for n in [256, 2048, 1 << 14] {
        let module = Module::<BE>::new(n as u64);
        for unit in ShapingUnit::ALL {
            let profile = ShapingProfile::<Standard>::try_new(&unit.layout(1).unwrap()).unwrap();
            if profile.period() > <Runtime as crate::runtime::RuntimeDevice>::GROUP as usize {
                continue;
            }
            for lambda in [1, 32.min(profile.max_pass_bits()), profile.max_pass_bits()] {
                for (a, res) in [
                    // Normalized and unnormalized limbs, an output below and above the input size, a padded top digit,
                    // and different radices.
                    ((52, 6, 52), (52, 3, 109)),
                    ((52, 6, 62), (52, 8, 130)),
                    ((45, 7, 50), (52, 4, 200)),
                    ((52, 3, 52), (40, 3, 52)),
                ] {
                    round_case(&module, &profile, lambda, a, res, &mut scratch, false);
                }
            }
        }
    }
}

#[test]
fn shaped_round_in_one_launch_replays_without_host_transfers() {
    let module = Module::<BE>::new(1024);
    let profile = ShapingProfile::<Standard>::try_new(&ShapingUnit::U32_45.layout(1).unwrap()).unwrap();
    let mut scratch = ScratchOwned::<BE>::alloc(1 << 22);
    round_case(&module, &profile, 23, (52, 4, 52), (52, 2, 99), &mut scratch, true);
}
