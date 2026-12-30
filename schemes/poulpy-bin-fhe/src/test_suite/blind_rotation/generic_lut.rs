use poulpy_hal::AlignedBuf;
use std::vec;

use poulpy_core::api::TransferInto;
use poulpy_core::layouts::{GLWEAlloc, ModuleCoreAlloc, Rank, SetK};
use poulpy_hal::api::ModuleN;

use crate::{
    api::LookupTableFactory,
    layouts::{LookUpTableLayout, LookUpTableRotationDirection, LookupTable},
    test_suite::parity::assert_panics_with,
};

pub fn test_lut_standard<M>(module: &M)
where
    M: GLWEAlloc + LookupTableFactory<AlignedBuf, i64> + ModuleN + ModuleCoreAlloc<OwnedBuf = AlignedBuf, ZnxWord = i64>,
{
    let base2k: usize = 20;
    let k_lut: usize = 40;
    let message_modulus: usize = 16;
    let extension_factor: usize = 1;

    let log_scale: usize = base2k + 1;

    let mut f: Vec<i64> = vec![0i64; message_modulus];
    f.iter_mut().enumerate().for_each(|(i, x)| *x = (i as i64) - 8);

    let lut_infos: LookUpTableLayout = LookUpTableLayout {
        n: module.n().into(),
        extension_factor,
        k: k_lut.into(),
        base2k: base2k.into(),
    };

    let mut lut: LookupTable<AlignedBuf, i64> = LookupTable::alloc(module, &lut_infos);
    lut.set(module, log_scale, &f);

    let half_step: i64 = (lut.domain_size() / (2 * message_modulus)) as i64;
    lut.rotate(module, half_step);

    let step: usize = lut.domain_size() / message_modulus;

    let mut lut_dec: Vec<i64> = vec![0i64; module.n()];
    lut.data[0].data().decode_vec_i64(base2k, 0, log_scale, &mut lut_dec);

    (0..lut.domain_size()).step_by(step).for_each(|i| {
        (0..step).for_each(|_| {
            assert_eq!(f[i / step] % message_modulus as i64, lut_dec[i]);
        });
    });
}

pub fn test_lut_extended<M>(module: &M)
where
    M: GLWEAlloc + LookupTableFactory<AlignedBuf, i64> + ModuleN + ModuleCoreAlloc<OwnedBuf = AlignedBuf, ZnxWord = i64>,
{
    let base2k: usize = 20;
    let k_lut: usize = 40;
    let message_modulus: usize = 16;
    let extension_factor: usize = 4;

    let log_scale: usize = base2k + 1;

    let mut f: Vec<i64> = vec![0i64; message_modulus];
    f.iter_mut().enumerate().for_each(|(i, x)| *x = (i as i64) - 8);

    let lut_infos: LookUpTableLayout = LookUpTableLayout {
        n: module.n().into(),
        extension_factor,
        k: k_lut.into(),
        base2k: base2k.into(),
    };

    let mut lut: LookupTable<AlignedBuf, i64> = LookupTable::alloc(module, &lut_infos);
    lut.set(module, log_scale, &f);

    let half_step: i64 = (lut.domain_size() / (2 * message_modulus)) as i64;
    // MAX is -1 modulo twice the (power-of-two) domain size.
    lut.rotate(module, i64::MAX);
    lut.rotate(module, half_step + 1);

    let step: usize = module.n() / message_modulus;

    let mut lut_dec: Vec<i64> = vec![0i64; module.n()];

    (0..extension_factor).for_each(|ext| {
        lut.data[ext].data().decode_vec_i64(base2k, 0, log_scale, &mut lut_dec);
        for (coefficients, &sample) in lut_dec.chunks_exact(step).zip(&f) {
            assert!(coefficients.iter().all(|&x| x == sample % message_modulus as i64));
        }
    });

    let assert_refused = |lut: &mut LookupTable<AlignedBuf, i64>, k, samples: &[i64], message| {
        let before = lut.data.clone();
        let drift = lut.drift;
        assert_panics_with(message, || lut.set(module, k, samples));
        assert_eq!(lut.data, before);
        assert_eq!(lut.drift, drift);
    };
    assert_refused(&mut lut, 0, &f, "invalid lookup table message precision");
    assert_refused(&mut lut, k_lut + 1, &f, "invalid lookup table message precision");
    assert_refused(&mut lut, log_scale, &[1; 3], "invalid lookup table sample count");
    let mut wide = module.glwe_alloc(lut_infos.base2k, (k_lut + base2k).into(), Rank(0));
    wide.set_k(lut_infos.k);
    lut.polynomials_mut()[1] = wide;
    assert_refused(
        &mut lut,
        log_scale,
        &f,
        "lookup table polynomial layout differs from the table or module",
    );
}

/// The upload carries `drift`, which `set` makes non-zero and `alloc` leaves at 0.
pub fn test_lut_transfer_into_carries_scalars<M>(module: &M)
where
    M: GLWEAlloc + LookupTableFactory<AlignedBuf, i64> + ModuleN + ModuleCoreAlloc<OwnedBuf = AlignedBuf, ZnxWord = i64>,
{
    let infos = LookUpTableLayout {
        n: module.n().into(),
        extension_factor: 2,
        k: 40usize.into(),
        base2k: 20usize.into(),
    };

    let mut src: LookupTable<AlignedBuf, i64> = LookupTable::alloc(module, &infos);
    let f: Vec<i64> = (0..8).map(|i| i - 4).collect();
    src.set(module, 21, &f);
    src.set_rotation_direction(LookUpTableRotationDirection::Right);
    assert_ne!(src.drift, 0);

    let mut dst: LookupTable<AlignedBuf, i64> = LookupTable::alloc(module, &infos);
    src.transfer_into(&mut dst);

    assert_eq!(dst.drift, src.drift);
    assert!(matches!(dst.rot_dir, LookUpTableRotationDirection::Right));
    for (a, b) in src.data.iter().zip(dst.data.iter()) {
        assert_eq!(a, b);
    }
}
