use super::{BlindRotationKeyInfos, BlindRotationKeyPrepared, CGGI, LookupTable};
use poulpy_core::{
    Distribution,
    layouts::{GLWEInfos, LWEInfos},
};
use poulpy_hal::layouts::{Backend, Module};

/// Checks the common CGGI operands before execution writes to the accumulator.
pub fn assert_blind_rotation_execute<BE, R, L>(
    module: &Module<BE>,
    res: &R,
    lwe: &L,
    lut: &LookupTable<BE::OwnedBuf, BE::ZnxWord>,
    brk: &BlindRotationKeyPrepared<BE::OwnedBuf, CGGI, BE>,
) where
    R: GLWEInfos,
    L: LWEInfos,
    BE: Backend<ZnxWord = i64>,
{
    assert_eq!(module.n(), res.n().as_usize());
    assert_eq!(res.n(), brk.n_glwe());
    assert_eq!(res.rank(), brk.rank());
    assert_eq!(res.base2k(), brk.base2k());
    assert_eq!(res.base2k(), lut.base2k);
    assert_eq!(lwe.n(), brk.n_lwe());
    assert!(lut.extension_factor().is_power_of_two());
    assert!(brk.block_size() > 0);
    assert_eq!(brk.n_lwe().as_usize() % brk.block_size(), 0);
    assert!(lut.data.iter().all(|polynomial| polynomial.n() == res.n()));
    assert!(
        matches!(
            brk.dist,
            Distribution::BinaryBlock(_) | Distribution::BinaryFixed(_) | Distribution::BinaryProb(_) | Distribution::ZERO
        ),
        "invalid CGGI distribution (have you prepared the key?)"
    );
    if lut.extension_factor() > 1 {
        assert!(
            matches!(brk.dist, Distribution::BinaryBlock(_)),
            "extended blind rotation (extension_factor={}) requires a BinaryBlock key distribution, got {:?}",
            lut.extension_factor(),
            brk.dist,
        );
    }
    if brk.block_size() > 1 || lut.extension_factor() > 1 {
        let powers = brk.monomials().expect("invalid key: x_pow_a has not been initialized");
        assert!(powers.len() >= 2 * module.n(), "invalid key: incomplete monomial table");
    }
}
