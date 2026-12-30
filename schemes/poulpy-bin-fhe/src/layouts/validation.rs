use super::{
    BDDKeyInfos, BlindRotationKeyInfos, BlindRotationKeyPrepared, CircuitBootstrappingKey, CircuitBootstrappingKeyInfos,
    LookupTable,
};
use crate::{
    bootstrapping::{BlindRotationAlgo, CGGI},
    encoding::UnsignedInteger,
};
use poulpy_core::{
    Distribution, GetDistribution,
    layouts::{Degree, GGLWEInfos, GGSWInfos, GLWEInfos, LWEInfos},
};
use poulpy_hal::{
    layouts::{Backend, Data, Module, ZnxWord},
    sampling::valid_uniform_precision,
};

pub(crate) fn assert_packed_word_degree<T: UnsignedInteger>(
    module_degree: usize,
    output_degree: Degree,
    inputs: impl IntoIterator<Item = Degree>,
) {
    assert!(
        output_degree.as_usize() == module_degree
            && module_degree.is_multiple_of(T::BITS as usize)
            && inputs.into_iter().all(|degree| degree == output_degree),
        "invalid packed word degree"
    );
}

pub(crate) fn check_extraction_key(word: &impl GLWEInfos, key: &impl BDDKeyInfos) {
    let lwe = key.ks_lwe_infos();
    let compatible = match key.ks_glwe_infos() {
        Some(bridge) => bridge.n == word.n() && bridge.rank_in == word.rank() && bridge.rank_out == lwe.rank_in,
        None => word.rank() == lwe.rank_in,
    };
    assert!(lwe.n == word.n() && compatible, "incompatible word extraction key");
}

pub(crate) fn check_word_select<T: UnsignedInteger>(
    n: usize,
    res: &impl GLWEInfos,
    selector: &impl GGSWInfos,
    if_true: &impl GLWEInfos,
    if_false: &impl GLWEInfos,
) {
    assert_packed_word_degree::<T>(n, res.n(), [if_true.n(), if_false.n(), selector.n()]);
    assert!(
        res.glwe_layout() == if_true.glwe_layout()
            && res.glwe_layout() == if_false.glwe_layout()
            && selector.rank() == res.rank()
            && selector.base2k() == res.base2k()
            && selector
                .k_digit()
                .as_usize()
                .checked_mul(selector.dnum().as_usize())
                .is_some_and(|k| k >= res.k().as_usize()),
        "invalid packed selection layouts"
    );
}

pub(crate) fn check_staged_word<T: UnsignedInteger>(n: usize, res: &impl GLWEInfos, selector: &impl GGSWInfos) {
    check_word_select::<T>(n, res, selector, res, res);
    // Packing halves each quarter-torus bit before applying an automorphism.
    assert!(res.k().as_usize() >= 3, "staged word needs at least three bits of precision");
}

pub(crate) fn check_mask_precision(infos: &impl LWEInfos) {
    assert!(
        valid_uniform_precision(infos.base2k().as_usize(), infos.k().as_usize()),
        "invalid uniform mask radix or precision"
    );
}

// Packed and prepared encryption must reject invalid secrets before declaring any plaintext.
pub(crate) fn check_word_encryption<T: UnsignedInteger>(n: usize, res: &impl GLWEInfos, sk: &(impl GLWEInfos + GetDistribution)) {
    assert!(
        n.is_multiple_of(T::BITS as usize),
        "the module degree is not a multiple of the integer width"
    );
    assert!(
        res.n().as_usize() == n,
        "the ciphertext degree differs from the module degree"
    );
    assert!(sk.n().as_usize() == n, "the secret degree differs from the module degree");
    assert!(res.rank() == sk.rank(), "the ciphertext rank differs from the secret's rank");
    check_mask_precision(res);
    assert!(
        *sk.dist() != Distribution::NONE,
        "glwe secret distribution is NONE (have you prepared the key?)"
    );
}

pub(crate) fn check_key_encryption(
    n: usize,
    keys: &[impl GGSWInfos],
    sk_lwe: &(impl LWEInfos + GetDistribution),
    sk_glwe: &(impl GLWEInfos + GetDistribution),
) {
    assert!(
        keys.len() == sk_lwe.n().as_usize() && !keys.is_empty(),
        "the key count differs from the LWE secret dimension"
    );
    assert!(sk_glwe.n().as_usize() <= n, "operand degree exceeds the module degree");
    let layout = keys[0].ggsw_layout();
    check_mask_precision(&layout);
    assert!(
        sk_glwe.rank() == layout.rank,
        "the GLWE secret rank differs from the key rank"
    );
    assert!(
        matches!(
            sk_lwe.dist(),
            Distribution::BinaryBlock(_) | Distribution::BinaryFixed(_) | Distribution::BinaryProb(_) | Distribution::ZERO
        ),
        "invalid GLWESecret distribution: must be BinaryBlock, BinaryFixed or BinaryProb (or ZERO for debugging)"
    );
    assert!(sk_glwe.n() == layout.n && layout.n.as_usize() == n, "operand degrees differ");
    assert!(
        keys.iter().all(|k| k.ggsw_layout() == layout),
        "blind rotation key layouts differ"
    );
    assert!(
        *sk_glwe.dist() != Distribution::NONE,
        "glwe secret distribution is NONE (have you prepared the key?)"
    );
}

pub(crate) fn circuit_bootstrapping_key_encrypt_sk_checks(
    n: usize,
    res: &CircuitBootstrappingKey<impl Data, impl BlindRotationAlgo, impl ZnxWord>,
    sk_lwe: &(impl GetDistribution + LWEInfos),
    sk_glwe: &(impl GLWEInfos + GetDistribution),
) {
    check_key_encryption(n, res.brk.keys(), sk_lwe, sk_glwe);
    let atk = res.atk_infos();
    let tsk = res.tsk_infos();
    assert!(
        sk_glwe.n() == atk.n(),
        "the GLWE secret degree differs from the automorphism key's"
    );
    assert!(sk_glwe.n() == tsk.n(), "the GLWE secret degree differs from the tensor key's");
    assert!(
        sk_glwe.rank() == atk.rank(),
        "the GLWE secret rank differs from the automorphism key's"
    );
    assert!(
        sk_glwe.rank() == tsk.rank(),
        "the GLWE secret rank differs from the tensor key's"
    );
    // The scratch query uses one layout per component, including a one-limb blind-rotation digit.
    assert!(
        res.brk.ggsw_layout() == res.brk_infos().ggsw_layout(),
        "blind rotation key digit width differs from its radix"
    );
    assert!(
        res.atk
            .iter()
            .all(|(p, key)| p & 1 == 1 && key.gglwe_layout() == atk.gglwe_layout()),
        "invalid automorphism key element or layout"
    );
    check_mask_precision(&atk);
    check_mask_precision(&tsk);
}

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
    check_monomials(brk, module.n(), lut.extension_factor());
}

pub(crate) fn check_monomials<D: Data, BRA: BlindRotationAlgo, BE: Backend>(
    brk: &BlindRotationKeyPrepared<D, BRA, BE>,
    n: usize,
    extension_factor: usize,
) {
    if brk.block_size() > 1 || extension_factor > 1 {
        let powers = brk.monomials().expect("invalid key: x_pow_a has not been initialized");
        assert!(powers.len() >= 2 * n, "invalid key: incomplete monomial table");
    }
}
