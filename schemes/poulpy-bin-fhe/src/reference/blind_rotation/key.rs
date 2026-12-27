#![allow(clippy::too_many_arguments)]
use crate::{check_mask_precision, oep::BlindRotationDeclare};
use poulpy_hal::{
    api::{ScratchArenaTakeScalarZnx, VecZnxSwitchRing},
    layouts::{
        Backend, Module, ScalarZnxBackendRef, ScalarZnxViewMut, ScratchArena, VecZnx, scalar_znx_as_vec_znx_backend_mut_from_mut,
    },
    source::Source,
};

use poulpy_core::{
    Distribution, GGSWEncryptSk, GetDistribution,
    layouts::{GGSWInfos, GLWEInfos, GLWESecretPreparedToBackendRef, LWEInfos, LWESecretToBackendRef},
};

use crate::blind_rotation::{BlindRotationAlgo, BlindRotationKey, CGGI};

/// The checks [`blind_rotation_key_encrypt_sk_reference`] runs before its first write, that of its scratch excepted, for
/// a module of degree `n`.
pub fn assert_blind_rotation_key_encrypt_sk(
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

pub(super) fn project_secret<BE: Backend<ZnxWord = i64> + BlindRotationDeclare>(
    module: &Module<BE>,
    src: &ScalarZnxBackendRef<'_, BE>,
    mut encrypt: impl FnMut(usize, &ScalarZnxViewMut<'_, BE>, &mut ScratchArena<'_, BE>),
    mut scratch: ScratchArena<'_, BE>,
) where
    Module<BE>: VecZnxSwitchRing<BE>,
{
    // Each LWE coefficient is a degree-one column. Lifting it to the GLWE
    // ring inserts the padding zeros without staging the secret on the host.
    let coefficients = VecZnx::from_data(BE::view_ref(&src.data), 1, src.n(), 1);
    scratch.with_wipe(scratch.available(), |work| {
        let (mut pt, mut rest) = work.borrow().take_scalar_znx_scratch(module.n(), 1);
        for i in 0..src.n() {
            module.vec_znx_switch_ring(
                &mut scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, _>(&mut pt),
                0,
                &coefficients,
                i,
            );
            BE::declare_coefficient(module, &mut pt, src, i);
            encrypt(i, &pt, &mut rest.borrow());
        }
    });
}

/// Independently callable canonical implementation of
/// [`BlindRotationKeyEncryptSk::blind_rotation_key_encrypt_sk_tmp_bytes`](crate::api::BlindRotationKeyEncryptSk::blind_rotation_key_encrypt_sk_tmp_bytes), selected by
/// `impl_blind_rotation_key_encrypt_sk_reference_full!`.
pub fn blind_rotation_key_encrypt_sk_tmp_bytes_reference<BE, A: GGSWInfos>(module: &Module<BE>, infos: &A) -> usize
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GGSWEncryptSk<BE>,
{
    BE::scratch_aligned(BE::scalar_znx_bytes_of(module.n(), 1)) + module.ggsw_encrypt_sk_tmp_bytes(infos)
}

/// Independently callable canonical implementation of
/// [`BlindRotationKeyEncryptSk::blind_rotation_key_encrypt_sk`](crate::api::BlindRotationKeyEncryptSk::blind_rotation_key_encrypt_sk), selected by
/// `impl_blind_rotation_key_encrypt_sk_reference_full!`.
pub fn blind_rotation_key_encrypt_sk_reference<BE, S0, S1>(
    module: &Module<BE>,
    res: &mut BlindRotationKey<BE::OwnedBuf, CGGI, BE::ZnxWord>,
    sk_lwe: &S0,
    sk_glwe: &S1,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    S0: LWESecretToBackendRef<BE> + LWEInfos + GetDistribution,
    S1: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    BE: Backend<ZnxWord = i64> + BlindRotationDeclare,
    Module<BE>: GGSWEncryptSk<BE> + VecZnxSwitchRing<BE>,
{
    assert_blind_rotation_key_encrypt_sk(module.n(), &res.keys, sk_lwe, &sk_glwe.to_backend_ref());
    let bytes = blind_rotation_key_encrypt_sk_tmp_bytes_reference(module, &res.keys[0]);
    assert!(
        scratch.available() >= bytes,
        "blind_rotation_key_encrypt_sk: insufficient scratch"
    );
    let secret = sk_lwe.to_backend_ref();
    project_secret(
        module,
        secret.data(),
        |i, pt, rest| {
            module.ggsw_encrypt_sk(&mut res.keys[i], pt, sk_glwe, source_xe, source_xa, rest);
        },
        scratch.borrow().split_at(bytes).0,
    );
    res.dist = *sk_lwe.dist();
}

/// Reference bodies of the [`BlindRotationKeyEncryptSkImpl`](crate::oep::BlindRotationKeyEncryptSkImpl) methods for
/// [`CGGI`], which [`impl_blind_rotation_key_encrypt_sk_reference_full!`](crate::impl_blind_rotation_key_encrypt_sk_reference_full)
/// forwards to.
pub trait BlindRotationKeyEncryptSkReference<BRA: BlindRotationAlgo, BE: Backend> {
    fn blind_rotation_key_encrypt_sk_tmp_bytes_reference<A: GGSWInfos>(&self, infos: &A) -> usize;

    fn blind_rotation_key_encrypt_sk_reference<S0, S1>(
        &self,
        res: &mut BlindRotationKey<BE::OwnedBuf, BRA, BE::ZnxWord>,
        sk_lwe: &S0,
        sk_glwe: &S1,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S0: LWESecretToBackendRef<BE> + LWEInfos + GetDistribution,
        S1: GLWESecretPreparedToBackendRef<BE> + GLWEInfos;
}

impl<BE: Backend<ZnxWord = i64> + BlindRotationDeclare> BlindRotationKeyEncryptSkReference<CGGI, BE> for Module<BE>
where
    Module<BE>: GGSWEncryptSk<BE> + VecZnxSwitchRing<BE>,
{
    fn blind_rotation_key_encrypt_sk_tmp_bytes_reference<A: GGSWInfos>(&self, infos: &A) -> usize {
        blind_rotation_key_encrypt_sk_tmp_bytes_reference(self, infos)
    }

    fn blind_rotation_key_encrypt_sk_reference<S0, S1>(
        &self,
        res: &mut BlindRotationKey<BE::OwnedBuf, CGGI, BE::ZnxWord>,
        sk_lwe: &S0,
        sk_glwe: &S1,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S0: LWESecretToBackendRef<BE> + LWEInfos + GetDistribution,
        S1: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    {
        blind_rotation_key_encrypt_sk_reference(self, res, sk_lwe, sk_glwe, source_xe, source_xa, scratch)
    }
}
