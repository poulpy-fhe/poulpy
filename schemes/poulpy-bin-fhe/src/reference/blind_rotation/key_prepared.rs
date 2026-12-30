#![allow(clippy::too_many_arguments)]
use crate::{
    bootstrapping::{BlindRotationAlgo, CGGI, prepare_monomials},
    layouts::{BlindRotationKey, BlindRotationKeyInfos, BlindRotationKeyPrepared},
    oep::BlindRotationDeclare,
};
use poulpy_hal::{
    api::{SvpPPolAlloc, SvpPPolPrepare, VecZnxRotate},
    layouts::{Backend, Module, ScratchArena},
};

use poulpy_core::{Distribution, api::GGSWPreparedFactory, layouts::GGSWInfos};

/// Independently callable canonical implementation of
/// [`BlindRotationKeyPreparedFactory::blind_rotation_key_prepare_tmp_bytes`](crate::api::BlindRotationKeyPreparedFactory::blind_rotation_key_prepare_tmp_bytes), selected by
/// `impl_blind_rotation_key_prepared_factory_reference_full!`.
pub fn blind_rotation_key_prepare_tmp_bytes_reference<BE, A>(module: &Module<BE>, infos: &A) -> usize
where
    A: BlindRotationKeyInfos,
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GGSWPreparedFactory<BE> + SvpPPolAlloc<BE> + SvpPPolPrepare<BE> + VecZnxRotate<BE>,
{
    let scalar = BE::scalar_znx_bytes_of(infos.n_glwe().into(), 1);
    module.ggsw_prepare_tmp_bytes(infos).max(
        BE::scratch_aligned(scalar)
            .checked_add(scalar)
            .expect("monomial scratch size overflow"),
    )
}

/// Independently callable canonical implementation of
/// [`BlindRotationKeyPreparedFactory::blind_rotation_key_prepare`](crate::api::BlindRotationKeyPreparedFactory::blind_rotation_key_prepare), selected by
/// `impl_blind_rotation_key_prepared_factory_reference_full!`.
pub fn blind_rotation_key_prepare_reference<BE>(
    module: &Module<BE>,
    res: &mut BlindRotationKeyPrepared<BE::OwnedBuf, CGGI, BE>,
    other: &BlindRotationKey<BE::OwnedBuf, CGGI, BE::ZnxWord>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<ZnxWord = i64> + BlindRotationDeclare,
    Module<BE>: GGSWPreparedFactory<BE> + SvpPPolAlloc<BE> + SvpPPolPrepare<BE> + VecZnxRotate<BE>,
{
    assert!(
        !other.keys.is_empty() && res.data.len() == other.keys.len(),
        "blind-rotation key dimensions differ"
    );
    let n = module.n();
    let layout = other.ggsw_layout();
    assert!(
        layout.n.as_usize() == n
            && other.keys.iter().all(|key| key.ggsw_layout() == layout)
            && res.data.iter().all(|key| key.ggsw_layout() == layout),
        "blind-rotation key layout or module degree mismatch"
    );
    assert!(
        scratch.available() >= blind_rotation_key_prepare_tmp_bytes_reference(module, other),
        "blind_rotation_key_prepare: insufficient scratch"
    );

    for (a, b) in res.data.iter_mut().zip(other.keys.iter()) {
        module.ggsw_prepare(a, b, &mut scratch.borrow());
    }

    res.dist = other.dist;
    res.x_pow_a = None;

    if let Distribution::BinaryBlock(_) = other.dist {
        res.x_pow_a = Some(prepare_monomials(module, scratch));
    }
}

/// Reference bodies of the [`BlindRotationKeyPreparedFactoryImpl`](crate::oep::BlindRotationKeyPreparedFactoryImpl)
/// methods for [`CGGI`], which
/// [`impl_blind_rotation_key_prepared_factory_reference_full!`](crate::impl_blind_rotation_key_prepared_factory_reference_full)
/// forwards to.
pub trait BlindRotationKeyPreparedFactoryReference<BRA: BlindRotationAlgo, BE: Backend> {
    fn blind_rotation_key_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: BlindRotationKeyInfos;

    fn blind_rotation_key_prepare_reference(
        &self,
        res: &mut BlindRotationKeyPrepared<BE::OwnedBuf, BRA, BE>,
        other: &BlindRotationKey<BE::OwnedBuf, BRA, BE::ZnxWord>,
        scratch: &mut ScratchArena<'_, BE>,
    );
}

impl<BE: Backend<ZnxWord = i64> + BlindRotationDeclare> BlindRotationKeyPreparedFactoryReference<CGGI, BE> for Module<BE>
where
    Module<BE>: GGSWPreparedFactory<BE> + SvpPPolAlloc<BE> + SvpPPolPrepare<BE> + VecZnxRotate<BE>,
{
    fn blind_rotation_key_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: BlindRotationKeyInfos,
    {
        blind_rotation_key_prepare_tmp_bytes_reference(self, infos)
    }

    fn blind_rotation_key_prepare_reference(
        &self,
        res: &mut BlindRotationKeyPrepared<BE::OwnedBuf, CGGI, BE>,
        other: &BlindRotationKey<BE::OwnedBuf, CGGI, BE::ZnxWord>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        blind_rotation_key_prepare_reference(self, res, other, scratch)
    }
}
