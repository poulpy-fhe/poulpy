use crate::{bootstrapping::mod_switch_from_limbs, layouts::LookUpTableRotationDirection};
use poulpy_core::layouts::{LWEInfos, LWEToBackendRef};
use poulpy_hal::layouts::{Backend, Module};

/// Independently callable canonical implementation of
/// [`BlindRotationModSwitch::blind_rotation_mod_switch`](crate::api::BlindRotationModSwitch::blind_rotation_mod_switch),
/// selected by `impl_blind_rotation_mod_switch_reference_full!`.
///
/// Downloads the body and mask and modulus-switches all normalized signed limbs.
/// The result is rounded to the nearest integer modulo `modulus`, with ties
/// towards positive infinity. Left rotation negates the complete coefficient
/// before rounding.
///
/// # Panics
///
/// If `modulus` is not a power of two in `[2, 2^63)`, `res` does not hold `lwe.n() + 1` values or the radix of `lwe` is
/// outside `[1, 63]`; `res` is then untouched.
pub fn blind_rotation_mod_switch_reference<BE, A>(
    _module: &Module<BE>,
    modulus: usize,
    direction: LookUpTableRotationDirection,
    res: &mut [i64],
    lwe: &A,
) where
    BE: Backend<ZnxWord = i64>,
    A: LWEToBackendRef<BE> + LWEInfos,
{
    let lwe = lwe.to_backend_ref();
    let body_bytes = BE::vec_znx_bytes_of(lwe.body().n(), lwe.body().cols(), lwe.body().size());
    let mask_bytes = BE::vec_znx_bytes_of(lwe.mask().n(), lwe.mask().cols(), lwe.mask().size());
    let mut body = vec![0u8; body_bytes];
    let mut mask = vec![0u8; mask_bytes];
    BE::copy_view_to_host(&BE::region_ref(lwe.body().data(), 0, body_bytes), &mut body);
    BE::copy_view_to_host(&BE::region_ref(lwe.mask().data(), 0, mask_bytes), &mut mask);
    let word = |bytes: &[u8], index: usize| {
        let start = index * core::mem::size_of::<i64>();
        i64::from_ne_bytes(bytes[start..start + core::mem::size_of::<i64>()].try_into().unwrap())
    };
    let n = lwe.n().as_usize();
    mod_switch_from_limbs(modulus, direction, res, &lwe, |col, limb| {
        if col == 0 {
            word(&body, limb)
        } else {
            word(&mask, limb * n + col - 1)
        }
    });
}

/// Reference body of the [`BlindRotationModSwitchImpl`](crate::oep::BlindRotationModSwitchImpl) method, which
/// [`impl_blind_rotation_mod_switch_reference_full!`](crate::impl_blind_rotation_mod_switch_reference_full) forwards to.
pub trait BlindRotationModSwitchReference<BE: Backend> {
    fn blind_rotation_mod_switch_reference<A>(
        &self,
        modulus: usize,
        direction: LookUpTableRotationDirection,
        res: &mut [i64],
        lwe: &A,
    ) where
        A: LWEToBackendRef<BE> + LWEInfos;
}

impl<BE: Backend<ZnxWord = i64>> BlindRotationModSwitchReference<BE> for Module<BE> {
    fn blind_rotation_mod_switch_reference<A>(
        &self,
        modulus: usize,
        direction: LookUpTableRotationDirection,
        res: &mut [i64],
        lwe: &A,
    ) where
        A: LWEToBackendRef<BE> + LWEInfos,
    {
        blind_rotation_mod_switch_reference(self, modulus, direction, res, lwe)
    }
}
