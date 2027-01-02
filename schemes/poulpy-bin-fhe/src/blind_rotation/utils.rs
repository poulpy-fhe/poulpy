use crate::oep::BlindRotationDeclare;
use poulpy_hal::{
    api::{ScratchArenaTakeScalarZnx, SvpPPolAlloc, SvpPPolPrepare, VecZnxRotate},
    layouts::{
        Module, PrepareHint, ScalarZnxToBackendMut, ScalarZnxToBackendRef, ScratchArena, Standard, SvpPPolOwned,
        SvpPPolToBackendMut, scalar_znx_as_vec_znx_backend_mut_from_mut, scalar_znx_as_vec_znx_backend_ref_from_ref,
    },
};

/// The prepared monomials `X^0` to `X^(2n - 1)`, rotations of the constant one, the only value the host uploads.
pub(crate) fn prepare_monomials<B: BlindRotationDeclare>(
    module: &Module<B>,
    scratch: &mut ScratchArena<'_, B>,
) -> Vec<SvpPPolOwned<B>>
where
    Module<B>: SvpPPolAlloc<B> + SvpPPolPrepare<B> + VecZnxRotate<B>,
{
    let n: usize = module.n();
    let (mut one, rest) = scratch.borrow().take_scalar_znx_scratch::<Standard>(n, 1);
    B::copy_host_to_view(
        &mut ScalarZnxToBackendMut::<B>::to_backend_mut(&mut one).data,
        &1i64.to_ne_bytes(),
    );
    let one = ScalarZnxToBackendRef::<B>::to_backend_ref(&one);
    let (mut monomial, _) = rest.take_scalar_znx_scratch::<Standard>(n, 1);
    (0..2 * n)
        .map(|power| {
            {
                let mut dst = ScalarZnxToBackendMut::<B>::to_backend_mut(&mut monomial);
                module.vec_znx_rotate(
                    1,
                    power as i64,
                    &mut scalar_znx_as_vec_znx_backend_mut_from_mut::<B, _>(&mut dst),
                    0,
                    &scalar_znx_as_vec_znx_backend_ref_from_ref::<B, _>(&one),
                    0,
                );
                B::declare_monomial(module, &mut dst, power);
            }
            let mut res: SvpPPolOwned<B> = module.svp_ppol_alloc(n, 1, PrepareHint::Reuse);
            module.svp_ppol_prepare(
                1,
                &mut res.to_backend_mut(),
                0,
                &ScalarZnxToBackendRef::<B>::to_backend_ref(&monomial),
                0,
            );
            res
        })
        .collect()
}
