use poulpy_hal::layouts::SvpPPolToBackendMut;
use poulpy_hal::{
    api::SvpPPolPrepare,
    layouts::{HostDataMut, Module, ScalarZnx, ScalarZnxToBackendRef, SvpPPolOwned, ZnxViewMut},
};

pub(crate) fn prepare_monomial<C, B: crate::oep::BlindRotationDeclare>(
    module: &Module<B>,
    ai: usize,
    res: &mut SvpPPolOwned<B>,
    buf: &mut ScalarZnx<C, i64>,
) where
    C: HostDataMut,
    Module<B>: SvpPPolPrepare<B>,
{
    let n: usize = res.n();

    {
        let raw: &mut [i64] = buf.at_mut(0, 0);
        if ai < n {
            raw[ai] = 1;
        } else {
            raw[(ai - n) & (n - 1)] = -1;
        }
    }

    let mut res_backend = res.to_backend_mut();
    let buf_ref = buf.to_ref();
    let mut buf_backend = ScalarZnx::from_data(B::from_host_bytes(buf_ref.data), buf_ref.n(), buf_ref.cols());
    <B as crate::oep::BlindRotationDeclare>::declare_monomial(
        module,
        &mut poulpy_hal::layouts::ScalarZnxToBackendMut::<B>::to_backend_mut(&mut buf_backend),
        ai,
    );
    module.svp_ppol_prepare(
        &mut res_backend,
        0,
        &<ScalarZnx<B::OwnedBuf, B::ZnxWord> as ScalarZnxToBackendRef<B>>::to_backend_ref(&buf_backend),
        0,
    );

    {
        let raw: &mut [i64] = buf.at_mut(0, 0);

        if ai < n {
            raw[ai] = 0;
        } else {
            raw[(ai - n) & (n - 1)] = 0;
        }
    }
}
