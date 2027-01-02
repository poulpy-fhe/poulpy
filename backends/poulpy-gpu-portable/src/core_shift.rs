//! The shifts of a GLWE ciphertext in place, on the limbs themselves: the reference bodies go through a temporary where the
//! precision is not a whole number of limbs. The other shifts are the reference bodies.

use poulpy_core::{
    layouts::{GLWEToBackendMut, GLWEToBackendRef, LWEInfos},
    oep::GLWEShiftImpl,
    reference::operations::GLWEShiftReference,
};
use poulpy_hal::{
    layouts::{Module, Ring, ScratchArena},
    oep::rsh_normalization,
};

use crate::{
    NTT4x30Gpu,
    hal_impl::{columns_mut, shift_up},
    runtime::GpuRuntime,
    znx::{check_normalize, normalize_columns},
};

/// Refuses a scratch below the query, as the reference does, though the shifts in place use none of it.
fn check_scratch<RT: GpuRuntime, Rg: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    size: usize,
    scratch: &ScratchArena<'_, NTT4x30Gpu<RT>>,
) {
    let query = <NTT4x30Gpu<RT> as GLWEShiftImpl<Rg>>::glwe_shift_tmp_bytes(module, size);
    assert!(
        scratch.available() >= query,
        "scratch.available(): {} < GLWEShift::glwe_shift_tmp_bytes: {query}",
        scratch.available()
    );
}

unsafe impl<RT: GpuRuntime, Rg: Ring> GLWEShiftImpl<Rg> for NTT4x30Gpu<RT> {
    fn glwe_shift_tmp_bytes(module: &Module<Self>, res_size: usize) -> usize {
        GLWEShiftReference::<Self, Rg>::glwe_shift_tmp_bytes_reference(module, res_size)
    }

    fn glwe_rsh_assign<R>(module: &Module<Self>, k: usize, res: &mut R, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
    {
        {
            let res = res.to_backend_mut();
            let (base2k, res_k, limbs) = (res.base2k().as_usize(), res.k().as_usize(), res.data().size());
            check_scratch::<RT, Rg>(module, limbs, scratch);
            // As the reference, which caps the shift further out at the full width.
            let (res_k, offset) = if res_k == limbs * base2k {
                rsh_normalization::<Self>(base2k, k, limbs)
            } else {
                (res_k, -(k.min(res.size() * base2k) as i64))
            };
            check_normalize(res.data().n(), limbs, base2k, res_k, res.data().n(), base2k, false);
            if let Some(res) = columns_mut(res.data()) {
                normalize_columns::<RT>(&res, base2k, res_k, offset, &res, base2k);
            }
        }
        res.set_canonical(true);
    }

    fn glwe_lsh_assign<R>(module: &Module<Self>, res: &mut R, k: usize, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
    {
        {
            let res = res.to_backend_mut();
            let (base2k, res_k) = (res.base2k().as_usize(), res.k().as_usize());
            let (n, limbs) = (res.data().n(), res.data().size());
            check_scratch::<RT, Rg>(module, limbs, scratch);
            check_normalize(n, limbs, base2k, res_k, n, base2k, false);
            if let Some(res) = columns_mut(res.data()) {
                shift_up::<RT>(&res, base2k, res_k, k);
            }
        }
        res.set_canonical(true);
    }

    fn glwe_lsh<R, A>(module: &Module<Self>, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
    {
        module.glwe_lsh_reference(res, a, k, scratch)
    }

    fn glwe_lsh_add<R, A>(module: &Module<Self>, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
    {
        module.glwe_lsh_add_reference(res, a, k, scratch)
    }

    fn glwe_lsh_sub<R, A>(module: &Module<Self>, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
    {
        module.glwe_lsh_sub_reference(res, a, k, scratch)
    }
}
