//! Registration of the `poulpy-bin-fhe` extension points: the blind rotation under a block-binary key, fused, and the
//! reference bodies for the rest.

use poulpy_bin_fhe::{
    api::BlindRotationModSwitch,
    blind_rotation::{BlindRotationKeyInfos, BlindRotationKeyPrepared, CGGI, LookupTable},
    oep::BlindRotationExecuteImpl,
    reference::blind_rotation::{BlindRotationExecuteReference, assert_blind_rotation_execute},
};
use poulpy_core::{
    GLWECopy, GLWEZero, ScratchArenaTakeGLWE,
    layouts::{GGSWInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, LWEToBackendRef},
};
use poulpy_hal::{
    api::{ScratchArenaTakeVecZnxDft, VecZnxRotate},
    layouts::{Module, ScratchArena, Standard, VmpPMatToBackendRef},
};

use crate::{
    NTT4x30Gpu,
    hal_impl::{
        all_blocks, all_dft_blocks, column_ref, columns_ref, dft_column_mut, idft_columns, idft_normalize_columns_after_inverse,
        pmat,
    },
    module::handle,
    ntt4x30::{Pmat, block_product, forward},
    runtime::{GpuBuf, GpuRuntime},
    znx::{Addend, KERNEL_RADIX},
};

type BE<RT> = NTT4x30Gpu<RT>;

unsafe impl<RT: GpuRuntime> BlindRotationExecuteImpl<CGGI> for BE<RT>
where
    Module<BE<RT>>:
        BlindRotationExecuteReference<CGGI, BE<RT>> + BlindRotationModSwitch<BE<RT>> + GLWECopy<BE<RT>> + GLWEZero<BE<RT>>,
{
    fn blind_rotation_execute_tmp_bytes<G, B>(
        module: &Module<Self>,
        block_size: usize,
        extension_factor: usize,
        glwe_infos: &G,
        brk_infos: &B,
    ) -> usize
    where
        G: GLWEInfos,
        B: BlindRotationKeyInfos,
    {
        // The fused rotation holds fewer transforms than the reference.
        module.blind_rotation_execute_tmp_bytes_reference(block_size, extension_factor, glwe_infos, brk_infos)
    }

    fn blind_rotation_execute<R, L>(
        module: &Module<Self>,
        res: &mut R,
        lwe: &L,
        lut: &LookupTable<Self::OwnedBuf, i64>,
        brk: &BlindRotationKeyPrepared<Self::OwnedBuf, CGGI, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self> + GLWEInfos,
        L: LWEToBackendRef<Self> + LWEInfos,
    {
        if fused(lut, brk) {
            rotate_by_blocks(module, res, lwe, lut, brk, scratch)
        } else {
            module.blind_rotation_execute_reference(res, lwe, lut, brk, scratch)
        }
    }
}

/// Whether [`rotate_by_blocks`] takes the rotation: a block-binary key of several coefficients per block, a table of one
/// polynomial, and a radix of the normalization kernel.
fn fused<RT: GpuRuntime>(lut: &LookupTable<GpuBuf<RT>, i64>, brk: &BlindRotationKeyPrepared<GpuBuf<RT>, CGGI, BE<RT>>) -> bool {
    brk.block_size() > 1 && lut.extension_factor() == 1 && (1..=KERNEL_RADIX).contains(&brk.base2k().as_usize())
}

/// `blind_rotation_execute_reference` where [`fused`] takes it: one launch transforms every column of the accumulator, one
/// multiplies it by the keys and monomials of a block, and one normalizes the inverse transforms of every column with the
/// accumulator added. The monomials come from the transform tables, not from the prepared key.
fn rotate_by_blocks<RT: GpuRuntime, R, L>(
    module: &Module<BE<RT>>,
    res: &mut R,
    lwe: &L,
    lut: &LookupTable<GpuBuf<RT>, i64>,
    brk: &BlindRotationKeyPrepared<GpuBuf<RT>, CGGI, BE<RT>>,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) where
    R: GLWEToBackendMut<BE<RT>> + GLWEInfos,
    L: LWEToBackendRef<BE<RT>> + LWEInfos,
    Module<BE<RT>>:
        BlindRotationExecuteReference<CGGI, BE<RT>> + BlindRotationModSwitch<BE<RT>> + GLWECopy<BE<RT>> + GLWEZero<BE<RT>>,
{
    assert_blind_rotation_execute(module, res, lwe, lut, brk, scratch);
    let mut switched = vec![0i64; lwe.n().as_usize() + 1];
    module.blind_rotation_mod_switch(2 * lut.domain_size(), lut.rotation_direction(), &mut switched, lwe);
    let (body, mask) = (switched[0], &switched[1..]);

    let (mut acc, scratch) = scratch.borrow().take_glwe_scratch(res);
    module.glwe_zero(&mut acc);
    let table = GLWEToBackendRef::<BE<RT>>::to_backend_ref(&lut.polynomials()[0]);
    module.vec_znx_rotate(body, acc.to_backend_mut().data_mut(), 0, table.data(), 0);

    let (n, cols, size) = (module.n(), acc.rank().as_usize() + 1, brk.size());
    let (base2k, k) = (acc.base2k().as_usize(), acc.k().as_usize());
    // The limbs of the accumulator past the rows of the keys multiply nothing.
    let limbs = acc.size().min(brk.dnum().as_usize());
    let (acc_dft, scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n, cols, limbs);
    let (mut sum_dft, mut scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n, cols, size);
    let tables = handle(module).tables::<Standard>();
    let block_size = brk.block_size();
    for (powers, keys) in mask.chunks_exact(block_size).zip(brk.keys().chunks_exact(block_size)) {
        let powers: Vec<usize> = powers.iter().map(|a| a.rem_euclid(2 * n as i64) as usize).collect();
        let keys: Vec<Pmat> = keys
            .iter()
            .map(|key| pmat(&key.data().to_backend_ref()).expect("a prepared key holds storage"))
            .collect();
        let addend = {
            let acc = acc.to_backend_ref();
            let source = column_ref(acc.data(), 0).expect("the accumulator holds storage");
            let blocks = all_dft_blocks(&dft_column_mut(&acc_dft, 0).expect("the transform holds storage"), limbs);
            forward::<RT>(tables, &blocks, &all_blocks(&source, cols, limbs), blocks.size);
            columns_ref(acc.data()).map(Addend::Every)
        };
        block_product::<RT>(
            tables,
            &dft_column_mut(&sum_dft, 0).expect("the sum holds storage"),
            &dft_column_mut(&acc_dft, 0).expect("the transform holds storage"),
            &keys,
            &powers,
        );
        idft_columns(module, &mut sum_dft);
        idft_normalize_columns_after_inverse(
            module,
            acc.to_backend_mut().data_mut(),
            base2k,
            k,
            0,
            &mut sum_dft,
            base2k,
            addend,
            None,
        );
    }
    module.glwe_copy(res, &acc, &mut scratch);
}

macro_rules! register {
    ($backend:ty) => {
        impl ::poulpy_bin_fhe::oep::BlindRotationDeclare for $backend {}
        ::poulpy_bin_fhe::impl_blind_rotation_mod_switch_reference_full!($backend);
        ::poulpy_bin_fhe::impl_blind_rotation_key_encrypt_sk_reference_full!($backend);
        ::poulpy_bin_fhe::impl_blind_rotation_key_compressed_encrypt_sk_reference_full!($backend);
        ::poulpy_bin_fhe::impl_blind_rotation_key_prepared_factory_reference_full!($backend);
        ::poulpy_bin_fhe::impl_blind_rotation_key_decompress_reference_full!($backend);
        ::poulpy_bin_fhe::impl_lookup_table_factory_reference_full!($backend);
        ::poulpy_bin_fhe::impl_circuit_bootstrapping_reference_full!($backend, ::poulpy_bin_fhe::blind_rotation::CGGI);
        ::poulpy_bin_fhe::impl_bdd_reference_full!($backend, ::poulpy_bin_fhe::blind_rotation::CGGI);
    };
}

#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
register!(crate::NTT4x30Wgpu);
#[cfg(feature = "enable-cuda")]
register!(crate::NTT4x30Cuda);
#[cfg(feature = "enable-hip")]
register!(crate::NTT4x30Hip);
