//! Registration of the `poulpy-bin-fhe` extension points: the blind rotation under a block-binary key, fused, and the
//! reference bodies for the rest.

use poulpy_bin_fhe::{
    api::{BlindRotationExecute, BlindRotationModSwitch, CircuitBootstrappingExecute},
    bdd_arithmetic::{BDDKeyHelper, BDDKeyInfos, FheUint, FheUintPrepared, GetGGSWBitMut, UnsignedInteger},
    blind_rotation::{BlindRotationKeyInfos, BlindRotationKeyPrepared, CGGI, LookupTable},
    circuit_bootstrapping::CircuitBootstrappingKeyInfos,
    oep::{BlindRotationExecuteImpl, FheUintPrepareImpl},
    reference::{
        bdd::FheUintPrepareReference,
        blind_rotation::{BlindRotationExecuteReference, assert_blind_rotation_execute},
        circuit_bootstrapping::circuit_bootstrapping_execute_rotated_reference,
    },
};
use poulpy_core::{
    GGSWExpandRows, GLWECopy, GLWEKeyswitch, GLWEPack, GLWERotate, GLWETrace, LWEFromGLWE, ScratchArenaTakeGGSW,
    ScratchArenaTakeGLWE, ScratchArenaTakeLWE,
    api::GGSWPreparedFactory,
    layouts::{
        Base2K, GGSWInfos, GGSWPreparedViewMut, GGSWToBackendMut, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef,
        LWEInfos, LWEToBackendRef, prepared::GGLWEPreparedToBackendRef,
    },
};
use poulpy_hal::{
    api::{ScratchArenaTakeVecZnx, ScratchArenaTakeVecZnxDft, VecZnxCopy, VecZnxDftBytesOf, VecZnxRotate},
    execution::{worker_count, worker_scratch_bytes},
    layouts::{Backend, Module, ScratchArena, Standard, VecZnxBackendMut, VecZnxToBackendRef, VmpPMatToBackendRef},
};

use crate::{
    NTT4x30Gpu,
    hal_impl::{
        all_blocks, all_dft_blocks, column_mut, columns_mut, dft_column_mut, idft_columns, idft_normalize_columns_after_inverse,
        pmat, zero_columns,
    },
    module::handle,
    ntt4x30::{Pmat, Powers, block_product, forward},
    runtime::{GpuBuf, GpuRuntime},
    znx::{Addend, KERNEL_RADIX},
};

type BE<RT> = NTT4x30Gpu<RT>;

unsafe impl<RT: GpuRuntime> BlindRotationExecuteImpl<CGGI> for BE<RT>
where
    Module<BE<RT>>: BlindRotationExecuteReference<CGGI, BE<RT>> + BlindRotationModSwitch<BE<RT>> + GLWECopy<BE<RT>>,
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
        if fused(brk.block_size(), lut.extension_factor(), brk.base2k()) {
            assert_blind_rotation_execute(module, res, lwe, lut, brk, scratch);
            let switched = [switched(module, lut, lwe)];
            let (mut acc, mut scratch) = scratch.borrow().take_glwe_scratch(res);
            let (base2k, k) = (acc.base2k().as_usize(), acc.k().as_usize());
            rotate_by_blocks(module, acc.data_mut(), base2k, k, &switched, lut, brk, &mut scratch);
            acc.set_canonical(true);
            module.glwe_copy(res, &acc, &mut scratch);
        } else {
            module.blind_rotation_execute_reference(res, lwe, lut, brk, scratch)
        }
    }
}

/// Whether [`rotate_by_blocks`] takes the rotations: a block-binary key of several coefficients per block, a table of one
/// polynomial, and a radix of the normalization kernel.
fn fused(block_size: usize, extension_factor: usize, base2k: Base2K) -> bool {
    block_size > 1 && extension_factor == 1 && (1..=KERNEL_RADIX).contains(&base2k.as_usize())
}

/// The body and mask of `lwe` at the modulus of the rotation by `lut`.
fn switched<RT: GpuRuntime, L>(module: &Module<BE<RT>>, lut: &LookupTable<GpuBuf<RT>, i64>, lwe: &L) -> Vec<i64>
where
    L: LWEToBackendRef<BE<RT>> + LWEInfos,
    Module<BE<RT>>: BlindRotationModSwitch<BE<RT>>,
{
    let mut switched = vec![0i64; lwe.n().as_usize() + 1];
    module.blind_rotation_mod_switch(2 * lut.domain_size(), lut.rotation_direction(), &mut switched, lwe);
    switched
}

/// Scratch bytes of [`rotate_by_blocks`] for `rotations` accumulators of `limbs` limbs.
fn rotate_by_blocks_tmp_bytes<RT: GpuRuntime, B: BlindRotationKeyInfos>(
    module: &Module<BE<RT>>,
    rotations: usize,
    limbs: usize,
    brk: &B,
) -> usize {
    let cols = rotations * (brk.rank().as_usize() + 1);
    let dft = |limbs| BE::<RT>::scratch_aligned(module.vec_znx_dft_bytes_of(module.n(), cols, limbs));
    dft(limbs.min(brk.dnum().as_usize())) + dft(brk.size())
}

/// The accumulators of `blind_rotation_execute_reference` where [`fused`] takes the key and the table, before they are
/// copied out: `acc` holds the columns of one per element of `switched`, at radix `base2k` and precision `k`. For all of
/// them, one launch transforms every column, one multiplies them by the keys and monomials of a block, and one normalizes
/// the inverse transforms with the accumulators added. The monomials come from the transform tables, not from the
/// prepared key.
#[allow(clippy::too_many_arguments)]
fn rotate_by_blocks<RT: GpuRuntime>(
    module: &Module<BE<RT>>,
    acc: &mut VecZnxBackendMut<'_, BE<RT>>,
    base2k: usize,
    k: usize,
    switched: &[Vec<i64>],
    lut: &LookupTable<GpuBuf<RT>, i64>,
    brk: &BlindRotationKeyPrepared<GpuBuf<RT>, CGGI, BE<RT>>,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) {
    let (n, cols, batch) = (module.n(), acc.cols(), switched.len());
    zero_columns(acc);
    let table = GLWEToBackendRef::<BE<RT>>::to_backend_ref(&lut.polynomials()[0]);
    for (rotation, switched) in switched.iter().enumerate() {
        module.vec_znx_rotate(switched[0], acc, rotation * (cols / batch), table.data(), 0);
    }
    // The powers of `X` of the keys, those of the rotations side by side.
    let powers: Vec<u32> = (1..=brk.n_lwe().as_usize())
        .flat_map(|i| {
            switched
                .iter()
                .map(move |switched| switched[i].rem_euclid(2 * n as i64) as u32)
        })
        .collect();
    let powers = GpuBuf::<RT>::from_host(bytemuck::cast_slice(&powers));

    // The limbs of the accumulators past the rows of the keys multiply nothing.
    let limbs = acc.size().min(brk.dnum().as_usize());
    let (acc_dft, scratch) = scratch.borrow().take_vec_znx_dft_scratch::<Standard>(n, cols, limbs);
    let (mut sum_dft, _) = scratch.take_vec_znx_dft_scratch::<Standard>(n, cols, brk.size());
    let tables = handle(module).tables::<Standard>();
    let block_size = brk.block_size();
    for (block, keys) in brk.keys().chunks_exact(block_size).enumerate() {
        let keys: Vec<Pmat> = keys
            .iter()
            .map(|key| pmat(&key.data().to_backend_ref()).expect("a prepared key holds storage"))
            .collect();
        let addend = {
            let source = column_mut(acc, 0).expect("the accumulators hold storage");
            let blocks = all_dft_blocks(&dft_column_mut(&acc_dft, 0).expect("the transform holds storage"), limbs);
            forward::<RT>(tables, &blocks, &all_blocks(&source, cols, limbs), blocks.size);
            columns_mut(acc).map(Addend::Every)
        };
        block_product::<RT>(
            tables,
            &dft_column_mut(&sum_dft, 0).expect("the sum holds storage"),
            &dft_column_mut(&acc_dft, 0).expect("the transform holds storage"),
            &keys,
            &Powers {
                binding: powers.view().binding().expect("a key has a mask"),
                base: (block * block_size * batch) as u32,
                batch,
            },
        );
        idft_columns(module, &mut sum_dft);
        idft_normalize_columns_after_inverse(module, acc, base2k, k, 0, &mut sum_dft, base2k, addend, None);
    }
}

/// Bits of an integer whose blind rotations share their launches: those of the 32-bit integers of the binary-FHE
/// parameters. The scratch of a preparation holds as many accumulators, whatever the integer.
const PREPARED_BITS: usize = 32;

/// The layout of the output of the blind rotations of a preparation.
fn rotated_layout(brk: &impl BlindRotationKeyInfos) -> GLWELayout {
    GLWELayout {
        n: brk.n_glwe(),
        base2k: brk.base2k(),
        k: brk.k(),
        rank: brk.rank(),
    }
}

unsafe impl<RT: GpuRuntime> FheUintPrepareImpl<CGGI> for BE<RT>
where
    Module<BE<RT>>: FheUintPrepareReference<CGGI, BE<RT>>
        + BlindRotationExecuteReference<CGGI, BE<RT>>
        + BlindRotationModSwitch<BE<RT>>
        + CircuitBootstrappingExecute<CGGI, BE<RT>>
        + BlindRotationExecute<CGGI, BE<RT>>
        + GGSWPreparedFactory<BE<RT>>
        + LWEFromGLWE<BE<RT>>
        + GLWEKeyswitch<BE<RT>>
        + GLWETrace<BE<RT>>
        + GLWEPack<BE<RT>>
        + GGSWExpandRows<BE<RT>>
        + GLWERotate<BE<RT>>
        + GLWECopy<BE<RT>>,
{
    fn fhe_uint_prepare_tmp_bytes<R, A, B>(
        module: &Module<Self>,
        block_size: usize,
        extension_factor: usize,
        res_infos: &R,
        bits_infos: &A,
        bdd_infos: &B,
    ) -> usize
    where
        R: GGSWInfos,
        A: GLWEInfos,
        B: BDDKeyInfos,
    {
        prepare_tmp_bytes(module, block_size, extension_factor, res_infos, bits_infos, bdd_infos)
    }

    fn fhe_uint_prepare_custom_multi_thread<K, T: UnsignedInteger>(
        module: &Module<Self>,
        threads: usize,
        res: &mut FheUintPrepared<Self::OwnedBuf, T, Self>,
        bits: &FheUint<Self::OwnedBuf, T, i64>,
        bit_start: usize,
        bit_count: usize,
        key: &K,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        K: BDDKeyHelper<Self::OwnedBuf, CGGI, Self> + BDDKeyInfos,
    {
        let (cbt, _, _) = key.get_cbt_key();
        if fused(cbt.block_size(), 1, cbt.blind_rotation_key().base2k()) {
            prepare_by_rotations(module, threads, res, bits, bit_start, bit_count, key, scratch)
        } else {
            module.fhe_uint_prepare_custom_multi_thread_reference(threads, res, bits, bit_start, bit_count, key, scratch)
        }
    }
}

/// Scratch bytes of [`prepare_by_rotations`] where [`fused`] takes the key, of the reference elsewhere.
fn prepare_tmp_bytes<RT: GpuRuntime, R, A, B>(
    module: &Module<BE<RT>>,
    block_size: usize,
    extension_factor: usize,
    res_infos: &R,
    bits_infos: &A,
    bdd_infos: &B,
) -> usize
where
    R: GGSWInfos,
    A: GLWEInfos,
    B: BDDKeyInfos,
    Module<BE<RT>>: FheUintPrepareReference<CGGI, BE<RT>>,
{
    let reference = module.fhe_uint_prepare_tmp_bytes_reference(block_size, extension_factor, res_infos, bits_infos, bdd_infos);
    let brk = bdd_infos.cbt_infos().brk_infos();
    if !fused(block_size, extension_factor, brk.base2k()) {
        return reference;
    }
    let mut lwe = bits_infos.lwe_layout();
    lwe.n = brk.n_lwe();
    let rotated = rotated_layout(&brk);
    let aligned = BE::<RT>::scratch_aligned;
    let vector = |n, cols, size| aligned(BE::<RT>::vec_znx_bytes_of(n, cols, size));
    let cols = rotated.rank().as_usize() + 1;
    let (n, size) = (module.n(), rotated.size());
    let lwes = PREPARED_BITS * (vector(1, 1, lwe.size()) + vector(lwe.n().as_usize(), 1, lwe.size()));
    let rotation = rotate_by_blocks_tmp_bytes(module, PREPARED_BITS, size, &brk);
    // The reference holds the scratch of an extraction and of a bootstrap beside its temporaries.
    let bits = vector(n, PREPARED_BITS * cols, size) + rotation.max(vector(n, cols, size) + reference);
    worker_scratch_bytes::<BE<RT>>(bits.max(lwes + reference))
}

/// `fhe_uint_prepare_custom_multi_thread_reference` where [`fused`] takes the key: the launches of
/// [`rotate_by_blocks`] rotate [`PREPARED_BITS`] bits at once, and the other steps run bit after bit. The launches run
/// on one stream, so every thread count gives the serial form.
#[allow(clippy::too_many_arguments)]
fn prepare_by_rotations<RT: GpuRuntime, K, T: UnsignedInteger>(
    module: &Module<BE<RT>>,
    threads: usize,
    res: &mut FheUintPrepared<GpuBuf<RT>, T, BE<RT>>,
    bits: &FheUint<GpuBuf<RT>, T, i64>,
    bit_start: usize,
    bit_count: usize,
    key: &K,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) where
    K: BDDKeyHelper<GpuBuf<RT>, CGGI, BE<RT>> + BDDKeyInfos,
    Module<BE<RT>>: FheUintPrepareReference<CGGI, BE<RT>>
        + BlindRotationExecuteReference<CGGI, BE<RT>>
        + BlindRotationModSwitch<BE<RT>>
        + CircuitBootstrappingExecute<CGGI, BE<RT>>
        + BlindRotationExecute<CGGI, BE<RT>>
        + GGSWPreparedFactory<BE<RT>>
        + LWEFromGLWE<BE<RT>>
        + GLWEKeyswitch<BE<RT>>
        + GLWETrace<BE<RT>>
        + GLWEPack<BE<RT>>
        + GGSWExpandRows<BE<RT>>
        + GLWERotate<BE<RT>>
        + GLWECopy<BE<RT>>,
{
    let bit_end = bit_start.checked_add(bit_count).expect("FheUint bit range overflow");
    let (cbt, ks_glwe, ks_lwe) = key.get_cbt_key();
    let brk = cbt.blind_rotation_key();
    assert!(bit_end <= T::BITS as usize);
    // One worker, and none for no bit.
    let workers = worker_count::<<BE<RT> as Backend>::TaskExecutor>(threads, bit_count);
    assert!(
        scratch.available() >= workers * prepare_tmp_bytes(module, cbt.block_size(), 1, res, bits, key),
        "fhe_uint_prepare: insufficient scratch"
    );
    let ggsw = res.ggsw_layout();
    for bit in (0..bit_start).chain(bit_end..T::BITS as usize) {
        module.ggsw_prepared_zero(&mut GGSWPreparedViewMut::from_inner(res.get_bit(bit)));
    }
    if bit_count == 0 {
        return;
    }
    let plan = module.circuit_bootstrapping_prepare_to_constant(1, 1, &ggsw, cbt);
    let lut = plan.lut();
    let mut lwe_infos = bits.lwe_layout();
    lwe_infos.n = brk.n_lwe();
    let rotated_infos = rotated_layout(brk);
    let cols = rotated_infos.rank().as_usize() + 1;
    let (base2k, k) = (rotated_infos.base2k().as_usize(), rotated_infos.k().as_usize());
    assert_blind_rotation_execute(module, &rotated_infos, &lwe_infos, lut, brk, scratch);
    for start in (bit_start..bit_end).step_by(PREPARED_BITS) {
        let count = PREPARED_BITS.min(bit_end - start);
        let switched: Vec<Vec<i64>> = {
            let mut scratch = scratch.borrow();
            let mut lwes = Vec::with_capacity(count);
            for _ in 0..count {
                let (lwe, rest) = scratch.take_lwe_scratch::<_, Standard>(&lwe_infos);
                lwes.push(lwe);
                scratch = rest;
            }
            let ks_glwe = ks_glwe.map(GGLWEPreparedToBackendRef::to_backend_ref);
            let ks_lwe = GGLWEPreparedToBackendRef::to_backend_ref(ks_lwe);
            for (i, lwe) in lwes.iter_mut().enumerate() {
                bits.get_bit_lwe(module, start + i, lwe, ks_glwe.as_ref(), &ks_lwe, &mut scratch);
            }
            // The first read waits for every extraction.
            lwes.iter().map(|lwe| switched(module, lut, lwe)).collect()
        };
        let (mut acc, mut scratch) =
            scratch
                .borrow()
                .take_vec_znx_scratch::<Standard>(module.n(), count * cols, rotated_infos.size());
        rotate_by_blocks(module, &mut acc, base2k, k, &switched, lut, brk, &mut scratch);
        let (mut rotated, mut scratch) = scratch.take_glwe_scratch::<_, Standard>(&rotated_infos);
        for i in 0..count {
            for col in 0..cols {
                module.vec_znx_copy(rotated.data_mut(), col, &acc.to_backend_ref(), i * cols + col);
            }
            rotated.set_canonical(true);
            let (mut tmp, mut scratch) = scratch.borrow().take_ggsw_scratch::<_, Standard>(&ggsw);
            circuit_bootstrapping_execute_rotated_reference(
                module,
                &mut tmp.to_backend_mut(),
                &rotated,
                &plan,
                cbt,
                &mut scratch,
            );
            let mut bit = GGSWPreparedViewMut::from_inner(res.get_bit(start + i));
            module.ggsw_prepare(&mut bit, &tmp, &mut scratch);
        }
    }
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
        ::poulpy_bin_fhe::impl_bdd_circuit_execute_reference_full!($backend);
        ::poulpy_bin_fhe::impl_glwe_cswap_reference_full!($backend);
        ::poulpy_bin_fhe::impl_glwe_cmux_reference_full!($backend);
        ::poulpy_bin_fhe::impl_ggsw_blind_rotation_reference_full!($backend);
        ::poulpy_bin_fhe::impl_glwe_blind_rotation_reference_full!($backend);
        ::poulpy_bin_fhe::impl_glwe_blind_selection_reference_full!($backend);
        ::poulpy_bin_fhe::impl_glwe_blind_retrieval_derived_full!($backend);
        ::poulpy_bin_fhe::impl_bdd_circuit_execute_1w_to_1w_reference_full!($backend);
        ::poulpy_bin_fhe::impl_bdd_circuit_execute_2w_to_1w_reference_full!($backend);
        ::poulpy_bin_fhe::impl_fhe_uint_prepared_encrypt_sk_reference_full!($backend);
        ::poulpy_bin_fhe::impl_bdd_key_encrypt_sk_reference_full!($backend, ::poulpy_bin_fhe::blind_rotation::CGGI);
        ::poulpy_bin_fhe::impl_bdd_key_prepared_factory_reference_full!($backend, ::poulpy_bin_fhe::blind_rotation::CGGI);
    };
}

#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
register!(crate::NTT4x30Wgpu);
#[cfg(feature = "enable-cuda")]
register!(crate::NTT4x30Cuda);
#[cfg(feature = "enable-hip")]
register!(crate::NTT4x30Hip);
