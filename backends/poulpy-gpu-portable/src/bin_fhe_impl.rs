//! Registration of the `poulpy-bin-fhe` extension points: the blind rotation under a block-binary key, fused, and the
//! reference bodies for the rest.

use poulpy_bin_fhe::{
    api::{BlindRotationModSwitch, CircuitBootstrappingExecute},
    bdd_arithmetic::{BDDKeyHelper, BDDKeyInfos, FheUint, FheUintPrepared, GetGGSWBitMut, UnsignedInteger},
    blind_rotation::{
        BlindRotationKeyInfos, BlindRotationKeyPrepared, CGGI, LookupTable, assert_blind_rotation_execute, mod_switch_from_limbs,
    },
    layouts::{CircuitBootstrappingKeyInfos, CircuitBootstrappingPlan},
    oep::{BlindRotationExecuteImpl, FheUintPrepareImpl},
    reference::{bdd::FheUintPrepareReference, blind_rotation::BlindRotationExecuteReference},
};
use poulpy_core::{
    GLWEBytesOf, GLWECopy, GLWEKeyswitch, GLWETrace, LWEFromGLWE, ScratchArenaTakeGLWE,
    api::GGSWPreparedFactory,
    layouts::{
        GGSWInfos, GGSWPreparedViewMut, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, LWELayout,
        LWEToBackendRef, Rank, prepared::GGLWEPreparedToBackendRef,
    },
};
use poulpy_hal::{
    api::{ScratchArenaTakeVecZnx, ScratchArenaTakeVecZnxDft, VecZnxDftBytesOf, VecZnxRotate},
    execution::{worker_count, worker_scratch_bytes},
    layouts::{Backend, Module, ScratchArena, Standard, VecZnxBackendMut, VmpPMatToBackendRef},
};

use crate::{
    NTT4x30Gpu,
    circuit_bootstrap::{
        Batch, batched, expand_rows, expand_rows_tmp_bytes, rotated_rows, trace_rows, trace_rows_tmp_bytes, traced_layout,
    },
    hal_impl::{
        all_blocks, all_dft_blocks, column_mut, columns_mut, dft_column_mut, idft_columns, idft_normalize_columns_after_inverse,
        pmat, zero_columns,
    },
    module::handle,
    ntt4x30::{DftColumn, Pmat, Powers, block_product, forward},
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
        if fused(block_size, extension_factor, brk_infos) && glwe_infos.size() > 0 {
            let compact = glwe_infos.glwe_layout();
            Self::scratch_aligned(module.glwe_bytes_of_from_infos(&compact))
                + rotate_by_blocks_tmp_bytes(module, 1, compact.size(), brk_infos)
                    .max(module.glwe_copy_tmp_bytes(glwe_infos, &compact))
        } else {
            module.blind_rotation_execute_tmp_bytes_reference(block_size, extension_factor, glwe_infos, brk_infos)
        }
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
        // An output without limbs holds no storage to rotate in.
        if fused(brk.block_size(), lut.extension_factor(), brk) && res.size() > 0 {
            assert_blind_rotation_execute(module, res, lwe, lut, brk);
            assert!(
                scratch.available()
                    >= Self::blind_rotation_execute_tmp_bytes(module, brk.block_size(), lut.extension_factor(), res, brk),
                "blind_rotation_execute: insufficient scratch"
            );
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

/// A block product needs at least one key row to bind the prepared matrices.
fn fused(block_size: usize, extension_factor: usize, brk: &impl BlindRotationKeyInfos) -> bool {
    block_size > 1 && extension_factor == 1 && brk.dnum().as_usize() > 0 && (1..=KERNEL_RADIX).contains(&brk.base2k().as_usize())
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

/// Bits of an integer whose bootstrappings share their launches: those of the 32-bit integers of the binary-FHE
/// parameters. The scratch of a preparation holds the ciphertexts of as many, whatever the integer.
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
        + CircuitBootstrappingExecute<CGGI, BE<RT>>
        + GGSWPreparedFactory<BE<RT>>
        + LWEFromGLWE<BE<RT>>
        + GLWEKeyswitch<BE<RT>>
        + GLWETrace<BE<RT>>,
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
        // Integer preparation always executes with extension factor one. Cover that path even
        // when the caller also asks for the scratch of an extended rotation.
        let bytes = prepare_tmp_bytes(module, block_size, res_infos, bits_infos, bdd_infos);
        if extension_factor == 1 {
            bytes
        } else {
            bytes.max(module.fhe_uint_prepare_tmp_bytes_reference(block_size, extension_factor, res_infos, bits_infos, bdd_infos))
        }
    }

    fn fhe_uint_prepare_custom_multi_thread<K, T: UnsignedInteger>(
        module: &Module<Self>,
        threads: usize,
        res: &mut FheUintPrepared<Self::OwnedBuf, T, Self>,
        bits: &FheUint<Self::OwnedBuf, T, i64>,
        bit_start: usize,
        bit_count: usize,
        plan: Option<&CircuitBootstrappingPlan<Self::OwnedBuf>>,
        key: &K,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        K: BDDKeyHelper<Self::OwnedBuf, CGGI, Self> + BDDKeyInfos,
    {
        let (cbt, _, _) = key.get_cbt_key();
        if prepared(cbt.block_size(), res, cbt) {
            prepare_batches(module, threads, res, bits, bit_start, bit_count, plan, key, scratch)
        } else {
            module.fhe_uint_prepare_custom_multi_thread_reference(threads, res, bits, bit_start, bit_count, plan, key, scratch)
        }
    }
}

/// Whether [`prepare_batches`] takes the keys: a rotation that [`fused`] takes, and steps that [`batched`] takes.
fn prepared<R: GGSWInfos, B: CircuitBootstrappingKeyInfos>(block_size: usize, res: &R, cbt: &B) -> bool {
    fused(block_size, 1, &cbt.brk_infos()) && batched(cbt, res)
}

/// Scratch bytes of [`prepare_batches`] where [`prepared`] takes the keys, of the reference elsewhere.
fn prepare_tmp_bytes<RT: GpuRuntime, R, A, B>(
    module: &Module<BE<RT>>,
    block_size: usize,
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
    let reference = module.fhe_uint_prepare_tmp_bytes_reference(block_size, 1, res_infos, bits_infos, bdd_infos);
    let cbt = bdd_infos.cbt_infos();
    if !prepared(block_size, res_infos, &cbt) {
        return reference;
    }
    let brk = cbt.brk_infos();
    let (n, res, rotated) = (module.n(), res_infos.ggsw_layout(), rotated_layout(&brk));
    let vector = |cols, size| BE::<RT>::scratch_aligned(BE::<RT>::vec_znx_bytes_of(n, cols, size));
    let (rows, traced) = (PREPARED_BITS * res.dnum().as_usize(), traced_layout(&rotated, &cbt));
    let accumulators = vector(PREPARED_BITS * (rotated.rank().as_usize() + 1), rotated.size());
    let steps = (accumulators + rotate_by_blocks_tmp_bytes(module, PREPARED_BITS, rotated.size(), &brk))
        .max(trace_rows_tmp_bytes(module, rows, &traced, &cbt))
        .max(expand_rows_tmp_bytes(module, PREPARED_BITS, &res, &cbt));
    // The reference holds the scratch of an extraction.
    let switched = vector(2, bits_infos.size()) + reference;
    worker_scratch_bytes::<BE<RT>>(switched.max(vector(1, Batch::blocks(rows, &traced)) + steps))
}

/// The bits from `start` of the integer `bits` at the modulus of the rotation by `lut`, `count` of them: the values
/// [`switched`] gives for the LWE ciphertexts of `get_bit_lwe`, of layout `lwe_infos`. One switch to the key of the LWE
/// ciphertexts serves every bit, and the host, which rotates by the mask, reads its output once and extracts from it.
#[allow(clippy::too_many_arguments)]
fn switched_bits<RT: GpuRuntime, K, T: UnsignedInteger>(
    module: &Module<BE<RT>>,
    lut: &LookupTable<GpuBuf<RT>, i64>,
    bits: &FheUint<GpuBuf<RT>, T, i64>,
    start: usize,
    count: usize,
    key: &K,
    lwe_infos: &LWELayout,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) -> Vec<Vec<i64>>
where
    K: BDDKeyHelper<GpuBuf<RT>, CGGI, BE<RT>>,
    Module<BE<RT>>: LWEFromGLWE<BE<RT>> + GLWEKeyswitch<BE<RT>>,
{
    let (n, size, n_lwe) = (module.n(), lwe_infos.size(), lwe_infos.n().as_usize());
    let (_, ks_glwe, ks_lwe) = key.get_cbt_key();
    let ks_glwe = ks_glwe.map(GGLWEPreparedToBackendRef::to_backend_ref);
    let ks_lwe = GGLWEPreparedToBackendRef::to_backend_ref(ks_lwe);
    let (mut source, mut scratch) = scratch.borrow().take_glwe_scratch::<_, Standard>(&GLWELayout {
        n: bits.n(),
        base2k: lwe_infos.base2k(),
        k: lwe_infos.k(),
        rank: Rank(1),
    });
    bits.switch_to_lwe_key(module, &mut source, ks_glwe.as_ref(), &ks_lwe, &mut scratch);
    let mut words = vec![0i64; 2 * n * size];
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
    let view = GLWEToBackendRef::<BE<RT>>::to_backend_ref(&source);
    BE::<RT>::copy_view_to_host(&BE::<RT>::region_ref(view.data().data(), 0, bytes.len()), bytes);

    (start..start + count)
        .map(|bit| {
            let index = FheUint::<GpuBuf<RT>, T, i64>::bit_lwe_index(module, bit);
            let mut switched = vec![0i64; n_lwe + 1];
            mod_switch_from_limbs(
                2 * lut.domain_size(),
                lut.rotation_direction(),
                &mut switched,
                lwe_infos,
                |col, limb| {
                    // Sample extract after multiplying the switched GLWE by X^-index.
                    let (component, coefficient) = if col == 0 { (0, 0) } else { (1, col - 1) };
                    let at = coefficient + index;
                    let word = words[(2 * limb + component) * n + (at & (n - 1))];
                    if at < n { word } else { word.wrapping_neg() }
                },
            );
            switched
        })
        .collect()
}

/// `fhe_uint_prepare_custom_multi_thread_reference` where [`prepared`] takes the keys: every step runs on
/// [`PREPARED_BITS`] bits at once. The launches run on one stream, so every thread count gives the serial form.
#[allow(clippy::too_many_arguments)]
fn prepare_batches<RT: GpuRuntime, K, T: UnsignedInteger>(
    module: &Module<BE<RT>>,
    threads: usize,
    res: &mut FheUintPrepared<GpuBuf<RT>, T, BE<RT>>,
    bits: &FheUint<GpuBuf<RT>, T, i64>,
    bit_start: usize,
    bit_count: usize,
    plan: Option<&CircuitBootstrappingPlan<GpuBuf<RT>>>,
    key: &K,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) where
    K: BDDKeyHelper<GpuBuf<RT>, CGGI, BE<RT>> + BDDKeyInfos,
    Module<BE<RT>>: FheUintPrepareReference<CGGI, BE<RT>>
        + CircuitBootstrappingExecute<CGGI, BE<RT>>
        + GGSWPreparedFactory<BE<RT>>
        + LWEFromGLWE<BE<RT>>
        + GLWEKeyswitch<BE<RT>>
        + GLWETrace<BE<RT>>,
{
    let (cbt, _, _) = key.get_cbt_key();
    let brk = cbt.blind_rotation_key();
    let bit_end = bits.prepare_bit_end(bit_start, bit_count, brk.n_lwe());
    // One worker, and none for no bit.
    let workers = worker_count::<<BE<RT> as Backend>::TaskExecutor>(threads, bit_count);
    assert!(
        scratch.available() >= workers * prepare_tmp_bytes(module, cbt.block_size(), res, bits, key),
        "fhe_uint_prepare: insufficient scratch"
    );
    let ggsw = res.ggsw_layout();
    if let Some(plan) = plan {
        plan.assert_fhe_uint_compatible(&ggsw, cbt);
    }
    let clear = |res: &mut FheUintPrepared<_, T, BE<RT>>| {
        for bit in (0..bit_start).chain(bit_end..T::BITS as usize) {
            module.ggsw_prepared_zero(&mut GGSWPreparedViewMut::from_inner(res.get_bit(bit)));
        }
    };
    if bit_count == 0 {
        clear(res);
        return;
    }
    let prepared;
    let plan = match plan {
        Some(plan) => plan,
        None => {
            prepared = module.circuit_bootstrapping_prepare_to_constant(1, 1, &ggsw, cbt);
            &prepared
        }
    };
    let lut = plan.lut();
    let mut lwe_infos = bits.lwe_layout();
    lwe_infos.n = brk.n_lwe();
    let rotated_infos = rotated_layout(brk);
    let cols = rotated_infos.rank().as_usize() + 1;
    let (base2k, k) = (rotated_infos.base2k().as_usize(), rotated_infos.k().as_usize());
    let (dnum, traced) = (ggsw.dnum().as_usize(), traced_layout(&rotated_infos, cbt));
    // The rotation from a row to the next.
    let gap = 2 * lut.drift();
    assert_blind_rotation_execute(module, &rotated_infos, &lwe_infos, lut, brk);
    clear(res);
    for start in (bit_start..bit_end).step_by(PREPARED_BITS) {
        let count = PREPARED_BITS.min(bit_end - start);
        let switched = switched_bits(module, lut, bits, start, count, key, &lwe_infos, scratch);
        let blocks = Batch::blocks(count * dnum, &traced);
        let (rows, mut scratch) = scratch.borrow().take_vec_znx_scratch::<Standard>(module.n(), 1, blocks);
        let rows = {
            let (mut acc, mut scratch) =
                scratch
                    .borrow()
                    .take_vec_znx_scratch::<Standard>(module.n(), count * cols, rotated_infos.size());
            rotate_by_blocks(module, &mut acc, base2k, k, &switched, lut, brk, &mut scratch);
            let blocks = column_mut(&rows, 0).expect("the rows hold storage");
            let acc = columns_mut(&acc).expect("the accumulators hold storage");
            rotated_rows::<RT>(blocks, traced, count, dnum, gap, &acc, &rotated_infos)
        };
        trace_rows(module, &rows, cbt, &mut scratch);
        let outputs: Vec<DftColumn> = (start..start + count)
            .map(|bit| pmat(res.get_bit(bit).data()).expect("a prepared bit holds storage").blocks())
            .collect();
        expand_rows(module, &outputs, &ggsw, &rows, cbt, &mut scratch);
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
