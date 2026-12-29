//! The encryption of a blind-rotation key, the GGSW ciphertexts of several LWE coefficients in the same launches.
//!
//! The seeds of a batch are drawn on the host in the order of the reference and uploaded together: one per mask column, then
//! one for the noise, of every GLWE ciphertext. A ciphertext that encrypts `m * s_c` for a column `c` of the secret takes its
//! message from its mask: `b = sum_c (m_c - a_c) * s_c + e`, `m_c` the message where the ciphertext has it and zero
//! elsewhere, is the integer the reference normalizes, limb by limb.

use poulpy_bin_fhe::{
    blind_rotation::{BlindRotationKey, CGGI},
    oep::BlindRotationKeyEncryptSkImpl,
    reference::blind_rotation::{BlindRotationKeyEncryptSkReference, assert_blind_rotation_key_encrypt_sk},
};
use poulpy_core::{
    ComponentNoise, GetDistribution,
    gadget::gglwe_gadget_row_position,
    layouts::{
        GGSWInfos, GGSWLayout, GGSWToBackendMut, GLWEInfos, GLWESecretPreparedToBackendRef, LWEInfos, LWESecretToBackendRef,
    },
};
use poulpy_hal::{
    api::{ScratchArenaTakeVecZnx, ScratchArenaTakeVecZnxDft, VecZnxDftBytesOf},
    layouts::{Backend, DataView, Module, ScratchArena, Standard},
    prng::{PRNGId, refuse_prng},
    source::Source,
};

use crate::{
    NTT4x30Gpu,
    circuit_bootstrap::{Batch, run},
    hal_impl::{add_encryption_noise, column_mut, dft_column_mut, mat_blocks, scalar_column, svp_column},
    module::handle,
    ntt4x30::{DftColumn, DftTerm, combine, forward, inverse, scale},
    runtime::{GpuBuf, GpuRuntime, Label, Word, launch_words},
    znx::{
        Addend, Column, Columns, KERNEL_RADIX, Term, lincomb, normalize_columns, normalize_residues_columns,
        sample::{SEED_BYTES, StoredSeeds, fill_masks},
    },
};
use cubecl::prelude::*;

type BE<RT> = NTT4x30Gpu<RT>;

/// At the BDD benchmark dimensions on RX 7900 XTX, 32 saves 21% over 16.
/// A batch of 64 doubles scratch for another 8% (see the bin_fhe measurements in CHANGELOG.md).
const BATCH: usize = 32;

unsafe impl<RT: GpuRuntime> BlindRotationKeyEncryptSkImpl<CGGI> for BE<RT>
where
    Module<BE<RT>>: BlindRotationKeyEncryptSkReference<CGGI, BE<RT>>,
{
    fn blind_rotation_key_encrypt_sk_tmp_bytes<A>(module: &Module<Self>, infos: &A) -> usize
    where
        A: GGSWInfos,
    {
        // The reference refuses the layouts it does not take.
        let reference = module.blind_rotation_key_encrypt_sk_tmp_bytes_reference(infos);
        batch_of(module, &infos.ggsw_layout()).map_or(reference, |(_, bytes)| bytes)
    }

    fn blind_rotation_key_encrypt_sk<S0, S1>(
        module: &Module<Self>,
        res: &mut BlindRotationKey<Self::OwnedBuf, CGGI, i64>,
        sk_lwe: &S0,
        sk_glwe: &S1,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        S0: LWESecretToBackendRef<Self> + LWEInfos + GetDistribution,
        S1: GLWESecretPreparedToBackendRef<Self> + GLWEInfos,
    {
        if let Some(batch) = res.keys().first().and_then(|key| batch_of(module, &key.ggsw_layout())) {
            encrypt(module, res, batch, sk_lwe, sk_glwe, source_xe, source_xa, scratch)
        } else {
            module.blind_rotation_key_encrypt_sk_reference(res, sk_lwe, sk_glwe, source_xe, source_xa, scratch)
        }
    }
}

/// The GGSW ciphertexts of layout `key` that [`encrypt`] takes at once, and its scratch bytes: at most [`BATCH`], as many
/// as one buffer of the device holds the scratch of. `None` leaves the key to the reference: it has no row or no mask, its
/// radix is not one of the normalization kernel, or no buffer holds the scratch of one ciphertext.
fn batch_of<RT: GpuRuntime>(module: &Module<BE<RT>>, key: &GGSWLayout) -> Option<(usize, usize)> {
    if key.rank().as_usize() == 0 || key.dnum().as_usize() == 0 || !(1..=KERNEL_RADIX).contains(&key.base2k().as_usize()) {
        return None;
    }
    let largest = RT::client().properties().memory.max_page_size;
    (1..=BATCH).rev().find_map(|count| {
        tmp_bytes(module, key, count)
            .filter(|&bytes| bytes as u64 <= largest)
            .map(|bytes| (count, bytes))
    })
}

/// The GLWE ciphertexts of `count` GGSW ciphertexts of layout `key`.
fn ciphertexts(count: usize, key: &GGSWLayout) -> usize {
    count * key.dnum().as_usize() * (key.rank().as_usize() + 1)
}

/// Bytes of the seeds of `count` GGSW ciphertexts of layout `key`: one per column of each GLWE ciphertext.
fn seed_bytes(count: usize, key: &GGSWLayout) -> usize {
    ciphertexts(count, key) * (key.rank().as_usize() + 1) * SEED_BYTES
}

/// Scratch bytes of [`encrypt`] for `count` ciphertexts of layout `key` at once, or `None` past `usize::MAX`.
fn tmp_bytes<RT: GpuRuntime>(module: &Module<BE<RT>>, key: &GGSWLayout, count: usize) -> Option<usize> {
    let (rank, dnum, size) = (key.rank().as_usize(), key.dnum().as_usize(), key.size());
    let limb = BE::<RT>::vec_znx_bytes_of(module.n(), 1, 1);
    let dft_limb = module.vec_znx_dft_bytes_of(module.n(), 1, 1);
    let bytes = |factors: &[usize]| {
        factors
            .iter()
            .try_fold(1usize, |product, &factor| product.checked_mul(factor))?
            .checked_next_multiple_of(BE::<RT>::SCRATCH_ALIGN)
    };
    let cols = rank + 1;
    [
        bytes(&[count, dnum, cols, cols, SEED_BYTES]),
        bytes(&[count, dnum, size, limb]),
        bytes(&[count, limb]),
        bytes(&[count, dnum, cols, cols, size, limb]),
        bytes(&[count, dnum, cols, rank, size, limb]),
        bytes(&[count, dnum, cols, rank, size, dft_limb]),
    ]
    .into_iter()
    .try_fold(0usize, |sum, region| sum.checked_add(region?))
}

/// Writes the seeds of `count` GGSW ciphertexts of layout `key` to `bytes`, drawn as the reference draws them. Seed `i` of
/// a column is that of ciphertext `i` of the [`Batch`], the mask columns first and the noise last.
fn draw_seeds(bytes: &mut [u8], count: usize, key: &GGSWLayout, source_xe: &mut Source, source_xa: &mut Source) {
    let (dnum, cols) = (key.dnum().as_usize(), key.rank().as_usize() + 1);
    for (rank, row, col_in) in
        (0..count).flat_map(|rank| (0..dnum).flat_map(move |row| (0..cols).map(move |col_in| (rank, row, col_in))))
    {
        let ciphertext = (col_in * dnum + row) * count + rank;
        for col in 0..cols {
            let source = if col + 1 < cols { &mut *source_xa } else { &mut *source_xe };
            let at = (col * ciphertexts(count, key) + ciphertext) * SEED_BYTES;
            bytes[at..at + SEED_BYTES].copy_from_slice(source.new_private_seed().as_bytes());
        }
    }
}

/// `blind_rotation_key_encrypt_sk_reference` in batches of `batch`, the count and the scratch bytes of [`batch_of`].
#[allow(clippy::too_many_arguments)]
fn encrypt<RT: GpuRuntime, S0, S1>(
    module: &Module<BE<RT>>,
    res: &mut BlindRotationKey<GpuBuf<RT>, CGGI, i64>,
    (count, bytes): (usize, usize),
    sk_lwe: &S0,
    sk_glwe: &S1,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) where
    S0: LWESecretToBackendRef<BE<RT>> + LWEInfos + GetDistribution,
    S1: GLWESecretPreparedToBackendRef<BE<RT>> + GLWEInfos,
{
    let secret = sk_glwe.to_backend_ref();
    assert_blind_rotation_key_encrypt_sk(module.n(), res.keys(), sk_lwe, &secret);
    let key = res.keys()[0].ggsw_layout();
    assert!(
        scratch.available() >= bytes,
        "blind_rotation_key_encrypt_sk: insufficient scratch"
    );
    for id in [module.uniform_prng(source_xa), module.sampling_prngs().noise] {
        match id {
            PRNGId::ChaCha8 => {}
            id @ PRNGId::Poseidon2 => refuse_prng(id),
        }
    }
    let coefficients = sk_lwe.to_backend_ref();
    let coefficients = scalar_column(coefficients.data(), 0).expect("a key has a coefficient");
    let secret: Vec<DftColumn> = (0..key.rank().as_usize())
        .map(|col| svp_column(secret.data(), col).expect("a prepared secret holds storage"))
        .collect();
    let noise = ComponentNoise::from_secret_at(*sk_glwe.to_backend_ref().dist(), key.k(), key.rank().as_usize());
    scratch.with_wipe(bytes, |work| {
        for (batch, keys) in res.keys_mut().chunks_mut(count).enumerate() {
            let start = batch * count;
            // A coefficient of the LWE secret is a limb of degree one.
            let coefficients = Column {
                binding: coefficients.binding.clone(),
                base: coefficients.base + start as u32,
                stride: 1,
                n: 1,
                size: keys.len(),
                ..coefficients
            };
            let (mut stored, mut work) = work.borrow().take_region(seed_bytes(keys.len(), &key));
            stored.write_with(|bytes| draw_seeds(bytes, keys.len(), &key, source_xe, source_xa));
            let binding = stored.binding().expect("a key has a seed");
            let seeds = |first: usize, count: usize| StoredSeeds {
                binding: binding.clone(),
                first,
                count,
            };
            let encrypted = encrypt_batch(module, &key, &coefficients, &secret, seeds, &mut work);
            for (rank, res) in keys.iter_mut().enumerate() {
                {
                    let view = GGSWToBackendMut::<BE<RT>>::to_backend_mut(res);
                    // The launch writes the whole matrix: a new one skips its zero fill.
                    let storage = view.data().data();
                    storage.binding_overwritten(storage.len());
                    let blocks = mat_blocks(view.data()).expect("a key holds storage");
                    store::<RT>(&blocks, &encrypted, &key, rank);
                }
                GGSWToBackendMut::<BE<RT>>::set_noise(res, Some(noise.clone()));
            }
        }
    });
    res.set_distribution(*sk_lwe.dist());
}

/// The ciphertexts of `ggsw_encrypt_sk_reference` under each of `coefficients`, the limbs of a column of degree one:
/// ciphertext `(col_in * dnum + row) * count + i` of the batch is entry `(row, col_in)` of the `i`-th. The number of
/// launches does not depend on the number of coefficients.
fn encrypt_batch<RT: GpuRuntime>(
    module: &Module<BE<RT>>,
    key: &GGSWLayout,
    coefficients: &Column,
    secret: &[DftColumn],
    seeds: impl Fn(usize, usize) -> StoredSeeds,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) -> Batch {
    let (n, size, dnum, rank) = (module.n(), key.size(), key.dnum().as_usize(), secret.len());
    let (base2k, k) = (key.base2k().as_usize(), key.k().as_usize());
    let (layout, coefs) = (key.glwe_layout(), coefficients.size);
    let count = ciphertexts(coefs, key);
    // The limbs of one column of every ciphertext, and of the messages, those of the ciphertexts of one input column.
    let (column, message) = (count * size, coefs * dnum * size);
    let (messages, scratch) = scratch.borrow().take_vec_znx_scratch::<Standard>(n, 1, message);
    let (lifted, scratch) = scratch.take_vec_znx_scratch::<Standard>(n, 1, coefs);
    let (blocks, scratch) = scratch.take_vec_znx_scratch::<Standard>(n, 1, Batch::blocks(count, &layout));
    let (small, scratch) = scratch.take_vec_znx_scratch::<Standard>(n, 1, rank * column);
    let (dft, _) = scratch.take_vec_znx_dft_scratch::<Standard>(n, 1, rank * column);
    let [messages, lifted, blocks, small] =
        [&messages, &lifted, &blocks, &small].map(|vector| column_mut(vector, 0).expect("a batch has a limb"));
    let dft = dft_column_mut(&dft, 0).expect("a batch has a mask");
    let res = Batch::new(blocks, count, layout);
    let tables = handle(module).tables::<Standard>();

    lincomb::<RT>(&lifted, coefs, Term::zero(&lifted), Term::zero(&lifted));
    let constants = Column {
        binding: lifted.binding.clone(),
        n: 1,
        ..lifted
    };
    lincomb::<RT>(&constants, coefs, Term::plus(coefficients), Term::zero(coefficients));
    let polynomials = |blocks: &Column, first: usize, size: usize| Columns {
        first: run(blocks, first * size, size),
        count: coefs,
        step: size as u32 * blocks.stride,
    };
    for row in 0..dnum {
        let position = gglwe_gadget_row_position(k, row, key.k_digit().as_usize(), 0);
        normalize_columns::<RT>(
            &polynomials(&messages, row * coefs, size),
            base2k,
            k,
            1 - position as i64,
            &polynomials(&lifted, 0, 1),
            1,
        );
    }

    fill_masks::<RT>(
        &res.columns(count, rank * count),
        size,
        base2k,
        size * base2k - k,
        &seeds(0, rank * count),
    );
    let masks = res.masks();
    lincomb::<RT>(&small, masks.size, Term::minus(&masks), Term::zero(&masks));
    for col in 0..rank {
        let encrypted = run(&small, col * column + (col + 1) * message, message);
        lincomb::<RT>(&encrypted, message, Term::plus(&encrypted), Term::plus(&messages));
    }
    forward::<RT>(tables, &dft, &small, rank * column);
    let sum = dft.limbs(0, 1, column);
    for (col, secret) in secret.iter().enumerate() {
        let product = dft.limbs(col * column, 1, column);
        scale::<RT>(&product, secret, &product);
        if col > 0 {
            combine::<RT>(&sum, column, DftTerm::plus(&sum), DftTerm::plus(&product));
        }
    }
    inverse::<RT>(tables, &sum, &sum, column);

    // The masks are transformed: their storage takes what the bodies add to the products.
    let addend = run(&small, 0, column);
    lincomb::<RT>(&addend, column, Term::zero(&addend), Term::zero(&addend));
    let bodies = Columns {
        first: run(&addend, 0, size),
        count,
        step: size as u32 * addend.stride,
    };
    add_encryption_noise::<RT>(&bodies, base2k, k, &seeds(rank * count, count));
    let encrypted = run(&addend, 0, message);
    lincomb::<RT>(&encrypted, message, Term::plus(&encrypted), Term::plus(&messages));
    normalize_residues_columns::<RT>(
        tables,
        &res.columns(0, count),
        base2k,
        k,
        0,
        &sum.limbs(0, 1, size),
        (size * 4 * n) as u32,
        Some(&Addend::Every(bodies)),
        base2k,
        None,
    );
    res
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn store_kernel<W: Word>(
    res: &mut [W],
    a: &[W],
    n: u32,
    dnum: u32,
    cols: u32,
    size: u32,
    // Ciphertexts of one column of the batch, and those of one entry.
    count: u32,
    coefs: u32,
    rank: u32,
    res_base: u32,
    a_base: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < n * dnum * cols * cols * size {
        let block = pos / n;
        let col = block % cols;
        let limb = (block / cols) % size;
        let entry = block / (cols * size);
        let row = entry / cols;
        let ciphertext = ((entry - row * cols) * dnum + row) * coefs + rank;
        let from = (col * count + ciphertext) * size + limb;
        res[(res_base + pos) as usize] = a[(a_base + from * n + pos - block * n) as usize];
    }
}

/// Writes the GGSW ciphertext of coefficient `rank` of `batch`, of layout `key`, to the blocks `res` of its matrix.
fn store<RT: GpuRuntime>(res: &Column, batch: &Batch, key: &GGSWLayout, rank: usize) {
    let (dnum, cols, size) = (key.dnum().as_usize(), key.rank().as_usize() + 1, key.size());
    let count = batch.count();
    assert!(
        res.size == dnum * cols * cols * size && rank < count / (dnum * cols),
        "a key differs from its batch"
    );
    let from = batch.columns(0, count).first;
    assert!(from.n == res.n, "a key of another degree than its batch");
    let units = res.n * res.size;
    launch_words!(
        RT, W, Label::GgswStore, units * 16, store_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => W,
            from.binding => W,
        ];
        [
            res.n as u32,
            dnum as u32,
            cols as u32,
            size as u32,
            count as u32,
            (count / (dnum * cols)) as u32,
            rank as u32,
            res.base,
            from.base,
        ];
        []
    );
}
