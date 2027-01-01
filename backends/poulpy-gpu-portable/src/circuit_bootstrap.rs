//! The steps of a circuit bootstrapping after its blind rotation, for a batch of ciphertexts in the same launches: the
//! traces of the rows of each output, and the expansion of the rows to its other columns.

use poulpy_bin_fhe::blind_rotation::CGGI;
use poulpy_bin_fhe::circuit_bootstrapping::{CircuitBootstrappingKeyInfos, CircuitBootstrappingKeyPrepared};
use poulpy_core::{
    GLWETrace,
    gadget::gglwe_product_output_size,
    layouts::{
        GGLWEInfos, GGLWELayout, GGSWInfos, GGSWLayout, GLWEInfos, GLWELayout, GetAutomorphismKey, LWEInfos, assert_key_covers,
        assert_no_row_offset,
        prepared::{GGLWEPreparedBackendRef, GGLWEPreparedToBackendRef},
    },
};
use poulpy_hal::{
    api::{ScratchArenaTakeVecZnx, ScratchArenaTakeVecZnxDft, VecZnxDftBytesOf},
    layouts::{Backend, Module, ScratchArena, Standard},
};

use crate::{
    NTT4x30Gpu,
    hal_impl::{column_mut, dft_column_mut, pmat},
    module::handle,
    ntt4x30::{DftColumn, RingTables, batch_product, forward, inverse},
    runtime::{GpuBuf, GpuRuntime},
    znx::{Addend, Column, Columns, KERNEL_RADIX, Map, normalize_columns, normalize_residues_columns, permute},
};

type BE<RT> = NTT4x30Gpu<RT>;
type Key<RT> = CircuitBootstrappingKeyPrepared<GpuBuf<RT>, CGGI, BE<RT>>;

/// The `count` limbs of `blocks` from limb `first`.
pub(crate) fn run(blocks: &Column, first: usize, count: usize) -> Column {
    assert!(first + count <= blocks.size, "limb selection out of range");
    Column {
        binding: blocks.binding.clone(),
        base: blocks.base + first as u32 * blocks.stride,
        size: count,
        ..*blocks
    }
}

/// A batch of ciphertexts of one layout: limb `j` of column `col` of ciphertext `i` is limb
/// `(col * count + i) * layout.size() + j` of `blocks`. The mask columns of a batch are thus one run of limbs, which one
/// transform takes whole.
pub(crate) struct Batch {
    blocks: Column,
    count: usize,
    layout: GLWELayout,
}

impl Batch {
    /// The limbs of the blocks of `count` ciphertexts.
    pub(crate) fn blocks(count: usize, layout: &GLWELayout) -> usize {
        count * (layout.rank().as_usize() + 1) * layout.size()
    }

    pub(crate) fn count(&self) -> usize {
        self.count
    }

    pub(crate) fn new(blocks: Column, count: usize, layout: GLWELayout) -> Self {
        assert!(blocks.size == Self::blocks(count, &layout) && blocks.stride as usize == blocks.n);
        Self { blocks, count, layout }
    }

    /// `count` columns from column `first`, those of the ciphertexts side by side.
    pub(crate) fn columns(&self, first: usize, count: usize) -> Columns {
        let size = self.layout.size();
        assert!((first + count) * size <= self.blocks.size, "column selection out of range");
        Columns {
            first: run(&self.blocks, first * size, size),
            count,
            step: size as u32 * self.blocks.stride,
        }
    }

    /// Every column of every ciphertext.
    fn all(&self) -> Columns {
        self.columns(0, self.count * (self.layout.rank().as_usize() + 1))
    }

    /// The mask columns of every ciphertext.
    pub(crate) fn masks(&self) -> Column {
        let bodies = self.count * self.layout.size();
        run(&self.blocks, bodies, self.blocks.size - bodies)
    }

    /// `self`, normalized from `a` scaled by `2^offset`.
    fn normalize<RT: GpuRuntime>(&self, a: &Batch, offset: i64) {
        let [to, from] = [self, a].map(|batch| batch.layout.base2k().as_usize());
        normalize_columns::<RT>(&self.all(), to, self.layout.k().as_usize(), offset, &a.all(), from);
    }
}

/// Whether the steps take the keys and the outputs of `cbt` for `res`: digits of one limb, and radices of the
/// normalization kernel.
pub(crate) fn batched<B: CircuitBootstrappingKeyInfos, R: GGSWInfos>(cbt: &B, res: &R) -> bool {
    let (atk, tsk) = (cbt.atk_infos(), cbt.tsk_infos());
    atk.k_digit().as_usize() == atk.base2k().as_usize()
        && tsk.k_digit().as_usize() == tsk.base2k().as_usize()
        && [atk.base2k(), tsk.base2k(), res.base2k()]
            .iter()
            .all(|base2k| (1..=KERNEL_RADIX).contains(&base2k.as_usize()))
}

/// The layout the traces of a bootstrapping run at, from that of its rotations: the radix of the automorphism keys, and
/// the precision they decompose exactly.
pub(crate) fn traced_layout<B: CircuitBootstrappingKeyInfos>(rotated: &GLWELayout, cbt: &B) -> GLWELayout {
    let atk = cbt.atk_infos().gglwe_layout();
    GLWELayout {
        base2k: atk.base2k,
        k: rotated.k().min(atk.max_input_k()),
        ..*rotated
    }
}

/// The layout of one key of the row expansion.
fn expansion_layout<B: CircuitBootstrappingKeyInfos>(cbt: &B) -> GGLWELayout {
    let tsk = cbt.tsk_infos();
    GGLWELayout {
        rank_in: tsk.rank_out(),
        ..tsk.gglwe_layout()
    }
}

fn vector_bytes<RT: GpuRuntime>(module: &Module<BE<RT>>, limbs: usize) -> usize {
    BE::<RT>::scratch_aligned(BE::<RT>::vec_znx_bytes_of(module.n(), 1, limbs))
}

/// Scratch bytes of the operands and results of [`key_switch`] for `count` ciphertexts.
fn key_switch_tmp_bytes<RT: GpuRuntime>(module: &Module<BE<RT>>, count: usize, source: &GLWELayout, output: usize) -> usize {
    let rank = source.rank().as_usize();
    let dft = |limbs| BE::<RT>::scratch_aligned(module.vec_znx_dft_bytes_of(module.n(), 1, limbs));
    dft(count * rank * source.size()) + dft(count * (rank + 1) * output)
}

/// The key switches of the masks of `source` by `key`, over `output` limbs, bodies not added: the inverse transforms are
/// in `sum`, ordered as the blocks of a [`Batch`]. The three launches serve every ciphertext, or five where a transform
/// takes two.
fn key_switch<RT: GpuRuntime>(
    tables: RingTables<'_, RT>,
    sum: &DftColumn,
    operand: &DftColumn,
    source: &Batch,
    key: &GGLWEPreparedBackendRef<'_, BE<RT>>,
) {
    assert!(key.stride() == 1, "a batch is switched by keys as stored");
    let masks = source.masks();
    forward::<RT>(tables, operand, &masks, masks.size);
    let key = pmat(key.data()).expect("a prepared key holds storage");
    batch_product::<RT>(sum, operand, &key, source.count);
    inverse::<RT>(tables, sum, sum, sum.size);
}

/// Scratch bytes of [`trace_rows`] for `count` ciphertexts of layout `rows`.
pub(crate) fn trace_rows_tmp_bytes<RT: GpuRuntime, B: CircuitBootstrappingKeyInfos>(
    module: &Module<BE<RT>>,
    count: usize,
    rows: &GLWELayout,
    cbt: &B,
) -> usize {
    let output = gglwe_product_output_size(rows, rows, &cbt.atk_infos());
    vector_bytes(module, Batch::blocks(count, rows)) + key_switch_tmp_bytes(module, count, rows, output)
}

/// `glwe_trace_assign` of every ciphertext of `rows` over every level, normalized: each level takes one launch to halve
/// the ciphertexts, those of [`key_switch`], and one to normalize `sigma(switched) + halved`.
pub(crate) fn trace_rows<RT: GpuRuntime>(
    module: &Module<BE<RT>>,
    rows: &Batch,
    cbt: &Key<RT>,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) where
    Module<BE<RT>>: GLWETrace<BE<RT>>,
{
    let (n, count, layout) = (module.n(), rows.count, &rows.layout);
    let (base2k, k) = (layout.base2k().as_usize(), layout.k().as_usize());
    let (rank, output) = (
        layout.rank().as_usize(),
        gglwe_product_output_size(layout, layout, &cbt.atk_infos()),
    );
    let (halved, scratch) = scratch
        .borrow()
        .take_vec_znx_scratch::<Standard>(n, 1, Batch::blocks(count, layout));
    let (operand, scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n, 1, count * rank * layout.size());
    let (sum, _) = scratch.take_vec_znx_dft_scratch::<Standard>(n, 1, count * (rank + 1) * output);
    let halved = Batch::new(column_mut(&halved, 0).expect("the batch has a limb"), count, *layout);
    let operand = dft_column_mut(&operand, 0).expect("the batch has a mask");
    let sum = dft_column_mut(&sum, 0).expect("a product has a limb");
    let tables = handle(module).tables::<Standard>();
    for p in module.glwe_trace_galois_elements(layout.n(), 0..n.ilog2() as usize, false) {
        let key = &cbt
            .automorphism_keys()
            .get_automorphism_key(p, layout.k())
            .unwrap_or_else(|e| panic!("trace rotation {p}: {e}"));
        let key = key.to_backend_ref();
        assert_no_row_offset("glwe_trace", &key);
        halved.normalize::<RT>(rows, -1);
        key_switch(tables, &sum, &operand, &halved, &key);
        normalize_residues_columns::<RT>(
            tables,
            &rows.all(),
            base2k,
            k,
            0,
            &sum.limbs(0, 1, output),
            (output * 4 * n) as u32,
            Some(&Addend::Mapped {
                a: Some(halved.all()),
                bodies: count,
                p,
            }),
            base2k,
            None,
        );
    }
}

/// The matrices of `bits` outputs side by side, in the order of their prepared form.
struct Matrices {
    blocks: Column,
    bits: usize,
    layout: GGSWLayout,
}

impl Matrices {
    /// The limbs of the blocks of one output.
    fn blocks(layout: &GGSWLayout) -> usize {
        let cols = layout.rank().as_usize() + 1;
        layout.dnum().as_usize() * cols * cols * layout.size()
    }

    /// Column `col` of the entry `(row, col_in)` of every matrix.
    fn columns(&self, row: usize, col_in: usize, col: usize) -> Columns {
        let (cols, size) = (self.layout.rank().as_usize() + 1, self.layout.size());
        let first = (row * cols + col_in) * size * cols + col;
        let (one, stride) = (run(&self.blocks, first, 1), self.blocks.stride);
        assert!(
            first + (size - 1) * cols < Self::blocks(&self.layout),
            "entry selection out of range"
        );
        Columns {
            first: Column {
                stride: cols as u32 * stride,
                size,
                ..one
            },
            count: self.bits,
            step: Self::blocks(&self.layout) as u32 * stride,
        }
    }
}

/// Scratch bytes of [`expand_rows`] for `bits` outputs of layout `res`.
pub(crate) fn expand_rows_tmp_bytes<RT: GpuRuntime, B: CircuitBootstrappingKeyInfos>(
    module: &Module<BE<RT>>,
    bits: usize,
    res: &GGSWLayout,
    cbt: &B,
) -> usize {
    let (rows, tsk) = (bits * res.dnum().as_usize(), expansion_layout(cbt));
    let at_key_radix = GLWELayout {
        base2k: tsk.base2k(),
        ..res.glwe_layout()
    };
    let output = gglwe_product_output_size(res, res, &tsk);
    let converted = if tsk.base2k() == res.base2k() {
        0
    } else {
        Batch::blocks(rows, &at_key_radix)
    };
    vector_bytes(module, bits * Matrices::blocks(res))
        + vector_bytes(module, Batch::blocks(rows, &res.glwe_layout()))
        + vector_bytes(module, converted)
        + key_switch_tmp_bytes(module, rows, &at_key_radix, output)
}

/// The prepared outputs of layout `res` of the traced `rows`: those of row `r` of every output are the ciphertexts from
/// `r * res.len()`. As `ggsw_expand_rows_assign_reference` then `ggsw_prepare_reference` on each: a column of the
/// matrices takes one launch per row and output column, and the key switches those of [`key_switch`] per input column.
pub(crate) fn expand_rows<RT: GpuRuntime>(
    module: &Module<BE<RT>>,
    res: &[DftColumn],
    res_layout: &GGSWLayout,
    rows: &Batch,
    cbt: &Key<RT>,
    scratch: &mut ScratchArena<'_, BE<RT>>,
) {
    let (n, bits, dnum) = (module.n(), res.len(), res_layout.dnum().as_usize());
    let (rank, tsk) = (res_layout.rank().as_usize(), cbt.tensor_key());
    assert!(rows.count == bits * dnum, "a row of an output is one ciphertext");
    let layout = res_layout.glwe_layout();
    let (base2k, k) = (layout.base2k().as_usize(), layout.k().as_usize());
    let at_key_radix = GLWELayout {
        base2k: tsk.base2k(),
        ..layout
    };
    let output = gglwe_product_output_size(res_layout, res_layout, &expansion_layout(cbt));
    let (matrices, scratch) = scratch
        .borrow()
        .take_vec_znx_scratch::<Standard>(n, 1, bits * Matrices::blocks(res_layout));
    let (entries, scratch) = scratch.take_vec_znx_scratch::<Standard>(n, 1, Batch::blocks(rows.count, &layout));
    // Only a change of radix rebuilds the limbs.
    let limbs = if at_key_radix.base2k() == layout.base2k() {
        0
    } else {
        Batch::blocks(rows.count, &at_key_radix)
    };
    let (converted, scratch) = scratch.take_vec_znx_scratch::<Standard>(n, 1, limbs);
    let (operand, scratch) = scratch.take_vec_znx_dft_scratch::<Standard>(n, 1, rows.count * rank * at_key_radix.size());
    let (sum, _) = scratch.take_vec_znx_dft_scratch::<Standard>(n, 1, rows.count * (rank + 1) * output);
    let blocks = |column: Option<Column>| column.expect("the batch has a limb");
    let matrices = Matrices {
        blocks: blocks(column_mut(&matrices, 0)),
        bits,
        layout: *res_layout,
    };
    let entries = Batch::new(blocks(column_mut(&entries, 0)), rows.count, layout);
    let converted = column_mut(&converted, 0).map(|blocks| Batch::new(blocks, rows.count, at_key_radix));
    let operand = dft_column_mut(&operand, 0).expect("the batch has a mask");
    let sum = dft_column_mut(&sum, 0).expect("a product has a limb");
    let tables = handle(module).tables::<Standard>();

    entries.normalize::<RT>(rows, 0);
    let source = converted.as_ref().unwrap_or(&entries);
    if let Some(converted) = &converted {
        converted.normalize::<RT>(&entries, 0);
    }
    for (row, col) in (0..dnum).flat_map(|row| (0..=rank).map(move |col| (row, col))) {
        let entry = entries.columns(col * rows.count + row * bits, bits);
        normalize_columns::<RT>(&matrices.columns(row, 0, col), base2k, k, 0, &entry, base2k);
    }
    for col_in in 1..=rank {
        let key = tsk.at(col_in - 1).to_backend_ref();
        assert_no_row_offset("ggsw_expand_rows_assign", &key);
        assert_key_covers("ggsw_expand_rows_assign", res_layout.k(), &key);
        key_switch(tables, &sum, &operand, source, &key);
        for (row, col) in (0..dnum).flat_map(|row| (0..=rank).map(move |col| (row, col))) {
            let first = col * rows.count + row * bits;
            // The body joins the column its key multiplies.
            let body = (col == col_in).then(|| Addend::Every(source.columns(row * bits, bits)));
            normalize_residues_columns::<RT>(
                tables,
                &matrices.columns(row, col_in, col),
                base2k,
                k,
                0,
                &sum.limbs(first * output, 1, output),
                (output * 4 * n) as u32,
                body.as_ref(),
                at_key_radix.base2k().as_usize(),
                None,
            );
        }
    }
    let size = Matrices::blocks(res_layout);
    for (bit, res) in res.iter().enumerate() {
        assert!(res.size == size, "a prepared output differs from its matrix");
        forward::<RT>(tables, res, &run(&matrices.blocks, bit * size, size), size);
    }
}

/// The batch `rows` of a preparation, in `blocks`, from the outputs `acc` of its `bits` rotations, columns side by side
/// at the layout `rotated`: row `r` is the output times `X^(-gap * r)`.
pub(crate) fn rotated_rows<RT: GpuRuntime>(
    blocks: Column,
    layout: GLWELayout,
    bits: usize,
    dnum: usize,
    gap: usize,
    acc: &Columns,
    rotated: &GLWELayout,
) -> Batch {
    let rows = Batch::new(blocks, bits * dnum, layout);
    let cols = layout.rank().as_usize() + 1;
    assert!(acc.count == bits * cols, "one output per rotation");
    let [to, from] = [&layout, rotated].map(|layout| layout.base2k().as_usize());
    for col in 0..cols {
        let source = Columns {
            first: Column {
                binding: acc.first.binding.clone(),
                base: acc.first.base + col as u32 * acc.step,
                ..acc.first
            },
            count: bits,
            step: cols as u32 * acc.step,
        };
        let first = col * rows.count;
        normalize_columns::<RT>(&rows.columns(first, bits), to, layout.k().as_usize(), 0, &source, from);
        let limbs = |row: usize| run(&rows.blocks, (first + row * bits) * layout.size(), bits * layout.size());
        for row in 1..dnum {
            permute::<RT>(
                &limbs(row),
                &limbs(0),
                Map::Rotation {
                    p: -((gap * row) as i64),
                },
            );
        }
    }
    rows
}
