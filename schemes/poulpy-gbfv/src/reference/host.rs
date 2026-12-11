//! Host staging of the integer plaintexts a host adapter uploads, in one transfer.
//!
//! The adapter stages each plaintext on the host, in balanced digits, at the offset its carve
//! takes in the arena, uploads them all with one call of the backend's transfer hook, then carves
//! them from the arena in the staging order, each carve reading its staged plaintext.

use dashu_int::IBig;
use poulpy_core::layouts::{GLWEPlaintextLayout, LWEInfos};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{Backend, ScratchArena, VecZnx},
};

use crate::layouts::coeffs::write_coeffs_host;

/// The bytes of the consecutive arena carves of plaintexts of `layouts`, each rounded to the
/// scratch alignment, or `None` past `usize`.
pub(crate) fn staged_bytes<BE: Backend>(layouts: impl IntoIterator<Item = GLWEPlaintextLayout>) -> Option<usize> {
    layouts.into_iter().try_fold(0usize, |bytes, layout| {
        bytes.checked_add(BE::scratch_aligned(BE::vec_znx_bytes_of(
            layout.n().as_usize(),
            1,
            layout.size(),
        )))
    })
}

/// Plaintexts staged on the host in the order the adapter carves them, at the offsets of those
/// carves from an aligned arena front.
pub(crate) struct HostPlaintexts {
    stage: AlignedBuf,
    len: usize,
}

impl HostPlaintexts {
    /// A zeroed stage of `bytes`, the [`staged_bytes`] of the plaintexts it is to hold.
    pub(crate) fn new(bytes: usize) -> Self {
        Self {
            stage: alloc_aligned::<u8>(bytes),
            len: 0,
        }
    }

    /// Stages `values` as column 0 of the next plaintext, of the layout `layout`, in balanced
    /// digits, each value modulo `2^(base2k * size)` and the coefficients past `values` zero.
    pub(crate) fn push<BE: Backend<ZnxWord = i64>>(&mut self, layout: &GLWEPlaintextLayout, values: &[IBig]) {
        let (n, size): (usize, usize) = (layout.n().as_usize(), layout.size());
        debug_assert!(values.len() <= n, "more values than coefficients");
        let offset: usize = BE::scratch_aligned(self.len);
        let bytes: usize = BE::vec_znx_bytes_of(n, 1, size);
        debug_assert_eq!(
            bytes,
            VecZnx::<&[u8], i64>::bytes_of(n, 1, size),
            "a host plaintext and its carve differ"
        );
        write_coeffs_host(
            &mut VecZnx::from_data(&mut self.stage[offset..offset + bytes], n, 1, size),
            layout.base2k().as_usize(),
            values,
        );
        self.len = offset + bytes;
    }

    /// Copies the staged plaintexts to the front of `scratch` in one transfer, where carving
    /// plaintexts of their layouts in the staging order reads them.
    pub(crate) fn upload<BE: Backend>(&self, scratch: &mut ScratchArena<'_, BE>) {
        if self.len == 0 {
            return;
        }
        let (mut region, _) = scratch.borrow().take_region(self.len);
        BE::copy_host_to_view(&mut region, &self.stage[..self.len]);
    }
}
