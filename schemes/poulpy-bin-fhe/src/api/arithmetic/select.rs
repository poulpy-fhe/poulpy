use crate::{
    api::GLWECmux,
    encoding::UnsignedInteger,
    layouts::{FheUint, validation::check_word_select},
};
use poulpy_core::layouts::{GGSWInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, prepared::GGSWPreparedToBackendRef};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, ScratchArena},
};

/// Selects between packed words with one CMux. The prepared selector must encrypt a single bit
/// under the same key as the words. No packing key is needed.
///
/// # Panics
/// Both calls reject a module degree incompatible with the width, mismatched word layouts,
/// or a selector with the wrong degree, rank, radix or insufficient decomposition precision.
/// Execution rejects insufficient scratch before writing the result.
pub trait FheUintSelect<T: UnsignedInteger, BE: Backend<ZnxWord = i64>>:
    GLWEInfos + GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + Sized
{
    /// Writes the packed true branch for one and the false branch for zero.
    /// The result is canonical and carries no noise estimate. Inputs are unchanged.
    fn select(
        &mut self,
        module: &(impl GLWECmux<BE> + ModuleN),
        selector: &impl GGSWPreparedToBackendRef<BE>,
        if_true: &Self,
        if_false: &Self,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        let selector = selector.to_backend_ref();
        check_word_select::<T>(module.n(), self, &selector, if_true, if_false);
        module.glwe_cmux(self, if_true, if_false, &selector, scratch);
    }

    /// Scratch for [selection](Self::select) with both packed branch layouts in operand order.
    fn select_tmp_bytes(
        &self,
        module: &(impl GLWECmux<BE> + ModuleN),
        res: &impl GLWEInfos,
        selector: &impl GGSWInfos,
        if_true: &impl GLWEInfos,
        if_false: &impl GLWEInfos,
    ) -> usize {
        check_word_select::<T>(module.n(), res, selector, if_true, if_false);
        module.glwe_cmux_tmp_bytes(res, if_true, selector)
    }
}

impl<T: UnsignedInteger, BE: Backend<ZnxWord = i64>> FheUintSelect<T, BE> for FheUint<BE::OwnedBuf, T, i64> {}
