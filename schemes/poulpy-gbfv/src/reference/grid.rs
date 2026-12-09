//! Reference GBFV rounding to the grid `(1 / M) Z`, composed of two core products by constants.
//!
//! A coefficient `x` becomes `rnd(y 2^k / M) / 2^k`, `y = rnd(M x)`, `k` the precision of the
//! destination. The core `glwe_mul_plain` of the ciphertext by `M` at the offset 0, normalized
//! at the width `w_M` of `M`, holds `y / 2^w_M`: the ciphertext is read canonical, so
//! `|y| <= M / 2 + 1 < 2^(w_M - 1)` does not wrap. The core `glwe_mul_plain` of that by
//! `C = round(2^K / M)` at the offset `w_C + w_M - K` is `y C / 2^K`, rounded at `k`: as
//! `k <= K - 2 bits(M) - 2`, it lies within `1 / (2M)` of `y 2^k / M`, which for an odd `M` is at
//! least that far from a tie, so both round alike; for `M` a power of two `C` is exact. `y` is
//! the rounding of the centred representative of `x`, and any other representative changes it by
//! a multiple of `M`, which `y / M` loses modulo 1, but for the side a tie of `M x` takes.

use anyhow::Result;
use poulpy_core::{
    GLWEMulPlain, ScratchArenaTakeGLWE,
    api::GLWEBytesOf,
    layouts::{GLWEInfos, GLWELayout},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, ScratchArena},
};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVGrid,
    validation::{check_grid_operands, check_scratch},
};

/// Reference bodies of [`GBFVGridImpl`](crate::oep::GBFVGridImpl), which
/// [`impl_gbfv_grid_reference_full!`](crate::impl_gbfv_grid_reference_full) forwards to; an
/// override reproduces them bit for bit.
pub trait GBFVGridReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_round_to_grid_reference`] for a destination of the layout of
    /// `res_infos` and a ciphertext of the layout of `a_infos`: the switched ciphertext beside the
    /// larger of the two core products.
    fn gbfv_round_to_grid_tmp_bytes_reference<R, A>(&self, res_infos: &R, a_infos: &A, grid: &GBFVGrid<BE>) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        Self: GLWEMulPlain<BE> + GLWEBytesOf<BE>,
    {
        let switched: GLWELayout = grid.switched_layout(a_infos);
        let products: usize = self
            .glwe_mul_plain_tmp_bytes(&switched, a_infos, grid.switch())
            .max(self.glwe_mul_plain_tmp_bytes(res_infos, &switched, grid.scale()));
        BE::scratch_aligned(self.glwe_bytes_of_from_infos(&switched))
            .checked_add(products)
            .expect("gbfv grid: scratch size overflows usize")
    }

    /// Writes `a` rounded to the grid of `grid` into `res`: the core `glwe_mul_plain` of `a` by
    /// `M` at the offset 0 into a ciphertext carved at the width of `M`, then the core
    /// `glwe_mul_plain` of it by `round(2^K / M)` into `res`, as the module documentation
    /// derives. `res` records the grid's modulus and no noise estimate. Refuses, before writing,
    /// the operands [`GBFVGridOps::gbfv_round_to_grid`](crate::api::GBFVGridOps::gbfv_round_to_grid)
    /// documents.
    fn gbfv_round_to_grid_reference<D, A>(
        &self,
        res: &mut D,
        a: &A,
        grid: &GBFVGrid<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        Self: ModuleN + GLWEMulPlain<BE> + GLWEBytesOf<BE>,
    {
        const OP: &str = "gbfv_round_to_grid";
        check_grid_operands(OP, self.n(), &*res, a, grid)?;
        check_scratch(
            OP,
            self.gbfv_round_to_grid_tmp_bytes_reference(&*res, a, grid),
            scratch.available(),
        )?;
        let (mut switched, mut rest) = scratch.borrow().take_glwe_scratch(&grid.switched_layout(a));
        self.glwe_mul_plain(0, &mut switched, a, grid.switch(), &mut rest.borrow());
        self.glwe_mul_plain(grid.scale_offset(), res, &switched, grid.scale(), &mut rest);
        res.set_noise(None);
        res.set_ptxt_mod_id(grid.modulus().id());
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVGridReference<BE> for Module<BE> {}
