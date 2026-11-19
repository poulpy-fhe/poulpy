use anyhow::Result;
use dashu_int::UBig;
use poulpy_core::layouts::{GLWEBackendMut, GLWEBackendRef, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::{
    layouts::{GBFVGrid, GBFVInfos, SetGBFVInfos},
    oep::derived::grid::{gbfv_round_to_grid_derived, gbfv_round_to_grid_tmp_bytes_derived},
};

/// Backend extension point of the rounding of a ciphertext to the grid `(1 / M) Z`: the plan of
/// a modulus `M`, its scratch query and the rounding hook, and the API operation derived from
/// them.
///
/// The hook reads and writes the digits of backend-resident ciphertexts; only
/// [`Self::gbfv_grid_plan_create`] takes a host value, so a device implementation can run the
/// rounding on device memory. It has no reference body: its contract block defines the result,
/// which every backend reaches bit for bit on `res`.
///
/// # Safety
/// Implementations reach the result of the contract block, report in
/// [`Self::gbfv_round_to_grid_with_plan_tmp_bytes`] a bound that covers their carve, and write
/// nothing outside `res` and `scratch`. The memory, layout, synchrony and aliasing rules of
/// `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GBFVGridImpl: Backend<ZnxWord = i64> {
    /// Opaque backend-specific plan of one modulus `M`.
    type GridPlan: Send + Sync + 'static;

    /// Builds the plan of the modulus `m`, at least 2. Host values are fine here: this is
    /// setup.
    fn gbfv_grid_plan_create(module: &Module<Self>, m: &UBig) -> Self::GridPlan;

    /// Hook without an API twin. The arena bytes [`Self::gbfv_round_to_grid_with_plan`]
    /// carves at degree `n`.
    fn gbfv_round_to_grid_with_plan_tmp_bytes(module: &Module<Self>, n: usize, plan: &Self::GridPlan) -> usize;

    /// Hook without an API twin, on operands [`Self::gbfv_round_to_grid`] validated.
    ///
    /// ```text
    /// op         gbfv_round_to_grid_with_plan(plan, res, a, scratch)
    /// class      basis
    /// mutation   out-of-place
    /// definition for every column and coefficient, with X the coefficient of a read as the
    ///            signed integer sum_l a[l] 2^(b_a (s_a - 1 - l)), b_a the base2k and s_a the
    ///            limbs of a, so that it stands for X / 2^W, W = b_a s_a, on the torus:
    ///            y = round(M X / 2^W), reduced into [-M/2, M/2), and Y = round(y 2^k / M), k
    ///            the precision of res; res holds Y 2^(W_r - k) modulo 2^W_r, W_r = b_r s_r,
    ///            b_r the base2k and s_r the limbs of res; round(z) = floor(z + 1/2)
    /// domain     M the modulus of plan; res and a of the same degree and column count;
    ///            k <= W_r
    /// ensures    every digit of res lies in [-2^(b_r - 1), 2^(b_r - 1)); a is unchanged
    /// test       test_gbfv_round_to_grid
    /// ```
    fn gbfv_round_to_grid_with_plan(
        module: &Module<Self>,
        plan: &Self::GridPlan,
        res: &mut GLWEBackendMut<'_, Self>,
        a: &GLWEBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// Default body: `gbfv_round_to_grid_tmp_bytes_derived`, the query
    /// [`Self::gbfv_round_to_grid_with_plan_tmp_bytes`] under the plan of `grid`.
    fn gbfv_round_to_grid_tmp_bytes(module: &Module<Self>, n: usize, grid: &GBFVGrid<Self>) -> usize {
        gbfv_round_to_grid_tmp_bytes_derived(module, n, grid)
    }

    /// Default body: `gbfv_round_to_grid_derived`, the checks of the operands, then
    /// [`Self::gbfv_round_to_grid_with_plan`] under the plan of `grid`, then the metadata of
    /// `dst`.
    fn gbfv_round_to_grid<D, A>(
        module: &Module<Self>,
        grid: &GBFVGrid<Self>,
        dst: &mut D,
        a: &A,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos,
    {
        gbfv_round_to_grid_derived(module, grid, dst, a, scratch)
    }
}
