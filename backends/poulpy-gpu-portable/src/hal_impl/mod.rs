//! Registration of the HAL traits. Kernels live in their own modules; these
//! files only turn layouts into kernel operands and pick the launches.

mod convolution;
mod operand;
mod sampling;
mod svp;
mod vec_znx;
mod vec_znx_big;
mod vec_znx_dft;
mod vmp;

// Without the core registration only the device tests reach the two core products.
#[cfg(feature = "enable-core")]
pub(crate) use convolution::right_plan;
#[cfg(any(test, feature = "enable-core"))]
#[cfg_attr(not(feature = "enable-core"), allow(unused_imports))]
pub(crate) use convolution::{cnv_pvec_self_prepare_left, glwe_mul_columns, glwe_mul_columns_sum, sum_columns};
#[cfg(any(feature = "enable-ckks", feature = "enable-gbfv"))]
pub(crate) use operand::assert_holds;
pub(crate) use operand::column_layout;
#[cfg(feature = "enable-core")]
pub(crate) use operand::column_mut;
#[cfg(any(test, feature = "enable-core"))]
#[cfg_attr(not(feature = "enable-core"), allow(unused_imports))]
pub(crate) use operand::column_ref;
#[cfg(feature = "enable-bin-fhe")]
pub(crate) use operand::{all_blocks, pmat};
#[cfg(feature = "enable-core")]
pub(crate) use operand::{all_dft_blocks, cnv_left_column, cnv_right_column, dft_column_mut};
#[cfg(feature = "enable-core")]
pub(crate) use operand::{automorphism_map, column_range, columns_mut, columns_ref, empty_like, permute_assign};
#[cfg(feature = "enable-bin-fhe")]
pub(crate) use operand::{mat_blocks, scalar_column, svp_column};
#[cfg(feature = "enable-bin-fhe")]
pub(crate) use sampling::add_encryption_noise;
#[cfg(feature = "enable-core")]
pub(crate) use vec_znx::{copy_columns, shift_up, zero_columns};
#[cfg(feature = "enable-bin-fhe")]
pub(crate) use vec_znx_dft::idft_columns;
#[cfg(feature = "enable-core")]
pub(crate) use vec_znx_dft::idft_normalize_dft_chained;
#[cfg(any(test, feature = "enable-core"))]
#[cfg_attr(not(feature = "enable-core"), allow(unused_imports))]
pub(crate) use vec_znx_dft::{idft_normalize_columns_after_inverse, idft_normalize_columns_after_tail, idft_tail};
#[cfg(feature = "enable-core")]
pub(crate) use vmp::product_runs_inverse_head;
#[cfg(any(test, feature = "enable-core"))]
#[cfg_attr(not(feature = "enable-core"), allow(unused_imports))]
pub(crate) use vmp::{gglwe_product_digits_strided, gglwe_product_fused, gglwe_products_fused};
#[cfg(any(test, feature = "enable-core"))]
#[cfg_attr(not(feature = "enable-core"), allow(unused_imports))]
pub(crate) use vmp::{gglwe_product_digits_strided_inverse, gglwe_products_digits_strided_inverse};
