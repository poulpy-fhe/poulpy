//! Backend-generic CKKS test suite.
//!
//! All test functions are generic over `BE: super::helpers::TestContextBackend` and take
//! `(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)`.
//! Downstream backend crates instantiate these independent mathematical tests
//! through [`ckks_backend_test_suite!`] and the frozen encoding and setup
//! fixtures through [`ckks_determinism_test_suite!`] and
//! [`conjugate_invariant_determinism_test_suite!`]. The [`parity`] suite
//! compares a caller-selected pair through production operation dispatch.

use crate::{Scale, ckks_log_delta};
use poulpy_core::layouts::{
    Base2K, Degree, Dnum, GGLWELayout, GLWEAutomorphismKeyLayout, GLWELayout, GLWESwitchingKeyLayout, GLWETensorKeyLayout, Rank,
    TorusPrecision, k_digit_of,
};

use crate::SlotsKind;
use crate::{CKKSLayout, GLWEPlaintextMeta, SlotLayout};

/// Shared CKKS parameter set for test instantiation.
#[derive(Clone, Copy)]
pub struct CKKSTestParams {
    pub n: usize,
    pub base2k: usize,
    pub k: usize,
    /// Plaintext precision metadata (`log_delta`, `slots`). The effective
    /// torus width is `log_delta + prec_log_budget`; see [`Self::prec`].
    pub prec_meta: GLWEPlaintextMeta,
    /// Plaintext budget bits, i.e. `prec.k - prec_meta.log_delta`.
    pub prec_log_budget: usize,
    pub hw: usize,
    pub dsize: usize,
    /// GLWE rank of ciphertexts and keys (`1` for all standard parameter sets).
    pub rank: usize,
}

impl CKKSTestParams {
    /// Derives the full plaintext [`CKKSLayout`] from `prec_meta`/`prec_log_budget`,
    /// reusing the param set's `n`, `base2k`, and `rank`. This is the single source of
    /// truth for the test plaintext precision; storing it would duplicate `n`,
    /// `base2k`, and the `log_delta + log_budget` sum.
    pub fn prec(&self) -> CKKSLayout {
        CKKSLayout {
            glwe_layout: GLWELayout {
                n: Degree(self.n as u32),
                base2k: Base2K(self.base2k as u32),
                k: TorusPrecision((ckks_log_delta(&self.prec_meta) + self.prec_log_budget) as u32),
                rank: Rank(self.rank as u32),
            },
            meta: self.prec_meta,
        }
    }

    /// `log2(n)`: the ring dimension in bits.
    pub fn log_n(&self) -> usize {
        self.n.ilog2() as usize
    }

    pub fn glwe_layout(&self) -> GLWELayout {
        GLWELayout {
            n: self.n.into(),
            base2k: self.base2k.into(),
            k: self.k.into(),
            rank: Rank(self.rank as u32),
        }
    }

    /// Gadget shape of a key covering an input of `k_in` bits: the digit count
    /// from [`GGLWELayout::dnum_for_input`] and the guard `dsize * base2k + log_n`.
    fn key_shape(&self, k_in: usize) -> (Dnum, TorusPrecision) {
        let dnum = GGLWELayout::dnum_for_input(TorusPrecision(k_in as u32), k_digit_of(self.base2k, self.dsize));
        (dnum, TorusPrecision((self.dsize * self.base2k + self.log_n()) as u32))
    }

    pub fn tsk_layout(&self) -> GLWETensorKeyLayout {
        let (dnum, k_aux) = self.key_shape(self.k);
        GLWETensorKeyLayout {
            n: self.n.into(),
            base2k: self.base2k.into(),
            dnum,
            k_aux,
            rank: Rank(self.rank as u32),
            k_digit: k_digit_of(self.base2k, self.dsize),
        }
    }

    pub fn atk_layout(&self) -> GLWEAutomorphismKeyLayout {
        let (dnum, k_aux) = self.key_shape(self.k);
        GLWEAutomorphismKeyLayout {
            n: self.n.into(),
            base2k: self.base2k.into(),
            dnum,
            k_aux,
            rank: Rank(self.rank as u32),
            k_digit: k_digit_of(self.base2k, self.dsize),
        }
    }

    /// Layout of a GLWE key-switching key at the selected rank whose input ciphertext has
    /// modulus `k_in` bits (e.g. the encapsulation `denseToSparse` /
    /// `sparseToDense` keys, sized at the input level and at `k_boot`).
    pub fn ksk_layout(&self, k_in: usize) -> GLWESwitchingKeyLayout {
        let (dnum, k_aux) = self.key_shape(k_in);
        GLWESwitchingKeyLayout {
            n: self.n.into(),
            base2k: self.base2k.into(),
            dnum,
            k_aux,
            rank_in: Rank(self.rank as u32),
            rank_out: Rank(self.rank as u32),
            k_digit: k_digit_of(self.base2k, self.dsize),
            k_offset: TorusPrecision(0),
        }
    }

    /// [`Self::ksk_layout`] for a sparse-to-dense key whose switch is the raise
    /// into `k_boot` bits: its rows sit under the raised ciphertext of `window`
    /// bits ([`crate::layouts::BootstrappingPlan::raised_window`]) and end at `k_boot`.
    pub fn ksk_offset_layout(&self, k_boot: usize, window: usize) -> GLWESwitchingKeyLayout {
        let k_digit = k_digit_of(self.base2k, self.dsize).as_usize();
        let gadget = window.div_ceil(k_digit) * k_digit;
        GLWESwitchingKeyLayout {
            k_offset: TorusPrecision((k_boot - gadget) as u32),
            ..self.ksk_layout(gadget)
        }
    }

    /// [`Self::ksk_layout`] for the keys of a first CoeffsToSlots factor left to
    /// the raise into `k_boot` bits of an input at a modulus of `log_modulus_in`
    /// bits. Their rows cover the lift, guard and growth of every product and
    /// group sum, ending at the working width.
    pub fn first_factor_key_layout(
        &self,
        plan: &crate::layouts::BootstrappingPlan,
        k_boot: usize,
        log_modulus_in: usize,
    ) -> GLWESwitchingKeyLayout {
        use crate::presets::first_factor::first_factor_work;
        let (work, _) = first_factor_work(self.base2k, k_boot);
        let term_bits = plan.first_factor_raise_bits(self.base2k, self.n.ilog2() as usize, k_boot, log_modulus_in);
        let small = term_bits.div_ceil(self.base2k);
        GLWESwitchingKeyLayout {
            k_offset: TorusPrecision(((work - small) * self.base2k) as u32),
            ..self.ksk_layout(small * self.base2k)
        }
    }
}

/// Radix-52 parameter set.
pub const BASE52_PARAMS_F64: CKKSTestParams = CKKSTestParams {
    n: 256,
    base2k: 52,
    k: 8 * 40,
    prec_meta: GLWEPlaintextMeta {
        scale: Scale::Log(40),
        slots: SlotsKind::Complex,
        log_sparsity: 0,
        slot_layout: SlotLayout::Full,
    },
    prec_log_budget: 30,
    hw: 192,
    dsize: 1,
    rank: 1,
};

/// Radix-19 parameter set.
pub const BASE19_PARAMS_F64: CKKSTestParams = CKKSTestParams {
    n: 256,
    base2k: 19,
    k: 8 * 19,
    prec_meta: GLWEPlaintextMeta {
        scale: Scale::Log(30),
        slots: SlotsKind::Complex,
        log_sparsity: 0,
        slot_layout: SlotLayout::Full,
    },
    prec_log_budget: 10,
    hw: 192,
    dsize: 1,
    rank: 1,
};

/// Radix-52 parameter set.
pub const BASE52_PARAMS_QUAD: CKKSTestParams = CKKSTestParams {
    n: 256,
    base2k: 52,
    k: 8 * 80,
    prec_meta: GLWEPlaintextMeta {
        scale: Scale::Log(80),
        slots: SlotsKind::Complex,
        log_sparsity: 0,
        slot_layout: SlotLayout::Full,
    },
    prec_log_budget: 30,
    hw: 192,
    dsize: 1,
    rank: 1,
};

/// Registers the **rank-generic arithmetic subset** of the CKKS suite for a
/// parameter set with `rank > 1`: encrypt/decrypt, add/sub (ct and pt), mul
/// (ct, square, prepared, pt), factored polynomial evaluation, the ct and prepared dot products, the dot
/// products by plaintexts, constants and prepared plaintexts, the linear
/// transformation of ciphertext diagonals, neg, copy, pow2, rotate, inner sum
/// and replicate, and conjugate.
///
/// The full [`ckks_backend_test_suite!`](crate::ckks_backend_test_suite) hardwires rank-1-only pipelines
/// (bootstrapping, EvalMod, DFT, PaCo, which reject `rank != 1` by
/// construction), so higher-rank coverage uses this subset instead.
/// [`BASE52_PARAMS_F64`] at GLWE rank 2, for the rank-generic arithmetic
/// subset ([`ckks_backend_rank2_test_suite!`](crate::ckks_backend_rank2_test_suite)).
pub const BASE52_PARAMS_F64_RANK2: CKKSTestParams = CKKSTestParams {
    rank: 2,
    ..BASE52_PARAMS_F64
};

#[macro_export]
macro_rules! ckks_backend_rank2_test_suite {
    (
        mod $modname:ident,
        backend = $backend:ty,
        scalar = $scalar:ty,
        encoder = $encoder_ty:ty,
        params = $params:expr,
        rotations = $rotations:expr $(,)?
    ) => {
        mod $modname {
            use std::sync::LazyLock;

            use anyhow::Result;

            use ::poulpy_hal::layouts::{HostBytesBackend, Module};

            static MODULE: LazyLock<Module<$backend>> = LazyLock::new(|| Module::<$backend>::new($params.n as u64));
            static HOST_MODULE: LazyLock<Module<HostBytesBackend>> =
                LazyLock::new(|| Module::<HostBytesBackend>::new($params.n as u64));

            macro_rules! run_test {
                ($name:ident, $path:path) => {
                    #[test]
                    fn $name() {
                        use $path as __test_fn;
                        __test_fn::<$backend, $scalar, $encoder_ty>($params, &*MODULE, &*HOST_MODULE);
                    }
                };
            }

            macro_rules! run_test_with_arg {
                ($name:ident, $path:path, $arg:expr) => {
                    #[test]
                    fn $name() {
                        use $path as __test_fn;
                        __test_fn::<$backend, $scalar, $encoder_ty>($params, &*MODULE, &*HOST_MODULE, $arg);
                    }
                };
            }

            macro_rules! run_test_result {
                ($name:ident, $path:path) => {
                    #[test]
                    fn $name() -> Result<()> {
                        use $path as __test_fn;
                        __test_fn::<$backend, $scalar, $encoder_ty>($params, &*MODULE, &*HOST_MODULE)
                    }
                };
            }

            // Tests shared with the conjugate-invariant suite, which take no encoder.
            macro_rules! run_ring_test_result {
                ($name:ident, $path:path) => {
                    #[test]
                    fn $name() -> Result<()> {
                        use $path as __test_fn;
                        __test_fn::<$backend, $scalar, ::poulpy_hal::layouts::Standard>($params, &*MODULE, &*HOST_MODULE)
                    }
                };
            }

            run_test!(encrypt_decrypt, $crate::test_suite::encryption::test_encrypt_decrypt);
            run_test!(add_ct_aligned, $crate::test_suite::add::test_add_ct_aligned);
            run_test!(add_ct_delta_a_lt_b, $crate::test_suite::add::test_add_ct_delta_a_lt_b);
            run_test!(add_ct_delta_a_gt_b, $crate::test_suite::add::test_add_ct_delta_a_gt_b);
            run_test!(add_assign_pt, $crate::test_suite::add::test_add_assign_pt);
            run_test!(add_assign_const, $crate::test_suite::add::test_add_assign_const);
            run_test!(add_one_assign, $crate::test_suite::add::test_add_one_assign);
            run_test!(sub_ct_aligned, $crate::test_suite::sub::test_sub_ct_aligned);
            run_test!(sub_ct_delta_a_lt_b, $crate::test_suite::sub::test_sub_ct_delta_a_lt_b);
            run_test!(sub_ct_delta_a_gt_b, $crate::test_suite::sub::test_sub_ct_delta_a_gt_b);
            run_test!(sub_assign_pt, $crate::test_suite::sub::test_sub_assign_pt);
            run_test!(sub_one_assign, $crate::test_suite::sub::test_sub_one_assign);
            run_test_result!(copy_aligned, $crate::test_suite::copy::test_copy_aligned);
            run_test_result!(neg, $crate::test_suite::neg::test_neg_aligned);
            run_test_result!(neg_wider_output, $crate::test_suite::neg::test_neg_wider_output);
            run_test_result!(neg_assign, $crate::test_suite::neg::test_neg_assign);
            run_test_result!(
                round_unit_shaping_is_plain,
                $crate::test_suite::round::test_round_unit_shaping_is_plain
            );
            run_test_result!(
                round_error_is_shaped,
                $crate::test_suite::round::test_round_error_is_shaped
            );
            run_test_result!(
                round_beyond_pass_rounds_plainly_first,
                $crate::test_suite::round::test_round_beyond_pass_rounds_plainly_first
            );
            run_test_result!(
                round_reads_live_limbs,
                $crate::test_suite::round::test_round_reads_live_limbs
            );
            run_test_result!(
                round_rejects_invalid_widths,
                $crate::test_suite::round::test_round_rejects_invalid_widths
            );
            run_test_result!(
                round_rejects_incompatible_layouts,
                $crate::test_suite::round::test_round_rejects_incompatible_layouts
            );
            run_ring_test_result!(
                replicated_encoding_is_shaped,
                $crate::test_suite::replicated::test_replicated_encoding_is_shaped
            );
            run_ring_test_result!(
                replicated_unit_shaping_encodes_plainly,
                $crate::test_suite::replicated::test_replicated_unit_shaping_encodes_plainly
            );
            run_ring_test_result!(
                replicated_encryption_is_shaped,
                $crate::test_suite::replicated::test_replicated_encryption_is_shaped
            );
            run_ring_test_result!(
                replicated_encoding_rejects_batch_size,
                $crate::test_suite::replicated::test_replicated_encoding_rejects_batch_size
            );
            run_ring_test_result!(
                replicated_products_are_shaped,
                $crate::test_suite::replicated::test_replicated_products_are_shaped
            );
            run_ring_test_result!(
                replicated_product_key_width,
                $crate::test_suite::replicated::test_replicated_product_key_width
            );
            run_ring_test_result!(
                replicated_inner_sums_are_shaped,
                $crate::test_suite::replicated::test_replicated_inner_sums_are_shaped
            );
            run_ring_test_result!(
                replicated_linear_transformations_are_shaped,
                $crate::test_suite::replicated::test_replicated_linear_transformations_are_shaped
            );
            run_ring_test_result!(
                replicated_units_shape_products,
                $crate::test_suite::replicated::test_replicated_units_shape_products
            );
            run_ring_test_result!(
                replicated_encryption_refuses_before_drawing,
                $crate::test_suite::replicated::test_replicated_encryption_refuses_before_drawing
            );
            run_ring_test_result!(
                replicated_round_then_add,
                $crate::test_suite::replicated::test_replicated_round_then_add
            );
            run_ring_test_result!(
                replicated_layouts_do_not_mix,
                $crate::test_suite::replicated::test_replicated_layouts_do_not_mix
            );
            run_ring_test_result!(
                replicated_plain_rounding_is_rejected,
                $crate::test_suite::replicated::test_replicated_plain_rounding_is_rejected
            );
            run_test_result!(
                replicated_automorphisms_are_shaped,
                $crate::test_suite::replicated::test_replicated_automorphisms_are_shaped
            );
            run_ring_test_result!(
                replicated_rotations_are_admissible,
                $crate::test_suite::replicated::test_replicated_rotations_are_admissible
            );
            run_ring_test_result!(
                replicated_masked_constants,
                $crate::test_suite::replicated::test_replicated_masked_constants
            );
            run_ring_test_result!(
                ckks_to_and_from_replicated,
                $crate::test_suite::replicated::test_ckks_to_and_from_replicated
            );
            run_ring_test_result!(
                ckks_to_and_from_replicated_apply_matrices,
                $crate::test_suite::replicated::test_ckks_to_and_from_replicated_apply_matrices
            );
            run_test!(mul_ct_aligned, $crate::test_suite::mul::test_mul_ct_aligned);
            run_test!(
                mul_ct_larger_budget_smaller_scale,
                $crate::test_suite::mul::test_mul_ct_larger_budget_smaller_scale
            );
            run_test!(
                mul_ct_assign_aligned,
                $crate::test_suite::mul::test_mul_ct_assign_aligned
            );
            run_test!(
                mul_ct_smaller_output,
                $crate::test_suite::mul::test_mul_ct_smaller_output
            );
            run_test!(
                mul_ct_smaller_output_exact_scratch,
                $crate::test_suite::mul::test_mul_ct_smaller_output_exact_scratch
            );
            run_test!(square_aligned, $crate::test_suite::mul::test_square_aligned);
            run_ring_test_result!(
                eval_poly_factored,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_factored
            );
            run_ring_test_result!(
                eval_poly_factored_rejects_scratch_below_query,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_factored_rejects_scratch_below_query
            );
            run_ring_test_result!(
                eval_poly_factored_rejects_input_count,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_factored_rejects_input_count
            );
            run_ring_test_result!(
                eval_poly_factored_rejects_operands,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_factored_rejects_operands
            );
            run_ring_test_result!(
                factored_polynomial_encode_rejects_unencodable_constants,
                $crate::test_suite::polynomial_evaluation::test_factored_polynomial_encode_rejects_unencodable_constants
            );
            run_test!(dot_product_lazy, $crate::test_suite::dot_product::test_dot_product_lazy);
            run_test!(
                dot_product_prepared,
                $crate::test_suite::dot_product::test_dot_product_prepared
            );
            run_test!(
                dot_product_prepared_pt,
                $crate::test_suite::dot_product::test_dot_product_prepared_pt
            );
            run_test!(
                dot_product_prepared_pt_add,
                $crate::test_suite::dot_product::test_dot_product_prepared_pt_add
            );
            run_test!(
                dot_product_pt_aligned,
                $crate::test_suite::dot_product::test_dot_product_pt_aligned
            );
            run_test!(
                dot_product_pt_unaligned,
                $crate::test_suite::dot_product::test_dot_product_pt_unaligned
            );
            run_test!(
                dot_product_pt_rejects_invalid_operands,
                $crate::test_suite::dot_product::test_dot_product_pt_rejects_invalid_operands
            );
            run_test!(
                dot_product_pt_const_aligned,
                $crate::test_suite::dot_product::test_dot_product_pt_const_aligned
            );
            run_test!(
                linear_transformation_ct,
                $crate::test_suite::linear_transformation::test_linear_transformation_ct
            );
            run_test!(mul_pt_into_aligned, $crate::test_suite::mul::test_mul_pt_into_aligned);
            run_test!(mul_pt_assign, $crate::test_suite::mul::test_mul_pt_assign);
            run_test!(
                mul_pt_scale_above_ct,
                $crate::test_suite::mul::test_mul_pt_scale_above_ct
            );
            run_test!(
                plaintext_slots_add_sub_mul,
                $crate::test_suite::plaintext_slots::test_plaintext_slots_add_sub_mul
            );
            run_test!(mul_pow2_aligned, $crate::test_suite::mul_pow2::test_mul_pow2_aligned);
            run_test!(div_pow2_aligned, $crate::test_suite::mul_pow2::test_div_pow2_aligned);
            run_test!(div_pow2_assign, $crate::test_suite::mul_pow2::test_div_pow2_assign);
            run_test_with_arg!(
                rotate_aligned,
                $crate::test_suite::rotate::test_rotate_aligned,
                $rotations
            );
            run_test!(inner_sum_aligned, $crate::test_suite::inner_sum::test_inner_sum_aligned);
            run_test!(inner_sum_assign, $crate::test_suite::inner_sum::test_inner_sum_assign);
            run_test!(conjugate_aligned, $crate::test_suite::conjugate::test_conjugate_aligned);
            run_test!(conjugate_assign, $crate::test_suite::conjugate::test_conjugate_assign);
        }
    };
}

#[macro_export]
macro_rules! ckks_backend_test_suite {
    (
        mod $modname:ident,
        backend = $backend:ty,
        scalar = $scalar:ty,
        encoder = $encoder_ty:ty,
        params = $params:expr,
        rotations = $rotations:expr $(,)?
    ) => {
        mod $modname {
            use std::sync::LazyLock;

            use anyhow::Result;

            use ::poulpy_hal::layouts::{HostBytesBackend, Module};

            static MODULE: LazyLock<Module<$backend>> = LazyLock::new(|| Module::<$backend>::new($params.n as u64));
            static HOST_MODULE: LazyLock<Module<HostBytesBackend>> =
                LazyLock::new(|| Module::<HostBytesBackend>::new($params.n as u64));

            macro_rules! run_test {
                ($name:ident, $path:path) => {
                    #[test]
                    fn $name() {
                        use $path as __test_fn;
                        __test_fn::<$backend, $scalar, $encoder_ty>($params, &*MODULE, &*HOST_MODULE);
                    }
                };
            }

            macro_rules! run_test_with_arg {
                ($name:ident, $path:path, $arg:expr) => {
                    #[test]
                    fn $name() {
                        use $path as __test_fn;
                        __test_fn::<$backend, $scalar, $encoder_ty>($params, &*MODULE, &*HOST_MODULE, $arg);
                    }
                };
            }

            macro_rules! run_params_test {
                ($name:ident, $path:path) => {
                    #[test]
                    fn $name() {
                        use $path as __test_fn;
                        __test_fn::<$backend, $scalar, $encoder_ty>($params);
                    }
                };
            }

            macro_rules! run_test_ignored {
                ($name:ident, $path:path) => {
                    #[test]
                    #[ignore = "large parameters; run explicitly with --ignored --release"]
                    fn $name() {
                        use $path as __test_fn;
                        __test_fn::<$backend, $scalar, $encoder_ty>($params, &*MODULE, &*HOST_MODULE);
                    }
                };
            }

            macro_rules! run_test_result {
                ($name:ident, $path:path) => {
                    #[test]
                    fn $name() -> Result<()> {
                        use $path as __test_fn;
                        __test_fn::<$backend, $scalar, $encoder_ty>($params, &*MODULE, &*HOST_MODULE)
                    }
                };
            }

            // Tests shared with the conjugate-invariant suite, which take no encoder.
            macro_rules! run_ring_test_result {
                ($name:ident, $path:path) => {
                    #[test]
                    fn $name() -> Result<()> {
                        use $path as __test_fn;
                        __test_fn::<$backend, $scalar, ::poulpy_hal::layouts::Standard>($params, &*MODULE, &*HOST_MODULE)
                    }
                };
            }

            run_test!(
                encode_decode_slots_host_roundtrip,
                $crate::test_suite::encoding::test_encode_decode_slots_host_roundtrip
            );
            run_test!(
                encode_host_constants_fewest_limbs,
                $crate::test_suite::encoding::test_encode_host_constants_fewest_limbs
            );
            run_ring_test_result!(checked_encoding, $crate::test_suite::encoding::test_checked_encoding);
            run_test!(
                slots_kind_composition,
                $crate::test_suite::slots_kind::test_slots_kind_composition
            );
            run_test!(encrypt_decrypt, $crate::test_suite::encryption::test_encrypt_decrypt);
            run_test!(
                decrypt_extract_same_meta,
                $crate::test_suite::encryption::test_decrypt_extract_same_meta
            );
            run_test!(
                decrypt_extract_truncates_log_budget,
                $crate::test_suite::encryption::test_decrypt_extract_truncates_log_budget
            );
            run_test!(
                decrypt_extract_rsh_for_smaller_log_delta,
                $crate::test_suite::encryption::test_decrypt_extract_rsh_for_smaller_log_delta
            );
            run_test!(
                decrypt_extract_lsh_for_larger_log_delta,
                $crate::test_suite::encryption::test_decrypt_extract_lsh_for_larger_log_delta
            );
            run_test!(
                decrypt_rejects_output_hom_rem_too_large,
                $crate::test_suite::encryption::test_decrypt_rejects_output_hom_rem_too_large
            );
            run_test!(
                decrypt_rejects_base2k_mismatch,
                $crate::test_suite::encryption::test_decrypt_rejects_base2k_mismatch
            );
            run_test!(
                decrypt_rejects_degree_mismatch,
                $crate::test_suite::encryption::test_decrypt_rejects_degree_mismatch
            );
            run_test!(
                add_assign_pt_rejects_alignment,
                $crate::test_suite::errors::test_add_assign_pt_rejects_alignment
            );
            run_test!(
                linear_transformation_encode_from_diagonals_rejects_zero_k,
                $crate::test_suite::errors::test_linear_transformation_encode_from_diagonals_rejects_zero_k
            );
            run_test!(
                linear_transformation_encode_into,
                $crate::test_suite::errors::test_linear_transformation_encode_into
            );
            run_test!(
                encode_bsgs_with_rejects_zero_k,
                $crate::test_suite::errors::test_encode_bsgs_with_rejects_zero_k
            );
            run_test!(
                encode_host_constants_rejects_narrow_k,
                $crate::test_suite::errors::test_encode_host_constants_rejects_narrow_k
            );
            run_test!(add_ct_aligned, $crate::test_suite::add::test_add_ct_aligned);
            run_test!(add_ct_delta_a_lt_b, $crate::test_suite::add::test_add_ct_delta_a_lt_b);
            run_test!(add_ct_delta_a_gt_b, $crate::test_suite::add::test_add_ct_delta_a_gt_b);
            run_test!(
                add_ct_delta_log_delta,
                $crate::test_suite::add::test_add_ct_delta_log_delta
            );
            run_test!(
                add_ct_aligned_smaller_output,
                $crate::test_suite::add::test_add_ct_aligned_smaller_output
            );
            run_test!(
                add_ct_assign_aligned,
                $crate::test_suite::add::test_add_ct_assign_aligned
            );
            run_test!(
                add_ct_assign_self_lt,
                $crate::test_suite::add::test_add_ct_assign_self_lt
            );
            run_test!(
                add_ct_assign_self_gt,
                $crate::test_suite::add::test_add_ct_assign_self_gt
            );
            run_test!(add_assign_pt, $crate::test_suite::add::test_add_assign_pt);
            run_test!(add_into_pt_aligned, $crate::test_suite::add::test_add_into_pt_aligned);
            run_test!(
                add_into_pt_delta_log_delta,
                $crate::test_suite::add::test_add_into_pt_delta_log_delta
            );
            run_test!(
                add_into_pt_lsh_alignment,
                $crate::test_suite::add::test_add_into_pt_lsh_alignment
            );
            run_test!(
                add_into_const_aligned,
                $crate::test_suite::add::test_add_into_const_aligned
            );
            run_test!(
                add_into_const_lsh_alignment,
                $crate::test_suite::add::test_add_into_const_lsh_alignment
            );
            run_test!(add_assign_const, $crate::test_suite::add::test_add_assign_const);
            run_test!(add_one_assign, $crate::test_suite::add::test_add_one_assign);
            run_test!(
                add_into_const_delta_log_delta,
                $crate::test_suite::add::test_add_into_const_delta_log_delta
            );
            run_test!(
                add_into_const_smaller_output,
                $crate::test_suite::add::test_add_into_const_smaller_output
            );
            run_test!(
                add_into_const_real_only,
                $crate::test_suite::add::test_add_into_const_real_only
            );
            run_test!(
                add_into_pt_smaller_output,
                $crate::test_suite::add::test_add_into_pt_smaller_output
            );
            run_test!(
                add_assign_pt_rejects_base2k_mismatch,
                $crate::test_suite::add::test_add_assign_pt_rejects_base2k_mismatch
            );
            run_test!(sub_ct_aligned, $crate::test_suite::sub::test_sub_ct_aligned);
            run_test!(sub_ct_delta_a_lt_b, $crate::test_suite::sub::test_sub_ct_delta_a_lt_b);
            run_test!(sub_ct_delta_a_gt_b, $crate::test_suite::sub::test_sub_ct_delta_a_gt_b);
            run_test!(
                sub_ct_delta_log_delta,
                $crate::test_suite::sub::test_sub_ct_delta_log_delta
            );
            run_test!(
                sub_ct_smaller_output,
                $crate::test_suite::sub::test_sub_ct_smaller_output
            );
            run_test!(
                sub_ct_assign_aligned,
                $crate::test_suite::sub::test_sub_ct_assign_aligned
            );
            run_test!(
                sub_ct_assign_self_lt,
                $crate::test_suite::sub::test_sub_ct_assign_self_lt
            );
            run_test!(
                sub_ct_assign_self_gt,
                $crate::test_suite::sub::test_sub_ct_assign_self_gt
            );
            run_test!(sub_assign_pt, $crate::test_suite::sub::test_sub_assign_pt);
            run_test!(sub_into_pt, $crate::test_suite::sub::test_sub_into_pt);
            run_test!(
                sub_into_pt_delta_log_delta,
                $crate::test_suite::sub::test_sub_into_pt_delta_log_delta
            );
            run_test!(
                sub_into_pt_smaller_output,
                $crate::test_suite::sub::test_sub_into_pt_smaller_output
            );
            run_test!(
                sub_into_const_aligned,
                $crate::test_suite::sub::test_sub_into_const_aligned
            );
            run_test!(
                sub_into_const_lsh_alignment,
                $crate::test_suite::sub::test_sub_into_const_lsh_alignment
            );
            run_test!(sub_one_assign, $crate::test_suite::sub::test_sub_one_assign);
            run_test_result!(copy_aligned, $crate::test_suite::copy::test_copy_aligned);
            run_test_result!(copy_smaller_output, $crate::test_suite::copy::test_copy_smaller_output);
            run_test_result!(neg, $crate::test_suite::neg::test_neg_aligned);
            run_test_result!(neg_smaller_output, $crate::test_suite::neg::test_neg_smaller_output);
            run_test_result!(neg_wider_output, $crate::test_suite::neg::test_neg_wider_output);
            run_test_result!(neg_assign, $crate::test_suite::neg::test_neg_assign);
            run_test_result!(
                round_unit_shaping_is_plain,
                $crate::test_suite::round::test_round_unit_shaping_is_plain
            );
            run_test_result!(
                round_error_is_shaped,
                $crate::test_suite::round::test_round_error_is_shaped
            );
            run_test_result!(
                round_beyond_pass_rounds_plainly_first,
                $crate::test_suite::round::test_round_beyond_pass_rounds_plainly_first
            );
            run_test_result!(
                round_reads_live_limbs,
                $crate::test_suite::round::test_round_reads_live_limbs
            );
            run_test_result!(
                round_rejects_invalid_widths,
                $crate::test_suite::round::test_round_rejects_invalid_widths
            );
            run_test_result!(
                round_rejects_incompatible_layouts,
                $crate::test_suite::round::test_round_rejects_incompatible_layouts
            );
            run_ring_test_result!(
                replicated_encoding_is_shaped,
                $crate::test_suite::replicated::test_replicated_encoding_is_shaped
            );
            run_ring_test_result!(
                replicated_unit_shaping_encodes_plainly,
                $crate::test_suite::replicated::test_replicated_unit_shaping_encodes_plainly
            );
            run_ring_test_result!(
                replicated_encryption_is_shaped,
                $crate::test_suite::replicated::test_replicated_encryption_is_shaped
            );
            run_ring_test_result!(
                replicated_encoding_rejects_batch_size,
                $crate::test_suite::replicated::test_replicated_encoding_rejects_batch_size
            );
            run_ring_test_result!(
                replicated_products_are_shaped,
                $crate::test_suite::replicated::test_replicated_products_are_shaped
            );
            run_ring_test_result!(
                replicated_product_key_width,
                $crate::test_suite::replicated::test_replicated_product_key_width
            );
            run_ring_test_result!(
                replicated_inner_sums_are_shaped,
                $crate::test_suite::replicated::test_replicated_inner_sums_are_shaped
            );
            run_ring_test_result!(
                replicated_linear_transformations_are_shaped,
                $crate::test_suite::replicated::test_replicated_linear_transformations_are_shaped
            );
            run_ring_test_result!(
                replicated_units_shape_products,
                $crate::test_suite::replicated::test_replicated_units_shape_products
            );
            run_ring_test_result!(
                replicated_encryption_refuses_before_drawing,
                $crate::test_suite::replicated::test_replicated_encryption_refuses_before_drawing
            );
            run_ring_test_result!(
                replicated_round_then_add,
                $crate::test_suite::replicated::test_replicated_round_then_add
            );
            run_ring_test_result!(
                replicated_layouts_do_not_mix,
                $crate::test_suite::replicated::test_replicated_layouts_do_not_mix
            );
            run_ring_test_result!(
                replicated_plain_rounding_is_rejected,
                $crate::test_suite::replicated::test_replicated_plain_rounding_is_rejected
            );
            run_ring_test_result!(
                replicated_polynomials_are_shaped,
                $crate::test_suite::replicated::test_replicated_polynomials_are_shaped
            );
            run_ring_test_result!(
                replicated_polynomial_fallback_is_shaped,
                $crate::test_suite::replicated::test_replicated_polynomial_fallback_is_shaped
            );
            run_test_result!(
                replicated_complex_polynomials_are_shaped,
                $crate::test_suite::replicated::test_replicated_complex_polynomials_are_shaped
            );
            run_ring_test_result!(
                replicated_eval_mod_is_shaped,
                $crate::test_suite::replicated::test_replicated_eval_mod_is_shaped
            );
            run_test_result!(
                replicated_complex_eval_mod_is_shaped,
                $crate::test_suite::replicated::test_replicated_complex_eval_mod_is_shaped
            );
            run_test_result!(
                replicated_automorphisms_are_shaped,
                $crate::test_suite::replicated::test_replicated_automorphisms_are_shaped
            );
            run_ring_test_result!(
                replicated_rotations_are_admissible,
                $crate::test_suite::replicated::test_replicated_rotations_are_admissible
            );
            run_ring_test_result!(
                replicated_masked_constants,
                $crate::test_suite::replicated::test_replicated_masked_constants
            );
            run_ring_test_result!(
                ckks_to_and_from_replicated,
                $crate::test_suite::replicated::test_ckks_to_and_from_replicated
            );
            run_ring_test_result!(
                ckks_to_and_from_replicated_apply_matrices,
                $crate::test_suite::replicated::test_ckks_to_and_from_replicated_apply_matrices
            );
            run_test_result!(
                ckks_bootstrap_replicated,
                $crate::test_suite::replicated::test_ckks_bootstrap_replicated
            );
            run_test_result!(
                ckks_functional_bootstrap_replicated,
                $crate::test_suite::replicated::test_ckks_functional_bootstrap_replicated
            );
            run_test_result!(
                ckks_dft_matrices_gen_replicated_matches_the_encoder,
                $crate::test_suite::replicated::test_ckks_dft_matrices_gen_replicated_matches_the_encoder
            );
            run_test!(conjugate_aligned, $crate::test_suite::conjugate::test_conjugate_aligned);
            run_test!(
                conjugate_smaller_output,
                $crate::test_suite::conjugate::test_conjugate_smaller_output
            );
            run_test!(conjugate_assign, $crate::test_suite::conjugate::test_conjugate_assign);
            run_test_with_arg!(
                rotate_aligned,
                $crate::test_suite::rotate::test_rotate_aligned,
                $rotations
            );
            run_test_with_arg!(
                rotate_negative,
                $crate::test_suite::rotate::test_rotate_aligned,
                &[-1, -7]
            );
            run_test_with_arg!(
                rotate_smaller_output,
                $crate::test_suite::rotate::test_rotate_smaller_output,
                $rotations
            );
            run_test_with_arg!(
                rotate_assign,
                $crate::test_suite::rotate::test_rotate_assign,
                $rotations
            );
            run_test!(
                rotate_assign_rejects_missing_key,
                $crate::test_suite::rotate::test_rotate_assign_rejects_missing_key
            );
            run_test!(
                linear_transformation,
                $crate::test_suite::linear_transformation::test_linear_transformation
            );
            run_test!(
                linear_transformation_sum,
                $crate::test_suite::linear_transformation::test_linear_transformation_sum
            );
            run_test!(
                linear_transformation_ct,
                $crate::test_suite::linear_transformation::test_linear_transformation_ct
            );
            run_test!(
                linear_transformation_sum_ct,
                $crate::test_suite::linear_transformation::test_linear_transformation_sum_ct
            );
            run_test!(
                linear_transformation_ct_rejects_foreign_layouts,
                $crate::test_suite::linear_transformation::test_linear_transformation_ct_rejects_foreign_layouts
            );
            run_test!(
                linear_transformation_rhs_prepare_rejects_mixed_diagonals,
                $crate::test_suite::linear_transformation::test_linear_transformation_rhs_prepare_rejects_mixed_diagonals
            );
            run_test!(
                linear_transformation_rhs_prepare_rejects_foreign_layout,
                $crate::test_suite::linear_transformation::test_linear_transformation_rhs_prepare_rejects_foreign_layout
            );
            run_test!(
                linear_transformation_rhs_prepare_rejects_short_scratch,
                $crate::test_suite::linear_transformation::test_linear_transformation_rhs_prepare_rejects_short_scratch
            );
            run_test!(
                linear_transformation_rhs_prepare_rejects_malformed_schedule,
                $crate::test_suite::linear_transformation::test_linear_transformation_rhs_prepare_rejects_malformed_schedule
            );
            run_test!(
                linear_transformation_rhs_prepare_lifecycle,
                $crate::test_suite::linear_transformation::test_linear_transformation_rhs_prepare_lifecycle
            );
            run_test!(
                linear_transformation_mixed_key_layouts,
                $crate::test_suite::linear_transformation::test_linear_transformation_mixed_key_layouts
            );
            run_test!(
                linear_transformation_pins_operation_precisions,
                $crate::test_suite::linear_transformation::test_linear_transformation_pins_operation_precisions
            );
            run_test!(
                plaintext_slots_add_sub_mul,
                $crate::test_suite::plaintext_slots::test_plaintext_slots_add_sub_mul
            );
            run_test!(
                linear_transformation_diagonal_slots,
                $crate::test_suite::plaintext_slots::test_linear_transformation_diagonal_slots
            );
            run_test!(
                diagonal_encoder_slots,
                $crate::test_suite::plaintext_slots::test_diagonal_encoder_slots
            );
            run_test!(paco_partial_c2s, $crate::test_suite::paco_lt::test_paco_partial_c2s);
            run_test!(paco_packing, $crate::test_suite::paco_lt::test_paco_packing);
            run_test!(
                paco_cleartext_reference,
                $crate::test_suite::paco_reference::test_paco_cleartext_reference
            );
            run_test!(paco_stc, $crate::test_suite::paco_lt::test_paco_stc);
            run_test!(paco_slot_trace, $crate::test_suite::paco_ops::test_paco_slot_trace);
            run_test!(paco_slot_product, $crate::test_suite::paco_ops::test_paco_slot_product);
            run_test!(paco_conj_rotate, $crate::test_suite::paco_ops::test_paco_conj_rotate);
            run_test!(
                slot_product_assign_rejects_missing_later_key,
                $crate::test_suite::paco_ops::test_slot_product_assign_rejects_missing_later_key
            );
            run_test!(
                paco_partial_pipeline,
                $crate::test_suite::paco_keys::test_paco_partial_pipeline
            );
            run_test!(
                paco_seq_bootstrap,
                $crate::test_suite::paco_bootstrap::test_paco_seq_bootstrap
            );
            run_test!(
                paco_parallel_bootstrap,
                $crate::test_suite::paco_parallel::test_paco_parallel_bootstrap
            );
            run_test!(
                paco_encapsulated_bootstrap,
                $crate::test_suite::paco_parallel::test_paco_encapsulated_bootstrap
            );
            run_test!(
                paco_bootstrap_into_rejects_narrow_encapsulation_key,
                $crate::test_suite::paco_parallel::test_paco_bootstrap_into_rejects_narrow_encapsulation_key
            );
            run_test_ignored!(
                paco_paper_scale,
                $crate::test_suite::paco_bootstrap::test_paco_paper_scale
            );
            run_test!(ship_host_replica, $crate::test_suite::ship::test_ship_host_replica);
            run_test!(ship_mux_rotate, $crate::test_suite::ship::test_ship_mux_rotate);
            run_test!(ship_bootstrap, $crate::test_suite::ship::test_ship_bootstrap);
            run_test!(
                ship_bootstrap_complex,
                $crate::test_suite::ship::test_ship_bootstrap_complex
            );
            run_test!(
                ship_bootstrap_into_rejects_output_radix,
                $crate::test_suite::ship::test_ship_bootstrap_into_rejects_output_radix
            );
            run_test!(
                dft_coeffs_to_slots_standard,
                $crate::test_suite::dft::test_dft_coeffs_to_slots_standard
            );
            run_test!(
                dft_slots_to_coeffs_standard,
                $crate::test_suite::dft::test_dft_slots_to_coeffs_standard
            );
            run_test!(
                dft_coeffs_to_slots_split,
                $crate::test_suite::dft::test_dft_coeffs_to_slots_split
            );
            run_test!(
                dft_slots_to_coeffs_split,
                $crate::test_suite::dft::test_dft_slots_to_coeffs_split
            );
            run_test!(
                dft_coeffs_to_slots_repack_sparse,
                $crate::test_suite::dft::test_dft_coeffs_to_slots_repack_sparse
            );
            run_test!(
                dft_slots_to_coeffs_repack_sparse,
                $crate::test_suite::dft::test_dft_slots_to_coeffs_repack_sparse
            );
            run_test!(
                dft_plan_helpers_match_compiled,
                $crate::test_suite::dft::test_dft_plan_helpers_match_compiled
            );
            run_test!(dft_matrix_prepare, $crate::test_suite::dft::test_dft_matrix_prepare);
            run_test!(mul_ct_aligned, $crate::test_suite::mul::test_mul_ct_aligned);
            run_test!(mul_ct_delta_a_gt_b, $crate::test_suite::mul::test_mul_ct_delta_a_gt_b);
            run_test!(mul_ct_delta_a_lt_b, $crate::test_suite::mul::test_mul_ct_delta_a_lt_b);
            run_test!(
                mul_ct_delta_log_delta,
                $crate::test_suite::mul::test_mul_ct_delta_log_delta
            );
            run_test!(
                mul_ct_larger_budget_smaller_scale,
                $crate::test_suite::mul::test_mul_ct_larger_budget_smaller_scale
            );
            run_test!(
                mul_ct_smaller_output,
                $crate::test_suite::mul::test_mul_ct_smaller_output
            );
            run_test!(
                mul_ct_smaller_output_exact_scratch,
                $crate::test_suite::mul::test_mul_ct_smaller_output_exact_scratch
            );
            run_test!(
                mul_ct_assign_aligned,
                $crate::test_suite::mul::test_mul_ct_assign_aligned
            );
            run_test!(
                mul_ct_assign_self_lt,
                $crate::test_suite::mul::test_mul_ct_assign_self_lt
            );
            run_test!(
                mul_ct_assign_self_gt,
                $crate::test_suite::mul::test_mul_ct_assign_self_gt
            );
            run_test!(square_aligned, $crate::test_suite::mul::test_square_aligned);
            run_test!(
                square_rescaled_input,
                $crate::test_suite::mul::test_square_rescaled_input
            );
            run_test!(square_assign, $crate::test_suite::mul::test_square_assign);
            run_test!(
                square_smaller_output,
                $crate::test_suite::mul::test_square_smaller_output
            );
            run_test!(mul_pt_into_aligned, $crate::test_suite::mul::test_mul_pt_into_aligned);
            run_test!(
                mul_pt_into_delta_log_delta,
                $crate::test_suite::mul::test_mul_pt_into_delta_log_delta
            );
            run_test!(
                mul_pt_into_smaller_output,
                $crate::test_suite::mul::test_mul_pt_into_smaller_output
            );
            run_test!(mul_pt_assign, $crate::test_suite::mul::test_mul_pt_assign);
            run_test!(
                mul_pt_into_const_aligned,
                $crate::test_suite::mul::test_mul_pt_into_const_aligned
            );
            run_test!(mul_pt_assign_const, $crate::test_suite::mul::test_mul_pt_assign_const);
            run_test!(
                mul_pt_into_const_delta_log_delta,
                $crate::test_suite::mul::test_mul_pt_into_const_delta_log_delta
            );
            run_test!(
                mul_pt_scale_above_ct,
                $crate::test_suite::mul::test_mul_pt_scale_above_ct
            );
            run_test!(
                mul_prepared_assign_rejects_layout_mismatch,
                $crate::test_suite::mul::test_mul_prepared_assign_rejects_layout_mismatch
            );
            run_test!(prepare_into, $crate::test_suite::mul::test_prepare_into);
            run_test!(
                operand_prepare_rejects_below_min_degree,
                $crate::test_suite::mul::test_operand_prepare_rejects_below_min_degree
            );
            run_test!(
                mul_into_rejects_explicit_metadata,
                $crate::test_suite::mul::test_mul_into_rejects_explicit_metadata
            );
            run_test!(mul_pow2_aligned, $crate::test_suite::mul_pow2::test_mul_pow2_aligned);
            run_test!(
                mul_pow2_smaller_output,
                $crate::test_suite::mul_pow2::test_mul_pow2_smaller_output
            );
            run_test!(mul_pow2_assign, $crate::test_suite::mul_pow2::test_mul_pow2_assign);
            run_test!(div_pow2_aligned, $crate::test_suite::mul_pow2::test_div_pow2_aligned);
            run_test!(
                div_pow2_smaller_output,
                $crate::test_suite::mul_pow2::test_div_pow2_smaller_output
            );
            run_test!(div_pow2_assign, $crate::test_suite::mul_pow2::test_div_pow2_assign);
            run_test!(
                div_pow2_assign_rejects_insufficient_capacity,
                $crate::test_suite::mul_pow2::test_div_pow2_assign_rejects_insufficient_capacity
            );
            run_test!(mul_i_aligned, $crate::test_suite::imag::test_mul_i_aligned);
            run_test!(
                mul_i_smaller_output,
                $crate::test_suite::imag::test_mul_i_smaller_output
            );
            run_test!(mul_i_assign, $crate::test_suite::imag::test_mul_i_assign);
            run_test!(div_i_aligned, $crate::test_suite::imag::test_div_i_aligned);
            run_test!(
                div_i_smaller_output,
                $crate::test_suite::imag::test_div_i_smaller_output
            );
            run_test!(div_i_assign, $crate::test_suite::imag::test_div_i_assign);
            run_test!(composition_linear_sum, $crate::test_suite::composition::test_linear_sum);
            run_test!(composition_poly2_sum, $crate::test_suite::composition::test_poly2_sum);
            run_test!(
                composition_poly2_sum_with_const,
                $crate::test_suite::composition::test_poly2_sum_with_const
            );
            run_test!(composition_poly2_mul, $crate::test_suite::composition::test_poly2_mul);
            run_test!(
                square_into_rejects_exhausted_capacity,
                $crate::test_suite::composition::test_square_into_rejects_exhausted_capacity
            );
            run_test!(add_many_aligned, $crate::test_suite::add_many::test_add_many_aligned);
            run_test!(
                add_many_single_smaller_output,
                $crate::test_suite::add_many::test_add_many_single_smaller_output
            );
            run_test!(
                add_many_unaligned_log_budget,
                $crate::test_suite::add_many::test_add_many_unaligned_log_budget
            );
            run_test!(
                add_many_delta_log_delta,
                $crate::test_suite::add_many::test_add_many_delta_log_delta
            );
            run_test!(
                add_many_smaller_output,
                $crate::test_suite::add_many::test_add_many_smaller_output
            );
            run_test!(
                add_many_normalize_after,
                $crate::test_suite::add_many::test_add_many_normalize_after
            );
            run_test!(
                add_many_rejects_invalid_calls,
                $crate::test_suite::add_many::test_add_many_rejects_invalid_calls
            );
            run_test!(inner_sum_aligned, $crate::test_suite::inner_sum::test_inner_sum_aligned);
            run_test!(
                inner_sum_smaller_output,
                $crate::test_suite::inner_sum::test_inner_sum_smaller_output
            );
            run_test!(inner_sum_assign, $crate::test_suite::inner_sum::test_inner_sum_assign);
            run_test!(
                inner_sum_rejects_window,
                $crate::test_suite::inner_sum::test_inner_sum_rejects_window
            );
            run_test!(
                inner_sum_rejects_integer_slots,
                $crate::test_suite::inner_sum::test_inner_sum_rejects_integer_slots
            );
            run_test!(
                inner_sum_rejects_missing_key,
                $crate::test_suite::inner_sum::test_inner_sum_rejects_missing_key
            );
            run_test!(
                inner_sum_rejects_budget,
                $crate::test_suite::inner_sum::test_inner_sum_rejects_budget
            );
            run_test!(
                inner_sum_rejects_short_scratch,
                $crate::test_suite::inner_sum::test_inner_sum_rejects_short_scratch
            );
            run_test!(
                inner_sum_below_module_degree,
                $crate::test_suite::inner_sum::test_inner_sum_below_module_degree
            );
            run_test!(mul_add_aligned, $crate::test_suite::mul_add::test_mul_add_aligned);
            run_test!(
                mul_add_unaligned_dst,
                $crate::test_suite::mul_add::test_mul_add_unaligned_dst
            );
            run_test!(
                mul_add_pt_into_aligned,
                $crate::test_suite::mul_add::test_mul_add_pt_into_aligned
            );
            run_test!(
                mul_add_pt_into_delta_log_delta,
                $crate::test_suite::mul_add::test_mul_add_pt_into_delta_log_delta
            );
            run_test!(
                mul_add_pt_into_const_aligned,
                $crate::test_suite::mul_add::test_mul_add_pt_into_const_aligned
            );
            run_ring_test_result!(
                eval_poly_factored,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_factored
            );
            run_ring_test_result!(
                eval_poly_factored_rejects_scratch_below_query,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_factored_rejects_scratch_below_query
            );
            run_ring_test_result!(
                eval_poly_factored_rejects_input_count,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_factored_rejects_input_count
            );
            run_ring_test_result!(
                eval_poly_factored_rejects_operands,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_factored_rejects_operands
            );
            run_ring_test_result!(
                factored_polynomial_encode_rejects_unencodable_constants,
                $crate::test_suite::polynomial_evaluation::test_factored_polynomial_encode_rejects_unencodable_constants
            );
            run_test!(
                power_basis_populate_degree7,
                $crate::test_suite::polynomial_evaluation::test_power_basis_populate_degree7
            );
            run_test!(
                power_basis_populate_chebyshev_degree7,
                $crate::test_suite::polynomial_evaluation::test_power_basis_populate_chebyshev_degree7
            );
            run_test!(
                chebyshev_interpolation_quadratic,
                $crate::test_suite::polynomial_evaluation::test_chebyshev_interpolation_quadratic
            );
            run_test!(
                encode_bsgs_preserves_chebyshev_eval,
                $crate::test_suite::polynomial_evaluation::test_encode_bsgs_preserves_chebyshev_eval
            );
            run_test!(
                eval_poly_cubic,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_cubic
            );
            run_test!(
                eval_poly_rejects_power_basis_mismatch,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_rejects_power_basis_mismatch
            );
            run_test!(
                eval_poly_rejects_malformed_polynomials,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_rejects_malformed_polynomials
            );
            run_test!(
                eval_poly_exp7,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_exp7
            );
            run_test!(
                eval_poly_even_monomial,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_even_monomial
            );
            run_test!(
                eval_poly_odd_monomial,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_odd_monomial
            );
            run_test!(
                eval_poly_chebyshev_degree31,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_chebyshev_degree31
            );
            run_test!(
                eval_poly_chebyshev_degree31_min_mult,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_chebyshev_degree31_min_mult
            );
            run_test!(
                eval_poly_parity_folds,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_parity_folds
            );
            run_test!(
                eval_poly_consumed_bits_sweep,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_consumed_bits_sweep
            );
            run_test!(
                eval_poly_complex_cubic,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_complex_cubic
            );
            run_test!(
                eval_poly_complex_chebyshev,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_complex_chebyshev
            );
            run_test!(
                eval_poly_complex_even,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_complex_even
            );
            run_test!(
                eval_poly_complex_odd,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_complex_odd
            );
            run_test!(
                eval_poly_complex_fold,
                $crate::test_suite::polynomial_evaluation::test_eval_poly_complex_fold
            );
            run_test!(
                eval_mod_sin_continuous_minimal,
                $crate::test_suite::eval_mod::test_eval_mod_sin_continuous_minimal
            );
            run_test!(
                eval_mod_sin_continuous_with_arcsine,
                $crate::test_suite::eval_mod::test_eval_mod_sin_continuous_with_arcsine
            );
            run_test!(
                eval_mod_cos_discrete,
                $crate::test_suite::eval_mod::test_eval_mod_cos_discrete
            );
            run_test!(
                eval_mod_cos_continuous,
                $crate::test_suite::eval_mod::test_eval_mod_cos_continuous
            );
            run_test!(eval_mod_exp, $crate::test_suite::eval_mod::test_eval_mod_exp);
            run_test!(
                eval_mod_cos_discrete_even,
                $crate::test_suite::eval_mod::test_eval_mod_cos_discrete_even
            );
            run_test!(
                eval_mod_compact_cos,
                $crate::test_suite::eval_mod::test_eval_mod_compact_cos
            );
            run_test!(
                affine_pt_into_rejects_offset_base2k_mismatch,
                $crate::test_suite::affine::test_affine_pt_into_rejects_offset_base2k_mismatch
            );
            run_test!(
                mul_add_pt_into_rejects_base2k_mismatch,
                $crate::test_suite::mul_add::test_mul_add_pt_into_rejects_base2k_mismatch
            );
            run_test!(
                mul_sub_pt_into_rejects_base2k_mismatch,
                $crate::test_suite::mul_sub::test_mul_sub_pt_into_rejects_base2k_mismatch
            );
            run_test!(
                mul_pt_into_rejects_base2k_mismatch,
                $crate::test_suite::mul::test_mul_pt_into_rejects_base2k_mismatch
            );
            run_test!(
                add_into_pt_rejects_plaintext_before_copy,
                $crate::test_suite::add::test_add_into_pt_rejects_plaintext_before_copy
            );
            run_test!(
                sub_into_pt_rejects_plaintext_before_copy,
                $crate::test_suite::sub::test_sub_into_pt_rejects_plaintext_before_copy
            );
            run_test!(
                double_into_rejects_insufficient_capacity,
                $crate::test_suite::mul_pow2::test_double_into_rejects_insufficient_capacity
            );
            run_test!(
                decrypt_wipes_scratch,
                $crate::test_suite::encryption::test_decrypt_wipes_scratch
            );
            run_test!(
                decrypt_rejects_alignment_on_empty_arena,
                $crate::test_suite::encryption::test_decrypt_rejects_alignment_on_empty_arena
            );
            run_test!(
                encrypt_sk_rejects_plaintext_base2k_mismatch,
                $crate::test_suite::encryption::test_encrypt_sk_rejects_plaintext_base2k_mismatch
            );
            run_test!(
                encrypt_sk_refuses_before_scratch,
                $crate::test_suite::encryption::test_encrypt_sk_refuses_before_scratch
            );
            run_test!(
                decrypt_refuses_before_scratch,
                $crate::test_suite::encryption::test_decrypt_refuses_before_scratch
            );
            run_test!(
                polynomial_approximation_eval_rejects_insufficient_capacity,
                $crate::test_suite::polynomial_evaluation::test_polynomial_approximation_eval_rejects_insufficient_capacity
            );
            run_test!(
                encode_coeffs_into_rejects_coefficient_count,
                $crate::test_suite::encoding::test_encode_coeffs_into_rejects_coefficient_count
            );
            run_test!(
                encode_slots_host_into_rejects_slot_counts,
                $crate::test_suite::encoding::test_encode_slots_host_into_rejects_slot_counts
            );
            run_params_test!(
                bootstrapping_standard_e2e,
                $crate::test_suite::bootstrapping::test_bootstrapping_standard_e2e
            );
            run_params_test!(
                bootstrapping_first_factor_on_raise,
                $crate::test_suite::bootstrapping::test_bootstrapping_first_factor_on_raise
            );
            run_params_test!(
                bootstrapping_evalround_e2e,
                $crate::test_suite::bootstrapping::test_bootstrapping_evalround_e2e
            );
            run_params_test!(
                bootstrapping_s2c_first_e2e,
                $crate::test_suite::bootstrapping::test_bootstrapping_s2c_first_e2e
            );
            run_test!(fold_unfold, $crate::test_suite::fold::test_fold_unfold);
            run_test!(
                fold_rejects_invalid_operands,
                $crate::test_suite::fold::test_fold_rejects_invalid_operands
            );
            run_test!(
                unfold_rejects_invalid_operands,
                $crate::test_suite::fold::test_unfold_rejects_invalid_operands
            );
            run_test!(
                functional_bootstrapping_e2e,
                $crate::test_suite::functional_bootstrapping::test_functional_bootstrapping_e2e
            );
            run_test!(
                functional_bootstrapping_non_power_of_two_e2e,
                $crate::test_suite::functional_bootstrapping::test_functional_bootstrapping_non_power_of_two_e2e
            );
            run_test!(
                functional_bootstrapping_multi_e2e,
                $crate::test_suite::functional_bootstrapping::test_functional_bootstrapping_multi_e2e
            );
            run_test!(
                functional_bootstrapping_binary_e2e,
                $crate::test_suite::functional_bootstrapping::test_functional_bootstrapping_binary_e2e
            );
            run_test!(
                mul_add_pt_into_const_zero_preserves_dst_meta,
                $crate::test_suite::mul_add::test_mul_add_pt_into_const_zero_preserves_dst_meta
            );
            run_test!(
                affine_pt_into_const_aligned,
                $crate::test_suite::affine::test_affine_pt_into_const_aligned
            );
            run_test!(
                affine_pt_into_const_zero_bias_matches_mul,
                $crate::test_suite::affine::test_affine_pt_into_const_zero_bias_matches_mul
            );
            run_test!(
                affine_pt_assign_const_aligned,
                $crate::test_suite::affine::test_affine_pt_assign_const_aligned
            );
            run_test!(
                affine_pt_into_aligned,
                $crate::test_suite::affine::test_affine_pt_into_aligned
            );
            run_test!(
                affine_pt_assign_aligned,
                $crate::test_suite::affine::test_affine_pt_assign_aligned
            );
            run_test!(mul_sub_aligned, $crate::test_suite::mul_sub::test_mul_sub_aligned);
            run_test!(
                mul_sub_unaligned_dst,
                $crate::test_suite::mul_sub::test_mul_sub_unaligned_dst
            );
            run_test!(
                mul_sub_pt_into_aligned,
                $crate::test_suite::mul_sub::test_mul_sub_pt_into_aligned
            );
            run_test!(
                mul_sub_pt_into_delta_log_delta,
                $crate::test_suite::mul_sub::test_mul_sub_pt_into_delta_log_delta
            );
            run_test!(
                mul_sub_pt_into_const_aligned,
                $crate::test_suite::mul_sub::test_mul_sub_pt_into_const_aligned
            );
            run_test!(
                mul_sub_pt_into_const_zero_preserves_dst_meta,
                $crate::test_suite::mul_sub::test_mul_sub_pt_into_const_zero_preserves_dst_meta
            );
            run_test!(
                dot_product_aligned,
                $crate::test_suite::dot_product::test_dot_product_aligned
            );
            run_test!(
                dot_product_unaligned,
                $crate::test_suite::dot_product::test_dot_product_unaligned
            );
            run_test!(
                dot_product_unaligned_b,
                $crate::test_suite::dot_product::test_dot_product_unaligned_b
            );
            run_test!(
                dot_product_delta_log_delta,
                $crate::test_suite::dot_product::test_dot_product_delta_log_delta
            );
            run_test!(
                dot_product_smaller_output,
                $crate::test_suite::dot_product::test_dot_product_smaller_output
            );
            run_test!(dot_product_lazy, $crate::test_suite::dot_product::test_dot_product_lazy);
            run_test!(
                dot_product_long_sum,
                $crate::test_suite::dot_product::test_dot_product_long_sum
            );
            run_test!(
                dot_product_non_uniform,
                $crate::test_suite::dot_product::test_dot_product_non_uniform
            );
            run_test!(
                dot_product_prepared,
                $crate::test_suite::dot_product::test_dot_product_prepared
            );
            run_test!(
                dot_product_pt_aligned,
                $crate::test_suite::dot_product::test_dot_product_pt_aligned
            );
            run_test!(
                dot_product_pt_unaligned,
                $crate::test_suite::dot_product::test_dot_product_pt_unaligned
            );
            run_test!(
                dot_product_pt_rejects_invalid_operands,
                $crate::test_suite::dot_product::test_dot_product_pt_rejects_invalid_operands
            );
            run_test!(
                dot_product_prepared_pt,
                $crate::test_suite::dot_product::test_dot_product_prepared_pt
            );
            run_test!(
                dot_product_prepared_pt_add,
                $crate::test_suite::dot_product::test_dot_product_prepared_pt_add
            );
            run_test!(
                dot_product_pt_const_aligned,
                $crate::test_suite::dot_product::test_dot_product_pt_const_aligned
            );
        }
    };
}

pub use crate::{ckks_backend_test_suite, ckks_determinism_test_suite, conjugate_invariant_determinism_test_suite};

pub mod add;
pub mod add_many;
pub mod affine;
pub mod bootstrapping;
pub mod composition;
pub mod conjugate;
pub mod copy;
pub mod determinism;
pub mod dft;
pub mod dot_product;
pub mod encoding;
pub mod encryption;
pub mod errors;
pub mod eval_mod;
pub mod fold;
pub mod functional_bootstrapping;
pub mod helpers;
pub mod imag;
pub mod inner_sum;
pub mod linear_transformation;
pub mod mul;
pub mod mul_add;
pub mod mul_pow2;
pub mod mul_sub;
pub mod neg;
pub mod paco_bootstrap;
pub mod paco_keys;
pub mod paco_lt;
pub mod paco_ops;
pub mod paco_parallel;
pub mod paco_reference;
pub(crate) mod paco_reference_model;
pub mod plaintext_slots;
pub mod polynomial_evaluation;
pub mod presets;
#[doc(hidden)]
pub mod reference_encoder;
pub mod replicated;
pub mod rotate;
pub mod round;
pub mod ship;
pub mod slots_kind;
pub mod sub;

pub mod conjugate_invariant;
/// Paired OEP conformance with caller-selected comparison backends.
pub mod parity;
