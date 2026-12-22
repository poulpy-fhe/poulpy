#!/usr/bin/env bash
# Compile separately, then run a backend's native or bounded emulation suite.
set -euo pipefail

stage=${1:?expected build, filters or test}
backend=${2:?expected avx or avx512}
mode=${3:?expected native or emulated}
# Optional `blas`: run only the BLAS tests AVX-512 emulation keeps, with a budget of their own.
group=${4:-}
case "$stage" in build|filters|test) ;; *) echo "Invalid stage: $stage" >&2; exit 2 ;; esac
case "$group" in ''|blas) ;; *) echo "Invalid test group: $group" >&2; exit 2 ;; esac
case "$backend" in
  avx) features=enable-avx,enable-rayon,enable-poseidon2,enable-capture-tests ;;
  avx512) features=enable-ifma,enable-rayon,enable-poseidon2,enable-capture-tests ;;
  *) echo "Invalid backend: $backend" >&2; exit 2 ;;
esac
case "$mode" in
  native) features+=,enable-ckks,enable-bin-fhe,enable-blas,enable-gbfv; unset POULPY_TEST_EMULATED ;;
  emulated)
    export POULPY_TEST_EMULATED=1
    # One AVX-512 binary serves the contracts and the `blas` group.
    if [[ "$backend" == avx512 ]]; then features+=,enable-ckks,enable-blas; fi ;;
  *) echo "Invalid execution mode: $mode" >&2; exit 2 ;;
esac

command=(cargo test -p "poulpy-cpu-$backend" --lib --profile ci --features "$features")
# The determinism fixtures need CKKS, which only the native feature set enables for AVX.
if [[ "$mode" == native ]]; then command+=(--test determinism); fi
if [[ "$stage" == build ]]; then
  "${command[@]}" --no-run
  exit
fi

filters=()
# Full names of the tests deselected with `--exact`, each asserted to exist before the run.
skipped=()
# Native AVX retains its full unit suite. The GBFV backend suite of each type runs without its
# multi-second compositions, about 200 of its 240 test-seconds over the four types, which would push
# the lane past its budget on a slow runner; their models run on the portable and oracle lanes and
# their bits against portable in the AVX GBFV parity. The refusals, the queries and every other model
# test run here. AVX-512 retains all existing contracts.
if [[ "$group" == blas ]]; then
  # Each serial AVX-512/IFMA type once, through its f64 parity; native runs every BLAS test with the contracts.
  # The Rayon twins run the same kernels, which the contracts step covers, and would exceed the emulated budget.
  filters=(blas_parity --skip ::concurrency --skip rayon --skip _quad --skip _rank2 --skip _base2k54 --skip _n32)
elif [[ "$backend" == avx512 || "$mode" == emulated ]]; then
  filters=(tests::prng_parity:: test_vec_znx test_mat_znx test_scalar_znx test_svp test_vmp test_convolution test_cnv test_word_compat
    test_transfer raw_transform_matches_contract core_parity core_encryption glwe_copy
    conjugate_invariant_embed_convolution test_znx_normalize test_b_to_znx128_ifma bound_extremes split_parity
    test_gglwe_product_digits_strided gadget_product_rejects kernels_reject_out_of_bounds_shapes tests::vhe::)
  if [[ "$mode" == native ]]; then
    filters+=(ckks_parity bin_fhe_parity gbfv_parity blas_tests prepared_tensor_tests finish_matches_composition_edges determinism
      idft_normalize_parity one_pass_parity relinearize_tests small_bootstrapping_presets)
  else
    # The bootstrap-degree parity cases, at n = 2^16, run natively only.
    filters+=(--skip ::ntt_n --skip _full_degree)
    if [[ "$backend" == avx512 ]]; then
      # Large-ring kernel paths have focused cases; exhaustive sweeps remain native.
      filters+=(core_emulated_tensor one_pass_parity::ifma_fallback one_pass_parity::ifma_rayon_fallback
        one_pass_parity::ntt4x30_fallback one_pass_parity::ntt4x30_rayon_fallback
        --skip core_parity_ntt4x30_fused --skip core_parity_ntt4x30_rayon_fused
        --skip core_parity_ntt3x42_ifma_fused --skip core_parity_ntt3x42_ifma_rayon_fused
        --skip ::vec_znx_dft_large --skip _streaming)
    fi
  fi
fi
if [[ "$backend" == avx && "$mode" == native && -z "$group" ]]; then
  for suite in gbfv_fft64avx gbfv_ntt4x30avx gbfv_fft64avxrayon gbfv_ntt4x30avxrayon; do
    for test in gbfv_linear_transformation_eval gbfv_linear_transformation_eval_slot_to_coeff \
      gbfv_linear_transformation_encode_host_slot_to_coeff gbfv_bootstrap_steps gbfv_bootstrap_levels \
      gbfv_bootstrap_one_slot gbfv_bootstrap_field_lut_symmetry gbfv_bootstrapping_calibration_one_seed \
      gbfv_eval_poly_level_drop gbfv_bootstrap_ring_t_square_generator gbfv_bootstrap_field_lifted; do
      skipped+=("tests::gbfv_tests::$suite::$test")
    done
  done
  filters=(--exact)
  for test in "${skipped[@]}"; do filters+=(--skip "$test"); done
fi

# One libtest argument per line, for runners of prebuilt test binaries.
if [[ "$stage" == filters ]]; then
  if [[ ${#filters[@]} -gt 0 ]]; then printf '%s\n' "${filters[@]}"; fi
  exit 0
fi

execution_seconds=480
# AVX-512 SDE also runs arbitrary-bit gadget and summed-product parity sweeps, and
# the native suites run the large-ring one-pass and fused parity cases. Hosted runners
# differ in speed by up to a factor of two, so every main suite gets 720 seconds.
# The `blas` group keeps its own budget.
if [[ -z "$group" ]]; then
  execution_seconds=720
fi

if [[ "$backend" == avx && -z "$group" ]]; then
  "${command[@]}" -- --list --format terse "${filters[@]}" | bash .github/scripts/check-hal-suites.sh 4
fi

if [[ ${#skipped[@]} -gt 0 ]]; then
  listed=$("${command[@]}" -- --list --format terse | sed -n 's/: test$//p')
  matched=$(grep -cxFf <(printf '%s\n' "${skipped[@]}") <<< "$listed" || true)
  if [[ "$matched" != "${#skipped[@]}" ]]; then
    echo "::error::$matched of the ${#skipped[@]} deselected tests exist: update the names." >&2
    exit 1
  fi
fi

echo "Running $backend $mode ${group:+$group }tests ($execution_seconds-second execution budget; compilation is separate)."
if timeout --signal=TERM --kill-after=10s "${execution_seconds}s" "${command[@]}" -- "${filters[@]}" \
  --test-threads=2 -Z unstable-options --report-time; then
  exit 0
else
  status=$?
  if [[ "$status" == 124 || "$status" == 137 ]]; then
    echo "::error::Backend tests exceeded the execution budget or were forcibly terminated."
  fi
  exit "$status"
fi
