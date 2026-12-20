#!/usr/bin/env bash
# Check the selected libtest list before sharding. Each enabled backend type
# registers one test for each of these contracts.
set -euo pipefail

expected=$1
selected=$(cat)
for suite in tests::prng_parity:: ::test_vec_znx_big_normalize_carry tests::vhe::.*::test_capture_standard; do
  count=$(grep -c "$suite.*: test$" <<< "$selected" || true)
  if [[ "$count" != "$expected" ]]; then
    echo "::error::Expected $expected tests matching $suite, got $count"
    exit 1
  fi
done
