# API

`poulpy-libm` exposes CKKS operations on `Module<BE>`. Function names follow `libm`; operation methods add the `ckks_` prefix.
Every operation serves both rings: the standard ring, whose `n/2` slots are complex, and the conjugate-invariant ring, whose `n` slots are real.

## Conventions

Let:

- `D` be the input `log_delta`;
- `P(D)` and `p` be a plan's `consumed_bits(D)` and `depth()`;
- `S(D)` and `s` be a `SignComposite`'s `consumed_bits(D)` and `depth()`.

Consumed modulus is the expected `log_budget` drop.
Depth is the longest multiplicative chain.
A plan's methods are authoritative when its degree, interval, or reduction schedule changes.
The input budget must cover the stated consumption plus the headroom of the result.
An evaluation leaves `b = log_budget - P(D)` bits of budget, which are guaranteed to hold a result slot `v` with `|v| < 2^(b - 1)`.
With `M` the largest result magnitude on the plan's domain, an input with `log_budget >= P(D) + max(1, floor(log2(M)) + 2)` therefore evaluates without wrapping.
A smaller budget can wrap the result without an error: `exp` on `[0, 3]`, where `M = exp(3)` is about `20.1`, is guaranteed from `P(D) + 6` bits.

Direct unary plans expose `interval()`, `degree()`, `consumed_bits(D)`, `depth()`, and `map_plaintexts(...)`.
Composed plans expose their declared domains through accessors and provide the same cost and mapping methods.
Plan fields are private: a plan is validated once, by its constructor.
`approximation_bits()` is the fitted host-polynomial accuracy, not a guarantee on the final ciphertext.

Build plans on the host with `from_precision`, transfer their plaintexts with `map_plaintexts`, size scratch with the matching `ckks_*_tmp_bytes` method, and then evaluate.
No operation bootstraps.

## Rings

Each operation trait takes the ring `Rg` of its operands as a parameter, `Standard` by default, and each plan is built for the ring it serves.
A backend implements every trait on both rings, so a scratch query on a concrete backend names its ring, as in `CKKSExpOps::<_, Standard>::ckks_exp_tmp_bytes(&module, ...)`.
On the standard ring the sign factors are encoded at half scale, and a conjugation cleans each factor's output and restores full scale.
On the conjugate-invariant ring the slots are real, so the factors are encoded at full scale and the sign-based operations look up no conjugation key.
At the same ring degree, dense `ckks_fmax_slots` and `ckks_fmin_slots` use one more comparison stage on the conjugate-invariant ring.

## Precision tuning

`target_bits` controls the fitted polynomial error, while `max_degree` limits its cost.
`coeff_meta.log_delta()` gives the scale of prepared coefficients independently from the input ciphertext scale.
Plans used in the same circuit may use different coefficient scales.
The input ciphertext scale remains a Poulpy encoding parameter and determines the cost of ciphertext multiplications.

Increasing the target may select a higher degree, and increasing the coefficient scale may increase the modulus consumed by plaintext multiplications.
Degree, depth, and modulus consumption change discretely, so a larger target does not always change the circuit.
A smaller coefficient scale only saves modulus when a plaintext multiplication lies on the critical path.
The tabulated cost formulas assume `coeff_meta.log_delta() <= D`.
A larger coefficient scale can consume additional modulus on plaintext multiplications.
The constructed plan reports its depth and modulus cost through `depth()` and `consumed_bits(...)`.

`reduction_steps` controls exponential range reduction.
`reciprocal_iters` controls reciprocal refinement in `softmax` and `atan2`.
Public iteration counts control reciprocal, division, and square-root circuits.
`IntervalNorm::from_max` derives the normalization step count from `max`.
These parameters allow each stage to trade accuracy for modulus independently.

## Bootstrapping handoff

Libm plans do not bootstrap implicitly. Bootstrap first, then size and evaluate the
next libm operation from the refreshed ciphertext's actual metadata:

```text
D_out    = refreshed.log_delta()
required = libm_plan.consumed_bits(D_out) + headroom
refreshed.log_budget() >= required
```

`headroom` is the result headroom of the conventions above, `max(1, floor(log2(M)) + 2)` bits for a largest result magnitude `M`.
Allocate the libm destination at the full circuit/bootstrap modulus; reusing a
destination whose previous result narrowed its precision metadata can add a
destination-capacity alignment cost.

For a bootstrap that restores the input scale, `D_out` is the input `log_delta()`.
The required bootstrap output width is `D_out + required` plus any post-libm budget.
The raised modulus is the result of `BootstrappingPlan::bootstrap_k` for that output width and input scale, rounded up to Poulpy's limb width.
The plan's fitted `target_bits` is independent of bootstrapping, while its
coefficient scale and polynomial depth determine how much of the refreshed budget
the subsequent operation consumes.

## Arithmetic

The formulas below assume compatible operands at scale `D`.

| Function | Operation | Domain | Modulus | Depth |
|---|---|---|---:|---:|
| `fma` | `ckks_fma(a, b, c)` | Values fitting the CKKS capacity | `D` | `1` |
| `scalbn` | `ckks_scalbn(n, input)` | Public `i32` exponent, nonnegative for `SlotsKind::Integer` | `max(-n, 0)` bits | `0` |
| `ldexp` | `ckks_ldexp(n, input)` | Alias of `scalbn` | `max(-n, 0)` bits | `0` |

Positive power-of-two scaling consumes headroom but no modulus.
Negative scaling consumes one modulus bit per divided power of two.

## Exponential and logarithmic

| Function | Operation and plan | Prepared interval | Modulus | Depth |
|---|---|---|---:|---:|
| `exp` | `ckks_exp`, `ExpPlan` | Any finite `[a, b]` | `P(D)` | `p` |
| `exp2` | `ckks_exp2`, `Exp2Plan` | Any finite `[a, b]` | `P(D)` | `p` |
| `exp10` | `ckks_exp10`, `Exp10Plan` | Any finite `[a, b]` | `P(D)` | `p` |
| `expm1` | `ckks_expm1`, `Expm1Plan` | Any finite `[a, b]` | `P(D)` | `p` |
| `log` | `ckks_log`, `LogPlan` | `0 < a < b` | `P(D)` | `p` |
| `log2` | `ckks_log2`, `Log2Plan` | `0 < a < b` | `P(D)` | `p` |
| `log10` | `ckks_log10`, `Log10Plan` | `0 < a < b` | `P(D)` | `p` |
| `log1p` | `ckks_log1p`, `Log1pPlan` | `-1 < a < b` | `P(D)` | `p` |

The exponential plans fit a polynomial for the reduced argument.
Each reconstruction step squares the result for `ckks_exp`, `ckks_exp2`, and `ckks_exp10`.
For `ckks_expm1`, each reconstruction step replaces `v` with `v * (v + 2)`.
Their cost is `approximation().consumed_bits(D) + reduction_steps() * approximation().output_log_delta(D)`.
Their depth is the polynomial depth plus `reduction_steps()`.
Logarithms use one fixed-domain polynomial and do not perform automatic range reduction.

## Powers and roots

| Function | Operation and plan | Domain | Modulus | Depth |
|---|---|---|---:|---:|
| `pow` | `ckks_pow`, `PowPlan` | Positive prepared base interval; prepared exponent interval | `plan.consumed_bits(Db, De)` | `plan.depth()` |
| `powi` | `ckks_powi(e, input)` | Public `u32` exponent | `M(e) * D` | `M(e)` |
| `sqrt` | `ckks_sqrt(r, x, in_half)` | `0 < x < 3^(1/3)` | `(2r + 1)D` | `2r + 1` |
| `cbrt` | `ckks_cbrt`, `CbrtPlan` | Any finite prepared `[a, b]` | `P(D)` | `p` |
| `hypot` | `ckks_hypot`, `HypotPlan` | `x_interval` and `y_interval` | `plan.consumed_bits(D)` | `plan.depth()` |

For `pow`, with log plan `L` and exponential plan `E`, the cost is `L(Db) + max(Db, De) + E(min(Db, De))`; the depth is `l + 1 + e`.

For `powi`, `M(0) = M(1) = 0`; otherwise `M(e) = floor(log2(e)) + popcount(e) - 1`.
Negative integer exponents use a reciprocal explicitly; `ckks_powi` accepts only non-negative exponents.

`ckks_sqrt` uses `x` as the initial inverse-square-root estimate.
`in_half` must encode `x / 2` at the same scale and at least the same budget.
The self-seeded Newton iteration converges to the positive inverse square root for `0 < x < 3^(1/3)`.
Condition larger inputs toward `1` first (public power-of-two scaling or normalization) or drive `ckks_rsqrt_assign` directly with a chosen seed.
There is no runtime guard on this bound.

## Trigonometric

| Function | Operation and plan | Prepared interval | Modulus | Depth |
|---|---|---|---:|---:|
| `sin` | `ckks_sin`, `SinPlan` | Any finite `[a, b]` | `P(D)` | `p` |
| `cos` | `ckks_cos`, `CosPlan` | Any finite `[a, b]` | `P(D)` | `p` |
| `sincos` | `ckks_sincos`, `SinPlan` + `CosPlan` | Intersection of both intervals | Per output plan | Maximum output depth |
| `tan` | `ckks_tan`, `TanPlan` | `-pi/2 < a < b < pi/2` | `P(D)` | `p` |
| `asin` | `ckks_asin`, `AsinPlan` | `-1 <= a < b <= 1` | `P(D)` | `p` |
| `acos` | `ckks_acos`, `AcosPlan` | `-1 <= a < b <= 1` | `P(D)` | `p` |
| `atan` | `ckks_atan`, `AtanPlan` | Any finite `[a, b]` | `P(D)` | `p` |
| `atan2` | `ckks_atan2(y, x)`, `Atan2Plan` | Away from both axes; see below | `plan.consumed_bits(D)` | `plan.depth()` |

`sin` and `cos` do not perform periodic reduction.
`tan` covers one continuous branch.

For `atan2`, the plan requires `plan.sign_gap() <= |x|, |y| <= plan.input_bound()` and `|y / x| <= plan.ratio_bound()`.
With reciprocal iterations `r`, atan cost `A(D)`, sign cost `S(D)`, and optional normalization cost `N`, the total is `N + S(D) + (r + 4)D + A(D)`.
The normalization cost is `plan.coeff_log_delta()` when enabled and zero otherwise.

## Hyperbolic and error functions

| Function | Operation and plan | Prepared interval | Modulus | Depth |
|---|---|---|---:|---:|
| `sinh` | `ckks_sinh`, `SinhPlan` | Any finite `[a, b]` | `P(D)` | `p` |
| `cosh` | `ckks_cosh`, `CoshPlan` | Any finite `[a, b]` | `P(D)` | `p` |
| `tanh` | `ckks_tanh`, `TanhPlan` | Any finite `[a, b]` | `P(D)` | `p` |
| `asinh` | `ckks_asinh`, `AsinhPlan` | Any finite `[a, b]` | `P(D)` | `p` |
| `acosh` | `ckks_acosh`, `AcoshPlan` | `1 <= a < b` | `P(D)` | `p` |
| `atanh` | `ckks_atanh`, `AtanhPlan` | `-1 < a < b < 1` | `P(D)` | `p` |
| `erf` | `ckks_erf`, `ErfPlan` | Any finite `[a, b]` | `P(D)` | `p` |
| `erfc` | `ckks_erfc`, `ErfcPlan` | Any finite `[a, b]` | `P(D)` | `p` |

## Gamma and Bessel functions

| Function | Operation and plan | Prepared interval | Modulus | Depth |
|---|---|---|---:|---:|
| `tgamma` | `ckks_tgamma`, `TgammaPlan` | `0 < a < b` | `P(D)` | `p` |
| `lgamma` | `ckks_lgamma`, `LgammaPlan` | `0 < a < b` | `P(D)` | `p` |
| `j0` | `ckks_j0`, `J0Plan` | Any finite `[a, b]` | `P(D)` | `p` |
| `j1` | `ckks_j1`, `J1Plan` | Any finite `[a, b]` | `P(D)` | `p` |
| `jn` | `ckks_jn`, `JnPlan` | Any finite `[a, b]`; public `i32` order | `P(D)` | `p` |
| `y0` | `ckks_y0`, `Y0Plan` | `0 < a < b` | `P(D)` | `p` |
| `y1` | `ckks_y1`, `Y1Plan` | `0 < a < b` | `P(D)` | `p` |
| `yn` | `ckks_yn`, `YnPlan` | `0 < a < b`; public `i32` order | `P(D)` | `p` |

Gamma is deliberately restricted to a positive continuous interval.
The implementation does not cross poles or emulate `libm`'s IEEE edge behavior.

## Comparison

These operations use a smooth composite approximation of `sign`.
Every value sent to that approximation must lie in `[-1, 1]` and outside its fitted gap.
They do not reproduce NaN, signed-zero, or exact-equality semantics.

| Function | Operation | Sign input | Modulus | Depth |
|---|---|---|---:|---:|
| `fabs` | `ckks_fabs(x)` | `x` | `S(D) + D` | `s + 1` |
| `fdim` | `ckks_fdim(a, b)` | `a - b` | `S(D) + D + 1` | `s + 1` |
| `copysign` | `ckks_copysign(x, y)` | `x` and `y` | `S(D) + 2D` | `s + 2` |
| `fmax` | `ckks_fmax(a, b)` | `a - b` | `S(D) + D + 1` | `s + 1` |
| `fmin` | `ckks_fmin(a, b)` | `a - b` | `S(D) + D + 1` | `s + 1` |

`ckks_fmax` and `ckks_fmin` take a ciphertext or a plaintext `b`; a plaintext bound uses a scale compatible with `a` and enters only the difference, `ckks_fmax` computing `a + step(b - a) * (b - a)` with sign input `b - a`.

## CKKS support operations

These operations have no direct `libm` equivalent but complete the public function layer.

### Reciprocal and normalization

| Operation | Domain | Modulus | Depth |
|---|---|---:|---:|
| `ckks_goldschmidt_division_assign` | `0 < x < 2` | `(r + 1)D` | `r + 1` |
| `ckks_inverse_positive_domain_assign` | Alias of Goldschmidt | `(r + 1)D` | `r + 1` |
| `ckks_inverse_negative_domain_assign` | `-2 < x < 0` | `(r + 1)D` | `r + 1` |
| `ckks_inverse_full_domain_assign` | `[-1, -tau] ∪ [tau, 1]` | `S(D) + (r + 3)D` | `s + r + 3` |
| `ckks_rsqrt_assign` | Positive `x` with a seed `y` such that `0 < x * y^2 < 3` | `2rD` | `2r` |
| `ckks_div(r, a, b)` | `0 < b < 2` | `(r + 2)D` | `r + 2` |
| `ckks_interval_normalization_assign` | Prepared `[-max, max]` | `2nD` | `2n` |

Here `r` is the fixed iteration count, `tau` is the sign-composite gap, and `n` is the count returned by `IntervalNorm::steps()`.
For positive `x` and a positive seed `y` with `0 < x * y^2 < 3`, the Newton iteration in `ckks_rsqrt_assign` converges to `1/sqrt(x)`.
There is no runtime guard on this bound.
Interval normalization writes both the compressed value and its per-slot factor; it is not applied implicitly.

### Predicates and selection

| Operation | Modulus | Depth |
|---|---:|---:|
| `ckks_sign`, `ckks_cmp` | `S(D)` | `s` |
| `ckks_step`, `ckks_gt`, `ckks_ge`, `ckks_lt`, `ckks_le` | `S(D) + 1` | `s` |
| `ckks_indicator`, `ckks_eq` | `S(D) + D + 2` | `s + 1` |
| `ckks_select` | `D` | `1` |
| `ckks_clamp` | `2(S(D) + D + 1)` | `2(s + 1)` |

Equality and ordering are smooth masks.
The output scale of `ckks_indicator` and `ckks_eq` is `D + 1`.
`gt` equals `ge`, and `lt` equals `le`, because exact branching is unavailable in approximate CKKS.

### Packed operations

For `L = log2(slots)` on dense packing, `slots` being `n/2` on the standard ring and `n` on the conjugate-invariant ring:

| Operation | Domain | Modulus | Depth |
|---|---|---:|---:|
| `ckks_sum_slots` | Dense slots | `0` | `0` |
| `ckks_fmax_slots`, `ckks_fmin_slots` | Pairwise differences in the sign domain | `L(S(D) + D + 1)` | `L(s + 1)` |
| `ckks_softmax` | Dense slots in `plan.input_interval()` | `plan.consumed_bits(D)` | `plan.depth()` |

`SoftmaxPlan` includes the exponential approximation, slot count, and fixed Goldschmidt schedule.
Its cost is `exp().consumed_bits(D) + (reciprocal_iters() + 4)D`.

The three packed operations rotate by `1, 2, 4, ...` slots.
`ckks_sum_slots_galois_elements` lists the Galois elements of the rotation keys they look up, which the caller's key source must answer.
On the standard ring `ckks_fmax_slots` and `ckks_fmin_slots` also look up the conjugation key, Galois element `-1`, in the same source.

## Approximation API

`minimax`, `minimax_with`, `degree_for_precision`, and `precision_at_depth` build host polynomials.
`PolynomialApproximation::from_polynomial` prepares a Poulpy BSGS polynomial and its interval map.
`ckks_polynomial_approximation_eval` evaluates that plan with cost `plan.consumed_bits(D)` and depth `plan.depth()`.

See the generated Rust documentation for complete generic bounds and argument types.
