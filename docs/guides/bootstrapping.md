# Bootstrapping in Poulpy

This document describes how Poulpy refreshes the homomorphic budget of a CKKS ciphertext.
It covers the C2S-first and S2C-first pipelines, the modulus raise, budget accounting, optional techniques, parameters, and keys.

## Overview

Given a ciphertext whose homomorphic budget has been consumed down to a small modulus, bootstrapping produces a ciphertext encrypting the same plaintext at a larger modulus, regaining budget.

The C2S-first pipeline is

```text
ModUp ─► CoeffsToSlots ─► EvalMod ─► SlotsToCoeffs
```

The slim S2C-first pipeline moves SlotsToCoeffs below the modulus raise:

```text
SlotsToCoeffs ─► ModUp ─► CoeffsToSlots ─► EvalMod
```

ModUp is the modulus raise, provided by the bootstrapping trait (`CKKSBootstrappingOps`).
CoeffsToSlots and SlotsToCoeffs are the homomorphic DFT (`CKKSDFTOps`), a chain of linear transformations over the slots (see [linear_transformation.md](linear_transformation.md)); EvalMod is homomorphic `x mod 1`, a polynomial evaluation (`CKKSEvalModOps`, see [polynomial_evaluation.md](polynomial_evaluation.md)).

The engine follows the usual `api` / `oep` / `reference` / `delegates` split.
A ready-made orchestrator, `ckks_bootstrap`, runs the whole refresh from a compiled `BootstrappingContextPrepared` and a prepared `BootstrappingKeys`; [a fold](#batches) packs batches for it.
Backends select the pipeline through `CKKSBootstrappingImpl` (`impl_ckks_bootstrapping_reference_full!`), which also covers ModUp and functional bootstrapping, and `test_bootstrapping_parity` compares an override against a reference backend.
The individual stages stay public, so a caller can assemble a custom pipeline instead.
The end-to-end tests drive the orchestrator through every pipeline.

## The integer wrap-around

A CKKS ciphertext at modulus `q` encrypts a message `m` at scale `Δ = 2^log_delta`, so its plaintext polynomial is `Δ·m(X)`.
Decryption recovers that value only modulo `q`: the inner product of the ciphertext with the secret key is `Δ·m(X) + q·I(X)`, where `I(X)` is an unknown integer polynomial, that needs to be removed to preserve the plaintext.

Normalizing by `q` turns `q·I + Δ·m` into `I + Δ·m/q`, and `mod 1` removes the integer `I`, leaving `Δ·m/q`; scaling back by `q` returns `Δ·m` at the wide modulus.
That homomorphic `x mod 1` is what EvalMod approximates.

The wrap-around `q·I(X)` lives in the **coefficients** of the plaintext, while EvalMod evaluates a polynomial on the **slots**.
The homomorphic DFT bridges the two: CoeffsToSlots moves the coefficients into the slots so the reduction can be applied slot-wise, and SlotsToCoeffs moves the cleaned values back.

## ModUp

ModUp raises the ciphertext modulus from `q = 2^k_small` to the wider bootstrap modulus `2^k_large`.
In the base-`2^K` representation this is a digit shift with no arithmetic: it MSB-aligns the source into the wide ciphertext (`glwe_copy`, leaving the new low-order limbs zero), then shifts the digits down (`glwe_rsh_assign`).
The raised-from modulus `q` becomes an explicit, un-reduced multiple `I(X)·q` in the `[0, 2^k_large)` window, which EvalMod later removes.
The shift stops `scale_up` bits short of the natural magnitude `k_large − k_small`, a lift fused into the raise: the value is multiplied by `2^scale_up` and `log_delta` grows by `scale_up`, so the message lands at the plan's working scale while the encoded value is unchanged.
The headroom now spans the full raised modulus, so `log_budget = k_large − log_delta`.

`ckks_mod_raise` then relabels the ciphertext by the message ratio, adding `log_msg_ratio` to `log_delta`: this free division reinterprets `q·I + Δ·m` as `I + m·Δ/q`, separating the integer part `I` from the residue.
The message ratio is `q/Δ = 2^log_msg_ratio`, the bit gap between the payload and the integer part.

### Sparse-secret encapsulation

The size of the wrap-around `I` is governed by the Hamming weight of the secret key, so under a dense key it can be large, forcing EvalMod to cover a wide interval.
Sparse-secret encapsulation bounds it instead by the weight of a small *ephemeral* sparse secret: the pipeline key-switches the ciphertext from the dense secret to the sparse one *before* ModUp and back *after*,

```text
denseToSparse ─► ModUp ─► sparseToDense
```

so `I·q` stays small and EvalMod can use a much smaller interval `K` with negligible failure probability ([eprint 2022/024](https://eprint.iacr.org/2022/024)).
The raise and the switch back can be one key switch: a `sparseToDense` key whose rows sit `k_offset` bits lower (`GGLWEInfos::k_offset` in `poulpy-core`) lowers its input by that many bits as it switches it, integer part `I` included.
Its rows then cover only the bits the raised ciphertext fills at the bottom of the raised width (`BootstrappingPlan::raised_window`), not the whole width: at `N = 2^16` the presets' key drops from 7 rows of 208-bit digits (231 MiB) to one row of 104 bits (29 MiB).
A raise whose shift exceeds the key's offset first shifts its input by the difference, inside the key's window, as S2C-first does for its narrower inputs.
It is selected by the bootstrapping recipe through `BootstrappingTechniques::sparse_secret_encapsulation`, whose Hamming weight must be chosen together with EvalMod's interval.
`BootstrappingKeysLayout::encapsulation` contains only the two physical key-switch layouts; key generation rejects its presence or absence when it disagrees with the compiled recipe, and execution likewise rejects a mismatched key set.
The generated keys remain part of the key bundle, while the public Hamming-weight parameter is retained by the otherwise secret-independent `BootstrappingPlan`/`BootstrappingContextPrepared`.

## The homomorphic DFT (CoeffsToSlots / SlotsToCoeffs)

CKKS packs `m` complex slots into the `n` coefficients of a plaintext polynomial through a negacyclic DFT.
CoeffsToSlots is that map applied homomorphically (a homomorphic encoding, the IDFT) and SlotsToCoeffs is its inverse (a homomorphic decoding, the DFT).
Each is a linear map over the slots, factored — as an FFT is — into a chain of sparse factor matrices, every factor evaluated as one matrix-vector product over the slots via the baby-step/giant-step diagonal method of [linear_transformation.md](linear_transformation.md).
The factorization schedule is caller-chosen: each entry is one factor matrix and gives how many radix-2 layers it merges, so their sum is `log_slots`.

Bootstrapping uses the **split real/imaginary** format.
CoeffsToSlots returns the real and imaginary coefficient halves as two separate real-slot ciphertexts, so EvalMod can reduce each one independently, and SlotsToCoeffs recombines them.
The split forward transform also applies the automorphism for Galois element `−1` (conjugation) to separate the two halves; key generation includes it among the rotation keys.

Scale accounting is implicit.
Poulpy's torus plaintext-multiply already realigns its result to the input `log_delta` through its `cnv_offset`, so the rescale is folded into each linear-transform evaluation: the transform is simply one prepared linear transformation per factor, chained, with no explicit rescale between factors.
Each factor consumes its per-factor `log_delta` of budget, so the whole transform consumes `num_factors × factor_log_delta` bits.
Two constant scalings ride along the matrices for free. CoeffsToSlots is pre-scaled by `EvalModPlan::input_scaling`, `1/K` for every EvalMod type but `CompactCos`, which takes a gain of about `0.94` on top. C2S-first uses `2^log_msg_ratio` on its final SlotsToCoeffs; S2C-first uses `1/2` on its initial SlotsToCoeffs to cancel the real/imaginary split.

## EvalMod

EvalMod is the homomorphic `x mod 1`, the pipeline's only non-linear stage.
No low-degree polynomial computes `mod`, so EvalMod approximates it with a **periodic** function `f` whose period matches `q`: periodicity collapses every `I·q`, so `f(I·q + Δ·m)` depends on `m` alone.
Because `f` is only locally linear in `m`, it can be post-composed with its inverse `f⁻¹` (the arcsine for the trigonometric families) to recover a value linear in `m` across the whole interval.

Six approximations are available, selected by `EvalModType`.
`CosHK` is a discrete cosine fit (the Han & Ki method) that is best for a small interval `K`; `CosHKEven` fits it in a centred variable so the base polynomial is even, and is the variant most presets use; `CompactCos` is a fixed even fit of degree 32, for `K = 16` and a message ratio of 13 bits only, whose base takes six ciphertext products where that of the presets' `CosHKEven` takes nine; `SinCheby` and `CosCheby` are continuous Chebyshev fits, with `CosCheby` overtaking `CosHK` as `K` grows; `ExpCmplx` is the complex exponential.

The evaluation has up to three sub-stages.

1. **Base polynomial.** A baby-step/giant-step evaluation (see [polynomial_evaluation.md](polynomial_evaluation.md)), or the fixed program of products of `CompactCos`, of `f` over the reduced range `[−K/2^r, K/2^r]`, where `K = f_mod_interval` and `r = f_mod_log_interval_reduction`.
2. **Range extension.** `r` doubling steps (`cos 2θ = 2cos²θ − 1` for the cosine families, `exp 2θ = (exp θ)²` for the complex one) extend the reduced range back to `[−K, K]`, trading multiplicative depth for a cheaper low-degree base polynomial. These squarings use the tensor (relinearization) key.
3. **Inverse.** An optional `f⁻¹` post-composition that linearizes the result in `m`.

EvalMod runs at its own scale.
`ckks_eval_mod` raises the ciphertext to `f_mod_log_delta` on entry and restores the input scale on exit — a budget-neutral reinterpretation — so its `ct × ct` chain keeps more precision than the message scale alone would allow.

## The steps

`ckks_bootstrap` and `ckks_functional_bootstrap` are compositions of steps, and each step runs alone on the same context and keys. The plan decides how a step runs (real slots, EvalMod on the standard or the conjugate-invariant ring, a bypass); a flavor is never a separate method.

| Step | Call | Notes |
|---|---|---|
| SlotsToCoeffs | `ckks_slots_to_coeffs_assign(ct, &run, keys, scratch)` | any `Standard` `CKKSDFTFactors`, `BootstrappingRun` included, which labels the output that ends a C2S-first bootstrap |
| ModRaise | `ckks_mod_raise(res, a, &run, keys, scratch)` | `a` is clobbered by a C2S-first lift and the dense-to-sparse switch, and only read without them; `ctx`, `ctx.mod_raise()` also serve, and `plan.mod_raise()` on a plan that leaves no CoeffsToSlots factor to the raise |
| CoeffsToSlots | `ckks_coeffs_to_slots_assign(ct, &run, keys, scratch)` | leaves the slot label Complex; a run or `&bypass` leaves half a `Standard` encode, which the split of the next step or the composer doubles |
| EvalMod | `ckks_bootstrap_eval_mod(res, a, &run, keys, scratch)` | real slots, split halves, or the conjugate-invariant ring, by the plan and the slots of the message |
| EvalLut | `ckks_eval_lut(res, a, &run, luts, keys, scratch)` | `res` is a slice, one output per LUT |

`ckks_mod_raise` uses `a` as working storage: a composition does not read it again, so writing it saves a ciphertext of scratch and a copy. After a success its content is unspecified, so pass a copy if you need `a` again. A refusal leaves it unchanged for a retry. EvalMod and EvalLut only read `a`.

Each has its `_tmp_bytes`, and a step refuses a short arena, a wrong operand, a key that does not cover it or a missing budget before it writes `res`. `ckks_bootstrap_eval_mod` and `ckks_eval_lut` remove the guard bits of the plan; only a bypass leaves them to the composer.
`EvalModCIPrepared` implements no `CKKSEvalModInfos`: EvalMod on the conjugate-invariant ring runs through a run, not through its compiled part alone.

A composition stamps nothing, except the EvalRound+ add-back below, which ends with the run's `stamp_eval_mod_output`. The transforms overwrite the label and the raise relabels the scale, so `ctx.run(meta)` binds the labels of the message to the compiled plan and the steps read them there. It takes the metadata, not a ciphertext: the raise clobbers its input, and a composer may state a message kind the label does not carry. `BootstrappingContextPrepared` itself takes no SlotsToCoeffs, EvalMod or EvalLut, so forgetting the run does not compile.

The S2C-first bootstrap composed by hand:

```rust
let run = ctx.run(input.meta());
module.ckks_double_into(&mut coeffs, &input, s)?;
module.ckks_slots_to_coeffs_assign(&mut coeffs, &run, &keys, s)?;
module.ckks_mod_raise(&mut raised, &mut coeffs, &run, &keys, s)?;
module.ckks_coeffs_to_slots_assign(&mut raised, &run, &keys, s)?;
module.ckks_bootstrap_eval_mod(&mut res, &raised, &run, &keys, s)?;
```

C2S-first copies `input` into `coeffs`, skips the SlotsToCoeffs above the raise, and ends in `module.ckks_slots_to_coeffs_assign(&mut res, &run, &keys, s)?`.

Under a bypass (EvalRound+), `ckks_bootstrap_eval_mod` returns `EvalMod(x) - K·x`, on every route, with its working label and the guard bits still on. The caller copies the raised ciphertext before CoeffsToSlots, runs the bypass on the copy (`ckks_coeffs_to_slots_assign(&mut z_hp, &bypass, ..)`, `bypass` from `run.bypass()`), doubles it (`ckks_mul_pow2_assign(1, ..)`), adds the step's output, and last calls `run.stamp_eval_mod_output(op, &mut res)?`, `op` naming the composition in its refusal: removing the guard bits earlier lowers `k` and changes the bits of the conjugate-invariant route. `ckks_eval_lut` removes the guard bits itself, before its exponential, runs no bypass and refuses a plan with one, as `with_functional_bootstrap` does: on a real message of an S2C-first plan it reads the real part alone.

A view stands in for a matrix wherever a step takes one, since the transforms read `CKKSDFTFactors`. `ctx.masked(&mask)` holds the CoeffsToSlots factors with the last one times a slot-wise selection, from `BootstrappingContextPrepared::coeffs_mask`, so the coefficients it leaves out are zero before EvalMod, at no level:

```rust
let run = ctx.run(GLWEPlaintextMeta { slots: SlotsKind::Real, ..input.meta() });
module.ckks_mod_raise(&mut z, &mut coeffs, &run, &keys, s)?;
module.ckks_coeffs_to_slots_assign(&mut z, &ctx.masked(&mask)?, &keys, s)?;
module.ckks_bootstrap_eval_mod(&mut res, &z, &run, &keys, s)?;
```

Coefficients `p` and `N/2 + p` share a real slot, in its real and imaginary parts: the selection keeps one of them, the second through a factor `-i`, and the slot gives it back as coefficient `p` of the next SlotsToCoeffs.

A mask takes an identity S2C-first context with EvalMod on the standard ring and without EvalRound+: `coeffs_mask` and `masked` refuse any other, as the unmasked bypass of EvalRound+ would add the dropped coefficients back. `masked` also refuses a mask of another CoeffsToSlots plan, even on the same schedule: a mask carries the scaling and the scale of the plan it was built from.

`merged_s2c_factor` folds a product into the last SlotsToCoeffs factor, which runs after `ctx.slots_to_coeffs().head()`, the view of every factor but the last. Before that factor, slot block `B` holds the sub-transform of the coefficients of index `bitrev(B)` modulo the block count, so scaling the columns of block `B` by the slots of a kernel `K_r` multiplies that coset by `K_r`. The factor keeps its diagonals and its rotation keys, and the product costs no level. The block count, `2^depth` of the factor, bounds the cosets (`merged_s2c_cosets`).

A real-slot bootstrap of plaintexts in `Z[X^g]` needs fewer slots than the ring (`with_log_gap`). Its sparse secret lies in that subring, so after the dense-to-sparse switch the coefficients at multiples of `g` decrypt on their own. The raise keeps those only, for free: the overflow then lies in the subring, the first factor still runs on the small ciphertext, and the transforms act on `N/2g` slots with no trace. A key under that secret splits into `g` RLWE samples of degree `N/g`, so its modulus is bounded at that degree, and a preset refuses a gap without a bound.

A plan on fewer slots than the ring needs that gap: with none, no projection and no trace keep the overflow in the subring, and it is not an integer after CoeffsToSlots. `generate_keys` refuses transforms that do not fill `N/2g` slots, and `ckks_bootstrap` and `ckks_functional_bootstrap` an input of another degree. `compile` checks only that they fit its module, whose degree may exceed `N`.

## Scale and budget chain

A ciphertext enters at the input modulus `2^log_modulus_in` carrying `Δ·m` with `log_msg_ratio` bits of headroom, and leaves at the output modulus `2^k_out` carrying the same `Δ·m` with a much larger budget. Both pipelines restore the input scale automatically.
For C2S-first, the budget is tracked as follows.

| After stage | `log_budget` |
| --- | --- |
| Input | `log_msg_ratio` |
| ModUp | `k_boot − f_mod_log_delta` |
| CoeffsToSlots | previous `−` `coeffs_to_slots.consumed_bits()` |
| EvalMod | previous `−` `eval_mod.consumed_bits()` |
| SlotsToCoeffs | previous `−` `slots_to_coeffs.consumed_bits()` |
| Return to input scale | unchanged; `k` decreases by `f_mod_log_delta − log_delta` |

The total circuit cost is

```text
consumed_bits = pre_mod_up_consumed_bits()
              + post_mod_up_consumed_bits()
```

S2C-first places SlotsToCoeffs at the bottom of the input modulus. CoeffsToSlots and EvalMod consume the top of the raised modulus. The plan exposes both sides directly:

```text
k_in   = plan.input_k(log_modulus_in)
k_boot = plan.bootstrap_k(k_out, log_delta)
```

`k_out` is the desired output torus width at the input scale `log_delta`, before limb rounding. C2S-first includes the extra working width needed to restore that scale at the end of the pipeline.

EvalMod is charged at the scale it runs (`f_mod_log_delta`), not the message scale; the surrounding set-scale round-trip is budget-neutral and does not enter the total.

## Functional bootstrapping

Functional bootstrapping replaces the final identity refresh with a lookup table.
`EncodedLut::general` interpolates exactly `p` entries with degree `p - 1`, for any table length `p >= 2`.
Inputs contain integer messages `m`; the result is `table[m mod p]`, including for negative messages.
Configure the plan with `plan.with_functional_bootstrap(&lut)?` before compiling the context.
The initial SlotsToCoeffs transform includes the normalization to phase `m/p`.
The input contract is:

```text
ct_in.log_budget() - slots_to_coeffs.consumed_bits() = ceil(log2(p))
```

The output scale is `ct_in.log_delta() + ceil(log2(p))`.
Use `BootstrappingPlan::functional_bootstrap_k` to size the raised ciphertext for a desired output width, then round that width to whole limbs if necessary.
LUTs are encoded on the host and uploaded once with `EncodedLut::transfer_to`.

General LUTs use trigonometric Hermite interpolation on the unit circle.
They therefore require an S2C-first recipe whose EvalMod type is `ExpCmplx` with `scaling = 2π`.
`ckks_functional_bootstrap` takes a slice of LUTs and a slice of outputs, so one LUT and many go through the same entry point: the batch shares the SlotsToCoeffs, ModUp and CoeffsToSlots stages, and equal-arity general LUTs additionally share the power basis of each transformed half (binary or mixed batches fall back to evaluating each LUT against the shared transformed input). Every LUT in a batch must have the same table length. Each imaginary half is folded into its output as it is produced, so the scratch bound grows with the batch only through the shared power basis, the union of the schedules of its LUTs.
Real slots are selected by the input's metadata rather than by a separate entry point: with an S2C-first context, `ct.set_slots(SlotsKind::Real)` makes `ckks_functional_bootstrap`, and `ckks_bootstrap` without EvalRound+, skip the imaginary branch.

`EncodedLut::binary` is specialized for two entries.
Its cosine polynomial is controlled by `degree`, `k_interval`, and `log_interval_reduction`; it skips EvalMod and is cheaper than the general construction.
The map from the cosine to `[f0, f1]` is folded into the polynomial and the double-angle steps, so it consumes no scale.
The cosine reads its input at `1/K`, so the plan and the LUT step refuse a `CompactCos` EvalMod.
For now it still uses a `BootstrappingPlan` containing an EvalMod plan because EvalMod is not optional in the compiled context, although those tables are not evaluated by the binary path.

### A trigonometric polynomial on the raise

`BootstrappingPreset::with_eval_mod_exponential` replaces the cosine fit by the complex exponential, fitted on the whole interval, so the message may fill the modulus: at a message ratio of 1 bit, `ckks_bootstrap_eval_mod` leaves `exp(iπ·m)` of a real message in complex slots, on the unit circle, for a trigonometric polynomial of the caller's, real once its conjugate is added. Such a context refreshes nothing, so `ckks_bootstrap` refuses it, and a run labels the output complex. The exponential holds on the real part alone, so the plan refuses it on a C2S-first preset or with EvalRound+, and the step on a complex message. The exponential costs more products than the even Han–Ki base at the same levels; the scales it runs at may be lower, since its output is not amplified by the message ratio.

### EvalMod on the conjugate-invariant ring

After an unsplit CoeffsToSlots, the `N` coefficients sit in `N/2` complex slots `z_j = c_j + i·c_{j+N/2}`, and EvalMod's real polynomial runs once per half. The conjugate-invariant (CI) ring of degree `N` has `N` real slots, so one EvalMod there reduces them all (`BootstrappingPlan::with_eval_mod_ring(EvalModRing::ConjugateInvariant { .. })`, S2C-first only).
The ciphertext is embedded in the standard ring of degree `2N` as `z(X²)`, which holds each slot twice, multiplied by `u` (`1` on one copy, `−i` on the other) and traced onto the CI ring with a key switch, which leaves `c_j` and `c_{j+N/2}` in two real slots. After EvalMod on the CI ring, the result is embedded back and multiplied by `v` (`2` and `2i`), and its even coefficients, back at degree `N`, pair the halves again as `r_j + i·r_{j+N/2}`. The two products consume the scales of `u` and `v`; the trace and embedding keys are of degree `2N`.
The product by `u` can instead be folded into the last CoeffsToSlots factor (`CIConversion::Folded`). Writing `u = u_e(X²) + X·u_o(X²)`, `u·z(X²) = (u_e·z)(X²) + X·(u_o·z)(X²)`, where `u_e·z` and `u_o·z` are slot-wise products at degree `N`: the last factor runs twice from the same baby steps, scaled by the slots of `u_e`, `(1 − i)/2`, and of `u_o`, `(1 + i)/(2ω_j)` at the root `ω_j` of slot `j`. The fold costs no level, which narrows the raised width and so every key, at the price of the second pass over the factor. `v` does not fold: nothing linear follows EvalMod in the S2C-first pipeline.
`ckks_bootstrap` runs it on one module of degree exactly `2N`, which serves both rings: the conversions at degree `2N`, and the stages and EvalMod at degree `N`, on the conjugate-invariant ring for EvalMod. The context comes from `BootstrappingContextPrepared::compile` and the keys from `generate_keys` and `prepare`, on that one module: no conjugation key, a tensor key of a CI secret, and the conversion keys, all checked at entry, as are the module's degree and its one arena against `ckks_bootstrap_tmp_bytes`.

## Pipeline order and EvalRound+

The orchestrator selects the pipeline from the compiled context.

The **C2S-first** pipeline feeds EvalMod's clean residue into SlotsToCoeffs. Without a bypass transform this is the standard recipe.

The **S2C-first** pipeline splits the input into real and imaginary halves, applies the `1/2`-scaled SlotsToCoeffs at the bottom of the input modulus, and raises the resulting coefficient ciphertext. The standard variant then runs CoeffsToSlots and EvalMod at the top of the raised modulus; its two EvalMod outputs are recombined and relabeled at the original input scale.

The **EvalRound+** pipeline ([eprint 2024/1379](https://eprint.iacr.org/2024/1379)) runs CoeffsToSlots twice — a low-precision transform that feeds EvalMod, and a high-precision "bypass" transform — and combines them as

```text
r1 = r0_hp − K·r0_lp + EvalMod(r0_lp)
```

The low-precision DFT error `e` cancels: the high-precision branch holds `Δm + I·q`, the scaled low-precision branch holds `Δm + I·q + e`, and EvalMod yields `Δm + e`, so the integer part and `e` both annihilate and leave `Δm` at the **high-precision** transform's accuracy.
Because EvalMod only has to resolve the large integer part, halving its CoeffsToSlots precision shrinks the bootstrap modulus by `num_factors × (hp_log_delta − lp_log_delta)` bits. The bootstrap budget charges the larger of the high-precision transform and the low-precision CoeffsToSlots plus EvalMod branch; with the standard parameters, the high-precision transform fits inside the latter and does not enlarge `k_boot`.
EvalRound+ is used when either pipeline carries a bypass transform. With S2C-first, the initial SlotsToCoeffs remains below ModUp and the same LP/HP CoeffsToSlots cancellation runs above it.
With EvalMod on the conjugate-invariant ring, the cancellation runs on EvalMod's own input `x` on that ring, `EvalMod(x) − K·x`, before the conversion back, and the bypass, unsplit, is added at degree `N`: this holds whether `u` is a product or folded into CoeffsToSlots, where `x` comes from the two folded factors. The product by `v` then rounds a value that holds the integer part `I·q`, so its scale must carry about `log_msg_ratio + log2(K)` more bits than without EvalRound+.

## Parameters and keys

A `BootstrappingPlan` is the complete ModUp/EvalMod recipe: its C2S-first or S2C-first pipeline, optional techniques (sparse-secret encapsulation and EvalRound+), the two homomorphic DFT plans, and the EvalMod plan.
The constructors validate once — `DFTPlan::new` checks the factorization schedule (`(depth, giant_step)` pairs in evaluation order), while `BootstrappingPlan::new` checks the selected pipeline, stage directions, sparse weight, and EvalRound+ constraints — so a plan that exists is always shape-valid and the derived-key APIs (`galois_elements`) are infallible. `DFTPlan::with_optimal_bsgs(log_n)` can replace the per-factor widths with the structure-aware, rotation-count-balanced defaults for the target ring.

```rust
// Coefficient meta: CoeffsMeta::from_delta_budget(log_delta, log_budget).
// `.with_fewest_limbs()` allocates the matrices at the limbs their coefficients fill, not at those of `k`.
let meta = CoeffsMeta::from_delta_budget;

let coeffs_to_slots = DFTPlan::new(
    DFTType::Encode,
    vec![(2, 1), (2, 1), (3, 1), (3, 1)],   // (depth, giant_step) per factor
    DFTOutputFormat::SplitRealAndImag,
    meta(58, 2),
)?
.with_optimal_bsgs(11)                       // ring degree 2^11
.with_scaling(1.0 / 16.0)?;                 // 1 / K

let slots_to_coeffs = DFTPlan::new(
    DFTType::Decode,
    vec![(3, 1), (3, 1), (2, 1), (2, 1)],
    DFTOutputFormat::SplitRealAndImag,
    meta(39, 2),
)?
.with_optimal_bsgs(11)
.with_scaling((11_f64).exp2())?;            // 2^log_msg_ratio

let plan = BootstrappingPlan::new(
    BootstrappingPipeline::C2SFirst,
    BootstrappingTechniques {
        sparse_secret_encapsulation: Some(SparseSecretEncapsulation {
            hamming_weight: 32,
        }),
        eval_round_plus: None,               // Some(EvalRoundPlus { ... }) selects EvalRound+
    },
    coeffs_to_slots,
    EvalModPlan {
        eval_mod_type: EvalModType::CosHK,
        log_msg_ratio: 11,
        f_mod_degree: 30,
        f_mod_interval: 16,                 // K
        f_mod_log_interval_reduction: 3,    // r
        f_mod_inv_degree: None,
        scaling: None,
        split_strategy: SplitStrategy::MinDepth,
        coeffs_meta: meta(48, 4),
        f_mod_log_delta: 60,
        packed: false,
    },
    slots_to_coeffs,
)?;
```

`BootstrappingContextPrepared::compile` turns the plan into the resident, secret-independent form: the prepared backend-resident DFT matrices and the encoded, uploaded EvalMod.
It is built once and reused across bootstraps.
To size the preparation scratch exactly, compile in two stages: `BootstrappingContextPrepared::compile_unprepared` generates the matrices on the scratch `compile_unprepared_tmp_bytes` reports, `prepare_tmp_bytes` reports the backend's preparation budget for them, and `prepare` returns the context.

### Default presets

`poulpy_ckks::presets::bootstrapping` provides complete bundles for applications that do not need to assemble a plan manually.
A preset includes its circuit plan, composable input/output/bootstrap widths, secret weights, ciphertext allocation layouts, and physical evaluation-key layouts:

```rust
use poulpy_ckks::presets::bootstrapping::n16_d35_k636_p20_c2s;

let preset = n16_d35_k636_p20_c2s()?;
let plan = preset.plan();
let keys_layout = preset.keys_layout();
let input_layout = preset.input_layout();
let bootstrap_layout = preset.bootstrap_layout();
```

Generate the keys once and pass `&preset` to `BootstrappingContextPrepared::compile_preset` or `compile_preset_unprepared`.
The context checks the preset's input scale and working width before looking up keys.
Allocate the destination with `preset.bootstrap_layout()` to cover the full range.
Each call can leave any number of bits from `preset.input_k()` through `preset.max_output_k()`, inclusive.
Set the destination's working width before every call because the bootstrap leaves it at the output width.
Query scratch at each selected width. To reuse one arena, allocate the largest of those queries.

```rust
use poulpy_core::layouts::{LWEInfos, SetK};
use poulpy_hal::{api::{ScratchOwnedAlloc, ScratchOwnedBorrow}, layouts::ScratchOwned};

let ctx = BootstrappingContextPrepared::<_, f64>::compile_preset(&module, &preset, &mut setup_scratch)?;
for output_k in [preset.input_k() + 2 * preset.log_delta(), preset.max_output_k()] {
    let layout = preset.bootstrap_layout_for_output_k(output_k)?;
    ct_out.set_k(layout.k());
    let bytes = module.ckks_bootstrap_tmp_bytes(&ct_out, &ct_in, &ctx, keys_layout);
    let mut scratch = ScratchOwned::alloc(bytes);
    module.ckks_bootstrap(&mut ct_out, &ct_in, &ctx, &keys, &mut scratch.borrow())?;
    assert_eq!(ct_out.k().as_usize(), output_k);
}
```

ModUp uses the maximum width required by the key offsets. The remaining stages run at the selected width.
Use `with_output_k` at setup to change the maximum and derive new key layouts.
For keys sized independently with `BootstrappingKeyPolicy`, compile `preset.plan()` to run ModUp at the destination's working width.

Presets are named by what they offer, one token per axis: `n{log_n}_d{log_delta}_k{max_output_k}_p{log2_precision}_{circuit}`, i.e. ring-degree exponent, input scale exponent, maximum output width in bits, guaranteed output precision in bits, and circuit (`c2s` for C2S-first, `s2c` for S2C-first), followed by a suffix per further technique: `ffr` for the first CoeffsToSlots factor on the raise, `ci` for EvalMod on the conjugate-invariant ring and `factored` for the maps of a replicated layout factored into DFT and placement factors.
All output layouts use the input scale. The net usable budget is `output_k - input_k`: the application must stop consuming at `input_k`.
This matters for S2C-first presets: their SlotsToCoeffs runs before ModUp on the application's width, so `input_k` includes that consumption and a larger tail of the output is reserved than for a C2S-first preset; compare presets across circuits by their usable budget, never by `k`.
The presets of the full layout take inputs at scale `2^35` and use an optimized Han–Ki EvalMod, but for `n16_d35_k685_p19_s2c_ffr_ci_subring`, which uses `CompactCos` (those of a replicated layout are in [its guide](replicated.md#presets)):

| Constructor | Pipeline | Input `k` | Output `k` | Minimum precision | Net usable bits (levels) | Bootstrap `k` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `n15_d35_k180_p18_c2s` | C2S-first | 40 | 180 | 18 bits | 140 (4) | 780 |
| `n16_d35_k636_p20_c2s` | C2S-first | 41 | 636 | 20 bits | 595 (17) | 1381 |
| `n16_d35_k733_p20_s2c` | S2C-first | 138 | 733 | 20 bits | 595 (17) | 1353 |
| `n16_d35_k685_p19_s2c_ffr_ci_subring` | S2C-first, EvalMod on the CI ring | 160 | 685 | 19 bits | 525 (15) | 1383 |

`n16_d35_k685_p19_s2c_ffr_ci_subring` is the fastest preset.
Against `n16_d35_k733_p20_s2c` it gives up one bit of precision and two levels for faster bootstrapping and a smaller key set.

The logN15 preset merges each transform into two seven-layer factors: C2S uses `[(7, 2048), (7, 16)]` at matrix scale `2^50`, and S2C uses the reversed schedule at scale `2^29`. EvalMod keeps the degree-30, interval-16 Han–Ki polynomial, three range-reduction steps, and coefficient scale `2^42`, with evaluation scale `2^53`. C2S, EvalMod, and S2C consume 100, 424, and 58 bits; restoring scale `2^35` consumes another 18 bits. Thus `780 - 100 - 424 - 58 - 18 = 180`, leaving four 35-bit levels above the 40-bit input width.

Both logN16 presets use three factors per transform, C2S `[(5, 4096), (5, 256), (5, 8)]` and S2C `[(4, 4), (5, 128), (6, 4096)]`, each with the giant steps that need the fewest key switches. With three factors the precision of CoeffsToSlots depends far more on its scale than with four: the S2C-first preset runs it at matrix scale `2^50` and SlotsToCoeffs at `2^30`, the C2S-first preset at `2^51` and `2^35`. Both keep 17 usable levels; the S2C-first preset needs a raised modulus 28 bits narrower.

The logN16 C2S-first preset takes log message ratio 6, hence its 41-bit input. It internally reaches 659 bits at scale `2^58`; `ckks_bootstrap` restores scale `2^35` and returns 636 bits automatically. This leaves exactly `636 - 41 = 595` bits before the next bootstrap. No caller-side scale adjustment is needed.

The S2C-first preset uses six internal guard bits for CoeffsToSlots, log message ratio 13, and C2S matrix scale 50. The guard bits are removed at the bootstrap output; the application scale remains `2^35`. Custom S2C-first plans can select this lift with `with_c2s_guard_bits`; width accounting includes its cost.

All presets use a ternary dense secret of weight 1024 and a ternary sparse secret of weight 32 for the encapsulation, and validate at 128 bits of security against `poulpy_core::security::RlweParams` (`BootstrappingPreset::dense_secret`, `BootstrappingPreset::sparse_secret`).
The bound of each secret, the largest modulus any object under it may use, comes from the 128-bit table of [rlwe-params](https://github.com/jdumezy/rlwe-params), vendored in poulpy-core, at the degree of the ring the secret lives in (`BootstrappingPreset::max_dense_modulus`, `BootstrappingPreset::max_sparse_modulus`).
The values are estimates against the attacks of the estimators rlwe-params runs, not proofs.
The bounds shape the keys. `BootstrappingPreset`, `BootstrappingKeysLayout` and `CKKSFoldKeysLayout` implement `ValidateSecurity`, listing the raised ciphertext and every key, auxiliary and offset bits included, under the secret its samples are encrypted with (`BootstrappingPlan::secrets`), and building a preset validates it under its own secrets.
Validate the actual dense secret with `preset.validate_security_128(&sk)`.
For custom key layouts, call `layout.validate_security_128(plan.secrets(dense))` before key generation to check the inbound key at the degree of the ephemeral secret, including for a plaintext gap.
Generic key generation leaves the security target to the caller.
A key's digit count comes from `GGLWELayout::dnum_for_input` (`⌈k / k_digit⌉`), the same rounding the key-switch operations apply. Behind its digits a key keeps a guard `k_aux` of one digit plus `log2(N)` bits, or what the bound leaves when that is less, but never less than one digit (`k_aux >= k_digit`), and its precision exceeds the input and one digit by a 2-bit margin.
Each high-modulus key takes the whole-limb digit of fewest rows its use admits, and at that row count the narrowest. Only when no whole-limb digit fits its bound does a key take the digit of fewest rows of any width, off a limb boundary, which costs its key switches the digit layout of their input. At the nominal radix of 52 bits, the logN16 keys used at the raised width have 7 digits of 208 bits; the rotation keys of the later CoeffsToSlots factors, the keys only giant steps use and the conjugation key have wider digits and fewer rows, and EvalMod relinearizes with a tensor key shaped for its widest product. LogN15 keeps 15 digits of 52 bits at the raised width. At logN16 with a full-degree ephemeral secret, the dense-to-sparse key keeps one 52-bit digit plus 68 auxiliary bits.
A plan knows how far below the start of each stage a rotation key is used: factor `i` of a transform starts `i` factor scales down, its baby rotations switch there, and its giant rotations switch the product, one factor scale lower. `BootstrappingPlan::key_widths` applies those offsets to a working width and an input width, giving the widest ciphertext each key switches, against which `ckks_bootstrap` checks the keys before any work. `BootstrappingKeyPolicy::keys_layout` shapes the keys from those widths, under the digit cap and modulus bounds of the policy, and `BootstrappingPreset::key_policy` gives the one of a preset. `BootstrappingKeysLayout::rotation_keys` holds the layout of each rotation key.
`with_base2k` re-derives a preset at another limb radix, and `with_dsizes` with the digits of the high-modulus keys capped at a number of whole limbs, each key taking the digit of fewest rows its use admits under the cap, keeping the plan and widths and re-running the same validation.
`BootstrappingPreset::max_backend_base2k` gives the largest radix at which every accumulation of the bootstrap fits the extended precision of a backend, on the conjugate-invariant ring as well for EvalMod on that ring, with a failure probability of at most `2^-failure_bits` over the bootstrap, by the model of `Module::max_base2k`, and `with_backend_base2k` re-derives the preset at the largest such radix the modulus bounds admit.
The widest accumulations are the giant-step passes of the transforms: an output limb sums the product of every diagonal of a factor with a baby rotation, over the diagonal's limbs, and the key switch of every giant step, over the operand limbs, a few hundred products at logN16 and logN15. A first factor on the raise sums at most one key switch per diagonal over fewer limbs, which that count covers, a folded `u` runs the last CoeffsToSlots pass twice, and EvalRound+ adds the pass of its cancellation. An output limb of each of EvalMod's ciphertext products, which `EvalModPlan::max_ciphertext_products` bounds from the degrees of its polynomials and its range-extension steps, sums a product per limb, one of them a square, whose mean on the CI ring comes off the threshold once (`Module::max_base2k_squares`); on that ring the two conversions of degree `2N` sum a key-switch product per operand limb. The fast preset takes 52 on NTT4x30: at 53 a CI square's mean alone exceeds half the modulus.
The test and benchmark runner takes, for a failure probability of `2^-128` per bootstrap, radix 53 on NTT4x30, 56 on NTT3x42 and 17 on FFT64, and for a preset with EvalMod on the CI ring 52 on NTT4x30 and 14 on FFT64. At 56 the logN15 preset's high-modulus keys reach its dense-secret bound exactly. Below the nominal radix it caps the high-modulus digits at 7 limbs: at FFT64's radix the keys of the raised width take digits of 2 limbs for logN15 and 7 for logN16, and the dense-to-sparse key of a full-degree secret takes a digit of 1 limb.
A plan can leave the first CoeffsToSlots factor to the modulus raise (`DFTPlan::with_first_factor_on_raise`, `BootstrappingPreset::with_first_factor_on_raise`). A raised ciphertext is small until its first key switch, so a plaintext product followed by a division keeps it at the same precision: the factor consumes no modulus, and the raised width drops by one CoeffsToSlots scale. By default each diagonal's term is rotated with no key and switched to the dense secret by a switching key of its own, from the rotated raise secret, whose rows sit under the term's few limbs and end at the width the raise works at, at least 16 guard bits above the raised width and rounded up to a limb (`k_offset`); the sparse-to-dense switch is not used and its key is not generated (`EncapsulationKeysLayout::sparse_to_dense` is `None`). The switches are summed in the transform domain and rounded once. The technique follows ePrint 2025/1403.
Applied to `n16_d35_k636_p20_c2s` with the CoeffsToSlots schedule `[(3, 1), (6, 512), (6, 8)]`, it lowers the raised width by 51 bits, from 1381 to 1330, but its eight first-factor keys and the 60 rotation keys of two six-layer factors grow the key set only from 7380 to 7388 MiB, and a bootstrap takes about 6% longer on the NEON Rayon backend.
`n16_d35_k685_p19_s2c_ffr_ci_subring` combines it with a `CompactCos` EvalMod on the CI ring, three CoeffsToSlots factors of 3, 3 and 4 layers at scale `2^48` after the raise, `u` and `v` at `2^46` and `2^38`, and four SlotsToCoeffs factors at `2^28`.
The raised width drops from 1,431 to 1,383 bits and the key coefficients from 5,351 to 4,391 MiB.

With `with_log_subring_gap(s)` on full slots, first-factor rotations that agree on the ephemeral secret `u(X^(2^s))` share a return key (ePrint 2026/3333).
The raise sums both columns of each group and normalizes at the small width before switching.
The CI preset uses `s = 2` and keeps all 32,768 slots.
Its 48-bit inbound switch uses eight 6-bit digits and a 14-bit guard, meeting the 62-bit bound for a weight-32 secret at degree 16,384.
The table gives estimates for individual sample distributions, without a joint security proof for related evaluation keys.
The first two layers use four rotations that fix the secret, so the raise prepares their normalized sum without switching.
The next three layers switch the identity and seven pairs of rotations differing by 8,192 slots, for 19 products and eight switches overall.
The two passes need `54 + 21 + 2 × (16 + 4 + 2) + 2 + 1 = 122` bits for the lift, guard, products and group sums, rounded to three 52-bit limbs.
Use `with_split_first_factor(false)` to merge the two passes at the same scales, with 32 products and eight switches.
Changing the CoeffsToSlots schedule or scale, secret gap, or EvalMod type or interval also restores the merged pass on the preset.
Use `with_split_first_factor(true)` after these changes to select the split again, then regenerate keys and remeasure precision because the split adds a rounding step.
On [factored replicated layouts](replicated.md#bootstrapping), the secret gap instead removes trace rotations.

`with_power_of_two_keys` re-derives a preset with its transforms evaluated with the keys of power-of-two rotations only (`DFTPlan::with_power_of_two_keys`, the `BsgsPowersOfTwo` schedule of [Linear transformations](linear_transformation.md#split-strategies)), at the same widths.
Each kept key switches the rotations of one pass together, and a product goes through more key switches.
`n16_d35_k685_p19_s2c_ffr_ci_subring` then takes 20 rotation keys instead of 36, 2336 MiB of them instead of 3768.
Power-of-two keys are usually slower on the CPU backends and faster on the GPU backends: use them on a GPU, and keep the preset's own keys on a CPU.
The test and benchmark runners run every preset both ways, the power-of-two variant under the preset's name with a `+pow2` suffix.
The advertised precision is the minimum slot-wise precision measured on the reference vector at the nominal shape with `f64` DFT matrices; `test_suite::presets::bootstrapping_presets_meet_precision` (registered as an ignored test by the backend crates) and the `ckks_bootstrapping` benchmark assert the measurement against it on exact backends.

The keys are generated by `generate_keys`, which returns the unprepared `BootstrappingKeySet`, the GPU-resident form, and a `prepare` step preprocesses the whole set for evaluation. The set serializes: `WriterTo` writes it, and `ReaderFrom` reads it into the set `BootstrappingPlan::alloc_keys` allocates for the same plan and key layouts, so that a process other than the one that generated the keys evaluates with them.
Four key roles are used:

| Key | Role |
| --- | --- |
| `rotation_keys` | Automorphism keys for the DFT rotations, read off the compiled matrices, and the Galois `−1` automorphism of the split real/imaginary transform |
| `tensor_key` | Relinearization key for the EvalMod range-extension squarings |
| `encapsulation_keys` | Optional `denseToSparse` / `sparseToDense` pair for sparse-secret encapsulation, with no `sparseToDense` key when the first CoeffsToSlots factor is on the raise |
| `first_factor_keys` | With the first CoeffsToSlots factor on the raise, one switching key per distinct rotation of the raise secret, indexed by the representatives in `BootstrappingPlan::first_factor_galois` |

Keys shaped by use cover the widths of the bootstrap they were laid out for. `ckks_bootstrap` runs at the width of `ct_out` and checks every rotation key and the tensor key at the widths that width sets before it starts, so a wider output fails up front, with the key source's refusal as the error's source.

## Batches

A batch is refreshed with as few bootstraps as possible by folding it into standard ciphertexts of the bootstrap degree `N` (`CKKSFoldOps::ckks_fold`), bootstrapping each with `ckks_bootstrap`, and unfolding the results (`ckks_unfold`) into outputs labeled like the inputs.
The fold packs real inputs in pairs `x + i·y`, conjugate-invariant inputs in pairs once embedded, merges inputs of a smaller degree `n` by `N/n`, and lets sparse inputs share coefficient positions; unfolding reverses each step, and paired outputs lose one bit to the split.

The keys are passed directly:

- The ring-switch keys (`RingSwitchKeysLayout::generate`) switch between the input secret and the bootstrap secret: the fold takes the inbound one and the unfold the outbound one; inputs under the bootstrap secret at its degree pass `None`.
- `automorphisms`, keys of the input secret for the elements of `ckks_unfold_galois_elements`, split real pairs and sparse inputs; for sparse inputs they cover `log_sparsity` bits beyond the refreshed width. Inputs under the bootstrap secret use its rotation keys.

These keys belong to no preset, and a preset does not validate them: the outbound ring-switch key and the automorphism keys sit under the input secret, at the inputs' degree, whose bound can be far below the bootstrap secret's.
`CKKSFoldKeysLayout` validates them through `ValidateSecurity`, given the specs of the input and bootstrap secrets in `FoldSecrets`.

The fold takes the bootstrap degree explicitly, as the degree of the folded ciphertexts: the module only bounds it. `CKKSFoldLayoutOps` gives the allocation-only `GLWELayout` of that degree and sizes the fold from layouts (`ckks_fold_count` gives the number of folded ciphertexts), and the context's slot count must match the folded ciphertexts: merged ones need full-slot transforms (`log_slots = log2(N) − 1`). The fold sets scale, sparsity and slot kind on each folded ciphertext; pairing or merging marks it complex, and merging clears sparsity.

Conjugate-invariant inputs of degree `n` fold on the same module: each is embedded into the standard ring of degree `2n`, and the unfold takes the relative trace back, at one bit of budget. Their ring-switch keys and the automorphism keys that split sparse inputs are those of the embedded CI secret (`glwe_secret_ci_embed`); pairs split without keys, since that secret is invariant under conjugation.

## Cost and where to look

The total arithmetic cost is `consumed_bits`; its placement around ModUp is given by the pre- and post-ModUp costs.
A small self-contained parameter set (ring degree `n = 2048`, `K = 16`, message ratio `2^11`, `log_delta = 45`, a degree-30 `CosHK` EvalMod) recovers the slots to a few bits of precision on the reference backend, which is the floor the end-to-end test asserts; wider parameters recover proportionally more.

- `schemes/poulpy-ckks/src/test_suite/bootstrapping.rs` runs `ckks_bootstrap` end to end for the C2S-first, EvalRound+, and S2C-first pipelines.
- `backends/poulpy-cpu-portable/examples/bootstrap_trace.rs` runs the standard pipeline for profiling.

```sh
cargo test -p poulpy-cpu-portable --features enable-ckks --release ntt4x30_f64::bootstrapping -- --nocapture
```
