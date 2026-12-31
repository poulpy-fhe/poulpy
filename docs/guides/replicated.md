# Replicated slot layout

`poulpy-ckks` implements the slot layout of the small-batch scheme of *Fully Homomorphic Encryption for Small Batches of Complex Numbers* (Dumezy, [ePrint 2026/2513](https://eprint.iacr.org/2026/2513)) as a slot layout of CKKS.
A batch of `k = 2^log_k` complex values is replicated across the ring, one slot class out of `R = 2^log_r` carrying data and the others serving as guards.
A shaped rounding leaves an error that is a multiple of a fixed polynomial `g`, small on the data class, so the guards absorb it.
Here encoding, encryption, products with their rescale, and the key switches of automorphisms round with shaping, and sums and differences add exactly.
The operations that still round plainly refuse a replicated layout.

## Layout

`SlotLayout` is part of the plaintext metadata of every CKKS plaintext and ciphertext (`GLWEPlaintextMeta::slot_layout`).
`SlotLayout::Full` is the usual CKKS layout; `SlotLayout::Replicated(ReplicatedLayout)` describes:

- `log_k`: the batch size `k = 2^log_k`. Slot `t` carries data iff `R | t`, holding value `(t/R) mod k`, so the batch repeats every `kR` slots;
- `log_r`: the period `R = 2^log_r` (`1 <= log_r <= 5`);
- `U ∈ Z[Y]/(Y^(2R)+1)`: the shaping polynomial, with `g = U(X^(N/(2R)))`. `U(1)` odd makes it invertible modulo every power of two.

Slot class `j` sees `g` through `U(ω^(5^j))`, `ω = e^(iπ/(2R))`.
`ShapingProfile` (`poulpy_ckks::shaping`) reports these class magnitudes, the suppression on the data class, the amplification on the worst guard class and the largest exact rounding pass.
`ShapingUnit` lists cyclotomic units `U` with the smallest guard amplification for a prescribed suppression, solved exactly as integer programs: `U4_{10,15}` (`R = 2`), `U8_{20,30,40}` (`R = 4`), `U16_{20,40,60}` (`R = 8`) and `U32_{20,40,45,50,60}` (`R = 16`). For `R = 32`, `U64_{20,40,60,80}` are the best units branch and bound found in 15 minutes, each guard bound within 0.81 bits of the proven optimum; they amplify the guards less than the `R = 16` units at the same suppression (4.24 bits against 5.69 at 60 bits) and reach 80 bits, for half the batch capacity.
A unit has norm one, so the `R - 1` guard classes share the suppression: at least `T/(R - 1)` bits each for `T` bits of suppression.
At `R = 2` the one guard class grows as much as the data shrinks. Fewer guard classes also take larger coefficients for the same suppression, which leave `i16` past a target of 15 bits at `R = 2` and 45 bits at `R = 4`.
`ShapingUnit::layout(log_k)` builds the layout of a batch.

## Shaped operations

`CKKSRoundOps::ckks_round` rounds a ciphertext to a smaller width at a fixed torus value.
On a replicated layout, the `λ` dropped bits are divided out as `h = [U^(-1)·c]_(2^λ)` and the remainder `c − g·h` is carried, so the error is a multiple of `g` up to a remainder `2^-λ` smaller.
The other operations build on it:

- encoding quantizes at `log_delta + λ` bits and rounds with shaping;
- `ckks_encrypt_sk` encrypts `ShapingProfile::max_pass_bits` wider and rounds to the ciphertext width, so the fresh error is shaped;
- `ckks_encode_slots_host_into` and `ckks_decode_slots_host_into` take the `2^log_k` values of the batch, decoding every replica and averaging them;
- products (`ckks_mul_*`, `ckks_square_*`, `ckks_mul_pt_*`) and automorphisms (`ckks_rotate_*`, `ckks_conjugate_*`) are computed `ShapingProfile::shaping_depth(log_delta)` bits under the scale, `min(log_delta + 24, max_pass_bits)` (`SHAPED_WORKING_BITS`), and rounded with shaping; a ciphertext product that takes the tensor path needs a tensor key covering that wider intermediate;
- dot products (`ckks_dot_product`, `ckks_dot_product_prepared`, `ckks_dot_product_pt`) of pairs that share one layout and scale per side sum every product at that depth and round once with shaping, the ciphertext pairs relinearizing once;
- inner sums and replicates (`ckks_inner_sum*`, `ckks_replicate*`) of batches of a multiple of `R` slots run their trace and division on a copy taken at that depth and round once with shaping;
- linear transformations evaluated by `ckks_linear_transformation_eval_self_{into,assign}` whose rotations are multiples of `R`, with plaintext diagonals encoded on the source's layout (`ckks_linear_transformation_encode_from_diagonals` at a `coeffs_meta` of that layout, which quantizes them with its shaping), run on a copy at that depth on the full layout and round once with shaping;
- constants are multiplied as masked plaintexts `c·π_S`, constant on the data slots and zero on the guards (`ckks_encode_masked_constant_host_into`), the full layout being the case `π_S = 1`; `ckks_{add,sub}_one_assign` add the masked one;
- polynomial evaluation and EvalMod take each constant as its own plaintext in the layout of their input (`encode_bsgs` on the host module with `coeff_meta` of that layout, each constant of degree `2R`, `R` on the conjugate-invariant ring, and `ckks_eval_mod_compile` of a plan `with_slot_layout`), refusing constants of another layout before any work, and evaluate each baby step as one shaped linear combination, each power prepared once per polynomial.

Sums and differences of one slot layout and one scale add exactly.
Operations that would round plainly or write the guard slots return `InvalidOperand` on a replicated layout: rotations by a slot count that is not a multiple of `R`, dot products by prepared plaintexts, linear transformations over a caller's baby-step cache, the full-layout DFT, ModUp, a bootstrapping plan of the full layout, PaCo and SHIP.

## Conversions

`CKKSReplicatedOps` moves a batch between CKKS and the replicated layout with the same keys.
`ckks_to_replicated` maps `k` values of a full-layout ciphertext with period `k` onto the data slots, and `ckks_from_replicated` gathers them back, averaging the replicas.
`ReplicatedConversionPrepared` holds the prepared maps and lists the Galois elements of its keys (`galois_elements`).
`ReplicatedConversionPrepared::new` encodes each map as `k` diagonals for ciphertexts of a degree `n` at most the module's, which the conversions take.
`ReplicatedConversionPrepared::new_factored` encodes it as the move between consecutive slots and the data slots in `placement_factors` factors of about `k^(1/placement_factors)` 0/1 mask diagonals, which needs no `R | k` for the return.
Every factor consumes its diagonal bits: the last factor of `ckks_to_replicated` is quantized with shaping, its others plainly at `inner_log_delta_diag` bits, a few bits above the working precision.

## Bootstrapping

A replicated ciphertext is refreshed by `ckks_bootstrap` with an S2C-first plan set on its layout, `BootstrappingPlan::new(..).with_slot_layout(SlotLayout::Replicated(layout), log_n)`, for ciphertexts of degree `2^log_n`.
The plan takes the settings of the paper as plan settings: `with_s2c_guard_bits` lifts the input of `SlotsToCoeffs`, `with_working_bits` sets the bits under the scale at which `SlotsToCoeffs` works, which the raise reads, and EvalMod rounds its parts, and `with_c2s_guard_bits` the guard bits of the raise, the working bits included. Its queries give its input and bootstrap `k` (`input_k`, `bootstrap_k`) and keys as on the full layout.
The steps read the plan from the run of the compiled context:

1. `ckks_slots_to_coeffs_assign`, at scaling 1 on a copy of the input lifted by the S2C guard and working bits, averages the `N/(2kR)` copies of the period by a normalized trace, and gathers the data slots onto the coefficients of the subring of degree `2k`.
2. `ckks_mod_raise`, with sparse-secret encapsulation, reads the working bits and lifts the message by the rest of the C2S guard bits.
   On the factored subring preset it also projects the two highest CoeffsToSlots trace levels and applies the first factor.
3. `ckks_coeffs_to_slots_assign` completes the normalized trace onto period `k`, then writes the coefficients onto the data slots, with the real and imaginary parts side by side when EvalMod is packed.
4. `ckks_bootstrap_eval_mod` rounds the real and imaginary parts with shaping, evaluates EvalMod (cosine with double angles) on both at once when packed (`EvalModPlan::packed`), on the real part alone for a real message otherwise, recombines them, and rounds with shaping to the scale of the input, both guard bits removed.

The output, allocated at the bootstrap `k`, ends at the scale and slots of the input and at the `k` the plan leaves, as on the full layout.

Each shaped rounding into EvalMod's scale `2^d` adds to guard slot `t` an error of standard deviation `u_j sqrt(N (1 + |s(ζ_t)|^2) / 12) / 2^d`, for the magnitude `u_j` of the slot's class (`ShapingProfile`) and the dense secret `s`: about `2^(G + log2(sqrt(N)))` units on the median slot, and 6 to 8 times that on the slots where `|s(ζ_t)|` is largest.
EvalMod masks its constants to limit guard growth. The scale accounts for the doubling before each shaped rounding and the circuit consumes `8d - 5` bits.
The nominal presets size EvalMod with `d = max(28, ceil(G + log2(N/12)/2 + 12.91))`. The [guard budget](#guard-budget) separately determines which presets qualify for the arithmetic target.

| unit | `G` | `N = 2^14` | `2^15` | `2^16` |
|---|---|---|---|---|
| `U8_30` | 11.14 | `2^30` | `2^30` | `2^31` |
| `U8_40` | 14.58 | refused | `2^34` | `2^34` |
| `U16_60` | 9.90 | `2^29` | `2^29` | `2^30` |
| other admitted units | at most 7.06 | `2^28` | `2^28` | `2^28` |

`SlotsToCoeffs` and `CoeffsToSlots` come from the DFT generator on the subring of degree `2k`, as `DFTPlan`s on the layouts of the plan, whose evaluation starts with the normalized trace. Their settings select the maps (`DFTPlan::with_placement_factors`, `with_last_factor_log_delta`):

- dense, the paper's: each map is one factor, the DFT merged with the placement, one BSGS transform of `k` diagonals, consuming one diagonal scale.
- factored: each map is the DFT on period `k` in the factors of its schedule and the move between consecutive slots and the data slots in `placement_factors` factors of 0/1 masks, each factor a BSGS transform, the DFT factors on the giant steps of the schedule and the placement factors on a square-root one, unless `DFTPlan::with_optimal_bsgs` fits every factor's to its offsets, as the factored preset does. Every `SlotsToCoeffs` factor consumes the scale of its plan. The last `CoeffsToSlots` factor is quantized with shaping at `with_last_factor_log_delta` bits and the others plainly at the scale of its plan. Factored maps take at least `2^f` values for `f` factors. The first factor of a factored `CoeffsToSlots`, the DFT on period `k`, can run on the raise (`DFTPlan::with_first_factor_on_raise`), before the normalized trace, with which it commutes: it consumes no modulus, and its keys replace the return key of the raise. On 8 values of `U16_40` at `N = 2^11` (`test_ckks_bootstrap_replicated`), it measures 23.27 bits at least, against 22.85 for the factored maps alone.

A packed EvalMod needs its two batches to fit the ring, `4kR <= N`, which `with_slot_layout` checks with the other settings the layout takes.
Factoring trades levels and rotation keys for fewer diagonals.
At `N = 2^16` and `k = 2^10`, the dense maps take 69 rotation keys at a raised width of 950 bits.
The factored maps of `n16_d20_k763_p22_s2c_ffr_factored_subring` take 80 rotation keys at 1148 bits for the same number of levels.
The 32 first-factor rotations are distinct on `u(X^4)`, so they still need 32 switches.
Keeping every fourth coefficient in both columns after the inbound switch replaces the CoeffsToSlots trace rotations by 8,192 and 16,384 slots.
Use `with_log_subring_gap(0)` to restore the full-degree secret and complete trace.
`BootstrappingContextPrepared::compile` compiles the plan on a module of at least its degree `2^log_n`, which the bootstrap takes its ciphertexts at: the transforms through `ckks_dft_matrix_new` and the masked EvalMod constants through `ckks_eval_mod_compile`, as on the full layout.
`BootstrappingPlan::galois_elements` lists the keys of the plan's traces, maps and packed rotation, and `key_widths` the `k` at which a bootstrapping uses each, its widest use, from the index-only replay of the transforms, which shares the generator's geometry. The entry check reads these `k`, `BootstrappingKeyPolicy::keys_layout` shapes keys from them with the digits of fewest rows under the caller's modulus bounds, and `generate_keys` generates them, from the plan or the compiled context.

### Guard budget

The table above sizes EvalMod for guard growth alone. For a [combined arithmetic target](base2k-failure-probability.md#per-bootstrap-arithmetic-target) of `2^-128`, `max_backend_base2k` reserves `2^-130` each for the sparse carry and guard growth.
It returns zero if the following sufficient conditions fail, even when the preset can run at an explicit radix.
The release rows with `U32_45` satisfy them. For example, `U8_40` at degree `2^15` lacks the extra margin.

Assume uniform sampling without replacement of at most 1024 secret positions, independent random signs, and independent centered uniform rounding remainders conditional on the secret.
For a primitive root, each real or imaginary projection of one signed term has moment generating function bounded by `exp(t²/4)`.
Indeed the second and fourth moments are `1/2` and `3/8`, and higher even moments are at most one, bounded by the corresponding moments of a Gaussian of variance `1/2`.
Sampling without replacement only decreases the mean product of the positive sign-averaged factors by Maclaurin's inequality.
Thus the chance of `|s(ζ)| > 512` is at most `4 exp(-128)` per slot, by bounding both components.

A centered uniform rounding error has sub-Gaussian variance proxy `1/12`.
The squared projections of the roots sum to `N/2` per component, so the proxy for each component of the shaped error is half the squared standard deviation given above.
At `d - G - log2(N/12)/2 >= 17` and `|s(ζ)| <= 512`, its complex magnitude is at most `15 sqrt(1 + 512²) / 2^17 < 0.05860` except with probability at most `4 exp(-225/2)`.
For at most 256 roundings per slot across both components and `N <= 2^16`, the union bound `N (4 exp(-128) + 256 · 4 exp(-225/2))` is below `2^-130`.

The guard bound also requires the following deterministic conditions.

- After CoeffsToSlots, splitting and any packing, each guard entering the first shaped rounding has magnitude at most `1/16`.
- At each step the remaining error, including key switching, finite-grid corrections and encoding error before quantization, totals at most `1/512` in guard units. Both conditions are preconditions on the computation.
- A masked scalar uses a period of degree `2R`. Bounding the coefficient quantization errors by one unit each and applying the shaping polynomial gives leakage at most `2R (1 + ||U||₁) / 2^c`, where `c` is the smaller of the coefficient and EvalMod scale exponents. The selector requires this to be at most `1/1024`.

Thus a rounding, the remaining error and one masked constant together cost at most `e = 1/16`.
For the folded degree-30 cosine with minimum-depth splitting, no inverse and three double angles, propagate magnitudes as follows.

1. The rounded input is at most `1/8`. Write `S(x) = 2x² + e`. The fold gives `u = S(1/8)` and the second power gives `v = S(u)`. The fourth and eighth powers are bounded by `S(v)` and `S(S(v))`. All four are below 0.1.
2. The third power subtracts the first. Its bound is `w = 2uv + u + e < 0.172`.
3. Each of the five baby sums has magnitude at most `b = e + (1 + u + v + w)/1024 < 0.065`, including leakage from all four masked coefficients.
4. The first two merges each cost at most `a = b + 0.1b + e < 0.134`. The next costs at most `c = b + 0.1a + e < 0.141`, and the last at most `a + 0.1c + e < 0.211`. All remain below `1/4`.
5. Each double angle preserves this bound since `S(1/4) = 3/16`.

### Functional bootstrapping

`ckks_functional_bootstrap` applies LUTs to a replicated batch of integer messages with a plan set on its layout first, then `with_functional_bootstrap`, which scales `SlotsToCoeffs` by `q/p` for `p` LUT entries and a message ratio `q`, on an input it does not double. The plan takes the complex exponential for general LUTs, unpacked.
The LUT step rounds the working bits off each part of its input with shaping, as EvalMod does, and evaluates the exponential and the LUT at the phase, both guard bits gone, each product and conjugation shaped; general LUTs of a batch share one power basis, and binary LUTs run their double-angle chain on masked constants.
A replicated addition takes no plaintext finer or wider than the ciphertext, so a LUT's constants take at most the output's scale, the input's plus the message ratio, and its budget, which the entry check refuses otherwise.
On 8 values of `U16_40`, LUTs of 4 entries keep 29.05 bits on the data slots and a binary LUT 27.46 bits.

### Presets

`poulpy_ckks::presets::bootstrapping` provides three replicated parameter sets for 128-bit security, with dense secrets of weight 1024 and an ephemeral ModUp secret of weight 32.
Each constructor takes the caller's layout, its batch size and shaping unit, and returns a `BootstrappingPreset`.
The input and output `k` do not depend on the layout, while the raised modulus and the keys follow the unit's EvalMod scale.
A preset refuses a unit whose suppression is less than 8 bits above its precision: the units of `R = 2` and those targeting 20 bits.
The logN16 preset factors its maps into two DFT factors and two placement factors each, with `SlotsToCoeffs` diagonals at `2^30` and inner `CoeffsToSlots` diagonals at `2^54`, its first `CoeffsToSlots` factor on the raise, for batches of `2^4` to `2^10` values at `R = 16`.
The keys come from `BootstrappingKeyPolicy` under the bounds of the Security section of the bootstrapping presets, each covering its widest use with whole-limb digits, or a digit off a limb boundary where no whole limb fits the bound. The tensor key covers the result of EvalMod's widest product, which a replicated layout computes its shaping depth under the scale.
The sparse-to-dense key covers the 57-bit lifted ModUp input, with a row offset ending its gadget at the raised modulus. Its full modulus includes that offset, the gadget and the auxiliary bits. The logN16 preset takes none: the keys of its first `CoeffsToSlots` factor switch the raise back to the dense secret.

| preset | ring | levels at `2^20` | widest rotation key (digits x `k_digit` + aux) | tensor key | ephemeral key | sparse-to-dense key (offset + gadget + aux) | min precision, k = 16 / 64 |
|---|---|---|---|---|---|---|---|
| `n14_d20_k109_p22_s2c` | `2^14` | 2 | 13 x 30 + 33 | 7 x 52 + 59 | 9 x 6 + 8 | 328 + 2 x 29 + 37 | 23.31 / 22.97 bits |
| `n15_d20_k389_p21_s2c` | `2^15` | 16 | 7 x 104 + 119 | 7 x 104 + 119 | 1 x 52 + 67 | 562 + 1 x 104 + 119 | 23.31 / 23.00 bits |
| `n16_d20_k763_p22_s2c_ffr_factored_subring` | `2^16` | 30 | 3 x 416 + 432 | 2 x 520 + 536 | 9 x 6 + 8 | first-factor keys 1 x 208 + 224 | 23.24 / 23.23 bits |

The logN14 and logN16 presets advertise 22 bits of precision on the data slots, and the logN15 preset advertises 21 bits.
The precision test checks these floors on `U32_45` and, at logN15 and logN16, on `U8_40`.
On the rows of `replicated_presets`, with its own keys, the logN16 preset measures 22.94 bits at `k = 2^8` and 22.34 bits at `k = 2^10`, against 23.02 and 22.98 bits with dense maps. The test covers these rows with offset and offset-free return keys where present, and `U8_40` at `k = 64`.
The dense rows of `replicated_presets`, `n16_d20_k673_p22_s2c` in the test suite, keep the levels of the logN16 preset and advertise 22 bits, measured at 22.98.
Replicated presets accept changes to the radix, key digits and output `k`, and the factored preset also accepts `with_log_subring_gap`.

With `U8_40`, EvalMod at `2^34` raises the modulus by 48 bits, and the logN14 preset refuses it, its keys over the modulus bound:

| preset | raised modulus | widest rotation key (digits x `k_digit` + aux) | tensor key | min precision, k = 64 |
|---|---|---|---|---|
| `n15_d20_k389_p21_s2c` | 714 bits | 7 x 104 + 119 | 7 x 104 + 119 | 21.58 bits |
| `n16_d20_k763_p22_s2c_ffr_factored_subring` | 1196 bits | 3 x 416 + 432 | 3 x 364 + 380 | 23.03 bits |

## Conjugate-invariant ring

The layout also runs on the conjugate-invariant ring of degree `N`, the subring of `Z[X]/(X^(2N)+1)` fixed by `X -> X^-1`, and its `N` real slots.
A batch of `k` real values takes `kR` slots, slot `t` in class `t mod R` as on the standard ring, and the period repeats `N/(kR)` times.
The shaping polynomial must be invariant too, `g = U(X^(N/R))` with `U` in `Z[Y + Y^-1]`.
Every unit of `Z[Y]/(Y^(2R)+1)` is a power of `Y` times an invariant unit with the same class magnitudes and norm, so this ring shapes with `Y^s*U` for the shift `s` that `ShapingProfile::<ConjugateInvariant>::try_new` finds (`ShapingProfile::shift`). The profile carries its ring in its type, so a profile of one ring cannot reach the shaped rounding of the other.
Every `ShapingUnit` has one, and a `U` without one is refused.
Rounding reads the invariant coefficients, which keeps `h` invariant and rounds each tie once.

Leveled operations, polynomial evaluation, EvalMod and the conversions take the same calls as on the standard ring.
Masked constants and the masked one keep their real part, as the slot encoder does.
The conjugation, complex polynomials, the packed EvalMod and diagonals with an imaginary part are standard-only.

`ckks_ci_embed` and `ckks_ci_trace` take a replicated layout: each switches at the shaping depth under the scale, then rounds with shaping.
A conjugate-invariant ciphertext of degree `N` is bootstrapped through the standard ring of degree `2N` of its module, where the context is compiled, by composing them:

1. `ckks_ci_embed` embeds the input under its `GLWECIEmbedKey`.
2. `ckks_bootstrap` refreshes it, into a standard ciphertext one bit wider than the output.
3. `ckks_ci_trace` brings it back under its `GLWECITraceKey`, the trace spending the extra bit.

The key switches of the ring maps and the halving of the trace stay under the shaping depth, and the data slots keep the precision of the standard bootstrapping.
The two keys switch between the conjugate-invariant secret and the standard secret of the bootstrapping keys (`GLWECIKeyEncryptSk`), and cover the `k` of the ring maps at the shaping depth.
The context compiles for the standard ring, and the presets are sized for it.

## Construction outline

```rust,ignore
use poulpy_ckks::{
    api::CKKSBootstrappingOps,
    layouts::BootstrappingContextPrepared,
    presets::bootstrapping::n15_d20_k389_p21_s2c,
    shaping::ShapingUnit,
};

let preset = n15_d20_k389_p21_s2c(ShapingUnit::U32_45.layout(log_k)?)?;
let (plan, keys_layout) = (preset.plan(), preset.keys_layout());
// `scratch` covers `compile_unprepared_tmp_bytes(&module, plan)?` and the preparation of the unprepared context.
let ctx = BootstrappingContextPrepared::<MyBackend, f64>::compile(&module, base2k, plan, &mut scratch)?;
// `scratch` covers `keys_layout.generate_tmp_bytes(&module)` and `keys_layout.prepare_tmp_bytes(&module)`.
let keys = ctx
    .generate_keys(&module, &sk, keys_layout, &mut source_xs, &mut source_xe, &mut source_xa, &mut scratch)?
    .prepare(&module, &mut scratch)?;

// `input` holds `2^log_k` values at the leveled scale and `k = preset.input_k()`.
let mut output = module.ckks_ciphertext_alloc_from_infos(&preset.bootstrap_layout());
// `scratch` covers `module.ckks_bootstrap_tmp_bytes(&output, &input, &ctx, keys_layout)`.
module.ckks_bootstrap(&mut output, &input, &ctx, &keys, &mut scratch)?;
```

`BootstrappingPresetRun` in `poulpy_ckks::test_suite::presets` is a complete example, from key generation to the precision measurement.

## Validation

The CKKS test suite checks every shaped operation against the full layout on the data slots (`test_round_*`, `test_replicated_*`), every unit on a product chain, that operations which would round plainly reject a replicated input, and the bootstrapping on a small ring.
`test_replicated_parity` checks that the shaped operations give the same digits on every pair of backends, on both rings and at ranks 1 and 2, and the encryption parity suites check shaped encryption under the same draws.
`conjugate_invariant_ckks_test_suite!` runs the tests that apply to the conjugate-invariant ring, the shaped rounding on the unfolded coefficients, and `test_ckks_bootstrap_replicated_ci`, which composes the ring maps with the bootstrapping.
The ignored test `test_ckks_bootstrap_replicated_presets_with_client`, registered on the NTT backends, and the benchmark `bench_ckks_bootstrapping_with_client` of `poulpy-bench`, at the backend radix selected for each map, run the rows of `test_suite::presets::replicated_presets`, every preset at `k = 16` and `64` and the logN16 preset with factored and dense maps at `k = 2^8` and `2^10`, and check each named row against the precision it advertises. The test also checks 256 values at logN14 and logN15. `small_s2c_preset_meets_precision` runs an insecure replicated preset at `N = 2^11` in a default run.
