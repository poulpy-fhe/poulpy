# Poulpy VHE Tracer

`poulpy-vhe-tracer` runs a computation symbolically and produces the circuit and capture schedule for `poulpy-vhe`. It is an unpublished arithmetic backend for `poulpy-hal`. A separate numeric run supplies the values for a proof.

Run the same backend-generic function on `Tracer` and on a numeric backend. On `Tracer`, the first word of each limb holds a handle to a symbolic sum. Each term contains an integer coefficient, a power of `X` and up to two circuit limbs, possibly transformed by an automorphism. On a numeric backend, capture supplies the corresponding concrete columns.

| operation of `poulpy-hal` | on the tracer |
|---|---|
| additions, negations, copies, rotations, automorphisms | the same on symbols |
| transforms to and from the DFT domain | a copy of the symbols |
| `svp_apply_dft_to_dft`, `vmp_apply_dft_to_dft` | symbolic products, a monomial of two limbs each |
| `cnv_pvec_left_prepare`, `cnv_pvec_right_prepare` | a copy of the symbols |
| `cnv_apply_dft`, `cnv_by_const_apply` | the bivariate convolution of the limbs, each product a monomial of two limbs, the right operand read through its automorphism |
| `vec_znx_normalize`, `vec_znx_big_normalize` | a node, whose output is a value |
| `vec_znx_normalize` of a value of one limb read at another radix width than its own | a node that reads the value times a power of two |
| a product that reads a column of a secret key, or its image in another ring or degree, at another radix width than its own | a node per block that reads the column at that radix width, on one limb, then the product of what it writes |
| `vec_znx_switch_ring` to the same or a larger degree | include the source in place and retain no column. Report `Identity` at the same degree and `SwitchDegree` for an embedding |
| `vec_znx_big_normalize` with a witness | a node whose sum is the source. Carry columns hold no symbols |
| `vec_znx_gadget_decompose` | a node of digits |
| `vec_znx_add_noise`, `vec_znx_big_add_noise` | a sampled value, added |
| `scalar_znx_fill_distribution` | a column of an anchored secret, or for `TernaryProb` a private value bounded by one |
| `vec_znx_fill_uniform_source` | a public output or an internal mask the verifier regenerates from the public seed, and a mask of the circuit at the precision it is drawn with |

Optional operations use the default HAL implementations, so the tracer records each constituent operation of a fused kernel.

## A run

```rust
let tracer = Module::<Tracer>::new(n);
tracer.begin();
let input = tracer.declare_ciphertext(CircuitOperandRole::Input, Holder::Public, &ciphertext_layout);
let key: GLWESwitchingKey<_, _> = tracer.declare_evaluation_key(Holder::Public, &key_layout);
// ... the computation, on `tracer`, with these placeholders ...
let (traced, plan) = tracer.end_with_replay::<Standard>(&[Output::glwe(&result)]);
```

- The methods of a run are those of the trait `Tracing`, on the module.
- With `enable-core`, `CoreTracing::declare_ciphertext` takes a role, a holder and either a layout or a numeric ciphertext. The placeholder preserves the stored limb count even if the ciphertext's current precision is lower. With `enable-ckks`, `CKKSTracing::declare_ckks_ciphertext` also copies the CKKS metadata from the ciphertext or `CKKSLayout`.
- `declare_evaluation_key` returns the key in the form the computation reads, prepared or unprepared. `declare_automorphism_key` also takes the Galois element. Pass the stored layout with stride one to either method. To read coarser digits, apply `GGLWEPrepared::with_k_digit` to the prepared key after declaration. Bind or commit to the original unprepared key.
- `CoreTracing::declare_secret` declares an anchored `GLWESecret` with its distribution and radix width. The run can also draw a new secret during key generation.
- `declare_glwe` and `declare_gglwe` declare any other container of `poulpy-core`, such as a plaintext, which the caller allocates. For the vectors, scalars, matrices and prepared operands of `poulpy-hal`, use `declare_vec_znx`, `declare_scalar_znx`, `declare_mat_znx`, `declare_svp_ppol` or `declare_vmp_pmat`. Select `Holder::Public` for verifier inputs, `Holder::Anchored` for committed values or `Holder::Private` for prover inputs.
- `Output::glwe`, `Output::gglwe`, `Output::vec_znx` and `Output::mat_znx` name output columns. Matrix outputs follow the column order of `declare_mat_znx`.
- `end` returns the circuit. Its values are declared operands, masks that are no output, sampled noise, intermediates and outputs, in that order. Nodes follow normalization order and masks follow the order of uniform draws.
- `end_with_replay` also returns a `ReplayPlan`. Check the schedule once against the circuit, select the witness retention mode and allocate a trace for each numeric run that must remain available.

```rust
let checked = plan.prepare(&traced.circuit, Rounding::Carry, &[])?;
let mut trace = checked.allocate(&numeric_module);
trace.replay(&numeric_module, |captured| computation(captured, &mut result, &input));
```

The third argument to `prepare` lists manually supplied intermediate values. The empty slice above assumes that capture and derivation cover all of them. Reuse a trace by calling `replay` again after its previous values are no longer needed. Use `prepare_for_block::<Standard>` or `prepare_for_block::<ConjugateInvariant>` for carry widths determined by a chain.

For a run with logical accumulators at offset zero, `end` returns the circuit and a simpler `Traced::rounds` schedule. Each wide normalization names the product slot it writes, or `None` when it writes no product. Pass this schedule to `Trace::run` of `poulpy-vhe`. Shifted accumulators require a replay plan.

## A proof from end to end

The [end-to-end example](examples/prove_ckks_circuit.rs) goes from the keys to verified and decrypted results, with one function per step: write the circuit, derive the statement, commit to the evaluation key, compute and capture, bind the ciphertexts, prove, verify. The statement serves every proof and the anchor every proof under its key, so only the last four steps repeat.

```sh
cargo run -p poulpy-vhe-tracer --features enable-ckks --example prove_ckks_circuit
```

## Verifier bindings

`end_chain` returns a `TracedChain`, whose methods write what the verifier holds into the `ChainBindings` of the chain. A bootstrap needs four calls:

```rust
let keys = tracer.declare_bootstrapping_keys(Holder::Public, &plan, &layout)?;
// ... the bootstrap, on `tracer`, with these keys ...
let traced = tracer.end_chain(&[Output::glwe(&output)]);

let mut bindings = ChainBindings::alloc(&traced.chain);
traced.bind_constants(&module, &mut bindings)?;
traced.bind_glwe(&module, &mut bindings, CircuitOperandRole::Input, 0, &numeric_input)?;
traced.bind_bootstrapping_keys(&module, &mut bindings, CircuitOperandRole::Key, 0, &numeric_keys)?;
traced.bind_glwe(&module, &mut bindings, CircuitOperandRole::Output, 0, &numeric_output)?;
```

- The index counts the operands of a role in the order the run declared them. `bind_gglwe` binds a single key.
- Bindings can serve every proof of the chain: bind the keys and the constants once, and every ciphertext before each proof. A key declared `Holder::Anchored` is not bound. The verifier passes its anchor to `vhe_verify`.
- `bind_constants` writes the public constants the run encoded, such as diagonals and polynomial coefficients. The verifier takes these values from its own trace. The call refuses a public encoding whose column already held symbols and skips [committed constants](#committed-constants).
- For a run with encoded plaintexts or internal masks, use `ChainBindings::write_encodings`, which regenerates these columns and the constants. A constant declared with `Tracing` is bound by the caller.

## Committed constants

By default every encoded constant is an operand of its own that the verifier holds. Run the setup inside `with_constants` to commit to its constants once and reuse the anchors in every proof:

```rust
let context = tracer.with_constants(Holder::Anchored, || compile_setup(&tracer));
// ... declare the operands and run the computation, on `tracer`, with `context` ...
let traced = tracer.end_chain(&[Output::glwe(&output)]);

// The columns behind anchor `i` of `traced.chain.anchors()`, to give to `vhe_commit` under `AnchorLaw::Canonical`.
let columns = traced.anchored_constant(&module, i)?;
```

1. Trace the setup and computation. Each encoding inside the scope becomes a constant, including a plaintext. Explicitly declared operands keep their own holders. Consecutive encodings in one scope with the same holder, block, ring and layout form one operand. A block reading any column names the whole group. Use separate calls for independent setups. Keep tracing on one thread for the entire scope, including any surrounding rotation or routing operation. Finish all nested scopes before beginning or ending a run.
2. Commit once per anchored operand in `traced.chain.anchors()` order. Anchored evaluation keys come first, then constants, then secrets. For private weights, trace with placeholders of the same layouts and execution path. Commit to the prover's actual columns in encoding order. Keep the matching openings secret.
3. Check each anchor against the expected law and layouts with `vhe_anchor_verify`. The canonical law establishes the digit range. To identify a model, pin the expected anchor identities independently or reproduce the commitments to shared columns with agreed randomness. Check the proof backend's disclosure policy before using private weights.
4. Bind public constants once and refresh the variable inputs and outputs for each proof. Open a fresh session with the same ordered anchors and openings. Keep the numeric columns, ring, layout and column order fixed. The derivation callback uses `CircuitChain::anchored_column` to find a committed column by global anchor and column index.

Reusing commitments does not remove setup events from a replay plan. Every captured run must report all scheduled declarations in order. For cached CKKS weights, `transfer_to` on the capturing module reports the original plaintext declaration without re-encoding. A plan for a computation that starts with prepared data must describe just the events that computation reports. When using `write_encodings`, the verifier also reports the scheduled anchored declarations, using matching placeholders if needed. Only public destinations are written. Discard the bindings if the call fails.

Every anchored digit must lie in `[-2^(base2k - 1), 2^(base2k - 1))`. Extraction preserves the words without checking this caller obligation. Keep unnormalized constants public. A numeric lookup table can acquire the positive endpoint when rotation negates the most negative digit. For example, an eight-bit table containing `+128` after rotation needs a public declaration.

The tracer keeps two internal helper polynomials public whenever their coefficients exceed the signed radix. These are the CKKS shaping polynomial and the all-ones CGGI switch unit at one bit. Bind them with the other public constants.
For raw, full-width public words with a leading coefficient at least `2^62`, use `declare_vec_znx` with role `Constant` and holder `Public`, and write the numeric column to the bindings directly. The tracer reserves that range for symbolic handles. Canonical digits never reach it.

## Key generation

Use `declare_secret` for each secret the caller supplies. Capture records the secrets that generation draws itself.

| Secret | What the prover supplies |
|---|---|
| Declared, including `TernaryProb` | Commit to the caller's columns as one `Secret` operand. Keep them available for derivation. |
| Fresh `TernaryProb` | Each column is a private `Plaintext` bounded by one, with no anchor. Replay can feed it from the trace. |
| Any other fresh draw, including the sparse secret of a bootstrap | Commit to the retained columns in order under one anchor per secret, even for an unused draw. |

For direct HAL fills, draw each secret's columns consecutively in order from zero, with one distribution, degree and ring. The tracer groups anchored columns by this order. Interleaving fills of different keys is unsupported.

```rust
// Once per layout: the statement.
let secret = tracer.declare_secret(Distribution::TernaryFixed(weight), base2k, &secret_layout);
let keys = plan.generate_keys(&tracer, &secret, &layout, /* sources, scratch */)?;
let traced = tracer.end_chain(&Output::bootstrapping_keys(&keys));

// The prover runs the generation, which leaves the secrets it samples in the traces.
let numeric_keys = traced.replay.try_run(&module, &mut traces, |captured| {
    plan.generate_keys(captured, &numeric_secret, &layout, /* sources, scratch */)
})?;

// For anchor `i` to a freshly drawn, anchored secret.
let law = traced.anchor_law(i).unwrap();
let columns = traced.sampled_secret(&traces, i)?;
```

`sampled_secret` borrows the columns from a completed replay of the matching plan. Match `SampledSecret::Standard` or `SampledSecret::Invariant` and pass the views to `vhe_commit` with the law and layouts of anchor `i`. A raw `declare_scalar_znx` declaration leaves the secret's law to the caller, so `anchor_law` returns `None` for it.

Open the session with all anchors and openings in `traced.chain.anchors()` order. Bind the generated keys with `bind_bootstrapping_keys` under `CircuitOperandRole::Output`.

The verifier already has the agreed anchor for a declared secret. For a fresh anchored draw the prover sends the anchor alongside the proof. Check the expected law and layouts with `vhe_anchor_verify`. The law constrains support and any fixed weight. It makes no claim about how the randomness was chosen. Check [anchor disclosure and proof privacy](../../poulpy-vhe/docs/vhe-contracts.md#what-holds-across-proof-systems) before committing.

### Key generation with coins

When a block needs its own draws to obtain [coins](../../docs/guides/verifiable-encryption.md#coins), use a preliminary numeric run to obtain those columns.

1. Commit to the anchored draws and open the session. Feed every private input of the block with `vhe_session_feed` before calling `vhe_session_coins`. For each fresh `TernaryProb` column, use `Trace::saved` at its block-local value index and feed column zero of the returned view.
2. Restart the secret source at its original position. Keep the declared secrets and draw order fixed. Run generation again with noise from `module.source(*seed.as_bytes())` and masks from `module.public_mask_source(tag)`.
3. Bind the second run's keys and replay its traces into the session that issued the coins. Finish that session. A different draw that makes the keys inconsistent with the committed or private inputs causes verification to reject the proof.

See the [switching-key tests](src/tests/proven/secrets.rs) for both kinds of draw.

## Core operations

The `enable-core` feature registers the reference implementations of `poulpy-core` so you can trace core operations directly.
The [key switch example](examples/trace_key_switch.rs) derives a circuit and replays it on two ciphertexts:

```sh
cargo run -p poulpy-vhe-tracer --features enable-core --example trace_key_switch
```

## Limits

- Use backend-generic code with a fixed execution path. A data-dependent branch would inspect a symbolic handle. Declare values computed outside the HAL as operands.
- Normalize between successive products. A term with more than two factors causes a panic.
- A sampled secret has a power-of-two degree. Noise is centered binomial.
- All factors read by one circuit node must share a radix. A gadget row can read a fresh scalar alone at one bit. A sum with a declared one-bit input needs a common signed radix of at least two bits before adding the scalar.
- Reading a carry column written by a normalization causes a panic.
- The tracer does not implement `vec_znx_big_inner_sum`, `vec_znx_big_col_weighted_sum` or `vec_znx_big_scalar_product`.
- Reading a value at another radix requires a single limb. In a product, that limb must be a column of a secret with coefficients in `{-1, 0, 1}`, or its image by a map other than the relative trace, read at two bits or more.
- Only `vec_znx_copy` takes a window of coefficients. It reads the first coefficients of a whole column, and writes a constant or a zero-padded column over zeros. Any other window causes a panic, unless it reads zeros.
- An LWE that a kernel wrote holds the first coefficients of a GLWE column. Only a blind rotation takes them, so `lwe_keyswitch` and `glwe_from_lwe` refuse such an LWE.
- Declare an LWE below the ring degree with `BinFheTracing::declare_public_lwe`, which pads its columns with zeros.
- `glwe_expand_lwe` past its first sample and `glwe_expand_lwe_matrix` read later coefficients, so the tracer refuses them.
- Each module traces one run at a time. After a panic, call `begin` to trace again.

## Workspace dependency

Use it through a path-only development dependency within the workspace.

```toml
[dev-dependencies]
poulpy-vhe-tracer = { workspace = true, features = ["enable-core"] }
```

## CKKS

The `enable-ckks` feature registers CKKS evaluation, secret-key encryption and decryption on both rings.
Use `end_chain` for switches to a smaller degree, invariant embeddings and relative traces.
It returns checked blocks, the ordered replay schedule and the block-local address of each declared operand.
Its circuits list the uniform columns of the run as their masks. The verifier binds those it regenerates with `write_encodings`.
A traced chain has no coins. To state how a block draws its masks and noise, rebuild the chain from its circuits and blocks, with `CircuitChainBlock::with_coins` on that block.
`CKKSTracing::declare_bootstrapping_keys` returns the symbolic key set of a bootstrap, and `bind_bootstrapping_keys` binds the generated one, as [above](#verifier-bindings).
See [chain replay](../../poulpy-vhe/README.md#chain-replay) for allocation, refill and verifier bindings. The transparent oracle proves traced chains in tests.
The [bootstrap tests](src/tests/proven/ckks/bootstrap.rs) trace whole bootstraps at a small degree, one of them across both rings.

Encoded plaintexts use the integer columns of the public encoder.
CKKS setup explicitly declares fixed diagonals and other program constants, and ordinary encoders declare plaintexts.
The encoders compute the digits a numeric backend does, and the tracer keeps those of the constants for `bind_constants`. It refuses to decode a plaintext.
To regenerate the encodings, the verifier calls `write_encodings` with its agreed setup, including one declaration per shaping polynomial and radix in each ring of a capture.
The first use fixes that polynomial's holder for the run, including later uses in other scopes.
For example, `U4_10` has coefficient 577, so it can be anchored at a twelve-bit drop and stays public at a six-bit drop.
Direct PaCo branch encodings depend on the input. The tracer refuses them inside either constant scope. Outside the scope, the verifier uses its original input, the context's branch shifts and `paco_branch_encodings` at the agreed scalar precision, with scratch from `paco_branch_encodings_tmp_bytes`.
The tracer rejects both SHIP coefficient methods, including calls with a public source, and accepts PaCo encodings only from the original verifier input.
An encryption reads an anchored secret key. Its noise is a sampled value and its mask a uniform column that the verifier holds: from the ciphertext, or regenerated with `write_encodings` when a replicated layout rounds a wider encryption. Only a block with coins states how its masks were drawn.
The [key generation tests](src/tests/proven/ckks/bootstrap/key_generation.rs) prove whole [bootstrapping key sets](#key-generation), with the secrets sampled for the encapsulation and for EvalMod on the conjugate-invariant ring. The key generation of SHIP is not supported.

## Binary FHE

The `enable-bin-fhe` feature selects the ordinary CGGI, circuit bootstrap and BDD references with symbolic switch and rotation dispatch.
Declare key rows, prepare them through the ordinary factories, and supply public LWE operands with `declare_public_lwe` of the trait `BinFheTracing`.
Build a lookup table on a numeric module before the run, then declare it on the tracer with `LookupTable::declare`.
CGGI switching is scoped to rotation and consumes the actual source limbs, including internal key-switch results.
The LWE dimension must fit the ring degree and its radix must be in 1 through 62.
For extended tables use `with_public_route` with the verifier's numeric ciphertext.
The circuit fixes each routed digit, including skips, to the signed switch of the symbolic input.
Reproduce `blind_rotation_switch_unit` once for every extended switch and every switch dropping precision.
For compressed keys, pass the same private LWE column to each row through coefficient selection.
The verifier expands one public seed per key, then branches in row and column order to regenerate the masks consumed during encryption.
Repeat the schedule for decompression when the masks stay internal.
The [binary FHE tests](src/tests/proven/tfhe.rs) show this binding and check circuit bootstrapping followed by byte complement with value, sum and carry witnesses.
