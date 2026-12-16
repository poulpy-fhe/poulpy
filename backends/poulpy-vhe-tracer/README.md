# Poulpy VHE Tracer

A backend of `poulpy-hal` that computes nothing and renders the circuit of what it is run on, for `poulpy-vhe`.

`Tracer` implements the required operations of `poulpy-hal` on symbols.
A limb holds, in its first word, a handle to a sum of monomials, each an integer times a power of `X` times one limb of a value of the circuit, or the product of two, read through an automorphism or not.
A computation written against any backend runs on a module of `Tracer` unchanged, on operands that hold no data, and leaves a `Circuit`: the same function then runs on a backend that computes, which writes the values of that circuit.

| operation of `poulpy-hal` | on the tracer |
|---|---|
| additions, negations, copies, rotations, automorphisms | the same on symbols |
| transforms to and from the DFT domain | a copy of the symbols |
| `svp_apply_dft_to_dft`, `vmp_apply_dft_to_dft` | symbolic products, a monomial of two limbs each |
| `cnv_pvec_left_prepare`, `cnv_pvec_right_prepare` | a copy of the symbols |
| `cnv_apply_dft`, `cnv_by_const_apply` | the bivariate convolution of the limbs, each product a monomial of two limbs, the right operand read through its automorphism |
| `vec_znx_normalize`, `vec_znx_big_normalize` | a node, whose output is a value |
| `vec_znx_normalize` of a value of one limb read at another radix width than its own | a node that reads the value times a power of two |
| a product that reads a column of a secret key at another radix width than its own | a node that reads the column at that radix width, on one limb, then the product of what it writes |
| `vec_znx_switch_ring` to a degree its source divides | the symbols of the source, included in place; its map retains no column |
| `vec_znx_big_normalize` with a witness | its node; the columns of a carry are left without symbolic content, and a sum is its source |
| `vec_znx_gadget_decompose` | a node of digits |
| `vec_znx_add_noise`, `vec_znx_big_add_noise` | a sampled value, added |
| `vec_znx_fill_uniform_source` | a public output or an internal mask the verifier regenerates from the public seed, and a mask of the circuit at the precision it is drawn with |

An optional operation keeps the body `poulpy-hal` derives, so a fused kernel is traced as the kernels it composes.

## A run

```rust
begin(&module);
declare_vec_znx(&module, CircuitOperandRole::Input, Holder::Public, base2k, &mut a, 0..cols);
// ... the computation, on `module` ...
let Traced { circuit, rounds } = end(&module, &[output_vec_znx(&res, base2k, 0..cols)]);
```

- `declare_vec_znx`, `declare_scalar_znx`, `declare_mat_znx`, `declare_svp_ppol` and `declare_vmp_pmat` make the columns of a container an operand of the run, with its role and who holds it: the verifier (`Holder::Public`), an anchor (`Holder::Anchored`) or the prover (`Holder::Private`).
- `output_vec_znx` and `output_mat_znx` name the columns of a container as an output operand, a matrix in the order `declare_mat_znx` reads one.
- `end` names the outputs and renders the run. The values of the circuit are the operands in the order they were declared, then the noise the run drew, then the values between them, then the outputs. A node states a normalization, in the order the run normalized. The masks of the circuit are the uniform columns the run wrote, in the order it wrote them.
- `Traced::rounds` gives, per normalization of a sum on wide words, the place of the node that states it among the nodes with a product, `None` for a sum without a product. A run on `poulpy_hal::capture::Capturing<BE>` reports its roundings in that order, so `poulpy_vhe::capture::trace_run` fills the `Trace` of the circuit from it.

With the feature `enable-core`, `Tracer` registers the references of the families of `poulpy-core`, so an operation of `poulpy-core` is traced by calling it.

## Limits

- The computation is generic over its backend, and the operations it runs do not depend on the data: a branch on the content of a limb reads a handle.
- What a caller computes outside `poulpy-hal`, on the words of a container, the tracer does not see. Such a value is an operand.
- A product of a product has no node, and the run panics: a node has terms of at most two factors, so a normalization lies between two products.
- Sample secrets on a numeric backend and declare them as operands before use.
The optional ternary bridge draw is a private value bounded by one. Other fresh secret distributions are refused.
- The noise is of the centered binomial alone.
- The carry of a rounding is no value of a circuit: a kernel that reads a column a normalization wrote it into panics.
- A smaller polynomial enters a larger ring by degree inclusion. The three wide reductions used by LWE remain outside the tracer.
- A value read at another radix width than its own has one limb: alone in a normalization it is any value, and in a product it is a column of a secret key, whose coefficients are in `{-1, 0, 1}`.
- The module holds the run behind a lock, and a module traces one run at a time.

This crate is unpublished (`publish = false`).
Use it through a path-only development dependency within the workspace.

```toml
[dev-dependencies]
poulpy-vhe-tracer = { workspace = true, features = ["enable-core"] }
```

## CKKS evaluation.

The `enable-ckks` feature registers deterministic CKKS evaluation on both rings.
Use `end_chain` for switches to a smaller degree, invariant embeddings and relative traces.
It returns checked blocks, the ordered replay schedule and the block-local address of each declared operand.
See the [VHE replay instructions](../../poulpy-vhe/README.md#status) for allocation and refill.
Use `end_with_replay` and `replay_run` for a single typed circuit.

Encoded plaintexts use the integer columns of the public encoder.
CKKS setup explicitly declares fixed diagonals and other program constants, and ordinary encoders declare plaintexts.
The verifier calls `bind_encodings` with its agreed setup, including one declaration per shaping polynomial and radix in each ring of a capture.
For direct PaCo the verifier uses its original input, the context's branch shifts and `paco_branch_encodings` at the agreed scalar precision, with scratch from `paco_branch_encodings_tmp_bytes`.
The tracer rejects both SHIP coefficient methods, including calls with a public source, and accepts PaCo encodings only from the original verifier input.
Fresh CKKS encryption and key generation require randomness relations beyond deterministic evaluation.

The `enable-bin-fhe` feature selects the ordinary CGGI, circuit bootstrap and BDD references with symbolic switch and rotation dispatch.
Declare key rows, prepare them through the ordinary factories, and supply public LWE operands with `tfhe::public_input`.
CGGI switching is scoped to rotation and consumes the actual source limbs, including internal key-switch results.
The LWE dimension must fit the ring degree and its radix must be in 1 through 62.
For extended tables use `tfhe::with_public_route` with the verifier's numeric ciphertext.
The circuit fixes each routed digit, including skips, to the signed switch of the symbolic input.
Reproduce `blind_rotation_switch_unit` once for every extended switch and every switch dropping precision.
For compressed keys, pass the same private LWE column to each row through coefficient selection.
The verifier expands one public seed per key, then branches in row and column order to regenerate the masks consumed during encryption.
Repeat the schedule for decompression when the masks stay internal.
The [binary FHE tests](src/tests/proven/tfhe.rs) show this binding and check circuit bootstrapping followed by byte complement with value, sum and carry witnesses.
