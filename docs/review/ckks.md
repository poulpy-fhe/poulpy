# poulpy-ckks review rules

## Structure and names

- **Containers hold data, modules compute.** Computations are `Module<BE>` traits; container methods only manage data or are host-named codecs.
- **Core through its public seams.** A CKKS reference reaches core through core's API and hooks, and a missing seam is added in core. CKKS code holds only scale, budget and offset accounting, encoding and the Galois-to-key map: scale-agnostic engines live in core.
- **Scalar-generic seams.** Anything generic over the encoding scalar is its own OEP family, never a parameter of a scalar-independent one.
- **Names.** The qualifier names the second operand: `_pt` a plaintext (a constant is a plaintext, never a "cleartext"), `_prepared` a prepared operand, `_host` a host adapter, none for a ciphertext. Operands are `a`, `b`, `pt`, `keys` and `ctx`, bounded by infos and backend-view traits, never a concrete container. No name carries a value kind.

## Errors and validation

- **Typed refusals.** A condition the caller can fix returns a `CKKSCompositionError` carrying as `op` the public method that raises it, never a private helper, and a new variant exists only for a condition callers branch on. Scratch shortfalls, invariants and backend failures are the untyped internal error, and setup adds context to an error without flattening it into a string.
- **Validate, stamp, then work.** A fallible body checks the structure of every term and output (degrees, layouts, scales), then keys and budget, then stamps, then computes.
- **Plans validate once.** A plan or setup type validates at construction and makes invalid shapes unrepresentable; its evaluators re-check only what depends on runtime operands.

## Degree, ring and keys

- **Any degree up to the module's.** Operations take ciphertexts of any degree up to the module's, and take temporaries, Galois elements and slot counts at the operand's degree, from the ring's queries, never a standard-ring formula. A plan compiled at one degree refuses operands of another.
- **Standard-only by need.** A family is standard-only when it needs complex slots or standard-ring automorphisms.
- **Keys at the decomposed `k`.** Keys are sized, checked and looked up at the `k` the switch decomposes, and a pipeline validates every key before any work.
- **Key sets from the schedule.** A key-consuming pipeline derives its Galois elements from the schedule it evaluates, never a hand-kept list, and a rotation by the identity looks up no Galois key.

## Metadata

- **Every operation stamps everything.** Every operation, overrides included, stamps every metadata field of its output. The budget is always derived as `k - log_delta`, never stored.
- **No rescale operation.** Products rescale through the convolution offset, results land at `res.k()`, and rounding is the one precision reduction.
- **One formula per accounting rule.** Offsets, budgets and scales each come from one shared helper, fused paths included, never re-derived at a call site.
- **Stamp before the rounding write.** Offsets are computed against the pre-stamp `res`, and the final metadata is stamped before any step rounds into `res`.
- **Labels compose.** Sums, products and transformations stamp the `join` of the operands' slot kinds and the minimum of their sparsities. A finer label needs an identity proving it, and merging distinct inputs clears the sparsity.

## Laziness

- **Lazy linear operations.** Additions and subtractions write raw limb sums and clear the flag; products, rotations, key switches and decryption output canonical values. A limb-wise operation skips its aligning shift only when the metadata proves the limbs line up.
- **Smallest `k`.** A pipeline runs each stage at the smallest `k` the remaining circuit needs.

## Plaintexts and numerics

- **Exact value counts.** Encoders and decoders take exactly the number of values their layout defines, one per coefficient or slot, or per distinct slot of a replicated layout, and refuse any other count. A non-finite or out-of-range value is rejected before any write.
- **Byte-identical setup.** Encoding, decoding and setup constants are byte-identical on every backend and platform. Setup math goes through `CKKSFloat`, never platform math, and irrational constants never pass through `f64`.

## Plans, bootstrapping and presets

- **One API per step.** A bootstrap flavour is a plan setting, never a method. A step's doc says what it does according to the plan and links it; routes and parameters are documented once, on the plan's types.
- **One generator, one model.** Every homomorphic DFT factor comes from one generator, and key layouts, entry checks and the `k` of each stage derive from one model, so a route change updates them together.
- **`consumed_bits`.** Every compiled plan or approximation exposes the budget its evaluation consumes, which the evaluation checks before any write.
- **Presets.** A public preset states its measured precision, derives its key shapes from their use, takes the modulus bound of each secret from core's security tables, and is pinned by a test.

## Serialization and secrets

- **Ciphertexts serialize as GLWE.** A CKKS ciphertext serializes as its GLWE with no CKKS header, and key bundles store core key types.
- **Setup secrets.** A secret that setup creates is drawn from a caller-passed source and tagged as encapsulated; an ephemeral one never leaves its call.

## Tests

- **Exact expectations.** Exact operations compare against values computed from the quantized inputs, never an absolute tolerance. Approximating pipelines use precision statistics against a floor that states its measurement.
- **Metadata is asserted.** Tests assert output metadata against values computed from the inputs, and budget use against `consumed_bits()`.
- **Sweep what is stamped.** Tests and parity sweep each metadata dimension the operation reads or stamps: narrower and wider destinations, off-grid `k`, unequal scales, sparsity, slot kinds, smaller degrees, rank 2, lazy and canonical operands.
- **Independent references.** A transform is tested in each direction against a reference independent of production code, not only by a round trip. Encoding parity is exact, byte for byte.
