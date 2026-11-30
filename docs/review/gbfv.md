# poulpy-gbfv review rules

## 1. Scheme model

- **`t` is a ring element.** A new operation takes a `GBFVPlaintextModulus` and holds for every `t`, never assuming an integer: dividing by `t` goes through `numerator / characteristic`, and its tests run a constant and a non-constant `t`.
- **Subrings.** A new operation taking a ring element accepts it in its smallest subring and acts through the embedding `X -> X^(N/n)`, with a test at `n < N`.
- **Encoding stays free of `t`.** A new encoding operation reads no `t`, reduces nothing modulo `t` and takes its constants from the generic encoder: only an operation that fixes a plaintext modulus (encryption, decryption, plaintext arithmetic) or a multiplier preparation, flattening encoded constants modulo the defining modulus of their map, reduces modulo a plaintext modulus.
- **One encoder per slot space.** A new operation combining plaintexts takes one encoder, so their slots line up, and positions come from its slot order, tested against the automorphism the operation relies on.

## 2. Integration with the workspace

- **Core first.** A new polynomial or ciphertext layout wraps its core layout, code that does not depend on `t` goes in core or hal, and a missing seam is added there, never reimplemented in gbfv.
- **Large integers stay on the host.** `UBig` and `IBig` appear only in setup, host-named adapters and CPU kernels, and a new host operation is an adapter over a backend-operand operation, with one transfer each way. Their workspace in a CPU kernel is the only per-call heap allocation allowed, as the arena holds no `UBig`.
- **No width or CRT assumption.** New code on residues takes its width from the encoder, never from a word, `i128` or a CRT split of `p^e`, and its tests run at 49 and 186 bits.
- **Tables follow their inputs.** A new table depending on `p`, `e` or `t` lives on the object owning those values and is built once; a table depending only on the degree lives in `ModulePlanCache`.
- **Encoder degrees.** A new per-degree table or slot sweep runs from degree 1 to `encoder.n()`, not from `BE::MIN_DEGREE`, because the encoder serves degrees the module floor excludes.

## 3. Backends

- **New hooks.** A new hook has a contract block, a portable kernel and an oracle body, as a hal basis operation, with no `reference` module; a composition of hooks is a derived default.
- **Hooks stay device-ready.** A new hook takes backend operands in a fixed format and keeps its working format private, and a value precondition generic code cannot check is a `domain` line of its contract.

## 4. Tests

- **Two suites.** A new test of one backend against its model is a `pub fn test_<op>[_qualifier]` in `test_suite/noise/<family>.rs`, registered in `gbfv_backend_test_suite!`, and a new comparison of two backends a `test_<op>_parity` in `test_suite/parity/<family>.rs`, registered in `gbfv_parity_test_suite!`, the randomized encryption in `gbfv_encryption_parity_test_suite!`.
- **One file per family.** `<family>` is the file name of the operation's API family, or of the bootstrapping layout under test (`bootstrapping_setup`), the same in both suites.
- **Suites share only helpers.** A fixture, model or exact-scratch wrapper used by both suites or by two families is `pub(crate)` in `test_suite/helpers/<family>.rs`, one used by a single test file stays private in it, and `noise` and `parity` never import from each other.

## 5. Organisation

- **Host arithmetic in `numerics`.** A new big-integer or host polynomial helper goes in the private `numerics` module, never beside its first caller.
- **Setup material in `bootstrapping`.** A new generator of setup material (constants, map factors, polynomials) is crate-visible in `bootstrapping/` and reached through `GBFVBootstrappingSetup`, and measurement code lives there, never in `layouts`.
- **Parameter sets in `presets`.** A new parameter set is a `presets` item that validates its key layouts against core's security table and states what was measured, which the test suite and the benches read.
- **The schedule holds every precision.** A precision a bootstrapping step runs at is a field of `GBFVBootstrappingLevels`, and what sizes its scratch comes from the setup or the keys, never an extra argument.
- **Operand bounds.** A ciphertext operand is bounded by `GBFVCiphertextToBackendRef` or `GBFVCiphertextToBackendMut`, and an API trait bounds its backend by `Backend`, or by the hook whose plan type a signature names.

