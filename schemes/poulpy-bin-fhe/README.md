# poulpy-bin-fhe

Binary and gate-level FHE built on `poulpy-core` and `poulpy-hal`: blind
rotation, circuit bootstrapping, and BDD-based encrypted integer arithmetic.
The crate depends on no concrete backend.

## User-facing API

Import operations from `poulpy_bin_fhe::api`; they are also re-exported at the crate root.
Every operation follows `API -> delegate -> OEP`, including LUT construction;
key allocation and sizing are direct on the module. Backends explicitly select
their implementations.

- [Blind rotation](src/api/blind_rotation.rs) exposes LUT evaluation, standard
  and compressed key encryption, decompression, preparation, and LUT helpers.
- [Circuit bootstrapping](src/api/circuit_bootstrapping.rs) exposes constant
  and exponent execution, reusable plans, key encryption, and preparation.

Each execution trait includes its scratch queries. Use the selected module's
query for the actual inputs and output before calling the matching operation.
The API module documentation includes generic examples; key convenience methods
remain available, and traits that moved to `api` keep their domain-module paths.

## Backend integration

Public traits in `api` delegate to explicitly implemented `oep::*Impl`
contracts. Algorithms built from core/HAL operations live in `reference`;
simple compositions of binary-FHE operations are crate-private derived defaults.
The CGGI algorithm marker is independent of backend and scheduling selection.

Implement the required operation families in the backend crate, or select the
provided implementations with `impl_bin_fhe_reference_full!(MyBackend)`.
A backend can instead select individual families and replace an operation,
including its scratch query. Delegates add no reference implementation bounds.

See [operation contracts and migration](docs/bin-fhe-contracts.md) for the
family map, scratch rules, host boundaries, and parity requirements. Concrete
build commands and runnable examples belong in the [repository README](../../README.md)
and backend crates.

## Validation

Register `bin_fhe_parity_test_suite!` beside each backend's scheme opt-in,
passing both `backend_ref` and `backend_test`. Either can be a previously
validated implementation; no fixed comparison backend is required. Shared
coefficient inputs and raw keys are transferred identically, prepared
independently, and checked for exact coefficient and metadata parity. Tests
use each implementation's advertised scratch with poisoned guard regions.

The separate `bin_fhe_backend_test_suite!` checks mathematical correctness and
complete encrypted arithmetic workflows. Host fixture requirements of that
suite do not constrain the operation contracts or paired execution interface.

`bin_fhe_reference_test_suite!` separately checks the callable key-encryption
references against selected operations on one backend, from the same seeds. It
requires the reference bodies' lower-layer capabilities; replacement
backends can use the paired suite without these extra requirements.

**Declarations.**
During blind-rotation key setup, `oep::BlindRotationDeclare` identifies the secret projections and monomials before use.
Its methods do nothing by default. Ordinary and compressed setup project each coefficient directly into a reusable scalar in backend scratch.

With `poulpy-bin-fhe/capture`, the factory declares each table before normalization during setup.
For a table or plan built outside the run, this feature provides `declare`. Call it once before use.

Regenerate the public word with `encode_word_host` for packed encryption or `reference::bdd::for_each_word_bit` for prepared encryption.
Reassemble a verified two-bit plaintext with `FheUint::decode_plaintext_host`.

**Capture and replay.**
All 23 OEP families select their reference algorithms and scratch queries through the core marker.
Enable `poulpy-bin-fhe/capture` for the numeric CGGI switch observer on the capturing backend of `poulpy-vhe`.
Key generation projects each scalar from the same private secret and prepares signed monomials by public exponent.
Regenerate internal masks from the agreed public seeds in key, row and column order.
The optional bridge secret is a private ternary column whose support is checked without disclosing a seed or proving randomness.
Rebuild tables and bootstrap plans from the agreed mode, domain, precision, row spacing, direction and extension, and reproduce the final polynomial order and drift of a declared table on the verifier.
