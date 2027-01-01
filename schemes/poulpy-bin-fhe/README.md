# poulpy-bin-fhe

Binary and gate-level FHE built on `poulpy-core` and `poulpy-hal`: blind
rotation, circuit bootstrapping, and BDD-based encrypted integer arithmetic.
The crate depends on no concrete backend.

## User-facing API

Import operation traits from [`api`](src/api/mod.rs) and ciphertexts, keys, LUTs and plans
from [`layouts`](src/layouts/mod.rs). [`bootstrapping`](src/bootstrapping/mod.rs) supplies the
`CGGI` algorithm marker. [`encoding`](src/encoding.rs) defines the packed word representation.
[`circuits`](src/circuits/mod.rs) describes the binary decision diagrams used by integer operations.

- [Blind rotation](src/api/blind_rotation.rs) exposes LUT evaluation, standard
  and compressed key encryption, decompression, preparation, and LUT helpers.
- [Circuit bootstrapping](src/api/circuit_bootstrapping.rs) exposes constant
  and exponent execution, reusable plans, key encryption, and preparation.
- [Selection](src/api/selection.rs) groups CMux, CSwap, rotations by encrypted bits, selection and retrieval.
- [BDD execution](src/api/bdd.rs) evaluates circuits on prepared bits. The [integer operations](src/api/arithmetic.rs)
  support `u8`, `u16`, `u32`, `u64` and `u128`. The polynomial degree must be a multiple of
  the word width. Addition, subtraction, multiplication and negation wrap. Shifts and rotations reduce counts
  modulo the width. Signed comparisons, extrema and arithmetic right shift use two's complement.
- [Multiplication and division](src/api/arithmetic/staged) use prepared inputs. Multiplication needs
  at least two polynomial coefficients per word bit. Signed `div` truncates toward zero and wraps
  on overflow. Unsigned `divu` rounds down. Both return all ones for a zero divisor.
- [Conditional selection](src/api/arithmetic/select.rs) uses one prepared bit to choose between
  two packed words in one CMux.

Use the selected module's scratch query for the actual inputs and output.
The per-bit BDD circuits have serial and parallel scratch queries. Multiplication and division
use serial stages. For repeated division, build a `FheUintDivisionPlan` once for the signed
or unsigned operation and pass its `layout()` to the corresponding scratch query.
For repeated preparation, build one constant-output plan with
`key.parts().0.prepare_to_constant(&module, 1, 1, &output_layout)` and pass it to
`FheUintPrepared::prepare_with_plan` for each word.
The API module documentation includes generic examples; key convenience methods
remain available, and traits that moved to `api` keep their domain-module paths.

## Bootstrapping parameters

Before key generation, import `poulpy_core::security::ValidateSecurity` and call
`layout.validate_security_128(glwe_secret)` on a `BlindRotationKeyLayout` or
`CircuitBootstrappingKeyLayout`. Pass the GLWE secret description or a reference
to the sampled GLWE secret. The check covers the full modulus of each GLWE key,
including the auxiliary guard. A circuit bootstrap checks the blind rotation,
automorphism and tensor keys. Use `validate_security_against` for another table.

The [vendored table](../../poulpy-core/src/security/mod.rs) excludes plain LWE,
block-binary secrets and the `TernaryProb(0.5)` GLWE law used in the test suite.
The [test presets](src/test_suite/circuit_bootstrapping.rs) exercise encrypted
messages only. A deployment needs bounds for the chosen GLWE degree and law
and for the input LWE dimension, law, block size and modulus. It also needs a
decryption failure target supported for the input noise, message domain, LUT
and key layouts. The [arithmetic failure model](../../docs/guides/base2k-failure-probability.md)
addresses numerical errors in polynomial products separately.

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

Backends opting into core reference compositions implement `oep::SwitchObserver` to receive
the body and mask digits after a successful CGGI modulus switch.
