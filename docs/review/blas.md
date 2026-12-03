# poulpy-blas review rules

## Structure and names

- **Application agnostic.** Code, docs, tests and bench labels speak of matrices, vectors, grids and blocks, never of an application built on the crate.
- **Compose poulpy-ckks through its API.** References compute only through blas OEP methods and poulpy-ckks API traits, and every `k` or layout a map leaves comes from poulpy-ckks's queries, never a local formula.
- **Names.** Families are `BlasMat<Family>`. An operation on another encoding than the block grid ends its name with that encoding (`_pt`, `_diagonal`) in every layer, query, validator and test. The sides of a product are types, and arguments follow the product order.

## Validation and queries

- **Metadata-only validators.** Every operation has a public `validate_blas_<op>` reading metadata only, which every implementation calls first; it then asserts its scratch, works, and stamps.
- **Fixed error order.** Every implementation returns the reference's errors in its order before any write to `res`: structure, then keys, then poulpy-ckks's budget errors, which pass through as raised. blas adds no error type, and an operation panics only on scratch and on invariants its validator guarantees.
- **Planning queries.** Every operation has public key-use, output-layout and scratch queries, and every product a radix helper. They read shapes and layouts only, never public values, and share the implementation's helpers and predicates.
- **Client-side key sets.** Every key-consuming operation has a key set computable on the host from the plan alone, equal to the keys the operation looks up.

## Algorithms

- **Paths through the plan.** Algorithm paths are selected through the plan and each keeps its circuit; a new path updates every reader of the plan in one diff. A metadata-chosen path is decided by one predicate shared by validator, implementation, queries and tests.
- **Hints and order change no bits.** Every mix of prepare hints gives the same bits, and implementations add transform-domain terms in the reference order.
- **Module degree, both rings.** Operands are at the module degree, and slot arithmetic is ring generic, never `n / 2`.
- **Lazy inputs, bounded sums.** Operations accept flag-clear inputs, and a sum normalizes its accumulator in place before the term that would exceed the headroom bound.
- **Bounded heap, one level of concurrency.** Temporaries outliving a nested call come from the module's factories, allocated once per call and refilled, and a streamed product keeps its heap independent of the inner dimension. blas spawns no thread and keeps no cross-call state.

## Tests

- **Every suite covers a new operation.** A new operation gets a value test on its plan's key set alone, guard cases for every rejected input, key-use, metadata and batch-record cases, parity with lazy inputs and budget failures, and a run one byte short of its query.
- **Opaque parity, clear host math.** Parity bounds both sides only by the blas traits and compares outputs, errors and key lookups. Host math is unit-tested in the clear.
