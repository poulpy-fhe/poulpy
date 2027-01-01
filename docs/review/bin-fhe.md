# poulpy-bin-fhe review rules

## Structure and names

- **Layouts and setup.** Keep ciphertexts, keys, LUTs and plans with their shared layout checks. Algorithm selection and bootstrapping setup stay separate from storage.
- **Circuits are independent of words.** Circuit descriptions depend only on bits and nodes. Integer operations select a circuit and call the BDD executor. Selection operations must also work without a circuit.
- **Operation traits live in `api`.** Every replaceable operation, LUT construction included, is an API trait under `api`; other blanket `Module<BE>` impls are only data helpers. A convenience method on a container forwards in one line to a public API trait.
- **No scheme prefix.** Names lead with the object acted on (`glwe_cmux`, `blind_rotation_`, `circuit_bootstrapping_`, `fhe_uint_`), and the `FheUint` arithmetic traits are receiver traits.
- **Algorithms are type markers.** A blind-rotation algorithm is a zero-sized marker, the type parameter of its keys and keyed traits, selecting the algorithm only, with no runtime switch. API traits take the marker or integer type first and `BE` last.
- **No unsafe.** `unsafe` appears only on the OEP trait declarations and their impls.

## Execution

- **Execution is backend agnostic.** No execution path takes a host bound or assumes a DFT limb layout. A host step on an execution path is its own OEP operation, and the execution traits stay callable on an opaque backend.
- **Operands at the module degree.** Bodies assert it, and allocators take the module and infos.
- **Threads change no bits.** A `_multi_thread` form takes `threads` first and gives bit-identical outputs for every thread count and executor; the serial form is its derived default at one thread. Worker-read data is `Sync`, with no `'static` bound.
- **Setup stays out of execution.** Prepared-plan execution uses only the plan, prepared key, operands and scratch. Plans record their parameters and executions assert against them, and queries take metadata only, never a LUT, plan or ciphertext.
- **Composites move together.** Preparation, decompression, transfer and execution of a composite key check and carry every component, and iteration over a key map runs in ascending element order.
- **A flag bypass never escapes.** A canonical-flag bypass sets the flag only on a local temporary fed straight to one tolerant reader, and the value is normalized before anything copies it out.
- **Generated circuits are regenerated.** Generated circuit data changes only as regenerated output, the PR stating its provenance.

## Tests

- **Three suites.** Correctness bodies, backend parity and same-seed comparisons of randomized operations with their reference each register in their own suite macro, the last two on every backend type.
- **Parity sweeps.** A parity body sweeps the axes its query and circuit depend on: radix, precision, spare capacity, thread counts, assign and out-of-place forms, object reuse.
