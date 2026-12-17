# poulpy-hal review rules

## Operations and contracts

- **No reference layer.** The contract blocks of `poulpy_hal::api` define the basis operations. A new one gets a portable kernel and an independent oracle implementation, never a `reference` module in hal.
- **Four operation classes.** Every API method is `basis` (independently defined, required), `variant` (another storage or mutation form of a defined operation, required), `derived` (a composition within its signature's scratch, defaulted) or `support` (allocation, sizing, plans, no arithmetic). Only derived operations have default bodies.
- **The contract block is the definition.** Each method has one block giving a closed definition of every visible output, every precondition a kernel asserts and what the call leaves unchanged, in the notation of `poulpy-hal/src/api/mod.rs` only. A new symbol enters that notation in the same diff, and changing a symbol's meaning is a breaking behaviour change made in the oracle and every kernel together.
- **Contracts fix values, not layouts.** A contract states DFT-domain results through `idft` and prepared operands through the polynomial they read as, never a slot order, word type or byte representation.
- **Rounding is explicit.** A normalizing, rounding or decomposing operation takes an explicit `k` and is defined through `rnd`, ties to even. No other rounding mode is added.
- **Radix and precision are arguments.** HAL layouts carry no radix or precision: operations reading digits take `base2k` and `k` as parameters. A layout's `size` never changes after construction; fewer limbs go through borrowed views.
- **Sampling is defined by laws.** A seed is typed, never a bare array: a `PublicSeed` for a mask, a `PrivateSeed` for a secret or noise, which no conversion takes to a public one. A secret or noise operation borrows its seed, which its owner erases on drop, and its contract fixes the integers it draws by the PRNG's byte stream, the seed, the law and the degree alone, never the radix, the precision or the backend. A PRNG is a type a backend opts into and a module names, and a law reads at most one stream per chunk of coefficients, never one per coefficient.

## Kernels and backends

- **Reject exactly the domain.** A kernel rejects, before any write, exactly what its contract excludes, checking first that the module serves the call degree.
- **Degree embedding is declared.** Only the operand slots a contract names accept an operand of smaller degree, bit for bit equal to the embedded dense operand and at no extra cost.
- **Calls are logically synchronous.** A backend defers execution only under the synchronization contract of `poulpy-hal/docs/backend_safety_contract.md`, where every new backend capability or obligation is stated. Library code never relies on `synchronize`.
- **Zero-copy needs a marker.** A buffer moves between backends without a copy only under a layout-compatibility marker, an `unsafe` claim of byte-identical buffers for every shape on both rings, backed by tests.
- **One rounding, one optional witness.** A rounding kernel accepts a single optional witness, preserves the ordinary result and validates the whole request before any write. Fused kernels meet the same witness and scratch contracts as their compositions.
- **The backend owns the carry.** Higher layers use the backend's quotient, remainder and sizing rules from the [normalization contract](../../poulpy-hal/src/api/vec_znx_big.rs).
- **Capture preserves dispatch.** Forward each operation and query to the selected implementation and cover reported operations in the shared suite. A fused step reports the same values in the same order as the operations it replaces.
- **Isolate the observer.** Ask the [observer](../../poulpy-hal/src/capture/mod.rs) before rounding and reject competing witness requests. Report successful operations in execution order and suppress reports from the observer's own calls.

## Tests

- **Independent expectation.** An operation's test checks a backend-independent expectation, a host computation or a recomposition through other API calls, on the edge inputs its domain admits: rounding ties, extreme and non-canonical digits, empty and mismatched sizes, every column, windows where accepted.
- **Unsafe code runs under Miri.** New `unsafe` code in hal gets a Miri-sized unit test reaching it.
