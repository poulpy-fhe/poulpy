# Backend crates review rules

Rules for the crates under `backends/`: the CPU crates, the oracle, the GPU crate and the proof oracle.

## Every backend

- **Same results as portable.** Every backend returns the integer results of the portable backend of its word family for every input, on both rings. A floating-point kernel may differ only in the last bits of DFT-domain values, never in a result after the inverse transform.
- **Attested links.** Each parity registration compares a type with its attested link, a chain rooted at the oracle: portable against the oracle, an accelerated type against portable or an attested sibling, a Rayon twin against its serial base.
- **Every family, every type.** Every OEP family is implemented for every backend type on every ring it serves, and each registered layer runs that layer's parity suites. A new family, required method, suite test or backend type enters every registration list in the same diff, and an omission states its reason beside the registration.
- **Specialize at the lowest level.** A backend specializes the lowest kernel reaching the operation and forwards the rest to the shared implementation. A family is hand-written only for a representation unlike the shared one.
- **Overrides share the reference's checks.** A core- or scheme-level override runs the reference's shared checks before any write, derives its sizes through the reference's helpers, and names in its doc the body it reproduces.
- **One predicate for body and query.** A fast path decides before its first write, sends every input it does not handle to the reference with the destination untouched, and shares its predicate and fallback between body and query. Registered tests reach both sides of every gate.
- **Constants carry their reason.** A tuning constant (threshold, tile, lane width, worker cap) is a named constant whose doc gives its measurement or hardware reason. An exactness bound is a named constant derived in its doc from the operand bounds and enforced by construction, never checked in the data.

## CPU kernels

- **Entry checks, then none.** A kernel asserts every precondition of its contract before its first write, draw or table lookup, through its family's shared validators and messages.
- **No per-call allocation.** Kernels take temporaries from their query's scratch or fixed stack arrays, sized by one function that both the query and the carve use.
- **Arithmetic as the contract states.** Arithmetic defined modulo the word wraps, rounding follows the contract at every boundary, and integer kernels are bit-exact with portable. A SIMD kernel hands its tail to the portable kernel.
- **Unsafe is argued.** A raw-pointer kernel bounds its farthest access once and derives every address from one base. Parallel tasks write disjoint ranges through the shared pointer wrapper, and all work joins before the call returns.
- **One slot law.** Every transform is bit-reversed, and a kernel mixing a degree-`n` operand into a degree-`N` sweep reads slot `i >> log2(N / n)`.
- **Shared drivers.** CPU backends normalize, sample and encode through the shared portable drivers, tuning only lane types; a backend implementing one itself runs that driver's contract tests. Samplers draw the exact law in value-independent time, and encoding transforms reproduce the portable arithmetic exactly.
- **Constants are recomputed by tests.** Every hard-coded arithmetic constant (primes, roots, CRT and Montgomery constants, tables) has a unit test recomputing it.

## Crate roles

- **Portable defines the plumbing.** poulpy-cpu-portable depends on no other backend crate and alone defines the default traits, the binding and registration macros and the shared CPU test suites; a helper a second crate needs moves there. It chooses no algorithm by `cfg(target_feature)`.
- **The oracle shares nothing.** The oracle depends on no other backend crate and derives every table and constant from its definition. Its bodies read as the contract's definition: plain serial loops, no SIMD, no fast path, no `unsafe`, only the required methods. Among the CPU crates it alone may heap-allocate temporaries. Its own tests check it against mathematics, never another backend.
- **Rayon twins.** A twin is a retagged marker sharing its base's handle and storage, never a copy. It returns its base's exact words for every input, pool width and nesting depth, forwarding or parallelizing every method its base specializes. Kernels shared with the base are generic over the task executor.
- **The proof oracle defines satisfaction.** poulpy-vhe-oracle is transparent and unpublished: its proofs hold in the clear every value the verifier lacks, and its verifier evaluates the circuit. It takes every ring operation and rounding from poulpy-cpu-oracle, and checks a claimed carry on exact integers with that crate's rounding and digits, since a sum can exceed the wide word. It reaches poulpy-vhe through its public items alone and registers its whole suite on both rings. Alone among proof backends it heap-allocates its temporaries and builds a module, in circuit preparation.
- **SIMD crates.** An instruction-set crate refuses a misconfigured build at compile time, detects its extensions once in its module factory, and is an empty shell off target. Kernels use unaligned loads, and AVX-512 kernels fill 512-bit registers. A kernel's doc names the portable kernel it reproduces, which its test compares with.

## GPU

- **Definitions come from portable.** Primes, tables, constants and host stages come from the portable crate. Nothing is copied, and no floating-point kernel runs on the device.
- **One generic backend.** The backend is one type generic over a sealed runtime; no code is written per runtime outside its marker and registrations.
- **Calls queue.** A backend call returns once its launches are queued, in submission order. Only `synchronize` and a transfer to the host wait, and library code never synchronizes or reads back inside an operation.
- **Bounds checked on the host.** Kernels launch unchecked, so every bound is checked on the host before the launch. Views that may overlap are passed as aliases of one buffer.
- **Launches are short.** Work that grows on one thread is cut into launches of bounded work: a launch that runs for seconds does not return on every runtime.
- **Host stages are exceptions.** An operation runs on the host only where no device kernel can serve it, through the portable implementation on host copies, which live on the heap, and a new host stage states its reason. Secrets and noise are drawn on the device, and a host copy a secret reaches is wiped.
- **Composites stay recordable.** A composite operation issues no host read, write, synchronization or allocation when its data is on the device; a change adding one states that cost.
- **Captures are exclusive.** A recording holds exclusive access to the device for the whole capture and ends the capture on drop, so a panicking body leaves nothing recording.
- **Stated runs.** A PR touching the crate states the runtimes and devices its suites ran on, and the device framework stays pinned to one exact release.

## Tests and CI

- **Backend crates instantiate.** A backend crate hand-writes tests only for its own kernels, constants and plumbing, each against an independent definition over shapes reaching every branch (tails, edges, empty sizes).
- **Overridden kernel traits have a shared check.** A kernel trait that backends override has a bit-exact check in the shared suite, called for every implementing type.
- **Probes prove dispatch.** An OEP method a composition must reach has a counting probe on a test-only backend, asserting that the composition enters it, that a call the API rejects never does, and that its query includes the probe's extra scratch when the probed body has a query.
- **Twins cross their floors.** Every split of a twin is reached by a parity test whose size crosses its parallel floor, on a pool the test installs.
- **Emulated lanes.** A test meant for a filtered or emulated lane carries a name its filter selects and a degree its budget affords.
