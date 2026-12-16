# Workspace review rules

Rules shared by every crate; the crate files add only what is specific to them. A rule states a design decision or a naming grammar. What the code does is read from the code.

## Conformance

- **Follow the existing code.** A new operation, layout, key type, family, macro, test or doc is built like its closest existing sibling: same layers and files, name grammar, signature and argument order, checks, scratch and metadata handling, docs, tests and registrations. Review it against that sibling; each difference needs a reason the PR states.
- **A change lands whole.** The diff adding or changing an item updates every place its siblings appear: each layer and tier (unprepared, compressed, prepared), allocation, sizing, views, transfer, serialization, preparation, every backend's implementations and registration lists, tests, docs and CHANGELOG.
- **Minimal code.** A change adds the least code meeting the contract: no duplicate of an existing workspace item under any name, an existing sibling generalized (a parameter, a bound, a slice argument) rather than copied, and the shortest composition at equal result and cost.
- **Minimal visibility.** An item is private, `pub(crate)` only for another module of its crate, and `pub` only for a caller in another crate that no public API serves, or by contract (the `_reference` twin of an API method, macro expansion targets, user entry points). A new library item has a library caller or an out-of-tree caller the PR names, and test-only items live in the test suites.
- **Imports at the top.** Types and traits are imported at the top of the file and used by bare name, never spelled as a crate path in a signature, bound or body, unless the bare name would clash. Exported macro bodies keep absolute paths.

## Crates and features

- **Dependency direction.** hal depends on no poulpy crate, core and vhe on hal, ckks, gbfv, bin-fhe and mhe on hal and core, blas on hal, core and ckks. A crate above hal takes vhe only behind its `vhe` feature, and vhe names no crate above hal. Library crates never depend on a backend crate, even as a dev-dependency, and backends take scheme crates only behind `enable-<scheme>`.
- **No backend in library crates.** Library code, docs, tests and doc examples name no backend type, backend crate or instruction set. Registrations and runnable examples live in backend crates, or in an unpublished crate under `examples/` when an application selects its backend by feature.
- **Library APIs need no features.** Library crates expose their whole API without features. A library feature gates only its exported test suite, an optional dependency that changes no API, or an opt-in layer no operation of the crate depends on: `capture` in HAL, core, CKKS and bin-fhe for the wrapper and its semantic adapters, and `vhe` in core, which turns `capture` on. A backend feature is `enable-<what it enables>` and implies the layers it needs. Every feature gates something in its own crate, or says in its `Cargo.toml` that it is kept only for compatibility.

## Design rulings

- **The reference is the implementation.** The reference and derived bodies (in hal, the contract blocks) define the result: values, rounding, metadata, canonical flag, input mutation, refusals and their order, and draw order. An override reproduces it bit for bit and chooses only its kernels, prepared representation and scratch size.
- **Same bits on every backend.** Results are exact integers under their documented operand bounds, so every backend returns the same bits at the same parameters. No exact or approximate switch exists.
- **Overrides need parity.** Every override has a registered bit-exact parity test against the oracle, the independent plain-loop backend, or against a backend attested for those operations, that is, one that passed parity transitively from the oracle.
- **Backend agnostic.** Generic code uses only backend views, backend operations and backend-reported sizes, and moves bytes between host and backend only through the backend's transfer hooks. Host bounds, host views, coefficient accessors and host round trips appear only in serialization, host-named helpers, diagnostics and tests, and a helper touching host memory carries `host` in its name.
- **Every operation through the OEP.** Every `Module<BE>` method that reads or writes an operand, its queries included, dispatches through a same-named OEP method, whether or not a backend specializes it. Only allocation, sizing, values computed from module parameters alone, aggregate queries, host-named adapters and host diagnostics are exempt.
- **Caller owns modules and scratch.** No operation, in a library or a backend, builds a module or allocates a scratch arena: the caller supplies both, one arena per worker.
- **Sampling happens in place.** The backend draws every sampled quantity in place from a seed through hal's sampling operations and fills, never in scheme code. A draw is staged through the host only when it is public and the contract fixes its stream on every backend. A new quantity is a new sampling operation or law of hal.
- **Presets.** A public parameter set states what was measured on it, derives its key shapes from their use, validates its keys against core's security tables, and is pinned by a test; the test suites and benches read it.
- **Policy stays with the caller.** The library keeps no key store and no key-selection policy: it exposes information queries (Galois elements, key layouts and uses) and looks keys up through caller sources.
- **Every algorithm path stays exposed.** Each algorithm path is bit-exact against its own reference circuit, never pruned or picked by a measurement, and caller-selectable unless a runtime predicate picks it. A predicate picks a path only between paths giving identical bits, to send a fallback the inputs the main path cannot run, or for a metadata-chosen specialization.
- **Metadata-chosen specializations.** A predicate may select a cheaper circuit giving other bits only when it reads operand and key metadata alone (labels, shapes, key noise estimates), that metadata establishes that the circuit computes the same message, exactly or with modeled noise within a documented slack of the general path's, and the circuit costs no more scale, key switches or keys. Missing metadata selects the general path. The specialization keeps its own reference circuit and tests on both sides of the predicate.
- **Exact gadget decomposition.** Every gadget product refuses an input more precise than its key's `max_input_k` before any write, and decomposes exactly. Only a metadata-chosen specialization decomposes inexactly, within its noise slack, and it still refuses that input.
- **Plaintexts are immutable and dense.** A plaintext is allocated once at its `k`, never relabelled, and dense at its own degree `n` dividing `N`.
- **Sums take parallel lists.** Sums and dot products take parallel operand lists (`a: &[&A], b: &[&B]`), never pairs, so that each layer passes them through without collecting. Lengths and every term are checked before any write.

## Layering

- **One layering model.** Every crate follows `docs/guides/layering-contract.md`: an API trait, a delegate that forwards and checks nothing, an OEP family mirroring the API, a reference composing the layer below or a derived default composing its own layer through the selected implementations, and an opt-in macro. A crate-local variant of it is a defect.
- **Compositions use selected implementations.** A derived default, a reference nesting an operation of its own layer and an aggregate query reach their constituents through the public API or the selected implementation, sized by the selected queries, never through another operation's reference body or a kernel. An OEP trait's supertraits are exactly the families of its layer its default bodies dispatch through; a family only a reference composes is a bound of that reference.
- **One family per layout.** An operation on a layout lives in that layout's API module and OEP family, which every caller uses.
- **Schemes on core's seams.** A scheme layout wraps its core layout, a scheme reference reaches core only through core's API and hooks, code independent of the scheme's own metadata lives in core or hal, and a missing seam is added there, never reimplemented in the scheme.
- **Operand bounds.** Operands are bounded by infos and backend-view traits, never a concrete container, and an API trait bounds its backend by `Backend`, or by the hook whose plan type a signature names.
- **References are the production circuit.** A reference loops only over public dimensions (columns, rows, digits, terms), reuses the existing vector, matrix and prepared-operand operations, and minimizes normalizations, transforms, copies and temporaries. Coefficient arithmetic stays in kernels, and instruction-set or hardware specialization behind overrides.

## Validation and errors

- **Checks live once.** Each check lives once, where the result is defined: the kernel entry in hal, the reference or derived body above it. Never in a delegate or in a second layer, a composition's pre-check of its inner calls excepted.
- **Check before the first effect.** Every precondition, key coverage and scratch included, is checked before the first write, draw or metadata change, so a refusal leaves outputs, `&mut` inputs and sources unchanged. A composition checks up front what its inner calls would refuse.
- **Release checks for caller input.** A check of caller input holds in every build, as an `assert!` or a typed error, with a message naming the violated requirement; `debug_assert!` serves only implied invariants.
- **Hot paths carry no checks.** A kernel validates once at entry: no assert, checked accessor or offset computation per limb or coefficient.
- **Numeric bounds are caller obligations.** Numeric input bounds (digit ranges, headroom, representability) are documented on the item and never scanned in release.
- **Checked size arithmetic.** Sizes, counts and offsets computed from caller dimensions use checked arithmetic, and an overflow fails as its item fails: a panic, the item's error, or `InvalidData` in a reader.
- **Static messages on secret paths.** On a path a secret reaches, a message formats no value read from a secret-carrying operand, its layout metadata included, and no scratch size. Public security parameters (law, degree, bound) are not secret and may be formatted, unless a code-scanning alert flags the message.
- **Overrides refuse like the reference.** An override or fast path rejects exactly what its reference rejects, in the same order, before any write, with the same panic or error. A refusal several implementations make goes through one shared helper with one message.
- **Per-crate error model.** A change keeps its crate's failure model and switches no operation between panic and `Result`: operations of hal, core, bin-fhe and mhe panic, ckks and blas return typed errors for conditions a caller can branch on, gbfv returns `anyhow::Result` from every operation taking caller input, vhe returns its typed error from verification and panics elsewhere, serialization returns `std::io::Result`, and setup outside the API traits `anyhow::Result`. Allocators and queries returning a bare value panic in every crate. No crate gains an error type, and a variant lands with its first producer. An error from a lower layer or a key source reaches the caller intact.

## Scratch and allocation

- **Scratch operations have queries.** Every scratch-taking operation has a query dispatching to the selected implementation, its own `<op>_tmp_bytes` or a family query whose doc lists the operations it sizes, and takes `scratch` as its last parameter.
- **Queries read shapes.** A query takes one layout per operand whose shape changes the carve (limb counts in hal), source and destination both, and the scalars the body branches on, never data. A list of operands shares one layout, and the body refuses a term exceeding it. The query covers the whole body: the coexisting temporaries, each rounded to the scratch alignment, plus the largest nested query, on every branch the layouts allow.
- **Scratch is arbitrary.** Scratch content is arbitrary on entry and after every call: a carved temporary is written before it is read. Owned allocations are zeroed.
- **Temporaries live in scratch.** Call-local temporaries are carved from scratch and counted by the query. A body heap-allocates only what the caller keeps, or a temporary its crate's rules place on the heap; any other per-call allocation is a finding, measured or not.
- **Parallelism through the executor.** Generic code parallelizes only through the backend's task executor, on per-worker scratch that the query reserves. The serial and parallel schedules share one body and give the same bits for every thread count.

## Module, degree and ring

- **One module, every degree.** A degree-`N` module serves every power-of-two degree from `BE::MIN_DEGREE` to `N`, and from 1 on coefficient-domain layouts. An operation reads degrees from its operands, never from a degree argument, checks that the module serves them, computes Galois elements at the operand's degree and ring, and never builds or chooses another module. Only an item with no operand to read (an allocator, a query without layouts, a plan constructor) takes the degree. A secret fill serves every degree, powers of two or not, since an LWE dimension is not a degree of the module.
- **Modules are immutable.** A module builds every table of both rings and of every degree it serves at construction. Nothing is built lazily afterwards; a scheme plan cached across calls lives in the module's plan cache, never in a global, and a table depending on other inputs lives on the object owning them, built once.
- **The ring is a type of the operand.** The ring is a compile-time type parameter of each operand, never a runtime switch or a backend property. One module serves both rings, ring quantities come from the ring type, and ring-generic code names its ring in every bound and path.
- **Degree bounds.** Rings go up to `MAX_RING_DEGREE = 2^17`; code or tests serving only larger degrees are dead. Outside the coefficient domain, floors in checks, tables and sweeps derive from `BE::MIN_DEGREE`, never a literal; a sweep of a coefficient-domain operand may go down to degree 1.
- **Prepared objects never move.** Prepared and DFT objects stay on the backend and ring that made them. Only coefficient-domain layouts are transferred, serialized or compared.

## Layouts and memory

- **Private fields.** Types holding storage or its metadata keep their fields private behind accessors and infos traits; only plain descriptors (`*Layout`, parameter records) have public fields. Public allocation goes through the module.
- **Hints change no bits.** A prepare hint selects a representation only: an operation gives the same bits under every hint and mix of hints.
- **Refills equal fresh builds.** A preparation or encoding into an existing destination overwrites, without reallocating, everything its source determines.
- **Unsafe states its preconditions.** A `pub unsafe fn` has a `# Safety` section, and an `unsafe` block relying on a check made elsewhere a `// SAFETY:` line naming it. Raw pointers into one buffer derive from one base pointer.
- **No secret in `Debug`.** Types holding secret material implement neither `Debug` nor `Display`; other layouts print shapes and a bounded number of coefficients.

## Normalization

- **One flag, on GLWE only.** Only the runtime `canonical` flag of core's GLWE tracks canonical form. Other layouts are canonical by contract, and no typestate or `_unnormalized` variant exists.
- **Lazy by default.** Accumulations stay unnormalized, flag cleared, while bounds allow. Each normalization serves a named requirement: a consumer needing canonical digits, a specified rounding, a headroom limit or a canonical output contract.
- **The flag is honest.** The flag is set only after a write leaving every limb canonical or on data canonical by construction. A deliberate bypass into a tolerant reader carries a one-line comment naming that reader, and the value never escapes it.
- **Rounding placement is contract.** Rounding is to an explicit `k`, ties to even. Moving a rounding across a sum, shift or truncation, or merging rounded terms, needs a bit-exact argument or is a contract change.
- **Headroom follows the average-case model.** Guard limbs and lazy-sum lengths follow `docs/guides/base2k-failure-probability.md` (failure at most `2^-128`), not the worst case. A long sum normalizes in place at that bound; no radix or term count is refused for it. A sum spanning calls leaves its headroom to the caller, as a documented obligation.
- **Minimal transform work.** An unchanged operand is transformed once for all its uses, products and sums stay in the DFT or big domain until digits are needed, and transforms and normalizations cover only the live limbs (`ceil(k / base2k)`), the needed columns and the actual degree.

## Metadata

- **Read first, write on the owner.** Input metadata, an in-place operand's included, is read before the first mutation. Output metadata the write reads (`k`, `base2k`, rank, a scheme's scale) is set before the write, and metadata describing the result (canonical flag, noise estimate) after the last write, both on the owner, never on a view.
- **Noise estimates.** Fresh encryptions and generated keys record a noise estimate, copies and preparations keep their source's, and homomorphic evaluation outputs carry none.

## Sampling and secrets

- **Draw order is contract.** The draw order per source and the derivation of child seeds are documented on the API trait and kept by every implementation.
- **Sources come from caller seeds.** Library code seeds a `Source` only from a caller-supplied seed or one drawn from it, never a constant.
- **Randomness obligations are the caller's.** Seed distinctness, domain separation and the security of the secret distribution are documented caller obligations, never enforced by an operation: security validation is a separate opt-in call.
- **Secret temporaries are carved and wiped.** A top-level secret-reading operation (encryption, key and share generation, decryption, secret preparation and conversion) carves its secret-derived temporaries from the caller's scratch, never the heap or the host, refuses before its first scratch write, and wipes its scratch budget before returning. Both are tested.

## Serialization

- **Only ciphertexts and keys serialize.** Above hal only ciphertexts, unprepared and compressed keys and composites of them serialize, never plaintexts, plans, secrets or prepared objects. In vhe only proofs and anchors do.
- **Writers refuse, readers distrust.** A writer returns `InvalidInput` for a value unfit to write, such as a flag-clear ciphertext, checks its own invariants before its first byte and never normalizes. A reader never panics on stream content: it checks every header field against its receiver before the payload and returns `InvalidData`, trusting only the digits. A refused read may leave the payload partly overwritten, so it clears the noise estimate first and commits the other metadata last. A format change is breaking.

## Naming

- **Operation grammar.** A `Module<BE>` operation is `<scheme>_[<object>_]<op>[_<qualifier>]` on a trait `<Scheme>[<Object>]<OpFamily>`, CamelCase with upper-case acronyms (`GLWE`, `CKKS`, `MHE`, `VHE`, `DFT`), as in `GLWESwitchingKeyCompressedEncryptSk::glwe_switching_key_compressed_encrypt_sk`. `<object>` is the layout acted on with its tier, omitted only for the scheme's ciphertext (`glwe_add`, `ckks_add_assign`).
- **Scheme tokens.** Names lead with the layout family in hal (`vec_znx_`, `vec_znx_dft_`, `svp_`, `vmp_`, `cnv_`), with `glwe_`, `gglwe_`, `ggsw_` or `lwe_` in core, with `ckks_`, `gbfv_`, `blas_`, `vhe_`, and with `mhe_<base scheme>_` for a scheme layered over another. bin-fhe has no scheme prefix and leads with the object acted on.
- **One stem through the layers.** An operation keeps one stem across its API trait and method, OEP trait and method, reference, derived body, macro arm, query, files and tests. The layer names of each crate are those of `docs/guides/layering-contract.md`.
- **Suffix order.** Suffixes stack as `<stem>[_qualifier][_add | _sub | _sub_negate | _into][_assign][_with_plan][_tmp_bytes][<layer>]`, `<layer>` being `_reference`, `_derived`, `_portable`, an instruction-set suffix or `_par`.
- **In place is `_assign`.** In-place mutation ends in `_assign`, never `_inplace`, `_in_place` or `_consume`. `_add` and `_sub` accumulate into `res`. A new out-of-place operation writes `res` under its bare name: `_into` stays only in the older families that have it.
- **Queries.** Operation `X`'s scratch query is `X_tmp_bytes`, and its Galois-element query `X_galois_elements`. A family query takes the family stem.
- **Lifecycle names.** Allocation, sizing, preparation and carving name the whole object: `<object>_alloc[_from_infos]`, `<object>_bytes_of[_from_infos]`, `<object>_prepare(res, other, scratch)`, `<object>_prepare_tmp_bytes`, `take_<object>_scratch`. Each object has its own `<Object>Alloc`, `<Object>BytesOf` and `ScratchArenaTake<Object>` traits.
- **Tiers.** An object `T` keeps the bare name for its unprepared form; its seeded form is `TCompressed` and its prepared form `TPrepared`, with `TPreparedFactory`. Never `TUnprepared`.
- **Layouts and views.** A layout `T` has an owned alias, `TBackendRef`, `TBackendMut`, `TToBackendRef::to_backend_ref`, `TToBackendMut::to_backend_mut`, `TLayout` and `TInfos`.
- **Receiver traits.** A trait implemented by a type other than `Module<BE>` is `<Scheme><Receiver><OpFamily>` with methods `<op>[_<qualifier>]` (`FheUintAdd::add`).
- **Reference is never `default`.** The reproduced implementation is named `reference`, and a fallback composed in the OEP `derived`.
- **Reserved names.** `n` is an operand degree, never a count, and `N` the module degree; `base2k` is the radix in bits per limb, `k` a precision in bits, `size` a limb count, `rank` the mask polynomial count, `dnum` the gadget digit count, `k_digit` a gadget digit's bits, `col` one polynomial. `res` is the destination and `a`, `b` the inputs; an operand's property is `<operand>_<property>` (`res_k`, `a_base2k`).
- **Argument order.** After `module` come the op-wide scalars, `res` (the mutated operand always first), each input with its selectors, plans and contexts, keys, noise laws, sources in the order `source_xs`, `source_xu`, `source_xe`, `source_xa`, `source_xm`, `source_smudge`, `source_xr` (a seed before the sources), then `scratch`.
- **A rename is complete.** A rename moves every layer, macro arm, test, bench id, CI filter and doc mention together, and leaves no hit on the old stem outside the CHANGELOG. Harmonizing a family's names is a separate, complete rename.
- **Words.** A ciphertext's precision is its `k`, not a width. A plaintext is "of degree `n` dividing `N`", never "compact", "sparse" or "full". Tests are `test_<op>[_<case>]` and suite macros `<crate>_<kind>_test_suite!`.

## Documentation and comments

- **Docs describe the current code.** No future-work promise, plan phase or history, which goes to the CHANGELOG, and no reference to an issue, a PR or a working document (papers are allowed): issue links live in the CHANGELOG and PR descriptions.
- **Docs move with the code.** A diff changing a documented behaviour, name, list or number updates every doc stating it.
- **Documented once.** A concept, notation or invariant is documented once, on its owner. Other items link to it, and no doc copies a value a table or the code gives.
- **Public items document their contract.** A public operation documents its result, mutation, metadata and flag effects, failures (`# Panics`, `# Errors`, and whether `res` stays untouched) and the caller obligations it does not check. A reference item links the API method it implements and names its opt-in macro, and an OEP method names the body it reproduces, its scratch bound and its freedoms.
- **Comments state a non-obvious why.** A comment never narrates code or restates a name. New code has no `TODO`, `FIXME` or commented-out code.
- **No em dash.** In code, docs, commit messages and PR descriptions.

## Tests

- **Suites live in the owning crate.** A test of a library operation is a backend-generic `pub fn test_*` in its crate's `test_suite`, which backends instantiate through registration macros, never a per-backend copy. A new suite test joins every registration list; an unregistered one is dead.
- **Model and parity.** A new operation has a functional test against its mathematical or noise model, not against the reference, and a parity registration on every backend type implementing it. Parity prepares independently on each backend, runs a randomized operation under test from the same seeds on both, and compares canonical coefficients, metadata and flag after transfer, the tested backend staying opaque.
- **Exact scratch budgets.** Each implementation runs on exactly its own query's bytes, poisoned, and is refused at entry one byte below.
- **Refusals are tested.** Each rejection, one a fix adds included, has a firing test that pins its message, or its typed variant and `op`, never `Display` text, and checks that outputs, `&mut` inputs and sources are unchanged.
- **Variants against their definition.** A variant defined through another form (`_assign`, prepared, fused, summed) is checked bit for bit against it, and tests reach every algorithm path and runtime branch.
- **Invariant checks in shared helpers.** A check every output must pass lives in the decrypt or verify helper ending each test, never in a dedicated sweep, and no test bypasses that helper.
- **No accidental passes.** Compared outputs start dirty (a fixture or poison), from content other than the expected result, read-only inputs are compared with a snapshot, seeds are fixed, one per random role, and the terms of a sum are independent encryptions.
- **Coverage narrows, never switches off.** A narrower backend restricts a sweep through the suite's shapes argument or registers a documented subset, never dropping a suite.
- **Golden fixtures change on purpose.** A golden value changes only with a stated intended change of sampler, draw order, circuit or format.
- **Ignored tests.** `#[ignore]` serves only diagnostics, timings and full-size runs that keep an enabled small case. Performance comparisons are benches.

## CI and process

- **Green means CI passed.** A PR is green only when the aggregate CI job passed on its own head, never on a local subset or its base's run.
- **Every configuration has a lane.** A cfg-, feature- or target-specific change is compiled and tested by a CI lane, or the PR states the exact command that verified it. A code-scanning alert is fixed in code, never dismissed, even where the flagged value is public.
- **Generated files are checked.** Commit the HAL kernel forwarding in `capture/forward.rs` and check it with `tools/gen_capture_forwarding.py --check`.
Declare each composition with `reference_family!` or binary FHE’s `bin_family!` so Rust emits the explicit backend macro and the marked implementation together.
- **Name-selected steps count their tests.** A CI step selecting tests by exact name first asserts how many tests the names match, so a rename cannot leave it passing on none.
- **CHANGELOG.** A user-visible change (API, behaviour, format, public suites and macros, user docs) adds an `[Unreleased]` entry in the section of each affected crate, or in the shared section covering it. A breaking entry maps each removed or changed item to its replacement, an item introduced or already changed in the current cycle has its entry edited in place, and released sections stay untouched.
- **CHANGELOG prefixes.** An entry opens with at most one prefix, the first that applies: `**Breaking:**` (compile or implementation break), `**Breaking, behaviour:**` (new outputs, bits or panics for valid inputs), `**Breaking, format:**` (old data unreadable), `**Behaviour:**` (observable, no valid use broken), `**Fix:**` (now meets its documented contract), `**Fix, soundness:**` (undefined behaviour, memory safety). A compatible addition takes none.
- **New OEP requirements are breaking.** A new required OEP method or family, or a new argument an overridable method reads, is `**Breaking:**` and says what out-of-tree backends must add.
- **Deprecations.** A renamed released type keeps a `#[deprecated]` alias naming its replacement; a renamed trait, method or macro gets a `**Breaking:**` entry and no alias.
- **Performance claims cite a bench.** A speed claim, a fused kernel or a gate threshold cites a poulpy-bench measurement with its backend, machine and parameters.
- **Commits and PRs.** A commit message is one header line `<area>[, <area>]: <what changed>`, `<area>` a crate name without `poulpy-`, `cpu`, `ci`, `docs`, `changelog` or `tests`, one per area touched, with no body or trailer. A PR covers one concern and adds no working document: plan, design draft, PR text or review ledger.
- **Workflow permissions stay minimal.** A workflow defaults to read-only permissions and grants a write only to the job that needs it.
