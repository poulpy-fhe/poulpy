# Workspace review rules

Rules shared by every crate; the crate files add only what is specific to them. A rule states a design decision or a naming grammar. What the code does is read from the code.

## Conformance

- **Follow the existing code.** A new operation, layout, key type, family, macro, test or doc is built like its closest existing sibling: same layers and files, name grammar, signature and argument order, checks, scratch and metadata handling, docs, tests and registrations. Review it against that sibling; each difference needs a reason the PR states.
- **A change lands whole.** The diff adding or changing an item updates every place its siblings appear: each layer and tier (unprepared, compressed, prepared), allocation, sizing, views, transfer, serialization, preparation, every backend's implementations and registration lists, tests, docs and CHANGELOG.
- **Minimal code.** A change adds the least code meeting the contract: no duplicate of an existing workspace item under any name, an existing sibling generalized (a parameter, a bound, a slice argument) rather than copied, and the shortest composition at equal result and cost.
- **Minimal visibility.** An item is private, `pub(crate)` only for another module of its crate, and `pub` only for a caller in another crate that no public API serves, or by contract (reference items, macro expansion targets, user entry points). A new library item has a library caller, and test-only items live in the test suites.

## Crates and features

- **Dependency direction.** hal depends on no poulpy crate, core on hal, ckks, bin-fhe and mhe on hal and core, blas on hal, core and ckks. Library crates never depend on a backend crate, even as a dev-dependency, and backends take scheme crates only behind `enable-<scheme>`.
- **No backend in library crates.** Library code, docs, tests and doc examples name no backend type, backend crate or instruction set. Registrations and runnable examples live in backend crates, or in an unpublished crate under `examples/` when an application selects its backend by feature.
- **Library APIs need no features.** Library crates expose their whole API without features. Selection features are `enable-<layer|isa>` in backend crates, each implying the layers it needs and gating something.

## Design rulings

- **The reference is the implementation.** The reference and derived bodies (in hal, the contract blocks) define the result: values, rounding, metadata, canonical flag, input mutation, refusals and draw order. An override reproduces it bit for bit and chooses only its kernels, prepared representation and scratch size.
- **Same bits on every backend.** Results are exact integers under their documented operand bounds, so every backend returns the same bits at the same parameters. No exact or approximate switch exists.
- **Overrides need parity.** Every override has a registered bit-exact parity test against the oracle, the independent plain-loop backend, or against a backend attested for those operations, that is, one that passed parity transitively from the oracle.
- **Backend agnostic.** Generic code uses only backend views, backend operations and backend-reported sizes, and moves bytes between host and backend only through the backend's transfer hooks. Host bounds, host views, coefficient accessors and host round trips appear only in serialization, host-named helpers, diagnostics and tests, and a helper touching host memory carries `host` in its name.
- **Every operation through the OEP.** Every `Module<BE>` method that reads or writes an operand, its queries included, dispatches through a same-named OEP method, whether or not a backend specializes it. Only allocation, sizing, values computed from module parameters alone, aggregate queries, host-named adapters and host diagnostics are exempt.
- **Caller owns modules and scratch.** Library code builds no module and allocates no scratch arena: the caller supplies both, one arena per worker.
- **Sampling happens in place.** The backend draws every sampled quantity in place from a seed through the sampling OEP family, never through host staging or draws in scheme code. A new quantity is a new method of that family.
- **Policy stays with the caller.** The library keeps no key store and no key-selection policy: it exposes information queries (Galois elements, key layouts and uses) and looks keys up through caller sources.
- **Every algorithm path stays exposed.** Each algorithm path is caller-selectable and bit-exact against its own reference circuit, never pruned or picked by a measurement. A runtime predicate chooses between paths only when they give identical bits, to send a fallback the inputs the main path cannot run, or for a label-proven specialization.
- **Label-proven specializations.** A predicate may select a cheaper circuit giving other bits only when it reads operand metadata alone, that metadata proves the circuit computes the same message, and the circuit costs no more scale, key switches or keys. The specialization keeps its own reference circuit and tests on both sides of the predicate.
- **Exact gadget decomposition.** Every gadget product refuses an input more precise than its key's `max_input_k` before any write, and decomposes exactly.
- **Plaintexts are immutable and dense.** A plaintext is allocated once at its `k`, never relabelled, and dense at its own degree `n` dividing `N`.
- **Sums take parallel lists.** Sums and dot products take parallel operand lists (`a: &[&A], b: &[&B]`), never pairs, so that each layer passes them through without collecting. Lengths and every term are checked before any write.

## Layering

- **One layering model.** Every crate follows `docs/guides/layering-contract.md`: an API trait, a delegate that forwards and checks nothing, an OEP family mirroring the API, a reference composing the layer below or a derived default composing its own layer through the selected implementations, and an opt-in macro. A crate-local variant of it is a defect.
- **One family per layout.** An operation on a layout lives in that layout's API module and OEP family, which every caller uses.
- **References are the production circuit.** A reference loops only over public dimensions (columns, rows, digits, terms), reuses the existing vector, matrix and prepared-operand operations, and minimizes normalizations, transforms, copies and temporaries. Coefficient arithmetic stays in kernels, and instruction-set or hardware specialization behind overrides.

## Validation and errors

- **Checks live once.** Each check lives once, where the result is defined: the kernel entry in hal, the reference or derived body above it. Never in a delegate or in a second layer.
- **Check before the first effect.** Every precondition, key coverage and scratch included, is checked before the first write, draw or metadata change, so a refusal leaves outputs, `&mut` inputs and sources unchanged. A composition checks up front what its inner calls would refuse.
- **Release checks for caller input.** A check of caller input holds in every build, as an `assert!` or a typed error; `debug_assert!` serves only implied invariants.
- **Hot paths carry no checks.** A kernel validates once at entry: no assert, checked accessor or offset computation per limb or coefficient.
- **Numeric bounds are caller obligations.** Numeric input bounds (digit ranges, headroom, representability) are documented on the item and never scanned in release.
- **Static messages on secret paths.** On a path a secret reaches, a message formats no value read from a secret-carrying operand, its layout metadata included, and no scratch size. Public security parameters (law, degree, bound) are not secret.
- **Overrides refuse like the reference.** An override or fast path rejects exactly what its reference rejects, before any write, with the same panic or error. A refusal several implementations make goes through one shared helper with one message.
- **Per-crate error model.** A change keeps its crate's failure model and adds no error type: hal, core, bin-fhe and mhe panic, ckks and blas return typed errors for conditions a caller can branch on, serialization returns `std::io::Result`, and setup outside the API traits `anyhow::Result`. An error from a lower layer or a key source reaches the caller intact.

## Scratch and allocation

- **Scratch operations have queries.** Every scratch-taking operation has an `<op>_tmp_bytes` query dispatching to the selected implementation, and takes `scratch` as its last parameter.
- **Queries read shapes.** A query takes the layouts of its operands (limb counts in hal) and the scalars the body branches on, never data. It covers the whole body: the coexisting temporaries plus the largest nested query, on every branch the layouts allow.
- **Scratch is arbitrary.** Scratch content is arbitrary on entry and after every call: a carved temporary is written before it is read. Owned allocations are zeroed.
- **Temporaries live in scratch.** Call-local temporaries are carved from scratch and counted by the query. A body heap-allocates only what the caller keeps; any other per-call allocation is a finding, measured or not.
- **Parallelism through the executor.** Generic code parallelizes only through the backend's task executor, on per-worker scratch that the query reserves. The serial and parallel schedules share one body and give the same bits for every thread count.

## Module, degree and ring

- **One module, every degree.** A degree-`N` module serves every power-of-two degree up to `N`. Operations take no degree argument: they read degrees from their operands, check that the module serves them, compute Galois elements at the operand's degree and ring, and never build or choose another module.
- **Modules are immutable.** A module builds every table of both rings and every degree at construction. Nothing is built lazily afterwards; a scheme plan cached across calls lives in the module's plan cache, never in a global.
- **The ring is a type of the operand.** The ring is a compile-time type parameter of each operand, never a runtime switch or a backend property. One module serves both rings, ring quantities come from the ring type, and ring-generic code names its ring in every bound and path.
- **Degree bounds.** Rings go up to `MAX_RING_DEGREE = 2^17`; code or tests serving only larger degrees are dead. Floors and sweeps derive from `BE::MIN_DEGREE`, never a literal.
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
- **Headroom follows the average-case model.** Guard limbs and lazy-sum lengths follow `docs/guides/base2k-failure-probability.md` (failure at most `2^-128`), not the worst case. A long sum normalizes in place at that bound; no radix or term count is refused for it.
- **Minimal transform work.** An unchanged operand is transformed once for all its uses, products and sums stay in the DFT or big domain until digits are needed, and transforms and normalizations cover only the live limbs (`ceil(k / base2k)`), the needed columns and the actual degree.

## Metadata

- **Read first, write on the owner.** Input metadata, an in-place operand's included, is read before the first mutation. Metadata describing the result is written after the last write, on the owner, never on a view.
- **Noise estimates.** Fresh encryptions and generated keys record a noise estimate, copies and preparations keep their source's, and homomorphic evaluation outputs carry none.

## Sampling and secrets

- **Draw order is contract.** The draw order per source and the derivation of child seeds are documented on the API trait and kept by every implementation.
- **Sources come from caller seeds.** Library code seeds a `Source` only from a caller-supplied seed or one drawn from it, never a constant.
- **Randomness obligations are the caller's.** Seed distinctness, domain separation and the secret distribution are documented caller obligations, never enforced.
- **Secret temporaries are carved and wiped.** A secret-reading operation carves its secret-derived temporaries from the caller's scratch, never the heap or the host, refuses before its first scratch write, and wipes its scratch budget before returning. Both are tested.

## Serialization

- **Only ciphertexts and keys serialize.** Above hal only ciphertexts, unprepared and compressed keys and composites of them serialize, never plaintexts, plans, secrets or prepared objects.
- **Writers refuse, readers distrust.** A writer rejects a value unfit to write, such as a flag-clear ciphertext, before its first byte and never normalizes. A reader never panics on stream content: it checks every header field against its receiver before the payload and returns `InvalidData`, trusting only the digits. A format change is breaking.

## Naming

- **Operation grammar.** A `Module<BE>` operation is `<scheme>_[<object>_]<op>[_<qualifier>]` on a trait `<Scheme>[<Object>]<OpFamily>`, CamelCase with upper-case acronyms (`GLWE`, `CKKS`, `MHE`, `DFT`), as in `GLWESwitchingKeyCompressedEncryptSk::glwe_switching_key_compressed_encrypt_sk`. `<object>` is the layout acted on with its tier, omitted only for the scheme's ciphertext (`glwe_add`, `ckks_add_assign`).
- **Scheme tokens.** Names lead with the layout family in hal (`vec_znx_`, `vec_znx_dft_`, `svp_`, `vmp_`, `cnv_`), with `glwe_`, `gglwe_`, `ggsw_` or `lwe_` in core, with `ckks_`, `blas_`, and with `mhe_<base scheme>_` for a scheme layered over another. bin-fhe has no scheme prefix and leads with the object acted on.
- **One stem through the layers.** An operation keeps one stem across its API trait and method, OEP trait and method, reference, derived body, macro arm, query, files and tests. The layer names of each crate are those of `docs/guides/layering-contract.md`.
- **Suffix order.** Suffixes stack as `<stem>[_qualifier][_add | _sub | _sub_negate | _into][_assign][_with_plan][_tmp_bytes][<layer>]`, `<layer>` being `_reference`, `_derived`, `_portable`, an instruction-set suffix or `_par`.
- **In place is `_assign`.** In-place mutation ends in `_assign`, never `_inplace`, `_in_place` or `_consume`. `_add` and `_sub` accumulate into `res`. A new out-of-place operation writes `res` under its bare name: `_into` stays only in the older families that have it.
- **Queries.** Operation `X`'s scratch query is `X_tmp_bytes`, and its Galois-element query `X_galois_elements`.
- **Lifecycle names.** Allocation, sizing, preparation and carving name the whole object: `<object>_alloc[_from_infos]`, `<object>_bytes_of[_from_infos]`, `<object>_prepare(res, other, scratch)`, `<object>_prepare_tmp_bytes`, `take_<object>_scratch`. Each object has its own `<Object>Alloc`, `<Object>BytesOf` and `ScratchArenaTake<Object>` traits.
- **Tiers.** An object `T` keeps the bare name for its unprepared form; its seeded form is `TCompressed` and its prepared form `TPrepared`, with `TPreparedFactory`. Never `TUnprepared`.
- **Layouts and views.** A layout `T` has an owned alias, `TBackendRef`, `TBackendMut`, `TToBackendRef::to_backend_ref`, `TToBackendMut::to_backend_mut`, `TLayout` and `TInfos`.
- **Receiver traits.** A trait implemented by a type other than `Module<BE>` is `<Scheme><Receiver><OpFamily>` with methods `<op>[_<qualifier>]` (`FheUintAdd::add`).
- **Reference is never `default`.** The reproduced implementation is named `reference`, and a fallback composed in the OEP `derived`.
- **Reserved names.** `n` is an operand degree, never a count, and `N` the module degree; `base2k` is the radix in bits per limb, `k` a precision in bits, `size` a limb count, `rank` the mask polynomial count, `dnum` the gadget digit count, `k_digit` a gadget digit's bits, `col` one polynomial. `res` is the destination and `a`, `b` the inputs; an operand's property is `<operand>_<property>` (`res_k`, `a_base2k`).
- **Argument order.** After `module` come the op-wide scalars, `res` (the mutated operand always first), each input with its selectors, plans and contexts, keys, noise laws, sources in the order `source_xs`, `source_xu`, `source_xe`, `source_xa`, `source_xm`, `source_smudge` (a seed before the sources), then `scratch`.
- **A rename is complete.** A rename moves every layer, macro arm, test, bench id, CI filter and doc mention together, and leaves no hit on the old stem. Harmonizing a family's names is a separate, complete rename.
- **Words.** A ciphertext's precision is its `k`, not a width. A plaintext is "of degree `n` dividing `N`", never "compact", "sparse" or "full". Tests are `test_<op>[_<case>]` and suite macros `<crate>_<kind>_test_suite!`.

## Documentation and comments

- **Docs describe the current code.** No future-work promise, plan phase or history, which goes to the CHANGELOG, and no issue, PR or spec reference (papers are allowed).
- **Docs move with the code.** A diff changing a documented behaviour, name, list or number updates every doc stating it.
- **Documented once.** A concept, notation or invariant is documented once, on its owner. Other items link to it, and no doc copies a value a table or the code gives.
- **Public items document their contract.** A public operation documents its result, mutation, metadata effects, failures (`# Panics`, `# Errors`, and whether `res` stays untouched) and the caller obligations it does not check.
- **Comments state a non-obvious why.** A comment never narrates code or restates a name. New code has no `TODO`, `FIXME` or commented-out code.
- **No em dash.** In code, docs, commit messages and PR descriptions.

## Tests

- **Suites live in the owning crate.** A test of a library operation is a backend-generic `pub fn test_*` in its crate's `test_suite`, which backends instantiate through registration macros, never a per-backend copy. A new suite test joins every registration list; an unregistered one is dead.
- **Model and parity.** A new operation has a functional test against its mathematical or noise model, not against the reference, and a parity registration on every backend type implementing it. Parity prepares independently on each backend and compares canonical coefficients, metadata and flag after transfer, the tested backend staying opaque.
- **Exact scratch budgets.** Each implementation runs on exactly its own query's bytes, poisoned, and is refused at entry one byte below.
- **Refusals are tested.** Each rejection has a firing test that pins its message or typed variant and checks that outputs, `&mut` inputs and sources are unchanged.
- **Variants against their definition.** A variant defined through another form (`_assign`, prepared, fused, summed) is checked bit for bit against it, and tests reach every algorithm path and runtime branch.
- **Invariant checks in shared helpers.** A check every output must pass lives in the decrypt or verify helper ending each test, never in a dedicated sweep.
- **No accidental passes.** Compared outputs start from content other than the expected result, read-only inputs are compared with a snapshot, and seeds are fixed, one per random role.
- **Coverage narrows, never switches off.** A narrower backend restricts a sweep through the suite's shapes argument or registers a documented subset, never dropping a suite.
- **Golden fixtures change on purpose.** A golden value changes only with a stated intended change of sampler, draw order, circuit or format.
- **Ignored tests.** `#[ignore]` serves only diagnostics, timings and full-size runs that keep an enabled small case. Performance comparisons are benches.

## CI and process

- **Green means CI passed.** A PR is green only when the aggregate CI job passed on its own head, never on a local subset or its base's run.
- **Every configuration has a lane.** A cfg-, feature- or target-specific change is compiled and tested by a CI lane, or the PR states the exact command that verified it. Code-scanning alerts are fixed, never dismissed.
- **CHANGELOG.** A user-visible change adds an `[Unreleased]` entry in the section of each affected crate, prefixed `**Breaking:**`, `**Breaking, behaviour:**`, `**Breaking, format:**`, `**Behaviour:**`, `**Fix:**` or `**Fix, soundness:**` when one applies. A breaking entry maps each removed or changed item to its replacement, and an item introduced in the current cycle has its entry edited in place.
- **Deprecations.** A renamed released type keeps a `#[deprecated]` alias naming its replacement; a renamed trait, method or macro gets a `**Breaking:**` entry and no alias.
- **Performance claims cite a bench.** A speed claim, a fused kernel or a gate threshold cites a poulpy-bench measurement with its backend, machine and parameters.
- **Commits and PRs.** A commit message is one header line `<area>[, <area>]: <what changed>`, `<area>` a crate name without `poulpy-`, `cpu`, `ci`, `changelog` or `tests`, with no body or trailer. A PR covers one concern and adds no spec, plan, PR draft or review ledger.
