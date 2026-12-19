# Poulpy review guidelines

Entry point for reviewing a poulpy diff: the one file a review needs to be given. The rules live next to it in `docs/review/`: `workspace.md` holds the rules shared by every crate, and one file per crate adds its own. Apply them to the diff and to the callers it affects; generic Rust correctness, safety and API review still applies on top.

## Files to read

Read `workspace.md` and the layering model it relies on, `docs/guides/layering-contract.md`, then each file the diff selects, all in full:

- `hal.md`: `poulpy-hal/` or a backend crate.
- `core.md`: `poulpy-core/`.
- `ckks.md`: `schemes/poulpy-ckks/`.
- `bin-fhe.md`: `schemes/poulpy-bin-fhe/`.
- `gbfv.md`: `schemes/poulpy-gbfv/`.
- `mhe.md`: `poulpy-mhe/`.
- `vhe.md`: `poulpy-vhe/`.
- `blas.md`: `libs/poulpy-blas/`.
- `backends.md`: `backends/`, `.github/`, or a new or changed OEP trait or method, opt-in or registration macro or public test suite in any crate.
- `bench.md`: `tools/poulpy-bench/`, a `benches/` directory, or a performance claim.

Backend code also selects the file of each crate whose OEP traits or test suites it implements, overrides or registers, an example the file of the crate it demonstrates, and a guide under `docs/guides/` the files of the crates it documents.

## How to review

- **Compare with the existing code.** The rule files state design decisions and naming grammar; they do not describe the code. Review a new item first against its closest existing sibling (`workspace.md`, Conformance), then against the rules.
- **Precedence.** Current owner instructions come first, then these files, then the contract sources (`docs/guides/layering-contract.md`, the contract blocks of `poulpy-hal/src/api`, the crate `docs/*-contracts.md`, `poulpy-hal/docs/backend_safety_contract.md`), then READMEs and `docs/`, then existing code.
- **Deviations are not precedents.** Existing code and docs break some of these rules. Never cite or copy a deviation, never ask a PR to fix one in code it does not touch, and flag every new instance a diff adds.
- **Verify before claiming.** Check each finding against the code, including the backend path a call actually selects, its overrides and its tests. A rule is a reason to look, not proof of a defect.
- **Actionable findings.** A finding names the changed code, the rule it breaks (file and rule name) and a concrete affected case or cost. Keep demonstrated defects apart from questions and from unmeasured optimizations, and stay within the PR's scope.

## Maintaining the rules

- **General rules only.** A rule applies to every future item of its kind and still means something once every helper it names is renamed. It states a design decision, a naming grammar or a process, in one or two sentences.
- **Never what the code states.** No signature, wire format, draw order, file path, registration list or behaviour of one named operation: "follow the existing code" covers what a sibling already shows.
- **As few as possible.** A rule two or more crates share goes once in `workspace.md`, a crate file holds only what is specific to its crate, and a new rule replaces or merges with an existing one where it can.
