# poulpy-bench review rules

Rules for `poulpy-bench` and the bench binaries of the backend crates.

- **Generic over the backend.** poulpy-bench depends on no backend crate, names no backend type and has no features but `vhe`, which gates the runners on `poulpy-vhe`: a backend crate cannot make its dev-dependency on poulpy-bench optional, and without the gate every build of its tests would turn capture on. It takes a host bound only to stage the fixtures a host client builds. Backend bench binaries only pick types and register its targets.
- **Names follow the timed method.** A runner is `runner_<name>`, `<name>` being the one API method it times on an explicitly fixed path, plus `_<variant>`. Variants share one body through a type or const parameter.
- **One id grammar.** Every id is `<backend>/<layer>/<name>/<params>`. Names, layer labels and parameter formats change only with an API rename, so ids stay comparable across revisions.
- **Only the call is timed.** Setup happens before the timed closure, which allocates nothing: it calls the operation, then `module.synchronize()`.
- **Real operands.** Every operand the call reads holds backend-filled or uploaded data inside the operation's contract domain, canonical where the operation reads digits, with exactly the keys the call looks up and layouts from the sweep point. Scratch is sized from the queries.
- **Unlisted runners never run.** Every runner is in a table, every table runs from a target, and tiers are filters of one sweep.
- **Verified before timed.** A runner with a precision contract checks a result against the documented bound before its timing loop, and a property a runner asserts is also pinned by a test of the owning crate.
- **Claims cite registered runners.** A performance claim cites ids of a registered runner run through a backend binary, with machine and parameters.
