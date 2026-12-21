# poulpy-vhe review rules

## Statements and proof systems

- **Handle grammar.** A prover or verifier handle is to a proof system what a module is to the arithmetic: an operation is a trait on a handle, generic over the proof backend, the arithmetic backend and the ring in this order, that takes the arithmetic module first when it reads one. One that needs proof memory takes a proof arena sized by its `<op>_arena_bytes` query, just before `scratch`.
- **One arithmetic definition.** State computations in HAL terms so a proof system can serve multiple schemes. Keep proof construction independent of the arithmetic backend that produced the values.
- **One carry definition.** The carry of a rounding is the one hal's normalization writes under a witness that takes it. A proof system, an oracle or a test that needs a carry runs that normalization or checks against it, and lays out no quotient or remainder of its own.
- **Statement identity.** Prover and verifier construct the same statement without exchanging private values. Fix node order and product slots before execution. Independent kernels preserve that reporting order.
- **Data-free circuits.** A circuit holds no data: a constant of a computation is an operand that the verifier holds or has an anchor to.
- **Explicit composition.** A verified composition needs a public definition for every connection between blocks. Account separately for forwarded values, shared operands and anchored columns.
- **Independent preparation.** Keep prepared circuits reusable across chains. Size chain-dependent witnesses from the whole composition.
- **Explicit disclosure.** Distinguish the claim about a committed value from what its commitment reveals and from who supplied it. A proof's privacy guarantee starts with the information already made public.
- **Secret provenance.** A secret input is stated by how it was obtained: a key by its distribution and weight, a noise by its sampling from a seed and never by a bound on its result, a hidden plaintext by its bound. A sampled law reads fixed bits of its seed's stream, so a law with a table or a rejection loop is not a sampled kind.
- **Wire bytes or system types.** Common metadata identifies the proof system. Only that system interprets its opaque payload, and private state stays local and typed by its backend.

## Capture and lifetime

- **Faithful observation.** Preserve arithmetic results, dispatch, sampling and refusals under observation. A fused implementation reports the events of the composition it replaces, in the order that composition reports them.
- **Isolated observers.** Keep reports scoped to the intended run, including across nested calls, parallel work and unwinding.
- **Single execution.** A proof consumes values and evidence from the original run. Each intermediate needs a defined derivation or an explicit source.
- **Reusable storage.** Witness storage is reserved before a planned replay. A trace owns its storage, the workspace it lends a kernel included, grows it for a larger requirement and reuses it on later matching runs: the exception to the workspace rule "Caller owns modules and scratch".
- **Secret lifetime.** Wipe secret material through its owning backend on replacement, release and unwind, whoever holds its last copy. A backend state that a handle moves by value keeps its secret bytes behind an owned allocation, since a move leaves a copy no wipe reaches.
- **Static messages.** Every vhe path is secret-carrying, so a panic message is a literal that formats nothing. A replay plan error may expose public schedule indices separately from its static message.

## Verification and coverage

- **Verifier ownership.** Size work from verifier inputs alone. Check those inputs before interpreting untrusted bytes and preserve the specified refusal order across proof systems.
- **Safe public state.** Treat caller-accessible bookkeeping as untrusted for memory safety, even when it records a completed proof.
- **Shared coverage.** Exercise arithmetic capture independently of proof-system availability. Check interchangeable proof implementations for byte compatibility and unrelated systems for agreement on statement validity.
