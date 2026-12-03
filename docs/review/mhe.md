# poulpy-mhe review rules

## Protocols

- **Basis crate.** mhe is scheme agnostic and sits beside hal and core. A scheme-specific protocol lives under `src/<scheme>/`, mirroring the crate layers.
- **Protocol grammar.** A protocol is one API trait `MHE<Thing>Protocol` and one OEP trait holding exactly `mhe_<thing>_share_gen`, `mhe_<thing>_share_aggregate`, `mhe_<thing>_share_finalize` and the generation and finalization queries, with its own share type `MHE<Thing>Share`. `<Thing>` is the finalized object, and a scheme-specific protocol puts its scheme right after `MHE`. Any other operation is `MHE<Thing><OpFamily>`, never `Protocol`.
- **Shares hold published data.** A share type holds only published data and forwards infos, views and metadata to the core layout it wraps. A party's private share stays a caller-owned core layout.
- **Gen, aggregate, finalize.** Generation yields a canonical share. Aggregation is a raw in-place sum `res += a` with no normalization or scratch, after asserting that layouts, seeds and metadata agree. Finalization normalizes the sum and copies the share's metadata. No mhe trait exposes a normalization.
- **Encryption through core.** A protocol encrypts through core's encryption API and gadget helpers, in core's argument order, and never reimplements them.
- **No multiparty CGGI.** No protocol produces a blind-rotation, circuit-bootstrapping or BDD key under the CGGI marker.

## Security

- **Static messages.** Every mhe path is secret-carrying: checks are `assert!` with a literal. Each body checks its preconditions with its own messages before its first core call.
- **Semi-honest model.** A protocol trait documents what a dishonest input or a reused seed reveals instead of checking it. Seed freshness and separation, independent private streams and the secret distribution are documented caller obligations.
- **Seeds.** Common randomness comes only from the protocol `seed`. Private streams and floods come from their own sources, never seeded from the common seed.
- **Floods on the share's grid.** A flood is a `Noise` added at the share's `k` and recorded as body noise. A scheme-agnostic additive mask is torus-uniform at the share's precision.

## Serialization, docs and tests

- **Core wire format.** A share serializes exactly as its wrapped core layout, wrapper metadata first, and a reader accepts only one share of its receiver's allocation.
- **Docs on the trait.** Protocol specifics are documented on the protocol trait; the contracts doc holds only cross-protocol rules.
- **Tests.** A correctness test runs several parties with distinct fixed seeds and checks decryption under the ideal secret within a stated bound, and the measured noise against the recorded estimate. A rejection test pins its message and checks that no private stream advanced.
