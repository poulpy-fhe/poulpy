# poulpy-vhe-oracle

The transparent proof system of `poulpy-vhe`, for correctness tests only.

A proof of `VHEOracle` reveals private values, sampled values and their seeds, internal values, and wired outputs that the chain does not expose. An anchor reveals the columns it commits to. The oracle provides no secrecy. Its digests use four FNV-1a lanes and offer no collision resistance.

The shared suites of `poulpy-vhe` and `poulpy-core` fix the verdict on each of their statements. The oracle checks those verdicts by direct evaluation.

## Proving

The oracle uses the session-based default for `vhe_prove_chain`. Under the same inputs and seeds, proving a borrowed or owned capture gives the same proof as feeding an incremental session.

A session copies each fed column to the host. Once a block is complete, the session keeps the values the verifier cannot reconstruct and a digest of the other feeds. For each opening, the proof binds the column words and the anchor digest, which identifies the law and column layouts. Only the verifier evaluates the circuit.

For a block with coins, the oracle derives the tag and seed from the anchored secret key, the chain, the block index, the anchor digests and the block's private inputs. This derivation is for tests only.

## Verifying

Call `vhe_anchor_verify` once for each anchor to check its digest, the expected law and column layouts, and whether the columns satisfy that law. You can reuse a verified anchor across proofs.

`vhe_verify` checks the proof against those anchors. For each block the verifier reconstructs the assignment from the bindings, anchors, earlier blocks and proof, then evaluates the circuit using the ring operations and coefficient rounding of `poulpy-cpu-oracle`.

The prover and verifier both use [column routes](../../poulpy-vhe/docs/vhe-contracts.md#column-routes) to select witnesses in local order. Each public key or constant contributes to the digest of supplied columns at its first use. The verifier retains a wire source until it has built the assignment of the last block that reads it.

The proof must agree with the session's openings and feeds. Public inputs must meet their digit bounds, and sampled values must match the draws from their seeds under the circuit's PRNG. For a block with coins, the verifier also checks the tag, the sequence of sample seeds and the masks drawn from the tag.

A block can be of either ring. The verifier computes the destination of each wire from the checked source, by the coefficient map of the wire, and rejects a source whose exact image does not fit a word.

## Three systems

| Type | A session is also fed | The verifier also refuses | Wire tag |
|---|---|---|---|
| `VHEOracle` | nothing | | `ORCL` |
| `VHEOracle<Sums>` | the accumulator of each node that rounds a product | one that is not the sum of its node, limb for limb | `ORS2` |
| `VHEOracle<Carries>` | the carry of each such node | a quotient or a remainder that is not the one of the rounding of that sum | `ORCC` |

## Memory

The oracle allocates temporaries on the heap. All proof arena queries return zero bytes. The verifier builds its arithmetic module during circuit preparation. Use `vhe_verify_tmp_bytes` to size scratch for checking public masks and `vhe_session_derive_tmp_bytes` for the default derivation on the arithmetic backend.

The oracle erases openings and session state on drop. Proofs, anchors and verifier temporaries can retain cleartext.

## Use

The crate is unpublished. Use it as a development dependency within the workspace.

```toml
[dev-dependencies]
poulpy-vhe-oracle = {workspace = true}
```
