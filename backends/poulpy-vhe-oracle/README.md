# poulpy-vhe-oracle

The transparent proof system of `poulpy-vhe`, for correctness tests only.

A proof of `VHEOracle` holds, in the clear, the values of its blocks that the verifier does not have: the private, the sampled with their seeds, the internal, and the wired ones no instance exposes. An anchor holds the columns it commits to. It gives no secrecy, and its digests are four FNV-1a lanes, which resist no adversary.

The oracle defines which statements hold: a proof system is tested against the statements it accepts and refuses, through the shared suite of `poulpy-vhe`.

## Proving

A session copies each fed column to the host and evaluates no circuit. When a block lacks nothing, the session keeps the values the verifier does not hold, and a digest of the others. A proof also holds a digest of the columns of each opening its session was opened with.

The tag and the seed of a block with coins are digests of the columns the anchor of the coins commits to, of the chain, of the place of the block, of the digests of the anchors and of the private values of the block. They state what a block with coins proves, and are no derivation to deploy.

## Verifying

The verifier rebuilds the assignment of each block from its instance, the keys, the anchors, the blocks before and the proof, and evaluates the circuit on it with the ring operations and the coefficient rounding of `poulpy-cpu-oracle`. It refuses:

- values that are not those the session was fed or opened with;
- a public input past the digits of its radix width;
- a value or a node that does not satisfy the circuit;
- a sampled value that is not the draw of its seed, under the PRNG the circuit names;
- in a block with coins, a tag that is not the one it computes, a seed that is not the next one of its source, or a mask that is not the draw of the tag;
- an anchor to columns that are not of its law.

## Three systems

| Type | A session is also fed | The verifier also refuses | Wire tag |
|---|---|---|---|
| `VHEOracle` | nothing | | `ORCL` |
| `VHEOracle<Sums>` | the accumulator of each node with a product | one that is not the sum of its node, limb for limb | `ORS2` |
| `VHEOracle<Carries>` | the carry of each such node | a quotient or a remainder that is not the one of the rounding of that sum | `ORCC` |

## Memory

The oracle heap-allocates its temporaries, and a verifier builds its arithmetic module when it prepares a circuit. No operation takes a proof arena, and none takes scratch but `vhe_verify`, for the masks of a block with coins. Openings and session states are erased when they are dropped. Proofs, anchors and the verifier's temporaries are not.

## Use

The crate is unpublished. Use it as a development dependency within the workspace.

```toml
[dev-dependencies]
poulpy-vhe-oracle = {workspace = true}
```
