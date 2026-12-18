# Poulpy VHE Oracle

The transparent proof system of `poulpy-vhe`, for correctness tests only.

`VHEOracle` proves nothing in secret: a proof holds the values of its blocks the verifier does not have in the clear, the private, the sampled with their seeds, the internal and the wired ones, and an anchor holds the columns it commits to.
Its prover copies each fed column to the host and evaluates no circuit: when a block lacks no value, it keeps those the verifier does not hold and a digest of the others.
An opening holds the columns it commits to, and a proof a digest of the columns of each opening its session was opened with.
Its verifier rebuilds the assignment of each block from its instance, the keys, the anchors, the blocks before and the proof, refuses values that are not those the session was fed or opened with, and evaluates its circuit on it: it draws each sampled value again from its seed, under the PRNG its circuit names, and reads the columns of an anchor against its law, the distribution and the Hamming weight of a secret key or the canonical limbs of an evaluation key or a constant.
It is the definition of which statements hold that every proof system is tested against, through the shared suite of `poulpy-vhe`.

A block with coins has a tag and a seed the oracle defines: digests of the columns the anchor of the coins commits to, of the chain, of the place of the block, of the digests of the anchors and of the private values of the block.
Its verifier computes them again from the anchor and the values the proof holds, refuses a tag that is not that one or a sampled value whose seed is not the next one a source of the seed gives, and draws the masks of the block again from the tag.
They state what a block with coins proves, and are no derivation to deploy.

`VHEOracle<Sums>` is the same proof system asking for accumulators, under its own wire tag.
Its proofs hold the accumulator of each node with a product, and its verifier refuses one that is not the sum of its node, limb for limb: it is what an operation that feeds accumulators is tested against.
`VHEOracle<Carries>` asks for carries, under a third wire tag.
Its proofs hold the quotient and the remainder of each node with a product, and its verifier refuses a carry that is not the one the carrying normalization of its arithmetic writes from the sum it evaluates, limb for limb.

The verifier uses the CPU oracle's automorphisms, rotations, ring products and ties-to-even coefficient rounding.
It splits coefficients when a product would exceed the transform modulus and accumulates the logical limbs at their full signed width.
The experimental mixed-ring adapter uses one projection per circuit. `MixedChain` rejects blocks with coins.
Use `CircuitChain` to prove and verify blocks with coins.
For a mixed-ring chain, each block receives its anchors and openings in its local chain's role order.
The outer proof names anchors in the order of the full chain.
When replay keeps a raw sum for a carry proof, the prover sizes the normalization from the sum's stored limbs and rounding offset, then feeds the quotient and remainder at the circuit's layouts.

Its digests are four FNV-1a lanes, which resist no adversary, it draws no randomness, and its own operations take no arena, and no scratch but the column a verification draws the masks of a block with coins into. It erases its openings and the state of its sessions when they are dropped.
It heap-allocates its temporaries and builds its arithmetic module when a verifier prepares a circuit.

This crate is unpublished (`publish = false`).
Use it through a path-only development dependency within the workspace.

```toml
[dev-dependencies]
poulpy-vhe-oracle = { workspace = true }
```
