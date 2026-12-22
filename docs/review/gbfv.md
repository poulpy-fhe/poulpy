# poulpy-gbfv review rules

## Scheme model

- **`t` is a ring element.** A new operation holds for every plaintext modulus, never assuming an integer, and its tests run a constant and a non-constant one.
- **Subrings.** A new operation takes a ring element in its smallest subring and acts through its embedding into the ring of the ciphertext, with a test at a smaller degree.
- **One encoder per slot space.** An operation combining plaintexts takes one encoder, so their slots line up, and takes positions from its slot order, tested against the automorphism the operation relies on.

## Numerics

- **Large integers stay on the host.** Big integers appear only in setup, host-named adapters, the crate's host arithmetic module, which holds every big-integer helper, and CPU kernels, and a new host operation is an adapter over a backend-operand operation, with one transfer each way. Their workspace in a CPU kernel is the only per-call heap allocation allowed, as the arena holds no big integer.
- **No width or CRT assumption.** Code on residues takes its width from the encoder, never from a word, a wider native integer or a CRT split of the modulus, and its tests run moduli of one and of several words.
- **Encoder degrees.** A per-degree table or slot sweep of the encoder runs from degree 1 to the encoder's degree, as the encoder serves degrees below the backend's minimum.

## Backends

- **Hooks.** A new hook is defined by its contract block, with a portable kernel and an oracle body and no reference, takes backend operands in a fixed format and keeps its working format private; a composition of hooks is a derived default.

## Tests

- **One file per family.** A test lives in the file of its operation's API family, or of the layout it tests, under the same name in the model and parity suites.
- **Suites share only helpers.** A fixture, model or exact-scratch wrapper used by both suites or by two families is a shared helper, one used by a single test file stays private in it, and the two suites never import from each other.

## Bootstrapping

- **One plan, one context.** Every choice of how a bootstrapping runs, a precision included, is a setting of `GBFVBootstrappingPlan`, and everything it runs on but the keys is held by the context compiled from it. An operation of the bootstrapping API takes the context and the keys, which size its scratch, never a free prepared object, a modulus or a precision.
- **The context holds the material.** A generator of bootstrapping material is reached through the context, and measurement code lives with it, never in the layouts.
