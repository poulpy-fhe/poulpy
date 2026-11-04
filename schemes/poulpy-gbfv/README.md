# poulpy-gbfv

`poulpy-gbfv` is the Poulpy crate implementing the GBFV (generalized BFV)
scheme, whose plaintext modulus is a ring element `t(X)` rather than an integer.

The crate currently exposes:

- `GBFVPlaintextModulus`: the element `t` in the smallest subring holding it,
  together with its inverse `numerator / characteristic` in lowest terms;
- `GBFVBatchEncoder<T>`: the root of unity modulo `p^e` shared by the plaintext
  moduli over one prime `p`, and slot encoding and decoding modulo `p^e`. `T` is
  the negacyclic NTT over `Z/p^e`, any implementation of the `poulpy-hal` traits
  `ZqNew`, `ZqNTT` and `ZqINTT`;
- `test_suite`, behind the `test-utils` feature: the batch encoder tests, generic
  over `T`, registered with `gbfv_batch_encoder_test_suite!`.

Fallible operations return `anyhow::Result`.
