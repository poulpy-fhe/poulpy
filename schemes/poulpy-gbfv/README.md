# poulpy-gbfv

`poulpy-gbfv` is the Poulpy crate implementing the GBFV (generalized BFV)
scheme, whose plaintext modulus is a ring element `t(X)` rather than an integer.

The crate currently exposes:

- `GBFVPlaintextModulus`: the element `t` in the smallest subring holding it,
  together with its inverse `numerator / characteristic` in lowest terms;
- `GBFVBatchEncoder<BE>`: the root of unity modulo `p^e` shared by the plaintext
  moduli over one prime `p`, and the backend's plans for every degree;
- `GBFVPlaintext`: an integer polynomial over core's `GLWEPlaintext`, in canonical
  digits, which encoding writes modulo `p^e` without reducing it modulo `t`;
- `GBFVResidues`: slot values in a fixed format, in backend storage;
- `GBFVEncodingOps`, the encoding operations on backend operands, and
  `GBFVEncodingHostOps`, their host-value adapters;
- `GBFVEncodingImpl`: the extension point a backend implements. Its working format
  stays private to its hooks;
- `test_suite`, behind the `test-utils` feature: the encoding tests, generic over
  the backend, registered with `gbfv_backend_test_suite!` and
  `gbfv_parity_test_suite!`.

Fallible operations return `anyhow::Result`.
