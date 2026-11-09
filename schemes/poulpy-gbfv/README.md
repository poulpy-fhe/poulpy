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
- `GBFVCiphertext`: a GLWE ciphertext that records its plaintext modulus, and
  `GBFVPlaintextModulusPrepared`, the inverse of `t` on the torus for one ciphertext
  layout;
- `GBFVEncryptOps` and `GBFVDecryptOps`: secret-key encryption of a flattened
  plaintext, a zero encryption plus the plaintext times the inverse of `t` precomputed on
  the torus (`GBFVPlaintextModulusPrepared`), and decryption, which scales by `t`, rounds
  and always returns the plaintext flattened modulo `t`, through the extension point
  `GBFVEncryptionImpl` and its reference implementation in `reference`;
- `GBFVNoiseHostOps`: the remaining noise budget of a ciphertext, a host
  diagnostic computed as Magma's `NoiseBudget`;
- `test_suite`, behind the `test-utils` feature: the encoding, encryption and
  decryption tests, generic over the backend, registered with
  `gbfv_backend_test_suite!`, `gbfv_parity_test_suite!` and
  `gbfv_encryption_parity_test_suite!`.

Keys (secret, public, relinearization and automorphism keys) are generated with
`poulpy-core`, exactly as for CKKS.

Fallible operations return `anyhow::Result`.
