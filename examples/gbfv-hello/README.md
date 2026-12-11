# GBFV hello

The shortest path from keys to a verified homomorphic result with `poulpy-gbfv`, at 128-bit security.

```sh
cargo run --release -p poulpy-gbfv-hello
```

The binary computes `z = (a + b) * b` on two encrypted vectors of 512 slots modulo `p = 2^16 + 1`, under the plaintext modulus `t = X^512 - 2` of the ring of degree `2^13`, and checks the decrypted slots against the plain result.
Before any key is drawn, it validates the ciphertext and tensor-key layouts at 128 bits against core's security table (`poulpy_core::security`), for a ternary secret of Hamming weight 512.
The secret, the keys and the encryptions draw from fresh randomness.

It runs on `NTT4x30Portable` unless a feature picks the backend:

| Feature | Backend |
|---|---|
| `enable-portable-rayon` | `NTT4x30PortableRayon` |
| `enable-neon` | `NTT4x30NeonRayon` |
| `enable-avx` | `NTT4x30AvxRayon`, built with `RUSTFLAGS="-C target-feature=+avx2,+fma"` |
| `enable-avx512` | `NTT4x30Avx512Rayon`, built with `RUSTFLAGS="-C target-feature=+avx2,+fma,+avx512f"` |
| `enable-ifma` | `NTT3x42IfmaRayon`, built with `RUSTFLAGS="-C target-feature=+avx2,+fma,+avx512f,+avx512ifma,+avx512vl"` |
| `enable-cuda`, `enable-hip` | `NTT4x30Cuda`, `NTT4x30Hip` |
| `enable-metal`, `enable-vulkan` | `NTT4x30Wgpu` |

With several, the most specific wins: a GPU over a CPU, IFMA over AVX-512 over AVX.
