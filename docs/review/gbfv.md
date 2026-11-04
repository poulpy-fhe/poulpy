# poulpy-gbfv review rules

## 1. Encoding

- **Hooks have no reference body.** The required methods of `GBFVEncodingImpl` follow hal's basis-operation model: their contract blocks define the result, and a new hook needs a contract block, a portable kernel and an oracle body.
- **Plans live on the encoder.** Encoding plans depend on the runtime values of `p`, `e` and `t`, so `GBFVBatchEncoder` owns them, an exception to `workspace.md` section 6.
- **Encoding degrees.** The encoder owns its per-degree tables, so encoding degrees do not derive from `BE::MIN_DEGREE`, an exception to `workspace.md` section 6.
- **Heap temporaries.** Portable's `UBig` workspace and the host byte stage stay on the heap, an exception to `workspace.md` section 5: `UBig` cannot live in the arena, and the arena is backend-resident.
