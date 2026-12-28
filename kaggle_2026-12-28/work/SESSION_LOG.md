## 2026-12-28 session (Tesla T4, --share-weights)

### Results (end-to-end)
- Old (work/sub1): 3.26x, rerun 3.21x.
- New (work/sub_attn): 3.45x, passed. One full run so far.
  Top-1 99.30% (12/1712 mismatches), mean KL 0.000832, max KL 0.00578.
  Prefill B1 T4096: 1007 -> 678 ms. B8 T512: 647 -> 585 ms.

### Successes
- Traced 12 FP32 GEMMs (~154 ms, B1 prefill) to BF16 SDPA.
- Custom causal attention: FP16 matmuls, FP32 softmax.
- Backups: keep/best_326x, keep/best_345x.

### Failures / wrong turns
- Suspected unconverted linear layers: wrong, already FP16.
- FP16 inputs to SDPA: no gain (B1 ~840 -> 853 ms, B8 ~565 -> 573 ms).
- First backup cell "error" was only diff returning 1.

### Open items
- Rules check: FP16, custom Backbone/prefill/attention, FLA 0.6.2.
- L4 validation. Methodology write-up.
- Risk: new attention memory grows with T^2.
