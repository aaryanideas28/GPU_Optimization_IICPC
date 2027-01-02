# IICPC GPU Optimisation Track submission: Aaryan Johri, VJTI Mumbai

| Item | Location |
|---|---|
| Kernels and backbone | `solution.py`, `backbone_exp.py` |
| Extra libraries | `requirements.txt` |
| One-page descriptions | `docs/` |
| Technical report | `TECHNICAL_REPORT.pdf` |
| Saved evaluator output | `evidence/` |

## Results (Tesla T4, development evaluator, one run each)

| Conv1D prefill | Conv1D decode | GDN prefill | GDN decode | Gated RMSNorm |
|---|---|---|---|---|
| 13.06x | 5.80x | 1.48x | 4.82x | 8.90x |

End to end: 4.11x with private weights, 4.17x with shared weights.
Tie-aware top-1 99.12% (strict 98.36%), mean KL 8.22e-4 on the development set.

## Attribution

- GDN prefill uses flash-linear-attention 0.6.2.
- Conv1D decode closely follows the organisers' `examples/triton_conv_decode`.
- The backbone builds on the organisers' `gdnbench` code.

## Run

From the challenge handout directory:

    pip install -r <this folder>/requirements.txt
    python evaluate.py <this folder>

`evidence/exp_m1_oom.log` is from the earlier version without batch slicing.
