# exp_m2 - GPU Optimization Candidate

This directory contains a later candidate implementation for the
IICPC GPU Kernel Optimization Challenge.

## Files

| File | Purpose |
|---|---|
| `backbone_exp.py` | Experimental backbone execution path |
| `backbone_exp_orig_patched.py` | Patched backbone variant without grouped mode enabled |
| `solution.py` | Triton kernel implementations and challenge integration |
| `solution_fla.py` | FLA-related solution variant |
| `solution_good3.py` | Additional solution variant |
| `requirements.txt` | FLA dependencies |

## Implementation Notes

The experimental backbone includes:

- Grouped attention execution.
- FP16 linear projections, with converted weights cached for reuse.
- Custom backbone prefill/decode execution paths.

The kernel solution files include Triton implementations for challenge
operations such as gated RMSNorm and convolution, alongside the
corresponding GDN integration.

## Dependencies

The experiment-specific requirements are:

- `flash-linear-attention==0.6.2`
- `fla-core==0.6.2`

The repository root requirements also describe the PyTorch,
CUDA/Triton, and model-loading environment.

## Validation Status

- Python syntax compilation: passed locally.
- GPU correctness evaluation: not established by this source archive.
- GPU performance evaluation: must be associated with the exact
  candidate and its corresponding evaluator output.

The historical 3.26x result recorded under the older `sub1`
experiment is not an `exp_m2` result and is intentionally not claimed
here.

No standalone `exp_m2` score file is included in this directory.
Do not interpret source inclusion or syntax validation as proof of
GPU correctness or performance.

## Hardware

The broader project includes NVIDIA Kaggle GPU experiments. Consult
the corresponding experiment logs before attributing any performance
measurement to this candidate.
