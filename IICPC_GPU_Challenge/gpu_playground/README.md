# GDN Memory Laboratory

A small educational simulation of the Gated Delta Rule using NumPy
and Matplotlib.

## Run

```bash
python gpu_playground/main.py
```

## Experiments

1. Custom GDN simulation.
2. Compare different decay values.

## Important

This is a mathematical simulation running on the CPU.
It is not a CUDA/Triton implementation and does not measure GPU speed.

The simulation uses a simplified scalar decay shared across the state
matrix. Actual GDN implementations calculate gates from model inputs
and use more detailed tensor shapes and operations.
