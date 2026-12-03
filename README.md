# CPU-or-GPU-A-Calibrated-Roofline-Cost-Model-for-Automatic-Compute-Target-Selection

# CPU/GPU Kernel Cost Model

A research prototype for predicting whether selected numerical kernels will run faster on a CPU or GPU. The project analyzes Python loop nests, calibrates hardware, estimates compute, memory, control-flow, and transfer costs, and compares those predictions with measured CPU and CUDA execution. Its second stage adds AST-based characterization and a shared-cost learning experiment.

## Project description (353 characters)

A research prototype that predicts whether CPU or GPU execution will be faster for numerical kernels. It analyzes Python loop structure, calibrates real hardware, models compute, memory, branching, and data-transfer costs, then compares predictions with measured C/OpenMP and CUDA timings. A learning layer refines shared model costs from observed runs.

## What is included

- **Stage 1:** Hand-authored characterization for five kernels; NumPy and Python scalar benchmarks; a simple roofline-style cost model; prediction-versus-measurement comparison; plots and an HTML report.
- **Stage 2:** A Python AST analyzer, CPU/GPU calibration, C/OpenMP and CUDA kernel implementations, CPU-versus-GPU cost models (v0–v3), correctness checks, timing, reports, and term-space residual-learning experiments.
- **Bundled artifacts:** JSON profiles, predictions, and measurements; PNG figures; HTML reports; and validation PDFs. Existing result files let you inspect the recorded experiments without rerunning them.

## Requirements

Stage 1 requires Python 3 and NumPy.

Stage 2 is designed for a CUDA-capable NVIDIA GPU and Windows. It uses Python, NumPy, CuPy compatible with the installed CUDA environment, a CUDA compiler/runtime supported by CuPy, and a C/C++ compiler with OpenMP support (the included build helper invokes the local compiler). The calibration script also queries Windows processor information through PowerShell. GPU availability and compiler setup are environment-specific.

## Run Stage 1

From the `compiler-hardware` directory, run these scripts in order:

```powershell
python 01_calibrate.py
python 02_characterize.py
python 03_cost_model.py
python 04_measure.py
python 05_compare.py
python 06_figures.py
```

The first step writes a local CPU hardware profile. Later steps write characterization, predictions, measurements, comparison data, and figures. `04_measure.py` runs real benchmarks; the scalar matrix multiplication can take a while.

## Run Stage 2

From the `compiler-hardware/stage2` directory, run:

```powershell
python s1_calibrate.py
python s2_analyze.py
python s3_model.py
python s4_measure.py
python s5_compare.py
python s6_report.py
python s7_learn.py
```

The scripts build on files written by earlier steps. `s1_calibrate.py` measures both devices and transfer costs. `s4_measure.py` executes the real CPU and CUDA kernels, checks results, and records end-to-end GPU timings including host-to-device and device-to-host transfers. These steps can be lengthy and require a working GPU/compiler setup. `s7_learn.py` also expects `measurements2_runB.json`, which is already included in the archive; rerunning the full workflow does not automatically regenerate that second measurement pass.

## Interpretation and limitations

This is an experimental prototype, not a production compiler or a general-purpose device selector. The Stage 2 analyzer handles a limited subset of Python loop-nest syntax and affine bounds; it does not implement an LLVM/Polly pass. The reported calibration and measurements come from one CPU and one NVIDIA GPU. Branch probabilities, memory reuse, transfer behavior, compiler quality, and timing noise are simplified or hardware-specific, so predictions should be treated as estimates. See `report_final.html` and `stage2/report_stage2.html` for experiment details and caveats.
