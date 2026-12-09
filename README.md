# Analog SiLU adaptation — final code submission

The final experiments use base SmolLM2-135M, fixed FineWeb text, and a frozen digital teacher. Historical pilot and on-policy routines are retained for provenance.

## Environment
Recorded environment: Python 3.13.16, PyTorch 2.14.0 with CUDA 12.6, Transformers 5.20.2, AIHWKit-Lightning 2.1.0, Datasets 5.2.0. Install a matching CUDA PyTorch build, then run `python -m pip install -r requirements.txt`. Two 24 GB GPUs were used. Model and dataset downloads require network access and disk space. Downloaded revisions are recorded in generated manifests.

## Reproduction
Run from this directory in your Python environment:

```bash
GPU0=0 GPU1=1 WANDB_MODE=offline bash scripts/run_final_submission.sh
```

This prepares 24,576 training blocks of 4,096 tokens and 32 held-out blocks, trains the original four configurations, performs the frozen activation-noise sweep, then trains eight additional configurations and evaluates all twelve students under twelve deployment conditions. The intermediate sweep supplies cached results consumed by the extension. Every student trains for one epoch with the same block order.

For online logging, authenticate using your own W&B account and set WANDB_MODE=online. PY selects a Python executable. Completed runs are reused. Partial training runs require explicit recovery and are not silently retrained.

Preview extension commands with `bash scripts/run_activation_extension.sh --dry-run`. Run existing tests with `python -m unittest discover -s tests`.

## Code map
- smollm_analog.py: model conversion, Gaussian weight perturbations, distillation, optimization, evaluation.
- analog_silu.py: piecewise curves, device mismatch, dynamic noise, clipping, calibration, diagnostics.
- pcm_noise.py: conductance-dependent programming noise adapted from IBM.
- prepare_base_corpus.py / prepare_fineweb.py: document splitting, token packing, WikiText test windows.
- checkpoints.py: atomic checkpoints, best and last model weights.
- long_offline_suite.py: four original models.
- activation_sigma_sweep.py: cached frozen-model noise sweep.
- activation_extension.py: eight additional models and complete deployment matrix.
- scripts/plot_*.py: figures from generated experiment artifacts.
- tests/: existing regression checks.

Outputs include best_model.pt, last_model.pt, configuration and metrics.json per training run. Final comparisons are in runs/base-offline-100m-activation-extension-v1/metrics.csv; raw device records are in evaluation/. Hardware seeds quantify deployment variation, with one training seed per condition.

## Attribution and packaging
Hugging Face supplies model implementations, and AIHWKit-Lightning supplies analog linear layers. IBM source attribution and license for the PCM adaptation are retained in THIRD_PARTY_LICENSES.txt. The project implements activation behavior, calibration, controlled comparisons and reporting with AI coding assistance reviewed by the authors.

The archive contains source and instructions. Data, checkpoints, environments, caches, credentials and logs are excluded. Core Python source files preserve the line numbering cited in the report. Historical scripts may refer to legacy output locations; run_final_submission.sh is the entry point for the final experiments.
