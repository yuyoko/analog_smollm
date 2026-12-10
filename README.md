# Noise-Robust Adaptation of Hybrid Analog–Digital Language Models

Can a language model adapt when its SiLU activation runs on a noisy, finite-range analog device? We study this question with SmolLM2-135M, training twelve students on the same FineWeb text and evaluating each under twelve deployment conditions.

## Baseline and motivation

Our starting point is *Analog Foundation Models* by Büchel et al. The paper adapts foundation models to analog linear-layer errors through hardware-aware knowledge distillation. Linear projections are simulated as analog operations while activation functions remain digital. Our implementation uses the authors' released method and PCM programming-noise model as its foundation. [Paper](https://arxiv.org/abs/2505.09663) · [IBM implementation](https://github.com/IBM/analog-foundation-models)

Analog matrix operations can reduce weight movement and exploit physical parallelism. A digital activation between analog operations requires signal conversion. We extend the baseline's simulated hardware boundary to SiLU, asking how much prediction quality can be recovered when the activation also has a limited range, device-specific mismatch, and dynamic noise.

<p align="center"><img src="figures/02_gated_ffn.png" width="450" alt="Digital and analog SiLU signal paths in a gated feed-forward network"></p>

*Conceptual deployment paths. Keeping SiLU analog can remove an intermediate ADC/DAC round trip when adjacent operations also remain analog.*

Our baseline is a method adaptation to **base SmolLM2-135M**. It uses 210 analog attention and FFN linear projections, quantized inputs and outputs, and Gaussian weight perturbations during training, with exact digital SiLU. All final runs disable post-update weight clipping. We use public FineWeb-Edu text and compute the frozen teacher's distributions on those fixed sequences. The reference paper uses teacher-generated sequences. These choices define the baseline used in our comparisons.

## What we changed

The students use exact SiLU, noisy exact SiLU, or piecewise SiLU with optional mismatch and noise. **Wider** uses 16 interpolation segments, an input limit of ±6 input RMS, and an output limit of ±8 output RMS. **Narrow** uses 32 segments and limits of ±3 and ±4 RMS. Reference RMS values come from clean teacher activations and remain fixed. Dynamic activation noise is tested at σ = 0.01, 0.1, and 1.0, measured relative to the layer's reference output RMS.

<p align="center"><img src="figures/03_layer0_silu_noise.png" width="450" alt="Layer-zero SiLU response at three dynamic noise levels"></p>

*The same layer under increasing activation noise. Dashed curves show digital SiLU, solid curves show the simulated mean response, and shading shows one pointwise standard deviation.*

## Main results

All students see **100.7 million training tokens for one epoch**. FineWeb validation selects checkpoints. WikiText-2 supplies the external test. Reported student means use ten paired hardware seeds, with one training seed per condition. PCM programming noise perturbs linear weights separately from activation noise.

**Finetuning recovers much of the conversion loss.** With PCM and the Wider noisy activation at σ = 0.01, WikiText-2 PPL drops from 464.49 to 41.07. The digital teacher reaches 14.29.

<p align="center"><img src="figures/matched_finetuning.png" width="450" alt="WikiText-2 perplexity before and after matched finetuning"></p>

*Matched-condition finetuning. Upper and lower panels use saved linear weights and additional PCM programming noise, respectively. Error bars show one sample standard deviation across device seeds. Noisy activations in this figure use σ = 0.01.*

**Training should target the expected deployment noise regime.** For Wider with mismatch and PCM, the following mean WikiText-2 PPLs hold deployment fixed within each column.

| Training σ | Deployment σ = 0.01 | Deployment σ = 0.1 | Deployment σ = 1.0 |
|---|---:|---:|---:|
| 0.01 | 41.07 | 44.43 | 158,012 |
| 0.1 | 40.87 | 43.56 | 74,448 |
| 1.0 | 196.89 | 201.08 | 1,041 |

Strong-noise training improves strong-noise deployment but sacrifices performance on quieter devices. The small difference between the two low-noise training settings calls for repeated training seeds.

**Better prediction can coexist with more saturated outputs.** On FineWeb validation, Narrow at σ = 0.01 improves from PPL 1,401.25 to 37.51 while average output saturation rises from 0.660% to 1.040%. All six noisy piecewise configurations show an increase in average output saturation after finetuning. We have not established a mechanism for this increase.

<p align="center"><img src="figures/focus_both.png" width="450" alt="FineWeb perplexity versus output saturation before and after finetuning"></p>

*Circles mark initial models and diamonds mark finetuned models. Arrows connect observed endpoints under matched PCM deployment. These saturation comparisons use FineWeb validation; the earlier benchmark table uses WikiText-2.*

The experiments measure prediction quality in a behavioral simulator. Device energy and latency remain to be measured on hardware. Historical pilot and on-policy routines are included in the source for provenance.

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

## Reproducibility scope

The final launcher now includes report-figure generation. Model and corpus revisions in prepare_base_corpus.py are pinned to the recorded experiments. To regenerate the final report figures after training, run `bash scripts/render_final_report.sh`; output is written to report_figures/.

Existing regression tests passed in the submitted source directory. A complete fresh-install GPU reproduction has not been run. The main launcher covers the twelve final offline students, their before/after and cross-deployment metrics, and final report figures. Historical exploratory runs and their human decisions are described in the report; they are not replayed by this launcher. Floating-point kernels, GPU type, and dependency versions can change exact scores. W&B login requires the user's own credentials.
