# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a research/educational project building a **Resistance-Gated Spiking Neural Network (SNN)** that recognizes handwritten digits using **no backpropagation**. The full spec is in `snn_prompt.md`. The architecture diagram is in `interactive_colearning_architecture.svg`.

The deliverable is a **single Jupyter notebook** (`.ipynb`) implementing the complete system.

## Tech Stack

- Python 3.10+, NumPy (all math), Matplotlib (viz), scikit-learn (data loading only)
- No PyTorch, no TensorFlow, no autograd — this is intentional
- Dataset: `sklearn.datasets.load_digits()` (1,797 images, 8×8, 64 inputs)

## Running the Notebook

```bash
jupyter notebook
# or
jupyter lab
```

Run cells sequentially. Phase 1 (~8 epochs) takes a few minutes; Phase 2 (~25 epochs) takes longer depending on hardware.

## Architecture

```
Input (64 neurons)
  → ResistanceSynapse(W₁, R₁) → LIFLayerWithInhibition(200 hidden, threshold=1.2, inhibition=0.3)
  → ResistanceSynapse(W₂, R₂) → LIFLayerWithInhibition(10 output, threshold=0.6, inhibition=0.8)
```

**Two-phase training (both phases are mandatory):**
- **Phase 1** – Unsupervised STDP on W₁ only (no reward signal). Creates differentiated hidden neuron receptive fields. Without this, the network permanently sticks at ~10% accuracy.
- **Phase 2** – Reward-modulated STDP on W₁, W₂, R₁, R₂ with a running baseline-adjusted reward signal.

## Key Constraints

**Never use backpropagation.** If you find yourself writing loss functions, gradients, or `.backward()`, something is wrong.

**Critical failure modes to avoid** (documented in `snn_prompt.md` §Debugging insights):
1. **Saturation** — fixed by low weight init (0.08 scale) + column normalization to `target_sum=2.0` + lateral inhibition
2. **Uniform hidden representations** — fixed by Phase 1 unsupervised STDP
3. **Resistance death spiral** — fixed by asymmetric R updates (`alpha_R_reward=0.015` vs `alpha_R_punish=0.005`) + baseline reward
4. **Weight explosion** — fixed by periodic normalization every 200 samples + hard clamp at `w_max=0.5`

**Resistance synapse** is the novel contribution: each synapse has both W (weight) and R (resistance/probability of blocking). Stochastic during training (`gate = random() > R`), deterministic during eval (`1 - R` expected value).

## All Hyperparameters

Defined in a `config` dict in Cell 2. Do not hardcode values — always reference `config[key]`. Key values: `T=25`, `n_hidden=200`, `beta=0.85`, `beta_trace=0.85`, `A_plus=0.005`, `A_minus=0.006`, `r_init=0.3`, `normalize_every=200`, `n_epochs_unsupervised=8`, `n_epochs_supervised=25`, `baseline_init=0.1`.

## Notebook Cell Structure

18 cells as specified in `snn_prompt.md`: intro theory → imports/config → data → rate coding → LIF neurons → resistance synapse → STDP → reward modulation → full network class → Phase 1 training → Phase 2 training → results → 5 visualization cells (training curves, receptive fields, resistance heatmaps, spike rasters, confusion matrix, per-digit resistance profiles, single-sample walkthrough) → MNIST swap-in guide.

## Reproducibility

Set `np.random.seed(42)` at the top of the notebook. Use `stratify=y, random_state=42` for train/test split.

---

## V2 Architecture (Activity-Dependent Resistance)

The V2 notebook (`snn_v2_notebook.ipynb`) replaces V1's static resistance with dynamic short-term plasticity:

```
Input (64 pixels)
  → DynamicResistanceSynapse(W₁, p₁, τ_rec₁, τ_fac₁): 64→200
  → LIFLayer(200 neurons, threshold=1.2, β=0.85, inhibition=0.3)
  → DynamicResistanceSynapse(W₂, p₂, τ_rec₂, τ_fac₂): 200→10
  → LIFLayer(10 neurons, threshold=0.6, β=0.85, inhibition=0.8)
  → cross-entropy + sparsity loss
```

### V2 Changes from V1
1. **Activity-dependent resistance** — Tsodyks-Markram vesicle depletion/recovery + facilitation
2. **Sparsity regularization** — forces p_base to prune connections (λ=0.1, targets 0.6/0.5)
3. **Per-group learning rates** — 5× higher LR for p_logit to compensate for sigmoid attenuation

### V2 Hyperparameters (additions to V1 config)
`p_release_init=0.5`, `tau_rec_init=2.0`, `tau_fac_init=1.5`, `fac_cap=5.0`, `lambda_sparse=0.1`, `target_sparsity_1=0.6`, `target_sparsity_2=0.5`, `lr_weights=1e-3`, `lr_plasticity=5e-3`, `lr_timeconstants=1e-3`

---

## V3 Architecture (R-STDP Learning — No Backpropagation)

The V3 notebook (`snn_v3_notebook.ipynb`) replaces all backpropagation with biologically plausible R-STDP:

```
Input (64 pixels)
  → DynamicResistanceSynapse(W₁, fixed p/τ): 64→200
  → LIFLayer(200 neurons, Heaviside, threshold=1.2 adaptive, inhibition=0.3)
  → DynamicResistanceSynapse(W₂, fixed p/τ): 200→10
  → LIFLayer(10 neurons, Heaviside, threshold=0.6, inhibition=0.8)
  → spike counts → argmax → prediction
```

### V3 Changes from V2
1. **No backpropagation** — removed SurrogateSpike, Adam optimizer, cross-entropy loss, gradient clipping
2. **Unsupervised STDP** on layer 1 — learns feature detectors from spike correlations
3. **Reward-modulated STDP** on layer 2 — eligibility traces + graded reward signal
4. **Four stability mechanisms** — multiplicative STDP, weight clamping, synaptic scaling, firing rate homeostasis
5. **Sample-by-sample training** — no batching, inherently online

### V3 Key Hyperparameters
`A_plus_1=0.01`, `A_minus_1=0.012`, `lr_stdp_1=0.01`, `A_plus_2=0.005`, `A_minus_2=0.006`, `lr_stdp_2=0.005`, `tau_eligibility=25.0`, `homeostasis_interval=50`, `target_firing_rate=0.1`, `n_epochs=30`

### V3 Success Criteria
- Primary: Test accuracy > 70%, structured receptive fields, reward-dependent learning (ablation)
- Secondary: Test accuracy > 80%, ≥180/200 active neurons, sample-efficient learning
