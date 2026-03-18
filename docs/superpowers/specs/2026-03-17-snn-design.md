# Resistance-Gated SNN — Design Spec
**Date:** 2026-03-17
**Source spec:** `snn_prompt.md`
**Deliverable:** Single self-contained Jupyter notebook (`.ipynb`)

---

## Goal

Implement a biologically plausible Spiking Neural Network for handwritten digit recognition using **no backpropagation**. Learning is entirely local (STDP) gated by a global dopamine-like reward signal, with a novel resistance parameter per synapse acting as a stochastic reliability gate. This is Phase A of a larger brain-inspired computing research direction.

**Success criterion:** 50–85% test accuracy on `sklearn.datasets.load_digits()`. The aim is not to beat backprop — it's to demonstrate that local learning rules + reward modulation can produce meaningful digit recognition.

---

## Tech Stack

- Python 3.10+, NumPy (all math), Matplotlib (visualizations), scikit-learn (data only)
- No PyTorch, TensorFlow, or autograd of any kind
- Delivered as a single `.ipynb` — all code inline, no external modules

---

## Cell 2 — Required Imports

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import time
```

Call `plt.style.use('seaborn-v0_8-whitegrid')` once in Cell 2 — this applies globally for the entire sequential notebook run. Every plot requires a title, axis labels, and legend where applicable.

Total training time (both phases combined) must be measured with `time` and displayed at the end of Phase 2 training (Cell 11).

---

## Architecture

```
Input (64 neurons)
  → ResistanceSynapse(W₁, R₁)
  → LIFLayerWithInhibition(200 hidden, threshold=1.2, inhibition=0.3)
  → ResistanceSynapse(W₂, R₂)
  → LIFLayerWithInhibition(10 output, threshold=0.6, inhibition=0.8)
```

### Core Components

| Class / Function | Biological analogue | Responsibility |
|---|---|---|
| `rate_encode(image)` | Sensory transduction | Pixel intensities → Poisson spike trains (T=25 steps) |
| `LIFLayer` | Neuron | Leaky integrate-and-fire: `V = beta*V + I`; fires + resets at threshold |
| `LIFLayerWithInhibition` | Cortical column | LIF + lateral inhibition: firing neurons suppress non-firing peers by `(n_firing * inhibition_strength)`, clamped to 0 |
| `ResistanceSynapse` | Synaptic junction | W (strength) + R (reliability). Stochastic gate during train; deterministic `(1-R)` during eval. Maintains pre/post spike traces for STDP. |
| `compute_stdp_update()` | Hebbian plasticity | Trace-based: `dW += A_plus * outer(trace_pre, post_spikes)`, `dW -= A_minus * outer(pre_spikes, trace_post)` |
| `RewardModulatedSTDP` | Dopamine system | Baseline-adjusted reward signal; asymmetric R updates (reward 3× stronger than punishment) |
| `ResistanceSNN` | Full network | Composes all above; exposes `forward()`, `unsupervised_step()`, `supervised_step()`, `evaluate()` |

### Resistance Synapse — The Novel Contribution

Each synapse has two parameters:
- **W[i,j]** — weight (standard connection strength)
- **R[i,j]** — resistance (probability of *blocking* signal transmission)

Successful pathways become both stronger (↑W) and more reliable (↓R) — a double reinforcement mechanism absent from standard SNNs.

**Initialization:**
- W: `abs(randn(n_pre, n_post)) * 0.08`, then column-normalize to `target_sum=2.0`
- R: `0.3` everywhere

**Propagation:**
- Training (stochastic): `gate[i,j] = 1 if random() > R[i,j]`; `current_j = Σ spike_i * W[i,j] * gate[i,j]`
- Evaluation (deterministic): `current_j = Σ spike_i * W[i,j] * (1 - R[i,j])`

---

## Two-Phase Training

**Both phases are mandatory.** Skipping Phase 1 results in permanent ~10% accuracy (random chance) because all hidden neurons start with statistically identical random responses.

### Phase 1 — Unsupervised STDP (~5–10 epochs, config default: 8)
- Forward pass through input→hidden only (output layer ignored)
- Pure Hebbian STDP applied directly to W₁ — no reward gating
- **W₁ column-normalized every 200 samples** (competitive learning)
- R₁ not updated during Phase 1 — resistance learning requires reward signal
- Result: hidden neurons specialize into distinct receptive fields

### Phase 2 — Reward-modulated learning (~25 epochs)
- Full forward pass (input→hidden→output)
- Reward signal: `reward = outcome - baseline`; baseline EMA: `baseline = 0.99 * baseline + 0.01 * outcome`, `init=0.1`
- Active pathway mask: synapse (i,j) active if both `pre_i` and `post_j` fired at least once
- Weight update: `W += reward * dW_stdp * active_mask`, clamped to `[0, w_max=0.5]`
- Resistance update (asymmetric): `R -= reward * alpha_R_reward * active_mask` (if reward > 0), `R -= reward * alpha_R_punish * active_mask` (if reward ≤ 0); clamped to `[R_min=0.05, R_max=0.85]`
- **W₁ and W₂ both column-normalized every 200 samples**

---

## Phase-Gated Build Plan

### Phase 1 Build — Foundation (Cells 1–7)

| Cell | Content | Key verification |
|---|---|---|
| 1 | Intro & theory (markdown) | — |
| 2 | Imports + `config` dict | All hyperparameters present |
| 3 | Data loading, train/test split, sample grid | 1437 train / 360 test, stratified |
| 4 | `rate_encode()` + raster plot demo | Bright pixel spikes ~90%, dark pixel ~10% |
| 5 | `LIFLayer` + `LIFLayerWithInhibition` + charge-fire-reset plot | Neuron visibly charges, fires, resets |
| 6 | `ResistanceSynapse` | Correct shapes; ~30% of signals blocked at `R_init=0.3` |
| 7 | `compute_stdp_update()` + STDP timing curve demo | Positive dW for causal, negative for anti-causal |

**Checkpoint A:** All components behave correctly individually before wiring together.

### Phase 2 Build — Learning machinery + unsupervised training (Cells 8–10)

| Cell | Content | Key verification |
|---|---|---|
| 8 | `RewardModulatedSTDP` | Baseline rises with correct answers; R decreases on reward, increases on punishment |
| 9 | `ResistanceSNN` — after instantiating the network, save `W1_initial = snn.syn1.W.copy()` for the 3-checkpoint Viz 2 in Cell 14 | Forward pass produces 10-element spike count vector |
| 10 | Phase 1 training (~8 epochs); **W₁ col-norm every 200 samples inside the training loop**; receptive field grid shown before and after Phase 1 | Receptive fields show differentiated patterns, not uniform noise |

**Checkpoint B (critical gate):** The W₁ receptive field visualization must show differentiated 8×8 patterns after Phase 1. If all fields look like uniform noise, Phase 2 will fail. Diagnose and fix before continuing.

### Phase 3 Build — Full training + results + visualizations (Cells 11–18)

| Cell | Content |
|---|---|
| 11 | Phase 2 training (~25 epochs); live per-epoch logging (train/test accuracy, R₁/R₂ means, baseline); display total training time on completion |
| 12 | Print final accuracy; show accuracy-over-epochs plot (simple, both phases) |
| 13 | **Viz 1:** Training curves — subplot 1: train+test accuracy vs epoch (dashed line at Phase 1→2 boundary); subplot 2: mean R₁ and R₂ vs epoch; subplot 3: reward baseline vs epoch (Phase 2 only) |
| 14 | **Viz 2:** Receptive field grids (W₁ columns reshaped to 8×8) at 3 checkpoints: before Phase 1, after Phase 1, after Phase 2. Diverging colormap (RdBu or coolwarm). |
| 15 | **Viz 3:** Resistance heatmaps — R₁ (64×200) and R₂ (200×10, x-axis labeled 0–9). **Viz 4:** Output spike rasters for one sample of each digit 0–9 (x=timestep, y=output neuron, dots=spikes). |
| 16 | **Viz 5:** Confusion matrix heatmap. **Viz 6:** Per-digit R₂ profiles — average R₂ column for each digit 0–9. |
| 17 | **Viz 7:** Single correctly-classified sample full pipeline — (a) original 8×8 image, (b) rate-coded spike raster, (c) hidden layer spike raster, (d) output spike counts bar chart. |
| 18 | MNIST swap-in guide (markdown) — how to change `n_input` from 64 to 784 for 28×28 MNIST |

---

## Known Failure Modes

| Failure | Symptom | Fix |
|---|---|---|
| Saturation | All output neurons fire 25/25 steps | Low init scale (0.08) + column norm to `target_sum=2.0` + lateral inhibition |
| Uniform hidden representations | Every hidden neuron responds identically | Phase 1 unsupervised STDP — mandatory |
| Resistance death spiral | Average R → R_max, no signals pass | Asymmetric R rates + baseline-adjusted reward |
| Weight explosion | Some synapses dominate completely | Normalize every 200 samples + hard clamp at `w_max=0.5` |

---

## Hyperparameters (Cell 2 `config` dict)

```python
config = {
    'T': 25,                    # timesteps per sample
    'n_hidden': 200,            # hidden layer neurons
    'beta': 0.85,               # LIF decay
    'beta_trace': 0.85,         # STDP trace decay
    'threshold_hidden': 1.2,    # hidden layer firing threshold
    'threshold_output': 0.6,    # output layer firing threshold
    'inhibition_hidden': 0.3,   # lateral inhibition strength (hidden)
    'inhibition_output': 0.8,   # lateral inhibition strength (output)
    'w_init_scale': 0.08,       # weight initialization scale
    'w_target_sum': 2.0,        # weight normalization target
    'r_init': 0.3,              # initial resistance
    'A_plus': 0.005,            # STDP LTP rate
    'A_minus': 0.006,           # STDP LTD rate
    'alpha_R_reward': 0.015,    # resistance decrease rate (reward)
    'alpha_R_punish': 0.005,    # resistance increase rate (punishment)
    'w_max': 0.5,               # weight upper bound
    'R_min': 0.05,              # resistance lower bound
    'R_max': 0.85,              # resistance upper bound
    'normalize_every': 200,     # weight normalization interval (samples)
    'n_epochs_unsupervised': 8, # Phase 1 epochs (acceptable range: 5–10)
    'n_epochs_supervised': 25,  # Phase 2 epochs
    'baseline_init': 0.1,       # reward baseline initial value
    'baseline_decay': 0.99,     # reward baseline EMA decay
}
```

---

## Reproducibility

`np.random.seed(42)` at the top of the notebook. `train_test_split(..., stratify=y, random_state=42)`. Normalize pixel values: `X / 16.0`.
