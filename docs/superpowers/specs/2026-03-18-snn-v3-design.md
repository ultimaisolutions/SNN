# SNN V3: R-STDP Learning — Design Spec

> **Source of truth:** `snn_v3_rstdp_prompt.md`

## Goal

Replace all backpropagation in the SNN with biologically plausible Reward-modulated Spike-Timing-Dependent Plasticity (R-STDP). This is the foundational learning mechanism for the downstream roadmap (audio modality, cross-modal convergence, uncertainty detection, real-time interactive learning from human feedback).

## Architecture

**File:** `snn_v3_notebook.ipynb` — new standalone notebook (same pattern as V1→V2)

**Network topology (unchanged):**
```
Input (64 pixels)
  → DynamicResistanceSynapse₁(W₁, fixed p/τ): 64→200
  → LIFLayer(200 hidden, threshold=1.2 initial, β=0.85, inhibition=0.3)
  → DynamicResistanceSynapse₂(W₂, fixed p/τ): 200→10
  → LIFLayer(10 output, threshold=0.6, β=0.85, inhibition=0.8)
  → spike counts → argmax → prediction
```

**Tech stack:** PyTorch tensors (no autograd). No `nn.Module`, no `nn.Parameter`, no `.backward()`. Plain `torch.Tensor` with `requires_grad=False` throughout. Dataset: sklearn digits 8×8.

---

## What Changes from V2

### KEEP (verbatim from V2):
- `rate_encode()` function — Poisson spike encoding, T=25 timesteps
- `RunSaver` class — automatic output saving to timestamped run folder
- Network topology: 64→200→10
- Dataset: sklearn digits 8×8, same train/test split (`random_state=42`)
- Notebook educational structure with markdown explanations and visualizations

### MODIFY from V2:
- **`LIFLayer`** — Remove `SurrogateSpike` dependency. Replace with simple Heaviside step: `(V >= threshold).float()`. Keep membrane dynamics (`V = β*V + input`), lateral inhibition, soft reset (`V *= (1 - spikes)`). Output layer uses spiking mode with low threshold (0.6) — required for R-STDP post-synaptic traces.
- **`DynamicResistanceSynapse`** — Remove all `nn.Parameter` declarations. `W` becomes a plain tensor updated manually via STDP. `p_base`, `tau_rec`, `tau_fac` become fixed scalar hyperparameters (not per-synapse learned). Keep forward pass dynamics (avail, fac, gate). Use deterministic gating (`gate = p_eff`) by default. Add method to expose `avail` for eligibility trace weighting.

### REMOVE from V2:
- `SurrogateSpike` class (autograd.Function) — no backpropagation
- `torch.autograd` dependency for training — never call `.backward()`
- Adam optimizer — replaced by manual STDP weight updates
- Cross-entropy loss — replaced by reward signal
- `sparsity_loss()` function — no loss function
- Gradient clipping — not applicable
- Per-parameter-group learning rates — not applicable

### ADD for V3:
- `STDPTraces` — Exponentially decaying spike traces per neuron
- `STDPLayer` — Manages pre/post traces + eligibility accumulation for one synapse layer
- `RSTDP_SNN` — Full network with `forward_stdp()`, STDP application, homeostasis
- `compute_reward()` — Graded reward with baseline subtraction
- Weight homeostasis mechanisms (synaptic scaling + firing rate homeostasis)
- Ablation control experiment (reward=0)

---

## Core Components

### STDPTraces

Maintains exponentially decaying spike traces for efficient STDP computation. Each neuron has a trace that jumps to 1.0 when it spikes and decays exponentially between spikes.

```python
class STDPTraces:
    def __init__(self, n_neurons, tau, dt=1.0):
        self.trace = torch.zeros(n_neurons)
        self.decay = math.exp(-dt / tau)

    def update(self, spikes):
        self.trace = self.trace * self.decay
        self.trace = torch.where(spikes > 0, torch.ones_like(self.trace), self.trace)

    def reset(self):
        self.trace = torch.zeros_like(self.trace)
```

### STDPLayer

Manages STDP computation for one synapse layer. Handles both unsupervised (layer 1) and eligibility-accumulating (layer 2) modes.

**Per timestep:**
- LTP: `A_plus × outer(pre_trace, post_spikes) × (W_max - W)` (multiplicative)
- LTD: `A_minus × outer(pre_spikes, post_trace) × (W - W_min)` (multiplicative)

**Layer 1 (unsupervised):** Accumulates `delta_W += LTP - LTD` over T timesteps. Applied at end of sample.

**Layer 2 (R-STDP):** Accumulates eligibility each timestep: first decay `eligibility *= exp(-1/τ_eligibility)`, then accumulate `eligibility += (LTP - LTD)`. Decay BEFORE accumulation ensures the most recent timestep's contribution is not immediately attenuated. Applied after all T timesteps: `W2 += lr × reward × eligibility`.

### DynamicResistanceSynapse (Simplified)

```python
class DynamicResistanceSynapse:
    def __init__(self, n_pre, n_post, config):
        # W is a plain tensor, updated externally by STDP
        self.W = torch.abs(torch.randn(n_pre, n_post)) * config['w_init_scale']
        # Column-normalize to target_sum
        col_sums = self.W.sum(dim=0, keepdim=True)
        self.W *= config['w_target_sum'] / col_sums.clamp(min=1e-8)
        self.W = torch.clamp(self.W, config['W_min'], config['W_max'])

        # Fixed hyperparameters (scalars, not per-synapse)
        self.p_base = config['p_release']
        self.tau_rec = config['tau_rec']
        self.tau_fac = config['tau_fac']
        self.fac_cap = config['fac_cap']

        # Dynamic state (reset per sample)
        self.avail = torch.ones(n_pre, n_post)
        self.fac = torch.ones(n_pre, n_post)

        # Recording history (for visualization)
        self._avail_history = []
        self._fac_history = []

    def reset(self):
        self.avail = torch.ones_like(self.avail)
        self.fac = torch.ones_like(self.fac)
        self._avail_history = []
        self._fac_history = []

    def forward(self, pre_spikes, record=False):
        spike_mask = pre_spikes.unsqueeze(1)  # (n_pre, 1)

        p_eff = torch.clamp(self.p_base * self.fac, 0.0, 1.0)
        gate = p_eff  # deterministic

        current = (spike_mask * self.W * self.avail * gate).sum(dim=0)

        # Vesicle depletion (multiplicative, matching V2) + recovery
        depletion = spike_mask * p_eff
        self.avail = self.avail * (1.0 - depletion)
        self.avail = self.avail + (1.0 - self.avail) / self.tau_rec

        # Facilitation + decay
        self.fac = self.fac + spike_mask * self.p_base * (1.0 - self.fac / self.fac_cap)
        self.fac = self.fac - (self.fac - 1.0) / self.tau_fac

        if record:
            self._avail_history.append(self.avail.clone())
            self._fac_history.append(self.fac.clone())

        return current

    def get_avail(self):
        """Expose vesicle availability for eligibility weighting."""
        return self.avail
```

### LIFLayer (Simplified)

```python
class LIFLayer:
    def __init__(self, n_neurons, threshold, beta, inhibition):
        self.n = n_neurons
        self.threshold = threshold  # scalar or per-neuron tensor (for homeostasis)
        self.beta = beta
        self.inhibition = inhibition
        self.V = torch.zeros(n_neurons)

    def reset(self):
        self.V = torch.zeros(self.n)

    def step(self, current):
        self.V = self.beta * self.V + current
        spikes = (self.V >= self.threshold).float()  # Heaviside, no surrogate

        # Lateral inhibition — only suppress non-firing neurons (V2's torch.where pattern)
        if spikes.sum() > 0:
            inhib = self.inhibition * spikes.sum()
            self.V = torch.where(spikes > 0, self.V, self.V - inhib)
            self.V = torch.clamp(self.V, min=0.0)

        # Soft reset
        self.V = self.V * (1.0 - spikes)

        return spikes
```

For hidden layer, `self.threshold` starts as scalar `config['threshold_hidden']` but becomes a per-neuron tensor when homeostasis adjustments begin.

### RSTDP_SNN

The full network class integrating all components:

**Methods:**
- `__init__(config)` — Creates syn1, syn2, hidden_lif, output_lif, stdp1, stdp2
- `reset()` — Resets all LIF membranes, synapse avail/fac, STDP traces, eligibility
- `forward_stdp(spike_trains)` — Runs T timesteps, updates STDP traces each step, returns output spike counts
- `apply_stdp_layer1()` — Applies accumulated unsupervised W1 updates
- `apply_rstdp_layer2(reward)` — Applies reward-gated W2 updates from eligibility
- `clamp_weights()` — Clamps W1 and W2 to [W_min, W_max]
- `apply_homeostasis()` — Synaptic scaling (both layers) + firing rate homeostasis (hidden)
- `evaluate(X, y)` — Inference loop over samples, returns accuracy
- `predict(spike_trains)` — Single sample inference, returns spike counts

---

## Stability Mechanisms

All four are mandatory. Without them, STDP is catastrophically unstable.

### 1. Multiplicative STDP (Weight-Dependent Scaling)
Built into the LTP/LTD computation:
- LTP scaled by `(W_max - W)` — closer to max → smaller increase
- LTD scaled by `(W - W_min)` — closer to min → smaller decrease

### 2. Weight Clamping
After every update: `W = torch.clamp(W, W_min=0.0, W_max=1.0)`. Safety net behind multiplicative scaling.

### 3. Synaptic Scaling (Homeostatic Plasticity)
Every `homeostasis_interval` samples (default 50):
```python
col_sums = W.sum(dim=0, keepdim=True)
W *= config['w_target_sum'] / col_sums.clamp(min=1e-8)
W = torch.clamp(W, W_min, W_max)
```
Applied to both W1 and W2. Prevents dead and dominant neurons.

### 4. Firing Rate Homeostasis (Intrinsic Plasticity)
Track per-hidden-neuron firing rate using an **exponential moving average** (decay=0.95), updated every sample — NOT reset/recomputed from scratch every N samples:
```python
# Updated every sample:
sample_rate = hidden_spike_count / T  # per-neuron, this sample
firing_rate_ema = 0.95 * firing_rate_ema + 0.05 * sample_rate

# Applied every homeostasis_interval samples:
threshold_adj = homeostasis_lr * (firing_rate_ema - target_rate)
thresholds += threshold_adj
thresholds = clamp(thresholds, threshold_min, threshold_max)
```
Hidden layer only. Target: 10% (≈2.5 spikes per T=25 presentation). The EMA provides a smooth, history-aware estimate of each neuron's activity. Ensures all 200 neurons participate.

---

## Reward Signal

### Graded Reward (default, `use_graded_reward: True`)
```python
def compute_reward(spike_counts, true_label):
    predicted = spike_counts.argmax().item()
    if predicted == true_label:
        sorted_counts = spike_counts.sort(descending=True).values
        margin = (sorted_counts[0] - sorted_counts[1]) / max(sorted_counts[0].item(), 1.0)
        return 0.5 + 0.5 * margin  # [0.5, 1.0]
    else:
        wrong_count = spike_counts[predicted].item()
        correct_count = spike_counts[true_label].item()
        margin = (wrong_count - correct_count) / max(wrong_count, 1.0)
        return -0.5 - 0.5 * margin  # [-1.0, -0.5]
```

### Reward Baseline (Variance Reduction)
```python
reward_centered = reward - reward_baseline
reward_baseline = decay * reward_baseline + (1 - decay) * reward
```
Running average with `decay=0.99`. Ensures roughly balanced positive/negative updates.

### Optional: Vesicle-Activity Weighting
When `use_vesicle_weighting: True`:
```python
activity_weight = 1.0 - syn2.get_avail()  # high for depleted synapses
weighted_eligibility = eligibility * activity_weight
W2 += lr * reward * weighted_eligibility
```
Biologically motivated — heavily-used synapses get proportionally more reinforcement.

---

## Training Loop

```python
for epoch in range(config['n_epochs']):  # 30 epochs
    perm = np.random.permutation(len(X_train))

    for sample_idx in perm:
        image = X_train[sample_idx]
        label = int(y_train[sample_idx])

        spike_trains = rate_encode(image, config['T'])
        snn.reset()
        output_spike_counts = snn.forward_stdp(spike_trains)

        prediction = output_spike_counts.argmax().item()
        reward = compute_reward(output_spike_counts, label)
        reward_centered = reward - reward_baseline
        reward_baseline = decay * reward_baseline + (1 - decay) * reward

        snn.apply_stdp_layer1()
        snn.apply_rstdp_layer2(reward_centered)
        snn.clamp_weights()

        if sample_count % config['homeostasis_interval'] == 0:
            snn.apply_homeostasis()

    train_acc = snn.evaluate(X_train, y_train)
    test_acc = snn.evaluate(X_test, y_test)
```

**Sample-by-sample.** No batching, no optimizer, no loss function. Each sample produces its own weight update via local STDP rules + global reward signal.

---

## Config Dict

```python
config = {
    # Network topology (unchanged from V1/V2)
    'T': 25, 'n_input': 64, 'n_hidden': 200, 'n_output': 10,

    # LIF neurons (unchanged from V2)
    'beta': 0.85,
    'threshold_hidden': 1.2,     # initial — adjusted per-neuron by homeostasis
    'threshold_output': 0.6,     # fixed (spiking mode, required for R-STDP)
    'inhibition_hidden': 0.3,
    'inhibition_output': 0.8,

    # Dynamic synapse (FIXED hyperparameters, not learned)
    'p_release': 0.5,
    'tau_rec': 2.5,
    'tau_fac': 2.0,
    'fac_cap': 5.0,

    # Weight initialization & bounds
    'w_init_scale': 0.08,
    'w_target_sum': 2.0,
    'W_min': 0.0,
    'W_max': 1.0,

    # STDP — Layer 1 (unsupervised)
    'A_plus_1': 0.01,
    'A_minus_1': 0.012,          # A_minus > A_plus for natural weight decay
    'tau_pre_1': 20.0,
    'tau_post_1': 20.0,
    'lr_stdp_1': 0.01,

    # STDP — Layer 2 (reward-modulated)
    'A_plus_2': 0.005,
    'A_minus_2': 0.006,
    'tau_pre_2': 20.0,
    'tau_post_2': 20.0,
    'tau_eligibility': 25.0,     # ≈ T, spans full presentation
    'lr_stdp_2': 0.005,

    # Reward signal
    'reward_baseline_decay': 0.99,
    'use_graded_reward': True,

    # Homeostasis
    'homeostasis_interval': 50,  # apply every N samples
    'target_firing_rate': 0.1,   # 10% of timesteps
    'homeostasis_lr': 0.01,
    'threshold_min': 0.5,
    'threshold_max': 3.0,

    # Vesicle-activity weighting (optional, biologically motivated)
    'use_vesicle_weighting': True,

    # Training
    'n_epochs': 30,
    'seed': 42,
}
```

---

## Notebook Cell Structure (24 cells)

| Cell | Content | Source |
|------|---------|--------|
| 1 | Markdown: V2→V3 narrative — why backprop is replaced, what R-STDP is, roadmap significance | New |
| 2 | Imports + config dict + RunSaver class | Modified from V2 |
| 3 | Data loading + `rate_encode()` + sample grid visualization | Verbatim from V2 |
| 4 | Demo: rate coding raster | Verbatim from V2 |
| 5 | `LIFLayer` (Heaviside, no surrogate) + charge-fire-reset demo | Modified from V2 |
| 6 | `DynamicResistanceSynapse` (fixed params, plain tensors) + sanity checks + dynamics viz | Modified from V2 |
| 7 | Demo: vesicle dynamics (avail, fac, p_eff over T timesteps) | Keep from V2 |
| 8 | `STDPTraces` + `STDPLayer` classes | New |
| 9 | Demo: STDP window visualization (ΔW vs Δt curve) | New |
| 10 | `RSTDP_SNN` class (full model) | New |
| 11 | `compute_reward()` + homeostasis functions | New |
| 12 | Training loop (R-STDP, 30 epochs, sample-by-sample) | New |
| 13 | Accuracy plot + results summary | Modified from V2 |
| 14 | Viz 1: Training curves (reward, accuracy, firing rates — 3 subplots) | New |
| 15 | Viz 2: Receptive fields before/after (10×10 grid, 8×8 each) | Keep from V2 |
| 16 | Viz 3: Weight distribution evolution (W1/W2 histograms at epoch 0/mid/final) | New |
| 17 | Viz 4: Output spike rasters per digit | Keep from V2 |
| 18 | Viz 5: Confusion matrix | Keep from V2 |
| 19 | Viz 6: STDP trace demo (traces + spikes over T=25 for a few neurons) | New |
| 20 | Viz 7: Eligibility trace heatmap (200×10 matrix) | New |
| 21 | Viz 8: Homeostasis (firing rates + threshold distribution) | New |
| 22 | Viz 9: Pipeline walkthrough (5-panel with vesicle depletion) | Modified from V2 |
| 23 | Ablation: reward=0 control experiment (~10 epochs) | New (critical) |
| 24 | Metrics saving (`RunSaver.finalize()`) | Keep from V2 |

---

## Metrics Schema

```python
{
    'timestamp': str,
    'final_test_accuracy': float,
    'final_train_accuracy': float,
    'training_time_seconds': float,
    'config': dict,
    'train_accuracies': [float],          # per epoch
    'test_accuracies': [float],           # per epoch
    'mean_rewards': [float],              # per epoch running avg
    'mean_firing_rates': [float],         # per epoch hidden layer avg
    'active_neuron_counts': [int],        # per epoch (firing rate > 0.01)
    'epoch_10_test_accuracy': float,       # main run accuracy at epoch 10 (fair ablation comparison)
    'ablation_accuracy_with_reward': float, # = epoch_10_test_accuracy (for clarity)
    'ablation_accuracy_without_reward': float, # reward=0 run, 10 epochs
}
```

---

## Visualizations (9 total)

| # | Title | Content | Purpose |
|---|-------|---------|---------|
| 1 | Training curves | 3 subplots: running avg reward, train/test accuracy, mean hidden firing rate | Progress tracking |
| 2 | Receptive fields | W1 columns as 8×8 grids, before and after | Proves STDP develops feature detectors |
| 3 | Weight distributions | W1/W2 histograms at epoch 0, mid, final | Shows weight evolution |
| 4 | Spike rasters | One correct sample per digit, output spikes over T=25 | Temporal coding + winner-take-all |
| 5 | Confusion matrix | 10×10, full test set | Classification diagnostic |
| 6 | STDP trace demo | Pre/post traces + spikes over T=25, few neurons | Educational — exponential decay |
| 7 | Eligibility heatmap | 200×10 matrix, one sample, end of presentation | Structure = correct output column |
| 8 | Homeostasis | Firing rates + threshold distributions over training | All 200 neurons stay active |
| 9 | Pipeline walkthrough | 5 panels: image → spikes → hidden → output → vesicle depletion | End-to-end single sample |

---

## Success Criteria

### Primary (must achieve):
1. **Test accuracy > 70%** — proves R-STDP can learn classification
2. **Receptive field structure** — W1 shows stroke/digit patterns from STDP alone
3. **Eligibility trace structure** — concentrated on correct output neuron
4. **Reward dependence** — ablation: accuracy with reward >> accuracy without reward

### Secondary (strongly desired):
5. **Test accuracy > 80%** — within striking distance of V2's 96.4%
6. **Active neurons ≥ 180/200** — homeostasis prevents dead neurons
7. **Sample efficiency** — meaningful accuracy rise within first epoch

### What success means:
70%+ accuracy with R-STDP proves the network can learn from reward without backpropagation. This is MORE important than the absolute number. V2's 96.4% was achieved by BPTT — an algorithm that cannot support interactive learning. V3's 75% (if achieved) uses an algorithm that CAN.

---

## Hyperparameter Sensitivity & Troubleshooting

R-STDP is more sensitive than surrogate gradient descent. If the model produces garbage:

| Symptom | Cause | Fix |
|---------|-------|-----|
| All weights → 0 or W_max | A_minus/A_plus ratio wrong | Adjust ratio to 1.0-1.3 range |
| Only a few hidden neurons fire | Inhibition too strong or homeostasis too slow | Reduce `inhibition_hidden` or increase `homeostasis_lr` |
| All hidden neurons fire on everything | Inhibition too weak or thresholds too low | Increase `inhibition_hidden` or `target_firing_rate` |
| Accuracy stuck at ~10% | Learning rates too low or A values too small | Try 5× larger `A_plus` and `A_minus` |
| Accuracy oscillates wildly | Learning rate too high | Reduce `lr_stdp_1` and `lr_stdp_2` by 2-5× |
| Layer 1 has structure but layer 2 doesn't learn | τ_eligibility wrong | τ_eligibility ≈ T (25) is the starting point |

---

## Ablation Control (Cell 23)

**NOT optional.** Run a second training pass with `reward = 0` for all samples. Use ~10 epochs (pragmatic choice to keep runtime reasonable — the prompt does not specify a reduced count, but running the full 30 would double total training time for a control experiment). This isolates pure unsupervised STDP from reward modulation. Expected: accuracy with reward=0 should be ≈ 30-50% (STDP learns features but can't map them to classes).

**Fair comparison:** The main training run saves its epoch-10 accuracy alongside the final epoch-30 number. The ablation comparison is epoch-10-with-reward vs epoch-10-without-reward (same number of training samples seen). Both numbers saved to metrics.json as `ablation_accuracy_with_reward` and `ablation_accuracy_without_reward`.

If accuracy at epoch 10 with reward is 65% and without reward is 35%, the reward signal is responsible for 30 percentage points of learning.
