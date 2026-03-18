# SNN V2 Notebook Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create `snn_v2_notebook.ipynb` — a 21-cell Jupyter notebook implementing the activity-dependent resistance SNN with Tsodyks-Markram short-term plasticity, sparsity regularization, and per-group learning rates.

**Architecture:** Replace V1's static `ResistanceSynapse` with `DynamicResistanceSynapse` that has per-timestep vesicle depletion/recovery and facilitation dynamics. Add sparsity loss to encourage pruning. Use per-parameter-group learning rates to compensate for attenuated gradients through sigmoid/softplus.

**Tech Stack:** Python 3.10+, PyTorch (autograd only), NumPy, Matplotlib, scikit-learn (data loading)

**Spec:** `docs/superpowers/specs/2026-03-18-snn-v2-design.md`

---

## File Structure

| File | Action | Description |
|---|---|---|
| `snn_v2_notebook.ipynb` | **Create** | 21-cell notebook — the complete deliverable |
| `CLAUDE.md` | **Modify** | Add V2 section alongside existing V1 documentation |

No other files created or modified. Everything is self-contained in the notebook.

---

## Task 1: Foundation Cells (Cells 1–4)

**Files:**
- Create: `snn_v2_notebook.ipynb` (cells 1–4)

- [ ] **Step 1: Create notebook with Cell 1 (markdown intro)**

Cell 1 is a markdown cell with the V1→V2 narrative:

```markdown
# Resistance-Gated SNN V2: Activity-Dependent Synaptic Dynamics
## From Static Resistance to Short-Term Plasticity

### What went wrong in V1

V1 achieved **94.7% test accuracy** — but the resistance mechanism did nothing. Over 50 epochs:
- Mean R₁ moved 0.299 → 0.297 (delta: −0.002)
- Mean R₂ moved 0.300 → 0.305 (delta: +0.005)

**Root cause: multiplicative redundancy.** The effective current per synapse is `spike × W × (1−R)`, which is equivalent to `spike × W_effective`. Both W and R are static per-synapse scalars — the optimizer always uses W (cleaner gradients) and ignores R.

**Design rule violated:** For a gating mechanism to be non-redundant, it must vary along a dimension that the weight does not.

### V2: Three changes that break the symmetry

**1. Activity-Dependent Resistance (Tsodyks-Markram Short-Term Plasticity)**
Replace static R with dynamic vesicle depletion/recovery and facilitation. Each spike depletes vesicles (short-term depression) and increases calcium (short-term facilitation). This creates temporal filtering that W cannot replicate — the synapse responds differently to the 1st spike vs. the 15th spike.

**2. Sparsity Pressure via Regularization**
Add a loss term that penalizes deviation from target sparsity. This forces the baseline release probability (p_base) to make pruning decisions — some synapses go to near-zero, others stay active. W controls *how strong*, p_base controls *which survive*.

**3. Separate Learning Rates**
Plasticity parameters (p_logit) get 5× higher learning rate to compensate for attenuated gradients through sigmoid. Time constants (tau_rec, tau_fac) get standard rates.

### Architecture
```
Input (64 pixels, rate-coded, T=25 timesteps)
  → DynamicResistanceSynapse(W₁, p₁, τ_rec₁, τ_fac₁): 64→200
  → LIFLayer (200 neurons, threshold=1.2, β=0.85, inhibition=0.3)
  → DynamicResistanceSynapse(W₂, p₂, τ_rec₂, τ_fac₂): 200→10
  → LIFLayer (10 neurons, threshold=0.6, β=0.85, inhibition=0.8)
  → Sum output spikes over T → cross-entropy + sparsity loss
  → BPTT with surrogate gradients
```

**Success criteria:** 90%+ accuracy with visibly active, structured plasticity parameters. The p_base histogram should be bimodal, tau heatmaps should show heterogeneity, and vesicle depletion should be visible over the 25 timesteps.
```

- [ ] **Step 2: Add Cell 2 (imports, config, RunSaver)**

Cell 2 is a code cell. The pip install line and all imports/config/RunSaver are in a single cell to match the spec's 21-cell structure:

```python
import sys
!{sys.executable} -m pip install matplotlib scikit-learn torch

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import json
import shutil
from pathlib import Path
from datetime import datetime

plt.style.use('seaborn-v0_8-whitegrid')

config = {
    # Unchanged from V1
    'T': 25,
    'n_input': 64,
    'n_hidden': 200,
    'n_output': 10,
    'beta': 0.85,
    'threshold_hidden': 1.2,
    'threshold_output': 0.6,
    'inhibition_hidden': 0.3,
    'inhibition_output': 0.8,
    'w_init_scale': 0.08,
    'w_target_sum': 2.0,
    'surrogate_beta': 25.0,
    'batch_size': 64,
    'n_epochs': 50,
    'grad_clip': 1.0,
    'seed': 42,

    # NEW: Dynamic synapse parameters
    'p_release_init': 0.5,       # initial baseline release probability
    'tau_rec_init': 2.0,         # initial recovery time constant raw value
    'tau_fac_init': 1.5,         # initial facilitation time constant raw value
    'fac_cap': 5.0,              # max facilitation multiplier

    # NEW: Sparsity regularization
    'lambda_sparse': 0.1,        # sparsity loss weight
    'target_sparsity_1': 0.6,    # fraction of syn1 connections to prune
    'target_sparsity_2': 0.5,    # fraction of syn2 connections to prune

    # NEW: Per-parameter-group learning rates
    'lr_weights': 1e-3,
    'lr_plasticity': 5e-3,       # p_logit gets higher LR
    'lr_timeconstants': 1e-3,    # tau_rec_raw, tau_fac_raw

    # KEPT for backward compat (optimizer uses per-group rates above)
    'lr': 1e-3,
}

np.random.seed(config['seed'])
torch.manual_seed(config['seed'])


class RunSaver:
    """
    Automatically saves run outputs to a timestamped folder.

    Creates: runs/YYYY-MM-DD_HH-MM-SS/
      - plots/   (PNG for each visualization cell)
      - metrics.json
      - snn_v2_notebook_TIMESTAMP.ipynb  (notebook copy)
    """
    def __init__(self, notebook_name="snn_v2_notebook"):
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_dir = Path(f"runs/{ts}")
        self.plots_dir = self.run_dir / "plots"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(exist_ok=True)
        self.notebook_name = notebook_name
        self.timestamp = ts
        print(f"Run folder created: {self.run_dir}")

    def save_figure(self, fig, name):
        """Save a matplotlib figure to the plots/ subfolder."""
        path = self.plots_dir / f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches='tight')

    def finalize(self, metrics):
        """Write metrics.json and copy notebook to run folder."""
        with open(self.run_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2,
                      default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
        nb_src = Path(f"{self.notebook_name}.ipynb")
        if nb_src.exists():
            shutil.copy(nb_src, self.run_dir / f"{self.notebook_name}_{self.timestamp}.ipynb")
        n_plots = len(list(self.plots_dir.glob("*.png")))
        print(f"\nRun saved to: {self.run_dir}")
        print(f"  {n_plots} plots")
        print(f"  metrics.json")
        print(f"  notebook copy: {self.notebook_name}_{self.timestamp}.ipynb")


run_saver = RunSaver()
print(f"\nConfiguration loaded. {len(config)} hyperparameters set.")
```

- [ ] **Step 3: Add Cell 3 (data loading)**

Cell 3 is a code cell:

```python
digits = load_digits()
X = digits.data / 16.0        # normalize to [0, 1]
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=config['seed']
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set:     {X_test.shape[0]} samples")
print(f"Input size:   {X_train.shape[1]} pixels")
print(f"Classes:      {len(np.unique(y_train))}")

# PyTorch tensors for training loop
X_train_t = torch.FloatTensor(X_train)
X_test_t  = torch.FloatTensor(X_test)
y_train_t = torch.LongTensor(y_train)
y_test_t  = torch.LongTensor(y_test)

# Sample grid
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i].reshape(8, 8), cmap='gray_r')
    ax.set_title(f'Label: {y_train[i]}')
    ax.axis('off')
plt.suptitle('Sample Training Images', fontsize=12)
plt.tight_layout()
plt.show()
print("Data loaded. Train/test tensors ready.")
```

- [ ] **Step 4: Verify cells 1–3 run without error**

Run all 3 cells top-to-bottom. Expected output: config loaded, data split printed, sample grid displayed.

- [ ] **Step 5: Commit**

```bash
git add snn_v2_notebook.ipynb
git commit -m "feat: add V2 notebook foundation cells (1-3)"
```

---

## Task 2: Unchanged Components (Cells 4–5)

**Files:**
- Modify: `snn_v2_notebook.ipynb` (add cells 4–5)

- [ ] **Step 1: Add Cell 4 (rate_encode + demo)**

Cell 4 is a code cell:

```python
def rate_encode(image, T):
    """
    Convert pixel intensities to Poisson spike trains.

    Args:
        image: array or tensor of shape (n_pixels,), values in [0, 1]
        T: number of timesteps

    Returns:
        torch.FloatTensor of shape (T, n_pixels) — binary spikes (0 or 1)
    """
    if isinstance(image, torch.Tensor):
        image_np = image.numpy()
    else:
        image_np = np.array(image)

    spikes = np.random.rand(T, len(image_np)) < image_np[np.newaxis, :]
    return torch.FloatTensor(spikes.astype(np.float32))


# Demo: encode a sample
sample_idx = 0
sample_image = X_train[sample_idx]
T = config['T']

spike_trains = rate_encode(sample_image, T)
print(f"Spike train shape: {spike_trains.shape}  (T x n_pixels)")
print(f"Mean firing rate:  {spike_trains.mean():.3f}  (expect ~ mean pixel: {sample_image.mean():.3f})")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].imshow(sample_image.reshape(8, 8), cmap='gray_r')
axes[0].set_title(f'Input Image (digit: {y_train[sample_idx]})')
axes[0].axis('off')

axes[1].spy(spike_trains.numpy().T, markersize=2, aspect='auto')
axes[1].set_xlabel('Timestep')
axes[1].set_ylabel('Pixel index')
axes[1].set_title(f'Rate-Coded Spike Trains (T={T})')

plt.tight_layout()
run_saver.save_figure(fig, "04_rate_coding_raster")
plt.show()
print("rate_encode() verified.")
```

- [ ] **Step 2: Add Cell 5 (SurrogateSpike + LIFLayer + demo)**

Cell 5 is a code cell:

```python
class SurrogateSpike(torch.autograd.Function):
    """
    Spike function with surrogate gradient.

    Forward: Heaviside step — V >= threshold -> 1.0, else 0.0
    Backward: fast sigmoid surrogate — 1 / (1 + beta*|V - theta|)^2
    """
    @staticmethod
    def forward(ctx, V, threshold, beta=25.0):
        spikes = (V >= threshold).float()
        ctx.save_for_backward(V)
        ctx.threshold = threshold
        ctx.beta = beta
        return spikes

    @staticmethod
    def backward(ctx, grad_output):
        V, = ctx.saved_tensors
        dV = ctx.beta * torch.abs(V - ctx.threshold)
        surrogate = 1.0 / (1.0 + dV) ** 2
        return grad_output * surrogate, None, None


class LIFLayer:
    """
    Leaky Integrate-and-Fire neuron layer (differentiable).

    Per-timestep dynamics:
      1. Integrate: V = beta*V + input_current
      2. Fire:      spikes = SurrogateSpike(V, threshold, beta_surrogate)
      3. Inhibit:   V[non-firing] -= n_firing * inhibition_strength  (clamp >= 0)
      4. Reset:     V = V * (1 - spikes)  (differentiable soft reset)
    """
    def __init__(self, n_neurons, threshold, inhibition_strength, beta, surrogate_beta):
        self.n_neurons = n_neurons
        self.threshold = threshold
        self.inhibition_strength = inhibition_strength
        self.beta = beta
        self.surrogate_beta = surrogate_beta
        self.V = torch.zeros(n_neurons)

    def reset(self):
        """Zero membrane potentials — call before each new sample."""
        self.V = torch.zeros(self.n_neurons)

    def step(self, input_current):
        """Process one timestep. Returns spikes: (n_neurons,) float {0.0, 1.0}."""
        self.V = self.beta * self.V + input_current
        spikes = SurrogateSpike.apply(self.V, self.threshold, self.surrogate_beta)

        n_firing = spikes.sum()
        if n_firing > 0:
            inhibition = n_firing * self.inhibition_strength
            self.V = torch.where(
                spikes > 0,
                self.V,
                torch.clamp(self.V - inhibition, min=0.0)
            )

        self.V = self.V * (1.0 - spikes)
        return spikes


# Demo: charge-fire-reset visualization
demo_layer = LIFLayer(
    n_neurons=1,
    threshold=config['threshold_hidden'],
    inhibition_strength=0.0,
    beta=config['beta'],
    surrogate_beta=config['surrogate_beta']
)

demo_input = torch.tensor([0.3])
V_history = []
spike_history = []
n_demo_steps = 80

for t in range(n_demo_steps):
    spikes = demo_layer.step(demo_input)
    V_history.append(demo_layer.V.item())
    spike_history.append(spikes.item())

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5), sharex=True)

ax1.plot(V_history, 'b-', linewidth=1.5)
ax1.axhline(y=config['threshold_hidden'], color='r', linestyle='--',
            alpha=0.7, label=f'Threshold = {config["threshold_hidden"]}')
ax1.set_ylabel('Membrane Potential V')
ax1.set_title('LIF Neuron: Charge-Fire-Reset Cycle')
ax1.legend()

spike_times = [t for t, s in enumerate(spike_history) if s > 0]
ax2.eventplot([spike_times], lineoffsets=0, linelengths=0.8, color='black')
ax2.set_xlabel('Timestep')
ax2.set_ylabel('Spikes')
ax2.set_yticks([])
ax2.set_title(f'Output Spikes ({len(spike_times)} in {n_demo_steps} steps)')

plt.tight_layout()
run_saver.save_figure(fig, "05_lif_demo")
plt.show()
print(f"LIF demo: {len(spike_times)} spikes in {n_demo_steps} timesteps.")
```

- [ ] **Step 3: Verify cells 4–5 run**

Run cells 4–5. Expected: rate coding raster plot, LIF charge-fire-reset demo plot.

- [ ] **Step 4: Commit**

```bash
git add snn_v2_notebook.ipynb
git commit -m "feat: add rate_encode and SurrogateSpike+LIF cells (4-5)"
```

---

## Task 3: DynamicResistanceSynapse (Cell 6)

**Files:**
- Modify: `snn_v2_notebook.ipynb` (add cell 6)

This is the core new component. The entire V2 architecture change lives here.

- [ ] **Step 1: Add Cell 6 (DynamicResistanceSynapse + sanity checks)**

Cell 6 is a code cell:

```python
class DynamicResistanceSynapse:
    """
    Synapse with activity-dependent resistance (Tsodyks-Markram short-term plasticity).

    Learnable parameters (all via nn.Parameter):
      W[i,j]           - static weight (connection strength), kept >= 0
      p_logit[i,j]     - baseline release probability (sigmoid -> [0, 1])
      tau_rec_raw[i,j]  - vesicle recovery time constant (softplus -> positive)
      tau_fac_raw[i,j]  - facilitation decay time constant (softplus -> positive)

    Dynamic state (reset between samples, NOT parameters):
      avail[i,j]  - vesicle availability, starts at 1.0 each sample
      fac[i,j]    - facilitation variable, starts at 1.0 each sample

    Per-timestep dynamics:
      1. p_eff = clamp(p_base * fac, 0, 1)
      2. Gate: Bernoulli(p_eff) + STE during training, p_eff during eval
      3. current = sum_i spike_i * W[i,j] * avail[i,j] * gate[i,j]
      4. Depression: where pre spiked, avail *= (1 - p_eff)
      5. Recovery:  avail += (1 - avail) / tau_rec
      6. Facilitation: where pre spiked, fac += p_base * (1 - fac/fac_cap)
      7. Facilitation decay: fac -= (fac - 1) / tau_fac
    """

    def __init__(self, n_pre, n_post, config):
        # Weight init: abs(randn) * scale, then column-normalize to target_sum
        W_init = torch.abs(torch.randn(n_pre, n_post)) * config['w_init_scale']
        col_sums = W_init.sum(dim=0, keepdim=True).clamp(min=1e-8)
        W_init = W_init / col_sums * config['w_target_sum']
        self.W = nn.Parameter(W_init)

        # Baseline release probability: sigmoid(p_logit) ~ p_release_init
        # Inverse sigmoid: logit = log(p / (1 - p))
        p_init = config['p_release_init']
        logit_val = float(torch.log(torch.tensor(p_init / (1.0 - p_init))))
        self.p_logit = nn.Parameter(torch.full((n_pre, n_post), logit_val))

        # Time constants via softplus: tau = softplus(raw) + 0.5
        self.tau_rec_raw = nn.Parameter(torch.full((n_pre, n_post), config['tau_rec_init']))
        self.tau_fac_raw = nn.Parameter(torch.full((n_pre, n_post), config['tau_fac_init']))

        self.fac_cap = config['fac_cap']
        self.n_pre = n_pre
        self.n_post = n_post

        # Dynamic state (reset per sample)
        self.avail = torch.ones(n_pre, n_post)
        self.fac = torch.ones(n_pre, n_post)

        # Recording buffers for visualization
        self._avail_history = []
        self._fac_history = []

    def p_base(self):
        """Baseline release probability, constrained to (0, 1) via sigmoid."""
        return torch.sigmoid(self.p_logit)

    def tau_rec(self):
        """Vesicle recovery time constant, positive via softplus + 0.5."""
        return F.softplus(self.tau_rec_raw) + 0.5

    def tau_fac(self):
        """Facilitation decay time constant, positive via softplus + 0.5."""
        return F.softplus(self.tau_fac_raw) + 0.5

    def reset(self):
        """Reset dynamic state for a new sample. Call before timestep loop."""
        self.avail = torch.ones(self.n_pre, self.n_post)
        self.fac = torch.ones(self.n_pre, self.n_post)
        self._avail_history = []
        self._fac_history = []

    def forward(self, pre_spikes, training=True, record=False):
        """
        Compute post-synaptic current for one timestep with dynamic plasticity.

        Args:
            pre_spikes: (n_pre,) float tensor of binary spikes
            training:   True = stochastic STE gate; False = deterministic
            record:     True = store avail/fac snapshots for visualization

        Returns:
            current: (n_post,) float tensor
        """
        pb = self.p_base()
        p_eff = torch.clamp(pb * self.fac, 0.0, 1.0)

        if training:
            gate_sample = (torch.rand_like(p_eff) < p_eff).float()
            gate = gate_sample - p_eff.detach() + p_eff  # STE
        else:
            gate = p_eff

        spike_mask = pre_spikes.unsqueeze(-1)  # (n_pre, 1)
        current = (spike_mask * self.W * self.avail * gate).sum(dim=0)

        # Update dynamics AFTER current computation
        depletion = spike_mask * p_eff
        self.avail = self.avail * (1.0 - depletion)
        self.avail = self.avail + (1.0 - self.avail) / self.tau_rec()

        fac_increase = spike_mask * pb * (1.0 - self.fac / self.fac_cap)
        self.fac = self.fac + fac_increase
        self.fac = self.fac - (self.fac - 1.0) / self.tau_fac()

        if record:
            self._avail_history.append(self.avail.detach().clone())
            self._fac_history.append(self.fac.detach().clone())

        return current

    def mean_p(self):
        """Return (mean_p_base, mean_tau_rec, mean_tau_fac) for logging."""
        return (
            self.p_base().mean().item(),
            self.tau_rec().mean().item(),
            self.tau_fac().mean().item(),
        )


# ── Sanity Checks ──────────────────────────────────────────
print("=== DynamicResistanceSynapse Sanity Checks ===\n")
syn_test = DynamicResistanceSynapse(n_pre=64, n_post=200, config=config)

print(f"W shape:           {syn_test.W.shape}")           # (64, 200)
print(f"p_logit shape:     {syn_test.p_logit.shape}")     # (64, 200)
print(f"tau_rec_raw shape: {syn_test.tau_rec_raw.shape}") # (64, 200)
print(f"tau_fac_raw shape: {syn_test.tau_fac_raw.shape}") # (64, 200)

p_mean, tr_mean, tf_mean = syn_test.mean_p()
print(f"\nMean p_base (init): {p_mean:.4f}  (expect ~{config['p_release_init']})")
print(f"Mean tau_rec (init): {tr_mean:.4f}")
print(f"Mean tau_fac (init): {tf_mean:.4f}")

# Column-sum check
w_col_sums = syn_test.W.detach().sum(dim=0)
print(f"\nW column sums — mean: {w_col_sums.mean():.3f}, "
      f"std: {w_col_sums.std():.4f}  (target: {config['w_target_sum']})")

# Test forward pass
test_spikes = (torch.rand(64) > 0.5).float()
syn_test.reset()
current = syn_test.forward(test_spikes, training=True)
print(f"\nForward pass output shape: {current.shape}")  # (200,)
print(f"Current range: [{current.min().item():.3f}, {current.max().item():.3f}]")

# Test that avail depletes after spiking
avail_before = syn_test.avail.mean().item()
_ = syn_test.forward(test_spikes, training=False)
avail_after = syn_test.avail.mean().item()
print(f"\nAvail mean — before 2nd step: {avail_before:.4f}, after: {avail_after:.4f}")
print(f"Depletion visible: {avail_after < avail_before}")

# Test recording mode
syn_test.reset()
_ = syn_test.forward(test_spikes, training=False, record=True)
_ = syn_test.forward(test_spikes, training=False, record=True)
print(f"\nRecording: {len(syn_test._avail_history)} avail snapshots, "
      f"{len(syn_test._fac_history)} fac snapshots")

# Gradient check
syn_test.reset()
test_spikes_grad = (torch.rand(64) > 0.5).float()
current = syn_test.forward(test_spikes_grad, training=True)
loss = current.sum()
loss.backward()
print(f"\nGradients flow:")
print(f"  W.grad is not None:           {syn_test.W.grad is not None}")
print(f"  p_logit.grad is not None:     {syn_test.p_logit.grad is not None}")
print(f"  tau_rec_raw.grad is not None: {syn_test.tau_rec_raw.grad is not None}")
print(f"  tau_fac_raw.grad is not None: {syn_test.tau_fac_raw.grad is not None}")

# Quick visualization of synapse dynamics over timesteps
syn_viz = DynamicResistanceSynapse(n_pre=4, n_post=2, config=config)
syn_viz.reset()
spikes_on = torch.tensor([1.0, 1.0, 0.0, 0.0])  # 2 active, 2 silent

avail_trace = []
fac_trace = []
for t in range(25):
    _ = syn_viz.forward(spikes_on, training=False, record=True)
    avail_trace.append(syn_viz.avail[0, 0].item())  # active synapse
    fac_trace.append(syn_viz.fac[0, 0].item())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(avail_trace, 'b-o', markersize=3)
ax1.set_xlabel('Timestep')
ax1.set_ylabel('Vesicle Availability')
ax1.set_title('Short-Term Depression\n(active synapse depletes)')
ax1.set_ylim(0, 1.1)

ax2.plot(fac_trace, 'r-o', markersize=3)
ax2.set_xlabel('Timestep')
ax2.set_ylabel('Facilitation Level')
ax2.set_title('Short-Term Facilitation\n(calcium buildup on repeated firing)')

plt.suptitle('DynamicResistanceSynapse — Temporal Dynamics Demo', fontsize=12)
plt.tight_layout()
run_saver.save_figure(fig, "06_dynamic_synapse")
plt.show()
print("\nDynamicResistanceSynapse verified.")
```

- [ ] **Step 2: Run Cell 6 and verify**

Expected outputs:
- Shape checks pass (64x200 for all param tensors)
- p_base init ~0.5
- Avail depletes after second forward pass
- All 4 gradient tensors are not None
- Depression/facilitation plot shows depletion (avail drops) and facilitation (fac rises)

- [ ] **Step 3: Commit**

```bash
git add snn_v2_notebook.ipynb
git commit -m "feat: add DynamicResistanceSynapse with Tsodyks-Markram dynamics (cell 6)"
```

---

## Task 4: Surrogate Viz + Sparsity Loss (Cells 7–8)

**Files:**
- Modify: `snn_v2_notebook.ipynb` (add cells 7–8)

- [ ] **Step 1: Add Cell 7 (surrogate gradient curve — unchanged from V1)**

Cell 7 is a code cell:

```python
# Educational visualization: why surrogate gradients work
V_range = torch.linspace(-2.5, 2.5, 600)
threshold = 0.0   # center at 0 for clarity
beta = config['surrogate_beta']

# Forward: Heaviside
heaviside = (V_range >= threshold).float()

# Backward: fast sigmoid surrogate gradient
dV = beta * torch.abs(V_range - threshold)
surrogate = 1.0 / (1.0 + dV) ** 2

# For context: sigmoid approximation
sigmoid_approx = torch.sigmoid(beta * (V_range - threshold))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(V_range.numpy(), heaviside.numpy(), 'b-', linewidth=2.5,
             label='Heaviside (true forward pass)')
axes[0].plot(V_range.numpy(), sigmoid_approx.numpy(), 'r--', linewidth=1.5,
             alpha=0.6, label=f'Sigmoid (beta={beta}) — for reference')
axes[0].axvline(x=threshold, color='gray', linestyle=':', alpha=0.5, label='Threshold')
axes[0].set_xlabel('Membrane Potential V')
axes[0].set_ylabel('Spike output f(V)')
axes[0].set_title('Forward Pass\nHeaviside step (not differentiable)')
axes[0].legend(fontsize=9)
axes[0].set_ylim(-0.1, 1.2)

axes[1].plot(V_range.numpy(), surrogate.numpy(), 'g-', linewidth=2.5,
             label=f'Fast sigmoid surrogate (beta={beta})')
axes[1].fill_between(V_range.numpy(), surrogate.numpy(), alpha=0.15, color='green')
axes[1].axvline(x=threshold, color='gray', linestyle=':', alpha=0.5, label='Threshold')
axes[1].set_xlabel('Membrane Potential V')
axes[1].set_ylabel('Surrogate gradient g(V)')
axes[1].set_title(f'Backward Pass (BPTT)\nSurrogate: 1 / (1 + {beta}*|V-theta|)^2')
axes[1].legend(fontsize=9)
axes[1].set_ylim(-0.05, 1.1)

plt.suptitle('Surrogate Gradient Learning: Real spikes forward, smooth gradients backward',
             fontsize=12, y=1.02)
plt.tight_layout()
run_saver.save_figure(fig, "07_surrogate_gradient_curve")
plt.show()

print(f"Peak gradient = 1.0 at V = threshold")
print(f"At V = threshold +/- 0.1: gradient = {1.0 / (1.0 + beta * 0.1)**2:.3f}")
```

- [ ] **Step 2: Add Cell 8 (sparsity_loss + loss/optimizer explanation)**

Cell 8 is a code cell:

```python
def sparsity_loss(synapse, target_sparsity):
    """
    Penalize deviation from target sparsity.

    target_sparsity: fraction of connections that should be OFF (low p_base).
    e.g., 0.6 means only 40% of synapses should be reliably active.
    """
    p = synapse.p_base()  # (n_pre, n_post)
    active_frac = p.mean()
    target_active = 1.0 - target_sparsity
    return (active_frac - target_active) ** 2


print("=== Loss Function + Optimizer Setup ===\n")
print("Task loss:    cross-entropy on output spike counts (summed over T=25)")
print("Sparsity loss: (mean_p_base - target_active)^2 per synapse layer")
print(f"Total loss:   task_loss + {config['lambda_sparse']} * (sparse_syn1 + sparse_syn2)\n")

print("Optimizer: Adam with per-parameter-group learning rates:")
print(f"  Weights (W):        lr = {config['lr_weights']}")
print(f"  Plasticity (p):     lr = {config['lr_plasticity']}  (5x higher)")
print(f"  Time constants (tau): lr = {config['lr_timeconstants']}\n")

# Verify sparsity loss computation
syn_test2 = DynamicResistanceSynapse(n_pre=10, n_post=5, config=config)
sl = sparsity_loss(syn_test2, target_sparsity=0.6)
print(f"Sparsity loss at init (p_base~0.5, target_active=0.4): {sl.item():.4f}")
print(f"  Expected: (0.5 - 0.4)^2 = {(0.5 - 0.4)**2:.4f}")

# Verify gradient flows through sparsity loss
sl.backward()
print(f"  p_logit.grad is not None: {syn_test2.p_logit.grad is not None}")
print(f"\nGradient clipping: max_norm={config['grad_clip']}")
print(f"Post-step: W.clamp_(min=0)  (keep weights non-negative)")
```

- [ ] **Step 3: Run cells 7–8 and verify**

Expected: surrogate gradient plot, sparsity loss = 0.01 at init, gradients flow.

- [ ] **Step 4: Commit**

```bash
git add snn_v2_notebook.ipynb
git commit -m "feat: add surrogate viz and sparsity loss function (cells 7-8)"
```

---

## Task 5: DynamicResistanceSNN Class (Cell 9)

**Files:**
- Modify: `snn_v2_notebook.ipynb` (add cell 9)

- [ ] **Step 1: Add Cell 9 (DynamicResistanceSNN class)**

Cell 9 is a code cell:

```python
class DynamicResistanceSNN:
    """
    Full Dynamic Resistance-Gated Spiking Neural Network (V2).

    Architecture:
      Input (64)
        -> DynamicResistanceSynapse(W1, p1, tau_rec1, tau_fac1): 64 -> 200
        -> LIFLayer(200 neurons, threshold=1.2, inhibition=0.3)
        -> DynamicResistanceSynapse(W2, p2, tau_rec2, tau_fac2): 200 -> 10
        -> LIFLayer(10 neurons, threshold=0.6, inhibition=0.8)
        -> sum spikes over T

    V2 changes from V1:
      - DynamicResistanceSynapse replaces ResistanceSynapse
      - syn.reset() called before timestep loop (resets avail/fac)
      - optimizer_param_groups() returns per-group LR dict
    """

    def __init__(self, config):
        self.config = config
        n_in  = config['n_input']
        n_h   = config['n_hidden']
        n_out = config['n_output']

        self.syn1 = DynamicResistanceSynapse(n_in, n_h, config)
        self.syn2 = DynamicResistanceSynapse(n_h, n_out, config)

        self.hidden = LIFLayer(
            n_neurons=n_h,
            threshold=config['threshold_hidden'],
            inhibition_strength=config['inhibition_hidden'],
            beta=config['beta'],
            surrogate_beta=config['surrogate_beta']
        )
        self.output = LIFLayer(
            n_neurons=n_out,
            threshold=config['threshold_output'],
            inhibition_strength=config['inhibition_output'],
            beta=config['beta'],
            surrogate_beta=config['surrogate_beta']
        )

    def forward(self, spike_trains, training=True, record=False):
        """
        Process a full spike-train sequence.

        Args:
            spike_trains: (T, n_input) float tensor
            training: True = stochastic STE; False = deterministic
            record: True = store avail/fac snapshots in synapses

        Returns:
            output_spike_counts: (n_output,) summed spikes over T
        """
        self.hidden.reset()
        self.output.reset()
        self.syn1.reset()
        self.syn2.reset()

        output_total = torch.zeros(self.config['n_output'])
        self._last_hidden = []
        self._last_output = []

        for t in range(spike_trains.shape[0]):
            inp = spike_trains[t]

            hidden_current = self.syn1.forward(inp, training=training, record=record)
            hidden_spikes = self.hidden.step(hidden_current)

            output_current = self.syn2.forward(hidden_spikes, training=training, record=record)
            output_spikes = self.output.step(output_current)

            output_total = output_total + output_spikes
            self._last_hidden.append(hidden_spikes.detach().numpy())
            self._last_output.append(output_spikes.detach().numpy())

        return output_total

    def predict(self, image):
        """Predict digit class for one image (no gradient)."""
        spike_trains = rate_encode(image, self.config['T'])
        with torch.no_grad():
            counts = self.forward(spike_trains, training=False)
        return int(counts.argmax().item())

    def evaluate(self, X, y):
        """Return accuracy fraction on dataset arrays."""
        correct = sum(self.predict(X[i]) == int(y[i]) for i in range(len(y)))
        return correct / len(y)

    def optimizer_param_groups(self):
        """Return parameter groups with per-group learning rates for Adam."""
        return [
            {'params': [self.syn1.W, self.syn2.W],
             'lr': self.config['lr_weights']},
            {'params': [self.syn1.p_logit, self.syn2.p_logit],
             'lr': self.config['lr_plasticity']},
            {'params': [self.syn1.tau_rec_raw, self.syn2.tau_rec_raw],
             'lr': self.config['lr_timeconstants']},
            {'params': [self.syn1.tau_fac_raw, self.syn2.tau_fac_raw],
             'lr': self.config['lr_timeconstants']},
        ]

    def all_params(self):
        """Flat list of all learnable parameters (for grad clipping)."""
        return [
            self.syn1.W, self.syn1.p_logit, self.syn1.tau_rec_raw, self.syn1.tau_fac_raw,
            self.syn2.W, self.syn2.p_logit, self.syn2.tau_rec_raw, self.syn2.tau_fac_raw,
        ]


# Instantiate
snn = DynamicResistanceSNN(config)

# Save initial W1 for Viz 2
W1_initial = snn.syn1.W.detach().clone().numpy()

# Sanity checks
test_st = rate_encode(X_train[0], config['T'])

with torch.no_grad():
    counts = snn.forward(test_st, training=False)

print(f"Forward pass output shape:  {counts.shape}")
print(f"Output spike counts:        {counts.detach().numpy().astype(int)}")
print(f"Predicted:  {counts.argmax().item()}  (true: {y_train[0]})")
print(f"\nInitial test accuracy: {snn.evaluate(X_test, y_test):.1%}  (expect ~10%)")
print(f"W1_initial saved. Shape: {W1_initial.shape}")

# Verify param groups
groups = snn.optimizer_param_groups()
total_params = sum(sum(p.numel() for p in g['params']) for g in groups)
print(f"\nOptimizer: {len(groups)} param groups, {total_params:,} total parameters")
for i, g in enumerate(groups):
    n = sum(p.numel() for p in g['params'])
    print(f"  Group {i}: {n:>8,} params, lr={g['lr']}")
```

- [ ] **Step 2: Run Cell 9 and verify**

Expected: forward pass produces (10,) output, initial accuracy ~10%, 4 param groups printed.

- [ ] **Step 3: Commit**

```bash
git add snn_v2_notebook.ipynb
git commit -m "feat: add DynamicResistanceSNN class (cell 9)"
```

---

## Task 6: Training Loop + Results (Cells 10–11)

**Files:**
- Modify: `snn_v2_notebook.ipynb` (add cells 10–11)

- [ ] **Step 1: Add Cell 10 (training loop)**

Cell 10 is a code cell. Note: sparsity loss logged per epoch is from the last batch (not epoch-averaged) for simplicity. The fallback plan (if p_base doesn't move: increase lambda_sparse to 0.5, then 1.0; if still dead, replace Bernoulli with deterministic gate) is documented in the spec.

```python
# ═══════════════════════════════════════════════════════════════
# V2 SURROGATE GRADIENT TRAINING
# 50 epochs, batch_size=64, per-group learning rates
# Activity-dependent resistance + sparsity regularization
# ═══════════════════════════════════════════════════════════════

optimizer = torch.optim.Adam(snn.optimizer_param_groups())

train_accuracies = []
test_accuracies  = []
epoch_losses     = []
mean_p1_history  = []
mean_p2_history  = []
mean_tau_rec1_history = []
mean_tau_rec2_history = []
mean_tau_fac1_history = []
mean_tau_fac2_history = []
sparsity_loss_history = []

print("Starting V2 training...")
print(f"{'Ep':>4} {'Loss':>7} {'Train%':>7} {'Test%':>7} "
      f"{'p1':>6} {'p2':>6} {'tr1':>6} {'tr2':>6} {'tf1':>6} {'tf2':>6} {'Sparse':>7}")
print("-" * 82)

t0 = time.time()

for epoch in range(config['n_epochs']):
    perm   = torch.randperm(len(X_train_t))
    X_shuf = X_train_t[perm]
    y_shuf = y_train_t[perm]
    batch_losses = []

    for bs in range(0, len(X_shuf), config['batch_size']):
        bX = X_shuf[bs : bs + config['batch_size']]
        by = y_shuf[bs : bs + config['batch_size']]

        optimizer.zero_grad()

        # Process each sample in batch
        losses = []
        for i in range(len(bX)):
            st     = rate_encode(bX[i], config['T'])
            counts = snn.forward(st, training=True)
            loss   = F.cross_entropy(counts.unsqueeze(0), by[i].unsqueeze(0))
            losses.append(loss)

        # Task loss + sparsity regularization
        task_loss = torch.stack(losses).mean()
        sparse = (sparsity_loss(snn.syn1, config['target_sparsity_1']) +
                  sparsity_loss(snn.syn2, config['target_sparsity_2']))
        total_loss = task_loss + config['lambda_sparse'] * sparse
        total_loss.backward()

        # Gradient clipping for BPTT stability
        torch.nn.utils.clip_grad_norm_(snn.all_params(),
                                        max_norm=config['grad_clip'])
        optimizer.step()

        # Keep weights non-negative
        with torch.no_grad():
            snn.syn1.W.clamp_(min=0.0)
            snn.syn2.W.clamp_(min=0.0)

        batch_losses.append(task_loss.item())

    # Epoch metrics
    avg_loss  = float(np.mean(batch_losses))
    train_acc = snn.evaluate(X_train, y_train)
    test_acc  = snn.evaluate(X_test, y_test)
    p1, tr1, tf1 = snn.syn1.mean_p()
    p2, tr2, tf2 = snn.syn2.mean_p()
    sp = sparse.item()

    train_accuracies.append(train_acc)
    test_accuracies.append(test_acc)
    epoch_losses.append(avg_loss)
    mean_p1_history.append(p1)
    mean_p2_history.append(p2)
    mean_tau_rec1_history.append(tr1)
    mean_tau_rec2_history.append(tr2)
    mean_tau_fac1_history.append(tf1)
    mean_tau_fac2_history.append(tf2)
    sparsity_loss_history.append(sp)

    print(f"{epoch+1:>4} {avg_loss:>7.4f} {train_acc:>6.1%} {test_acc:>6.1%} "
          f"{p1:>6.3f} {p2:>6.3f} {tr1:>6.2f} {tr2:>6.2f} {tf1:>6.2f} {tf2:>6.2f} "
          f"{sp:>7.4f}")

training_time = time.time() - t0
print(f"\nDone! {training_time:.0f}s  ({training_time/60:.1f} min)")
```

- [ ] **Step 2: Add Cell 11 (results summary + accuracy plot)**

Cell 11 is a code cell:

```python
final_train_acc = train_accuracies[-1]
final_test_acc  = test_accuracies[-1]

print("=" * 50)
print("V2 FINAL RESULTS")
print("=" * 50)
print(f"Train accuracy:  {final_train_acc:.1%}")
print(f"Test  accuracy:  {final_test_acc:.1%}")
print(f"Training time:   {training_time:.0f}s  ({training_time/60:.1f} min)")
print()

# Check plasticity activity
p1_delta = abs(mean_p1_history[-1] - mean_p1_history[0])
p2_delta = abs(mean_p2_history[-1] - mean_p2_history[0])
print(f"p_base movement — syn1: {p1_delta:.4f}, syn2: {p2_delta:.4f}")
if p1_delta > 0.01 or p2_delta > 0.01:
    print("  Plasticity is ACTIVE (p_base moved > 0.01)")
else:
    print("  WARNING: p_base barely moved. Consider increasing lambda_sparse.")
print()

if final_test_acc >= 0.90:
    tier = "Excellent — V2 target achieved with active plasticity!"
elif final_test_acc >= 0.85:
    tier = "Good — acceptable accuracy with working plasticity"
elif final_test_acc >= 0.70:
    tier = "Moderate — check if plasticity parameters are structured"
else:
    tier = "Below target — check fallback plan in spec"

print(f"Status: {tier}")

# Quick accuracy curve
epochs_arr = np.arange(1, len(train_accuracies) + 1)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(epochs_arr, [a * 100 for a in train_accuracies], 'b-o', markersize=3, label='Train')
ax.plot(epochs_arr, [a * 100 for a in test_accuracies], 'r-o', markersize=3, label='Test')
ax.axhline(y=90, color='green', linestyle='--', alpha=0.7, label='V2 Target (90%)')
ax.axhline(y=85, color='gray', linestyle='--', alpha=0.5, label='Acceptable (85%)')
ax.set_xlabel('Epoch')
ax.set_ylabel('Accuracy (%)')
ax.set_title(f'V2 Dynamic Resistance SNN — Final Test: {final_test_acc:.1%}')
ax.legend()
plt.tight_layout()
run_saver.save_figure(fig, "11_accuracy_plot")
plt.show()
```

- [ ] **Step 3: Run cells 10–11**

This is the long step (~50-70 min). Expected: training progresses, p_base values change over epochs, accuracy reaches 85%+.

- [ ] **Step 4: Commit**

```bash
git add snn_v2_notebook.ipynb
git commit -m "feat: add V2 training loop and results summary (cells 10-11)"
```

---

## Task 7: Visualizations 1–2 (Cells 12–13)

**Files:**
- Modify: `snn_v2_notebook.ipynb` (add cells 12–13)

- [ ] **Step 1: Add Cell 12 (Viz 1 — training curves, 2 rows x 3 cols)**

Cell 12 is a code cell:

```python
epochs_arr = np.arange(1, len(epoch_losses) + 1)

fig, axes = plt.subplots(2, 3, figsize=(18, 9))

# Row 1: Loss, Accuracy, Sparsity Loss
axes[0, 0].plot(epochs_arr, epoch_losses, color='purple', linewidth=2)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Cross-Entropy Loss')
axes[0, 0].set_title('Task Loss')

axes[0, 1].plot(epochs_arr, [a * 100 for a in train_accuracies],
                'b-', linewidth=2, label='Train')
axes[0, 1].plot(epochs_arr, [a * 100 for a in test_accuracies],
                'r-', linewidth=2, label='Test')
axes[0, 1].axhline(y=90, color='green', linestyle='--', alpha=0.5, label='Target (90%)')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy (%)')
axes[0, 1].set_title('Train / Test Accuracy')
axes[0, 1].legend()

axes[0, 2].plot(epochs_arr, sparsity_loss_history, color='orange', linewidth=2)
axes[0, 2].set_xlabel('Epoch')
axes[0, 2].set_ylabel('Sparsity Loss')
axes[0, 2].set_title('Sparsity Regularization')

# Row 2: p_base evolution, tau_rec evolution, tau_fac evolution
axes[1, 0].plot(epochs_arr, mean_p1_history, 'b-', linewidth=2,
                label='p_base1 (input->hidden)')
axes[1, 0].plot(epochs_arr, mean_p2_history, 'r-', linewidth=2,
                label='p_base2 (hidden->output)')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Mean p_base')
axes[1, 0].set_title('Baseline Release Probability')
axes[1, 0].set_ylim(0, 1)
axes[1, 0].legend()

axes[1, 1].plot(epochs_arr, mean_tau_rec1_history, 'b-', linewidth=2,
                label='tau_rec1')
axes[1, 1].plot(epochs_arr, mean_tau_rec2_history, 'r-', linewidth=2,
                label='tau_rec2')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Mean tau_rec')
axes[1, 1].set_title('Recovery Time Constant')
axes[1, 1].legend()

axes[1, 2].plot(epochs_arr, mean_tau_fac1_history, 'b-', linewidth=2,
                label='tau_fac1')
axes[1, 2].plot(epochs_arr, mean_tau_fac2_history, 'r-', linewidth=2,
                label='tau_fac2')
axes[1, 2].set_xlabel('Epoch')
axes[1, 2].set_ylabel('Mean tau_fac')
axes[1, 2].set_title('Facilitation Time Constant')
axes[1, 2].legend()

plt.suptitle('Viz 1: V2 Training Curves — Dynamic Resistance Parameters', fontsize=13)
plt.tight_layout()
run_saver.save_figure(fig, "12_viz1_training_curves")
plt.show()
```

- [ ] **Step 2: Add Cell 13 (Viz 2 — receptive fields)**

Cell 13 is a code cell:

```python
def visualize_receptive_fields(W, title, n_show=100, img_shape=(8, 8)):
    """Show W1 columns as receptive fields (what each hidden neuron responds to)."""
    n_cols    = min(n_show, W.shape[1])
    grid_size = int(np.ceil(np.sqrt(n_cols)))
    vmax      = np.abs(W[:, :n_cols]).max()

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    for i, ax in enumerate(axes.flat):
        if i < n_cols:
            rf = W[:, i].reshape(img_shape)
            ax.imshow(rf, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        ax.axis('off')
    plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    return fig


W1_trained = snn.syn1.W.detach().clone().numpy()

fig_before = visualize_receptive_fields(
    W1_initial,
    'Viz 2a: W1 Receptive Fields — Before Training (random init)',
    n_show=100
)
run_saver.save_figure(fig_before, "13_viz2_receptive_fields_before")
plt.show()

fig_after = visualize_receptive_fields(
    W1_trained,
    'Viz 2b: W1 Receptive Fields — After Training (digit/stroke detectors)',
    n_show=100
)
run_saver.save_figure(fig_after, "13_viz2_receptive_fields_after")
plt.show()

print(f"W1_initial range: [{W1_initial.min():.3f}, {W1_initial.max():.3f}]")
print(f"W1_trained range: [{W1_trained.min():.3f}, {W1_trained.max():.3f}]")
```

- [ ] **Step 3: Run cells 12–13 and verify**

Expected: 2x3 training curves grid (row 2 shows p_base/tau movement), receptive field grids.

- [ ] **Step 4: Commit**

```bash
git add snn_v2_notebook.ipynb
git commit -m "feat: add training curves and receptive field visualizations (cells 12-13)"
```

---

## Task 8: Visualizations 3–6 (Cells 14–16)

**Files:**
- Modify: `snn_v2_notebook.ipynb` (add cells 14–16)

- [ ] **Step 1: Add Cell 14 (Viz 3 — parameter heatmaps)**

Cell 14 is a code cell:

```python
# ── Viz 3: Parameter Heatmaps (replaces V1 resistance heatmaps) ──

p1 = snn.syn1.p_base().detach().numpy()     # (64, 200)
p2 = snn.syn2.p_base().detach().numpy()     # (200, 10)
tr1 = snn.syn1.tau_rec().detach().numpy()   # (64, 200)
tr2 = snn.syn2.tau_rec().detach().numpy()   # (200, 10)
tf1 = snn.syn1.tau_fac().detach().numpy()   # (64, 200)
tf2 = snn.syn2.tau_fac().detach().numpy()   # (200, 10)

fig, axes = plt.subplots(3, 2, figsize=(16, 15))

# Row 1: p_base
im = axes[0, 0].imshow(p1, aspect='auto', cmap='hot', vmin=0, vmax=1)
axes[0, 0].set_title(f'p_base1 ({p1.shape[0]}x{p1.shape[1]}) — Input->Hidden')
axes[0, 0].set_xlabel('Hidden neuron')
axes[0, 0].set_ylabel('Input pixel')
plt.colorbar(im, ax=axes[0, 0])

im = axes[0, 1].imshow(p2, aspect='auto', cmap='hot', vmin=0, vmax=1)
axes[0, 1].set_title(f'p_base2 ({p2.shape[0]}x{p2.shape[1]}) — Hidden->Output')
axes[0, 1].set_xlabel('Output neuron (digit 0-9)')
axes[0, 1].set_ylabel('Hidden neuron')
axes[0, 1].set_xticks(range(10))
plt.colorbar(im, ax=axes[0, 1])

# Row 2: tau_rec
im = axes[1, 0].imshow(tr1, aspect='auto', cmap='viridis')
axes[1, 0].set_title(f'tau_rec1 — Recovery Time Constant')
axes[1, 0].set_xlabel('Hidden neuron')
axes[1, 0].set_ylabel('Input pixel')
plt.colorbar(im, ax=axes[1, 0])

im = axes[1, 1].imshow(tr2, aspect='auto', cmap='viridis')
axes[1, 1].set_title(f'tau_rec2 — Recovery Time Constant')
axes[1, 1].set_xlabel('Output neuron (digit 0-9)')
axes[1, 1].set_ylabel('Hidden neuron')
axes[1, 1].set_xticks(range(10))
plt.colorbar(im, ax=axes[1, 1])

# Row 3: tau_fac
im = axes[2, 0].imshow(tf1, aspect='auto', cmap='plasma')
axes[2, 0].set_title(f'tau_fac1 — Facilitation Time Constant')
axes[2, 0].set_xlabel('Hidden neuron')
axes[2, 0].set_ylabel('Input pixel')
plt.colorbar(im, ax=axes[2, 0])

im = axes[2, 1].imshow(tf2, aspect='auto', cmap='plasma')
axes[2, 1].set_title(f'tau_fac2 — Facilitation Time Constant')
axes[2, 1].set_xlabel('Output neuron (digit 0-9)')
axes[2, 1].set_ylabel('Hidden neuron')
axes[2, 1].set_xticks(range(10))
plt.colorbar(im, ax=axes[2, 1])

plt.suptitle('Viz 3: Parameter Heatmaps — Should Show NON-Uniform Structure', fontsize=13)
plt.tight_layout()
run_saver.save_figure(fig, "14_viz3_parameter_heatmaps")
plt.show()

print(f"p_base1 — mean: {p1.mean():.3f}, std: {p1.std():.3f}")
print(f"p_base2 — mean: {p2.mean():.3f}, std: {p2.std():.3f}")
print(f"tau_rec1 — mean: {tr1.mean():.2f}, std: {tr1.std():.3f}")
print(f"tau_rec2 — mean: {tr2.mean():.2f}, std: {tr2.std():.3f}")
```

- [ ] **Step 2: Add Cell 15 (Viz 4 — spike rasters)**

Cell 15 is a code cell:

```python
# ── Viz 4: Output spike rasters (one sample per digit) ──

fig, axes = plt.subplots(2, 5, figsize=(15, 6))

for digit in range(10):
    ax  = axes[digit // 5][digit % 5]
    idx = next(i for i, lbl in enumerate(y_test) if lbl == digit)

    st = rate_encode(X_test[idx], config['T'])
    with torch.no_grad():
        _ = snn.forward(st, training=False)

    out_raster = np.array(snn._last_output)   # (T, 10)

    for neuron in range(10):
        spike_times = np.where(out_raster[:, neuron] > 0)[0]
        color = 'black' if neuron == digit else 'lightgray'
        ax.scatter(spike_times, np.full_like(spike_times, neuron),
                   marker='|', s=25, c=color)

    ax.set_title(f'Digit {digit}')
    ax.set_xlim(0, config['T'])
    ax.set_ylim(-0.5, 9.5)
    ax.set_yticks(range(10))
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Output neuron')

plt.suptitle('Viz 4: Output Spike Rasters (one sample per digit)\n'
             'Black = correct neuron, gray = others', fontsize=12)
plt.tight_layout()
run_saver.save_figure(fig, "15_viz4_spike_rasters")
plt.show()
```

- [ ] **Step 3: Add Cell 16 (Viz 5 confusion matrix + Viz 6 per-digit profiles)**

Cell 16 is a code cell:

```python
# ── Viz 5: Confusion matrix ──
y_pred = [snn.predict(X_test[i]) for i in range(len(X_test))]
cm     = confusion_matrix(y_test, y_pred)

fig5, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
plt.colorbar(im, ax=ax)
ax.set_xticks(range(10))
ax.set_yticks(range(10))
ax.set_xlabel('Predicted Label')
ax.set_ylabel('True Label')
ax.set_title(f'Viz 5: Confusion Matrix — Test Accuracy: {final_test_acc:.1%}')

thresh = cm.max() / 2.0
for i in range(10):
    for j in range(10):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=8,
                color='white' if cm[i, j] > thresh else 'black')

plt.tight_layout()
run_saver.save_figure(fig5, "16_viz5_confusion_matrix")
plt.show()

# ── Viz 6: Per-digit p_base2 and tau_rec2 profiles ──
p2_vals = snn.syn2.p_base().detach().numpy()     # (200, 10)
tr2_vals = snn.syn2.tau_rec().detach().numpy()    # (200, 10)

fig6, axes = plt.subplots(2, 5, figsize=(15, 8))
for digit in range(10):
    row = digit // 5
    col = digit % 5
    ax = axes[row][col]

    p2_col = p2_vals[:, digit]
    tr2_col = tr2_vals[:, digit]

    ax.plot(p2_col, 'b-', alpha=0.5, linewidth=0.8, label=f'p_base (mean={p2_col.mean():.3f})')
    ax2 = ax.twinx()
    ax2.plot(tr2_col, 'r-', alpha=0.3, linewidth=0.8, label=f'tau_rec (mean={tr2_col.mean():.2f})')

    ax.set_title(f'Digit {digit}')
    ax.set_xlabel('Hidden neuron')
    ax.set_ylabel('p_base2', color='blue')
    ax2.set_ylabel('tau_rec2', color='red')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=6, loc='upper left')
    ax2.legend(fontsize=6, loc='upper right')

plt.suptitle('Viz 6: Per-Digit Profiles (Hidden->Output)\n'
             'Blue = release probability, Red = recovery time', fontsize=12)
plt.tight_layout()
run_saver.save_figure(fig6, "16_viz6_per_digit_profiles")
plt.show()
```

- [ ] **Step 4: Run cells 14–16 and verify**

Expected: heatmaps show non-uniform patterns, spike rasters show correct neuron activity, confusion matrix, per-digit profiles differ.

- [ ] **Step 5: Commit**

```bash
git add snn_v2_notebook.ipynb
git commit -m "feat: add parameter heatmaps, spike rasters, confusion matrix, per-digit profiles (cells 14-16)"
```

---

## Task 9: Visualizations 7–9 (Cells 17–19)

**Files:**
- Modify: `snn_v2_notebook.ipynb` (add cells 17–19)

- [ ] **Step 1: Add Cell 17 (Viz 7 — pipeline walkthrough with vesicle depletion)**

Cell 17 is a code cell. Per spec, Viz 7 should include a vesicle depletion timeline alongside spike counts. We use `record=True` in the re-run forward pass and add a 5th panel showing mean avail over time:

```python
# Find a correctly classified test sample
sample_idx    = None
output_counts = None

for idx in range(len(X_test)):
    st = rate_encode(X_test[idx], config['T'])
    with torch.no_grad():
        counts = snn.forward(st, training=False)
    if int(counts.argmax().item()) == int(y_test[idx]):
        sample_idx    = idx
        output_counts = counts.detach().numpy()
        break
else:
    sample_idx = 0
    st = rate_encode(X_test[0], config['T'])
    with torch.no_grad():
        counts = snn.forward(st, training=False)
    output_counts = counts.detach().numpy()
    print("Warning: no correctly classified sample found. Using index 0.")

pred_class = int(np.argmax(output_counts))
true_label = int(y_test[sample_idx])
print(f"Showing digit {true_label} — predicted as {pred_class}")

# Re-run forward with record=True to capture vesicle dynamics alongside spike rasters
st = rate_encode(X_test[sample_idx], config['T'])
with torch.no_grad():
    _ = snn.forward(st, training=False, record=True)

hidden_raster = np.array(snn._last_hidden)   # (T, 200)
output_raster = np.array(snn._last_output)   # (T, 10)

# Extract vesicle depletion for the pipeline view
avail_snap = torch.stack(snn.syn1._avail_history)  # (T, 64, 200)
mean_avail_t = avail_snap.mean(dim=(1, 2)).numpy()  # (T,)

fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

ax_a = fig.add_subplot(gs[0, 0])
ax_a.imshow(X_test[sample_idx].reshape(8, 8), cmap='gray_r')
ax_a.set_title(f'(a) Input Image — Digit {true_label}')
ax_a.axis('off')

ax_b = fig.add_subplot(gs[0, 1])
ax_b.spy(st.numpy().T, markersize=1.5, aspect='auto')
ax_b.set_title(f'(b) Rate-Coded Spike Trains (T={config["T"]})')
ax_b.set_xlabel('Timestep')
ax_b.set_ylabel('Input pixel')

ax_c = fig.add_subplot(gs[0, 2])
ax_c.plot(range(config['T']), mean_avail_t, 'b-o', markersize=3, linewidth=2)
ax_c.set_xlabel('Timestep')
ax_c.set_ylabel('Mean Vesicle Availability')
ax_c.set_title('(c) Syn1 Vesicle Depletion')
ax_c.set_ylim(0, 1.05)

ax_d = fig.add_subplot(gs[1, 0])
ax_d.spy(hidden_raster.T, markersize=1, aspect='auto')
ax_d.set_title('(d) Hidden Layer Spikes (200 neurons)')
ax_d.set_xlabel('Timestep')
ax_d.set_ylabel('Hidden neuron')

ax_e = fig.add_subplot(gs[1, 1:])
colors = ['green' if i == pred_class else 'steelblue' for i in range(10)]
ax_e.bar(range(10), output_counts, color=colors)
ax_e.set_title(f'(e) Output Spike Counts — Predicted: {pred_class} (True: {true_label})')
ax_e.set_xlabel('Digit class')
ax_e.set_ylabel('Spike count')
ax_e.set_xticks(range(10))

fig.suptitle(f'Viz 7: Full Pipeline with Vesicle Depletion — Digit {true_label} -> {pred_class}',
             fontsize=13)
run_saver.save_figure(fig, "17_viz7_pipeline_walkthrough")
plt.show()
```

- [ ] **Step 2: Add Cell 18 (Viz 8 — vesicle depletion dynamics)**

Cell 18 is a code cell:

```python
# ── Viz 8: Vesicle Depletion Dynamics (NEW in V2) ──
# Re-run forward with record=True to capture avail/fac over time

st_rec = rate_encode(X_test[sample_idx], config['T'])
with torch.no_grad():
    _ = snn.forward(st_rec, training=False, record=True)

avail_history = torch.stack(snn.syn1._avail_history)  # (T, 64, 200)
fac_history   = torch.stack(snn.syn1._fac_history)    # (T, 64, 200)

# Compute mean availability and facilitation per timestep
mean_avail_per_t = avail_history.mean(dim=(1, 2)).numpy()  # (T,)
mean_fac_per_t   = fac_history.mean(dim=(1, 2)).numpy()    # (T,)

# p_eff traces for a few selected active synapses
p1_vals = snn.syn1.p_base().detach()
active_pixels = torch.where(torch.FloatTensor(X_test[sample_idx]) > 0.5)[0][:5]
timesteps = np.arange(config['T'])

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# (a) Input image
axes[0, 0].imshow(X_test[sample_idx].reshape(8, 8), cmap='gray_r')
axes[0, 0].set_title(f'(a) Input Image — Digit {true_label}')
axes[0, 0].axis('off')

# (b) Mean vesicle availability over time
axes[0, 1].plot(timesteps, mean_avail_per_t, 'b-o', markersize=4, linewidth=2)
axes[0, 1].set_xlabel('Timestep')
axes[0, 1].set_ylabel('Mean Vesicle Availability')
axes[0, 1].set_title('(b) Syn1 Mean Availability Over T=25\n(should deplete for active inputs)')
axes[0, 1].set_ylim(0, 1.05)

# (c) Mean facilitation level over time
axes[1, 0].plot(timesteps, mean_fac_per_t, 'r-o', markersize=4, linewidth=2)
axes[1, 0].set_xlabel('Timestep')
axes[1, 0].set_ylabel('Mean Facilitation Level')
axes[1, 0].set_title('(c) Syn1 Mean Facilitation Over T=25\n(should build up for active synapses)')

# (d) p_eff traces for selected synapses
for px_idx in active_pixels:
    px = px_idx.item()
    # p_eff = p_base * fac for this pixel's first hidden neuron connection
    p_eff_trace = (p1_vals[px, 0] * fac_history[:, px, 0]).numpy()
    axes[1, 1].plot(timesteps, p_eff_trace, '-', linewidth=1.5,
                    label=f'Pixel {px}', alpha=0.7)

axes[1, 1].set_xlabel('Timestep')
axes[1, 1].set_ylabel('Effective Release Prob (p_eff)')
axes[1, 1].set_title('(d) p_eff Traces for Active Input Pixels\n(p_base * facilitation)')
axes[1, 1].set_ylim(0, 1.05)
axes[1, 1].legend(fontsize=8)

plt.suptitle(f'Viz 8: Vesicle Depletion Dynamics — Digit {true_label}', fontsize=13)
plt.tight_layout()
run_saver.save_figure(fig, "18_viz8_vesicle_dynamics")
plt.show()

print(f"Avail range over T: [{mean_avail_per_t.min():.3f}, {mean_avail_per_t.max():.3f}]")
print(f"Fac range over T:   [{mean_fac_per_t.min():.3f}, {mean_fac_per_t.max():.3f}]")
```

- [ ] **Step 3: Add Cell 19 (Viz 9 — sparsity emergence histogram)**

Cell 19 is a code cell:

```python
# ── Viz 9: Sparsity Emergence (NEW in V2) ──

p1_all = snn.syn1.p_base().detach().numpy().flatten()
p2_all = snn.syn2.p_base().detach().numpy().flatten()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(p1_all, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
axes[0].axvline(x=p1_all.mean(), color='red', linestyle='--', linewidth=2,
                label=f'Mean = {p1_all.mean():.3f}')
axes[0].set_xlabel('p_base value')
axes[0].set_ylabel('Count')
axes[0].set_title(f'Syn1 (64x200 = {len(p1_all):,} synapses)\n'
                  f'Target: {config["target_sparsity_1"]*100:.0f}% pruned')
axes[0].legend()

axes[1].hist(p2_all, bins=50, color='coral', edgecolor='white', alpha=0.8)
axes[1].axvline(x=p2_all.mean(), color='red', linestyle='--', linewidth=2,
                label=f'Mean = {p2_all.mean():.3f}')
axes[1].set_xlabel('p_base value')
axes[1].set_ylabel('Count')
axes[1].set_title(f'Syn2 (200x10 = {len(p2_all):,} synapses)\n'
                  f'Target: {config["target_sparsity_2"]*100:.0f}% pruned')
axes[1].legend()

plt.suptitle('Viz 9: Sparsity Emergence — p_base Distribution After Training\n'
             'Bimodal = sparsity working (cluster near 0 = pruned, cluster near 0.5-1 = active)',
             fontsize=12)
plt.tight_layout()
run_saver.save_figure(fig, "19_viz9_sparsity_histogram")
plt.show()

# Summary stats
near_zero = (p1_all < 0.1).sum() / len(p1_all) * 100
near_active = (p1_all > 0.4).sum() / len(p1_all) * 100
print(f"Syn1: {near_zero:.1f}% near-zero (< 0.1), {near_active:.1f}% active (> 0.4)")
near_zero2 = (p2_all < 0.1).sum() / len(p2_all) * 100
near_active2 = (p2_all > 0.4).sum() / len(p2_all) * 100
print(f"Syn2: {near_zero2:.1f}% near-zero (< 0.1), {near_active2:.1f}% active (> 0.4)")
```

- [ ] **Step 4: Run cells 17–19 and verify**

Expected: pipeline walkthrough with vesicle depletion panel, vesicle dynamics 4-panel, sparsity histogram shows spread/bimodal distribution.

- [ ] **Step 5: Commit**

```bash
git add snn_v2_notebook.ipynb
git commit -m "feat: add pipeline walkthrough, vesicle dynamics, sparsity histogram (cells 17-19)"
```

---

## Task 10: Closing Cells + CLAUDE.md (Cells 20–21)

**Files:**
- Modify: `snn_v2_notebook.ipynb` (add cells 20–21)
- Modify: `CLAUDE.md`

- [ ] **Step 1: Add Cell 20 (MNIST swap-in guide — markdown)**

Cell 20 is a markdown cell:

```markdown
## MNIST Swap-In Guide

Upgrading from 8x8 sklearn digits (64 inputs) to 28x28 MNIST (784 inputs) requires two changes.

### 1. Config

```python
config['n_input'] = 784
```

### 2. Replace Cell 4 (data loading)

**Option A — torchvision:**
```python
from torchvision import datasets, transforms
transform   = transforms.Compose([transforms.ToTensor()])
train_data  = datasets.MNIST('.', train=True,  download=True, transform=transform)
test_data   = datasets.MNIST('.', train=False, download=True, transform=transform)
X_train = train_data.data.numpy().reshape(-1, 784) / 255.0
y_train = train_data.targets.numpy()
X_test  = test_data.data.numpy().reshape(-1, 784)  / 255.0
y_test  = test_data.targets.numpy()
```

**Option B — scikit-learn:**
```python
from sklearn.datasets import fetch_openml
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X     = mnist.data / 255.0
y     = mnist.target.astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
```

### 3. Receptive field visualization

In `visualize_receptive_fields()`, pass `img_shape=(28, 28)`.

### 4. V2-specific: dynamic synapse scaling

With 784 inputs, `DynamicResistanceSynapse` will have 784x200 = 156,800 parameters per synapse layer. The vesicle dynamics (avail/fac updates per timestep) scale linearly with synapse count. Consider reducing `n_hidden` to 100 or `n_epochs` to 20 for quick MNIST tests.
```

- [ ] **Step 2: Add Cell 21 (RunSaver finalize)**

Cell 21 is a code cell:

```python
# ═══════════════════════════════════════════════════════════════
# RUN SAVING — Automatic output persistence
# ═══════════════════════════════════════════════════════════════

metrics = {
    "timestamp":              datetime.now().isoformat(),
    "final_test_accuracy":    float(final_test_acc),
    "final_train_accuracy":   float(final_train_acc),
    "training_time_seconds":  float(training_time),
    "config":                 config,
    "train_accuracies":       train_accuracies,
    "test_accuracies":        test_accuracies,
    "losses":                 epoch_losses,
    "mean_p1_per_epoch":      mean_p1_history,
    "mean_p2_per_epoch":      mean_p2_history,
    "mean_tau_rec1_per_epoch": mean_tau_rec1_history,
    "mean_tau_rec2_per_epoch": mean_tau_rec2_history,
    "mean_tau_fac1_per_epoch": mean_tau_fac1_history,
    "mean_tau_fac2_per_epoch": mean_tau_fac2_history,
    "sparsity_loss_per_epoch": sparsity_loss_history,
}

run_saver.finalize(metrics)
```

- [ ] **Step 3: Update CLAUDE.md**

Add a V2 section to `CLAUDE.md` after the existing architecture section. Add the following content after the existing V1 architecture documentation:

```markdown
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
```

- [ ] **Step 4: Run cells 20–21**

Expected: MNIST guide renders as markdown, run_saver.finalize() writes metrics.json and copies notebook.

- [ ] **Step 5: Commit**

```bash
git add snn_v2_notebook.ipynb CLAUDE.md
git commit -m "feat: complete V2 notebook with MNIST guide, run saver, and updated CLAUDE.md"
```

---

## Verification Checklist

After all tasks are complete, verify:

- [ ] Notebook runs top-to-bottom without errors
- [ ] All 21 cells present (1 markdown intro + 18 code + 1 markdown MNIST guide + 1 code finalize)
- [ ] Training completes 50 epochs
- [ ] Test accuracy >= 85% (ideally >= 90%)
- [ ] p_base histogram shows spread (not a single peak)
- [ ] Vesicle depletion is visible in Viz 8
- [ ] Parameter heatmaps show non-uniform structure
- [ ] All plots saved to `runs/` folder
- [ ] `metrics.json` contains all new V2 quantities
- [ ] CLAUDE.md updated with V2 section
