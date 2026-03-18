# SNN V3 R-STDP Notebook Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a complete SNN V3 notebook that learns digit classification using R-STDP (no backpropagation) with biologically plausible local learning rules.

**Architecture:** New standalone `snn_v3_notebook.ipynb` with 24 cells. PyTorch tensors without autograd. Two-layer STDP: unsupervised on layer 1 (input→hidden), reward-modulated on layer 2 (hidden→output). Four stability mechanisms (multiplicative STDP, weight clamping, synaptic scaling, firing rate homeostasis).

**Tech Stack:** Python 3.10+, PyTorch (tensors only, no autograd), NumPy, Matplotlib, scikit-learn (data only)

**Spec:** `docs/superpowers/specs/2026-03-18-snn-v3-design.md`
**Source of truth:** `snn_v3_rstdp_prompt.md`

**CRITICAL implementation pointers (user-specified, MUST follow):**
1. LIFLayer inhibition: use `torch.where` pattern — only suppress non-firing neurons
2. Eligibility trace: decay BEFORE accumulating new contributions each timestep
3. Ablation fairness: save main run epoch-10 accuracy for 10-vs-10 comparison
4. Homeostasis firing rate: use EMA (decay=0.95) updated every sample, NOT reset every N samples

---

## File Structure

- **Create:** `snn_v3_notebook.ipynb` — 24-cell Jupyter notebook (the entire deliverable)
- **Reference:** `snn_v2_notebook.ipynb` — V2 code to copy/adapt
- **Reference:** `snn_v3_rstdp_prompt.md` — source of truth for all algorithms
- **Reference:** `docs/superpowers/specs/2026-03-18-snn-v3-design.md` — design spec

---

### Task 1: Create notebook + Cell 1 (Markdown intro) + Cell 2 (Imports, Config, RunSaver)

**Files:**
- Create: `snn_v3_notebook.ipynb`

- [ ] **Step 1: Create empty notebook**

Create an empty `.ipynb` file:
```json
{"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10.0"}}, "nbformat": 4, "nbformat_minor": 5}
```

- [ ] **Step 2: Insert Cell 1 — Markdown intro**

Insert a markdown cell at index 0:

```markdown
# Resistance-Gated SNN V3: R-STDP Learning

## From Backpropagation to Biologically Plausible Learning

**V1** achieved 94.7% test accuracy using surrogate gradient descent (BPTT), but the resistance mechanism was completely inactive — R values barely moved during training.

**V2** replaced static resistance with dynamic short-term plasticity (Tsodyks-Markram), added sparsity pressure, and used separate learning rates. Achieved 96.4% test accuracy with measurably active plasticity dynamics.

**V3** replaces the entire learning algorithm. We remove ALL backpropagation and surrogate gradients. Instead, the network learns through:

- **STDP** (Spike-Timing-Dependent Plasticity): synapses strengthen when pre fires before post, weaken when post fires before pre
- **Reward modulation (R-STDP)**: a global reward signal gates which STDP updates get applied
- **Eligibility traces**: biological memory bridging spike timing and reward delivery

### Why This Matters

In V1/V2: `loss.backward()` → global gradient computation (non-biological)
In V3: `ΔW = reward × eligibility_trace` → local update (biological)

No loss function. No optimizer. No computational graph. Each synapse updates based only on locally available information + a global reward signal. This is how biological dopaminergic reinforcement learning works.

This learning mechanism is the foundation for the downstream roadmap:
- Phase 2: Audio modality (spoken digits → same STDP learning)
- Phase 3: Cross-modal convergence (STDP binding across modalities)
- Phase 5: Uncertainty detection from resistance → question generation
- Phase 6: Real-time interactive learning from human feedback

None of these work with backpropagation. All of them work with R-STDP.
```

- [ ] **Step 3: Insert Cell 2 — Imports, config, RunSaver**

Insert a code cell at index 1:

```python
# ═══════════════════════════════════════════════════════════════
# Cell 2: Imports, Configuration & RunSaver
# ═══════════════════════════════════════════════════════════════

import subprocess, sys
for pkg in ['torch', 'numpy', 'matplotlib', 'sklearn']:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install',
                               pkg if pkg != 'sklearn' else 'scikit-learn'])

import torch
import numpy as np
import matplotlib.pyplot as plt
import math, json, shutil, time
from pathlib import Path
from datetime import datetime
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

print(f"PyTorch {torch.__version__}")
print(f"NOTE: No autograd used in V3. All learning is via R-STDP.")

# ── Config ────────────────────────────────────────────────────
config = {
    # Network topology (unchanged from V1/V2)
    'T': 25,
    'n_input': 64,
    'n_hidden': 200,
    'n_output': 10,

    # LIF neurons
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
    'homeostasis_interval': 50,  # apply synaptic scaling + threshold adjustment every N samples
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

np.random.seed(config['seed'])
torch.manual_seed(config['seed'])

# ── RunSaver ──────────────────────────────────────────────────
class RunSaver:
    """Saves run outputs to a timestamped folder."""
    def __init__(self, notebook_name="snn_v3_notebook"):
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_dir = Path(f"runs/{ts}")
        self.plots_dir = self.run_dir / "plots"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(exist_ok=True)
        self.notebook_name = notebook_name
        self.timestamp = ts
        print(f"Run folder created: {self.run_dir}")

    def save_figure(self, fig, name):
        path = self.plots_dir / f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches='tight')

    def finalize(self, metrics):
        with open(self.run_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2,
                      default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
        nb_src = Path(f"{self.notebook_name}.ipynb")
        if nb_src.exists():
            shutil.copy(nb_src, self.run_dir / f"{self.notebook_name}_{self.timestamp}.ipynb")
        n_plots = len(list(self.plots_dir.glob("*.png")))
        print(f"\nRun saved to: {self.run_dir}")
        print(f"  {n_plots} plots, metrics.json, notebook copy")

run_saver = RunSaver("snn_v3_notebook")
print(f"\nConfig: {len(config)} hyperparameters")
print(f"Key V3 changes: No backprop, no optimizer, no loss function")
print(f"Learning: Unsupervised STDP (layer 1) + R-STDP (layer 2)")
```

- [ ] **Step 4: Verify cells 1-2**

Open the notebook in Jupyter and run Cell 2. Expected output:
- PyTorch version printed
- "No autograd used in V3" note
- RunSaver creates run folder
- Config has all keys

- [ ] **Step 5: Commit**

```bash
git add snn_v3_notebook.ipynb
git commit -m "feat(v3): scaffold notebook + Cell 1 intro + Cell 2 config/RunSaver"
```

---

### Task 2: Cell 3 (Data loading + rate_encode) + Cell 4 (Rate coding demo)

**Files:**
- Modify: `snn_v3_notebook.ipynb`

- [ ] **Step 1: Insert Cell 3 — Data loading + rate_encode**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 3: Data Loading & Rate Coding
# ═══════════════════════════════════════════════════════════════

def rate_encode(image, T):
    """
    Convert pixel intensities to Poisson spike trains.
    Args:
        image: array of shape (n_pixels,), values in [0, 1]
        T: number of timesteps
    Returns:
        torch.FloatTensor of shape (T, n_pixels) — binary spikes
    """
    if isinstance(image, torch.Tensor):
        image_np = image.numpy()
    else:
        image_np = np.array(image)
    spikes = np.random.rand(T, len(image_np)) < image_np[np.newaxis, :]
    return torch.FloatTensor(spikes.astype(np.float32))

# Load data
digits = load_digits()
X = digits.data / 16.0  # normalize to [0, 1]
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=config['seed']
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set:     {X_test.shape[0]} samples")
print(f"Input size:   {X_train.shape[1]} pixels")
print(f"Classes:      {len(np.unique(y_train))}")

# Sample grid
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i].reshape(8, 8), cmap='gray_r')
    ax.set_title(f'Label: {y_train[i]}')
    ax.axis('off')
plt.suptitle('Sample Training Images', fontsize=12)
plt.tight_layout()
plt.show()
print("Data loaded.")
```

- [ ] **Step 2: Insert Cell 4 — Rate coding raster demo**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 4: Rate Coding Demo
# ═══════════════════════════════════════════════════════════════

sample_idx = 0
sample_image = X_train[sample_idx]
spike_trains = rate_encode(sample_image, config['T'])

print(f"Spike train shape: {spike_trains.shape}  (T x n_pixels)")
print(f"Mean firing rate:  {spike_trains.mean():.3f}  (expect ~ {sample_image.mean():.3f})")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].imshow(sample_image.reshape(8, 8), cmap='gray_r')
axes[0].set_title(f'Input Image (digit: {y_train[sample_idx]})')
axes[0].axis('off')

axes[1].spy(spike_trains.numpy().T, markersize=2, aspect='auto')
axes[1].set_xlabel('Timestep')
axes[1].set_ylabel('Pixel index')
axes[1].set_title(f'Rate-Coded Spike Trains (T={config["T"]})')

plt.tight_layout()
run_saver.save_figure(fig, "04_rate_coding_raster")
plt.show()
print("rate_encode() verified.")
```

- [ ] **Step 3: Verify cells 3-4**

Run cells. Expected: data summary, sample grid, spike raster plot saved.

- [ ] **Step 4: Commit**

```bash
git add snn_v3_notebook.ipynb
git commit -m "feat(v3): Cell 3-4 data loading and rate coding demo"
```

---

### Task 3: Cell 5 (LIFLayer) + Cell 6 (DynamicResistanceSynapse) + Cell 7 (Vesicle demo)

**Files:**
- Modify: `snn_v3_notebook.ipynb`

- [ ] **Step 1: Insert Cell 5 — LIFLayer (simplified, no surrogate)**

**CRITICAL:** Uses `torch.where` for lateral inhibition — only suppresses non-firing neurons. NO SurrogateSpike dependency.

```python
# ═══════════════════════════════════════════════════════════════
# Cell 5: LIF Neuron Layer (Simplified — No Surrogate Gradients)
# ═══════════════════════════════════════════════════════════════

class LIFLayer:
    """
    Leaky Integrate-and-Fire neuron layer.
    V3: Uses Heaviside step function instead of surrogate gradients.
    No autograd dependency — spikes are plain binary tensors.

    Per-timestep dynamics:
      1. Integrate: V = beta*V + input_current
      2. Fire:      spikes = (V >= threshold).float()  [Heaviside]
      3. Inhibit:   V[non-firing] -= n_firing * inhibition  (torch.where)
      4. Reset:     V = V * (1 - spikes)
    """
    def __init__(self, n_neurons, threshold, inhibition, beta):
        self.n = n_neurons
        self.threshold = threshold  # scalar or per-neuron tensor
        self.inhibition = inhibition
        self.beta = beta
        self.V = torch.zeros(n_neurons)

    def reset(self):
        self.V = torch.zeros(self.n)

    def step(self, current):
        """Process one timestep. Returns spikes: (n_neurons,) float {0, 1}."""
        self.V = self.beta * self.V + current
        spikes = (self.V >= self.threshold).float()

        # Lateral inhibition — only suppress NON-firing neurons
        n_firing = spikes.sum()
        if n_firing > 0:
            inhib = n_firing * self.inhibition
            self.V = torch.where(spikes > 0, self.V, torch.clamp(self.V - inhib, min=0.0))

        # Soft reset — spiking neurons go to 0
        self.V = self.V * (1.0 - spikes)
        return spikes

# ── Demo: Charge-Fire-Reset ──
demo_lif = LIFLayer(1, config['threshold_hidden'], 0.0, config['beta'])
demo_input = torch.tensor([0.3])
V_hist, spike_hist = [], []

for t in range(80):
    sp = demo_lif.step(demo_input)
    V_hist.append(demo_lif.V.item())
    spike_hist.append(sp.item())

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
ax1.plot(V_hist, 'b-', linewidth=1.5)
ax1.axhline(y=config['threshold_hidden'], color='r', linestyle='--',
            alpha=0.7, label=f'Threshold = {config["threshold_hidden"]}')
ax1.set_ylabel('Membrane Potential V')
ax1.set_title('LIF Neuron: Charge-Fire-Reset (V3: Heaviside, no surrogate)')
ax1.legend()

spike_times = [t for t, s in enumerate(spike_hist) if s > 0]
ax2.eventplot([spike_times], lineoffsets=0, linelengths=0.8, color='black')
ax2.set_xlabel('Timestep')
ax2.set_ylabel('Spikes')
ax2.set_yticks([])
ax2.set_title(f'Output Spikes ({len(spike_times)} in 80 steps)')

plt.tight_layout()
run_saver.save_figure(fig, "05_lif_demo")
plt.show()
print(f"LIF demo: {len(spike_times)} spikes. No SurrogateSpike — Heaviside step only.")
```

- [ ] **Step 2: Insert Cell 6 — DynamicResistanceSynapse (simplified)**

**CRITICAL:** No `nn.Parameter`, no STE gating. W is plain tensor. p_base/tau_rec/tau_fac are fixed scalars. Deterministic gating.

```python
# ═══════════════════════════════════════════════════════════════
# Cell 6: Dynamic Resistance Synapse (Simplified — Fixed Parameters)
# ═══════════════════════════════════════════════════════════════

class DynamicResistanceSynapse:
    """
    Synapse with Tsodyks-Markram short-term plasticity.
    V3: W is a plain tensor (updated externally by STDP).
    p_base, tau_rec, tau_fac are FIXED scalar hyperparameters.
    No nn.Parameter, no .backward(), no STE.

    Deterministic gating: gate = p_eff (no Bernoulli sampling).
    """
    def __init__(self, n_pre, n_post, config):
        self.n_pre = n_pre
        self.n_post = n_post

        # W — plain tensor, updated by STDP externally
        self.W = torch.abs(torch.randn(n_pre, n_post)) * config['w_init_scale']
        col_sums = self.W.sum(dim=0, keepdim=True).clamp(min=1e-8)
        self.W = self.W / col_sums * config['w_target_sum']
        self.W = torch.clamp(self.W, config['W_min'], config['W_max'])

        # Fixed hyperparameters (scalars)
        self.p_base = config['p_release']
        self.tau_rec = config['tau_rec']
        self.tau_fac = config['tau_fac']
        self.fac_cap = config['fac_cap']

        # Dynamic state (reset per sample)
        self.avail = torch.ones(n_pre, n_post)
        self.fac = torch.ones(n_pre, n_post)
        self._avail_history = []
        self._fac_history = []

    def reset(self):
        self.avail = torch.ones(self.n_pre, self.n_post)
        self.fac = torch.ones(self.n_pre, self.n_post)
        self._avail_history = []
        self._fac_history = []

    def forward(self, pre_spikes, record=False):
        """
        One timestep. Returns post-synaptic current (n_post,).
        Deterministic gating: gate = p_eff.
        """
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

# ── Sanity Checks ──
print("=== DynamicResistanceSynapse V3 Sanity Checks ===\n")
syn_test = DynamicResistanceSynapse(64, 200, config)
print(f"W shape: {syn_test.W.shape}")
print(f"W is nn.Parameter: {isinstance(syn_test.W, torch.nn.Parameter)}")  # False!
print(f"p_base (fixed scalar): {syn_test.p_base}")
print(f"tau_rec (fixed scalar): {syn_test.tau_rec}")
print(f"tau_fac (fixed scalar): {syn_test.tau_fac}")

w_col_sums = syn_test.W.sum(dim=0)
print(f"\nW column sums — mean: {w_col_sums.mean():.3f}, std: {w_col_sums.std():.4f}")
print(f"  (target: {config['w_target_sum']})")

test_spikes = (torch.rand(64) > 0.5).float()
syn_test.reset()
cur = syn_test.forward(test_spikes)
print(f"\nForward pass output shape: {cur.shape}")
print(f"Current range: [{cur.min().item():.3f}, {cur.max().item():.3f}]")

avail_before = syn_test.avail.mean().item()
_ = syn_test.forward(test_spikes)
avail_after = syn_test.avail.mean().item()
print(f"\nDepletion test — before: {avail_before:.4f}, after: {avail_after:.4f}")
print(f"Depletion visible: {avail_after < avail_before}")

# Quick dynamics viz
syn_viz = DynamicResistanceSynapse(4, 2, config)
syn_viz.reset()
spikes_on = torch.tensor([1.0, 1.0, 0.0, 0.0])
avail_trace, fac_trace = [], []
for t in range(25):
    _ = syn_viz.forward(spikes_on)
    avail_trace.append(syn_viz.avail[0, 0].item())
    fac_trace.append(syn_viz.fac[0, 0].item())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(avail_trace, 'b-o', markersize=3)
ax1.set_xlabel('Timestep')
ax1.set_ylabel('Vesicle Availability')
ax1.set_title('Short-Term Depression (active synapse depletes)')
ax1.set_ylim(0, 1.1)

ax2.plot(fac_trace, 'r-o', markersize=3)
ax2.set_xlabel('Timestep')
ax2.set_ylabel('Facilitation Level')
ax2.set_title('Short-Term Facilitation (repeated firing)')

plt.suptitle('V3: DynamicResistanceSynapse — Fixed Params, No Autograd', fontsize=12)
plt.tight_layout()
run_saver.save_figure(fig, "06_dynamic_synapse")
plt.show()
print("\nDynamicResistanceSynapse V3 verified. No nn.Parameter, no gradients.")
```

- [ ] **Step 3: Insert Cell 7 — Vesicle dynamics demo**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 7: Vesicle Dynamics Demo
# ═══════════════════════════════════════════════════════════════

# Show avail, fac, and p_eff traces over T=25 for a real sample
syn_demo = DynamicResistanceSynapse(config['n_input'], config['n_hidden'], config)
sample_st = rate_encode(X_train[0], config['T'])
syn_demo.reset()

avail_mean, fac_mean, peff_mean = [], [], []
for t in range(config['T']):
    _ = syn_demo.forward(sample_st[t], record=True)
    p_eff_t = torch.clamp(syn_demo.p_base * syn_demo.fac, 0.0, 1.0)
    avail_mean.append(syn_demo.avail.mean().item())
    fac_mean.append(syn_demo.fac.mean().item())
    peff_mean.append(p_eff_t.mean().item())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
ts = range(config['T'])

axes[0].plot(ts, avail_mean, 'b-o', markersize=3)
axes[0].set_title('Mean Vesicle Availability')
axes[0].set_xlabel('Timestep')
axes[0].set_ylim(0, 1.05)

axes[1].plot(ts, fac_mean, 'r-o', markersize=3)
axes[1].set_title('Mean Facilitation')
axes[1].set_xlabel('Timestep')

axes[2].plot(ts, peff_mean, 'g-o', markersize=3)
axes[2].set_title('Mean p_eff (release prob)')
axes[2].set_xlabel('Timestep')

plt.suptitle('Vesicle Dynamics Over One Sample Presentation', fontsize=12)
plt.tight_layout()
run_saver.save_figure(fig, "07_vesicle_dynamics")
plt.show()
print("Vesicle dynamics visualized.")
```

- [ ] **Step 4: Verify cells 5-7**

Run all three. Expected: LIF demo shows charge-fire-reset, synapse checks pass (W is NOT nn.Parameter), vesicle dynamics show depletion over timesteps.

- [ ] **Step 5: Commit**

```bash
git add snn_v3_notebook.ipynb
git commit -m "feat(v3): Cell 5-7 LIFLayer + DynamicResistanceSynapse + vesicle demo"
```

---

### Task 4: Cell 8 (STDPTraces + STDPLayer) + Cell 9 (STDP window demo)

**Files:**
- Modify: `snn_v3_notebook.ipynb`

- [ ] **Step 1: Insert Cell 8 — STDPTraces + STDPLayer**

**CRITICAL:** Eligibility decay happens BEFORE accumulation each timestep.

```python
# ═══════════════════════════════════════════════════════════════
# Cell 8: STDP Traces & STDP Layer
# ═══════════════════════════════════════════════════════════════

class STDPTraces:
    """
    Exponentially decaying spike traces for efficient STDP.
    Trace jumps to 1.0 on spike, decays by exp(-dt/tau) each step.
    """
    def __init__(self, n_neurons, tau, dt=1.0):
        self.n = n_neurons
        self.trace = torch.zeros(n_neurons)
        self.decay = math.exp(-dt / tau)

    def update(self, spikes):
        """Decay existing traces, then set spiking neurons to 1.0."""
        self.trace = self.trace * self.decay
        self.trace = torch.where(spikes > 0, torch.ones_like(self.trace), self.trace)

    def reset(self):
        self.trace = torch.zeros(self.n)


class STDPLayer:
    """
    Manages STDP computation for one synapse layer.

    Two modes:
      - unsupervised (layer 1): accumulates delta_W, applied at end of sample
      - eligibility (layer 2): accumulates eligibility trace for R-STDP

    Multiplicative STDP: LTP scaled by (W_max - W), LTD scaled by (W - W_min).
    CRITICAL: For eligibility mode, decay happens BEFORE accumulation each timestep.
    """
    def __init__(self, n_pre, n_post, A_plus, A_minus, tau_pre, tau_post, config,
                 mode='unsupervised', tau_eligibility=None):
        self.n_pre = n_pre
        self.n_post = n_post
        self.A_plus = A_plus
        self.A_minus = A_minus
        self.W_min = config['W_min']
        self.W_max = config['W_max']
        self.mode = mode

        self.pre_traces = STDPTraces(n_pre, tau_pre)
        self.post_traces = STDPTraces(n_post, tau_post)

        # Accumulated weight changes (unsupervised) or eligibility (R-STDP)
        self.delta_W = torch.zeros(n_pre, n_post)

        if mode == 'eligibility' and tau_eligibility is not None:
            self.eligibility_decay = math.exp(-1.0 / tau_eligibility)
        else:
            self.eligibility_decay = 1.0  # no decay for unsupervised

    def reset(self):
        self.pre_traces.reset()
        self.post_traces.reset()
        self.delta_W = torch.zeros(self.n_pre, self.n_post)

    def update(self, pre_spikes, post_spikes, W):
        """
        Update traces and accumulate STDP contributions for one timestep.

        Args:
            pre_spikes:  (n_pre,) binary
            post_spikes: (n_post,) binary
            W:           (n_pre, n_post) current weight matrix (for multiplicative scaling)
        """
        # Update traces
        self.pre_traces.update(pre_spikes)
        self.post_traces.update(post_spikes)

        # LTP: pre trace × post spikes × (W_max - W)
        ltp = self.A_plus * torch.outer(self.pre_traces.trace, post_spikes) * (self.W_max - W)

        # LTD: pre spikes × post trace × (W - W_min)
        ltd = self.A_minus * torch.outer(pre_spikes, self.post_traces.trace) * (W - self.W_min)

        # Accumulate
        if self.mode == 'eligibility':
            # CRITICAL: decay BEFORE accumulation
            self.delta_W = self.delta_W * self.eligibility_decay
            self.delta_W = self.delta_W + (ltp - ltd)
        else:
            # Unsupervised: just accumulate
            self.delta_W = self.delta_W + (ltp - ltd)

    def get_delta_W(self):
        """Return accumulated weight changes (unsupervised) or eligibility trace (R-STDP)."""
        return self.delta_W

# ── Verification ──
print("=== STDP Components Verification ===\n")

# Test traces
traces = STDPTraces(5, tau=20.0)
spikes = torch.tensor([1, 0, 1, 0, 0], dtype=torch.float32)
traces.update(spikes)
print(f"After spike [1,0,1,0,0]: {traces.trace.numpy()}")
traces.update(torch.zeros(5))
print(f"After no spikes (decay): {traces.trace.numpy()}")
print(f"Decay factor: {traces.decay:.4f}")

# Test STDPLayer (unsupervised)
stdp_test = STDPLayer(64, 200, config['A_plus_1'], config['A_minus_1'],
                       config['tau_pre_1'], config['tau_post_1'], config,
                       mode='unsupervised')
W_dummy = torch.ones(64, 200) * 0.5
pre_sp = (torch.rand(64) > 0.7).float()
post_sp = (torch.rand(200) > 0.9).float()
stdp_test.update(pre_sp, post_sp, W_dummy)
print(f"\nUnsupervised delta_W range: [{stdp_test.delta_W.min():.6f}, {stdp_test.delta_W.max():.6f}]")
print(f"delta_W non-zero: {(stdp_test.delta_W != 0).sum().item()} / {64*200}")

# Test STDPLayer (eligibility)
stdp_elig = STDPLayer(200, 10, config['A_plus_2'], config['A_minus_2'],
                       config['tau_pre_2'], config['tau_post_2'], config,
                       mode='eligibility', tau_eligibility=config['tau_eligibility'])
W_dummy2 = torch.ones(200, 10) * 0.5
pre_sp2 = (torch.rand(200) > 0.8).float()
post_sp2 = (torch.rand(10) > 0.8).float()
stdp_elig.update(pre_sp2, post_sp2, W_dummy2)
print(f"\nEligibility trace range: [{stdp_elig.delta_W.min():.6f}, {stdp_elig.delta_W.max():.6f}]")
print(f"Eligibility decay factor: {stdp_elig.eligibility_decay:.4f}")
print("\nSTDP components verified.")
```

- [ ] **Step 2: Insert Cell 9 — STDP window visualization**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 9: STDP Window Visualization
# ═══════════════════════════════════════════════════════════════

# Plot the STDP learning window: ΔW vs Δt
dt_range = np.arange(-50, 51)
dw = np.zeros_like(dt_range, dtype=float)

A_plus = config['A_plus_1']
A_minus = config['A_minus_1']
tau_pre = config['tau_pre_1']
tau_post = config['tau_post_1']

for i, dt in enumerate(dt_range):
    if dt > 0:
        # Pre before post → LTP (potentiation)
        dw[i] = A_plus * math.exp(-dt / tau_pre)
    elif dt < 0:
        # Post before pre → LTD (depression)
        dw[i] = -A_minus * math.exp(dt / tau_post)
    else:
        dw[i] = 0.0

fig, ax = plt.subplots(figsize=(10, 5))
ax.fill_between(dt_range[dt_range > 0], 0, dw[dt_range > 0], alpha=0.3, color='green', label='LTP (potentiation)')
ax.fill_between(dt_range[dt_range < 0], 0, dw[dt_range < 0], alpha=0.3, color='red', label='LTD (depression)')
ax.plot(dt_range, dw, 'k-', linewidth=2)
ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.5)
ax.set_xlabel('Δt = t_post - t_pre (timesteps)', fontsize=12)
ax.set_ylabel('ΔW (weight change)', fontsize=12)
ax.set_title('STDP Learning Window\n'
             f'A+ = {A_plus}, A- = {A_minus}, τ_pre = {tau_pre}, τ_post = {tau_post}',
             fontsize=12)
ax.legend(fontsize=11)
ax.set_xlim(-50, 50)

# Annotate asymmetry
ax.annotate(f'A_minus/A_plus = {A_minus/A_plus:.2f}\n(slight LTD bias → natural decay)',
            xy=(0, -A_minus * 0.5), xytext=(15, -A_minus * 0.8),
            fontsize=9, arrowprops=dict(arrowstyle='->', color='red'),
            color='red')

plt.tight_layout()
run_saver.save_figure(fig, "09_stdp_window")
plt.show()
print("STDP window: pre-before-post → strengthen, post-before-pre → weaken")
print(f"Asymmetry: A_minus/A_plus = {A_minus/A_plus:.2f} (provides natural weight decay)")
```

- [ ] **Step 3: Verify cells 8-9**

Run both. Expected: trace verification prints, STDP window shows asymmetric curve with LTP (green) and LTD (red).

- [ ] **Step 4: Commit**

```bash
git add snn_v3_notebook.ipynb
git commit -m "feat(v3): Cell 8-9 STDP traces/layer classes + STDP window visualization"
```

---

### Task 5: Cell 10 (RSTDP_SNN class)

**Files:**
- Modify: `snn_v3_notebook.ipynb`

- [ ] **Step 1: Insert Cell 10 — RSTDP_SNN class**

**CRITICAL:** Integrates all components. `forward_stdp()` tracks STDP. Homeostasis uses EMA (decay=0.95) updated every sample.

```python
# ═══════════════════════════════════════════════════════════════
# Cell 10: R-STDP SNN — Full Network
# ═══════════════════════════════════════════════════════════════

class RSTDP_SNN:
    """
    Complete Resistance-Gated SNN with R-STDP learning.
    No nn.Module, no autograd. All learning via local STDP rules.
    """
    def __init__(self, config):
        self.config = config

        # Synapses
        self.syn1 = DynamicResistanceSynapse(config['n_input'], config['n_hidden'], config)
        self.syn2 = DynamicResistanceSynapse(config['n_hidden'], config['n_output'], config)

        # LIF layers
        self.hidden_lif = LIFLayer(config['n_hidden'], config['threshold_hidden'],
                                   config['inhibition_hidden'], config['beta'])
        self.output_lif = LIFLayer(config['n_output'], config['threshold_output'],
                                   config['inhibition_output'], config['beta'])

        # STDP layers
        self.stdp1 = STDPLayer(config['n_input'], config['n_hidden'],
                               config['A_plus_1'], config['A_minus_1'],
                               config['tau_pre_1'], config['tau_post_1'], config,
                               mode='unsupervised')
        self.stdp2 = STDPLayer(config['n_hidden'], config['n_output'],
                               config['A_plus_2'], config['A_minus_2'],
                               config['tau_pre_2'], config['tau_post_2'], config,
                               mode='eligibility', tau_eligibility=config['tau_eligibility'])

        # Per-neuron thresholds for homeostasis (starts as uniform, becomes per-neuron)
        self.hidden_thresholds = torch.full((config['n_hidden'],), config['threshold_hidden'])
        self.hidden_lif.threshold = self.hidden_thresholds

        # Firing rate EMA — updated every sample, decay=0.95
        self.firing_rate_ema = torch.full((config['n_hidden'],), config['target_firing_rate'])

        # Storage for last forward pass (for visualization)
        self._last_hidden_spikes = None
        self._last_output_spikes = None
        self._last_hidden_spike_count = None

    def reset(self):
        """Reset all dynamic state for a new sample."""
        self.hidden_lif.reset()
        self.output_lif.reset()
        self.syn1.reset()
        self.syn2.reset()
        self.stdp1.reset()
        self.stdp2.reset()

    def forward_stdp(self, spike_trains, record=False):
        """
        Forward pass with STDP trace tracking.
        Returns output spike counts (n_output,).
        """
        self.reset()
        output_total = torch.zeros(self.config['n_output'])
        hidden_spike_total = torch.zeros(self.config['n_hidden'])

        hidden_raster = []
        output_raster = []

        for t in range(spike_trains.shape[0]):
            inp = spike_trains[t]  # (n_input,) binary

            # Layer 1: input → hidden
            hidden_current = self.syn1.forward(inp, record=record)
            hidden_spikes = self.hidden_lif.step(hidden_current)

            # STDP for layer 1 (unsupervised)
            self.stdp1.update(inp, hidden_spikes, self.syn1.W)

            # Layer 2: hidden → output
            output_current = self.syn2.forward(hidden_spikes, record=record)
            output_spikes = self.output_lif.step(output_current)

            # STDP for layer 2 (eligibility accumulation)
            self.stdp2.update(hidden_spikes, output_spikes, self.syn2.W)

            output_total = output_total + output_spikes
            hidden_spike_total = hidden_spike_total + hidden_spikes

            if record:
                hidden_raster.append(hidden_spikes.numpy().copy())
                output_raster.append(output_spikes.numpy().copy())

        # Store for visualization and homeostasis
        self._last_hidden_spike_count = hidden_spike_total
        if record:
            self._last_hidden_spikes = hidden_raster
            self._last_output_spikes = output_raster

        return output_total

    def update_firing_rate_ema(self):
        """Update per-neuron firing rate EMA. Call after every sample."""
        if self._last_hidden_spike_count is not None:
            sample_rate = self._last_hidden_spike_count / self.config['T']
            self.firing_rate_ema = 0.95 * self.firing_rate_ema + 0.05 * sample_rate

    def apply_stdp_layer1(self):
        """Apply accumulated unsupervised STDP to W1."""
        self.syn1.W = self.syn1.W + self.config['lr_stdp_1'] * self.stdp1.get_delta_W()

    def apply_rstdp_layer2(self, reward):
        """Apply reward-modulated STDP to W2."""
        eligibility = self.stdp2.get_delta_W()

        # Optional: vesicle-activity weighting
        if self.config.get('use_vesicle_weighting', False):
            activity_weight = 1.0 - self.syn2.get_avail()
            eligibility = eligibility * activity_weight

        self.syn2.W = self.syn2.W + self.config['lr_stdp_2'] * reward * eligibility

    def clamp_weights(self):
        """Clamp W1 and W2 to [W_min, W_max]."""
        self.syn1.W = torch.clamp(self.syn1.W, self.config['W_min'], self.config['W_max'])
        self.syn2.W = torch.clamp(self.syn2.W, self.config['W_min'], self.config['W_max'])

    def apply_homeostasis(self):
        """Synaptic scaling (both layers) + firing rate threshold adjustment (hidden)."""
        W_min = self.config['W_min']
        W_max = self.config['W_max']
        target_sum = self.config['w_target_sum']

        # Synaptic scaling — normalize column sums to target
        for syn in [self.syn1, self.syn2]:
            col_sums = syn.W.sum(dim=0, keepdim=True).clamp(min=1e-8)
            syn.W = syn.W * (target_sum / col_sums)
            syn.W = torch.clamp(syn.W, W_min, W_max)

        # Firing rate homeostasis — adjust per-neuron thresholds
        threshold_adj = self.config['homeostasis_lr'] * (
            self.firing_rate_ema - self.config['target_firing_rate']
        )
        self.hidden_thresholds = self.hidden_thresholds + threshold_adj
        self.hidden_thresholds = torch.clamp(
            self.hidden_thresholds, self.config['threshold_min'], self.config['threshold_max']
        )
        self.hidden_lif.threshold = self.hidden_thresholds

    def evaluate(self, X, y):
        """Evaluate accuracy on a dataset. No STDP updates."""
        correct = 0
        for i in range(len(X)):
            spike_trains = rate_encode(X[i], self.config['T'])
            self.reset()
            # Forward without STDP — just run the network
            output_total = torch.zeros(self.config['n_output'])
            for t in range(spike_trains.shape[0]):
                inp = spike_trains[t]
                hidden_current = self.syn1.forward(inp)
                hidden_spikes = self.hidden_lif.step(hidden_current)
                output_current = self.syn2.forward(hidden_spikes)
                output_spikes = self.output_lif.step(output_current)
                output_total = output_total + output_spikes
            if output_total.argmax().item() == int(y[i]):
                correct += 1
        return correct / len(X)

    def predict(self, image):
        """Predict a single sample. Returns predicted class."""
        spike_trains = rate_encode(image, self.config['T'])
        self.reset()
        output_total = torch.zeros(self.config['n_output'])
        for t in range(spike_trains.shape[0]):
            inp = spike_trains[t]
            hidden_current = self.syn1.forward(inp)
            hidden_spikes = self.hidden_lif.step(hidden_current)
            output_current = self.syn2.forward(hidden_spikes)
            output_spikes = self.output_lif.step(output_current)
            output_total = output_total + output_spikes
        return output_total.argmax().item()


# ── Verification ──
print("=== RSTDP_SNN Verification ===\n")
snn = RSTDP_SNN(config)

# Test forward
st = rate_encode(X_train[0], config['T'])
counts = snn.forward_stdp(st)
print(f"Output spike counts: {counts.numpy()}")
print(f"Prediction: {counts.argmax().item()} (true: {y_train[0]})")

# Test STDP
snn.apply_stdp_layer1()
snn.apply_rstdp_layer2(reward=1.0)
snn.clamp_weights()
print(f"\nW1 range after STDP: [{snn.syn1.W.min():.4f}, {snn.syn1.W.max():.4f}]")
print(f"W2 range after STDP: [{snn.syn2.W.min():.4f}, {snn.syn2.W.max():.4f}]")

# Test homeostasis
snn.update_firing_rate_ema()
snn.apply_homeostasis()
print(f"\nThresholds range: [{snn.hidden_thresholds.min():.3f}, {snn.hidden_thresholds.max():.3f}]")
print(f"Firing rate EMA mean: {snn.firing_rate_ema.mean():.4f}")

# Save W1 initial state for before/after comparison
W1_initial = snn.syn1.W.clone().numpy()
W2_initial = snn.syn2.W.clone().numpy()
print("\nRSTDP_SNN verified. W1_initial and W2_initial saved for visualization.")
```

- [ ] **Step 2: Verify cell 10**

Run cell. Expected: spike counts printed, STDP updates work, weights stay in bounds, homeostasis adjusts thresholds.

- [ ] **Step 3: Commit**

```bash
git add snn_v3_notebook.ipynb
git commit -m "feat(v3): Cell 10 RSTDP_SNN class with forward_stdp, STDP, homeostasis"
```

---

### Task 6: Cell 11 (Reward + homeostasis functions) + Cell 12 (Training loop) + Cell 13 (Results)

**Files:**
- Modify: `snn_v3_notebook.ipynb`

- [ ] **Step 1: Insert Cell 11 — Reward function**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 11: Reward Function
# ═══════════════════════════════════════════════════════════════

def compute_reward(spike_counts, true_label, use_graded=True):
    """
    Compute reward signal for R-STDP.

    Graded: reward proportional to confidence margin.
    Binary: +1 correct, -1 incorrect.
    """
    predicted = spike_counts.argmax().item()

    if not use_graded:
        return 1.0 if predicted == true_label else -1.0

    if predicted == true_label:
        sorted_counts = spike_counts.sort(descending=True).values
        top = sorted_counts[0].item()
        runner = sorted_counts[1].item()
        margin = (top - runner) / max(top, 1.0)
        return 0.5 + 0.5 * margin  # [0.5, 1.0]
    else:
        wrong_count = spike_counts[predicted].item()
        correct_count = spike_counts[true_label].item()
        margin = (wrong_count - correct_count) / max(wrong_count, 1.0)
        return -0.5 - 0.5 * margin  # [-1.0, -0.5]

# Test reward function
test_counts = torch.tensor([0, 0, 0, 5, 0, 0, 0, 0, 2, 0], dtype=torch.float32)
print(f"Spike counts: {test_counts.numpy()}")
print(f"Graded reward (correct, label=3): {compute_reward(test_counts, 3):.3f}")
print(f"Graded reward (incorrect, label=8): {compute_reward(test_counts, 8):.3f}")
print(f"Binary reward (correct, label=3): {compute_reward(test_counts, 3, use_graded=False):.1f}")
print(f"Binary reward (incorrect, label=8): {compute_reward(test_counts, 8, use_graded=False):.1f}")
```

- [ ] **Step 2: Insert Cell 12 — Training loop**

**CRITICAL:** Sample-by-sample. EMA firing rate updated every sample. Epoch-10 accuracy saved for ablation comparison.

```python
# ═══════════════════════════════════════════════════════════════
# Cell 12: Training Loop — R-STDP (No Backpropagation)
# ═══════════════════════════════════════════════════════════════

# Re-initialize network (fresh start)
snn = RSTDP_SNN(config)
W1_initial = snn.syn1.W.clone().numpy()
W2_initial = snn.syn2.W.clone().numpy()

# Tracking
train_accuracies = []
test_accuracies = []
mean_rewards_per_epoch = []
mean_firing_rates_per_epoch = []
active_neuron_counts_per_epoch = []
epoch_10_test_accuracy = None

# Reward baseline
reward_baseline = 0.0
baseline_decay = config['reward_baseline_decay']

# Weight snapshots for distribution visualization
W1_snapshots = {'epoch_0': snn.syn1.W.clone().numpy()}
W2_snapshots = {'epoch_0': snn.syn2.W.clone().numpy()}
threshold_history = [snn.hidden_thresholds.clone().numpy()]

print(f"Training R-STDP SNN for {config['n_epochs']} epochs...")
print(f"Training samples: {len(X_train)}, sample-by-sample (no batching)")
print(f"Learning: Layer 1 = unsupervised STDP, Layer 2 = reward-modulated STDP")
print(f"No optimizer, no loss function, no .backward()\n")

start_time = time.time()

for epoch in range(config['n_epochs']):
    perm = np.random.permutation(len(X_train))
    epoch_rewards = []
    epoch_correct = 0
    sample_count = 0

    for idx in perm:
        image = X_train[idx]
        label = int(y_train[idx])

        # 1. Encode
        spike_trains = rate_encode(image, config['T'])

        # 2. Forward with STDP tracking
        output_spike_counts = snn.forward_stdp(spike_trains)

        # 3. Compute reward
        prediction = output_spike_counts.argmax().item()
        reward = compute_reward(output_spike_counts, label, config['use_graded_reward'])
        reward_centered = reward - reward_baseline
        reward_baseline = baseline_decay * reward_baseline + (1.0 - baseline_decay) * reward
        epoch_rewards.append(reward)

        if prediction == label:
            epoch_correct += 1

        # 4. Apply STDP
        snn.apply_stdp_layer1()
        snn.apply_rstdp_layer2(reward_centered)
        snn.clamp_weights()

        # 5. Update firing rate EMA (every sample)
        snn.update_firing_rate_ema()

        # 6. Periodic homeostasis
        sample_count += 1
        if sample_count % config['homeostasis_interval'] == 0:
            snn.apply_homeostasis()

    # Epoch metrics
    train_acc = epoch_correct / len(X_train)
    test_acc = snn.evaluate(X_test, y_test)
    mean_reward = np.mean(epoch_rewards)
    mean_fr = snn.firing_rate_ema.mean().item()
    active_count = (snn.firing_rate_ema > 0.01).sum().item()

    train_accuracies.append(train_acc)
    test_accuracies.append(test_acc)
    mean_rewards_per_epoch.append(mean_reward)
    mean_firing_rates_per_epoch.append(mean_fr)
    active_neuron_counts_per_epoch.append(active_count)
    threshold_history.append(snn.hidden_thresholds.clone().numpy())

    # Save epoch-10 accuracy for fair ablation comparison
    if epoch == 9:  # epoch 10 (0-indexed)
        epoch_10_test_accuracy = test_acc

    # Mid-training weight snapshot
    mid_epoch = config['n_epochs'] // 2
    if epoch == mid_epoch:
        W1_snapshots['mid'] = snn.syn1.W.clone().numpy()
        W2_snapshots['mid'] = snn.syn2.W.clone().numpy()

    elapsed = time.time() - start_time
    print(f"Epoch {epoch+1:2d}/{config['n_epochs']} | "
          f"Train: {train_acc:.3f} | Test: {test_acc:.3f} | "
          f"Reward: {mean_reward:.3f} | FR: {mean_fr:.3f} | "
          f"Active: {active_count}/200 | "
          f"Time: {elapsed:.0f}s")

training_time = time.time() - start_time

# Final snapshots
W1_snapshots['final'] = snn.syn1.W.clone().numpy()
W2_snapshots['final'] = snn.syn2.W.clone().numpy()

final_train_acc = train_accuracies[-1]
final_test_acc = test_accuracies[-1]

print(f"\n{'='*60}")
print(f"Training complete in {training_time:.1f}s")
print(f"Final train accuracy: {final_train_acc:.3f}")
print(f"Final test accuracy:  {final_test_acc:.3f}")
print(f"Epoch 10 test accuracy: {epoch_10_test_accuracy:.3f} (for ablation comparison)")
print(f"Active neurons: {active_neuron_counts_per_epoch[-1]}/200")

if final_test_acc >= 0.80:
    print("EXCELLENT — Secondary target (80%+) achieved!")
elif final_test_acc >= 0.70:
    print("GOOD — Primary target (70%+) achieved!")
else:
    print("Below 70% — check troubleshooting section in snn_v3_rstdp_prompt.md")
    print("Common issues: A_plus/A_minus ratio, homeostasis_lr, inhibition strength")
```

- [ ] **Step 3: Insert Cell 13 — Results summary + accuracy plot**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 13: Results Summary & Accuracy Plot
# ═══════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(10, 5))
epochs = range(1, config['n_epochs'] + 1)
ax.plot(epochs, train_accuracies, 'b-o', markersize=3, label='Train')
ax.plot(epochs, test_accuracies, 'r-o', markersize=3, label='Test')
ax.axhline(y=0.70, color='green', linestyle='--', alpha=0.5, label='Primary target (70%)')
ax.axhline(y=0.80, color='orange', linestyle='--', alpha=0.5, label='Secondary target (80%)')
ax.set_xlabel('Epoch')
ax.set_ylabel('Accuracy')
ax.set_title(f'R-STDP Training — Final Test: {final_test_acc:.1%}')
ax.legend()
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)

plt.tight_layout()
run_saver.save_figure(fig, "13_accuracy_plot")
plt.show()

print(f"Best test accuracy: {max(test_accuracies):.3f} (epoch {np.argmax(test_accuracies)+1})")
```

- [ ] **Step 4: Verify cells 11-13**

Run all three. Training will take significant time (~30 epochs × ~1,437 samples). Expected: accuracy improves over epochs, prints per-epoch stats.

- [ ] **Step 5: Commit**

```bash
git add snn_v3_notebook.ipynb
git commit -m "feat(v3): Cell 11-13 reward function + training loop + accuracy plot"
```

---

### Task 7: Cell 14-18 (Visualizations 1-5)

**Files:**
- Modify: `snn_v3_notebook.ipynb`

- [ ] **Step 1: Insert Cell 14 — Viz 1: Training curves**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 14: Viz 1 — Training Curves
# ═══════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
epochs = range(1, config['n_epochs'] + 1)

axes[0].plot(epochs, mean_rewards_per_epoch, 'g-o', markersize=3)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Mean Reward')
axes[0].set_title('Running Average Reward')
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs, train_accuracies, 'b-o', markersize=3, label='Train')
axes[1].plot(epochs, test_accuracies, 'r-o', markersize=3, label='Test')
axes[1].axhline(y=0.70, color='green', linestyle='--', alpha=0.5)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('Train / Test Accuracy')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].plot(epochs, mean_firing_rates_per_epoch, 'purple', marker='o', markersize=3)
axes[2].axhline(y=config['target_firing_rate'], color='red', linestyle='--', alpha=0.5,
                label=f'Target: {config["target_firing_rate"]}')
axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('Mean Firing Rate')
axes[2].set_title('Hidden Layer Firing Rate')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.suptitle('Viz 1: R-STDP Training Curves', fontsize=13)
plt.tight_layout()
run_saver.save_figure(fig, "14_viz1_training_curves")
plt.show()
```

- [ ] **Step 2: Insert Cell 15 — Viz 2: Receptive fields**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 15: Viz 2 — Receptive Fields (Before / After)
# ═══════════════════════════════════════════════════════════════

def visualize_receptive_fields(W, title, n_show=100, img_shape=(8, 8)):
    n_cols = min(n_show, W.shape[1])
    grid_size = int(np.ceil(np.sqrt(n_cols)))
    vmax = np.abs(W[:, :n_cols]).max()

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    for i, ax in enumerate(axes.flat):
        if i < n_cols:
            rf = W[:, i].reshape(img_shape)
            ax.imshow(rf, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        ax.axis('off')
    plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    return fig

fig_before = visualize_receptive_fields(
    W1_initial, 'Viz 2a: W1 Receptive Fields — Before Training (random)', n_show=100)
run_saver.save_figure(fig_before, "15_viz2_receptive_fields_before")
plt.show()

W1_trained = snn.syn1.W.clone().numpy()
fig_after = visualize_receptive_fields(
    W1_trained, 'Viz 2b: W1 Receptive Fields — After STDP Training', n_show=100)
run_saver.save_figure(fig_after, "15_viz2_receptive_fields_after")
plt.show()

print(f"W1_initial range: [{W1_initial.min():.3f}, {W1_initial.max():.3f}]")
print(f"W1_trained range: [{W1_trained.min():.3f}, {W1_trained.max():.3f}]")
```

- [ ] **Step 3: Insert Cell 16 — Viz 3: Weight distribution evolution**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 16: Viz 3 — Weight Distribution Evolution
# ═══════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for col, (label, snap_key) in enumerate([('Epoch 0', 'epoch_0'), ('Mid-Training', 'mid'), ('Final', 'final')]):
    axes[0, col].hist(W1_snapshots[snap_key].flatten(), bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    axes[0, col].set_title(f'W1 — {label}')
    axes[0, col].set_xlabel('Weight')
    axes[0, col].set_ylabel('Count')
    axes[0, col].set_xlim(0, config['W_max'])

    axes[1, col].hist(W2_snapshots[snap_key].flatten(), bins=50, color='coral', alpha=0.7, edgecolor='black')
    axes[1, col].set_title(f'W2 — {label}')
    axes[1, col].set_xlabel('Weight')
    axes[1, col].set_ylabel('Count')
    axes[1, col].set_xlim(0, config['W_max'])

plt.suptitle('Viz 3: Weight Distribution Evolution (should spread from narrow init)', fontsize=13)
plt.tight_layout()
run_saver.save_figure(fig, "16_viz3_weight_distributions")
plt.show()
```

- [ ] **Step 4: Insert Cell 17 — Viz 4: Spike rasters**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 17: Viz 4 — Output Spike Rasters Per Digit
# ═══════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 5, figsize=(15, 6))

for digit in range(10):
    ax = axes[digit // 5][digit % 5]
    idx = next(i for i, lbl in enumerate(y_test) if lbl == digit)

    st = rate_encode(X_test[idx], config['T'])
    counts = snn.forward_stdp(st, record=True)
    out_raster = np.array(snn._last_output_spikes)  # (T, 10)

    for neuron in range(10):
        spike_times = np.where(out_raster[:, neuron] > 0)[0]
        color = 'black' if neuron == digit else 'lightgray'
        ax.scatter(spike_times, np.full_like(spike_times, neuron),
                   marker='|', s=25, c=color)

    ax.set_title(f'Digit {digit} (pred: {counts.argmax().item()})')
    ax.set_xlim(0, config['T'])
    ax.set_ylim(-0.5, 9.5)
    ax.set_yticks(range(10))
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Output neuron')

plt.suptitle('Viz 4: Output Spike Rasters (black = correct neuron)', fontsize=12)
plt.tight_layout()
run_saver.save_figure(fig, "17_viz4_spike_rasters")
plt.show()
```

- [ ] **Step 5: Insert Cell 18 — Viz 5: Confusion matrix**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 18: Viz 5 — Confusion Matrix
# ═══════════════════════════════════════════════════════════════

y_pred = [snn.predict(X_test[i]) for i in range(len(X_test))]
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(8, 7))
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
run_saver.save_figure(fig, "18_viz5_confusion_matrix")
plt.show()
```

- [ ] **Step 6: Commit**

```bash
git add snn_v3_notebook.ipynb
git commit -m "feat(v3): Cell 14-18 visualizations 1-5 (curves, receptive fields, weights, rasters, confusion)"
```

---

### Task 8: Cell 19-22 (Visualizations 6-9)

**Files:**
- Modify: `snn_v3_notebook.ipynb`

- [ ] **Step 1: Insert Cell 19 — Viz 6: STDP trace demo**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 19: Viz 6 — STDP Trace Demo
# ═══════════════════════════════════════════════════════════════

# Run one sample and record traces at each timestep
sample_idx = 0
st = rate_encode(X_train[sample_idx], config['T'])
snn.reset()

pre_traces_log = []
post_traces_log = []
pre_spikes_log = []
post_spikes_log = []

# Manually run forward pass to capture STDP traces
snn.syn1.reset()
snn.syn2.reset()
snn.hidden_lif.reset()
snn.output_lif.reset()

temp_stdp = STDPLayer(config['n_input'], config['n_hidden'],
                       config['A_plus_1'], config['A_minus_1'],
                       config['tau_pre_1'], config['tau_post_1'], config,
                       mode='unsupervised')

for t in range(config['T']):
    inp = st[t]
    hidden_current = snn.syn1.forward(inp)
    hidden_spikes = snn.hidden_lif.step(hidden_current)
    temp_stdp.pre_traces.update(inp)
    temp_stdp.post_traces.update(hidden_spikes)

    pre_traces_log.append(temp_stdp.pre_traces.trace.clone().numpy())
    post_traces_log.append(temp_stdp.post_traces.trace.clone().numpy())
    pre_spikes_log.append(inp.numpy().copy())
    post_spikes_log.append(hidden_spikes.numpy().copy())

pre_traces_arr = np.array(pre_traces_log)    # (T, 64)
post_traces_arr = np.array(post_traces_log)  # (T, 200)

# Pick a few neurons to show
pre_neurons = [0, 10, 30]   # 3 input pixels
post_neurons = [0, 50, 100] # 3 hidden neurons

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for col, pn in enumerate(pre_neurons):
    ax = axes[0, col]
    ax.plot(pre_traces_arr[:, pn], 'b-', linewidth=2, label='Trace')
    spike_ts = np.where(np.array(pre_spikes_log)[:, pn] > 0)[0]
    ax.scatter(spike_ts, np.ones_like(spike_ts), marker='v', color='red', s=50, zorder=5, label='Spikes')
    ax.set_title(f'Pre-neuron {pn}')
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Trace value')
    ax.legend(fontsize=8)
    ax.set_ylim(-0.1, 1.2)

for col, pn in enumerate(post_neurons):
    ax = axes[1, col]
    ax.plot(post_traces_arr[:, pn], 'g-', linewidth=2, label='Trace')
    spike_ts = np.where(np.array(post_spikes_log)[:, pn] > 0)[0]
    ax.scatter(spike_ts, np.ones_like(spike_ts), marker='v', color='red', s=50, zorder=5, label='Spikes')
    ax.set_title(f'Post-neuron (hidden) {pn}')
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Trace value')
    ax.legend(fontsize=8)
    ax.set_ylim(-0.1, 1.2)

plt.suptitle('Viz 6: STDP Trace Demo — Exponential Decay Between Spikes', fontsize=13)
plt.tight_layout()
run_saver.save_figure(fig, "19_viz6_stdp_traces")
plt.show()
print("Traces jump to 1.0 on spike, decay exponentially between spikes.")
```

- [ ] **Step 2: Insert Cell 20 — Viz 7: Eligibility trace heatmap**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 20: Viz 7 — Eligibility Trace Heatmap
# ═══════════════════════════════════════════════════════════════

# Run one sample through the full network to get the eligibility trace
sample_idx = 0
st = rate_encode(X_train[sample_idx], config['T'])
label = int(y_train[sample_idx])

# Forward with STDP tracking
counts = snn.forward_stdp(st)
prediction = counts.argmax().item()

# Get eligibility trace (200×10 matrix)
eligibility = snn.stdp2.get_delta_W().numpy()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Full heatmap
im0 = axes[0].imshow(eligibility.T, aspect='auto', cmap='RdBu_r',
                       vmin=-np.abs(eligibility).max(), vmax=np.abs(eligibility).max())
axes[0].set_xlabel('Hidden neuron (200)')
axes[0].set_ylabel('Output neuron (10)')
axes[0].set_title(f'Eligibility Trace (200×10)\nLabel={label}, Predicted={prediction}')
plt.colorbar(im0, ax=axes[0])
axes[0].set_yticks(range(10))

# Column sums (total eligibility per output neuron)
col_sums = eligibility.sum(axis=0)
colors = ['green' if i == label else ('red' if i == prediction and prediction != label else 'steelblue')
          for i in range(10)]
axes[1].bar(range(10), col_sums, color=colors)
axes[1].set_xlabel('Output neuron')
axes[1].set_ylabel('Total eligibility (sum over hidden)')
axes[1].set_title(f'Per-Output Eligibility\nGreen=correct class, Red=predicted (if wrong)')
axes[1].set_xticks(range(10))

plt.suptitle('Viz 7: Eligibility Trace — Should Concentrate on Correct Output', fontsize=13)
plt.tight_layout()
run_saver.save_figure(fig, "20_viz7_eligibility_heatmap")
plt.show()
print(f"Sample: label={label}, predicted={prediction}")
print(f"Eligibility column sums: {np.round(col_sums, 4)}")
```

- [ ] **Step 3: Insert Cell 21 — Viz 8: Homeostasis**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 21: Viz 8 — Homeostasis (Firing Rates + Threshold Evolution)
# ═══════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# (a) Firing rate EMA distribution
fr = snn.firing_rate_ema.numpy()
axes[0].hist(fr, bins=30, color='purple', alpha=0.7, edgecolor='black')
axes[0].axvline(x=config['target_firing_rate'], color='red', linestyle='--',
                label=f'Target: {config["target_firing_rate"]}')
axes[0].set_xlabel('Firing Rate (EMA)')
axes[0].set_ylabel('Count')
axes[0].set_title(f'Hidden Neuron Firing Rates\nActive (>0.01): {(fr>0.01).sum()}/200')
axes[0].legend()

# (b) Threshold distribution evolution
th_arr = np.array(threshold_history)  # (n_epochs+1, 200)
n_th = len(th_arr)
for i in [0, n_th // 2, n_th - 1]:
    label = f'Epoch {i}' if i > 0 else 'Init'
    axes[1].hist(th_arr[i], bins=30, alpha=0.5, label=label, edgecolor='black')
axes[1].set_xlabel('Threshold')
axes[1].set_ylabel('Count')
axes[1].set_title('Threshold Distribution Evolution')
axes[1].legend()

# (c) Active neurons over training
axes[2].plot(range(1, config['n_epochs'] + 1), active_neuron_counts_per_epoch,
             'g-o', markersize=3)
axes[2].axhline(y=180, color='red', linestyle='--', alpha=0.5, label='Target: 180/200')
axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('Active Neurons')
axes[2].set_title('Active Hidden Neurons Over Training')
axes[2].legend()
axes[2].set_ylim(0, 210)

plt.suptitle('Viz 8: Homeostasis — All 200 Neurons Should Stay Active', fontsize=13)
plt.tight_layout()
run_saver.save_figure(fig, "21_viz8_homeostasis")
plt.show()
```

- [ ] **Step 4: Insert Cell 22 — Viz 9: Pipeline walkthrough**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 22: Viz 9 — Pipeline Walkthrough (5-panel with vesicle depletion)
# ═══════════════════════════════════════════════════════════════

# Find a correctly classified sample — reuse same spike trains for all panels
walk_idx = None
walk_counts = None
walk_st = None
for idx in range(len(X_test)):
    st = rate_encode(X_test[idx], config['T'])
    counts = snn.forward_stdp(st, record=True)
    if counts.argmax().item() == int(y_test[idx]):
        walk_idx = idx
        walk_counts = counts.numpy()
        walk_st = st  # save the exact spike trains used
        break
else:
    walk_idx = 0
    st = rate_encode(X_test[0], config['T'])
    walk_counts = snn.forward_stdp(st, record=True).numpy()
    walk_st = st
    print("Warning: no correctly classified sample found, using index 0")

pred = int(np.argmax(walk_counts))
true_lbl = int(y_test[walk_idx])

# Rasters and vesicle data already captured by the search loop's record=True call
hidden_raster = np.array(snn._last_hidden_spikes)   # (T, 200)
output_raster = np.array(snn._last_output_spikes)   # (T, 10)
st = walk_st  # use the same spike trains for the spike train panel

avail_snap = torch.stack(snn.syn1._avail_history)    # (T, 64, 200)
mean_avail_t = avail_snap.mean(dim=(1, 2)).numpy()

fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

ax_a = fig.add_subplot(gs[0, 0])
ax_a.imshow(X_test[walk_idx].reshape(8, 8), cmap='gray_r')
ax_a.set_title(f'(a) Input — Digit {true_lbl}')
ax_a.axis('off')

ax_b = fig.add_subplot(gs[0, 1])
ax_b.spy(st.numpy().T, markersize=1.5, aspect='auto')
ax_b.set_title(f'(b) Spike Trains (T={config["T"]})')
ax_b.set_xlabel('Timestep')
ax_b.set_ylabel('Input pixel')

ax_c = fig.add_subplot(gs[0, 2])
ax_c.plot(range(config['T']), mean_avail_t, 'b-o', markersize=3, linewidth=2)
ax_c.set_xlabel('Timestep')
ax_c.set_ylabel('Mean Avail')
ax_c.set_title('(c) Vesicle Depletion (Syn1)')
ax_c.set_ylim(0, 1.05)

ax_d = fig.add_subplot(gs[1, 0])
ax_d.spy(hidden_raster.T, markersize=1, aspect='auto')
ax_d.set_title('(d) Hidden Spikes (200 neurons)')
ax_d.set_xlabel('Timestep')
ax_d.set_ylabel('Hidden neuron')

ax_e = fig.add_subplot(gs[1, 1:])
colors = ['green' if i == pred else 'steelblue' for i in range(10)]
ax_e.bar(range(10), walk_counts, color=colors)
ax_e.set_title(f'(e) Output Counts — Pred: {pred} (True: {true_lbl})')
ax_e.set_xlabel('Digit class')
ax_e.set_ylabel('Spike count')
ax_e.set_xticks(range(10))

fig.suptitle(f'Viz 9: Full Pipeline — Digit {true_lbl} → {pred}', fontsize=13)
run_saver.save_figure(fig, "22_viz9_pipeline_walkthrough")
plt.show()
```

- [ ] **Step 5: Commit**

```bash
git add snn_v3_notebook.ipynb
git commit -m "feat(v3): Cell 19-22 visualizations 6-9 (STDP traces, eligibility, homeostasis, pipeline)"
```

---

### Task 9: Cell 23 (Ablation) + Cell 24 (Metrics saving)

**Files:**
- Modify: `snn_v3_notebook.ipynb`

- [ ] **Step 1: Insert Cell 23 — Ablation: reward=0 control**

**CRITICAL:** Fair comparison — epoch-10-with-reward vs epoch-10-without-reward.

```python
# ═══════════════════════════════════════════════════════════════
# Cell 23: Ablation — reward=0 Control Experiment
# ═══════════════════════════════════════════════════════════════

# This is NOT optional. Proves reward signal is necessary for classification.
# Train a fresh network with reward=0 for 10 epochs (same as main run epoch count
# used for fair comparison).

print("="*60)
print("ABLATION: Training with reward = 0 (10 epochs)")
print("This isolates pure unsupervised STDP from reward modulation.")
print("="*60 + "\n")

ablation_snn = RSTDP_SNN(config)
ablation_accs = []

ablation_start = time.time()

for epoch in range(10):
    perm = np.random.permutation(len(X_train))
    sample_count = 0

    for idx in perm:
        image = X_train[idx]
        label = int(y_train[idx])

        spike_trains = rate_encode(image, config['T'])
        output_counts = ablation_snn.forward_stdp(spike_trains)

        # REWARD IS FORCED TO ZERO
        ablation_snn.apply_stdp_layer1()
        ablation_snn.apply_rstdp_layer2(reward=0.0)  # <-- key difference
        ablation_snn.clamp_weights()

        ablation_snn.update_firing_rate_ema()
        sample_count += 1
        if sample_count % config['homeostasis_interval'] == 0:
            ablation_snn.apply_homeostasis()

    test_acc = ablation_snn.evaluate(X_test, y_test)
    ablation_accs.append(test_acc)
    print(f"Ablation Epoch {epoch+1:2d}/10 | Test: {test_acc:.3f}")

ablation_time = time.time() - ablation_start
ablation_final = ablation_accs[-1]

print(f"\nAblation training complete in {ablation_time:.1f}s")
print(f"\n{'='*60}")
print(f"ABLATION RESULTS (fair comparison at 10 epochs):")
print(f"  With reward    (epoch 10): {epoch_10_test_accuracy:.3f}")
print(f"  Without reward (epoch 10): {ablation_final:.3f}")
print(f"  Reward contribution: {epoch_10_test_accuracy - ablation_final:.3f}")
print(f"{'='*60}")

if epoch_10_test_accuracy > ablation_final + 0.10:
    print("PASS: Reward signal accounts for 10+ percentage points of accuracy.")
else:
    print("WARNING: Reward contribution is small. Check eligibility trace and reward signal.")

# Plot comparison
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(1, 11), test_accuracies[:10], 'b-o', markersize=4, label='With reward')
ax.plot(range(1, 11), ablation_accs, 'r-o', markersize=4, label='Without reward (ablation)')
ax.set_xlabel('Epoch')
ax.set_ylabel('Test Accuracy')
ax.set_title('Ablation: Reward vs No Reward (first 10 epochs)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
run_saver.save_figure(fig, "23_ablation_comparison")
plt.show()
```

- [ ] **Step 2: Insert Cell 24 — Metrics saving**

```python
# ═══════════════════════════════════════════════════════════════
# Cell 24: Run Saving — Metrics Persistence
# ═══════════════════════════════════════════════════════════════

metrics = {
    "timestamp": datetime.now().isoformat(),
    "final_test_accuracy": float(final_test_acc),
    "final_train_accuracy": float(final_train_acc),
    "training_time_seconds": float(training_time),
    "config": config,
    "train_accuracies": train_accuracies,
    "test_accuracies": test_accuracies,
    "mean_rewards": mean_rewards_per_epoch,
    "mean_firing_rates": mean_firing_rates_per_epoch,
    "active_neuron_counts": active_neuron_counts_per_epoch,
    "epoch_10_test_accuracy": float(epoch_10_test_accuracy),
    "ablation_accuracy_with_reward": float(epoch_10_test_accuracy),
    "ablation_accuracy_without_reward": float(ablation_final),
}

run_saver.finalize(metrics)
print(f"\nFinal summary:")
print(f"  Test accuracy: {final_test_acc:.1%}")
print(f"  Ablation: {epoch_10_test_accuracy:.1%} (with reward) vs {ablation_final:.1%} (without)")
print(f"  Learning mechanism: R-STDP (no backpropagation)")
```

- [ ] **Step 3: Verify cells 23-24**

Run both. Ablation training takes ~1/3 of main training time (10 epochs). Expected: ablation accuracy significantly lower than main run at epoch 10.

- [ ] **Step 4: Commit**

```bash
git add snn_v3_notebook.ipynb
git commit -m "feat(v3): Cell 23-24 ablation control + metrics saving"
```

---

### Task 10: Update CLAUDE.md + Final verification

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: Add V3 section to CLAUDE.md**

Add after the existing V2 section:

```markdown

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
```

- [ ] **Step 2: Verify notebook cell count**

```python
import json
with open('snn_v3_notebook.ipynb') as f:
    nb = json.load(f)
print(f"Total cells: {len(nb['cells'])}")
# Expected: 24
for i, cell in enumerate(nb['cells']):
    ct = cell['cell_type']
    first_line = cell['source'][0][:60] if cell['source'] else '(empty)'
    print(f"  Cell {i+1}: [{ct}] {first_line}")
```

- [ ] **Step 3: Final commit**

```bash
git add snn_v3_notebook.ipynb CLAUDE.md
git commit -m "feat(v3): complete V3 R-STDP notebook (24 cells) + update CLAUDE.md"
```

---

## Verification Checklist

After running the notebook top-to-bottom:

- [ ] All 24 cells execute without error
- [ ] Training completes in ~30 epochs
- [ ] Test accuracy > 70% (primary target)
- [ ] Receptive fields show structure (Viz 2)
- [ ] Eligibility trace concentrates on correct output (Viz 7)
- [ ] Ablation: reward > no-reward by ≥10 percentage points (Cell 23)
- [ ] Active neurons ≥ 180/200 (Viz 8)
- [ ] Weight distributions evolve from narrow init (Viz 3)
- [ ] `metrics.json` written to run folder with all required fields
- [ ] No `.backward()` call anywhere in notebook
- [ ] No `nn.Parameter` or `nn.Module` usage

## Troubleshooting (from prompt)

If first run produces garbage:
1. All weights → 0 or W_max → adjust A_minus/A_plus ratio (target 1.0-1.3)
2. Few neurons fire → reduce `inhibition_hidden` or increase `homeostasis_lr`
3. All neurons fire → increase `inhibition_hidden`
4. Stuck at ~10% → try 5× larger A_plus and A_minus
5. Wild oscillations → reduce lr_stdp by 2-5×
6. Layer 1 learns but layer 2 doesn't → check tau_eligibility ≈ T
