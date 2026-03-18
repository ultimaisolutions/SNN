# Surrogate-Gradient SNN Notebook Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create `snn_surrogate_notebook.ipynb` — an 18-cell Jupyter notebook implementing a bio-machine hybrid SNN that uses biological forward dynamics (LIF neurons, spiking, resistance gating) with PyTorch surrogate gradient descent for learning, targeting ≥60% accuracy on sklearn digits.

**Architecture:** `ResistanceSynapse` (W + R_logit as `nn.Parameter`, STE gating) → `LIFLayer` (SurrogateSpike autograd, lateral inhibition) → Adam optimizer on flat parameter list → BPTT. `RunSaver` auto-saves each run to `runs/YYYY-MM-DD_HH-MM-SS/` with plots, metrics.json, and a notebook copy.

**Tech Stack:** Python 3.10+, NumPy, Matplotlib, scikit-learn, PyTorch (autograd only — no `nn.Linear`), pathlib/shutil/json/datetime.

**Spec:** `docs/superpowers/specs/2026-03-18-snn-surrogate-design.md`

---

## File Structure

| File | Action | Description |
|---|---|---|
| `snn_surrogate_notebook.ipynb` | **Create** | 18-cell notebook — all code inline |
| `runs/` | **Created at runtime** | Auto-created by RunSaver when Cell 2 runs |

---

### Task 1: Scaffold notebook + Cell 1 (intro) + Cell 2 (imports/config/RunSaver)

**Files:**
- Create: `snn_surrogate_notebook.ipynb`

- [ ] **Step 1: Create the notebook scaffold**

Use `NotebookEdit` to create `F:\Ultim AI Solutions\SNN\snn_surrogate_notebook.ipynb` with an empty cell list (nbformat 4, nbformat_minor 5).

- [ ] **Step 2: Add Cell 1 — Markdown intro**

Add a markdown cell with source:

```markdown
# Resistance-Gated SNN with Surrogate Gradient Learning
## A Bio-Machine Hybrid Approach to Handwritten Digit Recognition

### Why we're here
The pure bio-plausible version (STDP + reward modulation) failed at ~12% accuracy — effectively random chance. Root cause: the reward signal cannot solve credit assignment across layers. This is the exact problem backpropagation was designed to solve.

### What changes
We keep everything biological about the **forward pass**:
- LIF neuron dynamics (charge → fire → reset)
- Rate coding (Poisson spike trains)
- Resistance gates on synapses (stochastic during training)
- Lateral inhibition (winner-take-all competition)
- Binary spiking communication between layers

We replace STDP + reward with **surrogate gradient descent** for the **backward pass only**:
- Spikes are non-differentiable (Heaviside). During backward, we substitute a smooth surrogate: `1 / (1 + β·|V - θ|)²`
- BPTT (backprop through time) flows gradients back through T=25 timesteps
- Adam optimizer learns W₁, W₂, R₁, R₂ jointly
- Single training phase — no unsupervised pre-training needed

### Architecture
```
Input (64 pixels)  →  rate_encode()  →  T=25 spike trains
  → ResistanceSynapse(W₁, R₁): 64→200
  → LIFLayer(200 neurons, threshold=1.2, inhibition=0.3)
  → ResistanceSynapse(W₂, R₂): 200→10
  → LIFLayer(10 neurons, threshold=0.6, inhibition=0.8)
  → Sum output spikes over T  →  cross-entropy loss
  → Backprop through time with surrogate gradients
```

**Reference:** Neftci et al. 2019 "Surrogate Gradient Learning in Spiking Neural Networks"; Zenke & Ganguli 2018.
```

- [ ] **Step 3: Add Cell 2 — Imports, config, RunSaver**

Add a code cell with source:

```python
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
np.random.seed(42)
torch.manual_seed(42)

config = {
    'T': 25,
    'n_input': 64,
    'n_hidden': 200,
    'n_output': 10,
    'beta': 0.85,              # LIF membrane decay
    'threshold_hidden': 1.2,
    'threshold_output': 0.6,
    'inhibition_hidden': 0.3,
    'inhibition_output': 0.8,
    'R_min': 0.05,
    'R_max': 0.85,
    'r_init': 0.3,
    'w_init_scale': 0.08,
    'w_target_sum': 2.0,       # initial column normalization only
    'surrogate_beta': 25.0,    # sharpness of surrogate gradient
    'lr': 1e-3,
    'batch_size': 64,
    'n_epochs': 50,
    'grad_clip': 1.0,
    'weight_decay': 0.0,
    'seed': 42,
}


class RunSaver:
    """
    Automatically saves run outputs to a timestamped folder.

    Creates: runs/YYYY-MM-DD_HH-MM-SS/
      - plots/   (PNG for each visualization cell)
      - metrics.json
      - snn_surrogate_notebook_TIMESTAMP.ipynb  (notebook copy)

    Usage:
      run_saver = RunSaver()          # call once at start
      run_saver.save_figure(fig, "04_rate_coding_raster")  # per viz cell
      run_saver.finalize(metrics_dict)  # call in Cell 18
    """
    def __init__(self, notebook_name="snn_surrogate_notebook"):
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

- [ ] **Step 4: Verify**

Expected output when Cell 2 runs:
```
Run folder created: runs/2026-03-18_HH-MM-SS
Configuration loaded. 20 hyperparameters set.
```
A `runs/` directory should appear in `F:\Ultim AI Solutions\SNN\`.

- [ ] **Step 5: Commit**

```bash
git add snn_surrogate_notebook.ipynb
git commit -m "feat: scaffold notebook + Cell 1 intro + Cell 2 imports/config/RunSaver"
```

---

### Task 2: Cells 3–4 (Data loading + Rate encoding)

**Files:**
- Modify: `snn_surrogate_notebook.ipynb`

- [ ] **Step 1: Add Cell 3 — Data loading**

```python
digits = load_digits()
X = digits.data / 16.0        # normalize to [0, 1]
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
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

Expected: `Training set: 1437 samples`, `Test set: 360 samples`

- [ ] **Step 2: Add Cell 4 — Rate encoding**

```python
def rate_encode(image, T):
    """
    Convert pixel intensities to Poisson spike trains.

    Args:
        image: array or tensor of shape (n_pixels,), values in [0, 1]
        T: number of timesteps

    Returns:
        torch.FloatTensor of shape (T, n_pixels) — binary spikes (0 or 1)
        Bright pixels (intensity ≈ 1) spike on ~all timesteps.
        Dark pixels (intensity ≈ 0) spike rarely.
    """
    if isinstance(image, torch.Tensor):
        image_np = image.numpy()
    else:
        image_np = np.array(image)

    # Poisson sampling: pixel intensity = per-timestep spike probability
    spikes = np.random.rand(T, len(image_np)) < image_np[np.newaxis, :]
    return torch.FloatTensor(spikes.astype(np.float32))


# Demo: encode a sample
sample_idx = 0
sample_image = X_train[sample_idx]
T = config['T']

spike_trains = rate_encode(sample_image, T)
print(f"Spike train shape: {spike_trains.shape}  (T × n_pixels)")
print(f"Mean firing rate:  {spike_trains.mean():.3f}  (expect ≈ mean pixel: {sample_image.mean():.3f})")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].imshow(sample_image.reshape(8, 8), cmap='gray_r')
axes[0].set_title(f'Input Image (digit: {y_train[sample_idx]})')
axes[0].axis('off')

axes[1].spy(spike_trains.numpy().T, markersize=2, aspect='auto')
axes[1].set_xlabel('Timestep')
axes[1].set_ylabel('Pixel index')
axes[1].set_title(f'Rate-Coded Spike Trains (T={T})\nBright pixels spike ~90%, dark ~10%')

plt.tight_layout()
run_saver.save_figure(fig, "04_rate_coding_raster")
plt.show()
print("rate_encode() verified.")
```

- [ ] **Step 3: Commit**

```bash
git add snn_surrogate_notebook.ipynb
git commit -m "feat: add Cell 3 data loading + Cell 4 rate encoding"
```

---

### Task 3: Cell 5 — SurrogateSpike + LIFLayer

**Files:**
- Modify: `snn_surrogate_notebook.ipynb`

- [ ] **Step 1: Add Cell 5**

```python
class SurrogateSpike(torch.autograd.Function):
    """
    Spike function with surrogate gradient.

    Forward: Heaviside step — V >= threshold → 1.0, else 0.0
    Backward: fast sigmoid surrogate — 1 / (1 + β·|V - θ|)²

    This lets gradients flow through the non-differentiable spike
    operation during backprop through time (BPTT).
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
      1. Integrate: V = β·V + input_current
      2. Fire:      spikes = SurrogateSpike(V, threshold, β_surrogate)
      3. Inhibit:   V[non-firing] -= n_firing * inhibition_strength  (clamp ≥ 0)
      4. Reset:     V = V * (1 - spikes)  (differentiable soft reset)

    Call reset() between samples to zero membrane potentials.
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
        """
        Process one timestep.

        Returns:
            spikes: (n_neurons,) float tensor, values in {0.0, 1.0}
        """
        # Leaky integration
        self.V = self.beta * self.V + input_current

        # Spike with surrogate gradient
        spikes = SurrogateSpike.apply(self.V, self.threshold, self.surrogate_beta)

        # Lateral inhibition: suppress non-firing neurons
        n_firing = spikes.sum()
        if n_firing > 0:
            inhibition = n_firing * self.inhibition_strength
            self.V = torch.where(
                spikes > 0,
                self.V,
                torch.clamp(self.V - inhibition, min=0.0)
            )

        # Differentiable soft reset (maintains gradient flow)
        self.V = self.V * (1.0 - spikes)

        return spikes


# Demo: charge-fire-reset visualization
demo_layer = LIFLayer(
    n_neurons=1,
    threshold=config['threshold_hidden'],
    inhibition_strength=0.0,   # single neuron, no inhibition
    beta=config['beta'],
    surrogate_beta=config['surrogate_beta']
)

demo_input = torch.tensor([0.3])   # constant sub-threshold current
V_history = []
spike_history = []
n_demo_steps = 80

for t in range(n_demo_steps):
    spikes = demo_layer.step(demo_input)
    V_history.append(demo_layer.V.item())
    spike_history.append(spikes.item())

fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)

axes[0].plot(V_history, 'b-', linewidth=1.5)
axes[0].axhline(y=config['threshold_hidden'], color='r', linestyle='--',
                label=f'Threshold = {config["threshold_hidden"]}')
axes[0].set_ylabel('Membrane Potential V')
axes[0].set_title('LIF Neuron: Charge → Fire → Reset (Differentiable)')
axes[0].legend()

spike_times = [t for t, s in enumerate(spike_history) if s > 0]
axes[1].vlines(spike_times, 0, 1, color='r', linewidth=2)
axes[1].set_xlabel('Timestep')
axes[1].set_ylabel('Spike')
axes[1].set_title(f'Output Spikes ({len(spike_times)} total in {n_demo_steps} steps)')
axes[1].set_ylim(-0.1, 1.1)

plt.tight_layout()
run_saver.save_figure(fig, "05_lif_demo")
plt.show()

# Verify SurrogateSpike gradient flows
V_test = torch.tensor([0.5, 1.0, 1.5, 2.0], requires_grad=True)
spikes = SurrogateSpike.apply(V_test, 1.2, 25.0)
spikes.sum().backward()
print(f"SurrogateSpike gradient check: {V_test.grad.tolist()}")
print("(Should be non-zero smooth values, not None)")
```

Expected: gradient values printed, demo plot shows V charging, spiking, resetting.

- [ ] **Step 2: Commit**

```bash
git add snn_surrogate_notebook.ipynb
git commit -m "feat: add Cell 5 SurrogateSpike + LIFLayer with demo"
```

---

### Task 4: Cell 6 — ResistanceSynapse

**Files:**
- Modify: `snn_surrogate_notebook.ipynb`

- [ ] **Step 1: Add Cell 6**

```python
class ResistanceSynapse:
    """
    Resistance-gated synapse with differentiable parameters.

    Each synapse (i, j) has:
      W[i,j]     — weight (connection strength), kept ≥ 0
      R[i,j]     — resistance (probability of BLOCKING signal)

    R is parameterized via an unconstrained logit so sigmoid maps to [R_min, R_max]:
      R = R_min + (R_max - R_min) * sigmoid(R_logit)

    To initialize R ≈ r_init, invert the bounded sigmoid:
      R_logit_init = log((r_init - R_min) / (R_max - r_init))

    Training forward (stochastic + STE):
      gate_prob = 1 - R
      gate_sample ~ Bernoulli(gate_prob)        ← stochastic reliability gate
      gate = gate_sample - gate_prob.detach() + gate_prob  ← STE trick
      current_j = Σ_i  spike_i * W[i,j] * gate[i,j]

    Eval forward (deterministic expected value):
      gate = 1 - R
      current_j = Σ_i  spike_i * W[i,j] * (1 - R[i,j])
    """

    def __init__(self, n_pre, n_post, config):
        # Weight init: abs(randn) * scale, then column-normalize to target_sum
        W_init = torch.abs(torch.randn(n_pre, n_post)) * config['w_init_scale']
        col_sums = W_init.sum(dim=0, keepdim=True).clamp(min=1e-8)
        W_init = W_init / col_sums * config['w_target_sum']
        self.W = nn.Parameter(W_init)

        # R_logit init via inverse of bounded sigmoid
        r  = config['r_init']
        lo = config['R_min']
        hi = config['R_max']
        logit_val = float(torch.log(torch.tensor((r - lo) / (hi - r))))
        self.R_logit = nn.Parameter(torch.full((n_pre, n_post), logit_val))

        self.config = config

    def R(self):
        """Current resistance values, constrained to [R_min, R_max]."""
        return (self.config['R_min'] +
                (self.config['R_max'] - self.config['R_min']) * torch.sigmoid(self.R_logit))

    def forward(self, pre_spikes, training=True):
        """
        Compute post-synaptic current for one timestep.

        Args:
            pre_spikes: (n_pre,) float tensor of binary spikes
            training:   True = stochastic STE gate; False = deterministic

        Returns:
            current: (n_post,) float tensor
        """
        R = self.R()
        if training:
            gate_prob   = 1.0 - R
            gate_sample = (torch.rand_like(R) < gate_prob).float()
            gate        = gate_sample - gate_prob.detach() + gate_prob   # STE
        else:
            gate = 1.0 - R

        return (pre_spikes.unsqueeze(-1) * self.W * gate).sum(dim=0)

    def mean_R(self):
        """Scalar mean resistance (for logging)."""
        return self.R().mean().item()


# ── Sanity Checks ──────────────────────────────────────────
print("=== ResistanceSynapse Sanity Checks ===\n")
syn_test = ResistanceSynapse(n_pre=64, n_post=200, config=config)

print(f"W shape:        {syn_test.W.shape}")         # (64, 200)
print(f"R_logit shape:  {syn_test.R_logit.shape}")   # (64, 200)
print(f"Mean R (init):  {syn_test.mean_R():.4f}")    # ~0.3
w_col_sums = syn_test.W.detach().sum(dim=0)
print(f"W col sums:     min={w_col_sums.min():.3f}, max={w_col_sums.max():.3f}")  # ~2.0

dummy_spikes = torch.ones(64)
c_train = syn_test.forward(dummy_spikes, training=True)
c_eval  = syn_test.forward(dummy_spikes, training=False)
print(f"\nForward (train): shape={c_train.shape}, mean={c_train.mean():.3f}")
print(f"Forward (eval):  shape={c_eval.shape},  mean={c_eval.mean():.3f}")

# Verify ~30% block rate
block_rates = []
for _ in range(200):
    gate = (torch.rand_like(syn_test.R_logit) < (1.0 - syn_test.R())).float()
    block_rates.append((gate == 0).float().mean().item())
print(f"\nBlock rate (expect ~{config['r_init']:.2f}): {np.mean(block_rates):.3f}")

# Verify gradients flow through STE
test_spikes = torch.ones(64)
c = syn_test.forward(test_spikes, training=True)
c.sum().backward()
print(f"\nR_logit gradient flowing: {syn_test.R_logit.grad is not None}")  # True
print(f"W gradient flowing:       {syn_test.W.grad is not None}")          # True

# ── Visualization ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

im1 = axes[0].imshow(syn_test.W.detach().numpy(), aspect='auto', cmap='viridis')
axes[0].set_title(f'W (64×200) — Initial Weights')
axes[0].set_xlabel('Post-synaptic neuron')
axes[0].set_ylabel('Pre-synaptic neuron')
plt.colorbar(im1, ax=axes[0])

im2 = axes[1].imshow(syn_test.R().detach().numpy(), aspect='auto', cmap='hot', vmin=0, vmax=1)
axes[1].set_title(f'R (64×200) — Initial Resistance (r_init={config["r_init"]})')
axes[1].set_xlabel('Post-synaptic neuron')
axes[1].set_ylabel('Pre-synaptic neuron')
plt.colorbar(im2, ax=axes[1])

plt.tight_layout()
run_saver.save_figure(fig, "06_resistance_synapse")
plt.show()
print("\nResistanceSynapse verified. STE gradients confirmed.")
```

- [ ] **Step 2: Commit**

```bash
git add snn_surrogate_notebook.ipynb
git commit -m "feat: add Cell 6 ResistanceSynapse with STE gating and sanity checks"
```

---

### Task 5: Cell 7 — Surrogate Gradient Visualization

**Files:**
- Modify: `snn_surrogate_notebook.ipynb`

- [ ] **Step 1: Add Cell 7**

```python
# Educational visualization: why surrogate gradients work
V_range = torch.linspace(-2.5, 2.5, 600)
threshold = 0.0   # center at 0 for clarity
beta      = config['surrogate_beta']

# Forward: Heaviside
heaviside = (V_range >= threshold).float()

# Backward: fast sigmoid surrogate gradient
dV          = beta * torch.abs(V_range - threshold)
surrogate   = 1.0 / (1.0 + dV) ** 2

# For context: sigmoid approximation
sigmoid_approx = torch.sigmoid(beta * (V_range - threshold))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: forward pass — what the neuron actually computes
axes[0].plot(V_range.numpy(), heaviside.numpy(), 'b-', linewidth=2.5,
             label='Heaviside (true forward pass)')
axes[0].plot(V_range.numpy(), sigmoid_approx.numpy(), 'r--', linewidth=1.5,
             alpha=0.6, label=f'Sigmoid (β={beta}) — for reference only')
axes[0].axvline(x=threshold, color='gray', linestyle=':', alpha=0.5, label='Threshold θ')
axes[0].set_xlabel('Membrane Potential V')
axes[0].set_ylabel('Spike output  f(V)')
axes[0].set_title('Forward Pass\nHeaviside step (not differentiable)')
axes[0].legend(fontsize=9)
axes[0].set_ylim(-0.1, 1.2)

# Right: backward pass — the smooth gradient we substitute
axes[1].plot(V_range.numpy(), surrogate.numpy(), 'g-', linewidth=2.5,
             label=f'Fast sigmoid surrogate (β={beta})')
axes[1].fill_between(V_range.numpy(), surrogate.numpy(), alpha=0.15, color='green')
axes[1].axvline(x=threshold, color='gray', linestyle=':', alpha=0.5, label='Threshold θ')
axes[1].set_xlabel('Membrane Potential V')
axes[1].set_ylabel('Surrogate gradient  g(V)')
axes[1].set_title(f'Backward Pass (BPTT)\nSurrogate: 1 / (1 + {beta}·|V − θ|)²')
axes[1].legend(fontsize=9)
axes[1].set_ylim(-0.05, 1.1)

plt.suptitle(
    'Surrogate Gradient Learning: Real spikes forward, smooth gradients backward',
    fontsize=12, y=1.02
)
plt.tight_layout()
run_saver.save_figure(fig, "07_surrogate_gradient_curve")
plt.show()

print("Key insight: gradient is largest when V ≈ threshold, decays away from it.")
print(f"Peak gradient = 1.0 at V = threshold = {threshold}")
print(f"At V = threshold ± 0.1: gradient = {1.0 / (1.0 + beta * 0.1)**2:.3f}")
```

- [ ] **Step 2: Commit**

```bash
git add snn_surrogate_notebook.ipynb
git commit -m "feat: add Cell 7 surrogate gradient vs Heaviside visualization"
```

---

### Task 6: Cells 8–9 — Loss/Optimizer + ResistanceSNN Class

**Files:**
- Modify: `snn_surrogate_notebook.ipynb`

- [ ] **Step 1: Add Cell 8 — Loss function + optimizer**

```python
print("=== Loss Function + Optimizer ===\n")
print("Loss: cross-entropy on output spike counts (summed over T=25 timesteps)")
print("  - Higher spike count = stronger class vote")
print("  - Treat spike_count vector as unnormalized logits\n")

# Toy example
example_counts = torch.tensor([1.0, 0.0, 8.0, 2.0, 0.0, 1.0, 0.0, 3.0, 0.0, 1.0])
true_label = torch.tensor([2])

loss_val   = F.cross_entropy(example_counts.unsqueeze(0), true_label)
pred_class = example_counts.argmax().item()

print(f"Spike counts: {[int(x) for x in example_counts.tolist()]}")
print(f"True label:   {true_label.item()}")
print(f"Predicted:    {pred_class}  {'✓' if pred_class == 2 else '✗'}")
print(f"Loss:         {loss_val.item():.4f}")
print()
print("Optimizer: Adam([W1, R1_logit, W2, R2_logit], lr=1e-3)")
print("Gradient clipping: clip_grad_norm_(..., max_norm=1.0)")
print("Post-step: W1.clamp_(min=0), W2.clamp_(min=0)  # keep weights non-negative")
print()

# Verify gradient flows through SurrogateSpike into upstream weights
W_tiny  = nn.Parameter(torch.abs(torch.randn(4, 2)) * 0.1)
V_in    = torch.ones(4)
current = (V_in.unsqueeze(-1) * W_tiny).sum(0)          # synapse-like forward
spikes  = SurrogateSpike.apply(current, 0.3, 25.0)      # spike with surrogate
loss    = F.cross_entropy(spikes.unsqueeze(0), torch.tensor([1]))
loss.backward()
print(f"W_tiny.grad non-None: {W_tiny.grad is not None}")   # True
print(f"W_tiny.grad:  {W_tiny.grad}")                        # non-zero values
print("\nLoss + optimizer setup confirmed.")
```

- [ ] **Step 2: Add Cell 9 — ResistanceSNN**

```python
class ResistanceSNN:
    """
    Full Resistance-Gated Spiking Neural Network.

    Architecture:
      Input (64)
        → ResistanceSynapse(W₁, R₁_logit): 64 → 200
        → LIFLayer(200 neurons, threshold=1.2, inhibition=0.3)
        → ResistanceSynapse(W₂, R₂_logit): 200 → 10
        → LIFLayer(10 neurons, threshold=0.6, inhibition=0.8)
        → sum spikes over T

    Forward pass:  biological (LIF neurons, binary spikes, resistance gating)
    Backward pass: BPTT with SurrogateSpike gradients (machine learning)

    No nn.Linear. No framework layers. Synapse math is explicit.
    """

    def __init__(self, config):
        self.config = config
        n_in  = config['n_input']
        n_h   = config['n_hidden']
        n_out = config['n_output']

        self.syn1 = ResistanceSynapse(n_in,  n_h,  config)
        self.syn2 = ResistanceSynapse(n_h,   n_out, config)

        self.hidden = LIFLayer(
            n_neurons          = n_h,
            threshold          = config['threshold_hidden'],
            inhibition_strength= config['inhibition_hidden'],
            beta               = config['beta'],
            surrogate_beta     = config['surrogate_beta']
        )
        self.output = LIFLayer(
            n_neurons          = n_out,
            threshold          = config['threshold_output'],
            inhibition_strength= config['inhibition_output'],
            beta               = config['beta'],
            surrogate_beta     = config['surrogate_beta']
        )

    def forward(self, spike_trains, training=True):
        """
        Process a full spike-train sequence.

        Args:
            spike_trains: (T, n_input) float tensor
            training: True = stochastic STE; False = deterministic

        Returns:
            output_spike_counts: (n_output,) summed spikes over T
        """
        self.hidden.reset()
        self.output.reset()

        output_total = torch.zeros(self.config['n_output'])
        self._last_hidden = []
        self._last_output = []

        for t in range(spike_trains.shape[0]):
            inp = spike_trains[t]

            hidden_current = self.syn1.forward(inp, training=training)
            hidden_spikes  = self.hidden.step(hidden_current)

            output_current = self.syn2.forward(hidden_spikes, training=training)
            output_spikes  = self.output.step(output_current)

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

    def optimizer_params(self):
        """Flat list of all learnable parameters for the Adam optimizer."""
        return [self.syn1.W, self.syn1.R_logit, self.syn2.W, self.syn2.R_logit]


# Instantiate
snn = ResistanceSNN(config)

# Save initial W1 for Viz 2 (Cell 13)
W1_initial = snn.syn1.W.detach().clone().numpy()

# Sanity checks
test_st = rate_encode(X_train[0], config['T'])

with torch.no_grad():
    counts = snn.forward(test_st, training=False)

print(f"Forward pass output shape:  {counts.shape}")   # (10,)
print(f"Output spike counts:        {counts.detach().numpy().astype(int)}")
print(f"Predicted:  {counts.argmax().item()}  (true: {y_train[0]})")
print(f"\nInitial test accuracy: {snn.evaluate(X_test, y_test):.1%}  (expect ~10%)")
print(f"W1_initial saved. Shape: {W1_initial.shape}")
print(f"\nAll {len(snn.optimizer_params())} parameter tensors registered for optimizer.")
```

Expected: `Forward pass output shape: torch.Size([10])`, accuracy ~10%

- [ ] **Step 3: Commit**

```bash
git add snn_surrogate_notebook.ipynb
git commit -m "feat: add Cell 8 loss/optimizer + Cell 9 ResistanceSNN class"
```

---

### Task 7: Cell 10 — Training Loop

**Files:**
- Modify: `snn_surrogate_notebook.ipynb`

- [ ] **Step 1: Add Cell 10**

```python
# ═══════════════════════════════════════════════════════════════
# SURROGATE GRADIENT TRAINING
# Single phase, 50 epochs, batch_size=64, Adam optimizer
# No unsupervised pre-training — gradients handle credit assignment
# ═══════════════════════════════════════════════════════════════

optimizer = torch.optim.Adam(snn.optimizer_params(), lr=config['lr'])

train_accuracies = []
test_accuracies  = []
epoch_losses     = []
mean_r1_history  = []
mean_r2_history  = []

print("Starting training...")
print(f"{'Ep':>4} {'Loss':>7} {'Train%':>7} {'Test%':>7} {'R1':>6} {'R2':>6}")
print("─" * 45)

t0 = time.time()

for epoch in range(config['n_epochs']):
    perm      = torch.randperm(len(X_train_t))
    X_shuf    = X_train_t[perm]
    y_shuf    = y_train_t[perm]
    batch_losses = []

    for bs in range(0, len(X_shuf), config['batch_size']):
        bX = X_shuf[bs : bs + config['batch_size']]
        by = y_shuf[bs : bs + config['batch_size']]

        optimizer.zero_grad()

        losses = []
        for i in range(len(bX)):
            st     = rate_encode(bX[i], config['T'])
            counts = snn.forward(st, training=True)
            loss   = F.cross_entropy(counts.unsqueeze(0), by[i].unsqueeze(0))
            losses.append(loss)

        batch_loss = torch.stack(losses).mean()
        batch_loss.backward()

        torch.nn.utils.clip_grad_norm_(snn.optimizer_params(),
                                        max_norm=config['grad_clip'])
        optimizer.step()

        with torch.no_grad():
            snn.syn1.W.clamp_(min=0.0)
            snn.syn2.W.clamp_(min=0.0)

        batch_losses.append(batch_loss.item())

    avg_loss  = float(np.mean(batch_losses))
    train_acc = snn.evaluate(X_train, y_train)
    test_acc  = snn.evaluate(X_test,  y_test)
    r1        = snn.syn1.mean_R()
    r2        = snn.syn2.mean_R()

    train_accuracies.append(train_acc)
    test_accuracies.append(test_acc)
    epoch_losses.append(avg_loss)
    mean_r1_history.append(r1)
    mean_r2_history.append(r2)

    print(f"{epoch+1:>4} {avg_loss:>7.4f} {train_acc:>6.1%} {test_acc:>6.1%} "
          f"{r1:>6.3f} {r2:>6.3f}")

training_time = time.time() - t0
print(f"\nDone! {training_time:.0f}s  ({training_time/60:.1f} min)")
```

- [ ] **Step 2: Note on training time**

This cell runs ~5–15 minutes on CPU (50 epochs × 1437 samples × 25 timesteps). The training loop is intentionally unoptimized for readability. Per-epoch accuracy printed live so progress is visible.

- [ ] **Step 3: Commit**

```bash
git add snn_surrogate_notebook.ipynb
git commit -m "feat: add Cell 10 training loop (50 epochs, Adam, BPTT)"
```

---

### Task 8: Cells 11–12 — Results + Viz 1

**Files:**
- Modify: `snn_surrogate_notebook.ipynb`

- [ ] **Step 1: Add Cell 11 — Results summary**

```python
final_train_acc = train_accuracies[-1]
final_test_acc  = test_accuracies[-1]

print("=" * 50)
print("FINAL RESULTS")
print("=" * 50)
print(f"Train accuracy:  {final_train_acc:.1%}")
print(f"Test  accuracy:  {final_test_acc:.1%}")
print(f"Training time:   {training_time:.0f}s  ({training_time/60:.1f} min)")
print()

if final_test_acc >= 0.85:
    tier = "Excellent — surrogate gradients at peak performance!"
elif final_test_acc >= 0.70:
    tier = "Great — well above target"
elif final_test_acc >= 0.60:
    tier = "Good — target achieved (≥60%)"
elif final_test_acc >= 0.50:
    tier = "Acceptable — above random chance"
else:
    tier = "Below target — check Known Failure Modes in spec"

print(f"Status: {tier}")
print()

# Quick accuracy curve
epochs_arr = np.arange(1, len(train_accuracies) + 1)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(epochs_arr, [a * 100 for a in train_accuracies], 'b-o', markersize=3, label='Train')
ax.plot(epochs_arr, [a * 100 for a in test_accuracies],  'r-o', markersize=3, label='Test')
ax.axhline(y=60, color='gray', linestyle='--', alpha=0.7, label='Target (60%)')
ax.set_xlabel('Epoch')
ax.set_ylabel('Accuracy (%)')
ax.set_title(f'Surrogate SNN — Final Test: {final_test_acc:.1%}')
ax.legend()
plt.tight_layout()
run_saver.save_figure(fig, "11_accuracy_plot")
plt.show()
```

- [ ] **Step 2: Add Cell 12 — Viz 1 (3-subplot training curves)**

```python
epochs_arr = np.arange(1, len(epoch_losses) + 1)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 1. Loss
axes[0].plot(epochs_arr, epoch_losses, color='purple', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Cross-Entropy Loss')
axes[0].set_title('Training Loss')

# 2. Accuracy
axes[1].plot(epochs_arr, [a * 100 for a in train_accuracies],
             'b-', linewidth=2, label='Train')
axes[1].plot(epochs_arr, [a * 100 for a in test_accuracies],
             'r-', linewidth=2, label='Test')
axes[1].axhline(y=60, color='gray', linestyle='--', alpha=0.7, label='Target (60%)')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy (%)')
axes[1].set_title('Train / Test Accuracy')
axes[1].legend()

# 3. Resistance evolution
axes[2].plot(epochs_arr, mean_r1_history, 'b-', linewidth=2,
             label='Mean R₁ (input→hidden)')
axes[2].plot(epochs_arr, mean_r2_history, 'r-', linewidth=2,
             label='Mean R₂ (hidden→output)')
axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('Mean Resistance')
axes[2].set_title('Resistance Evolution')
axes[2].set_ylim(0, 1)
axes[2].legend()

plt.suptitle('Viz 1: Surrogate-Gradient SNN — Training Curves', fontsize=13)
plt.tight_layout()
run_saver.save_figure(fig, "12_viz1_training_curves")
plt.show()
```

- [ ] **Step 3: Commit**

```bash
git add snn_surrogate_notebook.ipynb
git commit -m "feat: add Cell 11 results summary + Cell 12 Viz 1 training curves"
```

---

### Task 9: Cells 13–14 — Viz 2, Viz 3, Viz 4

**Files:**
- Modify: `snn_surrogate_notebook.ipynb`

- [ ] **Step 1: Add Cell 13 — Viz 2 (receptive fields)**

```python
def visualize_receptive_fields(W, title, n_show=100, img_shape=(8, 8)):
    """
    Show W1 columns as receptive fields (what each hidden neuron responds to).
    Each column of W (n_input × n_hidden) = one hidden neuron's pattern.
    """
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
    'Viz 2a: W₁ Receptive Fields — Before Training (random init)',
    n_show=100
)
run_saver.save_figure(fig_before, "13_viz2_receptive_fields_before")
plt.show()

fig_after = visualize_receptive_fields(
    W1_trained,
    'Viz 2b: W₁ Receptive Fields — After Training (digit/stroke detectors)',
    n_show=100
)
run_saver.save_figure(fig_after, "13_viz2_receptive_fields_after")
plt.show()

print("After training, fields should show stroke detectors or digit-like patterns.")
print(f"W1_initial range: [{W1_initial.min():.3f}, {W1_initial.max():.3f}]")
print(f"W1_trained range: [{W1_trained.min():.3f}, {W1_trained.max():.3f}]")
```

- [ ] **Step 2: Add Cell 14 — Viz 3 (resistance heatmaps) + Viz 4 (spike rasters)**

```python
# ── Viz 3: Resistance heatmaps ──────────────────────────────
R1 = snn.syn1.R().detach().numpy()   # (64, 200)
R2 = snn.syn2.R().detach().numpy()   # (200, 10)

fig3, axes = plt.subplots(1, 2, figsize=(16, 5))

im1 = axes[0].imshow(R1, aspect='auto', cmap='hot', vmin=0, vmax=1)
axes[0].set_title(f'R₁ ({R1.shape[0]}×{R1.shape[1]}) — Input→Hidden Resistance')
axes[0].set_xlabel('Hidden neuron')
axes[0].set_ylabel('Input pixel')
plt.colorbar(im1, ax=axes[0])

im2 = axes[1].imshow(R2, aspect='auto', cmap='hot', vmin=0, vmax=1)
axes[1].set_title(f'R₂ ({R2.shape[0]}×{R2.shape[1]}) — Hidden→Output Resistance')
axes[1].set_xlabel('Output neuron (digit 0–9)')
axes[1].set_ylabel('Hidden neuron')
axes[1].set_xticks(range(10))
axes[1].set_xticklabels(range(10))
plt.colorbar(im2, ax=axes[1])

plt.suptitle('Viz 3: Resistance Heatmaps — Low R = Reliable Synapse', fontsize=12)
plt.tight_layout()
run_saver.save_figure(fig3, "14_viz3_resistance_heatmaps")
plt.show()

print(f"R₁ mean: {R1.mean():.3f}  (init was {config['r_init']})")
print(f"R₂ mean: {R2.mean():.3f}  (init was {config['r_init']})")

# ── Viz 4: Output spike rasters (one sample per digit) ──────
fig4, axes = plt.subplots(2, 5, figsize=(15, 6))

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
run_saver.save_figure(fig4, "14_viz4_spike_rasters")
plt.show()
```

- [ ] **Step 3: Commit**

```bash
git add snn_surrogate_notebook.ipynb
git commit -m "feat: add Cell 13 Viz 2 receptive fields + Cell 14 Viz 3+4"
```

---

### Task 10: Cells 15–16 — Viz 5, 6, 7

**Files:**
- Modify: `snn_surrogate_notebook.ipynb`

- [ ] **Step 1: Add Cell 15 — Viz 5 (confusion matrix) + Viz 6 (per-digit R2)**

```python
# ── Viz 5: Confusion matrix ──────────────────────────────────
y_pred = [snn.predict(X_test[i]) for i in range(len(X_test))]
cm     = confusion_matrix(y_test, y_pred)

fig5, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
plt.colorbar(im, ax=ax)
ax.set_xticks(range(10))
ax.set_yticks(range(10))
ax.set_xticklabels(range(10))
ax.set_yticklabels(range(10))
ax.set_xlabel('Predicted Label')
ax.set_ylabel('True Label')
ax.set_title(f'Viz 5: Confusion Matrix — Test Accuracy: {final_test_acc:.1%}')

thresh = cm.max() / 2.0
for i in range(10):
    for j in range(10):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=8,
                color='white' if cm[i, j] > thresh else 'black')

plt.tight_layout()
run_saver.save_figure(fig5, "15_viz5_confusion_matrix")
plt.show()

# ── Viz 6: Per-digit R2 profiles ────────────────────────────
R2 = snn.syn2.R().detach().numpy()   # (200, 10)

fig6, axes = plt.subplots(2, 5, figsize=(15, 6))
for digit in range(10):
    ax     = axes[digit // 5][digit % 5]
    r2_col = R2[:, digit]
    ax.plot(r2_col, 'b-', alpha=0.5, linewidth=0.8)
    ax.axhline(y=r2_col.mean(), color='r', linestyle='--', linewidth=1.5,
               label=f'Mean={r2_col.mean():.3f}')
    ax.set_title(f'Digit {digit}')
    ax.set_xlabel('Hidden neuron')
    ax.set_ylabel('R₂')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)

plt.suptitle('Viz 6: Per-Digit R₂ Profiles (Hidden→Output)\n'
             'Low R = reliable pathway for that digit', fontsize=12)
plt.tight_layout()
run_saver.save_figure(fig6, "15_viz6_per_digit_r2")
plt.show()
```

- [ ] **Step 2: Add Cell 16 — Viz 7 (full pipeline walkthrough)**

```python
# Find a correctly classified test sample
sample_idx  = None
output_counts = None

for idx in range(len(X_test)):
    st     = rate_encode(X_test[idx], config['T'])
    with torch.no_grad():
        counts = snn.forward(st, training=False)
    if int(counts.argmax().item()) == int(y_test[idx]):
        sample_idx    = idx
        output_counts = counts.detach().numpy()
        break
else:
    # Fallback: no correctly classified sample found (accuracy may be <10%)
    sample_idx = 0
    st = rate_encode(X_test[0], config['T'])
    with torch.no_grad():
        counts = snn.forward(st, training=False)
    output_counts = counts.detach().numpy()
    print("Warning: no correctly classified sample found. Using index 0.")

pred_class = int(np.argmax(output_counts))
true_label = int(y_test[sample_idx])
print(f"Showing digit {true_label} — predicted as {pred_class}")

# Re-run forward to get spike rasters for this sample
st = rate_encode(X_test[sample_idx], config['T'])
with torch.no_grad():
    _ = snn.forward(st, training=False)

hidden_raster = np.array(snn._last_hidden)   # (T, 200)
output_raster = np.array(snn._last_output)   # (T, 10)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# (a) Input image
axes[0, 0].imshow(X_test[sample_idx].reshape(8, 8), cmap='gray_r')
axes[0, 0].set_title(f'(a) Input Image — Digit {true_label}')
axes[0, 0].axis('off')

# (b) Rate-coded spike trains
spike_trains_np = st.numpy()
axes[0, 1].spy(spike_trains_np.T, markersize=1.5, aspect='auto')
axes[0, 1].set_title(f'(b) Rate-Coded Spike Trains (T={config["T"]})')
axes[0, 1].set_xlabel('Timestep')
axes[0, 1].set_ylabel('Input pixel')

# (c) Hidden layer spike raster
axes[1, 0].spy(hidden_raster.T, markersize=1, aspect='auto')
axes[1, 0].set_title('(c) Hidden Layer Spikes (200 neurons)')
axes[1, 0].set_xlabel('Timestep')
axes[1, 0].set_ylabel('Hidden neuron')

# (d) Output spike counts bar chart
colors = ['green' if i == pred_class else 'steelblue' for i in range(10)]
axes[1, 1].bar(range(10), output_counts, color=colors)
axes[1, 1].set_title(f'(d) Output Spike Counts\nPredicted: {pred_class}  (True: {true_label})')
axes[1, 1].set_xlabel('Digit class')
axes[1, 1].set_ylabel('Spike count')
axes[1, 1].set_xticks(range(10))

plt.suptitle(f'Viz 7: Full Pipeline — Digit {true_label} → Predicted {pred_class}', fontsize=13)
plt.tight_layout()
run_saver.save_figure(fig, "16_viz7_pipeline_walkthrough")
plt.show()
```

- [ ] **Step 3: Commit**

```bash
git add snn_surrogate_notebook.ipynb
git commit -m "feat: add Cell 15 Viz 5+6 + Cell 16 Viz 7 pipeline walkthrough"
```

---

### Task 11: Cells 17–18 — MNIST Guide + RunSaver Finalize

**Files:**
- Modify: `snn_surrogate_notebook.ipynb`

- [ ] **Step 1: Add Cell 17 — MNIST swap-in guide (markdown)**

```markdown
## MNIST Swap-In Guide

Upgrading from 8×8 sklearn digits (64 inputs) to 28×28 MNIST (784 inputs) requires two changes.

### 1. Config

```python
config['n_input'] = 784
```

### 2. Replace Cell 3 (data loading)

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

### Expected performance

| Setting | Accuracy target | Training time |
|---|---|---|
| 8×8 sklearn digits | 70–85% | 5–15 min CPU |
| 28×28 MNIST | 85–95% | ~2× per epoch |

Consider reducing `n_hidden` to 100 or `n_epochs` to 20 for quick MNIST tests.
```

- [ ] **Step 2: Add Cell 18 — finalize**

```python
# ═══════════════════════════════════════════════════════════════
# RUN SAVING — Automatic output persistence
# This cell runs last and saves everything to the run folder.
# The run folder (created in Cell 2) now contains all plots.
# finalize() adds metrics.json and a copy of this notebook.
# ═══════════════════════════════════════════════════════════════

metrics = {
    "timestamp":             datetime.now().isoformat(),
    "final_test_accuracy":   float(final_test_acc),
    "final_train_accuracy":  float(final_train_acc),
    "training_time_seconds": float(training_time),
    "config":                config,
    "train_accuracies":      train_accuracies,
    "test_accuracies":       test_accuracies,
    "losses":                epoch_losses,
    "mean_r1_per_epoch":     mean_r1_history,
    "mean_r2_per_epoch":     mean_r2_history,
}

run_saver.finalize(metrics)
```

Expected output:
```
Run saved to: runs/2026-03-18_HH-MM-SS
  13 plots
  metrics.json
  notebook copy: snn_surrogate_notebook_2026-03-18_HH-MM-SS.ipynb
```

- [ ] **Step 3: Final commit**

```bash
git add snn_surrogate_notebook.ipynb
git commit -m "feat: add Cell 17 MNIST guide + Cell 18 RunSaver finalize — notebook complete"
```

---

## Verification Checklist

Before declaring the notebook complete, verify each item by running the notebook top-to-bottom:

- [ ] Cell 2 creates `runs/YYYY-MM-DD_HH-MM-SS/` on first run
- [ ] Cell 3 prints `Training set: 1437 samples`, `Test set: 360 samples`
- [ ] Cell 4 prints spike train shape `(25, 64)` and mean firing rate ≈ mean pixel intensity
- [ ] Cell 5 gradient check prints non-zero, non-None surrogate gradients
- [ ] Cell 6 prints mean R ≈ 0.3 and block rate ≈ 0.3
- [ ] Cell 9 initial test accuracy ≈ 10%
- [ ] Cell 10 loss decreases over epochs; accuracy rises above 50% by epoch 25
- [ ] Cell 11 final test accuracy ≥ 60% (target range 70–85%)
- [ ] Cell 14 R1/R2 heatmaps show variation (not uniform 0.3)
- [ ] Cell 13 trained receptive fields look different from random init
- [ ] Cell 18 creates `metrics.json` and notebook copy in run folder

## Known Failure Modes (from spec)

| Symptom | Fix |
|---|---|
| Loss → NaN | Gradient clipping at `max_norm=1.0` should prevent this; check STE formula |
| Accuracy stalls at 10% | Lower `threshold_output` from 0.6 to 0.4, or increase `w_init_scale` |
| Vanishing gradients | Increase `surrogate_beta` from 25 to 50 |
| R collapses to R_min | Verify STE: `gate = gate_sample - gate_prob.detach() + gate_prob` |
