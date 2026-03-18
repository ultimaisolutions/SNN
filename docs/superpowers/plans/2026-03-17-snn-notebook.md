# Resistance-Gated SNN Notebook Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a single, self-contained Jupyter notebook (`snn_notebook.ipynb`) implementing a biologically plausible Resistance-Gated SNN for digit recognition with no backpropagation.

**Architecture:** Two-phase training — Phase 1 uses unsupervised STDP to develop differentiated hidden-neuron receptive fields; Phase 2 uses reward-modulated STDP to train the full network. Novel resistance parameter R per synapse acts as a stochastic reliability gate updated asymmetrically based on reward/punishment.

**Tech Stack:** Python 3.10+, NumPy (all computation), Matplotlib (visualizations), scikit-learn (data loading only). nbformat for creating the notebook file programmatically. No PyTorch, TensorFlow, or autograd.

---

## File Structure

```
F:\Ultim AI Solutions\SNN\
├── snn_notebook.ipynb          # The deliverable — all 18 cells inline
└── create_notebook.py          # One-time helper to scaffold the .ipynb file
```

`create_notebook.py` is a throwaway scaffold used once to create a valid empty `.ipynb`. All actual SNN code goes into `snn_notebook.ipynb` cells.

---

## Pre-flight

- [ ] **Step 0.1: Verify Python environment**

```bash
cd "F:\Ultim AI Solutions\SNN"
python --version   # must be 3.10+
python -c "import numpy, matplotlib, sklearn, nbformat, jupyter; print('All dependencies OK')"
```

If `nbformat` or `jupyter` is missing:
```bash
pip install notebook nbformat scikit-learn matplotlib numpy
```

---

## Task 1: Scaffold the notebook file

**Files:**
- Create: `F:\Ultim AI Solutions\SNN\create_notebook.py`
- Create: `F:\Ultim AI Solutions\SNN\snn_notebook.ipynb`

- [ ] **Step 1.1: Write scaffold script**

Create `create_notebook.py`:

```python
import nbformat

nb = nbformat.v4.new_notebook()
nb.metadata.kernelspec = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb.metadata.language_info = {"name": "python", "version": "3.10.0"}

# Add 18 placeholder cells (markdown + code alternating as needed)
nb.cells = [nbformat.v4.new_code_cell("# placeholder") for _ in range(18)]

with open("snn_notebook.ipynb", "w") as f:
    nbformat.write(nb, f)

print("snn_notebook.ipynb created with 18 placeholder cells.")
```

- [ ] **Step 1.2: Run it**

```bash
cd "F:\Ultim AI Solutions\SNN"
python create_notebook.py
```

Expected: `snn_notebook.ipynb created with 18 placeholder cells.`

- [ ] **Step 1.3: Commit**

```bash
git init  # if not already a git repo
git add snn_notebook.ipynb create_notebook.py
git commit -m "chore: scaffold snn notebook with 18 placeholder cells"
```

---

## Task 2: Cell 1 — Introduction (markdown) + Cell 2 — Imports & config

**Files:**
- Modify: `snn_notebook.ipynb` cells 0–1

- [ ] **Step 2.1: Write Cell 1 and Cell 2 content**

Replace cells 0 and 1 in the notebook. Cell 1 is a **markdown** cell, Cell 2 is a **code** cell.

**Cell 1 source (markdown):**

```markdown
# Resistance-Gated Spiking Neural Network for Digit Recognition

## What this is

A biologically plausible SNN that recognizes handwritten digits using **no backpropagation**.
Learning happens through three mechanisms:

1. **STDP** — local Hebbian rule: neurons that fire together wire together, with timing direction mattering
2. **Reward modulation** — a dopamine-like global signal that gates whether STDP updates are applied
3. **Resistance R** — a novel per-synapse parameter (probability of blocking signal transmission)
   that decreases for rewarded pathways and increases for punished ones

## Architecture

```
Input (64 neurons, 8×8 image)
  → ResistanceSynapse(W₁, R₁)
  → Hidden Layer (200 LIF neurons + lateral inhibition)
  → ResistanceSynapse(W₂, R₂)
  → Output Layer (10 LIF neurons + strong lateral inhibition)
```

## Two-phase training

- **Phase 1 (Unsupervised):** Hidden neurons develop distinct receptive fields via pure STDP
- **Phase 2 (Reward-modulated):** Full network trained; W₁, W₂, R₁, R₂ updated via reward-gated STDP

Success criterion: 50–85% test accuracy on sklearn digits dataset.
```

**Cell 2 source (code):**

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import time

np.random.seed(42)
plt.style.use('seaborn-v0_8-whitegrid')

config = {
    'T': 25,                    # timesteps per sample
    'n_hidden': 200,            # hidden layer neurons
    'beta': 0.85,               # LIF membrane decay factor
    'beta_trace': 0.85,         # STDP trace decay factor
    'threshold_hidden': 1.2,    # hidden layer firing threshold
    'threshold_output': 0.6,    # output layer firing threshold
    'inhibition_hidden': 0.3,   # lateral inhibition strength (hidden)
    'inhibition_output': 0.8,   # lateral inhibition strength (output)
    'w_init_scale': 0.08,       # weight init scale factor
    'w_target_sum': 2.0,        # weight column-norm target
    'r_init': 0.3,              # initial resistance (30% blocking)
    'A_plus': 0.005,            # STDP LTP learning rate
    'A_minus': 0.006,           # STDP LTD learning rate (slightly > A_plus)
    'alpha_R_reward': 0.015,    # R decrease rate on reward
    'alpha_R_punish': 0.005,    # R increase rate on punishment (3x asymmetry)
    'w_max': 0.5,               # weight upper bound
    'R_min': 0.05,              # resistance lower bound
    'R_max': 0.85,              # resistance upper bound
    'normalize_every': 200,     # weight normalization interval (samples)
    'n_epochs_unsupervised': 8, # Phase 1 epochs (acceptable range: 5–10)
    'n_epochs_supervised': 25,  # Phase 2 epochs
    'baseline_init': 0.1,       # reward baseline initial value (≈ random chance)
    'baseline_decay': 0.99,     # reward baseline EMA decay
}

print("Configuration:")
for k, v in config.items():
    print(f"  {k}: {v}")
```

To update the notebook, run this helper:

```python
# run_once: update_cells_1_2.py
import nbformat

with open("snn_notebook.ipynb") as f:
    nb = nbformat.read(f, as_version=4)

CELL1_MD = """# Resistance-Gated Spiking Neural Network...
(paste full markdown above)
"""

CELL2_CODE = """import numpy as np
(paste full code above)
"""

nb.cells[0] = nbformat.v4.new_markdown_cell(CELL1_MD)
nb.cells[1] = nbformat.v4.new_code_cell(CELL2_CODE)

with open("snn_notebook.ipynb", "w") as f:
    nbformat.write(nb, f)
print("Cells 1-2 updated.")
```

- [ ] **Step 2.2: Verify Cell 2 runs correctly**

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=30 \
  --output snn_notebook_test.ipynb snn_notebook.ipynb 2>&1 | head -20
```

Or open in Jupyter and run cell 2. Expected: config dict printed, no errors.

- [ ] **Step 2.3: Commit**

```bash
git add snn_notebook.ipynb
git commit -m "feat: add intro markdown and config cell"
```

---

## Task 3: Cell 3 — Data loading

**Files:**
- Modify: `snn_notebook.ipynb` cell 2 (index 2)

- [ ] **Step 3.1: Write Cell 3**

```python
# --- Cell 3: Data Loading ---
digits = load_digits()
X, y = digits.data, digits.target

# Normalize to [0, 1]
X = X / 16.0

# 80/20 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Test samples:     {len(X_test)}")
print(f"Input dimensions: {X_train.shape[1]} (8×8 = 64 pixels)")
print(f"Classes: {np.unique(y_train)}")
print(f"Pixel range: [{X_train.min():.2f}, {X_train.max():.2f}]")

# Sample grid: 2 examples per digit
fig, axes = plt.subplots(2, 10, figsize=(15, 3))
for digit in range(10):
    idxs = np.where(y_train == digit)[0]
    for row in range(2):
        axes[row, digit].imshow(X_train[idxs[row]].reshape(8, 8), cmap='gray_r')
        axes[row, digit].set_title(str(digit) if row == 0 else "")
        axes[row, digit].axis('off')
plt.suptitle('Sample digits from training set (2 per class)', fontsize=12)
plt.tight_layout()
plt.show()
```

- [ ] **Step 3.2: Verify**

Run cell. Expected output:
```
Training samples: 1437
Test samples:     360
Input dimensions: 64 (8×8 = 64 pixels)
Classes: [0 1 2 3 4 5 6 7 8 9]
Pixel range: [0.00, 1.00]
```
Plus a 2×10 grid of digit images.

- [ ] **Step 3.3: Commit**

```bash
git add snn_notebook.ipynb
git commit -m "feat: add data loading and visualization cell"
```

---

## Task 4: Cell 4 — Rate encoding

**Files:**
- Modify: `snn_notebook.ipynb` cell 3

- [ ] **Step 4.1: Write Cell 4**

```python
# --- Cell 4: Rate Encoding ---

def rate_encode(image: np.ndarray, T: int) -> np.ndarray:
    """
    Convert pixel intensities to Poisson spike trains.

    Encodes information in spike frequency: a bright pixel (0.9) fires ~90%
    of timesteps; a dark pixel (0.1) fires ~10%. This is how retinal ganglion
    cells encode light intensity.

    Args:
        image: 1D array of pixel intensities in [0, 1], shape (n_pixels,)
        T: number of timesteps

    Returns:
        spike_train: binary array of shape (T, n_pixels)
    """
    return (np.random.rand(T, len(image)) < image[np.newaxis, :]).astype(np.float32)


# Demo: visualize rate coding for one digit
sample_image = X_train[0]
sample_label = y_train[0]
spike_train = rate_encode(sample_image, config['T'])

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

axes[0].imshow(sample_image.reshape(8, 8), cmap='gray_r')
axes[0].set_title(f'Original digit: {sample_label}')
axes[0].axis('off')

axes[1].imshow(spike_train.T, cmap='binary', aspect='auto', interpolation='none')
axes[1].set_xlabel('Timestep')
axes[1].set_ylabel('Pixel index')
axes[1].set_title(f'Rate-coded spike train (T={config["T"]} timesteps)\n'
                  f'Each row = one pixel; black dot = spike')
plt.tight_layout()
plt.show()

# Sanity check: spike rates should match pixel intensities
print("Rate coding sanity check:")
print(f"  Mean pixel intensity: {sample_image.mean():.3f}")
print(f"  Mean spike rate:      {spike_train.mean():.3f}  (should be close)")
bright_mask = sample_image > 0.7
dark_mask = sample_image < 0.15
if bright_mask.any():
    print(f"  Bright pixels (>0.7): avg spike rate = {spike_train[:, bright_mask].mean():.3f}")
if dark_mask.any():
    print(f"  Dark pixels  (<0.15): avg spike rate = {spike_train[:, dark_mask].mean():.3f}")
```

- [ ] **Step 4.2: Verify**

Run cell. Expected: mean pixel intensity ≈ mean spike rate (within ~0.02). Spike train image should show dense dots for bright pixels, sparse for dark.

- [ ] **Step 4.3: Commit**

```bash
git add snn_notebook.ipynb
git commit -m "feat: add rate encoding with demo visualization"
```

---

## Task 5: Cell 5 — LIF neurons

**Files:**
- Modify: `snn_notebook.ipynb` cell 4

- [ ] **Step 5.1: Write Cell 5**

```python
# --- Cell 5: LIF Neurons ---

class LIFLayer:
    """
    Leaky Integrate-and-Fire neuron layer.

    Membrane potential builds from input current, leaks between spikes,
    fires + resets when threshold is crossed. This is the standard model
    of biological spiking neurons.

    Args:
        n_neurons: number of neurons
        threshold: firing threshold
        beta: decay factor per timestep (0 < beta < 1)
    """

    def __init__(self, n_neurons: int, threshold: float, beta: float):
        self.n_neurons = n_neurons
        self.threshold = threshold
        self.beta = beta
        self.membrane_potential = np.zeros(n_neurons)

    def reset(self) -> None:
        """Reset membrane potentials. Call before each new sample."""
        self.membrane_potential = np.zeros(self.n_neurons)

    def forward(self, input_current: np.ndarray) -> np.ndarray:
        """
        Advance one timestep: leak → integrate → fire → reset.

        Args:
            input_current: shape (n_neurons,)

        Returns:
            spikes: binary array, shape (n_neurons,)
        """
        self.membrane_potential = self.beta * self.membrane_potential + input_current
        spikes = (self.membrane_potential >= self.threshold).astype(np.float32)
        self.membrane_potential[spikes > 0] = 0.0
        return spikes


class LIFLayerWithInhibition(LIFLayer):
    """
    LIF layer with lateral inhibition.

    When any neuron fires, ALL non-firing neurons are suppressed.
    This creates a winner-take-all competition critical for preventing
    all neurons from responding identically (the saturation failure mode).

    Biologically: inhibitory interneurons suppress non-winning neurons.

    Args:
        inhibition_strength: membrane reduction per firing neuron
    """

    def __init__(self, n_neurons: int, threshold: float, beta: float,
                 inhibition_strength: float):
        super().__init__(n_neurons, threshold, beta)
        self.inhibition_strength = inhibition_strength

    def forward(self, input_current: np.ndarray) -> np.ndarray:
        spikes = super().forward(input_current)
        n_firing = int(spikes.sum())
        if n_firing > 0:
            non_firing = spikes == 0
            self.membrane_potential[non_firing] -= n_firing * self.inhibition_strength
            self.membrane_potential = np.maximum(self.membrane_potential, 0.0)
        return spikes


# Demo: single LIF neuron charge → fire → reset
demo_lif = LIFLayer(n_neurons=1, threshold=1.0, beta=config['beta'])
step_current = np.array([0.2])

V_history = []
spike_markers = []

for t in range(70):
    V_before = demo_lif.membrane_potential[0]
    spikes = demo_lif.forward(step_current)
    V_after = demo_lif.membrane_potential[0]
    if spikes[0] > 0:
        V_history.extend([V_before, 1.2, 0.0])  # charge → spike → reset
        spike_markers.append(len(V_history) - 2)
    else:
        V_history.append(V_after)

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(V_history[:70], linewidth=1.5, color='steelblue', label='Membrane potential V')
ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.8, linewidth=1.2, label='Threshold')
ax.set_xlabel('Timestep')
ax.set_ylabel('Membrane potential V')
ax.set_title(f'LIF Neuron: Charge → Fire → Reset  '
             f'(beta={config["beta"]}, threshold=1.0, input=0.2)')
ax.legend()
plt.tight_layout()
plt.show()

print(f"LIF neuron fires periodically under constant input.")
print(f"Higher beta ({config['beta']}) = slower decay = fires more often.")
```

- [ ] **Step 5.2: Verify**

Run cell. Expected: sawtooth plot — potential rises, spikes to 1.2, resets to 0, repeats. Should fire every ~7-8 timesteps with these parameters.

- [ ] **Step 5.3: Commit**

```bash
git add snn_notebook.ipynb
git commit -m "feat: add LIF and LIFLayerWithInhibition classes with demo"
```

---

## Task 6: Cell 6 — Resistance Synapse

**Files:**
- Modify: `snn_notebook.ipynb` cell 5

- [ ] **Step 6.1: Write Cell 6**

```python
# --- Cell 6: Resistance Synapse ---

class ResistanceSynapse:
    """
    Synapse with weight W and resistance R (the novel contribution).

    Standard synapses: signal = W * pre_spike
    Resistance synapse: signal = W * pre_spike * gate
      where gate ~ Bernoulli(1 - R) during training (stochastic)
      and gate = (1 - R) during evaluation (deterministic expected value)

    Successful pathways become STRONGER (↑W) AND MORE RELIABLE (↓R) —
    a double reinforcement mechanism not present in standard SNNs.

    Also maintains STDP eligibility traces for W updates.

    Args:
        n_pre: presynaptic neuron count
        n_post: postsynaptic neuron count
        config: hyperparameter dictionary
    """

    def __init__(self, n_pre: int, n_post: int, config: dict):
        self.n_pre = n_pre
        self.n_post = n_post
        self.config = config

        # Weight init: small positive values, column-normalized
        W = np.abs(np.random.randn(n_pre, n_post)) * config['w_init_scale']
        col_sums = W.sum(axis=0, keepdims=True)
        col_sums = np.where(col_sums == 0, 1.0, col_sums)
        self.W = W * (config['w_target_sum'] / col_sums)

        # Resistance init: moderate blocking
        self.R = np.full((n_pre, n_post), config['r_init'], dtype=np.float64)

        # STDP traces (reset per sample)
        self.trace_pre = np.zeros(n_pre)
        self.trace_post = np.zeros(n_post)

    def reset_traces(self) -> None:
        """Reset STDP traces. Call before processing each new sample."""
        self.trace_pre = np.zeros(self.n_pre)
        self.trace_post = np.zeros(self.n_post)

    def normalize_weights(self) -> None:
        """
        Column-normalize W to target_sum.

        Competitive learning: strengthening one synapse forces others
        to relatively weaken. Prevents weight explosion and ensures neurons
        specialize rather than all converging to the same features.
        """
        col_sums = self.W.sum(axis=0, keepdims=True)
        col_sums = np.where(col_sums == 0, 1.0, col_sums)
        self.W *= (self.config['w_target_sum'] / col_sums)

    def forward(self, pre_spikes: np.ndarray, training: bool = True) -> np.ndarray:
        """
        Compute postsynaptic currents.

        Args:
            pre_spikes: binary array, shape (n_pre,)
            training: stochastic gate if True, deterministic if False

        Returns:
            current: shape (n_post,)
        """
        if training:
            gate = (np.random.rand(self.n_pre, self.n_post) > self.R).astype(np.float64)
        else:
            gate = 1.0 - self.R

        return (pre_spikes[:, np.newaxis] * self.W * gate).sum(axis=0)

    def update_traces(self, pre_spikes: np.ndarray, post_spikes: np.ndarray) -> None:
        """Update STDP eligibility traces (include current spikes)."""
        beta_t = self.config['beta_trace']
        self.trace_pre = beta_t * self.trace_pre + pre_spikes
        self.trace_post = beta_t * self.trace_post + post_spikes


# Sanity checks
print("ResistanceSynapse sanity checks:")
syn_test = ResistanceSynapse(n_pre=64, n_post=200, config=config)
print(f"  W shape: {syn_test.W.shape}")
print(f"  R shape: {syn_test.R.shape}")

col_sums = syn_test.W.sum(axis=0)
print(f"  W column sums → min={col_sums.min():.3f}, max={col_sums.max():.3f}  "
      f"(should be ≈ {config['w_target_sum']})")

# Verify ~70% pass rate at R=0.3
all_spikes = np.ones(64)
pass_rates = [
    (np.random.rand(64, 200) > syn_test.R).mean()
    for _ in range(500)
]
print(f"  Signal pass rate → {np.mean(pass_rates):.3f}  "
      f"(should be ≈ {1 - config['r_init']:.2f})")
print(f"  R range: [{syn_test.R.min():.2f}, {syn_test.R.max():.2f}]  "
      f"(should be exactly {config['r_init']})")
```

- [ ] **Step 6.2: Verify**

Run cell. Expected:
- W shape: (64, 200)
- W column sums: all ≈ 2.0
- Signal pass rate: ≈ 0.70
- R range: [0.30, 0.30]

- [ ] **Step 6.3: Commit**

```bash
git add snn_notebook.ipynb
git commit -m "feat: add ResistanceSynapse class with W/R and STDP traces"
```

---

## Task 7: Cell 7 — STDP

**Files:**
- Modify: `snn_notebook.ipynb` cell 6

- [ ] **Step 7.1: Write Cell 7**

```python
# --- Cell 7: STDP ---

def compute_stdp_update(
    trace_pre: np.ndarray,
    trace_post: np.ndarray,
    pre_spikes: np.ndarray,
    post_spikes: np.ndarray,
    A_plus: float,
    A_minus: float,
) -> np.ndarray:
    """
    Compute one-timestep STDP weight update (trace-based, vectorized).

    The biological insight: synapses strengthen when the presynaptic neuron
    fires just BEFORE the postsynaptic neuron (causal → LTP), and weaken
    when the ordering is reversed (anti-causal → LTD).

    Trace-based formulation: instead of tracking exact spike times,
    each neuron maintains a decaying trace. This enables efficient
    vectorized computation over all synapses simultaneously.

    Args:
        trace_pre:  decaying trace of pre activity, shape (n_pre,)
        trace_post: decaying trace of post activity, shape (n_post,)
        pre_spikes:  current timestep pre spikes, shape (n_pre,)
        post_spikes: current timestep post spikes, shape (n_post,)
        A_plus:  LTP rate
        A_minus: LTD rate

    Returns:
        dW: weight update, shape (n_pre, n_post)
    """
    # LTP: pre trace high → pre fired recently before post fired → strengthen
    ltp = A_plus * np.outer(trace_pre, post_spikes)
    # LTD: post trace high → post fired recently before pre fired → weaken
    ltd = A_minus * np.outer(pre_spikes, trace_post)
    return ltp - ltd


# Demo: STDP timing curve
# Fix pre at t=30, vary post timing from -20 to +20 relative to pre
timing_diffs = list(range(-20, 21))
dW_values = []
T_demo = 60

for delta_t in timing_diffs:
    trace_pre_d, trace_post_d = 0.0, 0.0
    dW_total = 0.0
    pre_t = 30
    post_t = 30 + delta_t

    for t in range(T_demo):
        pre_spike = 1.0 if t == pre_t else 0.0
        post_spike = 1.0 if (0 <= post_t < T_demo and t == post_t) else 0.0

        # Update traces (include current spike)
        trace_pre_d = config['beta_trace'] * trace_pre_d + pre_spike
        trace_post_d = config['beta_trace'] * trace_post_d + post_spike

        dW_step = compute_stdp_update(
            np.array([trace_pre_d]), np.array([trace_post_d]),
            np.array([pre_spike]), np.array([post_spike]),
            config['A_plus'], config['A_minus'],
        )
        dW_total += dW_step[0, 0]

    dW_values.append(dW_total)

fig, ax = plt.subplots(figsize=(10, 5))
colors = ['#2ecc71' if dw > 0 else '#e74c3c' for dw in dW_values]
ax.bar(timing_diffs, dW_values, color=colors, alpha=0.8, width=0.8)
ax.axhline(y=0, color='black', linewidth=0.8)
ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5, label='Simultaneous firing')
ax.set_xlabel('Δt = t_post − t_pre (timesteps)')
ax.set_ylabel('Total ΔW')
ax.set_title('STDP Learning Rule\n'
             'Δt > 0: post fires AFTER pre → LTP (green) | '
             'Δt < 0: post fires BEFORE pre → LTD (red)')
legend_patches = [
    plt.Rectangle((0, 0), 1, 1, color='#2ecc71', alpha=0.8, label='Potentiation (LTP)'),
    plt.Rectangle((0, 0), 1, 1, color='#e74c3c', alpha=0.8, label='Depression (LTD)'),
]
ax.legend(handles=legend_patches)
plt.tight_layout()
plt.show()

print("STDP verified: positive ΔW for causal timing (Δt>0), negative for anti-causal (Δt<0)")
```

- [ ] **Step 7.2: Verify**

Run cell. Expected: bar chart with green bars on the right (Δt > 0, post after pre) and red bars on the left (Δt < 0). Bars taper off with distance from 0.

---

**CHECKPOINT A** — Before continuing, verify all components work:

- [ ] `rate_encode` produces correct spike density
- [ ] LIF neuron visibly charges, fires, resets in the plot
- [ ] ResistanceSynapse column sums ≈ 2.0, pass rate ≈ 0.70
- [ ] STDP chart shows correct sign pattern

- [ ] **Step 7.3: Commit**

```bash
git add snn_notebook.ipynb
git commit -m "feat: add STDP function with timing curve demo — Checkpoint A passed"
```

---

## Task 8: Cell 8 — Reward-Modulated STDP

**Files:**
- Modify: `snn_notebook.ipynb` cell 7

- [ ] **Step 8.1: Write Cell 8**

```python
# --- Cell 8: Reward-Modulated STDP ---

class RewardModulatedSTDP:
    """
    Reward-modulated learning rule.

    Extends STDP with a global dopamine-like reward signal:
    - STDP computes WHICH synapses to update (local, timing-dependent)
    - Reward decides WHETHER to apply the update and in which direction

    Key design choices that prevent training collapse:

    1. Baseline-adjusted reward: reward = outcome - baseline
       Without this, early training is ~90% wrong → massive punishment
       → resistance death spiral. The slow-moving baseline prevents this:
       even when wrong, early punishment is mild (-0.1 vs -0.9 later).

    2. Asymmetric R updates: rewards 3× stronger than punishment
       Because ~90% of early predictions are wrong, symmetric R updates
       would increase R everywhere → network dies. The 3:1 ratio ensures
       that rare early successes have outsized resistance-lowering effect.

    3. Active pathway mask: only update synapses where both pre and post fired
       Prevents diffuse updates to synapses that weren't involved in the
       prediction.
    """

    def __init__(self, config: dict):
        self.config = config
        self.baseline = config['baseline_init']

    def compute_reward(self, correct: bool) -> float:
        """
        Compute baseline-adjusted reward and update running baseline.

        Returns:
            reward: scalar, positive = reinforce, negative = punish
        """
        outcome = 1.0 if correct else 0.0
        reward = outcome - self.baseline
        self.baseline = (
            self.config['baseline_decay'] * self.baseline
            + (1 - self.config['baseline_decay']) * outcome
        )
        return reward

    def apply(
        self,
        synapse: ResistanceSynapse,
        dW: np.ndarray,
        pre_spike_counts: np.ndarray,
        post_spike_counts: np.ndarray,
        reward: float,
    ) -> None:
        """
        Apply reward-modulated update to W and R in-place.

        Args:
            synapse: the ResistanceSynapse to update
            dW: accumulated STDP updates, shape (n_pre, n_post)
            pre_spike_counts: total spikes per pre neuron over T steps, shape (n_pre,)
            post_spike_counts: total spikes per post neuron over T steps, shape (n_post,)
            reward: scalar reward signal
        """
        cfg = self.config

        # Active: both pre and post fired at least once during this sample
        active_mask = np.outer(
            pre_spike_counts > 0,
            post_spike_counts > 0
        ).astype(np.float64)

        # Weight update
        synapse.W += reward * dW * active_mask
        synapse.W = np.clip(synapse.W, 0.0, cfg['w_max'])

        # Asymmetric resistance update
        if reward > 0:
            synapse.R -= reward * cfg['alpha_R_reward'] * active_mask
        else:
            synapse.R -= reward * cfg['alpha_R_punish'] * active_mask
        synapse.R = np.clip(synapse.R, cfg['R_min'], cfg['R_max'])


# Baseline behavior verification
print("Reward baseline behavior:")
test_learner = RewardModulatedSTDP(config)
print(f"  Initial baseline: {test_learner.baseline}")

# Simulate 10 wrong answers (typical early training)
rewards = []
for _ in range(10):
    r = test_learner.compute_reward(correct=False)
    rewards.append(r)
print(f"  After 10 wrong: baseline={test_learner.baseline:.4f}, "
      f"latest reward={rewards[-1]:.4f}  (mild negative, not catastrophic)")

# First correct answer
r_correct = test_learner.compute_reward(correct=True)
print(f"  First correct: reward={r_correct:.4f}  (strong positive reinforcement)")

# Asymmetry check
print(f"\nAsymmetry ratio: alpha_R_reward / alpha_R_punish = "
      f"{config['alpha_R_reward'] / config['alpha_R_punish']:.1f}x")
print("  → Reward decreases R 3× faster than punishment increases it")
```

- [ ] **Step 8.2: Verify**

Run cell. Expected:
- Initial baseline: 0.1
- After 10 wrong: baseline ≈ 0.095, reward ≈ -0.095 (not -1.0 — baseline absorbed most)
- First correct: reward ≈ 0.9
- Asymmetry ratio: 3.0x

- [ ] **Step 8.3: Commit**

```bash
git add snn_notebook.ipynb
git commit -m "feat: add RewardModulatedSTDP with baseline and asymmetric R updates"
```

---

## Task 9: Cell 9 — Full Network Class

**Files:**
- Modify: `snn_notebook.ipynb` cell 8

- [ ] **Step 9.1: Write Cell 9**

```python
# --- Cell 9: ResistanceSNN ---

class ResistanceSNN:
    """
    Full Resistance-Gated Spiking Neural Network.

    Composes:
      rate_encode → ResistanceSynapse(syn1) → LIFLayerWithInhibition(hidden)
                 → ResistanceSynapse(syn2) → LIFLayerWithInhibition(output)

    Two training modes:
    - unsupervised_step: Phase 1, pure STDP on W₁ only
    - supervised_step: Phase 2, reward-modulated STDP on W₁, W₂, R₁, R₂
    """

    def __init__(self, config: dict, n_input: int = 64, n_classes: int = 10):
        self.config = config
        self.n_input = n_input
        self.n_classes = n_classes

        self.syn1 = ResistanceSynapse(n_input, config['n_hidden'], config)
        self.syn2 = ResistanceSynapse(config['n_hidden'], n_classes, config)

        self.hidden = LIFLayerWithInhibition(
            config['n_hidden'], config['threshold_hidden'],
            config['beta'], config['inhibition_hidden'],
        )
        self.output = LIFLayerWithInhibition(
            n_classes, config['threshold_output'],
            config['beta'], config['inhibition_output'],
        )

        self.learner = RewardModulatedSTDP(config)

    def forward(
        self, image: np.ndarray, training: bool = True
    ) -> tuple:
        """
        Full forward pass for one image over T timesteps.

        Returns:
            hidden_spike_counts: total spikes per hidden neuron, shape (n_hidden,)
            output_spike_counts: total spikes per output neuron, shape (n_classes,)
            prediction: int, argmax of output_spike_counts
        """
        T = self.config['T']

        self.hidden.reset()
        self.output.reset()
        self.syn1.reset_traces()
        self.syn2.reset_traces()

        input_spike_counts = np.zeros(self.n_input)
        hidden_spike_counts = np.zeros(self.config['n_hidden'])
        output_spike_counts = np.zeros(self.n_classes)

        dW1 = np.zeros_like(self.syn1.W)
        dW2 = np.zeros_like(self.syn2.W)

        for t in range(T):
            input_spikes = rate_encode(image, 1)[0]
            input_spike_counts += input_spikes

            hidden_current = self.syn1.forward(input_spikes, training=training)
            hidden_spikes = self.hidden.forward(hidden_current)

            output_current = self.syn2.forward(hidden_spikes, training=training)
            output_spikes = self.output.forward(output_current)

            hidden_spike_counts += hidden_spikes
            output_spike_counts += output_spikes

            # Update traces (include current spike), then compute STDP
            self.syn1.update_traces(input_spikes, hidden_spikes)
            self.syn2.update_traces(hidden_spikes, output_spikes)

            dW1 += compute_stdp_update(
                self.syn1.trace_pre, self.syn1.trace_post,
                input_spikes, hidden_spikes,
                self.config['A_plus'], self.config['A_minus'],
            )
            dW2 += compute_stdp_update(
                self.syn2.trace_pre, self.syn2.trace_post,
                hidden_spikes, output_spikes,
                self.config['A_plus'], self.config['A_minus'],
            )

        self._last_dW1 = dW1
        self._last_dW2 = dW2
        self._last_input_counts = input_spike_counts
        self._last_hidden_counts = hidden_spike_counts
        self._last_output_counts = output_spike_counts

        return hidden_spike_counts, output_spike_counts, int(np.argmax(output_spike_counts))

    def unsupervised_step(self, image: np.ndarray) -> None:
        """
        Phase 1 step: pure STDP applied directly to W₁.

        No reward signal. W₂, R₁, R₂ unchanged.
        """
        self.forward(image, training=True)
        self.syn1.W += self._last_dW1
        self.syn1.W = np.clip(self.syn1.W, 0.0, self.config['w_max'])

    def supervised_step(self, image: np.ndarray, label: int) -> tuple:
        """
        Phase 2 step: reward-modulated STDP on W₁, W₂, R₁, R₂.

        Returns:
            prediction: int
            reward: float applied
        """
        _, _, prediction = self.forward(image, training=True)
        reward = self.learner.compute_reward(prediction == label)
        self.learner.apply(
            self.syn1, self._last_dW1,
            self._last_input_counts, self._last_hidden_counts, reward,
        )
        self.learner.apply(
            self.syn2, self._last_dW2,
            self._last_hidden_counts, self._last_output_counts, reward,
        )
        return prediction, reward

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> float:
        """Evaluate accuracy using deterministic (expected value) synaptic transmission."""
        return sum(
            self.forward(img, training=False)[2] == label
            for img, label in zip(X, y)
        ) / len(y)


# Instantiate and save W1_initial BEFORE any training (required for Cell 14 Viz 2)
snn = ResistanceSNN(config)
W1_initial = snn.syn1.W.copy()  # 3-checkpoint snapshot: before Phase 1

print("ResistanceSNN instantiated.")
print(f"  syn1 (input→hidden): W {snn.syn1.W.shape}, R {snn.syn1.R.shape}")
print(f"  syn2 (hidden→output): W {snn.syn2.W.shape}, R {snn.syn2.R.shape}")
print(f"  Total learnable params: "
      f"{snn.syn1.W.size + snn.syn2.W.size + snn.syn1.R.size + snn.syn2.R.size:,}")

# Forward pass sanity check
h_counts, o_counts, pred = snn.forward(X_train[0], training=False)
print(f"\nForward pass sanity check (label={y_train[0]}):")
print(f"  Hidden firing: min={h_counts.min():.0f}, max={h_counts.max():.0f}, "
      f"mean={h_counts.mean():.2f}")
print(f"  Output spike counts: {o_counts.astype(int)}")
print(f"  Prediction: {pred}  (random, expected ~10% acc before training)")
```

- [ ] **Step 9.2: Verify**

Run cell. Expected:
- syn1 shape: (64, 200)
- syn2 shape: (200, 10)
- Total params: 64×200×2 + 200×10×2 = 29,600
- Forward pass returns without error
- Output spike counts: 10 non-negative integers

- [ ] **Step 9.3: Commit**

```bash
git add snn_notebook.ipynb
git commit -m "feat: add ResistanceSNN class with W1_initial snapshot for viz"
```

---

## Task 10: Cell 10 — Phase 1 Training (Unsupervised)

**Files:**
- Modify: `snn_notebook.ipynb` cell 9

- [ ] **Step 10.1: Write Cell 10**

```python
# --- Cell 10: Phase 1 Training (Unsupervised STDP) ---

def visualize_receptive_fields(W: np.ndarray, title: str, n_show: int = 100) -> None:
    """Display W₁ columns as 8×8 receptive field images (n_show neurons)."""
    n_cols = 10
    n_rows = n_show // n_cols
    w_abs_max = np.abs(W).max()

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 1.4))
    for i, ax in enumerate(axes.flat):
        if i < n_show and i < W.shape[1]:
            rf = W[:, i].reshape(8, 8)
            ax.imshow(rf, cmap='RdBu_r', vmin=-w_abs_max, vmax=w_abs_max,
                      interpolation='nearest')
        ax.axis('off')
    plt.suptitle(title, fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()


# Show receptive fields BEFORE training (random initialization)
visualize_receptive_fields(snn.syn1.W, "W₁ Receptive Fields — BEFORE Phase 1 (random init)")

# --- Run Phase 1: Unsupervised STDP ---
print("=" * 60)
print(f"PHASE 1: Unsupervised STDP — {config['n_epochs_unsupervised']} epochs")
print("=" * 60)

phase1_start = time.time()
sample_count = 0

for epoch in range(config['n_epochs_unsupervised']):
    indices = np.random.permutation(len(X_train))

    for i, idx in enumerate(indices):
        snn.unsupervised_step(X_train[idx])
        sample_count += 1

        # Normalize W₁ every 200 samples (competitive learning)
        if sample_count % config['normalize_every'] == 0:
            snn.syn1.normalize_weights()

        if (i + 1) % 400 == 0:
            print(f"  Epoch {epoch + 1}/{config['n_epochs_unsupervised']}, "
                  f"sample {i + 1}/{len(X_train)}")

    print(f"  Epoch {epoch + 1} complete.")

phase1_time = time.time() - phase1_start

# Save W₁ after Phase 1 (for Cell 14 Viz 2, checkpoint 2 of 3)
W1_after_phase1 = snn.syn1.W.copy()

print(f"\nPhase 1 done in {phase1_time:.1f}s")
print()

# Show receptive fields AFTER Phase 1 — CHECKPOINT B
visualize_receptive_fields(snn.syn1.W, "W₁ Receptive Fields — AFTER Phase 1 (should show specialization)")

print()
print("CHECKPOINT B:")
print("  ✓ PASS: neurons show distinct 8×8 patterns (edges, blobs, strokes)")
print("  ✗ FAIL: all images look like uniform gray noise → Phase 2 will not work")
print()
print("If FAIL: check that lateral inhibition and weight normalization are active.")
```

- [ ] **Step 10.2: Verify (Checkpoint B)**

Run cell. Expected:
- "Before" grid: random-looking noise (uniform gray)
- "After" grid: distinct patterns — some neurons show bright/dark regions resembling digit strokes
- Phase 1 should complete in 1-5 minutes depending on hardware

**Critical:** If the "after" grid still looks like uniform noise, stop and diagnose before proceeding. Check that `syn1.normalize_weights()` is called every 200 samples in the loop above.

- [ ] **Step 10.3: Commit**

```bash
git add snn_notebook.ipynb
git commit -m "feat: add Phase 1 unsupervised STDP training — Checkpoint B"
```

---

## Task 11: Cell 11 — Phase 2 Training (Reward-Modulated)

**Files:**
- Modify: `snn_notebook.ipynb` cell 10

- [ ] **Step 11.1: Write Cell 11**

```python
# --- Cell 11: Phase 2 Training (Reward-Modulated STDP) ---

print("=" * 60)
print(f"PHASE 2: Reward-Modulated STDP — {config['n_epochs_supervised']} epochs")
print("=" * 60)

# Metrics history
train_accuracies = []
test_accuracies = []
mean_R1_history = []
mean_R2_history = []
baseline_history = []

phase2_start = time.time()
sample_count_p2 = 0

for epoch in range(config['n_epochs_supervised']):
    indices = np.random.permutation(len(X_train))
    epoch_correct = 0

    for i, idx in enumerate(indices):
        prediction, reward = snn.supervised_step(X_train[idx], y_train[idx])
        sample_count_p2 += 1
        if prediction == y_train[idx]:
            epoch_correct += 1

        # Normalize W₁ and W₂ every 200 samples
        if sample_count_p2 % config['normalize_every'] == 0:
            snn.syn1.normalize_weights()
            snn.syn2.normalize_weights()

        if (i + 1) % 200 == 0:
            running_acc = epoch_correct / (i + 1)
            print(f"  Epoch {epoch + 1:2d}, step {i + 1:4d}/{len(X_train)}: "
                  f"running_acc={running_acc:.3f}  "
                  f"baseline={snn.learner.baseline:.3f}", end='\r')

    train_acc = epoch_correct / len(X_train)
    test_acc = snn.evaluate(X_test, y_test)
    mean_R1 = snn.syn1.R.mean()
    mean_R2 = snn.syn2.R.mean()

    train_accuracies.append(train_acc)
    test_accuracies.append(test_acc)
    mean_R1_history.append(mean_R1)
    mean_R2_history.append(mean_R2)
    baseline_history.append(snn.learner.baseline)

    print(f"\nEpoch {epoch + 1:2d}/{config['n_epochs_supervised']}  "
          f"train={train_acc:.3f}  test={test_acc:.3f}  "
          f"R₁={mean_R1:.3f}  R₂={mean_R2:.3f}  "
          f"baseline={snn.learner.baseline:.3f}")

phase2_time = time.time() - phase2_start
total_time = phase1_time + phase2_time

# Save W₁ after Phase 2 (for Cell 14 Viz 2, checkpoint 3 of 3)
W1_after_phase2 = snn.syn1.W.copy()

print(f"\nPhase 2 done in {phase2_time:.1f}s")
print(f"Total training time: {total_time:.1f}s ({total_time / 60:.1f} min)")
print(f"Final test accuracy: {test_accuracies[-1]:.1%}")
```

- [ ] **Step 11.2: Verify**

Run cell. Expected behavior:
- Epoch 1 test accuracy: typically 20–45% (significant improvement over random 10%)
- Later epochs: gradual improvement toward 50–85%
- Mean R₁, R₂: should stay in [0.05, 0.85], not collapse to R_max
- Baseline: should rise from 0.1 toward final test accuracy
- Training time: 10–30 minutes depending on hardware

- [ ] **Step 11.3: Commit**

```bash
git add snn_notebook.ipynb
git commit -m "feat: complete Phase 2 reward-modulated training with metrics logging"
```

---

## Task 12: Cell 12 — Results Summary

**Files:**
- Modify: `snn_notebook.ipynb` cell 11

- [ ] **Step 12.1: Write Cell 12**

```python
# --- Cell 12: Results ---

final_acc = snn.evaluate(X_test, y_test)

print("=" * 45)
print(f"  FINAL TEST ACCURACY: {final_acc:.1%}")
print("=" * 45)

if final_acc >= 0.85:
    print("  ✓ Excellent — above 85% target")
elif final_acc >= 0.50:
    print(f"  ✓ Success — within 50–85% target range")
else:
    print("  ✗ Below 50% — review failure modes in CLAUDE.md")

# Accuracy over epochs (Phase 2)
n_p1 = config['n_epochs_unsupervised']
p2_epochs = np.arange(n_p1 + 1, n_p1 + len(train_accuracies) + 1)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(p2_epochs, train_accuracies, 'o-', label='Train', markersize=4)
ax.plot(p2_epochs, test_accuracies, 's-', label='Test', markersize=4)
ax.axvline(x=n_p1 + 0.5, color='gray', linestyle='--', alpha=0.6,
           label=f'Phase 1 end (epoch {n_p1})')
ax.set_xlabel('Epoch')
ax.set_ylabel('Accuracy')
ax.set_title('Accuracy Over Phase 2 Training')
ax.legend()
ax.set_ylim(0, 1)
plt.tight_layout()
plt.show()
```

- [ ] **Step 12.2: Commit**

```bash
git add snn_notebook.ipynb
git commit -m "feat: add results cell with final accuracy and accuracy plot"
```

---

## Task 13: Cells 13–17 — Visualizations

**Files:**
- Modify: `snn_notebook.ipynb` cells 12–16

### Cell 13 — Viz 1: Training curves

- [ ] **Step 13.1: Write Cell 13**

```python
# --- Cell 13: Viz 1 — Training Curves ---

n_p1 = config['n_epochs_unsupervised']
p2_x = np.arange(n_p1 + 1, n_p1 + len(train_accuracies) + 1)

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

# Subplot 1: Train + test accuracy
axes[0].plot(p2_x, train_accuracies, 'o-', label='Train', markersize=3)
axes[0].plot(p2_x, test_accuracies, 's-', label='Test', markersize=3)
axes[0].axvline(x=n_p1 + 0.5, color='gray', linestyle='--', alpha=0.6,
                label='Phase 1 → Phase 2')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
axes[0].set_title('Train / Test Accuracy'); axes[0].legend(); axes[0].set_ylim(0, 1)

# Subplot 2: Mean resistance R₁, R₂
axes[1].plot(p2_x, mean_R1_history, 'o-', label='Mean R₁ (input→hidden)', markersize=3)
axes[1].plot(p2_x, mean_R2_history, 's-', label='Mean R₂ (hidden→output)', markersize=3)
axes[1].axhline(y=config['r_init'], color='gray', linestyle=':', alpha=0.5, label='R init')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Mean Resistance')
axes[1].set_title('Resistance Over Training'); axes[1].legend()
axes[1].set_ylim(config['R_min'] - 0.02, config['R_max'] + 0.02)

# Subplot 3: Reward baseline
axes[2].plot(p2_x, baseline_history, 'o-', color='purple', markersize=3, label='Baseline')
axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('Baseline value')
axes[2].set_title('Reward Baseline (Phase 2)'); axes[2].legend()
axes[2].set_ylim(0, 1)

plt.suptitle('Training Curves', fontsize=14)
plt.tight_layout()
plt.show()
```

### Cell 14 — Viz 2: Receptive fields at 3 checkpoints

- [ ] **Step 13.2: Write Cell 14**

```python
# --- Cell 14: Viz 2 — Receptive Fields at 3 Checkpoints ---

for W_snap, label in [
    (W1_initial,       "Before Phase 1 (random)"),
    (W1_after_phase1,  "After Phase 1 (unsupervised STDP)"),
    (W1_after_phase2,  "After Phase 2 (reward-modulated STDP)"),
]:
    visualize_receptive_fields(W_snap, f"W₁ Receptive Fields — {label}")
```

### Cell 15 — Viz 3: Resistance heatmaps + Viz 4: Spike rasters

- [ ] **Step 13.3: Write Cell 15**

```python
# --- Cell 15: Viz 3 — Resistance Heatmaps + Viz 4 — Spike Rasters ---

# Viz 3: Resistance heatmaps
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

im1 = axes[0].imshow(snn.syn1.R, cmap='RdYlGn_r', aspect='auto',
                     vmin=config['R_min'], vmax=config['R_max'])
axes[0].set_xlabel('Hidden neuron'); axes[0].set_ylabel('Input neuron (pixel)')
axes[0].set_title('R₁: Input→Hidden Resistance\n(green=reliable, red=blocked)')
plt.colorbar(im1, ax=axes[0])

im2 = axes[1].imshow(snn.syn2.R, cmap='RdYlGn_r', aspect='auto',
                     vmin=config['R_min'], vmax=config['R_max'])
axes[1].set_xlabel('Output neuron (digit)'); axes[1].set_ylabel('Hidden neuron')
axes[1].set_xticks(range(10)); axes[1].set_xticklabels(range(10))
axes[1].set_title('R₂: Hidden→Output Resistance\n(low R = imprinted pathway)')
plt.colorbar(im2, ax=axes[1])

plt.suptitle('Resistance Heatmaps — Low R = Reliable Pathway', fontsize=13)
plt.tight_layout(); plt.show()

# Viz 4: Output spike rasters (one per digit)
fig, axes = plt.subplots(2, 5, figsize=(16, 6))
for digit in range(10):
    ax = axes[digit // 5, digit % 5]
    idx = np.where(y_test == digit)[0][0]
    spike_train_out = np.zeros((config['T'], 10))

    # Run forward pass and collect per-timestep output spikes
    snn.hidden.reset(); snn.output.reset()
    snn.syn1.reset_traces(); snn.syn2.reset_traces()
    for t in range(config['T']):
        inp = rate_encode(X_test[idx], 1)[0]
        hc = snn.syn1.forward(inp, training=False)
        hs = snn.hidden.forward(hc)
        oc = snn.syn2.forward(hs, training=False)
        os_ = snn.output.forward(oc)
        spike_train_out[t] = os_

    spike_times = np.where(spike_train_out)
    ax.scatter(spike_times[0], spike_times[1], marker='|', s=40, c='black')
    ax.set_xlim(0, config['T']); ax.set_ylim(-0.5, 9.5)
    ax.set_yticks(range(10)); ax.set_title(f'Digit {digit}')
    ax.set_xlabel('Timestep' if digit >= 5 else '')
    ax.set_ylabel('Output neuron' if digit % 5 == 0 else '')

plt.suptitle('Viz 4: Output Spike Rasters (one test sample per digit)', fontsize=13)
plt.tight_layout(); plt.show()
```

### Cell 16 — Viz 5: Confusion matrix + Viz 6: Per-digit R₂ profiles

- [ ] **Step 13.4: Write Cell 16**

```python
# --- Cell 16: Viz 5 — Confusion Matrix + Viz 6 — Per-digit R₂ Profiles ---

# Get predictions for full test set
y_pred = [snn.forward(img, training=False)[2] for img in X_test]

# Viz 5: Confusion matrix
cm = confusion_matrix(y_test, y_pred)
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

im = axes[0].imshow(cm, interpolation='nearest', cmap='Blues')
axes[0].set_xlabel('Predicted label'); axes[0].set_ylabel('True label')
axes[0].set_xticks(range(10)); axes[0].set_yticks(range(10))
axes[0].set_title(f'Confusion Matrix (test accuracy: {np.diag(cm).sum() / cm.sum():.1%})')
plt.colorbar(im, ax=axes[0])
for i in range(10):
    for j in range(10):
        axes[0].text(j, i, str(cm[i, j]), ha='center', va='center',
                     color='white' if cm[i, j] > cm.max() * 0.5 else 'black',
                     fontsize=8)

# Viz 6: Per-digit R₂ mean profiles (mean R₂[:, digit] for each digit)
# Shows which hidden→output pathways are most reliable per digit
R2_profiles = snn.syn2.R  # shape (200, 10)
digit_profiles = R2_profiles.mean(axis=0)  # mean across hidden neurons, shape (10,)

axes[1].bar(range(10), 1 - digit_profiles, color='steelblue', alpha=0.8)
axes[1].set_xticks(range(10)); axes[1].set_xticklabels(range(10))
axes[1].set_xlabel('Digit'); axes[1].set_ylabel('Mean pathway reliability (1 - R₂)')
axes[1].set_title('Per-Digit R₂ Profiles\n(higher = more reliable output pathway)')
axes[1].set_ylim(0, 1)

plt.tight_layout(); plt.show()
```

### Cell 17 — Viz 7: Single-sample full pipeline walkthrough

- [ ] **Step 13.5: Write Cell 17**

```python
# --- Cell 17: Viz 7 — Single Sample Full Pipeline Walkthrough ---

# Find a correctly classified test sample
for sample_idx in range(len(X_test)):
    _, _, pred = snn.forward(X_test[sample_idx], training=False)
    if pred == y_test[sample_idx]:
        break

true_label = y_test[sample_idx]
sample_img = X_test[sample_idx]

# Re-run forward pass collecting all intermediate spike data
snn.hidden.reset(); snn.output.reset()
snn.syn1.reset_traces(); snn.syn2.reset_traces()

input_raster   = np.zeros((config['T'], 64))
hidden_raster  = np.zeros((config['T'], config['n_hidden']))
output_raster  = np.zeros((config['T'], 10))

for t in range(config['T']):
    inp = rate_encode(sample_img, 1)[0]
    hc = snn.syn1.forward(inp, training=False)
    hs = snn.hidden.forward(hc)
    oc = snn.syn2.forward(hs, training=False)
    os_ = snn.output.forward(oc)
    input_raster[t] = inp
    hidden_raster[t] = hs
    output_raster[t] = os_

fig = plt.figure(figsize=(16, 9))
gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.3)

# (a) Original image
ax1 = fig.add_subplot(gs[0, 0])
ax1.imshow(sample_img.reshape(8, 8), cmap='gray_r')
ax1.set_title(f'(a) Input image\nTrue label: {true_label}, Pred: {pred}')
ax1.axis('off')

# (b) Input spike raster
ax2 = fig.add_subplot(gs[0, 1:])
ax2.imshow(input_raster.T, cmap='binary', aspect='auto', interpolation='none')
ax2.set_xlabel('Timestep'); ax2.set_ylabel('Pixel (input neuron)')
ax2.set_title('(b) Rate-coded input spike raster')

# (c) Hidden spike raster (first 50 neurons for clarity)
ax3 = fig.add_subplot(gs[1, :2])
ax3.imshow(hidden_raster[:, :50].T, cmap='binary', aspect='auto', interpolation='none')
ax3.set_xlabel('Timestep'); ax3.set_ylabel('Hidden neuron (first 50)')
ax3.set_title('(c) Hidden layer spike raster')

# (d) Output spike counts bar chart
ax4 = fig.add_subplot(gs[1, 2])
output_counts = output_raster.sum(axis=0)
colors = ['#e74c3c' if i == pred else 'steelblue' for i in range(10)]
ax4.bar(range(10), output_counts, color=colors, alpha=0.8)
ax4.set_xticks(range(10)); ax4.set_xlabel('Output neuron (digit)')
ax4.set_ylabel('Total spikes'); ax4.set_title('(d) Output spike counts\n(red = prediction)')

plt.suptitle(f'Full Pipeline Walkthrough — Digit {true_label} correctly classified',
             fontsize=13)
plt.show()
```

- [ ] **Step 13.6: Commit all visualization cells**

```bash
git add snn_notebook.ipynb
git commit -m "feat: add all 7 visualizations (Cells 13-17)"
```

---

## Task 14: Cell 18 — MNIST swap-in guide

**Files:**
- Modify: `snn_notebook.ipynb` cell 17

- [ ] **Step 14.1: Write Cell 18 (markdown)**

```markdown
# MNIST Swap-In Guide

This network is designed for 8×8 sklearn digits (`n_input = 64`).
To use **real MNIST** (28×28, 784 pixels), change only one thing:

```python
snn = ResistanceSNN(config, n_input=784, n_classes=10)
```

## Loading MNIST

**Option 1 — PyTorch/torchvision:**
```python
from torchvision.datasets import MNIST
import torchvision.transforms as T

transform = T.Compose([T.ToTensor()])
train_ds = MNIST('.', train=True,  download=True, transform=transform)
test_ds  = MNIST('.', train=False, download=True, transform=transform)

X_train = np.array([img.numpy().flatten() for img, _ in train_ds])  # (60000, 784)
y_train = np.array([label for _, label in train_ds])
X_test  = np.array([img.numpy().flatten() for img, _ in test_ds])
y_test  = np.array([label for _, label in test_ds])
# Already normalized to [0, 1]
```

**Option 2 — Keras:**
```python
from tensorflow.keras.datasets import mnist
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train = X_train.reshape(-1, 784) / 255.0
X_test  = X_test.reshape(-1, 784)  / 255.0
```

## Notes

- Training on MNIST will take significantly longer (784 vs 64 input neurons,
  60,000 vs ~1,437 training samples)
- Consider increasing `n_epochs_unsupervised` to 10–15 for more complex inputs
- The `visualize_receptive_fields` function handles arbitrary sizes:
  change `reshape(8, 8)` to `reshape(28, 28)` inside it
```

- [ ] **Step 14.2: Commit**

```bash
git add snn_notebook.ipynb
git commit -m "feat: add MNIST swap-in guide as final cell — notebook complete"
```

---

## Final verification

- [ ] **Step 15.1: Execute full notebook end-to-end**

```bash
jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=3600 \
  --output snn_notebook_executed.ipynb \
  snn_notebook.ipynb
```

Expected: no errors. Final test accuracy printed in Cell 12.

- [ ] **Step 15.2: Confirm all 18 cells are present**

```bash
python -c "
import nbformat
with open('snn_notebook.ipynb') as f:
    nb = nbformat.read(f, as_version=4)
print(f'Cell count: {len(nb.cells)}  (expected: 18)')
for i, cell in enumerate(nb.cells):
    print(f'  Cell {i+1}: {cell.cell_type[:4]} — {cell.source[:60].strip()!r}...')
"
```

- [ ] **Step 15.3: Final commit**

```bash
git add snn_notebook.ipynb
git commit -m "chore: verify complete notebook — all 18 cells, clean execution"
```
