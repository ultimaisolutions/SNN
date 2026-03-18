# Build a Resistance-Gated Spiking Neural Network for Digit Recognition

## What this is

Build a biologically plausible Spiking Neural Network (SNN) in Python that recognizes handwritten digits using **no backpropagation whatsoever**. The network learns through:

1. **Spike-Timing-Dependent Plasticity (STDP)** — a local Hebbian learning rule
2. **Reward modulation** — a global dopamine-like signal that gates learning
3. **A novel "resistance" parameter** on every synapse — a stochastic reliability gate that decreases for rewarded pathways and increases for punished ones

This is a research/educational project exploring biologically plausible learning. The goal is NOT to beat backprop on accuracy — it's to demonstrate that pattern imprinting through local learning rules + reward signals can produce meaningful digit recognition. Accuracy in the 50-85% range on the sklearn digits dataset would be a genuine success.

## Tech stack

- **Python 3.10+** (no PyTorch, no TensorFlow — we don't need autograd since there's no backpropagation)
- **NumPy** — all computation is matrix math
- **Matplotlib** — visualizations
- **scikit-learn** — only for loading the digits dataset and train/test split
- **Jupyter Notebook** — the final deliverable is a single `.ipynb` file

## Dataset

Use `sklearn.datasets.load_digits()` — 1,797 images of handwritten digits 0-9, each 8×8 pixels with intensity values 0-16. This is bundled with sklearn, no download needed.

Split 80/20 train/test with `stratify=y` and `random_state=42`.

Normalize pixel values to [0, 1] by dividing by 16.0.

Include a clearly marked section in the notebook showing how to swap in real MNIST (28×28, 784 input neurons) if the user has PyTorch/torchvision available. The architecture is identical — only `n_input` changes from 64 to 784.

---

## Architecture overview

```
Input (64 neurons) 
    → [Synapse Layer 1: Weight W₁ + Resistance R₁]
    → Hidden Layer (200 LIF neurons with lateral inhibition)  
    → [Synapse Layer 2: Weight W₂ + Resistance R₂]
    → Output Layer (10 LIF neurons with strong lateral inhibition)
```

### Two-phase training

**This is critical.** Pure reward-modulated STDP from random initialization fails completely (stuck at 10% — random chance). The reason: with random weights, every hidden neuron responds identically to every input. There are no features for STDP to latch onto, and the reward signal can't create differentiation from a uniform starting point.

The fix is biologically motivated — the brain does unsupervised feature learning (visual cortex develops edge detectors, orientation columns, etc.) before reward-guided behavior learning.

**Phase 1: Unsupervised STDP (feature learning)**
- Run STDP WITHOUT any reward signal
- Pure Hebbian: neurons that consistently co-activate strengthen their connections
- This causes hidden neurons to specialize — each develops a "receptive field" responding to specific input patterns (edges, strokes, curves)
- Apply competitive learning: after each STDP update, normalize weights so hidden neurons compete for input patterns rather than all converging to the same features
- Run for ~5-10 epochs on training data
- Only updates W₁ (input→hidden synapses). W₂ is frozen during this phase.
- R₁ is also NOT updated during this phase — resistance learning only happens with reward

**Phase 2: Reward-modulated learning (classification)**  
- Now train the full network with reward signals
- Both W₁ and W₂ are updated via reward-modulated STDP
- R₁ and R₂ are updated based on reward/punishment
- The hidden layer now has differentiated features, so reward signals have something meaningful to reinforce
- Run for ~15-30 epochs

---

## Component specifications

### 1. Rate coding (input encoding)

Convert each pixel intensity to a spike train of length T timesteps.

```
For each timestep t in [0, T):
    For each pixel p:
        spike[t, p] = 1 if random() < pixel_intensity[p] else 0
```

A bright pixel (intensity 0.9) spikes ~90% of timesteps. A dark pixel (0.1) spikes ~10%. Information is encoded in spike frequency.

Use T=25 timesteps per sample.

### 2. Leaky Integrate-and-Fire (LIF) neuron

Each neuron maintains a membrane potential V:

```
V = beta * V + input_current
if V >= threshold:
    spike = 1
    V = 0  (reset)
else:
    spike = 0
```

- `beta` = 0.85 (decay factor — 15% leaks per timestep, giving ~6 timestep memory)
- `threshold` = varies by layer (see below)

Implement as a class with `reset()` (for new sample) and `forward(input_current) → spikes`.

### 3. Lateral inhibition

**Critical for creating competition between neurons.** Without this, all neurons saturate and fire uniformly.

When any neuron in a layer fires, ALL other neurons in that layer get their membrane potential reduced:

```
if any neuron fired:
    for each NON-firing neuron:
        V -= (number_of_firing_neurons * inhibition_strength)
        V = max(V, 0)  # can't go negative
```

Use inhibition on BOTH the hidden and output layers:
- Hidden layer: `inhibition_strength = 0.3`, `threshold = 1.2`
- Output layer: `inhibition_strength = 0.8`, `threshold = 0.6`

The output layer has stronger inhibition + lower threshold = sharper winner-take-all. This ensures only 1-2 output neurons dominate per sample, creating clear predictions.

### 4. Resistance synapse

Each synapse connecting neuron i (pre) to neuron j (post) has TWO parameters:
- `W[i,j]` — weight (strength of connection)
- `R[i,j]` — resistance (probability of BLOCKING signal transmission)

Signal propagation:

```
# Training (stochastic):
gate[i,j] = 1 if random() > R[i,j] else 0  # passes with probability (1 - R)
current_to_j = sum_over_i(spike_i * W[i,j] * gate[i,j])

# Evaluation (deterministic, expected value):
current_to_j = sum_over_i(spike_i * W[i,j] * (1 - R[i,j]))
```

**Initialization:**
- W: `abs(randn(n_pre, n_post)) * 0.08` then column-normalize so each postsynaptic neuron receives total weight sum = 2.0. This prevents saturation (too much current) while allowing enough signal to drive spiking.
- R: 0.3 everywhere (moderate initial resistance — 70% of signals pass through)

**Weight normalization** is essential. Apply after every N training steps (every ~200 samples):
```
For each postsynaptic neuron j:
    total = sum(W[:, j])
    W[:, j] *= (target_sum / total)
```
This prevents weight explosion and forces neurons to compete — if one connection strengthens, others must relatively weaken. Use `target_sum = 2.0`.

### 5. STDP (Spike-Timing-Dependent Plasticity)

The core biological learning rule: "neurons that fire together wire together, with temporal direction mattering."

**Trace-based implementation** (vectorized, not per-synapse loops):

Each neuron maintains a "trace" that jumps when it spikes and decays otherwise:
```
trace_pre = beta_trace * trace_pre + pre_spikes    # shape: (n_pre,)
trace_post = beta_trace * trace_post + post_spikes  # shape: (n_post,)
```

STDP update computed per-timestep and accumulated:
```
# LTP (Long-Term Potentiation): post fires while pre trace is high
#   → pre fired recently BEFORE post (causal timing) → STRENGTHEN
dW += A_plus * outer(trace_pre, post_spikes)

# LTD (Long-Term Depression): pre fires while post trace is high
#   → post fired recently BEFORE pre (anti-causal) → WEAKEN
dW -= A_minus * outer(pre_spikes, trace_post)
```

Parameters:
- `beta_trace = 0.85` (trace decay)
- `A_plus = 0.005` (LTP learning rate)
- `A_minus = 0.006` (LTD slightly stronger — prevents runaway excitation)

**Phase 1 (unsupervised) STDP specifics:**
- Apply STDP directly to W₁ without any reward gating
- After each sample's STDP update, re-normalize W₁ columns
- This is how hidden neurons develop distinct receptive fields

### 6. Reward modulation

After a complete forward pass (all T timesteps), decode the output:
- Count total spikes per output neuron over the T timesteps
- Winner = neuron with the most spikes = predicted digit
- Compare to true label

**Reward signal calculation with running baseline:**

```
outcome = 1.0 if correct else 0.0
reward = outcome - baseline
baseline = 0.99 * baseline + 0.01 * outcome  # slow-moving average
```

The baseline starts at 0.1 (random chance). This means:
- Early on, getting ONE right is a strong positive reward (1.0 - 0.1 = 0.9)
- Getting one wrong is a mild negative (-0.1)
- As accuracy improves, the baseline rises and rewards become more selective
- This prevents the "death spiral" where 90% wrong → massive punishment → all resistances max out → network dies

**Applying the reward:**

1. Identify the active pathway — synapses where BOTH pre and post neurons fired at least once during this sample:
```
active_mask[i,j] = 1 if (pre_i fired at least once AND post_j fired at least once)
```

2. Update weights:
```
W += reward * dW_stdp * active_mask
W = clip(W, 0, w_max)
```

3. Update resistance (ASYMMETRIC — this is important):
```
if reward > 0:
    R -= reward * alpha_R_reward * active_mask  # decrease R (more reliable)
else:
    R -= reward * alpha_R_punish * active_mask  # increase R (less reliable)
R = clip(R, R_min, R_max)
```

Asymmetric rates: `alpha_R_reward = 0.015`, `alpha_R_punish = 0.005`. Rewards are 3× stronger than punishment for resistance updates. Without this asymmetry, the ~90% error rate early in training causes resistance to increase everywhere and the network collapses.

Bounds: `R_min = 0.05`, `R_max = 0.85`, `w_max = 0.5`.

### 7. Training loop

```
Phase 1 (unsupervised):
    for epoch in range(N_unsupervised):  # ~8 epochs
        shuffle training data
        for each image:
            forward pass through input→hidden only (ignore output layer)
            compute STDP update for syn1
            apply STDP to W₁ directly (no reward gating)
            normalize W₁ columns every 200 samples
        
        # Optional: evaluate to watch features form
        # Visualize hidden neuron receptive fields

Phase 2 (reward-guided):
    for epoch in range(N_supervised):  # ~25 epochs
        shuffle training data
        for each image:
            full forward pass (input→hidden→output)
            decode output spike counts → prediction
            compute reward signal (with baseline)
            compute STDP for both syn1 and syn2
            apply reward-modulated updates to W₁, W₂, R₁, R₂
            normalize W₁ and W₂ every 200 samples
        
        evaluate on test set
        log metrics
```

---

## Debugging insights from prior attempts

These are concrete failure modes I've already encountered and diagnosed. Address ALL of them:

### 1. Saturation (all neurons fire at maximum rate)
**Symptom:** Every output neuron fires 25/25 timesteps. All predictions are identical.
**Cause:** Weight initialization too large for the number of active inputs. With 64 pixels and ~20 active per timestep, even weights of 0.3 produce currents that instantly exceed any threshold.
**Fix:** Low weight init (0.08 scale) + column normalization to target_sum=2.0 + lateral inhibition.

### 2. Uniform hidden representations (all hidden neurons respond identically)
**Symptom:** Every hidden neuron fires 5-8 times regardless of which digit is presented. No differentiation between digits.
**Cause:** Random weight initialization means every hidden neuron has statistically identical responses. Reward-modulated STDP cannot create differentiation from a uniform starting point because the reward signal is global and blunt.
**Fix:** Phase 1 unsupervised STDP with competitive normalization. This causes hidden neurons to specialize — some respond to horizontal strokes, others to curves, others to vertical edges, etc. Once features are differentiated, Phase 2 reward learning can selectively strengthen useful features for each digit.

### 3. Resistance death spiral
**Symptom:** Average resistance rapidly approaches R_max. Network becomes non-functional (no signals pass through).
**Cause:** Early in training, the network is ~90% wrong. With symmetric R updates, every sample punishes the active pathway (increases R). Since most active pathways are wrong, R increases everywhere.
**Fix:** Asymmetric resistance updates (reward 3× stronger than punishment) + baseline-adjusted reward signal. The baseline means a correct answer is a STRONG reward while a wrong answer is a WEAK punishment (especially early when baseline ≈ 0.1).

### 4. Weight explosion
**Symptom:** Weights grow unboundedly. Some synapses dominate completely while others vanish.
**Cause:** STDP has a positive feedback loop — strong connections cause more correlated firing, which strengthens connections further.
**Fix:** Periodic weight normalization (every 200 samples) + hard clamp at w_max=0.5.

---

## Notebook structure

Create a single Jupyter notebook with these sections, each in its own cell(s) with clear markdown headers:

### Cell 1: Introduction & theory
Markdown cell explaining what this network does and why it's interesting. Brief explanation of the biological motivation: STDP, resistance as synaptic reliability, reward modulation as dopamine.

### Cell 2: Imports & configuration
```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import time
```

All hyperparameters defined here as a config dict so they're easy to tune:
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
    'normalize_every': 200,     # weight normalization interval
    'n_epochs_unsupervised': 8, # Phase 1 epochs
    'n_epochs_supervised': 25,  # Phase 2 epochs
    'baseline_init': 0.1,       # reward baseline initial value
    'baseline_decay': 0.99,     # reward baseline EMA decay
}
```

### Cell 3: Data loading & exploration
Load digits, split, show a grid of example digits with matplotlib.

### Cell 4: Rate coding
Implement `rate_encode()`. Show a visualization: take one digit image, show the original 8×8 image alongside its spike train (T×64 binary matrix shown as a raster plot) to demonstrate rate coding visually.

### Cell 5: LIF neuron implementation
Implement `LIFLayer` class. Implement `LIFLayerWithInhibition` subclass.

Include a mini-demo: create a single LIF neuron, feed it a step current, and plot its membrane potential over time showing the charge-fire-reset cycle. This is educational — it shows the student exactly what one LIF neuron does.

### Cell 6: Resistance synapse implementation
Implement `ResistanceSynapse` class with W, R, stochastic gating, trace tracking, weight normalization.

### Cell 7: STDP implementation
Implement `compute_stdp_update()` function. 

Include an educational visualization: show what STDP does by creating two artificial neurons, one firing just before the other (causal) and one firing just after (anti-causal), and plotting the resulting weight changes. This demonstrates the STDP timing curve.

### Cell 8: Reward modulation
Implement `RewardModulatedSTDP` class with baseline-adjusted reward, asymmetric resistance updates, active pathway identification.

### Cell 9: Full network class
The `ResistanceSNN` class combining everything. Methods:
- `forward(image, training=True) → spike_counts, prediction`
- `unsupervised_step(image)` — Phase 1 training step
- `supervised_step(image, label)` — Phase 2 training step
- `evaluate(X, y) → accuracy`

### Cell 10: Phase 1 training (unsupervised)
Run unsupervised STDP. Print epoch progress. After Phase 1, visualize the hidden neuron receptive fields (reshape W₁ columns to 8×8 and display as image grid) to show that neurons have specialized.

### Cell 11: Phase 2 training (reward-modulated)
Run supervised training. Print epoch progress with train/test accuracy, resistance values, baseline.

### Cell 12: Results & analysis
Print final accuracy. Show accuracy over epochs plot.

### Cell 13-17: Visualizations (see below)

### Cell 18: MNIST swap-in guide
Markdown cell explaining how to use real MNIST (28×28) by changing n_input to 784 and loading via torchvision or keras.

---

## Visualizations (important — do all of these)

All plots should use `plt.style.use('seaborn-v0_8-whitegrid')` or similar clean style. Use `figsize` appropriate for Jupyter. Include titles, axis labels, and legends.

### Viz 1: Training curves
- Subplot 1: Train accuracy and test accuracy vs epoch (both phases, with a vertical dashed line marking Phase 1→Phase 2 transition)
- Subplot 2: Average resistance R₁ and R₂ vs epoch
- Subplot 3: Reward baseline vs epoch (Phase 2 only)

### Viz 2: Hidden neuron receptive fields
- Display a grid (e.g., 10×10 or 10×20) of the learned W₁ weight columns reshaped to 8×8
- Each subplot = one hidden neuron's "preferred input pattern"
- Use a diverging colormap (RdBu or coolwarm). Title each with neuron index.
- Show this at 3 points: (a) before Phase 1, (b) after Phase 1, (c) after Phase 2

### Viz 3: Resistance heatmaps
- Show R₁ (64×200) and R₂ (200×10) as heatmaps at the end of training
- For R₂: label the x-axis with digit 0-9 since those are the output neurons
- Annotate low-resistance regions — these are the "imprinted pathways"

### Viz 4: Spike raster plots
- For 10 test digits (one of each 0-9), show the output layer spike raster
- Each subplot: x-axis = timestep (0 to T), y-axis = output neuron (0-9)
- Each spike = a dot. The correct neuron should have more dots.
- This directly visualizes "which neuron wins" for each digit.

### Viz 5: Confusion matrix
- Standard confusion matrix heatmap from sklearn
- Shows which digits the network confuses (e.g., does it mix up 3 and 8?)

### Viz 6: Per-digit resistance profiles
- For each digit 0-9, show the average R₂ profile (which hidden→output synapses have low resistance)
- 10 subplots or a single heatmap, showing that different digits activate different pathways

### Viz 7: Single sample walkthrough
- Pick one correctly classified test sample
- Show: (a) the original image, (b) the rate-coded spike raster, (c) the hidden layer spike raster, (d) the output spike counts as a bar chart
- This is the "full pipeline visualization" showing one digit flowing through the entire network

---

## Code quality requirements

- Every class and method needs a docstring explaining WHAT it does and WHY (the biological motivation)
- Use type hints on function signatures
- Keep the code readable — this is an educational project, clarity > cleverness
- Variable names should be descriptive: `membrane_potential` not `V`, `spike_counts` not `sc` (EXCEPT in tight numerical loops where the math notation is clearer)
- Print training progress with running accuracy, not just end-of-epoch
- Set `np.random.seed(42)` at the start for reproducibility
- Measure and display total training time

## Important notes

- The entire learning system uses ZERO backpropagation. No gradients, no chain rule, no loss functions. All learning is local (STDP) + global reward signal. If you find yourself writing `loss.backward()` or anything involving gradients, you've gone wrong.
- The stochastic resistance gate is the novel contribution. Standard SNNs use deterministic weighted synapses. Our version adds a probabilistic gate where the probability of signal transmission CHANGES based on whether the pathway was rewarded. This means pathways become both stronger (higher W) AND more reliable (lower R) with successful use — a double reinforcement mechanism.
- Weight normalization after STDP is not optional — without it, positive feedback loops cause weight explosion within a few epochs.
- Lateral inhibition is not optional — without it, all neurons saturate and fire uniformly, producing zero differentiation.
- The unsupervised Phase 1 is not optional — without it, all hidden neurons have identical random responses and reward-modulated learning cannot create differentiation. I've tested this extensively and confirmed that skipping Phase 1 results in permanent 10% accuracy (random chance).
