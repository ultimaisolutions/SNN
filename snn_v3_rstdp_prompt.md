# Resistance-Gated SNN V3: R-STDP Learning (Biologically Plausible)

## Context & Background

This is the third iteration of a Resistance-Gated Spiking Neural Network. The project's ultimate goal is building a multi-modal AI system that learns from human interaction in real time — like teaching a child — rather than from pre-collected datasets. This V3 notebook implements the learning mechanism that makes that vision possible.

**V1** achieved 94.7% test accuracy on sklearn 8×8 digits using surrogate gradient descent (BPTT), but the resistance mechanism was completely inactive — R values barely moved during training.

**V2** replaced static resistance with dynamic short-term plasticity (Tsodyks-Markram: vesicle depletion + facilitation), added sparsity pressure, and used separate learning rates. Achieved 96.4% test accuracy with measurably active (though weak) plasticity dynamics. The parameter heatmaps showed non-uniform structure, vesicle depletion was visible, and p_base distributions showed spread.

**V3** replaces the entire learning algorithm. We remove all backpropagation and surrogate gradients. Instead, the network learns through:
- **STDP** (Spike-Timing-Dependent Plasticity): a local, unsupervised learning rule where synapse strength changes based on the relative timing of pre and post-synaptic spikes
- **Reward modulation (R-STDP)**: a global reward signal (correct/incorrect) that gates which STDP updates actually get applied, turning unsupervised correlation learning into supervised classification
- **Eligibility traces**: a biological memory of "which synapses recently contributed to the output" that bridges the temporal gap between spike timing and reward delivery

This is the foundational learning mechanism for the downstream roadmap:
- Phase 2: Audio modality (spoken digits → same STDP-based learning)
- Phase 3: Cross-modal convergence zone (STDP binding across modalities)
- Phase 5: Uncertainty detection from resistance → question generation
- Phase 6: Real-time interactive learning from human feedback

None of these phases work with backpropagation. All of them work with R-STDP.

---

## Why This Changes Everything

In V1/V2, the training loop was:
```
for each batch:
    forward pass → loss = cross_entropy(spike_counts, label)
    loss.backward()  ← GLOBAL gradient computation, non-biological
    optimizer.step()  ← GLOBAL parameter update
```

In V3, the training loop is:
```
for each sample:
    forward pass → record spike times (no gradient tracking needed)
    prediction = argmax(spike_counts)
    reward = +1 if correct, -1 if incorrect
    for each synapse:
        ΔW = reward × eligibility_trace[i,j]  ← LOCAL update, biological
        W[i,j] += learning_rate × ΔW
```

No loss.backward(). No optimizer. No computational graph. Each synapse updates based only on information available locally (its own spike timing history + a global reward signal). This is how biological dopaminergic reinforcement learning works.

---

## Architecture: What Changes, What Stays

### KEEP from V2 (unchanged):
- `rate_encode()` function — Poisson spike encoding, T=25 timesteps
- `RunSaver` class — automatic output saving
- Network topology: 64 → 200 → 10
- Dataset: sklearn digits 8×8, same train/test split (random_state=42)
- Notebook educational structure with markdown explanations and visualizations

### MODIFY from V2:
- `LIFLayer` — remove dependency on `SurrogateSpike`. Since we no longer need gradients through spikes, replace with a simple Heaviside step function. Keep membrane dynamics, lateral inhibition, and soft reset. But make the output layer use a pure integrate (no spike/reset) mode for cleaner spike count readout, OR keep spiking but with lower threshold. See implementation notes below.
- `DynamicResistanceSynapse` — keep the forward pass dynamics (vesicle depletion, facilitation) but remove all nn.Parameter declarations. W becomes a regular tensor that we update manually via STDP. p_base, tau_rec, tau_fac become fixed hyperparameters (not learned). The vesicle availability serves as a natural eligibility trace component.

### REMOVE from V2:
- `SurrogateSpike` class — no longer needed (no backpropagation)
- `torch.autograd` dependency for training — we still use torch tensors for math but never call .backward()
- Adam optimizer — replaced by manual STDP weight updates
- Cross-entropy loss — replaced by reward signal
- Gradient clipping — not applicable

### ADD for V3:
- `STDPTracker` — records pre/post spike timing and computes eligibility traces
- `RewardModulatedSTDP` — applies reward-gated weight updates
- Weight homeostasis mechanisms (critical for stability)

---

## STDP: The Learning Rule

### Core Mechanism

STDP modifies synapse strength based on the causal relationship between pre and post-synaptic spikes:

**Potentiation (LTP):** If the pre-synaptic neuron fires BEFORE the post-synaptic neuron (pre → post), the synapse strengthens. Interpretation: "the pre neuron helped cause the post neuron to fire, so reinforce this connection."

**Depression (LTD):** If the post-synaptic neuron fires BEFORE the pre-synaptic neuron (post → pre), the synapse weakens. Interpretation: "the pre neuron fired too late to have caused the post spike, so this connection is not useful."

The magnitude of the change depends on the time difference:
```
If pre fires at t_pre, post fires at t_post:
  Δt = t_post - t_pre

  If Δt > 0 (pre before post):  ΔW = +A_plus × exp(-Δt / τ_plus)
  If Δt < 0 (post before pre):  ΔW = -A_minus × exp(+Δt / τ_minus)
```

Closer temporal proximity → larger update. Spikes far apart in time → negligible update.

### Implementation via Traces (Efficient)

Rather than comparing all spike pairs (O(n²) per synapse), we use exponentially decaying traces:

```python
class STDPTraces:
    """
    Maintains exponentially decaying spike traces for efficient STDP computation.
    
    Each neuron has a trace that jumps to 1.0 when it spikes and decays
    exponentially between spikes. The trace value at any time represents
    "how recently did this neuron fire?"
    
    For a synapse (i→j):
      When post j fires: ΔW += A_plus × trace_pre[i]   (LTP)
      When pre i fires:  ΔW -= A_minus × trace_post[j]  (LTD)
    
    This is mathematically equivalent to the pairwise STDP rule but O(n) per timestep.
    """
    def __init__(self, n_neurons, tau, dt=1.0):
        self.trace = torch.zeros(n_neurons)
        self.decay = math.exp(-dt / tau)
    
    def update(self, spikes):
        """Decay existing traces, then set spiking neurons to 1.0."""
        self.trace = self.trace * self.decay
        self.trace = torch.where(spikes > 0, torch.ones_like(self.trace), self.trace)
    
    def reset(self):
        self.trace = torch.zeros_like(self.trace)
```

### The Three-Factor Rule (R-STDP)

Standard STDP is unsupervised — it learns input correlations but doesn't know what's "correct." R-STDP adds a third factor: the reward signal.

```
ΔW[i,j] = reward × eligibility[i,j]
```

Where `eligibility[i,j]` accumulates the STDP-computed updates over the presentation:

```python
# During presentation (T timesteps):
for t in range(T):
    # ... forward pass produces spikes ...
    
    # STDP eligibility accumulation
    # When post fires: eligibility[i,j] += A_plus * pre_trace[i]
    # When pre fires:  eligibility[i,j] -= A_minus * post_trace[j]
    # Eligibility decays each timestep: eligibility *= exp(-1/τ_eligibility)

# After presentation:
reward = +1.0 if prediction == label else -1.0
W += lr_stdp * reward * eligibility
```

The eligibility trace serves as a biological memory: "these are the synapses that were active and temporally correlated during this input presentation." The reward signal then says "reinforce these correlations" (correct) or "weaken these correlations" (incorrect).

---

## Two-Layer Learning Strategy

The two synapse layers require different learning approaches:

### Layer 1: Input (64) → Hidden (200) — Unsupervised STDP

This layer learns feature detectors (like the receptive fields W developed in V1/V2, but without backpropagation). The learning is unsupervised:

```
For each timestep t:
    pre_spikes = input_spike_trains[t]     # (64,)
    post_spikes = hidden_layer_output[t]   # (200,)
    
    # Update traces
    pre_traces.update(pre_spikes)
    post_traces.update(post_spikes)
    
    # STDP weight updates (applied immediately, no reward needed)
    # LTP: where post fired, strengthen connections from recently-active pre neurons
    ltp = A_plus_1 * torch.outer(pre_traces.trace, post_spikes)
    # LTD: where pre fired, weaken connections to recently-active post neurons  
    ltd = A_minus_1 * torch.outer(pre_spikes, post_traces.trace)
    
    W1 += lr_stdp_1 * (ltp - ltd)
```

Layer 1 does NOT need reward because it's learning input structure (which pixels co-activate), not classification. This is analogous to how early visual cortex develops orientation selectivity without top-down feedback.

### Layer 2: Hidden (200) → Output (10) — R-STDP

This layer learns the mapping from features to digit classes. It needs reward modulation:

```
# During presentation: accumulate eligibility
eligibility_2 = torch.zeros(200, 10)

for each timestep t:
    pre_spikes = hidden_layer_output[t]    # (200,)
    post_spikes = output_layer_output[t]   # (10,)
    
    pre_traces_2.update(pre_spikes)
    post_traces_2.update(post_spikes)
    
    ltp = A_plus_2 * torch.outer(pre_traces_2.trace, post_spikes)
    ltd = A_minus_2 * torch.outer(pre_spikes, post_traces_2.trace)
    
    eligibility_2 += (ltp - ltd)
    eligibility_2 *= eligibility_decay  # τ_eligibility decay

# After full presentation:
prediction = output_spike_counts.argmax()
reward = compute_reward(prediction, true_label)
W2 += lr_stdp_2 * reward * eligibility_2
```

---

## Critical Stability Mechanisms

STDP without stability controls is **catastrophically unstable**. Weights will either explode to infinity or collapse to zero within a few epochs. You MUST implement these:

### 1. Multiplicative STDP (Weight-Dependent Scaling)

Scale updates based on distance from weight bounds:

```python
# For potentiation (increasing W):
ltp_scaled = ltp * (W_max - W)  # Closer to W_max → smaller increase

# For depression (decreasing W):
ltd_scaled = ltd * (W - W_min)  # Closer to W_min → smaller decrease
```

This automatically prevents runaway growth and collapse. Synapses near their maximum can barely grow further; synapses near zero can barely shrink further.

### 2. Weight Clamping

After every update: `W = torch.clamp(W, min=W_min, max=W_max)`

W_min = 0.0 (no negative weights — this is an excitatory network)
W_max = 1.0 (normalized weights)

### 3. Synaptic Scaling (Homeostatic Plasticity)

Periodically normalize weights to maintain target firing rates:

```python
# Every N samples (e.g., every 100):
# For each post-synaptic neuron j, normalize incoming weights
col_sums = W.sum(dim=0, keepdim=True)
target_sum = config['w_target_sum']  # e.g., 2.0
W *= target_sum / col_sums.clamp(min=1e-8)
W = torch.clamp(W, min=W_min, max=W_max)
```

This prevents some neurons from becoming "dead" (all input weights → 0) or "dominant" (all input weights → max). It's the STDP equivalent of batch normalization.

### 4. Firing Rate Homeostasis (Intrinsic Plasticity)

If a hidden neuron fires too much or too little, adjust its threshold:

```python
# Track firing rate per hidden neuron over a window
firing_rates = hidden_spike_counts / (T * n_samples_in_window)
target_rate = config['target_firing_rate']  # e.g., 0.1 (10% of timesteps)

# Neurons firing too much → increase threshold → harder to fire
# Neurons firing too little → decrease threshold → easier to fire
threshold_adjustment = homeostasis_lr * (firing_rates - target_rate)
hidden_thresholds += threshold_adjustment
hidden_thresholds = torch.clamp(hidden_thresholds, min=0.5, max=3.0)
```

This ensures all 200 hidden neurons participate in the representation, not just a handful of dominant ones.

---

## Reward Signal Design

### Basic Binary Reward
```python
def compute_reward(prediction, true_label):
    if prediction == true_label:
        return +1.0
    else:
        return -1.0
```

### Graded Reward (Better — recommended)
```python
def compute_reward(spike_counts, true_label):
    """
    Graded reward based on confidence margin.
    
    High reward: correct class has many more spikes than runner-up
    Low reward: correct but barely (close spike counts)
    Negative: incorrect (scaled by how wrong)
    """
    predicted = spike_counts.argmax().item()
    correct_count = spike_counts[true_label].item()
    
    if predicted == true_label:
        # Correct: reward proportional to margin
        sorted_counts = spike_counts.sort(descending=True).values
        margin = (sorted_counts[0] - sorted_counts[1]) / max(sorted_counts[0], 1.0)
        return 0.5 + 0.5 * margin  # Range: [0.5, 1.0]
    else:
        # Incorrect: negative reward, stronger if confident and wrong
        wrong_count = spike_counts[predicted].item()
        margin = (wrong_count - correct_count) / max(wrong_count, 1.0)
        return -0.5 - 0.5 * margin  # Range: [-1.0, -0.5]
```

### Reward Baseline (Variance Reduction)

Track a running average of rewards and subtract it:
```python
reward_baseline = 0.0
baseline_decay = 0.99

# After computing reward:
reward_centered = reward - reward_baseline
reward_baseline = baseline_decay * reward_baseline + (1 - baseline_decay) * reward
# Use reward_centered for weight updates instead of raw reward
```

This reduces variance in the learning signal. Without it, early in training when accuracy is low, almost all updates are negative (punishment), which isn't informative.

---

## Dynamic Synapses in the STDP Context

The vesicle dynamics from V2 still operate during the forward pass. They're no longer "learned" (p_base, tau_rec, tau_fac are fixed hyperparameters), but they serve two important roles:

### Role 1: Temporal Filtering
The vesicle depletion naturally implements temporal adaptation — frequently-firing synapses become less effective over time, forcing the network to use information from less-active inputs later in the presentation. This is a genuinely useful computational mechanism even without gradient-based learning of the time constants.

### Role 2: Natural Eligibility Trace
The vesicle availability `avail[i,j]` after a presentation encodes "how much was this synapse used?" A synapse with depleted vesicles (low avail) was heavily active. This can be incorporated into the eligibility trace:

```python
# After presentation, before applying reward:
# Weight the eligibility by how active the synapse was (inverse of remaining availability)
activity_weight = 1.0 - syn.avail  # High for depleted synapses
weighted_eligibility = eligibility * activity_weight
W += lr * reward * weighted_eligibility
```

This is optional but biologically motivated — synapses that were heavily used during a correct classification should get proportionally more reinforcement.

### Fixed Dynamic Synapse Parameters

Since we're not using gradients, fix these as hyperparameters:
```python
'p_release': 0.5,     # fixed baseline release probability
'tau_rec': 2.5,        # fixed recovery time constant (timesteps)
'tau_fac': 2.0,        # fixed facilitation time constant (timesteps)
'fac_cap': 5.0,        # max facilitation multiplier
```

The `DynamicResistanceSynapse` class should be simplified: remove `nn.Parameter` wrappers, remove `p_logit`/`tau_rec_raw`/`tau_fac_raw`. Make p_base, tau_rec, tau_fac plain tensors initialized from config. Keep the forward pass dynamics (avail, fac, gate) unchanged. Add a method to expose avail for eligibility trace use.

---

## V3 Config

```python
config = {
    # Network topology (same as V1/V2)
    'T': 25,
    'n_input': 64,
    'n_hidden': 200,
    'n_output': 10,
    
    # LIF neuron parameters (same as V2)
    'beta': 0.85,
    'threshold_hidden': 1.2,     # will be adjusted per-neuron by homeostasis
    'threshold_output': 0.6,
    'inhibition_hidden': 0.3,
    'inhibition_output': 0.8,
    
    # Dynamic synapse (fixed, not learned)
    'p_release': 0.5,
    'tau_rec': 2.5,
    'tau_fac': 2.0,
    'fac_cap': 5.0,
    
    # Weight initialization
    'w_init_scale': 0.08,
    'w_target_sum': 2.0,
    'W_min': 0.0,
    'W_max': 1.0,
    
    # STDP parameters — Layer 1 (unsupervised)
    'A_plus_1': 0.01,            # LTP amplitude
    'A_minus_1': 0.012,          # LTD amplitude (slightly > A_plus for stability)
    'tau_pre_1': 20.0,           # pre-synaptic trace time constant (ms / timesteps)
    'tau_post_1': 20.0,          # post-synaptic trace time constant
    'lr_stdp_1': 0.01,           # learning rate for layer 1
    
    # STDP parameters — Layer 2 (reward-modulated)
    'A_plus_2': 0.005,
    'A_minus_2': 0.006,
    'tau_pre_2': 20.0,
    'tau_post_2': 20.0,
    'tau_eligibility': 25.0,     # eligibility trace decay (≈ presentation length)
    'lr_stdp_2': 0.005,
    
    # Reward signal
    'reward_baseline_decay': 0.99,
    'use_graded_reward': True,
    
    # Homeostasis
    'homeostasis_interval': 50,  # apply synaptic scaling every N samples
    'target_firing_rate': 0.1,   # target: 10% of timesteps each neuron fires
    'homeostasis_lr': 0.01,      # threshold adjustment rate
    'threshold_min': 0.5,
    'threshold_max': 3.0,
    
    # Training
    'n_epochs': 30,              # fewer epochs needed (online learning, no batching)
    'seed': 42,
}
```

Key design choices in these hyperparameters:
- `A_minus > A_plus` (both layers): This is the standard asymmetric STDP window. LTD being slightly stronger than LTP provides natural weight decay — without it, all weights would drift upward over time.
- `tau_eligibility ≈ T`: The eligibility trace should span roughly the full presentation so updates from early timesteps are still "remembered" when the reward arrives at the end.
- `target_firing_rate = 0.1`: Each hidden neuron should fire on about 10% of timesteps (2.5 spikes per presentation). Too high → all neurons fire for everything (no selectivity). Too low → neurons are dead.
- `n_epochs = 30`: STDP converges differently than gradient descent. It often reaches good performance faster per epoch but with more variance. 30 epochs should be sufficient.

---

## Training Loop Structure

```python
# NO optimizer. NO loss function. Manual weight updates.

for epoch in range(config['n_epochs']):
    # Shuffle training data
    perm = np.random.permutation(len(X_train))
    
    for sample_idx in perm:
        image = X_train[sample_idx]
        label = int(y_train[sample_idx])
        
        # 1. Encode
        spike_trains = rate_encode(image, config['T'])
        
        # 2. Reset network state
        snn.reset()  # resets LIF membranes, synapse avail/fac, STDP traces, eligibility
        
        # 3. Forward pass with STDP tracking (NO torch.no_grad needed — we never use gradients)
        output_spike_counts = snn.forward_stdp(spike_trains)
        
        # 4. Compute reward
        prediction = output_spike_counts.argmax().item()
        reward = compute_reward(output_spike_counts, label)
        reward_centered = reward - reward_baseline
        reward_baseline = baseline_decay * reward_baseline + (1 - baseline_decay) * reward
        
        # 5. Apply STDP updates
        # Layer 1: unsupervised (already applied during forward pass, or applied here)
        snn.apply_stdp_layer1()
        
        # Layer 2: reward-modulated
        snn.apply_rstdp_layer2(reward_centered)
        
        # 6. Weight maintenance
        snn.clamp_weights()
        
        # 7. Periodic homeostasis
        if sample_count % config['homeostasis_interval'] == 0:
            snn.apply_homeostasis()
    
    # Epoch metrics
    train_acc = snn.evaluate(X_train, y_train)
    test_acc = snn.evaluate(X_test, y_test)
    # ... log and print ...
```

Note: The forward_stdp() method is different from V2's forward(). It doesn't need training=True/False distinction (no stochastic gating for gradient purposes). The dynamic synapse gate uses deterministic p_eff (or stochastic Bernoulli without STE — STE was only needed for backprop). Either is fine; deterministic is simpler.

---

## The forward_stdp() Method

```python
def forward_stdp(self, spike_trains):
    """
    Forward pass with STDP trace tracking.
    No gradient computation. Returns spike counts for prediction.
    """
    self.hidden_lif.reset()
    self.output_lif.reset()
    self.syn1.reset()
    self.syn2.reset()
    self.stdp1.reset()
    self.stdp2.reset()
    
    output_total = torch.zeros(self.config['n_output'])
    
    for t in range(spike_trains.shape[0]):
        inp = spike_trains[t]  # (64,) binary
        
        # Layer 1: input → hidden
        hidden_current = self.syn1.forward(inp)
        hidden_spikes = self.hidden_lif.step(hidden_current)
        
        # STDP traces and eligibility for layer 1
        self.stdp1.update(pre_spikes=inp, post_spikes=hidden_spikes)
        
        # Layer 2: hidden → output
        output_current = self.syn2.forward(hidden_spikes)
        output_spikes = self.output_lif.step(output_current)
        
        # STDP traces and eligibility for layer 2
        self.stdp2.update(pre_spikes=hidden_spikes, post_spikes=output_spikes)
        
        output_total += output_spikes
    
    return output_total
```

---

## Visualizations

### Keep from V2 (updated for V3 context):
- Rate coding demo
- LIF neuron demo (simplified — no surrogate gradient plot)
- Dynamic synapse demo (vesicle depletion/facilitation)
- Accuracy plot (train/test over epochs)
- Receptive fields (W1 columns reshaped to 8×8) — before and after training
- Output spike rasters per digit
- Confusion matrix
- Pipeline walkthrough

### Replace:
- Surrogate gradient curve → **STDP Window** visualization: plot ΔW vs Δt showing the asymmetric learning window (potentiation for positive Δt, depression for negative Δt)
- Training loss curve → **Reward History**: running average reward over samples, showing learning progress
- Sparsity histogram → **Weight Distribution Evolution**: histogram of W1 and W2 values at epoch 0, mid-training, and final

### Add NEW:
- **STDP Trace Visualization**: For one sample, show pre_trace and post_trace values over T=25 timesteps for a few neurons, alongside the actual spikes. Shows how the exponential decay works.
- **Eligibility Trace Heatmap**: For one sample, show the eligibility matrix (200×10) for layer 2 at the end of presentation, before reward is applied. Should show structure — high eligibility for synapses that contributed to the prediction.
- **Firing Rate Homeostasis**: Plot per-neuron firing rates before and after homeostasis adjustments. Show threshold distribution evolution over training.
- **Reward-Modulated Learning Demo**: Show two samples side-by-side — one correct (positive reward, eligibility reinforced) and one incorrect (negative reward, eligibility reversed). Visualize the actual ΔW applied.
- **Weight Evolution Animation** (optional): Show W1 receptive fields developing over epochs — from random init to structured feature detectors, driven by STDP not backprop.

---

## Success Criteria

### Primary (must achieve):
1. **Test accuracy > 70%** — This proves R-STDP can learn classification on this task. For context, random is 10%, so 70% is strong signal.
2. **Receptive fields develop structure** — W1 columns (reshaped to 8×8) should show stroke/digit-like patterns after training, emerging from STDP alone without any backpropagation.
3. **Eligibility traces show task-relevant structure** — The layer 2 eligibility matrix should concentrate on synapses connecting to the correct output neuron.
4. **Learning is reward-dependent** — If you set reward=0 for all samples, accuracy should NOT improve (controls for pure STDP accidentally learning classification). This is a critical ablation.

### Secondary (strongly desired):
5. **Test accuracy > 80%** — Getting within striking distance of V2's 96.4% is not expected, but 80%+ shows the mechanism is genuinely powerful.
6. **All 200 hidden neurons are active** — Homeostasis prevents dead neurons. No more than 10% of hidden neurons should have near-zero firing rates.
7. **Learning is sample-efficient** — Accuracy should rise meaningfully within the first epoch (1,437 samples), not require 50 epochs.

### What success means for the roadmap:
Achieving 70%+ accuracy with R-STDP proves that:
- The network can learn from a reward signal without backpropagation
- Local learning rules can solve a real classification task
- The architecture supports online, sample-by-sample learning
- Phase 5-6's "teach it like a child" vision has a valid foundation

This is MORE important than the absolute accuracy number. V2's 96.4% was achieved by an algorithm (BPTT) that fundamentally cannot support interactive learning. V3's 75% (if achieved) is powered by an algorithm that CAN.

---

## Implementation Notes

### No Gradient Tracking
Since we never call .backward(), we can use `torch.no_grad()` everywhere or simply never set `requires_grad=True` on anything. This makes the forward pass faster and uses less memory.

```python
# All weights are plain tensors, not nn.Parameters
W1 = torch.abs(torch.randn(64, 200)) * config['w_init_scale']
# NOT nn.Parameter(...)
```

### Sample-by-Sample (No Batching)
STDP is inherently online — each sample produces its own weight update. There is no concept of "batch loss." Process one sample at a time. This is actually faster per sample than V2 (no gradient accumulation) even though there are more samples per epoch.

### Stochastic vs Deterministic Gating
In the dynamic synapse forward pass, the Bernoulli gate with STE was only needed for backprop. For V3, use either:
- Deterministic: `gate = p_eff` (simpler, more stable)
- Stochastic: `gate = (torch.rand_like(p_eff) < p_eff).float()` (more biological, noisier)

Recommend starting with deterministic for debugging, then switching to stochastic once it works.

### STDP for Layer 1 — When to Apply
Two options:
a. **Online**: Apply W1 updates every timestep during the forward pass (most biological)
b. **End-of-sample**: Accumulate STDP changes during forward pass, apply after all T timesteps (more stable)

Recommend option (b) for stability. Layer 1 updates should be small enough that applying them mid-sample doesn't change the dynamics much, but it can cause instability early in training. Accumulate, then apply.

### Weight Initialization
Initialize W1 and W2 the same way as V2 (abs(randn) * scale, column-normalize to target_sum). The STDP will reshape these weights — the initialization just determines the starting firing rates.

### Notebook Structure
The V3 notebook should be organized as:

```
Cell 1:  Imports and config
Cell 2:  Data loading and rate_encode (same as V2)
Cell 3:  Demo: rate coding raster
Cell 4:  LIF neuron (simplified, no surrogate gradient)
Cell 5:  Demo: LIF charge-fire-reset
Cell 6:  Dynamic synapse (simplified, fixed params)
Cell 7:  Demo: vesicle dynamics
Cell 8:  STDP traces and eligibility (new)
Cell 9:  Demo: STDP window visualization (new)
Cell 10: R-STDP SNN class (main model)
Cell 11: Reward function and homeostasis
Cell 12: Training loop (R-STDP, no backprop)
Cell 13: Accuracy plot
Cell 14: Viz 1 - Training curves (reward, accuracy, firing rates)
Cell 15: Viz 2 - Receptive fields (before/after)
Cell 16: Viz 3 - Weight distributions
Cell 17: Viz 4 - Spike rasters
Cell 18: Viz 5 - Confusion matrix
Cell 19: Viz 6 - STDP trace demo (new)
Cell 20: Viz 7 - Eligibility trace heatmap (new)
Cell 21: Viz 8 - Homeostasis (new)
Cell 22: Viz 9 - Pipeline walkthrough
Cell 23: Ablation: reward=0 control experiment (new, critical)
Cell 24: Metrics saving (RunSaver)
```

### Ablation Control (Cell 23)
This is NOT optional. Run a second training pass with reward forced to 0 for all samples. This isolates the contribution of STDP-without-reward. If accuracy with reward=0 is 40% and with reward is 75%, you've proven the reward signal is responsible for 35 percentage points of learning. Document both numbers in metrics.json.

---

## Hyperparameter Sensitivity Notes

R-STDP is more sensitive to hyperparameters than surrogate gradient descent. If the model produces garbage:

1. **All weights collapse to 0 or W_max**: A_minus is too strong relative to A_plus (weights shrink until dead), or A_plus is too strong (weights grow until saturated). Adjust the ratio A_minus/A_plus. The ratio should be between 1.0 and 1.3.

2. **Only a few hidden neurons fire**: Inhibition is too strong, or homeostasis is too slow. Reduce inhibition_hidden or increase homeostasis_lr.

3. **All hidden neurons fire on every sample**: Inhibition is too weak, or thresholds are too low. Increase inhibition_hidden or target_firing_rate.

4. **Accuracy stays at ~10% (random)**: Learning rate is too low, or A_plus/A_minus are too small for the weight scale. Try 5× larger A_plus and A_minus.

5. **Accuracy oscillates wildly**: Learning rate is too high. Reduce lr_stdp_1 and lr_stdp_2 by 2-5×.

6. **Layer 1 develops structure but layer 2 doesn't learn**: Eligibility trace decay is wrong. If τ_eligibility is too short, the trace vanishes before reward arrives. If too long, it smears across too many timesteps and loses specificity. τ_eligibility ≈ T is a good starting point.
