# Resistance-Gated SNN V2: Architectural Overhaul

## Context & Background

You are working on a Jupyter notebook that implements a **Resistance-Gated Spiking Neural Network (SNN)** trained with surrogate gradients on the sklearn digits dataset (8×8 grayscale images, 10 classes). The V1 notebook achieved **94.7% test accuracy** but revealed a critical architectural flaw: **the resistance mechanism did nothing**. This prompt specifies the V2 redesign.

The existing notebook is attached. Preserve the notebook's educational structure (markdown cells explaining each concept, visualization cells, RunSaver output system). The V2 notebook should be a complete, runnable replacement — not a patch.

---

## V1 Architecture (Current — What Exists)

```
Input (64 pixels)
  → rate_encode(): Poisson spike trains, T=25 timesteps
  → ResistanceSynapse(W₁, R₁): 64 → 200
     current_j = Σᵢ spike_i × W[i,j] × gate[i,j]
     where gate = stochastic Bernoulli(1-R) with STE during training
           gate = deterministic (1-R) during eval
  → LIFLayer(200 neurons, threshold=1.2, β=0.85, inhibition=0.3)
  → ResistanceSynapse(W₂, R₂): 200 → 10
  → LIFLayer(10 neurons, threshold=0.6, inhibition=0.8)
  → sum output spikes over T → cross-entropy loss on spike counts
```

Key classes:
- `SurrogateSpike`: custom autograd Function. Forward = Heaviside step. Backward = fast sigmoid surrogate `1/(1 + β|V-θ|)²` with β=25.0
- `LIFLayer`: Leaky integrate-and-fire with lateral inhibition and differentiable soft reset `V = V × (1 - spikes)`
- `ResistanceSynapse`: static W (weight) and R (resistance via sigmoid-bounded logit). R ∈ [R_min=0.05, R_max=0.85], initialized at 0.3
- `ResistanceSNN`: wires everything together, provides forward/predict/evaluate/optimizer_params
- Training: Adam, lr=1e-3, batch_size=64, 50 epochs, grad_clip=1.0, sample-by-sample within batch then stack losses and mean

---

## V1 Diagnosis: Why Resistance Failed

### The Fundamental Problem: Multiplicative Redundancy

The effective current per synapse is:
```
current = spike × W × (1 - R)
```
This is mathematically equivalent to:
```
current = spike × W_effective
```
where `W_effective = W × (1 - R)`. Both W and R are **static per-synapse scalars** trained jointly with the same optimizer. The optimizer doesn't care which parameter achieves the right effective weight — it uses whichever has the cleaner gradient signal. That's W, every time.

### Why W Wins the Gradient Competition

- **Gradient to W:** `∂loss/∂W[i,j] = ... × spike_i × gate[i,j]` — direct, scales with gate value (~0.7 at init)
- **Gradient to R_logit:** `∂loss/∂R_logit[i,j] = ... × spike_i × W[i,j] × (−1) × (R_max − R_min) × σ'(R_logit)` — attenuated by sigmoid derivative, bounded range scaling, and depends on the current (small) magnitude of W

### Evidence From V1 Training

| Metric | Start | End | Delta |
|--------|-------|-----|-------|
| Mean R₁ (input→hidden) | 0.299 | 0.297 | −0.002 |
| Mean R₂ (hidden→output) | 0.300 | 0.305 | +0.005 |
| Test accuracy | ~10% | 94.7% | +84.7% |

R moved by less than 1% while accuracy went from random to 94.7%. The resistance heatmaps are uniform. Per-digit R₂ profiles show no structure (all means 0.303–0.307). The receptive fields (W₁ columns reshaped to 8×8) show clear digit/stroke patterns — all learning happened in W.

### The Design Rule This Violates

**For a gating mechanism to be non-redundant, it must vary along a dimension that the weight does not.** In V1, both W and R are static per-synapse constants — they're indistinguishable to the optimizer. Gates work in LSTMs/GRUs/attention because they choose *between different information streams*. V1's R gate just scales the same signal W already scales.

---

## V2 Architecture: Three Changes

The three changes below are designed to stack incrementally. Each one breaks the W-R symmetry in a different way. Implement all three.

### Change 1: Activity-Dependent Resistance (Short-Term Synaptic Plasticity)

**Why:** This makes R a function of the input's temporal spike pattern. W controls static connection strength. R (now expressed as release probability dynamics) controls *temporal filtering* — how the synapse responds to repeated activation over time. These are genuinely different computational dimensions that cannot substitute for each other.

**Biological basis:** The Tsodyks-Markram model of short-term plasticity. Real synapses have:
- **Short-term depression (STD):** Each pre-synaptic spike depletes neurotransmitter vesicles. Repeated firing → depletion → reduced transmission. Recovery over time.
- **Short-term facilitation (STF):** Each spike increases residual calcium → higher release probability. Decays over time.

**Computational payoff:** When the network sees digit "6" (many active pixels firing repeatedly), those synapses deplete by timestep 15 — the network is forced to shift which input features it relies on as the presentation progresses. This creates an implicit temporal attention mechanism. A digit with sparse activation ("1") doesn't deplete the same synapses, producing a different temporal response profile. No static weight can capture this.

Replace `ResistanceSynapse` with `DynamicResistanceSynapse`:

```python
class DynamicResistanceSynapse:
    """
    Synapse with activity-dependent resistance (short-term plasticity).
    
    Learnable parameters (all via nn.Parameter):
      W[i,j]           — static weight (connection strength), kept ≥ 0
      p_logit[i,j]     — baseline release probability (sigmoid → [0, 1])
      tau_rec_raw[i,j]  — vesicle recovery time constant (softplus → positive)
      tau_fac_raw[i,j]  — facilitation decay time constant (softplus → positive)
    
    Dynamic state (reset between samples, NOT parameters):
      avail[i,j]  — vesicle availability, starts at 1.0 each sample
      fac[i,j]    — facilitation variable, starts at 1.0 each sample
    
    Per-timestep dynamics:
      1. p_eff = clamp(p_base × fac, 0, 1)
      2. Gate: Bernoulli(p_eff) + STE during training, p_eff during eval
      3. current = Σᵢ spike_i × W[i,j] × avail[i,j] × gate[i,j]
      4. Depression: where pre spiked, avail *= (1 - p_eff)
      5. Recovery:  avail += (1 - avail) / tau_rec
      6. Facilitation: where pre spiked, fac += p_base × (1 - fac/5)
      7. Facilitation decay: fac -= (fac - 1) / tau_fac
    """
```

Implementation details:
- `p_base = sigmoid(p_logit)` — baseline release probability, replaces old R. Initialize p_logit so p_base ≈ 0.5
- `tau_rec = softplus(tau_rec_raw) + 0.5` — minimum 0.5 timesteps. Initialize tau_rec_raw at 2.0
- `tau_fac = softplus(tau_fac_raw) + 0.5` — minimum 0.5 timesteps. Initialize tau_fac_raw at 1.5
- Facilitation is capped at 5× baseline to prevent runaway: `fac += p_base × (1 - fac/5)`
- `avail` and `fac` are NOT nn.Parameters — they're reset to 1.0 before each sample via `reset()`. They carry temporal state across timesteps within a single sample only
- The STE (straight-through estimator) trick is the same as V1: `gate = gate_sample - gate_prob.detach() + gate_prob`
- `mean_p()` replaces `mean_R()` for logging — track mean p_base, mean tau_rec, mean tau_fac per epoch
- `reset()` must be called in the SNN's forward() before the timestep loop, alongside the LIF layer resets

The forward pass for one timestep:
```python
def forward(self, pre_spikes, training=True):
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
    
    fac_increase = spike_mask * pb * (1.0 - self.fac / 5.0)
    self.fac = self.fac + fac_increase
    self.fac = self.fac - (self.fac - 1.0) / self.tau_fac()
    
    return current
```

### Change 2: Sparsity Pressure via Regularization

**Why:** Without explicit pressure, p_base has no incentive to push connections toward zero (blocked). The task loss alone just wants "enough" connections to classify. You need a competing pressure that rewards killing connections, forcing the network to make choices about which synapses survive. This breaks the symmetry: W controls *how strong* surviving connections are, p_base controls *which connections survive*.

Add a sparsity loss function:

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
```

In the training loop loss computation:
```python
task_loss = F.cross_entropy(counts.unsqueeze(0), label.unsqueeze(0))
sparse_loss = (sparsity_loss(snn.syn1, target_sparsity=0.6) + 
               sparsity_loss(snn.syn2, target_sparsity=0.5))
total_loss = task_loss + lambda_sparse * sparse_loss
```

Add `lambda_sparse` to the config. Start at 0.1, tune if needed. The syn1 target is higher (0.6 = 60% pruned) because 64→200 has more redundancy. The syn2 target is lower (0.5) because 200→10 needs more active pathways to discriminate 10 classes.

### Change 3: Separate Learning Rates

**Why:** The plasticity parameters (p_logit, tau_rec_raw, tau_fac_raw) have attenuated gradients because they go through sigmoid/softplus derivatives. They need a higher learning rate to compensate. This is standard practice in gating architectures, not a hack.

```python
optimizer = torch.optim.Adam([
    {'params': [snn.syn1.W, snn.syn2.W], 'lr': 1e-3},
    {'params': [snn.syn1.p_logit, snn.syn2.p_logit], 'lr': 5e-3},
    {'params': [snn.syn1.tau_rec_raw, snn.syn2.tau_rec_raw], 'lr': 1e-3},
    {'params': [snn.syn1.tau_fac_raw, snn.syn2.tau_fac_raw], 'lr': 1e-3},
])
```

---

## V2 Config Changes

Update the config dict. Remove old R_min, R_max, r_init. Add:

```python
config = {
    # ... keep existing T, n_input, n_hidden, n_output, beta, thresholds, inhibition,
    #     w_init_scale, w_target_sum, surrogate_beta, batch_size, n_epochs, grad_clip, seed
    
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
    
    # REMOVED: R_min, R_max, r_init (replaced by p_release_init)
    # KEEP: lr field for backward compat but optimizer uses per-group rates
}
```

---

## V2 SNN Class Updates

The `DynamicResistanceSNN` class (replacing `ResistanceSNN`):

1. `__init__`: create two `DynamicResistanceSynapse` instead of `ResistanceSynapse`
2. `forward()`: call `syn1.reset()` and `syn2.reset()` at the start (alongside LIF resets), before the timestep loop. The rest of the timestep loop is the same structure
3. `optimizer_params()`: return parameter groups dict (not flat list) for Adam's per-group LR:
```python
def optimizer_param_groups(self):
    return [
        {'params': [self.syn1.W, self.syn2.W], 'lr': self.config['lr_weights']},
        {'params': [self.syn1.p_logit, self.syn2.p_logit], 'lr': self.config['lr_plasticity']},
        {'params': [self.syn1.tau_rec_raw, self.syn2.tau_rec_raw], 'lr': self.config['lr_timeconstants']},
        {'params': [self.syn1.tau_fac_raw, self.syn2.tau_fac_raw], 'lr': self.config['lr_timeconstants']},
    ]
```
4. Training loop uses `torch.optim.Adam(snn.optimizer_param_groups())` 
5. Loss computation adds sparsity term:
```python
batch_loss = torch.stack(losses).mean()
sparse = (sparsity_loss(snn.syn1, config['target_sparsity_1']) +
          sparsity_loss(snn.syn2, config['target_sparsity_2']))
total_loss = batch_loss + config['lambda_sparse'] * sparse
total_loss.backward()
```
6. After optimizer.step(), clamp W ≥ 0 (same as V1). No clamping needed for p_logit or tau_raw — sigmoid and softplus handle bounds.

---

## V2 Logging & Metrics

Track per epoch (in addition to existing loss, train_acc, test_acc):

```python
# Replace mean_r1_history / mean_r2_history with:
mean_p1_history = []    # mean baseline release prob, syn1
mean_p2_history = []    # mean baseline release prob, syn2
mean_tau_rec1_history = []   # mean recovery time constant, syn1
mean_tau_rec2_history = []
mean_tau_fac1_history = []   # mean facilitation time constant, syn1
mean_tau_fac2_history = []
sparsity_loss_history = []   # the regularization loss component

# Per epoch:
mean_p1_history.append(snn.syn1.p_base().mean().item())
mean_p2_history.append(snn.syn2.p_base().mean().item())
mean_tau_rec1_history.append(snn.syn1.tau_rec().mean().item())
# ... etc
```

Print format per epoch:
```
  Ep    Loss  Train%  Test%   p1    p2   τr1   τr2   τf1   τf2  Sparse
   1  1.8234   66.2%  65.3% 0.500 0.500  2.55  2.55  2.07  2.07  0.042
```

---

## V2 Visualizations

Keep all existing visualizations but update them to reflect the new architecture. Add new ones:

### Updated Viz 1: Training Curves (expand to 2 rows)
- Row 1: Loss (task only), Accuracy (train/test), Sparsity Loss over epochs
- Row 2: Mean p_base₁ and p_base₂ evolution, Mean τ_rec evolution (both layers), Mean τ_fac evolution (both layers)

### Updated Viz 3: Replace Resistance Heatmaps
- Plot p_base heatmaps (same layout as old R heatmaps) — these should show NON-uniform structure if sparsity pressure works
- Plot τ_rec heatmaps — should show per-synapse specialization
- Plot τ_fac heatmaps — should show per-synapse specialization

### NEW Viz: Vesicle Depletion Dynamics
For a correctly classified sample (e.g., digit 5):
- 4-panel figure:
  - (a) Input image
  - (b) Mean vesicle availability (avail) in syn1 over T=25 timesteps — should show depletion for active pixels
  - (c) Mean facilitation level in syn1 over timesteps — should show buildup for active synapses
  - (d) Effective release probability p_eff = p_base × fac over timesteps for a few selected synapses

To capture this, store intermediate avail/fac snapshots during forward pass when needed for visualization:
```python
# In DynamicResistanceSynapse, add optional recording
def forward(self, pre_spikes, training=True, record=False):
    # ... normal forward ...
    if record:
        self._avail_history.append(self.avail.detach().clone())
        self._fac_history.append(self.fac.detach().clone())
    return current
```

### NEW Viz: Sparsity Emergence
- Histogram of p_base values for syn1 and syn2 after training
- If sparsity is working, this should be bimodal: a cluster near 0 (pruned synapses) and a cluster near 0.5-1.0 (active synapses)
- Compare against V1's R distribution (which was a single tight peak at 0.3)

### Updated Viz 6: Per-Digit Profiles
- Replace R₂ profiles with p_base₂ profiles AND τ_rec₂ profiles
- These should show digit-specific specialization if the dynamics are working

### Updated Viz 7: Pipeline Walkthrough
- Same 4-panel structure but update panel (d) to also show vesicle depletion timeline alongside spike counts

---

## What Success Looks Like

**The plasticity parameters MUST show movement and structure.** Specifically:

1. **p_base should NOT be uniform.** The histogram should be bimodal or at least spread out. Some synapses should be near-zero (pruned), others should be high (reliable pathways)
2. **τ_rec and τ_fac should vary across synapses.** The heatmaps should show visible heterogeneity — not uniform like V1's R heatmaps were
3. **Vesicle depletion should be visible.** For an active input pixel, avail should decrease over the 25 timesteps. The depletion plot should NOT be flat
4. **Per-digit profiles should differ.** The p_base and τ values from hidden→output should show distinct patterns per digit class

**Accuracy target:** The primary goal is NOT higher accuracy — it's making the plasticity mechanism functionally active. 90%+ test accuracy with visibly active, structured plasticity parameters is a complete success. If accuracy drops to 85% but the plasticity mechanism is demonstrably doing real work (structured sparsity, visible depletion dynamics, digit-specific profiles), that's still a win — it means V1's 94.7% was achieved by W alone, and V2 is learning a richer representation that may scale better to harder tasks.

**If p_base still doesn't move:** The lambda_sparse is too low. Increase it (try 0.5, then 1.0). If it still doesn't move, the gradient path through the STE + sigmoid + Bernoulli may be too noisy — try replacing the Bernoulli gate with a deterministic `gate = p_eff` during both training and eval (remove stochasticity), which gives cleaner gradients at the cost of biological plausibility.

---

## Implementation Notes

- Keep the same dataset: sklearn digits 8×8, same train/test split with random_state=42
- Keep SurrogateSpike and LIFLayer unchanged from V1
- Keep the RunSaver system, rate_encode function, and notebook structure
- Keep the same training loop structure (sample-by-sample within batch, stack and mean losses) — just add the synapse resets and sparsity loss
- All existing visualization cells should be updated, not removed
- The notebook should be fully runnable end-to-end with clear markdown explanations of what changed and why
- Include a markdown cell at the top titled "V1 → V2 Changes" summarizing the three architectural changes and the reasoning behind them
- Save metrics.json with all new tracked quantities (p_base, tau_rec, tau_fac, sparsity_loss per epoch)
- Training should still be ~50 epochs. The per-sample timestep loop now includes avail/fac updates which adds compute, but on 8×8 images with T=25 it should still run in reasonable time
