# Rebuild SNN with Surrogate Gradient Learning

## Context

Read `snn_prompt.md` for the original architecture spec, `CLAUDE.md` for the project overview, and `interactive_colearning_architecture.svg` for the architecture diagram. The existing `snn_notebook.ipynb` implements a pure bio-plausible SNN (STDP + reward modulation, zero backprop). It completely failed — stuck at ~10% accuracy (random chance) after 33 epochs of training.

## Why it failed (root cause diagnosis)

1. **Phase 1 STDP creates degenerate features.** The unsupervised STDP with column normalization caused all hidden neurons to converge to similar vertical stripe patterns instead of meaningful digit features. Competitive normalization was too aggressive relative to the STDP learning rates.

2. **Output neurons go completely silent after Phase 1.** Phase 1 makes hidden neurons highly selective (most fire 0-1 times per sample). With W2's target_sum=2.0 spread across 200 mostly-silent hidden inputs, the output current never reaches threshold=0.6. Zero output spikes = no learning signal.

3. **Phase 2 reward-modulated learning is dead on arrival.** The `active_mask` in RewardModulatedSTDP requires both pre AND post neurons to have fired. Since output neurons never fire, the mask is all zeros, so W2 and R2 never update. The resistance heatmap confirms R2 stayed at exactly 0.3 (init value) throughout all 25 epochs.

4. **Fundamental problem: reward + STDP cannot solve credit assignment across layers.** The global reward signal is too blunt — it can't tell W2 which hidden neurons contributed to the error or how to adjust. This is the exact problem backpropagation was designed to solve.

## What to build: Bio-Machine Hybrid SNN

Keep everything biological about the **forward pass** but replace STDP + reward modulation with **surrogate gradient descent** for learning. This is the standard approach in modern neuromorphic computing (Neftci et al. 2019, Zenke & Ganguli 2018).

### Key concept: Surrogate Gradients

Spikes are non-differentiable (Heaviside step function). During the **backward pass only**, we replace the spike function's gradient with a smooth approximation:

```python
# Forward: real spikes (step function)
spike = (membrane_potential >= threshold).float()

# Backward: smooth surrogate gradient
# Use the "fast sigmoid" surrogate:
# surrogate_grad = 1 / (1 + beta * |V - threshold|)^2
# where beta controls sharpness (beta=25 works well)
```

In PyTorch, implement this with a custom autograd Function:
```python
class SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, membrane_potential, threshold, beta=25.0):
        spikes = (membrane_potential >= threshold).float()
        ctx.save_for_backward(membrane_potential)
        ctx.threshold = threshold
        ctx.beta = beta
        return spikes
    
    @staticmethod
    def backward(ctx, grad_output):
        V, = ctx.saved_tensors
        # Fast sigmoid surrogate gradient
        dV = ctx.beta * torch.abs(V - ctx.threshold)
        surrogate = 1.0 / (1.0 + dV) ** 2
        return grad_output * surrogate, None, None
```

### Architecture (same topology, new learning)

```
Input (64 pixels, rate-coded to spike trains over T=25 timesteps)
  → ResistanceSynapse(W1, R1): 64→200, with stochastic gating
  → LIF hidden layer (200 neurons, threshold=1.2, lateral inhibition=0.3)
  → ResistanceSynapse(W2, R2): 200→10, with stochastic gating
  → LIF output layer (10 neurons, threshold=0.6, lateral inhibition=0.8)
  → Sum output spikes over T timesteps → softmax → cross-entropy loss
  → Backprop through time with surrogate gradients
```

### What stays biological (forward pass):
- LIF neuron dynamics (charge → fire → reset, beta=0.85 decay)
- Rate coding input encoding (Poisson spike trains)
- Resistance gates on synapses (stochastic during training, deterministic during eval)
- Lateral inhibition in both layers
- Spiking communication between layers (binary 0/1 spikes)

### What becomes machine learning (backward pass):
- Cross-entropy loss on output spike counts
- Backpropagation through time (BPTT) with surrogate gradients for spike non-differentiability
- Adam optimizer for W1, W2
- Resistance R1, R2 learned via gradient descent too (through the `(1-R)` gating factor)
- Single training phase (no separate unsupervised phase needed — gradients handle credit assignment)

### Tech stack change
- **Add PyTorch** (for autograd only — the forward dynamics are still manual LIF/spike math, not `nn.Linear`)
- Keep NumPy for data manipulation, Matplotlib for viz, sklearn for data loading
- The deliverable is still a single Jupyter notebook

## Implementation Details

### Resistance Synapse (differentiable version)

The resistance gate must be differentiable for backprop. During training use the **straight-through estimator** for the Bernoulli gate:

```python
# Forward: stochastic binary gate
gate_prob = 1.0 - R  # probability of passing
gate_sample = (torch.rand_like(R) < gate_prob).float()
# Straight-through: use sample in forward, but gradient flows through gate_prob
gate = gate_sample - gate_prob.detach() + gate_prob  # STE trick

current = (pre_spikes.unsqueeze(-1) * W * gate).sum(dim=0)
```

During eval: `gate = 1.0 - R` (deterministic expected value, same as before).

R should be parameterized to stay in [R_min, R_max] using a sigmoid:
```python
R_logit = nn.Parameter(...)  # unconstrained
R = R_min + (R_max - R_min) * torch.sigmoid(R_logit)
```

### LIF Layer (differentiable version)

```python
class LIFLayer:
    def forward(self, input_current):
        self.V = self.beta * self.V + input_current
        spikes = SurrogateSpike.apply(self.V, self.threshold, self.surrogate_beta)
        
        # Lateral inhibition (applied to non-firing neurons)
        n_firing = spikes.sum()
        if n_firing > 0:
            inhibition = n_firing * self.inhibition_strength
            self.V = self.V * (1 - spikes) * torch.clamp(1.0 - inhibition / (self.V + 1e-8), min=0.0) + self.V * spikes
            # Simpler: just subtract from non-firing neurons
            # self.V = torch.where(spikes > 0, self.V, torch.clamp(self.V - inhibition, min=0.0))
        
        # Reset fired neurons
        self.V = self.V * (1 - spikes)  # differentiable reset
        
        return spikes
```

### Loss Function

Sum output spikes over T timesteps per neuron → treat as logits → cross-entropy:
```python
output_spike_counts = sum of output_spikes over T timesteps  # shape: (10,)
loss = F.cross_entropy(output_spike_counts.unsqueeze(0), label.unsqueeze(0))
```

### Training Loop

Single phase, batch training:
```python
optimizer = torch.optim.Adam([W1, R1_logit, W2, R2_logit], lr=1e-3)

for epoch in range(50):
    for batch in dataloader:  # batch_size=64
        optimizer.zero_grad()
        
        # Process each sample in batch
        losses = []
        for image, label in zip(batch_images, batch_labels):
            spike_trains = rate_encode(image, T=25)
            
            # Reset membrane potentials
            hidden_V = torch.zeros(200)
            output_V = torch.zeros(10)
            output_spike_total = torch.zeros(10)
            
            for t in range(T):
                input_spikes = spike_trains[t]
                
                # Layer 1
                R1 = R_min + (R_max - R_min) * torch.sigmoid(R1_logit)
                gate1 = ... # STE gating
                hidden_current = (input_spikes.unsqueeze(-1) * W1 * gate1).sum(0)
                hidden_V, hidden_spikes = lif_step(hidden_V, hidden_current, ...)
                
                # Layer 2
                R2 = R_min + (R_max - R_min) * torch.sigmoid(R2_logit)
                gate2 = ... # STE gating
                output_current = (hidden_spikes.unsqueeze(-1) * W2 * gate2).sum(0)
                output_V, output_spikes = lif_step(output_V, output_current, ...)
                
                output_spike_total += output_spikes
            
            loss = F.cross_entropy(output_spike_total.unsqueeze(0), label.unsqueeze(0))
            losses.append(loss)
        
        total_loss = torch.stack(losses).mean()
        total_loss.backward()
        
        # Gradient clipping (important for BPTT stability)
        torch.nn.utils.clip_grad_norm_([W1, R1_logit, W2, R2_logit], max_norm=1.0)
        
        optimizer.step()
        
        # Keep weights non-negative
        with torch.no_grad():
            W1.clamp_(min=0.0)
            W2.clamp_(min=0.0)
```

### Hyperparameters

```python
config = {
    # Architecture (same as before)
    'T': 25,
    'n_input': 64,
    'n_hidden': 200,
    'n_output': 10,
    'beta': 0.85,              # LIF membrane decay
    'threshold_hidden': 1.2,
    'threshold_output': 0.6,
    'inhibition_hidden': 0.3,
    'inhibition_output': 0.8,
    
    # Resistance bounds
    'R_min': 0.05,
    'R_max': 0.85,
    'r_init': 0.3,             # initial R value (sets initial R_logit via inverse sigmoid)
    
    # Weight init
    'w_init_scale': 0.08,
    'w_target_sum': 2.0,       # initial column normalization only (not periodic)
    
    # Surrogate gradient
    'surrogate_beta': 25.0,    # sharpness of surrogate gradient
    
    # Training
    'lr': 1e-3,                # Adam learning rate
    'batch_size': 64,
    'n_epochs': 50,
    'grad_clip': 1.0,
    'weight_decay': 0.0,       # can add if overfitting
    
    # Seed
    'seed': 42,
}
```

### Key Differences from Pure-Bio Version

| Aspect | Old (STDP) | New (Surrogate) |
|--------|-----------|-----------------|
| Learning rule | Local STDP + global reward | Global gradient descent |
| Credit assignment | Reward modulation (broken) | Backprop through time |
| Training phases | 2 (unsupervised + supervised) | 1 (end-to-end supervised) |
| Spike gradient | N/A (no backprop) | Fast sigmoid surrogate |
| Resistance learning | Asymmetric reward/punish | Gradient on sigmoid(R_logit) |
| Weight normalization | Every 200 samples | Not needed (Adam handles scale) |
| Optimizer | None (manual updates) | Adam |
| Expected accuracy | 10% (failed) | 70-90% |

## Notebook Structure

Keep the same 18-cell structure from the original `snn_prompt.md` but adapt:

- **Cell 1**: Updated intro explaining the bio-machine hybrid approach and surrogate gradients
- **Cell 2**: Imports (add `import torch`, `import torch.nn.functional as F`) + config
- **Cell 3**: Data loading (same, but create PyTorch tensors too)
- **Cell 4**: Rate coding (same visualization, now returns torch tensors)
- **Cell 5**: LIF neuron with SurrogateSpike autograd function + same membrane potential demo
- **Cell 6**: Differentiable ResistanceSynapse with STE gating + sanity checks
- **Cell 7**: SurrogateSpike visualization — show the surrogate gradient curve vs the true Heaviside
- **Cell 8**: Loss function and optimizer setup (replaces RewardModulatedSTDP)
- **Cell 9**: Full ResistanceSNN class with forward() that builds computation graph
- **Cell 10**: Training loop (single phase) with epoch logging
- **Cell 11**: Results summary
- **Cells 12-17**: Same visualizations as original (training curves, receptive fields at init vs trained, resistance heatmaps, spike rasters, confusion matrix, per-digit R profiles, single sample walkthrough)
- **Cell 18**: MNIST swap-in guide (same)

## Visualization Requirements

Same as `snn_prompt.md` section "Visualizations", with these changes:

- **Training curves**: Single phase, no Phase 1→2 boundary line. Plot loss AND accuracy vs epoch. Still show R1/R2 mean resistance over training.
- **Receptive fields**: Show at 2 points: before training (random init) and after training. Should show clear digit-like or stroke-like features after training.
- **NEW viz in Cell 7**: Plot the surrogate gradient function alongside the true Heaviside step function. This is the key educational visualization explaining WHY this approach works.
- All other visualizations (resistance heatmaps, spike rasters, confusion matrix, per-digit R profiles, single sample walkthrough) — same specs.

## Success Criteria

- Test accuracy ≥ 60% on sklearn digits (8×8). Realistically should hit 70-85%.
- Resistance R values should show differentiation (not uniform 0.3 everywhere).
- Receptive fields should show digit features or stroke detectors.
- Output spike rasters should show clear winner neurons per digit.
- Training should converge within 50 epochs, under 10 minutes on CPU.

## Important Constraints

- The forward pass must use REAL spiking dynamics — LIF neurons, binary spikes, resistance gating. This is NOT a standard MLP with a spike-shaped activation function. The biology is in the forward pass; the machine learning is only in how we compute parameter updates.
- Do NOT use `nn.Linear` or any PyTorch layer modules for the synapse computation. Implement the resistance-gated synapse manually with raw tensor operations so the bio mechanism is visible and educational.
- Keep all the educational docstrings and comments from the original. This is still a teaching notebook.
- Use `plt.style.use('seaborn-v0_8-whitegrid')` for all plots.
- Set `torch.manual_seed(42)` and `np.random.seed(42)` for reproducibility.
