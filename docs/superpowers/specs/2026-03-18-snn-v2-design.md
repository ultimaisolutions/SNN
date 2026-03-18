# SNN V2: Activity-Dependent Resistance — Design Spec
**Date:** 2026-03-18
**Source prompt:** `snn_v2_prompt.md`
**Deliverable:** `snn_v2_notebook.ipynb` (21 cells) + updated `RunSaver` metrics schema

---

## Context & Motivation

The V1 surrogate-gradient notebook (`snn_surrogate_notebook.ipynb`) achieved **94.7% test accuracy** but revealed a critical architectural flaw: **the resistance mechanism did nothing.** Over 50 epochs, mean R₁ moved 0.299→0.297 and mean R₂ moved 0.300→0.305. All learning happened in W.

**Root cause:** Multiplicative redundancy. The effective current `spike × W × (1-R)` is equivalent to `spike × W_effective` where `W_effective = W × (1-R)`. Both W and R are static per-synapse scalars — the optimizer always prefers W because it has cleaner gradients.

**Design rule violated:** For a gating mechanism to be non-redundant, it must vary along a dimension that the weight does not.

**V2 solution:** Three stacking changes that break the W-R symmetry:
1. Activity-dependent resistance (temporal dynamics that W cannot replicate)
2. Sparsity pressure (forces p_base to make pruning decisions)
3. Separate learning rates (compensates for attenuated gradients through sigmoid/softplus)

---

## Goals

- **Primary:** `snn_v2_notebook.ipynb` — self-contained 21-cell Jupyter notebook
- **Success criteria:** 90%+ accuracy with visibly active, structured plasticity parameters. 85%+ with demonstrably working plasticity is still a win.
- **Secondary:** Updated `RunSaver` metrics schema with all new tracked quantities
- **Constraint:** Forward pass uses real spiking dynamics. PyTorch for autograd only.

---

## Files

| File | Status | Description |
|---|---|---|
| `snn_v2_notebook.ipynb` | **New** | 21-cell notebook with activity-dependent resistance |
| `snn_surrogate_notebook.ipynb` | Preserved | V1 surrogate gradient version |
| `snn_notebook.ipynb` | Preserved | Original STDP version |
| `CLAUDE.md` | Updated | Reflect V2 existence and architecture |

---

## Architecture

```
Input (64 pixels, rate-coded, T=25 timesteps)
  → DynamicResistanceSynapse(W₁, p₁, τ_rec₁, τ_fac₁): 64→200
  → LIFLayer (200 neurons, threshold=1.2, β=0.85, inhibition=0.3)
  → DynamicResistanceSynapse(W₂, p₂, τ_rec₂, τ_fac₂): 200→10
  → LIFLayer (10 neurons, threshold=0.6, β=0.85, inhibition=0.8)
  → Sum output spikes over T → cross-entropy + sparsity loss
  → BPTT with surrogate gradients
```

### Unchanged from V1
- `SurrogateSpike` — custom autograd Function, fast sigmoid surrogate `1/(1 + β|V-θ|)²`, β=25.0
- `LIFLayer` — LIF dynamics, lateral inhibition (subtraction form), differentiable soft reset
- `rate_encode()` — Poisson spike trains from pixel intensities
- `RunSaver` class — updated metrics schema only
- Dataset: sklearn digits 8×8, /16.0 normalization, stratified split, seed=42

### What changes

| V1 | V2 | Why |
|---|---|---|
| `ResistanceSynapse` (static W, static R) | `DynamicResistanceSynapse` (static W, dynamic p/avail/fac) | R was redundant with W. Activity-dependent dynamics break the symmetry. |
| Single flat LR (1e-3 for all params) | Per-group LRs (1e-3 weights, 5e-3 p_logit, 1e-3 tau) | Plasticity params have attenuated gradients through sigmoid/softplus |
| No regularization | Sparsity loss on p_base (λ=0.1, targets 0.6/0.5) | Forces p_base to make pruning decisions |
| `ResistanceSNN` | `DynamicResistanceSNN` | Calls syn.reset() before timestep loop, uses param groups |

---

## Core Component: `DynamicResistanceSynapse`

### Learnable parameters (nn.Parameter)
- `W[i,j]` — static weight (connection strength), clamped ≥ 0
- `p_logit[i,j]` — baseline release probability, sigmoid → [0,1], init ≈ 0.5
- `tau_rec_raw[i,j]` — vesicle recovery time constant, softplus + 0.5 → positive, init raw = 2.0
- `tau_fac_raw[i,j]` — facilitation decay time constant, softplus + 0.5 → positive, init raw = 1.5

### Dynamic state (reset per sample, NOT parameters)
- `avail[i,j]` — vesicle availability, starts 1.0, depletes on spikes, recovers via τ_rec
- `fac[i,j]` — facilitation variable, starts 1.0, increases on spikes (capped at `fac_cap`), decays via τ_fac

### Derived quantities
- `p_base = sigmoid(p_logit)` — baseline release probability
- `tau_rec = softplus(tau_rec_raw) + 0.5` — recovery time constant (min 0.5)
- `tau_fac = softplus(tau_fac_raw) + 0.5` — facilitation decay time constant (min 0.5)
- `p_eff = clamp(p_base × fac, 0, 1)` — effective release probability per timestep

### Per-timestep forward pass

```python
def forward(self, pre_spikes, training=True, record=False):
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
```

### `__init__` initialization
In addition to the learnable parameters, `__init__` must initialize:
- `self.fac_cap = config['fac_cap']` — stored from config for use in forward pass
- `self._avail_history = []` and `self._fac_history = []` — recording buffers
- W initialization follows V1's pattern: `torch.abs(torch.randn(n_pre, n_post)) * config['w_init_scale']`, then column-normalize to `config['w_target_sum']`

### `reset()` method
Called before each sample's timestep loop. Sets `avail` and `fac` to tensors of 1.0 with same shape as W. Clears `_avail_history` and `_fac_history`.

### `mean_p()` method
Returns `(p_base.mean(), tau_rec.mean(), tau_fac.mean())` for logging.

---

## Training Loop & Loss

### Optimizer (per-group learning rates)

```python
optimizer = torch.optim.Adam([
    {'params': [syn1.W, syn2.W], 'lr': config['lr_weights']},
    {'params': [syn1.p_logit, syn2.p_logit], 'lr': config['lr_plasticity']},
    {'params': [syn1.tau_rec_raw, syn2.tau_rec_raw], 'lr': config['lr_timeconstants']},
    {'params': [syn1.tau_fac_raw, syn2.tau_fac_raw], 'lr': config['lr_timeconstants']},
])
```

### Loss computation

```python
task_loss = torch.stack(sample_losses).mean()
sparse_loss = (sparsity_loss(snn.syn1, config['target_sparsity_1']) +
               sparsity_loss(snn.syn2, config['target_sparsity_2']))
total_loss = task_loss + config['lambda_sparse'] * sparse_loss
total_loss.backward()
```

Where:
```python
def sparsity_loss(synapse, target_sparsity):
    p = synapse.p_base()
    active_frac = p.mean()
    target_active = 1.0 - target_sparsity
    return (active_frac - target_active) ** 2
```

### Training structure
- 50 epochs, batch_size=64, sample-by-sample within batch (forward pass is unbatched — one sample at a time, batch loop is external)
- Before each sample's timestep loop: `syn1.reset()`, `syn2.reset()` + LIF resets
- After `optimizer.step()`: clamp `W ≥ 0`
- Grad clipping: `max_norm=1.0` on all parameters

**Note on periodic normalization:** V1 used periodic weight normalization every 200 samples and a w_max=0.5 clamp. The V2 prompt only specifies W ≥ 0 clamping. The sparsity regularization may provide sufficient weight control, but if weights explode during training, re-introduce periodic normalization as a fallback.

### Reproducibility
Set `torch.manual_seed(config['seed'])` and `np.random.seed(config['seed'])` at the top of Cell 2. Use `train_test_split(..., stratify=y, random_state=config['seed'])` for data split.

### Per-epoch log format

```
  Ep    Loss  Train%  Test%   p1    p2   τr1   τr2   τf1   τf2  Sparse
   1  1.8234   66.2%  65.3% 0.500 0.500  2.55  2.55  2.07  2.07  0.042
```

### Fallback plan
If p_base doesn't move: increase `lambda_sparse` to 0.5, then 1.0. If still dead, replace Bernoulli gate with deterministic `gate = p_eff` in both training and eval.

---

## Config Dict

```python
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
    'p_release_init': 0.5,
    'tau_rec_init': 2.0,
    'tau_fac_init': 1.5,
    'fac_cap': 5.0,

    # NEW: Sparsity regularization
    'lambda_sparse': 0.1,
    'target_sparsity_1': 0.6,
    'target_sparsity_2': 0.5,

    # NEW: Per-group learning rates
    'lr_weights': 1e-3,
    'lr_plasticity': 5e-3,
    'lr_timeconstants': 1e-3,

    # KEPT for backward compat (optimizer uses per-group rates above)
    'lr': 1e-3,

    # REMOVED: R_min, R_max, r_init (replaced by p_release_init)
}
```

---

## Notebook Cell Structure (21 Cells)

| Cell | Type | Content | RunSaver call |
|---|---|---|---|
| 1 | markdown | V1 → V2 Changes: three architectural changes, why V1's resistance failed, what V2 fixes | — |
| 2 | code | Imports + plt.style + V2 config + RunSaver + run_saver init | — |
| 3 | code | Data loading, normalize /16.0, stratified split | — |
| 4 | code | `rate_encode()` + raster demo | `save_figure(fig, "04_rate_coding_raster")` |
| 5 | code | `SurrogateSpike` + `LIFLayer` + membrane demo | `save_figure(fig, "05_lif_demo")` |
| 6 | code | `DynamicResistanceSynapse` + sanity checks | `save_figure(fig, "06_dynamic_synapse")` |
| 7 | code | Surrogate gradient curve viz | `save_figure(fig, "07_surrogate_gradient_curve")` |
| 8 | code | `sparsity_loss()` + loss/optimizer explanation | — |
| 9 | code | `DynamicResistanceSNN` class | — |
| 10 | code | Training loop — 50 epochs | — |
| 11 | code | Results summary + accuracy plot | `save_figure(fig, "11_accuracy_plot")` |
| 12 | code | Viz 1 — 2-row training curves (loss/acc/sparsity + p_base/τ_rec/τ_fac) | `save_figure(fig, "12_viz1_training_curves")` |
| 13 | code | Viz 2 — W1 receptive fields (init vs trained) | `save_figure(fig, "13_viz2_receptive_fields")` |
| 14 | code | Viz 3 — p_base + τ_rec + τ_fac heatmaps | `save_figure(fig, "14_viz3_parameter_heatmaps")` |
| 15 | code | Viz 4 — Output spike rasters per digit | `save_figure(fig, "15_viz4_spike_rasters")` |
| 16 | code | Viz 5 — Confusion matrix + Viz 6 — Per-digit profiles (p_base₂, τ_rec₂) | `save_figure(fig5/fig6)` |
| 17 | code | Viz 7 — Single sample pipeline walkthrough (with vesicle depletion) | `save_figure(fig, "17_viz7_pipeline_walkthrough")` |
| 18 | code | Viz 8 — Vesicle depletion dynamics (4-panel: image, avail, fac, p_eff) | `save_figure(fig, "18_viz8_vesicle_dynamics")` |
| 19 | code | Viz 9 — Sparsity emergence histogram (p_base distribution) | `save_figure(fig, "19_viz9_sparsity_histogram")` |
| 20 | markdown | MNIST swap-in guide (updated for V2 classes) | — |
| 21 | code | `run_saver.finalize(metrics_dict)` | — |

---

## Metrics Schema

```json
{
  "timestamp": "2026-03-18T14:30:00",
  "final_test_accuracy": 0.91,
  "final_train_accuracy": 0.93,
  "training_time_seconds": 3200,
  "config": {},
  "train_accuracies": [],
  "test_accuracies": [],
  "losses": [],
  "mean_p1_per_epoch": [],
  "mean_p2_per_epoch": [],
  "mean_tau_rec1_per_epoch": [],
  "mean_tau_rec2_per_epoch": [],
  "mean_tau_fac1_per_epoch": [],
  "mean_tau_fac2_per_epoch": [],
  "sparsity_loss_per_epoch": []
}
```

---

## Visualizations Detail

### Viz 1 (Cell 12): Training Curves — 2 rows × 3 columns
- Row 1: (1) Task loss vs epoch, (2) Train/test accuracy vs epoch, (3) Sparsity loss vs epoch
- Row 2: (4) Mean p_base₁ and p_base₂ evolution, (5) Mean τ_rec₁/τ_rec₂ evolution, (6) Mean τ_fac₁/τ_fac₂ evolution

### Viz 2 (Cell 13): Receptive Fields
- Two 10×10 grids of W1 columns reshaped to 8×8. Left: init, Right: trained. RdBu colormap.

### Viz 3 (Cell 14): Parameter Heatmaps
- p_base heatmaps for syn1 (64×200) and syn2 (200×10) — should show NON-uniform structure
- τ_rec heatmaps — should show per-synapse specialization
- τ_fac heatmaps — should show per-synapse specialization

### Viz 4 (Cell 15): Output Spike Rasters
- One subplot per digit class. Same structure as V1.

### Viz 5 (Cell 16): Confusion Matrix
- Standard confusion matrix heatmap.

### Viz 6 (Cell 16): Per-Digit Profiles
- Replace V1's R₂ profiles with p_base₂ profiles AND τ_rec₂ profiles per digit class.

### Viz 7 (Cell 17): Pipeline Walkthrough
- 4-panel: input image, rate-coded raster, hidden spike raster, output spike counts bar chart.
- Updated to also show vesicle depletion timeline alongside spike counts.

### Viz 8 (Cell 18): Vesicle Depletion Dynamics (NEW)
- Uses `record=True` mode on a correctly classified sample.
- 4-panel: (a) Input image, (b) Mean avail in syn1 over T=25, (c) Mean fac in syn1 over T=25, (d) p_eff traces for selected synapses.

### Viz 9 (Cell 19): Sparsity Emergence (NEW)
- Histogram of p_base values for syn1 and syn2 after training.
- Expected bimodal distribution: cluster near 0 (pruned) + cluster near 0.5-1.0 (active).

---

## Success Criteria

1. **p_base NOT uniform** — histogram should be bimodal or at least spread
2. **τ_rec and τ_fac heterogeneous** — heatmaps should show visible variation
3. **Vesicle depletion visible** — avail should decrease over 25 timesteps for active inputs
4. **Per-digit profiles differ** — p_base₂ and τ_rec₂ should show class-specific patterns
5. **Accuracy ≥ 90%** with active plasticity (full success), or ≥ 85% with demonstrably working plasticity (acceptable)
