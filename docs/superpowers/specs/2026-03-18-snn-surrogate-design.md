# Surrogate-Gradient SNN + Run Saving — Design Spec
**Date:** 2026-03-18
**Source prompts:** `snn_surrogate_prompt.md`, `snn_prompt.md`
**Deliverable:** `snn_surrogate_notebook.ipynb` (18 cells) + `RunSaver` class

> **Note on RunSaver:** The `RunSaver` class and run-saving Cell 18 are additions not present in either source prompt. They replace the MNIST swap-in guide (now Cell 17, moved from Cell 18) and represent the only structural deviation from the source prompt's 18-cell layout.

---

## Context & Motivation

The original `snn_notebook.ipynb` (pure bio-plausible STDP + reward modulation) achieved only ~12% test accuracy — effectively random chance. Root-cause diagnosis (from `snn_surrogate_prompt.md`):

1. Phase 1 STDP created degenerate features (all hidden neurons converged to similar vertical stripes)
2. Output neurons went completely silent after Phase 1 due to over-selective hidden layer
3. Phase 2 reward-modulated STDP was dead-on-arrival: `active_mask` required both pre and post neurons to fire; zero output spikes = all-zero mask = no weight updates
4. Fundamental credit-assignment failure: global reward cannot tell W2 which hidden neurons contributed

**Solution:** Bio-Machine Hybrid SNN — keep biological forward pass (LIF dynamics, rate coding, resistance gating, lateral inhibition, binary spikes), replace STDP+reward with surrogate gradient descent (BPTT via PyTorch autograd). This is the standard approach in modern neuromorphic computing (Neftci et al. 2019, Zenke & Ganguli 2018).

---

## Goals

- **Primary:** `snn_surrogate_notebook.ipynb` — self-contained Jupyter notebook, **18 cells**
- **Success criterion:** ≥60% test accuracy on `sklearn.datasets.load_digits()` (realistic target: 70–85%)
- **Secondary (addition):** `RunSaver` class — each completed run auto-saves to `runs/YYYY-MM-DD_HH-MM-SS/` with notebook copy, plots, and metrics JSON
- **Constraint:** Forward pass must use real spiking dynamics. PyTorch is used for autograd only — no `nn.Linear`, no framework layers.

---

## File

| File | Status | Description |
|---|---|---|
| `snn_surrogate_notebook.ipynb` | **New** | 18-cell notebook; does not overwrite original |
| `snn_notebook.ipynb` | Preserved | Original STDP version kept for comparison |

---

## Tech Stack

- Python 3.10+, NumPy (data manipulation), Matplotlib (visualizations), scikit-learn (data loading only)
- **PyTorch** (`torch.autograd.Function`, `torch.optim.Adam`, `torch.nn.functional.cross_entropy`, `torch.nn` for `Parameter`)
- `pathlib.Path`, `shutil`, `json`, `datetime` (run saving)
- Single `.ipynb` — all code inline, no external modules
- `plt.style.use('seaborn-v0_8-whitegrid')` called once in Cell 2 — applies globally

---

## Architecture

```
Input (64 pixels, rate-coded to spike trains over T=25 timesteps)
  → ResistanceSynapse(W1, R1_logit): 64→200, stochastic STE gating
  → LIFLayer (200 neurons, threshold=1.2, lateral inhibition=0.3)
  → ResistanceSynapse(W2, R2_logit): 200→10, stochastic STE gating
  → LIFLayer (10 neurons, threshold=0.6, lateral inhibition=0.8)
  → Sum output spikes over T timesteps → cross-entropy loss
  → BPTT with surrogate gradients
```

### What stays biological (forward pass)
- LIF neuron dynamics: `V = beta * V + I`; fire at threshold; reset
- Rate coding: Poisson spike trains, T=25 timesteps
- Resistance gates on synapses: stochastic during training, deterministic `(1-R)` during eval
- Lateral inhibition: firing neurons suppress non-firing peers
- Binary spiking communication between layers (0/1 spikes)

### What becomes machine learning (backward pass)
- Cross-entropy loss on output spike counts summed over T
- BPTT with fast-sigmoid surrogate gradient for non-differentiable spikes
- Adam optimizer for W1, W2, R1_logit, R2_logit
- Single training phase — no unsupervised pre-training needed

---

## Core Components

### `SurrogateSpike` (custom autograd Function)

```python
class SurrogateSpike(torch.autograd.Function):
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
        surrogate = 1.0 / (1.0 + dV) ** 2   # fast sigmoid
        return grad_output * surrogate, None, None
```

### `LIFLayer` (differentiable)

Lateral inhibition uses the simpler subtraction form:

```python
class LIFLayer:
    def step(self, input_current):
        self.V = self.beta * self.V + input_current
        spikes = SurrogateSpike.apply(self.V, self.threshold, self.surrogate_beta)
        # Lateral inhibition: subtract from non-firing neurons only
        n_firing = spikes.sum()
        if n_firing > 0:
            inhibition = n_firing * self.inhibition_strength
            self.V = torch.where(spikes > 0, self.V,
                                 torch.clamp(self.V - inhibition, min=0.0))
        # Differentiable soft reset
        self.V = self.V * (1.0 - spikes)
        return spikes
```

### `ResistanceSynapse` (STE gating)

**Parameters — stored as `torch.nn.Parameter` inside a plain Python class (not `nn.Module`):**

```python
class ResistanceSynapse:
    def __init__(self, n_pre, n_post, config):
        W_init = torch.abs(torch.randn(n_pre, n_post)) * config['w_init_scale']
        # Column-normalize to target_sum (initial only)
        col_sums = W_init.sum(dim=0, keepdim=True).clamp(min=1e-8)
        W_init = W_init / col_sums * config['w_target_sum']
        self.W = torch.nn.Parameter(W_init)

        # R parameterized via logit so sigmoid maps to [R_min, R_max]
        # Inverse: R_logit = log((r_init - R_min) / (R_max - r_init))
        r, lo, hi = config['r_init'], config['R_min'], config['R_max']
        logit_init = torch.full((n_pre, n_post),
                                float(torch.log(torch.tensor((r - lo) / (hi - r)))))
        self.R_logit = torch.nn.Parameter(logit_init)

    def R(self, config):
        return config['R_min'] + (config['R_max'] - config['R_min']) * torch.sigmoid(self.R_logit)

    def forward_train(self, pre_spikes, config):
        R = self.R(config)
        gate_prob = 1.0 - R
        gate_sample = (torch.rand_like(R) < gate_prob).float()
        gate = gate_sample - gate_prob.detach() + gate_prob  # STE
        return (pre_spikes.unsqueeze(-1) * self.W * gate).sum(dim=0)

    def forward_eval(self, pre_spikes, config):
        gate = 1.0 - self.R(config)
        return (pre_spikes.unsqueeze(-1) * self.W * gate).sum(dim=0)
```

**Optimizer and weight clamp:**

```python
# All four learnable tensors passed as a flat list
optimizer = torch.optim.Adam(
    [snn.syn1.W, snn.syn1.R_logit, snn.syn2.W, snn.syn2.R_logit],
    lr=config['lr']
)

# After optimizer.step(), keep weights non-negative
with torch.no_grad():
    snn.syn1.W.clamp_(min=0.0)
    snn.syn2.W.clamp_(min=0.0)
```

### `ResistanceSNN`

- Composes two `ResistanceSynapse` + `LIFLayer` pairs
- `forward(spike_trains, config, training=True)`: processes T timesteps, returns `output_spike_counts` (shape: 10)
- `predict(image, config)`: rate-encode → forward(training=False) → argmax
- `evaluate(X, y, config)`: accuracy on dataset

---

## Loss & Optimizer

```python
# Per sample
loss = F.cross_entropy(output_spike_counts.unsqueeze(0), label.unsqueeze(0))

# Gradient clipping (BPTT stability)
torch.nn.utils.clip_grad_norm_(
    [snn.syn1.W, snn.syn1.R_logit, snn.syn2.W, snn.syn2.R_logit],
    max_norm=config['grad_clip']
)
```

---

## Training Loop

Single phase, `n_epochs=50`, `batch_size=64`. Per epoch: accumulate batch losses, compute train/test accuracy, log mean R1/R2. Capture total training time with `time` module.

---

## Hyperparameters (Cell 2 `config` dict)

```python
config = {
    'T': 25,
    'n_input': 64,
    'n_hidden': 200,
    'n_output': 10,
    'beta': 0.85,
    'threshold_hidden': 1.2,
    'threshold_output': 0.6,
    'inhibition_hidden': 0.3,
    'inhibition_output': 0.8,
    'R_min': 0.05,
    'R_max': 0.85,
    'r_init': 0.3,
    'w_init_scale': 0.08,
    'w_target_sum': 2.0,
    'surrogate_beta': 25.0,
    'lr': 1e-3,
    'batch_size': 64,
    'n_epochs': 50,
    'grad_clip': 1.0,
    'weight_decay': 0.0,
    'seed': 42,
}
```

Reproducibility: `torch.manual_seed(42)` + `np.random.seed(42)` at top of Cell 2. `train_test_split(..., stratify=y, random_state=42)`. Normalize pixel values: `X / 16.0`.

---

## RunSaver Class (addition — not in source prompt)

Defined in Cell 2, initialized as `run_saver = RunSaver()` immediately after config.

```python
class RunSaver:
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
        print(f"Run saved to: {self.run_dir}")
        print(f"  {n_plots} plots, metrics.json, notebook copy")
```

### Run folder structure

```
runs/
  2026-03-18_14-30-00/
    metrics.json
    snn_surrogate_notebook_2026-03-18_14-30-00.ipynb
    plots/
      04_rate_coding_raster.png
      05_lif_demo.png
      06_resistance_synapse.png
      07_surrogate_gradient_curve.png
      10_training_progress.png
      11_accuracy_plot.png
      12_viz1_training_curves.png
      13_viz2_receptive_fields.png
      14_viz3_resistance_heatmaps.png
      14_viz4_spike_rasters.png
      15_viz5_confusion_matrix.png
      15_viz6_per_digit_r2.png
      16_viz7_pipeline_walkthrough.png
```

### `metrics.json` schema

```json
{
  "timestamp": "2026-03-18T14:30:00",
  "final_test_accuracy": 0.782,
  "final_train_accuracy": 0.814,
  "training_time_seconds": 342.5,
  "config": { "T": 25, "n_hidden": 200 },
  "train_accuracies": [0.12, 0.34],
  "test_accuracies": [0.11, 0.31],
  "losses": [2.31, 1.85],
  "mean_r1_per_epoch": [0.30, 0.28],
  "mean_r2_per_epoch": [0.30, 0.27]
}
```

---

## 18-Cell Notebook Structure

| Cell | Type | Content | `run_saver.save_figure` call |
|---|---|---|---|
| 1 | markdown | Intro — bio-machine hybrid, surrogate gradients theory | — |
| 2 | code | Imports + `plt.style.use('seaborn-v0_8-whitegrid')` + config + `RunSaver` class + `run_saver = RunSaver()` | — |
| 3 | code | Data loading, normalize `/16.0`, stratified split | — |
| 4 | code | `rate_encode()` → torch tensors + raster demo plot | `save_figure(fig, "04_rate_coding_raster")` |
| 5 | code | `SurrogateSpike` + `LIFLayer` + membrane charge-fire-reset demo | `save_figure(fig, "05_lif_demo")` |
| 6 | code | `ResistanceSynapse` (STE) + sanity checks | `save_figure(fig, "06_resistance_synapse")` |
| 7 | code | Surrogate gradient curve vs Heaviside visualization | `save_figure(fig, "07_surrogate_gradient_curve")` |
| 8 | code | Loss function + optimizer setup (no figure) | — |
| 9 | code | `ResistanceSNN` class — `forward()`, `predict()`, `evaluate()` (no figure) | — |
| 10 | code | Training loop — 50 epochs; save `W1_initial` before loop; live per-epoch print logging (no figure) | — |
| 11 | code | Results summary + accuracy plot | `save_figure(fig, "11_accuracy_plot")` |
| 12 | code | Viz 1 — 3 subplots: (1) loss vs epoch, (2) train+test accuracy vs epoch, (3) R1/R2 means vs epoch | `save_figure(fig, "12_viz1_training_curves")` |
| 13 | code | Viz 2 — W1 receptive fields: init vs trained (2 grids, RdBu colormap) | `save_figure(fig, "13_viz2_receptive_fields")` |
| 14 | code | Viz 3 (R1/R2 heatmaps) + Viz 4 (output spike rasters per digit) | `save_figure(fig3, "14_viz3_resistance_heatmaps")`, `save_figure(fig4, "14_viz4_spike_rasters")` |
| 15 | code | Viz 5 (confusion matrix) + Viz 6 (per-digit R2 profiles) | `save_figure(fig5, "15_viz5_confusion_matrix")`, `save_figure(fig6, "15_viz6_per_digit_r2")` |
| 16 | code | Viz 7 — single sample: input image, rate raster, hidden raster, output bar | `save_figure(fig, "16_viz7_pipeline_walkthrough")` |
| 17 | markdown | MNIST swap-in guide | — |
| 18 | code | `run_saver.finalize(metrics_dict)` — writes metrics.json + copies notebook | — |

---

## Visualizations

- **Cell 2:** `plt.style.use('seaborn-v0_8-whitegrid')` called once — applies globally.
- **Cell 7 (new):** Side-by-side plot: left = Heaviside step function (forward), right = fast sigmoid surrogate gradient `1/(1 + beta*|V-θ|)²` (backward). Annotate with `beta=25`.
- **Cell 10:** Live per-epoch print only (loss, train acc, test acc, mean R1, mean R2). No figure. All training curve charts produced in Cell 12.
- **Cell 12 (Viz 1):** Three subplots — (1) loss vs epoch; (2) train + test accuracy vs epoch; (3) mean R1 and mean R2 vs epoch. Single training phase — no boundary line.
- **Cell 13 (Viz 2):** Two 10×10 grids of W1 columns reshaped to 8×8 (parametrize `img_shape=(8,8)` for MNIST compatibility). Left: before training (random init). Right: after training. Diverging colormap (RdBu or coolwarm).
- **Cells 14–16:** Same specs as original notebook (resistance heatmaps, spike rasters, confusion matrix, per-digit R2 profiles, single-sample pipeline walkthrough).

---

## Known Failure Modes

| Failure | Symptom | Fix |
|---|---|---|
| Vanishing surrogate gradients | Loss stalls after epoch 1–2 | Increase `surrogate_beta` or reduce threshold |
| Exploding BPTT gradients | Loss → NaN | Gradient clipping (`max_norm=grad_clip`) |
| All-zero output spikes | Accuracy ~10%, no convergence | Lower `threshold_output` or increase W2 init scale |
| R → R_min everywhere | Resistance collapses | Check STE formula; add `weight_decay` to R_logit |
