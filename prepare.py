"""
prepare.py — IMMUTABLE. Do not modify.

Data preparation, evaluation, and runtime utilities for SNN autoresearch.
This file defines the fixed experimental protocol that all experiments
are measured against.
"""

import torch
import torch.nn.functional as F
import time
import json
import os
import hashlib
from pathlib import Path
from datetime import datetime

# ─── Constants ───────────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("./data")
RESULTS_FILE = Path("./results/results.jsonl")
CHECKPOINT_DIR = Path("./checkpoints")
CONCEPT_GENOME_FILE = Path("./concept_genome.json")

# Experiment budget
TIME_BUDGET_SECONDS = 300  # 5 minutes per experiment

# MNIST config
NUM_CLASSES = 10
INPUT_SIZE = 784  # 28x28 flattened
NUM_TIMESTEPS = 25  # temporal unrolling for SNN

# Baseline reference (set after first vanilla run)
BASELINE_FILE = Path("./results/baseline.json")


# ─── Data Loading ────────────────────────────────────────────────────────────

def get_data_loaders(batch_size=128):
    """Load MNIST with standard train/val/test split."""
    from torchvision import datasets, transforms

    DATA_DIR.mkdir(exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_full = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)

    # 55k train, 5k val
    train_set, val_set = torch.utils.data.random_split(
        train_full, [55000, 5000],
        generator=torch.Generator().manual_seed(42)
    )

    test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True, drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=True
    )

    return train_loader, val_loader, test_loader


# ─── Evaluation ──────────────────────────────────────────────────────────────

def count_parameters(model):
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_spikes(spike_recordings):
    """
    Count total spikes from a list of spike tensors.
    spike_recordings: list of tensors, each (timesteps, batch, neurons) or (batch, neurons)
    """
    total = 0
    for rec in spike_recordings:
        total += rec.sum().item()
    return total


@torch.no_grad()
def evaluate(model, val_loader, run_fn):
    """
    Evaluate model on validation set.

    Args:
        model: the SNN model
        val_loader: validation data loader
        run_fn: callable(model, data) -> (logits, spike_recordings)
            - logits: (batch, num_classes) — output scores
            - spike_recordings: list of spike tensors for spike counting

    Returns:
        dict with accuracy, total_spikes, spikes_per_sample, param_count
    """
    model.eval()
    correct = 0
    total = 0
    total_spikes = 0

    for data, target in val_loader:
        data, target = data.to(DEVICE), target.to(DEVICE)
        data = data.view(data.size(0), -1)  # flatten to (batch, 784)

        logits, spike_recordings = run_fn(model, data)
        pred = logits.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)
        total_spikes += count_spikes(spike_recordings)

    accuracy = correct / total
    param_count = count_parameters(model)
    spikes_per_sample = total_spikes / total

    return {
        "accuracy": accuracy,
        "total_spikes": total_spikes,
        "spikes_per_sample": spikes_per_sample,
        "param_count": param_count,
    }


def compute_score(eval_results, baseline=None):
    """
    Compute composite score with anti-reward-hacking disqualifications.

    HARD DISQUALIFICATIONS (return 0.0):
      - spikes_per_sample < MIN_SPIKES: network isn't actually using spike-based
        computation (probably exploiting a linear skip connection)
      - accuracy < MIN_ACC: too poor to matter
      - accuracy < 85% of baseline: performance collapse

    SCORING (when not disqualified):
      score = accuracy * (param_ratio ^ 0.3) * (spike_ratio ^ 0.2)

    Ratios are capped at 5.0 so extreme compression can't dominate accuracy.
    Exponents are modest so accuracy remains the dominant factor.

    On first run (no baseline), score = accuracy to establish the reference.
    """
    acc = eval_results["accuracy"]
    spikes = eval_results["spikes_per_sample"]
    params = eval_results["param_count"]

    # Hard thresholds (absolute, not baseline-relative)
    MIN_SPIKES = 5.0   # below this, the network isn't spiking — it's a linear classifier
    MIN_ACC = 0.5      # below this, not worth anything on MNIST

    if spikes < MIN_SPIKES:
        return 0.0
    if acc < MIN_ACC:
        return 0.0

    # First run establishes baseline
    if baseline is None:
        return acc

    # Accuracy collapse relative to baseline
    if acc < baseline["accuracy"] * 0.85:
        return 0.0

    # Capped efficiency ratios
    param_ratio = min(baseline["param_count"] / max(params, 1), 5.0)
    spike_ratio = min(baseline["spikes_per_sample"] / max(spikes, 1e-6), 5.0)

    # Accuracy dominates; efficiency provides modest multiplier
    score = acc * (param_ratio ** 0.3) * (spike_ratio ** 0.2)
    return score


# ─── Baseline Management ────────────────────────────────────────────────────

def save_baseline(eval_results):
    """Save baseline metrics from the vanilla first run."""
    BASELINE_FILE.parent.mkdir(exist_ok=True)
    with open(BASELINE_FILE, "w") as f:
        json.dump(eval_results, f, indent=2)
    print(f"[prepare] Baseline saved: {eval_results}")


def load_baseline():
    """Load baseline metrics. Returns None if no baseline exists."""
    if BASELINE_FILE.exists():
        with open(BASELINE_FILE) as f:
            return json.load(f)
    return None


# ─── Result Logging ──────────────────────────────────────────────────────────

def log_result(experiment_id, hypothesis, concepts_used, eval_results, score,
               kept, train_time_seconds, code_hash=None):
    """Append experiment result to JSONL log."""
    RESULTS_FILE.parent.mkdir(exist_ok=True)

    entry = {
        "timestamp": datetime.now().isoformat(),
        "experiment_id": experiment_id,
        "hypothesis": hypothesis,
        "concepts_used": concepts_used,
        "accuracy": eval_results["accuracy"],
        "param_count": eval_results["param_count"],
        "spikes_per_sample": eval_results["spikes_per_sample"],
        "score": score,
        "kept": kept,
        "train_time_seconds": train_time_seconds,
        "code_hash": code_hash,
    }

    with open(RESULTS_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")

    return entry


def load_results():
    """Load all experiment results."""
    if not RESULTS_FILE.exists():
        return []
    results = []
    with open(RESULTS_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def get_code_hash(filepath="train.py"):
    """Hash the current train.py for change tracking."""
    with open(filepath, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:12]


# ─── Concept Genome ─────────────────────────────────────────────────────────

def load_concept_genome():
    """Load the concept genome database."""
    with open(CONCEPT_GENOME_FILE) as f:
        return json.load(f)


def save_concept_genome(genome):
    """Save updated concept genome."""
    with open(CONCEPT_GENOME_FILE, "w") as f:
        json.dump(genome, f, indent=2)


def update_concept_fitness(concepts_used, won):
    """Update fitness scores for concepts used in an experiment."""
    genome = load_concept_genome()
    scoring = genome["meta"]["scoring"]

    for concept_id in concepts_used:
        if concept_id in genome["concepts"]:
            c = genome["concepts"][concept_id]
            c["times_tested"] += 1
            if won:
                c["wins"] += 1
                c["fitness"] += scoring["fitness_update_on_win"]
            else:
                c["losses"] += 1
                c["fitness"] = max(
                    c["fitness"] + scoring["fitness_update_on_loss"],
                    scoring["fitness_floor"]
                )

    # Update combination tracking
    if len(concepts_used) >= 2 and won:
        for i, c1 in enumerate(concepts_used):
            for c2 in concepts_used[i + 1:]:
                if c1 in genome["concepts"] and c2 in genome["concepts"]:
                    if c2 not in genome["concepts"][c1]["combines_well_with"]:
                        genome["concepts"][c1]["combines_well_with"].append(c2)
                    if c1 not in genome["concepts"][c2]["combines_well_with"]:
                        genome["concepts"][c2]["combines_well_with"].append(c1)

    if len(concepts_used) >= 2 and not won:
        for i, c1 in enumerate(concepts_used):
            for c2 in concepts_used[i + 1:]:
                if c1 in genome["concepts"] and c2 in genome["concepts"]:
                    if c2 not in genome["concepts"][c1]["combines_poorly_with"]:
                        genome["concepts"][c1]["combines_poorly_with"].append(c2)
                    if c1 not in genome["concepts"][c2]["combines_poorly_with"]:
                        genome["concepts"][c2]["combines_poorly_with"].append(c1)

    save_concept_genome(genome)


# ─── Timer Context Manager ──────────────────────────────────────────────────

class TimeBudget:
    """Context manager that enforces a time budget."""
    def __init__(self, seconds=TIME_BUDGET_SECONDS):
        self.seconds = seconds
        self.start = None

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        pass

    @property
    def elapsed(self):
        return time.time() - self.start

    @property
    def remaining(self):
        return max(0, self.seconds - self.elapsed)

    @property
    def expired(self):
        return self.elapsed >= self.seconds


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print(f"Time budget: {TIME_BUDGET_SECONDS}s per experiment")
    train_loader, val_loader, test_loader = get_data_loaders()
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")
    print("prepare.py OK")
