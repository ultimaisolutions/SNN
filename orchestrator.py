"""
orchestrator.py — Main autoresearch loop (v2).

Fixes from v1:
  - Response format: JSON metadata + separate ```python fence (no more
    embedded-code-in-JSON truncation failures)
  - AST syntax check on generated code before training (catches broken code
    before wasting 5 min of GPU time)
  - Gemma4 critic removed (it was returning parse_failed 100% of the time)
  - Exploration nudge: tracks last 5 experiments' concepts and reminds the
    proposer to try untested concepts when stuck
  - All file writes use utf-8 encoding

Uses:
  - MiniMax M2.7 via OpenRouter for experiment proposal + implementation
  - GPU for SNN training

Cost estimate for overnight run (100 experiments):
  - MiniMax M2.7 @ $0.30/M in, $1.20/M out: ~$0.70-1.00 total
"""

import os
import sys
import ast
import json
import shutil
import subprocess
import time
import traceback
import re
from pathlib import Path
from datetime import datetime

import requests as http_requests

# ─── Config ──────────────────────────────────────────────────────────────────

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
PROPOSER_MODEL = "minimax/minimax-m2.7"

MAX_EXPERIMENTS = 100
TRAIN_PY = Path("train.py")
TRAIN_PY_BACKUP = Path("train.py.best")

# ─── Load Static Context ────────────────────────────────────────────────────

def load_program_md():
    with open("program.md", encoding="utf-8") as f:
        return f.read()

def load_concept_genome():
    with open("concept_genome.json", encoding="utf-8") as f:
        return f.read()

def load_train_py():
    with open(TRAIN_PY, encoding="utf-8") as f:
        return f.read()

def load_results_history():
    results_file = Path("results/results.jsonl")
    if not results_file.exists():
        return "No experiments run yet."
    with open(results_file, encoding="utf-8") as f:
        lines = f.readlines()
    if not lines:
        return "No experiments run yet."
    recent = lines[-20:]
    return "".join(recent)


def get_recent_concepts(n=5):
    """Return concepts used in the last n experiments (for exploration nudging)."""
    results_file = Path("results/results.jsonl")
    if not results_file.exists():
        return []
    with open(results_file, encoding="utf-8") as f:
        lines = f.readlines()
    recent = lines[-n:]
    concepts = set()
    for line in recent:
        try:
            r = json.loads(line.strip())
            for c in r.get("concepts_used", []):
                concepts.add(c)
        except json.JSONDecodeError:
            pass
    return sorted(concepts)


def get_untested_concepts():
    """Return concepts with zero tests (for exploration nudging)."""
    try:
        with open("concept_genome.json", encoding="utf-8") as f:
            genome = json.load(f)
    except Exception:
        return []
    untested = []
    for cid, c in genome.get("concepts", {}).items():
        if c.get("times_tested", 0) == 0:
            untested.append(cid)
    return untested


# ─── Response Parsing (JSON + code fence) ───────────────────────────────────

def extract_json_block(text):
    """Extract the first balanced {...} block from text."""
    text = text.strip()
    # Find first {
    start = text.find("{")
    if start == -1:
        return None
    # Walk through to find matching }
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    return None
    return None


def extract_code_block(text):
    """Extract Python code from a ```python ... ``` fence."""
    # Try ```python first (most common)
    match = re.search(r"```python\s*\n(.*?)\n```", text, re.DOTALL)
    if match:
        return match.group(1)
    # Fall back to any ``` fence
    match = re.search(r"```\s*\n(.*?)\n```", text, re.DOTALL)
    if match:
        return match.group(1)
    return None


def validate_python_syntax(code):
    """Return (ok, error_msg) after parsing with ast."""
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as e:
        return False, f"SyntaxError at line {e.lineno}: {e.msg}"


def validate_interface(code):
    """Check that required functions are defined."""
    required = ["build_model", "run_model", "train_one_epoch", "run_experiment"]
    missing = []
    for fn in required:
        if f"def {fn}" not in code:
            missing.append(fn)
    if missing:
        return False, f"Missing required functions: {missing}"
    return True, None


# ─── OpenRouter API ─────────────────────────────────────────────────────────

def build_system_prompt():
    """System prompt kept identical across calls for sticky routing cache hits."""
    program = load_program_md()
    genome = load_concept_genome()

    return f"""You are an autonomous SNN research agent. Your job is to propose and implement novel experiments that combine biological, physical, and ML concepts to build maximally efficient spiking neural networks.

CRITICAL: Respond in TWO parts.

Part 1: A JSON object (under 400 tokens) with this exact schema:
{{"hypothesis": "...", "concepts_used": [...], "key_changes": "..."}}

Part 2: The complete train.py in a python code fence:
```python
(full file contents)
```

Do NOT embed code inside the JSON. Do NOT escape newlines in the code. The JSON is tiny metadata; the code is in a separate fenced block.

<program>
{program}
</program>

<concept_genome>
{genome}
</concept_genome>"""


def propose_experiment_openrouter(current_train_py, best_score, experiment_num):
    """Ask MiniMax M2.7 to propose the next experiment. Returns (proposal_dict, usage)."""
    if not OPENROUTER_API_KEY:
        raise ValueError("Set OPENROUTER_API_KEY environment variable")

    system_prompt = build_system_prompt()
    history = load_results_history()
    recent_concepts = get_recent_concepts(n=5)
    untested_concepts = get_untested_concepts()

    exploration_hint = ""
    if recent_concepts:
        exploration_hint += f"\n\nConcepts used in last 5 experiments: {recent_concepts}"
    if untested_concepts:
        exploration_hint += f"\nUntested concepts (prefer these if stuck): {untested_concepts[:8]}"

    user_msg = f"""Experiment #{experiment_num}. Current best score: {best_score:.4f}

<experiment_history>
{history}
</experiment_history>

<current_train_py>
{current_train_py}
</current_train_py>
{exploration_hint}

Propose and implement the next experiment per the response format in the system prompt. The hypothesis must be under 200 chars. The code must actually route information through spiking layers (not a linear skip exploit)."""

    payload = {
        "model": PROPOSER_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg}
        ],
        "max_tokens": 12000,  # raised from 8192 to reduce truncation
        "temperature": 0.7,
        "reasoning": {"effort": "medium"}
    }

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/snn-autoresearch",
        "X-Title": "SNN AutoResearch"
    }

    resp = http_requests.post(OPENROUTER_BASE_URL, json=payload, headers=headers, timeout=300)
    resp.raise_for_status()
    data = resp.json()

    choice = data["choices"][0]["message"]
    text = choice.get("content") or ""
    finish_reason = data["choices"][0].get("finish_reason", "")

    usage = data.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    cache_details = usage.get("prompt_tokens_details", {})
    cached = cache_details.get("cached_tokens", 0)

    cost_in = prompt_tokens * 0.30 / 1_000_000
    cost_out = completion_tokens * 1.20 / 1_000_000
    print(f"[openrouter] prompt={prompt_tokens} (cached={cached}) | "
          f"completion={completion_tokens} | finish={finish_reason} | "
          f"cost=${cost_in + cost_out:.4f}")

    if not text:
        raise ValueError(f"Empty response from API. finish_reason={finish_reason}")

    # Parse JSON metadata
    metadata = extract_json_block(text)
    if metadata is None:
        raise ValueError(f"Could not extract JSON metadata from response.\nFirst 500 chars:\n{text[:500]}")

    # Parse code block
    code = extract_code_block(text)
    if code is None or len(code) < 100:
        raise ValueError(f"Could not extract code block from response (got {len(code) if code else 0} chars).\nFirst 500 chars:\n{text[:500]}")

    proposal = {
        "hypothesis": metadata.get("hypothesis", "(no hypothesis)"),
        "concepts_used": metadata.get("concepts_used", []),
        "key_changes": metadata.get("key_changes", "(no summary)"),
        "new_train_py": code,
    }

    return proposal, usage


# ─── Experiment Runner ───────────────────────────────────────────────────────

def run_train_py():
    """Execute train.py as subprocess. Returns (eval_results, score)."""
    result = subprocess.run(
        [sys.executable, "-c", """
import sys
sys.path.insert(0, '.')
from train import run_experiment
import json
eval_results, score = run_experiment()
print("__RESULT__" + json.dumps({"eval": eval_results, "score": score}))
"""],
        capture_output=True, text=True, timeout=400,
        cwd=str(Path(__file__).parent),
        encoding="utf-8",
        errors="replace"
    )

    if result.returncode != 0:
        raise RuntimeError(f"train.py failed:\n{result.stderr[-1500:]}")

    for line in result.stdout.split("\n"):
        if line.startswith("__RESULT__"):
            data = json.loads(line[len("__RESULT__"):])
            return data["eval"], data["score"]

    raise RuntimeError(f"No __RESULT__ in output:\n{result.stdout[-500:]}")


# ─── Cost Tracker ────────────────────────────────────────────────────────────

class CostTracker:
    def __init__(self):
        self.total_input = 0
        self.total_output = 0
        self.total_cached = 0
        self.calls = 0

    def add(self, usage):
        self.total_input += usage.get("prompt_tokens", 0)
        self.total_output += usage.get("completion_tokens", 0)
        self.total_cached += usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        self.calls += 1

    @property
    def cost(self):
        return (self.total_input * 0.30 + self.total_output * 1.20) / 1_000_000

    def report(self):
        cr = (self.total_cached / max(self.total_input, 1)) * 100
        return (f"Calls: {self.calls} | In: {self.total_input:,}tok "
                f"({cr:.0f}% cached) | Out: {self.total_output:,}tok | ${self.cost:.4f}")


# ─── Main Loop ───────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("SNN AutoResearch v2 — Bio-Inspired Architecture Discovery")
    print(f"  Proposer:  {PROPOSER_MODEL} via OpenRouter")
    print(f"  Validator: Python AST (local, free)")
    print("=" * 70)

    if not OPENROUTER_API_KEY:
        print("\nERROR: set OPENROUTER_API_KEY=sk-or-v1-...")
        sys.exit(1)

    cost = CostTracker()

    Path("results").mkdir(exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    # ── Baseline ──
    from prepare import load_baseline
    if load_baseline() is None:
        print("\n[baseline] Running vanilla LIF SNN...")
        eval_results, score = run_train_py()
        print(f"[baseline] acc={eval_results['accuracy']:.4f} "
              f"params={eval_results['param_count']:,} "
              f"spikes={eval_results['spikes_per_sample']:.1f} "
              f"score={score:.4f}")
        best_score = score
        shutil.copy(TRAIN_PY, TRAIN_PY_BACKUP)
    else:
        baseline = load_baseline()
        print(f"\n[baseline] Loaded: acc={baseline['accuracy']:.4f} params={baseline['param_count']:,}")
        from prepare import load_results, compute_score
        results = load_results()
        best_score = max((r["score"] for r in results), default=compute_score(baseline, baseline))
        if not TRAIN_PY_BACKUP.exists():
            shutil.copy(TRAIN_PY, TRAIN_PY_BACKUP)

    exp_start = 0
    if Path("results/results.jsonl").exists():
        with open("results/results.jsonl", encoding="utf-8") as f:
            exp_start = sum(1 for line in f if line.strip())

    consecutive_api_failures = 0
    MAX_CONSECUTIVE_FAILURES = 5

    print(f"\n[start] Experiment #{exp_start + 1} | Best: {best_score:.4f} | Max: {MAX_EXPERIMENTS}\n")

    for i in range(exp_start + 1, exp_start + MAX_EXPERIMENTS + 1):
        print(f"\n{'─' * 70}")
        print(f"EXP #{i}  |  Best: {best_score:.4f}  |  {cost.report()}")
        print(f"{'─' * 70}")

        try:
            # 1. Propose
            print("[1/5] Proposing (MiniMax M2.7)...")
            proposal, usage = propose_experiment_openrouter(load_train_py(), best_score, i)
            cost.add(usage)
            consecutive_api_failures = 0
            print(f"  → {proposal['hypothesis'][:120]}")
            print(f"  → Concepts: {proposal['concepts_used']}")

            # 2. Syntax check (AST, free, deterministic)
            print("[2/5] Syntax check (Python AST)...")
            new_code = proposal["new_train_py"]
            ok, err = validate_python_syntax(new_code)
            if not ok:
                print(f"  ✗ Rejected: {err}")
                from prepare import log_result
                log_result(i, proposal["hypothesis"], proposal["concepts_used"],
                           {"accuracy": 0, "param_count": 0, "spikes_per_sample": 0, "total_spikes": 0},
                           0.0, False, 0, "SYNTAX_ERROR")
                continue
            ok, err = validate_interface(new_code)
            if not ok:
                print(f"  ✗ Rejected: {err}")
                from prepare import log_result
                log_result(i, proposal["hypothesis"], proposal["concepts_used"],
                           {"accuracy": 0, "param_count": 0, "spikes_per_sample": 0, "total_spikes": 0},
                           0.0, False, 0, "INTERFACE_ERROR")
                continue
            print(f"  ✓ Code parses and has required interface")

            # 3. Apply
            print("[3/5] Applying changes...")
            shutil.copy(TRAIN_PY, f"checkpoints/train_exp{i}_before.py")
            with open(TRAIN_PY, "w", encoding="utf-8") as f:
                f.write(new_code)
            shutil.copy(TRAIN_PY, f"checkpoints/train_exp{i}_proposed.py")

            # 4. Train
            print("[4/5] Training (5 min budget)...")
            try:
                eval_results, score = run_train_py()
            except Exception as e:
                print(f"  ✗ TRAIN FAILED: {str(e)[:200]}")
                shutil.copy(TRAIN_PY_BACKUP, TRAIN_PY)
                from prepare import log_result, update_concept_fitness
                log_result(i, proposal["hypothesis"], proposal["concepts_used"],
                           {"accuracy": 0, "param_count": 0, "spikes_per_sample": 0, "total_spikes": 0},
                           0.0, False, 0, "TRAIN_FAILED")
                update_concept_fitness(proposal["concepts_used"], won=False)
                continue

            # 5. Evaluate
            kept = score > best_score
            print(f"\n  acc={eval_results['accuracy']:.4f}  "
                  f"params={eval_results['param_count']:,}  "
                  f"spikes={eval_results['spikes_per_sample']:.2f}")
            print(f"  score={score:.4f} vs {best_score:.4f}  "
                  f"→ {'✓ NEW BEST' if kept else '✗ reverted'}")

            # Anti-exploit warning (informational only — score already = 0)
            if eval_results['spikes_per_sample'] < 5.0:
                print(f"  ⚠ Zero-spike model detected — disqualified by scoring")

            if kept:
                best_score = score
                shutil.copy(TRAIN_PY, TRAIN_PY_BACKUP)
            else:
                shutil.copy(TRAIN_PY_BACKUP, TRAIN_PY)

            from prepare import log_result, get_code_hash, update_concept_fitness
            log_result(i, proposal["hypothesis"], proposal["concepts_used"],
                       eval_results, score, kept, 300, get_code_hash())
            update_concept_fitness(proposal["concepts_used"], won=kept)

            # Per-experiment log
            with open(f"logs/exp{i}.json", "w", encoding="utf-8") as f:
                json.dump({
                    "id": i, "ts": datetime.now().isoformat(),
                    "hypothesis": proposal["hypothesis"],
                    "concepts": proposal["concepts_used"],
                    "changes": proposal["key_changes"],
                    "results": eval_results, "score": score,
                    "kept": kept,
                }, f, indent=2)

        except KeyboardInterrupt:
            print("\n\n[stopped] State saved. Resume by running again.")
            break
        except http_requests.exceptions.HTTPError as e:
            consecutive_api_failures += 1
            print(f"\n  API HTTP error: {e}")
            if consecutive_api_failures >= MAX_CONSECUTIVE_FAILURES:
                print(f"  {MAX_CONSECUTIVE_FAILURES} consecutive API failures — bailing out.")
                break
            time.sleep(10)
            continue
        except Exception as e:
            print(f"\n  LOOP ERROR: {e}")
            traceback.print_exc()
            if TRAIN_PY_BACKUP.exists():
                shutil.copy(TRAIN_PY_BACKUP, TRAIN_PY)
            time.sleep(3)
            continue

    # ── Summary ──
    print("\n" + "=" * 70)
    print("SESSION COMPLETE")
    print("=" * 70)
    from prepare import load_results
    results = load_results()
    wins = [r for r in results if r.get("kept")]
    print(f"Experiments: {len(results)} | Wins: {len(wins)} | Best: {best_score:.4f}")
    print(f"Cost: {cost.report()}")

    if wins:
        concept_wins = {}
        for w in wins:
            for c in w["concepts_used"]:
                concept_wins[c] = concept_wins.get(c, 0) + 1
        print("\nWinning concepts:")
        for c, n in sorted(concept_wins.items(), key=lambda x: -x[1]):
            print(f"  {c}: {n} wins")

    print(f"\nBest model: {TRAIN_PY_BACKUP}")
    print(f"Next: python graduate.py")


if __name__ == "__main__":
    main()
