# SNN AutoResearch — Bio-Inspired Architecture Discovery

An autonomous research loop that evolves novel SNN architectures by cross-pollinating biological mechanisms, physics principles, and ML techniques. Built on the [Karpathy AutoResearch](https://github.com/karpathy/autoresearch) pattern.

## Architecture

```
MiniMax M2.7 (OpenRouter) ──→ Propose experiment ──→ Write train.py
        ↑                                               │
        │                                               ▼
  Concept genome         Gemma4 9B (local) ◄──── Feasibility check
  + sticky cache               │                  + Code critic
        ↑                      ▼                        │
        │              Analyze results              Run SNN training
        │                      │                    (5 min budget)
        └──────────────────────┴────────────────────────┘
                    Ratchet: keep if score improves
```

## Prompt Caching Strategy

OpenRouter uses "sticky routing" — requests with the same system prompt prefix
route to the same provider instance, getting implicit KV cache hits. The system
prompt (program.md + concept genome) stays identical; only the user message
(current code + history) changes per call.

MiniMax M2.7 pricing: $0.30/M input, $1.20/M output.
100 experiments overnight ≈ $2-4 total.

## Setup

### Prerequisites
- NVIDIA GPU (5060 Ti 16GB for training + Gemma4 9B inference)
- Python 3.10+
- Ollama with Gemma4 9B installed
- OpenRouter API key

### Install
```bash
pip install -r requirements.txt

# Gemma4 via Ollama
ollama pull gemma4   # default tag, or gemma4:e4b-nvfp4 for 9.6GB VRAM version
ollama serve
```

### Configure
```bash
export OPENROUTER_API_KEY="your-key-here"
```

### Run
```bash
# First run establishes baseline (vanilla LIF SNN on MNIST)
python orchestrator.py

# Let it run overnight — ~12 experiments/hour
# Ctrl+C safely stops and saves state
# Re-run to continue from where you left off
```

## File Structure

| File | Role | Who modifies |
|------|------|-------------|
| `prepare.py` | Data, eval, scoring, logging | NOBODY (immutable) |
| `train.py` | SNN model + training loop | AGENT ONLY |
| `program.md` | Research strategy | HUMAN (you) |
| `concept_genome.json` | Evolutionary concept pool | AUTO-UPDATED by results |
| `orchestrator.py` | Main loop + API calls | NOBODY (infrastructure) |

## Steering the Research

Edit `program.md` to change research direction. Edit `concept_genome.json` to add new concepts from papers you read. The system adapts — concepts that win get higher fitness and are selected more often.

## Results

All experiments log to `results/results.jsonl`. Check `logs/` for per-experiment analysis. The concept genome's fitness scores tell you which biological mechanisms are actually working.
