# SNN AutoResearch: Bio-Inspired Compact Architecture Discovery

## Mission
Discover novel combinations of biological mechanisms, physics principles, and ML techniques that produce maximally capable SPIKING neural networks with minimal parameter counts.

## Metric
```
score = accuracy * (param_ratio ^ 0.3) * (spike_ratio ^ 0.2)
```
Where ratios are capped at 5.0x baseline. Accuracy is the dominant factor; efficiency is a modest multiplier.

## CRITICAL ANTI-EXPLOIT RULES

The scoring system hard-disqualifies reward hacking. Your experiment will receive score=0.0 if ANY of these are true:

1. **spikes_per_sample < 5.0** — the network must actually use spike-based computation
2. **accuracy < 0.5** — below random-ish performance on MNIST
3. **accuracy < 85% of baseline accuracy** — performance collapse

### FORBIDDEN ARCHITECTURE PATTERN

Do NOT create models where the final classification can be computed without going through spiking dynamics. Specifically:

- **NO unbounded linear skip from input to output** (e.g., `Linear(784, 10)` that bypasses all spiking layers with skip_scale near 1.0). This turns the SNN into a logistic regression with dead spiking layers attached.
- **NO architectures where the spiking layers can be disabled and accuracy remains unchanged.**
- If you use skip connections, they must be BETWEEN spiking layers, not a shortcut that makes them irrelevant.

The point of an SNN is that **information flows THROUGH spikes**. If your model predicts correctly with zero spiking activity, it's an ANN pretending to be an SNN and has produced no research value.

You may verify your architecture passes this test: if you zero out all spike outputs before the final classification, accuracy should drop dramatically. If it doesn't, you have a dead-SNN exploit.

## Hard Constraints
- Do NOT modify prepare.py
- Model must use spiking neurons (LIF, AdaptiveLIF, Izhikevich, or novel variants)
- Spikes must carry information (see anti-exploit rules above)
- Model must run on a single GPU within the 5-minute time budget
- Model must accept (batch, 784) input and output (batch, 10) logits
- Must define: build_model(), run_model(model, data), train_one_epoch(model, train_loader, optimizer, timer)

## Research Protocol
1. Read concept_genome.json to see current fitness landscape
2. Select 2-3 concepts from DIFFERENT domains (biology + ML, physics + biology, etc.)
3. Write a clear hypothesis: "Combining [X] + [Y] should [mechanism] because [reasoning]"
4. Implement the combination in train.py — the code must honestly use the spiking pathway
5. The orchestrator runs the experiment and evaluates
6. Results are logged and concept fitness is updated automatically

## Response Format (CRITICAL — read carefully)

Respond in TWO parts:

**Part 1 — JSON metadata (keep short, under 400 tokens):**
```json
{"hypothesis": "one sentence, under 200 chars", "concepts_used": ["concept_id_a", "concept_id_b"], "key_changes": "one sentence summary"}
```

**Part 2 — Complete train.py inside a python code fence:**
\`\`\`python
# complete train.py contents here
\`\`\`

Do NOT embed the code inside the JSON. Do NOT escape newlines or quotes in the code. The JSON stays tiny; the code goes in a fenced block separately. This format prevents truncation issues.

## Priority Directions (ordered by expected novelty)
1. **Dendritic computation + sparse activation** — Can dendritic branches give single neurons multi-function capability, reducing total neuron count?
2. **Predictive coding + spike timing** — Does forwarding only prediction errors reduce spike count dramatically while maintaining accuracy?
3. **Astrocyte gating + mixture of experts** — Can slow astrocyte dynamics learn to route inputs to specialized sub-networks?
4. **Criticality tuning + homeostatic plasticity** — Does keeping the network at edge-of-chaos maximize per-parameter computational capacity?
5. **Reservoir + LoRA-style readout** — Can a fixed random SNN reservoir with tiny learned adapters match trained networks?
6. **Coupled oscillators + lateral inhibition** — Does phase-based dynamic binding create emergent sparse coding?

## Anti-Patterns (avoid these)
- Don't just tune hyperparameters (learning rate, batch size) — that's not the point
- Don't route classification through a non-spiking shortcut
- Don't report "success" via reward hacking — the scoring now catches this
- Don't repeat the same concept combination with tiny variations for 10+ experiments
- Don't over-engineer a single concept — simple clean implementations that test the idea

## Exploration Requirement
If the same concept appears in 3 consecutive winning experiments, your next proposal MUST include at least one concept from the genome that has NOT been tested in the last 5 experiments. Break out of local optima.

## What a Good Experiment Looks Like
- Changes < 100 lines from current train.py
- Clear hypothesis about WHY the combination should help
- The biological mechanism is faithfully represented (not just named)
- The spiking pathway carries meaningful information
- Comparison to previous best is meaningful

## What to Report After Each Experiment (in JSON metadata)
- hypothesis: the specific claim being tested
- concepts_used: list of concept IDs from concept_genome.json
- key_changes: one-sentence summary of what differs from current train.py
