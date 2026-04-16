"""
graduate.py — Promote winning concepts to harder benchmarks.

Once MNIST experiments identify promising concept combinations,
this script tests whether they generalize to more challenging tasks.

Graduation ladder:
  1. MNIST (baseline) — 784 input, 10 classes, trivial for ANNs
  2. Fashion-MNIST — same dimensions, harder discrimination
  3. Sequential MNIST — row-by-row temporal, tests temporal coding
  4. DVS-Gesture (if tonic installed) — neuromorphic event data
"""

import json
import sys
from pathlib import Path


def get_winning_concepts(min_wins=2):
    """Extract concepts that won multiple times on MNIST."""
    with open("concept_genome.json") as f:
        genome = json.load(f)

    winners = []
    for cid, concept in genome["concepts"].items():
        if concept["wins"] >= min_wins:
            winners.append({
                "id": cid,
                "fitness": concept["fitness"],
                "wins": concept["wins"],
                "losses": concept["losses"],
                "win_rate": concept["wins"] / max(concept["times_tested"], 1),
                "combines_well_with": concept["combines_well_with"],
            })

    winners.sort(key=lambda x: x["fitness"], reverse=True)
    return winners


def get_winning_combinations():
    """Extract concept pairs that won together."""
    results_file = Path("results/results.jsonl")
    if not results_file.exists():
        return []

    pair_wins = {}
    with open(results_file) as f:
        for line in f:
            r = json.loads(line.strip())
            if r["kept"] and len(r["concepts_used"]) >= 2:
                concepts = sorted(r["concepts_used"])
                for i in range(len(concepts)):
                    for j in range(i + 1, len(concepts)):
                        pair = (concepts[i], concepts[j])
                        if pair not in pair_wins:
                            pair_wins[pair] = {"wins": 0, "best_score": 0}
                        pair_wins[pair]["wins"] += 1
                        pair_wins[pair]["best_score"] = max(
                            pair_wins[pair]["best_score"], r["score"]
                        )

    combos = [
        {"pair": list(pair), "wins": data["wins"], "best_score": data["best_score"]}
        for pair, data in pair_wins.items()
    ]
    combos.sort(key=lambda x: x["best_score"], reverse=True)
    return combos


def print_graduation_report():
    """Print a report of what's ready to graduate."""
    print("=" * 60)
    print("GRADUATION REPORT — Ready for harder benchmarks")
    print("=" * 60)

    winners = get_winning_concepts(min_wins=2)
    if not winners:
        print("\nNo concepts have won 2+ times yet. Keep running experiments.")
        return

    print(f"\n{'─' * 60}")
    print("TOP INDIVIDUAL CONCEPTS")
    print(f"{'─' * 60}")
    for w in winners[:10]:
        print(f"  {w['id']}")
        print(f"    Fitness: {w['fitness']:.1f} | "
              f"Wins: {w['wins']} | "
              f"Win rate: {w['win_rate']:.0%}")
        if w["combines_well_with"]:
            print(f"    Synergies: {', '.join(w['combines_well_with'][:5])}")
        print()

    combos = get_winning_combinations()
    if combos:
        print(f"{'─' * 60}")
        print("TOP CONCEPT COMBINATIONS")
        print(f"{'─' * 60}")
        for c in combos[:5]:
            print(f"  {c['pair'][0]} + {c['pair'][1]}")
            print(f"    Joint wins: {c['wins']} | Best score: {c['best_score']:.4f}")
            print()

    print(f"{'─' * 60}")
    print("GRADUATION PLAN")
    print(f"{'─' * 60}")
    if winners:
        top = winners[0]
        print(f"\n  Recommended first graduation: {top['id']}")
        if top["combines_well_with"]:
            print(f"  Best combination: {top['id']} + {top['combines_well_with'][0]}")
        print(f"\n  Next steps:")
        print(f"  1. Copy the winning train.py.best")
        print(f"  2. Swap MNIST for Fashion-MNIST in prepare.py (make a prepare_fmnist.py)")
        print(f"  3. Re-run baseline + the winning architecture")
        print(f"  4. If it generalizes → try Sequential MNIST (temporal test)")
        print(f"  5. If temporal works → try neuromorphic data (DVS-Gesture)")


if __name__ == "__main__":
    print_graduation_report()
