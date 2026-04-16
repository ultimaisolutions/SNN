"""
reset.py — Clean slate between autoresearch runs.

Wipes:
  - results/baseline.json (so the new scoring establishes a fresh baseline)
  - results/results.jsonl (polluted by old scoring exploit)
  - checkpoints/* (old proposed train.py files)
  - logs/* (old per-experiment JSON)
  - concept_genome.json fitness fields (keeps concepts, zeros fitness/wins/losses)
  - train.py.best (old winning model that exploited the scoring bug)

Also copies the starter train.py back to train.py so the next run starts
from a real vanilla SNN baseline.

Run this before re-running orchestrator.py after changing scoring or program.md.
"""

import json
import shutil
from pathlib import Path


def reset_results():
    for p in ["results/baseline.json", "results/results.jsonl"]:
        path = Path(p)
        if path.exists():
            path.unlink()
            print(f"  deleted {p}")


def reset_dirs():
    for d in ["checkpoints", "logs"]:
        path = Path(d)
        if path.exists():
            for f in path.iterdir():
                if f.is_file():
                    f.unlink()
            print(f"  cleared {d}/")


def reset_genome():
    path = Path("concept_genome.json")
    if not path.exists():
        print(f"  concept_genome.json not found, skipping")
        return
    with open(path, encoding="utf-8") as f:
        genome = json.load(f)
    for cid, c in genome.get("concepts", {}).items():
        c["fitness"] = 0.0
        c["times_tested"] = 0
        c["wins"] = 0
        c["losses"] = 0
        c["combines_well_with"] = []
        c["combines_poorly_with"] = []
        c["notes"] = []
    with open(path, "w", encoding="utf-8") as f:
        json.dump(genome, f, indent=2)
    print(f"  reset fitness for {len(genome.get('concepts', {}))} concepts")


def reset_train_backup():
    backup = Path("train.py.best")
    if backup.exists():
        backup.unlink()
        print(f"  deleted train.py.best (stale winner)")


def main():
    print("Resetting autoresearch state...")
    reset_results()
    reset_dirs()
    reset_genome()
    reset_train_backup()
    print("\nDone. Next steps:")
    print("  1. Make sure train.py is the vanilla LIF baseline (not the exploit)")
    print("  2. Run: python orchestrator.py")


if __name__ == "__main__":
    main()
