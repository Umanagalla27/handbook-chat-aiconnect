"""Measures retrieval: `python -m eval.run`.

questions.json was used to tune the stop words and synonyms. heldout.json was
written afterwards and never tuned on, so its numbers are the honest ones.
"""

import json
from pathlib import Path

from app.main import INDEX

FOLDER = Path(__file__).parent


def evaluate(name: str) -> dict:
    cases = json.loads((FOLDER / f"{name}.json").read_text(encoding="utf-8"))
    ranks, refused, misses = [], [], []
    for case in cases:
        found = [hit.section.id for hit in INDEX.search(case["question"], 3)]
        if case["expected"] is None:
            refused.append(not found)
            correct = not found
        else:
            rank = found.index(case["expected"]) + 1 if case["expected"] in found else 0
            ranks.append(rank)
            correct = rank == 1
        if not correct:
            misses.append({**case, "found": found})
    return {
        "hit_at_1": sum(rank == 1 for rank in ranks) / len(ranks),
        "hit_at_3": sum(rank > 0 for rank in ranks) / len(ranks),
        "mrr": sum(1 / rank for rank in ranks if rank) / len(ranks),
        "out_of_scope_empty": sum(refused) / len(refused),
        "misses": misses,
    }


if __name__ == "__main__":
    print(json.dumps({name: evaluate(name) for name in ("questions", "heldout")}, indent=2))
