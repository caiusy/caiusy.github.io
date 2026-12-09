"""Recalculate paired AP differences in percentage points, not relative percent."""
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path


def run():
    data = json.loads(Path(__file__).with_name("summary.json").read_text(), parse_float=Decimal)
    for name, rows in data["panels"].items():
        keys = [(r["seed"], r["arm"]) for r in rows]
        assert len(rows) == 7 and all(x == 1 for x in Counter(keys).values())
        scores = {k: v["bicycle_ap_pct"] for k, v in zip(keys, rows)}
        baseline = scores[(None, "dense")]
        for seed in (137, 271):
            simple, moe, half = [scores[(seed, a)] for a in ("single", "moe", "fixed_half")]
            print(f"{name} seed={seed}: single-baseline {simple-baseline:+.4f} pp; "
                  f"single-MoE {simple-moe:+.4f} pp; MoE-fixed_half {moe-half:+.4f} pp")


if __name__ == "__main__":
    run()
