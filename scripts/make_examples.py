"""Regenerate the synthetic example dataset (deterministic, no real patients)."""

from __future__ import annotations

import math
import random
from pathlib import Path


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def main() -> None:
    rng = random.Random(20240612)
    rows = []
    for i in range(600):
        x = rng.gauss(0.0, 1.0)
        eta_true = -0.35 + 1.05 * x
        p_true = sigmoid(eta_true)
        y = 1 if rng.random() < p_true else 0
        p_old = sigmoid(-0.50 + 0.62 * x + rng.gauss(0.0, 0.55))
        p_new = sigmoid(-0.38 + 1.00 * x + rng.gauss(0.0, 0.18))
        clip = lambda v: min(0.985, max(0.015, v))
        rows.append((f"SYN-{i + 1:04d}", y, clip(p_old), clip(p_new), p_true))

    target = Path(__file__).resolve().parents[1] / "examples" / "predcal_synthetic.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("record_id,y,p_old,p_new,p_true\n")
        for record_id, y, p_old, p_new, p_true in rows:
            handle.write(
                f"{record_id},{y},{p_old:.10f},{p_new:.10f},{p_true:.10f}\n"
            )
    events = sum(row[1] for row in rows)
    print(f"wrote {target} ({len(rows)} rows, {events} events)")


if __name__ == "__main__":
    main()
