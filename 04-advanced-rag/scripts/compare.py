import argparse
import csv
import math
import random
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
RESAMPLES = 10_000


def per_question(config: str, split: str, condition: str) -> dict[str, dict]:
    with open(RESULTS / f"{config}_{split}.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["condition"] == condition and r["query_type"] != "module3"]
    return {r["id"]: {"hit1": r["rank"] == "1", "rr": 1 / int(r["rank"]) if r["rank"] and int(r["rank"]) <= 5 else 0.0}
            for r in rows}


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("new")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    rng = random.Random(0)

    print(f"| condition | metric | {args.base} | {args.new} | relative change | 95% CI (bootstrap) | McNemar p |")
    print("|---|---|---|---|---|---|---|")
    for condition in ("clean", "typos"):
        a, b = per_question(args.base, args.split, condition), per_question(args.new, args.split, condition)
        ids = sorted(a.keys() & b.keys())
        for metric, key in (("Hit@1", "hit1"), ("MRR@5", "rr")):
            xa, xb = [float(a[i][key]) for i in ids], [float(b[i][key]) for i in ids]
            base, new = sum(xa) / len(ids), sum(xb) / len(ids)
            rel = []
            for _ in range(RESAMPLES):
                idx = [rng.randrange(len(ids)) for _ in ids]
                sa, sb = sum(xa[i] for i in idx), sum(xb[i] for i in idx)
                rel.append(sb / sa - 1 if sa else math.inf)
            rel.sort()
            lo, hi = rel[int(0.025 * RESAMPLES)], rel[int(0.975 * RESAMPLES)]
            p = "–"
            if key == "hit1":
                gained = sum(1 for i in ids if b[i]["hit1"] and not a[i]["hit1"])
                lost = sum(1 for i in ids if a[i]["hit1"] and not b[i]["hit1"])
                p = f"{mcnemar_p(gained, lost):.2g} (+{gained}/−{lost})"
            print(f"| {condition} | {metric} | {base:.3f} | {new:.3f} | {new / base - 1:+.1%} | "
                  f"[{lo:+.1%}, {hi:+.1%}] | {p} |")


if __name__ == "__main__":
    main()
