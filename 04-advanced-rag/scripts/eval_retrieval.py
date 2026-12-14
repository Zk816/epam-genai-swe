import argparse
import csv
import json
import random
import statistics
import subprocess
import time
import zlib
from pathlib import Path

from lawrag.config import settings
from lawrag.retrieval import CONFIGS

RESULTS = Path(__file__).resolve().parents[1] / "results"
DEPTH = 10
KS = (1, 3, 5, 10)


def load_eval(split: str) -> list[dict]:
    with open(settings.data_dir / "eval_set.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["query_type"] != "out_of_scope"]
    return [r for r in rows if split == "all" or r["split"] == split]


def with_typos(text: str, seed: int, share: float = 0.1) -> str:
    rng = random.Random(seed)
    words = text.split()
    candidates = [i for i, w in enumerate(words) if len(w) >= 4]
    for i in rng.sample(candidates, max(1, round(len(words) * share))) if candidates else []:
        w = words[i]
        j = rng.randrange(len(w) - 1)
        words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:] if rng.random() < 0.5 else w[:j] + w[j + 1:]
    return " ".join(words)


def first_rank(hits: list, golds: set[tuple[str, str]], law_only: bool = False) -> int | None:
    for i, h in enumerate(hits, 1):
        if (law_only and h.law_id in {g[0] for g in golds}) or (h.law_id, h.article) in golds:
            return i
    return None


def summarise(rows: list[dict]) -> dict:
    ranks = [r["rank"] for r in rows]
    out = {f"hit@{k}": sum(1 for x in ranks if x and x <= k) / len(ranks) for k in KS}
    out["mrr@5"] = sum(1 / x for x in ranks if x and x <= 5) / len(ranks)
    out["law_acc@1"] = sum(1 for r in rows if r["law_rank"] == 1) / len(rows)
    lat = sorted(r["latency_ms"] for r in rows)
    out["latency_p50_ms"] = statistics.median(lat)
    out["latency_p95_ms"] = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
    out["n"] = len(rows)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", choices=sorted(CONFIGS))
    parser.add_argument("--split", default="test", choices=["dev", "test", "all"])
    args = parser.parse_args()
    retrieve = CONFIGS[args.config]

    cases = load_eval(args.split)
    retrieve(cases[0]["question"], DEPTH)
    rows = []
    for condition in ("clean", "typos"):
        for case in cases:
            query = case["question"] if condition == "clean" else with_typos(case["question"], zlib.crc32(case["id"].encode()))
            golds = {tuple(g.split(":", 1)) for g in case["golds"].split("|")}
            started = time.perf_counter()
            hits = retrieve(query, DEPTH)
            latency = (time.perf_counter() - started) * 1000
            rows.append({"id": case["id"], "query_type": case["query_type"], "condition": condition, "query": query,
                         "rank": first_rank(hits, golds), "law_rank": first_rank(hits, golds, law_only=True),
                         "top1": f"{hits[0].law_id}:{hits[0].article}" if hits else "", "latency_ms": round(latency, 1)})

    summary = {"config": args.config, "split": args.split, "meta": {
        "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "embed_model": settings.embed_model, "chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap,
        "depth": DEPTH}, "metrics": {}}
    for condition in ("clean", "typos"):
        part = [r for r in rows if r["condition"] == condition]
        main_part = [r for r in part if r["query_type"] != "module3"]
        summary["metrics"][condition] = {"overall": summarise(main_part)} | {
            t: summarise([r for r in part if r["query_type"] == t]) for t in sorted({r["query_type"] for r in part})}

    RESULTS.mkdir(exist_ok=True)
    stem = RESULTS / f"{args.config}_{args.split}"
    with open(f"{stem}.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(f"{stem}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    for condition, groups in summary["metrics"].items():
        print(f"\n{args.config} / {args.split} / {condition}")
        print("| group | n | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@5 | Law@1 | p50 ms | p95 ms |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for name, m in groups.items():
            print(f"| {name} | {m['n']} | {m['hit@1']:.3f} | {m['hit@3']:.3f} | {m['hit@5']:.3f} | {m['hit@10']:.3f} | "
                  f"{m['mrr@5']:.3f} | {m['law_acc@1']:.3f} | {m['latency_p50_ms']:.0f} | {m['latency_p95_ms']:.0f} |")


if __name__ == "__main__":
    main()
