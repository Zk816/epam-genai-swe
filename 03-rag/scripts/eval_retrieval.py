import csv

from lawrag import db
from lawrag.config import settings
from lawrag.embeddings import embed

K = 5

with open(settings.data_dir / "eval_questions.csv", encoding="utf-8") as f:
    cases = list(csv.DictReader(f))

SQL = """SELECT c.law_id, c.article FROM chunks c ORDER BY c.embedding <=> %(v)s LIMIT %(k)s"""
ranks = []
with db.connect() as conn:
    for case, vector in zip(cases, embed([c["question"] for c in cases])):
        hits = [(r["law_id"], r["article"]) for r in conn.execute(SQL, {"v": vector, "k": K}).fetchall()]
        target = (case["law_id"], case["article"])
        rank = hits.index(target) + 1 if target in hits else None
        ranks.append(rank)
        print(f"{'miss' if rank is None else f'@{rank}':>5}  {case['question']}")

n = len(ranks)
print(f"\nhit@1 {sum(r == 1 for r in ranks)}/{n}   hit@{K} {sum(r is not None for r in ranks)}/{n}   "
      f"MRR@{K} {sum(1 / r for r in ranks if r) / n:.3f}")
