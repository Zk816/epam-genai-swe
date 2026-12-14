import csv
import time

from lawrag import db
from lawrag.chunking import chunk_header, chunk_law
from lawrag.config import settings
from lawrag.embeddings import embed


def main() -> None:
    db.init_schema()
    with open(settings.data_dir / "manifest.csv", encoding="utf-8") as f:
        laws = list(csv.DictReader(f))
    for law in laws:
        started = time.perf_counter()
        text = (settings.data_dir / "laws" / f"{law['id']}.txt").read_text(encoding="utf-8")
        chunks = chunk_law(text)
        headers = [chunk_header(law, c.article) for c in chunks]
        vectors = embed([c.text for c in chunks])
        ctx_vectors = embed([f"{h}\n{c.text}" for h, c in zip(headers, chunks)])
        db.save_law({k: v for k, v in law.items() if k != "match"}, chunks, headers, vectors, ctx_vectors)
        print(f"{law['id']:<18} {len(chunks):>5} chunks  {vectors.shape[1]}-d  {time.perf_counter() - started:5.1f}s")
    print(db.counts())


if __name__ == "__main__":
    main()
