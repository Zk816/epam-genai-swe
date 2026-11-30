import sys

from lawrag.rag import retrieve

question = " ".join(sys.argv[1:]) or "Какая сумма депозита гарантируется?"
for i, hit in enumerate(retrieve(question), 1):
    print(f"[{i}] {hit['similarity']:.3f}  {hit['title'][:70]} · {hit['article']}")
    print("    " + hit["text"][:200].replace("\n", " "))
