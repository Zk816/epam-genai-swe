import argparse

from lawrag import llm, rag


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question with or without RAG")
    parser.add_argument("question")
    parser.add_argument("--no-rag", action="store_true", help="send the question to the LLM without retrieved laws")
    args = parser.parse_args()

    if args.no_rag:
        print(llm.chat("You are a helpful assistant.", args.question))
        return
    result = rag.answer(args.question)
    print(result.text, "\n\nSources:")
    for i, s in enumerate(result.sources, 1):
        print(f"[{i}] {s['title']} № {s['number']}, {s['article']} ({s['similarity']:.3f}) {s['url']}")


if __name__ == "__main__":
    main()
