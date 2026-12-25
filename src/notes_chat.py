"""Interactive PDF question answering. Run python -m src.notes_chat path/to/notes.pdf."""
import argparse
from .notes_rag import Embedder, LocalGenerator, NotesIndex, answer


def main():
    parser = argparse.ArgumentParser(description="Chat with a text-based PDF.")
    parser.add_argument("pdf", help="Path to a text-based PDF")
    args = parser.parse_args()
    index = NotesIndex(args.pdf, Embedder(), size=800, overlap=120)
    generator = LocalGenerator()
    print("Ask a question. Type exit to stop.")
    while True:
        question = input("Question: ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue
        result = answer(index, question, generator)
        print(result["answer"])
        if result["pages"]:
            print("Source page:", ", ".join(map(str, result["pages"])))


if __name__ == "__main__":
    main()
