
from app.document_loader import load_pdf
from app.chunker import split_text
from app.retriever import create_index, retrieve_chunks
from app.llm import generate_answer


def main():
    pdf_path = input("Enter the PDF file path: ").strip().strip('"')

    try:
        print("\nLoading document...")
        text = load_pdf(pdf_path)

        print("Splitting document into chunks...")
        chunks = split_text(text)

        print("Creating FAISS index...")
        index = create_index(chunks)

        print("\nDocument ready! You can now ask questions.")

    except Exception as error:
        print(f"\nError loading document: {error}")
        return

    while True:
        question = input("\nAsk a question (or type 'exit'): ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            results = retrieve_chunks(question, chunks, index)

            context = "\n\n".join(
                result["text"] for result in results
            )

            print("\nGenerating answer...")
            answer = generate_answer(question, context)

            print("\nAnswer:")
            print(answer)

        except Exception as error:
            print(f"\nError processing question: {error}")


if __name__ == "__main__":
    main()
