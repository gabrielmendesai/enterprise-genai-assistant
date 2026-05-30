import argparse
from typing import Any

from src.providers.model_factory import get_chat_model
from src.retrieval.retriever import DEFAULT_TOP_K, retrieve_relevant_chunks


SYSTEM_INSTRUCTIONS = """You are an internal company assistant.
Answer only with information supported by the provided context.
If the context does not contain the answer, say that you do not know based on the available documents.
Keep the answer concise and include no unsupported assumptions."""


def format_context(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks so the chat model can use them as context."""
    context_blocks: list[str] = []

    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk["metadata"]
        context_blocks.append(
            "\n".join(
                [
                    f"[Source {index}]",
                    f"Document: {metadata.get('source')}",
                    f"Title: {metadata.get('title')}",
                    f"Chunk ID: {metadata.get('chunk_id')}",
                    f"Text: {chunk['text']}",
                ]
            )
        )

    return "\n\n".join(context_blocks)


def build_prompt(question: str, context: str) -> str:
    """Build the final prompt sent to the chat model."""
    return f"""{SYSTEM_INSTRUCTIONS}

Context:
{context}

Question:
{question}

Answer:"""


def build_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create a compact list of sources used by the answer."""
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()

    for chunk in chunks:
        metadata = chunk["metadata"]
        source = metadata.get("source")
        chunk_id = metadata.get("chunk_id")
        source_key = (source, chunk_id)

        if source_key in seen:
            continue

        sources.append(
            {
                "source": source,
                "title": metadata.get("title"),
                "chunk_id": chunk_id,
                "score": chunk["score"],
            }
        )
        seen.add(source_key)

    return sources


def answer_question(question: str, top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    """Retrieve relevant chunks and generate a grounded answer."""
    chunks = retrieve_relevant_chunks(question, top_k)
    context = format_context(chunks)
    prompt = build_prompt(question, context)
    chat_model = get_chat_model()
    response = chat_model.invoke(prompt)

    return {
        "answer": response.content,
        "sources": build_sources(chunks),
        "chunks": chunks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a question using the local RAG pipeline.")
    parser.add_argument("question", help="Question to answer using retrieved company documents.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of chunks to retrieve.")
    args = parser.parse_args()

    try:
        result = answer_question(args.question, args.top_k)
    except (RuntimeError, ValueError) as error:
        print(f"Error: {error}")
        raise SystemExit(1) from error

    print("Answer:")
    print(result["answer"])
    print()
    print("Sources:")

    for source in result["sources"]:
        print(f"- {source['source']}, chunk {source['chunk_id']}")


if __name__ == "__main__":
    main()
