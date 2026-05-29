import argparse
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import Chroma

from src.config.settings import load_settings
from src.providers.model_factory import get_embedding_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VECTORSTORE_DIR = PROJECT_ROOT / "data" / "vectorstore"
DEFAULT_TOP_K = 4


def load_vector_store(vectorstore_dir: Path = VECTORSTORE_DIR) -> Chroma:
    """Load the persisted ChromaDB collection with the configured embedding model."""
    settings = load_settings()
    embeddings = get_embedding_model(settings)

    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=embeddings,
        persist_directory=str(vectorstore_dir),
    )


def retrieve_relevant_chunks(query: str, top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
    """Retrieve the most relevant chunks for a user query."""
    vector_store = load_vector_store()
    results = vector_store.similarity_search_with_score(query, k=top_k)

    return [
        {
            "text": document.page_content,
            "metadata": document.metadata,
            "score": score,
        }
        for document, score in results
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve relevant chunks from the local ChromaDB vector store.")
    parser.add_argument("query", help="Question or search text to retrieve context for.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of chunks to return.")
    args = parser.parse_args()

    try:
        chunks = retrieve_relevant_chunks(args.query, args.top_k)
    except (RuntimeError, ValueError) as error:
        print(f"Error: {error}")
        raise SystemExit(1) from error

    print(f"Query: {args.query}")
    print(f"Chunks returned: {len(chunks)}")

    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk["metadata"]
        preview = chunk["text"].replace("\n", " ")[:300]

        print()
        print(f"Result {index}")
        print(f"Score: {chunk['score']}")
        print(f"Source: {metadata.get('source')}")
        print(f"Title: {metadata.get('title')}")
        print(f"Chunk ID: {metadata.get('chunk_id')}")
        print(f"Text: {preview}...")


if __name__ == "__main__":
    main()
