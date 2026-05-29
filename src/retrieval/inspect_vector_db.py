import argparse

from langchain_community.vectorstores import Chroma

from src.config.settings import load_settings
from src.retrieval.retriever import VECTORSTORE_DIR


DEFAULT_SAMPLE_SIZE = 5


def load_vector_store_for_inspection() -> Chroma:
    """Load the ChromaDB collection without creating new embeddings."""
    settings = load_settings()

    return Chroma(
        collection_name=settings.chroma_collection_name,
        persist_directory=str(VECTORSTORE_DIR),
    )


def inspect_vector_db(sample_size: int = DEFAULT_SAMPLE_SIZE) -> None:
    """Print a small human-readable sample from the local vector database."""
    vector_store = load_vector_store_for_inspection()
    settings = load_settings()
    total_vectors = vector_store._collection.count()
    sample = vector_store.get(limit=sample_size, include=["documents", "metadatas"])

    print(f"Vector store: {VECTORSTORE_DIR}")
    print(f"Provider: {settings.ai_provider}")
    print(f"Collection: {settings.chroma_collection_name}")
    print(f"Total vectors: {total_vectors}")
    print(f"Sample size: {len(sample['ids'])}")

    for index, vector_id in enumerate(sample["ids"], start=1):
        metadata = sample["metadatas"][index - 1]
        document = sample["documents"][index - 1]
        preview = document.replace("\n", " ")[:300]

        print()
        print(f"Sample {index}")
        print(f"Vector ID: {vector_id}")
        print(f"Source: {metadata.get('source')}")
        print(f"Title: {metadata.get('title')}")
        print(f"Chunk ID: {metadata.get('chunk_id')}")
        print(f"Text: {preview}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect saved chunks in the local ChromaDB vector store.")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE, help="Number of vectors to show.")
    args = parser.parse_args()

    inspect_vector_db(args.sample_size)


if __name__ == "__main__":
    main()
