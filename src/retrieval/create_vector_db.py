import json
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import Chroma

from src.config.settings import load_settings
from src.providers.model_factory import get_embedding_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_base_chunks.json"
VECTORSTORE_DIR = PROJECT_ROOT / "data" / "vectorstore"


def load_chunks(chunks_path: Path) -> list[dict[str, Any]]:
    """Load chunk records created by the ingestion step."""
    return json.loads(chunks_path.read_text(encoding="utf-8"))


def build_texts(chunks: list[dict[str, Any]]) -> list[str]:
    """Extract the text field from every chunk record."""
    return [chunk["text"] for chunk in chunks]


def build_metadatas(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract metadata that should be stored with each vector."""
    return [
        {
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "title": chunk["title"],
            "source_chunk_id": chunk["source_chunk_id"],
            "characters": chunk["characters"],
        }
        for chunk in chunks
    ]


def build_ids(chunks: list[dict[str, Any]]) -> list[str]:
    """Create stable vector ids from each chunk id."""
    return [f"chunk-{chunk['chunk_id']}" for chunk in chunks]


def create_vector_db(chunks_path: Path, vectorstore_dir: Path) -> Chroma:
    """Create and persist a ChromaDB vector store from chunk records."""
    settings = load_settings()
    chunks = load_chunks(chunks_path)
    texts = build_texts(chunks)
    metadatas = build_metadatas(chunks)
    ids = build_ids(chunks)

    embeddings = get_embedding_model(settings)

    vector_store = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        ids=ids,
        collection_name=settings.chroma_collection_name,
        persist_directory=str(vectorstore_dir),
    )

    return vector_store


def main() -> None:
    try:
        vector_store = create_vector_db(CHUNKS_PATH, VECTORSTORE_DIR)
    except (RuntimeError, ValueError) as error:
        print(f"Error: {error}")
        raise SystemExit(1) from error

    settings = load_settings()
    collection_count = vector_store._collection.count()

    print(f"Input: {CHUNKS_PATH}")
    print(f"Vector store: {VECTORSTORE_DIR}")
    print(f"Provider: {settings.ai_provider}")
    print(f"Collection: {settings.chroma_collection_name}")
    print(f"Embedding model: {settings.gemini_embedding_model}")
    print(f"Vectors stored: {collection_count}")


if __name__ == "__main__":
    main()
