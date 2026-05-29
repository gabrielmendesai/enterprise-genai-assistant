import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "data" / "raw" / "knowledge_base"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def load_markdown_documents(directory: Path) -> list[dict[str, str]]:
    """Load every Markdown document from the knowledge base directory."""
    documents: list[dict[str, str]] = []

    for file_path in sorted(directory.glob("*.md")):
        text = file_path.read_text(encoding="utf-8")
        title = next(
            (
                line.removeprefix("#").strip()
                for line in text.splitlines()
                if line.startswith("# ")
            ),
            file_path.stem.replace("_", " ").title(),
        )
        documents.append(
            {
                "source": file_path.name,
                "title": title,
                "text": text,
            }
        )

    return documents


def split_text_into_chunks(text: str) -> list[str]:
    """Split a long text into smaller overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    return splitter.split_text(text)


def create_chunk_records(documents: list[dict[str, str]]) -> list[dict[str, object]]:
    """Split documents into chunks while preserving source metadata."""
    records: list[dict[str, object]] = []

    for document in documents:
        chunks = split_text_into_chunks(document["text"])

        for source_chunk_id, chunk in enumerate(chunks, start=1):
            records.append(
                {
                    "chunk_id": len(records) + 1,
                    "source": document["source"],
                    "title": document["title"],
                    "source_chunk_id": source_chunk_id,
                    "text": chunk,
                    "characters": len(chunk),
                }
            )

    return records


def save_chunks(records: list[dict[str, object]], output_path: Path) -> None:
    """Save chunks with source metadata as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    output_path = PROCESSED_DATA_DIR / "knowledge_base_chunks.json"

    documents = load_markdown_documents(KNOWLEDGE_BASE_DIR)
    records = create_chunk_records(documents)
    save_chunks(records, output_path)

    print(f"Input directory: {KNOWLEDGE_BASE_DIR}")
    print(f"Output: {output_path}")
    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks created: {len(records)}")
    print(f"First chunk size: {records[0]['characters'] if records else 0}")


if __name__ == "__main__":
    main()
