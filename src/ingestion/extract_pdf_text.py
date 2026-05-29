from pathlib import Path

from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract text from every page of a PDF file."""
    reader = PdfReader(pdf_path)
    pages_text: list[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages_text.append(f"\n\n--- Page {page_number} ---\n{text}")

    return "\n".join(pages_text).strip()


def save_text(text: str, output_path: Path) -> None:
    """Save extracted text as a UTF-8 text file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")


def main() -> None:
    pdf_path = RAW_DATA_DIR / "Plano_Enterprise_GenAI_Assistant.pdf"
    output_path = PROCESSED_DATA_DIR / "Plano_Enterprise_GenAI_Assistant.txt"

    text = extract_text_from_pdf(pdf_path)
    save_text(text, output_path)

    print(f"PDF: {pdf_path}")
    print(f"Output: {output_path}")
    print(f"Characters extracted: {len(text)}")


if __name__ == "__main__":
    main()
