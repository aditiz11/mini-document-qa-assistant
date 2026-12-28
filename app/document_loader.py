from pathlib import Path
import pymupdf

def load_pdf(pdf_path):
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"File not found: {pdf_path}")

    if not pdf_path.is_file():
        raise ValueError("The provided path is not a file.")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    try:
        document = pymupdf.open(pdf_path)

        with document:
            pages = [page.get_text() for page in document]

        text = "\n".join(pages).strip()

        if not text:
            raise ValueError("The PDF contains no extractable text.")

        return text

    except (FileNotFoundError, ValueError):
        raise

    except Exception as error:
        raise ValueError(f"Could not read PDF: {error}") from error
