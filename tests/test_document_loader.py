
import pytest
import pymupdf

from app.document_loader import load_pdf


def create_test_pdf(path, text=None):
    document = pymupdf.open()
    page = document.new_page()

    if text:
        page.insert_text((50, 50), text)

    document.save(path)
    document.close()


def test_load_pdf_extracts_text(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_test_pdf(pdf_path, "Hello, this is a test document.")

    result = load_pdf(pdf_path)

    assert "Hello, this is a test document." in result


def test_load_pdf_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_pdf("missing.pdf")


def test_load_pdf_rejects_non_pdf(tmp_path):
    text_file = tmp_path / "sample.txt"
    text_file.write_text("This is not a PDF.")

    with pytest.raises(ValueError, match="Only PDF files"):
        load_pdf(text_file)


def test_load_pdf_rejects_empty_pdf(tmp_path):
    pdf_path = tmp_path / "empty.pdf"
    create_test_pdf(pdf_path)

    with pytest.raises(ValueError, match="no extractable text"):
        load_pdf(pdf_path)


def test_load_pdf_rejects_corrupted_pdf(tmp_path):
    pdf_path = tmp_path / "corrupted.pdf"
    pdf_path.write_text("This is not a valid PDF.")

    with pytest.raises(ValueError, match="Could not read PDF"):
        load_pdf(pdf_path)
