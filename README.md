# Mini Document Q&A Assistant

A Python-based document question-answering application that uses **Retrieval-Augmented Generation (RAG)** to answer questions from PDF documents.

The application extracts text from a PDF, divides it into smaller chunks, converts those chunks into embeddings, and retrieves relevant information using FAISS. The retrieved context is then passed to a Groq-hosted language model to generate an answer.

## Features

- Extract text from PDF documents using PyMuPDF.
- Split document text into overlapping chunks.
- Generate local text embeddings using Sentence Transformers.
- Perform semantic search using FAISS.
- Generate context-based answers using the Groq API.
- Handle invalid PDFs, empty questions and missing API configuration.
- Test individual components using pytest.

## Architecture

```mermaid
flowchart TD
    A[PDF Document] --> B[PyMuPDF]
    B --> C[Extracted Text]
    C --> D[Text Chunking]
    D --> E[Sentence Transformers]
    E --> F[Text Embeddings]
    F --> G[FAISS Index]

    H[User Question] --> I[Question Embedding]
    I --> J[FAISS Similarity Search]
    G --> J

    J --> K[Top 3 Relevant Chunks]
    K --> L[Groq LLM]
    H --> L
    L --> M[Generated Answer]
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| PDF extraction | PyMuPDF |
| Text embeddings | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Vector search | FAISS CPU |
| Numerical operations | NumPy |
| LLM API | Groq |
| Generation model | qwen/qwen3.8-27b |
| Testing | pytest |

## How It Works

### 1. PDF Text Extraction

PyMuPDF extracts text from the provided PDF document.

The application validates the file path, file type and extracted content before proceeding.

### 2. Text Chunking

The extracted text is divided into smaller chunks.

- Chunk size: 200 words
- Overlap: 50 words

**Why use overlapping chunks?**

Important information can span across chunk boundaries. Overlap helps preserve context that might otherwise be lost when splitting the document.

### 3. Embedding Generation

Sentence Transformers converts each text chunk into a numerical vector using the `all-MiniLM-L6-v2` model.

The model generates 384-dimensional embeddings locally, without requiring a paid embedding API.

### 4. Semantic Search with FAISS

FAISS stores and searches the generated embeddings.

The implementation uses:

- `IndexFlatIP` for exact inner-product similarity search.
- L2 normalization of embeddings.
- Top 3 relevant chunks for each question.

Normalizing the vectors makes inner-product search equivalent to cosine similarity.

### 5. Answer Generation

The retrieved chunks are passed to the Groq API along with the user's question.

The language model is instructed to answer using only the supplied document context and acknowledge when the answer is unavailable.

## Project Structure

```text
mini-document-qa-assistant/
│
├── app/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── chunker.py
│   ├── retriever.py
│   └── llm.py
│
├── sample_docs/
│   └── cloud_computing.pdf
│
├── screenshots/
│   ├── document-qa-demo.png
│   ├── test-results.png
│   └── project-structure.png
│
├── tests/
│   ├── test_chunker.py
│   ├── test_document_loader.py
│   ├── test_llm.py
│   └── test_retriever.py
│
├── .env.example
├── .gitignore
├── main.py
├── requirements.txt
├── NOTES.md
└── README.md
```

## Setup and Installation

### Prerequisites

- Python 3.13
- Git
- A Groq API key

### 1. Clone the repository

```bash
git clone https://github.com/aditiz11/mini-document-qa-assistant.git

cd mini-document-qa-assistant
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a template.

```env
GROQ_API_KEY=your_groq_api_key_here
```

Do not commit your `.env` file or expose your API key.

### 5. Download the embedding model

Run this once to download the model into the local Hugging Face cache:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

The application loads the cached model locally when it starts.

### 6. Run the application

```bash
python main.py
```

Enter the path to a PDF document when prompted:

```text
Enter the PDF file path: sample_docs/cloud_computing.pdf
```

Ask questions about the document. Type `exit` to close the application.

## Example Questions

Using the included `cloud_computing.pdf`:

**Question:**

What is Amazon S3?

**Expected type of response:**

Amazon S3 is an object storage service used to store files and other data.

**Question:**

What is Amazon CloudFront?

**Expected type of response:**

The document does not contain the answer.

## Screenshots

### Application Demo

![Document Q&A Demo](screenshots/document-qa-demo.png)

### Automated Test Results

![Pytest Results](screenshots/test-results.png)

## Testing

Run the automated test suite:

```bash
python -m pytest -v
```

**Latest test result: 21 passed**

Tests cover:

- PDF extraction and invalid PDF handling.
- Text chunking and overlap.
- Empty and invalid input validation.
- Embedding index creation and retrieval behaviour.
- LLM response handling and missing API configuration.

The LLM and retriever tests use mocked components where appropriate, so the automated suite does not require live Groq API calls.

## Design Decisions

| Decision | Reason |
|---|---|
| Local embeddings | Avoids relying on a paid embedding API. |
| Sentence Transformers | Provides compact semantic representations of text. |
| FAISS | Enables efficient vector similarity search with a simple local index. |
| Chunk overlap | Preserves context across chunk boundaries. |
| Top 3 retrieval | Supplies a limited amount of relevant context to the language model. |
| Groq API | Handles answer generation without hosting an LLM locally. |
| Environment variables | Keeps API credentials outside source code. |

## Limitations

- Supports text-based PDFs; scanned image PDFs requiring OCR are not supported.
- Processes one PDF document at a time.
- The FAISS index is held in memory and recreated when the application starts.
- Only the top 3 retrieved chunks are passed to the language model.
- Answer quality depends on document content, retrieval relevance and language model behaviour.
- Internet connectivity and access to the Groq API are required for answer generation.
- Groq model availability and API limits may change.

## Future Improvements

- Support multiple PDF documents.
- Include page references and source citations in answers.
- Experiment with chunk sizes and retrieval parameters.
- Add retrieval and answer-quality evaluation.

## License

This project is intended for learning and portfolio demonstration purposes.