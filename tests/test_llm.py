import pytest

from app.llm import generate_answer

class FakeMessage:
    content = "Python is a programming language."

class FakeChoice:
    message = FakeMessage()

class FakeResponse:
    choices = [FakeChoice()]

class FakeCompletions: 
    def create(self, **kwargs):
        return FakeResponse()

class FakeChat:
    completions = FakeCompletions()

class FakeClient:
    chat = FakeChat()

def test_generate_answer_returns_response():
    answer = generate_answer(
        "What is Python?",
        "Python is a programming language.",
        client=FakeClient()
    )
    assert answer == "Python is a programming language."

def test_generate_answer_rejects_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        generate_answer("", "Some document context.")


def test_generate_answer_rejects_empty_context():
    with pytest.raises(ValueError, match="Context cannot be empty"):
        generate_answer("What is Python?", "  ")


def test_generate_answer_rejects_missing_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        generate_answer("What is Python?", "Some document context.") 