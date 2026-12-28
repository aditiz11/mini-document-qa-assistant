import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL_NAME = "openai/gpt-oss-20b"

def generate_answer(question, context, client=None):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(context, str) or not context.strip():
        raise ValueError("Context cannot be empty.")

    if client is None:
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not configured.")

        client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model = MODEL_NAME,
        message=[
            {
                "role":"system",
                "content":(
                    "You are a document question-answering assistant. "
                    "Answer using only the provided document context. "
                    "If the answer is not present in the context, "
                    "say that the document does not contain the answer. "
                    "Do not make up information."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Document context:\n{context}\n\n"
                    f"Question: {question}"
                )
            }
        ]
    )

    answer = response.choices[0].message.content
    return answer.strip()