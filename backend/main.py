from fastapi import FastAPI
from pydantic import BaseModel
from ollama import chat

app = FastAPI(title="Healthcare AI Assistant")


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def root():
    return {
        "status": "running",
        "service": "Healthcare AI Assistant"
    }


@app.post("/chat")
def healthcare_chat(request: ChatRequest):

    response = chat(
        model="llama3.2",
        messages=[
            {
                "role": "system",
                "content": """
                You are a healthcare assistant.

                Provide educational health information only.
                Do not diagnose diseases.
                Recommend seeking professional medical care for emergencies.
                """
            },
            {
                "role": "user",
                "content": request.message
            }
        ]
    )

    return {
        "response": response["message"]["content"]
    }
@app.post("/symptom-check")
def symptom_check(request: ChatRequest):

    response = chat(
        model="llama3.2",
        messages=[
            {
                "role": "system",
                "content": """
                You are a healthcare information assistant.

                Provide:
                1. General educational information.
                2. Possible explanations.
                3. Self-care suggestions.
                4. When to seek medical attention.

                Do not diagnose.
                """
            },
            {
                "role": "user",
                "content": request.message
            }
        ]
    )

    return {
        "symptom_analysis": response["message"]["content"]
    }
