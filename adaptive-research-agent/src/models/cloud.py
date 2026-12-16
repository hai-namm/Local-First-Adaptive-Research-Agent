import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

CLOUD_MODEL_NAME = "gemini-3.5-flash-lite"


def get_cloud_model(temperature: float = 0.2) -> ChatGoogleGenerativeAI:
    """Initialize Gemini Cloud chat model using GOOGLE_API_KEY from environment."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is not configured in environment or .env.")

    return ChatGoogleGenerativeAI(
        model=CLOUD_MODEL_NAME,
        temperature=temperature,
        google_api_key=api_key,
    )
