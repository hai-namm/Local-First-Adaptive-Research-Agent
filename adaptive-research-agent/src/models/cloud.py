import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Sử dụng model flash mới nhất của Gemini
CLOUD_MODEL_NAME = "gemini-3.5-flash-lite"


def get_cloud_model(temperature: float = 0.2) -> ChatGoogleGenerativeAI:
    """
    Khởi tạo Gemini Cloud Model qua API Key từ os.getenv.
    Tuyệt đối không in hay log API Key ra ngoài.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY chưa được thiết lập trong biến môi trường hoặc .env!")

    return ChatGoogleGenerativeAI(
        model=CLOUD_MODEL_NAME,
        temperature=temperature,
        google_api_key=api_key,
    )


if __name__ == "__main__":
    try:
        llm = get_cloud_model()
        res = llm.invoke("Hi from Gemini! Reply in 1 sentence.")
        print("[Cloud Sanity Check] Responded successfully!")
    except Exception as e:
        print("[Cloud Error]:", e)
