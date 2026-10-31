from langchain_ollama import ChatOllama

MODEL_NAME = "qwen2.5:3b"


def get_local_model(temperature: float = 0.0) -> ChatOllama:
    return ChatOllama(
        model=MODEL_NAME,
        temperature=temperature,
    )


if __name__ == "__main__":
    # Quick sanity check: python -m src.models.local
    llm = get_local_model()
    response = llm.invoke("Explain what LoRA fine-tuning is in 2 sentences.")
    print(response.content)
    