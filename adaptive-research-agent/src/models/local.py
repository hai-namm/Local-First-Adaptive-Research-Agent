from langchain_ollama import ChatOllama

MODEL_NAME = "qwen2.5:3b"

# Cache Ollama clients by temperature to reuse HTTP connections and avoid Windows socket exhaustion
_LOCAL_MODELS: dict[float, ChatOllama] = {}


def get_local_model(temperature: float = 0.0) -> ChatOllama:
    temp_key = round(float(temperature), 2)
    if temp_key not in _LOCAL_MODELS:
        _LOCAL_MODELS[temp_key] = ChatOllama(
            model=MODEL_NAME,
            temperature=temp_key,
            client_kwargs={"timeout": 120.0},
        )
    return _LOCAL_MODELS[temp_key]
