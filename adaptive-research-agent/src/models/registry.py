from src.models.local import get_local_model


def extract_text_content(content) -> str:
    """Normalize LangChain message content (string or multimodal part list) to plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict) and "text" in part:
                texts.append(part["text"])
            elif isinstance(part, str):
                texts.append(part)
        return "\n".join(texts).strip()
    return str(content).strip()


def extract_token_usage(response) -> tuple[int, int]:
    """Extract (input_tokens, output_tokens) across Ollama and Gemini responses."""
    if response is None:
        return 0, 0
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        if in_tok or out_tok:
            return in_tok, out_tok
    meta = getattr(response, "response_metadata", None)
    if isinstance(meta, dict):
        in_tok = int(meta.get("prompt_eval_count") or 0)
        out_tok = int(meta.get("eval_count") or 0)
        if in_tok or out_tok:
            return in_tok, out_tok
        tu = meta.get("token_usage") or meta.get("usage_metadata") or {}
        if isinstance(tu, dict):
            in_tok = int(tu.get("prompt_tokens") or tu.get("prompt_token_count") or tu.get("input_tokens") or 0)
            out_tok = int(tu.get("completion_tokens") or tu.get("candidates_token_count") or tu.get("output_tokens") or 0)
            return in_tok, out_tok
    return 0, 0


def get_chat_model(tier: str = "LOCAL", temperature: float = 0.2):
    """Return chat LLM for the requested tier, falling back to LOCAL if Cloud is unavailable."""
    if (tier or "LOCAL").upper() == "CLOUD":
        try:
            from src.models.cloud import get_cloud_model
            return get_cloud_model(temperature=temperature)
        except Exception as e:
            print(f"[Model Registry] Cloud unavailable ({e}); falling back to LOCAL.")
            return get_local_model(temperature=temperature)

    return get_local_model(temperature=temperature)
