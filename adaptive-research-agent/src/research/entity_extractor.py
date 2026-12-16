import re
import string

# Danh sách stop words tiếng Anh phổ biến để lọc bỏ khi trích xuất thực thể kỹ thuật
STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing",
    "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself",
    "him", "himself", "his", "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is",
    "isn't", "it", "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves",
    "out", "over", "own", "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so",
    "some", "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there",
    "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this", "those", "through", "to",
    "too", "under", "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which", "while", "who", "who's", "whom",
    "why", "why's", "with", "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your",
    "yours", "yourself", "yourselves", "compare", "analysis", "trade-offs", "tradeoffs", "impact", "explain",
    "evaluate", "investigate", "using", "between", "models", "model", "approach", "paper", "based",
    "specifications", "specification", "architectural", "hyperparameters", "hyperparameter",
    "methods", "method", "results", "result", "performance", "technique", "techniques",
    "demonstrates", "proposes", "requires", "achieves", "improves", "dataset", "datasets",
    "experiments", "values", "higher", "lower", "better", "worse", "smaller", "larger",
    "different", "various", "general", "specific", "proposed", "observed", "measured",
    "small", "scale", "differ", "describe", "summarize", "summary", "discuss", "overview"
}


def extract_technical_entities(text: str) -> list[str]:
    """
    Thuật toán tổng quát trích xuất các từ khóa/thực thể kỹ thuật từ bất kỳ câu nào:
    - Loại bỏ stop words, dấu câu, từ ngữ mô tả chung chung.
    - Giữ lại các danh từ kỹ thuật, từ viết tắt (LLM, MoE, PPO, DPO, LoRA, CNN, RNN...)
    - Hoạt động với MỌI lĩnh vực khoa học, hoàn toàn không phụ thuộc từ khóa cố định.
    """
    clean_text = re.sub(r"[^\w\s\-]", " ", text)
    tokens = clean_text.split()

    entities = []
    for token in tokens:
        lower_token = token.lower().strip("-")
        if len(lower_token) >= 3 and lower_token not in STOP_WORDS and not lower_token.isdigit():
            if lower_token not in entities:
                entities.append(lower_token)

    return entities


def extract_key_phrases(text: str) -> list[str]:
    """
    Trích xuất các cụm thực thể kỹ thuật quan trọng (Named Entities, Multi-word Technical Terms):
    1. Cụm nằm trong dấu ngoặc kép: "..."
    2. Chuỗi danh từ viết hoa / tên riêng (CamelCase / Title Case): Switch Transformer, CIFAR-10, LoRA, Swin Transformer.
    3. Các cụm danh từ kỹ thuật liền kề không chứa stop-words: patch projection, expert routing.
    Hoàn toàn Domain-Agnostic, không hardcode.
    """
    # 1. Các cụm đặt trong nháy kép
    quoted = re.findall(r'"([^"]+)"', text)

    # 2. Các chuỗi từ viết hoa / viết tắt / có gạch nối
    cap_pattern = r'\b[A-Z][a-zA-Z0-9]*(?:[-_][a-zA-Z0-9]+)*(?:\s+[A-Z][a-zA-Z0-9]*(?:[-_][a-zA-Z0-9]+)*)*\b'
    cap_matches = re.findall(cap_pattern, text)
    cleaned_caps = []
    for c in cap_matches:
        words = [w for w in c.split() if w.lower() not in STOP_WORDS]
        if words:
            cleaned_caps.append(" ".join(words))

    # 3. Các nhịp cụm từ liền mạch không chứa stop words
    clean_text = re.sub(r"[^\w\s\-]", " ", text)
    tokens = clean_text.split()
    spans = []
    curr = []
    for t in tokens:
        if t.lower() not in STOP_WORDS and len(t) > 2:
            curr.append(t)
        else:
            if curr and len(curr) >= 2:
                spans.append(" ".join(curr))
            curr = []
    if curr and len(curr) >= 2:
        spans.append(" ".join(curr))

    seen = set()
    phrases = []
    for p in quoted + cleaned_caps + spans:
        p_clean = p.strip(" -_")
        if len(p_clean) >= 3 and p_clean.lower() not in STOP_WORDS and p_clean.lower() not in seen:
            seen.add(p_clean.lower())
            phrases.append(p_clean)

    # Fallback nếu câu không có cụm viết hoa (ví dụ viết toàn chữ thường)
    if not phrases:
        raw_entities = extract_technical_entities(text)
        phrases = raw_entities[:3]

    return phrases[:4]
