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
    "evaluate", "investigate", "using", "between", "models", "model", "approach", "paper", "based"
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

