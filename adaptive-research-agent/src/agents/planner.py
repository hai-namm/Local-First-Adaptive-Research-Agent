from pathlib import Path
from src.graph.state import ResearchState
from src.models.local import get_local_model

#1. Doc noi dung promt tu file prompts/planner.txt
PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "planner.txt"
with open(PROMPT_PATH, "r", encoding="utf-8") as f:
    PLANNER_PROMPT_TEMPLATE = f.read()

def planner_node(state: ResearchState) -> dict:
    """Agent nhận câu hỏi từ state và sinh ra 3 search queries."""
    question = state.get("question", "")

    #2. Dien cau hoi cua user vao prompt
    prompt = PLANNER_PROMPT_TEMPLATE.format(question = question)

    #3. Goi model Qwen trong may
    llm = get_local_model(temperature=0.2)
    response = llm.invoke(prompt)

    #4. Tach cac dong text thanh danh sach list cac query
    raw_lines = response.content.strip().split("\n")
    queries = [line.strip().lstrip("123456789.-") for line in raw_lines if line.strip()]

    # Lay toi da 3 queries
    sub_questions = queries[:3]

    print(f"\n[Planner] Generated {len(sub_questions)} search queries:")
    for i, q in enumerate(sub_questions, 1):
        print(f"  {i}. {q}")

    # Tra ve dict de LangGraph cap nhat vao state
    return {"sub_questions": sub_questions}


# De test chay thu rieng file nay xem co hoat dong khong
if __name__ == "__main__":
    test_state = {"question": "Compare LoRA and QLoRA fine-tuning"}
    result = planner_node(test_state)
    print(result)
