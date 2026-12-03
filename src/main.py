import sys
from pathlib import Path
from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8")

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "qwen3.5:4b"


# Load system prompt
def load_prompt() -> str:

    prompt_path = (
        Path(__file__).parent
        / "prompts"
        / "English_prompt.txt"
    )

    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()


# Chat module
def chat(user_message: str) -> str:

    system_prompt = load_prompt() + (
        "\n\nTr\u1ea3 l\u1eddi th\u1eb3ng v\u00e0o c\u00e2u h\u1ecfi trong t\u1ed1i \u0111a 5 c\u00e2u ng\u1eafn, "
        "k\u00e8m m\u1ed9t v\u00ed d\u1ee5 n\u1ebfu c\u1ea7n. Khi ng\u01b0\u1eddi h\u1ecdc y\u00eau c\u1ea7u chi ti\u1ebft, "
        "ch\u1ecdn c\u00e1c b\u01b0\u1edbc c\u1ea7n thi\u1ebft cho b\u00e0i t\u1eadp."
    ) #Trả lời thẳng vào câu hỏi trong tối đa 5 câu ngắn, ""kèm một ví dụ nếu cần. Khi người học yêu cầu chi tiết, ""chọn các bước cần thiết cho bài tập

    response = client.with_options(max_retries=0).chat.completions.create(
        model=MODEL,
        reasoning_effort="none",
        max_tokens=320,
        timeout=90.0,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_message
            }
        ],
    )

    return response.choices[0].message.content or ""


# Kiểm thử trên Terminal
if __name__ == "__main__":

    print(f"English Grammar Tutor ({MODEL})")

    while True:

        question = input("\nYou: ")

        if question.lower() == "exit":
            break

        print("\nAI Tutor:", chat(question))