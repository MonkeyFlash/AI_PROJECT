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

    system_prompt = load_prompt()

    response = client.chat.completions.create(
        model=MODEL,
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