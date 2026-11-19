
import sys
from pathlib import Path
from openai import OpenAI

sys.stdout.reconfigure(encoding='utf-8')

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "qwen3.5:4b"

# Load system prompt

def load_prompt(subject: str) -> str:

    prompt_path = (
        Path(__file__).parent
        / "prompts"
        / f"{subject}_prompt.txt"
    )

    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()



# Chat module
def chat(user_message: str, subject: str) -> str:

    system_prompt = load_prompt(subject)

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


if __name__ == "__main__":

    print(f"AI Tutor ({MODEL})")

    while True:

        print("\n1. Math")
        print("2. English")
        print("0. Exit")

        choice = input("Choose subject: ")

        if choice == "0":
            break

        elif choice == "1":
            subject = "Math"

        elif choice == "2":
            subject = "English"

        else:
            print("Invalid choice!")
            continue

        question = input("\nYou: ")

        print("\nAI Tutor:", chat(question, subject))
