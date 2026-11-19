import sys
sys.stdout.reconfigure(encoding='utf-8') 

from openai import OpenAI
client = OpenAI(base_url = "http://localhost:11434/v1", api_key ="ollama")
MODEL = "qwen3.5:4b"

#chat module
def chat(user_message: str ) -> str:
    response = client.chat.completions.create(
        model = MODEL,
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_message}
        ],
    )
    return response.choices[0].message.content or ""

if __name__ == "__main__":
    print(f"vo.assistant ({MODEL}) - ctrl+c to exit")
    try:
        while True:
            question = input("\nYou: ")
            print("\nAssistant: " + chat(question))
    except (EOFError, KeyboardInterrupt):
        print("\nExiting...")