import ollama

response = ollama.embed(
    model="bge-m3",
    input=["I am learning English", "I study computer science"]
)

print("Số câu:", len(response.embeddings))
print("Kích thước vector:", len(response.embeddings[0]))
print("5 giá trị đầu:", response.embeddings[0][:5])