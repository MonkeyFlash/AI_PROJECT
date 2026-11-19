# rag.py
import numpy as np
import ollama

EMBED_MODEL = "bge-m3"

def embed(texts: list[str]) -> np.ndarray:
    res = ollama.embed(model=EMBED_MODEL, input=texts)
    vecs = np.array(res.embeddings, dtype=float)
    # chuẩn hóa độ dài = 1, khi đó cosine similarity chính là tích vô hướng
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

class Retriever:
    def __init__(self, path: str):
        self.chunks = self._load(path)       # 1. đọc và cắt chunk
        self.vectors = embed(self.chunks)    # 2. embedding cho từng chunk (làm 1 lần khi khởi tạo)

    @staticmethod
    def _load(path: str) -> list[str]:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        return ["## " + b.strip() for b in text.split("## ")[1:] if b.strip()]

    def search(self, query: str, k: int = 2) -> list[tuple[str, float]]:
        q = embed([query])[0]                # 3. embedding câu hỏi
        scores = self.vectors @ q            # 4. độ giống với từng chunk
        top = np.argsort(scores)[::-1][:k]   # 5. lấy k chunk giống nhất
        return [(self.chunks[i], float(scores[i])) for i in top]