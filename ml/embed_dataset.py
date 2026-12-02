import json
from pathlib import Path

from embed_sample import EMBEDDING_MODEL, embed_texts
from inspect_dataset import CORPUS_DIR, TARGET_LEVELS, read_sample


OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "cefr_embeddings.json"
BATCH_SIZE = 8
VECTOR_SIZE = 1024


def main() -> None:
    samples = []
    for path in sorted((CORPUS_DIR / "labelled").glob("*.xml")):
        answer, _, label = read_sample(path)
        # Chọn bài có nội dung và nhãn giám khảo thuộc A1, A2, B1.
        if answer and label in TARGET_LEVELS:
            samples.append((path.name, answer, label))

    if not samples:
        raise SystemExit("Không tìm thấy bài có nhãn A1, A2 hoặc B1.")

    rows = []
    for start in range(0, len(samples), BATCH_SIZE):
        batch = samples[start : start + BATCH_SIZE]
        # Gửi theo lô để giảm số lần gọi Ollama. Mỗi bài vẫn có vector riêng.
        vectors = embed_texts([answer for _, answer, _ in batch])
        if len(vectors) != len(batch) or any(len(vector) != VECTOR_SIZE for vector in vectors):
            raise RuntimeError("Số lượng hoặc số chiều vector trả về không đúng.")

        # Ghép theo thứ tự gửi: vector x và nhãn y phải thuộc cùng một bài.
        for (file_name, _, label), vector in zip(batch, vectors, strict=True):
            rows.append({"file": file_name, "label": label, "embedding": vector})
        print(f"Đã tạo {len(rows)}/{len(samples)} vector.", flush=True)

    # Lưu các cặp (x, y) để dùng lại khi chia tập và huấn luyện Softmax Regression.
    temporary_path = OUTPUT_PATH.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps({"model": EMBEDDING_MODEL, "samples": rows}, allow_nan=False),
        encoding="utf-8",
    )
    temporary_path.replace(OUTPUT_PATH)
    print(f"Đã lưu {len(rows)} mẫu vào {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
