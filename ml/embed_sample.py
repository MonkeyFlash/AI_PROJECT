from embedding import EMBEDDING_MODEL, embed_texts as request_embeddings
from inspect_dataset import CORPUS_DIR, read_sample


def embed_texts(texts: list[str]) -> list[list[float]]:
    try:
        return request_embeddings(texts)
    except RuntimeError as error:
        raise SystemExit(str(error)) from error


def main() -> None:
    sample_path = CORPUS_DIR / "labelled" / "0001.xml"
    answer, _, label = read_sample(sample_path)

    # Một bài tạo một vector x. Nhãn y được lấy riêng từ XML.
    vector = embed_texts([answer])[0]
    print(f"File: {sample_path.name}")
    print(f"Số chiều của x: {len(vector)}")
    print(f"5 số đầu của x: {vector[:5]}")
    print(f"Nhãn y: {label}")


if __name__ == "__main__":
    main()
