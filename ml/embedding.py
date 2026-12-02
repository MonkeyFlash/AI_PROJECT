import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


EMBEDDING_MODEL = "bge-m3"


def embed_texts(texts: list[str]) -> list[list[float]]:
    # Dùng cùng endpoint và cấu hình cho dữ liệu train và bài nộp mới.
    payload = {"model": EMBEDDING_MODEL, "input": texts, "truncate": False}
    request = Request(
        "http://127.0.0.1:11434/api/embed",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            return json.load(response)["embeddings"]
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {error.code}: {detail}") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"Không kết nối được Ollama: {error}") from error
    except (ValueError, KeyError, TypeError) as error:
        raise RuntimeError("Ollama trả về dữ liệu embedding không hợp lệ.") from error
